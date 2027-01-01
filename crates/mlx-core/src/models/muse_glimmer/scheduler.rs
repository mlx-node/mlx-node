//! Continuous-batching [`HybridSchedulerBackend`] for Muse-Glimmer-30B (1.0 & 1.5).
//!
//! Features:
//! - Unified [`Governor`] ledger reclamation (`reclaims_in_order = true`, `JudgePolicy::Ledger`)
//! - Scoped Group 0 + Group 1 (SWA) headroom management in `claim_step_rows` (prevents SWA
//!   livelock and prevents `Failure::OutsideScope`)
//! - Gen-2 **StateDisk SSD cache** (`WaitingForSsd` async restore via `MuseRestore`, rolling
//!   4,096-token prefill checkpoints up to 1M, turn-end ordinary states, restart adoption)
//! - Default-on multi-lane scheduled **DFlash2** (1.5) with batched proposals/appends, device
//!   verify + zero-DRAM greedy argmax, and Turn 2+ / prefix-hit `DraftContextWindow` restore.

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use napi::bindgen_prelude::{Error, Result};

use super::scheduled_dflash::{MUSE_WAVE_LANES, ScheduledDraftContext};
use super::{
    MuseFamilyCommand, MuseGlimmerInner, MusePagedRuntime, MusePagedSettle, MusePrefixState,
    maybe_submit_muse_prefill_layer, validate_paged_tap_layer_ids,
};
use crate::array::{DType, MxArray};
use crate::disk_tier::state_disk::{Tick, copy_demand_bytes, point_in_use};
use crate::disk_tier::store::{EntryId, StateBytes, StateClass, StoreHit};
use crate::engine::cmd::ChatCmd;
use crate::engine::governor::allocate::{
    KvAdmission, Refusal, UnitSources, allocate as governor_allocate,
};
use crate::engine::governor::governor::{
    ClaimHandle, ClaimRef, DFlash2StateStatus, Governor, MemoryAccounts, ModelGuard, Scope,
};
use crate::engine::governor::ledger::{
    CertainReuse, ClaimClass, ClaimSpec, FreeOutcome, Need, Reserves, Stage, TakeRights,
    Taken as LedgerTaken, UnitKey, UnitRuns, Victim, VictimQuery, VictimSource, WantedChains,
};
use crate::engine::hybrid_scheduler::{
    DualLaneChatBarrier, HybridSchedulerBackend, HybridSchedulerState, HybridStepExecutor,
    ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest, ScheduledPrefillPass,
    ScheduledPrefixAdmission, ScheduledProposalRequest, ScheduledRestoreResult,
    ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult, ScheduledVerifyCommit,
    ScheduledVerifyRow, SchedulerOwnerContext, StepClaims, chat_cmd_config,
    execute_dual_lane_chat_barrier,
};
use crate::engine::scheduler::{
    MeasuredConfig, PreemptionMode, StepKind, StepPlan, is_paged_allocation_blocked,
};
use crate::models::gemma4::dspark::DsparkTap;
use crate::models::muse_glimmer::attention::{PrefillChunkCache, PrefillChunkScopeGuard};
use crate::models::muse_glimmer::config::LayerKind;
use crate::models::muse_glimmer::decoder_layer::{MuseGlimmerDecoderLayer, MusePendingPostFfn};
use crate::models::muse_glimmer::dflash::DFlashContextCache;
use crate::models::muse_glimmer::kv_cache::ensure_swa_headroom_for_blocks as grow_swa_headroom_blocks;
use crate::models::muse_glimmer::state_disk::{
    BlobReadStart, CaptureOptions, MUSE_MAX_ROLLING_CONTEXT, MUSE_WRITE_BEHIND_MIN_TOKENS,
    MuseBlobRestore, MuseRestore, MuseRestorePhase, MuseStateAnchor, MuseStateGeometry,
    MuseStateStore, PackedDraftWindow, ReadWait, ReclaimOutcome, RetainedRestoreLease,
    checkpoint_interval_tokens, planned_rolling_checkpoints_after, poll_restore_ticket,
    restore_muse_state_anchor, start_global_chain_prefetch,
};
use crate::nn::rms_norm_unscaled;
use crate::stream::{Stream, StreamContext, WiredResidency};
use crate::transformer::paged_kv_cache_adapter::{
    ChainPrefetchStart, ColdTierContext, PagedKVCacheAdapter, PendingPoolWritesSnapshot,
    RestoreUploadBudget, SeqId,
};
use crate::transformer::{HybridLayerCache, LayerKVCacheRoute, PagedWindowSlot};

/// Minimum wall-clock interval between bounded `Tick::Full` StateDisk passes while a peer turn
/// remains active on Metal or CUDA, preventing mid-decode GPU sync bubbles.
const ACTIVE_FULL_TICK_INTERVAL: Duration = Duration::from_secs(1);

/// Maximum Global KV blocks captured/enqueued per throttled active-turn tick for an
/// already-in-flight write-behind chain, keeping active decode bubbles negligible
/// (`< 0.05 ms` on unified memory) while preserving the full `MUSE_COLD_QUEUE_DEPTH`
/// (32) budget for unthrottled `Tick::Full`.
const ACTIVE_THROTTLED_CHAIN_CAPTURES_PER_TICK: usize = 4;

/// Default minimum uncached shared-prefix length (tokens) for concurrent
/// cold-prefix coalescing on Muse-Glimmer.
pub const MUSE_PREFIX_COALESCE_MIN_TOKENS: u32 = 2048;

/// Maximum per-sequence extra capture boundaries accepted by
/// `register_shared_prefill_break`.
pub const MAX_EXTRA_CAPTURE_BOUNDARIES_PER_SEQ: usize = 8;

/// Backoff interval between SWA-blocked parked-restore probes when Group 1 has
/// no free headroom and no reclaimable idle SWA owner yet. `poll_scheduled_restore`
/// still wakes the ticket immediately as soon as a peer frees SWA or closes.
const SWA_RESTORE_RETRY_BACKOFF: Duration = Duration::from_millis(25);

/// Maximum number of off-thread SSD rereads permitted for a single parked restore
/// after `MuseBlobRestore::DeferredForSwa` dropped its decoded anchor, bounding SSD
/// churn even under rapid SWA headroom oscillations.
const MAX_SWA_DEFERRED_REREADS: u8 = 2;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    pub static PREFIX_COALESCE_MIN_TOKENS_OVERRIDE: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
    static TEST_FORCE_PREFILL_PREV_BARRIER_EVAL: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// RAII test guard forcing the late post-subslice `prev_barrier` and
/// `subslice_pause` evaluation paths in `run_scheduled_prefill_pass_impl`
/// regardless of GPU completion speed.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub struct ForcePrefillPrevBarrierEvalGuard {
    prev: bool,
}

#[cfg(any(test, feature = "test-hooks"))]
impl ForcePrefillPrevBarrierEvalGuard {
    pub fn set(force: bool) -> Self {
        let prev = TEST_FORCE_PREFILL_PREV_BARRIER_EVAL.with(|cell| cell.replace(force));
        Self { prev }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for ForcePrefillPrevBarrierEvalGuard {
    fn drop(&mut self) {
        TEST_FORCE_PREFILL_PREV_BARRIER_EVAL.with(|cell| cell.set(self.prev));
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn force_prefill_prev_barrier_eval_for_test() -> ForcePrefillPrevBarrierEvalGuard {
    ForcePrefillPrevBarrierEvalGuard::set(true)
}

pub fn prefix_coalesce_min_tokens_value() -> u32 {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = PREFIX_COALESCE_MIN_TOKENS_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    MUSE_PREFIX_COALESCE_MIN_TOKENS
}

/// Per-sequence normalized block-aligned extra capture boundaries, separated by provenance so
/// dynamic shared-prefix coalescing boundaries can be unregistered without touching static
/// structural breakpoints while enforcing [`MAX_EXTRA_CAPTURE_BOUNDARIES_PER_SEQ`] on the union
/// of distinct boundaries.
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

/// Planned DFlash2 tap retention & fusion plan for one prefill sub-slice `[sub_start..sub_end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dflash2PrefillSlicePlan {
    /// Whether target layers must capture hidden taps for this sub-slice.
    pub capture_taps: bool,
    /// First absolute token offset in `[sub_start..sub_end]` that must be fused via
    /// `draft.fuse_context` (either for a checkpoint `DraftContextWindow` or the live
    /// DFlash2 KV ring). Equals `sub_end` when `capture_taps == false`.
    pub fuse_from: usize,
    /// First absolute token offset in `[sub_start..sub_end]` that enters the final decode
    /// window `[prompt_len - sliding_window .. prompt_len)` of the live DFlash2 KV ring.
    /// Rows in `[sub_start..kv_from)` advance via zero-FLOP `record_only`.
    pub kv_from: usize,
    /// Whether fused rows `[fuse_from..sub_end)` should be recorded into the 4-bit
    /// `DraftContextWindow` for upcoming StateDisk checkpoint/junction captures.
    pub record_draft_window: bool,
}

/// Compute which rows of prefill sub-slice `[sub_start..sub_end)` actually intersect either
/// the final decode window `[prompt_len - W .. prompt_len)` or the trailing `W` rows of any
/// planned StateDisk checkpoint / structural / shared / junction boundary `B > sub_start`.
#[allow(clippy::too_many_arguments)]
pub fn compute_dflash2_prefill_slice_plan(
    sub_start: usize,
    sub_end: usize,
    prompt_len: usize,
    sliding_window: usize,
    is_spec: bool,
    reuse_cache: bool,
    uses_state_disk: bool,
    planned_boundaries: &[usize],
) -> Dflash2PrefillSlicePlan {
    if sub_start >= sub_end || sliding_window == 0 {
        return Dflash2PrefillSlicePlan {
            capture_taps: false,
            fuse_from: sub_end,
            kv_from: sub_end,
            record_draft_window: false,
        };
    }
    let kv_from = if is_spec {
        prompt_len
            .saturating_sub(sliding_window)
            .clamp(sub_start, sub_end)
    } else {
        sub_end
    };
    let dw_from = if reuse_cache {
        let mut min_from = sub_end;
        let mut consider_target = |target: usize| {
            if target > sub_start {
                let win_start = target.saturating_sub(sliding_window);
                if win_start < sub_end {
                    min_from = min_from.min(win_start.max(sub_start));
                }
            }
        };
        if uses_state_disk {
            for &b in planned_boundaries {
                if b > sub_start && b < prompt_len {
                    consider_target(b);
                }
            }
        }
        consider_target(prompt_len);
        min_from
    } else {
        sub_end
    };
    let record_draft_window = reuse_cache && dw_from < sub_end;
    let fuse_from = kv_from.min(dw_from);
    Dflash2PrefillSlicePlan {
        capture_taps: fuse_from < sub_end,
        fuse_from,
        kv_from,
        record_draft_window,
    }
}

/// Active layer-pass prefill state for one sequence executing scheduler unit
/// `[unit_start..unit_end)` across sub-slices and across Muse-Glimmer's 52 layers.
pub struct MusePrefillRun {
    pub(crate) seq_id: SeqId,
    pub(crate) unit_start: usize,
    pub(crate) unit_end: usize,
    pub(crate) sub_start: usize,
    pub(crate) sub_end: usize,
    pub(crate) recorded_in_sub: bool,
    pub(crate) folded_junction: Option<u32>,
    pub(crate) cache_salt: u64,
    pub(crate) reuse_cache: bool,
    pub(crate) is_final_sub: bool,
    pub(crate) next_layer: usize,
    pub(crate) pending: Option<MusePendingPostFfn>,
    pub(crate) tap_layers: Vec<usize>,
    pub(crate) captured_taps: Vec<MxArray>,
    pub(crate) dflash2_plan: Option<Dflash2PrefillSlicePlan>,
    pub(crate) use_legacy_dflash: bool,
    pub(crate) draft_updated_in_sub: bool,
    pub(crate) pending_pool_writes_snapshot: Option<Vec<(usize, PendingPoolWritesSnapshot)>>,
    /// Earliest logical token offset whose KV pool writes were submitted
    /// asynchronously without a synchronous all-group drain yet (e.g. across
    /// `muse_prefill_pass_prev_barrier`, `muse_prefill_pass_subslice_pause`, or
    /// subsequent sub-slices in the same pass), so aborting before those writes
    /// settle must still drain all GPU streams or quarantine affected blocks.
    pub(crate) unsettled_async_from: Option<usize>,
    /// Measured wall-clock duration (ms) of the most recently completed contended
    /// prefill layer window, along with the `(sub_rows, window_layers)` geometry
    /// under which it was measured, used for predictive single-window pausing so
    /// deep contexts never double-buffer a second heavy window past the decode
    /// budget (including immediately on resume after a pause between sub-slices).
    pub(crate) last_window_ms: Option<f64>,
    pub(crate) last_window_rows: usize,
    pub(crate) last_window_layers: usize,
    /// Chunk-hoisted `rope_offsets` + Metal `q_shape_carrier` shared across all
    /// layers and pause/resume passes of the active sub-slice.
    pub(crate) prefill_chunk_cache: Option<PrefillChunkCache>,
}

impl MusePrefillRun {
    /// Minimum upcoming sub-slice row count that triggers a defensive pause when
    /// the previous sub-slice left an unsettled async tail on the GPU FIFO and no
    /// valid projected window estimate is available.
    pub const ASYNC_ROLLOVER_PAUSE_MIN_ROWS: usize = 1024;

    /// Returns `true` when an active contended prefill pass has just completed a
    /// layer window immediately before the final window
    /// (`next_layer + window_layers >= n_layers`, e.g. `next_layer == 48` on a
    /// 52-layer model with 4-layer windows) and the sub-slice will finish with a
    /// synchronous boundary capture (`will_capture_prefill_boundary` or
    /// `folded_junction.is_some()`).
    ///
    /// Pausing BEFORE the final window prevents an open `prev_barrier` (or an
    /// already-executed `44..48` window in the same pass) from stacking onto
    /// `48..52 + draft.fc + ~87.3 MiB` synchronous boundary capture. Strict
    /// forward progress is guaranteed because `layers_this_pass > 0` and
    /// `next_layer < n_layers`: a fresh pass resuming at `next_layer == 48`
    /// executes `48..52` directly through `finish_muse_prefill_subslice`.
    pub fn should_pause_before_final_capture_window(
        next_layer: usize,
        window_layers: usize,
        n_layers: usize,
        layers_this_pass: usize,
        will_capture_sync: bool,
    ) -> bool {
        will_capture_sync
            && layers_this_pass > 0
            && next_layer < n_layers
            && window_layers > 0
            && next_layer.saturating_add(window_layers) >= n_layers
    }

    /// Decides whether a contended prefill pass should pause at an inter-subslice
    /// boundary instead of rolling straight into the next sub-slice in the same
    /// pass.
    ///
    /// - On CUDA (`cuda_contended`), keeps the `elapsed_ms >= 0.75 * budget_ms`
    ///   wall-clock pause check.
    /// - On non-CUDA contended hosts (Metal), aligns with
    ///   [`contended_window_known_heavy`] (`0.75 * budget_ms`, `1.35 * budget_ms`,
    ///   and `0.80 * DECODE_GAP_MS`) and also pauses whenever an async tail from
    ///   the finished sub-slice is still unsettled (`has_unsettled_async`) with no
    ///   valid projected window timing (`estimated_window_ms` is `None` or
    ///   non-finite/non-positive) ahead of a `>= 1024`-row sub-slice so an
    ///   in-flight `48..52` tail can never silently roll straight into a fresh
    ///   `1024`/`2048`-row sub-slice.
    pub fn should_pause_between_subslices(
        cuda_contended: bool,
        elapsed_ms: f64,
        estimated_window_ms: Option<f64>,
        budget_ms: f64,
        has_unsettled_async: bool,
        upcoming_rows: usize,
    ) -> bool {
        if cuda_contended {
            return elapsed_ms >= budget_ms * 0.75;
        }
        let valid_estimate = estimated_window_ms.filter(|w| w.is_finite() && *w > 0.0);
        contended_window_known_heavy(elapsed_ms, valid_estimate, budget_ms)
            || (has_unsettled_async
                && valid_estimate.is_none()
                && upcoming_rows >= Self::ASYNC_ROLLOVER_PAUSE_MIN_ROWS)
    }

    /// Record a measured contended layer-window duration alongside the
    /// `(rows, layers)` geometry under which it was measured.
    pub(crate) fn record_window_ms(&mut self, ms: f64, rows: usize, layers: usize) {
        self.last_window_ms = Some(ms);
        self.last_window_rows = rows;
        self.last_window_layers = layers;
    }
    /// Approximate rows completed so far across the scheduler unit `[unit_start..unit_end)`.
    pub(crate) fn rows_done(&self, num_layers: usize) -> u32 {
        let completed_sub =
            u32::try_from(self.sub_start.saturating_sub(self.unit_start)).unwrap_or(0);
        if !self.recorded_in_sub || num_layers == 0 {
            return completed_sub;
        }
        let sub_rows = u32::try_from(self.sub_end.saturating_sub(self.sub_start)).unwrap_or(0);
        let frac =
            (self.next_layer as u64).saturating_mul(u64::from(sub_rows)) / (num_layers as u64);
        completed_sub.saturating_add(u32::try_from(frac).unwrap_or(sub_rows))
    }

    /// Exclusive end token offset of the currently executing sub-slice.
    pub(crate) fn in_flight_end(&self) -> u32 {
        u32::try_from(if self.recorded_in_sub {
            self.sub_end
        } else {
            self.sub_start
        })
        .unwrap_or(u32::MAX)
    }

    /// True if `boundary` matches the unpublished end (or folded junction) of the
    /// currently in-flight sub-slice and this run will publish boundaries to `StateStore`.
    pub(crate) fn matches_unpublished_sub(&self, boundary: u32) -> bool {
        self.reuse_cache
            && self.recorded_in_sub
            && (u32::try_from(self.sub_end).ok() == Some(boundary)
                || self.folded_junction == Some(boundary))
    }
}

fn capture_prefill_tap(
    layer_out: &MxArray,
    sub_start: usize,
    sub_end: usize,
    dflash2_plan: Option<Dflash2PrefillSlicePlan>,
) -> Result<MxArray> {
    if let Some(plan) = dflash2_plan
        && plan.fuse_from > sub_start
    {
        let rel_start = (plan.fuse_from - sub_start) as i64;
        let rel_end = (sub_end - sub_start) as i64;
        layer_out.slice_axis(1, rel_start, rel_end)
    } else {
        Ok(layer_out.clone())
    }
}

mod owner_state_vis {
    use super::*;

    #[derive(Default)]
    pub struct MuseOwnerState {
        pub(super) history: Vec<u32>,
        pub(super) flat_caches: Option<Vec<HybridLayerCache>>,
        pub(super) dflash_context: Option<DFlashContextCache>,
    }
}
#[cfg(not(feature = "test-hooks"))]
pub(crate) use owner_state_vis::MuseOwnerState;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use owner_state_vis::MuseOwnerState;

pub(crate) type MuseSchedulerState = HybridSchedulerState<MuseGlimmerInner>;

/// StateStore + Group 0 cold context temporarily set aside during load-time warmup.
struct HeldMuseTier {
    store: MuseStateStore,
    cold: Option<ColdTierContext>,
}

/// Contended CUDA prefill sub-slice token cap by context depth (`sub_start`).
///
/// Keeps short/mid contexts (`< 32K`) at `2048` rows (matching full-chunk
/// saturation) and steps deep contexts (`>= 32K`) to `1024` rows so uniform
/// 4-layer `[S, S, S, F]` windows stay under decode-pacing budgets without
/// over-slicing.
pub fn contended_cuda_subslice_tokens(sub_start: usize) -> usize {
    if sub_start < 32_768 { 2048 } else { 1024 }
}

/// Contended Metal prefill sub-slice token cap by context depth (`sub_start`).
///
/// Keeps short contexts (`< 16K`) at `2048` rows (matching `pagedPrefillChunk`),
/// trims `[16K, 128K)` to `1024` rows, and trims `>= 128K` to `512` rows so uniform
/// 4-layer `[S, S, S, F]` windows stay under decode-pacing budgets across mid and
/// deep context without splitting the 4-layer cycle.
pub fn contended_metal_subslice_tokens(sub_start: usize) -> usize {
    if sub_start < 16_384 {
        2048
    } else if sub_start < 131_072 {
        1024
    } else {
        512
    }
}

/// Layer window size for contended Metal prefill passes.
///
/// Always keeps uniform 4-layer windows (one complete `[S, S, S, F]` cycle)
/// for multi-cycle models (`n_layers >= 8`, e.g. 52-layer Muse-Glimmer) across
/// all context depths — eliminating the uneven `[S, S]` vs `[S, F]` 2-layer
/// split while deep-context pacing is handled by shrinking sub-slice rows via
/// [`contended_metal_subslice_tokens`]. Small synthetic test models
/// (`n_layers < 8`, e.g. 4-layer fixtures) keep `1` so mid-layer pause checks
/// (`next_layer < n_layers && next_layer % window_layers == 0`) remain reachable.
pub fn contended_metal_window_layers(n_layers: usize, _sub_rows: usize, _sub_end: usize) -> usize {
    if n_layers >= 8 { 4 } else { 1 }
}

/// Minimum prior sub-slice row count required before scaling a previous
/// contended layer-window timing UP to a larger consecutive sub-slice.
/// Tiny sub-slices (`< 256` rows) are dominated by fixed kernel-launch and
/// weight-bandwidth overhead and must not extrapolate upward to poison full
/// chunks.
pub(super) const MIN_CARRY_UPSCALE_ROWS: usize = 256;

/// Project a previously measured contended prefill layer-window duration
/// `(prev_ms, prev_rows, prev_layers)` onto the current sub-slice geometry
/// `(next_rows, next_layers)`.
///
/// - Identical geometry preserves `prev_ms` unchanged so heavy deep-context
///   sub-slices remember their timing immediately on Window 0 after a pause
///   between sub-slices.
/// - Shrinking sub-slices (e.g. a 2,048-row chunk followed by a 16-row tail)
///   scale down proportionally by `(next_rows / prev_rows) * (next_layers / prev_layers)`
///   so a tiny tail never falsely looks heavy.
/// - Growing sub-slices only scale up when `prev_rows >= 256` and
///   `next_rows <= 2 * prev_rows` (returning `None` otherwise) so fixed overhead
///   on a tiny sub-slice cannot be amplified to poison a following full chunk.
pub fn scaled_contended_window_ms(
    prev_ms: Option<f64>,
    prev_rows: usize,
    prev_layers: usize,
    next_rows: usize,
    next_layers: usize,
) -> Option<f64> {
    let ms = prev_ms.filter(|w| w.is_finite() && *w > 0.0)?;
    if prev_rows == 0 || prev_layers == 0 || next_rows == 0 || next_layers == 0 {
        return None;
    }
    if next_rows > prev_rows
        && (prev_rows < MIN_CARRY_UPSCALE_ROWS || next_rows > prev_rows.saturating_mul(2))
    {
        return None;
    }
    let scaled =
        ms * (next_rows as f64 / prev_rows as f64) * (next_layers as f64 / prev_layers as f64);
    (scaled.is_finite() && scaled > 0.0).then_some(scaled)
}

/// Predictive single-window pause check on Window 0 (`prev_barrier.is_none()`).
///
/// Matches `qwen4_exp`'s `gpu_window_should_pause(..., has_in_flight_window = false)`:
/// returns `true` when elapsed wall time already reached `0.75 * budget_ms`, when one
/// more window would reach `0.75 * budget_ms`, when double-buffering two windows would
/// reach `1.35 * budget_ms`, or (for budgets `<= DECODE_GAP_MS`) when two windows would
/// reach `0.80 * DECODE_GAP_MS` (`400 ms`).
pub fn contended_window_known_heavy(
    elapsed_ms: f64,
    last_window_ms: Option<f64>,
    budget_ms: f64,
) -> bool {
    if elapsed_ms >= budget_ms * 0.75 {
        return true;
    }
    let decode_gap_cap = crate::engine::scheduler::DECODE_GAP_MS * 0.80;
    last_window_ms.is_some_and(|w| {
        w.is_finite()
            && w > 0.0
            && (elapsed_ms + w >= budget_ms * 0.75
                || elapsed_ms + 2.0 * w >= budget_ms * 1.35
                || (budget_ms <= crate::engine::scheduler::DECODE_GAP_MS
                    && elapsed_ms + 2.0 * w >= decode_gap_cap))
    })
}

/// Rolling prefill checkpoints strictly inside `(cached_prefix, prompt_tokens)` plus the
/// prompt's deepest block-aligned junction, dropping any rolling checkpoint `cp` that sits
/// closer than `min(prefill_chunk_size, rolling_step / 2)` tokens to `junction` OR to any
/// static structural breakpoint in `structural_breaks` (e.g. dropping rolling `4096` near
/// `BP1 = 2800`, `BP2 = 4900`, or `junction = 4896` with 2,048-token chunks and 4,096-token
/// rolling interval, avoiding fragmented sub-chunks, redundant synchronous 85 MiB captures,
/// and dead `draft.fc` rows).
///
/// Structural message breakpoints and dynamic shared-coalescing breaks are merged AFTER
/// this filter so they are NEVER dropped (including one placed directly at `4096`).
pub fn planned_muse_prefill_breaks_with_structural(
    prompt_tokens: u32,
    cached_prefix: u32,
    block_size: u32,
    prefill_chunk_size: u32,
    structural_breaks: &[u32],
) -> Vec<u32> {
    let bs = block_size.max(1);
    let mut breaks = planned_rolling_checkpoints_after(prompt_tokens, cached_prefix, bs);
    if breaks.is_empty() {
        return breaks;
    }
    let junction = (prompt_tokens.saturating_sub(1) / bs) * bs;
    let interval = checkpoint_interval_tokens();
    let rolling_step = if interval == 0 {
        bs
    } else {
        interval.next_multiple_of(bs)
    };
    let min_gap = prefill_chunk_size.max(1).min(rolling_step / 2);
    if min_gap == 0 {
        return breaks;
    }
    breaks.retain(|&cp| {
        if junction > 0 && cp == junction {
            return true;
        }
        if junction > cp && junction.saturating_sub(cp) < min_gap {
            return false;
        }
        let close_to_structural = structural_breaks
            .iter()
            .any(|&bp| bp > 0 && bp < prompt_tokens && bp != cp && cp.abs_diff(bp) < min_gap);
        !close_to_structural
    });
    breaks
}

/// Rolling prefill checkpoints strictly inside `(cached_prefix, prompt_tokens)` plus the
/// prompt's deepest block-aligned junction, dropping a final rolling checkpoint `cp_prev`
/// that sits closer than `min(prefill_chunk_size, rolling_step / 2)` tokens before
/// `junction`.
///
/// Structural message breakpoints and dynamic shared-coalescing breaks are merged AFTER
/// this filter (or passed to [`planned_muse_prefill_breaks_with_structural`]) so they are
/// NEVER dropped.
pub fn planned_muse_prefill_breaks(
    prompt_tokens: u32,
    cached_prefix: u32,
    block_size: u32,
    prefill_chunk_size: u32,
) -> Vec<u32> {
    planned_muse_prefill_breaks_with_structural(
        prompt_tokens,
        cached_prefix,
        block_size,
        prefill_chunk_size,
        &[],
    )
}

/// Internal sub-slice end offsets within `[start..end)` so structural prefix breakpoints,
/// dynamic shared coalescing breaks, rolling checkpoints (every 4,096 tokens, skipping any
/// rolling checkpoint closer than `min(prefill_chunk_size, rolling_step / 2)` to a
/// structural breakpoint or the prompt junction), and the prompt's deepest complete block
/// junction `((prompt_len - 1) / bs) * bs` are always hit with exact SWA + DFlash2 state
/// even when `PrefillUnit::Measured` chooses arbitrary prefill cut sizes.
///
/// When `end == prompt_len` and the post-junction tail `[junction..prompt_len)` is strictly
/// shorter than one block (`1..block_size`), `[junction..prompt_len)` writes only into the
/// final partial block `junction / bs` and never modifies any full block `0..(junction / bs)`
/// in Group 0 or Group 1, so `junction` is folded into the final sub-slice (eliminating a
/// separate tiny 1..15-token 52-layer forward pass) and captured right after settling.
#[allow(dead_code)]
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
    let structural: Vec<u32> = extra
        .map(|iter| iter.into_iter().copied().collect())
        .unwrap_or_default();
    prefill_sub_boundaries_with_chunk_size(
        start,
        end,
        prompt_len,
        block_size,
        super::super::memory::default_prefill_chunk_rows(),
        &structural,
        Some(structural.iter()),
    )
}

fn prefill_sub_boundaries_with_chunk_size<'a, I>(
    start: usize,
    end: usize,
    prompt_len: usize,
    block_size: u32,
    prefill_chunk_size: u32,
    structural_breaks: &[u32],
    extra: Option<I>,
) -> Vec<usize>
where
    I: IntoIterator<Item = &'a u32>,
{
    let bs = block_size.max(1);
    let mut subs = Vec::new();
    let mut folded_junction: Option<usize> = None;
    if let (Ok(prompt_u32), Ok(start_u32)) = (u32::try_from(prompt_len), u32::try_from(start)) {
        let junction = ((prompt_u32.saturating_sub(1) / bs) * bs) as usize;
        if end == prompt_len
            && junction > start
            && prompt_len.saturating_sub(junction) < bs as usize
        {
            folded_junction = Some(junction);
        }
        for cp in planned_muse_prefill_breaks_with_structural(
            prompt_u32,
            start_u32,
            bs,
            prefill_chunk_size,
            structural_breaks,
        ) {
            let cp_us = cp as usize;
            if cp_us > start && cp_us < end && Some(cp_us) != folded_junction {
                subs.push(cp_us);
            }
        }
        if junction > start && junction < end && Some(junction) != folded_junction {
            subs.push(junction);
        }
    }
    if let Some(extra) = extra {
        for &b in extra {
            let b_us = b as usize;
            if b_us > start && b_us < end && b_us < prompt_len && Some(b_us) != folded_junction {
                subs.push(b_us);
            }
        }
    }
    subs.push(end);
    subs.sort_unstable();
    subs.dedup();
    subs
}

fn scheduled_decode_swa_lookahead<P>(
    inner: &MuseGlimmerInner,
    turn: Option<
        &crate::engine::scheduler::TurnState<crate::engine::hybrid_scheduler::ScheduledTurn<P>>,
    >,
    row: &crate::engine::scheduler::StepRow,
    tree_decode_step: bool,
) -> u32 {
    if let Some(turn) = turn {
        let effective_generated = turn
            .payload
            .generated_tokens
            .len()
            .saturating_add(usize::from(!turn.payload.pending_token_emitted));
        let max_new = turn.payload.params.max_new_tokens.max(0) as usize;
        let remaining = max_new.saturating_sub(effective_generated);
        if remaining == 0 {
            return 0;
        }
        let has_spec = turn.payload.scheduled_speculation.is_some()
            && inner.has_scheduled_draft_owner(row.seq_id);
        let max_rows = if has_spec && tree_decode_step && inner.supports_metal_solo_verify_tree() {
            inner.solo_tree_max_nodes().max(row.num_tokens as usize)
        } else {
            row.num_tokens as usize
        };
        let cap = if has_spec {
            max_rows.saturating_sub(1).min(remaining.saturating_sub(1))
        } else {
            0
        };
        u32::try_from(cap.saturating_add(1)).unwrap_or(u32::MAX)
    } else if inner.scheduled_dflash_states.contains_key(&row.seq_id) {
        let active_block = u32::try_from(inner.active_draft_block_size().unwrap_or(0))
            .unwrap_or(0)
            .saturating_add(1);
        let max_rows = if tree_decode_step && inner.supports_metal_solo_verify_tree() {
            u32::try_from(inner.solo_tree_max_nodes())
                .unwrap_or(mlx_paged_attn::prefill_plan::VERIFY_TREE_ROWS)
                .max(active_block)
        } else {
            active_block
        };
        row.num_tokens.max(1).min(max_rows)
    } else {
        row.num_tokens.max(1)
    }
}

/// Governor `UnitSources` / `VictimSource` adapter over `MuseGlimmerInner` for synchronous
/// StateDisk prefix restoration under an active governor claim.
struct MuseAllocateUnits<'a> {
    inner: &'a mut MuseGlimmerInner,
    claimant: SeqId,
    kept: &'a [u32],
    protected_store: Option<EntryId>,
}

impl MuseAllocateUnits<'_> {
    fn idle_owner_units(&self, query: &VictimQuery) -> Vec<Victim> {
        let Some(rt) = self.inner.paged.as_ref() else {
            return Vec::new();
        };
        let full = rt.coordinator.full_adapter();
        let mut owners: Vec<SeqId> = full
            .live_seq_ids()
            .into_iter()
            .filter(|&seq| {
                seq != self.claimant
                    && seq != 0
                    && (rt.exclusive_turn_active || !rt.active_scheduled_seqs.contains(&seq))
            })
            .collect();
        if owners.is_empty() {
            return Vec::new();
        }
        if query.rights.certain_reuse != CertainReuse::All {
            let wanted = self
                .inner
                .memory_governor()
                .map(|g| g.wanted_chains(self.inner.memory_model()))
                .unwrap_or_default();
            owners.retain(|&seq_id| {
                !full
                    .request_tokens_for(seq_id)
                    .is_some_and(|toks| wanted.keeps(toks))
            });
        }
        let freed = if query.need.pages > 0 {
            full.releasable_blocks_of(&owners)
        } else {
            HashSet::new()
        };
        let mut units: Vec<Victim> = owners
            .into_iter()
            .map(|seq_id| {
                let pages = full.block_table_for(seq_id).map_or(0, |table| {
                    table
                        .blocks()
                        .iter()
                        .filter(|block| freed.contains(&block.block_id))
                        .count() as u32
                });
                let stamp = full.turn_end_stamp(seq_id).unwrap_or(0);
                Victim {
                    key: UnitKey::Owner(seq_id),
                    stamp,
                    bytes: 0,
                    pages,
                    stage: Stage::FreeNow,
                    later: false,
                }
            })
            .filter(|unit| unit.pages > 0)
            .collect();
        units.sort_by_key(|unit| unit.stamp);
        units
    }
}

impl VictimSource for MuseAllocateUnits<'_> {
    fn units(&self, query: &VictimQuery) -> Vec<Victim> {
        let owners = self.idle_owner_units(query);
        let mut units = self
            .inner
            .muse_victim_units(query, self.kept)
            .merge_into_units(owners);
        if let Some(protected) = self.protected_store {
            units.retain(|u| {
                !matches!(u.key, UnitKey::Store(id) | UnitKey::StoreChain(id) if id == protected)
            });
        }
        units
    }

    fn take(&mut self, query: &VictimQuery, victim: &Victim) -> LedgerTaken {
        if let UnitKey::Owner(owner_seq) = victim.key {
            let can_release = self.inner.paged.as_ref().is_some_and(|rt| {
                owner_seq != self.claimant
                    && owner_seq != 0
                    && (rt.exclusive_turn_active || !rt.active_scheduled_seqs.contains(&owner_seq))
            });
            if !can_release {
                return LedgerTaken::default();
            }
            let takeable_before = self
                .inner
                .paged
                .as_ref()
                .map_or(0, |rt| rt.coordinator.full_adapter().takeable_blocks());
            self.inner
                .release_idle_owner_preserving_active(owner_seq, self.claimant);
            let pages = self
                .inner
                .paged
                .as_ref()
                .map_or(0, |rt| rt.coordinator.full_adapter().takeable_blocks())
                .saturating_sub(takeable_before);
            return LedgerTaken {
                outcome: if pages > 0 {
                    FreeOutcome::Met
                } else {
                    FreeOutcome::Short
                },
                now_bytes: 0,
                later_bytes: 0,
                pages,
            };
        }
        self.inner.muse_take_victim(query, victim, self.kept)
    }
}

impl UnitSources for MuseAllocateUnits<'_> {
    fn sources(&mut self) -> Vec<&mut dyn VictimSource> {
        vec![self]
    }

    fn poll_landings(&mut self) {
        self.inner.tick_state_disk_inner(Tick::Poll, false);
    }
}

impl MuseGlimmerInner {
    /// Normalize and install per-sequence structural prefix breakpoints for `seq_id`.
    ///
    /// Floors each raw token offset to `block_size` (`(raw / bs) * bs`) and retains only
    /// strictly positive boundaries at or before the prompt's deepest complete block junction
    /// `((prompt_tokens - 1) / bs) * bs`.
    pub(crate) fn set_seq_prefix_breakpoints_inner(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        let bs = rt.coordinator.full_adapter().block_size().max(1);
        let junction = (prompt_tokens.saturating_sub(1) / bs) * bs;
        let mut normalized = BTreeSet::new();
        for &raw in breakpoints {
            let aligned = (raw / bs) * bs;
            if aligned > 0 && aligned <= junction {
                normalized.insert(aligned);
            }
        }
        if normalized.is_empty() {
            let remove_entry = rt
                .seq_extra_capture_boundaries
                .get_mut(&seq_id)
                .is_some_and(|entry| {
                    entry.structural.clear();
                    entry.is_empty()
                });
            if remove_entry {
                rt.seq_extra_capture_boundaries.remove(&seq_id);
            }
        } else {
            rt.seq_extra_capture_boundaries
                .entry(seq_id)
                .or_default()
                .structural = normalized;
        }
    }

    /// Merge rolling checkpoints, installed per-sequence structural & shared coalescing
    /// breakpoints, and the prompt junction strictly inside `(cached_prefix, prompt_tokens)`
    /// in ascending order.
    pub(crate) fn extra_prefill_breaks_for_seq(
        &self,
        seq_id: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> Vec<u32> {
        if let Some(rt) = self.paged.as_ref()
            && rt.uses_state_disk()
        {
            if !rt.seq_reuse_cache(seq_id) {
                return Vec::new();
            }
            let bs = rt.coordinator.full_adapter().block_size().max(1);
            let chunk_size = u32::try_from(rt.prefill_chunk_size)
                .unwrap_or(u32::MAX)
                .max(1);
            let structural: Vec<u32> = rt
                .seq_extra_capture_boundaries
                .get(&seq_id)
                .map(|extra| extra.structural.iter().copied().collect())
                .unwrap_or_default();
            let mut breaks = planned_muse_prefill_breaks_with_structural(
                prompt_tokens,
                cached_prefix,
                bs,
                chunk_size,
                &structural,
            );
            if let Some(extra) = rt.seq_extra_capture_boundaries.get(&seq_id) {
                for &b in extra {
                    if b > cached_prefix && b < prompt_tokens {
                        breaks.push(b);
                    }
                }
            }
            breaks.sort_unstable();
            breaks.dedup();
            return breaks;
        }
        self.cold_anchor_rungs()
    }

    /// Which physical cache layout a command needs before the model-neutral
    /// planner runs.
    ///
    /// - When 1.5 DFlash2 is loaded on paged KV: ALWAYS stays on the paged
    ///   multi-lane scheduled path (`false`).
    /// - When legacy 1.0 DFlash is loaded without `MLX_SCHEDULED_DFLASH=1` and
    ///   the command requests `enable_mtp == Some(true)`: uses flat lane (`true`).
    /// - Drafterless checkpoints on paged KV always stay on the paged lane (`false`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn requires_flat_lane(&self, command: &ChatCmd) -> bool {
        self.requires_flat_lane_inner(command)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn requires_flat_lane(&self, command: &ChatCmd) -> bool {
        self.requires_flat_lane_inner(command)
    }

    fn requires_flat_lane_inner(&self, command: &ChatCmd) -> bool {
        if self.paged.is_none() {
            return true;
        }
        if self.dflash2.is_some() {
            return false;
        }
        self.dflash.is_some()
            && !self.supports_scheduled_speculation()
            && chat_cmd_config(command).is_some_and(|config| config.enable_mtp == Some(true))
    }

    pub(crate) fn governor_now(&self) -> f64 {
        self.memory_registration
            .as_ref()
            .map_or_else(crate::engine::governor::governor, ModelGuard::governor)
            .now()
    }

    fn is_critical_pressure(&self) -> bool {
        self.memory_registration.as_ref().is_some_and(|reg| {
            reg.governor().snapshot().pressure == crate::engine::governor::host::Pressure::Critical
        })
    }

    fn active_governor_claim(&self) -> Option<(&'static Governor, ClaimRef<'static>, ClaimSpec)> {
        let guard = self.memory_registration.as_ref()?;
        let gov = guard.governor();
        let id = gov.scope_claim()?;
        let spec = gov.spec(id)?;
        Some((gov, ClaimRef { governor: gov, id }, spec))
    }

    pub(crate) fn draft_resident_bytes(&self) -> u64 {
        let window_bytes = self
            .paged
            .as_ref()
            .map_or(0, MusePagedRuntime::draft_windows_bytes);
        let parked_bytes = self
            .dflash2_turn_contexts
            .values()
            .fold(0u64, |sum, ctx| sum.saturating_add(ctx.buffer_bytes()));
        let active_bytes = self
            .scheduled_dflash_states
            .values()
            .fold(0u64, |sum, s| sum.saturating_add(s.context.buffer_bytes()));
        let prefetch_bytes = self.prefetched_multi_lane_tree.as_ref().map_or(
            0u64,
            super::scheduled_dflash::MusePrefetchedMultiLaneTree::bytes_held,
        );
        window_bytes
            .saturating_add(parked_bytes)
            .saturating_add(active_bytes)
            .saturating_add(prefetch_bytes)
    }

    fn release_idle_owner_preserving_active(&mut self, victim: SeqId, active_seq: SeqId) {
        let _ = self.release_paged_request(victim);
        if let Some(rt) = self.paged.as_mut() {
            rt.state_store.sync_marks(&rt.coordinator);
            self.active_paged_seq = active_seq;
            for gid in 0..rt.coordinator.groups().len() {
                if rt
                    .coordinator
                    .adapter(gid)
                    .is_ok_and(|a| a.live_seq_ids().contains(&active_seq))
                {
                    let _ = rt
                        .coordinator
                        .adapter_mut(gid)
                        .and_then(|a| a.activate_request(active_seq));
                }
            }
        }
    }

    fn try_reclaim_one_idle_swa_owner(&mut self, active_seq: SeqId) -> bool {
        let victim = self.paged.as_ref().and_then(|rt| {
            let swa = rt.coordinator.sliding_adapter()?;
            let full = rt.coordinator.full_adapter();
            swa.live_seq_ids()
                .into_iter()
                .filter(|&seq| {
                    seq != active_seq
                        && seq != 0
                        && (rt.exclusive_turn_active || !rt.active_scheduled_seqs.contains(&seq))
                })
                .map(|seq| (full.turn_end_stamp(seq).unwrap_or(0), seq))
                .min()
                .map(|(_, seq)| seq)
        });
        let Some(victim) = victim else {
            return false;
        };
        self.release_idle_owner_preserving_active(victim, active_seq);
        true
    }

    /// True when `target_seq`'s committed SWA frontier is stable and safe to prune
    /// (not mid-prefill, no open 1D/solo-tree/multi-lane-tree speculative verify).
    fn can_safely_prune_swa(&self, target_seq: SeqId) -> bool {
        !self.prefill_runs.contains_key(&target_seq)
            && !self
                .scheduled_dflash_states
                .get(&target_seq)
                .is_some_and(|s| s.has_open_verify())
            && !self
                .open_multi_lane_tree
                .as_ref()
                .is_some_and(|w| w.lanes.contains_key(&target_seq))
            && self.scheduled_dflash_verify.is_none()
    }

    /// Ensure Group 1 (SWA) has headroom for `needed_blocks` newly allocated physical
    /// SWA blocks for `seq_id` inside the caller's active Governor `Scope`.
    ///
    /// When free + evictable blocks `< needed_blocks`:
    /// 1. Prune `seq_id`'s own deferred expired SWA blocks if safe.
    /// 2. If still short, scan all safe live SWA peers, settle Group 1 pending writes
    ///    once, and prune their deferred expired SWA blocks.
    /// 3. If still short, grow Group 1 up to `max_total_blocks` and reclaim idle
    ///    non-active Group 1 owners (never active scheduled lanes or `0`).
    pub(crate) fn ensure_swa_headroom_for_blocks(&mut self, seq_id: SeqId, needed_blocks: u32) {
        if needed_blocks == 0 {
            return;
        }
        let swa_short = |inner: &Self| -> bool {
            inner.paged.as_ref().is_some_and(|rt| {
                let Some(swa) = rt.coordinator.sliding_adapter() else {
                    return false;
                };
                let Ok(tel) = swa.block_telemetry() else {
                    return false;
                };
                needed_blocks > tel.free_blocks.saturating_add(tel.evictable_blocks)
            })
        };

        // 1. Prune `seq_id`'s own deferred expired SWA blocks first when safe.
        if self.can_safely_prune_swa(seq_id) && swa_short(self) {
            let should_prune_self = self.paged.as_ref().is_some_and(|rt| {
                let Some(swa) = rt.coordinator.sliding_adapter() else {
                    return false;
                };
                swa.request_tokens_for(seq_id)
                    .is_some_and(|toks| self.has_prunable_sliding_blocks(seq_id, toks.len() as u32))
            });
            if should_prune_self && let Some(rt) = self.paged.as_mut() {
                let _ = rt.coordinator.prune_sliding_all(seq_id);
            }
        }

        // 2. If still short, prune deferred expired SWA blocks of all safe live peers
        //    after settling Group 1 pending writes once (without touching Group 0).
        if swa_short(self) {
            let allow_peer_prune = self
                .paged
                .as_ref()
                .is_some_and(|rt| rt.uses_state_disk() || self.cold_anchor_rungs().is_empty());
            if allow_peer_prune {
                let safe_peers: Vec<SeqId> = self.paged.as_ref().map_or_else(Vec::new, |rt| {
                    let Some(swa) = rt.coordinator.sliding_adapter() else {
                        return Vec::new();
                    };
                    swa.live_seq_ids()
                        .into_iter()
                        .filter(|&other| {
                            other != seq_id
                                && self.can_safely_prune_swa(other)
                                && swa.request_tokens_for(other).is_some_and(|toks| {
                                    self.has_prunable_sliding_blocks(other, toks.len() as u32)
                                })
                        })
                        .collect()
                });
                if !safe_peers.is_empty()
                    && let Some(rt) = self.paged.as_mut()
                {
                    let prev_active = rt
                        .coordinator
                        .sliding_adapter()
                        .and_then(|swa| swa.active_seq_id());
                    let eval_ok = rt
                        .coordinator
                        .sliding_adapter_mut()
                        .is_none_or(|swa| swa.eval_pending_pool_writes().is_ok());
                    if eval_ok {
                        for other in safe_peers {
                            let _ = rt.coordinator.prune_sliding_all(other);
                        }
                        if let Some(restore_seq) = prev_active
                            && let Some(swa) = rt.coordinator.sliding_adapter_mut()
                            && swa.block_table_for(restore_seq).is_some()
                        {
                            let _ = swa.activate_request(restore_seq);
                        }
                    }
                }
            }
        }

        // 3. Grow Group 1 up to `max_total_blocks` and reclaim idle non-active owners.
        loop {
            let needs_reclaim = self.paged.as_mut().is_some_and(|rt| {
                let _ = grow_swa_headroom_blocks(&mut rt.coordinator, needed_blocks);
                let Some(swa) = rt.coordinator.sliding_adapter() else {
                    return false;
                };
                let Ok(tel) = swa.block_telemetry() else {
                    return false;
                };
                let avail = tel.free_blocks.saturating_add(tel.evictable_blocks);
                if needed_blocks <= avail {
                    return false;
                }
                let held_by_seq = swa.releasable_blocks_of(&[seq_id]).len() as u32;
                let usable_max = tel.max_total_blocks.saturating_sub(1);
                held_by_seq.saturating_add(needed_blocks) <= usable_max
            });
            if !needs_reclaim || !self.try_reclaim_one_idle_swa_owner(seq_id) {
                break;
            }
        }
    }

    /// Grow Group 1 (SWA) inside the caller's active Governor `Scope` and, if still short,
    /// prune `seq_id`'s and safe live peers' deferred out-of-window SWA blocks first before
    /// growing or reclaiming idle non-active Group 1 SWA owners (never active scheduled
    /// lanes or `0`).
    pub(crate) fn ensure_swa_headroom_for_total(
        &mut self,
        seq_id: SeqId,
        target_total_tokens: u32,
    ) {
        let needed_blocks = self.paged.as_ref().map_or(0, |rt| {
            let Some(swa) = rt.coordinator.sliding_adapter() else {
                return 0;
            };
            let bs = swa.block_size();
            if bs == 0 {
                return 0;
            }
            let current_blocks = swa
                .block_table_for(seq_id)
                .map_or(0, |t| t.num_blocks() as u32);
            target_total_tokens
                .div_ceil(bs)
                .saturating_sub(current_blocks)
        });
        self.ensure_swa_headroom_for_blocks(seq_id, needed_blocks);
    }

    /// Reserve physical KV blocks for the entire `[start..end)` prefill slice across ALL
    /// KV groups (Group 0 Full + Group 1 SWA) upfront BEFORE executing sub-slice 0.
    ///
    /// If any group cannot reserve the full slice (even after Group 1 extent growth and
    /// idle-SWA-owner reclamation), releases all unrecorded tail blocks reserved on earlier
    /// groups and returns the `is_paged_allocation_blocked` error with zero KV cursor,
    /// SWA pruning, draft-context, or StateDisk mutations.
    fn reserve_prefill_slice_blocks(
        &mut self,
        seq_id: SeqId,
        start: usize,
        end: usize,
    ) -> Result<()> {
        let total_rows = u32::try_from(end.saturating_sub(start))
            .map_err(|_| Error::from_reason("Muse-Glimmer prefill slice length overflows u32"))?;
        let end_u32 = u32::try_from(end)
            .map_err(|_| Error::from_reason("Muse-Glimmer prefill end offset overflows u32"))?;
        if total_rows == 0 {
            return Ok(());
        }
        {
            let rt = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?;
            let current = rt
                .coordinator
                .request_token_count_all(seq_id)
                .map_err(Error::from_reason)?;
            if current as usize != start {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer prefill frontier mismatch for seq {seq_id}: KV at {current}, expected {start}"
                )));
            }
        }

        // Proactively grow Group 1 (SWA) and reclaim idle SWA owners before reserving.
        self.ensure_swa_headroom_for_total(seq_id, end_u32);

        loop {
            let attempt: std::result::Result<(), (usize, String)> = {
                let rt = self.paged.as_mut().ok_or_else(|| {
                    Error::from_reason("Muse-Glimmer paged runtime is unavailable")
                })?;
                let num_groups = rt.coordinator.groups().len();
                let mut prior_blocks = Vec::with_capacity(num_groups);
                for gid in 0..num_groups {
                    let count = rt
                        .coordinator
                        .adapter(gid)
                        .and_then(|a| {
                            a.block_table_for(seq_id)
                                .map(|table| table.num_blocks())
                                .ok_or_else(|| {
                                    format!(
                                        "Muse-Glimmer KV group {gid} has no block table for seq {seq_id}"
                                    )
                                })
                        })
                        .map_err(Error::from_reason)?;
                    prior_blocks.push(count);
                }

                let mut failed: Option<(usize, String)> = None;
                for gid in 0..num_groups {
                    let res = rt
                        .coordinator
                        .adapter_mut(gid)
                        .and_then(|a| a.reserve_rows_for(seq_id, total_rows));
                    if let Err(err) = res {
                        for prev_gid in (0..gid).rev() {
                            if let Ok(prev_adapter) = rt.coordinator.adapter_mut(prev_gid) {
                                let _ = prev_adapter.release_unrecorded_tail_blocks_for(
                                    seq_id,
                                    prior_blocks[prev_gid],
                                );
                            }
                        }
                        failed = Some((gid, err));
                        break;
                    }
                }
                match failed {
                    None => Ok(()),
                    Some(f) => Err(f),
                }
            };

            match attempt {
                Ok(()) => return Ok(()),
                Err((failed_gid, err)) => {
                    let is_sliding = self
                        .paged
                        .as_ref()
                        .is_some_and(|rt| failed_gid != rt.coordinator.full_group_id());
                    if is_sliding
                        && is_paged_allocation_blocked(&err)
                        && self.try_reclaim_one_idle_swa_owner(seq_id)
                    {
                        continue;
                    }
                    return Err(Error::from_reason(err));
                }
            }
        }
    }

    /// Release any pre-reserved tail blocks past `ceil(recorded_tokens / block_size)` across
    /// all KV groups (used on error cleanup if a sub-slice aborts before consuming its slice).
    fn release_unrecorded_prefill_tail_blocks(&mut self, seq_id: SeqId) {
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        let num_groups = rt.coordinator.groups().len();
        for gid in 0..num_groups {
            if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                let bs = adapter.block_size();
                if bs > 0
                    && let Some(recorded) = adapter.request_tokens_for(seq_id).map(<[u32]>::len)
                {
                    let min_blocks = (recorded as u32).div_ceil(bs) as usize;
                    let _ = adapter.release_unrecorded_tail_blocks_for(seq_id, min_blocks);
                }
            }
        }
    }

    /// Synchronous Gen-2 StateDisk prefix preparation (live continuation -> StateStore RAM/SSD hit -> cold).
    pub(crate) fn prepare_prefix_sync(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        is_preemption_replay: bool,
    ) -> Result<MusePrefixState> {
        let _ = self.abort_prefill_run(seq_id);
        self.set_active_paged_owner(seq_id);
        let total_budget = u32::try_from(tokens.len())
            .map_err(|_| Error::from_reason("Muse-Glimmer prompt length overflows u32"))?;
        {
            let rt = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
            let cap = rt.coordinator.full_adapter().max_capacity_tokens();
            if total_budget > cap {
                return Err(Error::from_reason(format!(
                    "context_length_exceeded: requested {total_budget} tokens, paged cache capacity is {cap} tokens"
                )));
            }
        }

        if reuse_cache {
            // 1. Live continuation on exact same sequence (zero copy!).
            let can_continue = self.paged.as_ref().is_some_and(|rt| {
                rt.live_seq_matches_cache_salt(seq_id, cache_salt)
                    && rt.coordinator.can_continue_strict_all(seq_id, tokens)
            });
            if can_continue {
                let boundary = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?
                    .coordinator
                    .continue_turn_all(seq_id, tokens, total_budget)
                    .map_err(Error::from_reason)? as usize;
                if let Some(rt) = self.paged.as_mut() {
                    rt.seq_reuse_cache.insert(seq_id, reuse_cache);
                    rt.seq_cache_salt.insert(seq_id, cache_salt);
                    rt.state_store.end_seq_use(seq_id);
                }
                return Ok(MusePrefixState {
                    effective_cached_prefix_len: boundary,
                    suffix_len: tokens.len().saturating_sub(boundary),
                    cache_salt,
                    reuse_cache,
                    match_source: if boundary > 0 { "warm_live" } else { "none" },
                });
            }

            // 2. Content-addressed Gen-2 StateStore hit (RAM or SSD StateDisk).
            let hit = self.paged.as_ref().and_then(|rt| {
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, tokens, cache_salt)
            });
            if let Some(hit) = hit
                && let Some((boundary, from_ssd)) = self.install_state_hit_sync(
                    seq_id,
                    tokens,
                    cache_salt,
                    hit,
                    is_preemption_replay,
                )?
            {
                if let Some(rt) = self.paged.as_mut() {
                    rt.seq_reuse_cache.insert(seq_id, reuse_cache);
                    rt.seq_cache_salt.insert(seq_id, cache_salt);
                }
                self.dflash2_turn_contexts.remove(&seq_id);
                self.scheduled_dflash_states.remove(&seq_id);
                return Ok(MusePrefixState {
                    effective_cached_prefix_len: boundary,
                    suffix_len: tokens.len().saturating_sub(boundary),
                    cache_salt,
                    reuse_cache,
                    match_source: if boundary == 0 {
                        "none"
                    } else if from_ssd {
                        "ssd_state"
                    } else {
                        "ram_state"
                    },
                });
            }
        }

        // 3. Cold start.
        self.dflash2_turn_contexts.remove(&seq_id);
        self.scheduled_dflash_states.remove(&seq_id);
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
        let saved_boundaries = rt.seq_extra_capture_boundaries.remove(&seq_id);
        rt.reset_sequence(seq_id).map_err(Error::from_reason)?;
        if let Some(boundaries) = saved_boundaries {
            rt.seq_extra_capture_boundaries.insert(seq_id, boundaries);
        }
        rt.seq_reuse_cache.insert(seq_id, reuse_cache);
        rt.seq_cache_salt.insert(seq_id, cache_salt);
        Ok(MusePrefixState {
            effective_cached_prefix_len: 0,
            suffix_len: tokens.len(),
            cache_salt,
            reuse_cache,
            match_source: "none",
        })
    }

    fn install_state_hit_sync(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
        hit: StoreHit,
        is_preemption_replay: bool,
    ) -> Result<Option<(usize, bool)>> {
        self.install_state_hit_with_anchor(
            seq_id,
            tokens,
            cache_salt,
            hit,
            is_preemption_replay,
            None,
        )
    }

    fn live_swa_blocks_for_depth(&self, depth: u32) -> Result<u32> {
        let rt = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
        let geometry = match rt.state_store.resolve_geometry() {
            Some(geom) => geom.clone(),
            None => MuseStateGeometry::from_coordinator_and_draft(
                &self.config,
                &rt.coordinator,
                self.dflash2.as_ref().map(|d| &d.config),
            )?,
        };
        Ok(geometry.live_swa_blocks(depth))
    }

    /// Ensure Group 1 (SWA) has at least `needed_swa` available physical blocks
    /// BEFORE touching Group 0 (Full attention) during state-hit installation.
    ///
    /// Releases `seq_id`'s stale Group 1 request first if it currently holds one
    /// (zero-work no-op for parked restores), prunes safe peers' deferred expired
    /// SWA blocks, grows Group 1, and reclaims idle owners. Returns a
    /// `is_paged_allocation_blocked` error if Group 1 still cannot fit `needed_swa`.
    fn check_or_ensure_swa_headroom_for_blocks(
        &mut self,
        seq_id: SeqId,
        needed_swa: u32,
    ) -> Result<()> {
        if needed_swa == 0 {
            return Ok(());
        }
        let seq_live = self.paged.as_ref().is_some_and(|rt| {
            rt.coordinator
                .sliding_adapter()
                .is_some_and(|swa| swa.block_table_for(seq_id).is_some())
        });
        if seq_live && let Some(rt) = self.paged.as_mut() {
            rt.state_store.end_seq_use(seq_id);
            let _ = rt.coordinator.release_request_all(seq_id);
        }
        self.ensure_swa_headroom_for_blocks(seq_id, needed_swa);
        let avail = self.paged.as_ref().map_or(0, |rt| {
            let Some(swa) = rt.coordinator.sliding_adapter() else {
                return u32::MAX;
            };
            swa.block_telemetry().ok().map_or(0, |tel| {
                tel.free_blocks.saturating_add(tel.evictable_blocks)
            })
        });
        if avail < needed_swa {
            return Err(Error::from_reason(format!(
                "restore_sliding_raw_blocks_flat_for could allocate only {avail} of {needed_swa} live blocks"
            )));
        }
        Ok(())
    }

    fn has_reclaimable_idle_swa_owner(&self, active_seq: SeqId) -> bool {
        self.paged.as_ref().is_some_and(|rt| {
            let Some(swa) = rt.coordinator.sliding_adapter() else {
                return false;
            };
            swa.live_seq_ids().into_iter().any(|seq| {
                seq != active_seq
                    && seq != 0
                    && (rt.exclusive_turn_active || !rt.active_scheduled_seqs.contains(&seq))
            })
        })
    }

    fn maybe_clear_swa_retry_backoff(&self, seq_id: SeqId, restore: &mut MuseRestore) {
        let Some(since) = restore.swa_wait_since else {
            restore.swa_retry_after = None;
            return;
        };
        let needed = restore.swa_needed_blocks;
        let has_headroom = needed == 0 || self.swa_has_free_headroom(needed);
        let timed_out =
            since.elapsed().as_secs_f64() >= crate::engine::governor::wait::RESOURCE_WAIT_SECONDS;
        let solo = !self
            .paged
            .as_ref()
            .is_some_and(|rt| rt.active_scheduled_seqs.iter().any(|&s| s != seq_id));
        if has_headroom || self.has_reclaimable_idle_swa_owner(seq_id) || timed_out || solo {
            restore.swa_retry_after = None;
        }
    }

    fn clear_swa_wait_state(restore: &mut MuseRestore) {
        restore.swa_wait_since = None;
        restore.swa_retry_after = None;
        restore.swa_needed_blocks = 0;
        restore.swa_deferred_rereads = 0;
    }

    fn swa_wait_deadline_expired(restore: &MuseRestore) -> bool {
        restore.swa_wait_since.is_some_and(|since| {
            since.elapsed().as_secs_f64() >= crate::engine::governor::wait::RESOURCE_WAIT_SECONDS
        })
    }

    fn install_state_hit_with_anchor(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
        hit: StoreHit,
        is_preemption_replay: bool,
        preloaded_anchor: Option<(EntryId, MuseStateAnchor)>,
    ) -> Result<Option<(usize, bool)>> {
        let depth = u32::try_from(hit.depth)
            .map_err(|_| Error::from_reason("Muse-Glimmer prefix depth overflows u32"))?;
        let total_budget = u32::try_from(tokens.len())
            .map_err(|_| Error::from_reason("Muse-Glimmer prompt length overflows u32"))?;

        // Defer `finalize_loaded_ssd_anchor` for preloaded off-thread SSD anchors until
        // Group 0 + Group 1 SWA installation succeeds so transient SWA retries never
        // double-count `ssd_hits` or mutate store tracking before landing.
        let (anchor, anchor_from_ssd, finalize_preloaded_ssd_anchor) =
            if let Some((pre_id, pre_anchor)) = preloaded_anchor
                && pre_id == hit.id
            {
                (pre_anchor, true, true)
            } else {
                let gov = self.memory_governor();
                let needs_ssd_decode = self
                    .paged
                    .as_ref()
                    .and_then(|rt| rt.state_store.store.get(hit.id))
                    .is_some_and(|e| e.ram().is_none());
                if needs_ssd_decode && self.is_critical_pressure() {
                    return Ok(None);
                }
                let anchor_opt = {
                    let rt = self
                        .paged
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
                    rt.state_store
                        .load_anchor_with_guard(&rt.coordinator, hit.id, || {
                            gov.is_some_and(|g| {
                                g.snapshot().pressure
                                    == crate::engine::governor::host::Pressure::Critical
                            })
                        })
                };
                let Some((anchor, from_ssd)) = anchor_opt else {
                    return Ok(None);
                };
                (anchor, from_ssd, false)
            };

        // Resolve SWA geometry and ensure Group 1 SWA has `live_swa_blocks(depth)` (<= 128)
        // available BEFORE touching Group 0 (Full attention), so transient SWA shortages
        // fail fast with zero Group 0 rebuild or prefix-cache eviction work.
        let geometry = {
            let rt = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
            match rt.state_store.resolve_geometry() {
                Some(geom) => geom.clone(),
                None => MuseStateGeometry::from_coordinator_and_draft(
                    &self.config,
                    &rt.coordinator,
                    self.dflash2.as_ref().map(|d| &d.config),
                )?,
            }
        };
        self.check_or_ensure_swa_headroom_for_blocks(seq_id, geometry.live_swa_blocks(depth))?;

        if let Some(rt) = self.paged.as_mut() {
            rt.state_store.end_seq_use(seq_id);
            let _ = rt.coordinator.release_request_all(seq_id);
            #[cfg(feature = "test-hooks")]
            {
                rt.state_hit_group0_attempts = rt.state_hit_group0_attempts.saturating_add(1);
            }
        }

        // Restore Group 0 (13 Full NoPE layers) at exact `depth`.
        let mut chain_hot_at_restore = true;
        let restored_global = if let Some((gov, claim, spec)) = self.active_governor_claim() {
            let refusal_policy = if spec.cls == ClaimClass::InService {
                Refusal::Waits
            } else {
                Refusal::Settled
            };
            let mut units = MuseAllocateUnits {
                inner: self,
                claimant: seq_id,
                kept: tokens,
                protected_store: Some(hit.id),
            };
            let allocation =
                governor_allocate(claim, spec, refusal_policy, false, &mut units, |units| {
                    let Some(rt) = units.inner.paged.as_mut() else {
                        return KvAdmission {
                            result: Err(Error::from_reason("Muse-Glimmer paged runtime missing")),
                            refusal: None,
                            failure: None,
                        };
                    };
                    let chain_hot = rt.state_store.chain_is_hot(&rt.coordinator, hit.id);
                    chain_hot_at_restore = chain_hot;
                    let full = rt.coordinator.full_adapter_mut();
                    full.clear_refusals();
                    if !chain_hot {
                        full.arm_state_restore(depth);
                    }
                    let bs = full.block_size().max(1) as usize;
                    let num_blocks = tokens.len().div_ceil(bs);
                    let empty_keys = vec![Vec::new(); num_blocks];
                    let prepared = full.prepare_turn_per_block_booking_hit_only(
                        seq_id,
                        tokens,
                        total_budget,
                        &empty_keys,
                        cache_salt,
                        false,
                        depth,
                    );
                    let refusal = full.take_block_refusal();
                    match prepared {
                        Ok(plan)
                            if plan.cached_prefix_len == depth && !plan.continued_live_prefix =>
                        {
                            KvAdmission {
                                result: Ok(Some(plan.cached_prefix_len)),
                                refusal: None,
                                failure: None,
                            }
                        }
                        Ok(_) => {
                            let _ = rt.coordinator.release_request_all(seq_id);
                            if refusal.is_some() {
                                KvAdmission {
                                    result: Err(Error::from_reason(
                                        "paged cache could not reserve blocks for state restore",
                                    )),
                                    refusal,
                                    failure: gov.failure(claim.id),
                                }
                            } else {
                                KvAdmission {
                                    result: Ok(None),
                                    refusal: None,
                                    failure: None,
                                }
                            }
                        }
                        Err(err) => {
                            let _ = rt.coordinator.release_request_all(seq_id);
                            let blocked = is_paged_allocation_blocked(&err) || refusal.is_some();
                            KvAdmission {
                                result: Err(Error::from_reason(err)),
                                refusal: blocked.then_some(refusal).flatten(),
                                failure: blocked.then(|| gov.failure(claim.id)).flatten(),
                            }
                        }
                    }
                });
            match allocation.admission.result {
                Ok(Some(matched)) => matched,
                Ok(None) | Err(_) => {
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt.coordinator.release_request_all(seq_id);
                    }
                    return Ok(None);
                }
            }
        } else {
            let rt = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
            let chain_hot = rt.state_store.chain_is_hot(&rt.coordinator, hit.id);
            chain_hot_at_restore = chain_hot;
            let full = rt.coordinator.full_adapter_mut();
            if !chain_hot {
                full.arm_state_restore(depth);
            }
            let bs = full.block_size().max(1) as usize;
            let num_blocks = tokens.len().div_ceil(bs);
            let empty_keys = vec![Vec::new(); num_blocks];
            match full.prepare_turn_per_block_booking_hit_only(
                seq_id,
                tokens,
                total_budget,
                &empty_keys,
                cache_salt,
                false,
                depth,
            ) {
                Ok(plan) if plan.cached_prefix_len == depth && !plan.continued_live_prefix => {
                    plan.cached_prefix_len
                }
                _ => {
                    let _ = rt.coordinator.release_request_all(seq_id);
                    return Ok(None);
                }
            }
        };

        if restored_global != depth {
            if let Some(rt) = self.paged.as_mut() {
                let _ = rt.coordinator.release_request_all(seq_id);
            }
            return Ok(None);
        }

        // Restore Group 1 (39 SWA-2048 layers) raw physical blocks using `geometry`
        // (headroom was already checked before Group 0; keep idle reclaim as defense-in-depth).
        let restore_swa_res = loop {
            let attempt = {
                let rt = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
                restore_muse_state_anchor(
                    &mut rt.coordinator,
                    seq_id,
                    tokens,
                    depth,
                    &geometry,
                    &anchor,
                )
            };
            match attempt {
                Ok(dw) => break Ok(dw),
                Err(err) if is_paged_allocation_blocked(&err.reason) => {
                    if self.try_reclaim_one_idle_swa_owner(seq_id) {
                        continue;
                    }
                    break Err(err);
                }
                Err(err) => break Err(err),
            }
        };

        let packed_dw = match restore_swa_res {
            Ok(dw) => dw,
            Err(err) => {
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt.coordinator.release_request_all(seq_id);
                }
                if is_paged_allocation_blocked(&err.reason) {
                    return Err(err);
                }
                tracing::warn!(
                    seq_id,
                    depth,
                    error = %err,
                    "Muse-Glimmer SWA anchor restore failed; falling back to cold"
                );
                return Ok(None);
            }
        };

        // Confirm the out-of-pool auxiliary half (Group 1 SWA raw blocks + optional DFlash2
        // draft window) is primed at `depth`, clearing the fail-closed `aux_prefix_unbacked`
        // latch set by Group 0 SSD restore.
        {
            let rt = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
            rt.coordinator
                .full_adapter_mut()
                .activate_request(seq_id)
                .map_err(Error::from_reason)?;
            rt.coordinator
                .full_adapter_mut()
                .confirm_aux_prefix_primed(depth)
                .map_err(Error::from_reason)?;
        }

        let suffix_len = tokens.len().saturating_sub(hit.depth);
        let now = self.governor_now();
        if let Some(rt) = self.paged.as_mut() {
            if finalize_preloaded_ssd_anchor {
                let _ = rt
                    .state_store
                    .finalize_loaded_ssd_anchor(hit.id, anchor, true);
            }
            rt.draft_windows.remove(&seq_id);
            rt.block_boundary_draft_window.remove(&seq_id);
            let mut complete_win = packed_dw.filter(|w| w.is_complete_for(depth));
            if let Some(ref packed) = complete_win {
                rt.block_boundary_draft_window.insert(
                    seq_id,
                    (
                        depth,
                        super::super::state_disk::BoundaryDraftWindow::from_packed(
                            depth,
                            packed.clone(),
                        ),
                    ),
                );
                if suffix_len < packed.slots as usize {
                    match packed.to_window() {
                        Ok(win) => {
                            rt.draft_windows.insert(seq_id, win);
                        }
                        Err(err) => {
                            tracing::warn!(
                                seq_id,
                                depth,
                                error = %err,
                                "Muse-Glimmer optional draft-window restore failed; continuing with target prefix"
                            );
                            rt.invalidate_draft_window(seq_id);
                            complete_win = None;
                        }
                    }
                }
            }
            rt.restored_draft_windows.insert(
                seq_id,
                super::RestoredDraftContext {
                    depth,
                    suffix_len,
                    window: complete_win,
                },
            );
            rt.state_store.note_state_hit(
                &rt.coordinator,
                seq_id,
                hit.id,
                is_preemption_replay,
                now,
            );
        }
        Ok(Some((hit.depth, anchor_from_ssd || !chain_hot_at_restore)))
    }

    fn start_or_park_blob_restore(
        &mut self,
        id: EntryId,
        depth: usize,
    ) -> (MuseBlobRestore, Option<ReadWait>, Option<f64>) {
        let gov = self.memory_governor();
        let start = self.paged.as_mut().and_then(|rt| {
            let store = &rt.state_store.store;
            let disk = rt.state_store.disk.as_mut()?;
            Some(disk.start_async_blob_read(store, id, gov))
        });
        match start {
            Some(BlobReadStart::Started { read_id, cancel }) => (
                MuseBlobRestore::Reading {
                    id,
                    depth,
                    read_id,
                    cancel,
                },
                None,
                None,
            ),
            Some(BlobReadStart::Busy) => {
                let read_wait = self
                    .paged
                    .as_ref()
                    .and_then(|rt| rt.state_store.disk.as_ref())
                    .map(|d| d.acquire_read_wait());
                let now = self.governor_now();
                (
                    MuseBlobRestore::WaitingForStaging { id, depth },
                    read_wait,
                    Some(now),
                )
            }
            Some(BlobReadStart::Unavailable) | None => (MuseBlobRestore::Failed, None, None),
        }
    }

    fn park_waiting_for_staging(
        &mut self,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        is_preemption_replay: bool,
    ) -> ScheduledPrefixAdmission<MusePrefixState, MuseRestore> {
        let hit_opt = self.paged.as_ref().and_then(|rt| {
            rt.state_store
                .lookup_deepest_restorable(&rt.coordinator, tokens, cache_salt)
        });
        let read_wait = self
            .paged
            .as_ref()
            .and_then(|rt| rt.state_store.disk.as_ref())
            .map(|d| d.acquire_read_wait());
        let now = self.governor_now();
        if let Some(rt) = self.paged.as_mut()
            && let Some(disk) = rt.state_store.disk.as_mut()
        {
            disk.counters.async_ssd_restores += 1;
        }
        let restore = if let Some(hit) = hit_opt {
            MuseRestore::blob_only(
                cache_salt,
                MuseBlobRestore::WaitingForStaging {
                    id: hit.id,
                    depth: hit.depth,
                },
                read_wait,
                Some(now),
                is_preemption_replay,
            )
        } else {
            MuseRestore::waiting_for_staging(cache_salt, read_wait, now, is_preemption_replay)
        };
        ScheduledPrefixAdmission::Waiting {
            provisional: MusePrefixState {
                effective_cached_prefix_len: 0,
                suffix_len: tokens.len(),
                cache_salt,
                reuse_cache,
                match_source: "none",
            },
            restore,
        }
    }

    fn needs_staging_wait_for_disk_hit(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> bool {
        reuse_cache
            && !self.is_critical_pressure()
            && self.paged.as_ref().is_some_and(|rt| {
                rt.uses_state_disk()
                    && rt
                        .state_store
                        .disk
                        .as_ref()
                        .is_some_and(|d| !d.staging_free())
                    && !(rt.live_seq_matches_cache_salt(seq_id, cache_salt)
                        && rt.coordinator.can_continue_strict_all(seq_id, tokens))
                    && rt
                        .state_store
                        .lookup_deepest_restorable(&rt.coordinator, tokens, cache_salt)
                        .and_then(|hit| rt.state_store.store.get(hit.id))
                        .is_some_and(|e| e.ram().is_none())
            })
    }

    fn prepare_scheduled_prefix_with_mode(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        is_preemption_replay: bool,
    ) -> Result<ScheduledPrefixAdmission<MusePrefixState, MuseRestore>> {
        if !self
            .paged
            .as_ref()
            .is_some_and(MusePagedRuntime::uses_state_disk)
        {
            // Legacy unit-test path (`maybe_tiny_inner`).
            let mut cached =
                self.prepare_paged_text_request(seq_id, tokens, cache_salt, reuse_cache)?;
            if cached >= tokens.len() as u32 {
                self.paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
                    .coordinator
                    .reset_scheduled_request(seq_id)
                    .map_err(Error::from_reason)?;
                cached = 0;
            }
            return Ok(ScheduledPrefixAdmission::Ready(MusePrefixState {
                effective_cached_prefix_len: cached as usize,
                suffix_len: tokens.len().saturating_sub(cached as usize),
                cache_salt,
                reuse_cache,
                match_source: if cached > 0 { "warm_live" } else { "none" },
            }));
        }

        let admission =
            if self.needs_staging_wait_for_disk_hit(seq_id, tokens, reuse_cache, cache_salt) {
                self.park_waiting_for_staging(tokens, reuse_cache, cache_salt, is_preemption_replay)
            } else {
                self.prepare_prefix_sync(
                    seq_id,
                    tokens,
                    reuse_cache,
                    cache_salt,
                    is_preemption_replay,
                )
                .map(ScheduledPrefixAdmission::Ready)?
            };
        if let Some(rt) = self.paged.as_mut() {
            rt.active_scheduled_seqs.insert(seq_id);
        }
        Ok(admission)
    }

    fn prepare_contended_prefix_impl(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> Result<ScheduledPrefixAdmission<MusePrefixState, MuseRestore>> {
        if !self
            .paged
            .as_ref()
            .is_some_and(MusePagedRuntime::uses_state_disk)
        {
            return self.prepare_scheduled_prefix_with_mode(
                seq_id,
                tokens,
                reuse_cache,
                cache_salt,
                false,
            );
        }

        let should_park = reuse_cache
            && self.paged.as_ref().is_some_and(|rt| {
                rt.state_store.disk.is_some()
                    && !(rt.live_seq_matches_cache_salt(seq_id, cache_salt)
                        && rt.coordinator.can_continue_strict_all(seq_id, tokens))
            });

        if should_park
            && let Some(hit) = self.paged.as_ref().and_then(|rt| {
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, tokens, cache_salt)
            })
        {
            let is_disk_only = self.paged.as_ref().is_some_and(|rt| {
                rt.state_store
                    .store
                    .get(hit.id)
                    .is_some_and(|e| e.ram().is_none())
            });
            if is_disk_only && self.is_critical_pressure() {
                let mut prefix =
                    self.prepare_prefix_sync(seq_id, tokens, false, cache_salt, false)?;
                prefix.reuse_cache = reuse_cache;
                if let Some(rt) = self.paged.as_mut() {
                    rt.seq_reuse_cache.insert(seq_id, reuse_cache);
                    rt.seq_cache_salt.insert(seq_id, cache_salt);
                }
                return Ok(ScheduledPrefixAdmission::Ready(prefix));
            }
            let chain_hot = self
                .paged
                .as_ref()
                .is_some_and(|rt| rt.state_store.chain_is_hot(&rt.coordinator, hit.id));
            if !chain_hot {
                let state_key = self.paged.as_ref().and_then(|rt| {
                    let disk = rt.state_store.disk.as_ref()?;
                    let entry = rt.state_store.store.get(hit.id)?;
                    disk.state_key(entry)
                });
                let start = self.paged.as_mut().and_then(|rt| {
                    start_global_chain_prefetch(
                        &mut rt.coordinator,
                        tokens,
                        hit.depth,
                        cache_salt,
                        state_key,
                    )
                });
                match start {
                    Some(ChainPrefetchStart::Started(prefetch)) => {
                        let (blob, read_wait, read_wait_since) = if is_disk_only {
                            self.start_or_park_blob_restore(hit.id, hit.depth)
                        } else {
                            (MuseBlobRestore::NotNeeded, None, None)
                        };
                        if let Some(rt) = self.paged.as_mut()
                            && let Some(disk) = rt.state_store.disk.as_mut()
                        {
                            disk.counters.async_ssd_restores += 1;
                        }
                        return Ok(ScheduledPrefixAdmission::Waiting {
                            provisional: MusePrefixState {
                                effective_cached_prefix_len: 0,
                                suffix_len: tokens.len(),
                                cache_salt,
                                reuse_cache,
                                match_source: "none",
                            },
                            restore: MuseRestore::reading_with_blob(
                                *prefetch,
                                cache_salt,
                                blob,
                                read_wait,
                                read_wait_since,
                            ),
                        });
                    }
                    Some(ChainPrefetchStart::Unavailable) => {
                        let mut prefix =
                            self.prepare_prefix_sync(seq_id, tokens, false, cache_salt, false)?;
                        prefix.reuse_cache = reuse_cache;
                        if let Some(rt) = self.paged.as_mut() {
                            rt.seq_reuse_cache.insert(seq_id, reuse_cache);
                            rt.seq_cache_salt.insert(seq_id, cache_salt);
                        }
                        return Ok(ScheduledPrefixAdmission::Ready(prefix));
                    }
                    Some(ChainPrefetchStart::Refused { blocks }) => {
                        if let Some(rt) = self.paged.as_ref() {
                            rt.coordinator.full_adapter().refuse_restore(seq_id, blocks);
                        }
                        return Err(Error::from_reason(format!(
                            "paged cache could not reserve {blocks} blocks for a disk restore"
                        )));
                    }
                    Some(ChainPrefetchStart::Hot) | None => {}
                }
            }

            // Even when Group 0's Global KV chain is already hot, a disk-only SWA + draft
            // state blob (~78 MiB) MUST be read off the model thread so active decode lanes
            // are never stalled by SSD tail latency.
            if is_disk_only {
                let (blob, read_wait, read_wait_since) =
                    self.start_or_park_blob_restore(hit.id, hit.depth);
                if matches!(
                    blob,
                    MuseBlobRestore::Reading { .. } | MuseBlobRestore::WaitingForStaging { .. }
                ) {
                    if let Some(rt) = self.paged.as_mut()
                        && let Some(disk) = rt.state_store.disk.as_mut()
                    {
                        disk.counters.async_ssd_restores += 1;
                    }
                    return Ok(ScheduledPrefixAdmission::Waiting {
                        provisional: MusePrefixState {
                            effective_cached_prefix_len: 0,
                            suffix_len: tokens.len(),
                            cache_salt,
                            reuse_cache,
                            match_source: "none",
                        },
                        restore: MuseRestore::blob_only(
                            cache_salt,
                            blob,
                            read_wait,
                            read_wait_since,
                            false,
                        ),
                    });
                }
            }
        }

        self.prepare_prefix_sync(seq_id, tokens, reuse_cache, cache_salt, false)
            .map(ScheduledPrefixAdmission::Ready)
    }

    fn cancel_restore_blob_read(&mut self, restore: &mut MuseRestore) {
        if let Some(read_id) = restore.cancel_blob_read()
            && let Some(rt) = self.paged.as_mut()
            && let Some(disk) = rt.state_store.disk.as_mut()
        {
            disk.cancel_blob_read(read_id);
        }
    }

    fn poll_blob_restore(&mut self, restore: &mut MuseRestore, tokens: &[u32]) -> Result<()> {
        if let Some(rt) = self.paged.as_mut()
            && let Some(disk) = rt.state_store.disk.as_mut()
        {
            let _ = disk.poll_async_blob_read();
        }
        if matches!(
            restore.phase,
            MuseRestorePhase::Lost | MuseRestorePhase::Cold
        ) {
            self.cancel_restore_blob_read(restore);
            restore.read_wait = None;
            return Ok(());
        }
        if self.is_critical_pressure() {
            self.cancel_restore_blob_read(restore);
            restore.read_wait = None;
            restore.phase = MuseRestorePhase::Cold;
            return Ok(());
        }

        // Advance an in-flight off-thread SWA + draft blob read.
        if let MuseBlobRestore::Reading {
            id, depth, read_id, ..
        } = restore.blob
        {
            let outcome = self.paged.as_mut().and_then(|rt| {
                rt.state_store
                    .disk
                    .as_mut()?
                    .take_completed_blob_read(read_id)
            });
            if let Some(anchor_opt) = outcome {
                restore.read_wait = None;
                restore.blob = match anchor_opt {
                    Some(anchor) => {
                        let lease = self
                            .paged
                            .as_ref()
                            .map(|rt| rt.state_store.track_ready_restore_blob(&anchor));
                        MuseBlobRestore::Ready {
                            id,
                            depth,
                            anchor,
                            lease,
                        }
                    }
                    None => MuseBlobRestore::Failed,
                };
            }
            return Ok(());
        }

        // Advance a parked staging-buffer wait: as soon as `staging` frees up, launch
        // the SWA + draft blob read off-thread instead of reading synchronously on land.
        let waiting_target = match restore.blob {
            MuseBlobRestore::WaitingForStaging { id, depth } => Some((id, depth)),
            MuseBlobRestore::NotNeeded
                if matches!(restore.phase, MuseRestorePhase::WaitingForStaging) =>
            {
                let salt = restore.cache_salt;
                self.paged.as_ref().and_then(|rt| {
                    rt.state_store
                        .lookup_deepest_restorable(&rt.coordinator, tokens, salt)
                        .map(|h| (h.id, h.depth))
                })
            }
            _ => None,
        };
        let Some((id, depth)) = waiting_target else {
            if matches!(restore.phase, MuseRestorePhase::WaitingForStaging) {
                restore.read_wait = None;
                restore.phase = MuseRestorePhase::StagingReady;
            }
            return Ok(());
        };

        if let Some(rt) = self.paged.as_mut()
            && rt
                .state_store
                .disk
                .as_ref()
                .is_some_and(|d| !d.staging_free())
        {
            let _ = rt.state_store.poll_offload(&rt.coordinator);
        }

        let still_disk_only = self.paged.as_ref().is_some_and(|rt| {
            rt.state_store
                .store
                .get(id)
                .is_some_and(|e| e.ram().is_none() && e.disk().is_some())
        });
        if !still_disk_only {
            restore.blob = MuseBlobRestore::NotNeeded;
            restore.read_wait = None;
            if matches!(restore.phase, MuseRestorePhase::WaitingForStaging) {
                restore.phase = MuseRestorePhase::StagingReady;
            }
            return Ok(());
        }

        let staging_free = self.paged.as_ref().is_some_and(|rt| {
            rt.state_store
                .disk
                .as_ref()
                .is_some_and(|d| d.staging_free())
        });
        if staging_free {
            let (blob, read_wait, read_wait_since) = self.start_or_park_blob_restore(id, depth);
            restore.blob = blob;
            restore.read_wait = read_wait;
            if let Some(since) = read_wait_since {
                restore.read_wait_since.get_or_insert(since);
            }
            if matches!(restore.phase, MuseRestorePhase::WaitingForStaging)
                && !matches!(restore.blob, MuseBlobRestore::WaitingForStaging { .. })
            {
                restore.phase = MuseRestorePhase::StagingReady;
            }
            return Ok(());
        }

        let now = self.memory_registration.as_ref().map_or_else(
            || restore.parked_at.elapsed().as_secs_f64(),
            |guard| guard.governor().now(),
        );
        let since = *restore.read_wait_since.get_or_insert(now);
        if now - since >= crate::engine::governor::wait::RESOURCE_WAIT_SECONDS {
            self.cancel_restore_blob_read(restore);
            restore.read_wait = None;
            restore.phase = MuseRestorePhase::Cold;
        } else if restore.read_wait.is_none() {
            restore.read_wait = self
                .paged
                .as_ref()
                .and_then(|rt| rt.state_store.disk.as_ref())
                .map(|d| d.acquire_read_wait());
        }
        Ok(())
    }

    fn cleanup_parked_restore_fallback(&mut self, seq_id: SeqId) {
        if let Some(rt) = self.paged.as_mut() {
            let _ = rt.coordinator.release_request_all(seq_id);
            rt.coordinator
                .full_adapter()
                .restore_block_refusal_for(seq_id, None);
            if let Some(swa) = rt.coordinator.sliding_adapter() {
                swa.restore_block_refusal_for(seq_id, None);
            }
            rt.state_store.end_seq_use(seq_id);
        }
    }

    /// Handle a transient Group 1 SWA / paged allocation block while landing a
    /// matched state restore:
    /// - If not under critical memory pressure, other active peers exist
    ///   (`active_scheduled_seqs` excluding `seq_id` is non-empty), and `swa_wait_since`
    ///   has not reached `RESOURCE_WAIT_SECONDS`:
    ///   - Retain an already-loaded SSD anchor in `MuseBlobRestore::Ready` ONLY when
    ///     its host-budgeted `RetainedRestoreLease` acquires the single bounded SWA-wait
    ///     slot (`MAX_RETAINED_SWA_WAIT_BLOBS = 1`, matching the single reserved staging
    ///     slot in `MemoryPlan`).
    ///   - If another SWA-blocked restore already holds that slot, drop the decoded
    ///     anchor immediately (releasing its host-budget charge) and record
    ///     `MuseBlobRestore::DeferredForSwa` so it only re-reads off-thread once SWA
    ///     headroom returns.
    ///   - Arm `swa_retry_after = Some(now + SWA_RESTORE_RETRY_BACKOFF)` so subsequent
    ///     passes do not burn prefix budget until SWA frees up or the backoff elapses.
    /// - Otherwise emit `tracing::warn!`, transition `restore.phase = MuseRestorePhase::Cold`,
    ///   and return `false` so the caller falls back to cold prefill.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn try_park_restore_for_swa_wait(
        &mut self,
        seq_id: SeqId,
        restore: &mut MuseRestore,
        saved_blob: Option<(
            EntryId,
            usize,
            MuseStateAnchor,
            Option<RetainedRestoreLease>,
        )>,
        deferred_target: Option<(EntryId, usize)>,
        depth: usize,
        needed_swa: u32,
        err: &Error,
    ) -> bool {
        self.cleanup_parked_restore_fallback(seq_id);
        let critical = self.is_critical_pressure();
        let has_other_active_peers = self
            .paged
            .as_ref()
            .is_some_and(|rt| rt.active_scheduled_seqs.iter().any(|&s| s != seq_id));
        let now = Instant::now();
        let waited_secs = restore
            .swa_wait_since
            .get_or_insert(now)
            .elapsed()
            .as_secs_f64();
        if !critical
            && has_other_active_peers
            && waited_secs < crate::engine::governor::wait::RESOURCE_WAIT_SECONDS
        {
            restore.swa_needed_blocks = needed_swa;
            restore.swa_retry_after = Some(now + SWA_RESTORE_RETRY_BACKOFF);
            if let Some((id, blob_depth, anchor, lease_opt)) = saved_blob {
                let mut lease = lease_opt.or_else(|| {
                    self.paged
                        .as_ref()
                        .map(|rt| rt.state_store.track_ready_restore_blob(&anchor))
                });
                let retained = lease
                    .as_mut()
                    .is_some_and(RetainedRestoreLease::try_claim_swa_wait_slot);
                if retained {
                    restore.blob = MuseBlobRestore::Ready {
                        id,
                        depth: blob_depth,
                        anchor,
                        lease,
                    };
                } else {
                    drop(anchor);
                    drop(lease);
                    restore.blob = MuseBlobRestore::DeferredForSwa {
                        id,
                        depth: blob_depth,
                    };
                }
            } else if let Some((id, blob_depth)) = deferred_target {
                restore.blob = MuseBlobRestore::DeferredForSwa {
                    id,
                    depth: blob_depth,
                };
            }
            return true;
        }
        tracing::warn!(
            seq_id,
            depth,
            critical,
            has_other_active_peers,
            waited_secs,
            error = %err,
            "Muse-Glimmer parked state restore falling back to cold prefill after SWA allocation block"
        );
        Self::clear_swa_wait_state(restore);
        restore.phase = MuseRestorePhase::Cold;
        false
    }

    fn land_parked_restore_impl(
        &mut self,
        seq_id: SeqId,
        restore: &mut MuseRestore,
        tokens: &[u32],
        is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<MusePrefixState>>> {
        let is_preemption_replay = is_preemption_replay || restore.is_preemption_replay;
        if restore.swa_wait_since.is_some() {
            self.maybe_clear_swa_retry_backoff(seq_id, restore);
        }
        if !restore.lands() {
            return Ok(None);
        }
        let landed_info = match &restore.phase {
            MuseRestorePhase::Reading(_) | MuseRestorePhase::WaitingForStaging => return Ok(None),
            MuseRestorePhase::Landed(prefetch) => Some((prefetch.depth(), prefetch.bytes_restored)),
            MuseRestorePhase::StagingReady | MuseRestorePhase::Lost | MuseRestorePhase::Cold => {
                None
            }
        };
        let salt = restore.cache_salt;
        let blob_failed = matches!(restore.blob, MuseBlobRestore::Failed);
        let deferred_swa_blob = restore.take_deferred_for_swa();
        let mut preloaded = restore.take_ready_blob();
        restore.read_wait = None;

        let mut bytes_restored = 0u64;
        let prefix = if let Some((depth, landed_bytes)) = landed_info {
            let hit = self.paged.as_ref().and_then(|rt| {
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, tokens, salt)
            });
            if let Some(hit) = hit
                && hit.depth == depth
            {
                let is_disk_only = self.paged.as_ref().is_some_and(|rt| {
                    rt.state_store
                        .store
                        .get(hit.id)
                        .is_some_and(|e| e.ram().is_none())
                });
                let saved_blob = if preloaded
                    .as_ref()
                    .is_some_and(|(id, _, _, _)| *id == hit.id)
                {
                    preloaded.take()
                } else {
                    None
                };
                let was_deferred_for_swa = deferred_swa_blob.is_some_and(|(id, _)| id == hit.id);

                // Check Group 1 SWA headroom BEFORE starting a deferred SSD re-read or
                // arming/rebuilding Group 0 so transient SWA shortages never thrash SSD
                // or burn prefix budget on Group 0 work.
                let hit_depth_u32 = u32::try_from(hit.depth).unwrap_or(u32::MAX);
                let needed_swa = self.live_swa_blocks_for_depth(hit_depth_u32)?;
                let swa_precheck = self.check_or_ensure_swa_headroom_for_blocks(seq_id, needed_swa);

                if let Err(err) = swa_precheck {
                    if is_paged_allocation_blocked(&err.reason) {
                        let deferred_target = is_disk_only.then_some((hit.id, hit.depth));
                        if self.try_park_restore_for_swa_wait(
                            seq_id,
                            restore,
                            saved_blob,
                            deferred_target,
                            hit.depth,
                            needed_swa,
                            &err,
                        ) {
                            return Ok(None);
                        }
                        let mut p = self.prepare_prefix_sync(
                            seq_id,
                            tokens,
                            false,
                            salt,
                            is_preemption_replay,
                        )?;
                        p.reuse_cache = true;
                        p
                    } else {
                        return Err(err);
                    }
                } else if is_disk_only && saved_blob.is_none() {
                    // If the anchor is disk-only and we do not have its off-thread decoded
                    // payload (evicted from RAM while `ChainPrefetch` ran, or deferred to
                    // honor the 1-slot SWA-wait cap), read it off-thread now that SWA fits —
                    // unless the single absolute `swa_wait_since` deadline already expired
                    // or we hit the deferred-reread cap.
                    let swa_deadline_expired = Self::swa_wait_deadline_expired(restore);
                    let can_deferred_reread = was_deferred_for_swa
                        && !swa_deadline_expired
                        && restore.swa_deferred_rereads < MAX_SWA_DEFERRED_REREADS;
                    if !blob_failed
                        && !self.is_critical_pressure()
                        && (can_deferred_reread || (!was_deferred_for_swa && !restore.retried))
                    {
                        let (blob, read_wait, read_wait_since) =
                            self.start_or_park_blob_restore(hit.id, hit.depth);
                        if matches!(
                            blob,
                            MuseBlobRestore::Reading { .. }
                                | MuseBlobRestore::WaitingForStaging { .. }
                        ) {
                            if was_deferred_for_swa {
                                restore.swa_deferred_rereads =
                                    restore.swa_deferred_rereads.saturating_add(1);
                                // Preserve the original `swa_wait_since` deadline across
                                // deferred rereads so SWA oscillations cannot extend waiting
                                // past `RESOURCE_WAIT_SECONDS`.
                                restore.swa_retry_after = None;
                                restore.swa_needed_blocks = 0;
                            } else {
                                restore.retried = true;
                                Self::clear_swa_wait_state(restore);
                            }
                            restore.blob = blob;
                            restore.read_wait = read_wait;
                            if let Some(since) = read_wait_since {
                                restore.read_wait_since.get_or_insert(since);
                            }
                            return Ok(None);
                        }
                    }
                    tracing::warn!(
                        seq_id,
                        depth = hit.depth,
                        blob_failed,
                        retried = restore.retried,
                        was_deferred_for_swa,
                        swa_deadline_expired,
                        swa_deferred_rereads = restore.swa_deferred_rereads,
                        critical = self.is_critical_pressure(),
                        "Muse-Glimmer parked landed restore could not load disk-only blob; falling back to cold prefill"
                    );
                    Self::clear_swa_wait_state(restore);
                    restore.phase = MuseRestorePhase::Cold;
                    let mut p = self.prepare_prefix_sync(
                        seq_id,
                        tokens,
                        false,
                        salt,
                        is_preemption_replay,
                    )?;
                    p.reuse_cache = true;
                    p
                } else {
                    if let MuseRestorePhase::Landed(ref prefetch) = restore.phase
                        && let Some(rt) = self.paged.as_mut()
                    {
                        rt.coordinator.full_adapter_mut().arm_landed_chain(prefetch);
                    }
                    let matching_preloaded = saved_blob
                        .as_ref()
                        .map(|(id, _, anchor, _)| (*id, anchor.clone()));
                    let res = self.install_state_hit_with_anchor(
                        seq_id,
                        tokens,
                        salt,
                        hit,
                        is_preemption_replay,
                        matching_preloaded,
                    );
                    if let Some(rt) = self.paged.as_mut() {
                        rt.coordinator.full_adapter_mut().disarm_landed_chain();
                    }
                    match res {
                        Ok(Some((matched, from_ssd))) => {
                            Self::clear_swa_wait_state(restore);
                            bytes_restored = landed_bytes;
                            self.dflash2_turn_contexts.remove(&seq_id);
                            self.scheduled_dflash_states.remove(&seq_id);
                            let via_ssd = from_ssd || landed_bytes > 0;
                            MusePrefixState {
                                effective_cached_prefix_len: matched,
                                suffix_len: tokens.len().saturating_sub(matched),
                                cache_salt: salt,
                                reuse_cache: true,
                                match_source: if matched == 0 {
                                    "none"
                                } else if via_ssd {
                                    "ssd_state"
                                } else {
                                    "ram_state"
                                },
                            }
                        }
                        Ok(None) => {
                            tracing::warn!(
                                seq_id,
                                depth = hit.depth,
                                "Muse-Glimmer parked landed restore failed to install matched hit; falling back to cold prefill"
                            );
                            Self::clear_swa_wait_state(restore);
                            restore.phase = MuseRestorePhase::Cold;
                            let mut p = self.prepare_prefix_sync(
                                seq_id,
                                tokens,
                                false,
                                salt,
                                is_preemption_replay,
                            )?;
                            p.reuse_cache = true;
                            p
                        }
                        Err(err) if is_paged_allocation_blocked(&err.reason) => {
                            let deferred_target = is_disk_only.then_some((hit.id, hit.depth));
                            if self.try_park_restore_for_swa_wait(
                                seq_id,
                                restore,
                                saved_blob,
                                deferred_target,
                                hit.depth,
                                needed_swa,
                                &err,
                            ) {
                                return Ok(None);
                            }
                            let mut p = self.prepare_prefix_sync(
                                seq_id,
                                tokens,
                                false,
                                salt,
                                is_preemption_replay,
                            )?;
                            p.reuse_cache = true;
                            p
                        }
                        Err(err) => return Err(err),
                    }
                }
            } else {
                // Depth changed while parked; avoid blocking the model thread on a fresh
                // disk-only state read — only install synchronously if the new hit is hot in RAM.
                let can_install_ram_hit = hit.as_ref().is_some_and(|h| {
                    self.paged.as_ref().is_some_and(|rt| {
                        rt.state_store.chain_is_hot(&rt.coordinator, h.id)
                            && rt
                                .state_store
                                .store
                                .get(h.id)
                                .is_some_and(|e| e.ram().is_some())
                    })
                });
                match self.prepare_prefix_sync(
                    seq_id,
                    tokens,
                    can_install_ram_hit,
                    salt,
                    is_preemption_replay,
                ) {
                    Ok(mut p) => {
                        Self::clear_swa_wait_state(restore);
                        p.reuse_cache = true;
                        p
                    }
                    Err(err) if is_paged_allocation_blocked(&err.reason) => {
                        let matched_depth = hit.as_ref().map_or(0, |h| h.depth);
                        let needed_swa = self
                            .live_swa_blocks_for_depth(
                                u32::try_from(matched_depth).unwrap_or(u32::MAX),
                            )
                            .unwrap_or(0);
                        if can_install_ram_hit
                            && self.try_park_restore_for_swa_wait(
                                seq_id,
                                restore,
                                None,
                                None,
                                matched_depth,
                                needed_swa,
                                &err,
                            )
                        {
                            return Ok(None);
                        }
                        if !can_install_ram_hit {
                            self.cleanup_parked_restore_fallback(seq_id);
                            tracing::warn!(
                                seq_id,
                                depth = matched_depth,
                                error = %err,
                                "Muse-Glimmer parked restore cold fallback hit paged allocation block"
                            );
                            Self::clear_swa_wait_state(restore);
                            restore.phase = MuseRestorePhase::Cold;
                        }
                        let mut p = self.prepare_prefix_sync(
                            seq_id,
                            tokens,
                            false,
                            salt,
                            is_preemption_replay,
                        )?;
                        p.reuse_cache = true;
                        p
                    }
                    Err(err) => return Err(err),
                }
            }
        } else if matches!(restore.phase, MuseRestorePhase::StagingReady) {
            let hit = self.paged.as_ref().and_then(|rt| {
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, tokens, salt)
            });
            if let Some(hit) = hit {
                let is_disk_only = self.paged.as_ref().is_some_and(|rt| {
                    rt.state_store
                        .store
                        .get(hit.id)
                        .is_some_and(|e| e.ram().is_none())
                });
                let chain_hot = self
                    .paged
                    .as_ref()
                    .is_some_and(|rt| rt.state_store.chain_is_hot(&rt.coordinator, hit.id));
                let saved_blob = if preloaded
                    .as_ref()
                    .is_some_and(|(id, _, _, _)| *id == hit.id)
                {
                    preloaded.take()
                } else {
                    None
                };
                let was_deferred_for_swa = deferred_swa_blob.is_some_and(|(id, _)| id == hit.id);

                // Check Group 1 SWA headroom BEFORE launching any deferred blob read,
                // Group 0 chain prefetch, or Group 0 prefix install.
                let hit_depth_u32 = u32::try_from(hit.depth).unwrap_or(u32::MAX);
                let needed_swa = self.live_swa_blocks_for_depth(hit_depth_u32)?;
                if let Err(err) = self.check_or_ensure_swa_headroom_for_blocks(seq_id, needed_swa) {
                    if is_paged_allocation_blocked(&err.reason) {
                        let deferred_target = is_disk_only.then_some((hit.id, hit.depth));
                        if self.try_park_restore_for_swa_wait(
                            seq_id,
                            restore,
                            saved_blob,
                            deferred_target,
                            hit.depth,
                            needed_swa,
                            &err,
                        ) {
                            return Ok(None);
                        }
                        let mut p = self.prepare_prefix_sync(
                            seq_id,
                            tokens,
                            false,
                            salt,
                            is_preemption_replay,
                        )?;
                        p.reuse_cache = true;
                        p
                    } else {
                        return Err(err);
                    }
                } else {
                    let mut can_install_hot = chain_hot;
                    if is_disk_only && self.is_critical_pressure() {
                        can_install_hot = false;
                        tracing::warn!(
                            seq_id,
                            depth = hit.depth,
                            "Muse-Glimmer parked staging restore falling back to cold under critical memory pressure"
                        );
                        Self::clear_swa_wait_state(restore);
                        restore.phase = MuseRestorePhase::Cold;
                    } else if !chain_hot
                        && !restore.retried
                        && !(was_deferred_for_swa
                            && (Self::swa_wait_deadline_expired(restore)
                                || restore.swa_deferred_rereads >= MAX_SWA_DEFERRED_REREADS))
                    {
                        let state_key = self.paged.as_ref().and_then(|rt| {
                            let disk = rt.state_store.disk.as_ref()?;
                            let entry = rt.state_store.store.get(hit.id)?;
                            disk.state_key(entry)
                        });
                        let start = self.paged.as_mut().and_then(|rt| {
                            start_global_chain_prefetch(
                                &mut rt.coordinator,
                                tokens,
                                hit.depth,
                                salt,
                                state_key,
                            )
                        });
                        match start {
                            Some(ChainPrefetchStart::Started(prefetch)) => {
                                restore.retried = true;
                                // Preserve any existing `swa_wait_since` deadline across
                                // retries; only clear backoff scheduling while reading.
                                restore.swa_retry_after = None;
                                restore.swa_needed_blocks = 0;
                                restore.phase = MuseRestorePhase::Reading(*prefetch);
                                if let Some((pre_id, pre_depth, pre_anchor, pre_lease)) = saved_blob
                                {
                                    restore.blob = MuseBlobRestore::Ready {
                                        id: pre_id,
                                        depth: pre_depth,
                                        anchor: pre_anchor,
                                        lease: pre_lease,
                                    };
                                } else if is_disk_only && !blob_failed {
                                    if was_deferred_for_swa {
                                        restore.swa_deferred_rereads =
                                            restore.swa_deferred_rereads.saturating_add(1);
                                    }
                                    let (blob, read_wait, read_wait_since) =
                                        self.start_or_park_blob_restore(hit.id, hit.depth);
                                    restore.blob = blob;
                                    restore.read_wait = read_wait;
                                    if let Some(since) = read_wait_since {
                                        restore.read_wait_since.get_or_insert(since);
                                    }
                                }
                                return Ok(None);
                            }
                            Some(ChainPrefetchStart::Hot) => {
                                can_install_hot = true;
                            }
                            Some(ChainPrefetchStart::Refused { .. })
                            | Some(ChainPrefetchStart::Unavailable)
                            | None => {
                                tracing::warn!(
                                    seq_id,
                                    depth = hit.depth,
                                    "Muse-Glimmer parked staging restore could not start Group 0 chain prefetch; falling back to cold prefill"
                                );
                                Self::clear_swa_wait_state(restore);
                                restore.phase = MuseRestorePhase::Cold;
                            }
                        }
                    }
                    if can_install_hot && is_disk_only && saved_blob.is_none() {
                        let swa_deadline_expired = Self::swa_wait_deadline_expired(restore);
                        let can_deferred_reread = was_deferred_for_swa
                            && !swa_deadline_expired
                            && restore.swa_deferred_rereads < MAX_SWA_DEFERRED_REREADS;
                        if !blob_failed
                            && !self.is_critical_pressure()
                            && (can_deferred_reread || (!was_deferred_for_swa && !restore.retried))
                        {
                            let (blob, read_wait, read_wait_since) =
                                self.start_or_park_blob_restore(hit.id, hit.depth);
                            if matches!(
                                blob,
                                MuseBlobRestore::Reading { .. }
                                    | MuseBlobRestore::WaitingForStaging { .. }
                            ) {
                                if was_deferred_for_swa {
                                    restore.swa_deferred_rereads =
                                        restore.swa_deferred_rereads.saturating_add(1);
                                    restore.swa_retry_after = None;
                                    restore.swa_needed_blocks = 0;
                                } else {
                                    restore.retried = true;
                                    Self::clear_swa_wait_state(restore);
                                }
                                restore.blob = blob;
                                restore.read_wait = read_wait;
                                if let Some(since) = read_wait_since {
                                    restore.read_wait_since.get_or_insert(since);
                                }
                                return Ok(None);
                            }
                        }
                        tracing::warn!(
                            seq_id,
                            depth = hit.depth,
                            blob_failed,
                            retried = restore.retried,
                            was_deferred_for_swa,
                            swa_deadline_expired,
                            swa_deferred_rereads = restore.swa_deferred_rereads,
                            critical = self.is_critical_pressure(),
                            "Muse-Glimmer parked staging restore could not load disk-only blob; falling back to cold prefill"
                        );
                        can_install_hot = false;
                        Self::clear_swa_wait_state(restore);
                        restore.phase = MuseRestorePhase::Cold;
                    }
                    if can_install_hot {
                        let matching_preloaded = saved_blob
                            .as_ref()
                            .map(|(id, _, anchor, _)| (*id, anchor.clone()));
                        match self.install_state_hit_with_anchor(
                            seq_id,
                            tokens,
                            salt,
                            hit,
                            is_preemption_replay,
                            matching_preloaded,
                        ) {
                            Ok(Some((matched, from_ssd))) => {
                                Self::clear_swa_wait_state(restore);
                                self.dflash2_turn_contexts.remove(&seq_id);
                                self.scheduled_dflash_states.remove(&seq_id);
                                MusePrefixState {
                                    effective_cached_prefix_len: matched,
                                    suffix_len: tokens.len().saturating_sub(matched),
                                    cache_salt: salt,
                                    reuse_cache: true,
                                    match_source: if matched == 0 {
                                        "none"
                                    } else if from_ssd {
                                        "ssd_state"
                                    } else {
                                        "ram_state"
                                    },
                                }
                            }
                            Ok(None) => {
                                tracing::warn!(
                                    seq_id,
                                    depth = hit.depth,
                                    "Muse-Glimmer parked staging restore failed to install matched hit; falling back to cold prefill"
                                );
                                Self::clear_swa_wait_state(restore);
                                restore.phase = MuseRestorePhase::Cold;
                                let mut p = self.prepare_prefix_sync(
                                    seq_id,
                                    tokens,
                                    false,
                                    salt,
                                    is_preemption_replay,
                                )?;
                                p.reuse_cache = true;
                                p
                            }
                            Err(err) if is_paged_allocation_blocked(&err.reason) => {
                                let deferred_target = is_disk_only.then_some((hit.id, hit.depth));
                                if self.try_park_restore_for_swa_wait(
                                    seq_id,
                                    restore,
                                    saved_blob,
                                    deferred_target,
                                    hit.depth,
                                    needed_swa,
                                    &err,
                                ) {
                                    return Ok(None);
                                }
                                let mut p = self.prepare_prefix_sync(
                                    seq_id,
                                    tokens,
                                    false,
                                    salt,
                                    is_preemption_replay,
                                )?;
                                p.reuse_cache = true;
                                p
                            }
                            Err(err) => return Err(err),
                        }
                    } else {
                        let mut p = self.prepare_prefix_sync(
                            seq_id,
                            tokens,
                            false,
                            salt,
                            is_preemption_replay,
                        )?;
                        p.reuse_cache = true;
                        p
                    }
                }
            } else {
                let mut p =
                    self.prepare_prefix_sync(seq_id, tokens, false, salt, is_preemption_replay)?;
                p.reuse_cache = true;
                p
            }
        } else {
            let mut p =
                self.prepare_prefix_sync(seq_id, tokens, false, salt, is_preemption_replay)?;
            p.reuse_cache = true;
            p
        };

        if let Some(rt) = self.paged.as_mut() {
            rt.seq_reuse_cache.insert(seq_id, true);
            rt.seq_cache_salt.insert(seq_id, salt);
        }
        let prompt_u32 = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        let cached_u32 = u32::try_from(prefix.effective_cached_prefix_len).unwrap_or(u32::MAX);
        let extra_prefill_breaks =
            HybridSchedulerBackend::extra_prefill_breaks_for(self, seq_id, prompt_u32, cached_u32);
        self.cancel_restore_blob_read(restore);
        Self::clear_swa_wait_state(restore);
        restore.phase = MuseRestorePhase::Cold;
        Ok(Some(ScheduledRestoreResult {
            prefix,
            bytes_restored,
            wait: restore.parked_at.elapsed(),
            materialized_blocks: 0,
            profiler_prefill_tokens: 0,
            extra_prefill_breaks,
        }))
    }

    fn muse_kept_lookups<'a>(
        kept: &'a [u32],
        wanted: &'a WantedChains,
        certain_reuse: CertainReuse,
    ) -> Vec<&'a [u32]> {
        let mut lookups = vec![&kept[..kept.len().saturating_sub(1)]];
        if certain_reuse != CertainReuse::All {
            lookups.extend(wanted.lookups());
        }
        lookups.retain(|lookup| !lookup.is_empty());
        lookups
    }

    fn muse_victim_units(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Write {
            None,
            ChainOwedRam,
            Needed,
            InFlight,
            Chain,
            UnwritableChain,
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Phase {
            Ahead,
            Merged,
            After,
            InUse(u8),
        }
        struct StateUnit {
            unit: Victim,
            mark: Option<u64>,
            kept: bool,
            wanted: bool,
            ordinary: bool,
            checkpoint: bool,
            write: Write,
            phase: Phase,
        }

        let mut runs = UnitRuns::default();
        let Some(rt) = self.paged.as_ref() else {
            return runs;
        };
        let full = rt.coordinator.full_adapter();
        let wanted = self
            .memory_governor()
            .map(|g| g.wanted_chains(self.memory_model()))
            .unwrap_or_default();
        let host_refused = query.need.host_refused;
        let pages_only = host_refused && query.need.pages > 0;
        let states_only = query.need.pages == 0;
        let keep_one = query.rights.reserves == Reserves::None;

        // 1. Free extents on Group 1 (SWA) + Group 0 (Full) and dead-leaf extents
        //    on Group 0 (when reclaiming bytes only).
        let mut extent = None;
        let mut dead_leaves = None;
        if !host_refused && query.need.bytes > 0 && query.need.pages == 0 {
            if !self.has_active_mid_step_state() {
                let swa_free_bytes = rt
                    .coordinator
                    .sliding_adapter()
                    .filter(|swa| !swa.growth_hold())
                    .map_or(0, |swa| swa.free_extent_bytes(keep_one));
                let full_free_bytes = if full.growth_hold() {
                    0
                } else {
                    full.free_extent_bytes(keep_one)
                };
                let free_bytes = swa_free_bytes.saturating_add(full_free_bytes);
                if free_bytes > 0 {
                    extent = Some(Victim {
                        key: UnitKey::Extent,
                        stamp: 0,
                        bytes: free_bytes,
                        pages: 0,
                        stage: Stage::FreeNow,
                        later: false,
                    });
                }
            }
            let lookups = Self::muse_kept_lookups(kept, &wanted, query.rights.certain_reuse);
            let cached_bytes = full.cached_extent_bytes(keep_one, &lookups);
            if cached_bytes > 0 {
                dead_leaves = Some(Victim {
                    key: UnitKey::DeadLeaves,
                    stamp: 0,
                    bytes: cached_bytes,
                    pages: 0,
                    stage: Stage::FreeNow,
                    later: false,
                });
            }
        }

        // 1b. Parked idle DFlash2 contexts.
        let mut parked_free: Vec<(u64, SeqId, u64)> = Vec::new();
        let mut parked_unbacked: Vec<(u64, SeqId, u64)> = Vec::new();
        if query.need.bytes > 0 && !pages_only && !self.dflash2_turn_contexts.is_empty() {
            for (&seq_id, ctx) in &self.dflash2_turn_contexts {
                if self.scheduled_dflash_states.contains_key(&seq_id) {
                    continue;
                }
                let bytes = ctx.mlx_buffer_bytes();
                if bytes == 0 {
                    continue;
                }
                let stamp = full.turn_end_stamp(seq_id).unwrap_or(0);
                let frontier = full
                    .current_token_count_for(seq_id)
                    .unwrap_or_else(|| u32::try_from(ctx.committed_len()).unwrap_or(0));
                let has_covering_window = rt
                    .draft_windows
                    .get(&seq_id)
                    .is_some_and(|w| self.draft_window_covers_position(w, frontier));
                if has_covering_window {
                    parked_free.push((stamp, seq_id, bytes));
                } else {
                    parked_unbacked.push((stamp, seq_id, bytes));
                }
            }
            parked_free.sort_by_key(|&(stamp, seq_id, _)| (stamp, seq_id));
            parked_unbacked.sort_by_key(|&(stamp, seq_id, _)| (stamp, seq_id));
        }

        // 2. Stored hybrid states in `MuseStateStore`.
        let store = &rt.state_store.store;
        let disk_opt = rt.state_store.disk.as_ref();
        let disk_writable = disk_opt.is_some_and(|d| d.writable());
        let kept_prefix = &kept[..kept.len().saturating_sub(1)];
        let state_bytes = |bytes: u64| if pages_only { 0 } else { bytes };

        let mut all: Vec<StateUnit> = Vec::new();
        for entry in store.entries() {
            let in_use = store.in_use(entry.mark());
            let checkpoint = entry.checkpoint() && !in_use;
            let (write, bytes, marks) = match (entry.ram(), entry.disk()) {
                (None, Some(c)) if c.chain_owed => {
                    let w = if disk_writable {
                        Write::Chain
                    } else {
                        Write::UnwritableChain
                    };
                    (w, 0, true)
                }
                (None, _) => continue,
                (Some(_), Some(c)) if c.landed => {
                    let durable =
                        !c.chain_owed && disk_opt.is_some_and(|d| d.entry_disk_restorable(entry));
                    if durable || !disk_writable || entry.checkpoint() {
                        (Write::None, entry.state_bytes(), true)
                    } else {
                        (Write::ChainOwedRam, entry.state_bytes(), true)
                    }
                }
                (Some(_), Some(_)) => (Write::InFlight, entry.state_bytes(), false),
                (Some(_), None)
                    if disk_opt.is_some_and(|d| d.engine.reclaim_writes(store, entry.id())) =>
                {
                    (Write::Needed, entry.state_bytes(), true)
                }
                (Some(_), None) => (Write::None, entry.state_bytes(), true),
            };
            let key = if matches!(write, Write::Chain | Write::UnwritableChain) {
                UnitKey::StoreChain(entry.id())
            } else {
                UnitKey::Store(entry.id())
            };
            let is_kept = !entry.tokens().is_empty() && kept_prefix.starts_with(entry.tokens());
            all.push(StateUnit {
                unit: Victim {
                    key,
                    stamp: entry.last_used(),
                    bytes: state_bytes(bytes),
                    pages: 0,
                    stage: if in_use { Stage::InUse } else { Stage::FreeNow },
                    later: false,
                },
                mark: marks.then(|| entry.mark()),
                kept: is_kept,
                wanted: wanted.keeps(entry.tokens()),
                ordinary: !entry.checkpoint(),
                checkpoint,
                write,
                phase: Phase::Merged,
            });
        }

        let resume_point = {
            let newest = |ordinary: bool| {
                all.iter()
                    .filter(|s| s.ordinary == ordinary && s.unit.stage != Stage::InUse)
                    .max_by_key(|s| s.unit.stamp)
                    .map(|s| s.unit.key.clone())
            };
            newest(true).or_else(|| newest(false))
        };
        let has_in_flight = all.iter().any(|s| s.write == Write::InFlight);
        let reuse = query.rights.certain_reuse;
        let mut states: Vec<StateUnit> = all
            .into_iter()
            .filter(|state| {
                !state.kept
                    && (reuse == CertainReuse::All || !state.wanted)
                    && (reuse != CertainReuse::None
                        || resume_point.as_ref() != Some(&state.unit.key))
                    && !(pages_only && state.checkpoint)
            })
            .collect();

        states.sort_by_key(|state| state.unit.stamp);
        let busy = has_in_flight || disk_opt.is_some_and(|d| d.writing() || d.has_read_waiters());
        let staged = (!busy)
            .then(|| {
                let writes = |in_use: bool, checkpoint: Option<bool>| {
                    states.iter().position(|state| {
                        state.write == Write::Needed
                            && (state.unit.stage == Stage::InUse) == in_use
                            && checkpoint.is_none_or(|cp| state.checkpoint == cp)
                    })
                };
                writes(false, Some(true))
                    .or_else(|| writes(false, Some(false)))
                    .or_else(|| query.rights.in_use.then(|| writes(true, None)).flatten())
            })
            .flatten();

        for (index, state) in states.iter_mut().enumerate() {
            match state.write {
                Write::UnwritableChain => {
                    state.unit.stage = Stage::FreeNow;
                    state.unit.later = false;
                    state.phase = Phase::Ahead;
                }
                Write::Chain => {
                    if state.unit.stage != Stage::InUse {
                        state.unit.stage = Stage::NeedsWrite;
                    }
                    state.unit.later = true;
                    state.phase = Phase::After;
                }
                Write::None | Write::ChainOwedRam | Write::Needed | Write::InFlight => {
                    let later = match state.write {
                        Write::None | Write::ChainOwedRam => false,
                        Write::Needed => staged != Some(index),
                        Write::InFlight => true,
                        Write::Chain | Write::UnwritableChain => unreachable!(),
                    };
                    if state.write != Write::None && state.unit.stage != Stage::InUse {
                        state.unit.stage = Stage::NeedsWrite;
                    }
                    state.unit.later = later;
                    state.phase = match (state.unit.stage, state.write) {
                        (Stage::InUse, Write::None) => Phase::InUse(0),
                        (Stage::InUse, _) if !state.unit.later => Phase::InUse(1),
                        (Stage::InUse, _) => Phase::InUse(2),
                        _ if state.checkpoint => Phase::Ahead,
                        _ => Phase::Merged,
                    };
                }
            }
        }

        let mut listed: Vec<(Victim, Option<u64>, Phase)> = Vec::new();
        listed.extend(extent.map(|u| (u, None, Phase::Ahead)));
        listed.extend(
            states
                .iter()
                .filter(|s| s.phase == Phase::Ahead)
                .map(|s| (s.unit.clone(), s.mark, Phase::Ahead)),
        );
        listed.extend(dead_leaves.map(|u| (u, None, Phase::Ahead)));
        listed.extend(parked_free.into_iter().map(|(stamp, seq_id, bytes)| {
            (
                Victim {
                    key: UnitKey::DraftContext(seq_id),
                    stamp,
                    bytes,
                    pages: 0,
                    stage: Stage::FreeNow,
                    later: false,
                },
                None,
                Phase::Ahead,
            )
        }));
        listed.extend(
            states
                .iter()
                .filter(|s| s.phase == Phase::Merged)
                .map(|s| (s.unit.clone(), s.mark, Phase::Merged)),
        );
        listed.extend(parked_unbacked.into_iter().map(|(stamp, seq_id, bytes)| {
            (
                Victim {
                    key: UnitKey::DraftContext(seq_id),
                    stamp,
                    bytes,
                    pages: 0,
                    stage: Stage::NeedsWrite,
                    later: false,
                },
                None,
                Phase::Merged,
            )
        }));
        listed.extend(
            states
                .iter()
                .filter(|s| s.phase == Phase::After)
                .map(|s| (s.unit.clone(), s.mark, Phase::After)),
        );
        for group in 0..3 {
            listed.extend(
                states
                    .iter()
                    .filter(|s| s.phase == Phase::InUse(group))
                    .map(|s| (s.unit.clone(), s.mark, Phase::After)),
            );
        }
        listed.retain(|(unit, mark, _)| unit.bytes > 0 || unit.pages > 0 || mark.is_some());
        listed.sort_by_key(|(unit, _, _)| (unit.stage, unit.later));

        if !states_only {
            let marked: Vec<usize> = (0..listed.len())
                .filter(|&idx| listed[idx].1.is_some())
                .collect();
            let marks: Vec<u64> = marked.iter().filter_map(|&idx| listed[idx].1).collect();
            for (idx, pages) in marked.into_iter().zip(full.freed_by_marks(&marks)) {
                listed[idx].0.pages = pages;
            }
        }

        for (unit, _, phase) in listed {
            if unit.bytes == 0 && unit.pages == 0 {
                continue;
            }
            match phase {
                Phase::Ahead => runs.ahead.push(unit),
                Phase::Merged => runs.merged.push(unit),
                Phase::After | Phase::InUse(_) => runs.after.push(unit),
            }
        }
        runs
    }

    fn muse_take_victim(
        &mut self,
        query: &VictimQuery,
        victim: &Victim,
        kept: &[u32],
    ) -> LedgerTaken {
        if let UnitKey::DraftContext(seq_id) = victim.key {
            if self.paged.is_none()
                || query.need.bytes == 0
                || (query.need.host_refused && query.need.pages > 0)
                || self.scheduled_dflash_states.contains_key(&seq_id)
            {
                return LedgerTaken::default();
            }
            if crate::array::memory::synchronize_checked("muse_take_victim").is_err() {
                return LedgerTaken::default();
            }
            let active_before = crate::array::memory::active_memory_bytes();
            let Some(ctx) = self.dflash2_turn_contexts.remove(&seq_id) else {
                return LedgerTaken::default();
            };
            drop(ctx);
            let freed = active_before.saturating_sub(crate::array::memory::active_memory_bytes());
            return LedgerTaken {
                outcome: if freed > 0 {
                    FreeOutcome::Met
                } else {
                    FreeOutcome::Short
                },
                now_bytes: freed,
                later_bytes: 0,
                pages: 0,
            };
        }

        let wanted = self
            .memory_governor()
            .map(|g| g.wanted_chains(self.memory_model()))
            .unwrap_or_default();
        let mid_step_active = self.has_active_mid_step_state();
        let Some(rt) = self.paged.as_mut() else {
            return LedgerTaken::default();
        };
        let keep_one = query.rights.reserves == Reserves::None;
        match victim.key {
            UnitKey::Extent => {
                if query.need.pages > 0
                    || query.need.bytes == 0
                    || query.need.host_refused
                    || mid_step_active
                {
                    return LedgerTaken::default();
                }
                let swa_freed = rt
                    .coordinator
                    .sliding_adapter_mut()
                    .filter(|swa| !swa.growth_hold())
                    .map_or(0, |swa| swa.release_free_extents(victim.bytes, keep_one));
                let remaining = victim.bytes.saturating_sub(swa_freed);
                let full_freed = if remaining > 0 {
                    let full = rt.coordinator.full_adapter_mut();
                    if full.growth_hold() {
                        0
                    } else {
                        full.release_free_extents(remaining, keep_one)
                    }
                } else {
                    0
                };
                let pool_bytes = swa_freed.saturating_add(full_freed);
                if pool_bytes > 0 {
                    LedgerTaken {
                        outcome: FreeOutcome::Met,
                        now_bytes: pool_bytes,
                        later_bytes: 0,
                        pages: 0,
                    }
                } else {
                    LedgerTaken::default()
                }
            }
            UnitKey::DeadLeaves => {
                if query.need.pages > 0 {
                    return LedgerTaken::default();
                }
                let lookups = Self::muse_kept_lookups(kept, &wanted, query.rights.certain_reuse);
                let pool_bytes = rt
                    .coordinator
                    .full_adapter_mut()
                    .release_cached_extent(keep_one, &lookups);
                if pool_bytes > 0 {
                    LedgerTaken {
                        outcome: FreeOutcome::Met,
                        now_bytes: pool_bytes,
                        later_bytes: 0,
                        pages: 0,
                    }
                } else {
                    LedgerTaken::default()
                }
            }
            UnitKey::Store(id) => {
                let active_before = crate::array::memory::active_memory_bytes();
                let takeable_before = rt.coordinator.full_adapter().takeable_blocks();
                let host_before = rt.state_store.host_resident_bytes();
                let (had_ram, exclusive_ram, lineage) = match rt.state_store.store.get(id) {
                    Some(entry) => {
                        let ram_bytes = entry.ram().map_or(0, StateBytes::state_bytes);
                        let exclusive_ram =
                            entry.ram().map_or(0, MuseStateAnchor::exclusive_ram_bytes);
                        let lineage = entry.state_bytes().saturating_sub(ram_bytes);
                        (entry.ram().is_some(), exclusive_ram, lineage)
                    }
                    None => (false, 0, 0),
                };
                match rt.state_store.reclaim_entry_with_options(
                    &rt.coordinator,
                    id,
                    query.rights.waits_for_writes,
                    query.need.pages > 0,
                ) {
                    ReclaimOutcome::RamDropped | ReclaimOutcome::Spilled => {
                        let pages = rt
                            .coordinator
                            .full_adapter()
                            .takeable_blocks()
                            .saturating_sub(takeable_before);
                        let active_freed = active_before
                            .saturating_sub(crate::array::memory::active_memory_bytes());
                        let host_freed =
                            host_before.saturating_sub(rt.state_store.host_resident_bytes());
                        let now_bytes = if had_ram {
                            exclusive_ram.min(host_freed).saturating_add(active_freed)
                        } else {
                            0
                        };
                        LedgerTaken {
                            outcome: if now_bytes > 0 || pages > 0 {
                                FreeOutcome::Met
                            } else {
                                FreeOutcome::Short
                            },
                            now_bytes,
                            later_bytes: 0,
                            pages,
                        }
                    }
                    ReclaimOutcome::Erased => {
                        let erased = rt.state_store.store.get(id).is_none();
                        let pages = rt
                            .coordinator
                            .full_adapter()
                            .takeable_blocks()
                            .saturating_sub(takeable_before);
                        let active_freed = active_before
                            .saturating_sub(crate::array::memory::active_memory_bytes());
                        let host_freed =
                            host_before.saturating_sub(rt.state_store.host_resident_bytes());
                        let now_bytes = if had_ram && erased {
                            exclusive_ram
                                .saturating_add(lineage)
                                .min(host_freed)
                                .saturating_add(active_freed)
                        } else {
                            0
                        };
                        LedgerTaken {
                            outcome: if now_bytes > 0 || pages > 0 {
                                FreeOutcome::Met
                            } else {
                                FreeOutcome::Short
                            },
                            now_bytes,
                            later_bytes: 0,
                            pages,
                        }
                    }
                    ReclaimOutcome::Pending => {
                        if query.need.pages > 0 {
                            rt.state_store.tick(
                                &rt.coordinator,
                                Tick::Wait {
                                    deadline: Instant::now(),
                                },
                            );
                            let pages = rt
                                .coordinator
                                .full_adapter()
                                .takeable_blocks()
                                .saturating_sub(takeable_before);
                            let ram_gone = had_ram
                                && rt
                                    .state_store
                                    .store
                                    .get(id)
                                    .is_none_or(|e| e.ram().is_none());
                            if pages > 0 || ram_gone {
                                let active_freed = active_before
                                    .saturating_sub(crate::array::memory::active_memory_bytes());
                                let host_freed = host_before
                                    .saturating_sub(rt.state_store.host_resident_bytes());
                                let erased = rt.state_store.store.get(id).is_none();
                                let expected = if erased {
                                    exclusive_ram.saturating_add(lineage)
                                } else {
                                    exclusive_ram
                                };
                                let now_bytes = if ram_gone {
                                    expected.min(host_freed).saturating_add(active_freed)
                                } else {
                                    0
                                };
                                return LedgerTaken {
                                    outcome: if now_bytes > 0 || pages > 0 {
                                        FreeOutcome::Met
                                    } else {
                                        FreeOutcome::Short
                                    },
                                    now_bytes,
                                    later_bytes: 0,
                                    pages,
                                };
                            }
                        }
                        LedgerTaken {
                            outcome: FreeOutcome::Pending,
                            now_bytes: 0,
                            later_bytes: 0,
                            pages: 0,
                        }
                    }
                }
            }
            UnitKey::StoreChain(id) => {
                let takeable_before = rt.coordinator.full_adapter().takeable_blocks();
                let _ = id;
                rt.state_store.tick(
                    &rt.coordinator,
                    Tick::Wait {
                        deadline: Instant::now(),
                    },
                );
                let pages = rt
                    .coordinator
                    .full_adapter()
                    .takeable_blocks()
                    .saturating_sub(takeable_before);
                let disk_writable = rt.state_store.disk.as_ref().is_some_and(|d| d.writable());
                LedgerTaken {
                    outcome: if pages > 0 {
                        FreeOutcome::Met
                    } else if disk_writable {
                        FreeOutcome::Pending
                    } else {
                        FreeOutcome::Short
                    },
                    now_bytes: 0,
                    later_bytes: 0,
                    pages,
                }
            }
            _ => LedgerTaken::default(),
        }
    }

    fn muse_write_behind_demanded(&self, demand_bytes: u64) -> bool {
        let mut covered = self
            .paged
            .as_ref()
            .and_then(|rt| {
                rt.state_store
                    .disk
                    .as_ref()
                    .map(|d| d.engine.copying_ahead_bytes(&rt.state_store.store))
            })
            .unwrap_or(0);
        if covered >= demand_bytes {
            return false;
        }
        let query = VictimQuery {
            rights: TakeRights {
                units: true,
                ..TakeRights::default()
            },
            need: Need {
                bytes: demand_bytes,
                ..Need::default()
            },
        };
        for unit in self.muse_victim_units(&query, &[]).into_units() {
            if unit.later || matches!(unit.stage, Stage::Rebuild | Stage::InUse) {
                continue;
            }
            covered = covered.saturating_add(unit.bytes);
            if covered >= demand_bytes {
                return false;
            }
        }
        true
    }

    /// Best-effort recovery of quarantined paged KV blocks at a clean scheduler
    /// boundary (before admission / pool growth). Zero overhead when no KV
    /// group holds quarantined blocks.
    pub(crate) fn maybe_recover_quarantined_kv_blocks(&mut self) {
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        if !rt.coordinator.has_quarantined_blocks_any() {
            return;
        }
        match rt.coordinator.try_recover_quarantined_blocks_all() {
            Ok(freed) if freed > 0 => {
                tracing::info!(
                    freed,
                    "Muse-Glimmer scheduler recovered quarantined paged KV blocks after GPU stream drain"
                );
            }
            Ok(_) => {}
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "Muse-Glimmer scheduler deferred paged KV quarantine recovery; blocks remain pinned"
                );
            }
        }
    }

    pub(crate) fn tick_state_disk_inner(&mut self, tick: Tick, allow_active_full: bool) -> bool {
        if matches!(tick, Tick::Full { .. }) {
            self.maybe_recover_quarantined_kv_blocks();
        }
        if self
            .paged
            .as_ref()
            .is_none_or(|rt| rt.state_store.disk.is_none())
        {
            return false;
        }
        let active_turns = self
            .paged
            .as_ref()
            .is_some_and(|rt| !rt.active_scheduled_seqs.is_empty() || rt.exclusive_turn_active);
        let urgent_full = self.is_critical_pressure()
            || matches!(tick, Tick::Full { command_pages } if {
                let governor = self
                    .memory_registration
                    .as_ref()
                    .map_or_else(crate::engine::governor::governor, ModelGuard::governor);
                let now = governor.now();
                let has_copy_demand = governor.ledger(|l| l.copy_demand(now));
                let has_pending_landings = self.paged.as_ref().is_some_and(|rt| {
                    rt.state_store.disk.as_ref().is_some_and(|d| {
                        d.published_landing > 0
                            || d.engine.landing_pages(
                                &rt.state_store.store,
                                Some(rt.coordinator.full_adapter()),
                            ) > 0
                    })
                });
                let blocks_low = command_pages > 0
                    && self.paged.as_ref().is_some_and(|rt| {
                        u64::from(rt.coordinator.full_adapter().takeable_blocks()) < command_pages
                    });
                has_copy_demand || has_pending_landings || blocks_low
            });
        let bounded_active_full_due = !allow_active_full
            && !urgent_full
            && active_turns
            && matches!(tick, Tick::Full { .. })
            && self.paged.as_ref().is_some_and(|rt| {
                rt.last_active_disk_tick.is_none_or(|last| {
                    Instant::now().saturating_duration_since(last) >= ACTIVE_FULL_TICK_INTERVAL
                })
            });
        let effective_tick = if !allow_active_full
            && !urgent_full
            && !bounded_active_full_due
            && active_turns
            && matches!(tick, Tick::Full { .. })
        {
            Tick::Poll
        } else {
            tick
        };

        let mut progressed = {
            let Some(rt) = self.paged.as_mut() else {
                return false;
            };
            rt.state_store.tick(&rt.coordinator, effective_tick)
        };

        // Keep the 1s active-turn throttle for starting *new* background copies
        // (`WriteBehind::step` + 85.3 MiB blob staging), while allowing already-in-flight
        // KV chains (including RAM-resident persistent WriteBehind entries whose
        // `landing_pages` is 0) to take bounded non-blocking `chain_step_bounded` progress
        // (max 4 blocks/tick) as the writer completes each batch.
        if matches!(tick, Tick::Full { .. })
            && matches!(effective_tick, Tick::Poll)
            && self
                .paged
                .as_ref()
                .is_some_and(|rt| rt.state_store.has_ready_active_chain_write())
        {
            let chained = self.paged.as_mut().is_some_and(|rt| {
                rt.state_store.chain_step_bounded(
                    &rt.coordinator,
                    Instant::now(),
                    ACTIVE_THROTTLED_CHAIN_CAPTURES_PER_TICK,
                )
            });
            progressed |= chained;
        }

        if let Tick::Full { command_pages } = effective_tick {
            let governor = self
                .memory_registration
                .as_ref()
                .map_or_else(crate::engine::governor::governor, ModelGuard::governor);
            let now = governor.now();
            let (page_bytes, persistent, read_waiting) = match self.paged.as_ref() {
                Some(rt) => (
                    rt.coordinator.full_adapter().bytes_per_block().unwrap_or(0),
                    rt.state_store
                        .disk
                        .as_ref()
                        .is_some_and(|d| d.tier.persistent),
                    rt.state_store
                        .disk
                        .as_ref()
                        .is_some_and(|d| d.has_read_waiters()),
                ),
                None => (0, false, false),
            };
            let demand = copy_demand_bytes(governor, now, command_pages, page_bytes);
            let claim_waiting = governor.ledger(|l| l.claim_waiting()) || read_waiting;
            let taken_wb = self
                .paged
                .as_mut()
                .and_then(|rt| rt.state_store.disk.as_mut())
                .map(|disk| std::mem::take(&mut disk.write_behind));
            if let Some(mut behind) = taken_wb {
                let settled = behind.step(
                    self,
                    now,
                    demand,
                    claim_waiting,
                    persistent,
                    |inner, id| {
                        inner
                            .paged
                            .as_ref()
                            .is_some_and(|rt| point_in_use(&rt.state_store.store, persistent, id))
                    },
                    |inner, bytes| inner.muse_write_behind_demanded(bytes),
                    |inner, id, head| {
                        let Some(rt) = inner.paged.as_mut() else {
                            return crate::disk_tier::state_disk::PersistStatus::Refused;
                        };
                        rt.state_store.persist_entry(&rt.coordinator, id, head)
                    },
                );
                if let Some(disk) = self
                    .paged
                    .as_mut()
                    .and_then(|rt| rt.state_store.disk.as_mut())
                {
                    disk.write_behind = behind;
                }
                progressed |= settled;
            }
            if let Some(rt) = self.paged.as_mut() {
                rt.last_active_disk_tick = Some(Instant::now());
            }
        }

        if let Tick::Full { .. } = tick
            && let Some(guard) = self.memory_registration.as_ref()
        {
            let governor = guard.governor();
            let wall_now = Instant::now();
            let wakeup_now = governor.now();
            let wakeup = self.paged.as_ref().and_then(|rt| {
                let disk = rt.state_store.disk.as_ref()?;
                disk.next_wakeup_at(&rt.state_store.store, wakeup_now, wall_now)
            });
            crate::engine::governor::monitor::set_next_wakeup(guard.model_id(), wakeup);
        }

        let pages = self.paged.as_ref().map_or(0, |rt| {
            rt.state_store.disk.as_ref().map_or(0, |disk| {
                disk.engine
                    .landing_pages(&rt.state_store.store, Some(rt.coordinator.full_adapter()))
            })
        });
        let changed = self
            .paged
            .as_mut()
            .and_then(|rt| rt.state_store.disk.as_mut())
            .is_some_and(|disk| std::mem::replace(&mut disk.published_landing, pages) != pages);
        if let Some(guard) = self.memory_registration.as_ref() {
            let governor = guard.governor();
            if changed {
                governor.publish_landing_pages(guard.model_id(), pages);
            }
            if progressed {
                governor.signal_progress(guard.model_id());
            }
        }
        progressed
    }
    /// Abort any in-flight layer-pass prefill run for `seq_id`, draining in-flight GPU work
    /// (or quarantining every touched physical block if the checked GPU drain fails) and
    /// restoring pre-subslice pending KV pool writes before rolling back ONLY the
    /// uncommitted rows recorded in the incomplete sub-slice (`[run.sub_start..run.sub_end)`)
    /// and releasing any unrecorded pre-reserved tail blocks when fenced.
    ///
    /// Returns `true` when there was no open run, nothing unsettled, or the checked GPU
    /// drain (`muse_abort_prefill_run`) succeeded; returns `false` when the checked GPU
    /// drain failed and touched blocks were quarantined / fault latched.
    pub(crate) fn abort_prefill_run(&mut self, seq_id: SeqId) -> bool {
        let Some(mut run) = self.prefill_runs.remove(&seq_id) else {
            return true;
        };
        let first_touched = match (run.recorded_in_sub, run.unsettled_async_from) {
            (true, Some(u)) => Some(u.min(run.sub_start)),
            (true, None) => Some(run.sub_start),
            (false, Some(u)) => Some(u),
            (false, None) => None,
        };
        if let Some(first_pos) = first_touched {
            let fence_ok = if crate::accelerator::supports_async_overlap()
                || crate::accelerator::cuda_ops_available()
            {
                crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                    "muse_abort_prefill_run",
                )
                .is_ok()
            } else {
                true
            };
            run.pending = None;
            run.captured_taps.clear();
            run.prefill_chunk_cache = None;
            if let Some(rt) = self.paged.as_mut() {
                rt.coordinator.clear_prefill_workspaces_all();
                if let Some(snapshot) = run.pending_pool_writes_snapshot.take() {
                    rt.coordinator.restore_pending_pool_writes_all(snapshot);
                }
            }
            if run.recorded_in_sub {
                if run.draft_updated_in_sub {
                    self.scheduled_dflash_states.remove(&seq_id);
                    self.dflash2_turn_contexts.remove(&seq_id);
                    if let Some(rt) = self.paged.as_mut() {
                        rt.invalidate_draft_window(seq_id);
                    }
                }
                if let Some(rt) = self.paged.as_mut()
                    && let Ok(current) = rt.coordinator.request_token_count_all(seq_id)
                {
                    let target = u32::try_from(run.sub_start).unwrap_or(u32::MAX);
                    let excess = current.saturating_sub(target);
                    if excess > 0 {
                        let _ = rt.coordinator.rollback_last_tokens_all(seq_id, excess);
                    }
                }
            }
            if fence_ok {
                self.release_unrecorded_prefill_tail_blocks(seq_id);
            } else if let Some(rt) = self.paged.as_mut() {
                let first_pos_u32 = u32::try_from(first_pos).unwrap_or(u32::MAX);
                let num_groups = rt.coordinator.groups().len();
                for gid in 0..num_groups {
                    if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                        match adapter.quarantine_blocks_from_token_for(seq_id, first_pos_u32, 0) {
                            Ok(newly) if newly > 0 => {}
                            Ok(_) if adapter.has_quarantined_blocks() => {
                                adapter.mark_quarantine_sync_faulted();
                            }
                            Ok(_) | Err(_) => {
                                adapter.mark_gpu_sync_faulted();
                            }
                        }
                    }
                }
            }
            fence_ok
        } else {
            self.release_unrecorded_prefill_tail_blocks(seq_id);
            true
        }
    }

    fn begin_muse_prefill_subslice(
        &mut self,
        run: &mut MusePrefillRun,
        source: &[u32],
        sub_end: usize,
        uses_state_disk: bool,
        bs: u32,
    ) -> Result<()> {
        if self
            .turn_cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Err(Error::from_reason("prefill cancelled"));
        }
        let seq_id = run.seq_id;
        let sub_start = run.sub_start;
        if sub_start >= sub_end || sub_end > source.len() {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer prefill sub-slice invalid range [{sub_start}..{sub_end}) for len {}",
                source.len()
            )));
        }

        let is_final_sub = sub_end >= source.len();
        let prompt_u32 = u32::try_from(source.len()).unwrap_or(u32::MAX);
        let junction = (prompt_u32.saturating_sub(1) / bs) * bs;
        let folded_junction = if run.reuse_cache
            && uses_state_disk
            && is_final_sub
            && junction > 0
            && (junction as usize) > sub_start
            && source.len().saturating_sub(junction as usize) < bs as usize
        {
            Some(junction)
        } else {
            None
        };

        let (dflash2_plan, use_legacy_dflash, tap_layers) = if let Some(ref draft) = self.dflash2 {
            let is_spec = matches!(
                self.scheduled_dflash_states
                    .get(&seq_id)
                    .map(|s| &s.context),
                Some(ScheduledDraftContext::Dflash2(_))
            );
            let planned_boundaries: Vec<usize> = if run.reuse_cache && uses_state_disk {
                self.extra_prefill_breaks_for_seq(
                    seq_id,
                    prompt_u32,
                    u32::try_from(sub_start).unwrap_or(u32::MAX),
                )
                .into_iter()
                .map(|b| b as usize)
                .collect()
            } else {
                Vec::new()
            };
            let plan = compute_dflash2_prefill_slice_plan(
                sub_start,
                sub_end,
                source.len(),
                draft.config.sliding_window,
                is_spec,
                run.reuse_cache,
                uses_state_disk,
                &planned_boundaries,
            );
            let taps = if plan.capture_taps {
                draft.config.target_layers.clone()
            } else {
                Vec::new()
            };
            (Some(plan), false, taps)
        } else if let Some(ref draft) = self.dflash
            && matches!(
                self.scheduled_dflash_states
                    .get(&seq_id)
                    .map(|s| &s.context),
                Some(ScheduledDraftContext::Legacy(_))
            )
        {
            (None, true, draft.config.target_layers.clone())
        } else {
            (None, false, Vec::new())
        };

        if !tap_layers.is_empty() {
            let tap_check = DsparkTap::new(&tap_layers);
            validate_paged_tap_layer_ids(Some(&tap_check), self.layers.len())?;
        }

        run.sub_end = sub_end;
        run.is_final_sub = is_final_sub;
        run.folded_junction = folded_junction;
        run.dflash2_plan = dflash2_plan;
        run.use_legacy_dflash = use_legacy_dflash;
        run.draft_updated_in_sub = false;
        run.tap_layers = tap_layers;
        run.captured_taps.clear();
        run.pending = None;
        run.next_layer = 0;
        run.prefill_chunk_cache = None;

        let sub_tokens = &source[sub_start..sub_end];
        self.paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .record_tokens_all(seq_id, sub_tokens)
            .map_err(Error::from_reason)?;
        run.recorded_in_sub = true;
        if run.pending_pool_writes_snapshot.is_none() {
            run.pending_pool_writes_snapshot = self
                .paged
                .as_ref()
                .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());
        }

        if self.layers.is_empty() {
            return Ok(());
        }

        let n_layers = self.layers.len();
        let wants_last_tap = run.tap_layers.contains(&(n_layers - 1));
        let skip_layer0_post = n_layers == 1 && !run.is_final_sub && !wants_last_tap;
        let trim_layer0_last =
            n_layers == 1 && run.is_final_sub && !wants_last_tap && sub_tokens.len() > 1;

        let ids = MxArray::from_uint32(sub_tokens, &[1, sub_tokens.len() as i64])?;
        let hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(&ids)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let layer0: &MuseGlimmerDecoderLayer = unsafe { &*self.layers.as_ptr() };
        let first_pos = u32::try_from(sub_start).map_err(|_| {
            Error::from_reason("Muse-Glimmer prefill sub-slice start overflows u32")
        })?;
        let has_rope = self
            .config
            .text_config
            .layer_kinds
            .contains(&LayerKind::Sliding);
        run.prefill_chunk_cache =
            layer0
                .attention
                .build_prefill_chunk_cache(first_pos, sub_tokens.len(), has_rope)?;
        let _prefill_chunk_scope = PrefillChunkScopeGuard::enter(run.prefill_chunk_cache.clone());
        let normed0 = layer0.input_layernorm().forward(&hidden)?;
        let pending0 = {
            let paged = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime disappeared"))?;
            let route: LayerKVCacheRoute = paged
                .routes
                .first()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged route missing layer 0"))?
                .clone();
            let window: PagedWindowSlot =
                *paged.prefill_windows.get(route.group_id).ok_or_else(|| {
                    Error::from_reason(format!(
                        "Muse-Glimmer paged window missing group {}",
                        route.group_id
                    ))
                })?;
            let paged_idx = u32::try_from(route.physical_layer_ordinal).map_err(|_| {
                Error::from_reason("Muse-Glimmer paged layer ordinal exceeds u32::MAX")
            })?;
            let adapter = paged
                .coordinator
                .adapter_mut(route.group_id)
                .map_err(Error::from_reason)?;
            if skip_layer0_post {
                layer0.forward_paged_prefill_pre_normed_kv_only(
                    &normed0, adapter, paged_idx, first_pos,
                )?;
                None
            } else if trim_layer0_last {
                Some(layer0.forward_paged_prefill_pre_normed_pending_last_only(
                    &hidden, &normed0, adapter, paged_idx, first_pos, first_pos, window,
                )?)
            } else {
                Some(layer0.forward_paged_pre_normed_pending(
                    &hidden, &normed0, adapter, paged_idx, first_pos, first_pos, true, window,
                )?)
            }
        };
        run.pending = pending0;
        run.next_layer = 1;
        Ok(())
    }

    fn apply_dflash2_prefill_slice(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        sub_start: usize,
        sub_end: usize,
        plan: Dflash2PrefillSlicePlan,
        captured_taps: Vec<MxArray>,
    ) -> Result<()> {
        let sub_tokens = &source[sub_start..sub_end];
        let is_spec_dflash2 = matches!(
            self.scheduled_dflash_states
                .get(&seq_id)
                .map(|s| &s.context),
            Some(ScheduledDraftContext::Dflash2(_))
        );

        if !plan.capture_taps {
            if is_spec_dflash2
                && let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
            {
                ctx.record_only(sub_tokens)?;
            }
            return Ok(());
        }

        let fuse_taps = |draft: &crate::models::qwen3_5::dflash2::DFlash2Model,
                         taps: &[MxArray]|
         -> Result<MxArray> {
            let expected = draft.config.target_layers.len();
            if taps.len() != expected {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer DFlash2 prefill expected {expected} taps, got {}",
                    taps.len()
                )));
            }
            let mut taps_3d = Vec::with_capacity(expected);
            for tap in taps {
                let bf16 = if tap.dtype()? == DType::BFloat16 {
                    tap.clone()
                } else {
                    tap.astype(DType::BFloat16)?
                };
                taps_3d.push(bf16);
            }
            draft.fuse_context(&taps_3d)
        };

        if is_spec_dflash2 && plan.kv_from < sub_end {
            let fused = {
                let draft = self
                    .dflash2
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                fuse_taps(draft, &captured_taps)?
            };
            {
                let state = self
                    .scheduled_dflash_states
                    .get_mut(&seq_id)
                    .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    if plan.kv_from > sub_start {
                        ctx.record_only(&source[sub_start..plan.kv_from])?;
                    }
                    let ring_fused = if plan.kv_from == plan.fuse_from {
                        fused.clone()
                    } else {
                        let rel_start = (plan.kv_from - plan.fuse_from) as i64;
                        let rel_end = (sub_end - plan.fuse_from) as i64;
                        fused.slice_axis(1, rel_start, rel_end)?
                    };
                    let base = ctx.cache.logical_len();
                    ctx.cache
                        .append(draft, &ring_fused, base, &source[plan.kv_from..sub_end])?;
                    if ctx.window.is_some() {
                        ctx.record_window_rows(&draft.config, plan.kv_from as u32, &ring_fused)?;
                    }
                }
            }
            if plan.record_draft_window {
                self.record_fused_to_draft_window_best_effort(
                    seq_id,
                    plan.fuse_from as u32,
                    &fused,
                );
            }
        } else {
            // Either `!is_spec_dflash2` (AR turn capturing checkpoint DraftContextWindow) or
            // `plan.kv_from == sub_end` (speculative turn outside final decode window, skipping
            // all 5 draft layers' K/V projections via zero-FLOP `record_only`).
            if is_spec_dflash2
                && let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
            {
                ctx.record_only(sub_tokens)?;
            }
            if plan.record_draft_window {
                self.record_taps_to_draft_window_best_effort(
                    seq_id,
                    plan.fuse_from as u32,
                    &captured_taps,
                    sub_end.saturating_sub(plan.fuse_from),
                );
            }
        }

        Ok(())
    }

    /// Proactively grow Group 1 (SWA) BEFORE Chunk 0 of a solo multi-chunk cold
    /// prefill (`total_prompt_tokens > sliding_window + prefill_chunk_size`, e.g.
    /// 4.9K prompts exceeding the 261-block initial runway) by up to 1 extra chunk
    /// so Chunk 1 -> Chunk 2 runs 100% async with ZERO mid-prefill GPU drain.
    ///
    /// Runs ONLY when Group 1 currently has zero pending pool writes (so
    /// `try_grow_pool` never triggers a GPU stall) and never evicts idle SWA owners.
    pub(crate) fn maybe_pregrow_swa_for_async_prefill(
        &mut self,
        seq_id: SeqId,
        total_prompt_tokens: usize,
    ) {
        let async_gpu = crate::accelerator::supports_async_overlap()
            || crate::accelerator::cuda_ops_available();
        if !async_gpu {
            return;
        }
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        if !rt.uses_state_disk() || rt.active_scheduled_seqs.len() > 1 {
            return;
        }
        let chunk_tokens = u32::try_from(rt.prefill_chunk_size)
            .unwrap_or(u32::MAX)
            .max(1);
        let Some(swa) = rt.coordinator.sliding_adapter_mut() else {
            return;
        };
        let bs = swa.block_size();
        let sw = swa.sliding_window();
        if bs == 0 || sw == 0 {
            return;
        }
        // Only pre-grow when Group 1 has no in-flight native writes so `try_grow_pool`
        // cannot trigger a GPU sync stall.
        if !swa.pending_pool_write_arrays_for_eval().is_empty() {
            return;
        }
        let Ok(tel) = swa.block_telemetry() else {
            return;
        };
        let prompt_u32 = u32::try_from(total_prompt_tokens).unwrap_or(u32::MAX);
        // Prompts up to `sw + chunk` only skip pre-grow when the current SWA pool already
        // has enough free blocks for the prompt (on CUDA VMM the 256-block floor holds 255
        // usable blocks = 4,080 tokens, so prompts >= 4,081 pre-grow cleanly before Chunk 0).
        if prompt_u32 <= sw.saturating_add(chunk_tokens)
            && prompt_u32.div_ceil(bs) <= tel.free_blocks
        {
            return;
        }
        let cap_tokens = sw.saturating_add(chunk_tokens.saturating_mul(2));
        let want_tokens = prompt_u32.min(cap_tokens);
        let current_blocks = swa
            .block_table_for(seq_id)
            .map_or(0, |t| t.num_blocks() as u32);
        let needed_blocks = want_tokens
            .div_ceil(bs)
            .saturating_add(4)
            .saturating_sub(current_blocks);
        if needed_blocks == 0 {
            return;
        }
        if needed_blocks > tel.free_blocks && tel.total_blocks < tel.max_total_blocks {
            let shortfall = needed_blocks
                .saturating_sub(tel.free_blocks)
                .min(tel.max_total_blocks.saturating_sub(tel.total_blocks));
            if shortfall > 0 {
                let _ = swa.try_grow_pool(shortfall);
            }
        }
    }

    /// Best-effort submission of `seq_id`'s optional DFlash2 draft arrays
    /// (`state.context` + `draft_windows`) AFTER target KV has already settled
    /// and pruned SWA blocks. On failure, invalidates draft state instead of
    /// returning `Err` and rewinding into already-pruned SWA pages.
    fn flush_dflash2_prefill_arrays_best_effort(&mut self, seq_id: SeqId, context: &str) {
        let res = {
            let mut pending_arrays: Vec<&MxArray> = Vec::new();
            if let Some(state) = self.scheduled_dflash_states.get(&seq_id) {
                state.context.collect_arrays(&mut pending_arrays);
            }
            if let Some(rt) = self.paged.as_ref()
                && let Some(dw) = rt.draft_windows.get(&seq_id)
            {
                dw.collect_arrays(&mut pending_arrays);
            }
            pending_arrays.retain(|arr| !arr.is_available());
            if pending_arrays.is_empty() {
                Ok(())
            } else if crate::accelerator::supports_async_overlap()
                || crate::accelerator::cuda_ops_available()
            {
                MxArray::async_eval_arrays_with_context(&pending_arrays, context)
            } else {
                MxArray::eval_arrays_with_context(&pending_arrays, context)
            }
        };
        if let Err(err) = res {
            tracing::warn!(
                seq_id,
                context,
                error = %err,
                "Muse-Glimmer prefill draft array flush failed after target KV settle; \
                 invalidating draft state while preserving target prefill progress"
            );
            self.scheduled_dflash_states.remove(&seq_id);
            self.dflash2_turn_contexts.remove(&seq_id);
            if let Some(rt) = self.paged.as_mut() {
                rt.invalidate_draft_window(seq_id);
            }
        }
    }

    /// Best-effort submission of ONLY `seq_id`'s optional 4-bit
    /// [`DraftContextWindow`] (evaluating `draft.fc` + 4-bit quantize so raw
    /// target taps can be freed immediately) while leaving the 5-layer DFlash2
    /// draft KV ring (`state.context`) lazy until Decode Cycle 0. On failure
    /// after target KV has already settled/pruned, invalidates only the draft
    /// window instead of rewinding into pruned SWA pages.
    fn flush_draft_window_prefill_arrays_best_effort(&mut self, seq_id: SeqId, context: &str) {
        let res = {
            let mut pending_arrays: Vec<&MxArray> = Vec::new();
            if let Some(rt) = self.paged.as_ref()
                && let Some(dw) = rt.draft_windows.get(&seq_id)
            {
                dw.collect_arrays(&mut pending_arrays);
            }
            pending_arrays.retain(|arr| !arr.is_available());
            if pending_arrays.is_empty() {
                Ok(())
            } else if crate::accelerator::supports_async_overlap()
                || crate::accelerator::cuda_ops_available()
            {
                MxArray::async_eval_arrays_with_context(&pending_arrays, context)
            } else {
                MxArray::eval_arrays_with_context(&pending_arrays, context)
            }
        };
        if let Err(err) = res {
            tracing::warn!(
                seq_id,
                context,
                error = %err,
                "Muse-Glimmer prefill draft-window flush failed after target KV settle; \
                 invalidating draft window while preserving target prefill progress"
            );
            if let Some(rt) = self.paged.as_mut() {
                rt.invalidate_draft_window(seq_id);
            }
        }
    }

    fn classify_prefill_boundary(
        &self,
        seq_id: SeqId,
        prompt_len: usize,
        boundary: u32,
        bs: u32,
    ) -> Option<(u32, bool, bool, bool)> {
        let prompt_u32 = u32::try_from(prompt_len).unwrap_or(u32::MAX);
        if boundary == 0 || !boundary.is_multiple_of(bs) || boundary >= prompt_u32 {
            return None;
        }
        let junction = (prompt_u32.saturating_sub(1) / bs) * bs;
        let interval = checkpoint_interval_tokens();
        let rolling_step = if interval == 0 {
            bs
        } else {
            interval.next_multiple_of(bs)
        };
        let is_extra_head = self.paged.as_ref().is_some_and(|rt| {
            rt.seq_extra_capture_boundaries
                .get(&seq_id)
                .is_some_and(|set| set.contains(&boundary))
        });
        let is_junction = junction > 0 && boundary == junction;
        let chunk_size = u32::try_from(self.prefill_chunk_size())
            .unwrap_or(u32::MAX)
            .max(1);
        let min_rolling_gap = chunk_size.min(rolling_step / 2);
        let too_close_to_junction = junction > boundary
            && min_rolling_gap > 0
            && junction.saturating_sub(boundary) < min_rolling_gap;
        let too_close_to_structural = min_rolling_gap > 0
            && self.paged.as_ref().is_some_and(|rt| {
                rt.seq_extra_capture_boundaries
                    .get(&seq_id)
                    .is_some_and(|set| {
                        set.structural.iter().any(|&bp| {
                            bp > 0
                                && bp < prompt_u32
                                && bp != boundary
                                && boundary.abs_diff(bp) < min_rolling_gap
                        })
                    })
            });
        let is_rolling = !is_extra_head
            && !is_junction
            && !too_close_to_junction
            && !too_close_to_structural
            && (boundary as usize) <= MUSE_MAX_ROLLING_CONTEXT
            && boundary.is_multiple_of(rolling_step);
        Some((junction, is_extra_head, is_junction, is_rolling))
    }

    fn will_capture_prefill_boundary(
        &self,
        seq_id: SeqId,
        prompt_len: usize,
        boundary: u32,
        bs: u32,
    ) -> bool {
        self.classify_prefill_boundary(seq_id, prompt_len, boundary, bs)
            .is_some_and(|(_, is_extra_head, is_junction, is_rolling)| {
                is_extra_head || is_junction || is_rolling
            })
    }

    fn capture_prefill_boundary_best_effort(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        boundary: u32,
        cache_salt: u64,
        bs: u32,
    ) {
        let Some((_, is_extra_head, is_junction, is_rolling)) =
            self.classify_prefill_boundary(seq_id, source.len(), boundary, bs)
        else {
            return;
        };
        if is_extra_head || is_junction {
            // Only explicit structural breakpoints / shared coalescing breaks (`is_extra_head`)
            // are promoted to persistent prompt heads and enqueued into `WriteBehind` mid-turn.
            // Short-lived prompt-junction anchors stay RAM-hot (`enqueue_write_behind: false`,
            // `is_head: false`) so normal multi-turn sessions don't double-write both prompt
            // junction and turn-end to SSD or fill `prompt_heads` with superseded junctions;
            // clean shutdown (`flush_to_disk`) still persists any unsuperseded junction tip.
            let now = self.governor_now();
            self.maybe_capture_state_boundary_best_effort(
                seq_id,
                source,
                boundary,
                cache_salt,
                StateClass::Ordinary,
                CaptureOptions {
                    keep_prev_checkpoint: true,
                    enqueue_write_behind: is_extra_head,
                    is_head: is_extra_head,
                    now,
                },
            );
        } else if is_rolling {
            let now = self.governor_now();
            self.maybe_capture_state_boundary_best_effort(
                seq_id,
                source,
                boundary,
                cache_salt,
                StateClass::Checkpoint,
                CaptureOptions {
                    keep_prev_checkpoint: false,
                    enqueue_write_behind: false,
                    is_head: false,
                    now,
                },
            );
        }
    }

    fn finish_muse_prefill_subslice(
        &mut self,
        run: &mut MusePrefillRun,
        source: &[u32],
        uses_state_disk: bool,
        bs: u32,
    ) -> Result<(Option<MxArray>, bool)> {
        let seq_id = run.seq_id;
        let sub_start = run.sub_start;
        let sub_end = run.sub_end;
        let n_layers = self.layers.len();

        let logits = if n_layers == 0 {
            if run.is_final_sub {
                let sub_tokens = &source[sub_start..sub_end];
                let ids = MxArray::from_uint32(sub_tokens, &[1, sub_tokens.len() as i64])?;
                let hidden = rms_norm_unscaled(
                    &self.embed_tokens.forward(&ids)?,
                    self.config.text_config.rms_norm_eps,
                )?;
                let s = hidden.shape_at(1)?;
                let h = hidden.slice_axis(1, s - 1, s)?;
                let normed = self.final_norm.forward(&h)?;
                Some(
                    self.project_logits_from_normed(&normed)?
                        .squeeze(Some(&[0, 1]))?,
                )
            } else {
                None
            }
        } else {
            let last_idx = n_layers - 1;
            let last_layer: &MuseGlimmerDecoderLayer =
                unsafe { &*self.layers.as_ptr().add(last_idx) };
            let wants_last_tap = run.tap_layers.contains(&last_idx);
            if !run.is_final_sub {
                if wants_last_tap {
                    let last_pending = run.pending.take().ok_or_else(|| {
                        Error::from_reason(
                            "Muse-Glimmer prefill pass missing final-layer pending state",
                        )
                    })?;
                    let last_h = last_layer.finish_post_ffn(&last_pending)?;
                    run.captured_taps.push(capture_prefill_tap(
                        &last_h,
                        sub_start,
                        sub_end,
                        run.dflash2_plan,
                    )?);
                } else {
                    run.pending = None;
                }
                None
            } else {
                let last_pending = run.pending.take().ok_or_else(|| {
                    Error::from_reason(
                        "Muse-Glimmer prefill pass missing final-layer pending state",
                    )
                })?;
                let normed_last = if !wants_last_tap {
                    let tail = last_pending.slice_last_token()?;
                    let (_last_h, normed) =
                        last_layer.fuse_post_ffn_with_next_norm(&tail, &self.final_norm)?;
                    normed
                } else {
                    let (last_h, normed_full) =
                        last_layer.fuse_post_ffn_with_next_norm(&last_pending, &self.final_norm)?;
                    run.captured_taps.push(capture_prefill_tap(
                        &last_h,
                        sub_start,
                        sub_end,
                        run.dflash2_plan,
                    )?);
                    let s = normed_full.shape_at(1)?;
                    normed_full.slice_axis(1, s - 1, s)?
                };
                Some(
                    self.project_logits_from_normed(&normed_last)?
                        .squeeze(Some(&[0, 1]))?,
                )
            }
        };

        // Build DFlash2 / legacy DFlash context graphs BEFORE settling so folded-junction
        // captures can batch `logits` + KV pool writes + boundary `DraftContextWindow` in
        // ONE GPU pass while overlapping the 5-layer draft KV projection asynchronously.
        let captured_taps = std::mem::take(&mut run.captured_taps);
        if let Some(plan) = run.dflash2_plan.take() {
            run.draft_updated_in_sub = true;
            self.apply_dflash2_prefill_slice(
                seq_id,
                source,
                sub_start,
                sub_end,
                plan,
                captured_taps,
            )?;
        } else if run.use_legacy_dflash {
            run.draft_updated_in_sub = true;
            let state = self
                .scheduled_dflash_states
                .get_mut(&seq_id)
                .ok_or_else(|| Error::from_reason("DFlash owner context missing"))?;
            if let ScheduledDraftContext::Legacy(ctx) = &mut state.context {
                let draft = self
                    .dflash
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
                let fused = draft.fuse_context(&captured_taps)?;
                let pos = ctx.logical_len();
                ctx.append(draft, &fused, pos)?;
            }
        }

        // Anchor SWA pruning at `junction` when the final partial block was folded so every
        // live SWA block in `[first_live_block(junction)..junction/bs)` stays unpruned until
        // `capture_prefill_boundary_best_effort` reads it.
        let folded_junction = run.folded_junction.take();
        let async_gpu = crate::accelerator::supports_async_overlap()
            || crate::accelerator::cuda_ops_available();
        let settled_all_groups_sync: bool;

        if run.is_final_sub {
            if let Some(junction) = folded_junction {
                let pool_writes = self.collect_pending_pool_write_arrays();
                {
                    let mut sync_refs: Vec<&MxArray> = Vec::with_capacity(pool_writes.len() + 8);
                    if let Some(ref l) = logits
                        && !l.is_available()
                    {
                        sync_refs.push(l);
                    }
                    for arr in &pool_writes {
                        if !arr.is_available() {
                            sync_refs.push(arr);
                        }
                    }
                    if let Some(rt) = self.paged.as_ref()
                        && let Some((wb, bdw)) = rt.block_boundary_draft_window.get(&seq_id)
                        && *wb == junction
                        && let Some(dw) = bdw.as_device()
                    {
                        dw.collect_arrays(&mut sync_refs);
                    }
                    sync_refs.retain(|arr| !arr.is_available());
                    if !sync_refs.is_empty() {
                        MxArray::eval_arrays_with_context(
                            &sync_refs,
                            "muse_final_prefill_folded_junction",
                        )?;
                    }
                }
                // Clear dirty pool marks right after the single batched eval so
                // `settle_paged_kv_step`, `capture_prefill_boundary_best_effort`, and
                // `prune_sliding_all` perform ZERO redundant GPU syncs.
                self.mark_all_pending_pool_writes_submitted();
                self.settle_paged_kv_step(seq_id, MusePagedSettle::Committed(junction))?;
                if run.reuse_cache && uses_state_disk {
                    self.capture_prefill_boundary_best_effort(
                        seq_id,
                        source,
                        junction,
                        run.cache_salt,
                        bs,
                    );
                    if let Some(rt) = self.paged.as_mut() {
                        rt.coordinator
                            .prune_sliding_all(seq_id)
                            .map_err(Error::from_reason)?;
                    }
                }
                // On async Metal/CUDA hosts, leave the 5-layer DFlash2 draft KV ring
                // (`state.context`) and post-junction tail `draft_window` LAZY across
                // Token 0 sampling so `scheduled_prefill_sample_sync` returns immediately
                // with zero DFlash2 5L KV TTFT penalty; Decode Cycle 0 evaluates them
                // cleanly on top of the already-evaluated fused context rows.
                if !async_gpu {
                    self.flush_dflash2_prefill_arrays_best_effort(
                        seq_id,
                        "muse_final_prefill_dflash2_async",
                    );
                }
                settled_all_groups_sync = true;
            } else {
                let sub_end_u32 = u32::try_from(sub_end).unwrap_or(u32::MAX);
                let has_peers_or_restores = self
                    .paged
                    .as_ref()
                    .is_some_and(|rt| rt.active_scheduled_seqs.iter().any(|&s| s != seq_id));
                let final_swa_headroom = if has_peers_or_restores {
                    self.paged
                        .as_ref()
                        .and_then(|rt| rt.coordinator.sliding_adapter())
                        .map_or(2, |swa| swa.sliding_window().div_ceil(bs.max(1)).max(2))
                } else {
                    2
                };
                let need_sync_settle = !uses_state_disk
                    || !async_gpu
                    || (self.has_prunable_sliding_blocks(seq_id, sub_end_u32)
                        && !self.swa_has_free_headroom(final_swa_headroom));
                if !need_sync_settle {
                    let pool_writes = self.collect_pending_pool_write_arrays();
                    let mut async_refs: Vec<&MxArray> = Vec::with_capacity(pool_writes.len() + 1);
                    if let Some(ref l) = logits
                        && !l.is_available()
                    {
                        async_refs.push(l);
                    }
                    for arr in &pool_writes {
                        if !arr.is_available() {
                            async_refs.push(arr);
                        }
                    }
                    if !async_refs.is_empty() {
                        MxArray::async_eval_arrays_with_context(
                            &async_refs,
                            "muse_final_prefill_logits_async",
                        )?;
                    }
                    // Keep 5-layer DFlash2 draft KV lazy past Token 0 TTFT on async hosts.
                    settled_all_groups_sync = false;
                } else if uses_state_disk && async_gpu {
                    // Only Group 1 (SWA) needs to settle before pruning Group 1's expired
                    // blocks; Group 0 (Full INT8) stays async and DFlash2 stays lazy!
                    let swa_writes = self.collect_sliding_pending_pool_write_arrays();
                    {
                        let mut sync_refs: Vec<&MxArray> = Vec::with_capacity(swa_writes.len() + 1);
                        if let Some(ref l) = logits
                            && !l.is_available()
                        {
                            sync_refs.push(l);
                        }
                        for arr in &swa_writes {
                            if !arr.is_available() {
                                sync_refs.push(arr);
                            }
                        }
                        if !sync_refs.is_empty() {
                            MxArray::eval_arrays_with_context(
                                &sync_refs,
                                "muse_final_prefill_settle_swa",
                            )?;
                        }
                    }
                    self.mark_sliding_pending_pool_writes_submitted();
                    // Submit Group 0 (Full INT8) async BEFORE pruning expired SWA pages so
                    // any submission failure rewinds to `sub_start` with zero pruned SWA pages.
                    self.submit_full_pending_pool_writes_async("muse_final_prefill_full_async")?;
                    if let Some(rt) = self.paged.as_mut() {
                        rt.coordinator
                            .prune_sliding_all(seq_id)
                            .map_err(Error::from_reason)?;
                    }
                    settled_all_groups_sync = false;
                } else {
                    let pool_writes = self.collect_pending_pool_write_arrays();
                    let mut sync_refs: Vec<&MxArray> = Vec::with_capacity(pool_writes.len() + 1);
                    if let Some(ref l) = logits
                        && !l.is_available()
                    {
                        sync_refs.push(l);
                    }
                    for arr in &pool_writes {
                        if !arr.is_available() {
                            sync_refs.push(arr);
                        }
                    }
                    if !sync_refs.is_empty() {
                        MxArray::eval_arrays_with_context(&sync_refs, "muse_final_prefill_settle")?;
                    }
                    self.mark_all_pending_pool_writes_submitted();
                    self.settle_paged_kv_step(seq_id, MusePagedSettle::Cursor)?;
                    if !async_gpu {
                        self.flush_dflash2_prefill_arrays_best_effort(
                            seq_id,
                            "muse_final_prefill_dflash2_async",
                        );
                    }
                    settled_all_groups_sync = true;
                }
            }
        } else {
            let sub_end_u32 = u32::try_from(sub_end).unwrap_or(u32::MAX);
            let will_capture = run.reuse_cache
                && uses_state_disk
                && sub_end < source.len()
                && self.will_capture_prefill_boundary(seq_id, source.len(), sub_end_u32, bs);
            if will_capture {
                let pool_writes = self.collect_pending_pool_write_arrays();
                {
                    let mut sync_refs: Vec<&MxArray> = Vec::with_capacity(pool_writes.len() + 8);
                    for arr in &pool_writes {
                        if !arr.is_available() {
                            sync_refs.push(arr);
                        }
                    }
                    if let Some(rt) = self.paged.as_ref()
                        && let Some((wb, bdw)) = rt.block_boundary_draft_window.get(&seq_id)
                        && *wb == sub_end_u32
                        && let Some(dw) = bdw.as_device()
                    {
                        dw.collect_arrays(&mut sync_refs);
                    }
                    sync_refs.retain(|arr| !arr.is_available());
                    if !sync_refs.is_empty() {
                        MxArray::eval_arrays_with_context(
                            &sync_refs,
                            "muse_prefill_boundary_capture",
                        )?;
                    }
                }
                self.mark_all_pending_pool_writes_submitted();
                self.settle_paged_kv_step(seq_id, MusePagedSettle::Cursor)?;
                self.capture_prefill_boundary_best_effort(
                    seq_id,
                    source,
                    sub_end_u32,
                    run.cache_salt,
                    bs,
                );
                if async_gpu {
                    self.flush_draft_window_prefill_arrays_best_effort(
                        seq_id,
                        "muse_dflash2_prefill_subslice_dw",
                    );
                } else {
                    self.flush_dflash2_prefill_arrays_best_effort(
                        seq_id,
                        "muse_dflash2_prefill_subslice",
                    );
                }
                settled_all_groups_sync = true;
            } else {
                let chunk_tokens = self.prefill_chunk_size().max(1) as usize;
                let own_next_tokens = source.len().saturating_sub(sub_end).min(chunk_tokens);
                let own_next_blocks = u32::try_from(own_next_tokens)
                    .unwrap_or(u32::MAX)
                    .div_ceil(bs);
                let swa_window = self
                    .paged
                    .as_ref()
                    .and_then(|rt| rt.coordinator.sliding_adapter())
                    .map_or(0, |swa| swa.sliding_window() as usize);
                let peer_chunk_tokens = chunk_tokens
                    .max((crate::engine::scheduler::PREFILL_CHUNK_ROWS as usize).min(swa_window));
                let peer_chunk_blocks = u32::try_from(peer_chunk_tokens)
                    .unwrap_or(u32::MAX)
                    .div_ceil(bs);
                let peer_seqs = self.paged.as_ref().map_or(0, |rt| {
                    rt.active_scheduled_seqs
                        .iter()
                        .filter(|&&s| s != seq_id)
                        .count()
                });
                let needed_headroom = own_next_blocks.saturating_add(
                    u32::try_from(peer_seqs)
                        .unwrap_or(u32::MAX)
                        .saturating_mul(peer_chunk_blocks),
                );
                let need_prune = self.has_prunable_sliding_blocks(seq_id, sub_end_u32)
                    && !self.swa_has_free_headroom(needed_headroom);
                if uses_state_disk && async_gpu && !need_prune {
                    // Submit BOTH pending KV pool writes (Group 0 + Group 1) AND optional
                    // `draft_window` (`draft.fc` + 4-bit quantize) in ONE async call while
                    // keeping the 5-layer draft KV ring lazy until Decode Cycle 0!
                    let pool_writes = self.collect_pending_pool_write_arrays();
                    let mut async_refs: Vec<&MxArray> = Vec::with_capacity(pool_writes.len() + 4);
                    for arr in &pool_writes {
                        if !arr.is_available() {
                            async_refs.push(arr);
                        }
                    }
                    if let Some(rt) = self.paged.as_ref()
                        && let Some(dw) = rt.draft_windows.get(&seq_id)
                    {
                        dw.collect_arrays(&mut async_refs);
                    }
                    async_refs.retain(|arr| !arr.is_available());
                    if !async_refs.is_empty() {
                        MxArray::async_eval_arrays_with_context(
                            &async_refs,
                            "muse_prefill_subslice_async",
                        )?;
                    }
                    settled_all_groups_sync = false;
                } else if uses_state_disk && async_gpu {
                    // SWA prune IS needed (e.g. >6K prompts or multi-lane contention):
                    // 1. Settle ONLY Group 1 (SWA) pending writes WITHOUT pruning yet
                    //    (never blocking on Group 0 Full INT8 or `draft_window`).
                    // 2. Submit Group 0 (Full INT8) + optional `draft_window` async FIRST
                    //    so any submission failure rewinds to `sub_start` with zero pruned
                    //    SWA pages.
                    // 3. Prune expired Group 1 SWA blocks LAST (zero GPU wait since Group 1
                    //    writes were already settled in step 1).
                    if let Some(rt) = self.paged.as_mut()
                        && let Some(swa) = rt.coordinator.sliding_adapter_mut()
                    {
                        swa.eval_pending_pool_writes().map_err(Error::from_reason)?;
                    }
                    let full_writes = self.collect_full_pending_pool_write_arrays();
                    let mut async_refs: Vec<&MxArray> = Vec::with_capacity(full_writes.len() + 4);
                    for arr in &full_writes {
                        if !arr.is_available() {
                            async_refs.push(arr);
                        }
                    }
                    if let Some(rt) = self.paged.as_ref()
                        && let Some(dw) = rt.draft_windows.get(&seq_id)
                    {
                        dw.collect_arrays(&mut async_refs);
                    }
                    async_refs.retain(|arr| !arr.is_available());
                    if !async_refs.is_empty() {
                        MxArray::async_eval_arrays_with_context(
                            &async_refs,
                            "muse_prefill_subslice_full_async",
                        )?;
                    }
                    self.settle_sliding_kv_only(seq_id, MusePagedSettle::Cursor)?;
                    settled_all_groups_sync = false;
                } else {
                    self.settle_paged_kv_step(seq_id, MusePagedSettle::Cursor)?;
                    self.flush_dflash2_prefill_arrays_best_effort(
                        seq_id,
                        "muse_dflash2_prefill_subslice",
                    );
                    settled_all_groups_sync = true;
                }
            }
        }

        if !settled_all_groups_sync {
            run.unsettled_async_from = Some(
                run.unsettled_async_from
                    .map_or(sub_start, |prev| prev.min(sub_start)),
            );
        }
        run.recorded_in_sub = false;
        run.draft_updated_in_sub = false;
        run.sub_start = sub_end;
        run.next_layer = 0;
        run.pending = None;
        run.tap_layers.clear();
        run.use_legacy_dflash = false;
        run.prefill_chunk_cache = None;
        Ok((logits, settled_all_groups_sync))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_scheduled_prefill_pass_impl(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        base: &MusePrefixState,
        start: usize,
        end: usize,
        generation_stream: Stream,
        budget_ms: Option<f64>,
    ) -> Result<ScheduledPrefillPass> {
        if start >= end || end > source.len() {
            return Err(Error::from_reason(
                "Muse-Glimmer paged prefill slice requires at least one token",
            ));
        }
        if self
            .turn_cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            let _ = self.abort_prefill_run(seq_id);
            return Err(Error::from_reason("prefill cancelled"));
        }

        let _stream_ctx = StreamContext::new(generation_stream);
        let _graphs_guard =
            (end - start > 1).then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);

        self.set_active_paged_owner(seq_id);
        if let Some(rt) = self.paged.as_mut() {
            rt.coordinator
                .activate_request_all(seq_id)
                .map_err(Error::from_reason)?;
        }

        let uses_state_disk = self
            .paged
            .as_ref()
            .is_some_and(MusePagedRuntime::uses_state_disk);
        let bs = self
            .paged
            .as_ref()
            .map_or(16, |rt| rt.coordinator.full_adapter().block_size().max(1));

        let effective_budget = budget_ms.filter(|b| b.is_finite() && *b >= 0.0);
        let (seed_window_ms, seed_window_rows, seed_window_layers) = if effective_budget.is_some() {
            match self.last_contended_prefill_window {
                Some((ms, rows, layers)) => (Some(ms), rows, layers),
                None => (None, 0, 0),
            }
        } else {
            (None, 0, 0)
        };

        let mut run = match self.prefill_runs.remove(&seq_id) {
            Some(existing)
                if existing.seq_id == seq_id
                    && existing.unit_start == start
                    && existing.unit_end == end
                    && existing.reuse_cache == base.reuse_cache =>
            {
                existing
            }
            Some(stale) => {
                self.prefill_runs.insert(seq_id, stale);
                let _ = self.abort_prefill_run(seq_id);
                if start == 0 && end < source.len() {
                    self.maybe_pregrow_swa_for_async_prefill(seq_id, source.len());
                }
                self.reserve_prefill_slice_blocks(seq_id, start, end)?;
                MusePrefillRun {
                    seq_id,
                    unit_start: start,
                    unit_end: end,
                    sub_start: start,
                    sub_end: start,
                    recorded_in_sub: false,
                    folded_junction: None,
                    cache_salt: base.cache_salt,
                    reuse_cache: base.reuse_cache,
                    is_final_sub: false,
                    next_layer: 0,
                    pending: None,
                    tap_layers: Vec::new(),
                    captured_taps: Vec::new(),
                    dflash2_plan: None,
                    use_legacy_dflash: false,
                    draft_updated_in_sub: false,
                    pending_pool_writes_snapshot: None,
                    unsettled_async_from: None,
                    last_window_ms: seed_window_ms,
                    last_window_rows: seed_window_rows,
                    last_window_layers: seed_window_layers,
                    prefill_chunk_cache: None,
                }
            }
            None => {
                // Before Chunk 0 of a solo multi-chunk cold prompt (> 4K), pre-grow
                // Group 1 SWA (zero pending GPU writes!) so Chunk 1 -> Chunk 2 runs
                // 100% async with zero mid-prefill drain.
                if start == 0 && end < source.len() {
                    self.maybe_pregrow_swa_for_async_prefill(seq_id, source.len());
                }
                // Reserve BOTH Group 0 (Full) and Group 1 (SWA) blocks upfront for the entire
                // `[start..end)` unit BEFORE executing sub-slice 0 so no subsequent sub-slice
                // can hit an allocation refusal after earlier sub-slices mutated KV cursors.
                self.reserve_prefill_slice_blocks(seq_id, start, end)?;
                MusePrefillRun {
                    seq_id,
                    unit_start: start,
                    unit_end: end,
                    sub_start: start,
                    sub_end: start,
                    recorded_in_sub: false,
                    folded_junction: None,
                    cache_salt: base.cache_salt,
                    reuse_cache: base.reuse_cache,
                    is_final_sub: false,
                    next_layer: 0,
                    pending: None,
                    tap_layers: Vec::new(),
                    captured_taps: Vec::new(),
                    dflash2_plan: None,
                    use_legacy_dflash: false,
                    draft_updated_in_sub: false,
                    pending_pool_writes_snapshot: None,
                    unsettled_async_from: None,
                    last_window_ms: seed_window_ms,
                    last_window_rows: seed_window_rows,
                    last_window_layers: seed_window_layers,
                    prefill_chunk_cache: None,
                }
            }
        };

        // Contended prefill sub-slice caps (tokens). Keeps uncontended cold
        // prefill (`effective_budget.is_none()`) at full chunk size while:
        // - stepping contended CUDA sub-slices via `contended_cuda_subslice_tokens`
        //   (`2048` < 32K, `1024` >= 32K) with uniform 4-layer `[S,S,S,F]` windows, and
        // - stepping contended Metal sub-slices via `contended_metal_subslice_tokens`
        //   (`2048` < 16K, `1024` < 128K, `512` >= 128K) so uniform 4-layer
        //   `[S,S,S,F]` windows stay under decode-pacing budgets across mid and
        //   deep context.

        let pass_started = Instant::now();
        let cuda_contended = effective_budget.is_some() && crate::accelerator::cuda_ops_available();
        let metal_contended =
            effective_budget.is_some() && !cuda_contended && crate::accelerator::host_has_metal();
        let n_layers = self.layers.len();
        let mut final_logits = None;

        let pass_res: Result<ScheduledPrefillPass> = (|| {
            loop {
                let mut window_started = Instant::now();
                let pass_start_layer = if run.recorded_in_sub {
                    run.next_layer
                } else {
                    0
                };
                if !run.recorded_in_sub {
                    if run.sub_start >= run.unit_end {
                        return Ok(ScheduledPrefillPass::Done(final_logits.take()));
                    }
                    // Recompute next sub-slice end dynamically so any shared coalescing break
                    // registered while paused is honored immediately.
                    let next_sub_end = if run.reuse_cache && uses_state_disk {
                        let extra = self
                            .paged
                            .as_ref()
                            .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id));
                        let structural: Vec<u32> = extra
                            .map(|set| set.structural.iter().copied().collect())
                            .unwrap_or_default();
                        let chunk_size = u32::try_from(self.prefill_chunk_size())
                            .unwrap_or(u32::MAX)
                            .max(1);
                        prefill_sub_boundaries_with_chunk_size(
                            run.sub_start,
                            run.unit_end,
                            source.len(),
                            bs,
                            chunk_size,
                            &structural,
                            extra,
                        )[0]
                    } else {
                        run.unit_end
                    };
                    let contended_subslice_cap = if cuda_contended {
                        Some(contended_cuda_subslice_tokens(run.sub_start))
                    } else if metal_contended {
                        Some(contended_metal_subslice_tokens(run.sub_start))
                    } else {
                        None
                    };
                    let next_sub_end = if let Some(cap) = contended_subslice_cap
                        && next_sub_end.saturating_sub(run.sub_start) > cap
                    {
                        let bs_usize = bs as usize;
                        // Preserve the folded-junction optimization when the tail past the
                        // cap is strictly shorter than one KV block.
                        let keep_folded_tail = next_sub_end == source.len()
                            && next_sub_end.saturating_sub(run.sub_start)
                                <= cap.saturating_add(bs_usize);
                        if keep_folded_tail {
                            next_sub_end
                        } else {
                            let raw_cap = run.sub_start.saturating_add(cap);
                            let aligned = if bs_usize > 1 {
                                let down = (raw_cap / bs_usize) * bs_usize;
                                if down > run.sub_start { down } else { raw_cap }
                            } else {
                                raw_cap
                            };
                            aligned.min(next_sub_end)
                        }
                    } else {
                        next_sub_end
                    };
                    // Uncontended legacy 1.0 DFlash sub-slices without a folded junction delegate
                    // directly to `prefill_scheduled_dflash` (1.0 has no DraftContextWindow or
                    // record_only skip).
                    let prompt_u32 = u32::try_from(source.len()).unwrap_or(u32::MAX);
                    let junction = (prompt_u32.saturating_sub(1) / bs) * bs;
                    let is_folded = run.reuse_cache
                        && uses_state_disk
                        && next_sub_end >= source.len()
                        && junction > 0
                        && (junction as usize) > run.sub_start
                        && source.len().saturating_sub(junction as usize) < bs as usize;
                    if effective_budget.is_none()
                        && self.dflash2.is_none()
                        && !is_folded
                        && matches!(
                            self.scheduled_dflash_states
                                .get(&seq_id)
                                .map(|s| &s.context),
                            Some(ScheduledDraftContext::Legacy(_))
                        )
                    {
                        let first_pos = u32::try_from(run.sub_start).map_err(|_| {
                            Error::from_reason("Muse-Glimmer prefill sub-slice start overflows u32")
                        })?;
                        let is_final_sub = next_sub_end >= source.len();
                        let sub_logits = self.prefill_scheduled_dflash(
                            seq_id,
                            &source[run.sub_start..next_sub_end],
                            first_pos,
                            is_final_sub,
                        )?;
                        if is_final_sub {
                            final_logits = sub_logits;
                        }
                        if run.reuse_cache && uses_state_disk && next_sub_end < source.len() {
                            let sub_end_u32 = u32::try_from(next_sub_end).unwrap_or(u32::MAX);
                            self.capture_prefill_boundary_best_effort(
                                seq_id,
                                source,
                                sub_end_u32,
                                run.cache_salt,
                                bs,
                            );
                        }
                        run.sub_start = next_sub_end;
                        run.sub_end = next_sub_end;
                        if run.sub_start >= run.unit_end {
                            return Ok(ScheduledPrefillPass::Done(final_logits.take()));
                        }
                        continue;
                    }
                    self.begin_muse_prefill_subslice(
                        &mut run,
                        source,
                        next_sub_end,
                        uses_state_disk,
                        bs,
                    )?;
                }

                if run.pending_pool_writes_snapshot.is_none() {
                    run.pending_pool_writes_snapshot = self
                        .paged
                        .as_ref()
                        .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());
                }

                let first_pos = u32::try_from(run.sub_start).map_err(|_| {
                    Error::from_reason("Muse-Glimmer prefill sub-slice start overflows u32")
                })?;
                let sub_end = run.sub_end;
                let sub_rows = sub_end.saturating_sub(run.sub_start);
                let window_layers = if cuda_contended {
                    if n_layers >= 8 { 4 } else { 1 }
                } else if metal_contended {
                    contended_metal_window_layers(n_layers, sub_rows, sub_end)
                } else if n_layers >= 16 && crate::accelerator::host_has_metal() {
                    if sub_rows <= 512 {
                        13
                    } else if sub_rows <= 1024 {
                        8
                    } else {
                        4
                    }
                } else if n_layers >= 8 {
                    4
                } else {
                    1
                };
                let mut layers_this_pass = 0usize;
                let mut prev_barrier: Option<Vec<MxArray>> = None;
                let mut prev_window_started: Option<Instant> = None;
                let _prefill_chunk_scope =
                    PrefillChunkScopeGuard::enter(run.prefill_chunk_cache.clone());

                while run.next_layer < n_layers {
                    if self
                        .turn_cancel
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed))
                    {
                        return Err(Error::from_reason("prefill cancelled"));
                    }
                    let index = run.next_layer;
                    let prev_layer: &MuseGlimmerDecoderLayer =
                        unsafe { &*self.layers.as_ptr().add(index - 1) };
                    let curr_layer: &MuseGlimmerDecoderLayer =
                        unsafe { &*self.layers.as_ptr().add(index) };
                    let prev_pending = run.pending.take().ok_or_else(|| {
                        Error::from_reason("Muse-Glimmer prefill pass missing pending state")
                    })?;
                    let (prev_out, next_normed) = prev_layer.fuse_post_ffn_with_next_norm(
                        &prev_pending,
                        curr_layer.input_layernorm(),
                    )?;
                    if run.tap_layers.contains(&(index - 1)) {
                        run.captured_taps.push(capture_prefill_tap(
                            &prev_out,
                            run.sub_start,
                            run.sub_end,
                            run.dflash2_plan,
                        )?);
                    }
                    if effective_budget.is_none() {
                        maybe_submit_muse_prefill_layer(
                            index - 1,
                            n_layers,
                            &[&prev_out, &next_normed],
                        )?;
                    }
                    let is_last_layer = index + 1 == n_layers;
                    let wants_last_tap = is_last_layer && run.tap_layers.contains(&index);
                    let skip_last_post = is_last_layer && !run.is_final_sub && !wants_last_tap;
                    let trim_last_row = is_last_layer
                        && run.is_final_sub
                        && !wants_last_tap
                        && run.sub_end.saturating_sub(run.sub_start) > 1;
                    let next_pending = {
                        let paged = self.paged.as_mut().ok_or_else(|| {
                            Error::from_reason("Muse-Glimmer paged runtime disappeared")
                        })?;
                        let route: LayerKVCacheRoute = paged
                            .routes
                            .get(index)
                            .ok_or_else(|| {
                                Error::from_reason(format!(
                                    "Muse-Glimmer paged route missing layer {index}"
                                ))
                            })?
                            .clone();
                        let window: PagedWindowSlot =
                            *paged.prefill_windows.get(route.group_id).ok_or_else(|| {
                                Error::from_reason(format!(
                                    "Muse-Glimmer paged window missing group {}",
                                    route.group_id
                                ))
                            })?;
                        let paged_idx =
                            u32::try_from(route.physical_layer_ordinal).map_err(|_| {
                                Error::from_reason(
                                    "Muse-Glimmer paged layer ordinal exceeds u32::MAX",
                                )
                            })?;
                        let adapter = paged
                            .coordinator
                            .adapter_mut(route.group_id)
                            .map_err(Error::from_reason)?;
                        if skip_last_post {
                            curr_layer.forward_paged_prefill_pre_normed_kv_only(
                                &next_normed,
                                adapter,
                                paged_idx,
                                first_pos,
                            )?;
                            None
                        } else if trim_last_row {
                            Some(
                                curr_layer.forward_paged_prefill_pre_normed_pending_last_only(
                                    &prev_out,
                                    &next_normed,
                                    adapter,
                                    paged_idx,
                                    first_pos,
                                    first_pos,
                                    window,
                                )?,
                            )
                        } else {
                            Some(curr_layer.forward_paged_pre_normed_pending(
                                &prev_out,
                                &next_normed,
                                adapter,
                                paged_idx,
                                first_pos,
                                first_pos,
                                true,
                                window,
                            )?)
                        }
                    };
                    run.pending = next_pending;
                    run.next_layer = index + 1;
                    layers_this_pass += 1;

                    // Contended budget check every `window_layers` (4 layers on 52-layer model;
                    // 1 layer on tiny test models). Uses double-buffered 1-window async overlap
                    // on Metal & CUDA so CPU graph construction overlaps GPU execution while
                    // bounding each pass near `budget` ms (~100 ms) and isolating KV writes
                    // cleanly before yielding back to interleaved decode steps.
                    let at_window = run.next_layer < n_layers
                        && run.next_layer.is_multiple_of(window_layers)
                        && (layers_this_pass >= window_layers
                            || (run.next_layer == window_layers
                                && layers_this_pass >= window_layers.saturating_sub(1)));
                    if let Some(budget) = effective_budget
                        && at_window
                    {
                        let pause_before_final_capture =
                            run.next_layer.saturating_add(window_layers) >= n_layers && {
                                let sub_end_u32 = u32::try_from(sub_end).unwrap_or(u32::MAX);
                                let will_capture_sync = run.folded_junction.is_some()
                                    || (run.reuse_cache
                                        && uses_state_disk
                                        && !run.is_final_sub
                                        && sub_end < source.len()
                                        && self.will_capture_prefill_boundary(
                                            seq_id,
                                            source.len(),
                                            sub_end_u32,
                                            bs,
                                        ));
                                MusePrefillRun::should_pause_before_final_capture_window(
                                    run.next_layer,
                                    window_layers,
                                    n_layers,
                                    layers_this_pass,
                                    will_capture_sync,
                                )
                            };
                        let live_pending = run.pending.as_ref().ok_or_else(|| {
                            Error::from_reason("Muse-Glimmer prefill pass missing live pending")
                        })?;
                        let mut to_eval: Vec<&MxArray> =
                            Vec::with_capacity(2 + run.captured_taps.len());
                        to_eval.push(&live_pending.h_mid);
                        to_eval.push(&live_pending.mlp_out);
                        for tap in &run.captured_taps {
                            if !tap.is_available() {
                                to_eval.push(tap);
                            }
                        }

                        if !cuda_contended && crate::accelerator::supports_async_overlap() {
                            let pool_writes = self.collect_pending_pool_write_arrays();
                            let mut combined: Vec<&MxArray> =
                                Vec::with_capacity(to_eval.len() + pool_writes.len());
                            combined.extend_from_slice(&to_eval);
                            for arr in &pool_writes {
                                if !arr.is_available() {
                                    combined.push(arr);
                                }
                            }
                            if let Some(prev) = prev_barrier.take() {
                                // Submit the current window asynchronously FIRST on the same
                                // Metal GPU stream FIFO so GPU execution flows directly from
                                // `prev` into `combined` with zero idle gap while CPU awaits
                                // `prev`.
                                MxArray::flush_graph_barrier_with_context(
                                    &combined,
                                    "muse_prefill_pass_barrier",
                                )?;
                                self.mark_all_pending_pool_writes_submitted();
                                let prev_refs: Vec<&MxArray> = prev.iter().collect();
                                MxArray::eval_arrays_with_context(
                                    &prev_refs,
                                    "muse_prefill_pass_prev_barrier",
                                )?;
                                let after_prev = Instant::now();
                                let prev_ms = prev_window_started.take().map_or_else(
                                    || {
                                        after_prev.duration_since(window_started).as_secs_f64()
                                            * 1000.0
                                    },
                                    |t0| after_prev.duration_since(t0).as_secs_f64() * 1000.0,
                                );
                                run.last_window_ms = Some(prev_ms);
                                run.last_window_rows = sub_rows;
                                run.last_window_layers = window_layers;
                                let elapsed_ms = pass_started.elapsed().as_secs_f64() * 1000.0;
                                if pause_before_final_capture
                                    || elapsed_ms >= budget * 0.75
                                    || elapsed_ms + prev_ms >= budget * 0.75
                                    || elapsed_ms + 2.0 * prev_ms >= budget * 1.5
                                {
                                    MxArray::eval_arrays_with_context(
                                        &combined,
                                        "muse_prefill_pass_pause",
                                    )?;
                                    run.unsettled_async_from = None;
                                    let curr_ms = after_prev.elapsed().as_secs_f64() * 1000.0;
                                    run.record_window_ms(
                                        0.5 * (prev_ms + curr_ms),
                                        sub_rows,
                                        window_layers,
                                    );
                                    return Ok(ScheduledPrefillPass::Paused);
                                }
                                prev_barrier =
                                    Some(combined.iter().map(|&arr| arr.clone()).collect());
                                prev_window_started = Some(after_prev);
                                window_started = after_prev;
                            } else {
                                let elapsed_ms = pass_started.elapsed().as_secs_f64() * 1000.0;
                                let estimated_window_ms = scaled_contended_window_ms(
                                    run.last_window_ms,
                                    run.last_window_rows,
                                    run.last_window_layers,
                                    sub_rows,
                                    window_layers,
                                );
                                let known_heavy = contended_window_known_heavy(
                                    elapsed_ms,
                                    estimated_window_ms,
                                    budget,
                                );
                                if known_heavy || pause_before_final_capture {
                                    // Single-window pause when elapsed wall time already
                                    // reached the pause budget, a measured prior window shows
                                    // double-buffering a second window would blow past the
                                    // decode-gap cap, or the upcoming final window will run
                                    // synchronous boundary capture (`48..52 + draft.fc +
                                    // ~87.3 MiB capture`) and must get its own fresh pass;
                                    // otherwise submit Window 0 asynchronously so Window 1
                                    // overlaps with Window 0 on the Metal FIFO.
                                    MxArray::eval_arrays_with_context(
                                        &combined,
                                        "muse_prefill_pass_pause",
                                    )?;
                                    self.mark_all_pending_pool_writes_submitted();
                                    run.unsettled_async_from = None;
                                    run.record_window_ms(
                                        window_started.elapsed().as_secs_f64() * 1000.0,
                                        sub_rows,
                                        window_layers,
                                    );
                                    return Ok(ScheduledPrefillPass::Paused);
                                }
                                MxArray::flush_graph_barrier_with_context(
                                    &combined,
                                    "muse_prefill_pass_barrier",
                                )?;
                                self.mark_all_pending_pool_writes_submitted();
                                prev_barrier =
                                    Some(combined.iter().map(|&arr| arr.clone()).collect());
                                prev_window_started = Some(window_started);
                                window_started = Instant::now();
                            }
                        } else if crate::accelerator::cuda_ops_available() {
                            if let Some(prev) = prev_barrier.take() {
                                MxArray::async_eval_arrays_with_context(
                                    &to_eval,
                                    "muse_prefill_pass_barrier",
                                )?;
                                let prev_refs: Vec<&MxArray> = prev.iter().collect();
                                MxArray::eval_arrays_with_context(
                                    &prev_refs,
                                    "muse_prefill_pass_prev_barrier",
                                )?;
                                let after_prev = Instant::now();
                                let prev_ms = prev_window_started.take().map_or_else(
                                    || {
                                        after_prev.duration_since(window_started).as_secs_f64()
                                            * 1000.0
                                    },
                                    |t0| after_prev.duration_since(t0).as_secs_f64() * 1000.0,
                                );
                                run.last_window_ms = Some(prev_ms);
                                run.last_window_rows = sub_rows;
                                run.last_window_layers = window_layers;
                                let elapsed_ms = pass_started.elapsed().as_secs_f64() * 1000.0;
                                if pause_before_final_capture
                                    || elapsed_ms >= budget * 0.75
                                    || elapsed_ms + prev_ms >= budget * 0.75
                                    || elapsed_ms + 2.0 * prev_ms >= budget * 1.5
                                {
                                    MxArray::eval_arrays_with_context(
                                        &to_eval,
                                        "muse_prefill_pass_pause",
                                    )?;
                                    if let Some(rt) = self.paged.as_mut() {
                                        rt.coordinator
                                            .eval_pending_pool_writes_all()
                                            .map_err(Error::from_reason)?;
                                    }
                                    run.unsettled_async_from = None;
                                    let curr_ms = after_prev.elapsed().as_secs_f64() * 1000.0;
                                    run.record_window_ms(
                                        0.5 * (prev_ms + curr_ms),
                                        sub_rows,
                                        window_layers,
                                    );
                                    return Ok(ScheduledPrefillPass::Paused);
                                }
                                prev_barrier =
                                    Some(to_eval.iter().map(|&arr| arr.clone()).collect());
                                prev_window_started = Some(after_prev);
                                window_started = after_prev;
                            } else {
                                let elapsed_ms = pass_started.elapsed().as_secs_f64() * 1000.0;
                                let estimated_window_ms = scaled_contended_window_ms(
                                    run.last_window_ms,
                                    run.last_window_rows,
                                    run.last_window_layers,
                                    sub_rows,
                                    window_layers,
                                );
                                let known_heavy = contended_window_known_heavy(
                                    elapsed_ms,
                                    estimated_window_ms,
                                    budget,
                                );
                                if known_heavy || pause_before_final_capture {
                                    MxArray::eval_arrays_with_context(
                                        &to_eval,
                                        "muse_prefill_pass_pause",
                                    )?;
                                    if let Some(rt) = self.paged.as_mut() {
                                        rt.coordinator
                                            .eval_pending_pool_writes_all()
                                            .map_err(Error::from_reason)?;
                                    }
                                    run.unsettled_async_from = None;
                                    run.record_window_ms(
                                        window_started.elapsed().as_secs_f64() * 1000.0,
                                        sub_rows,
                                        window_layers,
                                    );
                                    return Ok(ScheduledPrefillPass::Paused);
                                }
                                MxArray::async_eval_arrays_with_context(
                                    &to_eval,
                                    "muse_prefill_pass_barrier",
                                )?;
                                prev_barrier =
                                    Some(to_eval.iter().map(|&arr| arr.clone()).collect());
                                prev_window_started = Some(window_started);
                                window_started = Instant::now();
                            }
                        } else {
                            MxArray::eval_arrays_with_context(
                                &to_eval,
                                "muse_prefill_pass_barrier",
                            )?;
                            if let Some(rt) = self.paged.as_mut() {
                                rt.coordinator
                                    .eval_pending_pool_writes_all()
                                    .map_err(Error::from_reason)?;
                            }
                            run.unsettled_async_from = None;
                            if pause_before_final_capture
                                || pass_started.elapsed().as_secs_f64() * 1000.0 >= budget
                            {
                                return Ok(ScheduledPrefillPass::Paused);
                            }
                        }
                    }
                }

                let sub_start_before_finish = run.sub_start;
                let (sub_logits, settled_all_groups_sync) =
                    self.finish_muse_prefill_subslice(&mut run, source, uses_state_disk, bs)?;
                if sub_logits.is_some() {
                    final_logits = sub_logits;
                }
                let had_prev_barrier = prev_barrier.is_some();
                if effective_budget.is_some()
                    && let Some(prev) = prev_barrier.take()
                {
                    #[cfg(any(test, feature = "test-hooks"))]
                    let force_prev_barrier =
                        TEST_FORCE_PREFILL_PREV_BARRIER_EVAL.with(std::cell::Cell::get);
                    #[cfg(not(any(test, feature = "test-hooks")))]
                    let force_prev_barrier = false;
                    let prev_already_available =
                        !force_prev_barrier && prev.iter().all(MxArray::is_available);
                    if !prev_already_available {
                        run.unsettled_async_from = Some(
                            run.unsettled_async_from
                                .map_or(sub_start_before_finish, |p| {
                                    p.min(sub_start_before_finish)
                                }),
                        );
                        let prev_refs: Vec<&MxArray> = prev.iter().collect();
                        MxArray::eval_arrays_with_context(
                            &prev_refs,
                            "muse_prefill_pass_prev_barrier",
                        )?;
                    }
                    if settled_all_groups_sync {
                        run.unsettled_async_from = None;
                        run.pending_pool_writes_snapshot = None;
                    }
                    let after_prev = Instant::now();
                    let raw_ms = prev_window_started.take().map_or_else(
                        || after_prev.duration_since(window_started).as_secs_f64() * 1000.0,
                        |t0| after_prev.duration_since(t0).as_secs_f64() * 1000.0,
                    );
                    let measured_ms = if prev_already_available {
                        raw_ms * 0.5
                    } else {
                        raw_ms
                    };
                    run.record_window_ms(measured_ms, sub_rows, window_layers);
                    window_started = after_prev;
                } else if settled_all_groups_sync {
                    run.unsettled_async_from = None;
                    run.pending_pool_writes_snapshot = None;
                }
                if run.sub_start >= run.unit_end {
                    return Ok(ScheduledPrefillPass::Done(final_logits.take()));
                }
                if let Some(budget) = effective_budget {
                    let elapsed_ms = pass_started.elapsed().as_secs_f64() * 1000.0;
                    // Estimate the UPCOMING sub-slice's window time (not the finished slice's)
                    // so a transition from a short split (e.g. 768) to a larger slice (e.g. 1280)
                    // accurately trips the inter-subslice pause before exceeding the decode budget.
                    let upcoming_sub_end = if run.reuse_cache && uses_state_disk {
                        let extra = self
                            .paged
                            .as_ref()
                            .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id));
                        let structural: Vec<u32> = extra
                            .map(|set| set.structural.iter().copied().collect())
                            .unwrap_or_default();
                        let chunk_size = u32::try_from(self.prefill_chunk_size())
                            .unwrap_or(u32::MAX)
                            .max(1);
                        prefill_sub_boundaries_with_chunk_size(
                            run.sub_start,
                            run.unit_end,
                            source.len(),
                            bs,
                            chunk_size,
                            &structural,
                            extra,
                        )[0]
                    } else {
                        run.unit_end
                    };
                    let upcoming_cap = if cuda_contended {
                        Some(contended_cuda_subslice_tokens(run.sub_start))
                    } else if metal_contended {
                        Some(contended_metal_subslice_tokens(run.sub_start))
                    } else {
                        None
                    };
                    let upcoming_sub_end = if let Some(cap) = upcoming_cap
                        && upcoming_sub_end.saturating_sub(run.sub_start) > cap
                    {
                        let bs_usize = bs as usize;
                        let keep_folded_tail = upcoming_sub_end == source.len()
                            && upcoming_sub_end.saturating_sub(run.sub_start)
                                <= cap.saturating_add(bs_usize);
                        if keep_folded_tail {
                            upcoming_sub_end
                        } else {
                            let raw_cap = run.sub_start.saturating_add(cap);
                            let aligned = if bs_usize > 1 {
                                let down = (raw_cap / bs_usize) * bs_usize;
                                if down > run.sub_start { down } else { raw_cap }
                            } else {
                                raw_cap
                            };
                            aligned.min(upcoming_sub_end)
                        }
                    } else {
                        upcoming_sub_end
                    };
                    let upcoming_rows = upcoming_sub_end.saturating_sub(run.sub_start);
                    let upcoming_window_layers = if cuda_contended {
                        if n_layers >= 8 { 4 } else { 1 }
                    } else if metal_contended {
                        contended_metal_window_layers(n_layers, upcoming_rows, upcoming_sub_end)
                    } else if n_layers >= 16 && crate::accelerator::host_has_metal() {
                        if upcoming_rows <= 512 {
                            13
                        } else if upcoming_rows <= 1024 {
                            8
                        } else {
                            4
                        }
                    } else if n_layers >= 8 {
                        4
                    } else {
                        1
                    };
                    let estimated_window_ms = scaled_contended_window_ms(
                        run.last_window_ms,
                        run.last_window_rows,
                        run.last_window_layers,
                        upcoming_rows,
                        upcoming_window_layers,
                    );
                    let should_pause_subslice = MusePrefillRun::should_pause_between_subslices(
                        cuda_contended,
                        elapsed_ms,
                        estimated_window_ms,
                        budget,
                        run.unsettled_async_from.is_some(),
                        upcoming_rows,
                    );
                    if should_pause_subslice {
                        if !cuda_contended && crate::accelerator::supports_async_overlap() {
                            let had_pending = !self.collect_pending_pool_write_arrays().is_empty();
                            #[cfg(any(test, feature = "test-hooks"))]
                            let force_subslice_pause_eval =
                                TEST_FORCE_PREFILL_PREV_BARRIER_EVAL.with(std::cell::Cell::get);
                            #[cfg(not(any(test, feature = "test-hooks")))]
                            let force_subslice_pause_eval = false;
                            if force_subslice_pause_eval && !had_pending {
                                #[cfg(any(test, feature = "test-hooks"))]
                                {
                                    let dirty =
                                        self.collect_dirty_pending_pool_write_arrays_for_test();
                                    if !dirty.is_empty() {
                                        let refs: Vec<&MxArray> = dirty.iter().collect();
                                        MxArray::eval_arrays_with_context(
                                            &refs,
                                            "muse_prefill_pass_subslice_pause",
                                        )?;
                                    }
                                    self.mark_all_pending_pool_writes_submitted();
                                }
                            } else {
                                self.eval_pending_pool_writes_batched_all(
                                    "muse_prefill_pass_subslice_pause",
                                )?;
                            }
                            run.unsettled_async_from = None;
                            run.pending_pool_writes_snapshot = None;
                            if had_pending {
                                let tail_ms = window_started.elapsed().as_secs_f64() * 1000.0;
                                let recorded_ms = if had_prev_barrier {
                                    run.last_window_ms.map_or(tail_ms, |p| p.max(tail_ms))
                                } else {
                                    tail_ms
                                };
                                let recorded_layers = if had_prev_barrier {
                                    window_layers
                                } else {
                                    n_layers.saturating_sub(pass_start_layer).max(1)
                                };
                                run.record_window_ms(recorded_ms, sub_rows, recorded_layers);
                            } else if !had_prev_barrier {
                                let tail_ms = window_started.elapsed().as_secs_f64() * 1000.0;
                                let recorded_layers =
                                    n_layers.saturating_sub(pass_start_layer).max(1);
                                run.record_window_ms(tail_ms, sub_rows, recorded_layers);
                            }
                        }
                        return Ok(ScheduledPrefillPass::Paused);
                    }
                }
            }
        })();

        match pass_res {
            Ok(ScheduledPrefillPass::Done(logits)) => {
                if effective_budget.is_some()
                    && let Some(ms) = run.last_window_ms
                {
                    self.record_contended_prefill_window(
                        ms,
                        run.last_window_rows,
                        run.last_window_layers,
                    );
                }
                Ok(ScheduledPrefillPass::Done(logits))
            }
            Ok(ScheduledPrefillPass::Paused) => {
                if effective_budget.is_some()
                    && let Some(ms) = run.last_window_ms
                {
                    self.record_contended_prefill_window(
                        ms,
                        run.last_window_rows,
                        run.last_window_layers,
                    );
                }
                run.pending_pool_writes_snapshot = None;
                self.prefill_runs.insert(seq_id, run);
                Ok(ScheduledPrefillPass::Paused)
            }
            Err(err) => {
                let progressed = run.sub_start;
                self.prefill_runs.insert(seq_id, run);
                let _ = self.abort_prefill_run(seq_id);
                // Defense in depth: never return an `is_paged_allocation_blocked` error after
                // partial sub-slice progress, because the shared scheduler treats that as zero
                // progress and retries from the original `start` offset.
                if progressed > start && is_paged_allocation_blocked(&err.reason) {
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer prefill sub-slice invariant violation for seq {seq_id}: \
                         unexpected block shortage after advancing cursor from {start} to {progressed}"
                    )));
                }
                Err(err)
            }
        }
    }

    /// True when registering `boundary` on `leader_seq` can still produce a
    /// complete DFlash2 `DraftContextWindow` covering `[boundary - W, boundary)`
    /// (or when DFlash2 is not loaded).
    ///
    /// Rejects dynamic shared breaks whose required trailing `W` rows intersect
    /// already-skipped rows in either a previously completed sub-slice or the
    /// currently in-flight sub-slice's frozen [`Dflash2PrefillSlicePlan`], so
    /// coalescing never publishes a drafterless StateStore entry that would
    /// downgrade followers (and future prefix hits) to AR decode.
    fn can_cover_dflash2_window_for_break(
        &self,
        leader_seq: SeqId,
        boundary: u32,
        committed: u32,
    ) -> bool {
        let Some(ref draft) = self.dflash2 else {
            return true;
        };
        let draft_window = draft.config.sliding_window;
        if draft_window == 0 {
            return true;
        }
        let boundary_us = boundary as usize;
        let needed_begin = boundary_us.saturating_sub(draft_window);
        let run = self.prefill_runs.get(&leader_seq);

        // 1. Check the currently in-flight sub-slice `[run.sub_start..run.sub_end)`.
        let completed_end = if let Some(run) = run
            && run.recorded_in_sub
        {
            if needed_begin < run.sub_end {
                let req_in_sub = needed_begin.max(run.sub_start);
                let covered_from = match run.dflash2_plan {
                    Some(plan) if plan.capture_taps && plan.record_draft_window => plan.fuse_from,
                    _ => run.sub_end,
                };
                if covered_from > req_in_sub {
                    return false;
                }
            }
            run.sub_start
        } else {
            committed as usize
        };

        // 2. Check already-completed prefix `[0..completed_end)` when the required
        //    DFlash2 window reaches strictly before `completed_end`.
        if needed_begin < completed_end {
            let has_completed_rows = self
                .paged
                .as_ref()
                .and_then(|rt| rt.draft_windows.get(&leader_seq))
                .is_some_and(|dw| {
                    (dw.begin() as usize) <= needed_begin && (dw.end() as usize) >= completed_end
                });
            if !has_completed_rows {
                return false;
            }
        }

        true
    }
}

impl DualLaneChatBarrier for MuseGlimmerInner {
    const LAYOUT_CONFLICT_ERROR: Option<&'static str> = Some(
        "Muse-Glimmer cannot switch a live cache owner between paged AR and flat DFlash layouts; start a new session",
    );

    fn prepare_reset_barrier(&mut self) {
        self.select_ownerless_lane(self.paged.is_none());
    }

    fn command_uses_flat_lane(&self, command: &ChatCmd) -> bool {
        self.requires_flat_lane(command)
    }

    fn prepare_ownerless_barrier(&mut self, flat_lane: bool) {
        self.select_ownerless_lane(flat_lane);
    }

    fn owner_has_flat_state(state: &Self::OwnerState) -> bool {
        state.flat_caches.is_some()
    }

    fn install_flat_owner_state(&mut self, state: Self::OwnerState) {
        self.install_flat_owner_caches(state.flat_caches);
        self.dflash_context = state.dflash_context;
        self.cached_token_history = state.history;
    }

    fn capture_flat_owner_state(&mut self) -> Self::OwnerState {
        MuseOwnerState {
            history: self.cached_token_history.clone(),
            flat_caches: Some(self.take_flat_owner_caches()),
            dflash_context: self.dflash_context.take(),
        }
    }

    fn install_paged_owner_state(&mut self, seq_id: SeqId, state: Self::OwnerState) {
        self.set_active_paged_owner(seq_id);
        self.cached_token_history = state.history;
    }

    fn capture_paged_owner_state(&mut self) -> Self::OwnerState {
        MuseOwnerState {
            history: self.cached_token_history.clone(),
            flat_caches: None,
            dflash_context: None,
        }
    }
}

impl HybridSchedulerBackend for MuseGlimmerInner {
    type FamilyCommand = MuseFamilyCommand;
    type RestoreTicket = MuseRestore;
    type OwnerState = MuseOwnerState;
    type StepExecutor<'a> = HybridStepExecutor<'a, Self>;

    const SCHEDULER_NAME: &'static str = "Muse-Glimmer";

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        self.paged.as_ref().map(|paged| {
            let _admitted_decode_windows: &[PagedWindowSlot] = &paged.decode_windows;
            paged.coordinator.full_adapter()
        })
    }

    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        self.paged
            .as_mut()
            .map(|paged| paged.coordinator.full_adapter_mut())
    }

    fn pool_grow_totals(&self) -> Option<crate::profiling::PoolGrowStats> {
        self.paged
            .as_ref()
            .map(|rt| rt.coordinator.pool_grow_totals())
    }

    fn scheduler_capacity(&self) -> usize {
        self.paged.as_ref().map_or(1, |paged| {
            paged.coordinator.max_concurrent_sequences().max(1) as usize
        })
    }

    fn scheduler_prefill_slice_tokens(&self) -> u32 {
        self.paged
            .as_ref()
            .map_or_else(super::super::memory::default_prefill_chunk_rows, |rt| {
                (rt.prefill_chunk_size as u32).max(1)
            })
    }

    fn scheduler_has_cold_tier(&self) -> bool {
        self.paged
            .as_ref()
            .is_some_and(|rt| rt.state_store.disk.is_some())
    }

    fn wired_residency(&self) -> Option<Arc<WiredResidency>> {
        self.wired.clone()
    }

    fn reclaims_in_order(&self) -> bool {
        self.memory_registration.is_some()
    }

    fn measured_prefill_cut(&self) -> Option<MeasuredConfig> {
        self.memory_registration.as_ref().map(|_| MeasuredConfig {
            native_window: self.effective_context_limit(),
            decode_share: self.decode_share,
        })
    }

    fn measured_prefill_pass_ms(&self) -> u32 {
        if crate::accelerator::cuda_ops_available() {
            65
        } else {
            120
        }
    }

    fn measured_max_prefill_lanes(&self) -> usize {
        1
    }

    fn measured_decode_share_per_extra_lane(&self) -> f64 {
        0.25
    }

    fn memory_model(&self) -> u64 {
        self.memory_registration
            .as_ref()
            .map_or(0, ModelGuard::model_id)
    }

    fn memory_governor(&self) -> Option<&'static Governor> {
        self.memory_registration.as_ref().map(ModelGuard::governor)
    }

    fn memory_accounts(&self) -> Option<MemoryAccounts> {
        let rt = self.paged.as_ref()?;
        let kv = rt.coordinator.pool_allocated_bytes().unwrap_or(0);
        let states = rt
            .state_store
            .total_ram_bytes()
            .saturating_add(rt.state_store.retained_restore_bytes())
            .saturating_add(self.draft_resident_bytes());
        Some(MemoryAccounts {
            kv,
            states,
            embeddings: 0,
        })
    }

    fn dflash2_state_status(&self) -> Option<DFlash2StateStatus> {
        let rt = self.paged.as_ref()?;
        rt.uses_state_disk().then(|| rt.state_store.status())
    }

    fn sync_state_marks(&mut self) {
        if let Some(rt) = self.paged.as_ref()
            && rt.uses_state_disk()
        {
            rt.state_store.sync_marks(&rt.coordinator);
        }
    }

    fn set_active_scheduled_seqs(&mut self, active: &[SeqId]) {
        if let Some(rt) = self.paged.as_mut() {
            rt.active_scheduled_seqs.clear();
            rt.active_scheduled_seqs.extend(active.iter().copied());
        }
    }

    fn tick_state_disk(&mut self, tick: Tick) -> bool {
        self.tick_state_disk_inner(tick, false)
    }

    fn hold_state_tier(&mut self) -> Option<crate::disk_tier::state_disk::HeldTier> {
        let recency = Arc::clone(&self.cache_recency);
        let rt = self.paged.as_mut()?;
        rt.state_store.disk.as_ref()?;
        let mut stand_in = MuseStateStore::new_ram_only(
            rt.coordinator.full_adapter().block_size().max(1),
            recency,
        );
        if let Some(geometry) = rt.state_store.geometry.clone() {
            stand_in.set_geometry(geometry);
        }
        stand_in.set_ram_cap(rt.state_store.ram_cap());
        let store = std::mem::replace(&mut rt.state_store, stand_in);
        let cold = rt.coordinator.full_adapter_mut().take_cold_tier();
        rt.state_store.sync_marks(&rt.coordinator);
        Some(crate::disk_tier::state_disk::HeldTier::new(HeldMuseTier {
            store,
            cold,
        }))
    }

    fn release_state_tier(&mut self, held: crate::disk_tier::state_disk::HeldTier) {
        let (Some(HeldMuseTier { store, cold }), Some(rt)) =
            (held.downcast::<HeldMuseTier>(), self.paged.as_mut())
        else {
            return;
        };
        rt.state_store = store;
        if let Some(cold) = cold {
            rt.coordinator.full_adapter_mut().set_cold_tier(cold);
        }
        rt.coordinator
            .full_adapter_mut()
            .clear_suppress_cold_restore_once();
        rt.state_store.sync_marks(&rt.coordinator);
    }

    fn set_pool_growth_hold(&mut self, hold: bool) {
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        for gid in 0..rt.coordinator.groups().len() {
            if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                adapter.set_growth_hold(hold);
            }
        }
    }

    fn warm_state_restore(&mut self, _seq_id: SeqId) -> Result<bool> {
        let Some(draft) = self.dflash2.as_ref() else {
            return Ok(false);
        };
        let width = draft.config.context_width();
        let slots = draft.config.sliding_window as u32;
        if width == 0 || slots == 0 || self.paged.is_none() {
            return Ok(false);
        }
        let mut window =
            crate::models::qwen3_5::draft_context::DraftContextWindow::new(width, slots)?;
        let rows = MxArray::zeros(
            &[1, i64::from(slots), i64::from(width)],
            Some(crate::array::DType::BFloat16),
        )?;
        window.store_rows(&rows, 0)?;
        let snapshot = window.detach_snapshot()?;
        let packed = PackedDraftWindow::from_window(&snapshot)?;
        let mut restored =
            crate::models::qwen3_5::draft_context::DraftContextWindow::new(width, slots)?;
        if !packed.load_into(&mut restored)? {
            return Err(Error::from_reason(
                "Muse-Glimmer load warm-up: the draft window did not restore",
            ));
        }
        restored.load_rows(0, slots)?.eval();
        window.host_bytes()?;
        Ok(true)
    }

    fn warmup_classes_draft(&self) -> bool {
        self.supports_scheduled_speculation()
    }

    fn warmup_state_rows(&self) -> Vec<(&'static str, Vec<u64>)> {
        let Some(rt) = self.paged.as_ref() else {
            return Vec::new();
        };
        let sliding = rt
            .coordinator
            .sliding_adapter()
            .and_then(|adapter| adapter.block_telemetry().ok());
        vec![
            (
                "sliding pool",
                sliding.as_ref().map_or_else(Vec::new, |blocks| {
                    vec![
                        u64::from(blocks.total_blocks),
                        u64::from(blocks.allocated_blocks),
                        u64::from(blocks.evictable_blocks),
                        u64::from(blocks.reclaimable_blocks),
                    ]
                }),
            ),
            ("state store", rt.state_store.warmup_reads()),
            ("state tier", rt.state_store.tier_warmup_reads()),
            (
                "draft lanes",
                vec![
                    self.scheduled_dflash_states.len() as u64,
                    self.dflash2_turn_contexts.len() as u64,
                ],
            ),
        ]
    }

    fn per_sequence_entries(&self) -> usize {
        let multi_tree_entries = self
            .open_multi_lane_tree
            .as_ref()
            .map_or(0, |w| w.lanes.len())
            + self
                .prefetched_multi_lane_tree
                .as_ref()
                .map_or(0, |p| p.entries.len());
        let Some(rt) = self.paged.as_ref() else {
            return self.dflash2_turn_contexts.len()
                + self.scheduled_dflash_states.len()
                + self.prefill_runs.len()
                + multi_tree_entries;
        };
        let adapters = rt.coordinator.full_adapter().per_sequence_entries()
            + rt.coordinator
                .sliding_adapter()
                .map_or(0, PagedKVCacheAdapter::per_sequence_entries);
        adapters
            + rt.draft_windows.len()
            + rt.block_boundary_draft_window.len()
            + rt.restored_draft_windows.len()
            + rt.seq_reuse_cache.len()
            + rt.seq_cache_salt.len()
            + rt.seq_extra_capture_boundaries.len()
            + rt.active_scheduled_seqs.len()
            + rt.state_store.per_sequence_entries()
            + self.sliding_cold_checkpoints.len()
            + self.dflash2_turn_contexts.len()
            + self.scheduled_dflash_states.len()
            + self.prefill_runs.len()
            + multi_tree_entries
    }

    fn victim_units(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
        self.muse_victim_units(query, kept)
    }

    fn take_victim(&mut self, query: &VictimQuery, victim: &Victim, kept: &[u32]) -> LedgerTaken {
        self.muse_take_victim(query, victim, kept)
    }

    fn claim_step_rows(state: &mut HybridSchedulerState<Self>, plan: &StepPlan) -> StepClaims {
        state.inner.maybe_recover_quarantined_kv_blocks();
        if let Some(rt) = state.inner.paged.as_mut() {
            for row in &plan.rows {
                rt.active_scheduled_seqs.insert(row.seq_id);
            }
        }
        let claims = if state.inner.reclaims_in_order() {
            state.claim_rows_in_order(plan)
        } else {
            StepClaims::granted(plan)
        };
        let decode_row_count = plan
            .rows
            .iter()
            .filter(|r| !r.cancel_snapshot && r.kind == StepKind::Decode)
            .count();
        let tree_decode_step = (1..=MUSE_WAVE_LANES).contains(&decode_row_count);
        for (row, grant) in plan.rows.iter().zip(&claims.grants) {
            if row.cancel_snapshot || grant.is_some() {
                continue;
            }
            if row.kind == StepKind::Decode && state.decode_row_pending_ends_turn(row.seq_id) {
                continue;
            }
            let target_total = match row.kind {
                StepKind::Prefill => row.token_start.saturating_add(row.num_tokens),
                StepKind::Decode => {
                    let cur = state
                        .inner
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.coordinator.request_token_count_all(row.seq_id).ok())
                        .unwrap_or(row.token_start);
                    let lookahead = scheduled_decode_swa_lookahead(
                        &state.inner,
                        state.running_turn(row.seq_id),
                        row,
                        tree_decode_step,
                    );
                    if lookahead == 0 {
                        continue;
                    }
                    cur.saturating_add(lookahead)
                }
            };
            let row_claim = state
                .running_turn(row.seq_id)
                .and_then(|turn| turn.payload.claim.as_ref().map(ClaimHandle::claim));
            let fallback_claim = if row_claim.is_none() {
                state.inner.memory_registration.as_ref().and_then(|guard| {
                    let gov = guard.governor();
                    gov.scope_claim().is_none().then(|| {
                        gov.open(
                            crate::engine::governor::governor::whole_turn_spec(0),
                            guard.model_id(),
                        )
                    })
                })
            } else {
                None
            };
            let _scope = row_claim
                .or_else(|| fallback_claim.as_ref().map(ClaimHandle::claim))
                .map(Scope::enter);
            state
                .inner
                .ensure_swa_headroom_for_total(row.seq_id, target_total);
            if row.kind == StepKind::Prefill
                && plan.rows.len() == 1
                && row.token_start == 0
                && let Some(turn) = state.running_turn(row.seq_id)
            {
                let total_prompt = turn
                    .payload
                    .preemption_replay
                    .as_ref()
                    .map_or(turn.payload.prompt_tokens.len(), |r| r.tokens.len());
                state
                    .inner
                    .maybe_pregrow_swa_for_async_prefill(row.seq_id, total_prompt);
            }
        }
        claims
    }

    fn scheduler_books_on_demand(&self) -> bool {
        self.memory_registration.is_some()
    }

    fn scheduler_output_budget_is_rest_of_window(&self) -> bool {
        self.memory_registration.is_some()
    }

    fn planned_turn_window(&self, _speculative: bool) -> Option<u32> {
        Some(self.effective_context_limit())
    }

    fn reset_owner_on_session_start(&self) -> bool {
        true
    }

    fn release_scheduled_cache(&mut self, seq_id: SeqId) -> Result<()> {
        self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
        self.release_scheduled_dflash_for(seq_id);
        let result = self
            .release_paged_request(seq_id)
            .map(|_| ())
            .map_err(Error::from_reason);
        self.maybe_trim_cuda_on_idle();
        result
    }

    fn scheduled_turn_closed(&mut self, seq_id: SeqId) {
        let _ = self.abort_prefill_run(seq_id);
        self.park_scheduled_dflash(seq_id);
        if let Some(rt) = self.paged.as_mut() {
            rt.active_scheduled_seqs.remove(&seq_id);
            rt.seq_extra_capture_boundaries.remove(&seq_id);
            rt.state_store.end_seq_use(seq_id);
            rt.state_store.clear_seq_checkpoint(seq_id);
        }
        let has_other_active = self
            .paged
            .as_ref()
            .is_some_and(|rt| !rt.active_scheduled_seqs.is_empty() || rt.exclusive_turn_active);
        let _ = self.tick_state_disk_inner(Tick::Full { command_pages: 0 }, !has_other_active);
        self.maybe_trim_cuda_on_idle();
    }

    fn preempt_scheduled_cache(
        &mut self,
        seq_id: SeqId,
        cache_salt: u64,
        _mode: PreemptionMode,
    ) -> Result<()> {
        let prefill_fence_ok = self.abort_prefill_run(seq_id);
        self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
        self.release_scheduled_dflash_for(seq_id);
        let has_quarantine_fault = !prefill_fence_ok
            || self
                .paged
                .as_ref()
                .is_some_and(|rt| rt.coordinator.has_quarantined_blocks_any());
        if !has_quarantine_fault {
            let now = self.governor_now();
            let capture_info = self.paged.as_ref().and_then(|rt| {
                if !rt.uses_state_disk() || !rt.seq_reuse_cache(seq_id) {
                    return None;
                }
                let bs = rt.coordinator.full_adapter().block_size().max(1);
                let recorded = rt.coordinator.request_token_count_all(seq_id).ok()?;
                let boundary = (recorded / bs) * bs;
                if boundary == 0 {
                    return None;
                }
                let tokens = rt
                    .coordinator
                    .full_adapter()
                    .request_tokens_for(seq_id)?
                    .to_vec();
                let class = if boundary as usize >= MUSE_WRITE_BEHIND_MIN_TOKENS {
                    StateClass::Ordinary
                } else {
                    StateClass::Checkpoint
                };
                Some((tokens, boundary, class))
            });
            if let Some((tokens, boundary, class)) = capture_info {
                self.maybe_capture_state_boundary_best_effort(
                    seq_id,
                    &tokens,
                    boundary,
                    cache_salt,
                    class,
                    CaptureOptions {
                        keep_prev_checkpoint: false,
                        enqueue_write_behind: false,
                        is_head: false,
                        now,
                    },
                );
            }
        }
        self.release_scheduled_cache(seq_id)
    }

    fn release_owner_resources(
        &mut self,
        seq_id: Option<SeqId>,
        _state: Option<&Self::OwnerState>,
    ) -> Result<()> {
        if let Some(seq_id) = seq_id {
            self.release_scheduled_cache(seq_id)?;
        }
        Ok(())
    }

    fn max_position_embeddings(&self) -> i32 {
        i32::try_from(self.effective_context_limit()).unwrap_or(i32::MAX)
    }

    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
        self.set_active_paged_owner(seq_id);
        self.paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .activate_request_all(seq_id)
            .map_err(Error::from_reason)
    }

    fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        MuseGlimmerInner::run_paged_decode_step_batched(self, rows)
    }

    fn supports_greedy_scheduled_decode(&self) -> bool {
        self.paged.is_some()
    }

    fn run_scheduled_decode_greedy(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        MuseGlimmerInner::run_paged_decode_step_batched_greedy(self, rows)
    }

    fn supports_scheduled_speculation(&self) -> bool {
        if self.paged.is_none() {
            return false;
        }
        if self.dflash2.is_some() {
            return true;
        }
        self.dflash.is_some()
            && std::env::var("MLX_SCHEDULED_DFLASH").is_ok_and(|value| value.trim() == "1")
    }

    fn supports_adaptive_scheduled_speculation(&self) -> bool {
        self.paged.is_some() && self.dflash2.is_some()
    }

    fn supports_sampled_adaptive_scheduled_speculation(&self) -> bool {
        self.paged.is_some() && self.dflash2.is_some()
    }

    fn scheduled_sampled_rows(&self) -> bool {
        self.dflash2.is_some()
    }

    fn scheduled_speculation_owners(&self) -> usize {
        self.scheduled_dflash_states.len()
    }

    fn has_scheduled_draft_owner(&self, seq: SeqId) -> bool {
        self.scheduled_dflash_states.contains_key(&seq)
    }

    fn complete_scheduled_draft_state(&self, seq_ids: &[SeqId]) -> Result<()> {
        let mut arrays = Vec::new();
        for seq in seq_ids {
            if let Some(state) = self.scheduled_dflash_states.get(seq) {
                state.context.collect_arrays(&mut arrays);
            }
        }
        arrays.retain(|arr| !arr.is_available());
        if !arrays.is_empty() {
            MxArray::eval_arrays(&arrays)?;
        }
        Ok(())
    }

    fn scheduled_draft_state_bytes(&self, total_tokens: u32) -> u64 {
        if let Some(ref draft) = self.dflash2 {
            return draft.config.lane_bytes();
        }
        let Some(draft) = self.dflash.as_ref() else {
            return 0;
        };
        let config = &draft.config;
        (config.num_hidden_layers as u64)
            .saturating_mul(config.num_key_value_heads as u64)
            .saturating_mul(config.head_dim as u64)
            .saturating_mul(8)
            .saturating_mul(
                u64::from(total_tokens)
                    .min(config.sliding_window as u64)
                    .saturating_mul(2)
                    .saturating_add(512),
            )
    }

    fn scheduled_draft_state_held_bytes(&self, total_tokens: u32) -> u64 {
        self.scheduled_draft_state_bytes(total_tokens)
    }

    fn begin_scheduled_speculation(&mut self, seq: SeqId, position: u32) -> Result<bool> {
        self.begin_scheduled_dflash(seq, position)
    }

    fn reserve_scheduled_speculation(&mut self, seq: SeqId, queries: usize) -> Result<bool> {
        use crate::engine::spec_paged::SpecPagedCache;
        super::scheduled_dflash::MuseSpecPagedCache::new(self)
            .reserve_lookahead(seq, queries)
            .map_err(Error::from_reason)
    }

    fn propose_scheduled(
        &mut self,
        seq: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &crate::engine::params::ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<crate::engine::backend::DsparkProposal> {
        self.propose_scheduled_dflash(seq, anchor, max_drafts, params, rng, confidence)
    }

    fn propose_scheduled_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<crate::engine::backend::DsparkProposal>> {
        self.propose_scheduled_dflash_batch(requests)
    }

    fn restore_scheduled_draft_handles(&mut self, seq: SeqId) {
        self.restore_scheduled_dflash_handles(seq);
    }

    fn run_scheduled_verify(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        self.verify_scheduled_dflash(rows)
    }

    fn supports_device_scheduled_verify(&self) -> bool {
        self.paged.is_some()
            && self.dflash2.is_some()
            && crate::engine::persistence::paged_kv_backend_available()
    }

    fn supports_greedy_scheduled_verify(&self) -> bool {
        self.paged.is_some()
            && self.dflash2.is_some()
            && crate::engine::persistence::paged_kv_backend_available()
    }

    fn run_scheduled_verify_device(
        &mut self,
        rows: &[ScheduledVerifyRow],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        self.verify_scheduled_dflash_device(rows, device_draft_ids, greedy_argmax)
    }

    fn patch_scheduled_verify_tokens(&mut self, seq_id: SeqId, tokens: &[u32]) -> Result<()> {
        self.patch_scheduled_dflash_verify_tokens(seq_id, tokens)
    }

    fn commit_scheduled_verify(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dflash(rows)
    }

    fn solo_tree_max_nodes(&self) -> usize {
        if crate::accelerator::cuda_ops_available() && self.supports_metal_solo_verify_tree() {
            let verify_tree_on = !matches!(
                std::env::var("MLX_MUSE_VERIFY_TREE")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            );
            let chain32_on = !matches!(
                std::env::var("MLX_MUSE_CHAIN32")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            );
            if verify_tree_on && chain32_on {
                return 32;
            }
        }
        16
    }

    fn try_verify_scheduled_solo_tree(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        self.try_verify_scheduled_solo_tree_dflash2(req)
    }

    fn commit_scheduled_solo_verify_tree(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_dflash2(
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
        will_continue: bool,
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_dflash2_with_continue(
            seq_id,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
            will_continue,
        )
    }

    fn abort_scheduled_solo_verify_tree(&mut self, seq_id: SeqId) {
        self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
    }

    fn try_verify_scheduled_multi_lane_tree(
        &mut self,
        lanes: &mut [ScheduledMultiLaneTreeLaneRequest<'_>],
    ) -> Result<Option<Vec<Result<ScheduledSoloTreeVerifyResult>>>> {
        self.try_verify_scheduled_multi_lane_tree_dflash2(lanes)
    }

    fn commit_scheduled_multi_lane_verify_tree(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_dflash2(commits)
    }

    fn commit_scheduled_multi_lane_verify_tree_with_continue(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        will_continue: &[bool],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_dflash2_with_continue(commits, will_continue)
    }

    fn abort_scheduled_multi_lane_verify_tree(&mut self, seq_ids: &[SeqId]) {
        self.abort_scheduled_multi_lane_verify_tree_dflash2(seq_ids);
    }

    fn release_scheduled_speculation(&mut self, seq: SeqId) {
        self.park_scheduled_dflash(seq);
    }

    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        self.cached_token_history = history;
    }

    fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
        &state.history
    }

    fn install_owner_state(&mut self, seq_id: SeqId, state: &Self::OwnerState) {
        self.set_active_paged_owner(seq_id);
        self.cached_token_history = state.history.clone();
    }

    fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
        MuseOwnerState {
            history: self.cached_token_history.clone(),
            flat_caches: None,
            dflash_context: None,
        }
    }

    fn build_scheduled_prefix(
        &self,
        base: &Self::PrefixState,
        effective_cached_prefix_len: usize,
        suffix_len: usize,
        _full_tokens: Vec<u32>,
        _first_chunk: bool,
    ) -> Self::PrefixState {
        MusePrefixState {
            effective_cached_prefix_len,
            suffix_len,
            cache_salt: base.cache_salt,
            reuse_cache: base.reuse_cache,
            match_source: base.match_source,
        }
    }

    fn prefill_slice_already_synchronized(&self) -> bool {
        self.paged.is_some()
    }

    fn prefill_runs_in_passes(&self, _seq_id: SeqId) -> bool {
        self.paged.is_some()
    }

    fn prefill_rows_done(&self, seq_id: SeqId) -> Option<u32> {
        self.prefill_runs
            .get(&seq_id)
            .map(|run| run.rows_done(self.layers.len()))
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
        first_chunk: bool,
    ) -> Result<Option<MxArray>> {
        match self.run_scheduled_prefill_pass(
            seq_id,
            source,
            base,
            start,
            end,
            generation_stream,
            first_chunk,
            None,
        )? {
            ScheduledPrefillPass::Done(logits) => Ok(logits),
            ScheduledPrefillPass::Paused => Err(Error::from_reason(
                "Muse-Glimmer unbounded prefill slice unexpectedly paused",
            )),
        }
    }

    fn observe_scheduled_decode_batch(&mut self, completed: bool) {
        if let Some(started) = self.decode_timing.take()
            && completed
        {
            self.decode_tuning.observe(started.elapsed().as_secs_f64());
        }
    }

    fn finish_scheduled_decode_batch(&mut self, rows: &[(SeqId, u32)]) -> Result<()> {
        let uses_state_disk = self
            .paged
            .as_ref()
            .is_some_and(MusePagedRuntime::uses_state_disk);
        let paged = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?;
        paged
            .coordinator
            .eval_pending_pool_writes_all()
            .map_err(Error::from_reason)?;
        if uses_state_disk {
            for &(seq_id, _) in rows {
                let cur = self
                    .paged
                    .as_ref()
                    .and_then(|rt| rt.coordinator.request_token_count_all(seq_id).ok())
                    .unwrap_or(0);
                self.maybe_capture_decode_rolling_checkpoint_best_effort(
                    seq_id,
                    cur.saturating_sub(1),
                );
            }
        } else {
            for &(seq_id, _) in rows {
                self.remember_sliding_cold_checkpoints(seq_id)?;
            }
        }
        let paged = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?;
        for &(seq_id, _) in rows {
            paged
                .coordinator
                .prune_sliding_all(seq_id)
                .map_err(Error::from_reason)?;
        }
        Ok(())
    }

    fn prepare_scheduled_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        _owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        self.prepare_scheduled_prefix_with_mode(seq_id, tokens, reuse_cache, cache_salt, false)
    }

    fn prepare_preemption_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        _owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        self.prepare_scheduled_prefix_with_mode(seq_id, tokens, reuse_cache, cache_salt, true)
    }

    fn prepare_contended_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        _owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        let admission =
            self.prepare_contended_prefix_impl(seq_id, tokens, reuse_cache, cache_salt)?;
        if let Some(rt) = self.paged.as_mut() {
            rt.active_scheduled_seqs.insert(seq_id);
        }
        Ok(admission)
    }

    fn will_park_async_cold_restore(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> bool {
        if !reuse_cache {
            return false;
        }
        let Some(rt) = self.paged.as_ref() else {
            return false;
        };
        if !rt.uses_state_disk() {
            return false;
        }
        let Some(disk) = rt.state_store.disk.as_ref() else {
            return false;
        };
        if rt.live_seq_matches_cache_salt(seq_id, cache_salt)
            && rt.coordinator.can_continue_strict_all(seq_id, tokens)
        {
            return false;
        }
        let Some(hit) =
            rt.state_store
                .lookup_deepest_restorable(&rt.coordinator, tokens, cache_salt)
        else {
            return false;
        };
        let Some(entry) = rt.state_store.store.get(hit.id) else {
            return false;
        };
        let is_disk_only = entry.ram().is_none();
        if is_disk_only && self.is_critical_pressure() {
            return false;
        }
        let chain_hot = rt.state_store.chain_is_hot(&rt.coordinator, hit.id);
        if !chain_hot {
            let full = rt.coordinator.full_adapter();
            if !full.cold_tier().is_some_and(|cold| cold.state_only()) {
                return false;
            }
            let bs = full.block_size() as usize;
            if bs == 0 || hit.depth > tokens.len().saturating_sub(1) {
                return false;
            }
            let Ok(alloc) = full.allocator().lock() else {
                return false;
            };
            let resident = entry
                .chain()
                .iter()
                .take_while(|&&h| alloc.is_cached(h))
                .count();
            let cold_blocks = (hit.depth / bs).saturating_sub(resident);
            let Ok(cold_blocks_u32) = u32::try_from(cold_blocks) else {
                return false;
            };
            if cold_blocks_u32 == 0 {
                return false;
            }
            let needed = cold_blocks_u32.saturating_add(full.held_blocks());
            let free = alloc.num_free_blocks();
            let takeable = alloc.free_or_evictable_blocks();
            let evictable = takeable.saturating_sub(free);
            let resident_u32 = u32::try_from(resident).unwrap_or(u32::MAX);
            // `begin_chain_prefetch_inner` pins the leading `resident` hot blocks before
            // checking `grow_shortfall` / `reserve`, which can remove up to `resident`
            // unpinned blocks from `evictable` without touching `free`.
            let post_pin_takeable = free.saturating_add(evictable.saturating_sub(resident_u32));
            if post_pin_takeable < needed {
                return false;
            }
            // Match `PagedKVCacheAdapter::grow_shortfall_inner`: when an extent-growth pool
            // is below `max_num_blocks` and `free_shortfall` fits within the pre-evict growth
            // limit, `begin_chain_prefetch_inner` calls `try_grow_pool` (process-wide lock +
            // 2x GPU syncs) rather than evicting dead leaves. Defer early admission so a
            // paused peer is never stalled by pool growth.
            let free_shortfall = needed.saturating_sub(free);
            let would_pre_evict_grow = free_shortfall > 0
                && full.pre_evict_growth_limit_blocks().is_some_and(|limit| {
                    alloc.num_blocks() < alloc.max_num_blocks() && free_shortfall <= limit
                });
            return !would_pre_evict_grow;
        }
        is_disk_only
            && (!disk.staging_free()
                || (entry.disk().is_some_and(|c| c.landed)
                    && disk.engine.layout(entry.depth()).is_some()))
    }

    fn poll_scheduled_restore(
        &mut self,
        seq_id: SeqId,
        restore: &mut Self::RestoreTicket,
        uploads: &mut RestoreUploadBudget,
        prompt_tokens: &[u32],
        _owner_history: &[u32],
        _is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<Self::PrefixState>>> {
        if matches!(restore.phase, MuseRestorePhase::Reading(_)) {
            let rt = self.paged.as_ref().ok_or_else(|| {
                Error::from_reason("Muse-Glimmer parked restore lost its paged runtime")
            })?;
            poll_restore_ticket(&rt.coordinator, restore, uploads);
        }
        if restore.swa_wait_since.is_some() {
            if self.is_critical_pressure() {
                self.cancel_restore_blob_read(restore);
                restore.read_wait = None;
                Self::clear_swa_wait_state(restore);
                restore.phase = MuseRestorePhase::Cold;
                return Ok(None);
            }
            if matches!(
                restore.blob,
                MuseBlobRestore::Reading { .. } | MuseBlobRestore::WaitingForStaging { .. }
            ) {
                // Keep advancing an active deferred reread while preserving the original
                // `swa_wait_since` absolute deadline.
                self.poll_blob_restore(restore, prompt_tokens)?;
                return Ok(None);
            }
            self.maybe_clear_swa_retry_backoff(seq_id, restore);
            return Ok(None);
        }
        self.poll_blob_restore(restore, prompt_tokens)?;
        Ok(None)
    }

    fn scheduled_restore_lands(restore: &Self::RestoreTicket) -> bool {
        restore.lands()
    }

    fn land_scheduled_restore(
        &mut self,
        seq_id: SeqId,
        restore: &mut Self::RestoreTicket,
        prompt_tokens: &[u32],
        _owner_history: &[u32],
        is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<Self::PrefixState>>> {
        let res =
            self.land_parked_restore_impl(seq_id, restore, prompt_tokens, is_preemption_replay)?;
        if res.is_some()
            && let Some(rt) = self.paged.as_mut()
        {
            rt.active_scheduled_seqs.insert(seq_id);
        }
        Ok(res)
    }

    fn restore_reserved_blocks(restore: &Self::RestoreTicket) -> u32 {
        restore.held_blocks()
    }

    fn scheduled_prefix_probe(&self, tokens: &[u32], cache_salt: u64) -> u32 {
        let Some(rt) = self.paged.as_ref() else {
            return 0;
        };
        if !rt.uses_state_disk() {
            return 0;
        }
        rt.state_store
            .lookup_deepest_restorable(&rt.coordinator, tokens, cache_salt)
            .map_or(0, |hit| u32::try_from(hit.depth).unwrap_or(u32::MAX))
    }

    fn scheduled_prefix_probe_generation(&self) -> u64 {
        self.paged
            .as_ref()
            .map_or(0, |rt| rt.state_store.generation())
    }

    fn extra_prefill_breaks(&self, prompt_tokens: u32, cached_prefix: u32) -> Vec<u32> {
        if let Some(rt) = self.paged.as_ref()
            && rt.uses_state_disk()
        {
            let bs = rt.coordinator.full_adapter().block_size().max(1);
            let chunk_size = u32::try_from(rt.prefill_chunk_size)
                .unwrap_or(u32::MAX)
                .max(1);
            return planned_muse_prefill_breaks(prompt_tokens, cached_prefix, bs, chunk_size);
        }
        self.cold_anchor_rungs()
    }

    fn set_seq_prefix_breakpoints(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        self.set_seq_prefix_breakpoints_inner(seq_id, prompt_tokens, breakpoints);
    }

    fn extra_prefill_breaks_for(
        &self,
        seq_id: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> Vec<u32> {
        self.extra_prefill_breaks_for_seq(seq_id, prompt_tokens, cached_prefix)
    }

    fn prefix_coalesce_min_tokens(&self) -> Option<u32> {
        self.paged
            .as_ref()
            .is_some_and(MusePagedRuntime::uses_state_disk)
            .then(prefix_coalesce_min_tokens_value)
    }

    fn can_lead_prefix_coalesce(&self, seq_id: SeqId) -> bool {
        let Some(rt) = self.paged.as_ref() else {
            return false;
        };
        rt.uses_state_disk() && rt.seq_reuse_cache(seq_id)
    }

    fn register_shared_prefill_break(&mut self, leader_seq: SeqId, boundary: u32) -> bool {
        if !self.can_lead_prefix_coalesce(leader_seq) {
            return false;
        }
        let (in_flight_end, matches_unpublished_sub) = match self.prefill_runs.get(&leader_seq) {
            Some(run) => (run.in_flight_end(), run.matches_unpublished_sub(boundary)),
            None => (0u32, false),
        };
        let (bs, committed) = {
            let Some(rt) = self.paged.as_ref() else {
                return false;
            };
            let bs = rt.coordinator.full_adapter().block_size().max(1);
            let committed = rt
                .coordinator
                .request_token_count_all(leader_seq)
                .unwrap_or(0);
            (bs, committed)
        };
        if boundary == 0 || !boundary.is_multiple_of(bs) {
            return false;
        }
        let is_future = boundary > committed.max(in_flight_end);
        if !is_future && !matches_unpublished_sub {
            return false;
        }
        if !self.can_cover_dflash2_window_for_break(leader_seq, boundary, committed) {
            return false;
        }
        let Some(rt) = self.paged.as_mut() else {
            return false;
        };
        if let Some(existing) = rt.seq_extra_capture_boundaries.get_mut(&leader_seq) {
            if existing.contains(&boundary) {
                return true;
            }
            if existing.union_len() >= MAX_EXTRA_CAPTURE_BOUNDARIES_PER_SEQ {
                return false;
            }
            existing.shared.insert(boundary);
            return true;
        }
        let mut boundaries = SeqCaptureBoundaries::default();
        boundaries.shared.insert(boundary);
        rt.seq_extra_capture_boundaries
            .insert(leader_seq, boundaries);
        true
    }

    fn unregister_shared_prefill_break(&mut self, leader_seq: SeqId, boundary: u32) {
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        let remove_entry = if let Some(entry) = rt.seq_extra_capture_boundaries.get_mut(&leader_seq)
        {
            entry.shared.remove(&boundary);
            entry.is_empty()
        } else {
            false
        };
        if remove_entry {
            rt.seq_extra_capture_boundaries.remove(&leader_seq);
        }
    }

    fn step_executor(&mut self) -> Self::StepExecutor<'_> {
        HybridStepExecutor::new(self)
    }

    fn execute_chat_barrier(
        &mut self,
        command: ChatCmd,
        owners: SchedulerOwnerContext<'_, Self::OwnerState>,
    ) {
        let prev = self
            .paged
            .as_ref()
            .is_some_and(|rt| rt.exclusive_turn_active);
        if let Some(rt) = self.paged.as_mut() {
            rt.exclusive_turn_active = true;
        }
        execute_dual_lane_chat_barrier(self, command, owners);
        if let Some(rt) = self.paged.as_mut() {
            rt.exclusive_turn_active = prev;
        }
        if !prev {
            let _ = self.tick_state_disk_inner(Tick::Full { command_pages: 0 }, true);
            self.maybe_trim_cuda_on_idle();
        }
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
impl MuseGlimmerInner {
    pub fn attach_persistent_state_disk_with_limit_for_test(
        &mut self,
        cache_dir: &std::path::Path,
        model_dir: &std::path::Path,
        limit_bytes: u64,
    ) -> Result<u64> {
        let model_id = self.model_id;
        let dflash2_cfg = self.dflash2.as_ref().map(|d| &d.config);
        let dflash2_id = self.dflash2_identity.as_deref();
        let int8_query_from = self.paged.as_ref().and_then(|rt| {
            crate::models::muse_glimmer::state_disk::resolved_int8_query_from(
                &rt.coordinator,
                self.activations,
            )
        });
        let arith_ver = crate::models::muse_glimmer::state_disk::resolved_forward_arith_version();
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
        let geom = MuseStateGeometry::from_coordinator_and_draft(
            &self.config,
            &rt.coordinator,
            dflash2_cfg,
        )?;
        rt.state_store.set_geometry(geom.clone());
        let identity = crate::models::muse_glimmer::state_disk::compute_path_identity_with_arith(
            model_dir,
            b"muse-test-config",
            &rt.coordinator,
            &geom,
            int8_query_from,
            &arith_ver,
            dflash2_id,
        );
        let opts = crate::disk_tier::DiskTierOptions {
            cache_disk: crate::disk_tier::CacheDisk::Bytes(limit_bytes),
            persistent: true,
            cache_dir: Some(cache_dir.to_path_buf()),
            temp_root: None,
        };
        let Some((cold_ctx, disk)) =
            crate::models::muse_glimmer::state_disk::open_muse_state_disk_with_lazy_identity(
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

    pub fn estimate_entry_ssd_bytes_for_test(&self, depth: u32) -> Result<u64> {
        let rt = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
        let geom = MuseStateGeometry::from_coordinator_and_draft(
            &self.config,
            &rt.coordinator,
            self.dflash2.as_ref().map(|d| &d.config),
        )?;
        let bs = rt.coordinator.full_adapter().block_size().max(1);
        let blocks = u64::from(depth / bs);
        let layout = mlx_paged_attn::ColdStateLayout {
            boundary_tokens: depth,
            spans: geom.spans(),
            geometry: geom.geometry_string(),
        };
        let label = mlx_paged_attn::ColdStateLabel {
            tokens: vec![0u32; depth as usize],
            extra_keys: Vec::new(),
            salt: 0,
            last_used: 0,
            checkpoint: false,
        };
        let state_bytes = mlx_paged_attn::state_object_bytes(&layout, &label);
        Ok(blocks
            .saturating_mul(geom.global_block_bytes)
            .saturating_add(state_bytes))
    }

    pub fn expand_tiny_paged_runtime_for_test(
        &mut self,
        full_blocks: u32,
        logical_max_tokens: u32,
    ) -> Result<()> {
        self.expand_tiny_paged_runtime_with_swa_for_test(
            full_blocks,
            full_blocks.max(64),
            logical_max_tokens,
        )
    }

    pub fn expand_tiny_paged_runtime_with_swa_for_test(
        &mut self,
        full_blocks: u32,
        swa_blocks: u32,
        logical_max_tokens: u32,
    ) -> Result<()> {
        use crate::models::muse_glimmer::kv_cache::{
            compute_layer_kv_cache_groups, compute_layer_kv_cache_specs,
        };
        use crate::transformer::{AttentionKind, HybridKVCacheCoordinator, KVCacheDType};

        let old = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
        let bs = old.coordinator.full_adapter().block_size().max(1);
        let prefill_windows = old.prefill_windows.clone();
        let decode_windows = old.decode_windows.clone();
        let prefill_chunk_size = old.prefill_chunk_size;
        let pool_cfg = old.coordinator.full_adapter().layer_kv_pool().config();
        let dtype = old.coordinator.full_adapter().layer_kv_pool().cache_dtype();
        let specs = compute_layer_kv_cache_specs(&self.config, bs, KVCacheDType::BFloat16)
            .map_err(Error::from_reason)?;
        let groups = compute_layer_kv_cache_groups(
            &self.config,
            bs,
            KVCacheDType::BFloat16,
            logical_max_tokens,
        )
        .map_err(Error::from_reason)?;
        let mut adapters = Vec::with_capacity(groups.len());
        for group in &groups {
            let blocks = match group.attention_kind {
                AttentionKind::Full => full_blocks,
                AttentionKind::SlidingWindow { .. } => swa_blocks,
            };
            let allocator = Arc::new(std::sync::Mutex::new(mlx_paged_attn::BlockAllocator::new(
                blocks, blocks, bs,
            )));
            let pool = Arc::new(
                mlx_paged_attn::LayerKVPool::new_for_test(pool_cfg.clone(), blocks, 2, dtype)
                    .map_err(Error::from_reason)?,
            );
            let adapter = match group.attention_kind {
                AttentionKind::Full => PagedKVCacheAdapter::new(allocator, pool, bs),
                AttentionKind::SlidingWindow { sliding_window } => {
                    PagedKVCacheAdapter::new_sliding(
                        allocator,
                        pool,
                        bs,
                        sliding_window,
                        logical_max_tokens,
                    )
                }
            }
            .map_err(Error::from_reason)?;
            adapters.push(adapter);
        }
        let coordinator = HybridKVCacheCoordinator::new(&specs, groups, adapters, 4)
            .map_err(Error::from_reason)?;
        self.paged = Some(MusePagedRuntime::from_coordinator(
            coordinator,
            prefill_windows,
            decode_windows,
            prefill_chunk_size,
            Arc::new(mlx_paged_attn::CacheRecency::new()),
        ));
        Ok(())
    }

    pub fn capture_write_behind_anchor_for_test(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        boundary: u32,
        now: f64,
    ) -> Result<EntryId> {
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
                StateClass::Ordinary,
                None,
                CaptureOptions {
                    keep_prev_checkpoint: true,
                    enqueue_write_behind: true,
                    is_head: false,
                    now,
                },
            )?
            .ok_or_else(|| Error::from_reason("capture_boundary returned None"))?;
        let _ = self.release_paged_request(seq_id);
        Ok(id)
    }

    pub fn entry_disk_state_for_test(&self, id: EntryId) -> Option<(bool, Option<(bool, bool)>)> {
        let rt = self.paged.as_ref()?;
        let entry = rt.state_store.store.get(id)?;
        Some((
            entry.ram().is_some(),
            entry.disk().map(|c| (c.landed, c.chain_owed)),
        ))
    }

    pub fn state_disk_landing_pages_for_test(&self) -> u32 {
        self.paged.as_ref().map_or(0, |rt| {
            rt.state_store.disk.as_ref().map_or(0, |d| {
                d.engine
                    .landing_pages(&rt.state_store.store, Some(rt.coordinator.full_adapter()))
            })
        })
    }

    pub fn state_disk_enqueued_count_for_test(&self) -> u64 {
        self.paged.as_ref().map_or(0, |rt| {
            rt.state_store
                .disk
                .as_ref()
                .map_or(0, |d| d.tier.manager.stats().enqueued)
        })
    }

    pub fn state_disk_chain_in_flight_for_test(&self) -> usize {
        self.paged.as_ref().map_or(0, |rt| {
            rt.state_store
                .disk
                .as_ref()
                .and_then(|d| d.engine.chain.as_ref())
                .map_or(0, |c| c.in_flight.len())
        })
    }

    pub fn stage_reclaim_disk_only_for_test(&mut self, id: EntryId) -> bool {
        self.paged.as_mut().is_some_and(|rt| {
            rt.state_store
                .stage_entry(&rt.coordinator, id, mlx_paged_attn::MakeRoom::Evict, false)
        })
    }

    pub fn reclaim_state_entry_for_test(
        &mut self,
        id: EntryId,
        allow_wait: bool,
    ) -> Option<crate::models::muse_glimmer::state_disk::ReclaimOutcome> {
        self.paged.as_mut().map(|rt| {
            rt.state_store
                .reclaim_entry_with_options(&rt.coordinator, id, allow_wait, false)
        })
    }

    pub fn chain_step_state_disk_for_test(&mut self, deadline: Instant) -> bool {
        self.paged
            .as_mut()
            .is_some_and(|rt| rt.state_store.chain_step(&rt.coordinator, deadline))
    }

    pub fn await_state_disk_landing_for_test(&self, deadline: Instant) -> bool {
        self.paged
            .as_ref()
            .and_then(|rt| rt.state_store.disk.as_ref())
            .is_some_and(|d| d.engine.await_landing(deadline))
    }

    pub fn entry_superseded_and_fits_limit_for_test(&self, depth: usize) -> Option<(bool, bool)> {
        let rt = self.paged.as_ref()?;
        let disk = rt.state_store.disk.as_ref()?;
        let entry = rt
            .state_store
            .store
            .entries()
            .find(|e| e.depth() == depth)?;
        Some((
            rt.state_store.store.superseded(entry.id()),
            disk.entry_fits_tier_limit(entry),
        ))
    }

    pub fn publish_turn_end_for_test(&mut self, seq_id: SeqId, cache_salt: u64) -> Result<u32> {
        let now = self.governor_now();
        let (tokens, boundary) = {
            let rt = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
            rt.coordinator
                .activate_request_all(seq_id)
                .map_err(Error::from_reason)?;
            rt.coordinator
                .eval_pending_pool_writes_all()
                .map_err(Error::from_reason)?;
            let full = rt.coordinator.full_adapter();
            let tokens = full.request_tokens().to_vec();
            let bs = full.block_size().max(1);
            let boundary = ((tokens.len() as u32) / bs) * bs;
            let extra = crate::engine::build_paged_extra_keys(tokens.len(), bs, &[]);
            rt.coordinator
                .finalize_keep_live_all(seq_id, &extra, cache_salt)
                .map_err(Error::from_reason)?;
            (tokens, boundary)
        };
        if boundary > 0 {
            self.maybe_capture_state_boundary_best_effort(
                seq_id,
                &tokens,
                boundary,
                cache_salt,
                StateClass::Ordinary,
                CaptureOptions {
                    keep_prev_checkpoint: true,
                    enqueue_write_behind: true,
                    is_head: false,
                    now,
                },
            );
        }
        Ok(boundary)
    }

    pub fn set_prefill_run_last_window_for_test(
        &mut self,
        seq_id: SeqId,
        ms: Option<f64>,
        rows: usize,
        layers: usize,
    ) -> bool {
        let Some(run) = self.prefill_runs.get_mut(&seq_id) else {
            return false;
        };
        run.last_window_ms = ms;
        run.last_window_rows = rows;
        run.last_window_layers = layers;
        true
    }

    pub fn set_last_contended_prefill_window_for_test(
        &mut self,
        window: Option<(f64, usize, usize)>,
    ) {
        self.last_contended_prefill_window = window;
    }

    pub fn last_contended_prefill_window_for_test(&self) -> Option<(f64, usize, usize)> {
        self.last_contended_prefill_window
    }

    pub fn record_contended_prefill_window_for_test(
        &mut self,
        ms: f64,
        rows: usize,
        layers: usize,
    ) {
        self.record_contended_prefill_window(ms, rows, layers);
    }

    pub fn prefill_run_progress_for_test(
        &self,
        seq_id: SeqId,
    ) -> Option<(usize, usize, usize, Option<f64>, usize, usize)> {
        self.prefill_runs.get(&seq_id).map(|run| {
            (
                run.sub_start,
                run.sub_end,
                run.next_layer,
                run.last_window_ms,
                run.last_window_rows,
                run.last_window_layers,
            )
        })
    }

    pub fn attach_host_budget_to_for_test(
        &mut self,
        coord: Arc<crate::cache_limit::CacheLimitCoordinator>,
    ) {
        if let Some(rt) = self.paged.as_mut() {
            rt.state_store.attach_host_budget_to(coord);
        }
    }

    pub fn host_resident_bytes_for_test(&self) -> u64 {
        self.paged
            .as_ref()
            .map_or(0, |rt| rt.state_store.host_resident_bytes())
    }

    pub fn retained_restore_bytes_for_test(&self) -> u64 {
        self.paged
            .as_ref()
            .map_or(0, |rt| rt.state_store.retained_restore_bytes())
    }

    pub fn retained_swa_wait_slots_for_test(&self) -> usize {
        self.paged
            .as_ref()
            .map_or(0, |rt| rt.state_store.swa_wait_retained_slots())
    }

    pub fn state_hit_group0_attempts_for_test(&self) -> u64 {
        self.paged
            .as_ref()
            .map_or(0, |rt| rt.state_hit_group0_attempts)
    }
}
