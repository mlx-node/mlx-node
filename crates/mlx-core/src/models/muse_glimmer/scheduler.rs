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

use super::scheduled_dflash::ScheduledDraftContext;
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
    ScheduledPrefillPass, ScheduledPrefixAdmission, ScheduledProposalRequest,
    ScheduledRestoreResult, ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult,
    ScheduledVerifyCommit, ScheduledVerifyRow, SchedulerOwnerContext, StepClaims, chat_cmd_config,
    execute_dual_lane_chat_barrier,
};
use crate::engine::scheduler::{
    MeasuredConfig, PreemptionMode, StepKind, StepPlan, is_paged_allocation_blocked,
};
use crate::models::gemma4::dspark::DsparkTap;
use crate::models::muse_glimmer::decoder_layer::{MuseGlimmerDecoderLayer, MusePendingPostFfn};
use crate::models::muse_glimmer::dflash::DFlashContextCache;
use crate::models::muse_glimmer::kv_cache::ensure_swa_headroom_for_total as grow_swa_headroom;
use crate::models::muse_glimmer::state_disk::{
    BlobReadStart, CaptureOptions, MUSE_MAX_ROLLING_CONTEXT, MUSE_WRITE_BEHIND_MIN_TOKENS,
    MuseBlobRestore, MuseRestore, MuseRestorePhase, MuseStateAnchor, MuseStateGeometry,
    MuseStateStore, PackedDraftWindow, ReadWait, ReclaimOutcome, checkpoint_interval_tokens,
    planned_rolling_checkpoints_after, poll_restore_ticket, restore_muse_state_anchor,
    start_global_chain_prefetch,
};
use crate::nn::rms_norm_unscaled;
use crate::stream::{Stream, StreamContext, WiredResidency};
use crate::transformer::paged_kv_cache_adapter::{
    ChainPrefetchStart, ColdTierContext, PagedKVCacheAdapter, PendingPoolWritesSnapshot,
    RestoreUploadBudget, SeqId,
};
use crate::transformer::{HybridLayerCache, LayerKVCacheRoute, PagedWindowSlot};

/// Minimum wall-clock interval between bounded `Tick::Full` StateDisk passes while a peer turn
/// remains active on CUDA, preventing mid-decode GPU sync bubbles.
const CUDA_ACTIVE_FULL_TICK_INTERVAL: Duration = Duration::from_secs(1);

/// Default minimum uncached shared-prefix length (tokens) for concurrent
/// cold-prefix coalescing on Muse-Glimmer.
pub const MUSE_PREFIX_COALESCE_MIN_TOKENS: u32 = 2048;

/// Maximum per-sequence extra capture boundaries accepted by
/// `register_shared_prefill_break`.
pub const MAX_EXTRA_CAPTURE_BOUNDARIES_PER_SEQ: usize = 8;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    pub static PREFIX_COALESCE_MIN_TOKENS_OVERRIDE: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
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
}

impl MusePrefillRun {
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

/// Rolling prefill checkpoints strictly inside `(cached_prefix, prompt_tokens)` plus the
/// prompt's deepest block-aligned junction, dropping a final rolling checkpoint `cp_prev`
/// that sits closer than `min(prefill_chunk_size, rolling_step / 2)` tokens before
/// `junction` (e.g. `4096` before `4896` on a 4,901-token prompt with 2,048-token chunks
/// and 4,096-token rolling interval, avoiding 2× 85 MiB synchronous captures only 800
/// tokens apart and skipping dead `draft.fc` rows that only served `4096`).
///
/// Structural message breakpoints and dynamic shared-coalescing breaks are merged AFTER
/// this filter so they are NEVER dropped.
pub fn planned_muse_prefill_breaks(
    prompt_tokens: u32,
    cached_prefix: u32,
    block_size: u32,
    prefill_chunk_size: u32,
) -> Vec<u32> {
    let bs = block_size.max(1);
    let mut breaks = planned_rolling_checkpoints_after(prompt_tokens, cached_prefix, bs);
    if breaks.len() < 2 {
        return breaks;
    }
    let junction = (prompt_tokens.saturating_sub(1) / bs) * bs;
    if junction == 0 || breaks.last().copied() != Some(junction) {
        return breaks;
    }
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
    let cp_prev = breaks[breaks.len() - 2];
    if junction.saturating_sub(cp_prev) < min_gap {
        breaks.remove(breaks.len() - 2);
    }
    breaks
}

/// Internal sub-slice end offsets within `[start..end)` so structural prefix breakpoints,
/// dynamic shared coalescing breaks, rolling checkpoints (every 4,096 tokens, skipping a
/// trailing rolling checkpoint closer than `min(prefill_chunk_size, rolling_step / 2)`
/// before the prompt junction), and the prompt's deepest complete block junction
/// `((prompt_len - 1) / bs) * bs` are always hit with exact SWA + DFlash2 state even when
/// `PrefillUnit::Measured` chooses arbitrary prefill cut sizes.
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
    prefill_sub_boundaries_with_chunk_size(
        start,
        end,
        prompt_len,
        block_size,
        super::super::memory::default_prefill_chunk_rows(),
        extra,
    )
}

fn prefill_sub_boundaries_with_chunk_size<'a, I>(
    start: usize,
    end: usize,
    prompt_len: usize,
    block_size: u32,
    prefill_chunk_size: u32,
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
        for cp in planned_muse_prefill_breaks(prompt_u32, start_u32, bs, prefill_chunk_size) {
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
    solo_decode_step: bool,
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
        let max_rows = if has_spec && solo_decode_step && inner.supports_metal_solo_verify_tree() {
            (mlx_paged_attn::prefill_plan::VERIFY_TREE_ROWS as usize).max(row.num_tokens as usize)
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
        let max_rows = if solo_decode_step && inner.supports_metal_solo_verify_tree() {
            mlx_paged_attn::prefill_plan::VERIFY_TREE_ROWS.max(active_block)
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
            let mut breaks =
                planned_muse_prefill_breaks(prompt_tokens, cached_prefix, bs, chunk_size);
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
        window_bytes
            .saturating_add(parked_bytes)
            .saturating_add(active_bytes)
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

    /// Grow Group 1 (SWA) inside the caller's active Governor `Scope` and, if still short,
    /// prune `seq_id`'s own deferred out-of-window SWA blocks first before growing or
    /// reclaiming idle non-active Group 1 SWA owners (never active scheduled lanes or `0`).
    pub(crate) fn ensure_swa_headroom_for_total(
        &mut self,
        seq_id: SeqId,
        target_total_tokens: u32,
    ) {
        let can_prune_self = !self.prefill_runs.contains_key(&seq_id)
            && !self
                .scheduled_dflash_states
                .get(&seq_id)
                .is_some_and(|s| s.has_open_verify());
        if can_prune_self {
            let should_prune_self = self.paged.as_ref().is_some_and(|rt| {
                let Some(swa) = rt.coordinator.sliding_adapter() else {
                    return false;
                };
                let bs = swa.block_size();
                if bs == 0 {
                    return false;
                }
                let current_blocks = swa
                    .block_table_for(seq_id)
                    .map_or(0, |t| t.num_blocks() as u32);
                let needed_blocks = target_total_tokens
                    .div_ceil(bs)
                    .saturating_sub(current_blocks);
                if needed_blocks == 0 {
                    return false;
                }
                let Ok(tel) = swa.block_telemetry() else {
                    return false;
                };
                let avail = tel.free_blocks.saturating_add(tel.evictable_blocks);
                needed_blocks > avail
                    && swa.request_tokens_for(seq_id).is_some_and(|toks| {
                        self.has_prunable_sliding_blocks(seq_id, toks.len() as u32)
                    })
            });
            if should_prune_self && let Some(rt) = self.paged.as_mut() {
                let _ = rt.coordinator.prune_sliding_all(seq_id);
            }
        }
        loop {
            let needs_reclaim = self.paged.as_mut().is_some_and(|rt| {
                let _ = grow_swa_headroom(&mut rt.coordinator, seq_id, target_total_tokens);
                let Some(swa) = rt.coordinator.sliding_adapter() else {
                    return false;
                };
                let bs = swa.block_size();
                if bs == 0 {
                    return false;
                }
                let current_blocks = swa
                    .block_table_for(seq_id)
                    .map_or(0, |t| t.num_blocks() as u32);
                let needed_blocks = target_total_tokens
                    .div_ceil(bs)
                    .saturating_sub(current_blocks);
                if needed_blocks == 0 {
                    return false;
                }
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
        self.abort_prefill_run(seq_id);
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

        let (anchor, anchor_from_ssd) = if let Some((pre_id, pre_anchor)) = preloaded_anchor
            && pre_id == hit.id
        {
            let rt = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
            (
                rt.state_store
                    .finalize_loaded_ssd_anchor(hit.id, pre_anchor, true),
                true,
            )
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
            (anchor, from_ssd)
        };

        if let Some(rt) = self.paged.as_mut() {
            rt.state_store.end_seq_use(seq_id);
            let _ = rt.coordinator.release_request_all(seq_id);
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

        // Restore Group 1 (39 SWA-2048 layers) raw physical blocks, reclaiming idle SWA
        // owners if needed.
        self.ensure_swa_headroom_for_total(seq_id, depth);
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
                    Some(anchor) => MuseBlobRestore::Ready { id, depth, anchor },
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

    fn land_parked_restore_impl(
        &mut self,
        seq_id: SeqId,
        restore: &mut MuseRestore,
        tokens: &[u32],
        is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<MusePrefixState>>> {
        let is_preemption_replay = is_preemption_replay || restore.is_preemption_replay;
        if !restore.lands() {
            return Ok(None);
        }
        let landed_depth = match &restore.phase {
            MuseRestorePhase::Reading(_) | MuseRestorePhase::WaitingForStaging => return Ok(None),
            MuseRestorePhase::Landed(prefetch) => Some(prefetch.depth()),
            MuseRestorePhase::StagingReady | MuseRestorePhase::Lost | MuseRestorePhase::Cold => {
                None
            }
        };
        let salt = restore.cache_salt;
        let blob_failed = matches!(restore.blob, MuseBlobRestore::Failed);
        let mut preloaded = restore.take_ready_blob();
        restore.read_wait = None;

        let mut bytes_restored = 0u64;
        let prefix = if let (MuseRestorePhase::Landed(prefetch), Some(depth)) =
            (&restore.phase, landed_depth)
        {
            let landed_bytes = prefetch.bytes_restored;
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
                let matching_preloaded =
                    if preloaded.as_ref().is_some_and(|(id, _, _)| *id == hit.id) {
                        preloaded.take().map(|(id, _, anchor)| (id, anchor))
                    } else {
                        None
                    };

                // If the anchor is disk-only and we do not have its off-thread decoded
                // payload (e.g., it was evicted from RAM while `ChainPrefetch` ran), read
                // it off-thread once rather than stalling the model thread on `read_into_staging`.
                if is_disk_only && matching_preloaded.is_none() {
                    if !blob_failed && !restore.retried && !self.is_critical_pressure() {
                        let (blob, read_wait, read_wait_since) =
                            self.start_or_park_blob_restore(hit.id, hit.depth);
                        if matches!(
                            blob,
                            MuseBlobRestore::Reading { .. }
                                | MuseBlobRestore::WaitingForStaging { .. }
                        ) {
                            restore.retried = true;
                            restore.blob = blob;
                            restore.read_wait = read_wait;
                            if let Some(since) = read_wait_since {
                                restore.read_wait_since.get_or_insert(since);
                            }
                            return Ok(None);
                        }
                    }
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
                    if let Some(rt) = self.paged.as_mut() {
                        rt.coordinator.full_adapter_mut().arm_landed_chain(prefetch);
                    }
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
                            self.cleanup_parked_restore_fallback(seq_id);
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
                        p.reuse_cache = true;
                        p
                    }
                    Err(err) if is_paged_allocation_blocked(&err.reason) => {
                        self.cleanup_parked_restore_fallback(seq_id);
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
                let mut can_install_hot = chain_hot;
                if is_disk_only && self.is_critical_pressure() {
                    can_install_hot = false;
                    restore.phase = MuseRestorePhase::Cold;
                } else if !chain_hot && !restore.retried {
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
                            restore.phase = MuseRestorePhase::Reading(*prefetch);
                            if let Some((pre_id, pre_depth, pre_anchor)) = preloaded.take()
                                && pre_id == hit.id
                            {
                                restore.blob = MuseBlobRestore::Ready {
                                    id: pre_id,
                                    depth: pre_depth,
                                    anchor: pre_anchor,
                                };
                            } else if is_disk_only && !blob_failed {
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
                            restore.phase = MuseRestorePhase::Cold;
                        }
                    }
                }
                let matching_preloaded =
                    if preloaded.as_ref().is_some_and(|(id, _, _)| *id == hit.id) {
                        preloaded.take().map(|(id, _, anchor)| (id, anchor))
                    } else {
                        None
                    };
                if can_install_hot && is_disk_only && matching_preloaded.is_none() {
                    if !blob_failed && !restore.retried && !self.is_critical_pressure() {
                        let (blob, read_wait, read_wait_since) =
                            self.start_or_park_blob_restore(hit.id, hit.depth);
                        if matches!(
                            blob,
                            MuseBlobRestore::Reading { .. }
                                | MuseBlobRestore::WaitingForStaging { .. }
                        ) {
                            restore.retried = true;
                            restore.blob = blob;
                            restore.read_wait = read_wait;
                            if let Some(since) = read_wait_since {
                                restore.read_wait_since.get_or_insert(since);
                            }
                            return Ok(None);
                        }
                    }
                    can_install_hot = false;
                    restore.phase = MuseRestorePhase::Cold;
                }
                if can_install_hot {
                    match self.install_state_hit_with_anchor(
                        seq_id,
                        tokens,
                        salt,
                        hit,
                        is_preemption_replay,
                        matching_preloaded,
                    ) {
                        Ok(Some((matched, from_ssd))) => {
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
                            self.cleanup_parked_restore_fallback(seq_id);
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

        // 1. Free / dead-leaf extents on Group 0 (when reclaiming bytes only).
        let mut extent = None;
        let mut dead_leaves = None;
        if !host_refused && query.need.bytes > 0 && query.need.pages == 0 {
            let free_bytes = full.free_extent_bytes(keep_one);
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
        let Some(rt) = self.paged.as_mut() else {
            return LedgerTaken::default();
        };
        let keep_one = query.rights.reserves == Reserves::None;
        match victim.key {
            UnitKey::Extent => {
                if query.need.pages > 0 {
                    return LedgerTaken::default();
                }
                let pool_bytes = rt
                    .coordinator
                    .full_adapter_mut()
                    .release_free_extents(victim.bytes, keep_one);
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

    pub(crate) fn tick_state_disk_inner(
        &mut self,
        tick: Tick,
        allow_cuda_active_full: bool,
    ) -> bool {
        if self
            .paged
            .as_ref()
            .is_none_or(|rt| rt.state_store.disk.is_none())
        {
            return false;
        }
        let host_has_metal = crate::accelerator::host_has_metal();
        let active_turns = self
            .paged
            .as_ref()
            .is_some_and(|rt| !rt.active_scheduled_seqs.is_empty() || rt.exclusive_turn_active);
        let bounded_cuda_full_due = !host_has_metal
            && !allow_cuda_active_full
            && active_turns
            && matches!(tick, Tick::Full { .. })
            && self.paged.as_ref().is_some_and(|rt| {
                rt.last_cuda_active_disk_tick.is_none_or(|last| {
                    Instant::now().saturating_duration_since(last) >= CUDA_ACTIVE_FULL_TICK_INTERVAL
                })
            });
        let effective_tick = if !host_has_metal
            && !allow_cuda_active_full
            && !bounded_cuda_full_due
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
            if !host_has_metal
                && active_turns
                && let Some(rt) = self.paged.as_mut()
            {
                rt.last_cuda_active_disk_tick = Some(Instant::now());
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
    /// and restoring pre-subslice pending KV pool writes before rolling back ONLY the
    /// uncommitted rows recorded in the incomplete sub-slice (`[run.sub_start..run.sub_end)`)
    /// and releasing any unrecorded pre-reserved tail blocks.
    pub(crate) fn abort_prefill_run(&mut self, seq_id: SeqId) {
        let Some(mut run) = self.prefill_runs.remove(&seq_id) else {
            return;
        };
        if run.recorded_in_sub {
            if crate::accelerator::supports_async_overlap()
                || crate::accelerator::cuda_ops_available()
            {
                crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                    "muse_abort_prefill_run",
                );
            }
            run.pending = None;
            run.captured_taps.clear();
            if let Some(rt) = self.paged.as_mut() {
                rt.coordinator.clear_prefill_workspaces_all();
                if let Some(snapshot) = run.pending_pool_writes_snapshot.take() {
                    rt.coordinator.restore_pending_pool_writes_all(snapshot);
                }
            }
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
        self.release_unrecorded_prefill_tail_blocks(seq_id);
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

        let sub_tokens = &source[sub_start..sub_end];
        self.paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .record_tokens_all(seq_id, sub_tokens)
            .map_err(Error::from_reason)?;
        run.recorded_in_sub = true;
        run.pending_pool_writes_snapshot = self
            .paged
            .as_ref()
            .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());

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
            let first_pos = u32::try_from(sub_start).map_err(|_| {
                Error::from_reason("Muse-Glimmer prefill sub-slice start overflows u32")
            })?;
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
        let prompt_u32 = u32::try_from(total_prompt_tokens).unwrap_or(u32::MAX);
        // Prompts up to `sw + chunk` (4,096) already fit inside the initial 261-block runway.
        if prompt_u32 <= sw.saturating_add(chunk_tokens) {
            return;
        }
        // Only pre-grow when Group 1 has no in-flight native writes so `try_grow_pool`
        // cannot trigger a GPU sync stall.
        if !swa.pending_pool_write_arrays_for_eval().is_empty() {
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
        let Ok(tel) = swa.block_telemetry() else {
            return;
        };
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
        let is_rolling = !is_extra_head
            && !is_junction
            && !too_close_to_junction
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
        let Some((junction, is_extra_head, is_junction, is_rolling)) =
            self.classify_prefill_boundary(seq_id, source.len(), boundary, bs)
        else {
            return;
        };
        if is_extra_head || is_junction {
            // Only promote the prompt junction to a persistent head when it is at least
            // `MUSE_WRITE_BEHIND_MIN_TOKENS` (2048) AND no structural/shared head already
            // exists strictly below `junction` (matching `inkling2/paged_forward.rs:4006-4049`).
            let is_fallback_prompt_head = if is_junction
                && !is_extra_head
                && (junction as usize) >= MUSE_WRITE_BEHIND_MIN_TOKENS
            {
                let has_extra_below_junction = self.paged.as_ref().is_some_and(|rt| {
                    rt.seq_extra_capture_boundaries
                        .get(&seq_id)
                        .is_some_and(|set| set.iter().any(|&b| b < junction))
                });
                !has_extra_below_junction
            } else {
                false
            };
            let now = self.governor_now();
            self.maybe_capture_state_boundary_best_effort(
                seq_id,
                source,
                boundary,
                cache_salt,
                StateClass::Ordinary,
                CaptureOptions {
                    keep_prev_checkpoint: true,
                    enqueue_write_behind: true,
                    is_head: is_extra_head || is_fallback_prompt_head,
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
    ) -> Result<Option<MxArray>> {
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
            } else {
                let sub_end_u32 = u32::try_from(sub_end).unwrap_or(u32::MAX);
                let need_sync_settle = !uses_state_disk
                    || !async_gpu
                    || (self.has_prunable_sliding_blocks(seq_id, sub_end_u32)
                        && !self.swa_has_free_headroom(2));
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
            } else {
                let remaining_blocks = u32::try_from(source.len().saturating_sub(sub_end))
                    .unwrap_or(u32::MAX)
                    .div_ceil(bs);
                let active_seqs = self
                    .paged
                    .as_ref()
                    .map_or(0, |rt| rt.active_scheduled_seqs.len());
                let need_prune = self.has_prunable_sliding_blocks(seq_id, sub_end_u32)
                    && !(active_seqs <= 1 && self.swa_has_free_headroom(remaining_blocks));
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
                } else {
                    self.settle_paged_kv_step(seq_id, MusePagedSettle::Cursor)?;
                    self.flush_dflash2_prefill_arrays_best_effort(
                        seq_id,
                        "muse_dflash2_prefill_subslice",
                    );
                }
            }
        }

        run.recorded_in_sub = false;
        run.draft_updated_in_sub = false;
        run.pending_pool_writes_snapshot = None;
        run.sub_start = sub_end;
        run.next_layer = 0;
        run.pending = None;
        run.tap_layers.clear();
        run.use_legacy_dflash = false;
        Ok(logits)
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
            self.abort_prefill_run(seq_id);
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
                self.abort_prefill_run(seq_id);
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
                }
            }
        };

        // Contended CUDA prefill sub-slice cap (tokens). Keeps uncontended
        // cold prefill (`effective_budget.is_none()`) at full `4096` rows while
        // bounding contended prefill pauses near `~60-90 ms` when active decode
        // lanes are waiting.
        const CUDA_CONTENDED_PREFILL_SUBSLICE_TOKENS: usize = 512;

        let pass_started = Instant::now();
        let effective_budget = budget_ms.filter(|b| b.is_finite() && *b >= 0.0);
        let cuda_contended = effective_budget.is_some() && crate::accelerator::cuda_ops_available();
        let n_layers = self.layers.len();
        let window_layers = if cuda_contended {
            if n_layers >= 8 { 2 } else { 1 }
        } else if n_layers >= 8 {
            4
        } else {
            1
        };
        let mut final_logits = None;

        let pass_res: Result<ScheduledPrefillPass> = (|| {
            loop {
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
                        let chunk_size = u32::try_from(self.prefill_chunk_size())
                            .unwrap_or(u32::MAX)
                            .max(1);
                        prefill_sub_boundaries_with_chunk_size(
                            run.sub_start,
                            run.unit_end,
                            source.len(),
                            bs,
                            chunk_size,
                            extra,
                        )[0]
                    } else {
                        run.unit_end
                    };
                    let next_sub_end = if cuda_contended
                        && next_sub_end.saturating_sub(run.sub_start)
                            > CUDA_CONTENDED_PREFILL_SUBSLICE_TOKENS
                    {
                        let bs_usize = bs as usize;
                        // Preserve the folded-junction optimization when the tail past the
                        // 512-token cap is strictly shorter than one KV block.
                        let keep_folded_tail = next_sub_end == source.len()
                            && next_sub_end.saturating_sub(run.sub_start)
                                <= CUDA_CONTENDED_PREFILL_SUBSLICE_TOKENS.saturating_add(bs_usize);
                        if keep_folded_tail {
                            next_sub_end
                        } else {
                            let raw_cap = run
                                .sub_start
                                .saturating_add(CUDA_CONTENDED_PREFILL_SUBSLICE_TOKENS);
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
                let mut layers_this_pass = 0usize;
                let mut prev_barrier: Option<Vec<MxArray>> = None;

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

                        if crate::accelerator::supports_async_overlap() {
                            if let Some(prev) = prev_barrier.take() {
                                let prev_refs: Vec<&MxArray> = prev.iter().collect();
                                MxArray::eval_arrays_with_context(
                                    &prev_refs,
                                    "muse_prefill_pass_prev_barrier",
                                )?;
                            }
                            if pass_started.elapsed().as_secs_f64() * 1000.0 >= budget * 0.75 {
                                MxArray::eval_arrays_with_context(
                                    &to_eval,
                                    "muse_prefill_pass_pause",
                                )?;
                                if let Some(rt) = self.paged.as_mut() {
                                    rt.coordinator
                                        .eval_pending_pool_writes_all()
                                        .map_err(Error::from_reason)?;
                                }
                                return Ok(ScheduledPrefillPass::Paused);
                            }
                            if let Some(rt) = self.paged.as_mut() {
                                for gid in 0..rt.coordinator.groups().len() {
                                    rt.coordinator
                                        .adapter_mut(gid)
                                        .and_then(|a| a.async_eval_pending_pool_writes())
                                        .map_err(Error::from_reason)?;
                                }
                            }
                            MxArray::flush_graph_barrier_with_context(
                                &to_eval,
                                "muse_prefill_pass_barrier",
                            )?;
                            prev_barrier = Some(to_eval.iter().map(|&arr| arr.clone()).collect());
                        } else if crate::accelerator::cuda_ops_available() {
                            if prev_barrier.is_none()
                                && pass_started.elapsed().as_secs_f64() * 1000.0 >= budget * 0.75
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
                                return Ok(ScheduledPrefillPass::Paused);
                            }
                            MxArray::async_eval_arrays_with_context(
                                &to_eval,
                                "muse_prefill_pass_barrier",
                            )?;
                            if let Some(prev) = prev_barrier.take() {
                                let prev_refs: Vec<&MxArray> = prev.iter().collect();
                                MxArray::eval_arrays_with_context(
                                    &prev_refs,
                                    "muse_prefill_pass_prev_barrier",
                                )?;
                            }
                            if pass_started.elapsed().as_secs_f64() * 1000.0 >= budget * 0.75 {
                                MxArray::eval_arrays_with_context(
                                    &to_eval,
                                    "muse_prefill_pass_pause",
                                )?;
                                if let Some(rt) = self.paged.as_mut() {
                                    rt.coordinator
                                        .eval_pending_pool_writes_all()
                                        .map_err(Error::from_reason)?;
                                }
                                return Ok(ScheduledPrefillPass::Paused);
                            }
                            prev_barrier = Some(to_eval.iter().map(|&arr| arr.clone()).collect());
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
                            if pass_started.elapsed().as_secs_f64() * 1000.0 >= budget {
                                return Ok(ScheduledPrefillPass::Paused);
                            }
                        }
                    }
                }

                let sub_logits =
                    self.finish_muse_prefill_subslice(&mut run, source, uses_state_disk, bs)?;
                if sub_logits.is_some() {
                    final_logits = sub_logits;
                }
                if run.sub_start >= run.unit_end {
                    return Ok(ScheduledPrefillPass::Done(final_logits.take()));
                }
                if let Some(budget) = effective_budget {
                    let stop_ms = if cuda_contended {
                        budget * 0.75
                    } else {
                        budget
                    };
                    if pass_started.elapsed().as_secs_f64() * 1000.0 >= stop_ms {
                        return Ok(ScheduledPrefillPass::Paused);
                    }
                }
            }
        })();

        match pass_res {
            Ok(ScheduledPrefillPass::Done(logits)) => Ok(ScheduledPrefillPass::Done(logits)),
            Ok(ScheduledPrefillPass::Paused) => {
                run.pending_pool_writes_snapshot = None;
                self.prefill_runs.insert(seq_id, run);
                Ok(ScheduledPrefillPass::Paused)
            }
            Err(err) => {
                let progressed = run.sub_start;
                self.prefill_runs.insert(seq_id, run);
                self.abort_prefill_run(seq_id);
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
        let Some(rt) = self.paged.as_ref() else {
            return self.dflash2_turn_contexts.len()
                + self.scheduled_dflash_states.len()
                + self.prefill_runs.len();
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
    }

    fn victim_units(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
        self.muse_victim_units(query, kept)
    }

    fn take_victim(&mut self, query: &VictimQuery, victim: &Victim, kept: &[u32]) -> LedgerTaken {
        self.muse_take_victim(query, victim, kept)
    }

    fn claim_step_rows(state: &mut HybridSchedulerState<Self>, plan: &StepPlan) -> StepClaims {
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
        let solo_decode_step = plan
            .rows
            .iter()
            .filter(|r| !r.cancel_snapshot && r.kind == StepKind::Decode)
            .count()
            == 1;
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
                        solo_decode_step,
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
        self.release_paged_request(seq_id)
            .map(|_| ())
            .map_err(Error::from_reason)
    }

    fn scheduled_turn_closed(&mut self, seq_id: SeqId) {
        self.abort_prefill_run(seq_id);
        self.park_scheduled_dflash(seq_id);
        if let Some(rt) = self.paged.as_mut() {
            rt.active_scheduled_seqs.remove(&seq_id);
            rt.seq_extra_capture_boundaries.remove(&seq_id);
            rt.state_store.end_seq_use(seq_id);
            rt.state_store.clear_seq_checkpoint(seq_id);
        }
        if !crate::accelerator::host_has_metal() {
            let _ = self.tick_state_disk_inner(Tick::Full { command_pages: 0 }, true);
        }
    }

    fn preempt_scheduled_cache(
        &mut self,
        seq_id: SeqId,
        cache_salt: u64,
        _mode: PreemptionMode,
    ) -> Result<()> {
        self.abort_prefill_run(seq_id);
        self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
        self.release_scheduled_dflash_for(seq_id);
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

    fn abort_scheduled_solo_verify_tree(&mut self, seq_id: SeqId) {
        self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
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

    fn poll_scheduled_restore(
        &mut self,
        _seq_id: SeqId,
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
        let Some(rt) = self.paged.as_mut() else {
            return false;
        };
        let bs = rt.coordinator.full_adapter().block_size().max(1);
        if boundary == 0 || !boundary.is_multiple_of(bs) {
            return false;
        }
        let committed = rt
            .coordinator
            .request_token_count_all(leader_seq)
            .unwrap_or(0);
        let is_future = boundary > committed.max(in_flight_end);
        if !is_future && !matches_unpublished_sub {
            return false;
        }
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
        }
    }
}
