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
use std::time::{Duration, Instant};

use napi::bindgen_prelude::{Error, Result};

use super::{MuseFamilyCommand, MuseGlimmerInner, MusePagedRuntime, MusePrefixState};
use crate::array::MxArray;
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
    ScheduledPrefixAdmission, ScheduledProposalRequest, ScheduledRestoreResult,
    ScheduledVerifyCommit, ScheduledVerifyRow, SchedulerOwnerContext, StepClaims, chat_cmd_config,
    execute_dual_lane_chat_barrier,
};
use crate::engine::scheduler::{
    MeasuredConfig, PreemptionMode, StepKind, StepPlan, is_paged_allocation_blocked,
};
use crate::models::gemma4::dspark::DsparkTap;
use crate::models::muse_glimmer::dflash::DFlashContextCache;
use crate::models::muse_glimmer::kv_cache::ensure_swa_headroom_for_total as grow_swa_headroom;
use crate::models::muse_glimmer::state_disk::{
    BlobReadStart, CaptureOptions, MUSE_MAX_ROLLING_CONTEXT, MUSE_WRITE_BEHIND_MIN_TOKENS,
    MuseBlobRestore, MuseRestore, MuseRestorePhase, MuseStateAnchor, MuseStateGeometry,
    MuseStateStore, PackedDraftWindow, ReadWait, ReclaimOutcome, checkpoint_interval_tokens,
    planned_rolling_checkpoints_after, poll_restore_ticket, restore_muse_state_anchor,
    start_global_chain_prefetch,
};
use crate::stream::{Stream, StreamContext, WiredResidency};
use crate::transformer::paged_kv_cache_adapter::{
    ChainPrefetchStart, ColdTierContext, PagedKVCacheAdapter, RestoreUploadBudget, SeqId,
};
use crate::transformer::{HybridLayerCache, PagedWindowSlot};

/// Minimum wall-clock interval between bounded `Tick::Full` StateDisk passes while a peer turn
/// remains active on CUDA, preventing mid-decode GPU sync bubbles.
const CUDA_ACTIVE_FULL_TICK_INTERVAL: Duration = Duration::from_secs(1);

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

/// Internal sub-slice end offsets within `[start..end)` so structural prefix breakpoints,
/// rolling checkpoints (every 4,096 tokens), and the prompt's deepest complete block junction
/// `((prompt_len - 1) / bs) * bs` are always hit with exact SWA + DFlash2 state even when
/// `PrefillUnit::Measured` chooses arbitrary prefill cut sizes.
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
        for cp in planned_rolling_checkpoints_after(prompt_u32, start_u32, bs) {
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

fn scheduled_decode_swa_lookahead<P>(
    inner: &MuseGlimmerInner,
    turn: Option<
        &crate::engine::scheduler::TurnState<crate::engine::hybrid_scheduler::ScheduledTurn<P>>,
    >,
    row: &crate::engine::scheduler::StepRow,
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
        let has_spec = turn.payload.scheduled_speculation.is_some();
        let cap = if has_spec {
            (row.num_tokens as usize)
                .saturating_sub(1)
                .min(remaining.saturating_sub(1))
        } else {
            0
        };
        u32::try_from(cap.saturating_add(1)).unwrap_or(u32::MAX)
    } else if inner.scheduled_dflash_states.contains_key(&row.seq_id) {
        let active_block = u32::try_from(inner.active_draft_block_size().unwrap_or(0))
            .unwrap_or(0)
            .saturating_add(1);
        row.num_tokens.max(1).min(active_block)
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
            rt.seq_prefix_breakpoints.remove(&seq_id);
        } else {
            rt.seq_prefix_breakpoints.insert(seq_id, normalized);
        }
    }

    /// Merge rolling checkpoints, installed per-sequence structural breakpoints, and the
    /// prompt junction strictly inside `(cached_prefix, prompt_tokens)` in ascending order.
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
            let mut breaks = planned_rolling_checkpoints_after(prompt_tokens, cached_prefix, bs);
            if let Some(extra) = rt.seq_prefix_breakpoints.get(&seq_id) {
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
    /// reclaim idle non-active Group 1 SWA owners (never active scheduled lanes or `0`).
    pub(crate) fn ensure_swa_headroom_for_total(
        &mut self,
        seq_id: SeqId,
        target_total_tokens: u32,
    ) {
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
                });
            }

            // 2. Content-addressed Gen-2 StateStore hit (RAM or SSD StateDisk).
            let hit = self.paged.as_ref().and_then(|rt| {
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, tokens, cache_salt)
            });
            if let Some(hit) = hit
                && let Some(boundary) = self.install_state_hit_sync(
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
        let saved_breakpoints = rt.seq_prefix_breakpoints.remove(&seq_id);
        rt.reset_sequence(seq_id).map_err(Error::from_reason)?;
        if let Some(breakpoints) = saved_breakpoints {
            rt.seq_prefix_breakpoints.insert(seq_id, breakpoints);
        }
        rt.seq_reuse_cache.insert(seq_id, reuse_cache);
        rt.seq_cache_salt.insert(seq_id, cache_salt);
        Ok(MusePrefixState {
            effective_cached_prefix_len: 0,
            suffix_len: tokens.len(),
            cache_salt,
            reuse_cache,
        })
    }

    fn install_state_hit_sync(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
        hit: StoreHit,
        is_preemption_replay: bool,
    ) -> Result<Option<usize>> {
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
    ) -> Result<Option<usize>> {
        let depth = u32::try_from(hit.depth)
            .map_err(|_| Error::from_reason("Muse-Glimmer prefix depth overflows u32"))?;
        let total_budget = u32::try_from(tokens.len())
            .map_err(|_| Error::from_reason("Muse-Glimmer prompt length overflows u32"))?;

        let anchor = if let Some((pre_id, pre_anchor)) = preloaded_anchor
            && pre_id == hit.id
        {
            let rt = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
            rt.state_store
                .finalize_loaded_ssd_anchor(hit.id, pre_anchor, true)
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
            let Some((anchor, _from_ssd)) = anchor_opt else {
                return Ok(None);
            };
            anchor
        };

        if let Some(rt) = self.paged.as_mut() {
            rt.state_store.end_seq_use(seq_id);
            let _ = rt.coordinator.release_request_all(seq_id);
        }

        // Restore Group 0 (13 Full NoPE layers) at exact `depth`.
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
            rt.state_store
                .note_state_hit(&rt.coordinator, seq_id, hit.id, is_preemption_replay, now);
        }
        Ok(Some(hit.depth))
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
                    && rt.state_store.disk.as_ref().is_some_and(|d| !d.staging_free())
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
                seq_id, tokens, reuse_cache, cache_salt, false,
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
                let mut prefix = self.prepare_prefix_sync(seq_id, tokens, false, cache_salt, false)?;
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

    fn poll_blob_restore(
        &mut self,
        restore: &mut MuseRestore,
        tokens: &[u32],
    ) -> Result<()> {
        if let Some(rt) = self.paged.as_mut()
            && let Some(disk) = rt.state_store.disk.as_mut()
        {
            let _ = disk.poll_async_blob_read();
        }
        if matches!(restore.phase, MuseRestorePhase::Lost | MuseRestorePhase::Cold) {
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
                let matching_preloaded = if preloaded
                    .as_ref()
                    .is_some_and(|(id, _, _)| *id == hit.id)
                {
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
                        Ok(Some(matched)) => {
                            bytes_restored = landed_bytes;
                            self.dflash2_turn_contexts.remove(&seq_id);
                            self.scheduled_dflash_states.remove(&seq_id);
                            MusePrefixState {
                                effective_cached_prefix_len: matched,
                                suffix_len: tokens.len().saturating_sub(matched),
                                cache_salt: salt,
                                reuse_cache: true,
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
                let matching_preloaded = if preloaded
                    .as_ref()
                    .is_some_and(|(id, _, _)| *id == hit.id)
                {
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
                        Ok(Some(matched)) => {
                            self.dflash2_turn_contexts.remove(&seq_id);
                            self.scheduled_dflash_states.remove(&seq_id);
                            MusePrefixState {
                                effective_cached_prefix_len: matched,
                                suffix_len: tokens.len().saturating_sub(matched),
                                cache_salt: salt,
                                reuse_cache: true,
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
        let extra_prefill_breaks = HybridSchedulerBackend::extra_prefill_breaks_for(
            self,
            seq_id,
            prompt_u32,
            cached_u32,
        );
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
                let has_covering_window = frontier > 0
                    && rt.draft_windows.get(&seq_id).is_some_and(|w| {
                        w.end() == frontier && w.begin() == frontier.saturating_sub(w.slots())
                    });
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
                let lookups =
                    Self::muse_kept_lookups(kept, &wanted, query.rights.certain_reuse);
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
                        let exclusive_ram = entry
                            .ram()
                            .map_or(0, MuseStateAnchor::exclusive_ram_bytes);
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
                    Instant::now().saturating_duration_since(last)
                        >= CUDA_ACTIVE_FULL_TICK_INTERVAL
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
        self.paged.as_ref().map_or_else(
            super::super::memory::default_prefill_chunk_rows,
            |rt| (rt.prefill_chunk_size as u32).max(1),
        )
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
        let mut stand_in =
            MuseStateStore::new_ram_only(rt.coordinator.full_adapter().block_size().max(1), recency);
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
            return self.dflash2_turn_contexts.len() + self.scheduled_dflash_states.len();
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
            + rt.seq_prefix_breakpoints.len()
            + rt.active_scheduled_seqs.len()
            + rt.state_store.per_sequence_entries()
            + self.sliding_cold_checkpoints.len()
            + self.dflash2_turn_contexts.len()
            + self.scheduled_dflash_states.len()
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
        self.release_scheduled_dflash_for(seq_id);
        self.release_paged_request(seq_id)
            .map(|_| ())
            .map_err(Error::from_reason)
    }

    fn scheduled_turn_closed(&mut self, seq_id: SeqId) {
        self.park_scheduled_dflash(seq_id);
        if let Some(rt) = self.paged.as_mut() {
            rt.active_scheduled_seqs.remove(&seq_id);
            rt.seq_prefix_breakpoints.remove(&seq_id);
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

    fn scheduled_sampled_rows(&self) -> bool {
        self.dflash2.is_some()
    }

    fn scheduled_speculation_owners(&self) -> usize {
        self.scheduled_dflash_states.len()
    }

    fn complete_scheduled_draft_state(&self, seq_ids: &[SeqId]) -> Result<()> {
        let mut arrays = Vec::new();
        for seq in seq_ids {
            if let Some(state) = self.scheduled_dflash_states.get(seq) {
                state.context.collect_arrays(&mut arrays);
            }
        }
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
        }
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
        if start >= end {
            return Err(Error::from_reason(
                "Muse-Glimmer paged prefill slice requires at least one token",
            ));
        }
        self.set_active_paged_owner(seq_id);

        // Reserve BOTH Group 0 (Full) and Group 1 (SWA) blocks upfront for the entire
        // `[start..end)` slice before executing sub-slice 0 so a later sub-slice can NEVER
        // hit an allocation refusal after earlier sub-slices mutated KV cursors, pruned SWA
        // blocks, or advanced draft contexts.
        self.reserve_prefill_slice_blocks(seq_id, start, end)?;

        let uses_state_disk = self
            .paged
            .as_ref()
            .is_some_and(MusePagedRuntime::uses_state_disk);
        let bs = self
            .paged
            .as_ref()
            .map_or(16, |rt| rt.coordinator.full_adapter().block_size().max(1));
        let subs = if base.reuse_cache && uses_state_disk {
            let extra = self
                .paged
                .as_ref()
                .and_then(|rt| rt.seq_prefix_breakpoints.get(&seq_id));
            prefill_sub_boundaries_with_extra(start, end, source.len(), bs, extra)
        } else {
            vec![end]
        };

        let prompt_u32 = u32::try_from(source.len()).unwrap_or(u32::MAX);
        let junction = (prompt_u32.saturating_sub(1) / bs) * bs;
        let interval = checkpoint_interval_tokens();
        let rolling_step = if interval == 0 {
            bs
        } else {
            interval.next_multiple_of(bs)
        };

        let mut final_logits = None;
        let mut sub_start = start;
        let run_res: Result<Option<MxArray>> = (|| {
            for sub_end in subs {
                if sub_end <= sub_start {
                    continue;
                }
                let is_final_sub = sub_end >= source.len();
                let sub_logits = {
                    let _stream_ctx = StreamContext::new(generation_stream);
                    if self.scheduled_dflash_states.contains_key(&seq_id) {
                        self.prefill_scheduled_dflash(
                            seq_id,
                            &source[sub_start..sub_end],
                            sub_start as u32,
                            is_final_sub,
                        )?
                    } else if self.dflash2.is_some()
                        && base.reuse_cache
                        && let Some(tap_ids) =
                            self.active_draft_tap_layers().map(<[usize]>::to_vec)
                    {
                        let mut tap = DsparkTap::new(&tap_ids);
                        let out = self.run_paged_prefill_slice_opt(
                            &source[sub_start..sub_end],
                            sub_start as u32,
                            is_final_sub,
                            Some(&mut tap),
                        )?;
                        self.record_taps_to_draft_window_best_effort(
                            seq_id,
                            sub_start as u32,
                            &tap.captured,
                            sub_end.saturating_sub(sub_start),
                        );
                        out
                    } else {
                        self.run_paged_prefill_slice_opt(
                            &source[sub_start..sub_end],
                            sub_start as u32,
                            is_final_sub,
                            None,
                        )?
                    }
                };
                if is_final_sub {
                    final_logits = sub_logits;
                }

                // Capture Gen-2 StateDisk structural breakpoints, prompt junction, and rolling
                // checkpoints on block-aligned sub-slice boundaries strictly before prompt end.
                if base.reuse_cache && uses_state_disk {
                    let sub_end_u32 = u32::try_from(sub_end).unwrap_or(u32::MAX);
                    if sub_end_u32 > 0 && sub_end_u32.is_multiple_of(bs) && sub_end < source.len() {
                        let is_structural = self.paged.as_ref().is_some_and(|rt| {
                            rt.seq_prefix_breakpoints
                                .get(&seq_id)
                                .is_some_and(|set| set.contains(&sub_end_u32))
                        });
                        let is_junction = junction > 0 && sub_end_u32 == junction;
                        let is_rolling = !is_structural
                            && !is_junction
                            && sub_end <= MUSE_MAX_ROLLING_CONTEXT
                            && sub_end_u32.is_multiple_of(rolling_step);
                        if is_structural || is_junction {
                            let now = self.governor_now();
                            self.maybe_capture_state_boundary_best_effort(
                                seq_id,
                                source,
                                sub_end_u32,
                                base.cache_salt,
                                StateClass::Ordinary,
                                CaptureOptions {
                                    keep_prev_checkpoint: true,
                                    enqueue_write_behind: true,
                                    is_head: true,
                                    now,
                                },
                            );
                        } else if is_rolling {
                            let now = self.governor_now();
                            self.maybe_capture_state_boundary_best_effort(
                                seq_id,
                                source,
                                sub_end_u32,
                                base.cache_salt,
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
                }
                sub_start = sub_end;
            }
            Ok(final_logits)
        })();

        match run_res {
            Ok(logits) => Ok(logits),
            Err(err) => {
                self.release_unrecorded_prefill_tail_blocks(seq_id);
                // Defense in depth: never return an `is_paged_allocation_blocked` error after
                // partial sub-slice progress, because the shared scheduler treats that as zero
                // progress and retries from the original `start` offset.
                if sub_start > start && is_paged_allocation_blocked(&err.reason) {
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer prefill sub-slice invariant violation for seq {seq_id}: \
                         unexpected block shortage after advancing cursor from {start} to {sub_start}"
                    )));
                }
                Err(err)
            }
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
            return planned_rolling_checkpoints_after(prompt_tokens, cached_prefix, bs);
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
