//! Continuous-batching [`HybridSchedulerBackend`] for Inkling-2-Mini.
//!
//! Features:
//! - Unified [`Governor`] ledger reclamation (`reclaims_in_order = true`, `JudgePolicy::Ledger`)
//! - 500ms decode-gap prefill pacing (`MeasuredConfig` with `DECODE_GAP_MS = 500.0`)
//! - 100ms layer-chunked prefill interleaving (`prefill_runs_in_passes`, `run_scheduled_prefill_pass`)
//! - Fused `[N, 1]` batched decode across concurrent lanes (`run_paged_decode_step_batched`)
//! - Clean preemption replay (`preempt_scheduled_cache` releasing Global KV + SWA KV + ShortConv)
//! - Qwen 3.8-style StateDisk SSD cache (`WaitingForSsd` async restore via `Inkling2Restore`,
//!   rolling prefill checkpoints every 4096 tokens, turn-end ordinary states, restart `adopt_states`)
//! - Exclusive barrier lane for vision/media turns (`execute_chat_barrier`)

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use napi::bindgen_prelude::{Error, Result};

use crate::array::MxArray;
use crate::disk_tier::state_disk::{Tick, copy_demand_bytes, instant_at, point_in_use};
use crate::disk_tier::store::{Entry, EntryId, StateBytes, StateClass, StoreHit};
use crate::engine::backend::ChatBackend;
use crate::engine::cmd::ChatCmd;
use crate::engine::governor::allocate::{
    KvAdmission, Refusal, UnitSources, allocate as governor_allocate,
};
use crate::engine::governor::governor::{
    ClaimHandle, ClaimRef, DFlash2DiskStatus, DFlash2StateStatus, DiskMode, Governor,
    MemoryAccounts, ModelGuard, Scope,
};
use crate::engine::governor::ledger::{
    CertainReuse, ClaimClass, ClaimSpec, FreeOutcome, Need, Reserves, Stage, TakeRights,
    Taken as LedgerTaken, UnitKey, UnitRuns, Victim, VictimQuery, VictimSource, WantedChains,
};
use crate::engine::hybrid_scheduler::{
    DualLaneChatBarrier, HybridSchedulerBackend, HybridSchedulerState, HybridStepExecutor,
    ScheduledPrefillPass, ScheduledPrefixAdmission, ScheduledRestoreResult, SchedulerOwnerContext,
    StepClaims, execute_dual_lane_chat_barrier,
};
use crate::engine::model_command::{FamilyCommand, ModelCommand};
use crate::engine::scheduler::{
    MeasuredConfig, PreemptionMode, StepPlan, is_paged_allocation_blocked,
};
use crate::engine::spec_paged::{SpecPagedCache, VerifyTicket};
use crate::model_thread::ResponseTx;
use crate::stream::{Stream, WiredResidency};
use crate::transformer::paged_kv_cache_adapter::{
    ChainPrefetchStart, PagedKVCacheAdapter, RestoreUploadBudget, SeqId,
};

use super::kv_cache::INKLING2_PAGED_PREFILL_MAX_CHUNK;
use super::memory::short_conv_state_bytes;
use super::model::{Inkling2FlatCache, Inkling2Inner};
use super::paged_forward::{Inkling2PagedRuntime, Inkling2PrefixState};
use super::state_disk::{
    BoundaryDraftWindow, CaptureOptions, INKLING2_WRITE_BEHIND_MIN_TOKENS, Inkling2Restore,
    Inkling2RestorePhase, Inkling2StateAnchor, ReclaimOutcome, install_anchor_swa_and_conv,
    planned_rolling_checkpoints, poll_restore_ticket, start_global_chain_prefetch,
};

/// Minimum wall-clock interval between bounded `Tick::Full` StateDisk passes while a peer turn
/// remains active on CUDA (~1 ms D2H capture per 1,000 ms = ~0.1% overhead, preventing mid-decode
/// GPU bubbles while ensuring completed turns' due write-behind anchors and owed KV chains still
/// advance steadily to SSD).
pub const CUDA_ACTIVE_FULL_TICK_INTERVAL: Duration = Duration::from_secs(1);

/// Maximum synchronous KV block D2H captures per non-reclaim `Tick::Full` while
/// another CUDA turn is actively decoding, bounding per-tick stall to ~1 ms
/// instead of bursting all 32 idle queue slots mid-decode.
pub const CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK: usize = 2;

/// Resolve the effective StateDisk [`Tick`] for `Inkling2Inner::tick_state_disk`:
/// - On Metal (`host_has_metal == true`), always preserve `tick`.
/// - On CUDA (`host_has_metal == false`), while active scheduled or exclusive turns are
///   running (`active_turns == true`) and `!allow_cuda_active_full`, downgrade `Tick::Full`
///   to non-blocking `Tick::Poll` so `chain_step` D2H `cudaStreamSynchronize` never inserts
///   mid-decode GPU bubbles.
/// - Bounded periodic CUDA progress (at most once per [`CUDA_ACTIVE_FULL_TICK_INTERVAL`] when
///   SSD work is due), turn-close (`allow_cuda_active_full == true`), idle ticks (`!active_turns`),
///   and governor claim waits (`Tick::Wait`) run their full tick so SSD persistence never starves
///   under saturated concurrency or long peer decodes, and memory reclaim never stalls.
#[inline]
pub fn effective_state_disk_tick(
    tick: Tick,
    host_has_metal: bool,
    active_turns: bool,
    allow_cuda_active_full: bool,
) -> Tick {
    if !host_has_metal
        && !allow_cuda_active_full
        && active_turns
        && matches!(tick, Tick::Full { .. })
    {
        Tick::Poll
    } else {
        tick
    }
}

/// Compute the mandatory Group 1 (SWA) lookahead rows needed by one scheduled decode
/// `row` in `claim_step_rows` for its committed 1D wave (`<= 8` rows), capped by
/// `remaining`. Optional solo-tree widening (`> 8` up to `16`) runs opportunistically
/// inside `try_reserve_scheduled_solo_tree_lookahead` under the active governor scope
/// using only already-free blocks and never evicts idle SWA owners or cached prefixes.
fn scheduled_decode_swa_lookahead<P>(
    inner: &Inkling2Inner,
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
    } else if inner.scheduled_dspark.seq_lanes.contains_key(&row.seq_id) {
        let active_block = u32::try_from(inner.active_draft_block_size().unwrap_or(0))
            .unwrap_or(0)
            .saturating_add(1);
        row.num_tokens.max(1).min(active_block)
    } else {
        row.num_tokens.max(1)
    }
}

/// Family-specific commands routed to Inkling-2-Mini's dedicated model thread.
pub enum Inkling2FamilyCommand {
    /// Flush waiting ordinary states (if persistent) and close the SSD cache tier by `deadline_ms`
    /// (milliseconds since Unix epoch on `Date.now()`'s clock).
    CloseCache {
        deadline_ms: f64,
        reply: ResponseTx<bool>,
    },
}

impl FamilyCommand<Inkling2Inner> for Inkling2FamilyCommand {
    fn execute(self, inner: &mut Inkling2Inner) {
        match self {
            Inkling2FamilyCommand::CloseCache { deadline_ms, reply } => {
                let ok = inner.close_state_disk(instant_at(deadline_ms));
                let _ = reply.send(Ok(ok));
            }
        }
    }
}

/// Commands dispatched from NAPI methods to the Inkling-2-Mini model thread.
pub type Inkling2Cmd = ModelCommand<Inkling2FamilyCommand>;

/// Generic continuous-batching scheduler state for Inkling-2-Mini.
pub type Inkling2SchedulerState = HybridSchedulerState<Inkling2Inner>;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Test-only hook: force optional `DraftContextWindow` materialization inside
    /// `install_state_hit_sync` to return an error for one `SeqId`, verifying best-effort
    /// isolation while the target prefix (Global KV, SWA, ShortConv) still restores cleanly.
    pub static FAIL_DRAFT_WINDOW_RESTORE_SEQ: std::cell::Cell<Option<SeqId>> =
        const { std::cell::Cell::new(None) };
    /// Test-only counter: number of times `FAIL_DRAFT_WINDOW_RESTORE_SEQ` triggered.
    pub static DRAFT_WINDOW_RESTORE_INJECTED_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    /// Test-only hook: force `DFlash2ContextCache::restore` inside `begin_scheduled_dspark` /
    /// `prime_dspark_prefix_state` to return an error for one `SeqId`, verifying clean fallback
    /// (scheduled AR keeping the restored target prefix, or exclusive cold prefill).
    pub static FAIL_DRAFT_KV_RESTORE_SEQ: std::cell::Cell<Option<SeqId>> =
        const { std::cell::Cell::new(None) };
    /// Test-only counter: number of times `FAIL_DRAFT_KV_RESTORE_SEQ` triggered.
    pub static DRAFT_KV_RESTORE_INJECTED_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    /// Test-only hook: force `install_state_hit_sync` to return a non-allocation error for one
    /// `SeqId`, verifying that `StagingReady` landing propagates non-allocation errors instead of
    /// swallowing them into cold fallback.
    pub static FAIL_INSTALL_STATE_HIT_SEQ: std::cell::Cell<Option<SeqId>> =
        const { std::cell::Cell::new(None) };
}

/// Per-owner metadata persisted across turns by [`HybridSchedulerState`].
#[derive(Default)]
pub struct Inkling2OwnerState {
    pub cached_token_history: Vec<u32>,
    pub cached_image_key: Option<u64>,
    pub cached_paged_image_token_positions: Vec<(u32, u64)>,
    pub flat_cache: Option<Inkling2FlatCache>,
    pub cuda_cache: Option<super::cuda_kv::Inkling2CudaCache>,
    pub cuda_dflash2_ctx: Option<crate::models::qwen3_5::dflash2::DFlash2ContextCache>,
    pub cuda_dspark_ctx: Option<super::dspark::Inkling2DsparkContext>,
}

impl DualLaneChatBarrier for Inkling2Inner {
    fn prepare_reset_barrier(&mut self) {
        self.prefill_runs.clear();
        if let Some(rt) = self.paged.as_mut() {
            rt.active_seq = 0;
        }
    }

    fn command_uses_flat_lane(&self, _command: &ChatCmd) -> bool {
        self.paged.is_none()
    }

    fn prepare_ownerless_barrier(&mut self, flat_lane: bool) {
        if flat_lane {
            return;
        }
        if let Some(rt) = self.paged.as_mut() {
            let switched_from_named = rt.active_seq != 0;
            rt.active_seq = 0;
            if switched_from_named {
                self.cached_token_history.clear();
                if let Some((key, pos)) = rt.seq_image_lineage.get(&0).cloned() {
                    self.cached_image_key = Some(key);
                    rt.cached_paged_image_token_positions = pos;
                } else {
                    self.cached_image_key = None;
                    rt.cached_paged_image_token_positions.clear();
                }
            }
        } else {
            self.cached_token_history.clear();
            self.cached_image_key = None;
        }
        if let Some(ref mut ctx) = self.cuda_dflash2_ctx {
            ctx.reset();
        }
        self.cuda_dspark_ctx = None;
    }

    fn finish_ownerless_barrier(&mut self, flat_lane: bool) {
        if !flat_lane && !ChatBackend::has_live_session(self) {
            let _ = self.release_scheduled_cache(0);
        }
    }

    fn owner_has_flat_state(state: &Self::OwnerState) -> bool {
        state.flat_cache.is_some() || state.cuda_cache.is_some()
    }

    fn install_flat_owner_state(&mut self, state: Self::OwnerState) {
        self.flat_cache = state.flat_cache;
        self.cuda_cache = state.cuda_cache;
        self.cuda_dflash2_ctx = state.cuda_dflash2_ctx;
        self.cuda_dspark_ctx = state.cuda_dspark_ctx;
        self.cached_token_history = state.cached_token_history;
        self.cached_image_key = state.cached_image_key;
        if let Some(rt) = self.paged.as_mut() {
            rt.cached_paged_image_token_positions.clear();
        }
    }

    fn capture_flat_owner_state(&mut self) -> Self::OwnerState {
        Inkling2OwnerState {
            cached_token_history: std::mem::take(&mut self.cached_token_history),
            cached_image_key: self.cached_image_key.take(),
            cached_paged_image_token_positions: Vec::new(),
            flat_cache: self.flat_cache.take(),
            cuda_cache: self.cuda_cache.take(),
            cuda_dflash2_ctx: self.cuda_dflash2_ctx.take(),
            cuda_dspark_ctx: self.cuda_dspark_ctx.take(),
        }
    }

    fn install_paged_owner_state(&mut self, seq_id: SeqId, state: Self::OwnerState) {
        self.cached_token_history = state.cached_token_history;
        self.cached_image_key = state.cached_image_key;
        if let Some(rt) = self.paged.as_mut() {
            rt.active_seq = seq_id;
            rt.cached_paged_image_token_positions = state.cached_paged_image_token_positions;
            if let Some(key) = self.cached_image_key {
                rt.seq_image_lineage
                    .insert(seq_id, (key, rt.cached_paged_image_token_positions.clone()));
            } else {
                rt.seq_image_lineage.remove(&seq_id);
            }
        }
    }

    fn capture_paged_owner_state(&mut self) -> Self::OwnerState {
        Inkling2OwnerState {
            cached_token_history: self.cached_token_history.clone(),
            cached_image_key: self.cached_image_key,
            cached_paged_image_token_positions: self
                .paged
                .as_ref()
                .map(|rt| rt.cached_paged_image_token_positions.clone())
                .unwrap_or_default(),
            flat_cache: None,
            cuda_cache: None,
            cuda_dflash2_ctx: None,
            cuda_dspark_ctx: None,
        }
    }

    fn release_dead_paged_owner(&mut self, seq_id: SeqId) {
        let _ = self.release_scheduled_cache(seq_id);
    }
}

/// Bounded wait budget when exclusive-turn reclaim has no non-SSD victims left and must wait
/// for in-flight StateDisk state/chain writes to land and unmark Global KV blocks.
const EXCLUSIVE_SSD_RECLAIM_WAIT_BUDGET: Duration =
    Duration::from_secs(crate::engine::governor::wait::RESOURCE_WAIT_SECONDS as u64);

/// Poll slice for StateDisk `Tick::Wait` during bounded exclusive-turn SSD reclaim waits,
/// keeping turn cancellation responsive while advancing chain offloads.
const EXCLUSIVE_SSD_RECLAIM_POLL_SLICE: Duration = Duration::from_millis(25);

/// Short event-wait / sleep slice when a StateDisk tick made no immediate progress while
/// background disk worker writes are in flight, preventing 100% CPU busy-spinning.
const EXCLUSIVE_SSD_RECLAIM_IDLE_SLICE: Duration = Duration::from_millis(5);

/// Which KV pool group(s) require blocks during an exclusive-turn reclaim attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExclusiveReclaimScope {
    /// Global (Group 0) or both groups need blocks: reclaim `StateStore` checkpoints,
    /// then idle owners and ordinary `StateStore` marks in unified `CacheRecency` order.
    Any,
    /// Only SWA (Group 1) needs blocks: skip `StateStore` checkpoints and ordinary marks
    /// (which only pin Global KV, never SWA), and only reclaim idle owners that hold live
    /// Group 1 (SWA) blocks.
    SlidingOnly,
}

/// Per-allocation reclaim cursor for exclusive barrier turns.
///
/// Defers SSD-backed `StateStore` entries (`pending_ssd`) until non-blocking victims are
/// exhausted, records unprogressable entries in `skipped`, and initializes `wait_deadline`
/// at most once per allocation attempt.
#[derive(Default)]
pub struct ExclusiveReclaimState {
    pub skipped: HashSet<EntryId>,
    pub pending_ssd: Vec<EntryId>,
    wait_deadline: Option<Instant>,
}

impl ExclusiveReclaimState {
    fn is_deferred(&self, id: EntryId) -> bool {
        self.skipped.contains(&id) || self.pending_ssd.contains(&id)
    }

    pub fn push_pending_ssd(&mut self, id: EntryId) {
        if !self.skipped.contains(&id) && !self.pending_ssd.contains(&id) {
            self.pending_ssd.push(id);
        }
    }
}

/// Mirror of `HybridStateStore`'s `Entry::marks_chain`: an entry pins its Global KV chain
/// while it holds a RAM copy or an SSD copy whose Global KV blocks are still owed to disk.
pub fn store_entry_marks_chain<S>(entry: &Entry<S>) -> bool {
    entry.ram().is_some() || entry.disk().is_some_and(|d| d.chain_owed)
}

/// Whether the attached StateDisk tier can still advance or land an in-flight write.
fn state_disk_can_progress(rt: &Inkling2PagedRuntime) -> bool {
    rt.state_store.disk.as_ref().is_some_and(|disk| {
        disk.writable()
            || disk.writing()
            || disk.chain.as_ref().is_some_and(|c| !c.in_flight.is_empty())
    })
}

/// Choose [`ExclusiveReclaimScope::SlidingOnly`] when Group 0 (Global) already has enough
/// free/evictable blocks for advancing `seq_id` to `new_total_tokens` and ONLY Group 1 (SWA)
/// is short — avoiding unnecessary eviction of Global `StateStore` checkpoints or marks that
/// cannot free any SWA block.
pub fn exclusive_reclaim_scope_for_total(
    rt: &Inkling2PagedRuntime,
    seq_id: SeqId,
    new_total_tokens: u32,
) -> ExclusiveReclaimScope {
    let Some(swa) = rt.coordinator.sliding_adapter() else {
        return ExclusiveReclaimScope::Any;
    };
    let full = rt.coordinator.full_adapter();
    let full_bs = full.block_size();
    let swa_bs = swa.block_size();
    if full_bs == 0 || swa_bs == 0 {
        return ExclusiveReclaimScope::Any;
    }
    let (Ok(full_tel), Ok(swa_tel)) = (full.block_telemetry(), swa.block_telemetry()) else {
        return ExclusiveReclaimScope::Any;
    };
    let full_cur = full
        .block_table_for(seq_id)
        .map_or(0, |t| t.num_blocks() as u32);
    let full_need = new_total_tokens.div_ceil(full_bs).saturating_sub(full_cur);
    let full_avail = full_tel
        .free_blocks
        .saturating_add(full_tel.evictable_blocks);

    let swa_cur = swa
        .block_table_for(seq_id)
        .map_or(0, |t| t.num_blocks() as u32);
    let swa_need = new_total_tokens.div_ceil(swa_bs).saturating_sub(swa_cur);
    let swa_avail = swa_tel.free_blocks.saturating_add(swa_tel.evictable_blocks);

    if full_need <= full_avail && swa_need > swa_avail {
        ExclusiveReclaimScope::SlidingOnly
    } else {
        ExclusiveReclaimScope::Any
    }
}

/// Reclaim or advance one marked `StateStore` entry for an exclusive turn without blocking.
///
/// Returns `true` if the entry was removed/unmarked or Global `marked_blocks()` decreased
/// immediately; otherwise defers `id` to `state.pending_ssd` (when StateDisk can still land
/// an in-flight write) or `state.skipped` (when unprogressable) so immediate non-SSD victims
/// are always tried first before any bounded SSD wait.
fn reclaim_store_entry_for_exclusive(
    rt: &mut Inkling2PagedRuntime,
    id: EntryId,
    state: &mut ExclusiveReclaimState,
) -> bool {
    if rt.state_store.is_protected_by_pending_direct_publish(id) {
        state.skipped.insert(id);
        return false;
    }
    let Some(has_ram) = rt
        .state_store
        .store
        .get(id)
        .map(|entry| entry.ram().is_some())
    else {
        state.skipped.insert(id);
        return false;
    };
    let marked_before = rt.coordinator.full_adapter().marked_blocks();
    let defer = |rt: &Inkling2PagedRuntime, state: &mut ExclusiveReclaimState| {
        if state_disk_can_progress(rt) {
            state.push_pending_ssd(id);
        } else {
            state.skipped.insert(id);
        }
    };

    if has_ram {
        match rt.state_store.reclaim_entry(&rt.coordinator, id) {
            ReclaimOutcome::Erased => return true,
            ReclaimOutcome::RamDropped | ReclaimOutcome::Spilled => {
                let still_marks = rt
                    .state_store
                    .store
                    .get(id)
                    .is_some_and(store_entry_marks_chain);
                if !still_marks || rt.coordinator.full_adapter().marked_blocks() < marked_before {
                    return true;
                }
                rt.state_store.tick(
                    &rt.coordinator,
                    Tick::Wait {
                        deadline: Instant::now(),
                    },
                );
                let still_marks_after = rt
                    .state_store
                    .store
                    .get(id)
                    .is_some_and(store_entry_marks_chain);
                if !still_marks_after
                    || rt.coordinator.full_adapter().marked_blocks() < marked_before
                {
                    return true;
                }
                defer(rt, state);
                return false;
            }
            ReclaimOutcome::Pending => {
                rt.state_store.tick(
                    &rt.coordinator,
                    Tick::Wait {
                        deadline: Instant::now(),
                    },
                );
                let still_marks_after = rt
                    .state_store
                    .store
                    .get(id)
                    .is_some_and(store_entry_marks_chain);
                if !still_marks_after
                    || rt.coordinator.full_adapter().marked_blocks() < marked_before
                {
                    return true;
                }
                defer(rt, state);
                return false;
            }
            ReclaimOutcome::Protected => {
                state.skipped.insert(id);
                return false;
            }
        }
    }

    // Disk-only entry with `chain_owed`: drive one non-blocking tick to advance chain offload;
    // if still pinned, defer to `pending_ssd` so non-SSD victims are tried before waiting.
    rt.state_store.tick(
        &rt.coordinator,
        Tick::Wait {
            deadline: Instant::now(),
        },
    );
    let still_marks_after = rt
        .state_store
        .store
        .get(id)
        .is_some_and(store_entry_marks_chain);
    if !still_marks_after || rt.coordinator.full_adapter().marked_blocks() < marked_before {
        return true;
    }
    defer(rt, state);
    false
}

/// Retry `reclaim_entry` on deferred `pending_ssd` entries that still hold a RAM copy:
/// - Any entry whose own disk state write just landed drops RAM immediately (`RamDropped`).
/// - If no deferred entry is already spilling its chain (`ram().is_none()`) and the staging
///   buffer is free (or disk became non-writable), advance at most one deferred RAM entry.
fn retry_pending_ssd_ram_reclaim(rt: &mut Inkling2PagedRuntime, pending_ssd: &[EntryId]) {
    for &id in pending_ssd {
        let ready_to_drop_ram = rt
            .state_store
            .store
            .get(id)
            .is_some_and(|e| e.ram().is_some() && e.disk().is_some_and(|c| c.landed));
        if ready_to_drop_ram {
            let _ = rt.state_store.reclaim_entry(&rt.coordinator, id);
        }
    }
    let has_spilling_chain = pending_ssd.iter().any(|&id| {
        rt.state_store
            .store
            .get(id)
            .is_some_and(|e| e.ram().is_none() && store_entry_marks_chain(e))
    });
    if has_spilling_chain {
        return;
    }
    let can_stage_next = rt
        .state_store
        .disk
        .as_ref()
        .is_none_or(|disk| !disk.writing() || !disk.writable());
    if !can_stage_next {
        return;
    }
    if let Some(&id) = pending_ssd.iter().find(|&&id| {
        rt.state_store
            .store
            .get(id)
            .is_some_and(|e| e.ram().is_some())
    }) {
        let _ = rt.state_store.reclaim_entry(&rt.coordinator, id);
    }
}

fn is_exclusive_reclaim_cancelled(
    turn_cancel: Option<&Arc<std::sync::atomic::AtomicBool>>,
) -> bool {
    turn_cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
        || crate::engine::governor::governor::cancelled()
}

impl Inkling2Inner {
    /// Bounded, cancellation-aware wait for deferred SSD `StateStore` writes to land and
    /// unmark Global KV blocks once no immediate non-SSD victims remain.
    fn wait_for_pending_ssd_reclaim(&mut self, state: &mut ExclusiveReclaimState) -> bool {
        let Some(marked_before) = self
            .paged
            .as_ref()
            .map(|rt| rt.coordinator.full_adapter().marked_blocks())
        else {
            return false;
        };
        let wait_deadline = *state
            .wait_deadline
            .get_or_insert_with(|| Instant::now() + EXCLUSIVE_SSD_RECLAIM_WAIT_BUDGET);

        let prune_and_check = |rt: &Inkling2PagedRuntime, pending: &mut Vec<EntryId>| -> bool {
            let before_len = pending.len();
            pending.retain(|&id| {
                rt.state_store
                    .store
                    .get(id)
                    .is_some_and(store_entry_marks_chain)
            });
            pending.len() < before_len
                || rt.coordinator.full_adapter().marked_blocks() < marked_before
        };

        let turn_cancel = self.turn_cancel.as_ref();
        while !is_exclusive_reclaim_cancelled(turn_cancel) && Instant::now() < wait_deadline {
            let Some(rt) = self.paged.as_mut() else {
                break;
            };
            retry_pending_ssd_ram_reclaim(rt, &state.pending_ssd);
            if prune_and_check(rt, &mut state.pending_ssd) {
                return true;
            }

            let slice_deadline =
                (Instant::now() + EXCLUSIVE_SSD_RECLAIM_POLL_SLICE).min(wait_deadline);
            let progressed = rt.state_store.tick(
                &rt.coordinator,
                Tick::Wait {
                    deadline: slice_deadline,
                },
            );
            retry_pending_ssd_ram_reclaim(rt, &state.pending_ssd);
            if prune_and_check(rt, &mut state.pending_ssd) {
                return true;
            }

            if !state_disk_can_progress(rt) {
                break;
            }

            // Avoid busy-spinning while background disk worker writes complete.
            if !progressed
                && Instant::now() < wait_deadline
                && !is_exclusive_reclaim_cancelled(turn_cancel)
            {
                let idle_deadline =
                    (Instant::now() + EXCLUSIVE_SSD_RECLAIM_IDLE_SLICE).min(wait_deadline);
                let awaited = rt
                    .state_store
                    .disk
                    .as_ref()
                    .is_some_and(|disk| disk.engine.await_landing(idle_deadline));
                if !awaited {
                    let remaining = wait_deadline.saturating_duration_since(Instant::now());
                    if !remaining.is_zero() {
                        std::thread::sleep(remaining.min(EXCLUSIVE_SSD_RECLAIM_IDLE_SLICE));
                    }
                }
            }
        }

        for id in state.pending_ssd.drain(..) {
            state.skipped.insert(id);
        }
        false
    }

    /// Scoped on-demand reclaim primitive for exclusive barrier turns (`exclusive_turn_active`).
    ///
    /// Reclaims at most ONE victim per call (never `active_seq`, never ownerless `seq_id = 0`,
    /// and never `protected_store`):
    /// - Under [`ExclusiveReclaimScope::Any`]: follows Splash's `Phase::Checkpoints` then
    ///   unified `CacheRecency` stamp order across idle named owners and marked ordinary
    ///   `StateStore` entries, deferring in-flight SSD writes until immediate victims are
    ///   exhausted and then waiting within a bounded, cancellation-aware budget.
    /// - Under [`ExclusiveReclaimScope::SlidingOnly`]: skips `StateStore` entries (which only
    ///   pin Global KV, never SWA) and reclaims only idle named owners holding live Group 1
    ///   (SWA) blocks.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_reclaim_one_for_exclusive(
        &mut self,
        active_seq: SeqId,
        scope: ExclusiveReclaimScope,
        reclaim_state: &mut ExclusiveReclaimState,
        protected_store: Option<EntryId>,
    ) -> bool {
        self.try_reclaim_one_for_exclusive_inner(active_seq, scope, reclaim_state, protected_store)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_reclaim_one_for_exclusive(
        &mut self,
        active_seq: SeqId,
        scope: ExclusiveReclaimScope,
        reclaim_state: &mut ExclusiveReclaimState,
        protected_store: Option<EntryId>,
    ) -> bool {
        self.try_reclaim_one_for_exclusive_inner(active_seq, scope, reclaim_state, protected_store)
    }

    fn try_reclaim_one_for_exclusive_inner(
        &mut self,
        active_seq: SeqId,
        scope: ExclusiveReclaimScope,
        reclaim_state: &mut ExclusiveReclaimState,
        protected_store: Option<EntryId>,
    ) -> bool {
        if !self
            .paged
            .as_ref()
            .is_some_and(|rt| rt.exclusive_turn_active)
        {
            return false;
        }

        loop {
            // Phase 1: Disposable `StateClass::Checkpoint` entries (oldest `last_used` first).
            // Skipped under `SlidingOnly` since `StateStore` marks only pin Global KV blocks.
            if scope == ExclusiveReclaimScope::Any {
                let checkpoint_victim = self.paged.as_ref().and_then(|rt| {
                    rt.state_store
                        .store
                        .entries()
                        .filter(|entry| {
                            entry.checkpoint()
                                && store_entry_marks_chain(entry)
                                && !reclaim_state.is_deferred(entry.id())
                                && Some(entry.id()) != protected_store
                                && !rt
                                    .state_store
                                    .is_protected_by_pending_direct_publish(entry.id())
                        })
                        .min_by_key(|entry| (entry.last_used(), entry.id()))
                        .map(Entry::id)
                });
                if let Some(id) = checkpoint_victim {
                    let Some(rt) = self.paged.as_mut() else {
                        return false;
                    };
                    if reclaim_store_entry_for_exclusive(rt, id, reclaim_state) {
                        return true;
                    }
                    continue;
                }
            }

            // Phase 2: Merge idle named owners (`candidate != active_seq && candidate != 0`;
            // ownerless `seq_id = 0` is reserved and never reclaimed by named turns) and marked
            // ordinary `StateStore` entries on their shared `CacheRecency` stamp clock.
            let best_owner: Option<(u64, SeqId)> = self.paged.as_ref().and_then(|rt| {
                let full = rt.coordinator.full_adapter();
                if scope == ExclusiveReclaimScope::SlidingOnly {
                    let swa = rt.coordinator.sliding_adapter()?;
                    return swa
                        .live_seq_ids()
                        .into_iter()
                        .filter(|&seq| seq != active_seq && seq != 0)
                        .map(|seq| (full.turn_end_stamp(seq).unwrap_or(0), seq))
                        .min();
                }
                let mut candidates: Vec<SeqId> = full.live_seq_ids();
                if let Some(swa) = rt.coordinator.sliding_adapter() {
                    candidates.extend(swa.live_seq_ids());
                }
                candidates.extend(rt.conv_states.keys().copied());
                candidates.extend(self.dspark_turn_contexts.keys().copied());
                candidates.sort_unstable();
                candidates.dedup();
                candidates
                    .into_iter()
                    .filter(|&seq| seq != active_seq && seq != 0)
                    .map(|seq| (full.turn_end_stamp(seq).unwrap_or(0), seq))
                    .min()
            });

            let best_store: Option<(u64, EntryId)> = if scope == ExclusiveReclaimScope::SlidingOnly
            {
                None
            } else {
                self.paged.as_ref().and_then(|rt| {
                    rt.state_store
                        .store
                        .entries()
                        .filter(|entry| {
                            !entry.checkpoint()
                                && store_entry_marks_chain(entry)
                                && !reclaim_state.is_deferred(entry.id())
                                && Some(entry.id()) != protected_store
                                && !rt
                                    .state_store
                                    .is_protected_by_pending_direct_publish(entry.id())
                        })
                        .map(|entry| (entry.last_used(), entry.id()))
                        .min()
                })
            };

            match (best_owner, best_store) {
                (None, None) => {
                    if scope == ExclusiveReclaimScope::Any && !reclaim_state.pending_ssd.is_empty()
                    {
                        return self.wait_for_pending_ssd_reclaim(reclaim_state);
                    }
                    return false;
                }
                (Some((o_stamp, victim)), Some((s_stamp, _))) if o_stamp <= s_stamp => {
                    self.release_idle_owner_for_exclusive(victim, active_seq);
                    return true;
                }
                (Some((_, victim)), None) => {
                    self.release_idle_owner_for_exclusive(victim, active_seq);
                    return true;
                }
                (_, Some((_, id))) => {
                    let Some(rt) = self.paged.as_mut() else {
                        return false;
                    };
                    if reclaim_store_entry_for_exclusive(rt, id, reclaim_state) {
                        return true;
                    }
                }
            }
        }
    }

    /// Current governor clock timestamp (`governor.now()`) for `WriteBehind`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn governor_now(&self) -> f64 {
        self.governor_now_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn governor_now(&self) -> f64 {
        self.governor_now_inner()
    }

    fn governor_now_inner(&self) -> f64 {
        self.memory_registration
            .as_ref()
            .map_or_else(crate::engine::governor::governor, ModelGuard::governor)
            .now()
    }

    /// Whether an active CUDA `Tick::Full { command_pages }` pass currently has actionable
    /// StateDisk work (an owed/in-progress KV chain, a ready pending SSD upgrade/repair/promotion,
    /// a temporary-tier copy-demand wakeup refresh, or a due write-behind anchor).
    fn has_pending_cuda_active_disk_work(
        &self,
        command_pages: u64,
        wall_now: Instant,
        governor_now: f64,
    ) -> bool {
        let Some(rt) = self.paged.as_ref() else {
            return false;
        };
        let Some(disk) = rt.state_store.disk.as_ref() else {
            return false;
        };
        if disk
            .engine
            .has_ready_chain_work(&rt.state_store.store, wall_now)
        {
            return true;
        }
        if rt.state_store.has_ready_pending_disk_upgrade(wall_now) {
            return true;
        }
        let governor = self
            .memory_registration
            .as_ref()
            .map_or_else(crate::engine::governor::governor, ModelGuard::governor);
        let claim_waiting = governor.ledger(|l| l.claim_waiting()) || disk.has_read_waiters();
        if claim_waiting {
            return false;
        }
        let persistent = disk.tier.persistent;
        let page_bytes = rt.coordinator.full_adapter().bytes_per_block().unwrap_or(0);
        let demand = copy_demand_bytes(governor, governor_now, command_pages, page_bytes);
        if disk
            .write_behind
            .needs_step_to_arm_wakeup(&rt.state_store.store, persistent, demand)
        {
            return true;
        }
        let Some((id, due)) = disk
            .write_behind
            .next_due_entry(&rt.state_store.store, persistent)
        else {
            return false;
        };
        if due > governor_now || rt.state_store.is_spill_backed_off(id, wall_now) {
            return false;
        }
        persistent || (demand > 0 && self.inkling2_write_behind_demanded(demand))
    }

    fn tick_state_disk_inner(&mut self, tick: Tick, allow_cuda_active_full: bool) -> bool {
        self.tick_state_disk_with_host_metal(
            tick,
            allow_cuda_active_full,
            crate::accelerator::host_has_metal(),
        )
    }

    #[cfg(not(feature = "test-hooks"))]
    fn tick_state_disk_with_host_metal(
        &mut self,
        tick: Tick,
        allow_cuda_active_full: bool,
        host_has_metal: bool,
    ) -> bool {
        self.tick_state_disk_with_host_metal_inner(tick, allow_cuda_active_full, host_has_metal)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn tick_state_disk_with_host_metal(
        &mut self,
        tick: Tick,
        allow_cuda_active_full: bool,
        host_has_metal: bool,
    ) -> bool {
        self.tick_state_disk_with_host_metal_inner(tick, allow_cuda_active_full, host_has_metal)
    }

    fn tick_state_disk_with_host_metal_inner(
        &mut self,
        tick: Tick,
        allow_cuda_active_full: bool,
        host_has_metal: bool,
    ) -> bool {
        if self
            .paged
            .as_ref()
            .is_none_or(|rt| rt.state_store.disk.is_none())
        {
            self.flush_state_disk_direct_failures();
            return false;
        }
        let active_turns = self
            .paged
            .as_ref()
            .is_some_and(|rt| !rt.active_scheduled_seqs.is_empty() || rt.exclusive_turn_active);
        let bounded_cuda_full_due = if !host_has_metal
            && !allow_cuda_active_full
            && active_turns
            && let Tick::Full { command_pages } = tick
        {
            let wall_now = Instant::now();
            let gov_now = self.governor_now();
            let interval_elapsed = self.paged.as_ref().is_some_and(|rt| {
                rt.last_cuda_active_disk_tick.is_none_or(|last| {
                    wall_now.saturating_duration_since(last) >= CUDA_ACTIVE_FULL_TICK_INTERVAL
                })
            });
            interval_elapsed
                && self.has_pending_cuda_active_disk_work(command_pages, wall_now, gov_now)
        } else {
            false
        };
        let effective_tick = effective_state_disk_tick(
            tick,
            host_has_metal,
            active_turns,
            allow_cuda_active_full || bounded_cuda_full_due,
        );
        let mut active_capture_budget =
            (!host_has_metal && active_turns && matches!(effective_tick, Tick::Full { .. }))
                .then_some(CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK);
        let mut progressed = {
            let Some(rt) = self.paged.as_mut() else {
                return false;
            };
            rt.state_store.tick_with_chain_cap(
                &rt.coordinator,
                effective_tick,
                &mut active_capture_budget,
            )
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
                    |inner, bytes| inner.inkling2_write_behind_demanded(bytes),
                    |inner, id, head| {
                        let Some(rt) = inner.paged.as_mut() else {
                            return crate::disk_tier::state_disk::PersistStatus::Refused;
                        };
                        rt.state_store.persist_entry_with_chain_cap(
                            &rt.coordinator,
                            id,
                            head,
                            &mut active_capture_budget,
                        )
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
        // Always refresh the pure-CPU monitor wakeup schedule on `Tick::Full`, even when CUDA
        // downgraded the GPU/SSD work of this pass to `Tick::Poll`, so due write-behind / retry
        // wakeups and throttled active-CUDA progress wakeups are never lost.
        if let Tick::Full { command_pages } = tick
            && let Some(guard) = self.memory_registration.as_ref()
        {
            let governor = guard.governor();
            // Sample `wall_now` immediately before `governor.now()` so
            // `wakeup_now + (deadline - wall_now)` never rounds earlier
            // than `deadline` on the wall clock.
            let wall_now = Instant::now();
            let wakeup_now = governor.now();
            let cuda_throttle_at = if !host_has_metal
                && active_turns
                && self.has_pending_cuda_active_disk_work(command_pages, wall_now, wakeup_now)
            {
                self.paged
                    .as_ref()
                    .and_then(|rt| rt.last_cuda_active_disk_tick)
                    .map(|last| {
                        let next_allowed = last + CUDA_ACTIVE_FULL_TICK_INTERVAL;
                        let remaining = next_allowed.saturating_duration_since(wall_now);
                        wakeup_now + remaining.as_secs_f64()
                    })
            } else {
                None
            };
            let wakeup = self.paged.as_ref().and_then(|rt| {
                let disk = rt.state_store.disk.as_ref()?;
                let wb = disk
                    .write_behind
                    .next_wakeup(&rt.state_store.store, disk.tier.persistent)
                    .map(|due| match cuda_throttle_at {
                        Some(at) => due.max(at),
                        None => due,
                    });
                let retry = disk
                    .engine
                    .next_retry_at(&rt.state_store.store)
                    .map(|retry_after| {
                        let remaining = retry_after.saturating_duration_since(wall_now);
                        wakeup_now + remaining.as_secs_f64()
                    });
                [wb, retry, cuda_throttle_at]
                    .into_iter()
                    .flatten()
                    .reduce(f64::min)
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
        self.flush_state_disk_direct_failures();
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

    /// Reclaim the oldest **idle** Group 1 (SWA) owner for `active_seq` without touching
    /// `StateStore` marks, ownerless `seq_id = 0`, or any actively running / `WaitingForSsd`
    /// scheduled lane (`active_scheduled_seqs`). Works in both exclusive and scheduled modes.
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
        self.release_idle_owner_for_exclusive(victim, active_seq);
        true
    }

    /// Proactively reclaim idle Group 1 (SWA) owners until `seq_id` has enough Group 1
    /// free/evictable (or growable) blocks to advance to `target_total_tokens`, or no idle SWA
    /// owners remain. Never touches active scheduled lanes (`active_scheduled_seqs`), `seq_id`
    /// itself, ownerless `seq_id = 0`, or Global `StateStore` marks.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn ensure_swa_headroom_for_total(
        &mut self,
        seq_id: SeqId,
        target_total_tokens: u32,
    ) {
        self.ensure_swa_headroom_for_total_inner(seq_id, target_total_tokens);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn ensure_swa_headroom_for_total(&mut self, seq_id: SeqId, target_total_tokens: u32) {
        self.ensure_swa_headroom_for_total_inner(seq_id, target_total_tokens);
    }

    fn ensure_swa_headroom_for_total_inner(&mut self, seq_id: SeqId, target_total_tokens: u32) {
        loop {
            let needs_reclaim = self.paged.as_mut().is_some_and(|rt| {
                let Some(swa) = rt.coordinator.sliding_adapter_mut() else {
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
                // Preserve grow-before-reclaim when Group 1 is extent-backed.
                if tel.total_blocks < tel.max_total_blocks {
                    let shortfall = needed_blocks - avail;
                    let _ = swa.try_grow_pool(shortfall);
                    if let Ok(tel_after) = swa.block_telemetry()
                        && needed_blocks
                            <= tel_after
                                .free_blocks
                                .saturating_add(tel_after.evictable_blocks)
                    {
                        return false;
                    }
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

    /// Release idle owner `victim` across all KV groups + ShortConv + draft contexts, sync
    /// state marks, and re-activate `active_seq` on every KV group where `active_seq` is live
    /// (`release_request_for` clears the adapter's `active_seq` slot).
    fn release_idle_owner_for_exclusive(&mut self, victim: SeqId, active_seq: SeqId) {
        let _ = self.release_scheduled_cache(victim);
        if let Some(rt) = self.paged.as_mut() {
            rt.state_store.sync_marks(&rt.coordinator);
            rt.active_seq = active_seq;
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
}

/// Governor `UnitSources` / `VictimSource` adapter over `Inkling2Inner` for direct `allocate()`
/// wrappers (`install_state_hit_sync`, `record_tokens_all_exclusive`, `record_verify_exclusive`).
///
/// Merges idle named owners (excluding `claimant`, reserved `seq_id = 0`, and any active scheduled
/// lanes when `!exclusive_turn_active`) with `inkling2_victim_units(query, kept)` while explicitly
/// protecting `protected_store` (e.g. `hit.id` during SSD prefix restore).
struct Inkling2AllocateUnits<'a> {
    inner: &'a mut Inkling2Inner,
    claimant: SeqId,
    kept: &'a [u32],
    protected_store: Option<EntryId>,
}

impl Inkling2AllocateUnits<'_> {
    fn idle_owner_units(&self, query: &VictimQuery) -> Vec<Victim> {
        let Some(rt) = self.inner.paged.as_ref() else {
            return Vec::new();
        };
        let full = rt.coordinator.full_adapter();
        let host_refused = query.need.host_refused;
        let pages_only = host_refused && query.need.pages > 0;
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
                let bytes = if pages_only || !rt.conv_states.contains_key(&seq_id) {
                    0
                } else {
                    self.inner.recurrent_state_bytes()
                };
                let stamp = full.turn_end_stamp(seq_id).unwrap_or(0);
                Victim {
                    key: UnitKey::Owner(seq_id),
                    stamp,
                    bytes,
                    pages,
                    stage: Stage::FreeNow,
                    later: false,
                }
            })
            .filter(|unit| unit.bytes > 0 || unit.pages > 0)
            .collect();
        units.sort_by_key(|unit| unit.stamp);
        units
    }
}

impl VictimSource for Inkling2AllocateUnits<'_> {
    fn units(&self, query: &VictimQuery) -> Vec<Victim> {
        let owners = self.idle_owner_units(query);
        let mut units = self
            .inner
            .inkling2_victim_units(query, self.kept)
            .merge_into_units(owners);
        if let Some(protected) = self.protected_store {
            units.retain(|u| !matches!(u.key, UnitKey::Store(id) | UnitKey::StoreChain(id) if id == protected));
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
            let active_before = crate::array::memory::active_memory_bytes();
            let takeable_before = self
                .inner
                .paged
                .as_ref()
                .map_or(0, |rt| rt.coordinator.full_adapter().takeable_blocks());
            self.inner
                .release_idle_owner_for_exclusive(owner_seq, self.claimant);
            let now_bytes =
                active_before.saturating_sub(crate::array::memory::active_memory_bytes());
            let pages = self
                .inner
                .paged
                .as_ref()
                .map_or(0, |rt| rt.coordinator.full_adapter().takeable_blocks())
                .saturating_sub(takeable_before);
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
        self.inner.inkling2_take_victim(query, victim, self.kept)
    }
}

impl UnitSources for Inkling2AllocateUnits<'_> {
    fn sources(&mut self) -> Vec<&mut dyn VictimSource> {
        vec![self]
    }

    fn poll_landings(&mut self) {
        self.inner.tick_state_disk(Tick::Poll);
    }
}

impl Inkling2Inner {
    /// Active thread-scoped Governor claim when this model is registered with the Governor.
    fn active_governor_claim(&self) -> Option<(&'static Governor, ClaimRef<'static>, ClaimSpec)> {
        let guard = self.memory_registration.as_ref()?;
        let gov = guard.governor();
        let id = gov.scope_claim()?;
        let spec = gov.spec(id)?;
        Some((gov, ClaimRef { governor: gov, id }, spec))
    }

    /// Shared exclusive-turn Governor + local-reclaim retry wrapper around `record_tokens_all`
    /// and `record_verify`.
    ///
    /// Fast path runs `op` once with zero Governor overhead. On `is_paged_allocation_blocked`:
    /// 1. When Group 0 (`full_adapter`) recorded a `BlockRefusal` and this model is registered
    ///    with Governor under an active scope claim (e.g. `InService` on the exclusive barrier
    ///    path), runs `governor::allocate()` so `governor.free()` can reclaim idle
    ///    units/extents/free_pool AND grant `host_exempt = true` under `Pressure::Warning`
    ///    (while still rejecting under `Pressure::Critical`). Never routes a Group 1 (SWA-only)
    ///    refusal through `Inkling2AllocateUnits`, which only counts/evicts Group 0 `StateStore`
    ///    prefix states and frees zero SWA blocks.
    /// 2. Falls back to `try_reclaim_one_for_exclusive` (scoped to `SlidingOnly` whenever the
    ///    shortage is Group 1 SWA-only, so unrelated Global prefix states are never evicted).
    fn record_exclusive_with_governor<R>(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        mut op: impl FnMut(
            &mut super::kv_cache::Inkling2KVCacheCoordinator,
        ) -> std::result::Result<R, String>,
    ) -> std::result::Result<R, String> {
        let mut reclaim_state = ExclusiveReclaimState::default();
        let mut tried_governor = false;
        loop {
            let (res, full_refusal, swa_refusal) = {
                let rt = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| "Inkling2 paged runtime missing".to_string())?;
                rt.coordinator.full_adapter().clear_refusals();
                if let Some(swa) = rt.coordinator.sliding_adapter() {
                    swa.clear_refusals();
                }
                let res = op(&mut rt.coordinator);
                let full_refusal = rt.coordinator.full_adapter().take_block_refusal();
                let swa_refusal = rt
                    .coordinator
                    .sliding_adapter()
                    .and_then(PagedKVCacheAdapter::take_block_refusal);
                (res, full_refusal, swa_refusal)
            };
            match res {
                Ok(val) => return Ok(val),
                Err(err) => {
                    if !is_paged_allocation_blocked(&err) {
                        return Err(err);
                    }
                    let mut swa_only = full_refusal.is_none() && swa_refusal.is_some();
                    if full_refusal.is_some()
                        && !tried_governor
                        && let Some((gov, claim, spec)) = self.active_governor_claim()
                    {
                        tried_governor = true;
                        let refusal_policy = if spec.cls == ClaimClass::InService {
                            Refusal::Waits
                        } else {
                            Refusal::Settled
                        };
                        let mut units = Inkling2AllocateUnits {
                            inner: self,
                            claimant: seq_id,
                            kept: &[],
                            protected_store: None,
                        };
                        let mut last_swa_only = false;
                        let allocation = governor_allocate(
                            claim,
                            spec,
                            refusal_policy,
                            false,
                            &mut units,
                            |units| {
                                let Some(rt) = units.inner.paged.as_mut() else {
                                    return KvAdmission {
                                        result: Err(Error::from_reason(
                                            "Inkling2 paged runtime missing",
                                        )),
                                        refusal: None,
                                        failure: None,
                                    };
                                };
                                rt.coordinator.full_adapter().clear_refusals();
                                if let Some(swa) = rt.coordinator.sliding_adapter() {
                                    swa.clear_refusals();
                                }
                                match op(&mut rt.coordinator) {
                                    Ok(val) => {
                                        last_swa_only = false;
                                        KvAdmission {
                                            result: Ok(val),
                                            refusal: None,
                                            failure: None,
                                        }
                                    }
                                    Err(e) => {
                                        let blocked = is_paged_allocation_blocked(&e);
                                        let full_r = if blocked {
                                            rt.coordinator.full_adapter().take_block_refusal()
                                        } else {
                                            None
                                        };
                                        let swa_r = if blocked {
                                            rt.coordinator
                                                .sliding_adapter()
                                                .and_then(PagedKVCacheAdapter::take_block_refusal)
                                        } else {
                                            None
                                        };
                                        last_swa_only = full_r.is_none() && swa_r.is_some();
                                        // Report ONLY Group 0 (`full_adapter`) refusals so Group 1
                                        // SWA shortages never evict unrelated Group 0 prefix states.
                                        KvAdmission {
                                            result: Err(Error::from_reason(e)),
                                            refusal: full_r,
                                            failure: full_r
                                                .is_some()
                                                .then(|| gov.failure(claim.id))
                                                .flatten(),
                                        }
                                    }
                                }
                            },
                        );
                        match allocation.admission.result {
                            Ok(val) => return Ok(val),
                            Err(alloc_err) => {
                                if !is_paged_allocation_blocked(&alloc_err.reason) {
                                    return Err(alloc_err.reason);
                                }
                                swa_only = last_swa_only;
                            }
                        }
                    }
                    let retry_scope = self.paged.as_ref().and_then(|rt| {
                        if !rt.exclusive_turn_active {
                            return None;
                        }
                        let cur = rt.coordinator.request_token_count_all(seq_id).ok()?;
                        let added = u32::try_from(tokens.len()).ok()?;
                        let new_total = cur.checked_add(added)?;
                        rt.coordinator
                            .can_fit_single_allocation(seq_id, new_total)
                            .then(|| {
                                if swa_only {
                                    ExclusiveReclaimScope::SlidingOnly
                                } else {
                                    exclusive_reclaim_scope_for_total(rt, seq_id, new_total)
                                }
                            })
                    });
                    if let Some(scope) = retry_scope
                        && self.try_reclaim_one_for_exclusive(
                            seq_id,
                            scope,
                            &mut reclaim_state,
                            None,
                        )
                    {
                        continue;
                    }
                    return Err(err);
                }
            }
        }
    }
}

impl Inkling2Inner {
    /// Exclusive-turn retry wrapper around `coordinator.record_tokens_all`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn record_tokens_all_exclusive(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> std::result::Result<(), String> {
        self.record_exclusive_with_governor(seq_id, tokens, |coord| {
            coord.record_tokens_all(seq_id, tokens)
        })
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn record_tokens_all_exclusive(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> std::result::Result<(), String> {
        self.record_exclusive_with_governor(seq_id, tokens, |coord| {
            coord.record_tokens_all(seq_id, tokens)
        })
    }

    /// Exclusive-turn retry wrapper around `SpecPagedCache::record_verify`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn record_verify_exclusive(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> std::result::Result<VerifyTicket, String> {
        self.record_exclusive_with_governor(seq_id, tokens, |coord| {
            coord.record_verify(seq_id, tokens)
        })
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn record_verify_exclusive(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> std::result::Result<VerifyTicket, String> {
        self.record_exclusive_with_governor(seq_id, tokens, |coord| {
            coord.record_verify(seq_id, tokens)
        })
    }

    /// Exclusive-turn retry wrapper around `SpecPagedCache::reserve_lookahead`.
    ///
    /// Preserves grow-before-reclaim (`try_grow_all_for_rows` before `try_reclaim_one_for_exclusive`)
    /// because `reserve_rows_all` pre-flights against current `free + evictable` without growing.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reserve_lookahead_exclusive(
        &mut self,
        seq_id: SeqId,
        rows: usize,
    ) -> std::result::Result<bool, String> {
        self.reserve_lookahead_exclusive_inner(seq_id, rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reserve_lookahead_exclusive(
        &mut self,
        seq_id: SeqId,
        rows: usize,
    ) -> std::result::Result<bool, String> {
        self.reserve_lookahead_exclusive_inner(seq_id, rows)
    }

    fn reserve_lookahead_exclusive_inner(
        &mut self,
        seq_id: SeqId,
        rows: usize,
    ) -> std::result::Result<bool, String> {
        let rows_u32 = u32::try_from(rows).unwrap_or(u32::MAX);
        let mut reclaim_state = ExclusiveReclaimState::default();
        let mut tried_grow = false;
        loop {
            let reserved = {
                let rt = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| "Inkling2 paged runtime missing".to_string())?;
                rt.coordinator.reserve_lookahead(seq_id, rows)?
            };
            if reserved {
                return Ok(true);
            }
            let retry_scope = self.paged.as_ref().and_then(|rt| {
                if !rt.exclusive_turn_active {
                    return None;
                }
                let cur = rt.coordinator.request_token_count_all(seq_id).ok()?;
                let new_total = cur.checked_add(rows_u32)?;
                rt.coordinator
                    .can_fit_single_allocation(seq_id, new_total)
                    .then(|| exclusive_reclaim_scope_for_total(rt, seq_id, new_total))
            });
            let Some(scope) = retry_scope else {
                return Ok(false);
            };
            if !tried_grow {
                tried_grow = true;
                let grew = self
                    .paged
                    .as_mut()
                    .is_some_and(|rt| rt.coordinator.try_grow_all_for_rows(seq_id, rows_u32));
                if grew {
                    continue;
                }
            }
            if self.try_reclaim_one_for_exclusive(seq_id, scope, &mut reclaim_state, None) {
                continue;
            }
            return Ok(false);
        }
    }

    /// Exclusive-turn retry wrapper around `coordinator.continue_turn_all`.
    pub(crate) fn continue_turn_all_exclusive(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        total_budget: u32,
    ) -> std::result::Result<u32, String> {
        let mut reclaim_state = ExclusiveReclaimState::default();
        loop {
            let res = {
                let rt = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| "Inkling2 paged runtime missing".to_string())?;
                rt.coordinator
                    .continue_turn_all(seq_id, tokens, total_budget)
            };
            match res {
                Ok(boundary) => return Ok(boundary),
                Err(err) => {
                    let can_retry = self.paged.as_ref().is_some_and(|rt| {
                        rt.exclusive_turn_active
                            && is_paged_allocation_blocked(&err)
                            && rt.coordinator.can_fit_logical_tokens(total_budget)
                    });
                    if can_retry
                        && self.try_reclaim_one_for_exclusive(
                            seq_id,
                            ExclusiveReclaimScope::Any,
                            &mut reclaim_state,
                            None,
                        )
                    {
                        continue;
                    }
                    return Err(err);
                }
            }
        }
    }

    /// Restore a prefix from live continuation, RAM state hit, or synchronous SSD state hit.
    ///
    /// Returns the resolved [`Inkling2PrefixState`] with Group 0 (8 Global visits), Group 1
    /// (40 SWA visits), and `conv_states` (48 ShortConv visits) all installed at
    /// `effective_cached_prefix_len`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn prepare_prefix_sync(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> Result<Inkling2PrefixState> {
        self.prepare_prefix_sync_with_mode_and_extra_keys(
            seq_id,
            tokens,
            reuse_cache,
            cache_salt,
            false,
            None,
            &[],
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prepare_prefix_sync(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> Result<Inkling2PrefixState> {
        self.prepare_prefix_sync_with_mode_and_extra_keys(
            seq_id,
            tokens,
            reuse_cache,
            cache_salt,
            false,
            None,
            &[],
        )
    }

    /// Multimodal/per-block `extra_keys`-aware variant of [`Self::prepare_prefix_sync`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn prepare_prefix_sync_with_extra_keys(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        image_lineage: Option<(u64, &[(u32, u64)])>,
        extra_keys: &[Vec<u64>],
    ) -> Result<Inkling2PrefixState> {
        self.prepare_prefix_sync_with_mode_and_extra_keys(
            seq_id,
            tokens,
            reuse_cache,
            cache_salt,
            false,
            image_lineage,
            extra_keys,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prepare_prefix_sync_with_extra_keys(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        image_lineage: Option<(u64, &[(u32, u64)])>,
        extra_keys: &[Vec<u64>],
    ) -> Result<Inkling2PrefixState> {
        self.prepare_prefix_sync_with_mode_and_extra_keys(
            seq_id,
            tokens,
            reuse_cache,
            cache_salt,
            false,
            image_lineage,
            extra_keys,
        )
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn prepare_prefix_sync_with_mode(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        is_preemption_replay: bool,
    ) -> Result<Inkling2PrefixState> {
        self.prepare_prefix_sync_with_mode_and_extra_keys(
            seq_id,
            tokens,
            reuse_cache,
            cache_salt,
            is_preemption_replay,
            None,
            &[],
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prepare_prefix_sync_with_mode(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        is_preemption_replay: bool,
    ) -> Result<Inkling2PrefixState> {
        self.prepare_prefix_sync_with_mode_and_extra_keys(
            seq_id,
            tokens,
            reuse_cache,
            cache_salt,
            is_preemption_replay,
            None,
            &[],
        )
    }

    /// Read-only check for whether `seq_id` can live-continue on `tokens` under `cache_salt`
    /// and `image_lineage` without mutating any runtime or coordinator state.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn can_live_continue_seq(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
        image_lineage: Option<(u64, &[(u32, u64)])>,
    ) -> bool {
        self.can_live_continue_seq_inner(seq_id, tokens, cache_salt, image_lineage)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn can_live_continue_seq(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
        image_lineage: Option<(u64, &[(u32, u64)])>,
    ) -> bool {
        self.can_live_continue_seq_inner(seq_id, tokens, cache_salt, image_lineage)
    }

    fn can_live_continue_seq_inner(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
        image_lineage: Option<(u64, &[(u32, u64)])>,
    ) -> bool {
        let Some(rt) = self.paged.as_ref() else {
            return false;
        };
        let existing = if let Some((key, pos)) = rt.seq_image_lineage.get(&seq_id) {
            Some((*key, pos.as_slice()))
        } else if rt.active_seq == seq_id {
            self.cached_image_key
                .map(|key| (key, rt.cached_paged_image_token_positions.as_slice()))
                .or_else(|| {
                    (!rt.cached_paged_image_token_positions.is_empty())
                        .then_some((0, rt.cached_paged_image_token_positions.as_slice()))
                })
        } else {
            None
        };
        let same_image_lineage = match (existing, image_lineage) {
            (None, None) => true,
            (Some((old_key, old_pos)), Some((new_key, new_pos))) => {
                old_key == new_key && old_pos == new_pos
            }
            _ => false,
        };
        same_image_lineage
            && rt.live_seq_matches_cache_salt(seq_id, cache_salt)
            && rt.conv_states.contains_key(&seq_id)
            && rt.coordinator.can_continue_all(seq_id, tokens)
    }

    /// Read-only prefix probe matching `prepare_prefix_sync_with_mode_and_extra_keys` (step 1
    /// live continuation + step 2 salted `StateStore` lookup) without mutating `seq_id`.
    pub(crate) fn probe_prefix_cached_len_readonly(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        image_lineage: Option<(u64, &[(u32, u64)])>,
        extra_keys: &[Vec<u64>],
    ) -> usize {
        if !reuse_cache {
            return 0;
        }
        let Some(rt) = self.paged.as_ref() else {
            return 0;
        };
        if self.can_live_continue_seq(seq_id, tokens, cache_salt, image_lineage) {
            return rt
                .coordinator
                .request_token_count_all(seq_id)
                .map_or(0, |n| n as usize);
        }
        rt.state_store
            .lookup_deepest_restorable_with_extra_keys(
                &rt.coordinator,
                tokens,
                extra_keys,
                cache_salt,
            )
            .map_or(0, |hit| hit.depth)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_prefix_sync_with_mode_and_extra_keys(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        is_preemption_replay: bool,
        image_lineage: Option<(u64, &[(u32, u64)])>,
        extra_keys: &[Vec<u64>],
    ) -> Result<Inkling2PrefixState> {
        let total_budget = u32::try_from(tokens.len())
            .map_err(|_| Error::from_reason("Inkling2 prompt length overflows u32"))?;
        let config = self.config.clone();
        {
            let rt = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Inkling2 paged runtime missing"))?;
            if !rt.coordinator.can_fit_logical_tokens(total_budget) {
                let capacity = rt.coordinator.max_capacity_tokens();
                return Err(Error::from_reason(format!(
                    "context_length_exceeded: requested {total_budget} tokens, \
                     paged cache capacity is {capacity} tokens"
                )));
            }
        }

        if reuse_cache {
            // 1. Live continuation on the exact same sequence (zero copy!), allowed iff
            //    image lineage, bound `cache_salt`, ShortConv state, and token prefix all match.
            let can_continue =
                self.can_live_continue_seq(seq_id, tokens, cache_salt, image_lineage);
            if can_continue {
                let boundary = self
                    .continue_turn_all_exclusive(seq_id, tokens, total_budget)
                    .map_err(Error::from_reason)? as usize;
                if let Some(rt) = self.paged.as_mut() {
                    rt.active_seq = seq_id;
                    rt.seq_reuse_cache.insert(seq_id, reuse_cache);
                    rt.seq_cache_salt.insert(seq_id, cache_salt);
                    rt.state_store.end_seq_use(seq_id);
                }
                self.set_seq_image_lineage(seq_id, image_lineage);
                return Ok(Inkling2PrefixState {
                    effective_cached_prefix_len: boundary,
                    suffix_len: tokens.len().saturating_sub(boundary),
                    full_tokens: tokens.to_vec(),
                    cache_salt,
                    live_continuation: true,
                    reuse_cache,
                    match_source: if boundary > 0 { "warm_live" } else { "none" },
                });
            }

            // 2. Content-addressed hybrid state hit (RAM or SSD StateDisk), isolated by `extra_keys`.
            let hit = self.paged.as_ref().and_then(|rt| {
                rt.state_store.lookup_deepest_restorable_with_extra_keys(
                    &rt.coordinator,
                    tokens,
                    extra_keys,
                    cache_salt,
                )
            });
            if let Some(hit) = hit
                && let Some((boundary, from_ssd)) = self.install_state_hit_sync_with_source(
                    seq_id,
                    tokens,
                    extra_keys,
                    cache_salt,
                    hit,
                    is_preemption_replay,
                )?
            {
                // StateStore restores target KV/ShortConv + staged `restored_draft_windows`
                // (no live DSpark draft KV), so drop any stale draft context previously owned
                // by `seq_id` and install/clear the resolved image lineage.
                if let Some(rt) = self.paged.as_mut() {
                    rt.active_seq = seq_id;
                    rt.seq_reuse_cache.insert(seq_id, reuse_cache);
                    rt.seq_cache_salt.insert(seq_id, cache_salt);
                }
                self.dspark_turn_contexts.remove(&seq_id);
                self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
                self.scheduled_dspark.seq_lanes.remove(&seq_id);
                self.scheduled_dspark.sync_decode_limit();
                self.set_seq_image_lineage(seq_id, image_lineage);
                return Ok(Inkling2PrefixState {
                    effective_cached_prefix_len: boundary,
                    suffix_len: tokens.len().saturating_sub(boundary),
                    full_tokens: tokens.to_vec(),
                    cache_salt,
                    live_continuation: false,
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

        // 3. Fresh cold sequence.
        self.dspark_turn_contexts.remove(&seq_id);
        self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
        self.scheduled_dspark.seq_lanes.remove(&seq_id);
        self.scheduled_dspark.sync_decode_limit();
        self.clear_seq_image_lineage(seq_id);
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Inkling2 paged runtime missing"))?;
        rt.active_seq = seq_id;
        let saved_extra_boundaries = rt.seq_extra_capture_boundaries.remove(&seq_id);
        rt.reset_sequence(seq_id, &config)?;
        if let Some(boundaries) = saved_extra_boundaries {
            rt.seq_extra_capture_boundaries.insert(seq_id, boundaries);
        }
        rt.seq_reuse_cache.insert(seq_id, reuse_cache);
        rt.seq_cache_salt.insert(seq_id, cache_salt);
        // Install incoming image lineage (if any) BEFORE prefill starts so rolling checkpoints
        // and prompt junctions captured during cold prefill publish under `extra_keys`.
        self.set_seq_image_lineage(seq_id, image_lineage);
        Ok(Inkling2PrefixState {
            effective_cached_prefix_len: 0,
            suffix_len: tokens.len(),
            full_tokens: tokens.to_vec(),
            cache_salt,
            live_continuation: false,
            reuse_cache,
            match_source: "none",
        })
    }

    /// Install a `StoreHit` synchronously (either hot Global KV + RAM anchor, or armed synchronous
    /// Global KV SSD restore + StateDisk blob read). Returns `Ok(Some(depth))` on hit or
    /// `Ok(None)` if the hit fell back cleanly to cold.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code, clippy::too_many_arguments)]
    fn install_state_hit_sync(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        extra_keys: &[Vec<u64>],
        cache_salt: u64,
        hit: StoreHit,
        is_preemption_replay: bool,
    ) -> Result<Option<usize>> {
        Ok(self
            .install_state_hit_sync_with_source(
                seq_id,
                tokens,
                extra_keys,
                cache_salt,
                hit,
                is_preemption_replay,
            )?
            .map(|(depth, _)| depth))
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn install_state_hit_sync(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        extra_keys: &[Vec<u64>],
        cache_salt: u64,
        hit: StoreHit,
        is_preemption_replay: bool,
    ) -> Result<Option<usize>> {
        Ok(self
            .install_state_hit_sync_with_source(
                seq_id,
                tokens,
                extra_keys,
                cache_salt,
                hit,
                is_preemption_replay,
            )?
            .map(|(depth, _)| depth))
    }

    #[allow(clippy::too_many_arguments)]
    fn install_state_hit_sync_with_source(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        extra_keys: &[Vec<u64>],
        cache_salt: u64,
        hit: StoreHit,
        is_preemption_replay: bool,
    ) -> Result<Option<(usize, bool)>> {
        #[cfg(any(test, feature = "test-hooks"))]
        if FAIL_INSTALL_STATE_HIT_SEQ.with(std::cell::Cell::get) == Some(seq_id) {
            return Err(Error::from_reason(format!(
                "injected non-allocation install_state_hit_sync failure for seq {seq_id}"
            )));
        }
        let depth = u32::try_from(hit.depth)
            .map_err(|_| Error::from_reason("Inkling2 prefix depth overflows u32"))?;
        let total_budget = u32::try_from(tokens.len())
            .map_err(|_| Error::from_reason("Inkling2 prompt length overflows u32"))?;
        // A disk-only anchor (`entry.ram().is_none()`) requires `load_anchor_with_guard` ->
        // `decode_from` to transiently allocate host RAM (~85 MiB for SWA + ShortConv +
        // DraftWindow). Under `Pressure::Critical`, skip that transient SSD decode immediately and
        // also re-check fresh Governor pressure inside `load_anchor_with_guard` (after staging wait
        // AND immediately before `decode_from`) so pressure escalation during staging wait or SSD
        // I/O still falls back cleanly to cold with zero decode allocation. Under `Pressure::Normal`
        // or `Pressure::Warning`, proceed as before (the transient anchor drops when this function
        // returns).
        let gov = self.memory_governor();
        let needs_ssd_decode = self
            .paged
            .as_ref()
            .and_then(|rt| rt.state_store.store.get(hit.id))
            .is_some_and(|entry| entry.ram().is_none());
        if needs_ssd_decode
            && gov.is_some_and(|g| {
                g.snapshot().pressure == crate::engine::governor::host::Pressure::Critical
            })
        {
            return Ok(None);
        }
        let anchor = {
            let rt = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Inkling2 paged runtime missing"))?;
            rt.state_store
                .load_anchor_with_guard(&rt.coordinator, hit.id, || {
                    gov.is_some_and(|g| {
                        g.snapshot().pressure == crate::engine::governor::host::Pressure::Critical
                    })
                })
        };
        self.flush_state_disk_direct_failures();
        let Some((anchor, anchor_from_ssd)) = anchor else {
            return Ok(None);
        };

        // `install_state_hit_sync` only runs after step 1 rejected live continuation (or for a
        // parked SSD restore). Release any stale live block table on `seq_id` BEFORE calling
        // `prepare_turn_per_block_booking_hit_only` so Group 0 cannot live-continue an older
        // image's Global KV blocks by token-ID + salt match alone and pair them with `hit`'s
        // SWA/ShortConv state.
        if let Some(rt) = self.paged.as_mut() {
            rt.state_store.end_seq_use(seq_id);
            let _ = rt.coordinator.release_request_all(seq_id);
        }

        // Restore Group 0 (8 Global visits) up to exact `depth` using
        // `prepare_turn_per_block_booking_hit_only`, which installs the matched blocks (hot or
        // restored via `arm_state_restore` / `arm_landed_chain`) directly into `seq_id`'s block
        // table and `request_tokens`.
        //
        // When registered with the Governor under an active scope claim, wrap Group 0 restore in
        // `governor::allocate()` (with `Inkling2AllocateUnits` protecting `hit.id` and `seq_id`)
        // so that under `Pressure::Warning` an `InService` claim frees idle units / receives
        // `host_exempt = true` and retries with `arm_state_restore(depth)` instead of silently
        // declining with `state_chain_incomplete`. Under `Pressure::Critical` or unfulfillable
        // `EngineBudget`, release `seq_id` and fall back cleanly to cold (`Ok(None)`).
        let (restored_global, kv_from_ssd) = if let Some((gov, claim, spec)) =
            self.active_governor_claim()
        {
            let refusal_policy = if spec.cls == ClaimClass::InService {
                Refusal::Waits
            } else {
                Refusal::Settled
            };
            let mut units = Inkling2AllocateUnits {
                inner: self,
                claimant: seq_id,
                kept: tokens,
                protected_store: Some(hit.id),
            };
            let allocation =
                governor_allocate(claim, spec, refusal_policy, false, &mut units, |units| {
                    let Some(rt) = units.inner.paged.as_mut() else {
                        return KvAdmission {
                            result: Err(Error::from_reason("Inkling2 paged runtime missing")),
                            refusal: None,
                            failure: None,
                        };
                    };
                    let chain_hot = rt.state_store.chain_is_hot(&rt.coordinator, hit.id);
                    let full_adapter = rt.coordinator.full_adapter_mut();
                    full_adapter.clear_refusals();
                    if !chain_hot {
                        full_adapter.arm_state_restore(depth);
                    }
                    let bs = full_adapter.block_size().max(1) as usize;
                    let num_blocks = tokens.len().div_ceil(bs);
                    let owned_keys;
                    let keys: &[Vec<u64>] = if extra_keys.len() >= num_blocks {
                        &extra_keys[..num_blocks]
                    } else {
                        owned_keys = (0..num_blocks)
                            .map(|b| extra_keys.get(b).cloned().unwrap_or_default())
                            .collect::<Vec<_>>();
                        &owned_keys
                    };
                    let prepared = full_adapter.prepare_turn_per_block_booking_hit_only(
                        seq_id,
                        tokens,
                        total_budget,
                        keys,
                        cache_salt,
                        false,
                        depth,
                    );
                    let refusal = full_adapter.take_block_refusal();
                    match prepared {
                        Ok(plan)
                            if plan.cached_prefix_len == depth && !plan.continued_live_prefix =>
                        {
                            KvAdmission {
                                result: Ok(Some((plan.cached_prefix_len, !chain_hot))),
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
            let mut global_reclaim_state = ExclusiveReclaimState::default();
            loop {
                let (prepared, chain_hot, refused) = {
                    let rt = self
                        .paged
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Inkling2 paged runtime missing"))?;
                    let chain_hot = rt.state_store.chain_is_hot(&rt.coordinator, hit.id);
                    let full_adapter = rt.coordinator.full_adapter_mut();
                    if !chain_hot {
                        full_adapter.arm_state_restore(depth);
                    }
                    let bs = full_adapter.block_size().max(1) as usize;
                    let num_blocks = tokens.len().div_ceil(bs);
                    let owned_keys;
                    let keys: &[Vec<u64>] = if extra_keys.len() >= num_blocks {
                        &extra_keys[..num_blocks]
                    } else {
                        owned_keys = (0..num_blocks)
                            .map(|b| extra_keys.get(b).cloned().unwrap_or_default())
                            .collect::<Vec<_>>();
                        &owned_keys
                    };
                    let prepared = full_adapter.prepare_turn_per_block_booking_hit_only(
                        seq_id,
                        tokens,
                        total_budget,
                        keys,
                        cache_salt,
                        false,
                        depth,
                    );
                    let refused = full_adapter.take_block_refusal().is_some();
                    (prepared, chain_hot, refused)
                };
                match prepared {
                    Ok(plan) if plan.cached_prefix_len == depth && !plan.continued_live_prefix => {
                        break (plan.cached_prefix_len, !chain_hot);
                    }
                    Ok(_) => {
                        if let Some(rt) = self.paged.as_mut() {
                            let _ = rt.coordinator.release_request_all(seq_id);
                        }
                        let can_retry = !chain_hot
                            && refused
                            && self.paged.as_ref().is_some_and(|rt| {
                                rt.exclusive_turn_active
                                    && rt.coordinator.can_fit_logical_tokens(depth)
                            });
                        if can_retry
                            && self.try_reclaim_one_for_exclusive(
                                seq_id,
                                ExclusiveReclaimScope::Any,
                                &mut global_reclaim_state,
                                Some(hit.id),
                            )
                        {
                            continue;
                        }
                        return Ok(None);
                    }
                    Err(err) => {
                        if let Some(rt) = self.paged.as_mut() {
                            let _ = rt.coordinator.release_request_all(seq_id);
                        }
                        let can_retry = (is_paged_allocation_blocked(&err) || refused)
                            && self.paged.as_ref().is_some_and(|rt| {
                                rt.exclusive_turn_active
                                    && rt.coordinator.can_fit_logical_tokens(depth)
                            });
                        if can_retry
                            && self.try_reclaim_one_for_exclusive(
                                seq_id,
                                ExclusiveReclaimScope::Any,
                                &mut global_reclaim_state,
                                Some(hit.id),
                            )
                        {
                            continue;
                        }
                        return Ok(None);
                    }
                }
            }
        };
        if restored_global != depth {
            if let Some(rt) = self.paged.as_mut() {
                let _ = rt.coordinator.release_request_all(seq_id);
            }
            return Ok(None);
        }

        // Restore Group 1 (40 SWA visits) raw blocks + 48 ShortConv states.
        // Borrow `&anchor` across retries so `swa_data` (~82.5 MiB) is never deep-copied,
        // and reclaim ONLY truly idle Group 1 SWA owners (never active scheduled lanes, never
        // Global `StateStore` checkpoints/marks) in BOTH exclusive and scheduled modes.
        let geometry = {
            let rt = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Inkling2 paged runtime missing"))?;
            match rt.state_store.resolve_geometry() {
                Some(geom) => geom.clone(),
                None => super::state_disk::Inkling2StateGeometry::from_coordinator_with_draft(
                    &self.config,
                    &rt.coordinator,
                    self.dflash2.as_ref().map(|d| &d.config),
                )?,
            }
        };
        let exclusive = self
            .paged
            .as_ref()
            .is_some_and(|rt| rt.exclusive_turn_active);
        let swa_blocks_len = geometry.live_swa_blocks(depth) as usize;
        loop {
            let swa_res = {
                let rt = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Inkling2 paged runtime missing"))?;
                install_anchor_swa_and_conv(
                    &mut rt.coordinator,
                    &mut rt.conv_states,
                    &geometry,
                    seq_id,
                    tokens,
                    depth,
                    &anchor,
                )
            };
            match swa_res {
                Ok(()) => break,
                Err(err) => {
                    let blocked = is_paged_allocation_blocked(&err.reason);
                    // Group 1 (SWA) shortages must NEVER invoke Group 0 Governor reclaim
                    // (`Inkling2AllocateUnits`), which counts/evicts Global `StateStore` prefix
                    // states without freeing any SWA blocks. Reclaim ONLY idle Group 1 SWA owners.
                    let can_retry = blocked
                        && self.paged.as_ref().is_some_and(|rt| {
                            rt.coordinator.can_fit_sliding_raw_blocks(swa_blocks_len)
                        });
                    if can_retry && self.try_reclaim_one_idle_swa_owner(seq_id) {
                        continue;
                    }
                    let other_active_lanes = !exclusive
                        && self.paged.as_ref().is_some_and(|rt| {
                            rt.active_scheduled_seqs.iter().any(|&s| s != seq_id)
                        });
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt.coordinator.release_request_all(seq_id);
                        rt.conv_states.remove(&seq_id);
                    }
                    if blocked && other_active_lanes {
                        return Err(err);
                    }
                    tracing::warn!(
                        "Inkling2 StateDisk SWA/ShortConv restore fell back to cold: {err}"
                    );
                    return Ok(None);
                }
            }
        }

        // Confirm the out-of-pool auxiliary half (40 SWA visits + 48 ShortConv states) is primed
        // at `depth`, clearing the fail-closed `aux_prefix_unbacked` latch set by synchronous SSD restore.
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Inkling2 paged runtime missing"))?;
        rt.coordinator
            .full_adapter_mut()
            .activate_request(seq_id)
            .map_err(Error::from_reason)?;
        rt.coordinator
            .full_adapter_mut()
            .confirm_aux_prefix_primed(depth)
            .map_err(Error::from_reason)?;
        rt.prev_conv_snapshots.remove(&seq_id);
        rt.record_block_boundary_conv(seq_id, depth);

        let suffix_len = tokens.len().saturating_sub(depth as usize);
        rt.draft_windows.remove(&seq_id);
        rt.block_boundary_draft_window.remove(&seq_id);
        let mut complete_win = anchor.draft_window.filter(|w| w.is_complete_for(depth));
        if let Some(ref packed) = complete_win {
            rt.block_boundary_draft_window
                .insert(seq_id, (depth, BoundaryDraftWindow::Packed(packed.clone())));
            let bs = rt.coordinator.block_size().max(1);
            let mut first_boundary = tokens.len();
            if let Ok(prompt_u32) = u32::try_from(tokens.len()) {
                for cp in planned_rolling_checkpoints(prompt_u32, depth, bs) {
                    let cp_us = cp as usize;
                    if cp_us > depth as usize {
                        first_boundary = first_boundary.min(cp_us);
                    }
                }
                let junction = ((prompt_u32.saturating_sub(1) / bs) * bs) as usize;
                if junction > depth as usize {
                    first_boundary = first_boundary.min(junction);
                }
            }
            if let Some(extra) = rt.seq_extra_capture_boundaries.get(&seq_id) {
                for &b in extra {
                    let b_us = b as usize;
                    if b_us > depth as usize && b_us < tokens.len() {
                        first_boundary = first_boundary.min(b_us);
                    }
                }
            }
            if first_boundary.saturating_sub(depth as usize) < packed.slots as usize {
                let restore_res = {
                    #[cfg(any(test, feature = "test-hooks"))]
                    let injected_err = FAIL_DRAFT_WINDOW_RESTORE_SEQ
                        .with(std::cell::Cell::get)
                        .filter(|&target| target == seq_id)
                        .map(|_| {
                            DRAFT_WINDOW_RESTORE_INJECTED_COUNT
                                .with(|c| c.set(c.get().saturating_add(1)));
                            Error::from_reason(format!(
                                "injected draft-window restore failure for seq {seq_id}"
                            ))
                        });
                    #[cfg(not(any(test, feature = "test-hooks")))]
                    let injected_err: Option<Error> = None;
                    match injected_err {
                        Some(err) => Err(err),
                        None => packed.to_window(),
                    }
                };
                match restore_res {
                    Ok(win) => {
                        rt.draft_windows.insert(seq_id, win);
                    }
                    Err(err) => {
                        tracing::warn!(
                            "Inkling2 optional draft-window restore failed for seq {seq_id} at \
                             depth {depth} (continuing with target prefix): {err}"
                        );
                        rt.invalidate_draft_window(seq_id);
                        complete_win = None;
                    }
                }
            }
        }
        rt.restored_draft_windows.insert(
            seq_id,
            super::paged_forward::RestoredDraftContext {
                depth,
                suffix_len,
                window: complete_win,
            },
        );
        let now = self.governor_now();
        if let Some(rt) = self.paged.as_mut() {
            rt.state_store.note_state_hit(
                &rt.coordinator,
                seq_id,
                hit.id,
                is_preemption_replay,
                now,
            );
        }
        Ok(Some((hit.depth, anchor_from_ssd || kv_from_ssd)))
    }

    fn is_critical_pressure(&self) -> bool {
        self.memory_registration.as_ref().is_some_and(|reg| {
            reg.governor().snapshot().pressure == crate::engine::governor::host::Pressure::Critical
        })
    }

    /// Contended admission beside active decode lanes: if the deepest restorable state requires
    /// reading cold 8-layer Global KV blocks from SSD, park the turn in `TurnStatus::WaitingForSsd`
    /// with a background `ChainPrefetch` so active decode lanes are never stalled!
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn prepare_contended_prefix_impl(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> Result<ScheduledPrefixAdmission<Inkling2PrefixState, Inkling2Restore>> {
        self.prepare_contended_prefix_impl_inner(seq_id, tokens, reuse_cache, cache_salt)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prepare_contended_prefix_impl(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> Result<ScheduledPrefixAdmission<Inkling2PrefixState, Inkling2Restore>> {
        self.prepare_contended_prefix_impl_inner(seq_id, tokens, reuse_cache, cache_salt)
    }

    fn prepare_contended_prefix_impl_inner(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> Result<ScheduledPrefixAdmission<Inkling2PrefixState, Inkling2Restore>> {
        let should_park = reuse_cache
            && self.cached_image_key.is_none()
            && self.paged.as_ref().is_some_and(|rt| {
                rt.state_store.disk.is_some()
                    && !(rt.live_seq_matches_cache_salt(seq_id, cache_salt)
                        && rt.conv_states.contains_key(&seq_id)
                        && rt.coordinator.can_continue_all(seq_id, tokens))
            });

        if should_park {
            let hit = self.paged.as_ref().and_then(|rt| {
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, tokens, cache_salt)
            });
            if let Some(hit) = hit {
                let is_disk_only = self.paged.as_ref().is_some_and(|rt| {
                    rt.state_store
                        .store
                        .get(hit.id)
                        .is_some_and(|e| e.ram().is_none())
                });
                if is_disk_only && self.is_critical_pressure() {
                    // Under `Pressure::Critical`, `install_state_hit_sync` skips disk-only SSD
                    // decodes to avoid transient host RAM allocation. Do NOT start a cold Global
                    // KV `ChainPrefetch` or park up to 30s in `WaitingForStaging` waiting on a
                    // decode that will be rejected — fall straight through to cold prefill while
                    // preserving `reuse_cache`.
                    let mut prefix = self.prepare_prefix_sync(seq_id, tokens, false, cache_salt)?;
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
                            rt.coordinator.full_adapter_mut(),
                            tokens,
                            hit.depth,
                            cache_salt,
                            state_key,
                        )
                    });
                    match start {
                        Some(ChainPrefetchStart::Started(prefetch)) => {
                            if let Some(rt) = self.paged.as_mut()
                                && let Some(disk) = rt.state_store.disk.as_mut()
                            {
                                disk.counters.async_ssd_restores += 1;
                            }
                            return Ok(ScheduledPrefixAdmission::Waiting {
                                provisional: Inkling2PrefixState {
                                    effective_cached_prefix_len: 0,
                                    suffix_len: tokens.len(),
                                    full_tokens: tokens.to_vec(),
                                    cache_salt,
                                    live_continuation: false,
                                    reuse_cache,
                                    match_source: "none",
                                },
                                restore: Inkling2Restore::reading(*prefetch, cache_salt),
                            });
                        }
                        Some(ChainPrefetchStart::Unavailable) => {
                            // Cold chain disappeared concurrently: prime cold cleanly while
                            // preserving the caller's `reuse_cache` publication policy.
                            let mut prefix =
                                self.prepare_prefix_sync(seq_id, tokens, false, cache_salt)?;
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

                // If `hit` is disk-only (`ram().is_none()`) while the single reusable StateDisk
                // staging buffer is held by an in-flight SSD write (even when `chain_hot == true`,
                // e.g. immediately after a direct-to-SSD publish under `Pressure::Warning`), do NOT
                // fall through to synchronous `prepare_prefix_sync` -> `load_anchor` (which blocks
                // the model thread up to 30s and stalls unrelated live decoding lanes). Park
                // asynchronously in `WaitingForSsd` with a `ReadWait` guard so background spills
                // yield staging to this restore and active lanes keep decoding.
                let needs_staging_wait = self.paged.as_ref().is_some_and(|rt| {
                    rt.state_store
                        .store
                        .get(hit.id)
                        .is_some_and(|e| e.ram().is_none())
                        && rt
                            .state_store
                            .disk
                            .as_ref()
                            .is_some_and(|d| !d.staging_free())
                });
                if needs_staging_wait {
                    return Ok(self.park_waiting_for_staging(
                        tokens,
                        reuse_cache,
                        cache_salt,
                        false,
                    ));
                }
            }
        }

        self.prepare_prefix_sync(seq_id, tokens, reuse_cache, cache_salt)
            .map(ScheduledPrefixAdmission::Ready)
    }

    /// Whether `seq_id` would synchronously block on a busy `StateDisk` staging buffer during
    /// `prepare_prefix_sync` for a disk-only hit (and is not under `Pressure::Critical`, where
    /// `install_state_hit_sync` skips disk-only decodes immediately).
    fn needs_staging_wait_for_disk_hit(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> bool {
        reuse_cache
            && self.cached_image_key.is_none()
            && !self.is_critical_pressure()
            && self.paged.as_ref().is_some_and(|rt| {
                rt.state_store
                    .disk
                    .as_ref()
                    .is_some_and(|d| !d.staging_free())
                    && !self.can_live_continue_seq(seq_id, tokens, cache_salt, None)
                    && rt
                        .state_store
                        .lookup_deepest_restorable(&rt.coordinator, tokens, cache_salt)
                        .and_then(|hit| rt.state_store.store.get(hit.id))
                        .is_some_and(|e| e.ram().is_none())
            })
    }

    /// Build a non-blocking `WaitingForStaging` admission for a disk-only hit when the reusable
    /// `StateDisk` staging buffer is held by an in-flight SSD write: acquires a `ReadWait` guard
    /// so background spills yield staging to this restore and returns immediately.
    fn park_waiting_for_staging(
        &mut self,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        is_preemption_replay: bool,
    ) -> ScheduledPrefixAdmission<Inkling2PrefixState, Inkling2Restore> {
        let read_wait = self
            .paged
            .as_ref()
            .and_then(|rt| rt.state_store.disk.as_ref())
            .map(|d| d.acquire_read_wait());
        let now = self
            .memory_registration
            .as_ref()
            .map_or(0.0, |guard| guard.governor().now());
        if let Some(rt) = self.paged.as_mut()
            && let Some(disk) = rt.state_store.disk.as_mut()
        {
            disk.counters.async_ssd_restores += 1;
        }
        ScheduledPrefixAdmission::Waiting {
            provisional: Inkling2PrefixState {
                effective_cached_prefix_len: 0,
                suffix_len: tokens.len(),
                full_tokens: tokens.to_vec(),
                cache_salt,
                live_continuation: false,
                reuse_cache,
                match_source: "none",
            },
            restore: Inkling2Restore::waiting_for_staging(
                cache_salt,
                read_wait,
                now,
                is_preemption_replay,
            ),
        }
    }

    /// Shared non-blocking prefix admission for scheduled starts (`is_preemption_replay = false`)
    /// and preemption replays (`is_preemption_replay = true`): parks in `WaitingForStaging` when a
    /// disk-only hit sees a busy StateDisk staging buffer instead of blocking up to 30s inside
    /// `load_anchor_with_guard`.
    fn prepare_scheduled_prefix_with_mode(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        is_preemption_replay: bool,
    ) -> Result<ScheduledPrefixAdmission<Inkling2PrefixState, Inkling2Restore>> {
        let admission =
            if self.needs_staging_wait_for_disk_hit(seq_id, tokens, reuse_cache, cache_salt) {
                let total_budget = u32::try_from(tokens.len())
                    .map_err(|_| Error::from_reason("Inkling2 prompt length overflows u32"))?;
                if let Some(rt) = self.paged.as_ref()
                    && !rt.coordinator.can_fit_logical_tokens(total_budget)
                {
                    let capacity = rt.coordinator.max_capacity_tokens();
                    return Err(Error::from_reason(format!(
                        "context_length_exceeded: requested {total_budget} tokens, \
                     paged cache capacity is {capacity} tokens"
                    )));
                }
                self.park_waiting_for_staging(tokens, reuse_cache, cache_salt, is_preemption_replay)
            } else {
                self.prepare_prefix_sync_with_mode(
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

    /// Clean up any partial `seq_id` allocations, block refusals, and `StateStore` use pins before
    /// falling back to cold prefill on a temporary paged allocation shortage while landing a
    /// parked restore.
    fn cleanup_parked_restore_allocation_fallback(&mut self, seq_id: SeqId) {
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

    /// Non-blocking poll for a parked `WaitingForStaging` restore: drains any completed SSD write
    /// via `poll_offload` and promotes the ticket to `StagingReady` once staging is free (or the
    /// disk read is no longer needed), or falls back to `Cold` once `RESOURCE_WAIT_SECONDS`
    /// elapses. Keeps `restore.read_wait` alive until landing runs so background spills cannot
    /// steal staging in the interim.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn poll_waiting_for_staging(
        &mut self,
        restore: &mut Inkling2Restore,
        tokens: &[u32],
    ) -> Result<()> {
        self.poll_waiting_for_staging_inner(restore, tokens)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn poll_waiting_for_staging(
        &mut self,
        restore: &mut Inkling2Restore,
        tokens: &[u32],
    ) -> Result<()> {
        self.poll_waiting_for_staging_inner(restore, tokens)
    }

    fn poll_waiting_for_staging_inner(
        &mut self,
        restore: &mut Inkling2Restore,
        tokens: &[u32],
    ) -> Result<()> {
        if !matches!(restore.phase, Inkling2RestorePhase::WaitingForStaging) {
            return Ok(());
        }
        if self.is_critical_pressure() {
            // `install_state_hit_sync` skips disk-only SSD decodes under `Pressure::Critical`:
            // wake the parked request immediately into cold prefill instead of stalling 30s.
            restore.read_wait = None;
            restore.phase = Inkling2RestorePhase::Cold;
            return Ok(());
        }
        if let Some(rt) = self.paged.as_mut()
            && rt
                .state_store
                .disk
                .as_ref()
                .is_some_and(|d| !d.staging_free())
        {
            let _ = rt.state_store.poll_offload(&rt.coordinator);
        }
        self.flush_state_disk_direct_failures();
        let salt = restore.cache_salt;
        let needs_disk_read = self.paged.as_ref().is_some_and(|rt| {
            let Some(hit) = rt
                .state_store
                .lookup_deepest_restorable(&rt.coordinator, tokens, salt)
            else {
                return false;
            };
            rt.state_store
                .store
                .get(hit.id)
                .is_some_and(|e| e.ram().is_none())
                && rt
                    .state_store
                    .disk
                    .as_ref()
                    .is_some_and(|d| !d.staging_free())
        });
        if !needs_disk_read {
            restore.phase = Inkling2RestorePhase::StagingReady;
            return Ok(());
        }
        let now = self.memory_registration.as_ref().map_or_else(
            || restore.parked_at.elapsed().as_secs_f64(),
            |guard| guard.governor().now(),
        );
        let since = *restore.read_wait_since.get_or_insert(now);
        if now - since >= crate::engine::governor::wait::RESOURCE_WAIT_SECONDS {
            restore.read_wait = None;
            restore.phase = Inkling2RestorePhase::Cold;
        } else if restore.read_wait.is_none() {
            restore.read_wait = self
                .paged
                .as_ref()
                .and_then(|rt| rt.state_store.disk.as_ref())
                .map(|d| d.acquire_read_wait());
        }
        Ok(())
    }

    /// Land a parked `WaitingForSsd` restore once its 8-layer Global KV `ChainPrefetch` or
    /// StateDisk staging-buffer wait has finished.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn land_parked_restore_impl(
        &mut self,
        seq_id: SeqId,
        restore: &mut Inkling2Restore,
        tokens: &[u32],
        is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<Inkling2PrefixState>>> {
        self.land_parked_restore_impl_inner(seq_id, restore, tokens, is_preemption_replay)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn land_parked_restore_impl(
        &mut self,
        seq_id: SeqId,
        restore: &mut Inkling2Restore,
        tokens: &[u32],
        is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<Inkling2PrefixState>>> {
        self.land_parked_restore_impl_inner(seq_id, restore, tokens, is_preemption_replay)
    }

    fn land_parked_restore_impl_inner(
        &mut self,
        seq_id: SeqId,
        restore: &mut Inkling2Restore,
        tokens: &[u32],
        is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<Inkling2PrefixState>>> {
        let is_preemption_replay = is_preemption_replay || restore.is_preemption_replay;
        let landed_depth = match &restore.phase {
            Inkling2RestorePhase::Reading(_) | Inkling2RestorePhase::WaitingForStaging => {
                return Ok(None);
            }
            Inkling2RestorePhase::Landed(prefetch) => Some(prefetch.depth()),
            Inkling2RestorePhase::StagingReady
            | Inkling2RestorePhase::Lost
            | Inkling2RestorePhase::Cold => None,
        };
        let salt = restore.cache_salt;

        // If the staging buffer is currently held by an in-flight state write, stay parked
        // briefly with `ReadWait` (blocks new state writes so reads take priority).
        if matches!(
            restore.phase,
            Inkling2RestorePhase::Landed(_) | Inkling2RestorePhase::StagingReady
        ) {
            if let Some(rt) = self.paged.as_mut()
                && rt
                    .state_store
                    .disk
                    .as_ref()
                    .is_some_and(|d| !d.staging_free())
            {
                let _ = rt.state_store.poll_offload(&rt.coordinator);
            }
            self.flush_state_disk_direct_failures();
            let needs_disk_read = self.paged.as_ref().is_some_and(|rt| {
                let Some(hit) =
                    rt.state_store
                        .lookup_deepest_restorable(&rt.coordinator, tokens, salt)
                else {
                    return false;
                };
                rt.state_store
                    .store
                    .get(hit.id)
                    .is_some_and(|e| e.ram().is_none())
                    && rt
                        .state_store
                        .disk
                        .as_ref()
                        .is_some_and(|d| !d.staging_free())
            });
            if needs_disk_read {
                if self.is_critical_pressure() {
                    restore.read_wait = None;
                    restore.phase = Inkling2RestorePhase::Cold;
                } else {
                    let now = self.memory_registration.as_ref().map_or_else(
                        || restore.parked_at.elapsed().as_secs_f64(),
                        |guard| guard.governor().now(),
                    );
                    let since = *restore.read_wait_since.get_or_insert(now);
                    if now - since < crate::engine::governor::wait::RESOURCE_WAIT_SECONDS {
                        if restore.read_wait.is_none() {
                            restore.read_wait = self
                                .paged
                                .as_ref()
                                .and_then(|rt| rt.state_store.disk.as_ref())
                                .map(|d| d.acquire_read_wait());
                        }
                        return Ok(None);
                    }
                    restore.phase = Inkling2RestorePhase::Cold;
                }
            }
        }
        restore.read_wait = None;

        let mut bytes_restored = 0u64;
        let prefix = if let (Inkling2RestorePhase::Landed(prefetch), Some(depth)) =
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
                if let Some(rt) = self.paged.as_mut() {
                    rt.coordinator.full_adapter_mut().arm_landed_chain(prefetch);
                }
                let res = self.install_state_hit_sync_with_source(
                    seq_id,
                    tokens,
                    &[],
                    salt,
                    hit,
                    is_preemption_replay,
                );
                if let Some(rt) = self.paged.as_mut() {
                    rt.coordinator.full_adapter_mut().disarm_landed_chain();
                }
                match res {
                    Ok(Some((matched, from_ssd))) => {
                        bytes_restored = landed_bytes;
                        self.dspark_turn_contexts.remove(&seq_id);
                        self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
                        self.scheduled_dspark.seq_lanes.remove(&seq_id);
                        self.scheduled_dspark.sync_decode_limit();
                        self.clear_seq_image_lineage(seq_id);
                        Inkling2PrefixState {
                            effective_cached_prefix_len: matched,
                            suffix_len: tokens.len().saturating_sub(matched),
                            full_tokens: tokens.to_vec(),
                            cache_salt: salt,
                            live_continuation: false,
                            reuse_cache: true,
                            match_source: if matched == 0 {
                                "none"
                            } else if landed_bytes > 0 || from_ssd {
                                "ssd_state"
                            } else {
                                "ram_state"
                            },
                        }
                    }
                    Ok(None) => {
                        restore.phase = Inkling2RestorePhase::Cold;
                        let mut p = self.prepare_prefix_sync_with_mode(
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
                        // A temporary Group 1 (SWA) block shortage while another active lane holds
                        // the SWA pool returns `is_paged_allocation_blocked` without recording a
                        // Governor lane denial; returning `Err` here would make
                        // `HybridScheduler::landing_failed` fail the request instead of falling
                        // back cleanly to cold prefill.
                        tracing::warn!(
                            "Inkling2 Landed restore fell back to cold on temporary \
                             paged allocation shortage for seq {seq_id}: {err}"
                        );
                        self.cleanup_parked_restore_allocation_fallback(seq_id);
                        restore.phase = Inkling2RestorePhase::Cold;
                        let mut p = self.prepare_prefix_sync_with_mode(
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
                // State changed while parked; fall back cleanly to synchronous check/cold.
                match self.prepare_prefix_sync_with_mode(
                    seq_id,
                    tokens,
                    true,
                    salt,
                    is_preemption_replay,
                ) {
                    Ok(p) => p,
                    Err(err) if is_paged_allocation_blocked(&err.reason) => {
                        tracing::warn!(
                            "Inkling2 Landed fallback restore fell back to cold on temporary \
                             paged allocation shortage for seq {seq_id}: {err}"
                        );
                        self.cleanup_parked_restore_allocation_fallback(seq_id);
                        restore.phase = Inkling2RestorePhase::Cold;
                        let mut p = self.prepare_prefix_sync_with_mode(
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
        } else if matches!(restore.phase, Inkling2RestorePhase::StagingReady) {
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
                    restore.phase = Inkling2RestorePhase::Cold;
                } else if !chain_hot && !restore.retried {
                    // Global KV chain cooled while waiting for staging: park one background
                    // `ChainPrefetch` instead of synchronously reading KV blocks on the model thread.
                    let state_key = self.paged.as_ref().and_then(|rt| {
                        let disk = rt.state_store.disk.as_ref()?;
                        let entry = rt.state_store.store.get(hit.id)?;
                        disk.state_key(entry)
                    });
                    let start = self.paged.as_mut().and_then(|rt| {
                        start_global_chain_prefetch(
                            rt.coordinator.full_adapter_mut(),
                            tokens,
                            hit.depth,
                            salt,
                            state_key,
                        )
                    });
                    match start {
                        Some(ChainPrefetchStart::Started(prefetch)) => {
                            restore.retried = true;
                            restore.phase = Inkling2RestorePhase::Reading(*prefetch);
                            return Ok(None);
                        }
                        Some(ChainPrefetchStart::Hot) => {
                            can_install_hot = true;
                        }
                        Some(ChainPrefetchStart::Refused { .. })
                        | Some(ChainPrefetchStart::Unavailable)
                        | None => {
                            // Cold KV chain cannot reserve destination blocks (or disappeared)
                            // while waiting for staging: fall back cleanly to cold prefill
                            // instead of returning `Err` without a governor lane denial (which
                            // would fail the entire request).
                            restore.phase = Inkling2RestorePhase::Cold;
                        }
                    }
                }
                if can_install_hot {
                    match self.install_state_hit_sync_with_source(
                        seq_id,
                        tokens,
                        &[],
                        salt,
                        hit,
                        is_preemption_replay,
                    ) {
                        Ok(Some((matched, from_ssd))) => {
                            self.dspark_turn_contexts.remove(&seq_id);
                            self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
                            self.scheduled_dspark.seq_lanes.remove(&seq_id);
                            self.scheduled_dspark.sync_decode_limit();
                            self.clear_seq_image_lineage(seq_id);
                            Inkling2PrefixState {
                                effective_cached_prefix_len: matched,
                                suffix_len: tokens.len().saturating_sub(matched),
                                full_tokens: tokens.to_vec(),
                                cache_salt: salt,
                                live_continuation: false,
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
                            restore.phase = Inkling2RestorePhase::Cold;
                            let mut p = self.prepare_prefix_sync_with_mode(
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
                            // A temporary Group 1 (SWA) block shortage while another active lane
                            // holds the SWA pool returns `is_paged_allocation_blocked` without
                            // recording a Governor lane denial; returning `Err` here would make
                            // `HybridScheduler::landing_failed` fail the request instead of
                            // falling back cleanly to cold prefill.
                            tracing::warn!(
                                "Inkling2 StagingReady restore fell back to cold on temporary \
                                 paged allocation shortage for seq {seq_id}: {err}"
                            );
                            self.cleanup_parked_restore_allocation_fallback(seq_id);
                            restore.phase = Inkling2RestorePhase::Cold;
                            let mut p = self.prepare_prefix_sync_with_mode(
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
                    let mut p = self.prepare_prefix_sync_with_mode(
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
                // In-flight write failed or entry vanished while parked: fall back cleanly to cold.
                let mut p = self.prepare_prefix_sync_with_mode(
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
            let mut p = self.prepare_prefix_sync_with_mode(
                seq_id,
                tokens,
                false,
                salt,
                is_preemption_replay,
            )?;
            p.reuse_cache = true;
            p
        };
        if let Some(rt) = self.paged.as_mut() {
            rt.active_seq = seq_id;
            rt.seq_reuse_cache.insert(seq_id, prefix.reuse_cache);
            rt.seq_cache_salt.insert(seq_id, prefix.cache_salt);
        }

        let prompt_u32 = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        let cached_u32 = u32::try_from(prefix.effective_cached_prefix_len).unwrap_or(u32::MAX);
        let extra_prefill_breaks =
            self.extra_prefill_breaks_for_seq(seq_id, prompt_u32, cached_u32);

        Ok(Some(ScheduledRestoreResult {
            prefix,
            bytes_restored,
            wait: restore.parked_at.elapsed(),
            materialized_blocks: 0,
            profiler_prefill_tokens: 0,
            extra_prefill_breaks,
        }))
    }

    fn inkling2_kept_lookups<'a>(
        kept: &'a [u32],
        wanted: &'a WantedChains,
        reuse: CertainReuse,
    ) -> Vec<&'a [u32]> {
        let mut lookups = vec![&kept[..kept.len().saturating_sub(1)]];
        if reuse != CertainReuse::All {
            lookups.extend(wanted.lookups());
        }
        lookups.retain(|lookup| !lookup.is_empty());
        lookups
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn inkling2_victim_units(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
        self.inkling2_victim_units_inner(query, kept)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn inkling2_victim_units(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
        self.inkling2_victim_units_inner(query, kept)
    }

    fn inkling2_victim_units_inner(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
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
        let host_refused = query.need.host_refused;
        let pages_only = host_refused && query.need.pages > 0;
        let states_only = host_refused && query.need.pages == 0;
        let keep_one = query.rights.reserves == Reserves::None;
        let wanted = self
            .memory_governor()
            .map(|g| g.wanted_chains(self.memory_model()))
            .unwrap_or_default();

        // 1. Freeable pool extents & dead KV leaves: byte-only claims only (`need.bytes > 0 &&
        //    need.pages == 0 && !host_refused`), always with `pages: 0` because releasing extents
        //    shrinks the pool rather than freeing allocatable pages inside it.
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
            let lookups = Self::inkling2_kept_lookups(kept, &wanted, query.rights.certain_reuse);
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

        // 1b. Parked idle speculative draft KV rings (MLX GPU active bytes, 0 KV pages):
        //     owners whose `DraftContextWindow` covers the kept target frontier rebuild in 0
        //     target forwards, so emit them in `runs.ahead` (`Stage::FreeNow`). Owners without a
        //     covering window go in `runs.merged` (`Stage::NeedsWrite`, `later: false`) so byte
        //     claims prefer reclaiming backed rings and `FreeNow` states before dropping an
        //     unbacked draft ring.
        let mut parked_free: Vec<(u64, SeqId, u64)> = Vec::new();
        let mut parked_unbacked: Vec<(u64, SeqId, u64)> = Vec::new();
        if query.need.bytes > 0 && !pages_only && !self.dspark_turn_contexts.is_empty() {
            for (&seq_id, ctx) in &self.dspark_turn_contexts {
                if self.scheduled_dspark.seq_lanes.contains_key(&seq_id) {
                    continue;
                }
                let bytes = ctx.mlx_buffer_bytes();
                if bytes == 0 {
                    continue;
                }
                let stamp = full.turn_end_stamp(seq_id).unwrap_or(0);
                let has_covering_window = match ctx {
                    super::dflash2::Inkling2DraftContext::Dflash2(dctx) => {
                        let frontier = full
                            .current_token_count_for(seq_id)
                            .unwrap_or_else(|| u32::try_from(dctx.committed_len()).unwrap_or(0));
                        frontier > 0
                            && rt.draft_windows.get(&seq_id).is_some_and(|w| {
                                w.end() == frontier
                                    && w.begin() == frontier.saturating_sub(w.slots())
                            })
                    }
                    super::dflash2::Inkling2DraftContext::Dspark(_) => false,
                };
                if has_covering_window {
                    parked_free.push((stamp, seq_id, bytes));
                } else {
                    parked_unbacked.push((stamp, seq_id, bytes));
                }
            }
            parked_free.sort_by_key(|&(stamp, seq_id, _)| (stamp, seq_id));
            parked_unbacked.sort_by_key(|&(stamp, seq_id, _)| (stamp, seq_id));
        }

        // 2. Stored hybrid states, mirroring Qwen3.5 `dflash2_turn::model_units`.
        let store = &rt.state_store.store;
        let disk_opt = rt.state_store.disk.as_ref();
        let disk_writable = disk_opt.is_some_and(|d| d.writable());
        let kept_prefix = &kept[..kept.len().saturating_sub(1)];
        let state_bytes = |bytes: u64| if pages_only { 0 } else { bytes };

        let mut all: Vec<StateUnit> = Vec::new();
        for entry in store.entries() {
            if rt
                .state_store
                .is_protected_by_pending_direct_publish(entry.id())
            {
                continue;
            }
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
                        // State blob already landed on SSD (`chain_owed` or not yet restorable):
                        // does not consume the single state staging buffer, and an urgent claim
                        // (`allow_wait == false`) discards & erases it immediately even while
                        // another entry is writing.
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

        // Splash `StateCache::resumePoint`: newest non-InUse ordinary state, else newest checkpoint.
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

        // Order units in Splash's phase order (`Extent -> Checkpoints/UnwritableChain -> DeadLeaves
        // -> backed DraftContext -> Ordinary & unbacked DraftContext -> Chain -> InUse(0..3)`),
        // then stable-sort into exact take order `(stage, later)` BEFORE computing non-overcounted
        // `freed_by_marks`.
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

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn inkling2_take_victim(
        &mut self,
        query: &VictimQuery,
        victim: &Victim,
        kept: &[u32],
    ) -> LedgerTaken {
        self.inkling2_take_victim_inner(query, victim, kept)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn inkling2_take_victim(
        &mut self,
        query: &VictimQuery,
        victim: &Victim,
        kept: &[u32],
    ) -> LedgerTaken {
        self.inkling2_take_victim_inner(query, victim, kept)
    }

    fn inkling2_take_victim_inner(
        &mut self,
        query: &VictimQuery,
        victim: &Victim,
        kept: &[u32],
    ) -> LedgerTaken {
        if let UnitKey::DraftContext(seq_id) = victim.key {
            if self.paged.is_none()
                || query.need.bytes == 0
                || (query.need.host_refused && query.need.pages > 0)
                || self.scheduled_dspark.seq_lanes.contains_key(&seq_id)
            {
                return LedgerTaken::default();
            }
            // Drain any in-flight `async_eval_arrays` command buffer from the just-closed turn so
            // dropping `ctx` immediately releases its MLX GPU ring buffers back to active memory.
            if let Err(err) = crate::array::memory::synchronize_checked("inkling2_take_victim") {
                tracing::warn!(
                    target: "mlx_core::inkling2::scheduler",
                    seq_id,
                    error = %err,
                    "Inkling2 draft-context victim eviction aborted: GPU synchronize failed"
                );
                return LedgerTaken::default();
            }
            let active_before = crate::array::memory::active_memory_bytes();
            let Some(ctx) = self.dspark_turn_contexts.remove(&seq_id) else {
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
                    Self::inkling2_kept_lookups(kept, &wanted, query.rights.certain_reuse);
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
                            .map_or(0, Inkling2StateAnchor::exclusive_ram_bytes);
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
                        if had_ram {
                            rt.state_store.request_ram_demote_on_durable(id);
                        }
                        if query.need.pages > 0 {
                            rt.state_store.tick(
                                &rt.coordinator,
                                Tick::Wait {
                                    deadline: Instant::now(),
                                },
                            );
                            if let Some(guard) = self.memory_registration.as_ref() {
                                rt.state_store.flush_direct_failures_to_governor(
                                    guard.governor(),
                                    guard.model_id(),
                                );
                            }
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
                    ReclaimOutcome::Protected => LedgerTaken::default(),
                }
            }
            UnitKey::StoreChain(id) => {
                if rt.state_store.is_protected_by_pending_direct_publish(id) {
                    return LedgerTaken::default();
                }
                let takeable_before = rt.coordinator.full_adapter().takeable_blocks();
                if rt
                    .state_store
                    .store
                    .get(id)
                    .is_some_and(|e| e.ram().is_some())
                {
                    rt.state_store.request_ram_demote_on_durable(id);
                }
                rt.state_store.tick(
                    &rt.coordinator,
                    Tick::Wait {
                        deadline: Instant::now(),
                    },
                );
                if let Some(guard) = self.memory_registration.as_ref() {
                    rt.state_store
                        .flush_direct_failures_to_governor(guard.governor(), guard.model_id());
                }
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

    /// Splash `WriteBehind::demanded` for temporary SSD tiers: whether copy demand exceeds what
    /// immediately freeable units + in-flight copies ahead already cover.
    fn inkling2_write_behind_demanded(&self, demand_bytes: u64) -> bool {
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
        for unit in self.inkling2_victim_units(&query, &[]).into_units() {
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
}

impl Inkling2Inner {
    /// Total bytes held by live/parked speculative draft contexts (`dspark_turn_contexts` and
    /// active `scheduled_dspark.seq_lanes`) plus live/boundary 4-bit DFlash2 context windows.
    ///
    /// Reported in `memory_accounts().states` (mirroring Qwen3.5's `dflash2_turn::memory_accounts`)
    /// rather than `scheduled_recurrent_bytes()`, which feeds KV-pool admission subtraction.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn draft_resident_bytes(&self) -> u64 {
        self.draft_resident_bytes_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn draft_resident_bytes(&self) -> u64 {
        self.draft_resident_bytes_inner()
    }

    fn draft_resident_bytes_inner(&self) -> u64 {
        let window_bytes = self
            .paged
            .as_ref()
            .map_or(0, Inkling2PagedRuntime::draft_windows_bytes);
        let parked_draft_bytes = self
            .dspark_turn_contexts
            .values()
            .fold(0u64, |sum, ctx| sum.saturating_add(ctx.buffer_bytes()));
        let active_lane_bytes = self
            .scheduled_dspark
            .seq_lanes
            .values()
            .fold(0u64, |sum, lane| {
                sum.saturating_add(lane.ctx.buffer_bytes())
            });
        window_bytes
            .saturating_add(parked_draft_bytes)
            .saturating_add(active_lane_bytes)
    }

    /// Flush any asynchronously observed direct-to-SSD publication failures from `state_store`
    /// into [`Governor::publication_refused`] when registered with a memory governor.
    pub(crate) fn flush_state_disk_direct_failures(&self) {
        if let Some(guard) = self.memory_registration.as_ref()
            && let Some(rt) = self.paged.as_ref()
        {
            rt.state_store
                .flush_direct_failures_to_governor(guard.governor(), guard.model_id());
        }
    }
}

/// Default minimum uncached shared-prefix length (tokens) for concurrent
/// cold-prefix coalescing on Inkling2.
pub const INKLING2_PREFIX_COALESCE_MIN_TOKENS: u32 = 2048;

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
    INKLING2_PREFIX_COALESCE_MIN_TOKENS
}

/// The state store (with its SSD tier and the states it took back) and
/// Group 0's cold context, set aside while a load's warm-up runs behind an
/// empty store: a warm-up cache reset clears none of them.
struct HeldInkling2Tier {
    store: super::state_disk::Inkling2StateStore,
    cold: Option<crate::transformer::paged_kv_cache_adapter::ColdTierContext>,
}

impl HybridSchedulerBackend for Inkling2Inner {
    type FamilyCommand = Inkling2FamilyCommand;
    type RestoreTicket = Inkling2Restore;
    type OwnerState = Inkling2OwnerState;
    type StepExecutor<'a> = HybridStepExecutor<'a, Self>;

    const SCHEDULER_NAME: &'static str = "Inkling2";
    const CANCEL_PRECEDES_EOS: bool = true;
    const STREAM_EOS_TOKEN: bool = true;

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        self.paged.as_ref().map(|rt| rt.coordinator.full_adapter())
    }

    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        self.paged
            .as_mut()
            .map(|rt| rt.coordinator.full_adapter_mut())
    }

    fn scheduler_capacity(&self) -> usize {
        self.paged.as_ref().map_or(1, |rt| {
            rt.coordinator.max_concurrent_sequences().max(1) as usize
        })
    }

    fn scheduler_prefill_slice_tokens(&self) -> u32 {
        self.paged
            .as_ref()
            .map_or(INKLING2_PAGED_PREFILL_MAX_CHUNK, |rt| {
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
        Some(MeasuredConfig {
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
            .saturating_add(self.scheduled_recurrent_bytes())
            .saturating_add(self.draft_resident_bytes());
        Some(MemoryAccounts {
            kv,
            states,
            embeddings: 0,
        })
    }

    fn dflash2_state_status(&self) -> Option<DFlash2StateStatus> {
        self.flush_state_disk_direct_failures();
        let rt = self.paged.as_ref()?;
        let state_store = &rt.state_store;
        let mut status = DFlash2StateStatus {
            checkpoint_publications: state_store.checkpoints_published,
            replay_state_publications: state_store.ordinary_published,
            ..Default::default()
        };
        if let Some(disk) = state_store.disk.as_ref() {
            let behind = disk.write_behind.snapshot();
            status.offloads = disk.counters.offloads;
            status.offload_failures = disk.counters.offload_failures;
            status.invalidations = disk.counters.invalidations;
            status.disk_state_publications = disk.counters.disk_state_publications;
            status.disk = DFlash2DiskStatus {
                mode: if !disk.tier.is_open() {
                    DiskMode::Off
                } else if disk.tier.persistent {
                    DiskMode::Persistent
                } else {
                    DiskMode::Temp
                },
                limit_bytes: disk.tier.limit,
                held_bytes: disk.tier.held,
                taken_back: disk.counters.adopted,
                write_behind_waiting: u64::from(behind.waiting),
                write_behind_durable: behind.durable,
                write_behind_unneeded: behind.unneeded,
                write_behind_refused: behind.refused,
            };
        }
        for entry in state_store.store.entries() {
            status.entries += 1;
            status.bytes += entry.state_bytes();
            if let Some(copy) = entry.disk() {
                status.disk_entries += 1;
                status.disk_bytes += copy.bytes;
            }
            if entry.checkpoint() {
                status.checkpoint_entries += 1;
                status.checkpoint_bytes += entry.state_bytes();
            }
            if state_store.store.in_use(entry.mark()) {
                status.in_use += 1;
            }
        }
        Some(status)
    }

    fn sync_state_marks(&mut self) {
        if let Some(rt) = self.paged.as_ref() {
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
            super::state_disk::Inkling2StateStore::new(rt.coordinator.block_size(), recency);
        if let Some(geometry) = rt.state_store.geometry.clone() {
            stand_in.set_geometry(geometry);
        }
        stand_in.set_ram_cap(rt.state_store.ram_cap);
        let store = std::mem::replace(&mut rt.state_store, stand_in);
        let cold = rt.coordinator.take_full_cold_tier();
        rt.state_store.sync_marks(&rt.coordinator);
        Some(crate::disk_tier::state_disk::HeldTier::new(
            HeldInkling2Tier { store, cold },
        ))
    }

    fn release_state_tier(&mut self, held: crate::disk_tier::state_disk::HeldTier) {
        let (Some(HeldInkling2Tier { store, cold }), Some(rt)) =
            (held.downcast::<HeldInkling2Tier>(), self.paged.as_mut())
        else {
            return;
        };
        rt.state_store = store;
        if let Some(cold) = cold {
            rt.coordinator.set_full_cold_tier(cold);
        }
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

    /// A stored state's draft context window on a throwaway window: the
    /// ring store and snapshot a capture runs, the restore's copy back and
    /// the restored rows' load. The lane's own state is not touched.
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
        let packed = super::state_disk::PackedDraftWindow::from_window(&snapshot)?;
        let mut restored =
            crate::models::qwen3_5::draft_context::DraftContextWindow::new(width, slots)?;
        if !packed.load_into(&mut restored)? {
            return Err(Error::from_reason(
                "Inkling2 load warm-up: the draft window did not restore",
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
                    u64::from(self.scheduled_dspark.lane_batch.is_some()),
                    u64::from(self.scheduled_dspark.lane_decode_limit.is_some()),
                ],
            ),
        ]
    }

    fn per_sequence_entries(&self) -> usize {
        let Some(rt) = self.paged.as_ref() else {
            return self.prefill_runs.len() + self.dspark_turn_contexts.len();
        };
        let adapters = rt.coordinator.full_adapter().per_sequence_entries()
            + rt.coordinator
                .sliding_adapter()
                .map_or(0, PagedKVCacheAdapter::per_sequence_entries);
        adapters
            + rt.conv_states.len()
            + rt.prev_conv_snapshots.len()
            + rt.block_boundary_conv.len()
            + rt.draft_windows.len()
            + rt.block_boundary_draft_window.len()
            + rt.restored_draft_windows.len()
            + rt.seq_reuse_cache.len()
            + rt.seq_cache_salt.len()
            + rt.active_scheduled_seqs.len()
            + rt.seq_image_lineage.len()
            + rt.seq_extra_capture_boundaries.len()
            + rt.dspark_ar_fallback_seqs.len()
            + rt.state_store.per_sequence_entries()
            + self.prefill_runs.len()
            + self.dspark_turn_contexts.len()
            + self.scheduled_dspark.peer_tapes.len()
    }

    fn victim_units(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
        self.inkling2_victim_units(query, kept)
    }

    fn take_victim(&mut self, query: &VictimQuery, victim: &Victim, kept: &[u32]) -> LedgerTaken {
        self.inkling2_take_victim(query, victim, kept)
    }

    fn claim_step_rows(state: &mut HybridSchedulerState<Self>, plan: &StepPlan) -> StepClaims {
        // Refresh `active_scheduled_seqs` with every planned row before step-level claims
        // (newly admitted waiting/running/SSD-parked lanes are also registered on prefix
        // admission and cleared on turn close/preempt/release).
        if let Some(rt) = state.inner.paged.as_mut() {
            for row in &plan.rows {
                rt.active_scheduled_seqs.insert(row.seq_id);
            }
        }
        // Claim Group 0 first so every non-cancelled, non-ending planned row opens its
        // Governor `InService` claim (`turn.payload.claim`) and reclaims any idle owners
        // (freeing their Group 1 SWA blocks too) before Group 1 considers growing.
        let claims = if state.inner.reclaims_in_order() {
            state.claim_rows_in_order(plan)
        } else {
            StepClaims::granted(plan)
        };
        // Proactively grow/reclaim Group 1 (SWA) headroom for each granted row INSIDE that
        // row's Governor claim `Scope` so extent-backed SWA `try_grow_pool` never allocates
        // outside a claim's scope (`Failure::OutsideScope`).
        for (row, grant) in plan.rows.iter().zip(&claims.grants) {
            if row.cancel_snapshot || grant.is_some() {
                continue;
            }
            if row.kind == crate::engine::scheduler::StepKind::Decode
                && state.decode_row_pending_ends_turn(row.seq_id)
            {
                continue;
            }
            let target_total = match row.kind {
                crate::engine::scheduler::StepKind::Prefill => {
                    row.token_start.saturating_add(row.num_tokens)
                }
                crate::engine::scheduler::StepKind::Decode => {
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

    fn max_position_embeddings(&self) -> i32 {
        i32::try_from(self.effective_context_limit()).unwrap_or(i32::MAX)
    }

    fn recurrent_state_bytes(&self) -> u64 {
        short_conv_state_bytes(&self.config)
    }

    fn scheduled_recurrent_bytes(&self) -> u64 {
        let live_seqs = self
            .paged
            .as_ref()
            .map_or(0, |rt| rt.conv_states.len() as u64);
        live_seqs.saturating_mul(short_conv_state_bytes(&self.config))
    }

    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Inkling2 KV coordinator is unavailable"))?;
        rt.active_seq = seq_id;
        rt.coordinator
            .activate_request_all(seq_id)
            .map_err(Error::from_reason)
    }

    fn scheduled_turn_closed(&mut self, seq_id: SeqId) {
        self.abort_prefill_run(seq_id);
        self.park_scheduled_dspark(seq_id);
        if let Some(rt) = self.paged.as_mut() {
            rt.active_scheduled_seqs.remove(&seq_id);
            rt.state_store.end_seq_use(seq_id);
            rt.state_store.clear_seq_checkpoint(seq_id);
            rt.seq_extra_capture_boundaries.remove(&seq_id);
        }
        // On CUDA, mid-decode `tick_state_disk` downgrades `Tick::Full` to non-blocking
        // `Tick::Poll` to prevent D2H sync bubbles; run a full tick at turn close so SSD
        // persistence never starves under saturated multi-lane concurrency.
        if !crate::accelerator::host_has_metal() {
            let _ = self.tick_state_disk_inner(Tick::Full { command_pages: 0 }, true);
        }
    }

    fn park_active_scheduled_recurrent(&mut self) -> Result<()> {
        if !crate::accelerator::host_has_metal() {
            let _ = self.tick_state_disk_inner(Tick::Full { command_pages: 0 }, true);
        }
        Ok(())
    }

    fn release_scheduled_recurrent_for(&mut self, seq_id: SeqId) {
        self.release_scheduled_dspark(seq_id);
    }

    fn release_scheduled_cache(&mut self, seq_id: SeqId) -> Result<()> {
        self.abort_prefill_run(seq_id);
        self.release_scheduled_dspark(seq_id);
        self.clear_seq_image_lineage(seq_id);
        if let Some(rt) = self.paged.as_mut() {
            rt.active_scheduled_seqs.remove(&seq_id);
            rt.state_store.clear_seq_checkpoint(seq_id);
            rt.release_sequence(seq_id);
        }
        Ok(())
    }

    fn preempt_scheduled_cache(
        &mut self,
        seq_id: SeqId,
        cache_salt: u64,
        mode: PreemptionMode,
    ) -> Result<()> {
        self.preempt_scheduled_cache_with_prompt(seq_id, u32::MAX, cache_salt, mode)
    }

    fn preempt_scheduled_cache_with_prompt(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: u32,
        cache_salt: u64,
        mode: PreemptionMode,
    ) -> Result<()> {
        // 1. Abort any in-flight layer-chunked prefill unit and release scheduled DSpark lane state.
        self.abort_prefill_run(seq_id);
        self.release_scheduled_dspark(seq_id);

        let now = self.governor_now();
        let governor = self
            .memory_registration
            .as_ref()
            .map(|g| (g.governor(), g.model_id()));
        if let Some(rt) = self.paged.as_mut() {
            let allow_cache = rt.seq_reuse_cache(seq_id);
            if allow_cache {
                // 2. Preserve completed prefix state if we have a valid block-aligned frontier before
                //    releasing the sequence's physical blocks so preemption replay can resume cleanly,
                //    UNLESS the turn opted out of cache reuse (`reuse_cache == false`).
                //    Image-bearing sequences publish under their per-block `extra_keys`.
                //    Splash 1.7.2 `Engine::vacateLane`: long replies (`>= prompt_replay + 2048`)
                //    are kept as non-disposable `StateClass::Ordinary` (without eager write-behind)
                //    so they survive Checkpoint-first eviction and spill to SSD on governor reclaim.
                let recorded = rt.coordinator.request_token_count_all(seq_id).unwrap_or(0);
                let bs = rt.coordinator.block_size().max(1);
                let prompt_replay = (prompt_tokens.saturating_sub(1) / bs) * bs;
                let long_reply_threshold =
                    prompt_replay.saturating_add(INKLING2_WRITE_BEHIND_MIN_TOKENS as u32);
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
                    let extra_keys = rt.seq_extra_keys(seq_id, tokens.len());
                    let long_reply = prompt_tokens != u32::MAX && boundary >= long_reply_threshold;
                    let class = if long_reply {
                        StateClass::Ordinary
                    } else {
                        StateClass::Checkpoint
                    };
                    let draft_win = rt
                        .block_boundary_draft_window
                        .get(&seq_id)
                        .filter(|(wb, _)| *wb == boundary)
                        .map(|(_, w)| w);
                    let _ = rt
                        .state_store
                        .capture_boundary_with_window_and_options_and_extra_keys(
                            &mut rt.coordinator,
                            &conv,
                            seq_id,
                            &tokens,
                            boundary,
                            &extra_keys,
                            cache_salt,
                            class,
                            draft_win,
                            governor,
                            CaptureOptions {
                                keep_prev_checkpoint: false,
                                enqueue_write_behind: false,
                                is_head: false,
                                allow_staging_wait: false,
                                now,
                            },
                        );
                }

                // 3. Register full Group 0 blocks for prefix reuse (under `extra_keys`), then
                //    release Group 0 + Group 1 + ShortConv.
                let reuse_len = rt
                    .coordinator
                    .full_adapter()
                    .request_tokens_for(seq_id)
                    .map_or(0, |t| t.len());
                let reuse_extra_keys = rt.seq_extra_keys(seq_id, reuse_len);
                let _ = rt
                    .coordinator
                    .register_full_blocks_for_reuse_for_with_extra_keys(
                        seq_id,
                        &reuse_extra_keys,
                        cache_salt,
                        mode == PreemptionMode::Ssd,
                    );
            }
            rt.active_scheduled_seqs.remove(&seq_id);
            rt.state_store.clear_seq_checkpoint(seq_id);
            rt.release_sequence(seq_id);
        }
        Ok(())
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

    fn prefill_runs_in_passes(&self, _seq_id: SeqId) -> bool {
        self.paged.is_some()
    }

    fn prefill_rows_done(&self, seq_id: SeqId) -> Option<u32> {
        self.prefill_runs
            .get(&seq_id)
            .map(|run| run.rows_done(self.config.num_layer_visits()))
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
        if let Some(rt) = self.paged.as_mut() {
            rt.active_seq = seq_id;
            rt.seq_cache_salt.insert(seq_id, base.cache_salt);
        }
        let pass = self.run_paged_prefill_pass(
            seq_id,
            source,
            start,
            end,
            base.cache_salt,
            base.reuse_cache,
            generation_stream,
            budget_ms,
        )?;
        Ok(pass)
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
        if let Some(rt) = self.paged.as_mut() {
            rt.active_seq = seq_id;
            rt.seq_cache_salt.insert(seq_id, base.cache_salt);
        }
        match self.run_paged_prefill_pass(
            seq_id,
            source,
            start,
            end,
            base.cache_salt,
            base.reuse_cache,
            generation_stream,
            None,
        )? {
            ScheduledPrefillPass::Done(logits) => Ok(logits),
            ScheduledPrefillPass::Paused => Err(Error::from_reason(
                "Inkling2 unbounded prefill slice unexpectedly paused",
            )),
        }
    }

    fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        let logits_2d = self.paged_decode_step_batched(rows)?;
        let n = logits_2d.shape()?[0];
        let vocab = logits_2d.shape()?[1];
        logits_2d.reshape(&[n, 1, vocab])
    }

    fn supports_scheduled_speculation(&self) -> bool {
        self.has_speculative_draft() && self.paged.is_some()
    }

    fn supports_adaptive_scheduled_speculation(&self) -> bool {
        self.has_speculative_draft() && self.paged.is_some()
    }

    fn supports_sampled_adaptive_scheduled_speculation(&self) -> bool {
        self.dflash2.is_none() && self.dspark.is_some()
    }

    fn speculative_turn_requires_exclusive_lane(
        &self,
        params: &crate::engine::params::ChatParams,
    ) -> bool {
        let policy = super::dflash2::Inkling2VerifyTreePolicy::from_env();
        should_use_exclusive_verify_tree_lane(
            self.dflash2.as_ref().map(|d| d.config.block_size),
            params,
            policy.mode,
        )
    }

    fn speculative_turn_exclusive_allows_concurrent_fallback(
        &self,
        params: &crate::engine::params::ChatParams,
    ) -> bool {
        let policy = super::dflash2::Inkling2VerifyTreePolicy::from_env();
        policy.mode == super::dflash2::Inkling2VerifyTreeMode::Auto
            && should_use_exclusive_verify_tree_lane(
                self.dflash2.as_ref().map(|d| d.config.block_size),
                params,
                policy.mode,
            )
    }

    fn scheduled_sampled_rows(&self) -> bool {
        self.has_speculative_draft()
    }

    fn scheduled_speculation_owners(&self) -> usize {
        self.scheduled_dspark.seq_lanes.len()
    }

    fn complete_scheduled_draft_state(&self, seq_ids: &[SeqId]) -> Result<()> {
        let mut arrays = Vec::new();
        for seq in seq_ids {
            if let Some(lane) = self.scheduled_dspark.seq_lanes.get(seq) {
                lane.ctx.collect_arrays(&mut arrays);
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
        let Some(ref draft) = self.dspark else {
            return 0;
        };
        draft.config.context_bytes_for_tokens(total_tokens)
    }

    fn scheduled_draft_state_held_bytes(&self, total_tokens: u32) -> u64 {
        self.scheduled_draft_state_bytes(total_tokens)
    }

    fn begin_scheduled_speculation(&mut self, seq_id: SeqId, position: u32) -> Result<bool> {
        self.begin_scheduled_dspark(seq_id, position)
    }

    fn reserve_scheduled_speculation(&mut self, seq_id: SeqId, queries: usize) -> Result<bool> {
        self.reserve_scheduled_dspark(seq_id, queries)
    }

    fn propose_scheduled(
        &mut self,
        seq_id: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &crate::engine::params::ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<crate::engine::backend::DsparkProposal> {
        self.propose_scheduled_dspark(seq_id, anchor, max_drafts, params, rng, confidence)
    }

    fn propose_scheduled_batch(
        &mut self,
        requests: &mut [crate::engine::hybrid_scheduler::ScheduledProposalRequest<'_>],
    ) -> Vec<Result<crate::engine::backend::DsparkProposal>> {
        self.propose_scheduled_dspark_batch(requests)
    }

    fn restore_scheduled_draft_handles(&mut self, seq_id: SeqId) {
        self.restore_scheduled_dspark_draft_handles(seq_id);
    }

    fn validate_scheduled_verify_row(
        &mut self,
        row: &crate::engine::hybrid_scheduler::ScheduledVerifyRow,
    ) -> Result<()> {
        self.validate_scheduled_dspark_verify_row(row)
    }

    fn run_scheduled_verify(
        &mut self,
        rows: &[crate::engine::hybrid_scheduler::ScheduledVerifyRow],
    ) -> Result<MxArray> {
        self.verify_scheduled_dspark(rows)
    }

    fn supports_device_scheduled_verify(&self) -> bool {
        self.paged.is_some()
            && self.has_speculative_draft()
            && crate::engine::persistence::paged_kv_backend_available()
    }

    fn supports_greedy_scheduled_verify(&self) -> bool {
        self.paged.is_some()
            && self.has_speculative_draft()
            && crate::engine::persistence::paged_kv_backend_available()
    }

    fn run_scheduled_verify_device(
        &mut self,
        rows: &[crate::engine::hybrid_scheduler::ScheduledVerifyRow],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        self.verify_scheduled_dspark_device(rows, device_draft_ids, greedy_argmax)
    }

    fn patch_scheduled_verify_tokens(&mut self, seq_id: SeqId, tokens: &[u32]) -> Result<()> {
        self.patch_scheduled_dspark_verify_tokens(seq_id, tokens)
    }

    fn commit_scheduled_verify(
        &mut self,
        rows: &[crate::engine::hybrid_scheduler::ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dspark(rows)
    }

    fn solo_tree_max_nodes(&self) -> usize {
        if crate::accelerator::cuda_ops_available()
            && self.dflash2.is_some()
            && std::env::var("MLX_INKLING2_CHAIN32")
                .map(|v| v != "0")
                .unwrap_or(true)
        {
            32
        } else {
            16
        }
    }

    fn try_verify_scheduled_solo_tree(
        &mut self,
        req: crate::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<crate::engine::hybrid_scheduler::ScheduledSoloTreeVerifyResult>> {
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
        lanes: &mut [crate::engine::hybrid_scheduler::ScheduledMultiLaneTreeLaneRequest<'_>],
    ) -> Result<Option<Vec<Result<crate::engine::hybrid_scheduler::ScheduledSoloTreeVerifyResult>>>>
    {
        if !crate::accelerator::cuda_ops_available() || self.dflash2.is_none() {
            return Ok(None);
        }
        self.try_verify_scheduled_multi_lane_tree_dflash2(lanes)
    }

    fn commit_scheduled_multi_lane_verify_tree(
        &mut self,
        commits: &[crate::engine::hybrid_scheduler::ScheduledMultiLaneTreeCommit<'_>],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_dflash2(commits)
    }

    fn commit_scheduled_multi_lane_verify_tree_with_continue(
        &mut self,
        commits: &[crate::engine::hybrid_scheduler::ScheduledMultiLaneTreeCommit<'_>],
        will_continue: &[bool],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_dflash2_with_continue(commits, will_continue)
    }

    fn abort_scheduled_multi_lane_verify_tree(&mut self, seq_ids: &[SeqId]) {
        self.abort_scheduled_multi_lane_verify_tree_dflash2(seq_ids);
    }

    fn release_scheduled_speculation(&mut self, seq_id: SeqId) {
        self.park_scheduled_dspark(seq_id);
    }

    fn finish_scheduled_decode_batch(&mut self, rows: &[(SeqId, u32)]) -> Result<()> {
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Inkling2 batched decode lost its paged runtime"))?;
        // On non-async-overlap backends (CUDA/CPU), `flush_graph_barrier_with_context` runs
        // synchronous `eval_arrays_with_context`. Flushing `conv_arrays` (which includes the
        // final visit's `mlp_post` ShortConv + `DraftContextWindow`) FIRST transitively
        // materializes ALL 48 visits' Group 0 + Group 1 KV pool writes in ONE single MLX graph
        // eval, so the subsequent `eval_pending_pool_writes_all()` sees already-available pool
        // arrays and clears `dirty = false` without a second GPU sync (while still catching any
        // layer whose write was not consumed by attention). On Metal (`supports_async_overlap`),
        // preserve the existing synchronous pool-write flush + async ShortConv flush order.
        let flush_conv_first = !crate::accelerator::supports_async_overlap();
        if !flush_conv_first {
            rt.coordinator
                .eval_pending_pool_writes_all()
                .map_err(Error::from_reason)?;
        }
        // Queue checked evaluation of any unevaluated ShortConv + DraftContextWindow states
        // in ONE batch (same MLX stream guarantees materialization before the next step reads
        // them; durable StateDisk capture explicitly syncs via `eval_conv_state_arrays`).
        let mut conv_arrays: Vec<&MxArray> = Vec::with_capacity(rows.len() * (48 * 4 + 1));
        for &(seq_id, _) in rows {
            if let Some(conv) = rt.conv_states.get(&seq_id) {
                for v in &conv.visits {
                    conv_arrays.push(&v.k);
                    conv_arrays.push(&v.v);
                    conv_arrays.push(&v.attn_post);
                    conv_arrays.push(&v.mlp_post);
                }
            }
            if let Some(dw) = rt.draft_windows.get(&seq_id) {
                dw.collect_arrays(&mut conv_arrays);
            }
        }
        conv_arrays.retain(|arr| !arr.is_available());
        if !conv_arrays.is_empty() {
            MxArray::flush_graph_barrier_with_context(
                &conv_arrays,
                "inkling2_finish_decode_batch",
            )?;
        }
        if flush_conv_first {
            rt.coordinator
                .eval_pending_pool_writes_all()
                .map_err(Error::from_reason)?;
        }
        for &(seq_id, _) in rows {
            rt.coordinator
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
        match restore.phase {
            Inkling2RestorePhase::Reading(_) => {
                let rt = self.paged.as_ref().ok_or_else(|| {
                    Error::from_reason("Inkling2 parked restore lost its paged runtime")
                })?;
                poll_restore_ticket(rt.coordinator.full_adapter(), restore, uploads);
            }
            Inkling2RestorePhase::WaitingForStaging => {
                self.poll_waiting_for_staging(restore, prompt_tokens)?;
            }
            Inkling2RestorePhase::Landed(_)
            | Inkling2RestorePhase::StagingReady
            | Inkling2RestorePhase::Lost
            | Inkling2RestorePhase::Cold => {}
        }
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
        let block_size = self
            .paged
            .as_ref()
            .map_or(32, |rt| rt.coordinator.block_size())
            .max(1);
        let mut breaks = planned_rolling_checkpoints(prompt_tokens, cached_prefix, block_size);
        // Also split at the prompt's deepest complete block boundary strictly before the final
        // prompt token so ShortConv(k=4) is captured bit-exact at the prompt junction (mirroring
        // Qwen 3.5's replay-point junction).
        let junction = (prompt_tokens.saturating_sub(1) / block_size) * block_size;
        if junction > cached_prefix && junction > 0 && !breaks.contains(&junction) {
            breaks.push(junction);
            breaks.sort_unstable();
        }
        breaks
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
            .map(|_| prefix_coalesce_min_tokens_value())
    }

    fn can_lead_prefix_coalesce(&self, seq_id: SeqId) -> bool {
        let Some(rt) = self.paged.as_ref() else {
            return false;
        };
        rt.seq_reuse_cache(seq_id) && !self.seq_has_image_lineage(seq_id)
    }

    fn register_shared_prefill_break(&mut self, leader_seq: SeqId, boundary: u32) -> bool {
        if !self.can_lead_prefix_coalesce(leader_seq) {
            return false;
        }
        let (in_flight_end, matches_unpublished_sub) = match self.prefill_runs.get(&leader_seq) {
            Some(run) => (
                run.in_flight_end(),
                run.is_reuse_cache() && run.unpublished_sub_ends().any(|end| end == boundary),
            ),
            None => (0u32, false),
        };
        let Some(rt) = self.paged.as_mut() else {
            return false;
        };
        let bs = rt.coordinator.block_size().max(1);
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
        let mut boundaries = super::paged_forward::SeqCaptureBoundaries::default();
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

    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        self.cached_token_history = history;
    }

    fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
        &state.cached_token_history
    }

    fn install_owner_state(&mut self, seq_id: SeqId, state: &Self::OwnerState) {
        self.cached_token_history = state.cached_token_history.clone();
        self.cached_image_key = state.cached_image_key;
        if let Some(rt) = self.paged.as_mut() {
            rt.active_seq = seq_id;
            rt.cached_paged_image_token_positions =
                state.cached_paged_image_token_positions.clone();
            if let Some(key) = self.cached_image_key {
                rt.seq_image_lineage
                    .insert(seq_id, (key, rt.cached_paged_image_token_positions.clone()));
            } else {
                rt.seq_image_lineage.remove(&seq_id);
            }
        }
    }

    fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
        Inkling2OwnerState {
            cached_token_history: self.cached_token_history.clone(),
            cached_image_key: self.cached_image_key,
            cached_paged_image_token_positions: self
                .paged
                .as_ref()
                .map(|rt| rt.cached_paged_image_token_positions.clone())
                .unwrap_or_default(),
            flat_cache: None,
            cuda_cache: None,
            cuda_dflash2_ctx: None,
            cuda_dspark_ctx: None,
        }
    }

    fn build_scheduled_prefix(
        &self,
        base: &Self::PrefixState,
        effective_cached_prefix_len: usize,
        suffix_len: usize,
        full_tokens: Vec<u32>,
        _first_chunk: bool,
    ) -> Self::PrefixState {
        Inkling2PrefixState {
            effective_cached_prefix_len,
            suffix_len,
            full_tokens,
            cache_salt: base.cache_salt,
            live_continuation: base.live_continuation,
            reuse_cache: base.reuse_cache,
            match_source: base.match_source,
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

/// Pure decision helper for Inkling-2-Mini DFlash2 verify-tree exclusive-lane
/// routing. Mirrors the whole-turn stepper's tree checks in
/// `engine::dspark_turn` and
/// [`super::dflash2::Inkling2VerifyTreePolicy::tree_path_active`]:
/// - Greedy unpenalized DFlash2 turns whose resolved `mtp_depth` covers the
///   full draft block (`>= block_size.max(1)`) take the exclusive whole-turn
///   lane when `mode` is `Auto` or `Always` (and in `Auto` mode, concurrent
///   pending demand still falls back to the scheduled multi-lane verifier via
///   `speculative_turn_exclusive_allows_concurrent_fallback`).
/// - Sampled (`temp > 0`) unpenalized DFlash2 turns stay on the multi-lane
///   scheduler under default `Auto` mode so a second owner arriving mid-turn is
///   admitted at the next wave with zero Head-of-Line blocking, and only route
///   to the exclusive multi-child `SampledVerifyTree` lane under explicit
///   `Always` when [`super::sampled_tree::sampled_tree_params_supported`] holds
///   (turns already on the exclusive lane, such as ownerless `chat()` /
///   `chat_stream()` or multimodal DFlash2 turns, still run exact multi-child
///   `SampledVerifyTree` inside `run_dspark_turn`).
/// - `Off`, penalized, unsupported-`top_k`, pinned smaller-depth
///   (`mtp_depth < block_size`), and DSpark-only turns always stay on the
///   multi-lane scheduled verifier.
pub fn should_use_exclusive_verify_tree_lane(
    dflash2_block_size: Option<usize>,
    params: &crate::engine::params::ChatParams,
    mode: super::dflash2::Inkling2VerifyTreeMode,
) -> bool {
    let Some(block_size) = dflash2_block_size else {
        return false;
    };
    if params.mtp_depth < block_size.max(1) {
        return false;
    }
    let policy = super::dflash2::Inkling2VerifyTreePolicy {
        mode,
        ..super::dflash2::Inkling2VerifyTreePolicy::default()
    };
    if !policy.tree_path_active() {
        return false;
    }
    if params.repetition_penalty != 1.0
        || params.presence_penalty != 0.0
        || params.frequency_penalty != 0.0
    {
        return false;
    }
    let temperature = params
        .sampling_config
        .and_then(|config| config.temperature)
        .unwrap_or(1.0);
    if crate::sampling::is_greedy_temperature(temperature) {
        return true;
    }
    mode == super::dflash2::Inkling2VerifyTreeMode::Always
        && super::sampled_tree::sampled_tree_params_supported(params)
}

/// Ensure `AtomicBool` import stays used by tests and scheduler helpers.
#[allow(dead_code)]
fn _cancel_flag_type_check(_flag: &Arc<AtomicBool>) {}

#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(not(test), allow(dead_code, clippy::unwrap_used, clippy::expect_used))]
#[cfg_attr(test, allow(dead_code))]
#[doc(hidden)]
pub mod tests {
    use std::sync::Arc;

    pub fn det_f32_vec(mut state: u64, len: usize, scale: f32, bias: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale + bias);
        }
        out
    }

    pub fn det_f32(seed: u64, shape: &[i64], scale: f32, bias: f32) -> crate::array::MxArray {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let vals = det_f32_vec(seed, len, scale, bias);
        crate::array::MxArray::from_float32(&vals, shape).expect("det_f32")
    }

    pub fn det_bf16(seed: u64, shape: &[i64], scale: f32, bias: f32) -> crate::array::MxArray {
        det_f32(seed, shape, scale, bias)
            .astype(crate::array::DType::BFloat16)
            .expect("det_bf16")
    }

    pub fn build_synthetic_inkling2_tokenizer() -> crate::tokenizer::Qwen3Tokenizer {
        let mut vocab = serde_json::Map::new();
        for (i, ch) in (32u8..=126u8).enumerate() {
            vocab.insert((ch as char).to_string(), serde_json::json!(i));
        }
        vocab.insert("\n".to_string(), serde_json::json!(95));
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": { "Regex": "." },
                "behavior": "Isolated",
                "invert": false
            },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "?"
            }
        });
        let added: Vec<mlx_tokenizer::AddedToken> = crate::tools::inkling::INKLING2_CONTROL_TOKENS
            .iter()
            .map(|&s| mlx_tokenizer::AddedToken::from(s, true))
            .collect();
        let tok = mlx_tokenizer::TokenizerSpec::from_bytes(tokenizer_json.to_string())
            .expect("parse WordLevel tokenizer")
            .added_tokens(added)
            .build()
            .expect("build WordLevel tokenizer");
        crate::tokenizer::Qwen3Tokenizer::from_tokenizer(tok, None).expect("wrap Qwen3Tokenizer")
    }

    pub fn build_synthetic_dflash2_inner_with_window(
        max_model_len: u32,
        force_lm_token: Option<u32>,
        draft_sliding_window: usize,
        max_concurrent_sequences: u32,
    ) -> crate::models::inkling2::model::Inkling2Inner {
        use std::collections::HashMap;

        use mlx_paged_attn::CacheRecency;

        use crate::array::MxArray;
        use crate::disk_tier::DiskTierOptions;
        use crate::models::inkling2::attention::Inkling2Attention;
        use crate::models::inkling2::config::Inkling2Config;
        use crate::models::inkling2::kv_cache::{Inkling2PagedConfig, default_inkling2_kv_format};
        use crate::models::inkling2::model::{
            AttnInputNorm, Inkling2Inner, Inkling2PhysicalLayer, default_decode_share,
            next_inkling2_model_id,
        };
        use crate::models::inkling2::moe::{ExpertSwitchProj, Inkling2MoE};
        use crate::models::inkling2::scheduled_dspark::Inkling2ScheduledDsparkStates;
        use crate::models::quantized_linear::LinearProj;
        use crate::models::qwen3_5::config::Qwen3_5Config;
        use crate::models::qwen3_5::dflash2::{
            DFLASH2_DRAFT_PROPOSALS, tiny_dflash2_model_with_block,
        };
        use crate::nn::{Embedding, Linear};
        use crate::transformer::Activations;

        let d = 256usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let head_dim = 128usize;
        let d_rel = 16usize;
        let rel_extent = 64usize;
        let vocab = 128usize;
        let num_experts = 4usize;
        let top_k = 2usize;
        let moe_inter = 64usize;
        let inv_sqrt_d = 1.0_f64 / (d as f64).sqrt();

        let config = Inkling2Config {
            model_type: "inkling2".to_string(),
            hidden_size: d,
            num_hidden_layers: 4,
            num_physical_layers: Some(4),
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim,
            value_head_dim: None,
            vocab_size: vocab,
            padded_vocab_size: Some(vocab),
            unpadded_vocab_size: Some(vocab),
            rms_norm_eps: 1e-6,
            max_position_embeddings: max_model_len.max(256) as usize,
            sliding_window: 64,
            sliding_window_pattern: vec![true, false, true, false],
            local_layer_ids: vec![0, 2],
            sconv_kernel_size: 4,
            n_layers_per_attn_res_block: 2,
            d_rel,
            rel_extent,
            qk_l2_clip_threshold: 16.0,
            rel_l2_clip_threshold: 8.0,
            log_scaling_n_floor: 4,
            log_scaling_alpha: 0.25,
            num_experts,
            num_experts_per_tok: top_k,
            moe_intermediate_size: Some(moe_inter),
            intermediate_size: Some(moe_inter),
            route_scale: 1.0,
            mlp_gate_softcap: 15.0,
            mlp_up_softcap: 15.0,
            final_logit_softcapping: 30.0,
            loop_config: None,
            vision_config: None,
            dspark_config: None,
            eos_token_id: 2,
            pad_token_id: 0,
            gate_up_interleaved: false,
        };

        let make_lin = |seed: u64, out_f: usize, in_f: usize, scale: f32| -> LinearProj {
            let w = det_bf16(seed, &[out_f as i64, in_f as i64], scale, 0.0);
            LinearProj::Standard(Linear::from_weights(&w, None).expect("Linear::from_weights"))
        };
        let make_zero_lin = |out_f: usize, in_f: usize| -> LinearProj {
            let w = MxArray::zeros(
                &[out_f as i64, in_f as i64],
                Some(crate::array::DType::BFloat16),
            )
            .expect("zero_lin");
            LinearProj::Standard(Linear::from_weights(&w, None).expect("Linear::from_weights"))
        };

        let emb_w = if force_lm_token.is_some() {
            let mut vals = vec![0.0f32; vocab * d];
            for row in 0..vocab {
                vals[row * d] = 1.0;
            }
            MxArray::from_float32(&vals, &[vocab as i64, d as i64])
                .expect("forced emb_w")
                .astype(crate::array::DType::BFloat16)
                .expect("forced emb_w bf16")
        } else {
            det_bf16(100, &[vocab as i64, d as i64], 0.35, 0.15)
        };
        let embed_tokens = Embedding::from_weight(&emb_w).expect("Embedding::from_weight");
        let embed_norm = if force_lm_token.is_some() {
            MxArray::ones(&[d as i64], Some(crate::array::DType::Float32)).expect("embed_norm")
        } else {
            det_f32(101, &[d as i64], 0.05, 1.0)
        };
        let output_res_query = if force_lm_token.is_some() {
            MxArray::zeros(&[1, d as i64], Some(crate::array::DType::Float32)).expect("out_res")
        } else {
            det_f32(102, &[1, d as i64], 0.2, 0.0)
                .mul_scalar(inv_sqrt_d)
                .expect("out_res")
        };
        let output_res_query_t = output_res_query.transpose(None).expect("out_res_t");
        let output_norm = if force_lm_token.is_some() {
            MxArray::ones(&[d as i64], Some(crate::array::DType::Float32)).expect("output_norm")
        } else {
            det_f32(103, &[d as i64], 0.05, 1.0)
        };
        let lm_w = if let Some(forced) = force_lm_token {
            let mut vals = vec![0.0f32; vocab * d];
            let row = (forced as usize).min(vocab - 1);
            vals[row * d] = 1.0;
            MxArray::from_float32(&vals, &[vocab as i64, d as i64])
                .expect("forced lm_w")
                .astype(crate::array::DType::BFloat16)
                .expect("forced lm_w bf16")
        } else {
            det_bf16(104, &[vocab as i64, d as i64], 0.15, 0.0)
        };
        let lm_head = LinearProj::Standard(Linear::from_weights(&lm_w, None).expect("lm_head"));
        let lm_head_bf16_unpadded = Some(lm_w);

        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let r_dim = n_heads * d_rel;

        let mut layers = Vec::with_capacity(4);
        for (phys, is_local) in [(0usize, true), (1, false), (2, true), (3, false)] {
            let s = (phys as u64 + 1) * 1000;
            let attn_res_query = if phys == 0 {
                None
            } else {
                let q_rows = if is_local { 1 } else { 3 };
                Some(if force_lm_token.is_some() {
                    MxArray::zeros(&[q_rows, d as i64], Some(crate::array::DType::Float32))
                        .expect("attn_res")
                } else {
                    det_f32(s + 1, &[q_rows, d as i64], 0.2, 0.0)
                        .mul_scalar(inv_sqrt_d)
                        .expect("attn_res")
                })
            };
            let attn_res_query_t = attn_res_query
                .as_ref()
                .map(|q| q.transpose(None).expect("attn_res_t"));
            let ffn_res_query = if force_lm_token.is_some() {
                MxArray::zeros(&[1, d as i64], Some(crate::array::DType::Float32)).expect("ffn_res")
            } else {
                det_f32(s + 2, &[1, d as i64], 0.2, 0.0)
                    .mul_scalar(inv_sqrt_d)
                    .expect("ffn_res")
            };
            let ffn_res_query_t = ffn_res_query.transpose(None).expect("ffn_res_t");

            let attn_inp_norm = if is_local {
                AttnInputNorm::Local(det_f32(s + 3, &[d as i64], 0.05, 1.0))
            } else {
                let q_norm = det_f32(s + 3, &[d as i64], 0.05, 1.0);
                let k_norm = det_f32(s + 4, &[d as i64], 0.05, 1.0);
                let v_norm = det_f32(s + 5, &[d as i64], 0.05, 1.0);
                let qkv_norm =
                    MxArray::stack(vec![&q_norm, &k_norm, &v_norm], Some(0)).expect("qkv");
                AttnInputNorm::Global {
                    q_norm,
                    k_norm,
                    v_norm,
                    qkv_norm,
                }
            };
            let ffn_norm = det_f32(s + 6, &[d as i64], 0.05, 1.0);

            let k_conv = det_f32(s + 10, &[kv_dim as i64, 4], 0.2, 0.25);
            let v_conv = det_f32(s + 11, &[kv_dim as i64, 4], 0.2, 0.25);
            let post_conv = det_f32(s + 12, &[d as i64, 4], 0.2, 0.25);
            let (k_conv_proj, v_conv_proj) = if !is_local {
                (
                    Some(make_lin(s + 13, n_kv * 4, d, 0.08)),
                    Some(make_lin(s + 14, n_kv * 4, d, 0.08)),
                )
            } else {
                (None, None)
            };

            let rel_bias_w = det_f32(s + 15, &[rel_extent as i64, d_rel as i64], 0.2, 0.0);
            let rel_bias_t = rel_bias_w.transpose(None).expect("rb_t");

            let mut self_attn = Inkling2Attention {
                num_heads: n_heads,
                num_kv_heads: n_kv,
                head_dim,
                d_rel,
                rel_extent,
                sliding_window: config.sliding_window,
                is_local,
                qk_l2_clip_threshold: config.qk_l2_clip_threshold,
                rel_l2_clip_threshold: config.rel_l2_clip_threshold,
                log_scaling_n_floor: config.log_scaling_n_floor,
                log_scaling_alpha: config.log_scaling_alpha,
                rms_norm_eps: config.rms_norm_eps as f32,
                q_proj: make_lin(s + 20, q_dim, d, 0.05),
                k_proj: make_lin(s + 21, kv_dim, d, 0.05),
                v_proj: make_lin(s + 22, kv_dim, d, 0.05),
                rel_proj: make_lin(s + 23, r_dim, d, 0.05),
                gate_proj: make_lin(s + 24, q_dim, d, 0.05),
                sink_proj: make_lin(s + 25, n_heads, d, 0.05),
                o_proj: if force_lm_token.is_some() {
                    make_zero_lin(d, q_dim)
                } else {
                    make_lin(s + 26, d, q_dim, 0.04)
                },
                fused_qrg: None,
                fused_qrgkv: None,
                fused_qrg_has_sink: false,
                fused_k_with_conv: None,
                fused_v_with_conv: None,
                k_conv,
                v_conv,
                post_conv,
                k_conv_proj,
                v_conv_proj,
                q_clip: det_f32(s + 27, &[1, n_heads as i64, head_dim as i64], 0.1, 1.0),
                rel_clip: det_f32(s + 28, &[1, n_heads as i64, d_rel as i64], 0.1, 1.0),
                rel_bias_t,
                rel_bias_w,
                qk_thresh_scalar: MxArray::scalar_float(config.qk_l2_clip_threshold).expect("qk"),
                rel_thresh_scalar: MxArray::scalar_float(config.rel_l2_clip_threshold)
                    .expect("rel"),
                one_scalar: MxArray::scalar_float(1.0).expect("one"),
            };
            self_attn.try_fuse_projections().expect("fuse proj");

            let router_weight = det_f32(s + 30, &[num_experts as i64, d as i64], 0.1, 0.0);
            let router_bias = Some(det_f32(s + 31, &[num_experts as i64], 0.05, 0.0));
            let gate_up_w = det_bf16(
                s + 32,
                &[num_experts as i64, (2 * moe_inter) as i64, d as i64],
                0.05,
                0.0,
            );
            let down_w = if force_lm_token.is_some() {
                MxArray::zeros(
                    &[num_experts as i64, d as i64, moe_inter as i64],
                    Some(crate::array::DType::BFloat16),
                )
                .expect("zero down_w")
            } else {
                det_bf16(
                    s + 33,
                    &[num_experts as i64, d as i64, moe_inter as i64],
                    0.05,
                    0.0,
                )
            };
            let mlp_post_conv = det_f32(s + 34, &[d as i64, 4], 0.2, 0.25);
            let moe = Inkling2MoE::new(
                num_experts,
                top_k,
                moe_inter,
                config.route_scale,
                config.mlp_gate_softcap,
                config.mlp_up_softcap,
                config.gate_up_interleaved,
                router_weight,
                router_bias,
                ExpertSwitchProj::Dense(gate_up_w),
                ExpertSwitchProj::Dense(down_w),
                mlp_post_conv,
            )
            .expect("Inkling2MoE::new");

            layers.push(Inkling2PhysicalLayer {
                phys_idx: phys,
                is_local,
                rms_norm_eps: config.rms_norm_eps as f32,
                attn_res_query,
                attn_res_query_t,
                ffn_res_query,
                ffn_res_query_t,
                attn_inp_norm,
                ffn_norm,
                self_attn,
                moe,
                loop_ctrl: None,
            });
        }

        let draft_target = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: vocab as i32,
            hidden_size: d as i32,
            num_layers: 4,
            num_heads: n_heads as i32,
            num_kv_heads: n_kv as i32,
            intermediate_size: 512,
            rms_norm_eps: 1e-6,
            head_dim: head_dim as i32,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: max_model_len.max(256) as i32,
            pad_token_id: 0,
            eos_token_id: 2,
            bos_token_id: 1,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        let mut draft = tiny_dflash2_model_with_block(&draft_target, DFLASH2_DRAFT_PROPOSALS)
            .expect("tiny DFlash2 draft");
        draft.config.sliding_window = draft_sliding_window;

        let mut inner = Inkling2Inner {
            config,
            embed_tokens,
            embed_norm,
            layers,
            output_res_query,
            output_res_query_t,
            output_norm,
            lm_head,
            lm_head_bf16_unpadded,
            vision_encoder: None,
            tokenizer: Some(Arc::new(build_synthetic_inkling2_tokenizer())),
            dspark: None,
            dflash2: Some(draft),
            dflash2_identity: None,
            dspark_turn_contexts: HashMap::new(),
            cuda_dflash2_ctx: None,
            cuda_verify_budget: crate::models::qwen3_5::verify_tree::VerifyBudget::new(),
            cuda_lookup_acceptance: crate::models::qwen3_5::verify_tree::LookupAcceptance::new(),
            cuda_dspark_ctx: None,
            scheduled_dspark: Inkling2ScheduledDsparkStates::default(),
            paged: None,
            flat_cache: None,
            cuda_cache: None,
            cuda_kv_format: crate::models::inkling2::cuda_kv::Inkling2CudaKvFormat::Bf16,
            cached_token_history: Vec::new(),
            cached_image_key: None,
            turn_cancel: None,
            model_id: next_inkling2_model_id(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            cache_recency: Arc::new(CacheRecency::new()),
            decode_share: default_decode_share(),
            max_context: None,
            activations: Activations::Auto,
            disk_options: DiskTierOptions::default(),
            prefill_runs: HashMap::new(),
        };
        inner
            .enable_paged(Inkling2PagedConfig {
                kv_format: default_inkling2_kv_format(),
                block_size: 32,
                max_model_len,
                max_chunk: 32,
                max_concurrent_sequences,
                gpu_memory_mb: None,
            })
            .expect("enable_paged");
        inner
    }
}
