//! Splash `MemoryGovernor` ledger integration, KV pool extent shrink, SSD-backed
//! state offload, and memory/state telemetry for Mistral 5 / NemoChonk.
//!
//! Aligns NemoChonk with `qwen3_5` (`dflash2_turn.rs`) and `inkling2` (`scheduler.rs`):
//! - Family-prefixed unique model IDs (`0x0000_4E43_0000_0000 | seq`, within JS `Number.MAX_SAFE_INTEGER`).
//! - `NemoChonkAllocateUnits` for governor-mediated `allocate()` in `prime_prefix_state_for`.
//! - `TransientGovernorScope` so direct non-scheduled callers and tests never hit
//!   `Failure::OutsideScope` when `PagedKVCacheAdapter::set_admission` is active.
//! - Splash victim walk (`Extent`, `Checkpoints`, `DeadLeaves`, `Ordinary`, `StoreChain`,
//!   `InUse`) with `pending_verify` and `growth_hold` shrink guards and non-overcounted
//!   `freed_by_marks` in exact take order.
//! - `MemoryAccounts` and `DFlash2StateStatus` telemetry for the dashboard & governor.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::disk_tier::prefix_disk::PrefixReclaimOutcome;
use crate::disk_tier::state_disk::Tick;
use crate::disk_tier::store::EntryId;
use crate::engine::governor::allocate::UnitSources;
use crate::engine::governor::governor::{
    ClaimHandle, ClaimRef, DFlash2StateStatus, Governor, MemoryAccounts, Scope, whole_turn_spec,
};
use crate::engine::governor::ledger::{
    CertainReuse, ClaimSpec, FreeOutcome, Reserves, Stage, Taken as LedgerTaken, UnitKey, UnitRuns,
    Victim, VictimQuery, VictimSource, WantedChains,
};
use crate::engine::hybrid_scheduler::HybridSchedulerBackend;
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};

use super::model::NemoChonkInner;

/// Family prefix (`"NC"` = `0x4E43`, placed in bits 32..48) so every NemoChonk
/// governor `model_id` fits strictly inside JS `Number.MAX_SAFE_INTEGER`
/// (`(1 << 53) - 1`) while staying disjoint from other families' IDs.
const NEMOCHONK_MODEL_ID_PREFIX: u64 = 0x0000_4E43_0000_0000;

/// Unique family-prefixed model ID generator for NemoChonk (`"NC"` = `0x4E43`).
static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);

/// Allocate the next unique governor `model_id` for a paged NemoChonk load.
pub(crate) fn next_nemochonk_model_id() -> u64 {
    let seq = NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed) & 0xFFFF_FFFF;
    NEMOCHONK_MODEL_ID_PREFIX | seq
}

/// Lifetime publication/eviction counters for `NemoChonkInner::dflash2_state_status`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NemoChonkStateCounters {
    pub checkpoint_publications: u64,
    pub replay_state_publications: u64,
    pub deduplicated_state_publications: u64,
    pub checkpoint_evictions: u64,
    pub evictions: u64,
    pub offloads: u64,
    pub offload_failures: u64,
    pub invalidations: u64,
    pub disk_promotions: u64,
}

/// RAII guard that opens a transient `whole_turn_spec(0)` Governor `Scope` when
/// `NemoChonkInner` is registered with the Governor and no thread-local `Scope`
/// is already active (e.g. direct `NemoChonkInner` test calls or non-scheduled
/// `PagedBackend` / `MtpStepper` paths).
///
/// Field drop order is significant: `_scope` drops FIRST (exiting the thread-local
/// scope), then `_handle` drops SECOND (closing the claim on the ledger).
pub(crate) struct TransientGovernorScope {
    _scope: Option<Scope>,
    _handle: Option<ClaimHandle<'static>>,
}

/// Governor [`UnitSources`] / [`VictimSource`] adapter over [`NemoChonkInner`]
/// used during `governor::allocate()` inside `prime_prefix_state_for`.
///
/// Merges idle named owners (excluding `claimant`, reserved `seq_id = 0`, and
/// any active scheduled or open turns) with [`NemoChonkInner::nemochonk_victim_units`]
/// while explicitly protecting `protected_store` (the state being restored).
pub(crate) struct NemoChonkAllocateUnits<'a> {
    pub inner: &'a mut NemoChonkInner,
    pub claimant: SeqId,
    pub kept: &'a [u32],
    pub protected_store: Option<EntryId>,
}

impl NemoChonkAllocateUnits<'_> {
    fn idle_owner_units(&self, query: &VictimQuery) -> Vec<Victim> {
        let Some(adapter) = self.inner.paged_adapter.as_ref() else {
            return Vec::new();
        };
        let host_refused = query.need.host_refused;
        let pages_only = host_refused && query.need.pages > 0;
        let mut owners: Vec<SeqId> = adapter
            .live_seq_ids()
            .into_iter()
            .filter(|&seq| {
                seq != self.claimant
                    && seq != 0
                    && !self.inner.active_scheduled_seqs.contains(&seq)
                    && !self.inner.open_turns.contains(&seq)
            })
            .collect();
        if owners.is_empty() {
            return Vec::new();
        }
        if query.rights.certain_reuse != CertainReuse::All {
            let wanted = self.inner.effective_wanted_chains();
            owners.retain(|&seq_id| {
                !adapter
                    .request_tokens_for(seq_id)
                    .is_some_and(|toks| wanted.keeps(toks))
            });
        }
        let freed = if query.need.pages > 0 {
            adapter.releasable_blocks_of(&owners)
        } else {
            HashSet::new()
        };
        let mut units: Vec<Victim> = owners
            .into_iter()
            .map(|seq_id| {
                let pages = adapter.block_table_for(seq_id).map_or(0, |table| {
                    table
                        .blocks()
                        .iter()
                        .filter(|block| freed.contains(&block.block_id))
                        .count() as u32
                });
                let bytes = if pages_only || !self.inner.seq_recurrent.contains_key(&seq_id) {
                    0
                } else {
                    self.inner.recurrent_state_bytes()
                };
                let stamp = adapter.turn_end_stamp(seq_id).unwrap_or(0);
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

impl VictimSource for NemoChonkAllocateUnits<'_> {
    fn units(&self, query: &VictimQuery) -> Vec<Victim> {
        let owners = self.idle_owner_units(query);
        let mut units = self
            .inner
            .nemochonk_victim_units(query, self.kept)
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
            let can_release = owner_seq != self.claimant
                && owner_seq != 0
                && !self.inner.active_scheduled_seqs.contains(&owner_seq)
                && !self.inner.open_turns.contains(&owner_seq);
            if !can_release {
                return LedgerTaken::default();
            }
            let active_before = crate::array::memory::active_memory_bytes();
            let takeable_before = self
                .inner
                .paged_adapter
                .as_ref()
                .map_or(0, PagedKVCacheAdapter::takeable_blocks);
            let _ = self.inner.release_scheduled_cache(owner_seq);
            self.inner.sync_state_marks_impl();
            self.inner.active_paged_seq = self.claimant;
            if let Some(adapter) = self.inner.paged_adapter.as_mut()
                && adapter.live_seq_ids().contains(&self.claimant)
            {
                let _ = adapter.activate_request(self.claimant);
            }
            let now_bytes =
                active_before.saturating_sub(crate::array::memory::active_memory_bytes());
            let pages = self
                .inner
                .paged_adapter
                .as_ref()
                .map_or(0, PagedKVCacheAdapter::takeable_blocks)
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
        self.inner.nemochonk_take_victim(query, victim, self.kept)
    }
}

impl UnitSources for NemoChonkAllocateUnits<'_> {
    fn sources(&mut self) -> Vec<&mut dyn VictimSource> {
        vec![self]
    }

    fn poll_landings(&mut self) {
        let _ = self.inner.tick_state_disk_with_defer(Tick::Poll, false);
    }
}

impl NemoChonkInner {
    /// Active thread-scoped Governor claim when this model is registered with
    /// the Governor and a `Scope` is already open on the current thread.
    pub(crate) fn active_governor_claim(
        &self,
    ) -> Option<(&'static Governor, ClaimRef<'static>, ClaimSpec)> {
        let guard = self.memory_registration.as_ref()?;
        let gov = guard.governor();
        let id = gov.scope_claim()?;
        let spec = gov.spec(id)?;
        Some((gov, ClaimRef { governor: gov, id }, spec))
    }

    /// Enter a transient Governor `Scope` if this model is registered and no
    /// `Scope` is currently open on this thread. Prevents `Failure::OutsideScope`
    /// on direct/exclusive/test calls that invoke `reserve_rows_for`,
    /// `record_tokens_*`, or `prepare_turn_*`.
    pub(crate) fn ensure_governor_scope(&self) -> TransientGovernorScope {
        let Some(guard) = self.memory_registration.as_ref() else {
            return TransientGovernorScope {
                _scope: None,
                _handle: None,
            };
        };
        let gov = guard.governor();
        if gov.scope_claim().is_some() {
            return TransientGovernorScope {
                _scope: None,
                _handle: None,
            };
        }
        let handle = gov.open(whole_turn_spec(0), guard.model_id());
        let scope = Scope::enter(handle.claim());
        TransientGovernorScope {
            _scope: Some(scope),
            _handle: Some(handle),
        }
    }

    /// Update queued prompts whose prefix chains must be protected from
    /// non-`CertainReuse::All` eviction (mirrors `Governor::set_wanted_chains`).
    pub fn set_wanted_chains(&mut self, chains: WantedChains) {
        if let Some(guard) = self.memory_registration.as_ref() {
            guard
                .governor()
                .set_wanted_chains(guard.model_id(), chains.clone());
        }
        self.wanted_chains = chains;
    }

    /// Effective queued-prompt chains protected during victim listing and
    /// cached-extent release.
    pub(crate) fn effective_wanted_chains(&self) -> Arc<WantedChains> {
        if let Some(guard) = self.memory_registration.as_ref() {
            guard.governor().wanted_chains(guard.model_id())
        } else {
            Arc::new(self.wanted_chains.clone())
        }
    }

    /// Synchronize the paged adapter's prefix-cache state marks with
    /// `self.states.marks()`. Must be called after every mutation of `self.states`.
    pub(crate) fn sync_state_marks_impl(&mut self) {
        if let Some(adapter) = self.paged_adapter.as_mut() {
            adapter.set_state_marks(self.states.marks());
        }
    }

    /// Track that active sequence `seq_id` restored from state block `mark`
    /// (`HybridStateStore::use_state`), ending any prior mark held by `seq_id`.
    pub(crate) fn set_seq_used_state(&mut self, seq_id: SeqId, mark: u64) {
        if let Some(prev) = self.seq_used_state_block.insert(seq_id, mark) {
            if prev == mark {
                return;
            }
            self.states.end_use(prev);
        }
        self.states.use_state(mark);
    }

    /// Release any `use_state` mark currently held by `seq_id`.
    pub(crate) fn end_seq_used_state(&mut self, seq_id: SeqId) {
        if let Some(mark) = self.seq_used_state_block.remove(&seq_id) {
            self.states.end_use(mark);
        }
    }

    /// Release all per-sequence `use_state` marks (used during full cache reset).
    pub(crate) fn clear_all_seq_used_states(&mut self) {
        let marks: Vec<u64> = self
            .seq_used_state_block
            .drain()
            .map(|(_, mark)| mark)
            .collect();
        for mark in marks {
            self.states.end_use(mark);
        }
    }

    /// Publish updated `landing_pages` to the Governor (whenever changed) and
    /// signal resource progress when any SSD write or chain landed.
    pub(crate) fn publish_disk_progress_to_governor(&mut self, progressed: bool) {
        let Some(guard) = self.memory_registration.as_ref() else {
            return;
        };
        let gov = guard.governor();
        let model_id = guard.model_id();
        let pages = match (self.disk.as_ref(), self.paged_adapter.as_ref()) {
            (Some(disk), Some(adapter)) => disk.landing_pages(&self.states, adapter),
            _ => 0,
        };
        if std::mem::replace(&mut self.published_landing_pages, pages) != pages {
            gov.publish_landing_pages(model_id, pages);
        }
        if progressed {
            gov.signal_progress(model_id);
        }
    }

    fn nemochonk_kept_lookups<'a>(
        kept: &'a [u32],
        wanted: &'a WantedChains,
        reuse: CertainReuse,
    ) -> Vec<&'a [u32]> {
        let mut lookups = Vec::new();
        let kept_prefix = &kept[..kept.len().saturating_sub(1)];
        if !kept_prefix.is_empty() {
            lookups.push(kept_prefix);
        }
        if reuse != CertainReuse::All {
            lookups.extend(wanted.lookups().filter(|lookup| !lookup.is_empty()));
        }
        lookups
    }

    /// Splash victim walk (`UnitRuns`) over NemoChonk's KV pool extents, dead
    /// KV leaves, and `HybridStateStore` entries.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn nemochonk_victim_units(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
        self.nemochonk_victim_units_inner(query, kept)
    }

    /// Splash victim walk (`UnitRuns`) over NemoChonk's KV pool extents, dead
    /// KV leaves, and `HybridStateStore` entries.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn nemochonk_victim_units(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
        self.nemochonk_victim_units_inner(query, kept)
    }

    fn nemochonk_victim_units_inner(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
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
        let Some(adapter) = self.paged_adapter.as_ref() else {
            return runs;
        };
        let host_refused = query.need.host_refused;
        let pages_only = host_refused && query.need.pages > 0;
        let states_only = host_refused && query.need.pages == 0;
        let keep_one = query.rights.reserves == Reserves::None;
        let wanted = self.effective_wanted_chains();

        // 1. Freeable pool extents & dead KV leaves: byte-only claims only, and
        //    strictly blocked while `pending_verify` is non-empty or `growth_hold`
        //    is active.
        let mut extent = None;
        let mut dead_leaves = None;
        let no_extents = host_refused
            || query.need.bytes == 0
            || query.need.pages > 0
            || self.has_pending_verify()
            || adapter.growth_hold();
        if !no_extents {
            let free_bytes = adapter.free_extent_bytes(keep_one);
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
            let lookups = Self::nemochonk_kept_lookups(kept, &wanted, query.rights.certain_reuse);
            let cached_bytes = adapter.cached_extent_bytes(keep_one, &lookups);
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

        // 2. Stored hybrid GDP recurrent states.
        let store = &self.states;
        let disk_opt = self.disk.as_ref();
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
                    let durable = !c.chain_owed
                        && disk_opt.is_some_and(|d| {
                            d.is_chain_on_ssd(c.key, entry.tokens(), entry.salt(), entry.depth())
                        });
                    if durable || !disk_writable || entry.checkpoint() {
                        (Write::None, entry.state_bytes(), true)
                    } else {
                        (Write::ChainOwedRam, entry.state_bytes(), true)
                    }
                }
                (Some(_), Some(_)) => (Write::InFlight, entry.state_bytes(), false),
                (Some(_), None)
                    if disk_opt.is_some_and(|d| d.reclaim_writes(store, entry.id())) =>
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
                        Write::Chain | Write::UnwritableChain => false,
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

        // Order units in Splash's phase order (`Extent -> Checkpoints/UnwritableChain
        // -> DeadLeaves -> Ordinary -> Chain -> InUse(0..3)`), then stable-sort into
        // exact take order `(stage, later)` BEFORE computing non-overcounted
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
        listed.extend(
            states
                .iter()
                .filter(|s| s.phase == Phase::Merged)
                .map(|s| (s.unit.clone(), s.mark, Phase::Merged)),
        );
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
            for (idx, pages) in marked.into_iter().zip(adapter.freed_by_marks(&marks)) {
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

    /// Take one Splash victim unit (`Extent`, `DeadLeaves`, `Store`, or `StoreChain`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn nemochonk_take_victim(
        &mut self,
        query: &VictimQuery,
        victim: &Victim,
        kept: &[u32],
    ) -> LedgerTaken {
        self.nemochonk_take_victim_inner(query, victim, kept)
    }

    /// Take one Splash victim unit (`Extent`, `DeadLeaves`, `Store`, or `StoreChain`).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn nemochonk_take_victim(
        &mut self,
        query: &VictimQuery,
        victim: &Victim,
        kept: &[u32],
    ) -> LedgerTaken {
        self.nemochonk_take_victim_inner(query, victim, kept)
    }

    fn nemochonk_take_victim_inner(
        &mut self,
        query: &VictimQuery,
        victim: &Victim,
        kept: &[u32],
    ) -> LedgerTaken {
        let wanted = self.effective_wanted_chains();
        let keep_one = query.rights.reserves == Reserves::None;
        match victim.key {
            UnitKey::Extent => {
                if query.need.pages > 0 || self.has_pending_verify() {
                    return LedgerTaken::default();
                }
                let Some(adapter) = self.paged_adapter.as_mut() else {
                    return LedgerTaken::default();
                };
                if adapter.growth_hold() {
                    return LedgerTaken::default();
                }
                let pool_bytes = adapter.release_free_extents(victim.bytes, keep_one);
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
                if query.need.pages > 0 || self.has_pending_verify() {
                    return LedgerTaken::default();
                }
                let Some(adapter) = self.paged_adapter.as_mut() else {
                    return LedgerTaken::default();
                };
                if adapter.growth_hold() {
                    return LedgerTaken::default();
                }
                let lookups =
                    Self::nemochonk_kept_lookups(kept, &wanted, query.rights.certain_reuse);
                let pool_bytes = adapter.release_cached_extent(keep_one, &lookups);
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
                if self.paged_adapter.is_none() {
                    return LedgerTaken::default();
                }
                let active_before = crate::array::memory::active_memory_bytes();
                let takeable_before = self
                    .paged_adapter
                    .as_ref()
                    .map_or(0, PagedKVCacheAdapter::takeable_blocks);
                let (had_ram, checkpoint, had_disk_before) = match self.states.get(id) {
                    Some(entry) => (
                        entry.ram().is_some(),
                        entry.checkpoint(),
                        entry.disk().is_some(),
                    ),
                    None => return LedgerTaken::default(),
                };
                let outcome = match (self.disk.as_mut(), self.paged_adapter.as_mut()) {
                    (Some(disk), Some(adapter)) => disk.reclaim_entry(
                        &mut self.states,
                        adapter,
                        id,
                        query.rights.waits_for_writes,
                        query.need.pages > 0,
                    ),
                    (None, Some(_)) => {
                        if had_ram {
                            let _ = self.states.remove(id);
                            PrefixReclaimOutcome::Erased
                        } else {
                            PrefixReclaimOutcome::Nothing
                        }
                    }
                    _ => PrefixReclaimOutcome::Nothing,
                };
                let started_offload = !had_disk_before
                    && self
                        .states
                        .get(id)
                        .and_then(|e| e.disk())
                        .is_some_and(|c| !c.landed);
                if started_offload {
                    self.state_counters.offloads = self.state_counters.offloads.saturating_add(1);
                }
                self.sync_state_marks_impl();
                self.publish_disk_progress_to_governor(false);
                match outcome {
                    PrefixReclaimOutcome::RamDropped
                    | PrefixReclaimOutcome::Spilled
                    | PrefixReclaimOutcome::Erased => {
                        if outcome == PrefixReclaimOutcome::Erased {
                            if checkpoint {
                                self.state_counters.checkpoint_evictions =
                                    self.state_counters.checkpoint_evictions.saturating_add(1);
                            } else {
                                self.state_counters.evictions =
                                    self.state_counters.evictions.saturating_add(1);
                            }
                        }
                        let now_bytes = active_before
                            .saturating_sub(crate::array::memory::active_memory_bytes());
                        let pages = self
                            .paged_adapter
                            .as_ref()
                            .map_or(0, PagedKVCacheAdapter::takeable_blocks)
                            .saturating_sub(takeable_before);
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
                    PrefixReclaimOutcome::Pending => LedgerTaken {
                        outcome: FreeOutcome::Pending,
                        now_bytes: 0,
                        later_bytes: 0,
                        pages: 0,
                    },
                    PrefixReclaimOutcome::Nothing => LedgerTaken::default(),
                }
            }
            UnitKey::StoreChain(id) => {
                if self.paged_adapter.is_none() {
                    return LedgerTaken::default();
                }
                let takeable_before = self
                    .paged_adapter
                    .as_ref()
                    .map_or(0, PagedKVCacheAdapter::takeable_blocks);
                let outcome = match (self.disk.as_mut(), self.paged_adapter.as_mut()) {
                    (Some(disk), Some(adapter)) => disk.reclaim_entry(
                        &mut self.states,
                        adapter,
                        id,
                        query.rights.waits_for_writes,
                        true,
                    ),
                    (None, Some(_)) => {
                        if self.states.remove(id) {
                            PrefixReclaimOutcome::Erased
                        } else {
                            PrefixReclaimOutcome::Nothing
                        }
                    }
                    _ => PrefixReclaimOutcome::Nothing,
                };
                self.sync_state_marks_impl();
                self.publish_disk_progress_to_governor(false);
                let pages = self
                    .paged_adapter
                    .as_ref()
                    .map_or(0, PagedKVCacheAdapter::takeable_blocks)
                    .saturating_sub(takeable_before);
                match outcome {
                    PrefixReclaimOutcome::Pending => LedgerTaken {
                        outcome: if pages > 0 {
                            FreeOutcome::Met
                        } else {
                            FreeOutcome::Pending
                        },
                        now_bytes: 0,
                        later_bytes: 0,
                        pages,
                    },
                    PrefixReclaimOutcome::RamDropped
                    | PrefixReclaimOutcome::Spilled
                    | PrefixReclaimOutcome::Erased => LedgerTaken {
                        outcome: if pages > 0 {
                            FreeOutcome::Met
                        } else {
                            FreeOutcome::Short
                        },
                        now_bytes: 0,
                        later_bytes: 0,
                        pages,
                    },
                    PrefixReclaimOutcome::Nothing => LedgerTaken::default(),
                }
            }
            _ => LedgerTaken::default(),
        }
    }

    /// Governor `MemoryAccounts` snapshot: resident KV pool bytes (including
    /// CUDA VMM 2 MiB physical rounding) + parked/live GDP recurrent & MTP
    /// states (embeddings = 0).
    pub(crate) fn nemochonk_memory_accounts(&self) -> Option<MemoryAccounts> {
        let kv = if let Some(adapter) = self.paged_adapter.as_ref() {
            adapter.pool_resident_bytes()
        } else {
            self.ssd_kv.as_ref()?.allocated_bytes()
        };
        let recurrent_unit = self.recurrent_state_bytes();
        let mtp_per_tok = self.mtp_bytes_per_token();
        let seed_hidden_bytes = (self.weights.config.dim as u64).saturating_mul(2);
        let mtp_bytes: u64 = self
            .seq_mtp
            .values()
            .map(|lane| {
                mtp_per_tok
                    .saturating_mul(lane.mtp_state.committed_len() as u64)
                    .saturating_add(if lane.seed_hidden.is_some() {
                        seed_hidden_bytes
                    } else {
                        0
                    })
                    .saturating_add(lane.lookup_index.heap_bytes())
                    .saturating_add(
                        lane.decoded_text_mirror
                            .as_ref()
                            .map_or(0, |(_, s)| s.capacity() as u64),
                    )
            })
            .fold(0u64, u64::saturating_add);
        let candidate_bytes =
            recurrent_unit.saturating_mul(self.seq_boundary_candidate.len() as u64);
        let pending_pub_bytes =
            recurrent_unit.saturating_mul(self.pending_prefill_publish_count() as u64);
        let states = self
            .states
            .bytes()
            .state_bytes
            .saturating_add(self.scheduled_recurrent_bytes())
            .saturating_add(mtp_bytes)
            .saturating_add(candidate_bytes)
            .saturating_add(pending_pub_bytes);
        Some(MemoryAccounts {
            kv,
            states,
            embeddings: 0,
        })
    }

    /// Governor `DFlash2StateStatus` snapshot for dashboard & telemetry reporting.
    pub(crate) fn nemochonk_state_status(&self) -> Option<DFlash2StateStatus> {
        self.paged_adapter.as_ref()?;
        let c = self.state_counters;
        let mut status = DFlash2StateStatus {
            checkpoint_publications: c.checkpoint_publications,
            replay_state_publications: c.replay_state_publications,
            deduplicated_state_publications: c.deduplicated_state_publications,
            checkpoint_evictions: c.checkpoint_evictions,
            evictions: c.evictions,
            offloads: c.offloads,
            offload_failures: c.offload_failures,
            invalidations: c.invalidations,
            disk_promotions: c.disk_promotions,
            ..Default::default()
        };
        if let Some(disk) = self.disk.as_ref() {
            status.disk = disk.disk_status();
        }
        for entry in self.states.entries() {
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
            if self.states.in_use(entry.mark()) {
                status.in_use += 1;
            }
        }
        Some(status)
    }
}

#[cfg(test)]
mod tests {
    use super::next_nemochonk_model_id;
    use crate::models::nemochonk::model::{
        clamp_initial_blocks_for_zero_copy_cuda_vmm, effective_vmm_growth_max_step_blocks,
        mtp_bytes_per_token_for_dims,
    };

    #[test]
    fn nemochonk_model_ids_fit_js_max_safe_integer_and_are_distinct_as_f64() {
        const MAX_SAFE_INTEGER: u64 = (1u64 << 53) - 1;
        let id1 = next_nemochonk_model_id();
        let id2 = next_nemochonk_model_id();

        assert_ne!(id1, id2);
        assert_eq!(id1 >> 32, 0x4E43);
        assert_eq!(id2 >> 32, 0x4E43);
        assert!(
            id1 <= MAX_SAFE_INTEGER,
            "id1={id1} exceeds Number.MAX_SAFE_INTEGER ({MAX_SAFE_INTEGER})"
        );
        assert!(
            id2 <= MAX_SAFE_INTEGER,
            "id2={id2} exceeds Number.MAX_SAFE_INTEGER ({MAX_SAFE_INTEGER})"
        );
        assert_eq!((id1 as f64) as u64, id1);
        assert_eq!((id2 as f64) as u64, id2);
        assert_ne!(
            id1 as f64, id2 as f64,
            "consecutive NemoChonk governor model IDs must remain distinct in JS f64"
        );
    }

    #[test]
    fn zero_copy_cuda_vmm_presizes_initial_blocks_by_headroom_and_stays_lean_on_tight_hosts() {
        const GIB: u64 = 1u64 << 30;
        const BPB: u64 = 413_696; // ~404 KiB/block (NemoChonk INT8/FP8 32-tok page)

        // Abundant headroom (>= 16 GiB, e.g. 46 GiB free after weights): targets 4 GiB upfront
        // (aligned down to 256-block VMM granularity).
        let abundant =
            clamp_initial_blocks_for_zero_copy_cuda_vmm(8192, 256, 65536, BPB, 46 * GIB, true);
        assert_eq!(abundant, (((4 * GIB) / BPB) as u32) & !255u32);
        assert!((257..=65536).contains(&abundant));

        // Mid headroom (10 GiB -> 2 GiB target, <= 10/4 = 2.5 GiB).
        let mid_10g =
            clamp_initial_blocks_for_zero_copy_cuda_vmm(8192, 256, 65536, BPB, 10 * GIB, true);
        assert_eq!(mid_10g, (((2 * GIB) / BPB) as u32) & !255u32);

        // Moderate headroom (6 GiB -> 1 GiB target, <= 6/4 = 1.5 GiB).
        let mid_6g =
            clamp_initial_blocks_for_zero_copy_cuda_vmm(8192, 256, 65536, BPB, 6 * GIB, true);
        assert_eq!(mid_6g, ((GIB / BPB) as u32) & !255u32);

        // Tight headroom (< 4 GiB): stays lean at runway_blocks.
        assert_eq!(
            clamp_initial_blocks_for_zero_copy_cuda_vmm(8192, 512, 65536, BPB, 3 * GIB, true),
            512
        );

        // Metal / non-VMM preserves scaled initial_blocks.
        assert_eq!(
            clamp_initial_blocks_for_zero_copy_cuda_vmm(8192, 512, 65536, BPB, 46 * GIB, false),
            8192
        );

        // Respects max_blocks ceiling and >= 1 floor in both modes.
        assert_eq!(
            clamp_initial_blocks_for_zero_copy_cuda_vmm(8192, 512, 256, BPB, 46 * GIB, true),
            256
        );
        assert_eq!(
            clamp_initial_blocks_for_zero_copy_cuda_vmm(8192, 512, 256, BPB, 46 * GIB, false),
            256
        );
        assert_eq!(
            clamp_initial_blocks_for_zero_copy_cuda_vmm(0, 0, 128, BPB, 0, true),
            1
        );
        assert_eq!(
            clamp_initial_blocks_for_zero_copy_cuda_vmm(128, 512, 1024, BPB, 0, false),
            512
        );
    }

    #[test]
    fn windows_vmm_growth_max_step_caps_at_512_mib_while_non_windows_keeps_16x() {
        const MIB: u64 = 1u64 << 20;
        const BPB: u64 = 413_696; // ~404 KiB/block
        let extent_blocks: u32 = 324; // ~128 MiB extent
        let max_blocks: u32 = 65_536; // ~25.8 GiB pool

        let win_step =
            effective_vmm_growth_max_step_blocks(extent_blocks, max_blocks, BPB, true, true);
        let expected_cap = ((512 * MIB) / BPB) as u32;
        assert_eq!(win_step, expected_cap);
        assert!(u64::from(win_step) * BPB <= 512 * MIB);
        assert!(win_step >= extent_blocks);

        // Even when extent_blocks itself exceeds 512 MiB, floor stays at extent_blocks.
        let huge_extent = 2048u32;
        let win_huge =
            effective_vmm_growth_max_step_blocks(huge_extent, max_blocks, BPB, true, true);
        assert_eq!(win_huge, huge_extent);

        // Non-Windows preserves the >= 16 * extent_blocks zero-copy boost.
        let non_win_step =
            effective_vmm_growth_max_step_blocks(extent_blocks, max_blocks, BPB, true, false);
        assert!(non_win_step >= extent_blocks * 16);
    }

    #[test]
    fn mtp_bytes_per_token_matches_bf16_and_fp8_indexer_layouts() {
        // BF16 KV (256 * 2 * 2 = 1024) + FP8 E4M3FN+UE8M0 indexer (128 + 1 = 129) = 1153 B/tok.
        assert_eq!(mtp_bytes_per_token_for_dims(256, 128, true), 1153);
        // BF16 KV (1024) + BF16 indexer (128 * 2 = 256) = 1280 B/tok.
        assert_eq!(mtp_bytes_per_token_for_dims(256, 128, false), 1280);
    }
}
