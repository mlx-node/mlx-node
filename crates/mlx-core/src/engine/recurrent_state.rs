//! Request-owned recurrent state for hybrid continuous batching.
//!
//! Unlike attention K/V, a GDN/Mamba state or a rotating-window snapshot is
//! one constant-size unit per live request.  Keeping those units in a table
//! keyed by scheduler sequence prevents the model's historical singleton
//! cache from leaking between interleaved rows. Durable prefix checkpoints are
//! owned by each family's sidecar codec rather than duplicated in this table.

use std::collections::BTreeMap;

use crate::transformer::paged_kv_cache_adapter::SeqId;

/// Most live recurrent units, and so decode lanes, a hybrid load holds.
/// The load's memory plan grants 1 to this many from the device's memory.
pub const HYBRID_LIVE_STATE_UNITS: usize = 8;

struct LiveState<S> {
    bytes: u64,
    state: S,
}

/// Bounded request-owned recurrent state.
pub struct RecurrentStateTable<S> {
    live: BTreeMap<SeqId, LiveState<S>>,
    max_live_units: usize,
}

impl<S> RecurrentStateTable<S> {
    pub fn new(max_live_units: usize) -> Self {
        Self {
            live: BTreeMap::new(),
            max_live_units: max_live_units.max(1),
        }
    }

    pub fn max_live_units(&self) -> usize {
        self.max_live_units
    }

    /// Lowers or raises the cap; rows already live stay.
    pub fn set_max_live_units(&mut self, max_live_units: usize) {
        self.max_live_units = max_live_units.max(1);
    }

    pub fn live_len(&self) -> usize {
        self.live.len()
    }

    pub fn live_bytes(&self) -> u64 {
        self.live
            .values()
            .fold(0u64, |total, entry| total.saturating_add(entry.bytes))
    }

    pub fn contains_live(&self, seq_id: SeqId) -> bool {
        self.live.contains_key(&seq_id)
    }

    pub fn can_insert_live(&self, seq_id: SeqId) -> bool {
        self.contains_live(seq_id) || self.live.len() < self.max_live_units
    }

    pub fn insert_live(
        &mut self,
        seq_id: SeqId,
        bytes: u64,
        state: S,
    ) -> Result<Option<S>, String> {
        if bytes == 0 {
            return Err(format!(
                "sequence {seq_id}: recurrent-state reservation must be positive"
            ));
        }
        let replacing = self.live.contains_key(&seq_id);
        if !replacing && self.live.len() >= self.max_live_units {
            return Err(format!(
                "sequence {seq_id}: recurrent-state live-unit cap {} reached",
                self.max_live_units
            ));
        }
        Ok(self
            .live
            .insert(seq_id, LiveState { bytes, state })
            .map(|entry| entry.state))
    }

    pub fn live(&self, seq_id: SeqId) -> Option<&S> {
        self.live.get(&seq_id).map(|entry| &entry.state)
    }

    pub fn live_mut(&mut self, seq_id: SeqId) -> Option<&mut S> {
        self.live.get_mut(&seq_id).map(|entry| &mut entry.state)
    }

    pub fn take_live(&mut self, seq_id: SeqId) -> Option<S> {
        self.live.remove(&seq_id).map(|entry| entry.state)
    }

    pub fn remove_live(&mut self, seq_id: SeqId) -> bool {
        self.live.remove(&seq_id).is_some()
    }
}

/// A hybrid prefix is usable only through the deepest boundary every cache
/// group backs. Empty input means no reusable hybrid prefix.
pub fn reconcile_hybrid_prefix(group_hits: &[u32]) -> u32 {
    group_hits.iter().copied().min().unwrap_or(0)
}
