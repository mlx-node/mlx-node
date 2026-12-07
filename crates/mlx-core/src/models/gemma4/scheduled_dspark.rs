//! Request-owned DSpark context with cycle-atomic, packed target verification.

use super::dspark::{DsparkContextCache, DsparkTap};
use super::dspark_decode::{
    Gemma4DsparkState, Gemma4DsparkStepper, dspark_confidence_threshold_from_env,
};
use super::model::{Gemma4Inner, Gemma4SpecPagedCache};
use crate::array::MxArray;
use crate::engine::backend::{DsparkProposal, DsparkStepper};
use crate::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};
use crate::engine::params::ChatParams;
use crate::engine::scheduled_verify::{ScheduledDraftVerify, ScheduledVerifyBatch};
use crate::transformer::paged_kv_cache_adapter::PagedRaggedRow;
use napi::bindgen_prelude::{Error, Result};

pub type Gemma4ScheduledVerify = ScheduledVerifyBatch;

impl Gemma4Inner {
    pub fn begin_scheduled_dspark(&mut self, seq_id: u32, position: u32) -> Result<bool> {
        if self.scheduled_dspark_verify.is_some() {
            return Err(Error::from_reason(
                "cannot seed DSpark during an open verify batch",
            ));
        }
        self.scheduled_verification_budget.clear();
        // Reused target KV does not restore the tapped hidden history that
        // seeds DSpark context. Keep that prefix and let the scheduler use AR.
        if position != 0 {
            self.scheduled_dspark_states.remove(&seq_id);
            return Ok(false);
        }
        let draft = self
            .dspark_draft()
            .ok_or_else(|| Error::from_reason("no DSpark draft loaded"))?;
        let state = Gemma4DsparkState {
            seq_id,
            ctx: DsparkContextCache::new(draft.num_layers()),
            next_pos: 0,
            ar_fallback: false,
            layer_ids: draft
                .config
                .target_layer_ids
                .iter()
                .map(|&id| id as usize)
                .collect(),
            layer_kinds: self.compute_layer_kinds()?,
            confidence_threshold: dspark_confidence_threshold_from_env(),
            adaptive_verification: false,
            open_cycle: None,
            tapped: None,
            ar_probe_pending: false,
        };
        self.scheduled_dspark_states.insert(seq_id, state);
        Ok(true)
    }

    /// The owned state is removed during the borrow and returned only on
    /// success. A failed context mutation cannot be reused by a later cycle.
    fn with_scheduled_dspark<T>(
        &mut self,
        seq_id: u32,
        run: impl FnOnce(&mut Gemma4DsparkStepper<'_>) -> Result<T>,
    ) -> Result<T> {
        let state = self
            .scheduled_dspark_states
            .remove(&seq_id)
            .ok_or_else(|| {
                Error::from_reason(format!("DSpark sequence {seq_id} has no draft context"))
            })?;
        let mut stepper = Gemma4DsparkStepper { inner: self, state };
        let result = run(&mut stepper);
        let state = stepper.state;
        if result.is_ok() {
            self.scheduled_dspark_states.insert(seq_id, state);
        }
        result
    }

    pub fn propose_scheduled_dspark(
        &mut self,
        seq_id: u32,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<DsparkProposal> {
        self.with_scheduled_dspark(seq_id, |step| {
            step.set_adaptive_verification(confidence && step.supports_adaptive_verification());
            step.propose(anchor, max_drafts, params, rng)
        })
    }

    /// Collect only freshly computed target rows, including the last-token
    /// prefill split. A draft owner exists only when its context can be seeded
    /// from position zero; cached-prefix turns keep ordinary paged prefill.
    pub fn scheduled_dspark_tap(&self, seq_id: u32) -> Option<Vec<usize>> {
        self.scheduled_dspark_states
            .get(&seq_id)
            .map(|s| s.layer_ids.clone())
    }

    pub fn append_scheduled_dspark_prefill(
        &mut self,
        seq_id: u32,
        position: u32,
        tap: DsparkTap<'_>,
        count: usize,
    ) -> Result<()> {
        self.with_scheduled_dspark(seq_id, |step| {
            if step.state.next_pos != position as i32 {
                return Err(Error::from_reason(
                    "scheduled DSpark prefill frontier mismatch",
                ));
            }
            step.append_tapped_prefix(&tap.captured, count, "scheduled prefill")
        })
    }

    pub fn verify_scheduled_dspark(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        self.verify_scheduled_rows(rows)
    }
    pub fn commit_scheduled_dspark(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_rows(rows)
    }
}

impl ScheduledDraftVerify for Gemma4Inner {
    type Cache<'a> = Gemma4SpecPagedCache<'a>;
    fn verify_cache(&mut self) -> Self::Cache<'_> {
        Gemma4SpecPagedCache::new(self)
    }
    fn take_verify_batch(&mut self) -> Option<ScheduledVerifyBatch> {
        self.scheduled_dspark_verify.take()
    }
    fn store_verify_batch(&mut self, batch: ScheduledVerifyBatch) {
        self.scheduled_dspark_verify = Some(batch);
    }
    fn validate_draft_owner(&self, row: &ScheduledVerifyRow) -> Result<()> {
        let state = self.scheduled_dspark_states.get(&row.seq_id);
        if row.speculative != state.is_some() {
            return Err(Error::from_reason(
                "scheduled verifier draft ownership mismatch",
            ));
        }
        if let Some(state) = state
            && (state.next_pos != row.first_position as i32 || state.open_cycle.is_some())
        {
            return Err(Error::from_reason(
                "scheduled verifier draft frontier mismatch",
            ));
        }
        Ok(())
    }
    fn run_packed_target(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let ids = self
            .dspark_draft()
            .ok_or_else(|| Error::from_reason("no DSpark draft loaded"))?
            .config
            .target_layer_ids
            .iter()
            .map(|&id| id as usize)
            .collect::<Vec<_>>();
        self.run_paged_ragged_verify(rows, &ids)
    }
    fn append_committed_taps(&mut self, seq_id: u32, taps: &[MxArray], keep: usize) -> Result<()> {
        self.with_scheduled_dspark(seq_id, |step| {
            step.append_tapped_prefix(taps, keep, "scheduled commit")
        })
    }
    fn discard_draft_owner(&mut self, seq_id: u32) {
        self.scheduled_verification_budget.clear();
        self.scheduled_dspark_states.remove(&seq_id);
    }
}
