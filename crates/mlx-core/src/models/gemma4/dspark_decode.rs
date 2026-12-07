//! Gemma4 draft speculative-decode wiring: the family-side
//! [`DsparkStepper`]/[`DsparkBackend`] implementation the engine-owned
//! [`crate::engine::dspark_turn::run_dspark_turn`] loop drives.
//!
//! The two drafts run on DIFFERENT physical target caches. DSpark verifies a
//! block against the target's PAGED pools through
//! [`crate::engine::spec_paged::SpecPagedCache`], so its turns are driven by
//! [`crate::engine::dspark_turn::run_paged_dspark_turn`] and share the paged
//! epilogue. The assistant drafter's Q-only attention reads the target's flat
//! [`super::layer_cache::Gemma4LayerCache`] K/V arrays directly, which the
//! pools cannot hand it, so it keeps the flat whole-turn core
//! (`flat_draft_chat_turn`) — the only remaining caller of that path.
//!
//! Split of responsibilities:
//!   * the DSpark DRAFT model (5-layer cross-attending transformer, markov
//!     head, confidence head, context K/V cache) lives in [`super::dspark`];
//!     the assistant draft + its stepper live in [`super::assistant`] /
//!     [`super::assistant_decode`];
//!   * the TARGET-side primitives (hidden tap, verify forward, shared-slot
//!     mask) live in [`super::model`] / [`super::layer_cache`];
//!   * the model-agnostic propose → verify → accept → stop-clamp → commit
//!     loop lives in [`crate::engine::dspark_turn`];
//!   * THIS module glues them together for gemma4: the DSpark stepper, the
//!     variant dispatch ([`Gemma4DraftTurnState`] / [`Gemma4DraftStepper`] /
//!     `begin_dspark_decode`), and the flat whole-turn core.

use napi::bindgen_prelude::*;

use crate::array::MxArray;
use crate::engine::backend::{
    ChatBackend, DsparkBackend, DsparkProposal, DsparkStepper, DsparkVerifyOutput, ResetScope,
    TurnOutput, WholeTurnArgs,
};
use crate::engine::dspark_turn::{
    FlatDsparkBackend, FlatDsparkPrefix, PagedDsparkBackend, run_flat_dspark_turn,
};
use crate::engine::params::ChatParams;
use crate::engine::spec_paged::{SpecPagedCache, VerifyTicket};
use crate::models::forward::PREFILL_CANCELLED;
use crate::stream::{Stream, StreamContext};

use super::assistant_decode::{AssistantTurnState, Gemma4AssistantStepper};
use super::decoder_layer::Gemma4LayerKind;
use super::dspark::{DsparkContextCache, DsparkTap, truncate_by_confidence};
use super::model::{
    Gemma4Draft, Gemma4DsparkPrefillTap, Gemma4Inner, Gemma4SpecPagedCache,
    assistant_kv_source_indices, dspark_shared_slot_mask, eval_gemma4_caches, forward_inner,
};

/// Per-turn draft handoff from the whole-turn core's prefill to
/// [`DsparkBackend::begin_dspark_decode`], one variant per
/// [`super::model::Gemma4Draft`] variant.
///
/// The prefill-derived state travels through `Gemma4Inner::draft_turn_state`:
/// the whole-turn core stashes it right before calling `run_dspark_turn`,
/// and `begin_dspark_decode` TAKES it into the stepper (so it can never
/// leak across turns — fresh state is built every turn).
/// `begin_dspark_decode` hard-errors when the stashed variant disagrees
/// with the loaded draft variant.
pub enum Gemma4DraftTurnState {
    Dspark(DsparkTurnState),
    Assistant(AssistantTurnState),
}

/// DSpark's [`Gemma4DraftTurnState`] payload: the draft's fused-context
/// cache built by `paged_prefill_with_draft_state`, which taps the target's
/// paged prefill walk.
pub struct DsparkTurnState {
    /// The draft's fused-context K/V cache, holding one row per freshly
    /// prefilled prompt token (absolute positions
    /// `position_base .. position_base + rows`).
    pub ctx: DsparkContextCache,
    /// Absolute sequence position of the NEXT context row / target-cache
    /// slot — `cached_prefix_len + prefill_len` right after prefill, then
    /// advanced by `keep` on every commit.
    pub next_pos: i32,
}

/// Confidence-truncation threshold for drafted blocks, read ONCE at stepper
/// construction. Default `0.0` = keep-all (truncation disabled); invalid
/// values fall back to the default.
pub fn dspark_confidence_threshold_from_env() -> f32 {
    std::env::var("MLX_DSPARK_CONFIDENCE_THRESHOLD")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0)
}

/// Per-turn gemma4 DSpark stepper ([`DsparkBackend::DsparkDecode`]).
///
/// Owns the turn's draft context cache and position cursor; borrows the
/// model for the whole decode loop. Every TARGET-side touch goes through
/// [`Gemma4SpecPagedCache`], so one cycle is that facade's checked
/// transaction: reserve the lookahead region, `record_verify` the block,
/// run the tapped layer loop over the rows it recorded, `commit_cycle` the
/// accepted prefix, then settle at the COMMITTED frontier — never inside
/// the open cycle and never at the write cursor (L-SETTLE).
///
/// The facade performs the verify WRITE (`record_verify`) rather than the
/// core, because gemma4's paged layer loop requires its rows to be recorded
/// first: `PagedKVCacheAdapter::update_keys_values` rejects a chunk whose
/// `first_logical_position` is not `current_token_count - chunk_len`.
///
/// The tapped target hiddens and the open cycle's ticket are stashed
/// between `verify` and `commit` — they never cross the engine trait (see
/// the invariant on [`DsparkStepper`]).
/// Per-owner state retained between scheduler cycles. Model weights and KV
/// pools remain on Gemma4Inner and are borrowed only for the current operation.
pub struct Gemma4DsparkState {
    /// Paged sequence this turn owns.
    pub seq_id: u32,
    pub ctx: DsparkContextCache,
    /// Permanently use exact target-only AR for the rest of this turn after
    /// the measured break-even guard determines that speculation loses on
    /// the current hardware/context.
    pub ar_fallback: bool,
    /// Absolute position of the next verify block's anchor (== the committed
    /// paged frontier: prompt + anchor-exclusive generation).
    pub next_pos: i32,
    /// Draft `target_layer_ids` as decoder indices (strictly ascending).
    pub layer_ids: Vec<usize>,
    /// Per-layer paged routing, resolved once for the turn.
    pub layer_kinds: Vec<Gemma4LayerKind>,
    pub confidence_threshold: f32,
    pub adaptive_verification: bool,
    /// The cycle `verify` opened, consumed by `commit`.
    pub open_cycle: Option<VerifyTicket>,
    /// Tapped `[1, 1+L, hidden]` hiddens from the last `verify` (one per
    /// `layer_ids` entry), consumed by `commit`.
    pub tapped: Option<Vec<MxArray>>,
    /// A one-token adaptive AR probe keeps every row it wrote, but still
    /// owns its cycle and its tap until `commit_ar_probe`.
    pub ar_probe_pending: bool,
}

pub struct Gemma4DsparkStepper<'a> {
    pub inner: &'a mut Gemma4Inner,
    pub state: Gemma4DsparkState,
}

impl Gemma4DsparkStepper<'_> {
    fn ensure_no_pending_verify(&self, op: &str) -> Result<()> {
        if self.state.open_cycle.is_some()
            || self.state.tapped.is_some()
            || self.state.ar_probe_pending
        {
            return Err(Error::from_reason(format!(
                "gemma4 DSpark {op}: previous verify was never committed"
            )));
        }
        Ok(())
    }

    fn paged_cache(&mut self) -> Gemma4SpecPagedCache<'_> {
        Gemma4SpecPagedCache::new(self.inner)
    }

    /// Close an open cycle that can no longer produce a valid row, keeping
    /// nothing. The original error is what the caller sees unless the
    /// retraction itself fails.
    fn retract_cycle(&mut self, ticket: VerifyTicket, op: &str, error: Error) -> Error {
        let seq_id = self.state.seq_id;
        match self.paged_cache().commit_cycle(seq_id, ticket, 0) {
            Ok(()) => error,
            Err(rollback) => Error::from_reason(format!(
                "gemma4 DSpark {op}: {error}; retracting the verify rows also failed: {rollback}"
            )),
        }
    }

    /// Record `verify_ids` at the committed frontier and run the tapped
    /// target forward over exactly those rows.
    ///
    /// A verify block is bit-for-bit an ordinary paged prefill chunk at
    /// those positions: same layer loop, same RoPE offset, same sliding
    /// mask, same slot mapping. Speculation adds no attention math.
    fn tapped_paged_verify(
        &mut self,
        verify_ids: &[u32],
        op: &str,
    ) -> Result<(MxArray, Vec<MxArray>, VerifyTicket)> {
        let seq_id = self.state.seq_id;
        let first_position = u32::try_from(self.state.next_pos).map_err(|_| {
            Error::from_reason(format!(
                "gemma4 DSpark {op}: verify anchor sits at negative position {}",
                self.state.next_pos
            ))
        })?;
        let ticket = self
            .paged_cache()
            .record_verify(seq_id, verify_ids)
            .map_err(Error::from_reason)?;

        let captured: Vec<MxArray>;
        let forward = {
            let mut tap = DsparkTap::new(&self.state.layer_ids);
            let forward = self.inner.run_paged_prefill_layer_loop(
                verify_ids,
                first_position,
                first_position,
                &self.state.layer_kinds,
                Some(&mut tap),
            );
            captured = tap.captured;
            forward
        };
        let hidden = match forward {
            Ok(hidden) => hidden,
            Err(error) => return Err(self.retract_cycle(ticket, op, error)),
        };
        if captured.len() != self.state.layer_ids.len() {
            let error = Error::from_reason(format!(
                "gemma4 DSpark {op}: tapped {} hiddens for {} configured target layers",
                captured.len(),
                self.state.layer_ids.len()
            ));
            return Err(self.retract_cycle(ticket, op, error));
        }
        // All-rows projection: row `i` is the target's distribution after
        // `verify_ids[i]`.
        match self.inner.project_paged_hidden(&hidden, false) {
            Ok(logits) => Ok((logits, captured, ticket)),
            Err(error) => Err(self.retract_cycle(ticket, op, error)),
        }
    }

    pub(super) fn append_tapped_prefix(
        &mut self,
        tapped: &[MxArray],
        keep: usize,
        op: &str,
    ) -> Result<()> {
        let draft = self
            .inner
            .dspark_draft()
            .ok_or_else(|| Error::from_reason(format!("gemma4 DSpark {op}: no draft loaded")))?;
        let mut kept: Vec<MxArray> = Vec::with_capacity(tapped.len());
        for hidden in tapped {
            kept.push(hidden.slice_axis(1, 0, keep as i64)?);
        }
        let fused = draft.fuse_context(&kept)?;
        self.state.ctx.append(draft, &fused, self.state.next_pos)?;
        self.state.next_pos += keep as i32;
        Ok(())
    }

    /// Post-commit settle at the frontier the commit landed on: pending-write
    /// eval, the cold-checkpoint rung walk, and the committed-basis sliding
    /// prune. Rungs are selected by `boundary <= frontier`, so a cycle whose
    /// accept count steps the cursor straight over a rung still captures it.
    fn settle_at_committed_frontier(&mut self, op: &str) -> Result<()> {
        let seq_id = self.state.seq_id;
        let mut cache = self.paged_cache();
        let Some(frontier) = SpecPagedCache::frontier(&cache, seq_id) else {
            return Err(Error::from_reason(format!(
                "gemma4 DSpark {op}: the paged cache cannot name a frontier for sequence {seq_id}"
            )));
        };
        cache
            .settle_committed(seq_id, frontier.attn_tokens)
            .map_err(Error::from_reason)
    }
}

impl DsparkStepper for Gemma4DsparkStepper<'_> {
    fn supports_adaptive_verification(&self) -> bool {
        // Explicit truncation changes the widths requested for calibration.
        // Preserve its existing whole-cycle break-even policy instead.
        self.state.confidence_threshold <= 0.0
    }

    fn set_adaptive_verification(&mut self, enabled: bool) {
        self.state.adaptive_verification = enabled;
    }

    fn supports_adaptive_ar_fallback(&self) -> bool {
        true
    }

    fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
        if self.state.ar_fallback {
            // Target-only AR writes one row through the ordinary decode
            // path, which allocates for itself.
            return Ok(true);
        }
        let seq_id = self.state.seq_id;
        self.paged_cache()
            .reserve_lookahead(seq_id, rows)
            .map_err(Error::from_reason)
    }

    fn enter_ar_fallback(&mut self) -> Result<()> {
        if self.state.open_cycle.is_some()
            || self.state.tapped.is_some()
            || self.state.ar_probe_pending
        {
            return Err(Error::from_reason(
                "gemma4 DSpark AR fallback: cannot switch with an uncommitted verify",
            ));
        }
        let num_layers = self
            .inner
            .dspark_draft()
            .ok_or_else(|| Error::from_reason("gemma4 DSpark AR fallback: no draft loaded"))?
            .num_layers();
        // Drop the now-unused context arrays/graphs instead of retaining a
        // growing draft cache during the target-only remainder of the turn.
        self.state.ctx = DsparkContextCache::new(num_layers);
        self.state.ar_fallback = true;
        Ok(())
    }

    fn materialize_adaptive_state(&self) -> Result<()> {
        self.state.ctx.eval()
    }

    fn verify_ar_probe(&mut self, anchor_id: u32) -> Result<DsparkVerifyOutput> {
        if self.state.ar_fallback {
            return Err(Error::from_reason(
                "gemma4 DSpark AR probe: cannot calibrate after AR fallback",
            ));
        }
        self.ensure_no_pending_verify("AR probe")?;

        // One-token verify: the cycle is opened exactly as a speculative one
        // is, and its single row is kept in full. Keeping the hidden tap
        // conditions the next (speculative) calibration cycle on this anchor.
        // The engine times this whole call; fusion happens in
        // `commit_ar_probe` afterward.
        let (logits, tapped, ticket) = self.tapped_paged_verify(&[anchor_id], "AR probe")?;
        self.state.open_cycle = Some(ticket);
        self.state.tapped = Some(tapped);
        self.state.ar_probe_pending = true;
        Ok(DsparkVerifyOutput { logits })
    }

    fn commit_ar_probe(&mut self) -> Result<()> {
        if !self.state.ar_probe_pending {
            return Err(Error::from_reason(
                "gemma4 DSpark AR probe commit: no pending probe",
            ));
        }
        let tapped = self.state.tapped.take().ok_or_else(|| {
            Error::from_reason("gemma4 DSpark AR probe commit: no stashed tapped hiddens")
        })?;
        if let Some(first) = tapped.first()
            && first.shape_at(1)? != 1
        {
            return Err(Error::from_reason(format!(
                "gemma4 DSpark AR probe commit: tapped hiddens cover {} positions, expected 1",
                first.shape_at(1)?
            )));
        }
        let ticket = self.state.open_cycle.take().ok_or_else(|| {
            Error::from_reason("gemma4 DSpark AR probe commit: no pending verify cycle")
        })?;
        let seq_id = self.state.seq_id;
        self.paged_cache()
            .commit_cycle(seq_id, ticket, 1)
            .map_err(Error::from_reason)?;
        self.append_tapped_prefix(&tapped, 1, "AR probe commit")?;
        self.state.ar_probe_pending = false;
        self.settle_at_committed_frontier("AR probe commit")
    }

    fn propose(
        &mut self,
        anchor_id: u32,
        max_len: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
    ) -> Result<DsparkProposal> {
        if self.state.ar_fallback {
            return Err(Error::from_reason(
                "gemma4 DSpark propose: engine called propose after AR fallback",
            ));
        }
        let draft = self
            .inner
            .dspark_draft()
            .ok_or_else(|| Error::from_reason("gemma4 DSpark propose: no draft model loaded"))?;
        if max_len == 0 {
            return Err(Error::from_reason(
                "gemma4 DSpark propose: engine contract violation (max_len == 0 cycles skip propose)",
            ));
        }

        // Draft block: `[anchor, MASK x (max_len - 1)]` at the block's
        // absolute positions (anchor sits at `next_pos`). ONE forward over
        // the persisted fused context; row k's logits draft the token at
        // absolute position `next_pos + k + 1`.
        let mask_id = draft.config.mask_token_id;
        let mut block_ids: Vec<i32> = Vec::with_capacity(max_len);
        block_ids.push(anchor_id as i32);
        block_ids.resize(max_len, mask_id);
        let block = MxArray::from_int32(&block_ids, &[1, max_len as i64])?;
        let (block_hidden, block_logits) =
            draft.forward_block(&block, self.state.next_pos, &self.state.ctx)?;

        // Sequential markov-chained sampling. Greedy detection INSIDE
        // `sample_block_sequential` uses the engine's
        // `sampling::is_greedy_temperature` predicate — the same predicate
        // `run_dspark_turn` keys its accept policy on — so the returned
        // `dists` are empty exactly when the engine expects them empty, and
        // at sampled temperature each row is the EXACT distribution the
        // draw came from.
        let cfg = params.sampling_config.unwrap_or_default();
        let with_confidence =
            self.state.adaptive_verification || self.state.confidence_threshold > 0.0;
        let mut proposal = draft.sample_block_proposal(
            &block_logits,
            with_confidence.then_some(&block_hidden),
            anchor_id as i32,
            max_len,
            &cfg,
            rng,
        )?;
        if self.state.confidence_threshold > 0.0 {
            let keep = truncate_by_confidence(
                proposal.keep_probabilities.as_deref().unwrap_or_default(),
                self.state.confidence_threshold,
            );
            proposal.truncate(keep);
        }
        Ok(proposal)
    }

    fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
        if verify_ids.is_empty() {
            return Err(Error::from_reason(
                "gemma4 DSpark verify: empty verify block",
            ));
        }
        // Commit-exactly-once defense: a second verify before the previous
        // cycle's commit would orphan its ticket (the cache would then hold
        // TWO uncommitted verify blocks).
        self.ensure_no_pending_verify("verify")?;

        if self.state.ar_fallback {
            if verify_ids.len() != 1 {
                return Err(Error::from_reason(format!(
                    "gemma4 DSpark AR fallback verify requires one anchor token, got {}",
                    verify_ids.len()
                )));
            }
            // Exact target-only AR: the ordinary paged decode step, which
            // records its own row and opens no cycle.
            let logits = self
                .inner
                .run_paged_decode_step_for(self.state.seq_id, verify_ids[0])?;
            return Ok(DsparkVerifyOutput { logits });
        }

        let (logits, tapped, ticket) = self.tapped_paged_verify(verify_ids, "verify")?;
        self.state.open_cycle = Some(ticket);
        self.state.tapped = Some(tapped);
        Ok(DsparkVerifyOutput { logits })
    }

    fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
        if self.state.ar_fallback {
            if keep != 1 || total_written != 1 {
                return Err(Error::from_reason(format!(
                    "gemma4 DSpark AR fallback commit requires keep=1,total_written=1, got keep={keep},total_written={total_written}"
                )));
            }
            self.state.next_pos += 1;
            return self.settle_at_committed_frontier("AR fallback commit");
        }
        if self.state.ar_probe_pending {
            return Err(Error::from_reason(
                "gemma4 DSpark commit: pending AR probe requires commit_ar_probe",
            ));
        }
        if keep == 0 {
            return Err(Error::from_reason(
                "gemma4 DSpark commit: engine contract violation (keep must be >= 1 — the anchor's slot is unconditionally kept)",
            ));
        }
        {
            let tapped = self.state.tapped.as_ref().ok_or_else(|| {
                Error::from_reason("gemma4 DSpark commit: no stashed tapped hiddens")
            })?;
            if let Some(first) = tapped.first()
                && first.shape_at(1)? != total_written as i64
            {
                return Err(Error::from_reason(format!(
                    "gemma4 DSpark commit: stashed tapped hiddens cover {} positions but the engine reports a {}-token verify block",
                    first.shape_at(1)?,
                    total_written
                )));
            }
        }
        let ticket =
            self.state.open_cycle.take().ok_or_else(|| {
                Error::from_reason("gemma4 DSpark commit: no pending verify cycle")
            })?;
        let tapped =
            self.state.tapped.take().ok_or_else(|| {
                Error::from_reason("gemma4 DSpark commit: no stashed tapped hiddens")
            })?;

        // Target side: the facade keeps the first `keep` rows of the cycle
        // and derives the rollback from its own ticket.
        let seq_id = self.state.seq_id;
        self.paged_cache()
            .commit_cycle(seq_id, ticket, keep)
            .map_err(Error::from_reason)?;

        // Draft side: fuse the kept prefix of the tapped hiddens and append
        // it to the persisted context at the block's base position, then
        // advance the cursor. The boundary token has no slot on either side
        // — it re-enters as the next cycle's verify anchor.
        self.append_tapped_prefix(&tapped, keep, "commit")?;

        self.settle_at_committed_frontier("commit")
    }

    fn eval_boundary(&self, token: &MxArray) {
        // Schedule-only async eval of the next cycle's anchor (gemma4's
        // decode eval pattern: token only, never the logits).
        MxArray::async_eval_arrays(&[token]);
    }
}

/// Per-turn stepper dispatch: [`DsparkBackend::DsparkDecode`] is ONE
/// associated type, so the two variant steppers ship behind this enum with
/// straight 4-method delegation. Constructed only by
/// [`DsparkBackend::begin_dspark_decode`], which hard-errors when the
/// stashed [`Gemma4DraftTurnState`] variant disagrees with the loaded
/// [`Gemma4Draft`] variant.
pub enum Gemma4DraftStepper<'a> {
    Dspark(Gemma4DsparkStepper<'a>),
    Assistant(Gemma4AssistantStepper<'a>),
}

impl DsparkStepper for Gemma4DraftStepper<'_> {
    fn set_adaptive_verification(&mut self, enabled: bool) {
        if let Self::Dspark(stepper) = self {
            stepper.set_adaptive_verification(enabled);
        }
    }

    fn supports_adaptive_verification(&self) -> bool {
        match self {
            Self::Dspark(stepper) => stepper.supports_adaptive_verification(),
            Self::Assistant(_) => false,
        }
    }

    fn supports_adaptive_ar_fallback(&self) -> bool {
        match self {
            Self::Dspark(stepper) => stepper.supports_adaptive_ar_fallback(),
            Self::Assistant(stepper) => stepper.supports_adaptive_ar_fallback(),
        }
    }

    fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
        match self {
            Self::Dspark(stepper) => stepper.reserve_cycle_lookahead(rows),
            Self::Assistant(stepper) => stepper.reserve_cycle_lookahead(rows),
        }
    }

    fn enter_ar_fallback(&mut self) -> Result<()> {
        match self {
            Self::Dspark(stepper) => stepper.enter_ar_fallback(),
            Self::Assistant(stepper) => stepper.enter_ar_fallback(),
        }
    }

    fn materialize_adaptive_state(&self) -> Result<()> {
        match self {
            Self::Dspark(stepper) => stepper.materialize_adaptive_state(),
            Self::Assistant(stepper) => stepper.materialize_adaptive_state(),
        }
    }

    fn verify_ar_probe(&mut self, anchor_id: u32) -> Result<DsparkVerifyOutput> {
        match self {
            Self::Dspark(stepper) => stepper.verify_ar_probe(anchor_id),
            Self::Assistant(_) => Err(Error::from_reason(
                "gemma4 assistant draft does not support adaptive AR calibration",
            )),
        }
    }

    fn commit_ar_probe(&mut self) -> Result<()> {
        match self {
            Self::Dspark(stepper) => stepper.commit_ar_probe(),
            Self::Assistant(_) => Err(Error::from_reason(
                "gemma4 assistant draft does not support adaptive AR calibration",
            )),
        }
    }

    fn propose(
        &mut self,
        anchor_id: u32,
        max_len: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
    ) -> Result<DsparkProposal> {
        match self {
            Self::Dspark(stepper) => stepper.propose(anchor_id, max_len, params, rng),
            Self::Assistant(stepper) => stepper.propose(anchor_id, max_len, params, rng),
        }
    }

    fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
        match self {
            Self::Dspark(stepper) => stepper.verify(verify_ids),
            Self::Assistant(stepper) => stepper.verify(verify_ids),
        }
    }

    fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
        match self {
            Self::Dspark(stepper) => stepper.commit(keep, total_written),
            Self::Assistant(stepper) => stepper.commit(keep, total_written),
        }
    }

    fn eval_boundary(&self, token: &MxArray) {
        match self {
            Self::Dspark(stepper) => stepper.eval_boundary(token),
            Self::Assistant(stepper) => stepper.eval_boundary(token),
        }
    }
}

impl DsparkBackend for Gemma4Inner {
    type DsparkDecode<'a>
        = Gemma4DraftStepper<'a>
    where
        Self: 'a;

    fn begin_dspark_decode(&mut self, _block_size: usize) -> Result<Self::DsparkDecode<'_>> {
        let state = self.draft_turn_state.take().ok_or_else(|| {
            Error::from_reason(
                "gemma4 draft decode: begin_dspark_decode requires a prepared draft context \
                 (the draft whole-turn core's prefill must run first)",
            )
        })?;
        match state {
            Gemma4DraftTurnState::Dspark(state) => {
                let layer_ids: Vec<usize> = {
                    let draft = self.dspark_draft().ok_or_else(|| {
                        Error::from_reason(
                            "gemma4 draft decode: a DSpark turn state is stashed but the loaded \
                             draft is not the DSpark variant",
                        )
                    })?;
                    draft
                        .config
                        .target_layer_ids
                        .iter()
                        .map(|&id| id as usize)
                        .collect()
                };
                let confidence_threshold = dspark_confidence_threshold_from_env();
                let layer_kinds = self.compute_layer_kinds()?;
                let seq_id = self.active_paged_seq;
                Ok(Gemma4DraftStepper::Dspark(Gemma4DsparkStepper {
                    inner: self,
                    state: Gemma4DsparkState {
                        seq_id,
                        ctx: state.ctx,
                        ar_fallback: false,
                        next_pos: state.next_pos,
                        layer_ids,
                        layer_kinds,
                        confidence_threshold,
                        adaptive_verification: false,
                        open_cycle: None,
                        tapped: None,
                        ar_probe_pending: false,
                    },
                }))
            }
            Gemma4DraftTurnState::Assistant(state) => {
                if self.assistant_draft().is_none() {
                    return Err(Error::from_reason(
                        "gemma4 draft decode: an assistant turn state is stashed but the loaded \
                         draft is not the assistant variant",
                    ));
                }
                let kv_sources = assistant_kv_source_indices(&self.config)?;
                let shared_slots = dspark_shared_slot_mask(&self.config);
                Ok(Gemma4DraftStepper::Assistant(
                    Gemma4AssistantStepper::from_turn_state(self, state, kv_sources, shared_slots),
                ))
            }
        }
    }
}

impl PagedDsparkBackend for Gemma4Inner {
    fn paged_prefill_with_draft_state(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Self::PrefixState,
        _stream: Stream,
    ) -> Result<MxArray> {
        let (layer_ids, draft_layers) = {
            let draft = self.dspark_draft().ok_or_else(|| {
                Error::from_reason("gemma4 DSpark paged prefill: no DSpark draft model loaded")
            })?;
            let layer_ids: Vec<usize> = draft
                .config
                .target_layer_ids
                .iter()
                .map(|&id| id as usize)
                .collect();
            (layer_ids, draft.num_layers())
        };
        let mut ctx = DsparkContextCache::new(draft_layers);
        // Diagnostic step -1 (prefill), matching `PagedBackend::paged_prefill`.
        crate::models::gemma4::diagnostic::set_step(-1);
        let last_logits = {
            let mut draft_tap = Gemma4DsparkPrefillTap {
                layer_ids: &layer_ids,
                ctx: &mut ctx,
            };
            self.run_paged_prefill_chunk(
                &prefix.full_tokens,
                suffix_tokens,
                prefix.effective_cached_prefix_len as u32,
                prefix.sliding_primed_prefix_len,
                prefix.cache_salt,
                Some(&mut draft_tap),
            )?
        };
        // Cached-prefix tokens have NO draft context rows: the drafter
        // cross-attends over whatever rows exist, and verification always
        // re-derives ground truth from the target, so a shorter context can
        // only depress acceptance, never correctness.
        self.draft_turn_state = Some(Gemma4DraftTurnState::Dspark(DsparkTurnState {
            ctx,
            next_pos: (prefix.effective_cached_prefix_len + suffix_tokens.len()) as i32,
        }));
        Ok(last_logits)
    }

    fn dspark_block_size(&self) -> Result<usize> {
        Ok(self
            .dspark_draft()
            .ok_or_else(|| {
                Error::from_reason("gemma4 paged draft turn: no DSpark draft model loaded")
            })?
            .config
            .block_size)
    }

    fn paged_spec_seq_id(&self) -> u32 {
        self.active_paged_seq
    }
}

impl FlatDsparkBackend for Gemma4Inner {
    fn prepare_flat_dspark_turn(
        &mut self,
        tokens: &[u32],
        params: &ChatParams,
        is_delta: bool,
    ) -> Result<FlatDsparkPrefix> {
        let prior_cached_len = if is_delta {
            self.cached_token_history.len()
        } else {
            0
        };
        if self
            .turn_cancel
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Err(Error::from_reason(PREFILL_CANCELLED));
        }
        let (prefill_tokens, cached_prefix_len): (Vec<u32>, usize) = if is_delta {
            (tokens[prior_cached_len..].to_vec(), prior_cached_len)
        } else {
            let hit = ChatBackend::verify_cache_prefix(self, tokens, params.reuse_cache);
            if hit > 0 && hit < tokens.len() {
                tracing::info!(
                    "DSpark cache reuse: {} cached tokens, {} new tokens to prefill",
                    hit,
                    tokens.len() - hit,
                );
                (tokens[hit..].to_vec(), hit)
            } else {
                ChatBackend::reset_caches(self, ResetScope::PrefixMiss)?;
                (tokens.to_vec(), 0)
            }
        };
        Ok(FlatDsparkPrefix {
            prefill_tokens,
            cached_prefix_len,
            prior_cached_len,
            block_size: params.mtp_depth,
        })
    }

    fn flat_prefill_with_draft_state(
        &mut self,
        prefix: &FlatDsparkPrefix,
        stream: Stream,
    ) -> Result<MxArray> {
        let (last_logits, turn_state) = match self.draft.as_ref() {
            Some(Gemma4Draft::Assistant(_)) => {
                let (logits, state) = self.assistant_prefill_with_hidden(
                    &prefix.prefill_tokens,
                    prefix.cached_prefix_len as i32,
                    stream,
                )?;
                (logits, Gemma4DraftTurnState::Assistant(state))
            }
            _ => {
                return Err(Error::from_reason(
                    "gemma4 flat draft turn: the flat lane serves the assistant drafter only",
                ));
            }
        };
        self.draft_turn_state = Some(turn_state);
        Ok(last_logits)
    }

    fn fail_closed_flat_dspark(&mut self, error: Error) -> Error {
        self.draft_fail_closed(error)
    }

    fn finish_flat_dspark_turn(
        &mut self,
        tokens: &[u32],
        generated_tokens: &[u32],
        finish_reason: &str,
        mut last_in_cache: bool,
        is_delta: bool,
        _reuse_cache: bool,
        stream: Stream,
    ) -> Result<()> {
        if finish_reason == "length"
            && !last_in_cache
            && let Some(&final_token) = generated_tokens.last()
        {
            self.flat_materialize_final(final_token, stream)?;
            last_in_cache = true;
        }
        let drop_last = !last_in_cache;
        let history_tokens: &[u32] = if drop_last && !generated_tokens.is_empty() {
            &generated_tokens[..generated_tokens.len() - 1]
        } else {
            generated_tokens
        };
        let mut new_history = Vec::with_capacity(tokens.len() + history_tokens.len());
        new_history.extend_from_slice(tokens);
        new_history.extend_from_slice(history_tokens);
        self.cached_token_history = new_history;
        if !is_delta {
            self.cached_image_key = None;
            self.cached_audio_key = None;
        }
        Ok(())
    }
}

impl Gemma4Inner {
    /// FLAT-lane draft whole-turn core behind gemma4's
    /// `ChatBackend::run_speculative_turn` executor, delegated to the shared
    /// [`run_flat_dspark_turn`] driver.
    pub fn flat_draft_chat_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        run_flat_dspark_turn(self, args)
    }

    /// Fail CLOSED after a draft turn error that may have left the target
    /// caches advanced beyond `cached_token_history` (prefill and verify
    /// write K/V before the save records anything): drop the whole warm
    /// session via `reset_caches_sync` (caches → `None`, history/media
    /// keys/sliding checkpoints cleared) plus the per-turn draft stash, so
    /// no later turn can prefix-match into corrupt or misaligned K/V. The
    /// next fresh turn takes the cold path (full re-prefill); a delta turn
    /// on the dropped session is rejected by the live-session guard.
    /// Returns the error for `return Err(self.draft_fail_closed(e))`
    /// ergonomics.
    fn draft_fail_closed(&mut self, err: Error) -> Error {
        // Infallible today (`caches = None` + field clears); even if it
        // ever grows a fallible arm, nothing warm-reusable can survive it.
        let _ = self.reset_caches_sync();
        self.draft_turn_state = None;
        err
    }

    /// LENGTH-exit only: run ONE more flat forward for the final emitted
    /// token so its K/V lands in the live session caches, then DISCARD the
    /// logits — the flat-lane analog of `Gemma4Decode::materialize_final`
    /// (the AR flow keeps every token on length exits and materializes the
    /// final one; the save's keep-all history then equals the physical cache
    /// offsets). No sample / push / emit.
    ///
    /// The flat lane carries no paged adapter, so there is no cold tier for a
    /// sliding decode-boundary rung to describe and nothing to publish here.
    fn flat_materialize_final(&mut self, token_id: u32, stream: Stream) -> Result<()> {
        let caches = self
            .caches
            .as_mut()
            .ok_or_else(|| Error::from_reason("gemma4 DSpark materialize_final: caches missing"))?;
        let input_ids = MxArray::from_int32(&[token_id as i32], &[1, 1])?;
        let _stream_ctx = StreamContext::new(stream);
        crate::models::gemma4::diagnostic::set_step(-1);
        let _logits = forward_inner(
            &input_ids,
            &self.embed_tokens,
            &self.layers,
            caches,
            &self.final_norm,
            &self.lm_head,
            self.embed_weight_t.as_ref(),
            self.ple.as_ref(),
            &self.config,
        )?;
        eval_gemma4_caches(caches)?;
        Ok(())
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::engine::plan::{
        DecoderPlan, MediaCapabilities, MediaInputs, SpeculativeKind, TurnPlan,
    };
    use crate::engine::types::ChatConfig;
    use crate::models::gemma4::assistant::{AssistantConfig, AssistantDraftModel};
    use crate::models::gemma4::config::Gemma4Config;
    use crate::models::gemma4::dspark::{DsparkConfig, DsparkDraftModel};
    use crate::models::gemma4::model::Gemma4Draft;

    pub fn cast_paged_tiny_weights_to_bf16(inner: &mut Gemma4Inner) {
        use crate::array::{DType, MxArray};
        let cast = |array: &MxArray| -> MxArray {
            array.astype(DType::BFloat16).expect("astype BFloat16")
        };
        let weight = inner.embed_tokens.get_weight();
        inner
            .embed_tokens
            .set_weight(&cast(&weight))
            .expect("embed");
        let weight = inner.final_norm.get_weight();
        inner
            .final_norm
            .set_weight(&cast(&weight))
            .expect("final_norm");
        if let Some(ref mut head) = inner.lm_head {
            let weight = head.get_weight();
            head.set_weight(&cast(&weight), "lm_head").expect("lm_head");
        }
        for layer in &mut inner.layers {
            layer
                .set_input_layernorm_weight(&cast(&layer.input_layernorm_weight()))
                .expect("input norm");
            layer
                .set_post_attention_layernorm_weight(&cast(
                    &layer.post_attention_layernorm_weight(),
                ))
                .expect("post attention norm");
            layer
                .set_pre_feedforward_layernorm_weight(&cast(
                    &layer.pre_feedforward_layernorm_weight(),
                ))
                .expect("pre ffn norm");
            layer
                .set_post_feedforward_layernorm_weight(&cast(
                    &layer.post_feedforward_layernorm_weight(),
                ))
                .expect("post ffn norm");
            let attention = &mut layer.self_attn;
            let weight = attention.q_proj_weight();
            attention.set_q_proj_weight(&cast(&weight)).expect("q");
            let weight = attention.k_proj_weight();
            attention.set_k_proj_weight(&cast(&weight)).expect("k");
            if let Some(weight) = attention.v_proj_weight_opt() {
                attention.set_v_proj_weight(&cast(&weight)).expect("v");
            }
            let weight = attention.o_proj_weight();
            attention.set_o_proj_weight(&cast(&weight)).expect("o");
            let weight = attention.q_norm_weight();
            attention.set_q_norm_weight(&cast(&weight)).expect("qn");
            let weight = attention.k_norm_weight();
            attention.set_k_norm_weight(&cast(&weight)).expect("kn");
            if let crate::models::gemma4::mlp::Gemma4MLPVariant::Standard(ref mut mlp) = layer.mlp {
                let weight = mlp.gate_proj_weight();
                mlp.set_gate_proj_weight(&cast(&weight)).expect("gate");
                let weight = mlp.up_proj_weight();
                mlp.set_up_proj_weight(&cast(&weight)).expect("up");
                let weight = mlp.down_proj_weight();
                mlp.set_down_proj_weight(&cast(&weight)).expect("down");
            }
        }
    }

    /// Tiny flat-path Gemma4 config (paged OFF so `Gemma4Inner::new` builds
    /// no adapter): 4 hybrid layers, one KV-shared.
    pub fn tiny_target_config() -> Gemma4Config {
        serde_json::from_value(tiny_target_config_value())
            .expect("tiny Gemma4 config must deserialize")
    }

    /// [`tiny_target_config`] with an overridden sliding window — window 2
    /// makes any verify block over 2 rows violate the
    /// `snapshot_before_verify` rollback invariant (the fail-closed
    /// regression's REAL, unmocked mid-turn error).
    pub fn tiny_target_config_with_window(window: i64) -> Gemma4Config {
        let mut v = tiny_target_config_value();
        v["sliding_window"] = serde_json::json!(window);
        serde_json::from_value(v).expect("tiny Gemma4 config must deserialize")
    }

    fn tiny_target_config_value() -> serde_json::Value {
        serde_json::json!({
            "vocab_size": 16,
            "hidden_size": 8,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "intermediate_size": 16,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "max_position_embeddings": 128,
            "sliding_window": 8,
            "layer_types": [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention"
            ],
            "num_kv_shared_layers": 1,
            "use_block_paged_cache": false,
            // Explicitly EMPTY: the config default is [1], which is inside
            // the tiny 16-token vocab — random placeholder-weight turns
            // would then stop nondeterministically on token 1 instead of
            // running to their length budget (the whole-turn tests pass an
            // out-of-vocab session eos_id=999 as the only stop).
            "eos_token_ids": []
        })
    }

    /// [`tiny_target_config`] with the block-paged coordinator ON.
    ///
    /// The paged pools constrain geometry the flat fixture does not: head
    /// size >= 32 and a block size of 8/16/32. `paged_cache_memory_mb` keeps
    /// each group's Metal pool at ~8 MiB. The draft never reads target K/V
    /// (it cross-attends over fused residual hiddens), so the wider head is
    /// invisible to [`tiny_draft_config`].
    pub fn tiny_paged_target_config() -> Gemma4Config {
        let mut value = tiny_target_config_value();
        value["head_dim"] = serde_json::json!(32);
        value["use_block_paged_cache"] = serde_json::json!(true);
        value["paged_block_size"] = serde_json::json!(8);
        value["paged_cache_memory_mb"] = serde_json::json!(8);
        serde_json::from_value(value).expect("tiny paged Gemma4 config must deserialize")
    }

    /// A tiny PAGED target with the DSpark draft attached, or `None` when
    /// this build/host cannot back the paged pools (no Metal device) — the
    /// caller skips.
    pub fn tiny_paged_inner_with_draft() -> Option<Gemma4Inner> {
        let mut inner = Gemma4Inner::new(tiny_paged_target_config()).ok()?;
        inner.kv_cache_coordinator.as_ref()?;
        // The paged pools store 2-byte K/V; random-init weights are f32, so
        // the target must be cast before any row is written.
        cast_paged_tiny_weights_to_bf16(&mut inner);
        let draft = DsparkDraftModel::new(tiny_draft_config()).ok()?;
        inner.draft = Some(Gemma4Draft::Dspark(draft));
        Some(inner)
    }

    /// Tiny draft config geometry-matched to [`tiny_target_config`]
    /// (hidden 8, vocab 16, 4 target layers, block_size 3).
    pub fn tiny_draft_config() -> DsparkConfig {
        serde_json::from_value(tiny_draft_config_value())
            .expect("tiny draft config must deserialize")
    }

    pub fn tiny_draft_config_value() -> serde_json::Value {
        serde_json::from_str(
            r#"{
                "architectures": ["Gemma4DSparkModel"],
                "model_type": "gemma4_text",
                "block_size": 3,
                "mask_token_id": 4,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "global_head_dim": 4,
                "num_global_key_value_heads": 1,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "vocab_size": 16,
                "target_layer_ids": [0, 2],
                "num_target_layers": 4,
                "markov_rank": 2,
                "markov_head_type": "vanilla",
                "enable_confidence_head": true,
                "attention_k_eq_v": true,
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": 0.5,
                        "rope_theta": 10000.0,
                        "rope_type": "proportional"
                    }
                }
            }"#,
        )
        .expect("tiny draft config JSON must parse")
    }

    pub fn tiny_inner_with_draft() -> Gemma4Inner {
        let mut inner =
            Gemma4Inner::new(tiny_target_config()).expect("tiny Gemma4Inner must construct");
        let draft =
            DsparkDraftModel::new(tiny_draft_config()).expect("tiny draft model must construct");
        inner.draft = Some(Gemma4Draft::Dspark(draft));
        inner
    }

    /// Tiny assistant draft config geometry-matched to
    /// [`tiny_target_config`]: backbone 8 / vocab 16 / head_dim 4 on both
    /// attention types (the tiny target sets no `global_head_dim`), one KV
    /// head each, `attention_k_eq_v` false (the target's serde default),
    /// window 8, and the target's default rope constants — so
    /// `AssistantConfig::validate(tiny_target_config())` passes.
    pub fn tiny_assistant_config() -> AssistantConfig {
        serde_json::from_str(
            r#"{
                "architectures": ["Gemma4UnifiedAssistantForCausalLM"],
                "model_type": "gemma4_unified_assistant",
                "backbone_hidden_size": 8,
                "use_ordered_embeddings": false,
                "tie_word_embeddings": true,
                "text_config": {
                    "hidden_size": 4,
                    "intermediate_size": 8,
                    "num_hidden_layers": 2,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "num_global_key_value_heads": 1,
                    "head_dim": 4,
                    "global_head_dim": null,
                    "attention_k_eq_v": false,
                    "sliding_window": 8,
                    "rms_norm_eps": 1e-6,
                    "vocab_size": 16,
                    "final_logit_softcapping": null,
                    "rope_parameters": {
                        "full_attention": {
                            "partial_rotary_factor": 0.25,
                            "rope_theta": 1000000.0,
                            "rope_type": "proportional"
                        },
                        "sliding_attention": {
                            "rope_theta": 10000.0,
                            "rope_type": "default"
                        }
                    }
                }
            }"#,
        )
        .expect("tiny assistant config must deserialize")
    }

    pub fn tiny_inner_with_assistant_draft() -> Gemma4Inner {
        let mut inner =
            Gemma4Inner::new(tiny_target_config()).expect("tiny Gemma4Inner must construct");
        let draft = AssistantDraftModel::new(tiny_assistant_config())
            .expect("tiny assistant draft model must construct");
        inner.draft = Some(Gemma4Draft::Assistant(draft));
        inner
    }

    pub fn chat_config(mtp_depth: Option<i32>) -> ChatConfig {
        ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            mtp_depth,
            ..ChatConfig::default()
        }
    }

    /// WordLevel tokenizer covering the full tiny vocab (ids 0..16 as
    /// `t0`..`t15`) so every decode over tiny-model output succeeds,
    /// written to a temp `tokenizer.json` for `Qwen3Tokenizer::from_file`.
    pub fn tiny_qwen_tokenizer() -> Arc<crate::tokenizer::Qwen3Tokenizer> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gemma4_dspark_tiny_tokenizer_{}_{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create temp tokenizer dir");
        let vocab = (0..16)
            .map(|i| format!("\"t{i}\": {i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let json = format!(
            r#"{{
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": null,
                "post_processor": null,
                "decoder": null,
                "model": {{
                    "type": "WordLevel",
                    "vocab": {{ {vocab} }},
                    "unk_token": "t0"
                }}
            }}"#
        );
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, json).expect("write tiny tokenizer.json");
        Arc::new(
            crate::tokenizer::Qwen3Tokenizer::from_file(&path).expect("tiny tokenizer must load"),
        )
    }

    pub fn tiny_turn_config(mtp_depth: Option<i32>, max_new_tokens: i32) -> ChatConfig {
        ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            mtp_depth,
            // Whole-turn oracle/error tests below exercise the fixed-depth
            // speculative path; adaptive fallback has its own policy and
            // stepper tests.
            mtp_adaptive_depth: Some(false),
            max_new_tokens: Some(max_new_tokens),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            report_performance: Some(true),
            include_reasoning: Some(false),
            ..ChatConfig::default()
        }
    }

    /// Drive one PAGED tiny turn through the real `ChatBackend` dispatch
    /// (sync unless a sink is supplied — no model thread), with an
    /// out-of-vocab `eos_id` so the tiny model can only exit "length".
    /// `speculative` picks the decoder the dispatch then routes on.
    #[allow(clippy::too_many_arguments)]
    pub fn run_tiny_paged_turn(
        inner: &mut Gemma4Inner,
        tokenizer: &Arc<crate::tokenizer::Qwen3Tokenizer>,
        tokens: &[u32],
        config: &ChatConfig,
        speculative: bool,
        eos_id: u32,
        sink: Option<&dyn crate::engine::backend::ChunkSink>,
        cancelled: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<TurnOutput> {
        let p = ChatBackend::resolve_params(inner, config);
        let thinking = ChatBackend::thinking_setup(inner, config);
        let mut args = WholeTurnArgs {
            tokens,
            tokenizer,
            eos_id,
            config,
            params: &p,
            thinking,
            plan: TurnPlan {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                use_paged_attention: true,
                decoder: if speculative {
                    DecoderPlan::Speculative(SpeculativeKind::DraftModel)
                } else {
                    DecoderPlan::Autoregressive
                },
            },
            sink,
            cancelled,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        ChatBackend::run_paged_turn(inner, &mut args)
    }

    /// Drive `flat_draft_chat_turn` directly (sync — no model thread) for
    /// the FLAT lane the assistant drafter runs on, with an out-of-vocab
    /// `eos_id` so the tiny model can only exit "length".
    pub fn run_tiny_flat_draft_turn(
        inner: &mut Gemma4Inner,
        tokenizer: &Arc<crate::tokenizer::Qwen3Tokenizer>,
        tokens: &[u32],
        config: &ChatConfig,
    ) -> Result<crate::engine::types::ChatResult> {
        let p = ChatBackend::resolve_params(inner, config);
        let thinking = ChatBackend::thinking_setup(inner, config);
        let mut args = WholeTurnArgs {
            tokens,
            tokenizer,
            eos_id: 999,
            config,
            params: &p,
            thinking,
            plan: TurnPlan {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                use_paged_attention: false,
                decoder: DecoderPlan::Speculative(SpeculativeKind::DraftModel),
            },
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        match inner.flat_draft_chat_turn(&mut args)? {
            TurnOutput::Complete(r) => Ok(*r),
            TurnOutput::Streamed => panic!("sync draft turn returned TurnOutput::Streamed"),
        }
    }

    /// [`run_tiny_paged_turn`] on the speculative lane, sync.
    pub fn run_tiny_paged_draft_turn(
        inner: &mut Gemma4Inner,
        tokenizer: &Arc<crate::tokenizer::Qwen3Tokenizer>,
        tokens: &[u32],
        config: &ChatConfig,
    ) -> Result<crate::engine::types::ChatResult> {
        match run_tiny_paged_turn(inner, tokenizer, tokens, config, true, 999, None, None)? {
            TurnOutput::Complete(r) => Ok(*r),
            TurnOutput::Streamed => panic!("sync draft turn returned TurnOutput::Streamed"),
        }
    }

    /// The same turn on the plain paged AR lane — the T=0 oracle the
    /// speculative parity gates compare against.
    pub fn run_tiny_paged_ar_turn(
        inner: &mut Gemma4Inner,
        tokenizer: &Arc<crate::tokenizer::Qwen3Tokenizer>,
        tokens: &[u32],
        config: &ChatConfig,
    ) -> Result<crate::engine::types::ChatResult> {
        match run_tiny_paged_turn(inner, tokenizer, tokens, config, false, 999, None, None)? {
            TurnOutput::Complete(r) => Ok(*r),
            TurnOutput::Streamed => panic!("sync AR turn returned TurnOutput::Streamed"),
        }
    }

    /// Deterministic weights: MLX's global PRNG seeds `Linear::new`'s
    /// Xavier-uniform draw, so two fixtures built after the same seed carry
    /// byte-identical weights — the only way a two-instance A/B can compare
    /// trajectories.
    pub fn seeded_tiny_paged_inner_with_draft(seed: u64) -> Option<Gemma4Inner> {
        // SAFETY: test-local; the gemma4 tiny fixtures are the only users of
        // the global PRNG in this binary.
        unsafe { mlx_sys::mlx_seed(seed) };
        tiny_paged_inner_with_draft()
    }

    /// Per-group free-block counts — what the sliding prune half of the
    /// settle actually moves.
    pub fn paged_free_blocks(inner: &Gemma4Inner) -> Option<Vec<u32>> {
        let coordinator = inner.kv_cache_coordinator.as_ref()?;
        let mut group_ids: Vec<usize> = coordinator
            .routes()
            .iter()
            .map(|route| route.group_id)
            .collect();
        group_ids.sort_unstable();
        group_ids.dedup();
        group_ids
            .into_iter()
            .map(|group_id| {
                coordinator
                    .adapter(group_id)
                    .ok()?
                    .block_telemetry()
                    .ok()
                    .map(|telemetry| telemetry.free_blocks)
            })
            .collect()
    }

    /// The paged rows sequence `seq_id` has COMMITTED, or `None` when no
    /// live request names it.
    pub fn committed_paged_tokens(inner: &Gemma4Inner, seq_id: u32) -> Option<Vec<u32>> {
        inner
            .kv_cache_coordinator
            .as_ref()?
            .full_adapter()
            .request_tokens_for(seq_id)
            .map(<[u32]>::to_vec)
    }

    /// Records every chunk and flips the shared cancel flag once
    /// `flip_after` NON-TERMINAL chunks have arrived (the sink runs inline
    /// on the decode thread, so the flip lands mid-turn deterministically).
    pub struct CancelAfterSink {
        pub chunks: std::sync::Mutex<Vec<crate::engine::types::ChatStreamChunk>>,
        pub cancelled: Arc<std::sync::atomic::AtomicBool>,
        pub flip_after: usize,
    }

    impl crate::engine::backend::ChunkSink for CancelAfterSink {
        fn send(&self, chunk: Result<crate::engine::types::ChatStreamChunk>) {
            if let (Ok(c), Ok(mut v)) = (chunk, self.chunks.lock()) {
                v.push(c);
                if v.iter().filter(|c| !c.done).count() >= self.flip_after {
                    self.cancelled
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }
}
