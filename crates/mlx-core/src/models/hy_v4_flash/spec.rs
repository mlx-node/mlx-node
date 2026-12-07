//! Speculative decode with the MTP head: the engine's `run_mtp_turn`
//! drives `Stepper` (flat: one `Lagged` sequence; paged: the active owner
//! of an exclusive turn, `Paged`); `run_turn` is the flat whole turn around
//! it (verify, chunked prefill, first sample, MTP loop, save, finalize,
//! stream). Scheduled turns use the propose / verify / commit hooks of
//! `sched.rs` instead.
//!
//! ```text
//! Step A  forward y at p        draft row p-1 closed first when missing (seed, y)
//! cycle   draft rows p.. (row p exact, later rows drafts) ─► verify depth+1 trunk rows
//!         commit: drafts dropped, exact rows (h, next id) from the verify hiddens
//!         rollback: trunk cut to snapshot + accepted + 1 (append-only state, no replay)
//! stop    unemitted drafts cut from the trunk; the draft settles to trunk - 1 at save
//! ```
//!
//! Every trunk state is a set of lengths with `WINDOW_SLACK` rows of window
//! and indexer slack, so a rejected draft is a truncation. In paged mode a
//! wave writes the MTP rows its trunk rows close, so a commit only checks
//! and the rollback's cut leaves the exact rows.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::sync::atomic::Ordering;

use napi::{Error, Result};

use super::cache::{LayerCache, WINDOW_SLACK};
use super::chat::{Inner, PREFILL_CANCELLED};
use super::dfly2::{Dfly2LaneInput, Dfly2LaneSampling, TargetLayerKv};
use super::model::{Logits, Model, TopkCapture, Want};
use super::moe::RowKind;
use super::mtp::{Draft, DraftRollback, Lagged, MtpLayer, Seeds};
use super::prefill::Seq;
use super::sparse::KeyRows;
use crate::array::MxArray;
use crate::engine::backend::{
    ChatBackend, DsparkBackend, DsparkProposal, DsparkStepper, DsparkVerifyOutput, MtpStepper,
    ResetScope, SaveStateArgs, SpecFrontier, TurnOutput, WholeTurnArgs,
};
use crate::engine::dspark_turn::{FlatDsparkBackend, FlatDsparkPrefix, PagedDsparkBackend};
use crate::engine::hybrid_scheduler::ScheduledVerifyRow;
use crate::engine::mtp_decode::{MtpCommitAnchor, MtpVerifyOutput};
use crate::engine::mtp_turn::{FlatMtpBackend, run_flat_mtp_turn};
use crate::engine::params::ChatParams;
use crate::engine::plan::{MediaCapabilities, SpeculativeKind, SpeculativePlan};
use crate::nn::Embedding;
use crate::stream::Stream;
use crate::transformer::paged_kv_cache_adapter::SeqId;

/// Most trunk rows one cycle may add past the snapshot: the anchor plus
/// `WINDOW_SLACK` drafts, all of which a rejection must be able to cut.
pub const LOOKAHEAD_MAX: usize = WINDOW_SLACK + 1;

/// The flat MTP plan: no paged pool, a streaming arm.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const PLAN: SpeculativePlan = SpeculativePlan {
    kind: SpeculativeKind::NativeMtp,
    supported_input_media: MediaCapabilities::NONE,
    supported_context_media: MediaCapabilities::NONE,
    supports_paged_attention: false,
    supports_streaming: true,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const PLAN: SpeculativePlan = SpeculativePlan {
    kind: SpeculativeKind::NativeMtp,
    supported_input_media: MediaCapabilities::NONE,
    supported_context_media: MediaCapabilities::NONE,
    supports_paged_attention: false,
    supports_streaming: true,
};

/// The paged MTP plan: verify on the pool, so the scheduled lane.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const PAGED_PLAN: SpeculativePlan = SpeculativePlan {
    supports_paged_attention: true,
    ..PLAN
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const PAGED_PLAN: SpeculativePlan = SpeculativePlan {
    supports_paged_attention: true,
    ..PLAN
};

/// The flat DFly2 plan: external draft model, no paged pool, streaming arm.
pub(crate) const DFLY2_FLAT_PLAN: SpeculativePlan = SpeculativePlan {
    kind: SpeculativeKind::DraftModel,
    supported_input_media: MediaCapabilities::IMAGES,
    supported_context_media: MediaCapabilities::IMAGES,
    supports_paged_attention: false,
    supports_streaming: true,
};

/// The paged DFly2 plan: external draft model on the paged pool, scheduled lane.
pub(crate) const DFLY2_PAGED_PLAN: SpeculativePlan = SpeculativePlan {
    supports_paged_attention: true,
    ..DFLY2_FLAT_PLAN
};

/// Slices row `row` of a 2-D array `[rows, cols]` as a `[1, cols]` view
/// without copying or blocking (safe when the parent has only `<= LOOKAHEAD_MAX`
/// already-evaluated rows).
pub(crate) fn row_slice(arr: &MxArray, row: usize) -> Result<MxArray> {
    if arr.ndim()? != 2 {
        return Err(bad(format!(
            "expected 2-D array for row slice, got {}D",
            arr.ndim()?
        )));
    }
    let rows = arr.shape_at(0)? as usize;
    let cols = arr.shape_at(1)?;
    if row >= rows {
        return Err(bad(format!("row {row} out of range for {rows} rows")));
    }
    if rows == 1 {
        Ok(arr.clone())
    } else {
        arr.slice(&[row as i64, 0], &[row as i64 + 1, cols])
    }
}

/// Copies row `row` of a 2-D array `[rows, cols]` into an independent `[1, cols]`
/// buffer so retaining it never pins the larger parent tensor.
pub(crate) fn row_copy(arr: &MxArray, row: usize) -> Result<MxArray> {
    if arr.ndim()? != 2 {
        return Err(bad(format!(
            "expected 2-D array for row slice, got {}D",
            arr.ndim()?
        )));
    }
    let rows = arr.shape_at(0)? as usize;
    let cols = arr.shape_at(1)?;
    if row >= rows {
        return Err(bad(format!("row {row} out of range for {rows} rows")));
    }
    if rows == 1 {
        arr.deep_copy()
    } else {
        arr.slice(&[row as i64, 0], &[row as i64 + 1, cols])?
            .deep_copy()
    }
}

/// Copies the final row `[rows - 1..rows, cols]` of a 2-D array into an
/// independent `[1, cols]` buffer.
pub(crate) fn last_row_copy(arr: &MxArray) -> Result<MxArray> {
    if arr.ndim()? != 2 {
        return Err(bad(format!(
            "expected 2-D array for last row slice, got {}D",
            arr.ndim()?
        )));
    }
    let rows = arr.shape_at(0)? as usize;
    if rows == 0 {
        return Err(bad("cannot slice last row of empty 2-D array"));
    }
    row_copy(arr, rows - 1)
}

/// Orders captured `(layer_idx, topk)` pairs to match `target_layers` and
/// checks each array has shape `[expected_rows, kmax]`.
pub(crate) fn extract_ordered_topk(
    captured: &[(usize, MxArray)],
    target_layers: &[usize],
    expected_rows: usize,
) -> Result<Vec<MxArray>> {
    let mut ordered = Vec::with_capacity(target_layers.len());
    for &layer_idx in target_layers {
        let (_, arr) = captured
            .iter()
            .find(|&&(l, _)| l == layer_idx)
            .ok_or_else(|| {
                bad(format!(
                    "missing captured top-k indices for layer {layer_idx}"
                ))
            })?;
        if arr.ndim()? != 2 || arr.shape_at(0)? as usize != expected_rows {
            return Err(bad(format!(
                "layer {layer_idx} top-k shape mismatch: expected [{expected_rows}, kmax], got {:?}",
                arr.shape()?.as_ref()
            )));
        }
        ordered.push(arr.clone());
    }
    Ok(ordered)
}

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 MTP decode: {msg}"))
}

/// The draft row a cycle's commit starts at, for a verify that began at
/// trunk length `snap`: the Step-A anchor's row `snap - 1`, or `snap` on a
/// chained cycle (its anchor row is already committed).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn commit_row(anchor: MtpCommitAnchor, snap: usize) -> Option<usize> {
    match anchor {
        MtpCommitAnchor::IncludeAnchor => snap.checked_sub(1),
        MtpCommitAnchor::SkipAlreadyCommittedAnchor => Some(snap),
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn commit_row(anchor: MtpCommitAnchor, snap: usize) -> Option<usize> {
    match anchor {
        MtpCommitAnchor::IncludeAnchor => snap.checked_sub(1),
        MtpCommitAnchor::SkipAlreadyCommittedAnchor => Some(snap),
    }
}

/// Draft rows kept when a cycle starts: every committed row, or one fewer
/// on a chained cycle, whose first draft rewrites its anchor's row.
pub fn cycle_rows(committed: usize, chained: bool) -> Option<usize> {
    if chained {
        committed.checked_sub(1)
    } else {
        Some(committed)
    }
}

/// Trunk rows kept after a verify from `snap` with `accepted` drafts: the
/// anchor and the accepted drafts.
pub fn verify_keep(snap: usize, accepted: usize) -> usize {
    snap + accepted + 1
}

/// Trunk rows kept when `unemitted` (at most the accepted count) cycle
/// tokens were not emitted: the bonus was never a trunk row, the other
/// unemitted ones are accepted drafts. The last emitted token stays a
/// trunk row, so the draft cut stays within `WINDOW_SLACK`.
pub fn unemitted_keep(trunk: usize, unemitted: usize) -> usize {
    trunk.saturating_sub(unemitted.saturating_sub(1))
}

/// The `[m, d]` trunk outputs a commit of `m` ids pairs them with: the
/// cycle seed then the verify rows (Step A), or the verify rows alone
/// (chained).
fn commit_hiddens(
    anchor: MtpCommitAnchor,
    seed: &MxArray,
    verify: &MxArray,
    m: usize,
) -> Result<MxArray> {
    let d = verify.shape_at(2)?;
    let n = verify.shape_at(1)? as usize;
    let vh = verify.reshape(&[n as i64, d])?;
    match anchor {
        MtpCommitAnchor::IncludeAnchor => {
            let s = seed.reshape(&[1, d])?;
            match m {
                0 => Err(bad("a commit of no ids")),
                1 => Ok(s),
                _ if m - 1 <= n => {
                    MxArray::concatenate(&s, &vh.slice(&[0, 0], &[m as i64 - 1, d])?, 0)
                }
                _ => Err(bad(format!("{m} ids for {n} verify rows"))),
            }
        }
        MtpCommitAnchor::SkipAlreadyCommittedAnchor if m > 0 && m <= n => {
            vh.slice(&[0, 0], &[m as i64, d])
        }
        MtpCommitAnchor::SkipAlreadyCommittedAnchor => {
            Err(bad(format!("{m} ids for {n} verify rows")))
        }
    }
}

/// The per-turn MTP stepper over one `Lagged` sequence. `committed` counts
/// the draft rows that pair trunk outputs with committed tokens; rows past
/// it are drafts of this cycle.
pub(crate) struct Flat<'a> {
    model: &'a Model,
    mtp: &'a MtpLayer,
    seq: &'a mut Lagged,
    embedding: Embedding,
    committed: usize,
    snap: Option<usize>,
    draft_scope: Option<super::stats::DeferScope>,
    pending_draft: Option<DraftRollback>,
    #[cfg(feature = "test-hooks")]
    fail_next_commit_flush: bool,
    err: Option<Error>,
}

impl Drop for Flat<'_> {
    fn drop(&mut self) {
        let _ = self.flush_pending_commit();
    }
}

impl<'a> Flat<'a> {
    /// A stepper on a settled sequence (`trunk - 1` draft rows).
    fn begin(model: &'a Model, mtp: &'a MtpLayer, seq: &'a mut Lagged) -> Result<Self> {
        let trunk = seq.len();
        let draft = seq
            .draft()
            .ok_or_else(|| bad("the sequence has no draft"))?;
        if trunk == 0 || draft.len() + 1 != trunk || draft.seed(trunk - 1).is_none() {
            return Err(bad(format!(
                "a turn on a trunk of {trunk} with {} draft rows",
                draft.len()
            )));
        }
        Ok(Self {
            model,
            mtp,
            committed: draft.len(),
            embedding: mtp.embedding().clone(),
            seq,
            snap: None,
            draft_scope: None,
            pending_draft: None,
            #[cfg(feature = "test-hooks")]
            fail_next_commit_flush: false,
            err: None,
        })
    }

    fn flush_pending_commit(&mut self) -> Result<()> {
        if let Some(rb) = self.pending_draft.take() {
            #[cfg(feature = "test-hooks")]
            let injected_err = if rb.is_commit() && self.fail_next_commit_flush {
                self.fail_next_commit_flush = false;
                Some(bad("injected final deferred MTP commit flush failure"))
            } else {
                None
            };
            #[cfg(not(feature = "test-hooks"))]
            let injected_err: Option<Error> = None;
            let what = if rb.is_commit() {
                "hy_v4_flash MTP commit"
            } else {
                "hy_v4_flash MTP draft"
            };
            let res = match injected_err {
                Some(err) => Err(err),
                None => super::stats::flush(what),
            };
            self.draft_scope = None;
            if let Err(e) = res {
                crate::array::synchronize();
                if rb.is_commit() {
                    self.committed = rb.keep();
                }
                if let Ok(d) = self.draft_mut() {
                    rb.restore(d);
                }
                return Err(e);
            }
        }
        Ok(())
    }

    fn draft_mut(&mut self) -> Result<&mut Draft> {
        self.seq
            .parts()
            .1
            .ok_or_else(|| bad("the sequence has no draft"))
    }

    fn stash(&mut self, r: Result<()>) {
        if let Err(e) = r
            && self.err.is_none()
        {
            self.err = Some(e);
        }
    }

    fn cut_trunk(&mut self, keep: usize) -> Result<()> {
        let (trunk, draft) = self.seq.parts();
        if keep > trunk.len() {
            return Err(bad(format!("keep {keep} of a trunk of {}", trunk.len())));
        }
        trunk.truncate(keep)?;
        if let Some(d) = draft {
            d.seeds_mut().cut(keep);
        }
        Ok(())
    }
}

impl MtpStepper for Flat<'_> {
    fn embedding(&self) -> &Embedding {
        &self.embedding
    }

    fn committed_history_active(&self) -> bool {
        true
    }

    fn profiler_relabel(&self) -> Option<&'static str> {
        Some("hy4_mtp")
    }

    fn forward_with_hidden(
        &mut self,
        ids: &MxArray,
        _embedding: &Embedding,
    ) -> Result<(MxArray, MxArray, bool)> {
        self.flush_pending_commit()?;
        let token = ids.item_at_int32(0)? as u32;
        if self.draft_mut()?.len() != self.committed {
            return Err(bad("a main forward with draft rows held"));
        }
        let (logits, hidden) = self.seq.step(self.model, Some(self.mtp), token)?;
        let rows = self.draft_mut()?.len();
        self.committed = rows;
        let hidden = hidden.ok_or_else(|| bad("the trunk returned no hidden row"))?;
        Ok((logits, hidden, false))
    }

    fn draft_step(&mut self, prev_h: &MxArray, prev_emb: &MxArray) -> Result<(MxArray, MxArray)> {
        self.draft_step_with_persist(prev_h, prev_emb, true)
    }

    fn draft_step_with_persist(
        &mut self,
        prev_h: &MxArray,
        prev_emb: &MxArray,
        persist_state: bool,
    ) -> Result<(MxArray, MxArray)> {
        self.draft_scope
            .get_or_insert_with(super::stats::DeferScope::enter);
        let (model, mtp, committed) = (self.model, self.mtp, self.committed);
        if mtp.cuda_fast_active() && self.pending_draft.is_none() {
            let rb = {
                let d = self
                    .seq
                    .draft()
                    .ok_or_else(|| bad("the sequence has no draft"))?;
                DraftRollback::capture(d, LOOKAHEAD_MAX, false)?
            };
            self.pending_draft = Some(rb);
        }
        let d = self.draft_mut()?;
        // On a chained cycle `begin_cycle` cuts one row below `committed` and
        // `commit_mtp` reuses the row written by slot 0, so rows below
        // `committed` must persist both KV and indexer state.
        let persist = persist_state || d.len() < committed;
        mtp.draft_lazy_with_persist(model, d, prev_h, prev_emb, persist)
    }

    fn verify_step(
        &mut self,
        ids: &[u32],
        _embedding: &Embedding,
        depth: usize,
    ) -> Result<MtpVerifyOutput> {
        if ids.len() != depth + 1 || ids.len() > LOOKAHEAD_MAX {
            let _ = self.flush_pending_commit();
            self.draft_scope = None;
            return Err(bad(format!("{} verify ids at depth {depth}", ids.len())));
        }
        if self.seq.draft().is_none() {
            let _ = self.flush_pending_commit();
            self.draft_scope = None;
            return Err(bad("the sequence has no draft"));
        }
        // Keep `self.draft_scope` alive across `model.forward` so any deferred
        // `commit_lazy` / `draft_step` writes flush atomically alongside the
        // trunk verify forward inside one fallible `stats::eval(...)` while
        // `forward_trunk_cuda`'s rollback handles stay live.
        let prev_draft = self.pending_draft.take();
        let model = self.model;
        let start = self.seq.trunk().len();
        let want = Want {
            logits: Logits::All,
            hidden: true,
            topk: false,
        };
        let out = {
            let (trunk, _) = self.seq.parts();
            model.forward(trunk, ids, RowKind::Decode, want, None, None)
        };
        self.draft_scope = None;
        let out = match out {
            Ok(o) => o,
            Err(e) => {
                if let Some(rb) = prev_draft {
                    crate::array::synchronize();
                    if rb.is_commit() {
                        self.committed = rb.keep();
                    }
                    if let Ok(d) = self.draft_mut() {
                        rb.restore(d);
                    }
                }
                return Err(e);
            }
        };
        let n = ids.len() as i64;
        let shaped = out
            .logits
            .zip(out.hidden)
            .ok_or_else(|| bad("the verify returned no logits or hiddens"))
            .and_then(|(l, h)| {
                let seeds = Seeds::copies(&h, start)?;
                let (v, dim) = (l.shape_at(1)?, h.shape_at(1)?);
                Ok((l.reshape(&[1, n, v])?, h.reshape(&[1, n, dim])?, seeds))
            });
        let (trunk, draft) = self.seq.parts();
        let d = draft.ok_or_else(|| bad("the sequence has no draft"))?;
        match shaped {
            Ok((logits, hiddens, seeds)) => {
                d.seeds_mut().extend(seeds);
                Ok(MtpVerifyOutput { logits, hiddens })
            }
            Err(e) => {
                trunk.truncate(start)?;
                Err(e)
            }
        }
    }

    fn snapshot_main_linear(&mut self) {
        self.snap = Some(self.seq.len());
    }

    fn rollback(&mut self, accepted_drafts: usize, depth: usize) {
        if self.err.is_some() {
            return;
        }
        let r = match self.snap {
            Some(snap) if accepted_drafts <= depth => {
                self.cut_trunk(verify_keep(snap, accepted_drafts))
            }
            Some(_) => Err(bad(format!("{accepted_drafts} accepted of {depth} drafts"))),
            None => Err(bad("rollback without a snapshot")),
        };
        self.stash(r);
    }

    fn restore_and_replay_main(&mut self, _accepted: &[u32], _embedding: &Embedding) -> Result<()> {
        match self.err.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn commit_mtp(
        &mut self,
        anchor: MtpCommitAnchor,
        seed_h: &MxArray,
        verify_hiddens: &MxArray,
        committed_ids: &[u32],
        _k_accepted: usize,
        _embedding: &Embedding,
    ) -> Result<()> {
        let snap = self
            .snap
            .ok_or_else(|| bad("a commit without a snapshot"))?;
        let at = commit_row(anchor, snap);
        if at != Some(self.committed) {
            return Err(bad(format!(
                "a commit at row {at:?} after {} committed rows",
                self.committed
            )));
        }
        let hs = commit_hiddens(anchor, seed_h, verify_hiddens, committed_ids.len())?;
        let cuda_lazy = self.mtp.cuda_fast_active() && !super::stats::profiling();
        if cuda_lazy {
            self.draft_scope
                .get_or_insert_with(super::stats::DeferScope::enter);
        }
        let (model, mtp, keep) = (self.model, self.mtp, self.committed);
        let d = self.draft_mut()?;
        d.cut(keep)?;
        let pending_rb = if cuda_lazy {
            Some(DraftRollback::capture(d, committed_ids.len(), true)?)
        } else {
            None
        };
        let committed = if cuda_lazy {
            // Defer commit writes into `draft_scope` so they chain directly into
            // the next cycle's `draft_0..draft_k` and sync once at verify/flush.
            // Pre-commit GPU handles stay pinned in `pending_draft` until checked
            // evaluation succeeds.
            mtp.commit_lazy(model, d, &hs, committed_ids)
        } else {
            let _scope = super::stats::DeferScope::enter();
            mtp.commit(model, d, &hs, committed_ids)
                .and_then(|()| super::stats::flush("hy_v4_flash MTP commit"))
        };
        if let Err(e) = committed {
            if let Some(rb) = pending_rb {
                crate::array::synchronize();
                rb.restore(d);
                self.draft_scope = None;
                self.pending_draft = None;
            } else {
                let _ = d.cut(keep);
            }
            return Err(e);
        }
        let rows = d.len();
        self.committed = rows;
        if let Some(rb) = pending_rb {
            self.pending_draft = Some(rb);
        }
        Ok(())
    }

    fn begin_cycle(&mut self, chained_anchor: bool) {
        if !self
            .pending_draft
            .as_ref()
            .is_some_and(DraftRollback::is_commit)
        {
            self.draft_scope = None;
            self.pending_draft = None;
        }
        let r = match cycle_rows(self.committed, chained_anchor) {
            Some(keep) => self.draft_mut().and_then(|d| d.cut(keep)),
            None => Err(bad("a chained cycle with no committed row")),
        };
        self.stash(r);
    }

    /// `Ok(false)` past the slack or the context: the engine decodes the
    /// token AR instead.
    fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
        let trunk = self.seq.trunk();
        Ok(rows <= LOOKAHEAD_MAX && trunk.len() + rows <= trunk.cap())
    }

    fn eval_step(&self, token: &MxArray, logits: &MxArray, budget_forced: bool) {
        if budget_forced {
            MxArray::async_eval_arrays(&[token, logits]);
        } else {
            MxArray::async_eval_arrays(&[token]);
        }
    }

    fn eval_step_with_chained_hidden(&self, token: &MxArray, chained_h: &MxArray) {
        MxArray::async_eval_arrays(&[token, chained_h]);
    }

    fn rollback_unemitted(&mut self, unemitted: usize) {
        if let Err(e) = self.flush_pending_commit() {
            self.stash(Err(e));
        }
        let keep = unemitted_keep(self.seq.len(), unemitted);
        let committed = self.committed;
        let r = self.cut_trunk(keep).and_then(|()| {
            let d = self.draft_mut()?;
            let rows = committed
                .min(d.len())
                .min(d.index().len())
                .min(keep.saturating_sub(1));
            d.cut(rows)?;
            Ok(rows)
        });
        match r {
            Ok(rows) => self.committed = rows,
            Err(e) => self.stash(Err(e)),
        }
    }

    fn frontier(&self) -> Option<SpecFrontier> {
        Some(SpecFrontier {
            attn_tokens: self.seq.len() as u64,
            recurrent_tokens: None,
        })
    }

    fn take_replay_error(&mut self) -> Option<Error> {
        if let Err(e) = self.flush_pending_commit() {
            self.stash(Err(e));
        }
        self.err.take()
    }

    fn into_desynced(mut self) -> bool {
        self.flush_pending_commit().is_err()
    }
}

/// The per-turn MTP stepper of an exclusive paged turn over the active
/// owner. Each trunk forward is a one-owner wave, which also writes the MTP
/// rows it closes; draft rows past the trunk's last row are this cycle's
/// and go before the next wave.
pub(crate) struct Paged<'a> {
    inner: &'a mut Inner,
    seq: SeqId,
    embedding: Embedding,
    snap: Option<usize>,
    draft_scope: Option<super::stats::DeferScope>,
    err: Option<Error>,
}

impl<'a> Paged<'a> {
    fn begin(inner: &'a mut Inner) -> Result<Self> {
        let embedding = inner
            .drafter
            .as_mtp()
            .ok_or_else(|| bad("an MTP turn without the MTP layer"))?
            .embedding()
            .clone();
        let seq = inner
            .paged()?
            .owners
            .active()
            .ok_or_else(|| bad("a paged MTP turn without an active owner"))?;
        if inner.owner_len(seq) == 0 {
            return Err(bad("a paged MTP turn on an empty cell"));
        }
        inner.settle(seq)?;
        Ok(Self {
            inner,
            seq,
            embedding,
            snap: None,
            draft_scope: None,
            err: None,
        })
    }

    fn stash(&mut self, r: Result<()>) {
        if let Err(e) = r
            && self.err.is_none()
        {
            self.err = Some(e);
        }
    }

    /// One wave of `ids` with `logits`: `(logits, hidden)` of its rows.
    fn wave(&mut self, ids: &[u32], logits: Logits, hold_turn: bool) -> Result<(MxArray, MxArray)> {
        let out = self
            .inner
            .mtp_wave(&[(self.seq, ids)], logits, hold_turn)?
            .into_iter()
            .next()
            .ok_or_else(|| bad("the wave returned no owner"))?;
        out.logits
            .zip(out.hidden)
            .ok_or_else(|| bad("the wave returned no logits or hiddens"))
    }
}

impl MtpStepper for Paged<'_> {
    fn embedding(&self) -> &Embedding {
        &self.embedding
    }

    fn committed_history_active(&self) -> bool {
        true
    }

    fn profiler_relabel(&self) -> Option<&'static str> {
        Some("hy4_mtp")
    }

    fn forward_with_hidden(
        &mut self,
        ids: &MxArray,
        _embedding: &Embedding,
    ) -> Result<(MxArray, MxArray, bool)> {
        let token = ids.item_at_int32(0)? as u32;
        let (logits, hidden) = self.wave(&[token], Logits::Last, true)?;
        Ok((logits, hidden, false))
    }

    fn draft_step(&mut self, prev_h: &MxArray, prev_emb: &MxArray) -> Result<(MxArray, MxArray)> {
        self.draft_step_with_persist(prev_h, prev_emb, true)
    }

    fn draft_step_with_persist(
        &mut self,
        prev_h: &MxArray,
        prev_emb: &MxArray,
        persist_state: bool,
    ) -> Result<(MxArray, MxArray)> {
        self.draft_scope
            .get_or_insert_with(super::stats::DeferScope::enter);
        self.inner
            .draft_row_lazy_with_persist(self.seq, prev_h, prev_emb, persist_state)
    }

    fn verify_step(
        &mut self,
        ids: &[u32],
        _embedding: &Embedding,
        depth: usize,
    ) -> Result<MtpVerifyOutput> {
        if ids.len() != depth + 1 || ids.len() > LOOKAHEAD_MAX {
            self.draft_scope = None;
            return Err(bad(format!("{} verify ids at depth {depth}", ids.len())));
        }
        let start = self.inner.owner_len(self.seq);
        let wave = self.wave(ids, Logits::All, false);
        self.draft_scope = None;
        let (logits, hidden) = wave?;
        let shaped = verify_output(&logits, &hidden, ids.len() as i64);
        if shaped.is_err() {
            let _ = self.inner.cut_owner(self.seq, start);
        }
        shaped
    }

    fn snapshot_main_linear(&mut self) {
        self.snap = Some(self.inner.owner_len(self.seq));
    }

    fn rollback(&mut self, accepted_drafts: usize, depth: usize) {
        if self.err.is_some() {
            return;
        }
        let r = match self.snap {
            Some(snap) if accepted_drafts <= depth => self
                .inner
                .cut_owner(self.seq, verify_keep(snap, accepted_drafts)),
            Some(_) => Err(bad(format!("{accepted_drafts} accepted of {depth} drafts"))),
            None => Err(bad("rollback without a snapshot")),
        };
        self.stash(r);
    }

    fn restore_and_replay_main(&mut self, _accepted: &[u32], _embedding: &Embedding) -> Result<()> {
        match self.err.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// The verify wave already wrote the exact MTP rows of every verify
    /// row; the rollback's cut keeps the committed ones.
    fn commit_mtp(
        &mut self,
        _anchor: MtpCommitAnchor,
        _seed_h: &MxArray,
        _verify_hiddens: &MxArray,
        committed_ids: &[u32],
        _k_accepted: usize,
        _embedding: &Embedding,
    ) -> Result<()> {
        if self.snap.is_none() || committed_ids.is_empty() {
            return Err(bad("a commit without a snapshot or ids"));
        }
        Ok(())
    }

    fn begin_cycle(&mut self, _chained_anchor: bool) {
        self.draft_scope = None;
        let r = self.inner.settle(self.seq);
        self.stash(r);
    }

    /// `Ok(false)` past the slack, the row cap or the context: the engine
    /// decodes the token AR instead.
    fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
        self.inner.reserve_rows(self.seq, rows)
    }

    fn eval_step(&self, token: &MxArray, logits: &MxArray, budget_forced: bool) {
        if budget_forced {
            MxArray::async_eval_arrays(&[token, logits]);
        } else {
            MxArray::async_eval_arrays(&[token]);
        }
    }

    fn eval_step_with_chained_hidden(&self, token: &MxArray, chained_h: &MxArray) {
        MxArray::async_eval_arrays(&[token, chained_h]);
    }

    fn rollback_unemitted(&mut self, unemitted: usize) {
        let keep = unemitted_keep(self.inner.owner_len(self.seq), unemitted);
        let r = self.inner.cut_owner(self.seq, keep);
        self.stash(r);
    }

    fn frontier(&self) -> Option<SpecFrontier> {
        Some(SpecFrontier {
            attn_tokens: self.inner.owner_len(self.seq) as u64,
            recurrent_tokens: None,
        })
    }

    fn take_replay_error(&mut self) -> Option<Error> {
        self.err.take()
    }

    fn into_desynced(self) -> bool {
        false
    }
}

/// A verify's `logits [n, vocab]` and `hidden [n, d]` as one owner's
/// `[1, n, ..]`.
fn verify_output(logits: &MxArray, hidden: &MxArray, n: i64) -> Result<MtpVerifyOutput> {
    let (v, d) = (logits.shape_at(1)?, hidden.shape_at(1)?);
    Ok(MtpVerifyOutput {
        logits: logits.reshape(&[1, n, v])?,
        hiddens: hidden.reshape(&[1, n, d])?,
    })
}

enum StepperInner<'a> {
    Flat(Flat<'a>),
    Paged(Paged<'a>),
}

mod stepper_vis {
    use super::StepperInner;

    /// The MTP stepper of a turn: flat or paged, by the load's mode.
    pub struct Stepper<'a>(pub(super) StepperInner<'a>);
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use stepper_vis::Stepper;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use stepper_vis::Stepper;

impl<'a> Stepper<'a> {
    /// A flat stepper on a settled sequence (`trunk - 1` draft rows).
    pub fn begin(model: &'a Model, mtp: &'a MtpLayer, seq: &'a mut Lagged) -> Result<Self> {
        Flat::begin(model, mtp, seq).map(|s| Self(StepperInner::Flat(s)))
    }

    /// A paged stepper on `inner`'s active owner.
    pub fn paged(inner: &'a mut Inner) -> Result<Self> {
        Paged::begin(inner).map(|s| Self(StepperInner::Paged(s)))
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn arm_next_commit_flush_failure(&mut self) {
        if let StepperInner::Flat(s) = &mut self.0 {
            s.fail_next_commit_flush = true;
        }
    }
}

impl MtpStepper for Stepper<'_> {
    fn embedding(&self) -> &Embedding {
        match &self.0 {
            StepperInner::Flat(s) => s.embedding(),
            StepperInner::Paged(s) => s.embedding(),
        }
    }

    fn committed_history_active(&self) -> bool {
        match &self.0 {
            StepperInner::Flat(s) => s.committed_history_active(),
            StepperInner::Paged(s) => s.committed_history_active(),
        }
    }

    fn profiler_relabel(&self) -> Option<&'static str> {
        match &self.0 {
            StepperInner::Flat(s) => s.profiler_relabel(),
            StepperInner::Paged(s) => s.profiler_relabel(),
        }
    }

    fn forward_with_hidden(
        &mut self,
        ids: &MxArray,
        embedding: &Embedding,
    ) -> Result<(MxArray, MxArray, bool)> {
        match &mut self.0 {
            StepperInner::Flat(s) => s.forward_with_hidden(ids, embedding),
            StepperInner::Paged(s) => s.forward_with_hidden(ids, embedding),
        }
    }

    fn draft_step(&mut self, prev_h: &MxArray, prev_emb: &MxArray) -> Result<(MxArray, MxArray)> {
        match &mut self.0 {
            StepperInner::Flat(s) => s.draft_step(prev_h, prev_emb),
            StepperInner::Paged(s) => s.draft_step(prev_h, prev_emb),
        }
    }

    fn draft_step_with_persist(
        &mut self,
        prev_h: &MxArray,
        prev_emb: &MxArray,
        persist_state: bool,
    ) -> Result<(MxArray, MxArray)> {
        match &mut self.0 {
            StepperInner::Flat(s) => s.draft_step_with_persist(prev_h, prev_emb, persist_state),
            StepperInner::Paged(s) => s.draft_step_with_persist(prev_h, prev_emb, persist_state),
        }
    }

    fn verify_step(
        &mut self,
        ids: &[u32],
        embedding: &Embedding,
        depth: usize,
    ) -> Result<MtpVerifyOutput> {
        match &mut self.0 {
            StepperInner::Flat(s) => s.verify_step(ids, embedding, depth),
            StepperInner::Paged(s) => s.verify_step(ids, embedding, depth),
        }
    }

    fn snapshot_main_linear(&mut self) {
        match &mut self.0 {
            StepperInner::Flat(s) => s.snapshot_main_linear(),
            StepperInner::Paged(s) => s.snapshot_main_linear(),
        }
    }

    fn rollback(&mut self, accepted_drafts: usize, depth: usize) {
        match &mut self.0 {
            StepperInner::Flat(s) => s.rollback(accepted_drafts, depth),
            StepperInner::Paged(s) => s.rollback(accepted_drafts, depth),
        }
    }

    fn restore_and_replay_main(&mut self, accepted: &[u32], embedding: &Embedding) -> Result<()> {
        match &mut self.0 {
            StepperInner::Flat(s) => s.restore_and_replay_main(accepted, embedding),
            StepperInner::Paged(s) => s.restore_and_replay_main(accepted, embedding),
        }
    }

    fn commit_mtp(
        &mut self,
        anchor: MtpCommitAnchor,
        seed_h: &MxArray,
        verify_hiddens: &MxArray,
        committed_ids: &[u32],
        k_accepted: usize,
        embedding: &Embedding,
    ) -> Result<()> {
        match &mut self.0 {
            StepperInner::Flat(s) => s.commit_mtp(
                anchor,
                seed_h,
                verify_hiddens,
                committed_ids,
                k_accepted,
                embedding,
            ),
            StepperInner::Paged(s) => s.commit_mtp(
                anchor,
                seed_h,
                verify_hiddens,
                committed_ids,
                k_accepted,
                embedding,
            ),
        }
    }

    fn begin_cycle(&mut self, chained_anchor: bool) {
        match &mut self.0 {
            StepperInner::Flat(s) => s.begin_cycle(chained_anchor),
            StepperInner::Paged(s) => s.begin_cycle(chained_anchor),
        }
    }

    fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
        match &mut self.0 {
            StepperInner::Flat(s) => s.reserve_cycle_lookahead(rows),
            StepperInner::Paged(s) => s.reserve_cycle_lookahead(rows),
        }
    }

    fn eval_step(&self, token: &MxArray, logits: &MxArray, budget_forced: bool) {
        match &self.0 {
            StepperInner::Flat(s) => s.eval_step(token, logits, budget_forced),
            StepperInner::Paged(s) => s.eval_step(token, logits, budget_forced),
        }
    }

    fn eval_step_with_chained_hidden(&self, token: &MxArray, chained_h: &MxArray) {
        match &self.0 {
            StepperInner::Flat(s) => s.eval_step_with_chained_hidden(token, chained_h),
            StepperInner::Paged(s) => s.eval_step_with_chained_hidden(token, chained_h),
        }
    }

    fn rollback_unemitted(&mut self, unemitted: usize) {
        match &mut self.0 {
            StepperInner::Flat(s) => s.rollback_unemitted(unemitted),
            StepperInner::Paged(s) => s.rollback_unemitted(unemitted),
        }
    }

    fn frontier(&self) -> Option<SpecFrontier> {
        match &self.0 {
            StepperInner::Flat(s) => s.frontier(),
            StepperInner::Paged(s) => s.frontier(),
        }
    }

    fn take_replay_error(&mut self) -> Option<Error> {
        match &mut self.0 {
            StepperInner::Flat(s) => s.take_replay_error(),
            StepperInner::Paged(s) => s.take_replay_error(),
        }
    }

    fn into_desynced(self) -> bool {
        match self.0 {
            StepperInner::Flat(s) => s.into_desynced(),
            StepperInner::Paged(s) => s.into_desynced(),
        }
    }
}

impl FlatMtpBackend for Inner {}

/// One whole MTP turn: delegates to the engine-owned [`run_flat_mtp_turn`].
pub(crate) fn run_turn<B: FlatMtpBackend>(
    backend: &mut B,
    args: &mut WholeTurnArgs<'_>,
) -> Result<TurnOutput> {
    run_flat_mtp_turn(backend, args)
}

// ---------------------------------------------------------------------------
// Exclusive DFly2-B6 DSpark steppers (paged & flat)
// ---------------------------------------------------------------------------

fn dfly2_bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 DFly2 decode: {msg}"))
}

/// Returns the sparse top-k support width (`1..=64`) when a stochastic DFly2
/// proposal should emit compact device sparse rows (`device_draft_sparse`) for
/// the fused sampled-rows verifier kernel (`submit_sampled_rows`) instead of
/// dense `[vocab]` rows.
pub(crate) fn dfly2_sparse_top_k(params: &ChatParams, greedy: bool) -> Option<usize> {
    if greedy || !crate::engine::dspark_turn::sampled_rows_take(params) {
        return None;
    }
    let k = usize::try_from(params.sampling_config.and_then(|c| c.top_k).unwrap_or(0)).ok()?;
    (1..=64).contains(&k).then_some(k)
}

/// Flat-mode DFly2 conditioning seed captured on the final prefill chunk or
/// last committed verify row.
pub(crate) struct FlatDfly2Seed {
    pub pos: usize,
    pub h_prev: MxArray,
    /// Logical key row indices `[1, kmax]` i32 per `target_kv_layers` entry.
    pub topk_rows: Vec<MxArray>,
}

/// Uncommitted flat-mode verify capture awaiting `DsparkStepper::commit`.
pub(crate) struct FlatDfly2VerifyCapture {
    pub start: usize,
    pub rows: usize,
    pub hidden: MxArray,
    pub topk_rows: Vec<MxArray>,
}

/// Per-turn flat-mode DFly2 conditioning state owned by [`Inner`].
#[derive(Default)]
pub(crate) struct FlatDfly2State {
    pub seed: Option<FlatDfly2Seed>,
    pub pending_verify: Option<FlatDfly2VerifyCapture>,
}

/// Exclusive paged-mode DFly2 stepper driven by `run_paged_dspark_turn`.
pub(crate) struct Dfly2Paged<'a> {
    inner: &'a mut Inner,
    seq: SeqId,
}

impl<'a> Dfly2Paged<'a> {
    fn begin(inner: &'a mut Inner) -> Result<Self> {
        if !inner.drafter.is_dfly2() {
            return Err(dfly2_bad("paged DFly2 turn without a DFly2 drafter"));
        }
        let seq = inner
            .paged()?
            .owners
            .active()
            .ok_or_else(|| dfly2_bad("paged DFly2 turn without an active owner"))?;
        Ok(Self { inner, seq })
    }
}

impl DsparkStepper for Dfly2Paged<'_> {
    fn device_sampled_rows(&self) -> bool {
        true
    }

    fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
        self.inner.reserve_rows(self.seq, rows)
    }

    fn propose(
        &mut self,
        anchor_id: u32,
        max_len: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
    ) -> Result<DsparkProposal> {
        self.inner
            .propose_dfly2_one(self.seq, anchor_id, max_len, params, rng)
    }

    fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
        let start = self.inner.owner_len(self.seq);
        let row = ScheduledVerifyRow {
            seq_id: self.seq,
            first_position: u32::try_from(start).map_err(|_| dfly2_bad("position exceeds u32"))?,
            tokens: verify_ids.to_vec(),
            speculative: true,
        };
        let logits = self.inner.verify_scheduled(&[row])?;
        // `verify_scheduled` returns `[rows, 1, vocab]`; `DsparkVerifyOutput` expects `[1, rows, vocab]`.
        Ok(DsparkVerifyOutput {
            logits: logits.transpose(Some(&[1, 0, 2]))?,
        })
    }

    fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
        if keep > total_written {
            return Err(dfly2_bad(format!(
                "commit keep {keep} exceeds total_written {total_written}"
            )));
        }
        self.inner.close_verify(self.seq, keep)
    }

    fn eval_boundary(&self, token: &MxArray) {
        MxArray::async_eval_arrays(&[token]);
    }
}

/// Exclusive flat-mode DFly2 stepper driven by `run_flat_dspark_turn`.
pub(crate) struct Dfly2Flat<'a> {
    inner: &'a mut Inner,
}

impl<'a> Dfly2Flat<'a> {
    fn begin(inner: &'a mut Inner) -> Result<Self> {
        if !inner.drafter.is_dfly2() {
            return Err(dfly2_bad("flat DFly2 turn without a DFly2 drafter"));
        }
        Ok(Self { inner })
    }
}

impl DsparkStepper for Dfly2Flat<'_> {
    fn device_sampled_rows(&self) -> bool {
        true
    }

    fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
        let trunk = self.inner.conv.seq().trunk();
        Ok(rows <= LOOKAHEAD_MAX && trunk.len() + rows <= trunk.cap())
    }

    fn propose(
        &mut self,
        anchor_id: u32,
        max_len: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
    ) -> Result<DsparkProposal> {
        if max_len == 0 {
            return Ok(DsparkProposal {
                draft_ids: Vec::new(),
                device_draft_ids: None,
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            });
        }
        let dfly2 = self
            .inner
            .drafter
            .as_dfly2()
            .ok_or_else(|| dfly2_bad("missing DFly2 drafter"))?;
        let target_layers = &dfly2.config().target_kv_layers;
        let trunk = self.inner.conv.seq().trunk();
        let pos = trunk.len();

        let (h_prev, target_kv): (Option<&MxArray>, Vec<TargetLayerKv<'_>>) = if pos == 0 {
            (None, vec![TargetLayerKv::Empty; target_layers.len()])
        } else {
            let seed = self
                .inner
                .flat_dfly2
                .as_ref()
                .and_then(|s| s.seed.as_ref())
                .ok_or_else(|| dfly2_bad(format!("missing flat DFly2 seed at pos {pos}")))?;
            if seed.pos != pos {
                return Err(dfly2_bad(format!(
                    "stale flat DFly2 seed at pos {} for trunk len {pos}",
                    seed.pos
                )));
            }
            if seed.topk_rows.len() != target_layers.len() {
                return Err(dfly2_bad(format!(
                    "flat DFly2 seed topk len {} != {}",
                    seed.topk_rows.len(),
                    target_layers.len()
                )));
            }
            let mut kv_views = Vec::with_capacity(target_layers.len());
            for (li, &layer_idx) in target_layers.iter().enumerate() {
                let st = trunk
                    .layers()
                    .get(layer_idx)
                    .ok_or_else(|| dfly2_bad(format!("missing trunk layer {layer_idx}")))?;
                match &st.cache {
                    LayerCache::Latent(buf) => {
                        kv_views.push(TargetLayerKv::Present {
                            keys: KeyRows::Whole(buf.rows()?),
                            topk: &seed.topk_rows[li],
                        });
                    }
                    LayerCache::Window(_) => {
                        return Err(dfly2_bad(format!(
                            "target layer {layer_idx} is sliding, expected indexed"
                        )));
                    }
                }
            }
            (Some(&seed.h_prev), kv_views)
        };

        let target_cfg = params.sampling_config.unwrap_or_default();
        let greedy = crate::sampling::is_greedy_temperature(target_cfg.temperature.unwrap_or(1.0));
        let sampling = if greedy {
            Dfly2LaneSampling::Greedy
        } else {
            Dfly2LaneSampling::Stochastic {
                config: target_cfg,
                rng,
                sparse_top_k: dfly2_sparse_top_k(params, greedy),
            }
        };
        let rope_pos = u64::try_from(
            (pos as i64)
                .checked_add(trunk.rope_delta())
                .ok_or_else(|| dfly2_bad("flat DFly2 rope_pos overflow"))?,
        )
        .map_err(|_| dfly2_bad("flat DFly2 negative rope_pos"))?;
        let mut lane = Dfly2LaneInput {
            anchor: anchor_id,
            cache_len: pos,
            rope_pos,
            h_prev,
            target_kv: &target_kv,
            max_drafts: max_len.min(dfly2.max_drafts()),
            sampling,
        };
        let weights = self.inner.store.model.weights();
        let prop = dfly2.propose_one(weights.token_embd(), weights.output(), &mut lane)?;
        Ok(DsparkProposal {
            draft_ids: prop.draft_ids,
            device_draft_ids: None,
            device_draft_sparse: prop.device_draft_sparse,
            draft_dists: prop.draft_dists,
            draft_sparse_dists: prop.draft_sparse_dists,
            keep_probabilities: None,
        })
    }

    fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
        if verify_ids.is_empty() || verify_ids.len() > LOOKAHEAD_MAX {
            return Err(dfly2_bad(format!(
                "{} verify ids outside 1..={LOOKAHEAD_MAX}",
                verify_ids.len()
            )));
        }
        let target_layers = self
            .inner
            .drafter
            .as_dfly2()
            .ok_or_else(|| dfly2_bad("missing DFly2 drafter"))?
            .config()
            .target_kv_layers
            .clone();
        let (trunk, draft) = self.inner.conv.seq_mut().parts();
        if draft.is_some() {
            return Err(dfly2_bad("flat DFly2 verify on sequence with MTP draft"));
        }
        let start = trunk.len();
        let want = Want {
            logits: Logits::All,
            hidden: true,
            topk: true,
        };
        let capture = TopkCapture {
            layers: &target_layers,
            last_row_only: false,
        };
        let out = self.inner.store.model.forward_with_topk(
            trunk,
            verify_ids,
            RowKind::Decode,
            want,
            None,
            None,
            Some(capture),
        )?;
        let n = verify_ids.len();
        let prepared = (|| -> Result<(MxArray, FlatDfly2VerifyCapture)> {
            let l = out
                .logits
                .ok_or_else(|| dfly2_bad("flat DFly2 verify returned no logits"))?;
            let h = out
                .hidden
                .ok_or_else(|| dfly2_bad("flat DFly2 verify returned no hidden states"))?;
            let topk_rows = extract_ordered_topk(&out.topk, &target_layers, n)?;
            let vocab = l.shape_at(1)?;
            let logits = l.reshape(&[1, n as i64, vocab])?;
            Ok((
                logits,
                FlatDfly2VerifyCapture {
                    start,
                    rows: n,
                    hidden: h,
                    topk_rows,
                },
            ))
        })();
        match prepared {
            Ok((logits, cap)) => {
                self.inner
                    .flat_dfly2
                    .get_or_insert_with(FlatDfly2State::default)
                    .pending_verify = Some(cap);
                Ok(DsparkVerifyOutput { logits })
            }
            Err(e) => {
                let _ = self.inner.conv.seq_mut().truncate(start);
                Err(e)
            }
        }
    }

    fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
        let cap = self
            .inner
            .flat_dfly2
            .as_mut()
            .and_then(|s| s.pending_verify.take())
            .ok_or_else(|| dfly2_bad("flat DFly2 commit with no pending verify"))?;
        if cap.rows != total_written || keep > total_written {
            let _ = self.inner.conv.seq_mut().truncate(cap.start);
            return Err(dfly2_bad(format!(
                "flat DFly2 commit keep={keep} total={total_written} vs open rows={}",
                cap.rows
            )));
        }
        let target_len = cap.start + keep;
        self.inner.conv.seq_mut().truncate(target_len)?;
        if keep > 0 {
            let row_idx = keep - 1;
            let h_prev = row_slice(&cap.hidden, row_idx)?;
            let mut topk_rows = Vec::with_capacity(cap.topk_rows.len());
            for t in &cap.topk_rows {
                topk_rows.push(row_slice(t, row_idx)?);
            }
            self.inner
                .flat_dfly2
                .get_or_insert_with(FlatDfly2State::default)
                .seed = Some(FlatDfly2Seed {
                pos: target_len,
                h_prev,
                topk_rows,
            });
        }
        self.inner.flat_tick();
        Ok(())
    }

    fn eval_boundary(&self, token: &MxArray) {
        MxArray::async_eval_arrays(&[token]);
    }
}

mod dfly2_stepper_vis {
    use super::*;

    /// Unified per-turn DFly2 DSpark stepper: paged or flat.
    #[allow(private_interfaces)]
    pub enum Dfly2Stepper<'a> {
        Paged(Dfly2Paged<'a>),
        Flat(Dfly2Flat<'a>),
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use dfly2_stepper_vis::Dfly2Stepper;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use dfly2_stepper_vis::Dfly2Stepper;

impl DsparkStepper for Dfly2Stepper<'_> {
    fn device_sampled_rows(&self) -> bool {
        match self {
            Self::Paged(s) => s.device_sampled_rows(),
            Self::Flat(s) => s.device_sampled_rows(),
        }
    }

    fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
        match self {
            Self::Paged(s) => s.reserve_cycle_lookahead(rows),
            Self::Flat(s) => s.reserve_cycle_lookahead(rows),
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
            Self::Paged(s) => s.propose(anchor_id, max_len, params, rng),
            Self::Flat(s) => s.propose(anchor_id, max_len, params, rng),
        }
    }

    fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
        match self {
            Self::Paged(s) => s.verify(verify_ids),
            Self::Flat(s) => s.verify(verify_ids),
        }
    }

    fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
        match self {
            Self::Paged(s) => s.commit(keep, total_written),
            Self::Flat(s) => s.commit(keep, total_written),
        }
    }

    fn eval_boundary(&self, token: &MxArray) {
        match self {
            Self::Paged(s) => s.eval_boundary(token),
            Self::Flat(s) => s.eval_boundary(token),
        }
    }
}

impl DsparkBackend for Inner {
    type DsparkDecode<'a>
        = Dfly2Stepper<'a>
    where
        Self: 'a;

    fn begin_dspark_decode(&mut self, _block_size: usize) -> Result<Self::DsparkDecode<'_>> {
        if self.paged.is_some() {
            Dfly2Paged::begin(self).map(Dfly2Stepper::Paged)
        } else {
            Dfly2Flat::begin(self).map(Dfly2Stepper::Flat)
        }
    }
}

impl PagedDsparkBackend for Inner {
    fn paged_prefill_with_draft_state(
        &mut self,
        suffix_tokens: &[u32],
        _prefix: &Self::PrefixState,
        stream: Stream,
    ) -> Result<MxArray> {
        let _ctx = crate::stream::StreamContext::new(stream);
        let seq = self
            .paged()?
            .owners
            .active()
            .ok_or_else(|| dfly2_bad("paged DFly2 prefill without an active owner"))?;
        self.prefill_rows_dfly2(seq, suffix_tokens)
    }

    fn dspark_block_size(&self) -> Result<usize> {
        self.drafter
            .as_dfly2()
            .map(|d| d.max_drafts())
            .ok_or_else(|| dfly2_bad("paged DFly2 turn without a DFly2 drafter"))
    }

    fn paged_spec_seq_id(&self) -> u32 {
        self.paged
            .as_ref()
            .and_then(|p| p.owners.active())
            .unwrap_or(0)
    }
}

impl FlatDsparkBackend for Inner {
    fn prepare_flat_dspark_turn(
        &mut self,
        tokens: &[u32],
        params: &ChatParams,
        is_delta: bool,
    ) -> Result<FlatDsparkPrefix> {
        let block_size = self
            .drafter
            .as_dfly2()
            .map(|d| d.max_drafts())
            .ok_or_else(|| dfly2_bad("flat DFly2 turn without a DFly2 drafter"))?;
        if self
            .cancel
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
        {
            return Err(Error::from_reason(PREFILL_CANCELLED));
        }
        self.set_turn_salt(params.cache_salt);
        let hit = self.verify_cache_prefix(tokens, params.reuse_cache);
        let (prefill_tokens, cached_prefix_len, prior_cached_len) = if hit > 0 && hit < tokens.len()
        {
            (tokens[hit..].to_vec(), hit, if is_delta { hit } else { 0 })
        } else {
            self.reset_caches(ResetScope::PrefixMiss)?;
            (tokens.to_vec(), 0, 0)
        };
        Ok(FlatDsparkPrefix {
            prefill_tokens,
            cached_prefix_len,
            prior_cached_len,
            block_size,
        })
    }

    fn flat_prefill_with_draft_state(
        &mut self,
        prefix: &FlatDsparkPrefix,
        stream: Stream,
    ) -> Result<MxArray> {
        self.flat_prefill_dfly2(&prefix.prefill_tokens, stream)
    }

    fn fail_closed_flat_dspark(&mut self, error: Error) -> Error {
        self.flat_dfly2 = None;
        if error.reason != PREFILL_CANCELLED
            && let Err(e) = self.reset_caches(ResetScope::Command)
        {
            self.fresh(&e);
        }
        error
    }

    fn finish_flat_dspark_turn(
        &mut self,
        tokens: &[u32],
        generated_tokens: &[u32],
        finish_reason: &str,
        _last_in_cache: bool,
        is_delta: bool,
        reuse_cache: bool,
        _stream: Stream,
    ) -> Result<()> {
        self.flat_dfly2 = None;
        self.save_cache_state(SaveStateArgs {
            reuse_cache,
            is_delta,
            has_images: false,
            generated_tokens,
            finish_reason,
            save_tokens: tokens,
            save_expanded_tokens: None,
            image_cache_key: 0,
        });
        Ok(())
    }
}
