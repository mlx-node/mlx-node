//! Paged, owner-isolated DFlash2 (1.5) and legacy DFlash (1.0) context and target verification.
use super::{MuseGlimmerInner, MusePagedSettle};
use crate::array::{DType, MxArray};
use crate::engine::backend::{DsparkProposal, SpecFrontier};
use crate::engine::hybrid_scheduler::{
    ScheduledProposalRequest, ScheduledVerifyCommit, ScheduledVerifyRow,
};
use crate::engine::params::ChatParams;
use crate::engine::scheduled_verify::{ScheduledDraftVerify, ScheduledVerifyBatch};
use crate::engine::spec_paged::SpecPagedCache;
use crate::models::gemma4::dspark::DsparkTap;
use crate::models::muse_glimmer::decoder_layer::MuseGlimmerDecoderLayer;
use crate::models::muse_glimmer::dflash::DFlashContextCache;
use crate::models::muse_glimmer::dflash2::{
    BatchedMuseDflash2Lane, MuseDflash2Context, MuseGlimmerTargetView, empty_proposal,
};
use crate::models::qwen3_5::dflash2::{DFlash2AppendRollback, DFlash2ContextCache};
use crate::models::muse_glimmer::kv_cache::PagedWindowSlot;
use crate::nn::rms_norm_unscaled;
use crate::transformer::paged_kv_cache_adapter::{PagedRaggedRow, SeqId};
use napi::bindgen_prelude::{Error, Result};

/// Maximum speculative lanes stacked into one DFlash2 batched proposal/append wave.
pub const MUSE_WAVE_LANES: usize = 4;

pub(crate) enum ScheduledDraftContext {
    Dflash2(Box<MuseDflash2Context>),
    Legacy(DFlashContextCache),
}

impl ScheduledDraftContext {
    pub(crate) fn logical_len(&self) -> i32 {
        match self {
            Self::Dflash2(ctx) => ctx.committed_len(),
            Self::Legacy(ctx) => ctx.logical_len(),
        }
    }

    pub(crate) fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Self::Dflash2(ctx) = self {
            ctx.collect_arrays(out);
        }
    }

    pub(crate) fn buffer_bytes(&self) -> u64 {
        match self {
            Self::Dflash2(ctx) => ctx.buffer_bytes(),
            Self::Legacy(_) => 0,
        }
    }
}

pub(crate) struct ScheduledDFlashState {
    pub(crate) context: ScheduledDraftContext,
    pub(crate) open_verify_tokens: Option<Vec<u32>>,
}

impl ScheduledDFlashState {
    pub(crate) fn logical_len(&self) -> i32 {
        self.context.logical_len()
    }
}

pub struct MuseSpecPagedCache<'a>(&'a mut MuseGlimmerInner);

impl<'a> MuseSpecPagedCache<'a> {
    pub(crate) fn new(inner: &'a mut MuseGlimmerInner) -> Self {
        Self(inner)
    }
}

impl SpecPagedCache for MuseSpecPagedCache<'_> {
    fn reserve_lookahead(&mut self, seq: u32, rows: usize) -> std::result::Result<bool, String> {
        let paged = self.0.paged.as_mut().ok_or("Muse paged runtime missing")?;
        match paged.coordinator.reserve_rows_all(
            seq,
            u32::try_from(rows).map_err(|_| "verify width overflow")?,
        ) {
            Ok(_) => Ok(true),
            Err(error) if error.starts_with("context_length_exceeded:") => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn record_rows(&mut self, seq: u32, tokens: &[u32]) -> std::result::Result<(), String> {
        self.0
            .paged
            .as_mut()
            .ok_or("Muse paged runtime missing")?
            .coordinator
            .record_tokens_all(seq, tokens)
    }

    fn patch_recorded_tokens(
        &mut self,
        seq: u32,
        tokens: &[u32],
    ) -> std::result::Result<(), String> {
        self.0
            .paged
            .as_mut()
            .ok_or("Muse paged runtime missing")?
            .coordinator
            .patch_last_recorded_tokens_all(seq, tokens)
    }

    fn rollback_rows(&mut self, seq: u32, rows: usize) -> std::result::Result<(), String> {
        self.0
            .paged
            .as_mut()
            .ok_or("Muse paged runtime missing")?
            .coordinator
            .rollback_last_tokens_all(
                seq,
                u32::try_from(rows).map_err(|_| "rollback width overflow")?,
            )
    }

    fn settle_committed(&mut self, seq: u32, tokens: u64) -> std::result::Result<(), String> {
        let tokens = u32::try_from(tokens).map_err(|_| "committed frontier overflow")?;
        self.0
            .settle_paged_kv_step(seq, MusePagedSettle::Committed(tokens))
            .map_err(|error| error.reason)
    }

    fn settle_captures_durable_state(&self) -> bool {
        true
    }

    fn frontier(&self, seq: u32) -> Option<SpecFrontier> {
        self.0.paged.as_ref()?.coordinator.spec_frontier(seq)
    }
}

#[inline]
fn scheduled_async_overlap_available() -> bool {
    crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available()
}

/// Target of a commit-time draft-state evaluation (used for per-lane fault isolation
/// and test-hook failure injection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitDraftEvalTarget {
    Batch,
    DraftWindow(SeqId),
    DraftContext(SeqId),
}

#[cfg(any(test, feature = "test-hooks"))]
type CommitDraftEvalHook = Box<dyn FnMut(CommitDraftEvalTarget) -> Result<()>>;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_COMMIT_DRAFT_EVAL_HOOK: std::cell::RefCell<Option<CommitDraftEvalHook>> =
        std::cell::RefCell::new(None);
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn set_commit_draft_eval_hook_for_test(
    hook: Option<Box<dyn FnMut(CommitDraftEvalTarget) -> Result<()>>>,
) {
    TEST_COMMIT_DRAFT_EVAL_HOOK.with(|slot| {
        *slot.borrow_mut() = hook;
    });
}

fn flush_commit_draft_arrays(
    arrays: &[&MxArray],
    async_overlap: bool,
    target: CommitDraftEvalTarget,
) -> Result<()> {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        let injected = TEST_COMMIT_DRAFT_EVAL_HOOK.with(|slot| {
            slot.borrow_mut()
                .as_mut()
                .map(|hook| hook(target))
        });
        if let Some(res) = injected {
            res?;
        }
    }

    if arrays.is_empty() {
        return Ok(());
    }
    let context = match target {
        CommitDraftEvalTarget::Batch => "muse_scheduled_commit_batch",
        CommitDraftEvalTarget::DraftWindow(_) => "muse_scheduled_commit_dw",
        CommitDraftEvalTarget::DraftContext(_) => "muse_scheduled_commit_ctx",
    };
    if async_overlap {
        MxArray::async_eval_arrays_with_context(arrays, context)
    } else {
        MxArray::eval_arrays_with_context(arrays, context)
    }
}

fn collect_proposal_overlap_arrays<'a>(
    proposal: &'a DsparkProposal,
    draft_window: Option<&'a crate::models::qwen3_5::draft_context::DraftContextWindow>,
    out: &mut Vec<&'a MxArray>,
) {
    if let Some(ref ids) = proposal.device_draft_ids
        && !ids.is_available()
    {
        out.push(ids);
    }
    if let Some(ref sparse) = proposal.device_draft_sparse {
        if !sparse.ids.is_available() {
            out.push(&sparse.ids);
        }
        if !sparse.probs.is_available() {
            out.push(&sparse.probs);
        }
    }
    for dist in &proposal.draft_dists {
        if !dist.is_available() {
            out.push(dist);
        }
    }
    if let Some(dw) = draft_window {
        let before = out.len();
        dw.collect_arrays(out);
        let mut idx = before;
        while idx < out.len() {
            if out[idx].is_available() {
                out.swap_remove(idx);
            } else {
                idx += 1;
            }
        }
    }
}

fn build_wave_device_ids(
    rows: &[(PagedRaggedRow, Vec<u32>)],
    device_draft_ids: &[Option<&MxArray>],
) -> Result<MxArray> {
    let mut parts: Vec<MxArray> = Vec::with_capacity(rows.len() * 2);
    for ((_, ids), dev_opt) in rows.iter().zip(device_draft_ids) {
        if let Some(dev_ids) = dev_opt {
            parts.push(MxArray::from_int32(&[ids[0] as i32], &[1])?);
            let dev_len = dev_ids.shape_at(0)?;
            if dev_len > 0 {
                let dev_i32 = if dev_ids.dtype()? == DType::Int32 {
                    (*dev_ids).clone()
                } else {
                    dev_ids.astype(DType::Int32)?
                };
                parts.push(dev_i32);
            }
        } else {
            let host_i32: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
            parts.push(MxArray::from_int32(&host_i32, &[host_i32.len() as i64])?);
        }
    }
    if parts.len() == 1 {
        parts
            .pop()
            .ok_or_else(|| Error::from_reason("build_wave_device_ids: empty device ids"))
    } else {
        let refs: Vec<&MxArray> = parts.iter().collect();
        MxArray::concatenate_many(refs, Some(0))
    }
}

impl MuseGlimmerInner {
    pub(crate) fn clear_scheduled_dflash(&mut self) -> Result<()> {
        if let Some(batch) = self.scheduled_dflash_verify.take() {
            self.retract_verify_batch(batch)?;
        }
        self.scheduled_dflash_states.clear();
        Ok(())
    }

    /// Park a completed scheduled DFlash2 lane's context in `dflash2_turn_contexts`
    /// so Turn 2+ live continuations keep speculating with zero re-projection.
    pub(crate) fn park_scheduled_dflash(&mut self, seq: SeqId) {
        if let Some(state) = self.scheduled_dflash_states.remove(&seq)
            && state.open_verify_tokens.is_none()
            && let ScheduledDraftContext::Dflash2(ctx) = state.context
        {
            let mut arrays: Vec<&MxArray> = Vec::new();
            ctx.collect_arrays(&mut arrays);
            if let Some(ref rt) = self.paged
                && let Some(dw) = rt.draft_windows.get(&seq)
            {
                dw.collect_arrays(&mut arrays);
            }
            arrays.retain(|arr| !arr.is_available());
            let flush_ok = if arrays.is_empty() {
                true
            } else if scheduled_async_overlap_available() {
                MxArray::async_eval_arrays_with_context(&arrays, "muse_scheduled_park").is_ok()
            } else {
                MxArray::eval_arrays_with_context(&arrays, "muse_scheduled_park").is_ok()
            };
            if flush_ok {
                self.dflash2_turn_contexts.insert(seq, ctx);
            } else {
                self.dflash2_turn_contexts.remove(&seq);
                if let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(seq);
                }
            }
        }
    }

    pub(crate) fn release_scheduled_dflash_for(&mut self, seq: SeqId) {
        self.scheduled_dflash_states.remove(&seq);
        self.dflash2_turn_contexts.remove(&seq);
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn begin_scheduled_dflash(&mut self, seq: u32, position: u32) -> Result<bool> {
        self.begin_scheduled_dflash_inner(seq, position)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn begin_scheduled_dflash(&mut self, seq: u32, position: u32) -> Result<bool> {
        self.begin_scheduled_dflash_inner(seq, position)
    }

    fn begin_scheduled_dflash_inner(&mut self, seq: u32, position: u32) -> Result<bool> {
        if self.scheduled_dflash_verify.is_some() {
            return Err(Error::from_reason("cannot seed DFlash during verification"));
        }

        // 1. Muse-Glimmer 1.5 DFlash2 path (supports position == 0 AND position > 0!).
        if let Some(ref draft) = self.dflash2 {
            if position == 0 {
                self.dflash2_turn_contexts.remove(&seq);
                self.scheduled_dflash_states.insert(
                    seq,
                    ScheduledDFlashState {
                        context: ScheduledDraftContext::Dflash2(Box::new(
                            MuseDflash2Context::new(&draft.config),
                        )),
                        open_verify_tokens: None,
                    },
                );
                return Ok(true);
            }

            // Already live at exact position (e.g. reused owner lane).
            if let Some(state) = self.scheduled_dflash_states.get(&seq)
                && state.open_verify_tokens.is_none()
                && state.logical_len() as u32 == position
            {
                return Ok(true);
            }

            // Parked live context from previous turn at exact position (zero re-projection!).
            if let Some(ctx) = self.dflash2_turn_contexts.remove(&seq)
                && ctx.committed_len() as u32 == position
            {
                self.scheduled_dflash_states.insert(
                    seq,
                    ScheduledDFlashState {
                        context: ScheduledDraftContext::Dflash2(ctx),
                        open_verify_tokens: None,
                    },
                );
                return Ok(true);
            }

            // Restored from StateStore (RAM or SSD) or live 4-bit DraftContextWindow:
            // re-project the sliding draft KV ring (or `record_only` if the suffix alone
            // fills the entire DFlash2 sliding window) so Turn 2+ and prefix hits keep speculating!
            let restored = self
                .paged
                .as_mut()
                .and_then(|rt| rt.restored_draft_windows.remove(&seq))
                .filter(|r| r.depth == position);
            let lineage: Option<Vec<u32>> = self.paged.as_ref().and_then(|rt| {
                let tokens = rt.coordinator.full_adapter().request_tokens_for(seq)?;
                tokens.get(..position as usize).map(|s| s.to_vec())
            });
            if let Some(lineage) = lineage {
                if let Some(ref r) = restored
                    && r.suffix_len >= draft.config.sliding_window
                {
                    let mut ctx = MuseDflash2Context::new(&draft.config);
                    if ctx.record_only(&lineage).is_ok() {
                        self.scheduled_dflash_states.insert(
                            seq,
                            ScheduledDFlashState {
                                context: ScheduledDraftContext::Dflash2(Box::new(ctx)),
                                open_verify_tokens: None,
                            },
                        );
                        return Ok(true);
                    }
                }
                let expected_slots = u32::try_from(draft.config.sliding_window).ok();
                let expected_width = draft.config.context_width();
                let restore_res: Result<Option<MuseDflash2Context>> = (|| {
                    let live_win = self.paged.as_ref().and_then(|rt| {
                        rt.draft_windows.get(&seq).filter(|w| {
                            expected_slots.is_none_or(|s| w.slots() == s)
                                && w.width() == expected_width
                                && w.end() == position
                                && w.begin() == position.saturating_sub(w.slots())
                        })
                    });
                    let maybe_owned_win;
                    let win_ref = if let Some(live) = live_win {
                        Some(live)
                    } else if let Some(ref packed) = restored.as_ref().and_then(|r| r.window.as_ref())
                    {
                        maybe_owned_win = Some(packed.to_window()?);
                        maybe_owned_win.as_ref()
                    } else {
                        None
                    };
                    let Some(win) = win_ref else {
                        return Ok(None);
                    };
                    MuseDflash2Context::restore_from_window(
                        &draft.config,
                        draft,
                        win,
                        &lineage,
                        false,
                    )
                    .map(Some)
                })();
                match restore_res {
                    Ok(Some(ctx)) => {
                        self.scheduled_dflash_states.insert(
                            seq,
                            ScheduledDFlashState {
                                context: ScheduledDraftContext::Dflash2(Box::new(ctx)),
                                open_verify_tokens: None,
                            },
                        );
                        return Ok(true);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!(
                            seq,
                            position,
                            error = %err,
                            "Muse-Glimmer scheduled DFlash2 restore failed; continuing with scheduled AR"
                        );
                        if let Some(rt) = self.paged.as_mut() {
                            rt.invalidate_draft_window(seq);
                        }
                    }
                }
            }

            self.scheduled_dflash_states.remove(&seq);
            return Ok(false);
        }

        // 2. Legacy 1.0 DFlash path.
        if position != 0 {
            self.scheduled_dflash_states.remove(&seq);
            return Ok(false);
        }
        let draft = self
            .dflash
            .as_ref()
            .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
        self.scheduled_dflash_states.insert(
            seq,
            ScheduledDFlashState {
                context: ScheduledDraftContext::Legacy(DFlashContextCache::new_at(
                    &draft.config,
                    0,
                )),
                open_verify_tokens: None,
            },
        );
        Ok(true)
    }

    pub(crate) fn restore_scheduled_dflash_handles(&mut self, seq: SeqId) {
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq)
            && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
        {
            ctx.cache.restore_pre_propose_handles();
        }
    }

    pub(crate) fn propose_scheduled_dflash(
        &mut self,
        seq: u32,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<DsparkProposal> {
        let (is_dflash2, res) = {
            let state = self
                .scheduled_dflash_states
                .get_mut(&seq)
                .ok_or_else(|| Error::from_reason("DFlash owner context missing"))?;
            match &mut state.context {
                ScheduledDraftContext::Dflash2(ctx) => {
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    let mut view = MuseGlimmerTargetView {
                        embed_tokens: &self.embed_tokens,
                        lm_head: self.lm_head.as_ref(),
                    };
                    (
                        true,
                        ctx.propose_block(draft, &mut view, anchor, max_drafts, params, rng, confidence),
                    )
                }
                ScheduledDraftContext::Legacy(ctx) => {
                    let draft = self
                        .dflash
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
                    let prop = draft
                        .propose(
                            &self.embed_tokens,
                            self.lm_head.as_ref(),
                            &self.config.text_config,
                            ctx,
                            anchor,
                            max_drafts,
                            &params.sampling_config.unwrap_or_default(),
                            rng,
                        )
                        .map(|(draft_ids, draft_dists)| DsparkProposal {
                            draft_ids,
                            device_draft_ids: None,
                            device_draft_sparse: None,
                            draft_dists,
                            draft_sparse_dists: Vec::new(),
                            keep_probabilities: None,
                        });
                    (false, prop)
                }
            }
        };
        let res = match res {
            Ok(prop) => {
                let flush_res = if is_dflash2 && scheduled_async_overlap_available() {
                    let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(4);
                    let dw = self.paged.as_ref().and_then(|rt| rt.draft_windows.get(&seq));
                    collect_proposal_overlap_arrays(&prop, dw, &mut submit_refs);
                    if submit_refs.is_empty() {
                        Ok(())
                    } else {
                        MxArray::async_eval_arrays_with_context(
                            &submit_refs,
                            "muse_scheduled_propose",
                        )
                    }
                } else {
                    Ok(())
                };
                flush_res.map(|()| prop)
            }
            Err(err) => Err(err),
        };
        if is_dflash2 && res.is_err() {
            self.restore_scheduled_dflash_handles(seq);
            self.scheduled_dflash_states.remove(&seq);
            self.dflash2_turn_contexts.remove(&seq);
        }
        res
    }

    pub(crate) fn propose_scheduled_dflash_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        if requests.len() <= 1 || self.dflash2.is_none() {
            return requests
                .iter_mut()
                .map(|req| {
                    self.propose_scheduled_dflash(
                        req.seq_id,
                        req.anchor,
                        req.max_drafts,
                        req.params,
                        req.rng,
                        req.confidence,
                    )
                })
                .collect();
        }

        let mut results: Vec<Option<Result<DsparkProposal>>> =
            (0..requests.len()).map(|_| None).collect();
        let mut extracted: Vec<(usize, SeqId, ScheduledDFlashState)> =
            Vec::with_capacity(requests.len());

        for (i, req) in requests.iter().enumerate() {
            match self.scheduled_dflash_states.remove(&req.seq_id) {
                None => {
                    results[i] = Some(Err(Error::from_reason("DFlash owner context missing")));
                }
                Some(state) if !matches!(state.context, ScheduledDraftContext::Dflash2(_)) => {
                    self.scheduled_dflash_states.insert(req.seq_id, state);
                    results[i] = Some(Err(Error::from_reason(
                        "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                    )));
                }
                Some(state) if req.max_drafts == 0 => {
                    self.scheduled_dflash_states.insert(req.seq_id, state);
                    results[i] = Some(Ok(empty_proposal()));
                }
                Some(state) => extracted.push((i, req.seq_id, state)),
            }
        }

        if !extracted.is_empty() {
            let mut req_slots: Vec<Option<&mut ScheduledProposalRequest<'_>>> =
                requests.iter_mut().map(Some).collect();
            if let Some(ref draft) = self.dflash2 {
                let mut view = MuseGlimmerTargetView {
                    embed_tokens: &self.embed_tokens,
                    lm_head: self.lm_head.as_ref(),
                };
                for chunk in extracted.chunks_mut(MUSE_WAVE_LANES) {
                    if chunk.len() == 1 {
                        let (orig_idx, seq_id, state) = &mut chunk[0];
                        if let (ScheduledDraftContext::Dflash2(ctx), Some(req)) =
                            (&mut state.context, req_slots[*orig_idx].take())
                        {
                            let prop_res = ctx
                                .propose_block(
                                    draft,
                                    &mut view,
                                    req.anchor,
                                    req.max_drafts,
                                    req.params,
                                    req.rng,
                                    req.confidence,
                                )
                                .and_then(|prop| {
                                    if scheduled_async_overlap_available() {
                                        let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(4);
                                        let dw = self
                                            .paged
                                            .as_ref()
                                            .and_then(|rt| rt.draft_windows.get(seq_id));
                                        collect_proposal_overlap_arrays(
                                            &prop,
                                            dw,
                                            &mut submit_refs,
                                        );
                                        if !submit_refs.is_empty() {
                                            MxArray::async_eval_arrays_with_context(
                                                &submit_refs,
                                                "muse_scheduled_propose_batch",
                                            )?;
                                        }
                                    }
                                    Ok(prop)
                                });
                            if prop_res.is_err() {
                                ctx.cache.restore_pre_propose_handles();
                            }
                            results[*orig_idx] = Some(prop_res);
                        }
                        continue;
                    }

                    let mut chunk_reqs: Vec<Option<&mut ScheduledProposalRequest<'_>>> =
                        Vec::with_capacity(chunk.len());
                    for &(orig_idx, _, _) in chunk.iter() {
                        chunk_reqs.push(req_slots[orig_idx].take());
                    }
                    {
                        let mut wave_indices = Vec::with_capacity(chunk.len());
                        let mut wave_lanes = Vec::with_capacity(chunk.len());
                        let mut wave_rngs: Vec<&mut dyn rand::Rng> =
                            Vec::with_capacity(chunk.len());
                        for ((orig_idx, _, state), req_opt) in
                            chunk.iter_mut().zip(chunk_reqs.iter_mut())
                        {
                            if let (ScheduledDraftContext::Dflash2(ctx), Some(req)) =
                                (&mut state.context, req_opt.as_deref_mut())
                            {
                                wave_indices.push(*orig_idx);
                                wave_lanes.push(BatchedMuseDflash2Lane {
                                    ctx,
                                    anchor_id: req.anchor,
                                    max_drafts: req.max_drafts,
                                    params: req.params,
                                    confidence: req.confidence,
                                });
                                wave_rngs.push(&mut *req.rng);
                            }
                        }
                        let prop_results = MuseDflash2Context::propose_blocks_batched(
                            draft,
                            &mut view,
                            &mut wave_lanes,
                            &mut wave_rngs,
                        );
                        for (idx, res) in wave_indices.into_iter().zip(prop_results) {
                            results[idx] = Some(res);
                        }
                    }

                    if scheduled_async_overlap_available() {
                        let mut submitted_slots = Vec::with_capacity(chunk.len());
                        let flush_res = {
                            let mut submit_refs: Vec<&MxArray> =
                                Vec::with_capacity(chunk.len() * 4);
                            for (slot_idx, &(orig_idx, seq_id, _)) in chunk.iter().enumerate() {
                                if let Some(Ok(ref prop)) = results[orig_idx] {
                                    let before = submit_refs.len();
                                    let dw = self
                                        .paged
                                        .as_ref()
                                        .and_then(|rt| rt.draft_windows.get(&seq_id));
                                    collect_proposal_overlap_arrays(prop, dw, &mut submit_refs);
                                    if submit_refs.len() > before {
                                        submitted_slots.push(slot_idx);
                                    }
                                }
                            }
                            if submit_refs.is_empty() {
                                Ok(())
                            } else {
                                MxArray::async_eval_arrays_with_context(
                                    &submit_refs,
                                    "muse_scheduled_propose_batch",
                                )
                            }
                        };
                        if let Err(err) = flush_res {
                            for &slot_idx in &submitted_slots {
                                let (orig_idx, seq_id, state) = &mut chunk[slot_idx];
                                results[*orig_idx] =
                                    Some(Err(Error::from_reason(err.reason.clone())));
                                if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                                    ctx.cache.restore_pre_propose_handles();
                                }
                                if let Some(rt) = self.paged.as_mut() {
                                    rt.invalidate_draft_window(*seq_id);
                                }
                            }
                            for &slot_idx in &submitted_slots {
                                let (orig_idx, _, state) = &mut chunk[slot_idx];
                                if let (ScheduledDraftContext::Dflash2(ctx), Some(req)) =
                                    (&mut state.context, chunk_reqs[slot_idx].as_deref_mut())
                                {
                                    let solo = ctx.propose_block(
                                        draft,
                                        &mut view,
                                        req.anchor,
                                        req.max_drafts,
                                        req.params,
                                        &mut *req.rng,
                                        req.confidence,
                                    );
                                    if solo.is_err() {
                                        ctx.cache.restore_pre_propose_handles();
                                    }
                                    results[*orig_idx] = Some(solo);
                                }
                            }
                        }
                    }
                }
            } else {
                for &(orig_idx, _, _) in &extracted {
                    results[orig_idx] = Some(Err(Error::from_reason("DFlash2 is not loaded")));
                }
            }

            for (orig_idx, seq_id, state) in extracted {
                if results[orig_idx].as_ref().is_some_and(Result::is_ok) {
                    self.scheduled_dflash_states.insert(seq_id, state);
                } else {
                    self.dflash2_turn_contexts.remove(&seq_id);
                }
            }
        }

        results
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "Muse-Glimmer scheduled DFlash2 propose missing slot",
                    ))
                })
            })
            .collect()
    }

    pub(crate) fn prefill_scheduled_dflash(
        &mut self,
        seq: u32,
        tokens: &[u32],
        position: u32,
        is_final: bool,
    ) -> Result<Option<MxArray>> {
        let ids = self
            .active_draft_tap_layers()
            .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?
            .to_vec();
        let mut tap = DsparkTap::new(&ids);
        let logits = self.run_paged_prefill_slice_opt(tokens, position, is_final, Some(&mut tap))?;
        let fused_opt = {
            let state = self
                .scheduled_dflash_states
                .get_mut(&seq)
                .ok_or_else(|| Error::from_reason("DFlash owner context missing"))?;
            match &mut state.context {
                ScheduledDraftContext::Dflash2(ctx) => {
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    ctx.append_taps(draft, &tap.captured, tokens)?
                }
                ScheduledDraftContext::Legacy(ctx) => {
                    let draft = self
                        .dflash
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
                    let fused = draft.fuse_context(&tap.captured)?;
                    let pos = ctx.logical_len();
                    ctx.append(draft, &fused, pos)?;
                    None
                }
            }
        };
        if let Some(fused) = fused_opt
            && self.paged.as_ref().is_some_and(|rt| rt.seq_reuse_cache(seq))
        {
            self.record_fused_to_draft_window_best_effort(seq, position, &fused);
        }
        Ok(logits)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn verify_scheduled_dflash(
        &mut self,
        rows: &[ScheduledVerifyRow],
    ) -> Result<MxArray> {
        self.verify_scheduled_rows(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn verify_scheduled_dflash(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        self.verify_scheduled_rows(rows)
    }

    pub(crate) fn verify_scheduled_dflash_device(
        &mut self,
        rows: &[ScheduledVerifyRow],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        self.verify_scheduled_rows_device(rows, device_draft_ids, greedy_argmax)
    }

    pub(crate) fn patch_scheduled_dflash_verify_tokens(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> Result<()> {
        self.patch_scheduled_verify_tokens(seq_id, tokens)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_dflash(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dflash_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_dflash(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dflash_inner(rows)
    }

    fn commit_scheduled_dflash_inner(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_flushed_dflash_seqs.clear();
        let results = self.commit_scheduled_rows(rows)?;
        let flushed_ctx = std::mem::take(&mut self.commit_flushed_dflash_seqs);
        if self.dflash2.is_some() {
            let async_overlap = scheduled_async_overlap_available();
            let active_spec = rows
                .iter()
                .zip(&results)
                .filter(|(r, res)| {
                    res.is_ok()
                        && r.keep > 0
                        && self.scheduled_dflash_states.contains_key(&r.seq_id)
                })
                .count();
            let any_err = rows
                .iter()
                .zip(&results)
                .any(|(r, res)| res.is_err() && r.keep > 0);
            let defer_solo = async_overlap && active_spec == 1 && !any_err;

            struct EvalLane {
                seq_id: SeqId,
                has_pending_dw: bool,
                has_pending_ctx: bool,
            }

            let mut candidate_lanes: Vec<EvalLane> = Vec::new();
            let mut arrays: Vec<&MxArray> = Vec::new();
            for (row, res) in rows.iter().zip(&results) {
                if res.is_err() || row.keep == 0 {
                    continue;
                }
                let state = self.scheduled_dflash_states.get(&row.seq_id);
                if defer_solo && state.is_some() {
                    continue;
                }
                let dw_start = arrays.len();
                if let Some(ref rt) = self.paged
                    && let Some(dw) = rt.draft_windows.get(&row.seq_id)
                {
                    dw.collect_arrays(&mut arrays);
                }
                let has_pending_dw = arrays[dw_start..].iter().any(|arr| !arr.is_available());
                let ctx_start = arrays.len();
                if !flushed_ctx.contains(&row.seq_id)
                    && let Some(state) = state
                {
                    state.context.collect_arrays(&mut arrays);
                }
                let has_pending_ctx = arrays[ctx_start..].iter().any(|arr| !arr.is_available());
                if has_pending_dw || has_pending_ctx {
                    candidate_lanes.push(EvalLane {
                        seq_id: row.seq_id,
                        has_pending_dw,
                        has_pending_ctx,
                    });
                }
            }
            arrays.retain(|arr| !arr.is_available());
            if !arrays.is_empty()
                && let Err(batch_err) = flush_commit_draft_arrays(
                    &arrays,
                    async_overlap,
                    CommitDraftEvalTarget::Batch,
                )
            {
                // Target KV commits ALREADY succeeded before draft state eval! Keep the
                // single fast batched eval on the happy path; on failure, isolate per lane
                // synchronously and invalidate ONLY failing draft state while preserving
                // every lane's already-committed target KV `Ok(())` result.
                tracing::warn!(
                    error = %batch_err,
                    lanes = candidate_lanes.len(),
                    "Muse-Glimmer batched draft-state commit eval failed; isolating per lane"
                );
                for lane in candidate_lanes {
                    if lane.has_pending_dw {
                        let dw_err = self
                            .paged
                            .as_ref()
                            .and_then(|rt| rt.draft_windows.get(&lane.seq_id))
                            .and_then(|dw| {
                                let mut lane_arrays: Vec<&MxArray> = Vec::new();
                                dw.collect_arrays(&mut lane_arrays);
                                flush_commit_draft_arrays(
                                    &lane_arrays,
                                    false,
                                    CommitDraftEvalTarget::DraftWindow(lane.seq_id),
                                )
                                .err()
                            });
                        if let Some(err) = dw_err {
                            tracing::warn!(
                                seq_id = lane.seq_id,
                                error = %err,
                                "Muse-Glimmer optional draft-window commit eval failed; \
                                 invalidating window while keeping lane alive"
                            );
                            if let Some(rt) = self.paged.as_mut() {
                                rt.invalidate_draft_window(lane.seq_id);
                            }
                        }
                    }
                    if lane.has_pending_ctx {
                        let ctx_err = self
                            .scheduled_dflash_states
                            .get(&lane.seq_id)
                            .and_then(|state| {
                                let mut lane_arrays: Vec<&MxArray> = Vec::new();
                                state.context.collect_arrays(&mut lane_arrays);
                                flush_commit_draft_arrays(
                                    &lane_arrays,
                                    false,
                                    CommitDraftEvalTarget::DraftContext(lane.seq_id),
                                )
                                .err()
                            });
                        if let Some(err) = ctx_err {
                            tracing::warn!(
                                seq_id = lane.seq_id,
                                error = %err,
                                "Muse-Glimmer draft-context commit eval failed after target KV \
                                 commit; invalidating only failing lane's draft state while \
                                 preserving target commit"
                            );
                            self.scheduled_dflash_states.remove(&lane.seq_id);
                            self.dflash2_turn_contexts.remove(&lane.seq_id);
                            if let Some(rt) = self.paged.as_mut() {
                                rt.invalidate_draft_window(lane.seq_id);
                            }
                        }
                    }
                }
            }
        }
        Ok(results)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn scheduled_dflash_context_len(&self, seq: u32) -> Option<i32> {
        self.scheduled_dflash_states
            .get(&seq)
            .map(ScheduledDFlashState::logical_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn scheduled_dflash_frontier(&mut self, seq: u32) -> Option<SpecFrontier> {
        self.verify_cache().frontier(seq)
    }

    /// Execute ragged `[sum(query_len), 1, H]` verification with cross-layer fused
    /// sandwich norms (`0..50` and into `self.final_norm` on layer `51`), supporting
    /// device-resident draft IDs and fused zero-DRAM greedy argmax.
    fn run_packed_target_inner(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let tap_layers = self
            .active_draft_tap_layers()
            .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?
            .to_vec();
        let mut tokens = Vec::new();
        let mut positions = Vec::new();
        let mut metadata = Vec::with_capacity(rows.len());
        let has_device = device_draft_ids.iter().any(Option::is_some);
        for (row, ids) in rows {
            if ids.is_empty() || ids.len() != row.query_len as usize {
                return Err(Error::from_reason("invalid Muse verifier width"));
            }
            metadata.push(*row);
            tokens.extend_from_slice(ids);
            for offset in 0..row.query_len {
                positions.push(
                    row.first_logical_position
                        .checked_add(offset)
                        .and_then(|p| i32::try_from(p).ok())
                        .ok_or_else(|| Error::from_reason("Muse verifier position overflow"))?,
                );
            }
        }
        for (row, ids) in rows {
            if let Some(state) = self.scheduled_dflash_states.get_mut(&row.seq_id) {
                state.open_verify_tokens = Some(ids.clone());
            }
        }

        let total_rows = tokens.len() as i64;
        let input = if has_device {
            build_wave_device_ids(rows, device_draft_ids)?.reshape(&[total_rows, 1])?
        } else {
            MxArray::from_uint32(&tokens, &[total_rows, 1])?
        };
        let offsets = MxArray::from_int32(&positions, &[total_rows])?;
        let hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(&input)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let mut taps = Vec::with_capacity(tap_layers.len());
        let n_layers = self.layers.len();

        let normed_final = if n_layers == 0 {
            self.final_norm.forward(&hidden)?
        } else {
            let layer0: &MuseGlimmerDecoderLayer = unsafe { &*self.layers.as_ptr() };
            let normed0 = layer0.input_layernorm().forward(&hidden)?;
            let mut pending = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let route = paged
                    .routes
                    .first()
                    .ok_or_else(|| Error::from_reason("Muse layer route missing"))?
                    .clone();
                let window: PagedWindowSlot = paged.decode_windows[route.group_id];
                let adapter = paged
                    .coordinator
                    .adapter_mut(route.group_id)
                    .map_err(Error::from_reason)?;
                layer0.forward_paged_ragged_pre_normed_pending(
                    &hidden,
                    &normed0,
                    adapter,
                    route.physical_layer_ordinal as u32,
                    &metadata,
                    &offsets,
                    window,
                    self.row_exact_decode_projections,
                )?
            };

            for index in 1..n_layers {
                let prev_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index - 1) };
                let curr_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index) };
                let (prev_out, next_normed) = prev_layer
                    .fuse_post_ffn_with_next_norm(&pending, curr_layer.input_layernorm())?;
                if tap_layers.binary_search(&(index - 1)).is_ok() {
                    taps.push(prev_out.clone());
                }
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let route = paged
                    .routes
                    .get(index)
                    .ok_or_else(|| Error::from_reason("Muse layer route missing"))?
                    .clone();
                let window: PagedWindowSlot = paged.decode_windows[route.group_id];
                let adapter = paged
                    .coordinator
                    .adapter_mut(route.group_id)
                    .map_err(Error::from_reason)?;
                pending = curr_layer.forward_paged_ragged_pre_normed_pending(
                    &prev_out,
                    &next_normed,
                    adapter,
                    route.physical_layer_ordinal as u32,
                    &metadata,
                    &offsets,
                    window,
                    self.row_exact_decode_projections,
                )?
            }

            let last_idx = n_layers - 1;
            let last_layer: &MuseGlimmerDecoderLayer =
                unsafe { &*self.layers.as_ptr().add(last_idx) };
            let (last_h, normed) =
                last_layer.fuse_post_ffn_with_next_norm(&pending, &self.final_norm)?;
            if tap_layers.binary_search(&last_idx).is_ok() {
                taps.push(last_h);
            }
            normed
        };

        if taps.len() != tap_layers.len() {
            return Err(Error::from_reason("Muse verifier missed DFlash taps"));
        }

        let output = if greedy_argmax {
            self.project_logits_greedy_argmax(&normed_final)?
        } else if self.row_exact_decode_projections {
            crate::models::muse_glimmer::row_exact::forward_owner_spans(
                &normed_final,
                &metadata,
                |span| self.project_logits_from_normed(span),
            )?
        } else {
            self.project_logits_from_normed(&normed_final)?
        };
        Ok((output, taps))
    }
}

impl ScheduledDraftVerify for MuseGlimmerInner {
    type Cache<'a> = MuseSpecPagedCache<'a>;

    fn verify_cache(&mut self) -> Self::Cache<'_> {
        MuseSpecPagedCache(self)
    }

    fn take_verify_batch(&mut self) -> Option<ScheduledVerifyBatch> {
        self.scheduled_dflash_verify.take()
    }

    fn store_verify_batch(&mut self, batch: ScheduledVerifyBatch) {
        self.scheduled_dflash_verify = Some(batch);
    }

    fn validate_draft_owner(&self, row: &ScheduledVerifyRow) -> Result<()> {
        let state = self.scheduled_dflash_states.get(&row.seq_id);
        if row.speculative != state.is_some()
            || state.is_some_and(|state| state.logical_len() != row.first_position as i32)
        {
            return Err(Error::from_reason(
                "DFlash owner or context frontier mismatch",
            ));
        }
        Ok(())
    }

    fn discard_draft_owner(&mut self, seq: u32) {
        self.scheduled_dflash_states.remove(&seq);
        self.dflash2_turn_contexts.remove(&seq);
    }

    fn abort_target_state(&mut self, seq: u32) {
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq) {
            state.open_verify_tokens = None;
        }
    }

    fn on_patch_verify_tokens(&mut self, seq_id: u32, tokens: &[u32]) -> Result<()> {
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
            state.open_verify_tokens = Some(tokens.to_vec());
        }
        Ok(())
    }

    fn supports_batched_append_taps(&self) -> bool {
        self.dflash2.is_some()
    }

    fn append_committed_taps_batch(
        &mut self,
        items: &[(u32, &[MxArray], usize)],
    ) -> Vec<Result<()>> {
        if items.len() <= 1 || self.dflash2.is_none() {
            return items
                .iter()
                .map(|&(seq, taps, keep)| self.append_committed_taps(seq, taps, keep))
                .collect();
        }

        struct ExtractedDflash2<'a> {
            orig_idx: usize,
            seq: u32,
            state: ScheduledDFlashState,
            taps: &'a [MxArray],
            verify_tokens: Vec<u32>,
            keep: usize,
            prev_pos: u32,
        }

        let mut results: Vec<Option<Result<()>>> = (0..items.len()).map(|_| None).collect();
        let mut extracted: Vec<ExtractedDflash2<'_>> = Vec::with_capacity(items.len());
        let mut discarded_pre: Vec<SeqId> = Vec::new();

        for (i, &(seq, taps, keep)) in items.iter().enumerate() {
            match self.scheduled_dflash_states.remove(&seq) {
                None => results[i] = Some(Err(Error::from_reason("DFlash owner context missing"))),
                Some(mut state) => {
                    let verify_tokens = state.open_verify_tokens.take().unwrap_or_default();
                    if !matches!(state.context, ScheduledDraftContext::Dflash2(_)) {
                        self.scheduled_dflash_states.insert(seq, state);
                        results[i] = Some(Err(Error::from_reason(
                            "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                        )));
                        continue;
                    }
                    if keep == 0 {
                        self.scheduled_dflash_states.insert(seq, state);
                        results[i] = Some(Ok(()));
                        continue;
                    }
                    if verify_tokens.len() < keep {
                        self.dflash2_turn_contexts.remove(&seq);
                        discarded_pre.push(seq);
                        results[i] = Some(Err(Error::from_reason(format!(
                            "Muse-Glimmer DFlash2 commit token provenance len {} < keep {keep}",
                            verify_tokens.len()
                        ))));
                        continue;
                    }
                    let prev_pos = state.logical_len().max(0) as u32;
                    extracted.push(ExtractedDflash2 {
                        orig_idx: i,
                        seq,
                        state,
                        taps,
                        verify_tokens,
                        keep,
                        prev_pos,
                    });
                }
            }
        }
        if !discarded_pre.is_empty()
            && let Some(rt) = self.paged.as_mut()
        {
            for seq in discarded_pre {
                rt.invalidate_draft_window(seq);
            }
        }

        if !extracted.is_empty() {
            let async_overlap = scheduled_async_overlap_available();
            let mut captured_lanes: Vec<(SeqId, u32, Option<MxArray>)> =
                Vec::with_capacity(extracted.len());
            let mut discarded_seqs: Vec<SeqId> = Vec::new();

            if let Some(ref draft) = self.dflash2 {
                let mut remaining = extracted;
                while !remaining.is_empty() {
                    let take = remaining.len().min(MUSE_WAVE_LANES);
                    let tail = remaining.split_off(take);
                    let chunk = std::mem::replace(&mut remaining, tail);

                    let mut batch_chunk: Vec<ExtractedDflash2<'_>> =
                        Vec::with_capacity(chunk.len());
                    let mut rollbacks: Vec<DFlash2AppendRollback> =
                        Vec::with_capacity(chunk.len());
                    let mut solo_chunk: Vec<ExtractedDflash2<'_>> = Vec::new();

                    if chunk.len() == 1 {
                        solo_chunk = chunk;
                    } else {
                        for e in chunk {
                            let snap = match &e.state.context {
                                ScheduledDraftContext::Dflash2(ctx) => {
                                    ctx.snapshot_for_append_lazy(e.keep)
                                }
                                ScheduledDraftContext::Legacy(_) => Err(Error::from_reason(
                                    "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                                )),
                            };
                            match snap {
                                Ok(rb) => {
                                    batch_chunk.push(e);
                                    rollbacks.push(rb);
                                }
                                Err(_) => solo_chunk.push(e),
                            }
                        }
                        if batch_chunk.len() == 1 {
                            rollbacks.clear();
                            solo_chunk.append(&mut batch_chunk);
                        } else if batch_chunk.len() >= 2 {
                            let rb_refs: Vec<&DFlash2AppendRollback> = rollbacks.iter().collect();
                            if DFlash2ContextCache::materialize_append_rollbacks(
                                &rb_refs,
                                "dflash2::snapshot_for_append_batch",
                            )
                            .is_err()
                            {
                                rollbacks.clear();
                                solo_chunk.append(&mut batch_chunk);
                            }
                        }
                    }

                    let run_solo_append = |e: &mut ExtractedDflash2<'_>| -> Result<Option<MxArray>> {
                        let fused_opt = match &mut e.state.context {
                            ScheduledDraftContext::Dflash2(ctx) => {
                                ctx.append_taps(draft, e.taps, &e.verify_tokens[..e.keep])?
                            }
                            ScheduledDraftContext::Legacy(_) => {
                                return Err(Error::from_reason(
                                    "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                                ));
                            }
                        };
                        let mut solo_arrays: Vec<&MxArray> = Vec::new();
                        e.state.context.collect_arrays(&mut solo_arrays);
                        solo_arrays.retain(|arr| !arr.is_available());
                        if !solo_arrays.is_empty() {
                            flush_commit_draft_arrays(
                                &solo_arrays,
                                false,
                                CommitDraftEvalTarget::DraftContext(e.seq),
                            )?;
                        }
                        Ok(fused_opt)
                    };

                    for mut e in solo_chunk {
                        match run_solo_append(&mut e) {
                            Ok(fused_opt) => {
                                self.scheduled_dflash_states.insert(e.seq, e.state);
                                self.commit_flushed_dflash_seqs.insert(e.seq);
                                results[e.orig_idx] = Some(Ok(()));
                                captured_lanes.push((e.seq, e.prev_pos, fused_opt));
                            }
                            Err(err) => {
                                tracing::warn!(
                                    seq_id = e.seq,
                                    error = %err,
                                    "Muse-Glimmer solo draft-context append/eval failed after \
                                     target KV commit; invalidating draft state while preserving \
                                     target commit"
                                );
                                self.dflash2_turn_contexts.remove(&e.seq);
                                discarded_seqs.push(e.seq);
                                results[e.orig_idx] = Some(Ok(()));
                            }
                        }
                    }

                    if batch_chunk.is_empty() {
                        continue;
                    }

                    let per_res = {
                        let mut call_args: Vec<(&mut MuseDflash2Context, &[MxArray], &[u32])> =
                            Vec::with_capacity(batch_chunk.len());
                        for e in batch_chunk.iter_mut() {
                            if let ScheduledDraftContext::Dflash2(ctx) = &mut e.state.context {
                                call_args.push((ctx, e.taps, &e.verify_tokens[..e.keep]));
                            }
                        }
                        MuseDflash2Context::append_taps_batched(draft, &mut call_args)
                    };

                    let all_built_ok = per_res.len() == batch_chunk.len()
                        && per_res.iter().all(Result::is_ok);
                    let batch_flush_res = if all_built_ok {
                        let mut batch_arrays: Vec<&MxArray> = Vec::new();
                        for e in &batch_chunk {
                            e.state.context.collect_arrays(&mut batch_arrays);
                        }
                        batch_arrays.retain(|arr| !arr.is_available());
                        if batch_arrays.is_empty() {
                            Ok(())
                        } else {
                            flush_commit_draft_arrays(
                                &batch_arrays,
                                async_overlap,
                                CommitDraftEvalTarget::Batch,
                            )
                        }
                    } else {
                        Err(Error::from_reason(
                            "Muse-Glimmer batched DFlash2 append had per-lane build failure",
                        ))
                    };

                    match batch_flush_res {
                        Ok(()) => {
                            drop(rollbacks);
                            for (e, res) in batch_chunk.into_iter().zip(per_res) {
                                if let Ok(fused_opt) = res {
                                    self.scheduled_dflash_states.insert(e.seq, e.state);
                                    self.commit_flushed_dflash_seqs.insert(e.seq);
                                    results[e.orig_idx] = Some(Ok(()));
                                    captured_lanes.push((e.seq, e.prev_pos, fused_opt));
                                }
                            }
                        }
                        Err(batch_err) => {
                            // Never re-evaluate ring arrays produced by the failed shared
                            // batched `fuse_context` / `project_context_batched` graph:
                            // roll every lane back to its pre-append handles/slots and
                            // rebuild each lane with a completely independent solo graph.
                            tracing::warn!(
                                error = %batch_err,
                                lanes = batch_chunk.len(),
                                "Muse-Glimmer batched draft append/eval failed; rolling back \
                                 shared graph and rebuilding per lane independently"
                            );
                            drop(per_res);
                            for (mut e, rollback) in batch_chunk.into_iter().zip(rollbacks) {
                                let rb_res = match &mut e.state.context {
                                    ScheduledDraftContext::Dflash2(ctx) => {
                                        ctx.restore_append_rollback(rollback)
                                    }
                                    ScheduledDraftContext::Legacy(_) => Err(Error::from_reason(
                                        "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                                    )),
                                };
                                let lane_res = rb_res.and_then(|()| run_solo_append(&mut e));
                                match lane_res {
                                    Ok(fused_opt) => {
                                        self.scheduled_dflash_states.insert(e.seq, e.state);
                                        self.commit_flushed_dflash_seqs.insert(e.seq);
                                        results[e.orig_idx] = Some(Ok(()));
                                        captured_lanes.push((e.seq, e.prev_pos, fused_opt));
                                    }
                                    Err(err) => {
                                        tracing::warn!(
                                            seq_id = e.seq,
                                            error = %err,
                                            "Muse-Glimmer draft rollback/solo rebuild failed after \
                                             target KV commit; invalidating draft state while \
                                             preserving target commit"
                                        );
                                        self.dflash2_turn_contexts.remove(&e.seq);
                                        discarded_seqs.push(e.seq);
                                        results[e.orig_idx] = Some(Ok(()));
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for e in extracted {
                    self.dflash2_turn_contexts.remove(&e.seq);
                    discarded_seqs.push(e.seq);
                    results[e.orig_idx] = Some(Err(Error::from_reason("DFlash2 is not loaded")));
                }
            }

            if !discarded_seqs.is_empty()
                && let Some(rt) = self.paged.as_mut()
            {
                for seq in discarded_seqs {
                    rt.invalidate_draft_window(seq);
                }
            }
            for (seq, prev_pos, fused_opt) in captured_lanes {
                if let Some(fused_kept) = fused_opt
                    && self
                        .paged
                        .as_ref()
                        .is_some_and(|rt| rt.seq_reuse_cache(seq))
                {
                    self.record_fused_to_draft_window_best_effort(seq, prev_pos, &fused_kept);
                }
                self.maybe_capture_decode_rolling_checkpoint_best_effort(seq, prev_pos);
            }
        }

        results
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "Muse-Glimmer scheduled DFlash2 append missing slot",
                    ))
                })
            })
            .collect()
    }

    fn append_committed_taps(&mut self, seq: u32, taps: &[MxArray], keep: usize) -> Result<()> {
        let mut state = self
            .scheduled_dflash_states
            .remove(&seq)
            .ok_or_else(|| Error::from_reason("DFlash owner context missing"))?;
        let verify_tokens = state.open_verify_tokens.take().unwrap_or_default();
        let prev_pos = state.logical_len().max(0) as u32;
        let is_dflash2 = matches!(state.context, ScheduledDraftContext::Dflash2(_));

        let append_res: Result<Option<MxArray>> = match &mut state.context {
            ScheduledDraftContext::Dflash2(ctx) => {
                let draft = self
                    .dflash2
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                if verify_tokens.len() < keep {
                    Err(Error::from_reason(format!(
                        "Muse-Glimmer DFlash2 commit token provenance len {} < keep {keep}",
                        verify_tokens.len()
                    )))
                } else {
                    ctx.append_taps(draft, taps, &verify_tokens[..keep])
                }
            }
            ScheduledDraftContext::Legacy(ctx) => {
                let draft = self
                    .dflash
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
                let kept = taps
                    .iter()
                    .map(|tap| tap.slice_axis(1, 0, keep as i64))
                    .collect::<Result<Vec<_>>>()?;
                let fused = draft.fuse_context(&kept)?;
                let position = ctx.logical_len();
                ctx.append(draft, &fused, position)?;
                Ok(None)
            }
        };

        match append_res {
            Ok(fused_opt) => {
                self.scheduled_dflash_states.insert(seq, state);
                if let Some(fused_kept) = fused_opt
                    && self
                        .paged
                        .as_ref()
                        .is_some_and(|rt| rt.seq_reuse_cache(seq))
                {
                    self.record_fused_to_draft_window_best_effort(seq, prev_pos, &fused_kept);
                }
                if is_dflash2 && keep > 0 {
                    self.maybe_capture_decode_rolling_checkpoint_best_effort(seq, prev_pos);
                }
                Ok(())
            }
            Err(err) => {
                self.dflash2_turn_contexts.remove(&seq);
                if is_dflash2 && keep > 0 && let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(seq);
                }
                Err(err)
            }
        }
    }

    fn run_packed_target(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let all_none = vec![None; rows.len()];
        self.run_packed_target_inner(rows, &all_none, false)
    }

    fn run_packed_target_device(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        if !greedy_argmax && device_draft_ids.iter().all(Option::is_none) {
            return self.run_packed_target(rows);
        }
        self.run_packed_target_inner(rows, device_draft_ids, greedy_argmax)
    }
}

#[cfg(all(any(test, feature = "test-hooks"), target_os = "macos"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod tests {
    use super::*;
    use crate::models::gemma4::quantized_linear::LinearProj;
    use crate::models::muse_glimmer::{
        attention::MuseGlimmerAttention,
        config::MuseGlimmerDFlashConfig,
        decoder_layer::MuseGlimmerDecoderLayer,
        dflash::{DFlashAttention, DFlashLayer, DFlashModel},
        kv_cache::{WindowCarrier, paged_window_for_kind},
        mlp::MuseGlimmerMlp,
    };
    use crate::nn::{Linear, RMSNorm};
    use crate::transformer::AttentionKind;

    fn linear(input: u32, output: u32) -> LinearProj {
        let weight = Linear::new(input, output, Some(false))
            .unwrap()
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        LinearProj::Standard(Linear::from_weights(&weight, None).unwrap())
    }
    fn norm(width: u32) -> RMSNorm {
        let weight = MxArray::from_float32(&vec![1.0; width as usize], &[i64::from(width)])
            .unwrap()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        RMSNorm::from_weight(&weight, Some(1e-5)).unwrap()
    }
    fn mlp() -> MuseGlimmerMlp {
        MuseGlimmerMlp::new(linear(8, 16), linear(8, 16), linear(16, 8))
    }

    pub fn seeded_inner(seed: u64) -> Option<MuseGlimmerInner> {
        unsafe { mlx_sys::mlx_seed(seed) };
        let mut inner = super::super::spec_paged_settle_tests::maybe_tiny_inner()?;
        let embedding = inner
            .embed_tokens
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        inner.embed_tokens.set_weight(&embedding).unwrap();
        inner.final_norm = norm(8);
        for index in 0..4 {
            let attention = MuseGlimmerAttention::from_projections(
                &inner.config.text_config,
                index,
                false,
                linear(8, 64),
                linear(8, 32),
                linear(8, 32),
                linear(64, 8),
                linear(8, 64),
            )
            .unwrap();
            inner.layers.push(MuseGlimmerDecoderLayer::new(
                attention,
                mlp(),
                norm(8),
                norm(8),
                norm(8),
                norm(8),
            ));
        }
        let draft = MuseGlimmerDFlashConfig {
            num_hidden_layers: 1,
            block_size: 3,
            hidden_size: 8,
            intermediate_size: 16,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            sliding_window: 16,
            max_position_embeddings: 256,
            rms_norm_eps: 1e-5,
            rope_theta: 500000.0,
            target_layers: vec![0, 2],
            mask_token_id: 63,
            causal: false,
            conv_kernel_size: None,
            conv_group_size: None,
            selector_rank: None,
            selector_top_k: None,
            rope_layout: None,
        };
        let attention = DFlashAttention::new(
            &draft,
            linear(8, 64),
            linear(8, 32),
            linear(8, 32),
            linear(64, 8),
            norm(32),
            norm(32),
        );
        inner.dflash = Some(DFlashModel::from_loaded(
            draft,
            linear(16, 8),
            norm(8),
            vec![DFlashLayer::new(attention, mlp(), norm(8), norm(8))],
            norm(8),
        ));
        let paged = inner.paged.as_mut().unwrap();
        let kinds = [
            AttentionKind::Full,
            AttentionKind::SlidingWindow { sliding_window: 16 },
        ];
        paged.prefill_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::ExplicitMask).unwrap())
            .collect();
        paged.decode_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap())
            .collect();
        Some(inner)
    }

    pub fn seeded_dflash2_inner(seed: u64) -> Option<MuseGlimmerInner> {
        unsafe { mlx_sys::mlx_seed(seed) };
        let mut inner =
            super::super::spec_paged_settle_tests::maybe_tiny_inner_with_shape(64, 256, 256)?;
        let embedding = inner
            .embed_tokens
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        inner.embed_tokens.set_weight(&embedding).unwrap();
        inner.final_norm = norm(256);
        for index in 0..4 {
            let attention = MuseGlimmerAttention::from_projections(
                &inner.config.text_config,
                index,
                false,
                linear(256, 64),
                linear(256, 32),
                linear(256, 32),
                linear(64, 256),
                linear(256, 64),
            )
            .unwrap();
            let mlp256 = MuseGlimmerMlp::new(linear(256, 256), linear(256, 256), linear(256, 256));
            inner.layers.push(MuseGlimmerDecoderLayer::new(
                attention,
                mlp256,
                norm(256),
                norm(256),
                norm(256),
                norm(256),
            ));
        }
        let paged = inner.paged.as_mut().unwrap();
        let kinds = [
            AttentionKind::Full,
            AttentionKind::SlidingWindow { sliding_window: 16 },
        ];
        paged.prefill_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::ExplicitMask).unwrap())
            .collect();
        paged.decode_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap())
            .collect();
        Some(inner)
    }
}
