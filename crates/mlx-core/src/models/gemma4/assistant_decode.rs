//! Gemma4 assistant-draft speculative-decode wiring: the family-side
//! [`DsparkStepper`] implementation for the Google assistant draft, plus the
//! assistant prefill that seeds the per-turn state.
//!
//! Split of responsibilities (the assistant mirror of
//! [`super::dspark_decode`]):
//!   * the DRAFT model (Q-only transformer over the target's shared KV,
//!     backbone pre/post projections, tied lm_head) lives in
//!     [`super::assistant`];
//!   * the TARGET-side primitives (verify forward with exposed hidden,
//!     snapshot/commit rollback, KV-source mapping, shared-slot mask) live
//!     in [`super::model`] / [`super::layer_cache`];
//!   * the model-agnostic propose → verify → accept → stop-clamp → commit
//!     loop lives in [`crate::engine::dspark_turn`];
//!   * variant dispatch (`Gemma4DraftStepper`, `begin_dspark_decode`, the
//!     whole-turn core) lives in [`super::dspark_decode`];
//!   * THIS module implements the assistant stepper and prefill.
//!
//! Drafting per round follows mlx-vlm's `_mtp_rounds` semantics: chained
//! single-token AR steps, each attending the target's COMMITTED K/V with the
//! query RoPE'd at the round-constant position of the last committed token,
//! chaining the draft's own `h_prev` output locally. Round 1's `h_prev` is
//! the target's post-final-norm hidden of the last prompt token; after every
//! commit it becomes the verify hidden at the last kept slot.

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};
use crate::engine::backend::{DsparkProposal, DsparkStepper, DsparkVerifyOutput};
use crate::engine::params::ChatParams;
use crate::models::forward::PREFILL_CANCELLED;
use crate::sampling;
use crate::stream::{Stream, StreamContext};

use super::assistant::AssistantSharedKv;
use super::layer_cache::{Gemma4VerifyRollback, commit_after_verify, snapshot_before_verify};
use super::model::{
    AssistantKvSources, GEMMA4_PREFILL_STEP_SIZE, Gemma4Inner, assistant_verify_forward,
    compute_ple, eval_gemma4_caches, forward_body, lm_head_logits,
};

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const PREFILL_CANCELLED_REASON: &str = PREFILL_CANCELLED;

/// Assistant payload of [`super::dspark_decode::Gemma4DraftTurnState`]: the
/// per-turn handoff from `assistant_prefill_with_hidden` to
/// [`crate::engine::backend::DsparkBackend::begin_dspark_decode`].
pub struct AssistantTurnState {
    /// The target's post-final-norm hidden of the LAST PROMPT token,
    /// `[1, 1, backbone_hidden_size]` — round 1's chained `h_prev` seed
    /// (mlx-vlm's deliberate deviation from HF, which seeds from the
    /// pre-norm hidden).
    pub h_prev: MxArray,
    /// Absolute sequence position of the NEXT target-cache slot —
    /// `cached_prefix_len + prefill_len` right after prefill, then advanced
    /// by `keep` on every commit.
    pub next_pos: i32,
}

/// Per-turn gemma4 assistant stepper (the assistant arm of
/// [`super::dspark_decode::Gemma4DraftStepper`]).
///
/// Borrows the model for the whole decode loop. The verify hidden and the
/// rollback are stashed between `verify` and `commit` — they never cross the
/// engine trait (see the invariant on [`DsparkStepper`]).
pub struct Gemma4AssistantStepper<'a> {
    pub inner: &'a mut Gemma4Inner,
    /// Chained backbone hidden `[1, 1, B]` conditioning the next drafting
    /// round — the target's post-final-norm hidden at the LAST COMMITTED
    /// slot. Advanced ONLY by `commit` (propose chains a local copy).
    pub h_prev: MxArray,
    /// Absolute position of the next verify block's anchor (== the current
    /// committed sequence length: prompt + anchor-exclusive generation).
    pub next_pos: i32,
    /// Target-layer indices whose caches hold the draft's shared K/V, one
    /// per attention type ([`super::model::assistant_kv_source_indices`]).
    pub kv_sources: AssistantKvSources,
    /// Config-derived KV-shared slot mask
    /// ([`super::model::dspark_shared_slot_mask`]), passed to every
    /// `snapshot_before_verify`.
    pub shared_slots: Vec<bool>,
    /// Pending rollback from the last `verify`, consumed by `commit`.
    pub rollback: Option<Gemma4VerifyRollback>,
    /// `[1, 1+L, B]` post-final-norm hidden from the last `verify`,
    /// consumed by `commit`.
    pub verify_hidden: Option<MxArray>,
}

impl<'a> Gemma4AssistantStepper<'a> {
    /// Assemble the per-turn stepper from the prefill-derived state plus the
    /// config-derived KV routing (computed by `begin_dspark_decode`).
    pub fn from_turn_state(
        inner: &'a mut Gemma4Inner,
        state: AssistantTurnState,
        kv_sources: AssistantKvSources,
        shared_slots: Vec<bool>,
    ) -> Self {
        Self {
            inner,
            h_prev: state.h_prev,
            next_pos: state.next_pos,
            kv_sources,
            shared_slots,
            rollback: None,
            verify_hidden: None,
        }
    }
}

impl DsparkStepper for Gemma4AssistantStepper<'_> {
    fn propose(
        &mut self,
        anchor_id: u32,
        max_len: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
    ) -> Result<DsparkProposal> {
        let draft = self
            .inner
            .assistant_draft()
            .ok_or_else(|| Error::from_reason("gemma4 assistant propose: no draft model loaded"))?;
        if max_len == 0 {
            return Err(Error::from_reason(
                "gemma4 assistant propose: engine contract violation (max_len == 0 cycles skip propose)",
            ));
        }
        let vocab = draft.config.text_config.vocab_size;
        if (anchor_id as i64) >= vocab {
            return Err(Error::from_reason(format!(
                "gemma4 assistant propose: anchor token {anchor_id} out of vocab range [0, {vocab})"
            )));
        }

        // Shared K/V handles, re-read from the target caches at the START of
        // every propose — always after the previous cycle's commit, so the
        // contents are exactly the committed positions. Never cached across
        // cycles.
        let kv = {
            let caches =
                self.inner.caches.as_ref().ok_or_else(|| {
                    Error::from_reason("gemma4 assistant propose: caches missing")
                })?;
            let fetch = |idx: usize, label: &str| -> Result<(MxArray, MxArray)> {
                caches
                    .get(idx)
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "gemma4 assistant propose: {label} KV source layer {idx} out of range \
                             ({} caches)",
                            caches.len()
                        ))
                    })?
                    .get_cached_kv()
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "gemma4 assistant propose: {label} KV source layer {idx} has no \
                             committed K/V (empty cache)"
                        ))
                    })
            };
            AssistantSharedKv {
                sliding: fetch(self.kv_sources.sliding, "sliding")?,
                full: fetch(self.kv_sources.full, "full")?,
            }
        };

        // Round-constant query position: the absolute position of the LAST
        // COMMITTED token, computed ONCE and held fixed across all chained
        // steps of this round.
        let q_pos = self.next_pos - 1;

        // Greedy detection uses the engine's `sampling::is_greedy_temperature`
        // predicate — the same predicate `run_dspark_turn` keys its accept
        // policy on — so the returned `dists` are empty exactly when the
        // engine expects them empty, and at sampled temperature each row is
        // the EXACT distribution the draw came from.
        let cfg = params.sampling_config.unwrap_or_default();
        let greedy = sampling::is_greedy_temperature(cfg.temperature.unwrap_or(1.0));

        // Chained single-token AR drafting. `h_prev` chains LOCALLY — the
        // stepper's field is advanced only by `commit` — and no target state
        // (caches, cursor) is touched, so propose is repeatable.
        let embed_scale = (self.inner.config.hidden_size as f64).sqrt();
        let mut draft_ids = Vec::with_capacity(max_len);
        let mut draft_dists: Vec<MxArray> = Vec::new();
        let mut h_prev = self.h_prev.clone();
        let mut ids = MxArray::from_int32(&[anchor_id as i32], &[1, 1])?;
        for _ in 0..max_len {
            // Token embedding from the TARGET's table, scaled exactly like
            // the target's own `forward_body` step 1 (handles
            // packed-quantized tables), cast to the chained hidden's dtype
            // when the two differ.
            let token_embed = {
                let raw = self
                    .inner
                    .embed_tokens
                    .forward(&ids)?
                    .mul_scalar(embed_scale)?;
                let want = h_prev.dtype()?;
                if raw.dtype()? == want {
                    raw
                } else {
                    raw.astype(want)?
                }
            };
            let step = draft.forward_step(&token_embed, &h_prev, &kv, q_pos)?;
            let step_logits = step.logits.reshape(&[vocab])?;
            let token = if greedy {
                step_logits.argmax(0, Some(false))?.astype(DType::Int32)?
            } else {
                let dist = sampling::sampling_distribution(&step_logits, Some(cfg))?
                    .astype(DType::Float32)?;
                let token = sampling::sample_dense_distribution_array(&dist, rng)?;
                draft_dists.push(dist);
                token
            };
            ids = token.clip(Some(0.0), None)?.reshape(&[1, 1])?;
            draft_ids.push(token);
            h_prev = step.h_prev_next;
        }

        Ok(DsparkProposal {
            draft_ids: sampling::materialize_draft_tokens(&draft_ids)?,
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists,
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        })
    }

    fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
        if verify_ids.is_empty() {
            return Err(Error::from_reason(
                "gemma4 assistant verify: empty verify block",
            ));
        }
        // Commit-exactly-once defense: a second verify before the previous
        // cycle's commit would orphan its rollback (the caches would then
        // hold TWO uncommitted verify blocks).
        if self.rollback.is_some() || self.verify_hidden.is_some() {
            return Err(Error::from_reason(
                "gemma4 assistant verify: previous verify was never committed",
            ));
        }

        let inner = &mut *self.inner;
        let caches = inner
            .caches
            .as_mut()
            .ok_or_else(|| Error::from_reason("gemma4 assistant verify: caches missing"))?;
        let rb = snapshot_before_verify(caches, verify_ids.len(), &self.shared_slots)?;

        let ids_i32: Vec<i32> = verify_ids.iter().map(|&t| t as i32).collect();
        let block = MxArray::from_int32(&ids_i32, &[1, verify_ids.len() as i64])?;
        let (logits, hidden) = assistant_verify_forward(
            &block,
            &inner.embed_tokens,
            &inner.layers,
            caches,
            &inner.final_norm,
            &inner.lm_head,
            inner.embed_weight_t.as_ref(),
            inner.ple.as_ref(),
            &inner.config,
        )?;

        self.rollback = Some(rb);
        self.verify_hidden = Some(hidden);
        Ok(DsparkVerifyOutput { logits })
    }

    fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
        let rb = self.rollback.take().ok_or_else(|| {
            Error::from_reason("gemma4 assistant commit: no pending verify rollback")
        })?;
        let hidden = self.verify_hidden.take().ok_or_else(|| {
            Error::from_reason("gemma4 assistant commit: no stashed verify hidden")
        })?;
        if keep == 0 {
            return Err(Error::from_reason(
                "gemma4 assistant commit: engine contract violation (keep must be >= 1 — the anchor's slot is unconditionally kept)",
            ));
        }
        if hidden.shape_at(1)? != total_written as i64 {
            return Err(Error::from_reason(format!(
                "gemma4 assistant commit: stashed verify hidden covers {} positions but the engine reports a {}-token verify block",
                hidden.shape_at(1)?,
                total_written
            )));
        }

        // Target side: keep the first `keep` of the verify block's K/V
        // slots, roll back the rest (validated against the shared-slot mask
        // on every commit, full keep included). `commit_after_verify` also
        // rejects `keep > total_written`, so the slice below is in range.
        {
            let caches = self
                .inner
                .caches
                .as_mut()
                .ok_or_else(|| Error::from_reason("gemma4 assistant commit: caches missing"))?;
            commit_after_verify(caches, &rb, keep)?;
        }

        // Draft side: the next round chains from the verify hidden at the
        // LAST KEPT slot; advance the cursor by the kept prefix. The
        // boundary token has no slot — it re-enters as the next cycle's
        // verify anchor.
        self.h_prev = hidden.slice_axis(1, keep as i64 - 1, keep as i64)?;
        self.next_pos += keep as i32;
        Ok(())
    }

    fn eval_boundary(&self, token: &MxArray) {
        // Schedule-only async eval of the next cycle's anchor (gemma4's
        // decode eval pattern: token only, never the logits).
        MxArray::async_eval_arrays(&[token]);
    }
}

impl Gemma4Inner {
    /// Chunked prefill for the assistant draft: target-side compute
    /// byte-identical to the AR path, plus the LAST prompt token's
    /// post-final-norm hidden.
    ///
    /// The last token runs `forward_body` with the hidden kept, then the
    /// `lm_head_logits` tail, which composes to exactly `forward_inner` —
    /// that split is what keeps the target compute byte-identical to AR.
    ///
    /// Returns the sampling-ready last-token logits `[1, vocab]` plus the
    /// turn's [`AssistantTurnState`].
    pub fn assistant_prefill_with_hidden(
        &mut self,
        prefill_tokens: &[u32],
        position_base: i32,
        stream: Stream,
    ) -> Result<(MxArray, AssistantTurnState)> {
        if prefill_tokens.is_empty() {
            return Err(Error::from_reason(
                "gemma4 assistant prefill: empty prefill token set",
            ));
        }
        if self.caches.is_none() {
            self.init_caches_sync()?;
        }

        let inner = &mut *self;
        let caches = inner
            .caches
            .as_mut()
            .ok_or_else(|| Error::from_reason("gemma4 assistant prefill: caches missing"))?;

        let n = prefill_tokens.len() as i64;
        let ids_i32: Vec<i32> = prefill_tokens.iter().map(|&t| t as i32).collect();
        let prompt = MxArray::from_int32(&ids_i32, &[1, n])?;

        {
            let _stream_ctx = StreamContext::new(stream);
            if n > 1 {
                // Body over tokens [0 .. n-1] — the last token is handled by
                // the hidden-keeping forward below (`prefill_body_gemma4`'s
                // split).
                let prefill_len = n - 1;
                let prefill_ids = prompt.slice_axis(1, 0, prefill_len)?;
                let all_embeds = {
                    let emb = inner.embed_tokens.forward(&prefill_ids)?;
                    emb.mul_scalar((inner.config.hidden_size as f64).sqrt())?
                };
                let all_ple: Option<MxArray> = match inner.ple.as_ref() {
                    Some(ple) => Some(compute_ple(&prefill_ids, &all_embeds, ple, prefill_len)?),
                    None => None,
                };
                let mut offset: i64 = 0;
                while offset < prefill_len {
                    // The Err rides `flat_draft_chat_turn`'s
                    // `draft_fail_closed` arm.
                    if inner
                        .turn_cancel
                        .as_ref()
                        .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
                    {
                        return Err(Error::from_reason(PREFILL_CANCELLED));
                    }
                    let end = if prefill_len - offset > GEMMA4_PREFILL_STEP_SIZE {
                        offset + GEMMA4_PREFILL_STEP_SIZE
                    } else {
                        prefill_len
                    };
                    let chunk_embeds = all_embeds.slice_axis(1, offset, end)?;
                    let chunk_ple = all_ple
                        .as_ref()
                        .map(|p| p.slice_axis(1, offset, end))
                        .transpose()?;
                    let _hidden = forward_body(
                        None,
                        Some(chunk_embeds),
                        &inner.embed_tokens,
                        &inner.layers,
                        caches,
                        &inner.final_norm,
                        inner.ple.as_ref(),
                        chunk_ple.as_ref(),
                        &inner.config,
                    )?;
                    // Eval cadence mirrors `prefill_body_gemma4`: full
                    // chunks eval+clear between iterations; the remainder
                    // chunk is covered by the post-body eval below.
                    if end < prefill_len {
                        eval_gemma4_caches(caches)?;
                        if crate::accelerator::cuda_ops_available() {
                            crate::array::clear_cache();
                        } else {
                            crate::array::soft_trim_metal_cache(
                                crate::array::SoftTrimPhase::Prefill,
                            );
                        }
                    }
                    offset = end;
                }
            }
        }
        eval_gemma4_caches(caches)?;

        // Last token: `forward_body` keeping the `[1, 1, hidden]`
        // post-final-norm hidden (the turn's h_prev seed) + the
        // `lm_head_logits` tail — together exactly the AR prefill's
        // last-token `forward_inner`.
        let last = prompt.slice_axis(1, n - 1, n)?;
        let (last_logits, h_last) = {
            let _stream_ctx = StreamContext::new(stream);
            crate::models::gemma4::diagnostic::set_step(-1);
            let hidden = forward_body(
                Some(&last),
                None,
                &inner.embed_tokens,
                &inner.layers,
                caches,
                &inner.final_norm,
                inner.ple.as_ref(),
                None,
                &inner.config,
            )?;
            let logits = lm_head_logits(
                &hidden,
                &inner.embed_tokens,
                &inner.lm_head,
                inner.embed_weight_t.as_ref(),
                &inner.config,
            )?;
            (logits, hidden)
        };
        let last_logits = last_logits.squeeze(Some(&[1]))?;

        Ok((
            last_logits,
            AssistantTurnState {
                h_prev: h_last,
                next_pos: position_base + n as i32,
            },
        ))
    }
}
