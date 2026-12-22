//! Engine-owned MTP (Multi-Token Prediction) propose/verify whole-turn
//! path — the MTP analog of [`crate::engine::paged_turn`]. Families opt in
//! via [`crate::engine::backend::MtpBackend`]; their
//! `ChatBackend::run_speculative_turn` delegates to `run_mtp_turn`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use napi::bindgen_prelude::*;

use crate::array::MxArray;
use crate::decode_profiler::DecodeProfiler;
use crate::engine::backend::{
    FinalizeArgs, MtpBackend, MtpStepper, MtpTurnSetup, ResetScope, SaveStateArgs, TurnOutput,
    WholeTurnArgs,
};
use crate::engine::decode::{StreamingCtx, TurnStreaming, mtp_trace_logits, trace_top2};
use crate::engine::finalize::compute_performance_metrics;
use crate::engine::mtp_decode::{
    MtpCommitAnchor, MtpCycleOutcome, MtpVerifyOutput, mtp_draft_sampling_config,
    mtp_trace_acceptance, sparse_accept_gate, trace_acceptance_dense, trace_acceptance_emit,
    trace_acceptance_greedy, trace_acceptance_sparse,
};
use crate::engine::params::{ChatParams, generated_capacity_hint, resolve_enable_thinking};
use crate::engine::penalties::{
    ReasoningTracker, ThinkingCut, apply_all_penalties_with_prompt_len,
    apply_suppressed_open_token, mask_suppressed_token,
};
use crate::nn::Embedding;
use crate::sampling;
use crate::stream::{Stream, WiredLimitContext};

/// Rows this turn's speculative reservation must cover per verify cycle —
/// the plan's [`crate::engine::plan::SpeculativePlan::lookahead_rows`] at
/// the deepest depth any cycle of the turn can pick (I1: the plan property
/// is the single source; no reserver re-derives `depth + 1`).
///
/// Fixed-depth turns verify exactly `params.mtp_depth` drafts per cycle.
/// Adaptive turns are not bounded by the requested seed depth: the
/// throughput policy's `Explore` state sweeps every depth up to
/// [`crate::engine::adaptive_depth::MAX_DEPTH`]
/// (`AdaptiveDepthPolicy::maybe_explore_transition`), so the reservation
/// must cover that ladder too.
pub fn turn_lookahead_rows(
    plan: crate::engine::plan::SpeculativePlan,
    params: &ChatParams,
) -> usize {
    let max_cycle_depth = if params.mtp_adaptive_depth {
        params
            .mtp_depth
            .max(crate::engine::adaptive_depth::MAX_DEPTH as usize)
    } else {
        params.mtp_depth
    };
    plan.lookahead_rows(max_cycle_depth)
}

/// I4 tripwire: right after a rollback every target-state kind the stepper
/// tracks must sit at ONE frontier — when the stepper knows its recurrent
/// count, it must equal the attention count. Debug builds only (`cargo test`
/// exercises it); release builds rely on the families' epilogue
/// length-agreement checks, which fail closed instead of panicking.
fn debug_assert_one_frontier<S: MtpStepper>(step: &S, site: &str) {
    if cfg!(debug_assertions)
        && let Some(frontier) = step.frontier()
        && let Some(recurrent_tokens) = frontier.recurrent_tokens
    {
        debug_assert_eq!(
            recurrent_tokens, frontier.attn_tokens,
            "{site} left the recurrent state at a different frontier than the attention state",
        );
    }
}

/// One MTP draft+verify cycle, generic over [`MtpStepper`]: draft `depth`
/// tokens, verify them in one batched forward, accept a prefix, commit it,
/// and roll the drafter back to that prefix. Returns the accepted tokens
/// plus `verify_hiddens[:, K, :]` — the seed the next cycle chains from.
///
/// `cut` decides the rows at and after a thinking cut: they select the end
/// tokens, and at row 0 the end tokens are also the first proposals.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(clippy::too_many_arguments)]
pub fn run_mtp_cycle<S: MtpStepper>(
    step: &mut S,
    prev_hidden_in: MxArray,
    prev_emb_in: MxArray,
    last_committed_id: u32,
    embedding: &Embedding,
    token_history: &[u32],
    params: &ChatParams,
    rng: &mut impl rand::Rng,
    profiler: &mut crate::decode_profiler::DecodeProfiler,
    depth: usize,
    ev_depth_policy: Option<&mut crate::engine::adaptive_depth::ExpectedValueDepthPolicy>,
    commit_anchor: MtpCommitAnchor,
    cut: Option<&ThinkingCut>,
) -> Result<(MtpCycleOutcome, MxArray)> {
    run_mtp_cycle_inner(
        step,
        prev_hidden_in,
        prev_emb_in,
        last_committed_id,
        embedding,
        token_history,
        0,
        params,
        rng,
        profiler,
        depth,
        ev_depth_policy,
        commit_anchor,
        cut,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_mtp_cycle_inner<S: MtpStepper>(
    step: &mut S,
    prev_hidden_in: MxArray,
    prev_emb_in: MxArray,
    last_committed_id: u32,
    embedding: &Embedding,
    token_history: &[u32],
    prompt_len: usize,
    params: &ChatParams,
    rng: &mut impl rand::Rng,
    profiler: &mut crate::decode_profiler::DecodeProfiler,
    depth: usize,
    mut ev_depth_policy: Option<&mut crate::engine::adaptive_depth::ExpectedValueDepthPolicy>,
    commit_anchor: MtpCommitAnchor,
    cut: Option<&ThinkingCut>,
    suppressed_open_token: Option<u32>,
) -> Result<(MtpCycleOutcome, MxArray)> {
    use crate::array::{DType, MxArray as A};

    debug_assert!(depth >= 1, "run_mtp_cycle: depth must be >= 1");
    let replaced = cut.map_or(0, |c| c.replaced(depth));
    let end_proposals = cut.map_or(&[][..], |c| c.proposals(replaced));

    // Keep the ORIGINAL cycle-seed hidden alive for the committed-history
    // commit. `prev_hidden_in` is h(token before `last_committed_id`) —
    // the correct hidden to pair with the
    // embedding of `last_committed_id` for that token's MTP slot. The
    // draft loop below moves `prev_hidden_in` into the mutable
    // `prev_hidden` local and overwrites it step by step, so clone the
    // (cheap, refcounted) handle now before that happens.
    let commit_seed_hidden = prev_hidden_in.clone();

    // Step 1: D draft steps via the per-step `draft_step` loop.
    profiler.begin("mtp_draft_total");
    let temperature = params
        .sampling_config
        .and_then(|c| c.temperature)
        .unwrap_or(1.0);
    let sampling_cfg = params.sampling_config.unwrap_or_default();
    let draft_sampling_cfg = mtp_draft_sampling_config(sampling_cfg);
    // Fast-path eligibility: at T=0 with all penalties at defaults, the
    // per-position accept decision collapses to
    // `argmax(verify_logits[i]) == draft_id[i]` (the argmax shortcut in
    // `accept_with_residual`). Compute this before draft construction so
    // the deterministic path can avoid building unused draft probability
    // tensors.
    let penalties_no_op = params.repetition_penalty == 1.0
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0;
    let use_sparse_accept =
        sparse_accept_gate() && sampling::is_greedy_temperature(temperature) && penalties_no_op;
    let use_sparse_stochastic_accept = !sampling::is_greedy_temperature(temperature)
        && penalties_no_op
        && sampling::sparse_distribution_supported(&sampling_cfg)
        && sampling::sparse_distribution_supported(&draft_sampling_cfg);
    let mut prev_hidden = prev_hidden_in;
    let mut prev_emb = prev_emb_in;
    let mut draft_tokens: Vec<MxArray> = Vec::with_capacity(depth);
    let mut draft_probs: Vec<MxArray> = if use_sparse_accept || use_sparse_stochastic_accept {
        Vec::new()
    } else {
        Vec::with_capacity(depth)
    };
    let mut draft_sparse_probs: Vec<sampling::SparseDistribution> = if use_sparse_stochastic_accept
    {
        Vec::with_capacity(depth)
    } else {
        Vec::new()
    };
    for slot in 0..depth {
        // A slot an end token replaces still runs the drafter (its K/V and
        // the distribution row stay in line with the rows after it); only
        // its token is the end's, with no draw.
        let end_token = end_proposals.get(slot).copied();
        let (h_next, draft_logits) =
            step.draft_step_with_persist(&prev_hidden, &prev_emb, slot + 1 < depth)?;
        let logits_1d = if use_sparse_accept {
            None
        } else {
            // draft_logits is [1, vocab]; squeeze to [vocab] for the
            // probability distribution consumed by accept/reject.
            Some(draft_logits.squeeze(Some(&[0]))?)
        };
        let probs = if use_sparse_accept || use_sparse_stochastic_accept {
            None
        } else {
            // The stochastic accept path consumes this `probs` as
            // the proposal density `q` inside `accept_with_residual`
            // (`min(1, p/q)` + `(p - q)+` residual). For Leviathan-Chen
            // exactness `q` MUST be the distribution the
            // draft token was actually drawn from. The draft id below (T>0
            // branch) is drawn via `sampling::sample(&draft_logits, ..)`
            // → `mlx_compiled_sample_full`, which converts logits→logprobs,
            // applies the top_k/top_p/min_p filters ON THE LOGPROBS, then
            // applies temperature ONLY at the final categorical draw.
            //
            // A `softmax(apply_sampling(logits))` rebuild did NOT match that
            // draw: `apply_sampling` scales by temperature FIRST and then
            // filters (and it ERRORS at T=0 because `apply_temperature`
            // rejects `temperature <= 0`). Build `q` from the SAME compiled
            // filter chain instead, via `sampling::sampling_distribution`,
            // which returns `softmax(filtered_logits / temperature)` under the
            // active `sampler_parity_mode()` — matching the draw by
            // construction for ALL configs (incl. the common `top_k==0` plain
            // temperature/top_p case) and both parity modes.
            //
            // NOTE: at T=0 the non-sparse `else` accept branch is only reached
            // when a test forces the gate off; in that case
            // `accept_with_residual` takes its argmax-only shortcut and never
            // reads `q`. `sampling_distribution` at T=0 returns the (valid,
            // 1D `[vocab]`) one-hot argmax distribution — it does NOT error,
            // and is ignored by the accept shortcut — so every T=0 commit
            // decision stays byte-identical. Only the T>0 probability-ratio
            // path is corrected.
            let raw_1d = logits_1d.as_ref().ok_or_else(|| {
                Error::from_reason(
                    "MTP draft logits_1d unexpectedly None (sparse-accept gating mismatch)",
                )
            })?;
            // `sample()` at the draw site uses `params.sampling_config` (the
            // target config), so build `q` from the SAME config — not
            // `draft_sampling_cfg`, which only feeds the sparse path's draw.
            Some(
                sampling::sampling_distribution(raw_1d, params.sampling_config)?
                    .astype(DType::Float32)?,
            )
        };
        let mut sparse_draft = None;
        let token = if use_sparse_stochastic_accept {
            let sparse_rows = sampling::sparse_distributions_from_logits(
                logits_1d.as_ref().ok_or_else(|| {
                    Error::from_reason(
                        "MTP draft logits_1d unexpectedly None (sparse-accept gating mismatch)",
                    )
                })?,
                &draft_sampling_cfg,
            )?
            .ok_or_else(|| {
                Error::from_reason(
                    "MTP sparse stochastic draft path became ineligible after gating",
                )
            })?;
            let draft_dist = sparse_rows.row_owned(0)?;
            let sampled = match end_token {
                Some(token) => token as i32,
                None => draft_dist.as_row().sample(rng)?,
            };
            sparse_draft = Some(draft_dist);
            A::from_int32(&[sampled], &[1])?
        } else if let Some(token) = end_token {
            A::from_int32(&[token as i32], &[1])?
        } else {
            // Sample the drafted token using the same sampling pipeline
            // the main path uses — drafter and verifier must agree on
            // their proposal distribution for Leviathan-Chen.
            sampling::sample(&draft_logits, params.sampling_config)?.reshape(&[1])?
        };
        let draft_metrics = crate::engine::adaptive_depth::DraftMetrics {
            top1_prob_topk: sparse_draft
                .as_ref()
                .and_then(|dist| dist.as_row().top_entry().map(|(_, prob)| prob)),
        };
        if let Some(sparse_draft) = sparse_draft {
            draft_sparse_probs.push(sparse_draft);
        }
        if let Some(probs) = probs {
            draft_probs.push(probs);
        }
        // Keep the draft step's hidden/embedding handles alive even if the
        // EV gate stops here. The fixed-depth path always retains these
        // handles through the cycle tail; matching that lifetime matters
        // for MLX's lazy cache writes.
        prev_hidden = h_next;
        // Feed the sampled device token directly to the next embedding. No
        // per-draft completion/readback/re-upload is required for this chain.
        let emb_2d = embedding.forward(&token)?; // [1, hidden]
        let hidden = emb_2d.shape_at(1)?;
        prev_emb = emb_2d.reshape(&[1, 1, hidden])?;
        draft_tokens.push(token);
        if let Some(policy) = ev_depth_policy.as_mut()
            && draft_tokens.len() < depth
            && end_token.is_none()
        {
            profiler.begin("mtp_draft_gate");
            // Positions count drafted tokens only, as `observe` files them.
            let drafted = draft_tokens.len() - replaced;
            let decision =
                policy.should_continue_after_draft(drafted, depth - replaced, draft_metrics);
            profiler.end();
            tracing::trace!(
                target: "mlx_core::mtp::adaptive",
                drafted_depth = drafted,
                next_depth = decision.next_depth,
                expected_extra_accept = decision.expected_extra_accept,
                required_extra_accept = decision.required_extra_accept,
                continue_drafting = decision.continue_drafting,
                "MTP EV depth gate"
            );
            if !decision.continue_drafting {
                break;
            }
        }
    }
    let draft_ids = sampling::materialize_draft_tokens(&draft_tokens)?;
    let forced = cut.map(|c| c.targets(&draft_ids));
    let forced_at = |row: usize| forced.as_ref().and_then(|f| f.at(row));
    for (index, &token) in draft_ids.iter().enumerate() {
        tracing::trace!(
            target: "mlx_core::mtp::draft",
            step = index,
            input_id = if index == 0 { last_committed_id as i32 } else { draft_ids[index - 1] },
            drafted_id = token,
            "MTP per-step draft"
        );
    }
    profiler.end();
    let effective_depth = draft_ids.len();
    debug_assert!(
        effective_depth >= 1,
        "MTP EV depth gate must leave at least one draft token"
    );
    // `trace!` not `debug!` — the full `draft_ids` vector is per-token
    // detail; one record per cycle would flood a long decode at debug.
    tracing::trace!(
        target: "mlx_core::mtp",
        depth,
        effective_depth,
        draft_ids = ?draft_ids,
        "MTP draft phase complete"
    );

    // Step 2: build verify input [last_committed_id, d_0, ..., d_{D-1}].
    let mut verify_ids: Vec<u32> = Vec::with_capacity(effective_depth + 1);
    verify_ids.push(last_committed_id);
    verify_ids.extend(draft_ids.iter().map(|&id| id as u32));
    // `trace!` not `debug!` — the full `verify_ids` vector is per-token
    // detail; keep debug to compact once-per-cycle summaries.
    tracing::trace!(
        target: "mlx_core::mtp",
        depth,
        effective_depth,
        last_committed_id,
        verify_ids = ?verify_ids,
        "MTP verify input built"
    );
    // Snapshot the main path's GDN linear caches + offset BEFORE verify
    // runs its D+1 sequential forwards. Verify mutates the main-path
    // caches in place; on rejection we restore from this snapshot and replay only
    // the K accepted drafts so the linear recurrent state matches the
    // committed token stream. On full accept the snapshot is discarded —
    // verify already left the linear state correctly advanced.
    profiler.begin("mtp_tape_snapshot");
    step.snapshot_main_linear();
    profiler.end();
    tracing::trace!(
        target: "mlx_core::mtp",
        depth,
        "MTP main-linear caches + offset snapshot taken (pre-verify)"
    );
    // Verify returns BOTH logits and per-position hiddens.
    // Logits: `[1, depth+1, vocab]`; hiddens: `[1, depth+1, hidden]`.
    // We hold off on slicing the hidden until after the accept loop
    // computes K (= number of accepted drafts) so we can pick
    // `verify_hiddens[:, K, :]` — the correct prediction context for
    // the next cycle's first MTP draft.
    // The gap between `mtp_cycle` and this floor is the headroom
    // available to algorithmic work.
    let verify_only_t0 = profiler.is_enabled().then(std::time::Instant::now);
    profiler.begin("mtp_verify_dispatch");
    let trace_acceptance = mtp_trace_acceptance();
    let verify_step_res = step.verify_step(&verify_ids, embedding, effective_depth);
    profiler.end();
    let MtpVerifyOutput {
        logits: verify_logits,
        hiddens: verify_hiddens,
    } = verify_step_res?;
    let verify_logits = match suppressed_open_token {
        Some(open_id) => mask_suppressed_token(&verify_logits, open_id)?,
        None => verify_logits,
    };
    tracing::debug!(
        target: "mlx_core::mtp",
        depth = effective_depth,
        requested_depth = depth,
        verify_tokens = effective_depth + 1,
        "MTP verify dispatched (batched target forward over depth+1 tokens)"
    );
    // Async-eval over verify outputs. By default we dispatch verify
    // (logits + hiddens) via `async_eval` instead of the synchronous
    // `eval()` below. The kernel launch returns immediately, letting the
    // CPU construct the accept loop's penalty / softmax / slice graph
    // while the verify command buffer is still executing on the GPU. The
    // first downstream `eval()` (the accept loop's `p_target.eval()` at
    // the per-position softmax) syncs on completion. Semantic equivalent
    // of MTPLX's `LAZY_VERIFY_LOGITS` (`MTPLX/mtplx/generation.py:49,
    // 3894`).
    //
    // We batch `verify_hiddens` into the same async_eval call so MLX's
    // scheduler can fuse it with the verify logits graph (they share
    // the per-position `final_norm` outputs). Only the post-accept
    // `verify_hiddens[:, K, :]` slice is actually realised on-device
    // by the chained-cycle path; for the default Step-A path the
    // batch eval is still cheap (one extra command-buffer entry).
    // Fast-path acceptance. When eligible, collapse the D+1 per-position
    // softmax materializations into ONE batched
    // `argmax(verify_logits, axis=-1)` op + one `.eval()` reading
    // D+1 int32 values.
    //
    // Why this is safe:
    //   * T=0 → `accept_with_residual` only reads `argmax(p_target)`
    //     vs `draft_id`. `softmax` is monotone so `argmax(softmax(x))
    //     == argmax(x)`. No probabilities are ever consumed.
    //   * Penalties default → `apply_all_penalties` is the identity,
    //     so `hist_extended` does NOT affect the per-position logits.
    //     We can compute all D+1 argmaxes BEFORE the accept loop.
    //   * Bonus token on full-accept = argmax at position D, also a
    //     trivial readout from the same batched array.
    //
    // When ineligible (T>0, or any penalty non-default), fall through to
    // the per-position path below.

    profiler.begin("mtp_verify_eval");
    MxArray::async_eval_arrays(&[&verify_logits]);
    tracing::debug!(
        target: "mlx_core::mtp::verify_async_eval",
        depth = effective_depth,
        requested_depth = depth,
        "async_eval verify logits; the hidden slice rides the lazy graph"
    );
    profiler.end();
    if let Some(t0) = verify_only_t0 {
        profiler.record_duration("mtp_verify_floor", t0.elapsed());
    }
    let vocab = verify_logits.shape_at(2)?;

    // Step 3: per-position accept/reject. Build extended history as
    // we accept; rejecting at position i halts the loop.
    let mut accepted_tokens: Vec<u32> = Vec::with_capacity(effective_depth + 1);
    let mut all_accepted = true;
    let mut rejection_residual: Option<i32> = None;

    if use_sparse_accept {
        // ONE batched argmax over all D+1 verify positions. Shape
        // `[1, D+1, vocab]` → `[1, D+1]` int32. At T=0 we care only
        // about per-position argmax — no full-vocab softmax
        // materialization needed.
        //
        // `verify_logits` is still lazy from the verify dispatch's
        // `async_eval`. The `.eval()` below is the SINGLE sync point for
        // the accept loop — vs the D × per-position `p_target.eval()`
        // path that forces D full-vocab softmaxes through Metal.
        profiler.begin("mtp_accept_argmax");
        let argmax_arr = verify_logits.argmax(-1, None)?;
        argmax_arr.eval();

        // Extract D+1 int32s into a CPU buffer. `verify_logits` was
        // `[1, D+1, vocab]`; the argmax over the last axis yields
        // `[1, D+1]`. We read flat positions 0..=depth.
        let mut target_argmax: Vec<i32> = Vec::with_capacity(effective_depth + 1);
        for i in 0..=effective_depth {
            target_argmax.push(match forced_at(i) {
                Some(token) => token as i32,
                None => argmax_arr.item_at_int32(i)?,
            });
        }
        profiler.end();

        // Accept loop runs entirely on CPU buffers — no further GPU
        // syncs. The Leviathan-Chen accept-reject coin is unused at
        // T=0 (deterministic argmax decision); `rng` is intentionally
        // not advanced, matching `accept_with_residual`'s T=0
        // shortcut (zero RNG consumed).
        profiler.begin("mtp_accept_loop");
        for i in 0..effective_depth {
            let target_id = target_argmax[i];
            let accept = target_id == draft_ids[i];
            if trace_acceptance {
                let top2 = verify_logits
                    .slice(&[0, i as i64, 0], &[1, (i + 1) as i64, vocab])
                    .and_then(|s| s.squeeze(Some(&[0, 1])))
                    .and_then(|v1d| trace_top2(&v1d, vocab))
                    .ok();
                trace_acceptance_greedy(
                    effective_depth,
                    i,
                    token_history.len(),
                    last_committed_id,
                    draft_ids[i],
                    target_id,
                    accept,
                    top2.as_ref(),
                );
            }
            tracing::trace!(
                target: "mlx_core::mtp::accept",
                pos = i,
                draft_id = draft_ids[i],
                target_id,
                accepted = accept,
                "MTP sparse accept position"
            );
            if accept {
                let id_u = target_id as u32;
                accepted_tokens.push(id_u);
            } else {
                all_accepted = false;
                rejection_residual = Some(target_id);
                accepted_tokens.push(target_id as u32);
                break;
            }
        }
        if all_accepted {
            // Bonus token = argmax at position D. Same batched
            // array, no extra ops, no extra eval.
            let bonus_id = target_argmax[effective_depth] as u32;
            tracing::trace!(
                target: "mlx_core::mtp::accept",
                bonus_id,
                "MTP bonus token (full accept, sparse path)"
            );
            accepted_tokens.push(bonus_id);
        }
        profiler.end();
    } else if use_sparse_stochastic_accept {
        profiler.begin("mtp_accept_sparse_probs");
        let target_sparse = sampling::sparse_distributions_from_logits(
            &verify_logits,
            &sampling_cfg,
        )?
        .ok_or_else(|| {
            Error::from_reason("MTP sparse stochastic target path became ineligible after gating")
        })?;
        profiler.end();

        // Exact stochastic accept loop over tiny CPU-side top-k distributions.
        // No per-position full-vocab softmax/eval; rejection residuals and the
        // full-accept bonus sample from the same precomputed target rows.
        profiler.begin("mtp_accept_loop");
        // `i` indexes several parallel collections (`target_sparse`,
        // `draft_sparse_probs`, `draft_ids`) and doubles as the trace `pos`,
        // so a single `enumerate()` over one of them would not be clearer.
        #[allow(clippy::needless_range_loop)]
        for i in 0..effective_depth {
            if let Some(token) = forced_at(i) {
                let accept = draft_ids[i] == token as i32;
                accepted_tokens.push(token);
                if !accept {
                    all_accepted = false;
                    rejection_residual = Some(token as i32);
                    break;
                }
                continue;
            }
            let target_p = target_sparse.row(i)?;
            let draft_q = draft_sparse_probs
                .get(i)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "MTP sparse stochastic draft distribution missing at position {}",
                        i
                    ))
                })?
                .as_row();
            let (accept, out_tok) =
                sampling::accept_with_residual_sparse(target_p, draft_q, draft_ids[i], rng)?;
            if trace_acceptance {
                trace_acceptance_sparse(
                    "sparse_stochastic",
                    effective_depth,
                    i,
                    token_history.len(),
                    last_committed_id,
                    draft_ids[i],
                    target_p,
                    draft_q,
                    accept,
                    out_tok,
                );
            }
            tracing::trace!(
                target: "mlx_core::mtp::accept",
                pos = i,
                draft_id = draft_ids[i],
                out_tok,
                accepted = accept,
                "MTP sparse stochastic accept position"
            );
            if accept {
                let id_u = out_tok as u32;
                accepted_tokens.push(id_u);
            } else {
                all_accepted = false;
                rejection_residual = Some(out_tok);
                accepted_tokens.push(out_tok as u32);
                break;
            }
        }

        if all_accepted {
            let bonus_id = match forced_at(effective_depth) {
                Some(token) => token,
                None => target_sparse.row(effective_depth)?.sample(rng)? as u32,
            };
            tracing::trace!(
                target: "mlx_core::mtp::accept",
                bonus_id,
                "MTP bonus token (full accept, sparse stochastic path)"
            );
            accepted_tokens.push(bonus_id);
        }
        profiler.end();
    } else {
        let mut hist_extended: Vec<u32> = token_history.to_vec();
        // Before the first rejection, every target row sees the known draft
        // prefix. Build those deterministic distributions together, then keep
        // acceptance coins and residual/bonus draws in their original order.
        profiler.begin("mtp_accept_loop");
        let mut targets = Vec::with_capacity(effective_depth);
        for (i, &draft_id) in draft_ids.iter().enumerate() {
            let v_slice = verify_logits.slice(&[0, i as i64, 0], &[1, (i + 1) as i64, vocab])?;
            let v_logits_1d = v_slice.squeeze(Some(&[0, 1]))?;
            let penalized = apply_all_penalties_with_prompt_len(
                v_logits_1d,
                &hist_extended,
                prompt_len,
                params,
            )?;
            targets.push(
                sampling::sampling_distribution(&penalized, params.sampling_config)?
                    .astype(DType::Float32)?,
            );
            hist_extended.push(draft_id as u32);
        }
        let sampling_cfg = params.sampling_config.unwrap_or_default();
        let greedy_targets =
            if sampling::is_greedy_temperature(sampling_cfg.temperature.unwrap_or(1.0)) {
                let tokens = targets
                    .iter()
                    .map(|p| p.argmax(0, None))
                    .collect::<Result<Vec<_>>>()?;
                Some(sampling::materialize_draft_tokens(&tokens)?)
            } else {
                let roots = targets.iter().chain(draft_probs.iter()).collect::<Vec<_>>();
                MxArray::eval_arrays_with_context(&roots, "mtp_sampled_accept")?;
                None
            };
        for (i, p_target) in targets.iter().enumerate() {
            if let Some(token) = forced_at(i) {
                let accept = draft_ids[i] == token as i32;
                accepted_tokens.push(token);
                if !accept {
                    all_accepted = false;
                    rejection_residual = Some(token as i32);
                    break;
                }
                continue;
            }
            let (accept, out_tok) = if let Some(targets) = &greedy_targets {
                (targets[i] == draft_ids[i], targets[i])
            } else {
                sampling::accept_with_residual(
                    p_target,
                    &draft_probs[i],
                    draft_ids[i],
                    &sampling_cfg,
                    rng,
                )?
            };
            if trace_acceptance
                && let Err(e) = trace_acceptance_dense(
                    effective_depth,
                    i,
                    token_history.len(),
                    last_committed_id,
                    draft_ids[i],
                    p_target,
                    &draft_probs[i],
                    &sampling_cfg,
                    accept,
                    out_tok,
                )
            {
                trace_acceptance_emit(serde_json::json!({
                    "schema_version": 1,
                    "path": "legacy_dense",
                    "depth": effective_depth,
                    "requested_depth": depth,
                    "slot": i,
                    "position": token_history.len() + i,
                    "last_committed_id": last_committed_id,
                    "draft_id": draft_ids[i],
                    "accepted": accept,
                    "out_token": out_tok,
                    "error": e.reason,
                }));
            }
            tracing::trace!(
                target: "mlx_core::mtp::accept",
                pos = i,
                draft_id = draft_ids[i],
                out_tok,
                accepted = accept,
                "MTP legacy accept position"
            );
            if accept {
                let id_u = out_tok as u32;
                accepted_tokens.push(id_u);
            } else {
                all_accepted = false;
                rejection_residual = Some(out_tok);
                accepted_tokens.push(out_tok as u32);
                break;
            }
        }

        if all_accepted {
            // Step 4 (bonus): sample from verify position D (after all
            // drafts accepted). Apply penalties consistent with the
            // extended history.
            let i = effective_depth;
            let bonus_id = match forced_at(i) {
                Some(token) => token,
                None => {
                    let v_slice =
                        verify_logits.slice(&[0, i as i64, 0], &[1, (i + 1) as i64, vocab])?;
                    let v_logits_1d = v_slice.squeeze(Some(&[0, 1]))?;
                    let penalized = apply_all_penalties_with_prompt_len(
                        v_logits_1d,
                        &hist_extended,
                        prompt_len,
                        params,
                    )?;
                    let bonus = sampling::sample(&penalized, params.sampling_config)?;
                    bonus.eval();
                    bonus.item_at_int32(0)? as u32
                }
            };
            tracing::trace!(
                target: "mlx_core::mtp::accept",
                bonus_id,
                "MTP bonus token (full accept, legacy path)"
            );
            accepted_tokens.push(bonus_id);
        }
        profiler.end();
    }

    // Diagnostic — `MLX_MTP_TRACE_LOGITS=1` per-committed-token verify
    // top-2 logit trace. Runs AFTER the accept loop so it is read-only
    // and does not perturb the sparse/per-position accept hot path. Each
    // `accepted_tokens[j]` was committed from verify slot `j` of the
    // batched verify forward; `verify_logits` is `[1, depth+1, vocab]`.
    // The first `K` slots are accepted drafts; the final slot is the
    // boundary token (bonus on full accept, residual on rejection).
    // Position label `token_history.len() + j` aligns with the AR
    // loop's `$hist.len() + 1` numbering (same prompt base).
    if mtp_trace_logits() {
        for (j, &committed_id) in accepted_tokens.iter().enumerate() {
            let slot = j as i64;
            let source = if all_accepted && j + 1 == accepted_tokens.len() {
                "verify-bonus"
            } else if !all_accepted && j + 1 == accepted_tokens.len() {
                "verify-residual"
            } else {
                "verify-draft"
            };
            let v_slice_res = verify_logits
                .slice(&[0, slot, 0], &[1, slot + 1, vocab])
                .and_then(|s| s.squeeze(Some(&[0, 1])));
            match v_slice_res.and_then(|v1d| trace_top2(&v1d, vocab)) {
                Ok(t2) => {
                    eprintln!(
                        "MTP_TRACE_LOGITS source={} verify_slot={} pos={} \
                         token_id={} top1_id={} top1_logit={:.6} top2_id={} \
                         top2_logit={:.6} gap={:.6}",
                        source,
                        j,
                        token_history.len() + j,
                        committed_id,
                        t2.top1_id,
                        t2.top1_logit,
                        t2.top2_id,
                        t2.top2_logit,
                        t2.top1_logit - t2.top2_logit,
                    );
                }
                Err(e) => {
                    eprintln!(
                        "MTP_TRACE_LOGITS source={} verify_slot={} pos={} ERROR {}",
                        source,
                        j,
                        token_history.len() + j,
                        e.reason,
                    );
                }
            }
        }
    }

    // Step 5: rollback. `accepted_drafts` is the number of draft
    // tokens (out of `effective_depth`) whose K/V we are KEEPING in BOTH the
    // main and the MTP draft caches. The rest must be discarded.
    //
    // Layout BEFORE this cycle (right after the macro's Step A):
    //   - Main offset advanced by 1 (Step A wrote K/V for `y`, the
    //     prior cycle's last accepted token, at the next free slot).
    //   - MTP draft offset unchanged since the prior cycle's
    //     rollback (the MTP path mirrors a snapshot of the main
    //     offset and only moves on draft / rollback).
    //
    // Verify wrote K/V for ALL `effective_depth + 1` inputs of
    // `[last_committed_id, d_0, .., d_{effective_depth-1}]` into the
    // MAIN cache (advancing main offset by `effective_depth + 1`). Draft
    // steps wrote K/V for the `effective_depth` drafted tokens into the
    // MTP cache (advancing MTP offset by `effective_depth`).
    //
    //   - On full accept: ALL `effective_depth + 1` verify positions are kept
    //     in main (last_committed + `effective_depth` drafts) and ALL `effective_depth`
    //     draft positions are kept in MTP. The bonus token has no
    //     K/V written this cycle — its K/V will be laid down by the
    //     NEXT cycle's Step A.
    //   - On rejection after `K` accepted drafts: we keep the
    //     last_committed slot + the first `K` draft slots in main
    //     (= `K + 1` main verify slots) and the first `K` slots in
    //     MTP. The REJECTED draft's K/V is discarded by offset
    //     rewind in BOTH caches. The verifier's residual sample is
    //     emitted as a token but has no K/V written this cycle —
    //     its K/V will be laid down by the NEXT cycle's Step A.
    //
    // Both deltas reduce to `accepted_drafts - effective_depth`:
    //   - main_delta = (K + 1) - (effective_depth + 1) = K - effective_depth
    //   - mtp_delta  = K       - effective_depth
    let accepted_drafts = if all_accepted {
        effective_depth
    } else {
        // accepted_tokens contains `K` accepted drafts + 1 residual.
        accepted_tokens.len() - 1
    };
    // Per-cycle acceptance: feeds the profiler's acceptance summary
    // (surfaced on `PerformanceMetrics` + the stderr report). End tokens that
    // replaced proposals are not drafts.
    let (drafted, drafts_accepted) = (
        effective_depth - replaced,
        accepted_drafts.saturating_sub(replaced),
    );
    if drafted > 0 {
        if let Some(policy) = ev_depth_policy.as_mut() {
            policy.observe(drafted, drafts_accepted);
        }
        profiler.record_mtp_cycle(drafted, drafts_accepted);
    }
    tracing::debug!(
        target: "mlx_core::mtp",
        depth = effective_depth,
        requested_depth = depth,
        accepted_drafts,
        all_accepted,
        committed = accepted_tokens.len(),
        "MTP cycle accept result"
    );

    // Committed-history commit.
    //
    // Step-A cycles commit the full newly emitted sequence
    // `[last_committed_id] ++ accepted_tokens`: Step A sampled
    // `last_committed_id`, so it is not in the persistent MTP cache yet.
    //
    // Chained cycles skip Step A. Their `last_committed_id` is the prior
    // cycle's boundary token, already committed by that prior cycle. The
    // commit must therefore skip the anchor and append only
    // `accepted_tokens`, advancing the stepper's committed length by the
    // number of
    // newly emitted tokens. Re-committing the anchor would drift the MTP
    // RoPE base by one slot per chained cycle.
    let committed_ids: Vec<u32> = match commit_anchor {
        MtpCommitAnchor::IncludeAnchor => {
            let mut ids = Vec::with_capacity(accepted_tokens.len() + 1);
            ids.push(last_committed_id);
            ids.extend(accepted_tokens.iter().copied());
            ids
        }
        MtpCommitAnchor::SkipAlreadyCommittedAnchor => accepted_tokens.clone(),
    };
    profiler.begin("mtp_commit");
    let commit_res = step.commit_mtp(
        commit_anchor,
        &commit_seed_hidden,
        &verify_hiddens,
        &committed_ids,
        accepted_drafts,
        embedding,
    );
    profiler.end();
    commit_res?;

    profiler.begin("mtp_rollback");
    step.rollback(accepted_drafts, effective_depth);
    profiler.end();
    tracing::debug!(
        target: "mlx_core::mtp",
        accepted_drafts,
        depth = effective_depth,
        requested_depth = depth,
        offset_delta = accepted_drafts as i64 - effective_depth as i64,
        "MTP rollback applied"
    );
    if let Some(err) = step.take_rollback_error() {
        return Err(err);
    }

    // On rejection, restore the main path's GDN linear caches (back to
    // "after Step A": Step A processed `y_N` and the snapshot was taken
    // right after) and replay the K + 1 committed tokens that verify
    // processed but the restore discarded:
    //   * `last_committed_id` (= y_{N+1}, the token Step A sampled
    //     and the cycle treated as the verify-position-0 anchor),
    //   * `d_0..d_{K-1}` (the K accepted drafts).
    // The residual sample R is NOT replayed — its K/V will be laid
    // down by the NEXT outer iteration's Step A (it becomes `y` at
    // the loop boundary).
    //
    // Post-replay main offset = snapshot_offset + K + 1, matching
    // what the previous direct `adjust_offset(K - depth)` rollback
    // produced. Post-replay linear state = AR equivalent for the
    // `[y_N, y_{N+1}, d_0..d_{K-1}]` token prefix.
    //
    // On full accept the rollback hook receives `(accepted_drafts=depth,
    // depth)` and may still normalize the main linear state from the
    // recorded tape. The verifier's full window is logically kept, but
    // the dense GDN recurrent cache must remain byte-compatible with
    // serial AR across the next Step A.
    if !all_accepted {
        let mut replay_ids: Vec<u32> = Vec::with_capacity(accepted_drafts + 1);
        replay_ids.push(last_committed_id);
        // accepted_tokens = [d_0, .., d_{K-1}, residual]; we replay
        // only the K accepted drafts (NOT the residual).
        replay_ids.extend_from_slice(&accepted_tokens[..accepted_drafts]);
        tracing::debug!(
            target: "mlx_core::mtp",
            replay_token_count = replay_ids.len(),
            last_committed_id,
            "MTP tape replay (restore main caches + replay accepted prefix)"
        );
        profiler.begin("mtp_tape_replay");
        let replay_res = step.restore_and_replay_main(&replay_ids, embedding);
        profiler.end();
        replay_res?;
    }
    // Post-rollback frontier point: the rollback + (on rejection) replay
    // transaction is complete on BOTH accept shapes, so every state kind the
    // stepper tracks must have converged on the accepted frontier.
    debug_assert_one_frontier(step, "MTP cycle rollback");

    let _ = rejection_residual; // documented above; only used for clarity
    // `prev_hidden` / `prev_emb` are no longer needed (they were the
    // INPUTS to the cycle's drafts; the verify pass downstream of
    // them is already evaluated). They drop at end-of-function with
    // the rest of the locals; the underlying lazy MLX arrays stay
    // alive as long as any other handle still holds them.

    // Pick the position-K slice of `verify_hiddens` and return it so the
    // caller can chain cycles: the NEXT cycle's first MTP draft uses this
    // hidden as `prev_hidden`, eliminating the per-cycle main-model
    // "Step A" forward.
    //
    // Semantics: `verify_hiddens[K]` is the post-final-norm hidden at
    // verify position K — the prediction context for the committed
    // token at position K+1 of `[last_committed, d_0, ..., d_{D-1}]`,
    // i.e. the BONUS token on full-accept (K=D, position K+1 = bonus's
    // would-be slot) or the RESIDUAL token on rejection (K<D, position
    // K+1 = rejected draft's slot, replaced by residual). Either way,
    // the next cycle's MTP draft gets `(prev_hidden=verify_hiddens[K],
    // prev_emb=embed(committed_K+1))` which matches the training
    // contract of the MTP head: `MTP(h_t, embed(t+1)) -> logits at
    // t+2`.
    //
    // Why K (not D, not D+1): position D only matches when ALL drafts
    // are accepted (K==D). Chaining a partial-accept cycle from
    // position D's hidden — the prediction context for the rejected
    // draft — diverges the MTP head's drafts from main, dropping mean
    // acceptance from ~1.5 to ~0.8 tokens/cycle.
    let hidden_dim = verify_hiddens.shape_at(2)?;
    let verify_hidden_k = verify_hiddens.slice(
        &[0, accepted_drafts as i64, 0],
        &[1, (accepted_drafts + 1) as i64, hidden_dim],
    )?;
    Ok((
        MtpCycleOutcome {
            tokens: accepted_tokens,
            requested_depth: depth,
            effective_depth,
        },
        verify_hidden_k,
    ))
}

/// Required arguments of [`run_mtp_turn`] — the MTP analog of
/// [`crate::engine::decode::DecodeLoopArgs`]. The turn-constant
/// `embedding_weight` + the per-cycle scratch live on the [`MtpStepper`]
/// (captured at `begin_mtp_decode`), so they are NOT here.
pub struct MtpTurnArgs<'a> {
    /// First generated token (sampled from the prefill logits BEFORE the
    /// turn). The loop takes ownership; its final reassignment is not
    /// observed by callers.
    pub y: MxArray,
    /// Requested draft depth for this turn (`params.mtp_depth`) — the
    /// macro's `mtp_depth`. The stepper still applies its intra-cycle
    /// adaptive/EV gates on top.
    pub depth: usize,
    pub params: &'a ChatParams,
    pub reasoning_tracker: &'a mut ReasoningTracker,
    pub profiler: &'a mut DecodeProfiler,
    pub max_new_tokens: i32,
    pub eos_id: u32,
    pub generated_tokens: &'a mut Vec<u32>,
    pub token_history: &'a mut Vec<u32>,
    pub finish_reason: &'a mut String,
    pub first_token_instant: &'a mut Option<Instant>,
    pub report_perf: bool,
    pub generation_stream: Stream,
    /// Prompt-prefix MTP seed inputs, forwarded into [`MtpTurnSetup`] so
    /// [`MtpBackend::begin_mtp_decode`] can commit the prompt prefix into the
    /// drafter's committed-history cache before the loop. `None` ⇒ no prompt
    /// seed, and the drafter builds cycle history from decode tokens alone.
    pub prompt_hidden: Option<MxArray>,
    pub prompt_hidden_ids: Option<Vec<u32>>,
    /// Per-turn cooperative cancel flag (H2) — the family core's clone of
    /// the backend-installed `turn_cancel`. Polled at every per-step /
    /// per-cycle snapshot point the STREAMING path already polls, so a
    /// disconnected non-streaming client stops a speculative decode
    /// instead of holding the model mutex to budget exhaustion. `None` ⇒
    /// legacy behavior (no sync cancellation). Streaming turns pass the
    /// SAME flag here as in `StreamingCtx.cancelled`; the polls are
    /// idempotent so double-polling is harmless.
    pub cancel_flag: Option<&'a AtomicBool>,
}

/// Terminal outs of [`run_mtp_turn`] the caller threads into its save /
/// next-turn bookkeeping — the engine-owned surfaces of the cache-position,
/// desync-latch, and rollback-observation side channels the family code reads
/// after the speculative loop.
///
pub struct MtpTurnOutcome {
    /// Whether the LAST emitted token's K/V is already in the physical
    /// cache. The save uses `drop_last_always = !last_in_cache` (the
    /// 90128bfd unforwarded-boundary rule). == the macro's
    /// `last_in_cache` ident at loop exit.
    pub last_in_cache: bool,
    /// Whether a mid-cycle stop left the FLAT caches desynced
    /// (`rollback_unemitted` with `unemitted > 0`). Flat / MoE set it;
    /// the paged stepper's [`MtpStepper::into_desynced`] MUST return
    /// `false`. Postcondition backing that contract: after
    /// [`MtpStepper::rollback_unemitted`] returns, ALL of the paged
    /// stepper's target-state kinds (paged K/V cursor AND recurrent/GDN
    /// state) sit at the drop-last-of-emitted frontier — the same frontier
    /// the family's saved history is truncated to — so no heal latch is
    /// needed; a rewind failure must instead surface through
    /// [`MtpStepper::take_replay_error`] (polled right after the rollback)
    /// and fail the turn closed. The caller propagates this flag into
    /// `self.flat_mtp_caches_desynced` exactly as the post-macro code does.
    pub desynced: bool,
    /// Number of accepted cycle tokens that could not be emitted before the
    /// terminal condition and were passed to
    /// [`MtpStepper::rollback_unemitted`]. This is computed by the engine,
    /// independently of the family stepper's desync latch, so integration tests
    /// can verify the production rollback-to-latch edge instead of trusting the
    /// latch as its own oracle. Zero means the turn stopped on a clean cycle
    /// boundary (or never entered a speculative cycle).
    pub rollback_unemitted: usize,
}

struct DecodeProgressTrace {
    enabled: bool,
    turn_start: Instant,
    window_start: Instant,
    last_generated: usize,
    next_generated: usize,
}

impl DecodeProgressTrace {
    fn new(enabled: bool, generated: usize) -> Self {
        let now = Instant::now();
        Self {
            enabled,
            turn_start: now,
            window_start: now,
            last_generated: generated,
            next_generated: generated.saturating_div(32).saturating_add(1) * 32,
        }
    }

    fn emit_if_due(&mut self, generated: usize, profiler: &DecodeProfiler) {
        if !self.enabled || generated < self.next_generated {
            return;
        }

        let now = Instant::now();
        let window_tokens = generated.saturating_sub(self.last_generated);
        let window_elapsed_ms = now
            .saturating_duration_since(self.window_start)
            .as_secs_f64()
            * 1000.0;
        let elapsed_ms = now.saturating_duration_since(self.turn_start).as_secs_f64() * 1000.0;
        let window_tok_s = if window_elapsed_ms > 0.0 {
            window_tokens as f64 / (window_elapsed_ms / 1000.0)
        } else {
            0.0
        };
        let (mtp_mean_drafts, mtp_cycles) = profiler
            .mtp_acceptance_summary()
            .map(|(mean, _, cycles)| (mean, cycles))
            .unwrap_or((0.0, 0));

        tracing::info!(
            target: "mlx_core::inference",
            event = "decode_progress",
            mode = "mtp",
            generated_tokens = generated,
            window_tokens,
            window_elapsed_ms,
            window_tok_s,
            elapsed_ms,
            mtp_cycles,
            mtp_mean_drafts,
            mtp_mean_total = profiler.mtp_mean_accepted_tokens_total().unwrap_or(0.0),
            "decode progress"
        );

        self.last_generated = generated;
        self.window_start = now;
        self.next_generated = generated.saturating_div(32).saturating_add(1) * 32;
    }
}

/// Engine-owned MTP propose/verify whole-turn loop, generic over
/// [`MtpBackend`] — the MTP analog of
/// [`crate::engine::decode::run_decode_loop`].
///
/// Calls [`MtpBackend::begin_mtp_decode`] to build the per-turn stepper,
/// then drives the outer loop: the initial-`y` emit, Step A vs.
/// chained-hidden routing, [`run_mtp_cycle`] per cycle, the per-token emit
/// loop, and the mid-cycle-stop `rollback_unemitted`. Returns the
/// [`MtpTurnOutcome`] (`last_in_cache` + `desynced`) AND surfaces any
/// full-accept GDN tape-replay error stashed by the infallible
/// [`MtpStepper::rollback`] via [`MtpStepper::take_replay_error`] after the
/// loop.
///
/// The optional `streaming` arm emits at the SAME three sites the sync path
/// pushes (the initial-`y` push, Step A's sampled token, and the cycle emit
/// loop) plus the pre-loop cancellation break, routed through the shared
/// [`StreamingCtx`] / [`crate::engine::backend::StreamEmitter`] /
/// [`crate::engine::backend::ChunkSink`] abstraction — the SAME emitter
/// type / incremental detokenization (`step_decode_stream`) /
/// reasoning-suppression gate `run_decode_loop` uses. `None` ⇒ the SYNC
/// (non-streaming) path; both share ONE loop with a sink switch, so the
/// sync path is byte-identical with or without the arm wired.
pub fn run_mtp_turn<B: MtpBackend, R: rand::Rng>(
    backend: &mut B,
    rng: &mut R,
    args: MtpTurnArgs<'_>,
    mut streaming: Option<StreamingCtx<'_, '_>>,
) -> Result<MtpTurnOutcome> {
    let inference_info_enabled =
        tracing::enabled!(target: "mlx_core::inference", tracing::Level::INFO);
    let MtpTurnArgs {
        mut y,
        depth,
        params: p,
        reasoning_tracker: tracker,
        profiler,
        max_new_tokens: max,
        eos_id,
        generated_tokens: generated,
        token_history: hist,
        finish_reason: reason,
        first_token_instant: first_tok,
        report_perf: report,
        generation_stream,
        prompt_hidden,
        prompt_hidden_ids,
        cancel_flag,
    } = args;
    let prompt_len = hist.len().saturating_sub(generated.len());
    // One closure for every cancel snapshot point below — sync turns poll
    // `cancel_flag` directly; streaming turns pass the same flag, so a
    // single ungated read covers both paths byte-identically.
    let turn_cancelled = || cancel_flag.is_some_and(|flag| flag.load(Ordering::Relaxed));
    let mut decode_progress = DecodeProgressTrace::new(inference_info_enabled, generated.len());

    // Materialize the first sampled token's id before building the setup.
    // The eager block's prompt seed read `y.item_at_int32(0)` after a
    // `y.eval()` to append `y` to the committed run `[prompt_ids[1..], y]`;
    // `begin_mtp_decode` now owns that seed, so the engine evals `y` once
    // here and hands the id through the setup. `y.eval()` is idempotent —
    // the loop's initial-emit re-evals the same materialized value, so the
    // sampled token (and every downstream commit) is byte-identical.
    tracker.enforce_next_token(&mut y)?;
    y.eval();
    let first_sampled_token = y.item_at_int32(0)? as u32;

    // The turn-constant embedding weight + the requested depth + the
    // per-cycle scratch (and the prompt-prefix seed) are captured into the
    // stepper at `begin_mtp_decode` (the analog of `begin_paged_decode`). The
    // macro threaded `embedding_weight` as `$emb`; the stepper now owns it and
    // exposes it via `embedding_weight()`. Read once at turn entry.
    // Speculative lookahead margin threaded to `begin_mtp_decode` so a paged
    // stepper reserves its verify rows before any cycle writes (I1: read off
    // the backend's `SpeculativePlan`, never a local `depth + 1`). `0` ⇒ the
    // backend declares no speculative plan, so no margin is defined and the
    // stepper reserves nothing.
    let lookahead_rows = backend
        .execution_plan()
        .speculative
        .map_or(0, |plan| turn_lookahead_rows(plan, p));
    let setup = MtpTurnSetup {
        prompt_hidden: prompt_hidden.as_ref(),
        prompt_hidden_ids: prompt_hidden_ids.as_deref(),
        first_sampled_token,
        lookahead_rows,
    };
    let mut step = backend.begin_mtp_decode(&setup)?;
    if inference_info_enabled {
        tracing::info!(
            target: "mlx_core::inference",
            event = "mtp_stepper_ready",
            depth,
            prompt_hidden_tokens = setup.prompt_hidden_ids.map_or(0, |ids| ids.len()),
            elapsed_ms = decode_progress.turn_start.elapsed().as_secs_f64() * 1000.0,
            "MTP stepper ready"
        );
    }
    // Turn-entry reads the engine takes over from the macro/family wiring:
    // the profiler relabel (mirrors `DecodeStep::profiler_relabel`) and the
    // owned embedding-weight handle the macro passed as `$emb`.
    if let Some(label) = step.profiler_relabel() {
        profiler.set_label(label);
    }
    let embedding = step.embedding().clone();

    // `last_in_cache` is owned by the loop here (the macro mutated the
    // caller's `$last_in_cache` ident in place) and returned in the
    // outcome. Default `true`: a clean length/EOS exit on a forwarded
    // token keeps the boundary token in cache.
    let mut last_in_cache = true;
    let mut rollback_unemitted = 0usize;

    // Emit the FIRST token via a normal main-path forward+hidden.
    // The MTP loop needs an established last-committed token AND
    // its post-final-norm hidden state to seed the first draft.
    // After this initial forward, `prev_hidden` / `prev_emb`
    // carry the seed for the next cycle.
    let mut prev_hidden_opt: Option<MxArray>;
    let mut prev_emb_opt: Option<MxArray>;
    let mut last_committed_id_opt: Option<u32>;

    // Chained-cycle state. `run_mtp_cycle` slices
    // `verify_hiddens[:, K, :]` and returns it; we stash that
    // `[1, 1, hidden]` here so the NEXT outer iteration can skip
    // Step A's ~150 ms main-model forward and feed the chained
    // hidden directly into the cycle's first MTP draft.
    //
    // K = number of accepted drafts this cycle. Semantics:
    // `verify_hiddens[K]` is the prediction context for the
    // committed token at position K+1 (bonus on full-accept,
    // residual on rejection) — i.e. for the LAST emitted token of
    // this cycle. The next cycle's MTP draft is therefore
    // `MTP(prev_hidden=verify_hiddens[K], prev_emb=embed(y)) ->
    // next-next logits`, matching the head's training contract.
    //
    // Chaining is GPU-gen-gated (default ON M5+, OFF M1–M4); override
    // with `MLX_MTP_CHAINED_CYCLES=0/1`. The position-K slice makes it
    // SEMANTICALLY correct — byte-exact T=0 parity holds in both modes.
    //
    // Invariants:
    //   - `None` on the FIRST iteration (no prior verify) — Step A
    //     runs unconditionally and re-seeds the hidden from a real
    //     main forward.
    //   - `Some(hidden)` after every successful cycle, to be drained
    //     by the NEXT iteration before its cycle runs.
    //
    // The hidden is a lazy MLX array referencing the verify's
    // position-K `final_norm` graph node; the eager verify step
    // returns it alongside the verify logits, and it stays alive
    // for the rest of the decode loop as long as the cycle holds it.
    let chained_cycles_enabled: bool =
        crate::engine::mtp_decode::mtp_chained_cycles_enabled() && step.chained_cycles_supported();
    let mut chained_hidden_opt: Option<MxArray> = None;

    // Adaptive MTP depth policy. When `mtp_adaptive_depth` is true
    // (explicit opt-in from ChatConfig), the policy picks the
    // per-cycle draft depth from a per-depth EMA of
    // `accepted_tokens / cycle_wall_ns` plus a DFlash-style 3-state
    // machine (`full | reduced | probe`). When false, the policy is
    // constructed but `pick_depth()` returns `p.mtp_depth` on every
    // call (no transitions ever fire because `record_cycle` is gated
    // below).
    //
    // The eager MTP verify forward builds its graph per cycle from
    // the live depth, so swinging the depth freely between cycles
    // carries no extra setup cost.
    let mut mtp_depth_policy =
        crate::engine::adaptive_depth::AdaptiveDepthPolicy::new(depth.min(u8::MAX as usize) as u8);
    let mtp_adaptive_depth_mode = crate::engine::adaptive_depth::adaptive_depth_mode_from_env();
    let mut mtp_ev_depth_policy = crate::engine::adaptive_depth::ExpectedValueDepthPolicy::new(
        depth.min(u8::MAX as usize) as u8,
    );

    // Track cycles for the every-256-emitted-token cache clear.
    // We use the running `generated.len()` rather than a separate step
    // counter so MTP and non-MTP loops stay byte-equivalent on
    // the cache-clear cadence.
    let mut last_clear_at: usize = generated.len();

    // PARITY-FIX (budget): `max` is the raw `max_new_tokens: i32`
    // with no upstream clamp on the chat/MTP path, so it can be `0`
    // or NEGATIVE (reachable via `ChatConfig.maxNewTokens` and
    // `/v1/responses` `max_output_tokens`). AR's `decode_loop!` uses
    // `for step in 0..max` — an empty range for `max <= 0` — and
    // therefore emits 0 tokens. The MTP loop below compares
    // `generated.len()` against the budget via `as usize`; a NEGATIVE
    // `max` would wrap to a huge `usize` and never trip the length
    // cap (effectively unbounded). Clamp negatives to 0 ONCE here
    // and use this value for every budget comparison so MTP matches
    // AR's "0 new tokens for a nonpositive budget" semantics. For
    // `max >= 1` this is numerically identical to `(max as usize)`
    // ⇒ byte-for-byte identical behavior for valid budgets.
    let max_as_usize: usize = (max).max(0) as usize;

    // PARITY-FIX: emit the initial `y` (sampled from the prefill's
    // last logits BEFORE this loop was entered) before Step A's
    // first iteration. AR's `decode_loop!` macro emits its input
    // `y` at the top of each iteration; MTP's Step A only emits
    // the SAMPLED next token, which means the very first token of
    // the generation (the prefill's seed sample) never reached
    // `gen`. Without this push MTP's output is the AR output
    // shifted left by one token. We mirror the per-token bookkeeping
    // Step A does (eval, tracker.observe_token, profiler) so the
    // initial token participates identically. `profiler.step()` counts this
    // committed output token; the profiler derives decode tok/s with the
    // documented `generated - 1` convention. The stop checks (EOS, length,
    // cancel, repetition) run at the top of the loop body below — they read
    // `gen` so the initial push is visible.
    //
    // Guarded on the budget: at entry `gen` holds only
    // generated tokens (0 here), so `generated.len() < max_as_usize` is
    // `0 < 0 == false` when `max <= 0` ⇒ NO initial push, matching
    // AR. For `max >= 1` the guard is `0 < max` (true) ⇒ the push
    // runs exactly as before.
    if generated.len() < max_as_usize {
        let mut first_token_emitted = false;
        let _stream_ctx = crate::stream::StreamContext::new(generation_stream);
        profiler.begin("extract");
        y.eval();
        let initial_token_id = y.item_at_int32(0)? as u32;
        profiler.end();
        profiler.mark_first_token();
        if report && first_tok.is_none() {
            *first_tok = Some(std::time::Instant::now());
        }
        generated.push(initial_token_id);
        hist.push(initial_token_id);
        profiler.step();
        let _is_reasoning = tracker.observe_token(initial_token_id);
        // Streaming-only. The initial seed's cancel-check just SKIPS the
        // detok+emit (NO break, unlike Step A / the emit loop): a cancel
        // before the first forward leaves the seed committed but unstreamed.
        // Detokenize + length-advance stay OUTSIDE the emitter's gate so
        // DecodeStream sees every token (matching `run_decode_loop`).
        if let Some(s) = streaming.as_mut() {
            *s.last_is_reasoning = _is_reasoning;
            if !s.cancelled.load(Ordering::Relaxed) {
                let token_text = crate::tokenizer::Qwen3Tokenizer::step_decode_stream(
                    s.decode_stream,
                    s.tokenizer,
                    initial_token_id,
                    generated,
                    *s.streamed_text_len,
                );
                *s.streamed_text_len += token_text.len();
                s.emitter.on_token_id(
                    initial_token_id,
                    &token_text,
                    _is_reasoning,
                    p.include_reasoning,
                    s.callback,
                );
                first_token_emitted = true;
            }
        }
        if inference_info_enabled {
            tracing::info!(
                target: "mlx_core::inference",
                event = "mtp_first_token_ready",
                callback_emitted = first_token_emitted,
                elapsed_ms = decode_progress.turn_start.elapsed().as_secs_f64() * 1000.0,
                "MTP first token ready"
            );
        }
        decode_progress.emit_if_due(generated.len(), profiler);
    }

    loop {
        // Zero budget (nonpositive clamped to 0): AR's `for step in 0..max`
        // never iterates and never observes cancel/EOS/repetition, so its
        // finish_reason stays "length". `max_as_usize` is loop-invariant, so
        // for any budget >= 1 this is a dead branch (no behavior change);
        // only a 0 budget short-circuits here, before the cancelled check.
        if max_as_usize == 0 {
            if reason.is_empty() {
                *reason = String::from("length");
            }
            break;
        }
        // PARITY-FIX: re-check the same stop conditions Step A
        // uses, BEFORE the forward, so the initial push (above)
        // and any prior-iteration push that landed us on a stop
        // condition exit cleanly without one more forward.
        if let Some(&last) = generated.last()
            && (last == eos_id || p.extra_eos_ids.contains(&last))
        {
            *reason = String::from("stop");
            // This pre-forward re-check fires on the initial seed (or a
            // prior-iteration token) BEFORE any forward consumed it, so
            // the stop token is not yet in the physical cache.
            last_in_cache = false;
            break;
        }
        // Pre-loop cancel check, between the EOS pre-check and the
        // repetition pre-check. A cancel observed at the iteration top
        // exits "cancelled" before any forward; the last emitted token is
        // the unforwarded seed/boundary, so it is not yet in the cache.
        // H2: `turn_cancelled()` extends the SAME poll to sync turns
        // (`args.cancel_flag`); the streaming read is kept so streaming
        // behavior never depends on the caller also wiring `cancel_flag`.
        if turn_cancelled()
            || streaming
                .as_ref()
                .is_some_and(|s| s.cancelled.load(Ordering::Relaxed))
        {
            *reason = String::from("cancelled");
            last_in_cache = false;
            break;
        }
        if let Some(reason_str) = crate::sampling::check_repetition_cutoff(
            generated,
            p.max_consecutive_tokens,
            p.max_ngram_repeats,
            p.ngram_size,
        ) {
            *reason = reason_str.to_string();
            last_in_cache = false;
            break;
        }
        if generated.len() >= max_as_usize {
            if reason.is_empty() {
                *reason = String::from("length");
            }
            break;
        }

        // ---- Step A vs. chained-hidden decision. ------------------
        // When chained cycles are enabled (`chained_cycles_enabled`,
        // GPU-generation-gated: default ON on M5+/gen>=17, OFF on
        // M1–M4; override via `MLX_MTP_CHAINED_CYCLES=0/1`): skip
        // Step A's full main-model forward when a chained verify
        // hidden is available from the prior cycle. While thinking is
        // being ended the chained cycle's proposals are the end tokens.
        //
        // When chained cycles are disabled (M1–M4 default, or
        // `MLX_MTP_CHAINED_CYCLES=0`): always Step A, byte-exact with
        // the non-chained path. On M1–M4 the chained path still
        // regresses depth-3 acceptance (a lazy-slice eval-scheduling
        // stall).
        //
        // On the chained path the prior cycle's verify already
        // committed all accepted tokens' K/V, and the next cycle's
        // verify will write `y`'s K/V at its position-0 input.
        // The MTP draft seeds from `chained_hidden_opt`
        // (`verify_hiddens[K]` — the prediction context for the
        // committed token at position K+1, i.e. y itself). T=0
        // parity is preserved because verify (= main model) is the
        // ground truth and at T=0 the residual-sampler picks the
        // same token regardless of draft accuracy.
        let do_step_a = !chained_cycles_enabled || chained_hidden_opt.is_none();
        let cycle_seed_was_chained = !do_step_a;

        let _stream_ctx = crate::stream::StreamContext::new(generation_stream);

        if do_step_a {
            profiler.begin("forward");
            let next_ids = y.reshape(&[1, 1])?;
            let (mut logits, hidden, needs_squeeze) =
                step.forward_with_hidden(&next_ids, &embedding)?;
            if needs_squeeze {
                logits = logits.squeeze(Some(&[1]))?;
            }
            profiler.end();

            let (next_token, budget_forced) = if let Some(forced) = tracker.take_forced_token() {
                tracing::debug!(
                    target: "mlx_core::mtp",
                    forced,
                    "MTP Step A: forcing a thinking end token (reasoning budget ran out)"
                );
                (MxArray::from_int32(&[forced as i32], &[1])?, true)
            } else {
                profiler.begin("rep_penalty");
                logits = apply_all_penalties_with_prompt_len(logits, hist, prompt_len, p)?;
                logits = apply_suppressed_open_token(logits, tracker)?;
                profiler.end();

                profiler.begin("sample");
                let t = crate::sampling::sample(&logits, p.sampling_config)?;
                profiler.end();
                (t, false)
            };

            profiler.begin("eval_caches");
            step.eval_step(&next_token, &logits, budget_forced);
            profiler.end();

            profiler.begin("eval_token");
            next_token.eval();
            profiler.end();

            profiler.begin("extract");
            let token_id = next_token.item_at_int32(0)? as u32;
            profiler.end();
            profiler.mark_first_token();
            if report && first_tok.is_none() {
                *first_tok = Some(std::time::Instant::now());
            }

            generated.push(token_id);
            hist.push(token_id);
            // Every committed output contributes exactly one generated token,
            // including a token that immediately stops on a terminal check.
            profiler.step();
            let _is_reasoning = tracker.observe_token(token_id);

            // Runs AFTER `observe_token` and BEFORE the EOS check: a
            // cancel observed here breaks "cancelled"
            // (the just-committed token is unforwarded, so
            // `last_in_cache = false`); otherwise detokenize +
            // length-advance (outside the emitter's gate) then emit
            // through the emitter. H2: the poll itself is UNGATED
            // (`turn_cancelled()` covers sync turns at the same snapshot
            // point); only `last_is_reasoning` and the emit stay
            // streaming-only.
            if let Some(s) = streaming.as_mut() {
                *s.last_is_reasoning = _is_reasoning;
            }
            if turn_cancelled()
                || streaming
                    .as_ref()
                    .is_some_and(|s| s.cancelled.load(Ordering::Relaxed))
            {
                *reason = String::from("cancelled");
                last_in_cache = false;
                break;
            }
            if let Some(s) = streaming.as_mut() {
                let token_text = crate::tokenizer::Qwen3Tokenizer::step_decode_stream(
                    s.decode_stream,
                    s.tokenizer,
                    token_id,
                    generated,
                    *s.streamed_text_len,
                );
                *s.streamed_text_len += token_text.len();
                s.emitter.on_token_id(
                    token_id,
                    &token_text,
                    _is_reasoning,
                    p.include_reasoning,
                    s.callback,
                );
            }
            decode_progress.emit_if_due(generated.len(), profiler);

            if token_id == eos_id || p.extra_eos_ids.contains(&token_id) {
                *reason = String::from("stop");
                // Step A's sampled token only becomes the next `y` and is
                // forwarded on the NEXT iteration, so it is not yet in the
                // physical cache when we stop here.
                last_in_cache = false;
                break;
            }
            if let Some(reason_str) = crate::sampling::check_repetition_cutoff(
                generated,
                p.max_consecutive_tokens,
                p.max_ngram_repeats,
                p.ngram_size,
            ) {
                *reason = reason_str.to_string();
                last_in_cache = false;
                break;
            }
            if generated.len() >= max_as_usize {
                if reason.is_empty() {
                    *reason = String::from("length");
                }
                break;
            }

            // Seed for MTP cycles using the hidden returned from this
            // forward. `hidden` is `[1, hidden_size]`; reshape to
            // `[1, 1, hidden]` for the draft FFI's `[B, T, hidden]`
            // contract.
            let hidden_dim = hidden.shape_at(1)?;
            prev_hidden_opt = Some(hidden.reshape(&[1, 1, hidden_dim])?);
            // prev_emb is the embedding of the JUST-emitted token.
            let id_arr = MxArray::from_int32(&[token_id as i32], &[1])?;
            let emb_2d = embedding.forward(&id_arr)?;
            let h = emb_2d.shape_at(1)?;
            prev_emb_opt = Some(emb_2d.reshape(&[1, 1, h])?);
            last_committed_id_opt = Some(token_id);
            y = next_token;
        } else {
            // ---- Chained path: skip Step A entirely. --------------
            // `y` already holds the prior cycle's last accepted
            // token (set by that cycle's tail update). That token
            // has already been pushed to `gen` / `hist` /
            // `tracker` AND streamed to the callback. Its K/V will
            // be written by THIS cycle's verify at position 0.
            //
            // We just need to seed the cycle's MTP draft inputs
            // from the chained hidden and the embedding of `y`.
            let chained_h = chained_hidden_opt.take().ok_or_else(|| {
                napi::Error::from_reason(
                    "chained_hidden_opt is Some on the chained path \
                     (guarded by do_step_a)",
                )
            })?;
            // `run_mtp_cycle` already sliced the K-th
            // position out of the verify hiddens, so `chained_h`
            // arrives shaped `[1, 1, hidden]` — the same shape the
            // draft FFI's `[B, T, hidden]` contract expects, no
            // reshape needed.
            prev_hidden_opt = Some(chained_h);

            // Read `y`'s id without re-evaluating it; the prior
            // cycle tail already ran `MxArray::from_int32(...)` to
            // produce a fully materialised `[1]` int32 array, so
            // `item_at_int32(0)` here is a CPU-only read.
            y.eval();
            let token_id = y.item_at_int32(0)? as u32;

            let id_arr = MxArray::from_int32(&[token_id as i32], &[1])?;
            let emb_2d = embedding.forward(&id_arr)?;
            let h = emb_2d.shape_at(1)?;
            prev_emb_opt = Some(emb_2d.reshape(&[1, 1, h])?);
            last_committed_id_opt = Some(token_id);
            // Note: no `y =` assignment — `y` is already correct.
            // No tracker.observe_token / no generated.push / no callback —
            // the prior cycle's emit loop already handled all of
            // that for the same `token_id`.
        }
        // ---- Step B: ONE MTP draft+verify cycle. -------------------
        // On the chained path the prior verify already committed
        // bonus/residual; this cycle's verify writes the chained
        // `y`'s K/V at position 0 and extends the prefix by D more
        // drafts. On full accept per cycle we emit D+1 tokens for
        // D draft steps + 1 verify (one fewer main forward when
        // chaining).
        if generated.len() >= max_as_usize {
            if reason.is_empty() {
                *reason = String::from("length");
            }
            break;
        }
        // Per-cycle speculative admission: the turn-entry reservation only
        // covered the first cycle's cursor — every committed token moves the
        // frontier, so re-reserve the lookahead region for THIS cycle (a
        // covered no-op while the region still holds). Both the
        // Step-A-seeded and chained paths pass through here, so every cycle
        // is covered. Exhaustion skips the cycle instead of erroring the
        // turn: `chained_hidden_opt` is `None` at this point, so the next
        // iteration's Step A AR-decodes one token and retries — the same
        // pre-cycle AR fallback the paged cores apply at turn admission.
        if lookahead_rows > 0 && !step.reserve_cycle_lookahead(lookahead_rows)? {
            tracing::debug!(
                target: "mlx_core::mtp",
                lookahead_rows,
                "MTP cycle skipped: speculative lookahead reservation \
                 exhausted; AR-decoding instead"
            );
            continue;
        }

        let prev_h = prev_hidden_opt.take().ok_or_else(|| {
            napi::Error::from_reason("prev_hidden seeded by Step A or chained path")
        })?;
        let prev_e = prev_emb_opt
            .take()
            .ok_or_else(|| napi::Error::from_reason("prev_emb seeded by Step A or chained path"))?;
        let last_id = last_committed_id_opt.ok_or_else(|| {
            napi::Error::from_reason("last_committed seeded by Step A or chained path")
        })?;
        // Per-cycle depth selection. When adaptive is OFF,
        // `pick_depth()` returns the seed depth unchanged
        // (`record_cycle` is gated below). When adaptive is ON, the
        // policy hill-climbs across depth-EMA + manages the
        // `full | reduced | probe` state machine.
        let cycle_depth: usize = if p.mtp_adaptive_depth {
            match mtp_adaptive_depth_mode {
                crate::engine::adaptive_depth::AdaptiveDepthMode::Throughput => {
                    mtp_depth_policy.pick_depth() as usize
                }
                crate::engine::adaptive_depth::AdaptiveDepthMode::ExpectedValue => {
                    mtp_ev_depth_policy.max_depth() as usize
                }
            }
        } else {
            depth
        };
        // Near-tail budget cap. The verify writes `depth+1`
        // target-cache slots BEFORE the post-verify truncation to
        // `max_new_tokens`; when fewer than `depth+1` main-cache
        // slots remain near the tail the write can overrun the
        // rounded `max_kv_len` allocation. Cap the effective cycle
        // depth so the verify never needs more main-cache slots than
        // the remaining generation budget can absorb. `remaining` is
        // `>= 1` here (the `generated.len() >= max` check above already
        // broke the loop otherwise). With `effective_depth =
        // remaining - 1` the verify writes exactly `remaining`
        // slots and the cycle emits at most `remaining` tokens.
        let remaining: usize = max_as_usize.saturating_sub(generated.len());
        let cycle_depth: usize = cycle_depth.min(remaining.saturating_sub(1));
        if cycle_depth < 1 {
            // Only 1 token of budget left — an MTP cycle would
            // draft+verify more tokens than can be emitted. Fall
            // back to single-token AR decode: skip this cycle and
            // let the next iteration's Step A emit the final token
            // (its post-emit `generated.len() >= max` check then breaks
            // the loop with reason "length"). `chained_hidden_opt`
            // is still `None` here, so Step A runs unconditionally.
            tracing::debug!(
                target: "mlx_core::mtp",
                remaining,
                "MTP cycle skipped near tail: AR-decoding the final token(s)"
            );
            continue;
        }
        // Re-anchor the MTP cache to the main path's CURRENT offset before this cycle's
        // drafts: reset the MTP K/V and set the MTP offset to the current main offset,
        // the contract `begin_cycle` is documented to honour. Without it the MTP draft
        // RoPE positions diverge and drafts produce gibberish.
        //
        // MUST stay BELOW the near-tail `continue` above: a chained anchor trims the
        // drafter to `committed_len - 1` and `KVCache::trim` cannot grow back, so
        // anchoring on a cycle that then skips without drafting or committing strands
        // the drafter one slot low for the rest of the turn and the next cycle's draft
        // overwrites the last COMMITTED pair. Nothing between the two positions reads
        // drafter state.
        step.begin_cycle(cycle_seed_was_chained && step.committed_history_active());
        profiler.begin("mtp_cycle");
        let commit_anchor = if cycle_seed_was_chained && step.committed_history_active() {
            MtpCommitAnchor::SkipAlreadyCommittedAnchor
        } else {
            MtpCommitAnchor::IncludeAnchor
        };
        let ev_depth_policy = if p.mtp_adaptive_depth
            && matches!(
                mtp_adaptive_depth_mode,
                crate::engine::adaptive_depth::AdaptiveDepthMode::ExpectedValue
            ) {
            Some(&mut mtp_ev_depth_policy)
        } else {
            None
        };
        let cut = tracker.thinking_cut();
        let replaced = cut.as_ref().map_or(0, |c| c.replaced(cycle_depth));
        let measure_throughput_cycle = p.mtp_adaptive_depth
            && replaced == 0
            && matches!(
                mtp_adaptive_depth_mode,
                crate::engine::adaptive_depth::AdaptiveDepthMode::Throughput
            );
        let cycle_started_at = measure_throughput_cycle.then(std::time::Instant::now);
        let cycle_res = run_mtp_cycle_inner(
            &mut step,
            prev_h,
            prev_e,
            last_id,
            &embedding,
            hist,
            prompt_len,
            p,
            rng,
            profiler,
            cycle_depth,
            ev_depth_policy,
            commit_anchor,
            cut.as_ref(),
            tracker.suppressed_open_token(),
        );
        profiler.end();
        // `run_mtp_cycle` returns the verify-final hidden so
        // the NEXT outer iteration can skip Step A's ~150 ms
        // main-model forward. We stash it into `chained_hidden_opt`;
        // the iteration boundary's `do_step_a` check will drain it.
        let (outcome, verify_last_hidden) = cycle_res?;
        chained_hidden_opt = Some(verify_last_hidden);

        // Feed observation to the policy AFTER the cycle's tokens
        // have been counted but BEFORE the emit loop's stop checks
        // (so the record always runs even on partial-emit due to
        // EOS / length / cancel). `committed` is the number
        // of tokens the cycle actually produced (drafts accepted +
        // residual/bonus); range `[1, depth+1]`.
        let cycle_committed: u32 = outcome.tokens.len() as u32;
        // A cycle whose proposals are end tokens says nothing about the
        // drafter.
        if let Some(started_at) = cycle_started_at {
            let cycle_wall_ns: u64 =
                started_at.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            mtp_depth_policy.record_cycle(crate::engine::adaptive_depth::CycleStats {
                depth: outcome.effective_depth as u8,
                committed: cycle_committed,
                wall_ns: cycle_wall_ns,
            });
            tracing::debug!(
                target: "mlx_core::mtp::adaptive",
                state = mtp_depth_policy.state_label(),
                depth = outcome.effective_depth,
                requested_depth = outcome.requested_depth,
                committed = cycle_committed,
                wall_ms = (cycle_wall_ns as f64) / 1_000_000.0,
                next_depth = mtp_depth_policy.pick_depth(),
                "W6.8 cycle"
            );
        }

        // Emit each accepted token through the same stop /
        // streaming pipeline as the single-token loop.
        let mut hit_stop = false;
        let mut cycle_emitted: usize = 0;
        profiler.begin("mtp_emit_loop");
        for tok_id in outcome.tokens.iter().copied() {
            if generated.len() >= max_as_usize {
                if reason.is_empty() {
                    *reason = String::from("length");
                }
                hit_stop = true;
                break;
            }
            generated.push(tok_id);
            hist.push(tok_id);
            cycle_emitted += 1;
            // Count actual committed output, not the surrounding MTP cycle.
            // A cycle can emit 1..=depth+1 tokens, and a mid-cycle stop counts
            // only the prefix that was really pushed.
            profiler.step();
            let _is_reasoning = tracker.observe_token(tok_id);
            // Runs AFTER `observe_token` and BEFORE the EOS check.
            // A cancel here breaks "cancelled": the last
            // outcome token is the unforwarded boundary (bonus/residual),
            // so keep an earlier emitted token (verify wrote its K/V) but
            // drop the boundary —
            // `last_in_cache = cycle_emitted < outcome.tokens.len()`.
            // Detokenize + length-advance stay outside the emitter's gate so
            // DecodeStream sees every token. H2: the poll itself is UNGATED
            // (`turn_cancelled()` covers sync turns at the same snapshot
            // point); only `last_is_reasoning` and the emit stay
            // streaming-only.
            if let Some(s) = streaming.as_mut() {
                *s.last_is_reasoning = _is_reasoning;
            }
            if turn_cancelled()
                || streaming
                    .as_ref()
                    .is_some_and(|s| s.cancelled.load(Ordering::Relaxed))
            {
                *reason = String::from("cancelled");
                hit_stop = true;
                last_in_cache = cycle_emitted < outcome.tokens.len();
                break;
            }
            if let Some(s) = streaming.as_mut() {
                let token_text = crate::tokenizer::Qwen3Tokenizer::step_decode_stream(
                    s.decode_stream,
                    s.tokenizer,
                    tok_id,
                    generated,
                    *s.streamed_text_len,
                );
                *s.streamed_text_len += token_text.len();
                s.emitter.on_token_id(
                    tok_id,
                    &token_text,
                    _is_reasoning,
                    p.include_reasoning,
                    s.callback,
                );
            }
            if tok_id == eos_id || p.extra_eos_ids.contains(&tok_id) {
                *reason = String::from("stop");
                hit_stop = true;
                // The boundary (last) outcome token is forwarded only by the
                // next cycle's Step A, so it is not yet in the physical cache.
                last_in_cache = cycle_emitted < outcome.tokens.len();
                break;
            }
            if let Some(reason_str) = crate::sampling::check_repetition_cutoff(
                generated,
                p.max_consecutive_tokens,
                p.max_ngram_repeats,
                p.ngram_size,
            ) {
                *reason = reason_str.to_string();
                hit_stop = true;
                // The boundary (last) outcome token is forwarded only by the
                // next cycle's Step A, so it is not yet in the physical cache.
                last_in_cache = cycle_emitted < outcome.tokens.len();
                break;
            }
        }
        profiler.end();
        decode_progress.emit_if_due(generated.len(), profiler);
        tracing::debug!(
            target: "mlx_core::mtp",
            cycle_committed,
            gen_len = generated.len(),
            hit_stop,
            cycle_emitted,
            "MTP cycle emit loop done"
        );

        // Every-256-emitted-token cache maintenance (matches the
        // single-token loop's cadence in token-count units).
        if generated.len() >= last_clear_at + 256 {
            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Decode);
            last_clear_at = generated.len();
        }

        if hit_stop {
            let unemitted = outcome.tokens.len().saturating_sub(cycle_emitted);
            if unemitted > 0 {
                rollback_unemitted = unemitted;
                step.rollback_unemitted(unemitted);
                // Post-rollback frontier point: a paged stepper just rewound
                // BOTH its adapter cursor and its recurrent state to the
                // drop-last-of-emitted frontier; a one-sided rewind must not
                // survive past this line. (A flat stepper leaves both sides
                // ahead together and heals via the desync latch instead.)
                debug_assert_one_frontier(&step, "MTP mid-cycle stop rewind");
            }
            break;
        }
        // Set `y` to the last accepted token so the next Step A
        // feeds the right token through main-path forward.
        // (Step A unconditionally re-seeds `prev_hidden_opt` /
        // `prev_emb_opt` / `last_committed_id_opt`, so no explicit
        // drain here.)
        let last = *outcome
            .tokens
            .last()
            .ok_or_else(|| napi::Error::from_reason("at least one accepted"))?
            as i32;
        y = MxArray::from_int32(&[last], &[1])?;

        // When chaining IS enabled, flush the main path's KV-cache
        // lazy graph BEFORE the next cycle starts AND fuse the
        // chained `verify_hidden[K]` slice into the SAME `async_eval`
        // batch as `(token, main layer caches)`.
        //
        // A plain `eval_step(y, h, false)` here would leave the
        // chained hidden LAZY across the iteration boundary (that
        // helper ignores `h` unless `budget_forced`), so when the
        // next cycle's `draft_step(...)` built its graph against
        // `prev_hidden = chained_hidden`, materializing the slice
        // forced a mid-cycle Metal command-buffer roundtrip that the
        // Step-A bypass doesn't pay (Step A's `forward_with_hidden`
        // returns `(logits, hidden)` as siblings of the same forward
        // graph and `eval_step` co-schedules them via
        // `next_token → logits → hidden`).
        //
        // `eval_step_with_chained_hidden` extends the same dispatch
        // to include the slice — so it becomes a sibling of
        // `(token, caches)`, the kernel scheduler can overlap its
        // materialization with the next cycle's draft graph
        // construction, and the chained path stops paying the
        // per-cycle roundtrip.
        //
        // On the Step-A path this whole branch is dead anyway:
        // Step A's `eval_step` call at the top of the NEXT
        // iteration handles the cache flush, and there is no
        // chained hidden to fold. The branch is only entered when
        // `chained_cycles_enabled=true` AND `chained_hidden_opt`
        // is `Some(...)`.
        if chained_cycles_enabled && let Some(ref h) = chained_hidden_opt {
            step.eval_step_with_chained_hidden(&y, h);
        }
    }

    // Surface any GDN tape-replay error stashed by the infallible
    // `rollback` on a FULL-accept cycle (the partial-accept path
    // already surfaces it via `restore_and_replay_main`'s `?` inside
    // `run_mtp_cycle`). Without this, a full-accept replay failure would
    // be silently swallowed. Check it BEFORE publishing the completed
    // decode profile: a replay failure aborts the turn and must not leave a
    // success-shaped `decode_profile_summary` with no terminal result. == the
    // macro callers' post-loop `replay_err_cell.borrow_mut().take()` check.
    profiler.snapshot_memory_after();
    if let Some(e) = step.take_replay_error() {
        return Err(e);
    }
    profiler.report();

    // `into_desynced` consumes the stepper; the caller threads the
    // result into `self.flat_mtp_caches_desynced` exactly as the
    // post-macro `mtp_desynced.get()` read does. Paged MUST return false.
    let desynced = step.into_desynced();

    // Publish this turn's first-draft acceptance counts for the NEXT
    // turn's MTP admission gate (backend-owned; default no-op). Only on
    // the normal completion path — a replayed/aborted turn must not
    // masquerade as a healthy speculative sample, and a USER-CANCELLED
    // turn is not a representative acceptance sample either (it may
    // contain only the hard first cycles). Only FIXED depth-1 turns
    // publish: the gate's 0.6 threshold is depth-1-calibrated, and at
    // depth > 1 (or when the adaptive policy sweeps depths 1-5) the full
    // economics (verify cost vs deeper-slot acceptance) are not captured
    // by a single threshold — see `mtp_gate_allows`. The check uses the
    // REQUESTED depth (`p.mtp_depth`), not the observed mean: the
    // near-tail budget cap can reduce every executed cycle of a depth>1
    // request to depth 1, and such a turn is still depth-1-exempt.
    // Adaptive turns are exempt from the gate, so they must not pollute
    // its history either. The family aggregates the counts, so a single
    // undersampled turn cannot wrongly gate (the exact-binomial decision
    // in `mtp_accept_gate_blocks`).
    if *reason != "cancelled"
        && !p.mtp_adaptive_depth
        && p.mtp_depth == 1
        && let Some((accepted, attempted)) = profiler.mtp_first_draft_counts()
    {
        backend.record_turn_mtp_acceptance(accepted, attempted);
    }

    Ok(MtpTurnOutcome {
        last_in_cache,
        desynced,
        rollback_unemitted,
    })
}

/// Outcome of [`FlatMtpBackend::prefill_flat_mtp`].
pub(crate) enum FlatMtpPrefill {
    /// Prefill succeeded and produced the first sampled token `y`; proceed into
    /// [`run_mtp_turn`].
    Ready {
        y: MxArray,
        cached_prefix_len: usize,
        prefill_len: usize,
        first_token_instant: Option<Instant>,
    },
    /// Prefill degraded to a fallback turn (e.g. NemotronH MTP seed failure
    /// running the turn autoregressively); return its output directly.
    Fallback(TurnOutput),
}

/// Sub-trait for families whose flat-KV native MTP whole turn runs through
/// [`run_flat_mtp_turn`] (HyV4Flash, NemotronH).
///
/// Every method has a default matching the standard flat-MTP flow
/// (`hy_v4_flash`), so standard families only need
/// `impl FlatMtpBackend for MyInner {}`.
pub(crate) trait FlatMtpBackend: MtpBackend {
    /// Adjust turn parameters (e.g. clamping adaptive depth) and return the
    /// seed draft depth passed to [`run_mtp_turn`].
    fn prepare_flat_mtp_params(&self, params: &mut ChatParams) -> usize {
        params.mtp_depth
    }

    /// Resolve prefix reuse, prefill the prompt suffix, and sample the first
    /// token `y` (plus any drafter-cache seeding).
    fn prefill_flat_mtp(
        &mut self,
        args: &mut WholeTurnArgs<'_>,
        params: &ChatParams,
        history: &[u32],
        stream: Stream,
        profiler: &mut DecodeProfiler,
        _wired: &mut Option<WiredLimitContext>,
    ) -> Result<FlatMtpPrefill> {
        let tokens = args.tokens;
        let hit = self.verify_cache_prefix(tokens, params.reuse_cache);
        let (prefill, cached) = if hit > 0 && hit < tokens.len() {
            (&tokens[hit..], hit)
        } else {
            self.reset_caches(ResetScope::PrefixMiss)?;
            (tokens, 0)
        };
        profiler.set_prompt_tokens(prefill.len() as u32);
        let progress = args.sink.and_then(|s| s.progress());
        if let Some(pr) = progress {
            pr.begin_prefill(prefill.len() as u32, cached as u32);
        }
        profiler.begin_prefill();
        let logits = self.prefill(prefill, stream)?;
        profiler.end_prefill();
        let close = self.think_end_for_turn(args.config, args.tokenizer);
        let reasoning_tracker = ReasoningTracker::from_setup(&args.thinking, &close);
        let logits = apply_all_penalties_with_prompt_len(logits, history, history.len(), params)?;
        let logits = apply_suppressed_open_token(logits, &reasoning_tracker)?;
        let y = sampling::sample(&logits, params.sampling_config)?;
        y.eval();
        if let Some(pr) = progress {
            pr.first_token();
            profiler.note_progress_first_token();
        }
        self.eval_caches()?;
        let first_token_instant = params.report_performance.then(Instant::now);
        Ok(FlatMtpPrefill::Ready {
            y,
            cached_prefix_len: cached,
            prefill_len: prefill.len(),
            first_token_instant,
        })
    }

    /// Fail closed after a prefill, decode, or finalize error.
    ///
    /// Default resets caches with [`ResetScope::Command`] and logs if the reset
    /// also fails. Families whose `ResetScope::Command` would purge a shared
    /// paged prefix cache (NemotronH) override this to return `error` directly.
    fn fail_closed_flat_mtp(&mut self, error: Error) -> Error {
        if let Err(reset_err) = self.reset_caches(ResetScope::Command) {
            tracing::error!(
                "{} MTP turn failed ({}) and the reset failed too ({})",
                self.family_name(),
                error.reason,
                reset_err.reason
            );
        }
        error
    }

    /// Optional backend-owned cooperative cancel flag polled during
    /// [`run_mtp_turn`] (falls back to `args.cancelled` when `None`).
    fn flat_mtp_cancel_flag(&self) -> Option<Arc<AtomicBool>> {
        None
    }

    /// Persist cache/history state after [`run_mtp_turn`] succeeds.
    fn save_flat_mtp_state(
        &mut self,
        args: &WholeTurnArgs<'_>,
        params: &ChatParams,
        generated_tokens: &[u32],
        finish_reason: &str,
        outcome: &MtpTurnOutcome,
    ) {
        let _ = outcome;
        self.save_cache_state(SaveStateArgs {
            reuse_cache: params.reuse_cache,
            is_delta: args.plan.is_delta,
            has_images: false,
            generated_tokens,
            finish_reason,
            save_tokens: args.tokens,
            save_expanded_tokens: None,
            image_cache_key: 0,
        });
    }
}

/// Drive one flat-KV native MTP whole turn (sync or streaming via `args.sink`).
pub(crate) fn run_flat_mtp_turn<B: FlatMtpBackend>(
    backend: &mut B,
    args: &mut WholeTurnArgs<'_>,
) -> Result<TurnOutput> {
    if args.tokens.is_empty() {
        return Err(Error::from_reason(format!(
            "{} MTP: empty prompt",
            backend.family_name()
        )));
    }
    let tokenizer = Arc::clone(args.tokenizer);
    let mut p = args.params.clone();
    p.extra_eos_ids = backend.extra_eos_ids();
    let depth = backend.prepare_flat_mtp_params(&mut p);
    let max_new = match backend.context_token_limit() {
        Some(limit) => p
            .max_new_tokens
            .min(i32::try_from((limit + 1).saturating_sub(args.tokens.len())).unwrap_or(i32::MAX)),
        None => p.max_new_tokens,
    };
    let report = p.report_performance || p.perf_metrics;
    let started = report.then(Instant::now);

    let stream = Stream::generation();
    let mut wired = backend
        .wired_limit_bytes()
        .map(|b| WiredLimitContext::new(b, vec![stream]));
    let mut profiler = DecodeProfiler::new_for_turn(
        backend.profiler_label(args.plan.is_delta, args.sink.is_some()),
        backend.family_name(),
        p.perf_metrics,
        report,
    );
    profiler.snapshot_memory_before();

    let close = backend.think_end_for_turn(args.config, &tokenizer);
    let mut tracker = ReasoningTracker::from_setup(&args.thinking, &close);
    let skip_special = backend.stream_skip_special_tokens();
    let mut ts = args.sink.map(|_| {
        TurnStreaming::new(
            &*backend,
            tokenizer.as_ref(),
            args.thinking.enabled,
            skip_special,
        )
    });
    let mut history = args.tokens.to_vec();
    let mut generated = Vec::with_capacity(generated_capacity_hint(max_new));
    let mut finish = String::from("length");

    let prefill_out =
        match backend.prefill_flat_mtp(args, &p, &history, stream, &mut profiler, &mut wired) {
            Ok(out) => out,
            Err(e) => return Err(backend.fail_closed_flat_mtp(e)),
        };
    let (y, cached, prefill_len, mut first) = match prefill_out {
        FlatMtpPrefill::Ready {
            y,
            cached_prefix_len,
            prefill_len,
            first_token_instant,
        } => (y, cached_prefix_len, prefill_len, first_token_instant),
        FlatMtpPrefill::Fallback(output) => return Ok(output),
    };

    let backend_cancel = backend.flat_mtp_cancel_flag();
    let cancel_flag = backend_cancel.as_deref().or(args.cancelled);
    let decoded = {
        let ctx = match (args.sink, ts.as_mut()) {
            (Some(s), Some(t)) => t.ctx(Some(s), args.cancelled),
            _ => None,
        };
        let mut rng = rand::rng();
        run_mtp_turn(
            &mut *backend,
            &mut rng,
            MtpTurnArgs {
                y,
                depth,
                params: &p,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens: max_new,
                eos_id: args.eos_id,
                generated_tokens: &mut generated,
                token_history: &mut history,
                finish_reason: &mut finish,
                first_token_instant: &mut first,
                report_perf: report,
                generation_stream: stream,
                prompt_hidden: None,
                prompt_hidden_ids: None,
                cancel_flag,
            },
            ctx,
        )
    };
    let outcome = match decoded {
        Ok(outcome) => outcome,
        Err(e) => return Err(backend.fail_closed_flat_mtp(e)),
    };

    backend.save_flat_mtp_state(args, &p, &generated, &finish, &outcome);

    let performance = if report {
        compute_performance_metrics(started, first, prefill_len, generated.len()).map(|mut m| {
            backend.augment_performance(&profiler, &mut m);
            profiler.fill_request_perf_metrics(&mut m);
            m
        })
    } else {
        None
    };
    if let (Some(s), Some(t)) = (args.sink, ts.as_mut()) {
        let full = tokenizer
            .decode_sync(&generated, skip_special)
            .unwrap_or_else(|e| {
                tracing::warn!(
                    "{}: failed to decode generated tokens: {e}",
                    backend.family_name()
                );
                String::new()
            });
        t.flush_residual(&full, p.include_reasoning, s);
    }
    let pre_finalize_finish_reason = finish.clone();
    let finalized = backend.finalize_turn(FinalizeArgs {
        tokenizer: &tokenizer,
        generated_tokens: &generated,
        finish_reason: finish,
        think_end_id: close.think_end_id,
        think_end_str: close.think_end_str.as_deref(),
        think_end_extra_ids: &close.think_end_extra_ids,
        performance,
        include_reasoning: p.include_reasoning,
        thinking_enabled: args.thinking.enabled,
        prompt_tokens: args.tokens.len() as u32,
        reasoning: tracker.outcome(),
    });
    let mut result = match finalized {
        Ok(r) => r,
        Err(e) => return Err(backend.fail_closed_flat_mtp(e)),
    };
    if p.reuse_cache {
        let logical_prompt = backend.template_history_comparison_tokens(args.tokens);
        tokenizer.record_turn_token_history(
            p.cache_salt,
            &logical_prompt,
            &generated,
            &pre_finalize_finish_reason,
            args.eos_id,
            &p.extra_eos_ids,
            backend.family_name() == "inkling2",
        );
    }
    result.thinking_enabled = resolve_enable_thinking(args.config).unwrap_or(true);
    result.cached_tokens = cached as u32;
    if let (Some(s), Some(t)) = (args.sink, ts.as_mut()) {
        t.emitter.finish(&result, s);
        return Ok(TurnOutput::Streamed);
    }
    Ok(TurnOutput::Complete(Box::new(result)))
}
