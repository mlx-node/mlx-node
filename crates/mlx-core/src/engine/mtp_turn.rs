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
use crate::engine::penalties::{ReasoningTracker, ThinkingCut, apply_all_penalties};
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
pub(crate) fn turn_lookahead_rows(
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mtp_cycle<S: MtpStepper>(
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
    mut ev_depth_policy: Option<&mut crate::engine::adaptive_depth::ExpectedValueDepthPolicy>,
    commit_anchor: MtpCommitAnchor,
    cut: Option<&ThinkingCut>,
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
            let penalized = apply_all_penalties(v_logits_1d, &hist_extended, params)?;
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
                    let penalized = apply_all_penalties(v_logits_1d, &hist_extended, params)?;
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
pub(crate) struct MtpTurnArgs<'a> {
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
pub(crate) struct MtpTurnOutcome {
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
pub(crate) fn run_mtp_turn<B: MtpBackend, R: rand::Rng>(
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
                logits = apply_all_penalties(logits, hist, p)?;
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
        let cycle_res = run_mtp_cycle(
            &mut step,
            prev_h,
            prev_e,
            last_id,
            &embedding,
            hist,
            p,
            rng,
            profiler,
            cycle_depth,
            ev_depth_policy,
            commit_anchor,
            cut.as_ref(),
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

        // Every-256-emitted-token cache clear (matches the
        // single-token loop's cadence in token-count units).
        if generated.len() >= last_clear_at + 256 {
            crate::array::synchronize_and_clear_cache();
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
        let logits = apply_all_penalties(logits, history, params)?;
        let y = sampling::sample(&logits, params.sampling_config)?;
        y.eval();
        if let Some(pr) = progress {
            pr.first_token();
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
    let report = p.report_performance;
    let started = report.then(Instant::now);

    let stream = Stream::generation();
    let mut wired = backend
        .wired_limit_bytes()
        .map(|b| WiredLimitContext::new(b, vec![stream]));
    let mut profiler = DecodeProfiler::new(
        backend.profiler_label(args.plan.is_delta, args.sink.is_some()),
        backend.family_name(),
    );
    profiler.snapshot_memory_before();

    let close = backend.think_end_for_turn(args.config, &tokenizer);
    let mut tracker = ReasoningTracker::from_setup(&args.thinking, &close);
    let skip_special = backend.stream_skip_special_tokens();
    let mut ts = args.sink.map(|_| {
        TurnStreaming::new(
            &*backend,
            tokenizer.inner(),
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

#[cfg(test)]
mod tests {
    //! `MtpStepper`-contract tests over a scripted mock — NO model, NO
    //! Metal. The UNIQUE value here is proving the trait's GAT lifetimes
    //! and the strictly-sequential `&mut self` borrow model: the harness
    //! drives a short scripted propose/verify/commit/rollback sequence and
    //! asserts the recorded call ledger, exactly as the
    //! `run_paged_turn` mock asserts the paged lifecycle sequence.

    use std::cell::RefCell;

    use napi::bindgen_prelude::*;

    use crate::array::MxArray;
    use crate::engine::adaptive_depth::ExpectedValueDepthPolicy;
    use crate::engine::backend::{MtpStepper, SpecFrontier};
    use crate::engine::mtp_decode::{
        ForceSparseAcceptGuard, MtpCommitAnchor, MtpCycleOutcome, MtpVerifyOutput,
    };
    use crate::engine::params::ChatParams;
    use crate::nn::Embedding;
    use crate::sampling::SamplingConfig;

    use super::{MtpTurnArgs, run_mtp_cycle, run_mtp_turn};

    /// One recorded `MtpStepper` call, tagged so a test can assert the
    /// exact propose/verify/commit/rollback ORDER (the analog of the paged
    /// harness's `Vec<&'static str>` ledger, enum-typed so per-call payload
    /// — depths, accept counts — rides along).
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Call {
        EmbeddingWeight,
        CommittedHistoryActive,
        ProfilerRelabel,
        ForwardWithHidden,
        DraftStep,
        VerifyStep { depth: usize },
        SnapshotMainLinear,
        Rollback { accepted: usize, depth: usize },
        RestoreAndReplayMain { accepted: usize },
        CommitMtp { anchor: MtpCommitAnchor, k: usize },
        BeginCycle { chained: bool },
        ReserveCycleLookahead { rows: usize },
        EvalStep { budget_forced: bool },
        EvalStepWithChainedHidden,
        RollbackUnemitted { unemitted: usize },
        TakeReplayError,
        IntoDesynced,
        RecordTurnMtpAcceptance,
    }

    /// Tiny lazy `[1, 1]` array — fabricated WITHOUT Metal (mlx arrays are
    /// lazy, so construction never touches the GPU). The mock hands these
    /// back wherever the contract returns an [`MxArray`]; the engine never
    /// evals them in S0 (no loop yet), and the borrow-model proof needs
    /// only that the handles thread cleanly between calls.
    fn lazy_scalar(v: f32) -> MxArray {
        MxArray::from_float32(&[v], &[1, 1]).expect("lazy [1,1] array construction is infallible")
    }

    /// Scripted [`MtpStepper`] double. Records every call into an ordered
    /// ledger (interior-mutable so the `&self` `eval_step*` /
    /// `profiler_relabel` / `embedding_weight` methods can record too) and
    /// returns canned lazy arrays / values.
    ///
    /// `committed_history` toggles [`MtpStepper::committed_history_active`]
    /// (dense=true / MoE=false); `relabel` is the canned
    /// [`MtpStepper::profiler_relabel`]; `desynced` is the canned
    /// [`MtpStepper::into_desynced`] terminal value (paged MUST be false);
    /// `replay_error` lets a test script a stashed rollback error the
    /// engine would surface via [`MtpStepper::take_replay_error`].
    struct MockMtpStepper {
        ledger: RefCell<Vec<Call>>,
        embedding: Embedding,
        committed_history: bool,
        relabel: Option<&'static str>,
        desynced: bool,
        replay_error: RefCell<Option<Error>>,
        // ---- canned-array driving (the `run_mtp_cycle` integration path) ----
        // When `Some`, `draft_step` / `verify_step` return REAL shaped MLX
        // arrays so `run_mtp_cycle` executes its T=0 sparse-accept branch with
        // the real argmax/eval/slice math (no Metal model). `None` keeps the
        // tiny scalar returns the call-ledger unit tests use.
        cycle: Option<CycleScript>,
        // ---- whole-turn driving (the `run_mtp_turn` integration path) ----
        // When `Some`, `forward_with_hidden` (Step A) returns `[1, vocab]`
        // logits with a scripted argmax AND each cycle's `draft_step` /
        // `verify_step` read per-cycle argmaxes, so `run_mtp_turn` walks a
        // fully deterministic multi-cycle propose/verify sequence with no
        // Metal model. Mutually exclusive with `cycle` (turn wins if both).
        turn: Option<TurnScript>,
        // Optional ledger shared with the owning `MockMtpBackend` so the test
        // can read the call sequence AFTER `run_mtp_turn` consumes the stepper
        // via `into_desynced(self)`. `record` mirrors every call here too.
        shared_ledger: Option<std::rc::Rc<RefCell<Vec<Call>>>>,
        // `(committed_ids, k_accepted)` the cycle handed to the most recent
        // `commit_mtp` — the only place it surfaces the exact committed-token
        // sequence (anchor policy + accepted prefix + boundary). `None` until
        // the first commit.
        commit_payload: RefCell<Option<(Vec<u32>, usize)>>,
        // ---- H2 sync-cancel knobs ----
        // When `Some`, the FIRST `forward_with_hidden` (Step A) / the FIRST
        // `commit_mtp` flips the shared flag TRUE, emulating a client
        // disconnect landing mid-Step-A-forward / mid-cycle (between verify
        // and the emit loop). Timing the flip inside the stepper pins WHICH
        // sync poll observes it: forward → the Step-A poll; commit → the
        // emit-loop poll.
        flip_cancel_on_forward: Option<Arc<AtomicBool>>,
        flip_cancel_on_commit: Option<Arc<AtomicBool>>,
        // ---- target-state frontier model ----
        // Counts generated tokens the mock's "target state" has consumed,
        // with the PAGED stepper's rewind semantics: Step A +1, verify
        // +(depth+1), rollback = snapshot + accepted + 1, rollback_unemitted
        // −unemitted. Shared (`Rc`) with the owning `MockMtpBackend` so a
        // test can read the final frontier AFTER `into_desynced` consumes
        // the stepper.
        state_pos: std::rc::Rc<std::cell::Cell<i64>>,
        // Frontier captured by `snapshot_main_linear` — the base `rollback`
        // rewinds to (mirrors the pre-verify GDN snapshot).
        snap_pos: std::cell::Cell<i64>,
        // ---- recurrent-side frontier model ----
        // Recurrent twin of `state_pos`, moved by the same operations so
        // `frontier()` reports ONE consistent frontier by default. The
        // `forget_recurrent_on_*` knobs skip the matching rewind, modeling a
        // stepper that rewinds only its attention side — the engine's
        // post-rollback frontier asserts must trip on exactly that.
        recurrent_pos: std::cell::Cell<i64>,
        recurrent_snap: std::cell::Cell<i64>,
        forget_recurrent_on_rollback: bool,
        forget_recurrent_on_rollback_unemitted: bool,
        // ---- per-cycle lookahead reservation script ----
        // `None` ⇒ every reservation succeeds (the trait's default-`Ok(true)`
        // contract). `Some(n)` ⇒ the first n reservations succeed and every
        // later one reports exhaustion (`Ok(false)`), emulating a paged pool
        // with room for exactly n more verify cycles.
        reserve_ok_budget: Option<usize>,
        reserve_calls: std::cell::Cell<usize>,
        chained: bool,
        spans: Rc<RefCell<Vec<Span>>>,
    }

    /// Canned per-cycle script for the `run_mtp_cycle` integration tests.
    ///
    /// `vocab` / `hidden` size the logits/hidden arrays. `draft_argmax[i]` is
    /// the token the i-th `draft_step` will produce (argmax of its `[1,vocab]`
    /// logits at T=0). `verify_argmax[j]` is `argmax(verify_logits[0, j, :])` —
    /// length `depth + 1` — so the accept loop decides
    /// `verify_argmax[i] == draft_argmax[i]` per position and reads
    /// `verify_argmax[depth]` as the full-accept bonus. The mock builds an
    /// `embedding_weight` of `[vocab, hidden]` so the cycle's per-draft
    /// `embedding_weight.take(id)` succeeds.
    struct CycleScript {
        vocab: i64,
        hidden: i64,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        next_draft: std::cell::Cell<usize>,
        /// Value placed at every NON-argmax logit slot. `0.0` for the T=0
        /// sparse-accept tests (only the argmax matters there, so the softmax
        /// shape is irrelevant). The dense-accept tests set this to an
        /// under-flowing negative (`-1e30`, `exp == 0.0` in f32) so `softmax`
        /// is EXACTLY one-hot at the argmax: the draft / bonus / residual draws
        /// are degenerate and the stochastic `accept_with_residual` outcome is
        /// deterministic BY CONSTRUCTION, independent of both the MLX sampler
        /// RNG and the Rust accept RNG.
        neg_fill: f32,
        /// Non-argmax fill of the draft logits.
        draft_fill: f32,
    }

    /// Per-cycle argmax script for the whole-turn [`TurnScript`].
    /// `draft_argmax[i]` is the i-th `draft_step`'s argmax; `verify_argmax[j]`
    /// is `argmax(verify_logits[0, j, :])` (length `depth + 1`). The accept
    /// loop then decides `verify_argmax[i] == draft_argmax[i]` per position
    /// and reads `verify_argmax[depth]` as the full-accept bonus — exactly the
    /// `CycleScript` contract, replayed once per cycle.
    #[derive(Clone)]
    struct CycleArgmax {
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
    }

    /// Whole-turn argmax script driving `run_mtp_turn` over the mock with no
    /// Metal model.
    ///
    /// `step_a_tokens[n]` is the argmax of the n-th `forward_with_hidden`
    /// (Step A) `[1, vocab]` logits — the token Step A samples and emits at
    /// the top of outer iteration n. `cycles[c]` scripts cycle c's per-draft
    /// and per-verify argmaxes; the cursor advances once per `verify_step`
    /// (which marks the end of a cycle) and resets the in-cycle draft cursor.
    /// Cursors that run past the end of their script repeat the last value for
    /// Step A and yield argmax 0 for drafts so an over-long run stays defined.
    struct TurnScript {
        vocab: i64,
        hidden: i64,
        step_a_tokens: Vec<i32>,
        cycles: Vec<CycleArgmax>,
        fwd_cursor: std::cell::Cell<usize>,
        cycle_cursor: std::cell::Cell<usize>,
        draft_in_cycle: std::cell::Cell<usize>,
        /// When set, every target and draft is read from the output index it
        /// predicts instead of `step_a_tokens` / `cycles`.
        positions: Option<Positions>,
    }

    /// The draft at a listed output index.
    const MISS: i32 = 30;

    /// A position script: the target at output index `n` is `targets[n]`; the
    /// draft for `n` is the same except at `misses`. The mock reads the index
    /// from its committed length (`state_pos`).
    #[derive(Clone)]
    struct Positions {
        targets: Vec<i32>,
        misses: Vec<usize>,
    }

    impl Positions {
        fn target(&self, n: usize) -> i32 {
            self.targets.get(n).copied().unwrap_or(0)
        }

        fn draft(&self, n: usize) -> i32 {
            if self.misses.contains(&n) {
                MISS
            } else {
                self.target(n)
            }
        }
    }

    /// One verify of a turn: the output index its row 0 predicts, its depth,
    /// and the tokens it emitted.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Span {
        start: usize,
        depth: usize,
        emitted: usize,
    }

    impl MockMtpStepper {
        fn new() -> Self {
            Self {
                ledger: RefCell::new(Vec::new()),
                embedding: Embedding::from_weight(&lazy_scalar(1.0))
                    .expect("mock embedding construction is infallible"),
                committed_history: true,
                relabel: None,
                desynced: false,
                replay_error: RefCell::new(None),
                cycle: None,
                turn: None,
                shared_ledger: None,
                commit_payload: RefCell::new(None),
                flip_cancel_on_forward: None,
                flip_cancel_on_commit: None,
                state_pos: std::rc::Rc::new(std::cell::Cell::new(0)),
                snap_pos: std::cell::Cell::new(0),
                recurrent_pos: std::cell::Cell::new(0),
                recurrent_snap: std::cell::Cell::new(0),
                forget_recurrent_on_rollback: false,
                forget_recurrent_on_rollback_unemitted: false,
                reserve_ok_budget: None,
                reserve_calls: std::cell::Cell::new(0),
                chained: false,
                spans: Rc::new(RefCell::new(Vec::new())),
            }
        }

        /// Build a canned-array mock for the `run_mtp_cycle` integration path.
        /// `embedding_weight` becomes a `[vocab, hidden]` array of zeros (only
        /// its shape + `take` indexing matter to the cycle).
        fn with_cycle(
            vocab: i64,
            hidden: i64,
            draft_argmax: Vec<i32>,
            verify_argmax: Vec<i32>,
        ) -> Self {
            let mut s = Self::new();
            let weight =
                MxArray::from_float32(&vec![0.0f32; (vocab * hidden) as usize], &[vocab, hidden])
                    .expect("embedding_weight [vocab,hidden] construction is infallible");
            s.embedding =
                Embedding::from_weight(&weight).expect("mock embedding construction is infallible");
            s.cycle = Some(CycleScript {
                vocab,
                hidden,
                draft_argmax,
                verify_argmax,
                next_draft: std::cell::Cell::new(0),
                neg_fill: 0.0,
                draft_fill: 0.0,
            });
            s
        }

        /// Like [`with_cycle`], but gives the logits EXACT zero-support at every
        /// non-argmax slot so the cycle can run its DENSE stochastic
        /// `accept_with_residual` branch (T>0) deterministically BY
        /// CONSTRUCTION. In f32 `exp(-1e30) == 0.0` (underflow), so `softmax`
        /// over these logits is exactly one-hot at the argmax: the per-position
        /// draft / bonus / residual categorical draws are degenerate (all mass
        /// on one token), so the emitted tokens do NOT depend on the MLX sampler
        /// RNG at all. A full-accept position then has draft logits == verify
        /// logits (accept ratio exactly 1.0, accept for any draw) and a
        /// disagreement puts ALL residual mass on the verifier argmax.
        ///
        /// A literal `-inf` would also be exact-one-hot but risks `inf * 0 ==
        /// NaN` in downstream ops; a finite under-flowing fill is strictly safer.
        fn with_cycle_dense(
            vocab: i64,
            hidden: i64,
            draft_argmax: Vec<i32>,
            verify_argmax: Vec<i32>,
        ) -> Self {
            let mut s = Self::with_cycle(vocab, hidden, draft_argmax, verify_argmax);
            if let Some(c) = s.cycle.as_mut() {
                c.neg_fill = -1.0e30;
                c.draft_fill = -1.0e30;
            }
            s
        }

        /// Build a whole-turn mock for the `run_mtp_turn` integration path.
        /// `embedding_weight` is a `[vocab, hidden]` zero table; the script
        /// drives Step A + every cycle deterministically.
        fn with_turn(
            vocab: i64,
            hidden: i64,
            step_a_tokens: Vec<i32>,
            cycles: Vec<CycleArgmax>,
        ) -> Self {
            let mut s = Self::new();
            let weight =
                MxArray::from_float32(&vec![0.0f32; (vocab * hidden) as usize], &[vocab, hidden])
                    .expect("embedding_weight [vocab,hidden] construction is infallible");
            s.embedding =
                Embedding::from_weight(&weight).expect("mock embedding construction is infallible");
            s.turn = Some(TurnScript {
                vocab,
                hidden,
                step_a_tokens,
                cycles,
                fwd_cursor: std::cell::Cell::new(0),
                cycle_cursor: std::cell::Cell::new(0),
                draft_in_cycle: std::cell::Cell::new(0),
                positions: None,
            });
            s
        }

        fn record(&self, c: Call) {
            if let Some(shared) = self.shared_ledger.as_ref() {
                shared.borrow_mut().push(c.clone());
            }
            self.ledger.borrow_mut().push(c);
        }

        fn snapshot(&self) -> Vec<Call> {
            self.ledger.borrow().clone()
        }
    }

    /// Build a `[1, vocab]` (or generally `[..., vocab]`) f32 logits row whose
    /// argmax over the final axis is `argmax_id`: a one-hot-ish vector with a
    /// large positive spike at `argmax_id` and zeros elsewhere.
    fn logits_row(vocab: i64, argmax_id: i32) -> Vec<f32> {
        logits_row_filled(vocab, argmax_id, 0.0)
    }

    /// `logits_row` with an explicit non-argmax fill value. A large negative
    /// fill (e.g. `-30.0`) makes `softmax` ~one-hot at `argmax_id`, which the
    /// dense `accept_with_residual` tests rely on for deterministic accept /
    /// reject (the argmax stays `argmax_id` for any fill `< 10.0`, so the T=0
    /// argmax-only callers are unaffected by the choice of fill).
    fn logits_row_filled(vocab: i64, argmax_id: i32, fill: f32) -> Vec<f32> {
        let mut row = vec![fill; vocab as usize];
        if (0..vocab as i32).contains(&argmax_id) {
            row[argmax_id as usize] = 10.0;
        }
        row
    }

    impl MtpStepper for MockMtpStepper {
        fn embedding(&self) -> &Embedding {
            self.record(Call::EmbeddingWeight);
            &self.embedding
        }

        fn committed_history_active(&self) -> bool {
            self.record(Call::CommittedHistoryActive);
            self.committed_history
        }

        fn chained_cycles_supported(&self) -> bool {
            self.chained
        }

        fn profiler_relabel(&self) -> Option<&'static str> {
            self.record(Call::ProfilerRelabel);
            self.relabel
        }

        fn forward_with_hidden(
            &mut self,
            _ids: &MxArray,
            _embedding: &Embedding,
        ) -> Result<(MxArray, MxArray, bool)> {
            self.record(Call::ForwardWithHidden);
            // Step A consumes the fed token: target state advances one row.
            self.state_pos.set(self.state_pos.get() + 1);
            self.recurrent_pos.set(self.recurrent_pos.get() + 1);
            // H2 knob: emulate a client disconnect landing DURING the Step-A
            // forward — the Step-A sync cancel poll (after the token push)
            // must observe it on this very step.
            if let Some(flag) = &self.flip_cancel_on_forward {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            match self.turn.as_ref() {
                Some(t) => {
                    // Step A logits `[1, vocab]` whose argmax (the T=0 draw,
                    // after the engine's `squeeze(axis=1)` on `needs_squeeze`)
                    // is the scripted `step_a_tokens[n]`; the last entry
                    // repeats once the script is exhausted. Hidden is
                    // `[1, hidden]` (eager Step-A shape; the engine reshapes
                    // it to `[1, 1, hidden]`).
                    let n = t.fwd_cursor.get();
                    t.fwd_cursor.set(n + 1);
                    let idx = n.min(t.step_a_tokens.len().saturating_sub(1));
                    let argmax_id = match &t.positions {
                        Some(positions) => positions.target(self.state_pos.get() as usize),
                        None => t.step_a_tokens.get(idx).copied().unwrap_or(0),
                    };
                    let logits =
                        MxArray::from_float32(&logits_row(t.vocab, argmax_id), &[1, 1, t.vocab])?;
                    let hidden =
                        MxArray::from_float32(&vec![0.0f32; t.hidden as usize], &[1, t.hidden])?;
                    Ok((logits, hidden, true))
                }
                // (logits [1,1], hidden [1,1], needs_squeeze) — eager shape.
                None => Ok((lazy_scalar(0.0), lazy_scalar(0.0), true)),
            }
        }

        fn draft_step(
            &mut self,
            _prev_h: &MxArray,
            _prev_emb: &MxArray,
        ) -> Result<(MxArray, MxArray)> {
            self.record(Call::DraftStep);
            if let Some(t) = self.turn.as_ref() {
                // h_next [1,1,hidden]; draft_logits [1,vocab] whose argmax (the
                // T=0 draw) is the current cycle's scripted `draft_argmax[i]`.
                let c_idx = t.cycle_cursor.get();
                let i = t.draft_in_cycle.get();
                t.draft_in_cycle.set(i + 1);
                let argmax_id = match &t.positions {
                    Some(positions) => positions.draft(self.state_pos.get() as usize + 1 + i),
                    None => t
                        .cycles
                        .get(c_idx)
                        .and_then(|c| c.draft_argmax.get(i).copied())
                        .unwrap_or(0),
                };
                let h_next =
                    MxArray::from_float32(&vec![0.0f32; t.hidden as usize], &[1, 1, t.hidden])?;
                let draft_logits =
                    MxArray::from_float32(&logits_row(t.vocab, argmax_id), &[1, t.vocab])?;
                return Ok((h_next, draft_logits));
            }
            match self.cycle.as_ref() {
                Some(c) => {
                    // h_next [1,1,hidden]; draft_logits [1,vocab] whose argmax
                    // (the T=0 draw) is the scripted `draft_argmax[step]`.
                    let i = c.next_draft.get();
                    c.next_draft.set(i + 1);
                    let argmax_id = c.draft_argmax.get(i).copied().unwrap_or(0);
                    let h_next =
                        MxArray::from_float32(&vec![0.0f32; c.hidden as usize], &[1, 1, c.hidden])?;
                    let draft_logits = MxArray::from_float32(
                        &logits_row_filled(c.vocab, argmax_id, c.draft_fill),
                        &[1, c.vocab],
                    )?;
                    Ok((h_next, draft_logits))
                }
                None => Ok((lazy_scalar(0.0), lazy_scalar(0.0))),
            }
        }

        fn verify_step(
            &mut self,
            _ids: &[u32],
            _embedding: &Embedding,
            depth: usize,
        ) -> Result<MtpVerifyOutput> {
            self.record(Call::VerifyStep { depth });
            // Verify consumes [anchor, d_0..d_{D-1}]: depth + 1 rows.
            self.state_pos.set(self.state_pos.get() + depth as i64 + 1);
            self.recurrent_pos
                .set(self.recurrent_pos.get() + depth as i64 + 1);
            if let Some(t) = self.turn.as_ref() {
                // logits [1, depth+1, vocab] with per-position argmax driven by
                // the current cycle's `verify_argmax`; hiddens
                // [1, depth+1, hidden]. `verify_step` marks the END of a cycle,
                // so AFTER building the outputs advance the cycle cursor and
                // reset the in-cycle draft cursor.
                let c_idx = t.cycle_cursor.get();
                let rows = depth + 1;
                let start = (self.state_pos.get() as usize + 1) - rows;
                self.spans.borrow_mut().push(Span {
                    start,
                    depth,
                    emitted: 0,
                });
                let mut flat: Vec<f32> = Vec::with_capacity(rows * t.vocab as usize);
                for j in 0..rows {
                    let argmax_id = match &t.positions {
                        Some(positions) => positions.target(start + j),
                        None => t
                            .cycles
                            .get(c_idx)
                            .and_then(|c| c.verify_argmax.get(j).copied())
                            .unwrap_or(0),
                    };
                    flat.extend(logits_row(t.vocab, argmax_id));
                }
                let logits = MxArray::from_float32(&flat, &[1, rows as i64, t.vocab])?;
                let hiddens = MxArray::from_float32(
                    &vec![0.0f32; rows * t.hidden as usize],
                    &[1, rows as i64, t.hidden],
                )?;
                t.cycle_cursor.set(c_idx + 1);
                t.draft_in_cycle.set(0);
                return Ok(MtpVerifyOutput::logits_only(logits, hiddens));
            }
            match self.cycle.as_ref() {
                Some(c) => {
                    // logits [1, depth+1, vocab] with per-position argmax driven
                    // by `verify_argmax`; hiddens [1, depth+1, hidden].
                    let rows = depth + 1;
                    let mut flat: Vec<f32> = Vec::with_capacity(rows * c.vocab as usize);
                    for j in 0..rows {
                        let argmax_id = c.verify_argmax.get(j).copied().unwrap_or(0);
                        flat.extend(logits_row_filled(c.vocab, argmax_id, c.neg_fill));
                    }
                    let logits = MxArray::from_float32(&flat, &[1, rows as i64, c.vocab])?;
                    let hiddens = MxArray::from_float32(
                        &vec![0.0f32; rows * c.hidden as usize],
                        &[1, rows as i64, c.hidden],
                    )?;
                    Ok(MtpVerifyOutput::logits_only(logits, hiddens))
                }
                None => Ok(MtpVerifyOutput::logits_only(
                    lazy_scalar(0.0),
                    lazy_scalar(0.0),
                )),
            }
        }

        fn snapshot_main_linear(&mut self) {
            self.record(Call::SnapshotMainLinear);
            self.snap_pos.set(self.state_pos.get());
            self.recurrent_snap.set(self.recurrent_pos.get());
        }

        fn rollback(&mut self, accepted_drafts: usize, depth: usize) {
            self.record(Call::Rollback {
                accepted: accepted_drafts,
                depth,
            });
            if let Some(span) = self.spans.borrow_mut().last_mut() {
                span.emitted = accepted_drafts + 1;
            }
            // Replay semantics: snapshot + [anchor, d_0..d_{K-1}] — the
            // accepted frontier, dropping the rejected verify tail.
            self.state_pos
                .set(self.snap_pos.get() + accepted_drafts as i64 + 1);
            if !self.forget_recurrent_on_rollback {
                self.recurrent_pos
                    .set(self.recurrent_snap.get() + accepted_drafts as i64 + 1);
            }
        }

        fn restore_and_replay_main(
            &mut self,
            accepted: &[u32],
            _embedding: &Embedding,
        ) -> Result<()> {
            self.record(Call::RestoreAndReplayMain {
                accepted: accepted.len(),
            });
            Ok(())
        }

        fn commit_mtp(
            &mut self,
            anchor: MtpCommitAnchor,
            _seed_h: &MxArray,
            _verify_hiddens: &MxArray,
            committed_ids: &[u32],
            k_accepted: usize,
            _embedding: &Embedding,
        ) -> Result<()> {
            self.record(Call::CommitMtp {
                anchor,
                k: k_accepted,
            });
            // H2 knob: emulate a client disconnect landing BETWEEN the
            // cycle's verify/commit and the emit loop — the emit-loop sync
            // cancel poll must observe it at the FIRST emitted cycle token.
            if let Some(flag) = &self.flip_cancel_on_commit {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            // Committed-sequence shape: `IncludeAnchor` prepends the anchor
            // (`[last_committed, d_0..d_{K-1}, boundary]` = K+2);
            // `SkipAlreadyCommittedAnchor` (chained cycles) omits it
            // (`[d_0..d_{K-1}, boundary]` = K+1).
            let expected_len = match anchor {
                MtpCommitAnchor::IncludeAnchor => k_accepted + 2,
                MtpCommitAnchor::SkipAlreadyCommittedAnchor => k_accepted + 1,
            };
            assert_eq!(
                committed_ids.len(),
                expected_len,
                "committed_ids length must match the anchor policy"
            );
            *self.commit_payload.borrow_mut() = Some((committed_ids.to_vec(), k_accepted));
            Ok(())
        }

        fn begin_cycle(&mut self, chained_anchor: bool) {
            self.record(Call::BeginCycle {
                chained: chained_anchor,
            });
        }

        fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
            self.record(Call::ReserveCycleLookahead { rows });
            let n = self.reserve_calls.get();
            self.reserve_calls.set(n + 1);
            Ok(self.reserve_ok_budget.is_none_or(|budget| n < budget))
        }

        fn eval_step(&self, _token: &MxArray, _logits: &MxArray, budget_forced: bool) {
            self.record(Call::EvalStep { budget_forced });
        }

        fn eval_step_with_chained_hidden(&self, _token: &MxArray, _chained_h: &MxArray) {
            self.record(Call::EvalStepWithChainedHidden);
        }

        fn rollback_unemitted(&mut self, unemitted: usize) {
            self.record(Call::RollbackUnemitted { unemitted });
            // Paged rewind semantics: BOTH target-state kinds drop the
            // accepted-but-unemitted tail, landing on the drop-last-of-emitted
            // frontier (the mid-cycle-stop postcondition).
            self.state_pos.set(self.state_pos.get() - unemitted as i64);
            if !self.forget_recurrent_on_rollback_unemitted {
                self.recurrent_pos
                    .set(self.recurrent_pos.get() - unemitted as i64);
            }
        }

        // NOT recorded in the ledger: the engine reads the frontier only
        // inside debug asserts, so recording it would make the call ledger
        // differ between debug and release builds.
        fn frontier(&self) -> Option<SpecFrontier> {
            Some(SpecFrontier {
                attn_tokens: self.state_pos.get().max(0) as u64,
                recurrent_tokens: Some(self.recurrent_pos.get().max(0) as u64),
            })
        }

        fn take_replay_error(&mut self) -> Option<Error> {
            self.record(Call::TakeReplayError);
            self.replay_error.borrow_mut().take()
        }

        fn into_desynced(self) -> bool {
            self.record(Call::IntoDesynced);
            self.desynced
        }
    }

    /// Drive a short scripted propose/verify/commit/rollback sequence
    /// through the trait, EXACTLY in the order `run_mtp_cycle` calls the
    /// stepper methods (Step A forward → begin_cycle → D draft steps →
    /// snapshot → verify → commit → rollback → restore/replay on reject →
    /// eval), then the iteration-boundary fused chained eval. Proves the
    /// strictly-sequential `&mut self` borrow model + GAT-free dyn-less
    /// dispatch compile and run — no Metal, no model.
    fn drive_one_reject_cycle(step: &mut MockMtpStepper, depth: usize, accepted: usize) {
        // Turn-entry reads (the engine pulls these once before the loop).
        let _relabel = step.profiler_relabel();
        let _committed = step.committed_history_active();

        // Step A: main-path forward → seed hidden/emb. `emb` is read
        // through `&self` then re-borrowed into the `&mut self` forward —
        // the clone breaks the borrow overlap the real loop also avoids.
        let emb = step.embedding().clone();
        let (_logits, _hidden, _sq) = step
            .forward_with_hidden(&lazy_scalar(0.0), &emb)
            .expect("mock forward never fails");

        // Re-anchor, then D draft steps threading (h_next, emb) forward.
        step.begin_cycle(false);
        let mut prev_h = lazy_scalar(0.0);
        let token_zero = MxArray::from_int32(&[0], &[1]).expect("mock token id");
        let mut prev_emb = emb.forward(&token_zero).expect("mock embedding lookup");
        for _ in 0..depth {
            let (h_next, _draft_logits) = step
                .draft_step(&prev_h, &prev_emb)
                .expect("mock draft never fails");
            prev_h = h_next;
            prev_emb = lazy_scalar(0.0);
        }

        step.snapshot_main_linear();
        let _verify = step
            .verify_step(&vec![0; depth + 1], &emb, depth)
            .expect("mock verify never fails");

        // Commit the K+2 committed sequence, then rollback + replay on the
        // partial-accept (reject) arm.
        let committed_ids: Vec<u32> = std::iter::repeat_n(7u32, accepted + 2).collect();
        step.commit_mtp(
            MtpCommitAnchor::IncludeAnchor,
            &lazy_scalar(0.0),
            &lazy_scalar(0.0),
            &committed_ids,
            accepted,
            &emb,
        )
        .expect("mock commit never fails");
        step.rollback(accepted, depth);
        if accepted < depth {
            let accepted_ids: Vec<u32> = std::iter::repeat_n(7u32, accepted).collect();
            step.restore_and_replay_main(&accepted_ids, &emb)
                .expect("mock replay never fails");
        }
        // The engine surfaces any stashed replay error after the
        // (infallible) rollback.
        let _stashed = step.take_replay_error();

        // Per-token eval + the iteration-boundary fused chained eval.
        step.eval_step(&lazy_scalar(0.0), &lazy_scalar(0.0), false);
        step.eval_step_with_chained_hidden(&lazy_scalar(0.0), &lazy_scalar(0.0));
    }

    #[test]
    fn mtp_stepper_reject_cycle_call_sequence() {
        let mut step = MockMtpStepper::new();
        drive_one_reject_cycle(&mut step, 3, 1);
        let desynced = step.snapshot();
        // `into_desynced` consumes `self`; capture the terminal value
        // separately after snapshotting the ledger.
        let mut step2 = MockMtpStepper::new();
        drive_one_reject_cycle(&mut step2, 3, 1);
        let terminal_desynced = step2.into_desynced();

        assert_eq!(
            desynced,
            vec![
                Call::ProfilerRelabel,
                Call::CommittedHistoryActive,
                Call::EmbeddingWeight,
                Call::ForwardWithHidden,
                Call::BeginCycle { chained: false },
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 1,
                },
                Call::Rollback {
                    accepted: 1,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 1 },
                Call::TakeReplayError,
                Call::EvalStep {
                    budget_forced: false,
                },
                Call::EvalStepWithChainedHidden,
            ],
            "the engine must drive the MTP propose/verify/commit/rollback \
             sequence in the order run_mtp_cycle calls the stepper methods"
        );
        // Paged MUST report not-desynced; the mock default mirrors that.
        assert!(
            !terminal_desynced,
            "into_desynced default (paged contract) is false"
        );
    }

    #[test]
    fn mtp_stepper_full_accept_skips_restore_and_replay() {
        // K == depth (full accept) → the engine SKIPS restore_and_replay_main
        // (verify already advanced the linear state through all D drafts).
        let mut step = MockMtpStepper::new();
        drive_one_reject_cycle(&mut step, 2, 2);
        let seq = step.snapshot();
        assert!(
            !seq.contains(&Call::RestoreAndReplayMain { accepted: 2 }),
            "full accept must NOT replay"
        );
        assert!(
            seq.contains(&Call::Rollback {
                accepted: 2,
                depth: 2,
            }),
            "full accept still calls rollback(accepted=depth, depth) for GDN normalization"
        );
    }

    #[test]
    fn mtp_stepper_surfaces_stashed_replay_error() {
        // A stashed rollback-replay error is surfaced by take_replay_error
        // (the engine then `?`-propagates it AFTER the infallible rollback).
        let mut step = MockMtpStepper::new();
        *step.replay_error.borrow_mut() = Some(Error::from_reason("scripted replay failure"));
        step.rollback(1, 3);
        let err = step.take_replay_error();
        assert!(err.is_some(), "stashed replay error must surface");
        assert_eq!(err.expect("present").reason, "scripted replay failure");
        // Drained: a second take yields None.
        assert!(
            step.take_replay_error().is_none(),
            "take_replay_error drains the stash"
        );
    }

    #[test]
    fn mtp_stepper_into_desynced_paged_vs_flat() {
        // Flat/MoE may set the desync flag on a mid-cycle stop; paged MUST
        // return false. Both arms compile through the consuming `self`
        // signature.
        let flat = {
            let mut s = MockMtpStepper::new();
            s.desynced = true;
            s.rollback_unemitted(2); // mid-cycle stop left 2 unemitted
            s
        };
        assert!(flat.into_desynced(), "flat mid-cycle stop reports desynced");

        let paged = {
            let mut s = MockMtpStepper::new();
            s.desynced = false; // paged truncates the adapter, never flat-desyncs
            s.rollback_unemitted(2);
            s
        };
        assert!(
            !paged.into_desynced(),
            "paged into_desynced contract is false"
        );
    }

    // -----------------------------------------------------------------------
    // `run_mtp_cycle` integration tests — DRIVE the relocated cycle over the
    // `MockMtpStepper` with REAL shaped canned arrays so the T=0 sparse-accept
    // branch's argmax/eval/slice math actually runs (no Metal model). Mock
    // numerics are fake, so the assertions are STRUCTURAL: emitted token
    // count, accepted-draft K (read off the `CommitMtp` ledger entry), and the
    // call ORDER `run_mtp_cycle` itself drives.
    // -----------------------------------------------------------------------

    /// T=0 greedy `ChatParams` — drives `run_mtp_cycle` down the
    /// sparse-accept (deterministic argmax) branch with all penalties at
    /// their no-op defaults. Only the fields the cycle reads are set
    /// meaningfully; the rest are inert.
    fn greedy_params() -> ChatParams {
        ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 64,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            report_performance: false,
            reuse_cache: true,
            include_reasoning: true,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 3,
            mtp_adaptive_depth: false,
        }
    }

    /// T=1.0 `ChatParams` — drives `run_mtp_cycle` down the DENSE stochastic
    /// `accept_with_residual` branch: `temperature == 1.0` is not greedy
    /// (`use_sparse_accept == false`) and `top_k == 0` fails
    /// `sparse_distribution_supported` (`use_sparse_stochastic_accept ==
    /// false`), so neither sparse fast path applies. All penalties stay at
    /// their no-op defaults.
    fn dense_params() -> ChatParams {
        ChatParams {
            sampling_config: Some(SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            ..greedy_params()
        }
    }

    /// Outcome of one scripted `run_mtp_cycle` over the canned mock.
    struct ScriptedCycle {
        outcome: MtpCycleOutcome,
        ledger: Vec<Call>,
        /// `(committed_ids, k_accepted)` the cycle handed to `commit_mtp` —
        /// the exact committed-token sequence under the chosen anchor policy.
        commit_payload: Option<(Vec<u32>, usize)>,
        /// Whether the T=0 sparse-accept commit path (`mtp_accept_argmax`)
        /// actually ran. Fail-closed coverage: a test asserting the
        /// deterministic-commit contract must confirm it took that branch.
        ran_sparse: bool,
    }

    /// Run one scripted `run_mtp_cycle` over the canned mock with an explicit
    /// EV depth policy and commit anchor. Forces the sparse-accept gate ON so
    /// the deterministic T=0 branch runs, and enables the profiler so
    /// `ran_sparse` can fail-closed.
    fn run_scripted_cycle_full(
        vocab: i64,
        hidden: i64,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        depth: usize,
        last_committed_id: u32,
        ev_policy: Option<ExpectedValueDepthPolicy>,
        commit_anchor: MtpCommitAnchor,
    ) -> ScriptedCycle {
        let _force = ForceSparseAcceptGuard::force(true);
        let mut step = MockMtpStepper::with_cycle(vocab, hidden, draft_argmax, verify_argmax);
        let params = greedy_params();
        let mut rng = rand::rng();
        let mut profiler = crate::decode_profiler::DecodeProfiler::new("mtp_test", "test");
        profiler.enable_for_test();
        // Embedding weight is the mock's own `[vocab, hidden]` table.
        let emb = step.embedding.clone();
        let prev_hidden =
            MxArray::from_float32(&vec![0.0f32; hidden as usize], &[1, 1, hidden]).unwrap();
        let prev_emb =
            MxArray::from_float32(&vec![0.0f32; hidden as usize], &[1, 1, hidden]).unwrap();
        let token_history: Vec<u32> = vec![1, 2, 3];
        let mut ev = ev_policy;
        let (outcome, _vh) = run_mtp_cycle(
            &mut step,
            prev_hidden,
            prev_emb,
            last_committed_id,
            &emb,
            &token_history,
            &params,
            &mut rng,
            &mut profiler,
            depth,
            ev.as_mut(),
            commit_anchor,
            None,
        )
        .expect("scripted run_mtp_cycle must succeed");
        let ledger = step.snapshot();
        let commit_payload = step.commit_payload.borrow().clone();
        let ran_sparse = profiler.ran_phase("mtp_accept_argmax");
        ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ran_sparse,
        }
    }

    /// Thin wrapper for the common case: no EV gate, `IncludeAnchor` (Step-A)
    /// commit policy. Returns just the outcome + call ledger.
    fn run_scripted_cycle(
        vocab: i64,
        hidden: i64,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        depth: usize,
        last_committed_id: u32,
    ) -> (MtpCycleOutcome, Vec<Call>) {
        let r = run_scripted_cycle_full(
            vocab,
            hidden,
            draft_argmax,
            verify_argmax,
            depth,
            last_committed_id,
            None,
            MtpCommitAnchor::IncludeAnchor,
        );
        (r.outcome, r.ledger)
    }

    /// Outcome of one scripted `run_mtp_cycle` that took the DENSE stochastic
    /// `accept_with_residual` branch. The three `ran_*` flags fail-closed:
    /// the dense branch fires `mtp_accept_loop` and NEITHER sparse phase, so a
    /// test asserts `ran_accept_loop && !ran_argmax_sparse &&
    /// !ran_stochastic_sparse` to prove it really exercised the dense path.
    struct DenseScriptedCycle {
        outcome: MtpCycleOutcome,
        ledger: Vec<Call>,
        commit_payload: Option<(Vec<u32>, usize)>,
        ran_accept_loop: bool,
        ran_argmax_sparse: bool,
        ran_stochastic_sparse: bool,
    }

    /// Run one scripted `run_mtp_cycle` down the DENSE stochastic
    /// `accept_with_residual` branch (T=1.0). Forces the sparse-accept gate
    /// OFF (defensive — T≠0 already disqualifies it). `with_cycle_dense`'s
    /// exact-one-hot logits make every draw degenerate, so the result is
    /// deterministic by construction; the FIXED RNG seed is belt-and-suspenders
    /// (with one-hot support the accept/residual draw never has a choice to
    /// make). Captures the profiler phases so the caller can prove the dense
    /// branch ran.
    ///
    /// This restores the engine-level dense-accept coverage the deleted
    /// `mod mtp_cycle_tests` provided at T=1.0 (the migrated `run_scripted_cycle`
    /// tests only exercise the T=0 sparse-accept branch).
    fn run_scripted_cycle_dense(
        vocab: i64,
        hidden: i64,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        depth: usize,
        last_committed_id: u32,
        commit_anchor: MtpCommitAnchor,
    ) -> DenseScriptedCycle {
        let _force = ForceSparseAcceptGuard::force(false);
        let mut step = MockMtpStepper::with_cycle_dense(vocab, hidden, draft_argmax, verify_argmax);
        let params = dense_params();
        let mut rng =
            <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0xD0E5_DEAD_BEEF_F00D);
        let mut profiler = crate::decode_profiler::DecodeProfiler::new("mtp_dense_test", "test");
        profiler.enable_for_test();
        let emb = step.embedding.clone();
        let prev_hidden =
            MxArray::from_float32(&vec![0.0f32; hidden as usize], &[1, 1, hidden]).unwrap();
        let prev_emb =
            MxArray::from_float32(&vec![0.0f32; hidden as usize], &[1, 1, hidden]).unwrap();
        let token_history: Vec<u32> = vec![1, 2, 3];
        let (outcome, _vh) = run_mtp_cycle(
            &mut step,
            prev_hidden,
            prev_emb,
            last_committed_id,
            &emb,
            &token_history,
            &params,
            &mut rng,
            &mut profiler,
            depth,
            None,
            commit_anchor,
            None,
        )
        .expect("scripted dense run_mtp_cycle must succeed");
        DenseScriptedCycle {
            outcome,
            ledger: step.snapshot(),
            commit_payload: step.commit_payload.borrow().clone(),
            ran_accept_loop: profiler.ran_phase("mtp_accept_loop"),
            ran_argmax_sparse: profiler.ran_phase("mtp_accept_argmax"),
            ran_stochastic_sparse: profiler.ran_phase("mtp_accept_sparse_probs"),
        }
    }

    /// Assert the cycle really took the DENSE `accept_with_residual` branch:
    /// the accept loop ran and NEITHER sparse fast path did.
    fn assert_dense_branch(r: &DenseScriptedCycle, label: &str) {
        assert!(
            r.ran_accept_loop,
            "{label}: the accept loop must have run (dense branch fires `mtp_accept_loop`)"
        );
        assert!(
            !r.ran_argmax_sparse,
            "{label}: must NOT take the T=0 sparse-accept fast path (`mtp_accept_argmax`)"
        );
        assert!(
            !r.ran_stochastic_sparse,
            "{label}: must NOT take the batched sparse-stochastic fast path \
             (`mtp_accept_sparse_probs`)"
        );
    }

    /// Extract the `k_accepted` the cycle reported through its single
    /// `CommitMtp` call (the only K surface in the ledger).
    fn commit_k(ledger: &[Call]) -> usize {
        ledger
            .iter()
            .find_map(|c| match c {
                Call::CommitMtp { k, .. } => Some(*k),
                _ => None,
            })
            .expect("run_mtp_cycle must emit exactly one CommitMtp")
    }

    #[test]
    fn run_mtp_cycle_full_accept_depth3() {
        // depth 3, every draft accepted: verify argmax == draft id at 0,1,2;
        // position 3 is the full-accept bonus (id 6). The cycle commits all 3
        // drafts + the bonus (4 tokens), K == depth, and SKIPS
        // restore_and_replay_main (verify already advanced the linear state).
        let ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![3, 4, 5],
            vec![3, 4, 5, 6],
            3,
            3,
            None,
            MtpCommitAnchor::IncludeAnchor,
        );

        assert_eq!(
            outcome.tokens,
            vec![3, 4, 5, 6],
            "full accept emits 3 accepted drafts + bonus"
        );
        assert_eq!(outcome.requested_depth, 3);
        assert_eq!(outcome.effective_depth, 3);
        assert_eq!(commit_k(&ledger), 3, "K == effective_depth on full accept");
        assert_eq!(
            commit_payload,
            Some((vec![3u32, 3, 4, 5, 6], 3)),
            "full-accept IncludeAnchor commits [last_committed, all drafts, bonus]"
        );

        // Call ORDER the cycle itself drives (turn-entry reads like
        // profiler_relabel / committed_history_active / embedding_weight and
        // the Step-A forward / begin_cycle live in the macro/engine, NOT in
        // run_mtp_cycle — so they MUST NOT appear here).
        assert_eq!(
            ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 3,
                },
                Call::Rollback {
                    accepted: 3,
                    depth: 3,
                },
            ],
            "full-accept cycle: 3 drafts → snapshot → verify → commit → rollback (no replay)"
        );
        assert!(
            !ledger
                .iter()
                .any(|c| matches!(c, Call::RestoreAndReplayMain { .. })),
            "full accept must NOT restore_and_replay_main"
        );
    }

    #[test]
    fn run_mtp_cycle_full_accept_depth2() {
        // depth 2 full accept: tokens = [d0, d1, bonus] (3), K == 2, no replay.
        let (outcome, ledger) = run_scripted_cycle(8, 4, vec![2, 5], vec![2, 5, 7], 2, 4);
        assert_eq!(outcome.tokens, vec![2, 5, 7]);
        assert_eq!(outcome.effective_depth, 2);
        assert_eq!(commit_k(&ledger), 2);
        assert!(
            !ledger
                .iter()
                .any(|c| matches!(c, Call::RestoreAndReplayMain { .. })),
            "depth-2 full accept must NOT replay"
        );
    }

    #[test]
    fn run_mtp_cycle_partial_accept_rejects_at_pos1() {
        // depth 3, reject at position 1: draft ids [3,4,5]; verify argmax
        // [3, 9, *, *] → pos 0 accepts (3==3), pos 1 rejects (9 != 4) and the
        // residual 9 is emitted. Emitted tokens = [3, 9] (1 accepted draft + 1
        // residual), K == 1, and restore_and_replay_main IS called with the 1
        // accepted draft.
        let (outcome, ledger) = run_scripted_cycle(16, 4, vec![3, 4, 5], vec![3, 9, 0, 0], 3, 3);

        assert_eq!(
            outcome.tokens,
            vec![3, 9],
            "reject at pos1 emits 1 accepted draft + residual"
        );
        assert_eq!(outcome.effective_depth, 3, "all 3 drafts were still built");
        assert_eq!(commit_k(&ledger), 1, "K == accepted-draft prefix length");

        assert_eq!(
            ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 1,
                },
                Call::Rollback {
                    accepted: 1,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 2 },
            ],
            "reject cycle: drafts → snapshot → verify → commit → rollback → replay"
        );
    }

    #[test]
    fn run_mtp_cycle_all_reject_emits_residual() {
        // depth 3, reject at position 0: draft [1,2,3]; verify argmax
        // [6,7,0,0] → pos 0 rejects (6 != 1) and the residual (6) is emitted.
        // Emits exactly 1 residual, K == 0, rollback (0,3) so the dispatch
        // delta `0 - 3 = -3` rewinds the full window, and replay re-runs only
        // the anchor (`[last_committed]`, len 1).
        let ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![1, 2, 3],
            vec![6, 7, 0, 0],
            3,
            0,
            None,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_eq!(
            outcome.tokens,
            vec![6],
            "all-reject emits exactly 1 residual"
        );
        assert_eq!(outcome.effective_depth, 3, "all 3 drafts were still built");
        assert_eq!(commit_k(&ledger), 0, "K == 0 on first-position reject");
        assert_eq!(
            commit_payload,
            Some((vec![0u32, 6], 0)),
            "all-reject IncludeAnchor commits [last_committed, residual]"
        );
        assert_eq!(
            ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 0,
                },
                Call::Rollback {
                    accepted: 0,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 1 },
            ],
            "all-reject: drafts → snapshot → verify → commit → rollback → replay(anchor only)"
        );
    }

    #[test]
    fn run_mtp_cycle_depth_one_degenerates() {
        // depth 1: 1 draft + 1 verify slot. Full accept → 2 tokens
        // [draft, bonus]; K == 1; verify already advanced the linear state so
        // there is NO replay.
        let ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![5],
            vec![5, 7],
            1,
            0,
            None,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_eq!(
            outcome.tokens,
            vec![5, 7],
            "depth-1 full accept = [draft, bonus]"
        );
        assert_eq!(outcome.effective_depth, 1);
        assert_eq!(commit_k(&ledger), 1);
        assert_eq!(
            commit_payload,
            Some((vec![0u32, 5, 7], 1)),
            "depth-1 full-accept commits [last_committed, draft, bonus]"
        );
        assert!(
            !ledger
                .iter()
                .any(|c| matches!(c, Call::RestoreAndReplayMain { .. })),
            "depth-1 full accept must NOT replay"
        );
    }

    #[test]
    fn run_mtp_cycle_partial_reject_at_pos2_reports_k2() {
        // depth 3, reject at position 2: draft [1,2,3]; verify argmax
        // [1,2,6,0] → pos 0,1 accept, pos 2 rejects (6 != 3), residual 6.
        // Emits [1,2,6] (2 accepted drafts + residual). K == 2 (NOT 3 — the
        // residual has no draft K/V slot and is excluded), rollback (2,3),
        // replay = [anchor, d_0, d_1] (len 3). Locks the off-by-one regression.
        let ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            16,
            4,
            vec![1, 2, 3],
            vec![1, 2, 6, 0],
            3,
            0,
            None,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_eq!(
            outcome.tokens,
            vec![1, 2, 6],
            "2 accepted drafts + residual"
        );
        assert_eq!(
            commit_k(&ledger),
            2,
            "K == accepted-draft prefix length (residual excluded)"
        );
        assert_eq!(
            commit_payload,
            Some((vec![0u32, 1, 2, 6], 2)),
            "partial-reject IncludeAnchor commits [last_committed, accepted drafts, residual]"
        );
        assert_eq!(
            ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 2,
                },
                Call::Rollback {
                    accepted: 2,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 3 },
            ],
            "partial-reject K=2: replay [anchor, d_0, d_1] (len 3)"
        );
    }

    // ---- DENSE stochastic `accept_with_residual` branch (T=1.0) ----
    // The tests above force the T=0 sparse-accept fast path. These three drive
    // the same accept / partial-reject / all-reject contracts through the DENSE
    // `accept_with_residual` branch instead (T=1.0, exact-one-hot logits →
    // deterministic by construction), restoring the engine-level coverage the
    // deleted `mod mtp_cycle_tests` provided at T=1.0. Each asserts (via
    // `assert_dense_branch`) that it really took the dense path — the accept
    // loop ran and NEITHER sparse fast path did.

    #[test]
    fn run_mtp_cycle_dense_full_accept_depth3() {
        // depth 3, every draft accepted through the DENSE accept ratio
        // (draft logits == verify logits at each accept position → ratio
        // exactly 1.0). Commits 3 drafts + bonus, K == depth, no replay.
        let r = run_scripted_cycle_dense(
            8,
            4,
            vec![3, 4, 5],
            vec![3, 4, 5, 6],
            3,
            3,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_dense_branch(&r, "dense_full_accept");
        assert_eq!(
            r.outcome.tokens,
            vec![3, 4, 5, 6],
            "dense full accept emits 3 accepted drafts + bonus"
        );
        assert_eq!(r.outcome.effective_depth, 3);
        assert_eq!(
            r.commit_payload,
            Some((vec![3u32, 3, 4, 5, 6], 3)),
            "dense full-accept IncludeAnchor commits [last_committed, all drafts, bonus]"
        );
        assert_eq!(
            r.ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 3,
                },
                Call::Rollback {
                    accepted: 3,
                    depth: 3,
                },
            ],
            "dense full-accept: 3 drafts → snapshot → verify → commit → rollback (no replay)"
        );
    }

    #[test]
    fn run_mtp_cycle_dense_partial_reject_at_pos2() {
        // depth 3, dense accept at pos 0,1 (ratio 1.0), reject at pos 2 (target
        // mass sits on verifier argmax 6, so the dense reject + residual draw
        // lands on 6). Emits [1,2,6], K == 2, rollback (2,3), replay len 3.
        let r = run_scripted_cycle_dense(
            16,
            4,
            vec![1, 2, 3],
            vec![1, 2, 6, 0],
            3,
            0,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_dense_branch(&r, "dense_partial_reject");
        assert_eq!(
            r.outcome.tokens,
            vec![1, 2, 6],
            "dense partial-reject: 2 accepted drafts + residual"
        );
        assert_eq!(
            r.commit_payload,
            Some((vec![0u32, 1, 2, 6], 2)),
            "dense partial-reject IncludeAnchor commits [last_committed, accepted drafts, residual]"
        );
        assert_eq!(
            r.ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 2,
                },
                Call::Rollback {
                    accepted: 2,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 3 },
            ],
            "dense partial-reject K=2: replay [anchor, d_0, d_1] (len 3)"
        );
    }

    #[test]
    fn run_mtp_cycle_dense_all_reject_emits_residual() {
        // depth 3, dense reject at position 0 (target mass on verifier argmax
        // 6 → residual draw is 6). Emits exactly 1 residual, K == 0, rollback
        // (0,3), replay re-runs only the anchor (len 1).
        let r = run_scripted_cycle_dense(
            8,
            4,
            vec![1, 2, 3],
            vec![6, 7, 0, 0],
            3,
            0,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_dense_branch(&r, "dense_all_reject");
        assert_eq!(
            r.outcome.tokens,
            vec![6],
            "dense all-reject emits exactly 1 residual"
        );
        assert_eq!(
            r.commit_payload,
            Some((vec![0u32, 6], 0)),
            "dense all-reject IncludeAnchor commits [last_committed, residual]"
        );
        assert_eq!(
            r.ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 0,
                },
                Call::Rollback {
                    accepted: 0,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 1 },
            ],
            "dense all-reject: drafts → snapshot → verify → commit → rollback → replay(anchor only)"
        );
    }

    #[test]
    fn run_mtp_cycle_ev_depth_gate_shortens_effective_depth() {
        // Caller requests depth 3, but the EV cost model (accept ewma
        // [0.70, 0.10, ..], `min_extra_accept` 0.30) votes against deepening
        // past `base_depth = 1`, so verify/rollback/commit must all use the
        // shortened `effective_depth = 1`. `for_test` leaves `allow_deepen`
        // true, so the cost model is the sole gate (matches the original
        // closure-driven contract test).
        let ev = ExpectedValueDepthPolicy::for_test(3, 1, [0.70, 0.10, 0.05, 0.05, 0.05], 0.30);
        let ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![1, 2, 3],
            vec![1, 4],
            3,
            0,
            Some(ev),
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_eq!(outcome.requested_depth, 3);
        assert_eq!(
            outcome.effective_depth, 1,
            "EV gate shortened the cycle to one draft"
        );
        assert_eq!(
            outcome.tokens,
            vec![1, 4],
            "shortened full accept emits the accepted draft plus bonus"
        );
        assert_eq!(commit_k(&ledger), 1);
        assert_eq!(
            commit_payload,
            Some((vec![0u32, 1, 4], 1)),
            "commit payload matches the shortened verify window"
        );
        assert_eq!(
            ledger,
            vec![
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 1 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 1,
                },
                Call::Rollback {
                    accepted: 1,
                    depth: 1,
                },
            ],
            "EV-gated cycle: 1 draft → snapshot → verify(depth 1) → commit → rollback (no replay)"
        );
    }

    #[test]
    fn run_mtp_cycle_chained_full_accept_skips_anchor() {
        // Chained cycle (`SkipAlreadyCommittedAnchor`): the anchor was already
        // committed by the prior cycle, so a full-accept commit carries only
        // the newly emitted tokens `[d_0, d_1, d_2, bonus]` (K+1, no anchor).
        let ScriptedCycle {
            outcome,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![1, 2, 3],
            vec![1, 2, 3, 4],
            3,
            0,
            None,
            MtpCommitAnchor::SkipAlreadyCommittedAnchor,
        );
        assert_eq!(outcome.tokens, vec![1, 2, 3, 4]);
        assert_eq!(
            commit_payload,
            Some((vec![1u32, 2, 3, 4], 3)),
            "chained full-accept commits only newly emitted tokens (no anchor)"
        );
    }

    #[test]
    fn run_mtp_cycle_chained_partial_reject_skips_anchor() {
        // Chained partial reject (K=2): commit carries only `[d_0, d_1,
        // residual]` — the anchor is not re-committed.
        let ScriptedCycle {
            outcome,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![1, 2, 3],
            vec![1, 2, 6, 0],
            3,
            0,
            None,
            MtpCommitAnchor::SkipAlreadyCommittedAnchor,
        );
        assert_eq!(outcome.tokens, vec![1, 2, 6]);
        assert_eq!(
            commit_payload,
            Some((vec![1u32, 2, 6], 2)),
            "chained partial-reject must not re-commit the anchor token"
        );
    }

    #[test]
    fn run_mtp_cycle_chained_all_reject_single_residual() {
        // Chained all-reject (K=0): commit carries only the single residual
        // (`[residual]`, K+1 = 1) under the chained one-token commit path.
        let ScriptedCycle {
            outcome,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![1, 2, 3],
            vec![6, 7, 0, 0],
            3,
            0,
            None,
            MtpCommitAnchor::SkipAlreadyCommittedAnchor,
        );
        assert_eq!(outcome.tokens, vec![6]);
        assert_eq!(
            commit_payload,
            Some((vec![6u32], 0)),
            "chained all-reject uses the one-token residual commit path"
        );
    }

    /// The T=0 safety gate that graduates `MLX_MTP_EV_ALLOW_DEEPEN`.
    ///
    /// Invariant: intra-cycle deepening can only EXTEND the committed sequence
    /// — it must NEVER mutate an already-committed prefix. The SAME
    /// deterministic T=0 cycle is run twice, differing only in `allow_deepen`
    /// (shallow `false` stops the gate at `base_depth = 1`; deep `true` extends
    /// it to `max_depth = 3`). `accept_ewma` pinned high + costs zeroed
    /// (`for_test`) so the cost model always votes to deepen when allowed —
    /// `allow_deepen` is the SOLE difference. With drafter/verifier argmaxes
    /// equal on every overlapping position both runs full-accept, and the
    /// shallow token/commit window MUST be a byte-identical prefix of the deep
    /// one.
    ///
    /// GREEN => the Rust accept/commit layer the EV gate controls is
    /// depth-invariant at T=0 => the deepen flag is safe. RED => a REAL safety
    /// violation; keep the flag OFF and root-cause. Do NOT weaken this test.
    #[test]
    fn run_mtp_cycle_ev_deepen_t0_committed_tokens_byte_identical() {
        // draft d_0=1, d_1=2, d_2=3; verifier argmax matches each plus a bonus
        // argmax (4) at the final slot — depth-independent (causal) per slot.
        let run = |allow_deepen: bool| -> ScriptedCycle {
            let mut ev =
                ExpectedValueDepthPolicy::for_test(3, 1, [0.99, 0.99, 0.99, 0.99, 0.99], 0.0);
            ev.set_allow_deepen(allow_deepen);
            run_scripted_cycle_full(
                8,
                4,
                vec![1, 2, 3],
                vec![1, 2, 3, 4],
                3,
                0,
                Some(ev),
                MtpCommitAnchor::IncludeAnchor,
            )
        };

        let shallow = run(false);
        let deep = run(true);

        // Fail closed: the byte-equivalence claim is only meaningful if both
        // runs drove the production T=0 sparse-accept commit path.
        assert!(
            shallow.ran_sparse && deep.ran_sparse,
            "both runs must exercise the T=0 sparse-accept commit path"
        );

        // Sanity: the flag actually changed the drafted depth (else vacuous).
        assert_eq!(
            shallow.outcome.effective_depth, 1,
            "allow_deepen=false stops the gate at base_depth=1"
        );
        assert_eq!(
            deep.outcome.effective_depth, 3,
            "allow_deepen=true extends the gate to max_depth on a full-accept chain"
        );

        assert_eq!(shallow.outcome.tokens, vec![1u32, 2]);
        assert_eq!(deep.outcome.tokens, vec![1u32, 2, 3, 4]);

        // THE SAFETY INVARIANT: the shallow emitted-token window is a
        // byte-identical PREFIX of the deep window — deepening only appends.
        assert!(
            deep.outcome
                .tokens
                .starts_with(&shallow.outcome.tokens[..1]),
            "deepen must not mutate the first committed token: shallow={:?} deep={:?}",
            shallow.outcome.tokens,
            deep.outcome.tokens
        );
        assert_eq!(
            shallow.outcome.tokens[1], deep.outcome.tokens[1],
            "shallow full-accept bonus@K_s equals the token deeper drafting commits at that slot"
        );

        // Commit payloads carry the same invariant (IncludeAnchor →
        // [last_committed, emitted...]).
        let (shallow_ids, shallow_k) = shallow.commit_payload.expect("shallow commit");
        let (deep_ids, deep_k) = deep.commit_payload.expect("deep commit");
        assert_eq!(shallow_ids, vec![0u32, 1, 2]);
        assert_eq!(deep_ids, vec![0u32, 1, 2, 3, 4]);
        assert_eq!(shallow_k, 1);
        assert_eq!(deep_k, 3);
        assert_eq!(
            shallow_ids[..2],
            deep_ids[..2],
            "committed anchor + first accepted draft are byte-identical across depths"
        );
    }

    // -----------------------------------------------------------------------
    // `run_mtp_turn` integration tests — DRIVE the relocated OUTER MTP loop
    // end-to-end over a scripted `MockMtpBackend` (whose `begin_mtp_decode`
    // hands back a turn-scripted `MockMtpStepper`). NO model, NO Metal. The
    // mock argmaxes are fake, so the assertions are STRUCTURAL: the emitted
    // token sequence, the finish_reason, the `last_in_cache` / `desynced`
    // outs, and the `MtpStepper` call ledger (forward / begin_cycle / draft /
    // snapshot / verify / commit / rollback / rollback_unemitted /
    // take_replay_error / into_desynced) the engine drives.
    //
    // The mock stepper reports no chained-cycle support, so the loop runs its
    // always-Step-A mode on every GPU generation: the chained default is on
    // from M5, and these ledgers assert the Step-A shape.
    // -----------------------------------------------------------------------

    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    use crate::engine::backend::{
        ChatBackend, FinalizeArgs, MtpBackend, MtpTurnSetup, ResetScope, SaveStateArgs, TurnSetup,
    };
    use crate::engine::penalties::{ReasoningClose, ReasoningTracker};
    use crate::engine::types::ChatResult;
    use crate::stream::Stream;
    use crate::tokenizer::Qwen3Tokenizer;

    /// A never-constructed [`DecodeStep`] so `MockMtpBackend` can satisfy the
    /// `ChatBackend::Decode<'a>: DecodeStep` bound. `begin_decode` is never
    /// called on the MTP path, so the methods are unreachable in practice —
    /// they propagate an error instead of panicking (no `unreachable!`).
    struct NeverDecode;
    impl crate::engine::backend::DecodeStep for NeverDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            Err(Error::from_reason("NeverDecode::forward must not run"))
        }
        fn eval_step(&mut self, _next_token: &MxArray, _logits: &MxArray, _budget_forced: bool) {}
    }

    /// Scripted [`MtpBackend`] for the `run_mtp_turn` integration tests. Holds
    /// the turn script + the canned terminal outs; `begin_mtp_decode` builds a
    /// fresh `MockMtpStepper` wired to the shared ledger so the test can read
    /// the call sequence AFTER `run_mtp_turn` consumes the stepper.
    struct MockMtpBackend {
        vocab: i64,
        hidden: i64,
        step_a_tokens: Vec<i32>,
        cycles: Vec<CycleArgmax>,
        /// Canned [`MtpStepper::into_desynced`] terminal (paged MUST be false;
        /// flat/MoE may set true on a mid-cycle stop).
        desynced: bool,
        /// Optional full-accept rollback replay failure surfaced only at the
        /// post-loop `take_replay_error` check.
        replay_error: Option<&'static str>,
        /// Shared ledger the constructed stepper mirrors every call into.
        ledger: Rc<RefCell<Vec<Call>>>,
        /// Records that `begin_mtp_decode` ran exactly once.
        begin_calls: std::cell::Cell<usize>,
        /// Last counts passed to `record_turn_mtp_acceptance` (the
        /// engine's acceptance-gate hook); `None` when never called.
        recorded_counts: std::cell::RefCell<Option<(u64, u64)>>,
        /// H2 knobs forwarded into the constructed stepper — see
        /// [`MockMtpStepper::flip_cancel_on_forward`] /
        /// [`MockMtpStepper::flip_cancel_on_commit`].
        flip_cancel_on_forward: Option<Arc<AtomicBool>>,
        flip_cancel_on_commit: Option<Arc<AtomicBool>>,
        /// Shared with the constructed stepper: the mock target-state frontier
        /// (see [`MockMtpStepper::state_pos`]), readable after `run_mtp_turn`
        /// consumed the stepper.
        state_pos: Rc<std::cell::Cell<i64>>,
        /// The `setup.lookahead_rows` value `begin_mtp_decode` received —
        /// pins the engine's plan-property threading (I1).
        lookahead_rows_seen: std::cell::Cell<usize>,
        /// Per-cycle reservation budget forwarded into the constructed
        /// stepper — see [`MockMtpStepper::reserve_ok_budget`].
        reserve_ok_budget: Option<usize>,
        /// One-sided-rewind knobs forwarded into the constructed stepper —
        /// see [`MockMtpStepper::recurrent_pos`].
        forget_recurrent_on_rollback: bool,
        forget_recurrent_on_rollback_unemitted: bool,
        positions: Option<Positions>,
        chained: bool,
        spans: Rc<RefCell<Vec<Span>>>,
    }

    impl MockMtpBackend {
        fn new(
            vocab: i64,
            hidden: i64,
            step_a_tokens: Vec<i32>,
            cycles: Vec<CycleArgmax>,
            desynced: bool,
        ) -> Self {
            Self {
                vocab,
                hidden,
                step_a_tokens,
                cycles,
                desynced,
                replay_error: None,
                ledger: Rc::new(RefCell::new(Vec::new())),
                begin_calls: std::cell::Cell::new(0),
                recorded_counts: std::cell::RefCell::new(None),
                flip_cancel_on_forward: None,
                flip_cancel_on_commit: None,
                state_pos: Rc::new(std::cell::Cell::new(0)),
                lookahead_rows_seen: std::cell::Cell::new(usize::MAX),
                reserve_ok_budget: None,
                forget_recurrent_on_rollback: false,
                forget_recurrent_on_rollback_unemitted: false,
                positions: None,
                chained: false,
                spans: Rc::new(RefCell::new(Vec::new())),
            }
        }

        /// A turn over a position script (vocab 32).
        fn positions(targets: Vec<i32>, misses: Vec<usize>) -> Self {
            let mut backend = Self::new(32, 4, Vec::new(), Vec::new(), false);
            backend.positions = Some(Positions { targets, misses });
            backend
        }

        /// The stepper reports chained-cycle support; the loop chains when
        /// the process switch is on too.
        fn with_chained_cycles(mut self, chained: bool) -> Self {
            self.chained = chained;
            self
        }

        fn spans(&self) -> Vec<Span> {
            self.spans.borrow().clone()
        }

        /// Model a stepper whose `rollback` rewinds only its attention side,
        /// leaving `recurrent_tokens` stale at the verify frontier.
        fn with_forgotten_recurrent_on_rollback(mut self) -> Self {
            self.forget_recurrent_on_rollback = true;
            self
        }

        /// Model a stepper whose `rollback_unemitted` rewinds only its
        /// attention side, leaving `recurrent_tokens` stale.
        fn with_forgotten_recurrent_on_rollback_unemitted(mut self) -> Self {
            self.forget_recurrent_on_rollback_unemitted = true;
            self
        }

        fn with_replay_error(mut self, reason: &'static str) -> Self {
            self.replay_error = Some(reason);
            self
        }

        /// Admit only the first `budget` per-cycle lookahead reservations;
        /// every later one reports exhaustion (`Ok(false)`).
        fn with_reserve_ok_budget(mut self, budget: usize) -> Self {
            self.reserve_ok_budget = Some(budget);
            self
        }

        /// H2: flip `flag` TRUE inside every Step-A forward (first flip is
        /// the observable one — the flag is monotonic for the turn).
        fn with_cancel_flip_on_forward(mut self, flag: Arc<AtomicBool>) -> Self {
            self.flip_cancel_on_forward = Some(flag);
            self
        }

        /// H2: flip `flag` TRUE inside every `commit_mtp` (between the
        /// cycle's verify and the engine's emit loop).
        fn with_cancel_flip_on_commit(mut self, flag: Arc<AtomicBool>) -> Self {
            self.flip_cancel_on_commit = Some(flag);
            self
        }

        fn ledger_snapshot(&self) -> Vec<Call> {
            self.ledger.borrow().clone()
        }
    }

    // Minimal `ChatBackend` surface — apart from `execution_plan` (read once
    // at turn entry for the lookahead margin), `run_mtp_turn` calls none of
    // these (it only drives `begin_mtp_decode` + the `MtpStepper`), so the
    // never-reached methods propagate an error instead of panicking.
    impl ChatBackend for MockMtpBackend {
        fn execution_plan(&self) -> crate::engine::plan::ExecutionPlan {
            // Publish a flat NativeMtp plan so `run_mtp_turn`'s
            // `turn_lookahead_rows` read is exercised (recorded via
            // `lookahead_rows_seen`); everything else stays text-only.
            crate::engine::plan::ExecutionPlan {
                speculative: Some(crate::engine::plan::SpeculativePlan {
                    kind: crate::engine::plan::SpeculativeKind::NativeMtp,
                    supported_input_media: crate::engine::plan::MediaCapabilities::NONE,
                    supported_context_media: crate::engine::plan::MediaCapabilities::NONE,
                    supports_paged_attention: false,
                    supports_streaming: true,
                }),
                ..crate::engine::plan::ExecutionPlan::TEXT_ONLY
            }
        }
        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            Err(Error::from_reason(
                "MockMtpBackend::tokenizer must not run (run_mtp_turn never reads it)",
            ))
        }
        fn family_name(&self) -> &'static str {
            "mock_mtp"
        }
        fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
            Ok(u32::MAX)
        }
        fn cached_token_history(&self) -> &[u32] {
            &[]
        }
        fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn prefill(&mut self, _prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            Err(Error::from_reason("MockMtpBackend::prefill must not run"))
        }

        type Decode<'a>
            = NeverDecode
        where
            Self: 'a;

        fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
            Err(Error::from_reason(
                "MockMtpBackend::begin_decode must not run on the MTP path",
            ))
        }

        fn finalize_turn(&self, _args: FinalizeArgs<'_>) -> Result<ChatResult> {
            Err(Error::from_reason(
                "MockMtpBackend::finalize_turn must not run (run_mtp_turn never finalizes)",
            ))
        }
    }

    impl MtpBackend for MockMtpBackend {
        type MtpDecode<'a>
            = MockMtpStepper
        where
            Self: 'a;

        fn begin_mtp_decode(&mut self, setup: &MtpTurnSetup<'_>) -> Result<Self::MtpDecode<'_>> {
            self.begin_calls.set(self.begin_calls.get() + 1);
            self.lookahead_rows_seen.set(setup.lookahead_rows);
            let mut step = MockMtpStepper::with_turn(
                self.vocab,
                self.hidden,
                self.step_a_tokens.clone(),
                self.cycles.clone(),
            );
            step.desynced = self.desynced;
            if let Some(reason) = self.replay_error {
                *step.replay_error.borrow_mut() = Some(Error::from_reason(reason));
            }
            step.shared_ledger = Some(Rc::clone(&self.ledger));
            step.flip_cancel_on_forward = self.flip_cancel_on_forward.clone();
            step.flip_cancel_on_commit = self.flip_cancel_on_commit.clone();
            step.state_pos = Rc::clone(&self.state_pos);
            step.reserve_ok_budget = self.reserve_ok_budget;
            step.forget_recurrent_on_rollback = self.forget_recurrent_on_rollback;
            step.forget_recurrent_on_rollback_unemitted =
                self.forget_recurrent_on_rollback_unemitted;
            if let Some(turn) = step.turn.as_mut() {
                turn.positions = self.positions.clone();
            }
            step.chained = self.chained;
            step.spans = Rc::clone(&self.spans);
            Ok(step)
        }

        fn record_turn_mtp_acceptance(&mut self, accepted: u64, attempted: u64) {
            self.ledger.borrow_mut().push(Call::RecordTurnMtpAcceptance);
            *self.recorded_counts.borrow_mut() = Some((accepted, attempted));
        }
    }

    struct TurnOut {
        outcome: crate::engine::penalties::ReasoningOutcome,
        acceptance: Option<(f64, Vec<f64>, u32)>,
        generated: Vec<u32>,
        profiled_generated_tokens: u64,
        profiled_decode_tokens: u64,
        finish_reason: String,
        last_in_cache: bool,
        desynced: bool,
        rollback_unemitted: usize,
        ledger: Vec<Call>,
    }

    /// Drive `run_mtp_turn` over the scripted backend with greedy T=0 params
    /// (sparse-accept forced ON so the deterministic argmax branch runs). The
    /// prefill seed `y` is `first_token`; `max_new_tokens` bounds the budget.
    fn drive_turn(
        backend: &mut MockMtpBackend,
        first_token: u32,
        max_new_tokens: i32,
        eos_id: u32,
        depth: usize,
    ) -> TurnOut {
        drive_turn_with_cancel(backend, first_token, max_new_tokens, eos_id, depth, None)
    }

    /// [`drive_turn`] with an H2 sync cancel flag threaded into
    /// `MtpTurnArgs.cancel_flag` — the streaming ctx stays `None`, so any
    /// "cancelled" outcome can ONLY come from the ungated sync polls.
    fn drive_turn_with_cancel(
        backend: &mut MockMtpBackend,
        first_token: u32,
        max_new_tokens: i32,
        eos_id: u32,
        depth: usize,
        cancel_flag: Option<&AtomicBool>,
    ) -> TurnOut {
        drive_turn_with_tracker(
            backend,
            first_token,
            max_new_tokens,
            eos_id,
            depth,
            cancel_flag,
            ReasoningTracker::new(false, None, &[]),
        )
    }

    fn drive_turn_with_tracker(
        backend: &mut MockMtpBackend,
        first_token: u32,
        max_new_tokens: i32,
        eos_id: u32,
        depth: usize,
        cancel_flag: Option<&AtomicBool>,
        tracker: ReasoningTracker,
    ) -> TurnOut {
        let params = {
            let mut p = greedy_params();
            p.max_new_tokens = max_new_tokens;
            p.mtp_depth = depth;
            p
        };
        drive_turn_with_params(backend, first_token, params, eos_id, cancel_flag, tracker)
    }

    fn drive_turn_with_params(
        backend: &mut MockMtpBackend,
        first_token: u32,
        params: ChatParams,
        eos_id: u32,
        cancel_flag: Option<&AtomicBool>,
        mut tracker: ReasoningTracker,
    ) -> TurnOut {
        let _force_sparse = ForceSparseAcceptGuard::force(true);
        let max_new_tokens = params.max_new_tokens;
        let depth = params.mtp_depth;
        let mut profiler = crate::decode_profiler::DecodeProfiler::new("mtp_turn_test", "test");
        // The production profiler is enabled by tracing/profiling config. Force
        // it on here so `mark_first_token` participates in the test-only total
        // while the scripted turn still runs without a model.
        profiler.enable_for_test();
        let mut generated: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<Instant> = None;
        let mut rng = rand::rng();
        let y = MxArray::from_int32(&[first_token as i32], &[1])
            .unwrap_or_else(|e| panic!("y construction: {}", e.reason));
        let generation_stream = Stream::generation();

        let outcome = run_mtp_turn(
            backend,
            &mut rng,
            MtpTurnArgs {
                y,
                depth,
                params: &params,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens,
                eos_id,
                generated_tokens: &mut generated,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                prompt_hidden: None,
                prompt_hidden_ids: None,
                cancel_flag,
            },
            // The whole-turn mock tests drive the SYNC path.
            None,
        )
        .unwrap_or_else(|e| panic!("run_mtp_turn failed: {}", e.reason));

        // The loop keeps token_history in lockstep with generated_tokens.
        assert_eq!(token_history, generated, "history must mirror generated");
        let (profiled_generated_tokens, profiled_decode_tokens) = profiler.token_counts_for_test();

        TurnOut {
            outcome: tracker.outcome(),
            acceptance: profiler.mtp_acceptance_summary(),
            generated,
            profiled_generated_tokens,
            profiled_decode_tokens,
            finish_reason,
            last_in_cache: outcome.last_in_cache,
            desynced: outcome.desynced,
            rollback_unemitted: outcome.rollback_unemitted,
            ledger: backend.ledger_snapshot(),
        }
    }

    /// Plain decoding over a position script: the end token when one is due,
    /// else the target, until `eos` or `max` tokens.
    fn plain(
        targets: &[i32],
        mut tracker: ReasoningTracker,
        eos: u32,
        max: usize,
    ) -> (Vec<u32>, crate::engine::penalties::ReasoningOutcome) {
        let mut out = Vec::new();
        while out.len() < max {
            let token = tracker
                .take_forced_token()
                .unwrap_or(targets[out.len()] as u32);
            tracker.observe_token(token);
            out.push(token);
            if token == eos {
                break;
            }
        }
        (out, tracker.outcome())
    }

    fn verify_depths(ledger: &[Call]) -> Vec<usize> {
        ledger
            .iter()
            .filter_map(|c| match c {
                Call::VerifyStep { depth } => Some(*depth),
                _ => None,
            })
            .collect()
    }

    /// Content tokens 1..=7 by position; no end token, no EOS.
    fn content(n: usize) -> i32 {
        1 + (n % 7) as i32
    }

    /// 507 thinking tokens of a loop, then the loop goes on: the guard hits at
    /// 512 and the cut lands 64 tokens on; the cycle that holds the cut runs
    /// at full depth and selects the end at its cut row.
    #[test]
    fn a_cycle_hit_inside_an_mtp_cycle_cuts_as_a_row() {
        for depth in [1, 3] {
            for chained in [false, true] {
                let mut targets = vec![5; 200];
                targets[75] = 15;
                let mut backend =
                    MockMtpBackend::positions(targets, Vec::new()).with_chained_cycles(chained);
                let mut tracker = ReasoningTracker::guarded(true, None, &[8, 9], true);
                for _ in 0..507 {
                    tracker.observe_token(5);
                }
                let out = drive_turn_with_tracker(&mut backend, 5, 200, 15, depth, None, tracker);
                let label = format!("depth={depth}, chained={chained}");
                assert!(out.generated[..69].iter().all(|&t| t == 5), "{label}");
                assert_eq!(&out.generated[69..71], &[8, 9], "{label}");
                assert!(out.generated[71..75].iter().all(|&t| t == 5), "{label}");
                assert_eq!(out.generated.len(), 76, "{label}");
                assert_eq!(out.finish_reason, "stop", "{label}");
                assert!(
                    verify_depths(&out.ledger).iter().all(|&d| d == depth),
                    "{label}: {:?}",
                    verify_depths(&out.ledger)
                );
                assert!(
                    backend
                        .spans()
                        .iter()
                        .any(|span| span.start <= 69 && 69 < span.start + span.emitted),
                    "{label}: a cycle selects the end at its cut row"
                );
                assert_eq!(out.outcome.close, Some(ReasoningClose::Cycle), "{label}");
                assert!(!out.desynced);
            }
        }
    }

    #[test]
    fn thinking_budget_is_exact_across_mtp_cycles() {
        let end = [8, 10, 9];
        for budget in [0, 1, 2, 3, 5, 12, 16] {
            for depth in [1, 3, 5] {
                for chained in [false, true] {
                    let stop = budget as usize + end.len() + 10;
                    let mut targets: Vec<i32> = (0..200).map(content).collect();
                    targets[stop] = 15;
                    let misses = vec![2, 7, budget as usize + 1, budget as usize + 5];
                    let mut backend = MockMtpBackend::positions(targets.clone(), misses)
                        .with_chained_cycles(chained);
                    let tracker = || ReasoningTracker::new(true, Some(budget), &end);
                    let out = drive_turn_with_tracker(
                        &mut backend,
                        targets[0] as u32,
                        200,
                        15,
                        depth,
                        None,
                        tracker(),
                    );
                    let (expected, outcome) = plain(&targets, tracker(), 15, 200);
                    let label = format!("budget={budget}, depth={depth}, chained={chained}");
                    assert_eq!(out.generated, expected, "{label}");
                    assert_eq!(out.outcome, outcome, "{label}");
                    assert_eq!(out.outcome.close, Some(ReasoningClose::Budget), "{label}");
                    assert_eq!(out.outcome.cut_at, Some(budget as u32), "{label}");
                    assert_eq!(out.finish_reason, "stop", "{label}");
                    assert!(
                        verify_depths(&out.ledger).iter().all(|&d| d == depth),
                        "{label}: every cycle keeps its depth, {:?}",
                        verify_depths(&out.ledger)
                    );
                    assert!(!out.desynced, "{label}");
                }
            }
        }
    }

    /// Plain decoding that stops on any of `stops`.
    fn plain_stops(
        targets: &[i32],
        mut tracker: ReasoningTracker,
        stops: &[u32],
        max: usize,
    ) -> (Vec<u32>, crate::engine::penalties::ReasoningOutcome) {
        let mut out = Vec::new();
        while out.len() < max {
            let token = tracker
                .take_forced_token()
                .unwrap_or(targets[out.len()] as u32);
            tracker.observe_token(token);
            out.push(token);
            if stops.contains(&token) {
                break;
            }
        }
        (out, tracker.outcome())
    }

    /// `max_new_tokens` reached inside the end text: the turn ends there,
    /// as plain decoding does.
    #[test]
    fn max_new_tokens_inside_the_end_matches_plain() {
        let end = [8, 10, 11, 12, 9];
        for budget in [0, 1, 3, 5] {
            for inside in 1..end.len() {
                for depth in [1, 3, 5] {
                    for chained in [false, true] {
                        let max = budget as usize + inside;
                        let targets: Vec<i32> = (0..200).map(content).collect();
                        let misses = vec![2, budget as usize + 1];
                        let mut backend = MockMtpBackend::positions(targets.clone(), misses)
                            .with_chained_cycles(chained);
                        let tracker = || ReasoningTracker::new(true, Some(budget), &end);
                        let out = drive_turn_with_tracker(
                            &mut backend,
                            targets[0] as u32,
                            max as i32,
                            15,
                            depth,
                            None,
                            tracker(),
                        );
                        let (expected, outcome) = plain(&targets, tracker(), 15, max);
                        let label = format!(
                            "budget={budget}, inside={inside}, depth={depth}, chained={chained}"
                        );
                        assert_eq!(out.generated, expected, "{label}");
                        assert_eq!(out.outcome, outcome, "{label}");
                        assert_eq!(out.finish_reason, "length", "{label}");
                        assert!(!out.desynced, "{label}");
                    }
                }
            }
        }
    }

    /// An EOS, or an extra EOS id, inside the end text stops the turn on it,
    /// as plain decoding does.
    #[test]
    fn an_eos_inside_the_end_stops_the_turn() {
        for (label, end, extra) in [
            ("eos", [8, 15, 9], Vec::new()),
            ("extra eos", [8, 14, 9], vec![14]),
        ] {
            for budget in [0, 1, 3, 5] {
                for depth in [1, 3, 5] {
                    for chained in [false, true] {
                        let targets: Vec<i32> = (0..200).map(content).collect();
                        let misses = vec![2, budget as usize + 1];
                        let mut backend = MockMtpBackend::positions(targets.clone(), misses)
                            .with_chained_cycles(chained);
                        let tracker = || ReasoningTracker::new(true, Some(budget), &end);
                        let mut params = greedy_params();
                        params.max_new_tokens = 200;
                        params.mtp_depth = depth;
                        params.extra_eos_ids = extra.clone();
                        let out = drive_turn_with_params(
                            &mut backend,
                            targets[0] as u32,
                            params,
                            15,
                            None,
                            tracker(),
                        );
                        let mut stops = vec![15];
                        stops.extend(&extra);
                        let (expected, outcome) = plain_stops(&targets, tracker(), &stops, 200);
                        let label =
                            format!("{label}: budget={budget}, depth={depth}, chained={chained}");
                        assert_eq!(expected.len(), budget as usize + 2, "{label}");
                        assert_eq!(out.generated, expected, "{label}");
                        assert_eq!(out.outcome, outcome, "{label}");
                        assert_eq!(out.finish_reason, "stop", "{label}");
                        assert!(!out.desynced, "{label}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_64_token_end_takes_at_most_twelve_cycles_at_depth_5() {
        let mut end = vec![10u32; 63];
        end.push(9);
        let budget = 3;
        for chained in [false, true] {
            let mut targets: Vec<i32> = (0..200).map(content).collect();
            targets[budget + end.len() + 4] = 15;
            let mut backend =
                MockMtpBackend::positions(targets.clone(), Vec::new()).with_chained_cycles(chained);
            let tracker = || ReasoningTracker::new(true, Some(budget as i32), &end);
            let out = drive_turn_with_tracker(
                &mut backend,
                targets[0] as u32,
                200,
                15,
                5,
                None,
                tracker(),
            );
            let (expected, _) = plain(&targets, tracker(), 15, 200);
            assert_eq!(out.generated, expected, "chained={chained}");
            let ends = budget..budget + end.len();
            let cycles = backend
                .spans()
                .iter()
                .filter(|span| (span.start..span.start + span.emitted).any(|n| ends.contains(&n)))
                .count();
            assert!(
                cycles <= 1 + (end.len() - 1).div_ceil(6),
                "chained={chained}: {cycles} cycles"
            );
        }
    }

    #[test]
    fn end_tokens_are_not_counted_as_drafts() {
        let end: Vec<u32> = (16..28).chain([9]).collect();
        for chained in [false, true] {
            let targets: Vec<i32> = (0..200).map(content).collect();
            let mut backend =
                MockMtpBackend::positions(targets.clone(), Vec::new()).with_chained_cycles(chained);
            let tracker = || ReasoningTracker::new(true, Some(0), &end);
            let out = drive_turn_with_tracker(
                &mut backend,
                targets[0] as u32,
                end.len() as i32,
                15,
                3,
                None,
                tracker(),
            );
            assert_eq!(out.generated, end, "chained={chained}");
            assert!(
                count(&out.ledger, |c| matches!(c, Call::VerifyStep { .. })) > 0,
                "chained={chained}: cycles drafted the end"
            );
            assert_eq!(
                out.acceptance.map(|(_, _, cycles)| cycles),
                None,
                "chained={chained}: end tokens are not drafts"
            );
        }
    }

    #[test]
    fn end_cycles_do_not_feed_the_depth_policy() {
        let content_depths = |thinking: bool| {
            let targets: Vec<i32> = (0..200).map(content).collect();
            let mut backend = MockMtpBackend::positions(targets.clone(), Vec::new());
            let end: Vec<u32> = (16..28).chain([9]).collect();
            let tracker = if thinking {
                ReasoningTracker::new(true, Some(0), &end)
            } else {
                ReasoningTracker::new(false, None, &[])
            };
            let mut params = greedy_params();
            params.max_new_tokens = 60;
            params.mtp_depth = 3;
            params.mtp_adaptive_depth = true;
            let out =
                drive_turn_with_params(&mut backend, targets[0] as u32, params, 15, None, tracker);
            let after = if thinking { end.len() } else { 0 };
            assert_eq!(&out.generated[..after], &end[..after]);
            backend
                .spans()
                .iter()
                .filter(|span| span.start >= after)
                .map(|span| span.depth)
                .take(6)
                .collect::<Vec<_>>()
        };
        let plain = content_depths(false);
        assert_eq!(plain, vec![1, 1, 2, 2, 3, 3]);
        assert_eq!(content_depths(true), plain);
    }

    /// One cycle of `run_mtp_cycle` with a cut, over the canned mock.
    #[allow(clippy::too_many_arguments)]
    fn cut_cycle(
        params: &ChatParams,
        verify_fill: f32,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        depth: usize,
        cut: Option<&crate::engine::penalties::ThinkingCut>,
        seed: u64,
    ) -> Result<(MtpCycleOutcome, Option<(f64, Vec<f64>, u32)>)> {
        cut_cycle_ev(
            params,
            verify_fill,
            draft_argmax,
            verify_argmax,
            depth,
            cut,
            seed,
            None,
        )
    }

    /// [`cut_cycle`] with the expected-value depth gate.
    #[allow(clippy::too_many_arguments)]
    fn cut_cycle_ev(
        params: &ChatParams,
        verify_fill: f32,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        depth: usize,
        cut: Option<&crate::engine::penalties::ThinkingCut>,
        seed: u64,
        ev: Option<&mut ExpectedValueDepthPolicy>,
    ) -> Result<(MtpCycleOutcome, Option<(f64, Vec<f64>, u32)>)> {
        let _force = ForceSparseAcceptGuard::force(true);
        let mut step = MockMtpStepper::with_cycle(16, 4, draft_argmax, verify_argmax);
        if let Some(c) = step.cycle.as_mut() {
            c.neg_fill = verify_fill;
            c.draft_fill = -1.0e30;
        }
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(seed);
        let mut profiler = crate::decode_profiler::DecodeProfiler::new("mtp_cut_test", "test");
        profiler.enable_for_test();
        let emb = step.embedding.clone();
        let zeros = || MxArray::from_float32(&[0.0f32; 4], &[1, 1, 4]).unwrap();
        let (outcome, _) = run_mtp_cycle(
            &mut step,
            zeros(),
            zeros(),
            0,
            &emb,
            &[1, 2, 3],
            params,
            &mut rng,
            &mut profiler,
            depth,
            ev,
            MtpCommitAnchor::IncludeAnchor,
            cut,
        )?;
        Ok((outcome, profiler.mtp_acceptance_summary()))
    }

    fn sparse_params() -> ChatParams {
        ChatParams {
            sampling_config: Some(SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(4),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            ..greedy_params()
        }
    }

    /// The cut of a tracker with `budget` and `end` after `thought` thinking
    /// tokens and `ended` end tokens.
    fn cut_after(
        budget: i32,
        end: &[u32],
        thought: usize,
        ended: usize,
    ) -> crate::engine::penalties::ThinkingCut {
        let mut tracker = ReasoningTracker::new(true, Some(budget), end);
        for _ in 0..thought {
            tracker.observe_token(5);
        }
        for &token in &end[..ended] {
            tracker.observe_token(token);
        }
        tracker.thinking_cut().expect("a cut")
    }

    #[test]
    fn a_cut_row_accepts_a_drafted_end_and_rejects_the_rest() {
        let cut = cut_after(1, &[8, 9], 0, 0);
        assert_eq!(cut.row, 1);
        for (label, params, fill) in [
            ("greedy", greedy_params(), 0.0),
            ("sparse", sparse_params(), -1.0e30),
            ("dense", dense_params(), -1.0e30),
        ] {
            let (outcome, acceptance) = cut_cycle(
                &params,
                fill,
                vec![5, 8, 7],
                vec![5, 6, 7, 7],
                3,
                Some(&cut),
                7,
            )
            .unwrap_or_else(|e| panic!("{label}: {}", e.reason));
            assert_eq!(outcome.tokens, vec![5, 8, 9], "{label}");
            assert_eq!(outcome.effective_depth, 3, "{label}");
            let (mean, _, cycles) = acceptance.expect("a drafted cycle");
            assert_eq!((mean, cycles), (2.0, 1), "{label}");
        }
    }

    #[test]
    fn rows_beside_the_cut_keep_their_draws() {
        let row2 = cut_after(2, &[8, 9], 0, 0);
        let row3 = cut_after(3, &[8, 9], 0, 0);
        assert_eq!((row2.row, row3.row), (2, 3));
        for (label, params) in [("sparse", sparse_params()), ("dense", dense_params())] {
            let mut two_rows = 0;
            for seed in 0..16 {
                let run = |cut: Option<&crate::engine::penalties::ThinkingCut>| {
                    cut_cycle(&params, 6.0, vec![5, 6, 7], vec![5, 6, 7, 7], 3, cut, seed)
                        .unwrap_or_else(|e| panic!("{label}: {}", e.reason))
                        .0
                        .tokens
                };
                let none = run(None);
                let at2 = run(Some(&row2));
                let at3 = run(Some(&row3));
                let n = none.len().min(2);
                assert_eq!(at2[..at2.len().min(2)], none[..n], "{label} seed={seed}");
                assert_eq!(at3[..at3.len().min(2)], none[..n], "{label} seed={seed}");
                two_rows += usize::from(none.len() >= 2);
            }
            assert!(two_rows > 0, "{label}: no seed reached row 1");
        }

        // Row 0 with the close left: it replaces the first proposal, and the
        // drafter's own rows 1-2 still accept against their own q.
        let close = cut_after(0, &[8, 9], 0, 1);
        assert_eq!((close.row, close.replaced(3)), (0, 1));
        for (label, params) in [("sparse", sparse_params()), ("dense", dense_params())] {
            let (outcome, acceptance) = cut_cycle(
                &params,
                -1.0e30,
                vec![1, 5, 6],
                vec![4, 5, 6, 7],
                3,
                Some(&close),
                3,
            )
            .unwrap_or_else(|e| panic!("{label}: {}", e.reason));
            assert_eq!(outcome.tokens, vec![9, 5, 6, 7], "{label}");
            let (mean, _, cycles) = acceptance.expect("two drafted rows");
            assert_eq!((mean, cycles), (2.0, 1), "{label}");
        }
    }

    /// The depth gate counts drafted positions only: two end tokens fill
    /// rows 0-1, the drafter's first token is position 0 (EWMA 0.99) and
    /// goes on to a second; that one's next position (EWMA 0.10) stops it.
    /// Counting the end tokens would judge the first draft at position 2 and
    /// stop after it. The policy then holds what the two drafts did.
    #[test]
    fn the_depth_gate_counts_drafted_positions_only() {
        let cut = cut_after(0, &[8, 9], 0, 0);
        assert_eq!((cut.row, cut.replaced(5)), (0, 2));
        let mut ev = ExpectedValueDepthPolicy::for_test(5, 1, [0.99, 0.99, 0.10, 0.10, 0.10], 0.30);
        let (outcome, acceptance) = cut_cycle_ev(
            &greedy_params(),
            0.0,
            vec![1, 1, 5, 6, 7],
            vec![8, 9, 5, 6, 7, 7],
            5,
            Some(&cut),
            7,
            Some(&mut ev),
        )
        .unwrap_or_else(|e| panic!("{}", e.reason));
        assert_eq!(outcome.effective_depth, 4, "{:?}", outcome.tokens);
        assert_eq!(outcome.tokens, vec![8, 9, 5, 6, 7]);
        let (mean, _, cycles) = acceptance.expect("a drafted cycle");
        assert_eq!((mean, cycles), (2.0, 1));
    }

    /// Count ledger entries matching a predicate.
    fn count(ledger: &[Call], pred: impl Fn(&Call) -> bool) -> usize {
        ledger.iter().filter(|c| pred(c)).count()
    }

    /// Catches: a reserver re-deriving `depth + 1` locally instead of reading
    /// the plan property, and the adaptive ladder being sized by the requested
    /// seed depth (the throughput policy's Explore state sweeps to
    /// `MAX_DEPTH` regardless of the seed).
    #[test]
    fn turn_lookahead_rows_reads_the_plan_property() {
        use super::turn_lookahead_rows;
        use crate::engine::adaptive_depth::MAX_DEPTH;
        let plan = crate::engine::plan::SpeculativePlan {
            kind: crate::engine::plan::SpeculativeKind::NativeMtp,
            supported_input_media: crate::engine::plan::MediaCapabilities::NONE,
            supported_context_media: crate::engine::plan::MediaCapabilities::NONE,
            supports_paged_attention: true,
            supports_streaming: true,
        };

        let mut params = greedy_params();
        params.mtp_depth = 3;
        assert_eq!(turn_lookahead_rows(plan, &params), 4);

        params.mtp_adaptive_depth = true;
        params.mtp_depth = 1;
        assert_eq!(
            turn_lookahead_rows(plan, &params),
            MAX_DEPTH as usize + 1,
            "adaptive turns must cover the full explore ladder"
        );

        params.mtp_depth = MAX_DEPTH as usize + 2;
        assert_eq!(
            turn_lookahead_rows(plan, &params),
            MAX_DEPTH as usize + 3,
            "a requested depth above the ladder still bounds the margin"
        );
    }

    /// Catches: the engine dropping the plan→setup threading — every
    /// `begin_mtp_decode` must receive the plan-derived lookahead margin,
    /// not a default or a locally re-derived value.
    #[test]
    fn run_mtp_turn_threads_plan_lookahead_into_setup() {
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8, 9], vec![cycle; 4], false);
        let out = drive_turn(&mut backend, 3, 8, 15, 2);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            backend.lookahead_rows_seen.get(),
            3,
            "fixed depth-2 turn: the setup must carry lookahead_rows(2) = 3"
        );
    }

    /// Catches: the per-cycle lookahead reservation being skipped on cycle
    /// ≥ 2 (the turn-entry reservation in `begin_mtp_decode` only covers the
    /// first cycle's cursor), and the engine routing a later cycle's
    /// exhaustion to a turn error instead of the pre-cycle AR fallback.
    #[test]
    fn run_mtp_turn_reserves_lookahead_per_cycle_and_falls_back_to_ar() {
        // depth 2, full-accept cycles scripted for FOUR cycles — but the
        // reservation budget admits only the FIRST. Cycle 1 runs MTP and
        // commits [4, 5, bonus 6]; every later iteration's reservation
        // reports exhaustion, so the engine skips the cycle and Step A
        // AR-decodes one token per iteration until the length budget.
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let mut backend =
            MockMtpBackend::new(16, 4, vec![7, 8, 9, 10, 11, 12], vec![cycle; 4], false)
                .with_reserve_ok_budget(1);
        // Budget 8: seed(3) + StepA(7) + cycle1(4,5,6) = 5 tokens, then
        // AR-only StepA(8)=6, StepA(9)=7, StepA(10)=8 → length stop right
        // after the 4th Step A (before its iteration reaches the cycle).
        let out = drive_turn(&mut backend, 3, 8, 15, 2);

        assert_eq!(
            out.generated,
            vec![3, 7, 4, 5, 6, 8, 9, 10],
            "cycle 1 commits via MTP; cycles ≥ 2 fall back to Step-A AR decode"
        );
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::VerifyStep { .. })),
            1,
            "the exhausted reservation must gate every cycle after the first"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::ForwardWithHidden)),
            4,
            "one Step A per outer iteration: the MTP iteration + 3 AR fallbacks"
        );
        // The reservation runs before EVERY cycle attempt (iterations 0-2;
        // iteration 3's Step A trips the length cap before the pre-cycle
        // point), each asking for the plan-derived depth-2 margin — never
        // once per turn.
        assert_eq!(
            out.ledger
                .iter()
                .filter_map(|c| match c {
                    Call::ReserveCycleLookahead { rows } => Some(*rows),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            vec![3, 3, 3],
            "the lookahead reservation must run before every cycle with \
             lookahead_rows(2) = 3"
        );
        assert!(!out.desynced, "AR fallback is not a mid-cycle stop");
        assert_eq!(out.rollback_unemitted, 0);
    }

    #[test]
    fn run_mtp_turn_normal_full_length_run() {
        // depth 2, every cycle FULL-ACCEPT, no EOS — a genuine MULTI-cycle run
        // that walks to the LENGTH budget. Step A emits the prefill seed (3)
        // first; then each outer iteration's Step A forwards the prior accepted
        // token and emits a NEW non-EOS token, and the cycle emits its
        // depth+1 accepted-drafts+bonus. vocab 16; no token is the EOS id (15).
        //
        // Per-cycle full accept: verify_argmax == draft_argmax at positions
        // 0,1 and a bonus at position 2.
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        // Step A tokens for iterations: 7, 8, 9, ... (non-EOS). Plenty of
        // cycles scripted; the length cap stops the run.
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![7, 8, 9, 10, 11, 12],
            vec![cycle; 8],
            /* desynced */ false,
        );

        // Budget 8 drives TWO full outer iterations (the near-tail cap shrinks
        // the 2nd cycle's depth so the run lands EXACTLY on the budget — a
        // clean top-of-loop length exit, not a mid-cycle truncation):
        //   gen: [3]                  (initial seed emit)
        //   iter0 Step A -> 7         gen=[3,7]
        //   iter0 cycle(depth 2) full accept -> 4,5,bonus 6   gen=[3,7,4,5,6]
        //   iter1 Step A -> 8         gen=[3,7,4,5,6,8]
        //   iter1 cycle: remaining=2 -> near-tail cap depth 1 -> draft 4,
        //                verify [4,5] full accept -> 4,bonus 5  gen=[...,4,5]
        //   iter2 top: len 8 >= 8 -> length stop (clean, last_in_cache true).
        let out = drive_turn(&mut backend, 3, 8, 15, 2);

        assert_eq!(
            out.generated,
            vec![3, 7, 4, 5, 6, 8, 4, 5],
            "seed + 2 full outer iterations (Step A + full-accept cycle each)"
        );
        assert_eq!(
            out.profiled_generated_tokens,
            out.generated.len() as u64,
            "variable 3-token and 2-token MTP cycle commits must be counted once each"
        );
        assert_eq!(
            out.profiled_decode_tokens,
            out.generated.len().saturating_sub(1) as u64,
            "decode count excludes only the initial TTFT token"
        );
        assert_eq!(out.finish_reason, "length");
        // Clean length exit at the top of the loop (no mid-cycle truncation):
        // the boundary token was emitted by a completed cycle, no
        // rollback_unemitted, no desync.
        assert!(out.last_in_cache, "clean length exit keeps last_in_cache");
        assert!(!out.desynced, "no mid-cycle stop -> not desynced");
        assert_eq!(out.rollback_unemitted, 0);
        assert_eq!(backend.begin_calls.get(), 1, "exactly one begin_mtp_decode");

        // Ledger: TWO Step-A forwards + TWO cycles (begin_cycle / snapshot /
        // verify / commit / rollback each). The 2nd cycle is depth-1 (near-tail
        // cap), so DraftStep count is 2 (cycle0) + 1 (cycle1) = 3. The terminal
        // take_replay_error + into_desynced fire exactly once each.
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::ForwardWithHidden)),
            2,
            "two Step-A forwards (chained OFF -> Step A every outer iteration)"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::BeginCycle { .. })),
            2
        );
        assert_eq!(count(&out.ledger, |c| matches!(c, Call::DraftStep)), 3);
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::VerifyStep { .. })),
            2
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::CommitMtp { .. })),
            2
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::Rollback { .. })),
            2
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RollbackUnemitted { .. })),
            0,
            "clean length exit -> no rollback_unemitted"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::TakeReplayError)),
            1,
            "engine surfaces full-accept replay error once post-loop"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::IntoDesynced)),
            1,
            "engine consumes the stepper's desync out once"
        );
        // The MTP acceptance-gate hook only fires for DEPTH-1 turns (the
        // threshold's calibration domain). This run is depth 2 then a
        // near-tail depth-1 cap (mean 1.5), so it must NOT publish history.
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            0,
            "a mixed-depth turn must not publish gate history"
        );
        assert!(
            backend.recorded_counts.borrow().is_none(),
            "no acceptance sample recorded for a mixed-depth turn"
        );
    }

    #[test]
    fn run_mtp_turn_depth1_records_acceptance() {
        // depth 1, full accept (draft 4 + bonus 5), clean length exit:
        //   gen: [3] (seed) + N x (Step A + cycle)
        let cycle = CycleArgmax {
            draft_argmax: vec![4],
            verify_argmax: vec![4, 5],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8, 9, 10, 11], vec![cycle; 8], false);
        let out = drive_turn(&mut backend, 3, 13, 15, 1);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            1,
            "a depth-1 turn publishes its acceptance counts exactly once"
        );
        let recorded = *backend.recorded_counts.borrow();
        assert!(
            matches!(recorded, Some((a, t)) if t > 0 && a == t),
            "full-accept depth-1 turn records accepted == attempted counts, got {recorded:?}"
        );
    }

    #[test]
    fn run_mtp_turn_single_cycle_still_records_counts() {
        // A 1-cycle depth-1 turn records its raw (accepted, attempted)
        // counts — undersampling is NOT filtered at the recording layer;
        // the gate's confidence-aware decision (mtp_accept_gate_blocks)
        // is what prevents a single 0-of-1 fluke from wrongly gating.
        let cycle = CycleArgmax {
            draft_argmax: vec![4],
            verify_argmax: vec![4, 5],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8], vec![cycle; 2], false);
        let out = drive_turn(&mut backend, 3, 4, 15, 1);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            1,
            "a depth-1 turn always publishes its acceptance counts"
        );
        assert!(
            backend.recorded_counts.borrow().is_some(),
            "a 1-cycle depth-1 turn still records (1,1)"
        );
    }

    #[test]
    fn run_mtp_turn_requested_depth_gt_1_never_publishes() {
        // The gate is scoped to REQUESTED depth-1 turns: eligibility is
        // decided by `p.mtp_depth`, not the observed mean. A depth-2
        // request whose only cycle is near-tail-capped to depth 1 observes
        // a mean depth of EXACTLY 1.0 — the old mean-based check would have
        // published history for it, but the request is depth-2 and must not.
        let cycle = CycleArgmax {
            draft_argmax: vec![4],
            verify_argmax: vec![4, 5],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8], vec![cycle; 2], false);
        // Budget 4: seed (3), Step A (7), then remaining=2 near-tail-caps the
        // depth-2 request's cycle to depth 1 -> emits 4 + bonus 5, length stop.
        let out = drive_turn(&mut backend, 3, 4, 15, 2);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(out.generated, vec![3, 7, 4, 5]);
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            0,
            "a depth-2 request must never publish gate history, even when every \
             cycle is near-tail-capped to depth 1"
        );
        assert!(
            backend.recorded_counts.borrow().is_none(),
            "no acceptance sample recorded for a depth-2 request"
        );
    }

    #[test]
    fn run_mtp_turn_early_eos_stop() {
        // depth 2. The FIRST cycle's verify emits the EOS id (15) at accept
        // position 1, so the emit loop commits the accepted draft (4) then the
        // EOS (15) and STOPS with finish_reason "stop". last_in_cache is false:
        // the EOS is the cycle's boundary token (its K/V is only laid down by
        // the next cycle's Step A, which never runs).
        let cycle = CycleArgmax {
            // draft 0 -> 4 (accepted: verify_argmax[0]==4); draft 1 -> 5
            // (REJECTED: verify_argmax[1]==15 != 5) so the residual 15 (EOS)
            // is emitted and the accept loop stops. Emitted cycle tokens:
            // [4, 15].
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 15, 6],
        };
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![7, 8, 9],
            vec![cycle; 4],
            /* desynced */ false,
        );

        // gen: [3] (seed), iter0 Step A -> 7 (=[3,7]), cycle emits 4 then 15:
        //   push 4 (=[3,7,4]); push 15 -> EOS -> stop mid-cycle? No: the cycle
        //   emitted ALL its tokens [4,15] (cycle_emitted == 2 == len), so this
        //   is a stop on the LAST cycle token -> last_in_cache = (2 < 2) = false,
        //   no rollback_unemitted (unemitted == 0).
        let out = drive_turn(&mut backend, 3, 64, 15, 2);

        assert_eq!(
            out.generated,
            vec![3, 7, 4, 15],
            "seed + Step-A(7) + cycle(accept 4, residual EOS 15)"
        );
        assert_eq!(out.profiled_generated_tokens, out.generated.len() as u64);
        assert_eq!(
            out.profiled_decode_tokens,
            out.generated.len().saturating_sub(1) as u64,
            "the terminal EOS token is committed output and must be counted"
        );
        assert_eq!(out.finish_reason, "stop");
        assert!(
            !out.last_in_cache,
            "EOS is the cycle's unforwarded boundary token -> not in cache"
        );
        assert!(!out.desynced, "stop on the LAST cycle token -> no desync");
        assert_eq!(out.rollback_unemitted, 0);
        // The EOS landed as the cycle's final emitted token, so the emit loop
        // ran to completion (no unemitted remainder).
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RollbackUnemitted { .. })),
            0,
            "EOS on the last cycle token -> emit loop completed, no rollback_unemitted"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::VerifyStep { .. })),
            1,
            "stopped during the first cycle"
        );
        assert_eq!(count(&out.ledger, |c| matches!(c, Call::IntoDesynced)), 1);
    }

    #[test]
    fn run_mtp_turn_mid_cycle_stop_rolls_back_unemitted() {
        // A TRUE mid-cycle stop: the cycle FULLY accepts depth-3 drafts but an
        // EOS lands as the 2nd ACCEPTED draft (not the last token), so the emit
        // loop breaks BEFORE the cycle's remaining tokens — leaving an
        // unemitted remainder the engine rolls back via rollback_unemitted, and
        // the flat stepper reports desynced.
        //
        // (A length-budget mid-cycle stop is impossible by construction: the
        // near-tail depth cap shrinks the cycle so it emits exactly the
        // remaining budget, never overshooting. EOS / repetition / cancel are
        // the only mid-cycle stop sources — here EOS as an accepted draft.)
        //
        // drafts [4, 15(EOS), 6]; verify_argmax [4, 15, 6, 7] → all 3 accepted
        // (4==4, 15==15, 6==6) + bonus 7, so outcome.tokens = [4, 15, 6, 7].
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 15, 6],
            verify_argmax: vec![4, 15, 6, 7],
        };
        // desynced = true: the flat/MoE stepper sets its desync flag when
        // rollback_unemitted fires with unemitted > 0.
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![9, 10, 11],
            vec![cycle; 4],
            /* desynced */ true,
        );

        // gen: [3] (seed), iter0 Step A -> 9 (=[3,9]). A generous budget (64)
        // keeps the near-tail cap from shrinking depth, so the full depth-3
        // cycle runs: outcome.tokens = [4, 15, 6, 7]. Emit loop:
        //   push 4  -> gen=[3,9,4]
        //   push 15 -> EOS -> "stop", cycle_emitted = 2 < tokens.len 4 ->
        //              last_in_cache = true; hit_stop; break.
        //   unemitted = 4 - 2 = 2 -> rollback_unemitted(2).
        let out = drive_turn(&mut backend, 3, 64, 15, 3);

        assert_eq!(
            out.generated,
            vec![3, 9, 4, 15],
            "seed + Step-A(9) + 2 of the cycle's 4 tokens before the mid-cycle EOS"
        );
        assert_eq!(out.profiled_generated_tokens, out.generated.len() as u64);
        assert_eq!(
            out.profiled_decode_tokens,
            out.generated.len().saturating_sub(1) as u64,
            "accepted-but-unemitted cycle tail must not be counted"
        );
        assert_eq!(out.finish_reason, "stop");
        // The EOS (15) is an emitted-but-not-last cycle token whose K/V verify
        // wrote, and the boundary (bonus 7) was never emitted — so the last
        // EMITTED token IS in cache: cycle_emitted (2) < tokens.len (4).
        assert!(
            out.last_in_cache,
            "mid-cycle stop before the boundary keeps the last emitted token in cache"
        );
        assert!(
            out.desynced,
            "mid-cycle stop with unemitted>0 leaves the flat caches desynced"
        );
        assert_eq!(
            out.rollback_unemitted, 2,
            "engine outcome must independently report the rolled-back cycle tail"
        );
        // rollback_unemitted fired exactly once with the 2-token remainder
        // ([6, 7], the accepted-but-unemitted cycle tail).
        assert_eq!(
            out.ledger
                .iter()
                .filter_map(|c| match c {
                    Call::RollbackUnemitted { unemitted } => Some(*unemitted),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            vec![2],
            "rollback_unemitted(2) — the 2 accepted-but-unemitted cycle tokens"
        );
        assert_eq!(count(&out.ledger, |c| matches!(c, Call::IntoDesynced)), 1);
    }

    #[test]
    fn run_mtp_turn_mid_cycle_stop_rewinds_paged_state() {
        // PAGED twin of `run_mtp_turn_mid_cycle_stop_rolls_back_unemitted`:
        // same mid-cycle EOS script, but the stepper models the paged
        // target-state frontier (`state_pos`) with the paged rewind semantics
        // and reports `desynced == false` (the paged contract — no heal
        // latch, the state itself is rewound).
        //
        // Frontier accounting for this script (positions count consumed
        // generated tokens): Step A(seed 3) -> 1; snapshot -> base 1;
        // verify(depth 3: anchor 9 + drafts 4,15,6) -> 5; full-accept
        // rollback -> snap+3+1 = 5; emit 4 then EOS 15 stops the emit loop
        // with 2 of outcome.tokens=[4,15,6,7] emitted -> unemitted 2 ->
        // rollback_unemitted(2) -> 3 = generated.len() - 1, the
        // drop-last-of-emitted frontier the saved history is truncated to.
        //
        // Catches: dropping the paged rewind (frontier stays 5 ≠ 3) and the
        // u-vs-u−1 off-by-one (frontier 4 ≠ 3) — plus the engine passing
        // anything other than exactly `outcome.tokens.len() - cycle_emitted`.
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 15, 6],
            verify_argmax: vec![4, 15, 6, 7],
        };
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![9, 10, 11],
            vec![cycle; 4],
            /* desynced */ false,
        );
        let out = drive_turn(&mut backend, 3, 64, 15, 3);

        assert_eq!(out.generated, vec![3, 9, 4, 15]);
        assert_eq!(out.finish_reason, "stop");
        assert!(
            !out.desynced,
            "paged mid-cycle stop must NOT report desynced — the state is rewound instead"
        );
        assert_eq!(
            out.rollback_unemitted, 2,
            "engine outcome must report the rolled-back cycle tail"
        );
        assert_eq!(
            out.ledger
                .iter()
                .filter_map(|c| match c {
                    Call::RollbackUnemitted { unemitted } => Some(*unemitted),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            vec![2],
            "the engine must pass exactly outcome.tokens.len() - cycle_emitted, once"
        );
        assert_eq!(
            backend.state_pos.get(),
            (out.generated.len() - 1) as i64,
            "after rollback_unemitted every paged target-state kind must sit at \
             the drop-last-of-emitted frontier"
        );
    }

    /// The I4 frontier tripwire behind the paged mid-cycle rewind: a stepper
    /// whose `rollback_unemitted` rewinds only its attention side (stale
    /// `recurrent_tokens`) must trip the engine's post-`rollback_unemitted`
    /// debug assert. Catches: removing that assert — this test then FAILS
    /// (no panic) instead of passing.
    #[test]
    #[should_panic(expected = "recurrent state at a different frontier")]
    fn run_mtp_turn_mid_cycle_stop_stale_recurrent_trips_frontier_assert() {
        // Same mid-cycle EOS script as
        // `run_mtp_turn_mid_cycle_stop_rewinds_paged_state`: full-accept
        // depth-3 cycle, EOS lands as the 2nd emitted token, unemitted = 2.
        // The forgetful stepper drops attn by 2 but leaves recurrent at the
        // rollback frontier — the assert right after `rollback_unemitted`
        // must see the disagreement. (The cycle-rollback assert stays quiet:
        // this stepper's `rollback` is symmetric.)
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 15, 6],
            verify_argmax: vec![4, 15, 6, 7],
        };
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![9, 10, 11],
            vec![cycle; 4],
            /* desynced */ false,
        )
        .with_forgotten_recurrent_on_rollback_unemitted();
        let _ = drive_turn(&mut backend, 3, 64, 15, 3);
    }

    /// The same tripwire at the cycle-rollback point: a stepper whose
    /// `rollback` replays only its attention side must trip the engine's
    /// post-rollback frontier assert on a PARTIAL accept (a full accept
    /// leaves both counts at the verify end, where a stale recurrent count
    /// is indistinguishable). Catches: removing the `run_mtp_cycle` assert —
    /// this test then FAILS (no panic) instead of passing.
    #[test]
    #[should_panic(expected = "recurrent state at a different frontier")]
    fn run_mtp_cycle_partial_accept_stale_recurrent_trips_frontier_assert() {
        // drafts [4, 5, 6]; verify [4, 9, ..] → d0 accepted, d1 rejected →
        // rollback(accepted=1, depth=3) lands attn at snapshot+2 while the
        // forgetful recurrent side stays at the verify end (snapshot+4).
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5, 6],
            verify_argmax: vec![4, 9, 9, 9],
        };
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![9, 10, 11],
            vec![cycle; 4],
            /* desynced */ false,
        )
        .with_forgotten_recurrent_on_rollback();
        let _ = drive_turn(&mut backend, 3, 64, 15, 3);
    }

    #[test]
    fn run_mtp_turn_replay_error_prevents_completed_profile() {
        let mut backend =
            MockMtpBackend::new(16, 4, Vec::new(), Vec::new(), /* desynced */ false)
                .with_replay_error("scripted replay failure");
        let mut params = greedy_params();
        // Emit only the prefill seed, then take the stashed replay error at the
        // post-loop boundary. This isolates report/error ordering from MTP-cycle
        // acceptance behavior.
        params.max_new_tokens = 1;
        params.mtp_depth = 2;

        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut profiler =
            crate::decode_profiler::DecodeProfiler::new("mtp_turn_replay_error_test", "test");
        profiler.enable_for_test();
        let mut generated = Vec::new();
        let mut token_history = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant = None;
        let mut rng = rand::rng();
        let y = MxArray::from_int32(&[3], &[1]).expect("seed construction");
        let generation_stream = Stream::generation();

        let result = run_mtp_turn(
            &mut backend,
            &mut rng,
            MtpTurnArgs {
                y,
                depth: params.mtp_depth,
                params: &params,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens: params.max_new_tokens,
                eos_id: 15,
                generated_tokens: &mut generated,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                prompt_hidden: None,
                prompt_hidden_ids: None,
                cancel_flag: None,
            },
            None,
        );

        let err = match result {
            Err(e) => e,
            Ok(_) => panic!("stashed replay failure must abort the turn"),
        };
        assert_eq!(err.reason, "scripted replay failure");
        assert_eq!(generated, vec![3], "the committed seed remains observable");
        assert_eq!(token_history, generated, "histories remain in lockstep");
        assert_eq!(
            profiler.report_count_for_test(),
            0,
            "a failed replay must not publish a completed decode profile"
        );
        let ledger = backend.ledger_snapshot();
        assert_eq!(count(&ledger, |c| matches!(c, Call::TakeReplayError)), 1);
        assert_eq!(
            count(&ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            0,
            "a replayed/aborted turn must not publish an acceptance sample"
        );
        assert_eq!(
            count(&ledger, |c| matches!(c, Call::IntoDesynced)),
            0,
            "the error returns before consuming the successful outcome"
        );
    }

    #[test]
    fn run_mtp_turn_sync_preset_cancel_stops_before_any_forward() {
        // H2: a NON-streaming turn (streaming ctx None) whose cancel flag is
        // already set when the loop starts — the ungated loop-top poll must
        // exit "cancelled" after the seed, before ANY Step-A forward or
        // speculative cycle. Catches the mutation that re-gates the loop-top
        // poll on `streaming.is_some()` (the pre-fix behavior): under it this
        // turn walks the FULL 13-token budget and finishes "length".
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8, 9], vec![cycle; 8], false);
        let cancel = Arc::new(AtomicBool::new(true));
        let out = drive_turn_with_cancel(&mut backend, 3, 13, 15, 2, Some(cancel.as_ref()));

        assert_eq!(out.finish_reason, "cancelled");
        assert_eq!(out.generated, vec![3], "only the prefill seed commits");
        assert!(
            !out.last_in_cache,
            "the unforwarded seed is not in the physical cache"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::ForwardWithHidden)),
            0,
            "a pre-set cancel stops the turn before any Step-A forward"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::BeginCycle { .. })),
            0,
            "no speculative cycle runs after a pre-set cancel"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            0,
            "a cancelled turn must not publish acceptance-gate history"
        );
    }

    #[test]
    fn run_mtp_turn_sync_cancel_during_step_a_forward() {
        // H2: the disconnect lands DURING the first Step-A forward (the mock
        // flips the shared flag inside `forward_with_hidden`). The ungated
        // Step-A poll — same snapshot point as the streaming twin's: after
        // the token push, before the EOS check — must exit "cancelled" on
        // that very step, before the speculative cycle. Catches the mutation
        // that re-gates the Step-A poll on the streaming ctx: under it the
        // loop-top poll only fires on the NEXT iteration, AFTER a full
        // speculative cycle ran and emitted (BeginCycle > 0, generated > 2).
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8, 9], vec![cycle; 8], false)
            .with_cancel_flip_on_forward(Arc::clone(&cancel));
        let out = drive_turn_with_cancel(&mut backend, 3, 13, 15, 2, Some(cancel.as_ref()));

        assert_eq!(out.finish_reason, "cancelled");
        assert_eq!(
            out.generated,
            vec![3, 7],
            "seed + the Step-A token whose forward observed the disconnect"
        );
        assert!(
            !out.last_in_cache,
            "the just-committed Step-A token is forwarded only by the next iteration"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::ForwardWithHidden)),
            1,
            "exactly the forward that observed the disconnect"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::BeginCycle { .. })),
            0,
            "the Step-A poll breaks before the speculative cycle"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RollbackUnemitted { .. })),
            0,
            "no cycle ran, so there is no unemitted tail to roll back"
        );
    }

    #[test]
    fn run_mtp_turn_sync_cancel_mid_cycle_rolls_back_unemitted() {
        // H2: the disconnect lands BETWEEN the cycle's verify/commit and the
        // emit loop (the mock flips the flag inside `commit_mtp`). The
        // ungated emit-loop poll — same snapshot point as the streaming
        // twin's: after the push/observe of each accepted token, before its
        // EOS check — must stop at the FIRST emitted cycle token with the
        // mid-cycle boundary semantics: the emitted token's K/V was written
        // by verify (`last_in_cache`), and the 2-token accepted tail is
        // rolled back + latches the desync out. Catches the mutation that
        // re-gates the emit-loop poll on the streaming ctx: under it the
        // whole cycle emits and the turn keeps running (reason "length",
        // no RollbackUnemitted).
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![7, 8, 9],
            vec![cycle; 8],
            /* desynced (canned flat mid-cycle latch) */ true,
        )
        .with_cancel_flip_on_commit(Arc::clone(&cancel));
        let out = drive_turn_with_cancel(&mut backend, 3, 20, 15, 2, Some(cancel.as_ref()));

        assert_eq!(out.finish_reason, "cancelled");
        assert_eq!(
            out.generated,
            vec![3, 7, 4],
            "seed + Step-A token + exactly ONE emitted cycle token"
        );
        assert!(
            out.last_in_cache,
            "verify wrote the emitted (non-boundary) cycle token's K/V"
        );
        assert_eq!(
            out.rollback_unemitted, 2,
            "the accepted-but-unemitted cycle tail ([5, 6]) is rolled back"
        );
        assert!(
            out.desynced,
            "a mid-cycle sync cancel surfaces the stepper's desync latch"
        );
        assert_eq!(
            out.ledger
                .iter()
                .filter_map(|c| match c {
                    Call::RollbackUnemitted { unemitted } => Some(*unemitted),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            vec![2],
            "rollback_unemitted(2) fires exactly once"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            0,
            "a cancelled turn must not publish acceptance-gate history"
        );
    }

    #[test]
    fn mtp_first_draft_counts_from_profiler() {
        use crate::decode_profiler::DecodeProfiler;
        // 10 depth-1 cycles, first draft accepted 7 times => (7, 10).
        let mut profiler = DecodeProfiler::new("test", "test");
        for i in 0..10 {
            profiler.record_mtp_cycle(1, if i < 7 { 1 } else { 0 });
        }
        let (accepted, attempted) = profiler.mtp_first_draft_counts().expect("cycles recorded");
        assert_eq!((accepted, attempted), (7, 10));
    }

    #[test]
    fn mtp_first_draft_counts_is_none_when_no_cycle_ran() {
        use crate::decode_profiler::DecodeProfiler;
        // A plain-AR turn records no speculative cycle -> no counts are
        // published (the family keeps its prior gate state).
        let profiler = DecodeProfiler::new("test", "test");
        assert!(profiler.mtp_first_draft_counts().is_none());
    }

    #[test]
    fn mtp_first_draft_counts_count_only_slot_zero() {
        use crate::decode_profiler::DecodeProfiler;
        // Depth-3 cycles: the counts must reflect ONLY draft slot 0
        // (leading-acceptance model: cycle k accepts positions 0..k).
        let mut profiler = DecodeProfiler::new("test", "test");
        profiler.record_mtp_cycle(3, 2); // position 0 accepted
        profiler.record_mtp_cycle(3, 1); // position 0 accepted
        profiler.record_mtp_cycle(3, 0); // position 0 rejected
        let (accepted, attempted) = profiler.mtp_first_draft_counts().expect("cycles recorded");
        assert_eq!((accepted, attempted), (2, 3));
    }

    /// R2 — `begin_cycle` must never fire on a cycle that then SKIPS. It trims the
    /// drafter cache and `KVCache::trim` cannot grow back, so a cycle that anchors
    /// and then hits the near-tail `cycle_depth < 1` `continue` strands the drafter
    /// one slot low and the NEXT cycle's draft overwrites the last COMMITTED pair.
    ///
    /// The invariant: `BeginCycle` count == `VerifyStep` count. Family-independent —
    /// qwen3_5 and qwen3_5_moe share this loop.
    ///
    /// MUTATION: moving `step.begin_cycle(...)` back above the near-tail guard.
    #[test]
    fn near_tail_skipped_cycle_does_not_anchor_the_drafter() {
        let cycle = CycleArgmax {
            // depth 1, full accept: draft 4 matches verify slot 0, bonus 5.
            draft_argmax: vec![4],
            verify_argmax: vec![4, 5],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8, 9], vec![cycle; 4], false);
        let out = drive_turn(&mut backend, 3, 6, 15, 1);

        assert_eq!(
            out.generated,
            vec![3, 7, 4, 5, 8, 9],
            "seed + Step A + one full-accept cycle + Step A (skipped cycle) + Step A"
        );
        assert_eq!(out.finish_reason, "length");
        let begin_cycles = count(&out.ledger, |c| matches!(c, Call::BeginCycle { .. }));
        let verifies = count(&out.ledger, |c| matches!(c, Call::VerifyStep { .. }));
        assert_eq!(
            verifies, 1,
            "the fixture must exercise exactly one REAL speculative cycle"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::ForwardWithHidden)),
            3,
            "three outer iterations must run, so the near-tail skip is reached"
        );
        assert_eq!(
            begin_cycles, verifies,
            "begin_cycle must fire once per cycle that actually drafts; a \
             near-tail-skipped cycle that anchors strands the drafter cursor \
             one slot low (trim cannot grow back)"
        );
    }
}
