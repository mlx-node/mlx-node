//! Engine-owned DSpark (draft-model speculative decode) whole-turn loop —
//! the DSpark analog of [`crate::engine::mtp_turn`]. Families opt in via
//! [`crate::engine::backend::DsparkBackend`]; their `ChatBackend::run_speculative_turn`
//! override calls [`run_dspark_turn`].
//!
//! Structure mirrors [`crate::engine::mtp_turn::run_mtp_turn`] (the
//! initial-`y` emit guarded by budget, the pre-cycle stop-check order, the
//! finish-reason strings, the emit-block bookkeeping, the
//! every-256-emitted-token cache clear). The cycle body is DSpark's own
//! propose → verify → accept → STOP-CLAMP → commit → emit sequence: unlike
//! MTP there is NO post-commit rollback/heal path, so every stop condition
//! is resolved BEFORE [`crate::engine::backend::DsparkStepper::commit`] and
//! the stepper commits exactly once per cycle.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray, PackedU32Builder};
use crate::decode_profiler::DecodeProfiler;
use crate::engine::backend::{
    DecodeStep, DsparkBackend, DsparkProposal, DsparkStepper, FinalizeArgs, PagedBackend,
    PagedPrefix, ThinkEndResolution, ThinkingSetup, TurnOutput, TurnTokenObserver, WholeTurnArgs,
};
use crate::engine::decode::{StreamingCtx, TurnStreaming};
use crate::engine::dspark_timeline::{self as timeline, Mark};
use crate::engine::finalize::compute_performance_metrics;
use crate::engine::paged_turn::FinishPagedTurnArgs;
use crate::engine::params::{ChatParams, generated_capacity_hint};
use crate::engine::penalties::{
    CutTargets, ReasoningTracker, ThinkingCut, apply_all_penalties_with_prompt_len,
    apply_suppressed_open_token, mask_suppressed_token,
};
use crate::engine::plan::SpeculativeDraftWidth;
use crate::engine::spec_paged::SpecTurnEpilogue;
use crate::sampling;
use crate::stream::Stream;

/// Before the first rejection, row i's history is exactly `history + drafts[..i]`.
/// Prepare every deterministic decision from that prefix, then cross the device
/// boundary once. Decisions after the first mismatch are discarded. This must
/// not be used for stochastic acceptance, whose residual draws are sequential.
/// A row `forced` decides takes its token from there.
fn penalized_greedy_accept(
    logits: &MxArray,
    drafts: &[i32],
    history: &[u32],
    prompt_len: usize,
    params: &ChatParams,
    forced: Option<&CutTargets>,
) -> Result<(usize, u32)> {
    let vocab = logits.shape_at(2)?;
    let mut prefix = history.to_vec();
    let mut decisions = Vec::with_capacity(drafts.len() + 1);
    for i in 0..=drafts.len() {
        let row = logits
            .slice(&[0, i as i64, 0], &[1, i as i64 + 1, vocab])?
            .squeeze(Some(&[0, 1]))?;
        decisions.push(
            apply_all_penalties_with_prompt_len(row, &prefix, prompt_len, params)?
                .argmax(0, None)?,
        );
        if let Some(&draft) = drafts.get(i) {
            prefix.push(draft as u32);
        }
    }
    MxArray::eval_arrays_with_context(
        &decisions.iter().collect::<Vec<_>>(),
        "speculative_greedy_accept",
    )?;
    timeline::mark(Mark::VerifyWait);
    for (i, decision) in decisions.iter().enumerate() {
        let target = match forced.and_then(|f| f.at(i)) {
            Some(token) => token as i32,
            None => decision.item_at_int32(0)?,
        };
        if drafts.get(i) != Some(&target) {
            return Ok((i, target as u32));
        }
    }
    unreachable!("the bonus row has no corresponding draft")
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn penalized_greedy_accept_for_test(
    logits: &MxArray,
    drafts: &[i32],
    history: &[u32],
    params: &ChatParams,
) -> Result<(usize, u32)> {
    penalized_greedy_accept(logits, drafts, history, 0, params, None)
}

/// Budgeted greedy acceptance never reads target rows outside the valid prefix.
/// The final valid row can label one further draft, but its prediction must be
/// emitted as the boundary because its own cache slot is not part of the prefix.
#[cfg(not(feature = "test-hooks"))]
fn accept_device_budgeted_greedy(
    logits: &MxArray,
    proposal: &mut DsparkProposal,
    budget: &MxArray,
) -> Result<(usize, u32, usize, usize)> {
    accept_device_budgeted_greedy_impl(logits, proposal, budget)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn accept_device_budgeted_greedy(
    logits: &MxArray,
    proposal: &mut DsparkProposal,
    budget: &MxArray,
) -> Result<(usize, u32, usize, usize)> {
    accept_device_budgeted_greedy_impl(logits, proposal, budget)
}

fn accept_device_budgeted_greedy_impl(
    logits: &MxArray,
    proposal: &mut DsparkProposal,
    budget: &MxArray,
) -> Result<(usize, u32, usize, usize)> {
    let draft_len = proposal.draft_len()?;
    if logits.ndim()? != 3
        || logits.shape_at(0)? != 1
        || logits.shape_at(1)? != (draft_len + 1) as i64
        || budget.dtype()? != DType::Int32
        || budget.size()? != 1
    {
        return Err(Error::from_reason(
            "invalid device verification budget contract",
        ));
    }
    let argmax = logits.argmax(-1, None)?;
    MxArray::eval_arrays_with_context(&[&argmax, budget], "speculative_budgeted_greedy_accept")?;
    timeline::mark(Mark::VerifyWait);
    let rows = usize::try_from(budget.item_at_int32(0)?)
        .map_err(|_| Error::from_reason("negative device verification row budget"))?;
    if rows == 0 || rows > draft_len + 1 {
        return Err(Error::from_reason(
            "device verification budget exceeds physical rows",
        ));
    }
    proposal.materialize_draft_ids_only()?;
    let mut raw_matches = 0;
    while raw_matches < rows.min(draft_len)
        && argmax.item_at_int32(raw_matches)? == proposal.draft_ids[raw_matches]
    {
        raw_matches += 1;
    }
    let accepted = raw_matches.min(rows - 1);
    Ok((
        accepted,
        argmax.item_at_int32(accepted)? as u32,
        rows,
        raw_matches,
    ))
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Sampled acceptances on this thread: (device graph, host walk).
    #[doc(hidden)]
    pub static TEST_SAMPLED_ACCEPTS: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
}

/// Shared whole-turn and scheduler acceptance. Probability/penalty work stays
/// on device; only proposal and boundary token ids cross to the engine.
///
/// `proposal` is `&mut` for [`DsparkProposal::materialize_draft_ids`]: a
/// device-resident proposal is back-filled to host ids INSIDE this function,
/// after the acceptance eval has forced the shared verify graph — never
/// earlier (an early read would reintroduce the proposal-boundary sync the
/// device path exists to remove).
///
/// `cut` decides the rows at and after a thinking cut: each selects its end
/// token, with no draw.
fn accept_dspark_greedy_argmax(
    argmax_arr: &MxArray,
    proposal: &mut DsparkProposal,
    cut: Option<&ThinkingCut>,
) -> Result<(usize, u32)> {
    let draft_len = proposal.draft_len()?;
    MxArray::eval_arrays_with_context(&[argmax_arr], "speculative_greedy_accept")?;
    timeline::mark(Mark::VerifyWait);
    // The verify graph (incl. a device-resident proposal path) is
    // now materialized: the host back-fill below is a plain copy.
    proposal.materialize_draft_ids_only()?;
    let forced = cut_targets(cut, &proposal.draft_ids);
    let mut target_argmax: Vec<i32> = Vec::with_capacity(draft_len + 1);
    for i in 0..=draft_len {
        target_argmax.push(match forced.as_ref().and_then(|f| f.at(i)) {
            Some(token) => token as i32,
            None => argmax_arr.item_at_int32(i)?,
        });
    }
    let mut k = 0usize;
    while k < draft_len && target_argmax[k] == proposal.draft_ids[k] {
        k += 1;
    }
    Ok((k, target_argmax[k] as u32))
}

pub fn accept_dspark_proposal(
    logits: &MxArray,
    proposal: &mut DsparkProposal,
    hist: &[u32],
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
    cut: Option<&ThinkingCut>,
) -> Result<(usize, u32)> {
    accept_dspark_proposal_with_prompt_len(logits, proposal, hist, 0, p, rng, cut)
}

pub(crate) fn accept_dspark_proposal_with_prompt_len(
    logits: &MxArray,
    proposal: &mut DsparkProposal,
    hist: &[u32],
    prompt_len: usize,
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
    cut: Option<&ThinkingCut>,
) -> Result<(usize, u32)> {
    let draft_len = proposal.draft_len()?;
    if logits.ndim()? != 3
        || logits.shape_at(0)? != 1
        || logits.shape_at(1)? != (draft_len + 1) as i64
    {
        return Err(Error::from_reason(
            "speculative verifier logits do not match proposal width",
        ));
    }
    // Turn-constant accept-policy gates (params are fixed for the turn).
    // At GREEDY temperature acceptance is ALWAYS argmax-based and never
    // reads proposal dists or consumes RNG (the DsparkProposal contract
    // ships empty `draft_dists` there); `penalties_no_op` only selects
    // between the batched-argmax fast path and the per-row penalized-argmax
    // path. This matches `run_mtp_cycle`'s T=0-with-penalties behavior: its
    // legacy dense branch feeds the PENALIZED row into
    // `accept_with_residual`, whose T=0 shortcut reduces to exactly
    // "penalized argmax == draft id" with an argmax boundary.
    let temperature = p.sampling_config.and_then(|c| c.temperature).unwrap_or(1.0);
    let sampling_cfg = p.sampling_config.unwrap_or_default();
    let penalties_no_op =
        p.repetition_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0;
    let greedy_temp = sampling::is_greedy_temperature(temperature);
    let greedy_fast = greedy_temp && penalties_no_op;

    if greedy_fast {
        // Greedy fast path (penalties no-op): ONE batched argmax over
        // all 1+L rows, a single eval, then CPU reads. No RNG consumed
        // (mirrors `accept_with_residual`'s T=0 shortcut).
        let argmax_arr = logits.argmax(-1, None)?;
        accept_dspark_greedy_argmax(&argmax_arr, proposal, cut)
    } else if greedy_temp {
        // Host ids feed the penalized history prefix before the eval, so a
        // device path (not produced under active penalties) must land first.
        proposal.materialize_draft_ids_only()?;
        let forced = cut_targets(cut, &proposal.draft_ids);
        penalized_greedy_accept(
            logits,
            &proposal.draft_ids,
            hist,
            prompt_len,
            p,
            forced.as_ref(),
        )
    } else {
        // Sampled path: per-position Leviathan accept + residual
        // resample against the stepper's proposal densities.
        #[cfg(any(test, feature = "test-hooks"))]
        TEST_SAMPLED_ACCEPTS.with(|c| c.set((c.get().0, c.get().1 + 1)));
        (|| {
            // Sampled accept consumes host proposal ids and rows at graph-build
            // time; a device-drawn proposal lands here first.
            proposal.materialize_draft_ids()?;
            if proposal.draft_sparse_dists.is_empty()
                && let Some(rows) = proposal.device_draft_sparse.take()
            {
                proposal.draft_sparse_dists = rows.host()?;
            }
            let forced = cut_targets(cut, &proposal.draft_ids);
            if forced.is_some() {
                // A cycle whose rows are all decided reads no target; the
                // verify graph is still forced before its anchor's cache state
                // is kept.
                MxArray::eval_arrays_with_context(&[logits], "speculative_cut_accept")?;
                timeline::mark(Mark::VerifyWait);
            }
            let forced_at = |row: usize| forced.as_ref().and_then(|f| f.at(row));
            // A zero-draft cycle is the intentional AR-through-verify
            // fallback: it owns no proposal rows and samples only the
            // verifier boundary below. Enforce exclusive dense/sparse
            // proposal ownership only when there is a drafted token.
            let has_dense = draft_len > 0 && proposal.draft_dists.len() == draft_len;
            let has_sparse = draft_len > 0 && proposal.draft_sparse_dists.len() == draft_len;
            if draft_len > 0 && has_dense == has_sparse {
                return Err(Error::from_reason(format!(
                    "DSpark sampled accept requires exactly one dense or sparse proposal \
                         distribution per drafted token (got {} dense, {} sparse for {} drafts)",
                    proposal.draft_dists.len(),
                    proposal.draft_sparse_dists.len(),
                    draft_len
                )));
            }
            let vocab = logits.shape_at(2)?;
            let mut hist_extended: Vec<u32> = hist.to_vec();
            // Up to the first rejection, the history is the known draft
            // prefix. Construct deterministic target distributions together
            // without drawing acceptance coins or residual samples early.
            let mut targets = Vec::with_capacity(draft_len);
            let bonus_target = if penalties_no_op && draft_len > 0 {
                // Without penalties every verify row shares identical sampling
                // config, so run the compiled filter chain once on `[1+L, V]`.
                let rows_2d = logits.squeeze(Some(&[0]))?;
                let batched = sampling::sampling_distribution(&rows_2d, p.sampling_config)?
                    .astype(DType::Float32)?;
                for i in 0..draft_len as i64 {
                    targets.push(batched.slice_axis(0, i, i + 1)?.reshape(&[vocab])?);
                }
                Some(
                    batched
                        .slice_axis(0, draft_len as i64, draft_len as i64 + 1)?
                        .reshape(&[vocab])?,
                )
            } else {
                for (i, &draft_id) in proposal.draft_ids.iter().enumerate().take(draft_len) {
                    let v_slice = logits.slice(&[0, i as i64, 0], &[1, (i + 1) as i64, vocab])?;
                    let v_1d = v_slice.squeeze(Some(&[0, 1]))?;
                    let penalized =
                        apply_all_penalties_with_prompt_len(v_1d, &hist_extended, prompt_len, p)?;
                    targets.push(
                        sampling::sampling_distribution(&penalized, p.sampling_config)?
                            .astype(DType::Float32)?,
                    );
                    hist_extended.push(draft_id as u32);
                }
                None
            };
            let roots = targets
                .iter()
                .chain(bonus_target.iter())
                .chain(proposal.draft_dists.iter())
                .collect::<Vec<_>>();
            MxArray::eval_arrays_with_context(&roots, "speculative_sampled_accept")?;
            timeline::mark(Mark::VerifyWait);
            let mut k = 0usize;
            let mut boundary: Option<u32> = None;
            for (i, p_target) in targets.iter().enumerate() {
                let (accept, out_tok) = if let Some(token) = forced_at(i) {
                    (proposal.draft_ids[i] == token as i32, token as i32)
                } else if has_sparse {
                    sampling::accept_with_residual_dense_target_sparse_draft(
                        p_target,
                        proposal.draft_sparse_dists[i].as_row(),
                        proposal.draft_ids[i],
                        rng,
                    )?
                } else {
                    sampling::accept_with_residual(
                        p_target,
                        &proposal.draft_dists[i],
                        proposal.draft_ids[i],
                        &sampling_cfg,
                        rng,
                    )?
                };
                if accept {
                    k += 1;
                } else {
                    boundary = Some(out_tok as u32);
                    break;
                }
            }
            let boundary_id = match boundary.or_else(|| forced_at(draft_len)) {
                Some(b) => b,
                None => {
                    // All L drafts accepted: bonus sample from row L.
                    let distribution = match bonus_target {
                        Some(dist) => dist,
                        None => {
                            let i = draft_len;
                            let v_slice =
                                logits.slice(&[0, i as i64, 0], &[1, (i + 1) as i64, vocab])?;
                            let v_1d = v_slice.squeeze(Some(&[0, 1]))?;
                            let penalized = apply_all_penalties_with_prompt_len(
                                v_1d,
                                &hist_extended,
                                prompt_len,
                                p,
                            )?;
                            sampling::sampling_distribution(&penalized, p.sampling_config)?
                                .astype(DType::Float32)?
                        }
                    };
                    sampling::sample_dense_distribution(&distribution, rng)? as u32
                }
            };
            Ok((k, boundary_id))
        })()
    }
}

/// Sampled acceptance of a device-drawn proposal in one device graph (Splash
/// `accept_sampled_lane`, runtime/metal/kernels/decode/sampling.metal,
/// Apache-2.0): draft `d_i` stays while `u_i * q_i(d_i) < p_i(d_i)`; the first
/// refused row emits its draw from `(p_i - q_i)+` (its argmax when that has
/// no mass), and a fully accepted block emits the bonus row's draw from
/// `p_L`. Every coin and draw key is taken from `rng` before the graph, the
/// same count each cycle; unused ones are discarded.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn accept_device_sampled(
    logits: &MxArray,
    proposal: &mut DsparkProposal,
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
) -> Result<(usize, u32)> {
    accept_device_sampled_impl(logits, proposal, p, rng)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn accept_device_sampled(
    logits: &MxArray,
    proposal: &mut DsparkProposal,
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
) -> Result<(usize, u32)> {
    accept_device_sampled_impl(logits, proposal, p, rng)
}

fn accept_device_sampled_impl(
    logits: &MxArray,
    proposal: &mut DsparkProposal,
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
) -> Result<(usize, u32)> {
    use rand::RngExt;
    let draft_len = proposal.draft_len()?;
    let temperature = p.sampling_config.and_then(|c| c.temperature).unwrap_or(1.0);
    if sampling::is_greedy_temperature(temperature)
        || p.repetition_penalty != 1.0
        || p.presence_penalty != 0.0
        || p.frequency_penalty != 0.0
    {
        return Err(Error::from_reason(
            "device sampled acceptance requires an unpenalized sampled turn",
        ));
    }
    let Some(rows) = proposal.device_draft_sparse.as_ref() else {
        return Err(Error::from_reason(
            "device sampled acceptance needs device sparse proposal rows",
        ));
    };
    let vocab = if logits.ndim()? == 3 {
        logits.shape_at(2)?
    } else {
        0
    };
    if draft_len == 0
        || logits.ndim()? != 3
        || logits.shape_at(0)? != 1
        || logits.shape_at(1)? != (draft_len + 1) as i64
        || vocab <= 0
        || rows.ids.ndim()? != 2
        || rows.probs.ndim()? != 2
        || rows.ids.shape_at(0)? != draft_len as i64
        || rows.probs.shape_at(0)? != draft_len as i64
        || rows.ids.shape_at(1)? == 0
        || rows.ids.shape_at(1)? != rows.probs.shape_at(1)?
        || rows.vocab_size != vocab as usize
    {
        return Err(Error::from_reason(
            "speculative verifier logits do not match proposal width",
        ));
    }
    let host_ids;
    let ids: &MxArray = match proposal.device_draft_ids.as_ref() {
        Some(ids) => ids,
        None => {
            if proposal.draft_ids.len() != draft_len
                || proposal
                    .draft_ids
                    .iter()
                    .any(|&id| id < 0 || i64::from(id) >= vocab)
            {
                return Err(Error::from_reason(
                    "device sampled acceptance: invalid host draft_ids",
                ));
            }
            host_ids = MxArray::from_int32(&proposal.draft_ids, &[draft_len as i64])?;
            &host_ids
        }
    };
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_SAMPLED_ACCEPTS.with(|c| c.set((c.get().0 + 1, c.get().1)));
    let len = draft_len as i64;
    let rows_2d = logits.squeeze(Some(&[0]))?;
    let all_targets =
        sampling::sampling_distribution(&rows_2d, p.sampling_config)?.astype(DType::Float32)?;
    let coins: Vec<f32> = (0..draft_len).map(|_| rng.random::<f32>()).collect();
    let coins = MxArray::from_float32(&coins, &[len])?;
    let drafted = all_targets.slice_axis(0, 0, len)?;
    let column = ids.reshape(&[len, 1])?;
    let p_draft = drafted.take_along_axis(&column, 1)?.reshape(&[len])?;
    let q_draft = rows
        .probs
        .mul(&rows.ids.equal(&column)?.astype(DType::Float32)?)?
        .sum(Some(&[1]), None)?;
    let kept = coins.mul(&q_draft)?.less(&p_draft)?;
    let refused = MxArray::concatenate(
        &kept.logical_not()?.astype(DType::Int32)?,
        &MxArray::from_int32(&[1], &[1])?,
        0,
    )?;
    let accepted = refused.argmax(0, None)?;
    let residual = drafted
        .sub(
            &MxArray::zeros(&[len, vocab], Some(DType::Float32))?.put_along_axis(
                &rows.ids,
                &rows.probs,
                1,
            )?,
        )?
        .clip(Some(0.0), None)?;
    let mut draws = Vec::with_capacity(draft_len + 1);
    for i in 0..len {
        let target_row = all_targets.slice_axis(0, i, i + 1)?.reshape(&[vocab])?;
        let row = residual.slice_axis(0, i, i + 1)?.reshape(&[vocab])?;
        draws.push(sampling::residual_draw_array(&target_row, &row, rng)?.reshape(&[1])?);
    }
    let bonus_target = all_targets.slice_axis(0, len, len + 1)?.reshape(&[vocab])?;
    draws.push(sampling::sample_dense_distribution_array(&bonus_target, rng)?.reshape(&[1])?);
    let boundary =
        MxArray::concatenate_many(draws.iter().collect(), Some(0))?.take(&accepted, 0)?;
    MxArray::eval_arrays_with_context(
        &[&accepted, &boundary],
        "speculative_device_sampled_accept",
    )?;
    timeline::mark(Mark::VerifyWait);
    let k = usize::try_from(accepted.item_at_int32(0)?)
        .map_err(|_| Error::from_reason("device sampled acceptance: negative count"))?;
    let boundary = boundary.item_at_int32(0)?;
    if boundary < 0 {
        return Err(Error::from_reason(
            "speculative target distribution has no positive probability mass",
        ));
    }
    proposal.device_draft_sparse = None;
    proposal.materialize_draft_ids_only()?;
    Ok((k, boundary as u32))
}

/// The largest `top_k` the device rows take (`DFLASH2_ROWS_MAX_TOP_K`).
const SAMPLED_ROWS_MAX_TOP_K: i32 = 256;
/// The widest draft candidate row (`DFLASH2_ROWS_MAX_CANDIDATES`).
const SAMPLED_ROWS_MAX_CANDIDATES: usize = 64;
/// A record holds token ids as f32.
const SAMPLED_ROWS_MAX_VOCAB: i64 = 1 << 24;
const SAMPLED_ROWS_RECORD: usize = 4;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Cycles on this thread whose target rows the device kernels decided.
    #[doc(hidden)]
    pub static TEST_SAMPLED_ROWS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// Batched multi-lane `mlx_dflash2_sampled_rows_batched` dispatches on this thread.
    #[doc(hidden)]
    pub static TEST_SAMPLED_ROWS_BATCHED_DISPATCHES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// Batched multi-lane `submit_dense_sampled_lanes_batched` dispatches on this thread.
    #[doc(hidden)]
    pub static TEST_DENSE_SAMPLED_BATCHED_DISPATCHES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Whether the device rows take a turn with these parameters: sampled, no
/// penalty, `top_k` in `0..=SAMPLED_ROWS_MAX_TOP_K` (`0` disables top-k and
/// runs the full-vocabulary kernels), mlx-node's filter order, a GPU that
/// launches the kernels.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn sampled_rows_take(p: &ChatParams) -> bool {
    sampled_rows_take_inner(p)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sampled_rows_take(p: &ChatParams) -> bool {
    sampled_rows_take_inner(p)
}

fn sampled_rows_take_inner(p: &ChatParams) -> bool {
    let config = p.sampling_config.unwrap_or_default();
    !sampling::is_greedy_temperature(config.temperature.unwrap_or(1.0))
        && p.repetition_penalty == 1.0
        && p.presence_penalty == 0.0
        && p.frequency_penalty == 0.0
        && (0..=SAMPLED_ROWS_MAX_TOP_K).contains(&config.top_k.unwrap_or(0))
        && sampling::default_filter_order()
        && unsafe { mlx_sys::mlx_dflash2_sampled_rows_supported() }
}

/// A cycle's target rows, queued on the device: one record per verify row
/// and the cycle's acceptance coins.
mod sampled_rows_vis {
    use super::*;

    pub struct SampledRows {
        pub(super) records: MxArray,
        pub(super) coins: Vec<f64>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use sampled_rows_vis::SampledRows;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use sampled_rows_vis::SampledRows;

/// Un-sliced multi-lane result from [`submit_sampled_rows_batched_group`]:
/// holds ONE `[total_rows, 4]` F32 GPU records tensor so the caller can eval
/// and D2H-read all `L` lanes in ONE `to_float32()` transfer instead of `L`.
pub(crate) struct BatchedSampledRows {
    records: MxArray,
    lane_rows: Vec<usize>,
    lane_coins: Vec<Vec<f64>>,
}

impl BatchedSampledRows {
    pub(crate) fn records(&self) -> &MxArray {
        &self.records
    }

    #[cfg(feature = "test-hooks")]
    pub(crate) fn into_parts(self) -> (MxArray, Vec<usize>, Vec<Vec<f64>>) {
        (self.records, self.lane_rows, self.lane_coins)
    }

    /// Perform ONE batched D2H `to_float32()` transfer for all lanes in this
    /// wave so per-lane acceptance runs purely on host memory.
    pub(crate) fn read_host(self) -> Result<BatchedSampledRowsHost> {
        let records = self.records.to_float32()?.as_ref().to_vec();
        let total_rows: usize = self.lane_rows.iter().sum();
        if records.len() != total_rows * SAMPLED_ROWS_RECORD {
            return Err(Error::from_reason(
                "batched sampled DFlash2 records length mismatch",
            ));
        }
        let mut lane_offsets = Vec::with_capacity(self.lane_rows.len());
        let mut offset = 0usize;
        for &rows in &self.lane_rows {
            let start = offset * SAMPLED_ROWS_RECORD;
            let end = (offset + rows) * SAMPLED_ROWS_RECORD;
            lane_offsets.push((start, end));
            offset += rows;
        }
        Ok(BatchedSampledRowsHost {
            records,
            lane_offsets,
            lane_coins: self.lane_coins,
        })
    }
}

/// Host-resident records from a single batched `to_float32()` readback.
pub(crate) struct BatchedSampledRowsHost {
    records: Vec<f32>,
    lane_offsets: Vec<(usize, usize)>,
    lane_coins: Vec<Vec<f64>>,
}

impl BatchedSampledRowsHost {
    pub(crate) fn accept_lane(
        &self,
        lane_idx: usize,
        proposal: &mut DsparkProposal,
        cut: Option<&ThinkingCut>,
    ) -> Result<(usize, u32)> {
        let &(start, end) = self
            .lane_offsets
            .get(lane_idx)
            .ok_or_else(|| Error::from_reason("batched sampled rows lane index out of bounds"))?;
        let coins = self
            .lane_coins
            .get(lane_idx)
            .ok_or_else(|| Error::from_reason("batched sampled rows coins index out of bounds"))?;
        accept_sampled_rows_records(&self.records[start..end], coins, proposal, cut)
    }
}

/// Extracts `(draft_ids, candidate_ids, candidate_probs)` for a proposal if it
/// fits the `mlx_dflash2_sampled_rows` contract.
/// - `Ok(None)`: proposal is ineligible (caller must fall back).
/// - `Ok(Some(None))`: eligible with `draft_len == 0` (bonus row only).
/// - `Ok(Some(Some(...)))`: eligible with `draft_len > 0`.
fn extract_sampled_rows_drafts(
    proposal: &DsparkProposal,
    draft_len: usize,
    vocab: i64,
) -> Result<Option<Option<(MxArray, MxArray, MxArray)>>> {
    if draft_len == 0 {
        return Ok(Some(None));
    }
    if let Some(sparse) = proposal.device_draft_sparse.as_ref() {
        if sparse.vocab_size != vocab as usize
            || sparse.ids.ndim()? != 2
            || sparse.probs.ndim()? != 2
            || sparse.ids.shape_at(0)? != draft_len as i64
            || sparse.probs.shape_at(0)? != draft_len as i64
            || sparse.ids.shape_at(1)? == 0
            || sparse.ids.shape_at(1)? != sparse.probs.shape_at(1)?
            || sparse.ids.shape_at(1)? > SAMPLED_ROWS_MAX_CANDIDATES as i64
        {
            return Ok(None);
        }
        let draft_ids_arr = match proposal.device_draft_ids.as_ref() {
            Some(ids) => {
                if ids.dtype()? == DType::Int32 {
                    ids.clone()
                } else {
                    ids.astype(DType::Int32)?
                }
            }
            None => {
                if proposal.draft_ids.len() != draft_len {
                    return Ok(None);
                }
                MxArray::from_int32(&proposal.draft_ids, &[draft_len as i64])?
            }
        };
        let sparse_ids = if sparse.ids.dtype()? == DType::Int32 {
            sparse.ids.clone()
        } else {
            sparse.ids.astype(DType::Int32)?
        };
        let sparse_probs = if sparse.probs.dtype()? == DType::Float32 {
            sparse.probs.clone()
        } else {
            sparse.probs.astype(DType::Float32)?
        };
        Ok(Some(Some((draft_ids_arr, sparse_ids, sparse_probs))))
    } else if proposal.device_draft_ids.is_none() && proposal.draft_sparse_dists.len() == draft_len
    {
        let width = proposal
            .draft_sparse_dists
            .iter()
            .map(|row| row.candidates().0.len())
            .max()
            .unwrap_or(0);
        if width == 0 || width > SAMPLED_ROWS_MAX_CANDIDATES {
            return Ok(None);
        }
        let mut candidate_ids = vec![-1i32; draft_len * width];
        let mut candidate_probs = vec![0f32; draft_len * width];
        for (row, sparse) in proposal.draft_sparse_dists.iter().enumerate() {
            let (ids, probs) = sparse.candidates();
            candidate_ids[row * width..row * width + ids.len()].copy_from_slice(ids);
            for (slot, &prob) in probs.iter().enumerate() {
                candidate_probs[row * width + slot] = prob as f32;
            }
        }
        let shape = [draft_len as i64, width as i64];
        Ok(Some(Some((
            MxArray::from_int32(&proposal.draft_ids, &[draft_len as i64])?,
            MxArray::from_int32(&candidate_ids, &shape)?,
            MxArray::from_float32(&candidate_probs, &shape)?,
        ))))
    } else {
        Ok(None)
    }
}

/// Queues the target rows of a sampled DFlash2 cycle (Splash
/// `Sampling::addSelection`, runtime/ops/Sampling.cpp, Apache-2.0): every
/// row's distribution under the turn's temperature, top_k, top_p and min_p,
/// each drafted row's draft token probabilities and its draw from the
/// residual, and the last row's draw from the target. `logits` holds the
/// `1 + L` rows of the cycle. One draw uniform per row and one coin per
/// drafted row come from `rng` before the dispatch, the same count each
/// cycle. `None`: the kernels do not take the cycle and `rng` is untouched.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn submit_sampled_rows(
    logits: &MxArray,
    proposal: &DsparkProposal,
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
) -> Result<Option<SampledRows>> {
    submit_sampled_rows_impl(logits, proposal, p, rng)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(private_interfaces)]
pub fn submit_sampled_rows(
    logits: &MxArray,
    proposal: &DsparkProposal,
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
) -> Result<Option<SampledRows>> {
    submit_sampled_rows_impl(logits, proposal, p, rng)
}

fn submit_sampled_rows_impl(
    logits: &MxArray,
    proposal: &DsparkProposal,
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
) -> Result<Option<SampledRows>> {
    use rand::RngExt;
    if !sampled_rows_take(p) {
        return Ok(None);
    }
    let draft_len = proposal.draft_len()?;
    let rows = draft_len + 1;
    let ndim = logits.ndim()?;
    let vocab = if ndim == 0 {
        0
    } else {
        logits.shape_at(ndim - 1)?
    };
    if vocab == 0 || logits.size()? != rows as u64 * vocab as u64 {
        return Err(Error::from_reason(
            "speculative verifier logits do not match proposal width",
        ));
    }
    if vocab > SAMPLED_ROWS_MAX_VOCAB || rows > 64 {
        return Ok(None);
    }
    let Some(drafts) = extract_sampled_rows_drafts(proposal, draft_len, vocab)? else {
        return Ok(None);
    };
    let config = p.sampling_config.unwrap_or_default();
    let draws: Vec<f32> = (0..rows).map(|_| rng.random::<f32>()).collect();
    let coins: Vec<f64> = (0..draft_len).map(|_| rng.random::<f64>()).collect();
    let logits_2d = logits.reshape(&[rows as i64, vocab])?;
    let logits = if (crate::accelerator::metal_ops_available()
        || crate::accelerator::cuda_ops_available())
        && logits_2d.dtype()? == DType::BFloat16
    {
        logits_2d
    } else {
        logits_2d.astype(DType::Float32)?
    };
    let uniforms = MxArray::from_float32(&draws, &[rows as i64])?;
    let null = std::ptr::null_mut();
    let (ids, candidates, probabilities) = match &drafts {
        Some((ids, candidates, probabilities)) => {
            (ids.handle.0, candidates.handle.0, probabilities.handle.0)
        }
        None => (null, null, null),
    };
    let mut output = std::ptr::null_mut();
    let taken = unsafe {
        mlx_sys::mlx_dflash2_sampled_rows(
            logits.handle.0,
            uniforms.handle.0,
            ids,
            candidates,
            probabilities,
            config.temperature.unwrap_or(1.0) as f32,
            config.top_k.unwrap_or(0),
            config.top_p.unwrap_or(1.0) as f32,
            config.min_p.unwrap_or(0.0) as f32,
            &mut output,
        )
    };
    if taken != 1 {
        return Err(Error::from_reason(
            "sampled DFlash2 rows: the device kernels refused a checked cycle",
        ));
    }
    let records = MxArray::from_handle(output, "dflash2_sampled_rows")?;
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_SAMPLED_ROWS.with(|c| c.set(c.get() + 1));
    Ok(Some(SampledRows { records, coins }))
}

/// Queues `L >= 2` homogeneous sampled-rows lanes in ONE Metal/CUDA
/// `mlx_dflash2_sampled_rows_batched` dispatch over the un-sliced
/// `[total_rows, V]` logits using `DFLASH2_ROWS_BONUS_SENTINEL` (`draft_ids = -1`
/// on each lane's interleaved bonus row), then slices the `[total_rows, 4]`
/// records back per lane.
///
/// Validates every lane before invoking `draw_lane_rng`, so returning
/// `Ok(None)` leaves every lane's RNG untouched and allows the caller to fall
/// back cleanly to the per-lane loop.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn submit_sampled_rows_batched(
    logits: &MxArray,
    proposals: &[&DsparkProposal],
    expected_rows: &[usize],
    p: &ChatParams,
    draw_lane_rng: impl FnMut(usize, usize, usize) -> Result<(Vec<f32>, Vec<f64>)>,
) -> Result<Option<Vec<SampledRows>>> {
    let Some(batched) =
        submit_sampled_rows_batched_core(logits, proposals, expected_rows, p, draw_lane_rng)?
    else {
        return Ok(None);
    };
    let (batched_records, lane_rows, lane_coins) = batched.into_parts();
    let mut out = Vec::with_capacity(lane_rows.len());
    let mut offset = 0i64;
    for (exp_rows, coins) in lane_rows.into_iter().zip(lane_coins) {
        let end = offset + exp_rows as i64;
        let records = batched_records.slice_axis(0, offset, end)?;
        out.push(SampledRows { records, coins });
        offset = end;
    }
    Ok(Some(out))
}

/// Same as `submit_sampled_rows_batched`, but returns the un-sliced
/// [`BatchedSampledRows`] handle so the scheduler can eval and D2H-read all
/// lanes in ONE `to_float32()` transfer without per-lane `slice_axis` views.
pub(crate) fn submit_sampled_rows_batched_group(
    logits: &MxArray,
    proposals: &[&DsparkProposal],
    expected_rows: &[usize],
    p: &ChatParams,
    draw_lane_rng: impl FnMut(usize, usize, usize) -> Result<(Vec<f32>, Vec<f64>)>,
) -> Result<Option<BatchedSampledRows>> {
    submit_sampled_rows_batched_core(logits, proposals, expected_rows, p, draw_lane_rng)
}

fn submit_sampled_rows_batched_core(
    logits: &MxArray,
    proposals: &[&DsparkProposal],
    expected_rows: &[usize],
    p: &ChatParams,
    mut draw_lane_rng: impl FnMut(usize, usize, usize) -> Result<(Vec<f32>, Vec<f64>)>,
) -> Result<Option<BatchedSampledRows>> {
    if proposals.len() < 2
        || proposals.len() != expected_rows.len()
        || !sampled_rows_take(p)
        || !(crate::accelerator::metal_ops_available() || crate::accelerator::cuda_ops_available())
    {
        return Ok(None);
    }
    let total_rows: usize = expected_rows.iter().sum();
    let ndim = logits.ndim()?;
    let vocab = if ndim == 0 {
        0
    } else {
        logits.shape_at(ndim - 1)?
    };
    if vocab == 0
        || vocab > SAMPLED_ROWS_MAX_VOCAB
        || total_rows == 0
        || total_rows > 64
        || logits.size()? != total_rows as u64 * vocab as u64
    {
        return Ok(None);
    }

    let mut lane_draft_lens = Vec::with_capacity(proposals.len());
    let mut lane_drafts = Vec::with_capacity(proposals.len());
    let mut max_c = 0usize;
    for (&proposal, &exp_rows) in proposals.iter().zip(expected_rows) {
        let draft_len = proposal.draft_len()?;
        if draft_len + 1 != exp_rows {
            return Ok(None);
        }
        let Some(drafts) = extract_sampled_rows_drafts(proposal, draft_len, vocab)? else {
            return Ok(None);
        };
        if let Some((_, ref cand_ids, _)) = drafts {
            max_c = max_c.max(cand_ids.shape_at(1)? as usize);
        }
        lane_draft_lens.push(draft_len);
        lane_drafts.push(drafts);
    }

    let logits_2d = logits.reshape(&[total_rows as i64, vocab])?;
    let logits_arg = if logits_2d.dtype()? == DType::BFloat16 {
        logits_2d
    } else {
        logits_2d.astype(DType::Float32)?
    };

    // Draw uniforms & coins only after all validation succeeded so `Ok(None)`
    // leaves every lane's RNG untouched.
    let mut all_draws = Vec::with_capacity(total_rows);
    let mut lane_coins = Vec::with_capacity(proposals.len());
    for (idx, (&exp_rows, &draft_len)) in expected_rows.iter().zip(&lane_draft_lens).enumerate() {
        let (draws, coins) = draw_lane_rng(idx, exp_rows, draft_len)?;
        debug_assert_eq!(draws.len(), exp_rows);
        debug_assert_eq!(coins.len(), draft_len);
        all_draws.extend_from_slice(&draws);
        lane_coins.push(coins);
    }

    // Pack uniforms + bonus sentinel arrays into ONE H2D upload (replacing 3
    // separate host uploads + 1 GPU `zeros` kernel launch).
    let (uniforms, combined_drafts) = if max_c == 0 {
        (
            MxArray::from_float32(&all_draws, &[total_rows as i64])?,
            None,
        )
    } else {
        let bonus_cids_host = vec![-1i32; max_c];
        let bonus_cprobs_host = vec![0.0f32; max_c];
        let est_words = ((total_rows + 3) & !3) + 4 + (((max_c + 3) & !3) * 2);
        let mut pack = PackedU32Builder::with_capacity(est_words, 4);
        pack.push_f32(&all_draws, &[total_rows as i64])?;
        pack.push_i32(&[-1i32], &[1])?;
        pack.push_i32(&bonus_cids_host, &[1, max_c as i64])?;
        pack.push_f32(&bonus_cprobs_host, &[1, max_c as i64])?;
        let [uniforms, bonus_id, bonus_cids, bonus_cprobs]: [MxArray; 4] =
            pack.finish()?.try_into().map_err(|_| {
                Error::from_reason("submit_sampled_rows_batched: packed view count mismatch")
            })?;

        let mut id_parts = Vec::with_capacity(proposals.len() * 2);
        let mut cid_parts = Vec::with_capacity(proposals.len() * 2);
        let mut cprob_parts = Vec::with_capacity(proposals.len() * 2);
        for (drafts, &draft_len) in lane_drafts.into_iter().zip(&lane_draft_lens) {
            if let Some((ids, cids, cprobs)) = drafts {
                let width = cids.shape_at(1)? as usize;
                let (cids_full, cprobs_full) = if width == max_c {
                    (cids, cprobs)
                } else {
                    let pad = max_c - width;
                    let pad_ids = MxArray::from_int32(
                        &vec![-1i32; draft_len * pad],
                        &[draft_len as i64, pad as i64],
                    )?;
                    let pad_probs =
                        MxArray::zeros(&[draft_len as i64, pad as i64], Some(DType::Float32))?;
                    (
                        MxArray::concatenate(&cids, &pad_ids, 1)?,
                        MxArray::concatenate(&cprobs, &pad_probs, 1)?,
                    )
                };
                id_parts.push(ids);
                id_parts.push(bonus_id.clone());
                cid_parts.push(cids_full);
                cid_parts.push(bonus_cids.clone());
                cprob_parts.push(cprobs_full);
                cprob_parts.push(bonus_cprobs.clone());
            } else {
                id_parts.push(bonus_id.clone());
                cid_parts.push(bonus_cids.clone());
                cprob_parts.push(bonus_cprobs.clone());
            }
        }
        let all_ids = MxArray::concatenate_many(id_parts.iter().collect(), Some(0))?;
        let all_cids = MxArray::concatenate_many(cid_parts.iter().collect(), Some(0))?;
        let all_cprobs = MxArray::concatenate_many(cprob_parts.iter().collect(), Some(0))?;
        (uniforms, Some((all_ids, all_cids, all_cprobs)))
    };

    let config = p.sampling_config.unwrap_or_default();
    let null = std::ptr::null_mut();
    let (ids, candidates, probabilities) = match &combined_drafts {
        Some((ids, candidates, probabilities)) => {
            (ids.handle.0, candidates.handle.0, probabilities.handle.0)
        }
        None => (null, null, null),
    };
    let mut output = std::ptr::null_mut();
    let taken = unsafe {
        mlx_sys::mlx_dflash2_sampled_rows_batched(
            logits_arg.handle.0,
            uniforms.handle.0,
            ids,
            candidates,
            probabilities,
            config.temperature.unwrap_or(1.0) as f32,
            config.top_k.unwrap_or(0),
            config.top_p.unwrap_or(1.0) as f32,
            config.min_p.unwrap_or(0.0) as f32,
            &mut output,
        )
    };
    if taken != 1 {
        return Err(Error::from_reason(
            "batched sampled DFlash2 rows: the device kernels refused a checked wave",
        ));
    }
    let batched_records = MxArray::from_handle(output, "dflash2_sampled_rows_batched")?;
    #[cfg(any(test, feature = "test-hooks"))]
    {
        TEST_SAMPLED_ROWS.with(|c| c.set(c.get() + proposals.len()));
        TEST_SAMPLED_ROWS_BATCHED_DISPATCHES.with(|c| c.set(c.get() + 1));
    }
    Ok(Some(BatchedSampledRows {
        records: batched_records,
        lane_rows: expected_rows.to_vec(),
        lane_coins,
    }))
}

impl SampledRows {
    /// The lazy records, for a caller that forces several cycles at once.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn records(&self) -> &MxArray {
        &self.records
    }

    /// The lazy records, for a caller that forces several cycles at once.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn records(&self) -> &MxArray {
        &self.records
    }

    /// The cycle's accepted draft count and boundary token, by the
    /// acceptance law of [`accept_dspark_proposal`]: draft `d_i` stays while
    /// its coin is below `min(1, p_i(d_i) / q_i(d_i))`; the first refused row
    /// emits its residual draw, a fully accepted block the last row's draw.
    /// `cut` decides its rows with no coin. Reads the records, which forces
    /// them and the verify graph when the caller has not.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn accept(
        self,
        proposal: &mut DsparkProposal,
        cut: Option<&ThinkingCut>,
    ) -> Result<(usize, u32)> {
        self.accept_inner(proposal, cut)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn accept(
        self,
        proposal: &mut DsparkProposal,
        cut: Option<&ThinkingCut>,
    ) -> Result<(usize, u32)> {
        self.accept_inner(proposal, cut)
    }

    fn accept_inner(
        self,
        proposal: &mut DsparkProposal,
        cut: Option<&ThinkingCut>,
    ) -> Result<(usize, u32)> {
        let records = self.records.to_float32()?;
        accept_sampled_rows_records(records.as_ref(), &self.coins, proposal, cut)
    }
}

/// Evaluate the sampled-rows acceptance law directly against a pre-read host
/// `[rows * 4]` F32 slice so a batched wave can do ONE D2H `to_float32()`
/// transfer for all lanes instead of `B` per-lane transfers.
pub(crate) fn accept_sampled_rows_records(
    records: &[f32],
    coins: &[f64],
    proposal: &mut DsparkProposal,
    cut: Option<&ThinkingCut>,
) -> Result<(usize, u32)> {
    proposal.device_draft_sparse = None;
    proposal.materialize_draft_ids_only()?;
    let draft_len = proposal.draft_ids.len();
    if coins.len() != draft_len || records.len() != (draft_len + 1) * SAMPLED_ROWS_RECORD {
        return Err(Error::from_reason(
            "sampled DFlash2 rows do not match the proposal",
        ));
    }
    let forced = cut_targets(cut, &proposal.draft_ids);
    let forced_at = |row: usize| forced.as_ref().and_then(|f| f.at(row));
    let drawn = |row: usize| {
        let token = records[row * SAMPLED_ROWS_RECORD + 2];
        if token >= 0.0 {
            Ok(token as u32)
        } else {
            Err(Error::from_reason(
                "speculative target distribution has no positive probability mass",
            ))
        }
    };
    for row in 0..draft_len {
        if let Some(token) = forced_at(row) {
            if proposal.draft_ids[row] == token as i32 {
                continue;
            }
            return Ok((row, token));
        }
        let target = f64::from(records[row * SAMPLED_ROWS_RECORD]);
        let draft = f64::from(records[row * SAMPLED_ROWS_RECORD + 1]);
        if coins[row] < sampling::acceptance_probability_from_probs(target, draft) {
            continue;
        }
        return Ok((row, drawn(row)?));
    }
    match forced_at(draft_len) {
        Some(token) => Ok((draft_len, token)),
        None => Ok((draft_len, drawn(draft_len)?)),
    }
}

/// Lazy greedy acceptance for one lane: either a single batched argmax (when
/// penalties are no-op) or per-row penalized argmaxes, with zero eval calls
/// inside the builder so a multi-lane wave can force every lane in one eval.
mod greedy_lane_vis {
    use super::*;

    pub struct GreedyLane {
        pub(super) decisions: GreedyLaneDecisions,
        pub(super) draft_len: usize,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use greedy_lane_vis::GreedyLane;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use greedy_lane_vis::GreedyLane;

enum GreedyLaneDecisions {
    Batched(MxArray),
    PerRow(Vec<MxArray>),
}

/// Queue lazy greedy acceptance for one verify slice `logits` of shape
/// `[1, 1 + L, vocab]` without forcing evaluation. Supports both unpenalized
/// and penalized greedy turns (using deterministic prefix `hist + drafts[..i]`).
#[cfg(not(feature = "test-hooks"))]
#[allow(dead_code)]
pub(crate) fn submit_greedy_lane(
    logits: &MxArray,
    proposal: &DsparkProposal,
    hist: &[u32],
    p: &ChatParams,
) -> Result<GreedyLane> {
    submit_greedy_lane_impl(logits, proposal, hist, 0, p)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn submit_greedy_lane(
    logits: &MxArray,
    proposal: &DsparkProposal,
    hist: &[u32],
    p: &ChatParams,
) -> Result<GreedyLane> {
    submit_greedy_lane_impl(logits, proposal, hist, 0, p)
}

pub(crate) fn submit_greedy_lane_with_prompt_len(
    logits: &MxArray,
    proposal: &DsparkProposal,
    hist: &[u32],
    prompt_len: usize,
    p: &ChatParams,
) -> Result<GreedyLane> {
    submit_greedy_lane_impl(logits, proposal, hist, prompt_len, p)
}

fn submit_greedy_lane_impl(
    logits: &MxArray,
    proposal: &DsparkProposal,
    hist: &[u32],
    prompt_len: usize,
    p: &ChatParams,
) -> Result<GreedyLane> {
    let draft_len = proposal.draft_len()?;
    if logits.ndim()? != 3
        || logits.shape_at(0)? != 1
        || logits.shape_at(1)? != (draft_len + 1) as i64
    {
        return Err(Error::from_reason(
            "speculative verifier logits do not match proposal width",
        ));
    }
    let penalties_no_op =
        p.repetition_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0;
    if penalties_no_op {
        let argmax = logits.argmax(-1, None)?;
        Ok(GreedyLane {
            decisions: GreedyLaneDecisions::Batched(argmax),
            draft_len,
        })
    } else {
        if proposal.device_draft_ids.is_some() {
            return Err(Error::from_reason(
                "penalized greedy lane requires materialized host draft ids",
            ));
        }
        if proposal.draft_ids.len() != draft_len {
            return Err(Error::from_reason(
                "speculative proposal draft_ids length mismatch",
            ));
        }
        let vocab = logits.shape_at(2)?;
        let mut prefix = hist.to_vec();
        let mut decisions = Vec::with_capacity(draft_len + 1);
        for i in 0..=draft_len {
            let row = logits
                .slice(&[0, i as i64, 0], &[1, i as i64 + 1, vocab])?
                .squeeze(Some(&[0, 1]))?;
            decisions.push(
                apply_all_penalties_with_prompt_len(row, &prefix, prompt_len, p)?
                    .argmax(0, None)?,
            );
            if let Some(&draft) = proposal.draft_ids.get(i) {
                prefix.push(draft as u32);
            }
        }
        Ok(GreedyLane {
            decisions: GreedyLaneDecisions::PerRow(decisions),
            draft_len,
        })
    }
}

impl GreedyLane {
    /// Push every lazy root owned by this lane onto `out` for a shared eval.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn push_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.push_eval_arrays_inner(out);
    }

    /// Push every lazy root owned by this lane onto `out` for a shared eval.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn push_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.push_eval_arrays_inner(out);
    }

    fn push_eval_arrays_inner<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        match &self.decisions {
            GreedyLaneDecisions::Batched(argmax) => out.push(argmax),
            GreedyLaneDecisions::PerRow(rows) => out.extend(rows.iter()),
        }
    }

    /// Read `(k, boundary)` on CPU after the caller has evaluated
    /// [`Self::push_eval_arrays`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn accept(
        self,
        proposal: &mut DsparkProposal,
        cut: Option<&ThinkingCut>,
    ) -> Result<(usize, u32)> {
        self.accept_inner(proposal, cut)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn accept(
        self,
        proposal: &mut DsparkProposal,
        cut: Option<&ThinkingCut>,
    ) -> Result<(usize, u32)> {
        self.accept_inner(proposal, cut)
    }

    fn accept_inner(
        self,
        proposal: &mut DsparkProposal,
        cut: Option<&ThinkingCut>,
    ) -> Result<(usize, u32)> {
        proposal.materialize_draft_ids_only()?;
        if proposal.draft_ids.len() != self.draft_len {
            return Err(Error::from_reason(
                "greedy lane proposal width changed after submit",
            ));
        }
        let forced = cut_targets(cut, &proposal.draft_ids);
        for i in 0..=self.draft_len {
            let target = match forced.as_ref().and_then(|f| f.at(i)) {
                Some(token) => token as i32,
                None => match &self.decisions {
                    GreedyLaneDecisions::Batched(argmax) => argmax.item_at_int32(i)?,
                    GreedyLaneDecisions::PerRow(rows) => rows[i].item_at_int32(0)?,
                },
            };
            if proposal.draft_ids.get(i) != Some(&target) {
                return Ok((i, target as u32));
            }
        }
        unreachable!("the bonus row has no corresponding draft")
    }
}

/// Scatter a single host sparse proposal distribution into a 1D `[vocab]` f32
/// dense row on device without padding wrap-around.
fn scatter_sparse_row(sparse: &sampling::SparseDistribution, vocab: i64) -> Result<MxArray> {
    let (token_ids, probs) = sparse.candidates();
    if token_ids.len() != probs.len() {
        return Err(Error::from_reason(
            "sparse proposal token/probability length mismatch",
        ));
    }
    if token_ids.is_empty() {
        return MxArray::zeros(&[vocab], Some(DType::Float32));
    }
    if token_ids.iter().any(|&id| id < 0 || i64::from(id) >= vocab) {
        return Err(Error::from_reason(
            "sparse proposal token id out of bounds for verifier vocab",
        ));
    }
    let ids = MxArray::from_int32(token_ids, &[token_ids.len() as i64])?;
    let values: Vec<f32> = probs.iter().map(|&p| p as f32).collect();
    let values = MxArray::from_float32(&values, &[values.len() as i64])?;
    MxArray::zeros(&[vocab], Some(DType::Float32))?.put_along_axis(&ids, &values, 0)
}

/// Lazy device-graph stochastic acceptance for one lane: produces `(accepted,
/// boundary)` on device with zero eval calls inside the builder so a multi-lane
/// wave can evaluate every lane together in one GPU sync.
mod dense_sampled_lane_vis {
    use super::*;

    pub struct DenseSampledLane {
        pub(super) accepted: MxArray,
        pub(super) boundary: MxArray,
        /// Kept only when every row is forced by a [`ThinkingCut`] so the shared
        /// eval still materializes the verify graph and its lazy KV writes.
        pub force_logits: Option<MxArray>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use dense_sampled_lane_vis::DenseSampledLane;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use dense_sampled_lane_vis::DenseSampledLane;

/// Queue lazy stochastic acceptance for one verify slice `logits` of shape
/// `[1, 1 + L, vocab]` without forcing evaluation.
///
/// Supports dense `proposal.draft_dists`, host sparse `proposal.draft_sparse_dists`,
/// device sparse `proposal.device_draft_sparse`, zero-draft AR rows (`L == 0`),
/// active repetition/presence/frequency penalties (`hist + drafts[..i]`), and
/// optional [`ThinkingCut`] forced tokens.
///
/// Mirrors [`accept_device_sampled`]: acceptance coins and residual/bonus draw
/// keys are drawn from `rng` before building the device graph; no GPU sync
/// occurs until the caller evaluates [`DenseSampledLane::push_eval_arrays`].
#[cfg(not(feature = "test-hooks"))]
#[allow(dead_code)]
pub(crate) fn submit_dense_sampled_lane(
    logits: &MxArray,
    proposal: &DsparkProposal,
    hist: &[u32],
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
    cut: Option<&ThinkingCut>,
) -> Result<DenseSampledLane> {
    submit_dense_sampled_lane_impl(logits, proposal, hist, 0, p, rng, cut)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn submit_dense_sampled_lane(
    logits: &MxArray,
    proposal: &DsparkProposal,
    hist: &[u32],
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
    cut: Option<&ThinkingCut>,
) -> Result<DenseSampledLane> {
    submit_dense_sampled_lane_impl(logits, proposal, hist, 0, p, rng, cut)
}

pub(crate) fn submit_dense_sampled_lane_with_prompt_len(
    logits: &MxArray,
    proposal: &DsparkProposal,
    hist: &[u32],
    prompt_len: usize,
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
    cut: Option<&ThinkingCut>,
) -> Result<DenseSampledLane> {
    submit_dense_sampled_lane_impl(logits, proposal, hist, prompt_len, p, rng, cut)
}

fn submit_dense_sampled_lane_impl(
    logits: &MxArray,
    proposal: &DsparkProposal,
    hist: &[u32],
    prompt_len: usize,
    p: &ChatParams,
    rng: &mut dyn rand::Rng,
    cut: Option<&ThinkingCut>,
) -> Result<DenseSampledLane> {
    use rand::RngExt;
    let draft_len = proposal.draft_len()?;
    let temperature = p.sampling_config.and_then(|c| c.temperature).unwrap_or(1.0);
    if sampling::is_greedy_temperature(temperature) {
        return Err(Error::from_reason(
            "dense sampled lane requires a non-greedy temperature",
        ));
    }
    if logits.ndim()? != 3
        || logits.shape_at(0)? != 1
        || logits.shape_at(1)? != (draft_len + 1) as i64
    {
        return Err(Error::from_reason(
            "speculative verifier logits do not match proposal width",
        ));
    }
    let vocab = logits.shape_at(2)?;
    if vocab <= 0 {
        return Err(Error::from_reason(
            "speculative verifier logits have empty vocabulary",
        ));
    }
    let penalties_no_op =
        p.repetition_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0;
    let cut_active = cut.is_some_and(|c| c.touches(draft_len));
    let has_device_draft_source = draft_len == 0
        || proposal.device_draft_sparse.is_some()
        || (proposal.draft_dists.len() == draft_len && proposal.draft_sparse_dists.is_empty());
    if proposal.device_draft_ids.is_some()
        && (!has_device_draft_source || !penalties_no_op || cut_active)
    {
        return Err(Error::from_reason(
            "unmaterialized device proposal requires unpenalized uncut device sparse or dense draft distributions",
        ));
    }
    let forced = if cut_active {
        cut_targets(cut, &proposal.draft_ids)
    } else {
        None
    };
    let forced_at = |row: usize| forced.as_ref().and_then(|f| f.at(row));

    if draft_len == 0 {
        #[cfg(any(test, feature = "test-hooks"))]
        TEST_SAMPLED_ACCEPTS.with(|c| c.set((c.get().0 + 1, c.get().1)));
        let accepted = MxArray::from_int32(&[0], &[1])?;
        if let Some(token) = forced_at(0) {
            return Ok(DenseSampledLane {
                accepted,
                boundary: MxArray::from_int32(&[token as i32], &[1])?,
                force_logits: Some(logits.clone()),
            });
        }
        let row = logits
            .slice(&[0, 0, 0], &[1, 1, vocab])?
            .squeeze(Some(&[0, 1]))?;
        let penalized = if penalties_no_op {
            row
        } else {
            apply_all_penalties_with_prompt_len(row, hist, prompt_len, p)?
        };
        let dist = sampling::sampling_distribution(&penalized, p.sampling_config)?
            .astype(DType::Float32)?;
        let boundary = sampling::sample_dense_distribution_array(&dist, rng)?.reshape(&[1])?;
        return Ok(DenseSampledLane {
            accepted,
            boundary,
            force_logits: None,
        });
    }

    enum DraftDistSource<'a> {
        Dense(Option<&'a MxArray>, &'a [MxArray]),
        HostSparse(&'a [sampling::SparseDistribution]),
        DeviceSparse(
            Option<&'a MxArray>,
            &'a crate::engine::backend::DeviceSparseRows,
        ),
    }

    let len = draft_len as i64;
    let dist_source = if let Some(sparse) = proposal.device_draft_sparse.as_ref() {
        if sparse.ids.ndim()? != 2
            || sparse.probs.ndim()? != 2
            || sparse.ids.shape_at(0)? != len
            || sparse.probs.shape_at(0)? != len
            || sparse.ids.shape_at(1)? == 0
            || sparse.ids.shape_at(1)? != sparse.probs.shape_at(1)?
            || sparse.vocab_size != vocab as usize
        {
            return Err(Error::from_reason(
                "speculative verifier logits do not match device sparse proposal",
            ));
        }
        if proposal.device_draft_ids.is_none() {
            if proposal.draft_ids.len() != draft_len {
                return Err(Error::from_reason(
                    "speculative proposal draft_ids length mismatch",
                ));
            }
            for &id in &proposal.draft_ids {
                if id < 0 || i64::from(id) >= vocab {
                    return Err(Error::from_reason(format!(
                        "speculative draft_id {id} out of bounds for vocab {vocab}"
                    )));
                }
            }
        }
        DraftDistSource::DeviceSparse(proposal.device_draft_ids.as_ref(), sparse)
    } else {
        let has_dense = proposal.draft_dists.len() == draft_len;
        let has_sparse = proposal.draft_sparse_dists.len() == draft_len;
        if has_dense == has_sparse {
            return Err(Error::from_reason(format!(
                "DSpark sampled accept requires exactly one dense or sparse proposal \
                 distribution per drafted token (got {} dense, {} sparse for {} drafts)",
                proposal.draft_dists.len(),
                proposal.draft_sparse_dists.len(),
                draft_len
            )));
        }
        if proposal.device_draft_ids.is_none() {
            if proposal.draft_ids.len() != draft_len {
                return Err(Error::from_reason(
                    "speculative proposal draft_ids length mismatch",
                ));
            }
            for &id in &proposal.draft_ids {
                if id < 0 || i64::from(id) >= vocab {
                    return Err(Error::from_reason(format!(
                        "speculative draft_id {id} out of bounds for vocab {vocab}"
                    )));
                }
            }
        }
        if has_dense {
            for d in &proposal.draft_dists {
                if d.ndim()? != 1 || d.shape_at(0)? != vocab {
                    return Err(Error::from_reason(
                        "speculative dense draft distribution shape mismatch",
                    ));
                }
            }
            DraftDistSource::Dense(proposal.device_draft_ids.as_ref(), &proposal.draft_dists)
        } else {
            for s in &proposal.draft_sparse_dists {
                let (ids, probs) = s.candidates();
                if ids.len() != probs.len()
                    || ids.iter().any(|&id| id < 0 || i64::from(id) >= vocab)
                {
                    return Err(Error::from_reason(
                        "speculative sparse draft distribution vocab mismatch",
                    ));
                }
            }
            DraftDistSource::HostSparse(&proposal.draft_sparse_dists)
        }
    };

    #[cfg(any(test, feature = "test-hooks"))]
    TEST_SAMPLED_ACCEPTS.with(|c| c.set((c.get().0 + 1, c.get().1)));

    let any_unforced_draft = (0..draft_len).any(|i| forced_at(i).is_none());
    let any_forced_draft = (0..draft_len).any(|i| forced_at(i).is_some());

    // Fast path when every draft row is forced by a thinking cut: acceptance
    // count is known on CPU without building target distributions for cut rows.
    if !any_unforced_draft {
        if let Some((k, tok)) = (0..draft_len).find_map(|i| {
            forced_at(i)
                .filter(|&tok| proposal.draft_ids[i] != tok as i32)
                .map(|tok| (i, tok))
        }) {
            return Ok(DenseSampledLane {
                accepted: MxArray::from_int32(&[k as i32], &[1])?,
                boundary: MxArray::from_int32(&[tok as i32], &[1])?,
                force_logits: Some(logits.clone()),
            });
        }
        let accepted = MxArray::from_int32(&[draft_len as i32], &[1])?;
        if let Some(tok) = forced_at(draft_len) {
            return Ok(DenseSampledLane {
                accepted,
                boundary: MxArray::from_int32(&[tok as i32], &[1])?,
                force_logits: Some(logits.clone()),
            });
        }
        let row = logits
            .slice(&[0, len, 0], &[1, len + 1, vocab])?
            .squeeze(Some(&[0, 1]))?;
        let penalized = if penalties_no_op {
            row
        } else {
            let mut hist_extended = hist.to_vec();
            hist_extended.extend(proposal.draft_ids.iter().map(|&d| d as u32));
            apply_all_penalties_with_prompt_len(row, &hist_extended, prompt_len, p)?
        };
        let dist = sampling::sampling_distribution(&penalized, p.sampling_config)?
            .astype(DType::Float32)?;
        let boundary = sampling::sample_dense_distribution_array(&dist, rng)?.reshape(&[1])?;
        return Ok(DenseSampledLane {
            accepted,
            boundary,
            force_logits: None,
        });
    }

    let target_row_dist = |row_idx: usize, history: &[u32]| -> Result<MxArray> {
        let row = logits
            .slice(&[0, row_idx as i64, 0], &[1, row_idx as i64 + 1, vocab])?
            .squeeze(Some(&[0, 1]))?;
        let penalized = if penalties_no_op {
            row
        } else {
            apply_all_penalties_with_prompt_len(row, history, prompt_len, p)?
        };
        sampling::sampling_distribution(&penalized, p.sampling_config)?.astype(DType::Float32)
    };

    let mut hist_extended: Vec<u32> = if penalties_no_op {
        Vec::new()
    } else {
        hist.to_vec()
    };

    if !any_forced_draft {
        // Common vectorized path: all draft rows are unforced.
        if penalties_no_op {
            // Unpenalized path: batch all `1 + L` (or `L` when bonus is forced)
            // rows into ONE `sampling_distribution([rows, V])` and ONE
            // `sample_dense_distribution_batch_array`, preserving exact RNG order.
            let bonus_forced = forced_at(draft_len);
            let num_draw_rows = if bonus_forced.is_some() {
                draft_len
            } else {
                draft_len + 1
            };
            let rows_2d = if bonus_forced.is_some() {
                logits
                    .slice(&[0, 0, 0], &[1, len, vocab])?
                    .squeeze(Some(&[0]))?
            } else {
                logits.squeeze(Some(&[0]))?
            };
            let all_targets = sampling::sampling_distribution(&rows_2d, p.sampling_config)?
                .astype(DType::Float32)?;
            let drafted = if bonus_forced.is_some() {
                all_targets.clone()
            } else {
                all_targets.slice_axis(0, 0, len)?
            };

            // Preserve exact RNG draw order: `coins[0..L]` then `seeds[0..num_draw_rows]`.
            let coins_host: Vec<f32> = (0..draft_len).map(|_| rng.random::<f32>()).collect();
            let mut key_words: Vec<u32> = Vec::with_capacity(num_draw_rows * 2);
            for _ in 0..num_draw_rows {
                let seed = rng.random::<u64>();
                key_words.push((seed >> 32) as u32);
                key_words.push(seed as u32);
            }
            let est_words = ((draft_len + 3) & !3) + ((num_draw_rows * 2 + 3) & !3) + 4;
            let mut pack = PackedU32Builder::with_capacity(est_words, 3);
            pack.push_f32(&coins_host, &[len])?;
            pack.push_u32(&key_words, &[num_draw_rows as i64, 2])?;
            pack.push_i32(&[1i32], &[1])?;
            let [coins_arr, keys_arr, sentinel_one]: [MxArray; 3] =
                pack.finish()?.try_into().map_err(|_| {
                    Error::from_reason("submit_dense_sampled_lane: packed view count mismatch")
                })?;

            let host_ids;
            let ids_arr: &MxArray = match dist_source {
                DraftDistSource::DeviceSparse(Some(ids), _)
                | DraftDistSource::Dense(Some(ids), _) => ids,
                DraftDistSource::DeviceSparse(None, _)
                | DraftDistSource::Dense(None, _)
                | DraftDistSource::HostSparse(_) => {
                    host_ids = MxArray::from_int32(&proposal.draft_ids, &[len])?;
                    &host_ids
                }
            };
            let column = ids_arr.reshape(&[len, 1])?;
            let p_draft = drafted.take_along_axis(&column, 1)?.reshape(&[len])?;
            let (q_draft, residual) = match dist_source {
                DraftDistSource::Dense(_, dists) => {
                    let q_f32: Vec<MxArray> = dists
                        .iter()
                        .map(|d| {
                            if d.dtype()? == DType::Float32 {
                                Ok(d.clone())
                            } else {
                                d.astype(DType::Float32)
                            }
                        })
                        .collect::<Result<_>>()?;
                    let q_stacked = MxArray::stack(q_f32.iter().collect(), Some(0))?;
                    let q_draft = q_stacked
                        .take_along_axis(&column, 1)?
                        .reshape(&[len])?
                        .clip(Some(0.0), None)?;
                    let residual = drafted.sub(&q_stacked)?.clip(Some(0.0), None)?;
                    (q_draft, residual)
                }
                DraftDistSource::DeviceSparse(_, sparse) => {
                    let sparse_ids = if sparse.ids.dtype()? == DType::Int32 {
                        sparse.ids.clone()
                    } else {
                        sparse.ids.astype(DType::Int32)?
                    };
                    let sparse_probs = if sparse.probs.dtype()? == DType::Float32 {
                        sparse.probs.clone()
                    } else {
                        sparse.probs.astype(DType::Float32)?
                    };
                    let q_draft = sparse_probs
                        .mul(&sparse_ids.equal(&column)?.astype(DType::Float32)?)?
                        .sum(Some(&[1]), None)?
                        .clip(Some(0.0), None)?;
                    let q_dense = MxArray::zeros(&[len, vocab], Some(DType::Float32))?
                        .put_along_axis(&sparse_ids, &sparse_probs, 1)?;
                    let residual = drafted.sub(&q_dense)?.clip(Some(0.0), None)?;
                    (q_draft, residual)
                }
                DraftDistSource::HostSparse(sparse_rows) => {
                    let q_host: Vec<f32> = sparse_rows
                        .iter()
                        .zip(&proposal.draft_ids)
                        .map(|(s, &d)| s.as_row().probability(d).max(0.0) as f32)
                        .collect();
                    let q_draft = MxArray::from_float32(&q_host, &[len])?;
                    let q_rows: Vec<MxArray> = sparse_rows
                        .iter()
                        .map(|s| scatter_sparse_row(s, vocab))
                        .collect::<Result<_>>()?;
                    let q_dense = MxArray::stack(q_rows.iter().collect(), Some(0))?;
                    let residual = drafted.sub(&q_dense)?.clip(Some(0.0), None)?;
                    (q_draft, residual)
                }
            };
            let total_keep = residual.sum(Some(&[1]), Some(true))?;
            let total_1d = total_keep.reshape(&[len])?;
            let valid = total_1d
                .isfinite()?
                .logical_and(&total_1d.greater(&MxArray::scalar_float(0.0)?)?)?;
            let norm_residual = residual.div(&total_keep)?;
            let draw_probs = if bonus_forced.is_some() {
                norm_residual
            } else {
                let bonus_target = all_targets.slice_axis(0, len, len + 1)?;
                MxArray::concatenate(&norm_residual, &bonus_target, 0)?
            };
            let raw_draws =
                sampling::sample_dense_distribution_batch_array(&draw_probs, &keys_arr)?;
            let fallback = drafted.argmax(-1, None)?.astype(DType::Int32)?;
            let all_draws = if let Some(tok) = bonus_forced {
                let draft_draws = valid.where_(&raw_draws, &fallback)?;
                let bonus_draw = MxArray::from_int32(&[tok as i32], &[1])?;
                MxArray::concatenate(&draft_draws, &bonus_draw, 0)?
            } else {
                let raw_draft_draws = raw_draws.slice_axis(0, 0, len)?;
                let draft_draws = valid.where_(&raw_draft_draws, &fallback)?;
                let raw_bonus_draw = raw_draws.slice_axis(0, len, len + 1)?;
                MxArray::concatenate(&draft_draws, &raw_bonus_draw, 0)?
            };
            let kept = coins_arr.mul(&q_draft)?.less(&p_draft)?;
            let refused =
                MxArray::concatenate(&kept.logical_not()?.astype(DType::Int32)?, &sentinel_one, 0)?;
            let accepted = refused.argmax(0, None)?;
            let boundary = all_draws.take(&accepted, 0)?;
            return Ok(DenseSampledLane {
                accepted,
                boundary,
                force_logits: None,
            });
        }

        let mut draft_targets: Vec<MxArray> = Vec::with_capacity(draft_len);
        for i in 0..draft_len {
            draft_targets.push(target_row_dist(i, &hist_extended)?);
            if let Some(&draft_id) = proposal.draft_ids.get(i) {
                hist_extended.push(draft_id as u32);
            }
        }
        let coins: Vec<f32> = (0..draft_len).map(|_| rng.random::<f32>()).collect();
        let coins = MxArray::from_float32(&coins, &[len])?;
        let drafted = MxArray::stack(draft_targets.iter().collect(), Some(0))?;
        let host_ids;
        let ids_arr: &MxArray = match dist_source {
            DraftDistSource::DeviceSparse(Some(ids), _) | DraftDistSource::Dense(Some(ids), _) => {
                ids
            }
            DraftDistSource::DeviceSparse(None, _)
            | DraftDistSource::Dense(None, _)
            | DraftDistSource::HostSparse(_) => {
                host_ids = MxArray::from_int32(&proposal.draft_ids, &[len])?;
                &host_ids
            }
        };
        let column = ids_arr.reshape(&[len, 1])?;
        let p_draft = drafted.take_along_axis(&column, 1)?.reshape(&[len])?;
        let mut draws = Vec::with_capacity(draft_len + 1);
        let q_draft = match dist_source {
            DraftDistSource::Dense(_, dists) => {
                let q_f32: Vec<MxArray> = dists
                    .iter()
                    .map(|d| d.astype(DType::Float32))
                    .collect::<Result<_>>()?;
                let q_stacked = MxArray::stack(q_f32.iter().collect(), Some(0))?;
                let q_draft = q_stacked
                    .take_along_axis(&column, 1)?
                    .reshape(&[len])?
                    .clip(Some(0.0), None)?;
                let residual = drafted.sub(&q_stacked)?.clip(Some(0.0), None)?;
                for (i, target) in draft_targets.iter().enumerate() {
                    let row = residual
                        .slice_axis(0, i as i64, i as i64 + 1)?
                        .reshape(&[vocab])?;
                    draws.push(sampling::residual_draw_array(target, &row, rng)?.reshape(&[1])?);
                }
                q_draft
            }
            DraftDistSource::DeviceSparse(_, sparse) => {
                let sparse_ids = if sparse.ids.dtype()? == DType::Int32 {
                    sparse.ids.clone()
                } else {
                    sparse.ids.astype(DType::Int32)?
                };
                let sparse_probs = if sparse.probs.dtype()? == DType::Float32 {
                    sparse.probs.clone()
                } else {
                    sparse.probs.astype(DType::Float32)?
                };
                let q_draft = sparse_probs
                    .mul(&sparse_ids.equal(&column)?.astype(DType::Float32)?)?
                    .sum(Some(&[1]), None)?
                    .clip(Some(0.0), None)?;
                let q_dense = MxArray::zeros(&[len, vocab], Some(DType::Float32))?.put_along_axis(
                    &sparse_ids,
                    &sparse_probs,
                    1,
                )?;
                let residual = drafted.sub(&q_dense)?.clip(Some(0.0), None)?;
                for (i, target) in draft_targets.iter().enumerate() {
                    let row = residual
                        .slice_axis(0, i as i64, i as i64 + 1)?
                        .reshape(&[vocab])?;
                    draws.push(sampling::residual_draw_array(target, &row, rng)?.reshape(&[1])?);
                }
                q_draft
            }
            DraftDistSource::HostSparse(sparse_rows) => {
                let q_host: Vec<f32> = sparse_rows
                    .iter()
                    .zip(&proposal.draft_ids)
                    .map(|(s, &d)| s.as_row().probability(d).max(0.0) as f32)
                    .collect();
                let q_draft = MxArray::from_float32(&q_host, &[len])?;
                for (target, sparse) in draft_targets.iter().zip(sparse_rows.iter()) {
                    let sparse_dense = scatter_sparse_row(sparse, vocab)?;
                    let residual = target.sub(&sparse_dense)?.clip(Some(0.0), None)?;
                    draws.push(
                        sampling::residual_draw_array(target, &residual, rng)?.reshape(&[1])?,
                    );
                }
                q_draft
            }
        };
        let kept = coins.mul(&q_draft)?.less(&p_draft)?;
        let refused = MxArray::concatenate(
            &kept.logical_not()?.astype(DType::Int32)?,
            &MxArray::from_int32(&[1], &[1])?,
            0,
        )?;
        let accepted = refused.argmax(0, None)?;
        if let Some(tok) = forced_at(draft_len) {
            draws.push(MxArray::from_int32(&[tok as i32], &[1])?);
        } else {
            let bonus_target = target_row_dist(draft_len, &hist_extended)?;
            draws.push(
                sampling::sample_dense_distribution_array(&bonus_target, rng)?.reshape(&[1])?,
            );
        }
        let boundary =
            MxArray::concatenate_many(draws.iter().collect(), Some(0))?.take(&accepted, 0)?;
        return Ok(DenseSampledLane {
            accepted,
            boundary,
            force_logits: None,
        });
    }

    // Mixed forced + unforced draft rows (thinking cut starts mid-block).
    let mut refused_rows: Vec<MxArray> = Vec::with_capacity(draft_len + 1);
    let mut draws: Vec<MxArray> = Vec::with_capacity(draft_len + 1);
    for (i, &draft_id) in proposal.draft_ids.iter().enumerate().take(draft_len) {
        if let Some(tok) = forced_at(i) {
            let refused_i = i32::from(draft_id != tok as i32);
            refused_rows.push(MxArray::from_int32(&[refused_i], &[1])?);
            draws.push(MxArray::from_int32(&[tok as i32], &[1])?);
        } else {
            let target = target_row_dist(i, &hist_extended)?;
            let idx = MxArray::from_int32(&[draft_id], &[1])?;
            let p_i = target.take(&idx, 0)?;
            let (q_i, residual) = match dist_source {
                DraftDistSource::Dense(None, dists) => {
                    let q_row = dists[i].astype(DType::Float32)?;
                    let q_i = q_row.take(&idx, 0)?.clip(Some(0.0), None)?;
                    let residual = target.sub(&q_row)?.clip(Some(0.0), None)?;
                    (q_i, residual)
                }
                DraftDistSource::HostSparse(sparse_rows) => {
                    let q_val = sparse_rows[i].as_row().probability(draft_id).max(0.0) as f32;
                    let q_i = MxArray::from_float32(&[q_val], &[1])?;
                    let sparse_dense = scatter_sparse_row(&sparse_rows[i], vocab)?;
                    let residual = target.sub(&sparse_dense)?.clip(Some(0.0), None)?;
                    (q_i, residual)
                }
                DraftDistSource::DeviceSparse(None, sparse) => {
                    let row_i = i as i64;
                    let width = sparse.ids.shape_at(1)?;
                    let row_ids = sparse
                        .ids
                        .slice_axis(0, row_i, row_i + 1)?
                        .reshape(&[width])?;
                    let row_ids = if row_ids.dtype()? == DType::Int32 {
                        row_ids
                    } else {
                        row_ids.astype(DType::Int32)?
                    };
                    let row_probs = sparse
                        .probs
                        .slice_axis(0, row_i, row_i + 1)?
                        .reshape(&[width])?;
                    let row_probs = if row_probs.dtype()? == DType::Float32 {
                        row_probs
                    } else {
                        row_probs.astype(DType::Float32)?
                    };
                    let q_i = row_probs
                        .mul(&row_ids.equal(&idx)?.astype(DType::Float32)?)?
                        .sum(Some(&[0]), Some(true))?
                        .clip(Some(0.0), None)?;
                    let q_dense = MxArray::zeros(&[vocab], Some(DType::Float32))?
                        .put_along_axis(&row_ids, &row_probs, 0)?;
                    let residual = target.sub(&q_dense)?.clip(Some(0.0), None)?;
                    (q_i, residual)
                }
                DraftDistSource::Dense(Some(_), _) | DraftDistSource::DeviceSparse(Some(_), _) => {
                    unreachable!("cut_active rejects unmaterialized device proposals")
                }
            };
            let coin = MxArray::from_float32(&[rng.random::<f32>()], &[1])?;
            let refused_i = coin
                .mul(&q_i)?
                .less(&p_i)?
                .logical_not()?
                .astype(DType::Int32)?;
            refused_rows.push(refused_i);
            draws.push(sampling::residual_draw_array(&target, &residual, rng)?.reshape(&[1])?);
        }
        if !penalties_no_op {
            hist_extended.push(draft_id as u32);
        }
    }
    refused_rows.push(MxArray::from_int32(&[1], &[1])?);
    let refused = MxArray::concatenate_many(refused_rows.iter().collect(), Some(0))?;
    let accepted = refused.argmax(0, None)?;
    if let Some(tok) = forced_at(draft_len) {
        draws.push(MxArray::from_int32(&[tok as i32], &[1])?);
    } else {
        let bonus_target = target_row_dist(draft_len, &hist_extended)?;
        draws.push(sampling::sample_dense_distribution_array(&bonus_target, rng)?.reshape(&[1])?);
    }
    let boundary =
        MxArray::concatenate_many(draws.iter().collect(), Some(0))?.take(&accepted, 0)?;
    Ok(DenseSampledLane {
        accepted,
        boundary,
        force_logits: None,
    })
}

impl DenseSampledLane {
    /// Push every lazy root owned by this lane onto `out` for a shared eval.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn push_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.push_eval_arrays_inner(out);
    }

    /// Push every lazy root owned by this lane onto `out` for a shared eval.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn push_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.push_eval_arrays_inner(out);
    }

    fn push_eval_arrays_inner<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.accepted);
        out.push(&self.boundary);
        if let Some(ref logits) = self.force_logits {
            out.push(logits);
        }
    }

    /// Read `(k, boundary)` on CPU after the caller has evaluated
    /// [`Self::push_eval_arrays`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn accept(self, proposal: &mut DsparkProposal) -> Result<(usize, u32)> {
        self.accept_inner(proposal)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn accept(self, proposal: &mut DsparkProposal) -> Result<(usize, u32)> {
        self.accept_inner(proposal)
    }

    fn accept_inner(self, proposal: &mut DsparkProposal) -> Result<(usize, u32)> {
        let k = usize::try_from(self.accepted.item_at_int32(0)?)
            .map_err(|_| Error::from_reason("dense sampled acceptance: negative count"))?;
        let boundary = self.boundary.item_at_int32(0)?;
        if boundary < 0 {
            return Err(Error::from_reason(
                "speculative target distribution has no positive probability mass",
            ));
        }
        proposal.device_draft_sparse = None;
        proposal.materialize_draft_ids_only()?;
        if k > proposal.draft_ids.len() {
            return Err(Error::from_reason(
                "dense sampled acceptance: count exceeds proposal width",
            ));
        }
        Ok((k, boundary as u32))
    }
}

/// Multi-lane batched dense verify result from
/// [`submit_dense_sampled_lanes_batched`]: packs `[refused_all, draft_draws,
/// bonus_draws]` into ONE Int32 `[2 * total_drafts + L]` GPU tensor so the
/// scheduler evaluates ONE root and reads back ONE D2H `to_int32()` transfer.
mod batched_dense_sampled_vis {
    use super::*;

    pub struct BatchedDenseSampled {
        pub(super) results: MxArray,
        pub(super) lane_draft_lens: Vec<usize>,
        pub(super) total_drafts: usize,
    }

    pub struct BatchedDenseSampledHost {
        pub(super) data: Vec<i32>,
        pub(super) lane_draft_offsets: Vec<(usize, usize)>,
        pub(super) total_drafts: usize,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use batched_dense_sampled_vis::{BatchedDenseSampled, BatchedDenseSampledHost};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use batched_dense_sampled_vis::{BatchedDenseSampled, BatchedDenseSampledHost};

impl BatchedDenseSampled {
    /// The single packed Int32 GPU root `[refused_all, draft_draws, bonus_draws]`
    /// to pass to a wave-level eval.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn results(&self) -> &MxArray {
        &self.results
    }

    /// The single packed Int32 GPU root `[refused_all, draft_draws, bonus_draws]`
    /// to pass to a wave-level eval.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn results(&self) -> &MxArray {
        &self.results
    }

    /// Perform ONE batched D2H `to_int32()` transfer for all lanes in this wave
    /// so per-lane acceptance runs purely on host memory.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn read_host(self) -> Result<BatchedDenseSampledHost> {
        self.read_host_inner()
    }

    /// Perform ONE batched D2H `to_int32()` transfer for all lanes in this wave
    /// so per-lane acceptance runs purely on host memory.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn read_host(self) -> Result<BatchedDenseSampledHost> {
        self.read_host_inner()
    }

    fn read_host_inner(self) -> Result<BatchedDenseSampledHost> {
        let data = self.results.to_int32()?.as_ref().to_vec();
        let lanes = self.lane_draft_lens.len();
        let expected_len = 2 * self.total_drafts + lanes;
        if data.len() != expected_len {
            return Err(Error::from_reason(
                "batched dense sampled results length mismatch",
            ));
        }
        let mut lane_draft_offsets = Vec::with_capacity(lanes);
        let mut offset = 0usize;
        for &d in &self.lane_draft_lens {
            lane_draft_offsets.push((offset, d));
            offset += d;
        }
        Ok(BatchedDenseSampledHost {
            data,
            lane_draft_offsets,
            total_drafts: self.total_drafts,
        })
    }
}

impl BatchedDenseSampledHost {
    /// Evaluate acceptance `(k, boundary)` for `lane_idx` from host-resident
    /// packed results, bit-identical to [`DenseSampledLane::accept`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn accept_lane(
        &self,
        lane_idx: usize,
        proposal: &mut DsparkProposal,
    ) -> Result<(usize, u32)> {
        self.accept_lane_inner(lane_idx, proposal)
    }

    /// Evaluate acceptance `(k, boundary)` for `lane_idx` from host-resident
    /// packed results, bit-identical to [`DenseSampledLane::accept`].
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn accept_lane(
        &self,
        lane_idx: usize,
        proposal: &mut DsparkProposal,
    ) -> Result<(usize, u32)> {
        self.accept_lane_inner(lane_idx, proposal)
    }

    fn accept_lane_inner(
        &self,
        lane_idx: usize,
        proposal: &mut DsparkProposal,
    ) -> Result<(usize, u32)> {
        let &(draft_off, draft_len) = self
            .lane_draft_offsets
            .get(lane_idx)
            .ok_or_else(|| Error::from_reason("batched dense sampled lane index out of bounds"))?;
        let refused_slice = &self.data[draft_off..draft_off + draft_len];
        let draft_draws_slice =
            &self.data[self.total_drafts + draft_off..self.total_drafts + draft_off + draft_len];
        let bonus_draw = self.data[2 * self.total_drafts + lane_idx];
        let mut k = 0usize;
        while k < draft_len && refused_slice[k] == 0 {
            k += 1;
        }
        let boundary = if k < draft_len {
            draft_draws_slice[k]
        } else {
            bonus_draw
        };
        if boundary < 0 {
            return Err(Error::from_reason(
                "speculative target distribution has no positive probability mass",
            ));
        }
        proposal.device_draft_sparse = None;
        proposal.materialize_draft_ids_only()?;
        if k > proposal.draft_ids.len() {
            return Err(Error::from_reason(
                "dense sampled acceptance: count exceeds proposal width",
            ));
        }
        Ok((k, boundary as u32))
    }
}

/// Queue `L >= 2` homogeneous unpenalized, uncut dense-verify lanes into ONE
/// batched GPU graph: ONE `sampling_distribution([total_rows, V])`, ONE batched
/// residual + normalization, ONE `sample_dense_distribution_batch_array`, and
/// ONE packed Int32 `[refused_all, draft_draws, bonus_draws]` eval root.
///
/// Validates ALL preconditions before invoking `draw_lane_rng(lane_idx, draft_len)`
/// (which returns `(coins[0..draft_len], seeds[0..draft_len + 1])`), so returning
/// `Ok(None)` leaves every lane's RNG untouched.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn submit_dense_sampled_lanes_batched(
    logits: &MxArray,
    proposals: &[&DsparkProposal],
    expected_rows: &[usize],
    p: &ChatParams,
    draw_lane_rng: impl FnMut(usize, usize) -> Result<(Vec<f32>, Vec<u64>)>,
) -> Result<Option<BatchedDenseSampled>> {
    submit_dense_sampled_lanes_batched_impl(logits, proposals, expected_rows, p, draw_lane_rng)
}

/// Queue `L >= 2` homogeneous unpenalized, uncut dense-verify lanes into ONE
/// batched GPU graph.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn submit_dense_sampled_lanes_batched(
    logits: &MxArray,
    proposals: &[&DsparkProposal],
    expected_rows: &[usize],
    p: &ChatParams,
    draw_lane_rng: impl FnMut(usize, usize) -> Result<(Vec<f32>, Vec<u64>)>,
) -> Result<Option<BatchedDenseSampled>> {
    submit_dense_sampled_lanes_batched_impl(logits, proposals, expected_rows, p, draw_lane_rng)
}

fn concat_axis0_or_single(mut parts: Vec<MxArray>) -> Result<MxArray> {
    if parts.len() == 1 {
        Ok(parts.remove(0))
    } else {
        MxArray::concatenate_many(parts.iter().collect(), Some(0))
    }
}

fn submit_dense_sampled_lanes_batched_impl(
    logits: &MxArray,
    proposals: &[&DsparkProposal],
    expected_rows: &[usize],
    p: &ChatParams,
    mut draw_lane_rng: impl FnMut(usize, usize) -> Result<(Vec<f32>, Vec<u64>)>,
) -> Result<Option<BatchedDenseSampled>> {
    if proposals.len() < 2 || proposals.len() != expected_rows.len() {
        return Ok(None);
    }
    let temperature = p.sampling_config.and_then(|c| c.temperature).unwrap_or(1.0);
    let penalties_no_op =
        p.repetition_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0;
    if sampling::is_greedy_temperature(temperature) || !penalties_no_op {
        return Ok(None);
    }
    let total_rows: usize = expected_rows.iter().sum();
    let ndim = logits.ndim()?;
    let vocab = if ndim == 0 {
        0
    } else {
        logits.shape_at(ndim - 1)?
    };
    if vocab <= 0
        || vocab > i64::from(i32::MAX)
        || total_rows == 0
        || logits.size()? != total_rows as u64 * vocab as u64
    {
        return Ok(None);
    }

    #[derive(Clone, Copy)]
    enum LaneDraftSource<'a> {
        Empty,
        Dense(&'a [MxArray]),
        DeviceSparse(&'a crate::engine::backend::DeviceSparseRows),
        HostSparse(&'a [sampling::SparseDistribution]),
    }

    let validate_draft_ids = |proposal: &DsparkProposal, draft_len: usize| -> Result<bool> {
        if let Some(dev_ids) = proposal.device_draft_ids.as_ref() {
            Ok(dev_ids.ndim()? == 1 && dev_ids.shape_at(0)? == draft_len as i64)
        } else {
            Ok(proposal.draft_ids.len() == draft_len
                && proposal
                    .draft_ids
                    .iter()
                    .all(|&id| id >= 0 && i64::from(id) < vocab))
        }
    };

    let mut lane_draft_lens = Vec::with_capacity(proposals.len());
    let mut lane_sources = Vec::with_capacity(proposals.len());
    let mut total_drafts = 0usize;
    let mut all_dense = true;
    let mut device_sparse_common_width: Option<i64> = None;
    let mut all_device_sparse_same_width = true;

    for (&proposal, &exp_rows) in proposals.iter().zip(expected_rows) {
        let draft_len = proposal.draft_len()?;
        if draft_len + 1 != exp_rows {
            return Ok(None);
        }
        let source = if draft_len == 0 {
            LaneDraftSource::Empty
        } else if let Some(sparse) = proposal.device_draft_sparse.as_ref() {
            let len = draft_len as i64;
            if sparse.ids.ndim()? != 2
                || sparse.probs.ndim()? != 2
                || sparse.ids.shape_at(0)? != len
                || sparse.probs.shape_at(0)? != len
                || sparse.ids.shape_at(1)? <= 0
                || sparse.ids.shape_at(1)? != sparse.probs.shape_at(1)?
                || sparse.vocab_size != vocab as usize
                || !validate_draft_ids(proposal, draft_len)?
            {
                return Ok(None);
            }
            let width = sparse.ids.shape_at(1)?;
            all_dense = false;
            match device_sparse_common_width {
                None => device_sparse_common_width = Some(width),
                Some(prev) if prev != width => all_device_sparse_same_width = false,
                Some(_) => {}
            }
            LaneDraftSource::DeviceSparse(sparse)
        } else if proposal.draft_dists.len() == draft_len && proposal.draft_sparse_dists.is_empty()
        {
            if !validate_draft_ids(proposal, draft_len)? {
                return Ok(None);
            }
            for d in &proposal.draft_dists {
                if d.ndim()? != 1 || d.shape_at(0)? != vocab {
                    return Ok(None);
                }
            }
            all_device_sparse_same_width = false;
            LaneDraftSource::Dense(&proposal.draft_dists)
        } else if proposal.draft_sparse_dists.len() == draft_len
            && proposal.draft_dists.is_empty()
            && proposal.device_draft_ids.is_none()
        {
            if !validate_draft_ids(proposal, draft_len)? {
                return Ok(None);
            }
            for s in &proposal.draft_sparse_dists {
                let (ids, probs) = s.candidates();
                if ids.len() != probs.len()
                    || ids.iter().any(|&id| id < 0 || i64::from(id) >= vocab)
                {
                    return Ok(None);
                }
            }
            all_dense = false;
            all_device_sparse_same_width = false;
            LaneDraftSource::HostSparse(&proposal.draft_sparse_dists)
        } else {
            return Ok(None);
        };
        total_drafts += draft_len;
        lane_draft_lens.push(draft_len);
        lane_sources.push(source);
    }

    let logits_2d = logits.reshape(&[total_rows as i64, vocab])?;

    // Draw per-lane RNG only after ALL validation succeeded so `Ok(None)` leaves
    // every lane's RNG untouched. Preserves exact per-lane order:
    // `coins[0..d_l]` then `seeds[0..d_l + 1]`.
    let mut all_coins: Vec<f32> = Vec::with_capacity(total_drafts);
    let mut all_draft_seeds: Vec<u64> = Vec::with_capacity(total_drafts);
    let mut all_bonus_seeds: Vec<u64> = Vec::with_capacity(proposals.len());
    for (idx, &draft_len) in lane_draft_lens.iter().enumerate() {
        let (coins, seeds) = draw_lane_rng(idx, draft_len)?;
        if coins.len() != draft_len || seeds.len() != draft_len + 1 {
            return Err(Error::from_reason(
                "batched dense sampled RNG callback returned unexpected draw count",
            ));
        }
        all_coins.extend_from_slice(&coins);
        all_draft_seeds.extend_from_slice(&seeds[..draft_len]);
        all_bonus_seeds.push(seeds[draft_len]);
    }

    let all_targets =
        sampling::sampling_distribution(&logits_2d, p.sampling_config)?.astype(DType::Float32)?;

    if total_drafts == 0 {
        let keys = sampling::explicit_keys_batch(&all_bonus_seeds)?;
        let results = sampling::sample_dense_distribution_batch_array(&all_targets, &keys)?;
        #[cfg(any(test, feature = "test-hooks"))]
        {
            TEST_SAMPLED_ACCEPTS.with(|c| c.set((c.get().0 + proposals.len(), c.get().1)));
            TEST_DENSE_SAMPLED_BATCHED_DISPATCHES.with(|c| c.set(c.get() + 1));
        }
        return Ok(Some(BatchedDenseSampled {
            results,
            lane_draft_lens,
            total_drafts: 0,
        }));
    }

    let mut draft_row_indices: Vec<i32> = Vec::with_capacity(total_drafts);
    let mut bonus_row_indices: Vec<i32> = Vec::with_capacity(proposals.len());
    let mut row_base = 0i32;
    for &d in &lane_draft_lens {
        for j in 0..d {
            draft_row_indices.push(row_base + j as i32);
        }
        bonus_row_indices.push(row_base + d as i32);
        row_base += (d + 1) as i32;
    }

    let mut key_words: Vec<u32> = Vec::with_capacity(total_rows * 2);
    for &seed in all_draft_seeds.iter().chain(all_bonus_seeds.iter()) {
        key_words.push((seed >> 32) as u32);
        key_words.push(seed as u32);
    }

    let total_drafts_i64 = total_drafts as i64;
    let lanes_i64 = proposals.len() as i64;
    let est_words =
        ((total_drafts + 3) & !3) * 2 + ((proposals.len() + 3) & !3) + ((total_rows * 2 + 3) & !3);
    let mut pack = PackedU32Builder::with_capacity(est_words, 4);
    pack.push_i32(&draft_row_indices, &[total_drafts_i64])?;
    pack.push_i32(&bonus_row_indices, &[lanes_i64])?;
    pack.push_f32(&all_coins, &[total_drafts_i64])?;
    pack.push_u32(&key_words, &[total_rows as i64, 2])?;
    let [draft_idx_arr, bonus_idx_arr, coins_arr, keys_arr]: [MxArray; 4] =
        pack.finish()?.try_into().map_err(|_| {
            Error::from_reason("submit_dense_sampled_lanes_batched: packed view count mismatch")
        })?;

    let draft_targets = all_targets.take(&draft_idx_arr, 0)?;
    let bonus_targets = all_targets.take(&bonus_idx_arr, 0)?;

    let lane_ids_i32 = |proposal: &DsparkProposal, draft_len: usize| -> Result<MxArray> {
        match proposal.device_draft_ids.as_ref() {
            Some(ids) => {
                if ids.dtype()? == DType::Int32 {
                    Ok(ids.clone())
                } else {
                    ids.astype(DType::Int32)
                }
            }
            None => MxArray::from_int32(&proposal.draft_ids, &[draft_len as i64]),
        }
    };

    let (all_draft_ids, q_draft, q_dense) =
        if all_device_sparse_same_width && device_sparse_common_width.is_some() {
            let mut id_parts = Vec::with_capacity(proposals.len());
            let mut sp_id_parts = Vec::with_capacity(proposals.len());
            let mut sp_prob_parts = Vec::with_capacity(proposals.len());
            for ((&proposal, &draft_len), source) in
                proposals.iter().zip(&lane_draft_lens).zip(&lane_sources)
            {
                if let LaneDraftSource::DeviceSparse(sparse) = *source {
                    id_parts.push(lane_ids_i32(proposal, draft_len)?);
                    sp_id_parts.push(if sparse.ids.dtype()? == DType::Int32 {
                        sparse.ids.clone()
                    } else {
                        sparse.ids.astype(DType::Int32)?
                    });
                    sp_prob_parts.push(if sparse.probs.dtype()? == DType::Float32 {
                        sparse.probs.clone()
                    } else {
                        sparse.probs.astype(DType::Float32)?
                    });
                }
            }
            let all_ids = concat_axis0_or_single(id_parts)?;
            let all_sp_ids = concat_axis0_or_single(sp_id_parts)?;
            let all_sp_probs = concat_axis0_or_single(sp_prob_parts)?;
            let column = all_ids.reshape(&[total_drafts_i64, 1])?;
            let q_draft = all_sp_probs
                .mul(&all_sp_ids.equal(&column)?.astype(DType::Float32)?)?
                .sum(Some(&[1]), None)?
                .clip(Some(0.0), None)?;
            let q_dense = MxArray::zeros(&[total_drafts_i64, vocab], Some(DType::Float32))?
                .put_along_axis(&all_sp_ids, &all_sp_probs, 1)?;
            (all_ids, q_draft, q_dense)
        } else if all_dense {
            let mut id_parts = Vec::with_capacity(proposals.len());
            let mut all_dists = Vec::with_capacity(total_drafts);
            for ((&proposal, &draft_len), source) in
                proposals.iter().zip(&lane_draft_lens).zip(&lane_sources)
            {
                if let LaneDraftSource::Dense(dists) = *source {
                    id_parts.push(lane_ids_i32(proposal, draft_len)?);
                    for d in dists {
                        all_dists.push(if d.dtype()? == DType::Float32 {
                            d.clone()
                        } else {
                            d.astype(DType::Float32)?
                        });
                    }
                }
            }
            let all_ids = concat_axis0_or_single(id_parts)?;
            let q_dense = MxArray::stack(all_dists.iter().collect(), Some(0))?;
            let column = all_ids.reshape(&[total_drafts_i64, 1])?;
            let q_draft = q_dense
                .take_along_axis(&column, 1)?
                .reshape(&[total_drafts_i64])?
                .clip(Some(0.0), None)?;
            (all_ids, q_draft, q_dense)
        } else {
            let mut id_parts = Vec::with_capacity(proposals.len());
            let mut q_draft_parts = Vec::with_capacity(proposals.len());
            let mut q_dense_parts = Vec::with_capacity(proposals.len());
            for ((&proposal, &draft_len), source) in
                proposals.iter().zip(&lane_draft_lens).zip(&lane_sources)
            {
                let len = draft_len as i64;
                match *source {
                    LaneDraftSource::Empty => {}
                    LaneDraftSource::Dense(dists) => {
                        let ids = lane_ids_i32(proposal, draft_len)?;
                        let column = ids.reshape(&[len, 1])?;
                        let q_f32: Vec<MxArray> = dists
                            .iter()
                            .map(|d| {
                                if d.dtype()? == DType::Float32 {
                                    Ok(d.clone())
                                } else {
                                    d.astype(DType::Float32)
                                }
                            })
                            .collect::<Result<_>>()?;
                        let q_lane = MxArray::stack(q_f32.iter().collect(), Some(0))?;
                        let q_draft_lane = q_lane
                            .take_along_axis(&column, 1)?
                            .reshape(&[len])?
                            .clip(Some(0.0), None)?;
                        id_parts.push(ids);
                        q_draft_parts.push(q_draft_lane);
                        q_dense_parts.push(q_lane);
                    }
                    LaneDraftSource::DeviceSparse(sparse) => {
                        let ids = lane_ids_i32(proposal, draft_len)?;
                        let column = ids.reshape(&[len, 1])?;
                        let sp_ids = if sparse.ids.dtype()? == DType::Int32 {
                            sparse.ids.clone()
                        } else {
                            sparse.ids.astype(DType::Int32)?
                        };
                        let sp_probs = if sparse.probs.dtype()? == DType::Float32 {
                            sparse.probs.clone()
                        } else {
                            sparse.probs.astype(DType::Float32)?
                        };
                        let q_draft_lane = sp_probs
                            .mul(&sp_ids.equal(&column)?.astype(DType::Float32)?)?
                            .sum(Some(&[1]), None)?
                            .clip(Some(0.0), None)?;
                        let q_lane = MxArray::zeros(&[len, vocab], Some(DType::Float32))?
                            .put_along_axis(&sp_ids, &sp_probs, 1)?;
                        id_parts.push(ids);
                        q_draft_parts.push(q_draft_lane);
                        q_dense_parts.push(q_lane);
                    }
                    LaneDraftSource::HostSparse(sparse_rows) => {
                        let ids = MxArray::from_int32(&proposal.draft_ids, &[len])?;
                        let q_host: Vec<f32> = sparse_rows
                            .iter()
                            .zip(&proposal.draft_ids)
                            .map(|(s, &d)| s.as_row().probability(d).max(0.0) as f32)
                            .collect();
                        let q_draft_lane = MxArray::from_float32(&q_host, &[len])?;
                        let q_rows: Vec<MxArray> = sparse_rows
                            .iter()
                            .map(|s| scatter_sparse_row(s, vocab))
                            .collect::<Result<_>>()?;
                        let q_lane = MxArray::stack(q_rows.iter().collect(), Some(0))?;
                        id_parts.push(ids);
                        q_draft_parts.push(q_draft_lane);
                        q_dense_parts.push(q_lane);
                    }
                }
            }
            (
                concat_axis0_or_single(id_parts)?,
                concat_axis0_or_single(q_draft_parts)?,
                concat_axis0_or_single(q_dense_parts)?,
            )
        };

    let column = all_draft_ids.reshape(&[total_drafts_i64, 1])?;
    let p_draft = draft_targets
        .take_along_axis(&column, 1)?
        .reshape(&[total_drafts_i64])?;
    let kept = coins_arr.mul(&q_draft)?.less(&p_draft)?;
    let refused_all = kept.logical_not()?.astype(DType::Int32)?;

    let residual = draft_targets.sub(&q_dense)?.clip(Some(0.0), None)?;
    let total_keep = residual.sum(Some(&[1]), Some(true))?;
    let total_1d = total_keep.reshape(&[total_drafts_i64])?;
    let valid = total_1d
        .isfinite()?
        .logical_and(&total_1d.greater(&MxArray::scalar_float(0.0)?)?)?;
    let norm_residual = residual.div(&total_keep)?;

    let draw_probs = MxArray::concatenate(&norm_residual, &bonus_targets, 0)?;
    let raw_draws = sampling::sample_dense_distribution_batch_array(&draw_probs, &keys_arr)?;
    let raw_draft_draws = raw_draws.slice_axis(0, 0, total_drafts_i64)?;
    let raw_bonus_draws = raw_draws.slice_axis(0, total_drafts_i64, total_rows as i64)?;
    let fallback = draft_targets.argmax(-1, None)?.astype(DType::Int32)?;
    let draft_draws = valid.where_(&raw_draft_draws, &fallback)?;

    let results =
        MxArray::concatenate_many(vec![&refused_all, &draft_draws, &raw_bonus_draws], Some(0))?;
    #[cfg(any(test, feature = "test-hooks"))]
    {
        TEST_SAMPLED_ACCEPTS.with(|c| c.set((c.get().0 + proposals.len(), c.get().1)));
        TEST_DENSE_SAMPLED_BATCHED_DISPATCHES.with(|c| c.set(c.get() + 1));
    }
    Ok(Some(BatchedDenseSampled {
        results,
        lane_draft_lens,
        total_drafts,
    }))
}

/// Provisional thinking-budget cap for one already-accepted speculative wave.
///
/// Delegates to [`ReasoningTracker::speculative_wave_limit`] so the check reads
/// the tracker's live `budget` (including cycle-guard reductions) and enforces
/// forced multi-token ending text before `is_close`.
pub(crate) fn thinking_budget_wave_limit(
    tracker: &ReasoningTracker,
    _setup: ThinkingSetup,
    _close: &ThinkEndResolution,
    tokens: &[u32],
) -> usize {
    tracker.speculative_wave_limit(tokens)
}

/// Whether emitting `tokens` leaves `tracker` in an active dynamic thinking cut
/// where the next token must be forced (so no target sample is needed from a
/// child row following `tokens.last()`).
pub(crate) fn reasoning_tracker_cuts_after_prefix(
    tracker: &ReasoningTracker,
    tokens: &[u32],
) -> bool {
    let mut probe = Vec::with_capacity(tokens.len() + 1);
    probe.extend_from_slice(tokens);
    probe.push(u32::MAX);
    if tracker.speculative_wave_limit(&probe) <= tokens.len() {
        return true;
    }
    if let Some(last) = probe.last_mut() {
        *last = u32::MAX - 1;
    }
    tracker.speculative_wave_limit(&probe) <= tokens.len()
}

/// The rows `cut` decides for `drafts`.
fn cut_targets(cut: Option<&ThinkingCut>, drafts: &[i32]) -> Option<CutTargets> {
    cut.map(|c| c.targets(drafts))
}

mod dspark_turn_args_vis {
    use super::*;

    /// Required arguments of [`run_dspark_turn`] — the DSpark analog of
    /// [`crate::engine::mtp_turn::MtpTurnArgs`], minus the MTP-only
    /// prompt-hidden seed fields (the DSpark stepper owns its draft-context
    /// seeding) and plus the draft `block_size`. Constructed in production by
    /// [`run_paged_dspark_turn`] and by gemma4's `flat_draft_chat_turn`.
    pub struct DsparkTurnArgs<'a> {
        /// First generated token (sampled from the prefill logits BEFORE the
        /// turn). The loop takes ownership and emits it first (guarded by the
        /// budget), exactly as `run_mtp_turn` emits its initial `y`.
        pub y: MxArray,
        /// Draft block size — the hard per-cycle cap on drafted tokens. The
        /// per-cycle cap is `min(block_size, params.mtp_depth, remaining - 1)`.
        pub block_size: usize,
        pub params: &'a ChatParams,
        pub reasoning_tracker: &'a mut ReasoningTracker,
        /// Resolved dynamic thinking setup + close tag so mid-wave open markers
        /// enforce the thinking budget before committing or streaming tokens.
        pub thinking: Option<(ThinkingSetup, &'a ThinkEndResolution)>,
        pub profiler: &'a mut DecodeProfiler,
        pub max_new_tokens: i32,
        pub eos_id: u32,
        pub generated_tokens: &'a mut Vec<u32>,
        pub token_history: &'a mut Vec<u32>,
        pub finish_reason: &'a mut String,
        pub first_token_instant: &'a mut Option<Instant>,
        pub report_perf: bool,
        pub generation_stream: Stream,
        /// Per-turn cooperative cancel flag (H2) — the family core's clone of
        /// the backend-installed `turn_cancel`. Polled at the SAME per-cycle
        /// snapshot points the STREAMING path already polls (the pre-cycle
        /// check and the stop-clamp simulation), so a disconnected
        /// non-streaming client stops a DSpark decode instead of holding the
        /// model mutex to budget exhaustion. `None` ⇒ legacy behavior.
        /// Streaming turns carry the SAME flag in `StreamingCtx.cancelled`;
        /// the polls are idempotent, so double-polling is harmless.
        pub cancel_flag: Option<&'a AtomicBool>,
        /// Family protocol guard, present independently of a streaming sink.
        pub turn_token_observer: Option<Box<dyn TurnTokenObserver>>,
    }

    /// Terminal outs of [`run_dspark_turn`] the caller threads into its save /
    /// next-turn bookkeeping. Minimal mirror of
    /// [`crate::engine::mtp_turn::MtpTurnOutcome`]: DSpark has no flat-desync
    /// side channel (the stop-clamp runs BEFORE commit, so the target and draft
    /// caches can never desync), so only `last_in_cache` is surfaced.
    pub struct DsparkTurnOutcome {
        /// Whether the LAST emitted token's K/V is already in the target cache.
        /// `true` iff the last emitted token is a KEPT accepted draft (verify
        /// wrote its slot and commit kept it); `false` when it is a cycle's
        /// boundary token (bonus/residual — never written this cycle; it only
        /// gains K/V as the NEXT cycle's verify anchor) AND on every in-cycle
        /// stop cut — the stop-clamp's AR-parity exclusion never keeps the
        /// tripping token's slot, so every stop exit reports `false`, exactly
        /// like the AR reference (which never forwards its final token on a
        /// non-length stop). The save uses `drop_last_always = !last_in_cache`.
        pub last_in_cache: bool,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use dspark_turn_args_vis::{DsparkTurnArgs, DsparkTurnOutcome};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use dspark_turn_args_vis::{DsparkTurnArgs, DsparkTurnOutcome};

/// In-cycle stop resolved by the pre-commit stop-clamp. Reason strings
/// byte-match `run_mtp_turn`'s.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CycleStop {
    Length,
    Stop,
    Cancelled,
    Repetition(&'static str),
}

pub(crate) struct DsparkCycleDecision {
    pub emit_count: usize,
    pub keep: usize,
    pub stop: Option<CycleStop>,
}

/// Resolve every stop before committing any verifier row. The engine invokes
/// observers here exactly once, then emits the already-checked prefix.
pub(crate) fn clamp_dspark_cycle(
    generated: &[u32],
    accepted: &[u32],
    accepted_drafts_k: usize,
    p: &ChatParams,
    max_as_usize: usize,
    eos_id: u32,
    mut cancelled: impl FnMut() -> bool,
    mut observe: impl FnMut(u32) -> bool,
) -> DsparkCycleDecision {
    let mut emit_count: usize = 0;
    let mut stop: Option<CycleStop> = None;
    {
        let check_consecutive = p.max_consecutive_tokens > 0;
        let check_ngram = p.max_ngram_repeats > 0 && p.ngram_size >= 2;
        let check_rep = check_consecutive || check_ngram;
        let tail_need = if check_rep {
            let c_need = if check_consecutive {
                (p.max_consecutive_tokens as usize).max(1)
            } else {
                0
            };
            let n_need = if check_ngram {
                (p.ngram_size as usize).saturating_mul(p.max_ngram_repeats as usize)
            } else {
                0
            };
            c_need.max(n_need).min(generated.len())
        } else {
            0
        };
        let mut sim: Vec<u32> = if check_rep {
            let mut v = Vec::with_capacity(tail_need + accepted.len());
            v.extend_from_slice(&generated[generated.len() - tail_need..]);
            v
        } else {
            Vec::new()
        };
        for (idx, &tok) in accepted.iter().enumerate() {
            // Defensive: with the over-return check above, a cycle
            // emits at most `l_cap + 1 <= remaining` tokens, so this
            // budget arm is unreachable for compliant flows. Kept for
            // byte-parity with mtp's emit-loop guard and as
            // defense-in-depth against future L_cap-math regressions.
            if generated.len() + idx >= max_as_usize {
                stop = Some(CycleStop::Length);
                break;
            }
            if check_rep {
                sim.push(tok);
            }
            emit_count = idx + 1;
            // H2: `turn_cancelled()` extends the SAME stop-clamp poll
            // to sync turns; the streaming read is kept so streaming
            // behavior never depends on `cancel_flag` also being wired.
            if cancelled() {
                stop = Some(CycleStop::Cancelled);
                break;
            }
            if observe(tok) {
                stop = Some(CycleStop::Stop);
                break;
            }
            if tok == eos_id || p.extra_eos_ids.contains(&tok) {
                stop = Some(CycleStop::Stop);
                break;
            }
            if check_rep
                && let Some(reason_str) = crate::sampling::check_repetition_cutoff(
                    &sim,
                    p.max_consecutive_tokens,
                    p.max_ngram_repeats,
                    p.ngram_size,
                )
            {
                stop = Some(CycleStop::Repetition(reason_str));
                break;
            }
        }
    }

    // Anchor's K/V was written at verify position 0; the boundary has
    // NO K/V (it becomes the next cycle's anchor), so it never counts
    // toward `keep` — hence `min(emit_count, k)` counts only kept
    // accepted-draft slots.
    //
    // AR-PARITY on in-cycle stops: an in-cycle stop token (EOS /
    // cancel-observed / repetition-tripping — always the LAST emitted
    // token) is NEVER committed to the target cache. The AR reference
    // never forwards its final token on a non-length stop and the
    // family saves drop it from the persisted history, so keeping its
    // slot here would leave the speculative session one K/V (and one
    // history token, via `last_in_cache`) AHEAD of the AR session for
    // the same transcript. When the clamp cut at an ACCEPTED DRAFT
    // (`emit_count <= k` — Stop/Cancelled/Repetition always follow a
    // push, so `emit_count >= 1` there), exclude the tripping token's
    // slot; a boundary-stop cut changes nothing (no slot to exclude).
    let kept_drafts = match stop {
        Some(CycleStop::Stop) | Some(CycleStop::Cancelled) | Some(CycleStop::Repetition(_))
            if emit_count <= accepted_drafts_k =>
        {
            emit_count.saturating_sub(1)
        }
        _ => emit_count.min(accepted_drafts_k),
    };
    let keep = 1 + kept_drafts;
    DsparkCycleDecision {
        emit_count,
        keep,
        stop,
    }
}

/// Hysteresis above measured target-only throughput. A tie is not enough to
/// retain the draft: its acceptance and latency can drift with prompt domain
/// and context length, so speculation must clear the probe by 5%.
const DSPARK_BREAK_EVEN_MIN_SPEEDUP: f64 = 1.05;

mod break_even_vis {
    /// Number of real speculative cycles used to compare DSpark against one
    /// target-only probe on this exact model, context, and host. Two samples
    /// damp the first-cycle lazy-evaluation/warmup skew without making a losing
    /// draft path dominate a short agent response.
    pub const DSPARK_BREAK_EVEN_SPEC_CYCLES: u8 = 2;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DsparkMeasurementCycle {
        None,
        ArProbe,
        SpecProbe,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DsparkBreakEvenChoice {
        KeepSpeculation,
        FallBackToAr,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct DsparkBreakEvenDecision {
        pub choice: DsparkBreakEvenChoice,
        pub ar_tokens_per_second: f64,
        pub spec_tokens_per_second: f64,
        pub spec_tokens: u64,
        pub spec_cycles: u8,
    }

    #[derive(Clone, Copy, Debug)]
    enum DsparkBreakEvenState {
        Disabled,
        ArProbe,
        SpecProbe {
            ar_wall_ns: u64,
            spec_wall_ns: u128,
            spec_tokens: u64,
            spec_cycles: u8,
        },
        KeepSpeculation,
        ArFallback,
    }

    /// Per-turn, hardware-measured break-even guard for DSpark.
    ///
    /// The DeepSpec latency objective is accepted tokens divided by draft plus
    /// target-verify time. That break-even point is host- and context-dependent,
    /// so the guard first measures one exact target-only cycle, then two ordinary
    /// DSpark cycles. A losing draft permanently yields to the target's normal AR
    /// forward for the remainder of the turn. The pure state machine is kept
    /// separate from the model stepper so its decision math is deterministic in
    /// unit tests.
    #[derive(Clone, Copy, Debug)]
    pub struct DsparkBreakEvenPolicy {
        state: DsparkBreakEvenState,
    }

    impl DsparkBreakEvenPolicy {
        pub fn new(enabled: bool) -> Self {
            Self {
                state: if enabled {
                    DsparkBreakEvenState::ArProbe
                } else {
                    DsparkBreakEvenState::Disabled
                },
            }
        }

        /// Select the actual draft cap and label a calibration cycle. A natural
        /// tail cycle (`normal_cap == 0`) is never mistaken for the AR probe.
        pub fn plan_cycle(&self, normal_cap: usize) -> (usize, DsparkMeasurementCycle) {
            if normal_cap == 0 {
                return (0, DsparkMeasurementCycle::None);
            }
            match self.state {
                DsparkBreakEvenState::Disabled | DsparkBreakEvenState::KeepSpeculation => {
                    (normal_cap, DsparkMeasurementCycle::None)
                }
                DsparkBreakEvenState::ArProbe => (0, DsparkMeasurementCycle::ArProbe),
                DsparkBreakEvenState::SpecProbe { .. } => {
                    (normal_cap, DsparkMeasurementCycle::SpecProbe)
                }
                DsparkBreakEvenState::ArFallback => (0, DsparkMeasurementCycle::None),
            }
        }

        pub fn record_cycle(
            &mut self,
            kind: DsparkMeasurementCycle,
            wall_ns: u64,
            committed_tokens: u32,
        ) -> Option<DsparkBreakEvenDecision> {
            let wall_ns = wall_ns.max(1);
            match (self.state, kind) {
                (DsparkBreakEvenState::ArProbe, DsparkMeasurementCycle::ArProbe) => {
                    self.state = DsparkBreakEvenState::SpecProbe {
                        ar_wall_ns: wall_ns,
                        spec_wall_ns: 0,
                        spec_tokens: 0,
                        spec_cycles: 0,
                    };
                    None
                }
                (
                    DsparkBreakEvenState::SpecProbe {
                        ar_wall_ns,
                        spec_wall_ns,
                        spec_tokens,
                        spec_cycles,
                    },
                    DsparkMeasurementCycle::SpecProbe,
                ) => {
                    let spec_wall_ns = spec_wall_ns + u128::from(wall_ns);
                    let spec_tokens = spec_tokens + u64::from(committed_tokens);
                    let spec_cycles = spec_cycles + 1;
                    if spec_cycles < DSPARK_BREAK_EVEN_SPEC_CYCLES {
                        self.state = DsparkBreakEvenState::SpecProbe {
                            ar_wall_ns,
                            spec_wall_ns,
                            spec_tokens,
                            spec_cycles,
                        };
                        return None;
                    }

                    let ar_tokens_per_second = 1.0e9 / ar_wall_ns as f64;
                    let spec_tokens_per_second = spec_tokens as f64 * 1.0e9 / spec_wall_ns as f64;
                    let choice = if spec_tokens_per_second
                        >= ar_tokens_per_second * super::DSPARK_BREAK_EVEN_MIN_SPEEDUP
                    {
                        DsparkBreakEvenChoice::KeepSpeculation
                    } else {
                        DsparkBreakEvenChoice::FallBackToAr
                    };
                    self.state = match choice {
                        DsparkBreakEvenChoice::KeepSpeculation => {
                            DsparkBreakEvenState::KeepSpeculation
                        }
                        DsparkBreakEvenChoice::FallBackToAr => DsparkBreakEvenState::ArFallback,
                    };
                    Some(DsparkBreakEvenDecision {
                        choice,
                        ar_tokens_per_second,
                        spec_tokens_per_second,
                        spec_tokens,
                        spec_cycles,
                    })
                }
                // Unmeasured/tail cycles and calls after a terminal decision do
                // not perturb the calibration state.
                _ => None,
            }
        }
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use break_even_vis::{
    DSPARK_BREAK_EVEN_SPEC_CYCLES, DsparkBreakEvenChoice, DsparkBreakEvenDecision,
    DsparkBreakEvenPolicy, DsparkMeasurementCycle,
};
#[cfg(not(feature = "test-hooks"))]
use break_even_vis::{
    DSPARK_BREAK_EVEN_SPEC_CYCLES, DsparkBreakEvenChoice, DsparkBreakEvenPolicy,
    DsparkMeasurementCycle,
};

mod tree_verify_vis {
    /// Scoped per-cycle tree verification context set by [`super::run_dspark_turn`] around
    /// [`crate::engine::backend::DsparkStepper::verify_tree_greedy`] so steppers supporting exact `temp > 0`
    /// multi-child VerifyTree and/or `thinkingBudget = 0` `open_id` suppression read
    /// the active sampling configuration, RNG seed, stop token IDs, and suppressed
    /// token without altering the model-neutral `DsparkStepper` trait signature.
    #[derive(Clone)]
    pub struct ActiveTreeVerifyContext {
        pub sampling: crate::sampling::SamplingConfig,
        pub is_sampled: bool,
        pub suppressed_open_token: Option<u32>,
        pub cycle_seed: u64,
        pub stop_tokens: std::sync::Arc<[u32]>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use tree_verify_vis::ActiveTreeVerifyContext;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use tree_verify_vis::ActiveTreeVerifyContext;

thread_local! {
    static ACTIVE_TREE_VERIFY_CTX: std::cell::RefCell<Option<ActiveTreeVerifyContext>> =
        const { std::cell::RefCell::new(None) };
    static ACTIVE_TREE_TRAILING_EMPTY_ROW_ERROR: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

struct ActiveTreeVerifyGuard {
    prev_ctx: Option<ActiveTreeVerifyContext>,
    prev_trailing_err: Option<String>,
}

impl ActiveTreeVerifyGuard {
    fn enter(ctx: ActiveTreeVerifyContext) -> Self {
        let prev_ctx = ACTIVE_TREE_VERIFY_CTX.with(|c| c.borrow_mut().replace(ctx));
        let prev_trailing_err =
            ACTIVE_TREE_TRAILING_EMPTY_ROW_ERROR.with(|c| c.borrow_mut().take());
        Self {
            prev_ctx,
            prev_trailing_err,
        }
    }
}

impl Drop for ActiveTreeVerifyGuard {
    fn drop(&mut self) {
        ACTIVE_TREE_VERIFY_CTX.with(|c| {
            *c.borrow_mut() = self.prev_ctx.take();
        });
        ACTIVE_TREE_TRAILING_EMPTY_ROW_ERROR.with(|c| {
            *c.borrow_mut() = self.prev_trailing_err.take();
        });
    }
}

/// Active per-cycle tree verification context inside [`DsparkStepper::verify_tree_greedy`].
#[cfg(not(feature = "test-hooks"))]
#[inline]
pub(crate) fn active_tree_verify_context() -> Option<ActiveTreeVerifyContext> {
    ACTIVE_TREE_VERIFY_CTX.with(|c| c.borrow().clone())
}

/// Active per-cycle tree verification context inside [`DsparkStepper::verify_tree_greedy`].
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[inline]
pub fn active_tree_verify_context() -> Option<ActiveTreeVerifyContext> {
    ACTIVE_TREE_VERIFY_CTX.with(|c| c.borrow().clone())
}

/// Record a deferred non-root empty-row error from sampled tree walking while
/// inside [`ActiveTreeVerifyGuard`]. Returns `true` when the guard took ownership
/// (so [`run_dspark_turn`] will apply stop/budget/repetition/cancel clamping first),
/// and `false` outside a guard so standalone callers fail immediately.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn record_active_tree_trailing_empty_row_error(err: String) -> bool {
    record_active_tree_trailing_empty_row_error_impl(err)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn record_active_tree_trailing_empty_row_error(err: String) -> bool {
    record_active_tree_trailing_empty_row_error_impl(err)
}

fn record_active_tree_trailing_empty_row_error_impl(err: String) -> bool {
    let active = ACTIVE_TREE_VERIFY_CTX.with(|c| c.borrow().is_some());
    if !active {
        return false;
    }
    ACTIVE_TREE_TRAILING_EMPTY_ROW_ERROR.with(|c| {
        *c.borrow_mut() = Some(err);
    });
    true
}

fn take_active_tree_trailing_empty_row_error() -> Option<String> {
    ACTIVE_TREE_TRAILING_EMPTY_ROW_ERROR.with(|c| c.borrow_mut().take())
}

/// Engine-owned DSpark propose/verify whole-turn loop.
///
/// Per cycle: pre-checks (mtp_turn's exact order) → propose (skipped on the
/// degenerate `L_cap == 0` cycle; hard error on an over-long return) → ONE
/// batched verify over `[anchor, drafts..]` → acceptance (greedy temperature:
/// argmax-based — batched fast path when penalties are no-op, per-row
/// penalized argmax otherwise, never dists/RNG; sampled temperature:
/// per-position `accept_with_residual`) → STOP-CLAMP over the accepted list
/// BEFORE commit → `commit(keep = 1 + kept_drafts, 1 + L)` where
/// `kept_drafts = min(emit_count, k)` EXCEPT that an in-cycle stop token's
/// slot is never kept (AR-parity: the tripping token is excluded when the
/// clamp cut at an accepted draft, so a stop exit leaves the cache exactly
/// where the AR reference would) → emit → cache-clear cadence → stop or
/// `anchor = boundary; eval_boundary`.
///
/// Driven in production by [`run_paged_dspark_turn`] on the paged lane and
/// by gemma4's `flat_draft_chat_turn` on the flat one; the module's mock
/// tests pin the loop contract.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn run_dspark_turn<B: DsparkBackend, R: rand::Rng>(
    backend: &mut B,
    rng: &mut R,
    args: DsparkTurnArgs<'_>,
    streaming: Option<StreamingCtx<'_, '_>>,
) -> Result<DsparkTurnOutcome> {
    run_dspark_turn_impl(backend, rng, args, streaming)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn run_dspark_turn<B: DsparkBackend, R: rand::Rng>(
    backend: &mut B,
    rng: &mut R,
    args: DsparkTurnArgs<'_>,
    streaming: Option<StreamingCtx<'_, '_>>,
) -> Result<DsparkTurnOutcome> {
    run_dspark_turn_impl(backend, rng, args, streaming)
}

fn run_dspark_turn_impl<B: DsparkBackend, R: rand::Rng>(
    backend: &mut B,
    rng: &mut R,
    args: DsparkTurnArgs<'_>,
    mut streaming: Option<StreamingCtx<'_, '_>>,
) -> Result<DsparkTurnOutcome> {
    let DsparkTurnArgs {
        y,
        block_size,
        params: p,
        reasoning_tracker: tracker,
        thinking,
        profiler,
        max_new_tokens: max,
        eos_id,
        generated_tokens: generated,
        token_history: hist,
        finish_reason: reason,
        first_token_instant: first_tok,
        report_perf: report,
        generation_stream,
        cancel_flag,
        mut turn_token_observer,
    } = args;
    // Prompt prefix length for generated-only presence/frequency penalties.
    let prompt_len = hist.len().saturating_sub(generated.len());
    // One closure for every cancel snapshot point below — sync turns poll
    // `cancel_flag` directly; streaming turns pass the same flag, so a
    // single ungated read covers both paths byte-identically.
    let turn_cancelled = || cancel_flag.is_some_and(|flag| flag.load(Ordering::Relaxed));

    // I1: the speculative slot margin one cycle needs is the backend's
    // `SpeculativePlan` property, read once at turn entry. `0` ⇒ the backend
    // declares no speculative plan, so no margin is defined and the per-cycle
    // reservation below is inert (the flat steppers' shape).
    let lookahead_rows = backend.execution_plan().speculative.map_or(0, |plan| {
        plan.lookahead_rows_for(SpeculativeDraftWidth::DraftBlockSize(block_size))
    });

    let is_inkling2 = backend.family_name() == "inkling2";
    let tree_stop_tokens: std::sync::Arc<[u32]> = {
        let mut stops = Vec::with_capacity(1 + p.extra_eos_ids.len());
        stops.push(eos_id);
        for &id in &p.extra_eos_ids {
            if !stops.contains(&id) {
                stops.push(id);
            }
        }
        std::sync::Arc::from(stops)
    };
    let mut tf = super::tf_research::TfMode::begin(hist)?;
    let mut step = backend.begin_dspark_decode(block_size)?;
    if step.supports_tree_verify() {
        step.observe_emitted_tokens(hist);
    }

    // Materialize the prefill-sampled seed once; it is the first anchor.
    y.eval();
    let mut anchor: u32 = match tracker.take_forced_token() {
        Some(forced) => forced,
        None => y.item_at_int32(0)? as u32,
    };

    // `last_in_cache` default `true`: a zero-budget exit emits nothing, so
    // the last cached token is the prompt's last token, which IS in cache.
    let mut last_in_cache = true;
    let mut last_clear_at: usize = generated.len();
    let mut observer_stopped = false;

    // Same nonpositive-budget clamp as `run_mtp_turn` (see its PARITY-FIX
    // comment): a negative `max` must behave as 0, not wrap to a huge usize.
    // Teacher forcing also caps the turn at the reference length, so the
    // per-cycle `remaining` math and the length stop follow the reference.
    let max_as_usize: usize = tf.cap_max_new((max).max(0) as usize);

    // Initial-`y` emit, guarded by the budget — mirrors `run_mtp_turn`'s
    // initial push verbatim (eval / observe_token / streaming skip-on-cancel
    // with NO break / profiler bookkeeping).
    if generated.len() < max_as_usize {
        let _stream_ctx = crate::stream::StreamContext::new(generation_stream);
        profiler.begin("extract");
        let initial_token_id = anchor;
        profiler.end();
        profiler.mark_first_token();
        if report && first_tok.is_none() {
            *first_tok = Some(std::time::Instant::now());
        }
        generated.push(initial_token_id);
        hist.push(initial_token_id);
        if step.supports_tree_verify() {
            step.observe_emitted_tokens(&[initial_token_id]);
        }
        profiler.step();
        let _is_reasoning = tracker.observe_token(initial_token_id);
        if !turn_cancelled() {
            observer_stopped = turn_token_observer
                .as_deref_mut()
                .is_some_and(|observer| observer.observe_token_id(initial_token_id));
        }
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
            }
        }
        // The just-emitted anchor has no K/V yet — the first cycle's verify
        // writes it at position 0.
        last_in_cache = false;
    }

    // Preserve the old fixed-block behavior on short generations. The
    // calibration is useful only when the remaining budget can hold one AR
    // probe plus two FULL speculative cycles even if both accept every draft;
    // otherwise replacing the first block with a probe could add target
    // forwards without ever reaching a decision.
    let calibration_draft_cap = block_size.min(p.mtp_depth);
    let calibration_required_remaining = 1usize.saturating_add(
        (calibration_draft_cap.saturating_add(1))
            .saturating_mul(usize::from(DSPARK_BREAK_EVEN_SPEC_CYCLES)),
    );
    let calibration_available_remaining = max_as_usize.saturating_sub(generated.len());
    let adaptive_ar_fallback = p.mtp_adaptive_depth
        && step.supports_adaptive_ar_fallback()
        && calibration_available_remaining >= calibration_required_remaining;
    // Later Markov confidence rows depend on earlier sampled proposals. A
    // global optimum selected from those rows would condition q on its own
    // sample. Keep this optimizer greedy-only; stochastic turns retain the
    // history-based break-even guard and exact rejection probabilities.
    let mut verification_budget = (adaptive_ar_fallback
        && step.supports_adaptive_verification()
        && sampling::is_greedy_temperature(
            p.sampling_config.and_then(|c| c.temperature).unwrap_or(1.0),
        ))
    .then(|| super::verification_budget::VerificationBudget::new(calibration_draft_cap));
    step.set_adaptive_verification(verification_budget.is_some());
    let mut break_even =
        DsparkBreakEvenPolicy::new(adaptive_ar_fallback && verification_budget.is_none());
    if adaptive_ar_fallback {
        tracing::info!(
            target: "mlx_core::inference",
            event = "dspark_break_even_calibration_started",
            speculative_probe_cycles = if verification_budget.is_some() { 3 } else { DSPARK_BREAK_EVEN_SPEC_CYCLES },
            draft_cap = calibration_draft_cap,
            required_remaining_tokens = calibration_required_remaining,
            available_remaining_tokens = calibration_available_remaining,
            minimum_speedup = DSPARK_BREAK_EVEN_MIN_SPEEDUP,
            "DSpark break-even calibration started"
        );
    }

    let tree_temperature = p.sampling_config.and_then(|c| c.temperature).unwrap_or(1.0);
    let tree_greedy_unpenalized = sampling::is_greedy_temperature(tree_temperature)
        && p.repetition_penalty == 1.0
        && p.presence_penalty == 0.0
        && p.frequency_penalty == 0.0;

    // DELIBERATE DIVERGENCE from `run_mtp_turn`: cancellation is checked at
    // the cycle top and inside the pre-commit stop-clamp, NOT per emitted
    // token. This bounds cancel latency to <= block_size + 1 tokens while
    // preserving the commit-exactly-once, caches-never-desync invariant —
    // gemma4 has no post-commit heal path, so a mid-emit cancel must never
    // be observed AFTER the cycle's commit already kept its slots.
    loop {
        timeline::cycle_start(hist.len());
        if observer_stopped {
            *reason = String::from("stop");
            break;
        }

        // Pre-cycle stop checks — `run_mtp_turn`'s exact order and reason
        // strings: zero budget → EOS/extra-EOS → cancel → repetition → max.
        if max_as_usize == 0 {
            if reason.is_empty() {
                *reason = String::from("length");
            }
            break;
        }
        if let Some(&last) = generated.last()
            && (last == eos_id || p.extra_eos_ids.contains(&last))
        {
            *reason = String::from("stop");
            // The stop token is the prior cycle's boundary (or the initial
            // seed) — never verified, so not in the physical cache.
            last_in_cache = false;
            break;
        }
        // H2: `turn_cancelled()` extends the SAME pre-cycle poll to sync
        // turns (`args.cancel_flag`); the streaming read is kept so
        // streaming behavior never depends on the caller also wiring
        // `cancel_flag`.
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

        timeline::mark(Mark::StopChecks);
        let _stream_ctx = crate::stream::StreamContext::new(generation_stream);
        profiler.begin_cycle("dspark_cycle");

        // Per-cycle draft cap. `remaining >= 1` here (the length check above
        // broke otherwise). `remaining - 1` reserves the boundary token's
        // budget slot: a cycle emits at most `L + 1` tokens.
        let remaining: usize = max_as_usize.saturating_sub(generated.len());
        let normal_l_cap: usize = block_size.min(p.mtp_depth).min(remaining.saturating_sub(1));
        if let Some(policy) = verification_budget.as_mut() {
            policy.observe_context(hist.len());
        }
        let (mut l_cap, mut measurement_cycle) = if let Some(policy) = &verification_budget {
            if policy.is_fallback() {
                (0, DsparkMeasurementCycle::None)
            } else if let Some(cap) = policy.calibration_cap(normal_l_cap) {
                (
                    cap,
                    if cap == 0 {
                        DsparkMeasurementCycle::ArProbe
                    } else {
                        DsparkMeasurementCycle::SpecProbe
                    },
                )
            } else {
                (normal_l_cap, DsparkMeasurementCycle::None)
            }
        } else {
            break_even.plan_cycle(normal_l_cap)
        };
        let cycle_started_at = (measurement_cycle != DsparkMeasurementCycle::None
            || verification_budget.is_some()
            || (p.mtp_adaptive_depth && tree_greedy_unpenalized)
            || step.device_verification_budget().is_some()
            || tf.is_forcing())
        .then(Instant::now);

        // Per-cycle speculative admission: every committed token moves the
        // frontier, so the lookahead region is re-reserved for THIS cycle (a
        // covered no-op while the previous reservation still holds).
        // Exhaustion drops the draft block rather than erroring the turn —
        // the cycle degenerates to one AR step through verify, whose single
        // row the ordinary decode allocation path still covers. A
        // calibration cycle already planned at `l_cap == 0` writes one row
        // too and is left alone.
        if l_cap >= 1 && lookahead_rows > 0 && !step.reserve_cycle_lookahead(lookahead_rows)? {
            tracing::debug!(
                target: "mlx_core::mtp",
                lookahead_rows,
                "DSpark cycle drafted nothing: speculative lookahead reservation \
                 exhausted; AR-decoding instead"
            );
            l_cap = 0;
            measurement_cycle = DsparkMeasurementCycle::None;
        }

        // A thinking cut is a row of this cycle's verify: the cycle keeps its
        // depth, and a probe never times a cycle the cut decides.
        let cut = if tf.is_forcing() {
            None
        } else {
            tracker.thinking_cut()
        };
        if l_cap >= 1 && cut.as_ref().is_some_and(|c| c.touches(l_cap)) {
            measurement_cycle = DsparkMeasurementCycle::None;
        }
        timeline::mark(Mark::Plan);

        let suppressed_open = tracker.suppressed_open_token();
        let tree_max_nodes: usize = 16;
        let tree_max_depth: usize = remaining.saturating_sub(1).min(15);
        // Mirror scheduler admission (`scheduler.rs`): only enter multi-node
        // tree verification when the caller's `mtp_depth` covers the full draft
        // block; pinned shorter `mtp_depth < block_size` (e.g., exclusive
        // ownerless or multimodal turns with `mtp_depth = 1`) must stay on the
        // linear verifier so the per-cycle draft cap is strictly honored.
        let tree_depth_ok = p.mtp_depth >= block_size.max(1);
        let tree_sampled_eligible = !sampling::is_greedy_temperature(tree_temperature)
            && p.repetition_penalty == 1.0
            && p.presence_penalty == 0.0
            && p.frequency_penalty == 0.0
            && (step.supports_sampled_tree_verify() || is_inkling2)
            && step.device_sampled_rows()
            && crate::models::qwen3_5::verify_tree::sampled::sampled_tree_params_supported(p);
        let tree_suppressed_ok =
            suppressed_open.is_none() || !is_inkling2 || step.device_sampled_rows();
        let use_tree = step.supports_tree_verify()
            && tree_depth_ok
            && remaining > 1
            && l_cap >= 1
            && measurement_cycle == DsparkMeasurementCycle::None
            && (tree_greedy_unpenalized || tree_sampled_eligible)
            && tree_suppressed_ok
            && !tf.is_forcing()
            && !cut.as_ref().is_some_and(|c| c.touches(tree_max_depth));

        let (accepted, emit_count, kept_drafts, stop, boundary_id, device_budget_observation) =
            if use_tree {
                let cycle_seed = if tree_sampled_eligible {
                    use rand::RngExt;
                    rng.random::<u64>()
                } else {
                    0
                };
                profiler.begin("dspark_verify");
                let (tree_res, trailing_empty_row_error) = {
                    let _tree_ctx = ActiveTreeVerifyGuard::enter(ActiveTreeVerifyContext {
                        sampling: p.sampling_config.unwrap_or_default(),
                        is_sampled: tree_sampled_eligible,
                        suppressed_open_token: suppressed_open,
                        cycle_seed,
                        stop_tokens: std::sync::Arc::clone(&tree_stop_tokens),
                    });
                    let res = step.verify_tree_greedy(anchor, tree_max_nodes, tree_max_depth);
                    let trailing_err = take_active_tree_trailing_empty_row_error();
                    (res, trailing_err)
                };
                profiler.end();
                let tree_out = tree_res?;
                if tree_out.emitted_tokens.is_empty()
                    || tree_out.accepted_nodes.len() != tree_out.emitted_tokens.len()
                    || tree_out.accepted_nodes[0] != 0
                    || tree_out.emitted_tokens.len() > remaining
                {
                    return Err(Error::from_reason(format!(
                        "DSpark tree verify contract violation: emitted={}, accepted_nodes={:?}, remaining={remaining}",
                        tree_out.emitted_tokens.len(),
                        tree_out.accepted_nodes,
                    )));
                }
                let raw_emitted_len = tree_out.emitted_tokens.len();
                let mut accepted = tree_out.emitted_tokens;
                let mut truncated_by_budget = false;
                let (accepted_drafts_k, boundary_id) = if let Some((setup, close)) = thinking {
                    let budget_limit = thinking_budget_wave_limit(tracker, setup, close, &accepted);
                    if budget_limit < accepted.len() {
                        truncated_by_budget = true;
                        accepted.truncate(budget_limit);
                        let new_k = budget_limit.saturating_sub(1);
                        (new_k, accepted[new_k])
                    } else {
                        let Some(&boundary_id) = accepted.last() else {
                            return Err(Error::from_reason(
                                "DSpark tree verify emitted_tokens unexpectedly empty",
                            ));
                        };
                        (tree_out.accepted_nodes.len() - 1, boundary_id)
                    }
                } else {
                    let budget_limit = tracker.speculative_wave_limit(&accepted);
                    if budget_limit < accepted.len() {
                        truncated_by_budget = true;
                        accepted.truncate(budget_limit);
                        let new_k = budget_limit.saturating_sub(1);
                        (new_k, accepted[new_k])
                    } else {
                        let Some(&boundary_id) = accepted.last() else {
                            return Err(Error::from_reason(
                                "DSpark tree verify emitted_tokens unexpectedly empty",
                            ));
                        };
                        (tree_out.accepted_nodes.len() - 1, boundary_id)
                    }
                };
                let DsparkCycleDecision {
                    emit_count,
                    keep,
                    stop,
                } = clamp_dspark_cycle(
                    generated,
                    &accepted,
                    accepted_drafts_k,
                    p,
                    max_as_usize,
                    eos_id,
                    || {
                        turn_cancelled()
                            || streaming
                                .as_ref()
                                .is_some_and(|s| s.cancelled.load(Ordering::Relaxed))
                    },
                    |token| {
                        turn_token_observer
                            .as_deref_mut()
                            .is_some_and(|observer| observer.observe_token_id(token))
                    },
                );
                if let Some(err_msg) = trailing_empty_row_error {
                    let prefix_ends_or_cuts = stop.is_some()
                        || generated.len().saturating_add(emit_count) >= max_as_usize
                        || truncated_by_budget
                        || emit_count < raw_emitted_len
                        || reasoning_tracker_cuts_after_prefix(tracker, &accepted[..emit_count]);
                    if !prefix_ends_or_cuts {
                        crate::array::synchronize();
                        let _ = step.commit_tree(&[], false);
                        return Err(Error::from_reason(err_msg));
                    }
                }
                let kept_drafts = keep - 1;
                timeline::cycle_counts(tree_out.draft_count, accepted_drafts_k, emit_count);
                timeline::mark(Mark::StopClamp);
                let keep_nodes = &tree_out.accepted_nodes[..keep];
                let keep_contiguous = if keep == tree_out.accepted_nodes.len() {
                    tree_out.is_contiguous_prefix
                } else {
                    keep_nodes.iter().enumerate().all(|(i, &n)| n == i)
                };
                profiler.begin("dspark_commit");
                let commit_res = step.commit_tree(keep_nodes, keep_contiguous);
                profiler.end();
                commit_res?;
                if tree_out.draft_count >= 1 {
                    profiler.record_mtp_cycle(
                        tree_out.draft_count,
                        tree_out.accepted_draft_count.min(accepted_drafts_k),
                    );
                }
                (accepted, emit_count, kept_drafts, stop, boundary_id, None)
            } else {
                // `L_cap == 0` (remaining == 1): skip propose entirely — the cycle
                // degenerates to a single AR step THROUGH verify (verify_ids =
                // [anchor] only), keeping the anchor's K/V write on the one path.
                let mut proposal = if l_cap >= 1 {
                    profiler.begin("dspark_propose");
                    let res = step.propose(anchor, l_cap, p, rng);
                    profiler.end();
                    res?
                } else {
                    DsparkProposal {
                        draft_ids: Vec::new(),
                        device_draft_ids: None,
                        device_draft_sparse: None,
                        draft_dists: Vec::new(),
                        draft_sparse_dists: Vec::new(),
                        keep_probabilities: None,
                    }
                };
                // Contract enforcement at the proposal boundary: `propose` may
                // return FEWER than `l_cap` (confidence truncation), NEVER more. An
                // over-long block would inflate the verify write past the
                // `remaining - 1` budget cap's target-cache slot expectations, and
                // the stop-clamp runs AFTER verify so it cannot un-write those
                // slots — a hard error surfaces the stepper bug instead of masking
                // it.
                let proposed_len = proposal.draft_len()?;
                if proposed_len > l_cap {
                    return Err(Error::from_reason(format!(
                        "DSpark propose over-returned: {proposed_len} draft tokens for a cap of {l_cap} \
                 (the DsparkStepper::propose contract allows fewer, never more)"
                    )));
                }
                // At row 0 the end tokens are the first proposals; the cycle then
                // verifies host ids.
                let touched = cut.as_ref().is_some_and(|c| c.touches(proposed_len));
                if touched && let Some(c) = cut.as_ref() {
                    proposal.materialize_draft_ids_only()?;
                    proposal.replace_prefix(c.proposals(proposed_len))?;
                }

                if measurement_cycle == DsparkMeasurementCycle::None
                    && proposed_len > 0
                    && let (Some(policy), Some(confidence)) =
                        (&mut verification_budget, &proposal.keep_probabilities)
                {
                    let proposal_ns = cycle_started_at.map_or(0, |t| {
                        t.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
                    });
                    if let Some(keep) = policy.choose(confidence, proposal_ns) {
                        if keep == 0 {
                            step.enter_ar_fallback()?;
                        }
                        proposal.truncate(keep);
                    }
                }
                let draft_len = proposal.draft_len()?;
                let replaced = cut.as_ref().map_or(0, |c| c.replaced(draft_len));
                timeline::mark(Mark::DraftPost);

                profiler.begin("dspark_verify");
                // The one-token calibration path deliberately omits speculative
                // rollback snapshotting, but still builds the ordinary tapped target
                // graph needed to seed the following speculative cycle. Start the AR
                // timer immediately before that method: target graph construction and
                // dispatch, GPU force, and sampling are measured; only draft-context
                // fusion in `commit_ar_probe` remains outside it.
                let verify_started_at =
                    (measurement_cycle != DsparkMeasurementCycle::None).then(Instant::now);
                let ar_probe_started_at = (measurement_cycle == DsparkMeasurementCycle::ArProbe)
                    .then_some(verify_started_at)
                    .flatten();
                // Teacher forcing: the reference continuation replaces the drafts as
                // the verify input, through the same host verify path.
                let tf_ids = tf.verify_ids(generated, anchor, draft_len)?;
                let temperature = p.sampling_config.and_then(|c| c.temperature).unwrap_or(1.0);
                let penalties_no_op = p.repetition_penalty == 1.0
                    && p.presence_penalty == 0.0
                    && p.frequency_penalty == 0.0;
                let use_fused_greedy = step.supports_fused_greedy_verify()
                    && measurement_cycle != DsparkMeasurementCycle::ArProbe
                    && tf_ids.is_none()
                    && suppressed_open.is_none()
                    && !(!touched && step.device_verification_budget().is_some())
                    && sampling::is_greedy_temperature(temperature)
                    && penalties_no_op;

                let mut device_budget_observation = None;
                let accept_res = if use_fused_greedy {
                    let argmax_res = if let Some(device_ids) = proposal.device_draft_ids.as_ref() {
                        let anchor_arr = MxArray::from_int32(&[anchor as i32], &[1])?;
                        let ids = MxArray::concatenate(&anchor_arr, device_ids, 0)?;
                        step.verify_device_greedy(&ids)
                    } else {
                        let mut verify_ids: Vec<u32> = Vec::with_capacity(1 + draft_len);
                        verify_ids.push(anchor);
                        verify_ids.extend(proposal.draft_ids.iter().map(|&id| id as u32));
                        step.verify_greedy(&verify_ids)
                    };
                    profiler.end();
                    let argmax_arr = argmax_res?;
                    profiler.begin("dspark_accept");
                    let res = accept_dspark_greedy_argmax(&argmax_arr, &mut proposal, cut.as_ref());
                    profiler.end();
                    res
                } else {
                    let verify_res = if measurement_cycle == DsparkMeasurementCycle::ArProbe {
                        step.verify_ar_probe(anchor)
                    } else if let Some(ids) = tf_ids.as_ref() {
                        step.verify(ids)
                    } else if let Some(device_ids) = proposal.device_draft_ids.as_ref() {
                        // Device-resident proposal: anchor + draft path enter the target
                        // graph without a host round-trip (the acceptance eval below
                        // remains the cycle's single materialization point).
                        let anchor_arr = MxArray::from_int32(&[anchor as i32], &[1])?;
                        let ids = MxArray::concatenate(&anchor_arr, device_ids, 0)?;
                        step.verify_device(&ids)
                    } else {
                        let mut verify_ids: Vec<u32> = Vec::with_capacity(1 + draft_len);
                        verify_ids.push(anchor);
                        verify_ids.extend(proposal.draft_ids.iter().map(|&id| id as u32));
                        step.verify(&verify_ids)
                    };
                    profiler.end();
                    let verify_out = verify_res?;
                    let logits = if tf_ids.is_none()
                        && let Some(open_id) = suppressed_open
                    {
                        mask_suppressed_token(&verify_out.logits, open_id)?
                    } else {
                        verify_out.logits
                    }; // [1, 1+L, vocab]

                    // Acceptance: `k` accepted drafts (prefix of `draft_ids`) + ONE
                    // boundary token (bonus on full accept, residual on rejection).
                    profiler.begin("dspark_accept");
                    let res = if tf_ids.is_some() {
                        tf.accept(&logits, &mut proposal, generated)
                    } else if !touched && let Some(budget) = step.device_verification_budget() {
                        if !sampling::is_greedy_temperature(temperature) || !penalties_no_op {
                            return Err(Error::from_reason(
                                "device verification budgeting requires unpenalized greedy acceptance",
                            ));
                        }
                        accept_device_budgeted_greedy(&logits, &mut proposal, budget).map(
                            |(k, token, rows, raw)| {
                                device_budget_observation = Some((rows, raw));
                                (k, token)
                            },
                        )
                    } else {
                        let rows_route = step.device_sampled_rows();
                        let submitted = if rows_route {
                            submit_sampled_rows(&logits, &proposal, p, rng)
                        } else {
                            Ok(None)
                        };
                        match submitted {
                            Err(error) => Err(error),
                            Ok(Some(rows)) => MxArray::eval_arrays_with_context(
                                &[rows.records()],
                                "speculative_sampled_rows",
                            )
                            .and_then(|()| {
                                timeline::mark(Mark::VerifyWait);
                                rows.accept(&mut proposal, cut.as_ref())
                            }),
                            Ok(None)
                                if !touched
                                    && draft_len > 0
                                    && !sampling::is_greedy_temperature(temperature)
                                    && penalties_no_op
                                    && proposal.device_draft_sparse.is_some() =>
                            {
                                accept_device_sampled(&logits, &mut proposal, p, rng)
                            }
                            Ok(None) => accept_dspark_proposal_with_prompt_len(
                                &logits,
                                &mut proposal,
                                hist,
                                prompt_len,
                                p,
                                rng,
                                cut.as_ref(),
                            ),
                        }
                    };
                    profiler.end();
                    res
                };
                let (accepted_drafts_k, boundary_id) = accept_res?;
                timeline::mark(Mark::Accept);
                // Acceptance has forced the verify graph. Back-fill a device proposal
                // now so commit can reuse the engine's exact verify provenance instead
                // of reading the concatenated verify input from the device again. The
                // ordinary accept paths already did this. Keep `device_draft_sparse`
                // off CPU — it is never read after acceptance.
                proposal.materialize_draft_ids_only()?;
                let verify_ns = if measurement_cycle == DsparkMeasurementCycle::ArProbe {
                    verify_started_at.map_or(0, |t| {
                        t.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
                    })
                } else {
                    0
                };
                // Acceptance's token read has now fully forced the target graph.
                // AR measures from immediately before its dedicated target forward;
                // speculative probes retain the whole-cycle propose+verify timer.
                // Both stop before their respective commit/materialization handling.
                let precommit_wall_ns = if measurement_cycle == DsparkMeasurementCycle::ArProbe {
                    ar_probe_started_at.or(cycle_started_at).map_or(0, |t| {
                        t.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
                    })
                } else {
                    0
                };

                let mut accepted: Vec<u32> = Vec::with_capacity(accepted_drafts_k + 1);
                accepted.extend(
                    proposal.draft_ids[..accepted_drafts_k]
                        .iter()
                        .map(|&id| id as u32),
                );
                accepted.push(boundary_id);

                let (accepted_drafts_k, boundary_id) = if !tf.is_forcing()
                    && let Some((setup, close)) = thinking
                {
                    let budget_limit = thinking_budget_wave_limit(tracker, setup, close, &accepted);
                    if budget_limit < accepted.len() {
                        accepted.truncate(budget_limit);
                        let new_k = budget_limit.saturating_sub(1);
                        (new_k, accepted[new_k])
                    } else {
                        (accepted_drafts_k, boundary_id)
                    }
                } else {
                    (accepted_drafts_k, boundary_id)
                };

                // STOP-CLAMP BEFORE COMMIT: walk the accepted list simulating the
                // history, replaying `run_mtp_turn`'s emit-loop per-token check
                // order (budget-before-push → push → cancel → EOS/extra-EOS →
                // repetition) so the stop decision is byte-equivalent — but taken
                // BEFORE `commit`, so the stepper keeps exactly the emitted
                // prefix's K/V and never needs a post-commit rollback. The
                // EOS/repetition/cancel cuts are INCLUSIVE of the tripping token;
                // the budget cut is EXCLUSIVE (mtp checks the budget before the
                // push).
                let DsparkCycleDecision {
                    emit_count,
                    keep,
                    stop,
                } = clamp_dspark_cycle(
                    generated,
                    &accepted,
                    accepted_drafts_k,
                    p,
                    max_as_usize,
                    eos_id,
                    || {
                        turn_cancelled()
                            || streaming
                                .as_ref()
                                .is_some_and(|s| s.cancelled.load(Ordering::Relaxed))
                    },
                    |token| {
                        turn_token_observer
                            .as_deref_mut()
                            .is_some_and(|observer| observer.observe_token_id(token))
                    },
                );
                let kept_drafts = keep - 1;
                timeline::cycle_counts(draft_len, accepted_drafts_k, emit_count);
                timeline::mark(Mark::StopClamp);
                let verified_ids = tf_ids.unwrap_or_else(|| {
                    let mut verified_ids = Vec::with_capacity(1 + draft_len);
                    verified_ids.push(anchor);
                    verified_ids.extend(proposal.draft_ids.iter().map(|&id| id as u32));
                    verified_ids
                });
                profiler.begin("dspark_commit");
                let commit_res = if measurement_cycle == DsparkMeasurementCycle::ArProbe {
                    if keep != 1 || draft_len != 0 {
                        Err(Error::from_reason(format!(
                            "DSpark AR probe contract violation: keep={keep}, draft_len={draft_len}"
                        )))
                    } else {
                        step.commit_ar_probe()
                    }
                } else {
                    step.commit_with_provenance(keep, 1 + draft_len, &verified_ids)
                };
                profiler.end();
                commit_res?;
                let device_budget_observation = match device_budget_observation {
                    Some((rows, raw_matches)) => {
                        // Charge this cycle's committed GPU work before host-only emission.
                        // Boundary submission includes the rollback and draft-context roots.
                        let boundary = MxArray::from_int32(&[boundary_id as i32], &[1])?;
                        profiler.begin("dspark_eval_boundary");
                        step.eval_boundary(&boundary);
                        profiler.end();
                        crate::array::synchronize();
                        let milliseconds =
                            cycle_started_at.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
                        Some((rows, raw_matches, milliseconds))
                    }
                    None => None,
                };
                if tf.is_forcing() {
                    tf.end_cycle(
                        cycle_started_at.map_or_else(std::time::Duration::default, |t| t.elapsed()),
                    );
                }
                let break_even_decision = if stop.is_some() {
                    None
                } else {
                    match measurement_cycle {
                        DsparkMeasurementCycle::None => None,
                        DsparkMeasurementCycle::ArProbe => {
                            // Build/materialize the context needed by the following
                            // speculative probes, but deliberately exclude that
                            // draft-only calibration cost from target-AR throughput.
                            step.materialize_adaptive_state()?;
                            if let Some(policy) = verification_budget.as_mut() {
                                policy.record(0, verify_ns);
                            }
                            break_even.record_cycle(
                                measurement_cycle,
                                precommit_wall_ns,
                                (accepted_drafts_k + 1) as u32,
                            )
                        }
                        DsparkMeasurementCycle::SpecProbe => {
                            // Include this cycle's own context append. Without the
                            // eval, MLX would charge it to the next proposal and make
                            // the two probe timings order-dependent.
                            step.materialize_adaptive_state()?;
                            if let Some(policy) = verification_budget.as_mut() {
                                // Include rollback, durable settlement and this cycle's
                                // context append. Only calibration forces this boundary;
                                // steady-state proposals retain their asynchronous graph.
                                policy.record(
                                    draft_len,
                                    verify_started_at.map_or(0, |t| {
                                        t.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
                                    }),
                                );
                            }
                            let wall_ns = cycle_started_at.map_or(0, |t| {
                                t.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
                            });
                            break_even.record_cycle(
                                measurement_cycle,
                                wall_ns,
                                (accepted_drafts_k + 1) as u32,
                            )
                        }
                    }
                };

                if let Some(decision) = break_even_decision {
                    if decision.choice == DsparkBreakEvenChoice::FallBackToAr {
                        step.enter_ar_fallback()?;
                    }
                    tracing::info!(
                        target: "mlx_core::inference",
                        event = "dspark_break_even_decision",
                        decision = match decision.choice {
                            DsparkBreakEvenChoice::KeepSpeculation => "keep_speculation",
                            DsparkBreakEvenChoice::FallBackToAr => "target_only_ar",
                        },
                        ar_tokens_per_second = decision.ar_tokens_per_second,
                        spec_tokens_per_second = decision.spec_tokens_per_second,
                        spec_tokens = decision.spec_tokens,
                        spec_cycles = decision.spec_cycles,
                        minimum_speedup = DSPARK_BREAK_EVEN_MIN_SPEEDUP,
                        "DSpark break-even decision"
                    );
                }

                // Per-cycle acceptance stats: DRAFTED depth `L` and accepted draft
                // count `k` — the same argument semantics as `run_mtp_cycle`'s
                // `record_mtp_cycle(effective_depth, accepted_drafts)` (boundary
                // excluded from both). Degenerate `L == 0` cycles are plain AR
                // steps and are NOT recorded, nor are end tokens that replaced
                // proposals.
                if draft_len - replaced >= 1 {
                    profiler.record_mtp_cycle(
                        draft_len - replaced,
                        accepted_drafts_k.saturating_sub(replaced),
                    );
                }
                (
                    accepted,
                    emit_count,
                    kept_drafts,
                    stop,
                    boundary_id,
                    device_budget_observation,
                )
            };

        // Emit the clamped prefix — `run_mtp_turn`'s emit-block bookkeeping
        // (push / observe / detok / emitter), with the stop checks already
        // resolved by the clamp above and NO per-token cancel check (see
        // the divergence note at the loop top). Cancel parity: the token on
        // which the clamp observed the cancel is committed but NOT streamed,
        // matching the mtp emit arm's break-before-detok.
        timeline::mark(Mark::PostCommit);
        profiler.begin("dspark_emit_loop");
        for (idx, &tok_id) in accepted[..emit_count].iter().enumerate() {
            generated.push(tok_id);
            hist.push(tok_id);
            profiler.step();
            let _is_reasoning = tracker.observe_token(tok_id);
            if let Some(s) = streaming.as_mut() {
                *s.last_is_reasoning = _is_reasoning;
                if matches!(stop, Some(CycleStop::Cancelled)) && idx + 1 == emit_count {
                    continue;
                }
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
        }
        profiler.end();
        if step.supports_tree_verify() && emit_count > 0 {
            step.observe_emitted_tokens(&accepted[..emit_count]);
        }
        timeline::mark(Mark::Emit);

        // Bound allocator cache growth at the established token cadence.
        // On both CUDA and Metal, soft-trim oldest LRU buffers with 2x
        // hysteresis without synchronizing GPU streams or invoking WDDM
        // `cudaMemPoolTrimTo(0)`.
        if generated.len() >= last_clear_at + 256 {
            profiler.begin("dspark_cache_clear");
            let freed = crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Decode);
            profiler.end();
            if freed > 0 {
                timeline::mark(Mark::CacheClear);
            }
            last_clear_at = generated.len();
        }

        // `last_in_cache` invariant: true iff the LAST emitted token's K/V
        // is in the target cache — i.e. it is one of the `kept_drafts`
        // slots. `emit_count == k + 1` (full emit incl. boundary) on every
        // non-stop cycle → false; in-cycle stop tokens are never kept (the
        // AR-parity exclusion above) → false on every stop cut, whether the
        // stop token was an accepted draft or the boundary.
        last_in_cache = emit_count <= kept_drafts;

        if let Some(kind) = stop {
            if let Some((rows, raw_matches, milliseconds)) = device_budget_observation {
                step.observe_device_verification(rows, raw_matches, milliseconds)?;
            }
            match kind {
                CycleStop::Length => {
                    if reason.is_empty() {
                        *reason = String::from("length");
                    }
                }
                CycleStop::Stop => *reason = String::from("stop"),
                CycleStop::Cancelled => *reason = String::from("cancelled"),
                CycleStop::Repetition(r) => *reason = r.to_string(),
            }
            profiler.end();
            break;
        }

        // Continue: the boundary becomes the next cycle's anchor.
        anchor = boundary_id;
        if device_budget_observation.is_none() {
            let y_arr = MxArray::from_int32(&[boundary_id as i32], &[1])?;
            profiler.begin("dspark_eval_boundary");
            step.eval_boundary(&y_arr);
            profiler.end();
        }
        if let Some((rows, raw_matches, milliseconds)) = device_budget_observation {
            step.observe_device_verification(rows, raw_matches, milliseconds)?;
        }
        profiler.end();
        timeline::mark(Mark::BoundarySubmit);
    }

    step.finish()?;
    tf.finish(generated, max)?;
    profiler.snapshot_memory_after();
    profiler.report();

    Ok(DsparkTurnOutcome { last_in_cache })
}

/// Sub-trait for a family whose DSpark speculative turn runs against the
/// target's PAGED KV state: [`PagedBackend`]'s turn lifecycle (prime →
/// prefill → reconcile → finalize → save) with [`DsparkBackend`]'s
/// propose/verify stepper in place of the autoregressive decode loop.
mod paged_dspark_vis {
    use super::*;

    /// Target-side paged-KV speculative hooks shared by `run_paged_dspark_turn`.
    ///
    /// Production implementation: gemma4 (`models::gemma4::dspark_decode`).
    pub trait PagedDsparkBackend: PagedBackend + DsparkBackend {
        /// [`PagedBackend::paged_prefill`] with the draft's per-turn state built
        /// alongside it, stashed for [`DsparkBackend::begin_dspark_decode`] to
        /// take.
        ///
        /// Target-side compute must be byte-identical to the plain paged
        /// prefill — the T=0 oracle compares the speculative and autoregressive
        /// lanes on the same prompt — so the draft side rides the SAME chunk
        /// walk rather than a second one.
        fn paged_prefill_with_draft_state(
            &mut self,
            suffix_tokens: &[u32],
            prefix: &Self::PrefixState,
            stream: Stream,
        ) -> Result<MxArray>;

        /// The per-cycle drafted-block cap (the drafter's own block width), and
        /// the quantity the turn's lookahead reservation is sized from.
        fn dspark_block_size(&self) -> Result<usize>;

        /// The paged sequence this turn owns. Diagnostic only: it names the
        /// sequence in the abandoned-epilogue report.
        fn paged_spec_seq_id(&self) -> u32;

        /// The turn's prime: [`PagedBackend::prime_prefix_state`] unless the
        /// family reuses a prefix only together with its draft state.
        fn prime_dspark_prefix_state(
            &mut self,
            tokens: &[u32],
            reuse_cache: bool,
            cache_salt: u64,
        ) -> Result<Self::PrefixState> {
            self.prime_prefix_state(tokens, reuse_cache, 0, &[], cache_salt)
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use paged_dspark_vis::PagedDsparkBackend;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use paged_dspark_vis::PagedDsparkBackend;

/// Drive one PAGED DSpark speculative whole turn.
///
/// MIRRORS [`crate::engine::paged_turn::run_paged_turn`] hook for hook —
/// prime → prefill → first-token sample → decode → materialize-final →
/// end-decode → epilogue — substituting the tapped prefill and
/// [`run_dspark_turn`] for the plain prefill and `run_decode_loop`. The
/// turn tail is literally the autoregressive one: the same
/// [`DecodeStep::materialize_final`] and [`DecodeStep::end_decode`] calls
/// on the same [`PagedBackend::begin_paged_decode`] stepper, so a
/// speculative turn cannot end on a frontier the autoregressive turn would
/// have settled. The epilogue is not called directly: [`SpecTurnEpilogue`]
/// is minted here and is the only way to reach it (L-EPILOGUE).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn run_paged_dspark_turn<B: PagedDsparkBackend>(
    backend: &mut B,
    args: &mut WholeTurnArgs<'_>,
) -> Result<TurnOutput> {
    run_paged_dspark_turn_inner(backend, args)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn run_paged_dspark_turn<B: PagedDsparkBackend>(
    backend: &mut B,
    args: &mut WholeTurnArgs<'_>,
) -> Result<TurnOutput> {
    run_paged_dspark_turn_inner(backend, args)
}

fn run_paged_dspark_turn_inner<B: PagedDsparkBackend>(
    backend: &mut B,
    args: &mut WholeTurnArgs<'_>,
) -> Result<TurnOutput> {
    let tokenizer = args.tokenizer.clone();
    let eos_id = args.eos_id;
    let thinking = args.thinking;
    let is_delta = args.plan.is_delta;
    let is_streaming = args.sink.is_some();
    let close = backend.think_end_for_turn(args.config, &tokenizer);

    // The session core's params (a family's context preflight may have
    // clamped them), plus the stop-set `run_dspark_turn` reads from
    // `ChatParams::extra_eos_ids` (the autoregressive loops thread it as a
    // separate argument instead).
    let mut p = args.params.clone();
    p.extra_eos_ids = backend.extra_eos_ids();
    let report_perf = p.report_performance || p.perf_metrics;
    let max_new_tokens = match backend.context_token_limit() {
        Some(limit) => p
            .max_new_tokens
            .min(i32::try_from((limit + 1).saturating_sub(args.tokens.len())).unwrap_or(i32::MAX)),
        None => p.max_new_tokens,
    };
    let reuse_cache = if is_delta { true } else { p.reuse_cache };
    let block_size = backend.dspark_block_size()?;

    let generation_start = report_perf.then(Instant::now);
    let mut first_token_instant: Option<Instant> = None;

    // L-EPILOGUE: from here the turn owes exactly one epilogue, and this
    // token is the only handle to it.
    let epilogue = SpecTurnEpilogue::begin(backend.paged_spec_seq_id());

    backend.set_generation_suffix(tokenizer.generation_suffix(args.config).ok().flatten());
    let prefix = match backend.prime_dspark_prefix_state(args.tokens, reuse_cache, p.cache_salt) {
        Ok(prefix) => prefix,
        Err(error) => {
            epilogue.abort(backend);
            return Err(error);
        }
    };
    let effective_cached_prefix_len = prefix.effective_cached_prefix_len();
    let suffix_len = prefix.suffix_len();
    if suffix_len == 0 {
        epilogue.abort(backend);
        return Err(Error::from_reason(
            "run_paged_dspark_turn: empty prefill suffix (prime_prefix_state must cap cached \
             prefix at len-1)",
        ));
    }
    let suffix = &args.tokens[effective_cached_prefix_len..];

    let mut token_history: Vec<u32> = args.tokens.to_vec();
    let mut generated_tokens: Vec<u32> =
        Vec::with_capacity(generated_capacity_hint(max_new_tokens));
    let mut finish_reason = String::from("length");

    let generation_stream = Stream::generation();
    let _wired_ctx = backend
        .wired_limit_bytes()
        .map(|bytes| crate::stream::WiredLimitContext::new(bytes, vec![generation_stream]));

    let mut profiler = DecodeProfiler::new_for_turn(
        backend.profiler_label(is_delta, is_streaming),
        backend.family_name(),
        p.perf_metrics,
        report_perf,
    );
    profiler.set_prompt_tokens(suffix_len as u32);
    profiler.snapshot_memory_before();

    let mut reasoning_tracker = ReasoningTracker::from_setup(&thinking, &close);
    let stream_skip_special = backend.stream_skip_special_tokens();
    // One streaming bundle — detokenizer + cursors + emitter — built only
    // when a sink exists so the sync path never runs the emitter hook.
    let mut turn_streaming = args
        .sink
        .map(|_| TurnStreaming::new(backend, &*tokenizer, thinking.enabled, stream_skip_special));
    let turn_token_observer = backend.turn_token_observer();

    profiler.begin_prefill();
    let last_logits =
        match backend.paged_prefill_with_draft_state(suffix, &prefix, generation_stream) {
            Ok(logits) => logits,
            Err(error) => {
                epilogue.abort(backend);
                return Err(error);
            }
        };
    profiler.end_prefill();

    let last_logits = match apply_all_penalties_with_prompt_len(
        last_logits,
        &token_history,
        token_history.len(),
        &p,
    )
    .and_then(|logits| apply_suppressed_open_token(logits, &reasoning_tracker))
    {
        Ok(logits) => logits,
        Err(error) => {
            epilogue.abort(backend);
            return Err(error);
        }
    };
    let y = match sampling::sample(&last_logits, p.sampling_config) {
        Ok(y) => y,
        Err(error) => {
            epilogue.abort(backend);
            return Err(error);
        }
    };
    y.eval();
    if report_perf {
        first_token_instant = Some(Instant::now());
    }
    crate::array::synchronize();
    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);

    let mut rng = rand::rng();
    let outcome = {
        let streaming_ctx = turn_streaming
            .as_mut()
            .and_then(|ts| ts.ctx(args.sink, args.cancelled));
        run_dspark_turn(
            backend,
            &mut rng,
            DsparkTurnArgs {
                y,
                block_size,
                params: &p,
                reasoning_tracker: &mut reasoning_tracker,
                thinking: Some((thinking, &close)),
                profiler: &mut profiler,
                max_new_tokens,
                eos_id,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf,
                generation_stream,
                cancel_flag: args.cancelled,
                turn_token_observer,
            },
            streaming_ctx,
        )
    };
    let outcome = match outcome {
        Ok(outcome) => Some(outcome),
        Err(error) => {
            if let Err(error) =
                crate::engine::paged_turn::vacated_stop(error, &generated_tokens, args.sink)
            {
                epilogue.abort(backend);
                return Err(error);
            }
            finish_reason = "cancelled".to_string();
            None
        }
    };

    // The autoregressive lane's turn tail, unchanged. LENGTH exits keep
    // every token, so the last one's K/V must exist for the adapter cursor
    // to equal the saved history — a kept accepted draft already has it, a
    // cycle boundary never does. `end_decode` then settles the frontier that
    // row moved: the per-cycle settles inside `run_dspark_turn` stop at the
    // last COMMIT, so without this the sliding prune and the cold-rung walk
    // would never see the final token.
    let tail: Result<()> = match &outcome {
        Some(outcome) => (|| {
            let mut step = backend.begin_paged_decode()?;
            if finish_reason == "length"
                && !outcome.last_in_cache
                && let Some(&final_token) = generated_tokens.last()
            {
                step.materialize_final(final_token)?;
            }
            step.end_decode()
        })(),
        None => Ok(()),
    };
    if let Err(error) = tail {
        epilogue.abort(backend);
        return Err(error);
    }

    let finish = if outcome.is_some() {
        SpecTurnEpilogue::finish::<B>
    } else {
        SpecTurnEpilogue::vacated::<B>
    };
    finish(
        epilogue,
        backend,
        FinishPagedTurnArgs {
            tokenizer: &tokenizer,
            params: &p,
            config: args.config,
            thinking,
            is_delta,
            reuse_cache,
            prompt_tokens: args.tokens,
            effective_cached_prefix_len,
            suffix_len,
            generated_tokens: &generated_tokens,
            finish_reason,
            retain_final_length_token: true,
            generation_start,
            first_token_instant,
            reasoning: reasoning_tracker.outcome(),
            profiler: &profiler,
            stream_skip_special,
            // The epilogue takes scalar copies — the same defaults the
            // locals had when the (sink-less) sync path never created a
            // streaming bundle.
            streamed_text_len: turn_streaming.as_ref().map_or(0, |ts| ts.streamed_text_len),
            last_is_reasoning: turn_streaming
                .as_ref()
                .map_or(thinking.enabled, |ts| ts.last_is_reasoning),
            sink: args.sink,
            emitter: turn_streaming.map(|ts| ts.emitter),
            turn_history_pin: crate::tokenizer::turn_history::TurnHistoryPin::Ambient,
            ttft_parts_ms: None,
            decode_gap_causes: None,
            pool_grow: None,
            prefix_match_source: prefix.prefix_match_source(),
        },
    )
}

/// Build parallel-infill query token ids: `[anchor, mask, ..., mask]` with
/// `1 + draft_len` entries for DFlash / DFlash2 drafters.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn parallel_query_ids(anchor: u32, mask: usize, draft_len: usize) -> Vec<i32> {
    parallel_query_ids_impl(anchor, mask, draft_len)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parallel_query_ids(anchor: u32, mask: usize, draft_len: usize) -> Vec<i32> {
    parallel_query_ids_impl(anchor, mask, draft_len)
}

fn parallel_query_ids_impl(anchor: u32, mask: usize, draft_len: usize) -> Vec<i32> {
    let mut ids = Vec::with_capacity(draft_len.saturating_add(1));
    ids.push(anchor as i32);
    ids.resize(draft_len.saturating_add(1), mask as i32);
    ids
}

/// Non-causal sliding-window attention mask `[1, 1, query_len, key_len]` for
/// parallel-infill drafters whose keys span `key_base..key_base+key_len`.
/// Returns `Ok(None)` when every key already falls inside `window`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn non_causal_sliding_mask(
    query_base: i32,
    query_len: i64,
    key_base: i32,
    key_len: i64,
    window: i64,
) -> Result<Option<MxArray>> {
    sliding_window_mask(query_base, query_len, key_base, key_len, window, false)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn non_causal_sliding_mask(
    query_base: i32,
    query_len: i64,
    key_base: i32,
    key_len: i64,
    window: i64,
) -> Result<Option<MxArray>> {
    sliding_window_mask(query_base, query_len, key_base, key_len, window, false)
}

/// Sliding-window attention mask `[1, 1, query_len, key_len]` for DFlash2
/// drafters whose keys span `key_base..key_base+key_len`.
///
/// - Non-causal (`causal == false`): visible iff `query_pos - key_pos < window`;
///   returns `Ok(None)` when `key_len <= window`.
/// - Causal (`causal == true`): visible iff `0 <= query_pos - key_pos < window`.
///   Whenever `query_len > 1`, an explicit lower-triangular causal sliding mask
///   is ALWAYS built, even when `key_len <= window` or the window is empty
///   (`BlockKeys::Alone`, `key_len = 8`).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn sliding_window_mask(
    query_base: i32,
    query_len: i64,
    key_base: i32,
    key_len: i64,
    window: i64,
    causal: bool,
) -> Result<Option<MxArray>> {
    sliding_window_mask_impl(query_base, query_len, key_base, key_len, window, causal)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sliding_window_mask(
    query_base: i32,
    query_len: i64,
    key_base: i32,
    key_len: i64,
    window: i64,
    causal: bool,
) -> Result<Option<MxArray>> {
    sliding_window_mask_impl(query_base, query_len, key_base, key_len, window, causal)
}

fn sliding_window_mask_impl(
    query_base: i32,
    query_len: i64,
    key_base: i32,
    key_len: i64,
    window: i64,
    causal: bool,
) -> Result<Option<MxArray>> {
    if !causal {
        if key_len <= window {
            return Ok(None);
        }
    } else if query_len <= 1
        && i64::from(query_base) - i64::from(key_base) < window
        && i64::from(key_base) + key_len - 1 <= i64::from(query_base)
    {
        return Ok(None);
    }
    let queries = MxArray::arange(
        f64::from(query_base),
        f64::from(query_base) + query_len as f64,
        Some(1.0),
        Some(crate::array::DType::Int32),
    )?
    .reshape(&[query_len, 1])?;
    let keys = MxArray::arange(
        f64::from(key_base),
        f64::from(key_base) + key_len as f64,
        Some(1.0),
        Some(crate::array::DType::Int32),
    )?
    .reshape(&[1, key_len])?;
    let distance = queries.sub(&keys)?;
    let window_i32 = i32::try_from(window).unwrap_or(i32::MAX);
    let window = MxArray::scalar_int(window_i32)?;
    let in_window = distance.less(&window)?;
    let visible = if causal {
        in_window.logical_and(&distance.greater_equal(&MxArray::scalar_int(0)?)?)?
    } else {
        in_window
    };
    Ok(Some(visible.reshape(&[1, 1, query_len, key_len])?))
}

mod flat_dspark_vis {
    use super::*;

    /// Per-turn prefix plan returned by [`FlatDsparkBackend::prepare_flat_dspark_turn`].
    pub struct FlatDsparkPrefix {
        /// Tokens to prefill on this turn (full prompt on cold/miss, suffix on hit/delta).
        pub prefill_tokens: Vec<u32>,
        /// Number of prompt tokens served from cache (reported in `ChatResult.cached_tokens`).
        pub cached_prefix_len: usize,
        /// Prior live history length on delta turns (used for streaming delta prompt accounting).
        pub prior_cached_len: usize,
        /// Hard per-cycle draft block cap passed to [`run_dspark_turn`].
        pub block_size: usize,
    }

    /// Sub-trait for a family whose flat-KV draft speculative turn runs through
    /// [`run_flat_dspark_turn`] instead of duplicating the prefill/sample/loop/save/finalize
    /// boilerplate (Gemma4 Assistant, Muse-Glimmer DFlash, Qwen4Exp flat DFlash2).
    pub trait FlatDsparkBackend: DsparkBackend {
        /// Whether [`run_flat_dspark_turn`] overwrites `result.thinking_enabled` with
        /// `backend.public_thinking_enabled(args.config)` after `finalize_turn`.
        /// Families under `ThinkingPolicy::AlwaysOnBudgetFromEffort` (Muse-Glimmer) set
        /// this to `false` to preserve `args.thinking.enabled`.
        const OVERWRITE_THINKING_ENABLED: bool = true;

        /// Validate prompt/draft/cancel state and resolve the prefix vs. prefill suffix.
        ///
        /// Errors returned here do NOT invoke [`Self::fail_closed_flat_dspark`] so a
        /// pre-prefill cancel preserves the live session; backends that mutate state
        /// before failing here (e.g. `draft_taps_on`) must fail-close themselves.
        fn prepare_flat_dspark_turn(
            &mut self,
            tokens: &[u32],
            params: &ChatParams,
            is_delta: bool,
        ) -> Result<FlatDsparkPrefix>;

        /// Run the flat target prefill alongside draft-state capture and stash the
        /// per-turn draft state for [`DsparkBackend::begin_dspark_decode`].
        fn flat_prefill_with_draft_state(
            &mut self,
            prefix: &FlatDsparkPrefix,
            stream: Stream,
        ) -> Result<MxArray>;

        /// Post-prefill cache evaluation hook (default: `self.eval_caches()`).
        fn eval_after_flat_prefill(&self) -> Result<()> {
            self.eval_caches()
        }

        /// Fail closed after any error between prefill start and save completion.
        fn fail_closed_flat_dspark(&mut self, error: Error) -> Error;

        /// Persist post-turn cache/history state (including optional length-exit
        /// final-token materialization and draft-tap teardown).
        #[allow(clippy::too_many_arguments)]
        fn finish_flat_dspark_turn(
            &mut self,
            tokens: &[u32],
            generated_tokens: &[u32],
            finish_reason: &str,
            last_in_cache: bool,
            is_delta: bool,
            reuse_cache: bool,
            stream: Stream,
        ) -> Result<()>;
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use flat_dspark_vis::{FlatDsparkBackend, FlatDsparkPrefix};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use flat_dspark_vis::{FlatDsparkBackend, FlatDsparkPrefix};

/// Drive one FLAT-KV DSpark / DFlash / Assistant speculative whole turn,
/// supporting both sync and streaming callers through `args.sink`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn run_flat_dspark_turn<B: FlatDsparkBackend>(
    backend: &mut B,
    args: &mut WholeTurnArgs<'_>,
) -> Result<TurnOutput> {
    run_flat_dspark_turn_impl(backend, args)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn run_flat_dspark_turn<B: FlatDsparkBackend>(
    backend: &mut B,
    args: &mut WholeTurnArgs<'_>,
) -> Result<TurnOutput> {
    run_flat_dspark_turn_impl(backend, args)
}

fn run_flat_dspark_turn_impl<B: FlatDsparkBackend>(
    backend: &mut B,
    args: &mut WholeTurnArgs<'_>,
) -> Result<TurnOutput> {
    let tokenizer = args.tokenizer.clone();
    let eos_id = args.eos_id;
    let thinking = args.thinking;
    let is_delta = args.plan.is_delta;
    let tokens: Vec<u32> = args.tokens.to_vec();
    let is_streaming = args.sink.is_some();

    let mut params = backend.resolve_params(args.config);
    params.extra_eos_ids = backend.extra_eos_ids();
    let reuse_cache = params.reuse_cache;
    let report_perf = params.report_performance || params.perf_metrics;
    let max_new_tokens = match backend.context_token_limit() {
        Some(limit) => params
            .max_new_tokens
            .min(i32::try_from((limit + 1).saturating_sub(tokens.len())).unwrap_or(i32::MAX)),
        None => params.max_new_tokens,
    };

    let prefix = backend.prepare_flat_dspark_turn(&tokens, &params, is_delta)?;

    let generation_start = report_perf.then(Instant::now);
    let mut first_token_instant: Option<Instant> = None;

    let prompt_token_count = tokens.len();
    let mut token_history: Vec<u32> = tokens.clone();
    let mut generated_tokens: Vec<u32> =
        Vec::with_capacity(generated_capacity_hint(max_new_tokens));
    let mut finish_reason = String::from("length");

    let generation_stream = Stream::generation();

    let mut profiler = DecodeProfiler::new_for_turn(
        backend.profiler_label(is_delta, is_streaming),
        backend.family_name(),
        params.perf_metrics,
        report_perf,
    );
    profiler.set_prompt_tokens(prefix.prefill_tokens.len() as u32);
    profiler.snapshot_memory_before();

    let close = backend.think_end_for_turn(args.config, &tokenizer);
    let mut reasoning_tracker = ReasoningTracker::from_setup(&thinking, &close);

    let stream_skip_special = backend.stream_skip_special_tokens();
    let mut turn_streaming = args
        .sink
        .map(|_| TurnStreaming::new(backend, &*tokenizer, thinking.enabled, stream_skip_special));
    let turn_token_observer = backend.turn_token_observer();

    let progress = args.sink.and_then(|sink| sink.progress());
    if let Some(progress) = progress {
        progress.begin_prefill(
            prefix.prefill_tokens.len() as u32,
            prefix.cached_prefix_len as u32,
        );
    }
    profiler.begin_prefill();
    let last_logits = match backend.flat_prefill_with_draft_state(&prefix, generation_stream) {
        Ok(logits) => logits,
        Err(error) => return Err(backend.fail_closed_flat_dspark(error)),
    };
    profiler.end_prefill();

    let y = match apply_all_penalties_with_prompt_len(
        last_logits,
        &token_history,
        token_history.len(),
        &params,
    )
    .and_then(|logits| apply_suppressed_open_token(logits, &reasoning_tracker))
    .and_then(|logits| sampling::sample(&logits, params.sampling_config))
    {
        Ok(token) => token,
        Err(error) => return Err(backend.fail_closed_flat_dspark(error)),
    };
    y.eval();

    if let Err(error) = backend.eval_after_flat_prefill() {
        return Err(backend.fail_closed_flat_dspark(error));
    }
    if let Some(progress) = progress {
        progress.first_token();
        profiler.note_progress_first_token();
    }
    if report_perf {
        first_token_instant = Some(Instant::now());
    }

    let mut rng = rand::rng();
    let outcome = {
        let streaming_ctx = turn_streaming
            .as_mut()
            .and_then(|ts| ts.ctx(args.sink, args.cancelled));
        run_dspark_turn(
            backend,
            &mut rng,
            DsparkTurnArgs {
                y,
                block_size: prefix.block_size,
                params: &params,
                reasoning_tracker: &mut reasoning_tracker,
                thinking: Some((thinking, &close)),
                profiler: &mut profiler,
                max_new_tokens,
                eos_id,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf,
                generation_stream,
                cancel_flag: args.cancelled,
                turn_token_observer,
            },
            streaming_ctx,
        )
    };
    let last_in_cache = match outcome {
        Ok(outcome) => outcome.last_in_cache,
        Err(error) => return Err(backend.fail_closed_flat_dspark(error)),
    };

    if let Err(error) = backend.finish_flat_dspark_turn(
        &tokens,
        &generated_tokens,
        &finish_reason,
        last_in_cache,
        is_delta,
        reuse_cache,
        generation_stream,
    ) {
        return Err(backend.fail_closed_flat_dspark(error));
    }

    let performance = if report_perf {
        compute_performance_metrics(
            generation_start,
            first_token_instant,
            prefix.prefill_tokens.len(),
            generated_tokens.len(),
        )
        .map(|mut metrics| {
            backend.augment_performance(&profiler, &mut metrics);
            profiler.fill_request_perf_metrics(&mut metrics);
            metrics
        })
    } else {
        None
    };
    let reasoning = reasoning_tracker.outcome();

    if let (Some(sink), Some(ts)) = (args.sink, turn_streaming.as_mut()) {
        let full_text = tokenizer
            .decode_sync(&generated_tokens, stream_skip_special)
            .unwrap_or_else(|e| {
                tracing::warn!("Failed to decode generated tokens: {}", e);
                String::new()
            });
        ts.flush_residual(&full_text, params.include_reasoning, sink);
    }

    let reported_prompt_tokens: u32 = if is_delta && is_streaming {
        let delta_len = prompt_token_count.saturating_sub(prefix.prior_cached_len);
        backend.stream_delta_prompt_tokens(prompt_token_count, delta_len)
    } else {
        prompt_token_count as u32
    };

    let pre_finalize_finish_reason = finish_reason.clone();
    let mut result = backend.finalize_turn(FinalizeArgs {
        tokenizer: &tokenizer,
        generated_tokens: &generated_tokens,
        finish_reason,
        think_end_id: close.think_end_id,
        think_end_str: close.think_end_str.as_deref(),
        think_end_extra_ids: &close.think_end_extra_ids,
        performance,
        include_reasoning: params.include_reasoning,
        thinking_enabled: thinking.enabled,
        prompt_tokens: reported_prompt_tokens,
        reasoning,
    })?;
    if reuse_cache {
        let logical_prompt = backend.template_history_comparison_tokens(&tokens);
        tokenizer.record_turn_token_history(
            params.cache_salt,
            &logical_prompt,
            &generated_tokens,
            &pre_finalize_finish_reason,
            eos_id,
            &params.extra_eos_ids,
            backend.family_name() == "inkling2",
        );
    }
    if B::OVERWRITE_THINKING_ENABLED {
        result.thinking_enabled = backend.public_thinking_enabled(args.config);
    }
    result.cached_tokens = prefix.cached_prefix_len as u32;

    if let (Some(sink), Some(ts)) = (args.sink, turn_streaming.as_mut()) {
        ts.emitter.finish(&result, sink);
        return Ok(TurnOutput::Streamed);
    }
    Ok(TurnOutput::Complete(Box::new(result)))
}
