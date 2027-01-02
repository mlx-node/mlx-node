//! Scheduled continuous-batching DSpark lanes for Inkling-2-Mini with Qwen 3.8-style
//! **2..=4 lane stacked `[N * 8]` verify waves**.
//!
//! Each scheduled speculative sequence owns its own [`Inkling2DsparkContext`] (3 BF16 KV layers
//! and Markov `f_rnn` + cursor). When `2..=4` speculative lanes reach verify in the same scheduler
//! step, they stack `[N * 8, 2304]` rows through every dense Q8_0 projection and NVFP4/Q8_0 MoE
//! expert projection while running ShortConv (with per-lane [`Inkling2ShortConvTape`]) and
//! paged attention — delivering high-throughput batched verification.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use napi::bindgen_prelude::{Error, Result};
use rand::RngExt;

use crate::array::MxArray;
use crate::engine::backend::{DsparkProposal, DsparkTreeGreedyResult, SpecFrontier};
use crate::engine::hybrid_scheduler::{
    ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest, ScheduledProposalRequest,
    ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult, ScheduledVerifyCommit,
    ScheduledVerifyRow,
};
use crate::engine::params::ChatParams;
use crate::engine::penalties::mask_suppressed_token;
use crate::engine::scheduled_verify::{ScheduledDraftVerify, ScheduledVerifyBatch};
use crate::engine::spec_paged::{SpecPagedCache, VerifyTicket};
use crate::models::qwen3_5::verify_tree::cuda::{TreeLookupSource, finalize_tree_greedy_walk};
use crate::models::qwen3_5::verify_tree::{
    DraftLattice, GreedyTreePlan, LookupAgreement, LookupIndex, MAX_LOOKUP_CHAIN_32,
    MAX_TREE_NODES, TreeCostModel, VerifyTree, build_verify_tree, build_verify_tree_cost_aware,
    plan_greedy_tree,
};
use crate::sampling::{SamplingConfig, is_greedy_temperature};
use crate::transformer::paged_kv_cache_adapter::{PagedRaggedRow, SeqId};

use super::dflash2::{
    BatchedDflash2Lane, Inkling2Dflash2Context, Inkling2DraftContext, Inkling2TargetView,
    Inkling2VerifyTreePolicy, TOOL_SAM_SENTINEL, empty_proposal, is_strict_linear_chain,
    verify_tree_to_inkling2_rows, verify_trees_to_inkling2_rows,
};
use super::dspark::{AdaptiveDraftDepth, BatchedDsparkLane, Inkling2DsparkContext};
use super::kv_cache::Inkling2KVCacheCoordinator;
use super::model::Inkling2Inner;
use super::paged_forward::Inkling2VerifyTreeInput;
use super::sampled_tree::{
    Inkling2CostCurveOverrides, SAMPLED_TREE_MAX_CHILDREN, SAMPLED_TREE_NO_DRAW, SampledChainRates,
    SampledVerifyTree, build_sampled_verify_tree_with_budget,
    build_sampled_verify_tree_with_budget_and_rates, finalize_sampled_tree_walk_deferred,
    plan_sampled_tree_chances_with_rates, plan_sampled_verify_tree_size,
    precompute_sampled_chain_rates, sampled_tree_params_supported,
    submit_sampled_point_mass_chain_rows, submit_sampled_tree_rows,
    submit_sampled_tree_rows_batched, submit_sampled_tree_rows_with_uniforms, walk_sampled_chain,
};
use super::short_conv::Inkling2ShortConvTape;

/// Maximum speculative lanes stacked into one ragged `[sum(1 + k_i)]` verify wave (matches Qwen 3.8 `WAVE_LANES`).
pub const INKLING2_WAVE_LANES: usize = 4;

fn missing_lane(seq: SeqId) -> Error {
    Error::from_reason(format!(
        "scheduled Inkling2 speculative sequence {seq} has no lane"
    ))
}

fn missing_draft() -> Error {
    Error::from_reason("scheduled Inkling2 speculation has no draft model")
}

/// Whether single-stream / async GPU graph submission is safe for scheduled
/// Inkling2 speculation:
/// - Metal (`supports_async_overlap()`): async eval across Metal command buffers.
/// - CUDA (`cuda_ops_available()`): single-stream FIFO `async_eval_arrays_with_context`
///   on `default_stream(Device::gpu)` (zero cross-stream `cu::AtomicEvent::wait`,
///   matching `paged_forward.rs::maybe_submit_inkling2_prefill_visit` and
///   `qwen3_5/dflash2_decode.rs::async_flush_cuda_*`).
#[inline]
pub fn scheduled_async_overlap_available() -> bool {
    crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available()
}

/// Submit unevaluated scheduled draft/window arrays non-blocking on Metal or CUDA's
/// single default stream, falling back to blocking `eval_arrays_with_context` on CPU.
#[inline]
pub fn flush_scheduled_graph_with_context(arrays: &[&MxArray], context: &str) -> Result<()> {
    if arrays.is_empty() {
        return Ok(());
    }
    if scheduled_async_overlap_available() {
        MxArray::async_eval_arrays_with_context(arrays, context)
    } else {
        MxArray::eval_arrays_with_context(arrays, context)
    }
}

/// Collect unevaluated device proposal arrays (plus any unevaluated live 4-bit
/// [`crate::models::qwen3_5::draft_context::DraftContextWindow`]) for a single
/// post-propose Metal / single-stream CUDA async overlap submission, allowing
/// `prev_commit + draft` to execute while CPU encodes target verify.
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

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Test-only thread-local override for `MLX_INKLING2_DFLASH2_ADAPTIVE_DEPTH`
    /// so parallel unit tests never race on process-global environment variables.
    pub static TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

pub fn parse_dflash2_adaptive_depth_env(raw: Option<&str>) -> bool {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(trimmed.eq_ignore_ascii_case("0")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off"))
}

fn dflash2_adaptive_depth_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    let raw = std::env::var("MLX_INKLING2_DFLASH2_ADAPTIVE_DEPTH").ok();
    parse_dflash2_adaptive_depth_env(raw.as_deref())
}

/// Expected unique active experts (out of `E = 128`, `top_k = 8`) touched by a
/// verify wave of `M = active_lanes * (k + 1)` total tokens under uniform routing:
/// `U(M) = 128 * (1 - (120 / 128)^M)`.
#[inline]
fn inkling2_unique_experts(total_tokens: usize) -> f64 {
    128.0 * (1.0 - (120.0_f64 / 128.0_f64).powi(total_tokens as i32))
}

/// Calibrated per-cycle cost (ms) for 1D DFlash2 speculative verification at
/// `ctx_tokens`, `active_lanes` (`L >= 1`), and `drafts = k` (`M = L * (k + 1)`
/// total tokens in the verify wave).
///
/// - Metal (M5 Max): unchanged linear model `(14.0 + 0.09 * ctx_k) + 2.3 * (k + 1)`.
/// - CUDA (RTX Spark): wave-aware concave unique-expert roofline model:
///   `36.0 + 0.09 * ctx_k * L + 3.0 * (L - 1) + 0.28 * U(M) + 0.68 * max(0, M - 8)`
///   - At `L = 1`: `~38.4 ms` base (`k = 0`) + `~1.74 ms/draft` (`k = 0..7`), keeping
///     moderate solo acceptance (`p ≈ 0.61..0.67`) at `k = 5..7`.
///   - At `L = 4`: `~74.2 ms` at `k = 3` (`M = 16`) vs `~89.3 ms` at `k = 6` (`M = 28`),
///     `~5.0 ms/draft` effective marginal slope, so `L = 4` drops to `k = 3..4` when
///     acceptance `p <= 0.68` and stays at `k >= 6` when `p >= 0.75`.
#[inline]
pub fn dflash2_adaptive_depth_cycle_ms(
    is_metal: bool,
    ctx_tokens: u32,
    active_lanes: usize,
    drafts: usize,
) -> f64 {
    let ctx_k = f64::from(ctx_tokens) / 1000.0;
    let m_per_lane = (drafts + 1) as f64;
    if is_metal {
        (14.0 + 0.09 * ctx_k) + 2.3 * m_per_lane
    } else {
        let lanes = active_lanes.max(1);
        let lanes_f = lanes as f64;
        let total_tokens = lanes.saturating_mul(drafts + 1);
        let unique_experts = inkling2_unique_experts(total_tokens);
        let excess_tokens = total_tokens.saturating_sub(8) as f64;
        36.0 + 0.09 * ctx_k * lanes_f
            + 3.0 * (lanes_f - 1.0)
            + 0.28 * unique_experts
            + 0.68 * excess_tokens
    }
}

/// Cost-calibrated, F_{t-1}-measurable right-censored geometric survival
/// estimator for scheduled 1D DFlash2 draft depth (`k in 3..=7`, i.e. `M = 4..=8`).
///
/// - Cycle 0 (`observations == 0`) always returns `max_drafts` so initial
///   uncensored measurement and 1-cycle tests see the full `M = 8` block.
/// - On every completed DFlash2 cycle, updates discounted `(ema_success, ema_failure)`
///   with right-censoring (`fail = 0.0` when `accepted == drafted`, `1.0` otherwise).
/// - Maximizes `(1 + sum_{j=1..=k} p^j) / cycle_ms(k)` over `k in 3..=max_drafts.min(7)`
///   with 1.5% hysteresis around `last_k` (using backend-calibrated per-depth cost from
///   [`dflash2_adaptive_depth_cycle_ms`]).
#[derive(Clone, Debug)]
pub struct Dflash2AdaptiveDepth {
    enabled: bool,
    decay: f64,
    ema_success: f64,
    ema_failure: f64,
    pub observations: u64,
    last_k: usize,
}

impl Dflash2AdaptiveDepth {
    pub fn new(max_spec: usize, enabled: bool) -> Self {
        Self {
            enabled,
            decay: 0.70,
            ema_success: 2.0,
            ema_failure: 1.0,
            observations: 0,
            last_k: max_spec.clamp(1, 7),
        }
    }

    pub fn from_env(max_spec: usize) -> Self {
        Self::new(max_spec, dflash2_adaptive_depth_enabled())
    }

    pub fn refresh_enabled_from_env(&mut self) {
        self.enabled = dflash2_adaptive_depth_enabled();
    }

    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let accepted = accepted.min(drafted);
        let fail = if accepted < drafted { 1.0_f64 } else { 0.0_f64 };
        self.ema_success = self.ema_success * self.decay + accepted as f64;
        self.ema_failure = self.ema_failure * self.decay + fail;
        self.observations += 1;
    }

    pub fn choose_drafts(
        &mut self,
        max_drafts: usize,
        ctx_tokens: u32,
        active_lanes: usize,
    ) -> usize {
        let is_metal = crate::accelerator::host_has_metal();
        self.choose_drafts_with_cost_fn(max_drafts, |k| {
            dflash2_adaptive_depth_cycle_ms(is_metal, ctx_tokens, active_lanes, k)
        })
    }

    pub fn choose_drafts_with_cost_fn(
        &mut self,
        max_drafts: usize,
        cost_ms_for_drafts: impl Fn(usize) -> f64,
    ) -> usize {
        if !self.enabled || self.observations == 0 || max_drafts <= 3 {
            return max_drafts;
        }
        let upper = max_drafts.min(7);
        let p = (self.ema_success / (self.ema_success + self.ema_failure)).clamp(0.05, 0.995);

        let score_for = |k: usize| -> f64 {
            let mut expected_tokens = 1.0_f64;
            let mut pj = p;
            for _ in 1..=k {
                expected_tokens += pj;
                pj *= p;
            }
            let cost_ms = cost_ms_for_drafts(k);
            expected_tokens / cost_ms
        };

        let mut best_k = 3usize;
        let mut best_score = score_for(3);
        for k in 4..=upper {
            let s = score_for(k);
            if s > best_score {
                best_score = s;
                best_k = k;
            }
        }

        let current_k = self.last_k.clamp(3, upper);
        let current_score = score_for(current_k);
        let chosen = if best_k != current_k && best_score > current_score * 1.015 {
            best_k
        } else {
            current_k
        };
        self.last_k = chosen;
        chosen
    }
}

/// Maximum total rows across a scheduled multi-lane VerifyTree or Chain-32 wave.
pub const INKLING2_MAX_WAVE_ROWS: usize = 32;

/// Minimum SAM continuation length (`16..=31`, giving `T = 17..=32` total verify
/// rows including the anchor) to promote a solo CUDA cycle from `<= 16`-node
/// VerifyTree to a 1D Chain-32 verify pass with zero DFlash2 proposal overhead.
pub const INKLING2_CHAIN32_MIN_CONTINUATION: usize = 16;

/// Number of context-length buckets in [`Inkling2WaveCostModel`]:
/// `0: <= 2K`, `1: 2K..16K`, `2: 16K..64K`, `3: 64K..96K`, `4: 96K..128K`, `5: > 128K`.
pub const INKLING2_COST_CTX_BUCKETS: usize = 6;

const INKLING2_MOE_EXPERTS: usize = 128;
const INKLING2_MOE_TOP_K: usize = 8;
const INKLING2_COST_EMA_ALPHA: f64 = 0.15;
const INKLING2_COST_MIN_SAMPLE_MS: f64 = 0.05;
const INKLING2_COST_MAX_SAMPLE_MS: f64 = 60_000.0;
const INKLING2_COST_SHIFT_RESET_FRAC: f64 = 0.35;
const INKLING2_COST_STALENESS_GRACE: u64 = 24;
const INKLING2_COST_STALENESS_HALF_LIFE: f64 = 32.0;
const INKLING2_COST_STALENESS_MIN_WEIGHT: f64 = 0.10;
const INKLING2_COST_OUTLIER_REJECT_RATIO: f64 = 4.0;
const INKLING2_COST_OUTLIER_CLAMP_RATIO: f64 = 2.5;
const INKLING2_PROPOSE_OUTLIER_REJECT_RATIO: f64 = 8.0;
const INKLING2_PROPOSE_FIRST_CLAMP_RATIO: f64 = 3.0;
const INKLING2_PROPOSE_OUTLIER_CLAMP_RATIO: f64 = 2.5;
const INKLING2_PROPAGATE_MIN_RATIO: f64 = 0.20;
const INKLING2_PROPAGATE_MAX_RATIO: f64 = 8.0;
const INKLING2_MIN_WAVE_SLOPE_SPAN: usize = 3;
const INKLING2_MIN_WAVE_FULL_SLOPE_SPAN: usize = 6;
const INKLING2_MIN_TREE_SLOPE_SPAN: usize = 4;
const INKLING2_MIN_AR_OBS_FOR_UNANCHORED_SLOPE: u32 = 3;

/// Whether solo CUDA Chain-32 (`T = 17..=32`) is enabled (`MLX_INKLING2_CHAIN32`, default ON on CUDA).
#[inline]
pub fn inkling2_chain32_enabled() -> bool {
    crate::accelerator::cuda_ops_available()
        && std::env::var("MLX_INKLING2_CHAIN32")
            .map(|v| v != "0")
            .unwrap_or(true)
}

/// Zero-training 3-condition gate for solo CUDA Chain-32 verify (`T = 17..=32`):
/// 1. Previous solo cycle accepted its full offered chain (`prev_full_accept`).
/// 2. Best SAM suffix match across `(primary_lookup, tool_sam)` reached
///    [`LookupIndex::MAX_MATCH`] (`>= 64`).
/// 3. At least [`INKLING2_CHAIN32_MIN_CONTINUATION`] (`16`) valid non-stop
///    continuation tokens are available (`chain_len in 16..=31`, giving
///    `T in 17..=32` total rows including `anchor`).
#[allow(clippy::too_many_arguments)]
pub fn plan_solo_chain32(
    chain32_enabled: bool,
    lookup_enabled: bool,
    fixed_rows: Option<usize>,
    prev_full_accept: bool,
    primary_lookup: &LookupIndex,
    tool_sam: Option<&LookupIndex>,
    anchor: u32,
    req_max_nodes: usize,
    max_depth: usize,
    avail_window: usize,
    vocab_size: usize,
    stop_tokens: &[u32],
) -> Option<(usize, Vec<u32>)> {
    if !chain32_enabled || !lookup_enabled || fixed_rows.is_some() || !prev_full_accept {
        return None;
    }
    let max_chain_tokens = req_max_nodes
        .min(INKLING2_MAX_WAVE_ROWS)
        .min(avail_window)
        .saturating_sub(1)
        .min(max_depth)
        .min(MAX_LOOKUP_CHAIN_32);
    if max_chain_tokens < INKLING2_CHAIN32_MIN_CONTINUATION {
        return None;
    }
    let (mut match_len, mut proposals) = primary_lookup.propose_chain(max_chain_tokens);
    if let Some(tsam) = tool_sam
        && !tsam.is_empty()
    {
        let (t_match, mut t_props) = tsam.propose_chain(max_chain_tokens);
        if let Some(pos) = t_props.iter().position(|&t| t == TOOL_SAM_SENTINEL) {
            t_props.truncate(pos);
        }
        if !t_props.is_empty() && t_match > match_len {
            match_len = t_match;
            proposals = t_props;
        }
    }
    if match_len < LookupIndex::MAX_MATCH {
        return None;
    }
    if let Some(pos) = proposals.iter().position(|&t| t == TOOL_SAM_SENTINEL) {
        proposals.truncate(pos);
    }
    if !stop_tokens.is_empty()
        && let Some(eos_idx) = proposals.iter().position(|t| stop_tokens.contains(t))
    {
        proposals.truncate(eos_idx);
    }
    if let Some(bad_idx) = proposals
        .iter()
        .position(|&t| (t as usize) >= vocab_size || i32::try_from(t).is_err())
    {
        proposals.truncate(bad_idx);
    }
    if proposals.len() < INKLING2_CHAIN32_MIN_CONTINUATION {
        return None;
    }
    let mut chain_tokens = Vec::with_capacity(proposals.len() + 1);
    chain_tokens.push(anchor);
    chain_tokens.extend_from_slice(&proposals);
    Some((match_len, chain_tokens))
}

#[inline]
pub const fn inkling2_wave_ctx_bucket(ctx_len: usize) -> usize {
    if ctx_len <= 2_048 {
        0
    } else if ctx_len <= 16_384 {
        1
    } else if ctx_len <= 65_536 {
        2
    } else if ctx_len <= 98_304 {
        3
    } else if ctx_len <= 131_072 {
        4
    } else {
        5
    }
}

#[inline]
fn inkling2_staleness_factor(wave_step: u64, obs_step: u64) -> f64 {
    let age = wave_step.saturating_sub(obs_step);
    if age <= INKLING2_COST_STALENESS_GRACE {
        return 1.0;
    }
    let excess = (age - INKLING2_COST_STALENESS_GRACE) as f64;
    (-excess / INKLING2_COST_STALENESS_HALF_LIFE)
        .exp2()
        .max(INKLING2_COST_STALENESS_MIN_WEIGHT)
}

/// Expected unique active experts touched by `total_tokens` tokens under
/// Inkling-2-Mini's 128-expert top-8 routing: `U(M, 128, 8) = 128 * (1 - (120/128)^M)`.
#[inline]
pub fn inkling2_expected_unique_experts(total_tokens: usize) -> f64 {
    if total_tokens == 0 {
        return 0.0;
    }
    let e = INKLING2_MOE_EXPERTS as f64;
    let p_miss = ((INKLING2_MOE_EXPERTS - INKLING2_MOE_TOP_K) as f64) / e;
    e * (1.0 - p_miss.powi(total_tokens as i32))
}

/// Cold-start analytical verify cost prior (ms) for Inkling-2-Mini (`128` experts,
/// `top-8`, `lanes in 1..=4`, `total_rows in 1..=32`).
#[inline]
pub fn inkling2_prior_verify_ms(lanes: usize, total_rows: usize, cuda: bool) -> f64 {
    if lanes == 0 || total_rows == 0 {
        return 0.0;
    }
    let extra_lanes = lanes.saturating_sub(1).min(INKLING2_WAVE_LANES - 1) as f64;
    if cuda {
        let u = inkling2_expected_unique_experts(total_rows);
        let excess = total_rows.saturating_sub(8) as f64;
        36.0 + 3.0 * extra_lanes + 0.28 * u + 0.68 * excess
    } else {
        14.0 + 2.5 * extra_lanes + 2.3 * (total_rows as f64)
    }
}

/// Cold-start analytical DFlash2 proposal cost prior (ms) for `lanes in 1..=4`.
#[inline]
pub fn inkling2_prior_propose_ms(lanes: usize, cuda: bool) -> f64 {
    if lanes == 0 {
        return 0.0;
    }
    let extra_lanes = lanes.saturating_sub(1).min(INKLING2_WAVE_LANES - 1) as f64;
    if cuda {
        6.0 + 0.8 * extra_lanes
    } else {
        2.5 + 0.55 * extra_lanes
    }
}

/// Result of joint multi-lane survival-probability ragged VerifyTree allocation.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2JointTreeAllocation {
    pub lane_nodes: Vec<usize>,
    pub total_rows: usize,
    pub expected_accepted: f64,
    pub spec_rate: f64,
    pub ar_rate: f64,
}

#[derive(Clone, Copy, Debug)]
struct Inkling2WaveCtxBucket {
    verify_ms: [[f64; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
    observed: [[bool; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
    obs_ema_ms: [[f64; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
    shift_ref_ms: [[f64; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
    shift_ref_count: [[u32; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
    obs_count: [[u32; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
    wave_step: [u64; INKLING2_WAVE_LANES + 1],
    obs_step: [[u64; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
    /// One-shot cold-spike guard per `(L, T)` when `cell_count == 0`: skips the
    /// first cold-capture/JIT outlier spike without permanently locking out a
    /// genuinely slower host/context if a second slow sample arrives.
    cold_spike_skipped: [[bool; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
}

/// Online OLS + concave unique-expert prior (`128` experts, `top-8`, `6` ctx
/// buckets) wave verification cost model for Inkling-2-Mini scheduled VerifyTree.
#[derive(Clone, Debug)]
pub struct Inkling2WaveCostModel {
    cuda: bool,
    buckets: Box<[Inkling2WaveCtxBucket]>,
    propose_ms: [f64; INKLING2_WAVE_LANES + 1],
    propose_count: [u32; INKLING2_WAVE_LANES + 1],
}

impl Default for Inkling2WaveCostModel {
    fn default() -> Self {
        Self::new_for_backend(
            crate::accelerator::cuda_ops_available() && !crate::accelerator::host_has_metal(),
        )
    }
}

impl Inkling2WaveCostModel {
    #[cfg(test)]
    pub fn new_cuda() -> Self {
        Self::new_for_backend(true)
    }

    pub fn new_for_backend(cuda: bool) -> Self {
        let mut verify_ms = [[0.0f64; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1];
        let mut propose_ms = [0.0f64; INKLING2_WAVE_LANES + 1];
        for (l, (propose_slot, row_table)) in propose_ms
            .iter_mut()
            .zip(verify_ms.iter_mut())
            .enumerate()
            .skip(1)
        {
            *propose_slot = inkling2_prior_propose_ms(l, cuda);
            for (t, cell) in row_table.iter_mut().enumerate().skip(1) {
                *cell = inkling2_prior_verify_ms(l, t, cuda);
            }
        }
        let init_bucket = Inkling2WaveCtxBucket {
            verify_ms,
            observed: [[false; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
            obs_ema_ms: [[0.0; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
            shift_ref_ms: [[0.0; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
            shift_ref_count: [[0; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
            obs_count: [[0; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
            wave_step: [0; INKLING2_WAVE_LANES + 1],
            obs_step: [[0; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
            cold_spike_skipped: [[false; INKLING2_MAX_WAVE_ROWS + 1]; INKLING2_WAVE_LANES + 1],
        };
        Self {
            cuda,
            buckets: vec![init_bucket; INKLING2_COST_CTX_BUCKETS].into_boxed_slice(),
            propose_ms,
            propose_count: [0; INKLING2_WAVE_LANES + 1],
        }
    }

    pub fn propose_cost(&self, lanes: usize) -> f64 {
        let l = lanes.clamp(1, INKLING2_WAVE_LANES);
        self.propose_ms[l]
    }

    #[cfg(test)]
    pub fn verify_cost_for_ctx(&self, lanes: usize, total_rows: usize, ctx_len: usize) -> f64 {
        if !(1..=INKLING2_WAVE_LANES).contains(&lanes)
            || !(1..=INKLING2_MAX_WAVE_ROWS).contains(&total_rows)
        {
            return 0.0;
        }
        self.buckets[inkling2_wave_ctx_bucket(ctx_len)].verify_ms[lanes][total_rows]
    }

    #[cfg(test)]
    pub fn obs_count_for_ctx(&self, lanes: usize, total_rows: usize, ctx_len: usize) -> u32 {
        if !(1..=INKLING2_WAVE_LANES).contains(&lanes)
            || !(1..=INKLING2_MAX_WAVE_ROWS).contains(&total_rows)
        {
            return 0;
        }
        self.buckets[inkling2_wave_ctx_bucket(ctx_len)].obs_count[lanes][total_rows]
    }

    /// Observe batched or solo DFlash2 proposal wall-time (ms) around an existing sync boundary.
    pub fn observe_propose(&mut self, lanes: usize, elapsed_ms: f64) {
        if !(1..=INKLING2_WAVE_LANES).contains(&lanes)
            || !elapsed_ms.is_finite()
            || !(INKLING2_COST_MIN_SAMPLE_MS..=INKLING2_COST_MAX_SAMPLE_MS).contains(&elapsed_ms)
        {
            return;
        }
        let prior = inkling2_prior_propose_ms(lanes, self.cuda);
        let current = self.propose_ms[lanes];
        let count = self.propose_count[lanes];
        let ref_ms = current.max(prior).max(INKLING2_COST_MIN_SAMPLE_MS);
        if elapsed_ms > INKLING2_PROPOSE_OUTLIER_REJECT_RATIO * ref_ms {
            return;
        }
        let clamp_cap = if count == 0 {
            INKLING2_PROPOSE_FIRST_CLAMP_RATIO * prior
        } else {
            INKLING2_PROPOSE_OUTLIER_CLAMP_RATIO * ref_ms
        };
        let sample = elapsed_ms.min(clamp_cap);
        let alpha = (1.0 / f64::from(count.saturating_add(1))).max(INKLING2_COST_EMA_ALPHA);
        self.propose_ms[lanes] = if count == 0 {
            sample
        } else {
            (1.0 - alpha) * current + alpha * sample
        };
        self.propose_count[lanes] = count.saturating_add(1);
    }

    /// Observe verify wall-time (ms) for `(lanes, total_rows)` at `ctx_len`
    /// around an existing GPU acceptance sync boundary (zero extra syncs).
    pub fn observe_verify_ctx(
        &mut self,
        lanes: usize,
        total_rows: usize,
        elapsed_ms: f64,
        ctx_len: usize,
    ) {
        if !(1..=INKLING2_WAVE_LANES).contains(&lanes)
            || !(1..=INKLING2_MAX_WAVE_ROWS).contains(&total_rows)
            || !elapsed_ms.is_finite()
            || !(INKLING2_COST_MIN_SAMPLE_MS..=INKLING2_COST_MAX_SAMPLE_MS).contains(&elapsed_ms)
        {
            return;
        }
        let bucket_idx = inkling2_wave_ctx_bucket(ctx_len);
        let prior_obs = inkling2_prior_verify_ms(lanes, total_rows, self.cuda);
        let (cell_count, cell_ema, expected_from_bucket, any_peer_observed, already_skipped) = {
            let b = &self.buckets[bucket_idx];
            let count = b.obs_count[lanes][total_rows];
            let ema = b.obs_ema_ms[lanes][total_rows];
            let expected = b.verify_ms[lanes][total_rows];
            let any_peer =
                (1..=INKLING2_MAX_WAVE_ROWS).any(|t| t != total_rows && b.obs_count[lanes][t] > 0);
            let skipped = b.cold_spike_skipped[lanes][total_rows];
            (count, ema, expected, any_peer, skipped)
        };

        // Outlier rejection + one-shot `cell_count == 0` cold-spike guard.
        let (elapsed_ms, outlier_clamped) = if cell_count >= 1 {
            let ref_ms = if cell_count >= 3 {
                cell_ema
            } else {
                cell_ema.max(prior_obs)
            }
            .max(INKLING2_COST_MIN_SAMPLE_MS);
            if elapsed_ms > INKLING2_COST_OUTLIER_REJECT_RATIO * ref_ms {
                return;
            }
            let clamp_cap = INKLING2_COST_OUTLIER_CLAMP_RATIO * ref_ms;
            if elapsed_ms > clamp_cap {
                (clamp_cap, true)
            } else {
                (elapsed_ms, false)
            }
        } else {
            let ref_ms = if any_peer_observed {
                expected_from_bucket.max(INKLING2_COST_MIN_SAMPLE_MS)
            } else {
                prior_obs.max(INKLING2_COST_MIN_SAMPLE_MS)
            };
            let reject_ratio = if any_peer_observed {
                INKLING2_COST_OUTLIER_REJECT_RATIO
            } else {
                INKLING2_PROPAGATE_MAX_RATIO
            };
            if elapsed_ms > reject_ratio * ref_ms {
                return;
            }
            let cold_spike = elapsed_ms > INKLING2_COST_OUTLIER_CLAMP_RATIO * ref_ms;
            if cold_spike && !already_skipped {
                self.buckets[bucket_idx].cold_spike_skipped[lanes][total_rows] = true;
                return;
            }
            if cold_spike && any_peer_observed {
                (INKLING2_COST_OUTLIER_CLAMP_RATIO * ref_ms, true)
            } else {
                (elapsed_ms, false)
            }
        };

        let updated = {
            let b = &mut self.buckets[bucket_idx];
            let step = b.wave_step[lanes].saturating_add(1);
            b.wave_step[lanes] = step;
            let count = b.obs_count[lanes][total_rows];
            let prev_ema = b.obs_ema_ms[lanes][total_rows];
            let prev_shift_ref = b.shift_ref_ms[lanes][total_rows];
            let prev_shift_count = b.shift_ref_count[lanes][total_rows];

            // >= 35% shift reset on an established clean baseline (`>= 2` clean samples),
            // preserving the triggering `elapsed_ms` sample as the fresh seed (`count = 1`).
            let shifted = !outlier_clamped
                && prev_shift_count >= 2
                && prev_shift_ref > INKLING2_COST_MIN_SAMPLE_MS
                && ((elapsed_ms - prev_shift_ref).abs() / prev_shift_ref)
                    >= INKLING2_COST_SHIFT_RESET_FRAC;
            if shifted {
                for t in 1..=INKLING2_MAX_WAVE_ROWS {
                    b.observed[lanes][t] = false;
                    b.obs_count[lanes][t] = 0;
                    b.obs_ema_ms[lanes][t] = 0.0;
                    b.shift_ref_ms[lanes][t] = 0.0;
                    b.shift_ref_count[lanes][t] = 0;
                    b.obs_step[lanes][t] = 0;
                    b.cold_spike_skipped[lanes][t] = false;
                }
            }

            let eff_count = if shifted { 0 } else { count };
            let alpha = (1.0 / f64::from(eff_count.saturating_add(1))).max(INKLING2_COST_EMA_ALPHA);
            let next_val = if eff_count == 0 {
                elapsed_ms
            } else {
                (1.0 - alpha) * b.verify_ms[lanes][total_rows] + alpha * elapsed_ms
            };
            let next_ema = if eff_count == 0 {
                elapsed_ms
            } else {
                (1.0 - alpha) * prev_ema + alpha * elapsed_ms
            };
            b.obs_ema_ms[lanes][total_rows] = next_ema;
            b.verify_ms[lanes][total_rows] = next_val;
            b.observed[lanes][total_rows] = true;
            b.obs_count[lanes][total_rows] = eff_count.saturating_add(1);
            b.obs_step[lanes][total_rows] = step;
            b.cold_spike_skipped[lanes][total_rows] = false;

            if !outlier_clamped {
                let clean_eff_count = if shifted { 0 } else { prev_shift_count };
                let clean_alpha = (1.0 / f64::from(clean_eff_count.saturating_add(1)))
                    .max(INKLING2_COST_EMA_ALPHA);
                b.shift_ref_ms[lanes][total_rows] =
                    if clean_eff_count == 0 || prev_shift_ref <= INKLING2_COST_MIN_SAMPLE_MS {
                        elapsed_ms
                    } else {
                        (1.0 - clean_alpha) * prev_shift_ref + clean_alpha * elapsed_ms
                    };
                b.shift_ref_count[lanes][total_rows] = clean_eff_count.saturating_add(1);
            }
            next_val
        };

        let load_ratio = if prior_obs > INKLING2_COST_MIN_SAMPLE_MS {
            (updated / prior_obs).clamp(INKLING2_PROPAGATE_MIN_RATIO, INKLING2_PROPAGATE_MAX_RATIO)
        } else {
            1.0
        };
        let live_fit = self.fit_wave_line_for_bucket(bucket_idx, lanes);
        for t in 1..=INKLING2_MAX_WAVE_ROWS {
            if t == total_rows || self.buckets[bucket_idx].observed[lanes][t] {
                continue;
            }
            let prior_t = inkling2_prior_verify_ms(lanes, t, self.cuda);
            self.buckets[bucket_idx].verify_ms[lanes][t] =
                if let Some((obs_base, slope, fit_weight, mean_ratio, _)) = live_fit {
                    let fitted = obs_base + slope * (t as f64);
                    let prior_scaled = prior_t * mean_ratio;
                    (fit_weight * fitted + (1.0 - fit_weight) * prior_scaled)
                        .clamp(INKLING2_COST_MIN_SAMPLE_MS, INKLING2_COST_MAX_SAMPLE_MS)
                } else {
                    (prior_t * load_ratio)
                        .clamp(INKLING2_COST_MIN_SAMPLE_MS, INKLING2_COST_MAX_SAMPLE_MS)
                };
        }
        let row = &mut self.buckets[bucket_idx].verify_ms[lanes];
        for t in (total_rows + 1)..=INKLING2_MAX_WAVE_ROWS {
            if row[t] < row[t - 1] {
                row[t] = row[t - 1];
            }
        }
        for t in (1..total_rows).rev() {
            if row[t] > row[t + 1] {
                row[t] = row[t + 1];
            }
        }
    }

    fn fit_wave_line_for_bucket(
        &self,
        bucket_idx: usize,
        lanes: usize,
    ) -> Option<(f64, f64, f64, f64, f64)> {
        if !(1..=INKLING2_WAVE_LANES).contains(&lanes) {
            return None;
        }
        let b = &self.buckets[bucket_idx];
        let step = b.wave_step[lanes];
        let mut min_t = usize::MAX;
        let mut max_t = 0usize;
        let mut w_sum = 0.0f64;
        let mut wt_sum = 0.0f64;
        let mut wv_sum = 0.0f64;
        let mut wp_sum = 0.0f64;
        for t in 1..=INKLING2_MAX_WAVE_ROWS {
            let count = b.obs_count[lanes][t];
            if count == 0 {
                continue;
            }
            min_t = min_t.min(t);
            max_t = max_t.max(t);
            let w = f64::from(count.min(8)) * inkling2_staleness_factor(step, b.obs_step[lanes][t]);
            w_sum += w;
            wt_sum += w * (t as f64);
            wv_sum += w * b.obs_ema_ms[lanes][t];
            wp_sum += w * inkling2_prior_verify_ms(lanes, t, self.cuda);
        }
        let span = max_t.saturating_sub(min_t);
        if w_sum == 0.0 || span < INKLING2_MIN_WAVE_SLOPE_SPAN {
            return None;
        }
        let t_bar = wt_sum / w_sum;
        let obs_v_bar = wv_sum / w_sum;
        let prior_bar = wp_sum / w_sum;
        let mean_ratio = if prior_bar > INKLING2_COST_MIN_SAMPLE_MS {
            (obs_v_bar / prior_bar)
                .clamp(INKLING2_PROPAGATE_MIN_RATIO, INKLING2_PROPAGATE_MAX_RATIO)
        } else {
            1.0
        };
        let mut s_tt = 0.0f64;
        let mut s_tv = 0.0f64;
        for t in min_t..=max_t {
            let count = b.obs_count[lanes][t];
            if count == 0 {
                continue;
            }
            let w = f64::from(count.min(8)) * inkling2_staleness_factor(step, b.obs_step[lanes][t]);
            let dt = (t as f64) - t_bar;
            let dv = b.obs_ema_ms[lanes][t] - obs_v_bar;
            s_tt += w * dt * dt;
            s_tv += w * dt * dv;
        }
        let prior_min = inkling2_prior_verify_ms(lanes, min_t, self.cuda);
        let prior_max = inkling2_prior_verify_ms(lanes, max_t, self.cuda);
        let scaled_prior_slope = (((prior_max - prior_min) / (span as f64)) * mean_ratio).max(0.05);
        let fitted_slope = if s_tt > 0.0 {
            s_tv / s_tt
        } else {
            scaled_prior_slope
        };
        let min_slope = if bucket_idx >= 3 {
            (0.20 * scaled_prior_slope).max(0.05)
        } else {
            (0.25 * scaled_prior_slope).max(0.05)
        };
        let mut max_slope = (3.0 * scaled_prior_slope)
            .min((0.75 * obs_v_bar / t_bar.max(1.0)).max(min_slope))
            .max(min_slope);
        let ar_observed = b.obs_count[lanes][lanes] >= INKLING2_MIN_AR_OBS_FOR_UNANCHORED_SLOPE;
        if !ar_observed && t_bar > (lanes as f64) && prior_bar > INKLING2_COST_MIN_SAMPLE_MS {
            let prior_ar = inkling2_prior_verify_ms(lanes, lanes, self.cuda);
            let ar_floor = (obs_v_bar * (prior_ar / prior_bar) * 0.80)
                .max(0.25 * obs_v_bar)
                .max(INKLING2_COST_MIN_SAMPLE_MS);
            if obs_v_bar > ar_floor {
                let ar_max_slope =
                    ((obs_v_bar - ar_floor) / (t_bar - (lanes as f64))).max(min_slope);
                max_slope = max_slope.min(ar_max_slope);
            }
        }
        let clamped_fitted = fitted_slope.clamp(min_slope, max_slope);
        let min_end_count = b.obs_count[lanes][min_t].min(b.obs_count[lanes][max_t]);
        let fit_weight = f64::from(min_end_count.min(2)) / 2.0;
        let span_weight = if !ar_observed && span < INKLING2_MIN_WAVE_FULL_SLOPE_SPAN {
            (span as f64) / (INKLING2_MIN_WAVE_FULL_SLOPE_SPAN as f64)
        } else {
            1.0
        };
        let slope_weight = fit_weight * span_weight;
        let slope = (slope_weight * clamped_fitted
            + (1.0 - slope_weight) * scaled_prior_slope.min(max_slope))
        .max(min_slope);
        let obs_base = (obs_v_bar - slope * t_bar)
            .max(0.25 * obs_v_bar)
            .max(INKLING2_COST_MIN_SAMPLE_MS);
        Some((obs_base, slope, fit_weight, mean_ratio, min_slope))
    }

    pub fn effective_verify_row_for_ctx(
        &self,
        lanes: usize,
        max_rows: usize,
        ctx_len: usize,
    ) -> [f64; INKLING2_MAX_WAVE_ROWS + 1] {
        let bucket_idx = inkling2_wave_ctx_bucket(ctx_len);
        let l = lanes.clamp(1, INKLING2_WAVE_LANES);
        let max_rows = max_rows.clamp(1, INKLING2_MAX_WAVE_ROWS);
        let b = &self.buckets[bucket_idx];
        let Some((obs_base, slope, fit_weight, mean_ratio, min_slope)) =
            self.fit_wave_line_for_bucket(bucket_idx, l)
        else {
            let mut row = b.verify_ms[l];
            for t in (l + 1).max(2)..=max_rows {
                if row[t] < row[t - 1] + 0.05 {
                    row[t] = (row[t - 1] + 0.05).min(INKLING2_COST_MAX_SAMPLE_MS);
                }
            }
            for t in (1..l.min(max_rows)).rev() {
                if row[t] > row[t + 1] {
                    row[t] = row[t + 1];
                }
            }
            return row;
        };
        let step = b.wave_step[l];
        let mut row = [0.0f64; INKLING2_MAX_WAVE_ROWS + 1];
        for t in 1..=max_rows {
            let fitted = obs_base + slope * (t as f64);
            let prior_scaled = inkling2_prior_verify_ms(l, t, self.cuda) * mean_ratio;
            let line_val = fit_weight * fitted + (1.0 - fit_weight) * prior_scaled;
            let count = b.obs_count[l][t];
            let val = if count > 0 {
                let staleness = inkling2_staleness_factor(step, b.obs_step[l][t]);
                let cell_w =
                    (f64::from(count.saturating_sub(1).min(2)) / 2.0).min(fit_weight) * staleness;
                cell_w * b.obs_ema_ms[l][t] + (1.0 - cell_w) * line_val
            } else {
                line_val
            };
            row[t] = val.clamp(INKLING2_COST_MIN_SAMPLE_MS, INKLING2_COST_MAX_SAMPLE_MS);
        }
        let invert_step = slope.max(min_slope).max(0.05);
        let floor_step = min_slope.max(0.05);
        for t in (l + 1).max(2)..=max_rows {
            if row[t] <= row[t - 1] {
                row[t] = (row[t - 1] + invert_step).min(INKLING2_COST_MAX_SAMPLE_MS);
            } else if row[t] < row[t - 1] + floor_step {
                row[t] = (row[t - 1] + floor_step).min(INKLING2_COST_MAX_SAMPLE_MS);
            }
        }
        for t in (1..l.min(max_rows)).rev() {
            if row[t] > row[t + 1] {
                row[t] = row[t + 1];
            }
        }
        row
    }

    /// Fit a live-calibrated solo [`TreeCostModel`] at `ctx_len`, respecting explicit
    /// user overrides in `overrides`.
    pub fn fit_solo_tree_cost_model(
        &self,
        ctx_len: usize,
        max_tree_rows: usize,
        overrides: Inkling2CostCurveOverrides,
    ) -> TreeCostModel {
        let mut fallback = overrides.calibrated_cost_model_for_backend(
            ctx_len.min(u32::MAX as usize) as u32,
            max_tree_rows,
            self.cuda,
        );
        if overrides.custom_base_ms.is_some() || overrides.custom_slope_ms.is_some() {
            return fallback;
        }
        let bucket_idx = inkling2_wave_ctx_bucket(ctx_len);
        let b = &self.buckets[bucket_idx];
        let step = b.wave_step[1];
        let mut min_t = usize::MAX;
        let mut max_t = 0usize;
        let mut w_sum = 0.0f64;
        let mut wt_sum = 0.0f64;
        let mut wv_sum = 0.0f64;
        for t in 1..=INKLING2_MAX_WAVE_ROWS {
            let count = b.obs_count[1][t];
            if count == 0 {
                continue;
            }
            min_t = min_t.min(t);
            max_t = max_t.max(t);
            let w = f64::from(count.min(8)) * inkling2_staleness_factor(step, b.obs_step[1][t]);
            w_sum += w;
            wt_sum += w * (t as f64);
            wv_sum += w * b.obs_ema_ms[1][t];
        }
        if w_sum == 0.0 {
            return fallback;
        }
        let p1 = self.propose_ms[1];
        let t_bar = wt_sum / w_sum;
        let v_bar = wv_sum / w_sum;
        let prior_ratio = (fallback.slope_ms / fallback.base_ms.max(1.0)).clamp(0.01, 0.25);
        let prior_base = ((v_bar + p1) / (1.0 + prior_ratio * t_bar)).max(1.0);
        let prior_slope = (prior_base * prior_ratio).max(0.05);
        let (base, slope) = if max_t.saturating_sub(min_t) < INKLING2_MIN_TREE_SLOPE_SPAN {
            (prior_base, prior_slope)
        } else {
            let mut s_tt = 0.0f64;
            let mut s_tv = 0.0f64;
            for t in min_t..=max_t {
                let count = b.obs_count[1][t];
                if count == 0 {
                    continue;
                }
                let w = f64::from(count.min(8)) * inkling2_staleness_factor(step, b.obs_step[1][t]);
                let dt = (t as f64) - t_bar;
                let dv = b.obs_ema_ms[1][t] - v_bar;
                s_tt += w * dt * dt;
                s_tv += w * dt * dv;
            }
            let fitted_slope = if s_tt > 0.0 { s_tv / s_tt } else { prior_slope };
            let min_slope = (prior_slope * if bucket_idx >= 3 { 0.25 } else { 0.40 }).max(0.05);
            let max_slope = (prior_slope * 3.0).max(min_slope);
            let min_end_count = b.obs_count[1][min_t].min(b.obs_count[1][max_t]);
            let fit_weight = f64::from(min_end_count.min(2)) / 2.0;
            let clamped = fitted_slope.clamp(min_slope, max_slope);
            let slope = (fit_weight * clamped + (1.0 - fit_weight) * prior_slope).max(0.05);
            let base = (v_bar + p1 - slope * t_bar).max(p1.max(1.0));
            (base, slope)
        };
        fallback.base_ms = base;
        fallback.slope_ms = slope;
        fallback
    }

    /// Jointly allocate ragged verify-tree node counts `[T_0, ..., T_{L-1}]`
    /// across `L in 1..=4` lanes (`1..=MAX_TREE_NODES` each, `sum <= max_total_rows <= 32`).
    pub fn choose_joint_tree_allocation(
        &self,
        lane_chances: &[&[f32]],
        max_total_rows: usize,
        max_ctx_len: usize,
        propose_sunk: bool,
    ) -> Inkling2JointTreeAllocation {
        let num_lanes = lane_chances.len();
        if num_lanes == 0 {
            return Inkling2JointTreeAllocation {
                lane_nodes: Vec::new(),
                total_rows: 0,
                expected_accepted: 0.0,
                spec_rate: 0.0,
                ar_rate: 0.0,
            };
        }
        let l_cost = num_lanes.clamp(1, INKLING2_WAVE_LANES);
        let max_t = max_total_rows.min(INKLING2_MAX_WAVE_ROWS);
        let verify_row = self.effective_verify_row_for_ctx(l_cost, max_t.max(l_cost), max_ctx_len);
        let ar_ms = verify_row[l_cost].max(INKLING2_COST_MIN_SAMPLE_MS);
        let ar_rate = (num_lanes as f64) / ar_ms;

        if max_t <= num_lanes {
            return Inkling2JointTreeAllocation {
                lane_nodes: vec![1; num_lanes],
                total_rows: num_lanes,
                expected_accepted: num_lanes as f64,
                spec_rate: 0.0,
                ar_rate,
            };
        }

        let spec_lanes = lane_chances.iter().filter(|c| !c.is_empty()).count();
        let propose_ms = if propose_sunk || spec_lanes == 0 {
            0.0
        } else {
            self.propose_cost(spec_lanes)
        };

        let mut held = vec![1usize; num_lanes];
        let mut total_t = num_lanes;
        let mut expected = num_lanes as f64;
        let mut alloc_at: Vec<Vec<usize>> = Vec::with_capacity(max_t - num_lanes + 1);
        let mut expected_at: Vec<f64> = Vec::with_capacity(max_t - num_lanes + 1);
        alloc_at.push(held.clone());
        expected_at.push(expected);

        while total_t < max_t {
            let next = (0..num_lanes)
                .filter_map(|l| {
                    let h = held[l];
                    if h >= MAX_TREE_NODES {
                        return None;
                    }
                    let &raw_p = lane_chances[l].get(h - 1)?;
                    if !raw_p.is_finite() || raw_p <= 0.0 {
                        return None;
                    }
                    Some((l, f64::from(raw_p.clamp(0.0, 1.0)), h))
                })
                .max_by(|(la, pa, ha), (lb, pb, hb)| {
                    pa.total_cmp(pb)
                        .then_with(|| hb.cmp(ha))
                        .then_with(|| lb.cmp(la))
                });
            let Some((lane_idx, prob, _)) = next else {
                break;
            };
            held[lane_idx] += 1;
            total_t += 1;
            expected += prob;
            alloc_at.push(held.clone());
            expected_at.push(expected);
        }

        let mut best_offset = 0usize;
        let mut best_rate = ar_rate;
        let mut best_spec_rate = 0.0f64;
        let mut has_spec = false;
        for (offset, &exp_t) in expected_at.iter().enumerate().skip(1) {
            let t = num_lanes + offset;
            let verify_ms = verify_row[t];
            if !verify_ms.is_finite() || verify_ms <= 0.0 {
                continue;
            }
            let denom = propose_ms + verify_ms;
            if !denom.is_finite() || denom <= 0.0 {
                continue;
            }
            let rate = exp_t / denom;
            if !has_spec || rate > best_spec_rate {
                best_spec_rate = rate;
                has_spec = true;
            }
            if rate > best_rate {
                best_rate = rate;
                best_offset = offset;
            }
        }

        Inkling2JointTreeAllocation {
            lane_nodes: alloc_at[best_offset].clone(),
            total_rows: num_lanes + best_offset,
            expected_accepted: expected_at[best_offset],
            spec_rate: if has_spec { best_spec_rate } else { 0.0 },
            ar_rate,
        }
    }
}

/// Prefetched next-cycle solo DFlash2 lattice (`[1, L, K]` candidates + `[L, K, K]`
/// scores) queued asynchronously in Eval B (with CUDA Graphs ON) after Eval A commit.
pub struct Inkling2TreeDecodeAhead {
    pub anchor: u32,
    pub committed: u32,
    pub draft_slots: usize,
    pub cands: MxArray,
    pub scores: MxArray,
    pub cache_salt: u64,
    pub lookup_synced_len: Option<usize>,
    pub lookup_tail_len: usize,
    pub build_elapsed: Duration,
}

/// One lane's prefetched next-cycle lattice inside [`Inkling2MultiLaneTreeDecodeAhead`].
pub struct Inkling2MultiLaneTreeDecodeAheadEntry {
    pub anchor: u32,
    pub committed: u32,
    pub cands: MxArray,
    pub scores: MxArray,
    pub cache_salt: u64,
    pub lookup_synced_len: Option<usize>,
    pub lookup_tail_len: usize,
}

/// Prefetched next-cycle multi-lane DFlash2 lattices queued asynchronously in
/// Eval B (with CUDA Graphs ON) after a multi-lane VerifyTree Eval A commit.
pub struct Inkling2MultiLaneTreeDecodeAhead {
    pub draft_slots: usize,
    pub build_elapsed: Duration,
    pub entries: HashMap<SeqId, Inkling2MultiLaneTreeDecodeAheadEntry>,
}

/// Open verify state held between `run_scheduled_verify` and `commit_scheduled_verify`.
pub struct OpenInkling2Verify {
    pub tape: Inkling2ShortConvTape,
    pub tapped: Vec<MxArray>,
    pub verify_tokens: Vec<u32>,
    pub lanes_in_wave: usize,
    pub drafted: usize,
}

/// Open solo verify-tree (or Chain-32) cycle held between
/// `try_verify_scheduled_solo_tree` and `commit_scheduled_solo_verify_tree` /
/// `abort_scheduled_solo_verify_tree`.
pub struct OpenScheduledTreeCycle {
    pub ticket: VerifyTicket,
    pub anchor_pos: u32,
    pub tree_len: usize,
    pub is_linear_chain: bool,
    pub tree_tokens: Vec<u32>,
    pub tape: Inkling2ShortConvTape,
    pub taps: Vec<MxArray>,
}

/// Open per-lane state inside [`OpenMultiLaneTreeWave`].
pub struct OpenMultiLaneTreeLane {
    pub speculative: bool,
    pub ticket: VerifyTicket,
    pub anchor_pos: u32,
    pub tree_len: usize,
    pub is_linear_chain: bool,
    pub tree_tokens: Vec<u32>,
    pub tape: Inkling2ShortConvTape,
    pub taps: Vec<MxArray>,
}

/// Open multi-lane VerifyTree wave held between `try_verify_scheduled_multi_lane_tree`
/// and `commit_scheduled_multi_lane_verify_tree[_with_continue]` /
/// `abort_scheduled_multi_lane_verify_tree`.
pub struct OpenMultiLaneTreeWave {
    pub wave_lanes: usize,
    pub lanes: HashMap<SeqId, OpenMultiLaneTreeLane>,
}

/// Per-sequence scheduled speculative lane state (DSpark or DFlash2).
pub struct Inkling2ScheduledDsparkLane {
    pub ctx: Inkling2DraftContext,
    pub adaptive_depth: AdaptiveDraftDepth,
    pub dflash2_adaptive_depth: Dflash2AdaptiveDepth,
    pub tree_policy: Inkling2VerifyTreePolicy,
    pub cost_overrides: Inkling2CostCurveOverrides,
    pub open: Option<OpenInkling2Verify>,
    pub open_tree: Option<OpenScheduledTreeCycle>,
    pub lookup_cache_salt: u64,
    pub lookup_synced_len: Option<usize>,
    pub lookup_tail_len: usize,
    pub last_full_accept: bool,
    pub tree_decode_ahead: Option<Inkling2TreeDecodeAhead>,
    pub total_verifies: u64,
    pub multi_lane_wave_verifies: u64,
}

impl Inkling2ScheduledDsparkLane {
    pub fn new(ctx: Inkling2DraftContext, max_spec: usize) -> Self {
        Self {
            ctx,
            adaptive_depth: AdaptiveDraftDepth::new(max_spec),
            dflash2_adaptive_depth: Dflash2AdaptiveDepth::from_env(max_spec),
            tree_policy: Inkling2VerifyTreePolicy::from_env(),
            cost_overrides: Inkling2CostCurveOverrides::from_env(),
            open: None,
            open_tree: None,
            lookup_cache_salt: 0,
            lookup_synced_len: None,
            lookup_tail_len: 0,
            last_full_accept: false,
            tree_decode_ahead: None,
            total_verifies: 0,
            multi_lane_wave_verifies: 0,
        }
    }

    pub fn invalidate_lookup_sync(&mut self) {
        self.lookup_synced_len = None;
        self.lookup_tail_len = 0;
        self.last_full_accept = false;
        self.tree_decode_ahead = None;
    }
}

/// Aggregate scheduled DSpark state owned by [`Inkling2Inner`].
#[derive(Default)]
pub struct Inkling2ScheduledDsparkStates {
    pub seq_lanes: HashMap<SeqId, Inkling2ScheduledDsparkLane>,
    /// Open ShortConv rollback tapes (plus optional DFlash2 target taps) for non-speculative AR
    /// peer rows verified alongside DSpark/DFlash2 lanes.
    pub peer_tapes: HashMap<SeqId, (Inkling2ShortConvTape, Vec<MxArray>)>,
    pub lane_batch: Option<ScheduledVerifyBatch>,
    /// Open multi-lane VerifyTree wave (CUDA `L = 2..=4`, `sum(T_i) <= 32`).
    pub open_multi_tree: Option<OpenMultiLaneTreeWave>,
    /// Prefetched next-cycle multi-lane DFlash2 Decode-Ahead lattices.
    pub multi_lane_tree_decode_ahead: Option<Inkling2MultiLaneTreeDecodeAhead>,
    /// Online OLS + concave unique-expert cost model for solo & multi-lane VerifyTree.
    pub wave_cost_model: Inkling2WaveCostModel,
    /// Turn-scoped MLX allocator free-pool cap held while speculative verify lanes are active.
    pub lane_decode_limit: Option<crate::cache_limit::DecodeCacheLimitGuard>,
    /// Diagnostic counters for tests & telemetry.
    pub total_verify_waves: u64,
    pub multi_lane_verify_waves: u64,
    pub max_verify_wave_lanes: usize,
    pub solo_tree_verifies: u64,
}

impl Inkling2ScheduledDsparkStates {
    pub fn clear(&mut self) {
        self.seq_lanes.clear();
        self.peer_tapes.clear();
        self.lane_batch = None;
        self.open_multi_tree = None;
        self.multi_lane_tree_decode_ahead = None;
        self.lane_decode_limit = None;
    }

    pub fn sync_decode_limit(&mut self) {
        if self.seq_lanes.is_empty() {
            self.lane_decode_limit = None;
        }
    }
}

/// O(1) SAM sync helper: skips full `sync_history` when `salt`, `total_len`,
/// `lookup_synced_len`, and trailing `tail` tokens match; performs a 1-token
/// O(1) bonus-token catchup after 1D fallback commits (`total_len + 1 == history.len()`);
/// falls back to full `sync_history` otherwise. Also runs incremental `sync_tool_sam`.
fn sync_lane_lookup_o1(
    lane: &mut Inkling2ScheduledDsparkLane,
    token_history: &[u32],
    seq_salt: u64,
    ahead_meta: Option<(u64, Option<usize>, usize)>,
    tokenizer: Option<&crate::tokenizer::Qwen3Tokenizer>,
) {
    let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx else {
        return;
    };
    let ht = token_history;
    let lt = dctx.lookup.tokens();
    let matches_exact_o1 = |salt: u64, synced: Option<usize>, tail_hint: usize| -> bool {
        salt == seq_salt
            && dctx.lookup.total_len() == ht.len()
            && synced == Some(ht.len())
            && !lt.is_empty()
            && !ht.is_empty()
            && {
                let tail = tail_hint.max(1).min(lt.len()).min(ht.len());
                lt[lt.len() - tail..] == ht[ht.len() - tail..]
            }
    };
    let exact_skip = matches_exact_o1(
        lane.lookup_cache_salt,
        lane.lookup_synced_len,
        lane.lookup_tail_len,
    ) || ahead_meta.is_some_and(|(s, sl, tl)| matches_exact_o1(s, sl, tl));

    if exact_skip {
        lane.lookup_cache_salt = seq_salt;
        lane.lookup_synced_len = Some(ht.len());
    } else if lane.lookup_cache_salt == seq_salt
        && ht.len() >= 2
        && dctx.lookup.total_len().saturating_add(1) == ht.len()
        && lane.lookup_synced_len == Some(dctx.lookup.total_len())
        && !lt.is_empty()
        && {
            let prefix_len = ht.len() - 1;
            let tail = lane.lookup_tail_len.max(1).min(lt.len()).min(prefix_len);
            lt[lt.len() - tail..] == ht[prefix_len - tail..prefix_len]
        }
    {
        // O(1) 1-token bonus catchup after a 1D fallback commit!
        dctx.observe_tokens(&ht[ht.len() - 1..]);
        lane.lookup_synced_len = Some(dctx.lookup.total_len());
        lane.lookup_tail_len = 1;
    } else {
        dctx.lookup.sync_history(ht);
        lane.lookup_cache_salt = seq_salt;
        lane.lookup_synced_len = Some(dctx.lookup.total_len());
        lane.lookup_tail_len = ht.len().clamp(1, 8);
    }
    dctx.sync_tool_sam(ht, tokenizer);
}

#[inline]
fn push_unique_unevaluated<'a>(
    arr: &'a MxArray,
    out: &mut Vec<&'a MxArray>,
    seen: &mut HashSet<usize>,
) {
    let ptr = arr.as_raw_ptr() as usize;
    if seen.insert(ptr) && !arr.is_available() {
        out.push(arr);
    }
}

/// Collect unevaluated pending KV pool writes across all coordinator groups
/// without clearing their dirty marks (call `mark_pending_pool_writes_submitted_all`
/// after `async_eval` succeeds).
fn collect_pending_pool_writes_all(coord: &Inkling2KVCacheCoordinator) -> Vec<MxArray> {
    let mut out = Vec::new();
    for gid in 0..coord.groups().len() {
        if let Ok(adapter) = coord.adapter(gid) {
            out.extend(adapter.pending_pool_write_arrays_for_eval());
        }
    }
    out
}

fn mark_pending_pool_writes_submitted_all(coord: &mut Inkling2KVCacheCoordinator) {
    for gid in 0..coord.groups().len() {
        if let Ok(adapter) = coord.adapter_mut(gid) {
            adapter.mark_pending_pool_writes_submitted();
        }
    }
}

fn discard_pending_pool_writes_all(coord: &mut Inkling2KVCacheCoordinator) {
    for gid in 0..coord.groups().len() {
        if let Ok(adapter) = coord.adapter_mut(gid) {
            adapter.discard_pending_pool_writes();
        }
    }
}

/// Thin wrapper implementing [`SpecPagedCache`] over `Option<&mut Inkling2KVCacheCoordinator>`
/// (mirroring Qwen 3.5's `MtpCache<'a>`).
struct CoordinatorCache<'a>(Option<&'a mut Inkling2KVCacheCoordinator>);

impl CoordinatorCache<'_> {
    fn coord(&self) -> std::result::Result<&Inkling2KVCacheCoordinator, String> {
        self.0
            .as_deref()
            .ok_or_else(|| "Inkling2 scheduled DSpark has no paged KV coordinator".to_string())
    }

    fn coord_mut(&mut self) -> std::result::Result<&mut Inkling2KVCacheCoordinator, String> {
        self.0
            .as_deref_mut()
            .ok_or_else(|| "Inkling2 scheduled DSpark has no paged KV coordinator".to_string())
    }
}

impl SpecPagedCache for CoordinatorCache<'_> {
    fn reserve_lookahead(&mut self, seq_id: u32, rows: usize) -> std::result::Result<bool, String> {
        self.coord_mut()?.reserve_lookahead(seq_id, rows)
    }

    fn record_rows(&mut self, seq_id: u32, tokens: &[u32]) -> std::result::Result<(), String> {
        self.coord_mut()?.record_rows(seq_id, tokens)
    }

    fn patch_recorded_tokens(
        &mut self,
        seq_id: u32,
        tokens: &[u32],
    ) -> std::result::Result<(), String> {
        self.coord_mut()?.patch_recorded_tokens(seq_id, tokens)
    }

    fn rollback_rows(&mut self, seq_id: u32, rows: usize) -> std::result::Result<(), String> {
        self.coord_mut()?.rollback_rows(seq_id, rows)
    }

    fn settle_committed(
        &mut self,
        seq_id: u32,
        committed_tokens: u64,
    ) -> std::result::Result<(), String> {
        self.coord_mut()?.settle_committed(seq_id, committed_tokens)
    }

    fn settle_captures_durable_state(&self) -> bool {
        false
    }

    fn frontier(&self, seq_id: u32) -> Option<SpecFrontier> {
        self.coord().ok()?.frontier(seq_id)
    }
}

impl Inkling2Inner {
    /// Begin scheduled DSpark speculation for `seq_id` starting at `position`.
    ///
    /// - At `position == 0`: allocates a fresh [`Inkling2DsparkContext`].
    /// - At `position > 0`: continues speculating if `seq_id` ALREADY holds a matching live
    ///   draft context at `position` (e.g. live multi-turn continuation); otherwise returns
    ///   `Ok(false)` so the turn keeps its cached target prefix and runs scheduled AR cleanly!
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn begin_scheduled_dspark(&mut self, seq_id: SeqId, position: u32) -> Result<bool> {
        self.begin_scheduled_dspark_inner(seq_id, position)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn begin_scheduled_dspark(&mut self, seq_id: SeqId, position: u32) -> Result<bool> {
        self.begin_scheduled_dspark_inner(seq_id, position)
    }

    fn begin_scheduled_dspark_inner(&mut self, seq_id: SeqId, position: u32) -> Result<bool> {
        if self.scheduled_dspark.lane_batch.is_some()
            || self.scheduled_dspark.open_multi_tree.is_some()
        {
            return Err(Error::from_reason(
                "cannot begin scheduled Inkling2 speculation during an open verify batch",
            ));
        }
        if let Some(ref mut multi) = self.scheduled_dspark.multi_lane_tree_decode_ahead {
            multi.entries.remove(&seq_id);
            if multi.entries.is_empty() {
                self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
            }
        }
        let Some(max_spec) = self.active_draft_block_size() else {
            return Ok(false);
        };
        if position == 0 {
            self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
            let ctx = if let Some(ref draft) = self.dflash2 {
                Inkling2DraftContext::Dflash2(Box::new(Inkling2Dflash2Context::new(&draft.config)))
            } else if let Some(ref draft) = self.dspark {
                Inkling2DraftContext::Dspark(Inkling2DsparkContext::new(
                    draft.config.num_hidden_layers,
                ))
            } else {
                return Ok(false);
            };
            self.scheduled_dspark
                .seq_lanes
                .insert(seq_id, Inkling2ScheduledDsparkLane::new(ctx, max_spec));
            return Ok(true);
        }

        // Check if `seq_id` already owns a matching draft context at exact `position`.
        if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id)
            && lane.open.is_none()
            && lane.open_tree.is_none()
            && lane.ctx.committed_len() as u32 == position
        {
            if let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx {
                dctx.reset_lookup_for_turn();
            }
            lane.invalidate_lookup_sync();
            lane.tree_policy = Inkling2VerifyTreePolicy::from_env();
            lane.cost_overrides = Inkling2CostCurveOverrides::from_env();
            lane.dflash2_adaptive_depth.refresh_enabled_from_env();
            return Ok(true);
        }
        // Any remaining branch will replace or remove `seq_lanes[seq_id]`; retract any stale
        // open solo verify tree first so `VerifyTicket::drop` can never trip.
        self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
        if let Some(mut ctx) = self.dspark_turn_contexts.remove(&seq_id)
            && ctx.committed_len() as u32 == position
        {
            if let Inkling2DraftContext::Dflash2(ref mut dctx) = ctx {
                dctx.reset_lookup_for_turn();
            }
            self.scheduled_dspark
                .seq_lanes
                .insert(seq_id, Inkling2ScheduledDsparkLane::new(ctx, max_spec));
            return Ok(true);
        }

        // Restored from RAM/SSD StateStore (or live continuation after an AR turn on a
        // DFlash2-loaded model): restore the DFlash2 sliding ring from the captured 4-bit
        // DraftContextWindow, or skip straight to `record_only` when the suffix alone fills
        // the entire DFlash2 sliding window!
        if let Some(ref draft) = self.dflash2 {
            let restored = self
                .paged
                .as_mut()
                .and_then(|rt| rt.restored_draft_windows.remove(&seq_id))
                .filter(|r| r.depth == position);
            let lineage: Option<Vec<u32>> = self.paged.as_ref().and_then(|rt| {
                let tokens = rt.coordinator.full_adapter().request_tokens_for(seq_id)?;
                tokens.get(..position as usize).map(|s| s.to_vec())
            });
            if let (Some(restored), Some(lineage)) = (restored, lineage.as_ref()) {
                if restored.suffix_len >= draft.config.sliding_window {
                    let mut dctx = Inkling2Dflash2Context::new(&draft.config);
                    match dctx.cache.record_only(lineage) {
                        Ok(()) => {
                            self.scheduled_dspark.seq_lanes.insert(
                                seq_id,
                                Inkling2ScheduledDsparkLane::new(
                                    Inkling2DraftContext::Dflash2(Box::new(dctx)),
                                    max_spec,
                                ),
                            );
                            return Ok(true);
                        }
                        Err(err) => {
                            tracing::warn!(
                                "Inkling2 scheduled DFlash2 record_only failed for seq {seq_id} \
                                 at position {position} (falling back to scheduled AR): {err}"
                            );
                            if let Some(rt) = self.paged.as_mut() {
                                rt.invalidate_draft_window(seq_id);
                            }
                        }
                    }
                } else {
                    let expected_slots = u32::try_from(draft.config.sliding_window).ok();
                    let restore_res: Result<Option<Inkling2Dflash2Context>> = (|| {
                        // Prefer the already-materialized live `DraftContextWindow` at exact
                        // `position` (avoiding a duplicate `packed.to_window()` allocation).
                        let live_win = self.paged.as_ref().and_then(|rt| {
                            rt.draft_windows.get(&seq_id).filter(|w| {
                                expected_slots.is_none_or(|s| w.slots() == s)
                                    && w.width() == draft.config.context_width()
                                    && w.end() == position
                                    && w.begin() == position.saturating_sub(w.slots())
                            })
                        });
                        let maybe_owned_win;
                        let win_ref = if let Some(live) = live_win {
                            Some(live)
                        } else if let Some(ref packed) = restored.window {
                            maybe_owned_win = Some(packed.to_window()?);
                            maybe_owned_win.as_ref()
                        } else {
                            None
                        };
                        let Some(win) = win_ref else {
                            return Ok(None);
                        };
                        #[cfg(any(test, feature = "test-hooks"))]
                        if super::scheduler::FAIL_DRAFT_KV_RESTORE_SEQ.with(std::cell::Cell::get)
                            == Some(seq_id)
                        {
                            super::scheduler::DRAFT_KV_RESTORE_INJECTED_COUNT
                                .with(|c| c.set(c.get().saturating_add(1)));
                            return Err(Error::from_reason(format!(
                                "injected DFlash2 draft KV restore failure for seq {seq_id}"
                            )));
                        }
                        let mut dctx = Inkling2Dflash2Context::new(&draft.config);
                        dctx.cache = crate::models::qwen3_5::dflash2::DFlash2ContextCache::restore(
                            dctx.cache, draft, win, lineage,
                        )?;
                        Ok(Some(dctx))
                    })(
                    );
                    match restore_res {
                        Ok(Some(dctx)) => {
                            self.scheduled_dspark.seq_lanes.insert(
                                seq_id,
                                Inkling2ScheduledDsparkLane::new(
                                    Inkling2DraftContext::Dflash2(Box::new(dctx)),
                                    max_spec,
                                ),
                            );
                            return Ok(true);
                        }
                        Ok(None) => {}
                        Err(err) => {
                            tracing::warn!(
                                "Inkling2 scheduled DFlash2 context restore failed for seq \
                                 {seq_id} at position {position} (falling back to scheduled AR): \
                                 {err}"
                            );
                            if let Some(rt) = self.paged.as_mut() {
                                rt.invalidate_draft_window(seq_id);
                            }
                        }
                    }
                }
            } else if let Some(lineage) = lineage.as_ref() {
                let expected_slots = u32::try_from(draft.config.sliding_window).ok();
                let restore_res: Result<Option<Inkling2Dflash2Context>> = (|| {
                    let Some(win) = self.paged.as_ref().and_then(|rt| {
                        rt.draft_windows.get(&seq_id).filter(|w| {
                            expected_slots.is_none_or(|s| w.slots() == s)
                                && w.width() == draft.config.context_width()
                                && w.end() == position
                                && w.begin() == position.saturating_sub(w.slots())
                        })
                    }) else {
                        return Ok(None);
                    };
                    #[cfg(any(test, feature = "test-hooks"))]
                    if super::scheduler::FAIL_DRAFT_KV_RESTORE_SEQ.with(std::cell::Cell::get)
                        == Some(seq_id)
                    {
                        super::scheduler::DRAFT_KV_RESTORE_INJECTED_COUNT
                            .with(|c| c.set(c.get().saturating_add(1)));
                        return Err(Error::from_reason(format!(
                            "injected DFlash2 draft KV restore failure for seq {seq_id}"
                        )));
                    }
                    let mut dctx = Inkling2Dflash2Context::new(&draft.config);
                    dctx.cache = crate::models::qwen3_5::dflash2::DFlash2ContextCache::restore(
                        dctx.cache, draft, win, lineage,
                    )?;
                    Ok(Some(dctx))
                })();
                match restore_res {
                    Ok(Some(dctx)) => {
                        self.scheduled_dspark.seq_lanes.insert(
                            seq_id,
                            Inkling2ScheduledDsparkLane::new(
                                Inkling2DraftContext::Dflash2(Box::new(dctx)),
                                max_spec,
                            ),
                        );
                        return Ok(true);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!(
                            "Inkling2 scheduled DFlash2 live-window restore failed for seq \
                             {seq_id} at position {position} (falling back to scheduled AR): \
                             {err}"
                        );
                        if let Some(rt) = self.paged.as_mut() {
                            rt.invalidate_draft_window(seq_id);
                        }
                    }
                }
            }
        }

        // Restored from cold RAM/SSD state without draft context: keep target prefix and run AR.
        self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
        self.scheduled_dspark.seq_lanes.remove(&seq_id);
        self.scheduled_dspark.sync_decode_limit();
        Ok(false)
    }

    /// Reserve speculative lookahead rows for `seq_id` across both Global & SWA pools.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reserve_scheduled_dspark(
        &mut self,
        seq_id: SeqId,
        queries: usize,
    ) -> Result<bool> {
        self.reserve_scheduled_dspark_inner(seq_id, queries)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reserve_scheduled_dspark(&mut self, seq_id: SeqId, queries: usize) -> Result<bool> {
        self.reserve_scheduled_dspark_inner(seq_id, queries)
    }

    fn reserve_scheduled_dspark_inner(&mut self, seq_id: SeqId, queries: usize) -> Result<bool> {
        let rt = self.paged.as_mut().ok_or_else(|| {
            Error::from_reason("scheduled Inkling2 speculative reservation has no paged runtime")
        })?;
        rt.coordinator
            .reserve_lookahead(seq_id, queries)
            .map_err(Error::from_reason)
    }

    /// Strict non-failing transactional optional lookahead reservation for scheduled solo
    /// verify-tree.
    ///
    /// Pre-flights EVERY KV group against `free_blocks - held_blocks()` when widening past the
    /// scheduler-claimed 8-row wave (`queries > 8`, so optional lookahead never evicts another
    /// turn's cached prefix even under a late sibling-group refusal) and `(free + evictable) -
    /// held_blocks()` otherwise, BEFORE calling `reserve_lookahead` (with growth held across every
    /// group so optional lookahead never grows pools outside the governor). If a later group still
    /// refuses (e.g. a governor hold increased between preflight and Group 1 allocation), rolls back any excess unrecorded tail blocks
    /// allocated in earlier groups and restores ONLY `seq_id`'s prior refusal entry (preserving
    /// every other sequence's refusal intact), returning `Ok(false)` cleanly with zero leaked
    /// pages, zero pool growth, and zero collateral refusal clearing — allowing the caller to
    /// shrink deterministically to `<= 8` (already covered by the scheduler's 1D claim) or fall
    /// back to 1D before touching RNG.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_reserve_scheduled_solo_tree_lookahead(
        &mut self,
        seq_id: SeqId,
        queries: usize,
    ) -> Result<bool> {
        self.try_reserve_scheduled_solo_tree_lookahead_inner(seq_id, queries)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_reserve_scheduled_solo_tree_lookahead(
        &mut self,
        seq_id: SeqId,
        queries: usize,
    ) -> Result<bool> {
        self.try_reserve_scheduled_solo_tree_lookahead_inner(seq_id, queries)
    }

    fn try_reserve_scheduled_solo_tree_lookahead_inner(
        &mut self,
        seq_id: SeqId,
        queries: usize,
    ) -> Result<bool> {
        let rt = self.paged.as_mut().ok_or_else(|| {
            Error::from_reason("scheduled Inkling2 solo tree reservation has no paged runtime")
        })?;
        let Some(rows_u32) = u32::try_from(queries).ok() else {
            return Ok(false);
        };
        let num_groups = rt.coordinator.groups().len();
        let mut prior_blocks = Vec::with_capacity(num_groups);
        let mut prior_refusals = Vec::with_capacity(num_groups);
        for gid in 0..num_groups {
            let adapter = rt.coordinator.adapter(gid).map_err(Error::from_reason)?;
            let Some(current_tokens) = adapter
                .request_tokens_for(seq_id)
                .map(|tokens| tokens.len() as u32)
            else {
                return Ok(false);
            };
            let Some(new_total) = current_tokens.checked_add(rows_u32) else {
                return Ok(false);
            };
            if new_total > adapter.max_capacity_tokens() {
                return Ok(false);
            }
            let bs = adapter.block_size();
            if bs == 0 {
                return Ok(false);
            }
            let Some(current_blocks) = adapter
                .block_table_for(seq_id)
                .map(|table| table.num_blocks())
            else {
                return Ok(false);
            };
            prior_blocks.push(current_blocks);
            prior_refusals.push(adapter.block_refusal_for(seq_id));
            let current_blocks_u32 = u32::try_from(current_blocks).unwrap_or(u32::MAX);
            let needed_blocks = new_total.div_ceil(bs).saturating_sub(current_blocks_u32);
            if needed_blocks == 0 {
                continue;
            }
            let tel = adapter.block_telemetry().map_err(Error::from_reason)?;
            let available = if queries > 8 {
                // Optional tree widening beyond the scheduler-claimed 8-row wave must only
                // consume already-free blocks so neither optional speculation nor a late
                // refusal in a sibling KV group can permanently evict another turn's cached
                // prefix (`BlockAllocator::allocate` always pops `free_blocks` before evicting).
                tel.free_blocks
            } else {
                tel.free_blocks.saturating_add(tel.evictable_blocks)
            };
            let held = adapter.held_blocks();
            if needed_blocks > available.saturating_sub(held) {
                return Ok(false);
            }
        }
        let mut prior_growth_holds = Vec::with_capacity(num_groups);
        for gid in 0..num_groups {
            let adapter = rt
                .coordinator
                .adapter_mut(gid)
                .map_err(Error::from_reason)?;
            prior_growth_holds.push(adapter.growth_hold());
            adapter.set_growth_hold(true);
        }
        let reserve_res = rt.coordinator.reserve_lookahead(seq_id, queries);
        for (gid, prior_hold) in prior_growth_holds.into_iter().enumerate() {
            if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                adapter.set_growth_hold(prior_hold);
            }
        }
        let rollback_probe =
            |coord: &mut Inkling2KVCacheCoordinator| -> std::result::Result<(), String> {
                let mut first_err: Option<String> = None;
                for gid in 0..num_groups {
                    match coord.adapter_mut(gid) {
                        Ok(adapter) => {
                            if let Err(err) = adapter
                                .release_unrecorded_tail_blocks_for(seq_id, prior_blocks[gid])
                                && first_err.is_none()
                            {
                                first_err = Some(err);
                            }
                            adapter.restore_block_refusal_for(seq_id, prior_refusals[gid]);
                        }
                        Err(err) if first_err.is_none() => first_err = Some(err),
                        Err(_) => {}
                    }
                }
                first_err.map_or(Ok(()), Err)
            };
        match reserve_res {
            Ok(true) => Ok(true),
            Ok(false) => {
                rollback_probe(&mut rt.coordinator).map_err(Error::from_reason)?;
                Ok(false)
            }
            Err(err)
                if err.contains("context_length_exceeded:")
                    || err.contains("could not reserve") =>
            {
                rollback_probe(&mut rt.coordinator).map_err(Error::from_reason)?;
                Ok(false)
            }
            Err(err) => {
                let _ = rollback_probe(&mut rt.coordinator);
                Err(Error::from_reason(err))
            }
        }
    }

    /// Propose up to `max_drafts` tokens from `seq_id`'s DFlash2 or DSpark context.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn propose_scheduled_dspark(
        &mut self,
        seq_id: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<DsparkProposal> {
        self.propose_scheduled_dspark_inner(seq_id, anchor, max_drafts, params, rng, confidence)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn propose_scheduled_dspark(
        &mut self,
        seq_id: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<DsparkProposal> {
        self.propose_scheduled_dspark_inner(seq_id, anchor, max_drafts, params, rng, confidence)
    }

    fn propose_scheduled_dspark_inner(
        &mut self,
        seq_id: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<DsparkProposal> {
        if self.scheduled_dspark.open_multi_tree.is_some() {
            return Err(Error::from_reason(
                "scheduled Inkling2 propose: prior multi-lane verify tree was not committed",
            ));
        }
        if let Some(ref mut multi) = self.scheduled_dspark.multi_lane_tree_decode_ahead {
            multi.entries.remove(&seq_id);
            if multi.entries.is_empty() {
                self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
            }
        }
        let (is_dflash2, res) = {
            let lane = self
                .scheduled_dspark
                .seq_lanes
                .get_mut(&seq_id)
                .ok_or_else(|| missing_lane(seq_id))?;
            if lane.open.is_some() || lane.open_tree.is_some() {
                return Err(Error::from_reason(
                    "scheduled Inkling2 propose: prior verify was not committed",
                ));
            }
            lane.tree_decode_ahead = None;
            let Inkling2ScheduledDsparkLane {
                ctx,
                adaptive_depth,
                dflash2_adaptive_depth,
                ..
            } = lane;
            match ctx {
                Inkling2DraftContext::Dflash2(dctx) => {
                    let draft = self.dflash2.as_ref().ok_or_else(missing_draft)?;
                    let effective_drafts =
                        if !confidence && params.mtp_depth >= draft.config.block_size {
                            dflash2_adaptive_depth.choose_drafts(
                                max_drafts,
                                dctx.committed_len().max(0) as u32,
                                1,
                            )
                        } else {
                            max_drafts
                        };
                    let mut view = Inkling2TargetView {
                        embed_tokens: &self.embed_tokens,
                        embed_norm: &self.embed_norm,
                        lm_head: &self.lm_head,
                        lm_head_bf16_unpadded: self.lm_head_bf16_unpadded.as_ref(),
                        rms_norm_eps: self.config.rms_norm_eps as f32,
                        unpadded_vocab_size: self.config.effective_unpadded_vocab_size(),
                    };
                    (
                        true,
                        dctx.propose_block(
                            draft,
                            &mut view,
                            anchor,
                            effective_drafts,
                            params,
                            rng,
                            confidence,
                        ),
                    )
                }
                Inkling2DraftContext::Dspark(dctx) => {
                    let draft = self.dspark.as_ref().ok_or_else(missing_draft)?;
                    let effective_drafts = if params.mtp_adaptive_depth {
                        adaptive_depth.current_depth(max_drafts)
                    } else {
                        max_drafts
                    };
                    (
                        false,
                        dctx.propose_block(
                            draft,
                            &self.embed_tokens,
                            &self.embed_norm,
                            &self.lm_head,
                            anchor,
                            effective_drafts,
                            params,
                            rng,
                        ),
                    )
                }
            }
        };
        let res = match res {
            Ok(prop) => {
                let flush_res = if scheduled_async_overlap_available() {
                    let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(4);
                    let dw = self
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.draft_windows.get(&seq_id));
                    collect_proposal_overlap_arrays(&prop, dw, &mut submit_refs);
                    if submit_refs.is_empty() {
                        Ok(())
                    } else {
                        MxArray::async_eval_arrays_with_context(
                            &submit_refs,
                            "inkling2_scheduled_propose",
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
            if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id)
                && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
            {
                dctx.cache.restore_pre_propose_handles();
            }
            self.scheduled_dspark.seq_lanes.remove(&seq_id);
            self.dspark_turn_contexts.remove(&seq_id);
            self.scheduled_dspark.sync_decode_limit();
        }
        res
    }

    /// Batched multi-lane scheduled proposal: stacks `2..=4` DFlash2 lanes through
    /// [`Inkling2Dflash2Context::propose_blocks_batched`] (sharing ONE embed, ONE
    /// 5-layer draft pass, and ONE `lm_head` read across the wave) and stacks DSpark
    /// lanes through [`super::dspark::Inkling2DsparkModel::propose_blocks_batched`].
    /// Single-lane requests stay on [`Self::propose_scheduled_dspark`] so solo DFlash2
    /// turns keep their compiled 8-row Metal draft graph.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn propose_scheduled_dspark_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        self.propose_scheduled_dspark_batch_inner(requests)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn propose_scheduled_dspark_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        self.propose_scheduled_dspark_batch_inner(requests)
    }

    fn propose_scheduled_dspark_batch_inner(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        if requests.len() <= 1 {
            return requests
                .iter_mut()
                .map(|req| {
                    self.propose_scheduled_dspark(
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
        if self.scheduled_dspark.open_multi_tree.is_some() {
            return requests
                .iter()
                .map(|_| {
                    Err(Error::from_reason(
                        "scheduled Inkling2 propose: prior multi-lane verify tree was not committed",
                    ))
                })
                .collect();
        }
        self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
        if self.dflash2.is_some() {
            let mut results: Vec<Option<Result<DsparkProposal>>> =
                (0..requests.len()).map(|_| None).collect();
            let mut extracted: Vec<(usize, SeqId, Inkling2ScheduledDsparkLane)> =
                Vec::with_capacity(requests.len());

            for (i, req) in requests.iter().enumerate() {
                match self.scheduled_dspark.seq_lanes.remove(&req.seq_id) {
                    None => results[i] = Some(Err(missing_lane(req.seq_id))),
                    Some(lane) if lane.open.is_some() || lane.open_tree.is_some() => {
                        self.scheduled_dspark.seq_lanes.insert(req.seq_id, lane);
                        results[i] = Some(Err(Error::from_reason(
                            "scheduled Inkling2 propose: prior verify was not committed",
                        )));
                    }
                    Some(lane) if !matches!(lane.ctx, Inkling2DraftContext::Dflash2(_)) => {
                        self.scheduled_dspark.seq_lanes.insert(req.seq_id, lane);
                        results[i] = Some(Err(Error::from_reason(
                            "scheduled Inkling2 DFlash2 batch encountered DSpark lane",
                        )));
                    }
                    Some(mut lane) if req.max_drafts == 0 => {
                        lane.tree_decode_ahead = None;
                        self.scheduled_dspark.seq_lanes.insert(req.seq_id, lane);
                        results[i] = Some(Ok(empty_proposal()));
                    }
                    Some(mut lane) => {
                        lane.tree_decode_ahead = None;
                        extracted.push((i, req.seq_id, lane));
                    }
                }
            }

            if !extracted.is_empty() {
                let mut req_slots: Vec<Option<&mut ScheduledProposalRequest<'_>>> =
                    requests.iter_mut().map(Some).collect();
                if let Some(ref draft) = self.dflash2 {
                    let mut view = Inkling2TargetView {
                        embed_tokens: &self.embed_tokens,
                        embed_norm: &self.embed_norm,
                        lm_head: &self.lm_head,
                        lm_head_bf16_unpadded: self.lm_head_bf16_unpadded.as_ref(),
                        rms_norm_eps: self.config.rms_norm_eps as f32,
                        unpadded_vocab_size: self.config.effective_unpadded_vocab_size(),
                    };
                    for chunk in extracted.chunks_mut(INKLING2_WAVE_LANES) {
                        if chunk.len() == 1 {
                            let (orig_idx, seq_id, lane) = &mut chunk[0];
                            let Inkling2ScheduledDsparkLane {
                                ctx,
                                dflash2_adaptive_depth,
                                ..
                            } = lane;
                            if let (Inkling2DraftContext::Dflash2(dctx), Some(req)) =
                                (ctx, req_slots[*orig_idx].take())
                            {
                                let effective_drafts = if !req.confidence
                                    && req.params.mtp_depth >= draft.config.block_size
                                {
                                    dflash2_adaptive_depth.choose_drafts(
                                        req.max_drafts,
                                        dctx.committed_len().max(0) as u32,
                                        1,
                                    )
                                } else {
                                    req.max_drafts
                                };
                                let prop_res = dctx
                                    .propose_block(
                                        draft,
                                        &mut view,
                                        req.anchor,
                                        effective_drafts,
                                        req.params,
                                        req.rng,
                                        req.confidence,
                                    )
                                    .and_then(|prop| {
                                        if scheduled_async_overlap_available() {
                                            let mut submit_refs: Vec<&MxArray> =
                                                Vec::with_capacity(4);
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
                                                    "inkling2_scheduled_propose_batch",
                                                )?;
                                            }
                                        }
                                        Ok(prop)
                                    });
                                if prop_res.is_err() {
                                    dctx.cache.restore_pre_propose_handles();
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
                        let mut chunk_effective_drafts = vec![0usize; chunk.len()];
                        let active_lanes = chunk.len();
                        {
                            let mut wave_indices = Vec::with_capacity(chunk.len());
                            let mut wave_lanes = Vec::with_capacity(chunk.len());
                            let mut wave_rngs: Vec<&mut dyn rand::Rng> =
                                Vec::with_capacity(chunk.len());
                            for (slot_idx, ((orig_idx, _, lane), req_opt)) in
                                chunk.iter_mut().zip(chunk_reqs.iter_mut()).enumerate()
                            {
                                let Inkling2ScheduledDsparkLane {
                                    ctx,
                                    dflash2_adaptive_depth,
                                    ..
                                } = lane;
                                if let (Inkling2DraftContext::Dflash2(dctx), Some(req)) =
                                    (ctx, req_opt.as_deref_mut())
                                {
                                    let effective_drafts = if !req.confidence
                                        && req.params.mtp_depth >= draft.config.block_size
                                    {
                                        dflash2_adaptive_depth.choose_drafts(
                                            req.max_drafts,
                                            dctx.committed_len().max(0) as u32,
                                            active_lanes,
                                        )
                                    } else {
                                        req.max_drafts
                                    };
                                    chunk_effective_drafts[slot_idx] = effective_drafts;
                                    wave_indices.push(*orig_idx);
                                    wave_lanes.push(BatchedDflash2Lane {
                                        ctx: dctx,
                                        anchor_id: req.anchor,
                                        max_drafts: effective_drafts,
                                        params: req.params,
                                        confidence: req.confidence,
                                    });
                                    wave_rngs.push(&mut *req.rng);
                                }
                            }
                            let prop_results = Inkling2Dflash2Context::propose_blocks_batched(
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
                            let mut submitted_chunk_slots: Vec<usize> =
                                Vec::with_capacity(chunk.len());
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
                                            submitted_chunk_slots.push(slot_idx);
                                        }
                                    }
                                }
                                if submit_refs.is_empty() {
                                    Ok(())
                                } else {
                                    MxArray::async_eval_arrays_with_context(
                                        &submit_refs,
                                        "inkling2_scheduled_propose_batch",
                                    )
                                }
                            };
                            if let Err(err) = flush_res {
                                // Drop all failed batched proposal outputs, restore every
                                // submitted lane's pre-propose committed ring handles, and
                                // invalidate any unevaluated optional `draft_window` before
                                // retrying each lane independently so no array from the failed
                                // command buffer (including an optional draft-window root) is
                                // ever re-evaluated and healthy peers stay alive in `seq_lanes`.
                                for &slot_idx in &submitted_chunk_slots {
                                    let (orig_idx, seq_id, lane) = &mut chunk[slot_idx];
                                    results[*orig_idx] =
                                        Some(Err(Error::from_reason(err.reason.clone())));
                                    if let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx {
                                        dctx.cache.restore_pre_propose_handles();
                                    }
                                    if let Some(rt) = self.paged.as_mut() {
                                        let has_unevaluated_dw =
                                            rt.draft_windows.get(seq_id).is_some_and(|dw| {
                                                let mut dw_refs = Vec::with_capacity(2);
                                                dw.collect_arrays(&mut dw_refs);
                                                dw_refs.iter().any(|arr| !arr.is_available())
                                            });
                                        if has_unevaluated_dw {
                                            rt.invalidate_draft_window(*seq_id);
                                        }
                                    }
                                }
                                for &slot_idx in &submitted_chunk_slots {
                                    let (orig_idx, seq_id, lane) = &mut chunk[slot_idx];
                                    let effective_drafts = chunk_effective_drafts[slot_idx];
                                    if let (Inkling2DraftContext::Dflash2(dctx), Some(req)) =
                                        (&mut lane.ctx, chunk_reqs[slot_idx].as_deref_mut())
                                    {
                                        let solo_res = dctx
                                            .propose_block(
                                                draft,
                                                &mut view,
                                                req.anchor,
                                                effective_drafts,
                                                req.params,
                                                &mut *req.rng,
                                                req.confidence,
                                            )
                                            .and_then(|prop| {
                                                let mut lane_refs: Vec<&MxArray> =
                                                    Vec::with_capacity(4);
                                                let dw = self
                                                    .paged
                                                    .as_ref()
                                                    .and_then(|rt| rt.draft_windows.get(seq_id));
                                                collect_proposal_overlap_arrays(
                                                    &prop,
                                                    dw,
                                                    &mut lane_refs,
                                                );
                                                if !lane_refs.is_empty() {
                                                    MxArray::async_eval_arrays_with_context(
                                                        &lane_refs,
                                                        "inkling2_scheduled_propose_solo_retry",
                                                    )?;
                                                }
                                                Ok(prop)
                                            });
                                        if solo_res.is_err() {
                                            dctx.cache.restore_pre_propose_handles();
                                        }
                                        results[*orig_idx] = Some(solo_res);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for &(orig_idx, _, _) in &extracted {
                        results[orig_idx] = Some(Err(missing_draft()));
                    }
                }
                let mut discarded_any = false;
                for (orig_idx, seq_id, lane) in extracted {
                    if results[orig_idx].as_ref().is_some_and(Result::is_ok) {
                        self.scheduled_dspark.seq_lanes.insert(seq_id, lane);
                    } else {
                        // Discard the failing lane's draft owner so a dirty/errored draft
                        // context is never parked back into `dspark_turn_contexts`.
                        self.dspark_turn_contexts.remove(&seq_id);
                        discarded_any = true;
                    }
                }
                if discarded_any {
                    self.scheduled_dspark.sync_decode_limit();
                }
            }

            return results
                .into_iter()
                .map(|opt| {
                    opt.unwrap_or_else(|| {
                        Err(Error::from_reason(
                            "scheduled Inkling2 DFlash2 propose missing slot",
                        ))
                    })
                })
                .collect();
        }
        let Some(ref draft) = self.dspark else {
            return requests.iter().map(|_| Err(missing_draft())).collect();
        };

        let mut results: Vec<Option<Result<DsparkProposal>>> =
            (0..requests.len()).map(|_| None).collect();
        let mut valid_indices = Vec::with_capacity(requests.len());
        let mut lanes: Vec<BatchedDsparkLane<'_>> = Vec::with_capacity(requests.len());

        for (i, req) in requests.iter().enumerate() {
            match self.scheduled_dspark.seq_lanes.get(&req.seq_id) {
                None => results[i] = Some(Err(missing_lane(req.seq_id))),
                Some(lane) if lane.open.is_some() || lane.open_tree.is_some() => {
                    results[i] = Some(Err(Error::from_reason(
                        "scheduled Inkling2 DSpark propose: prior verify was not committed",
                    )));
                }
                Some(lane) => match &lane.ctx {
                    Inkling2DraftContext::Dspark(dctx) => {
                        let effective_drafts = if req.params.mtp_adaptive_depth {
                            lane.adaptive_depth.current_depth(req.max_drafts)
                        } else {
                            req.max_drafts
                        };
                        valid_indices.push(i);
                        lanes.push(BatchedDsparkLane {
                            ctx: dctx,
                            anchor_id: req.anchor,
                            max_drafts: effective_drafts,
                            params: req.params,
                        });
                    }
                    Inkling2DraftContext::Dflash2(_) => {
                        results[i] = Some(Err(Error::from_reason(
                            "scheduled Inkling2 DSpark batch encountered DFlash2 lane",
                        )));
                    }
                },
            }
        }

        if !valid_indices.is_empty() {
            let mut valid_reqs: Vec<&mut ScheduledProposalRequest<'_>> =
                Vec::with_capacity(valid_indices.len());
            let mut next_pos = 0usize;
            for (i, req) in requests.iter_mut().enumerate() {
                if next_pos < valid_indices.len() && valid_indices[next_pos] == i {
                    valid_reqs.push(req);
                    next_pos += 1;
                }
            }
            let batch_res = {
                let mut rngs: Vec<&mut dyn rand::Rng> = Vec::with_capacity(valid_reqs.len());
                for req in valid_reqs.iter_mut() {
                    rngs.push(&mut *req.rng);
                }
                draft.propose_blocks_batched(
                    &self.embed_tokens,
                    &self.embed_norm,
                    &self.lm_head,
                    &lanes,
                    &mut rngs,
                )
            };
            match batch_res {
                Ok(props) => {
                    for (&idx, prop) in valid_indices.iter().zip(props) {
                        results[idx] = Some(Ok(prop));
                    }
                    if scheduled_async_overlap_available() {
                        let mut submitted_positions: Vec<usize> =
                            Vec::with_capacity(valid_indices.len());
                        let flush_res = {
                            let mut submit_refs: Vec<&MxArray> =
                                Vec::with_capacity(valid_indices.len() * 3);
                            for (pos, &idx) in valid_indices.iter().enumerate() {
                                if let Some(Ok(ref prop)) = results[idx] {
                                    let before = submit_refs.len();
                                    collect_proposal_overlap_arrays(prop, None, &mut submit_refs);
                                    if submit_refs.len() > before {
                                        submitted_positions.push(pos);
                                    }
                                }
                            }
                            if submit_refs.is_empty() {
                                Ok(())
                            } else {
                                MxArray::async_eval_arrays_with_context(
                                    &submit_refs,
                                    "inkling2_scheduled_propose_batch",
                                )
                            }
                        };
                        if let Err(err) = flush_res {
                            for &pos in &submitted_positions {
                                results[valid_indices[pos]] =
                                    Some(Err(Error::from_reason(err.reason.clone())));
                            }
                            if valid_indices.len() > 1 {
                                for &pos in &submitted_positions {
                                    let idx = valid_indices[pos];
                                    let lane = &lanes[pos];
                                    let solo_res = lane
                                        .ctx
                                        .propose_block(
                                            draft,
                                            &self.embed_tokens,
                                            &self.embed_norm,
                                            &self.lm_head,
                                            lane.anchor_id,
                                            lane.max_drafts,
                                            lane.params,
                                            &mut *valid_reqs[pos].rng,
                                        )
                                        .and_then(|prop| {
                                            let mut lane_refs: Vec<&MxArray> =
                                                Vec::with_capacity(3);
                                            collect_proposal_overlap_arrays(
                                                &prop,
                                                None,
                                                &mut lane_refs,
                                            );
                                            if !lane_refs.is_empty() {
                                                MxArray::async_eval_arrays_with_context(
                                                    &lane_refs,
                                                    "inkling2_scheduled_propose_solo_retry",
                                                )?;
                                            }
                                            Ok(prop)
                                        });
                                    results[idx] = Some(solo_res);
                                }
                            }
                        }
                    }
                }
                Err(err) => {
                    for idx in valid_indices {
                        results[idx] = Some(Err(Error::from_reason(err.reason.clone())));
                    }
                }
            }
        }

        results
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "scheduled Inkling2 DSpark propose missing slot",
                    ))
                })
            })
            .collect()
    }

    /// Restore pre-proposal committed `DraftKvWindow` ring handles for `seq_id`
    /// before retrying solo `propose_scheduled` after a failed batched draft
    /// evaluation (so solo propose cannot re-evaluate a failed shared batch graph
    /// via handles mutated by `DraftKvWindow::with_block`).
    pub(crate) fn restore_scheduled_dspark_draft_handles(&mut self, seq_id: SeqId) {
        if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id)
            && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
        {
            dctx.cache.restore_pre_propose_handles();
        }
    }

    /// Feed prefill tapped hidden states (`[5, 23, 41, 48]`) into `seq_id`'s scheduled lane.
    pub(crate) fn append_scheduled_dspark_prefill(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        taps: &[MxArray],
        count: usize,
    ) -> Result<()> {
        let fused_to_record = {
            let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id) else {
                return Ok(());
            };
            if lane.ctx.committed_len() as u32 != first_pos {
                return Err(Error::from_reason(format!(
                    "scheduled Inkling2 prefill cursor mismatch for seq {seq_id}: draft={} target={first_pos}",
                    lane.ctx.committed_len()
                )));
            }
            match &mut lane.ctx {
                Inkling2DraftContext::Dspark(dctx) => {
                    let Some(ref draft) = self.dspark else {
                        return Ok(());
                    };
                    dctx.append_taps(draft, taps, count)?;
                    None
                }
                Inkling2DraftContext::Dflash2(dctx) => {
                    let Some(ref draft) = self.dflash2 else {
                        return Ok(());
                    };
                    let start = first_pos as usize;
                    let end = start.saturating_add(count);
                    let token_slice: Vec<u32> = self
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.coordinator.full_adapter().request_tokens_for(seq_id))
                        .and_then(|tokens| tokens.get(start..end).map(|s| s.to_vec()))
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "scheduled Inkling2 DFlash2 prefill missing recorded tokens [{start}..{end}) for seq {seq_id}"
                            ))
                        })?;
                    dctx.append_taps(draft, taps, &token_slice)?
                }
            }
        };
        if let Some(fused_kept) = fused_to_record
            && self
                .paged
                .as_ref()
                .is_some_and(|rt| rt.seq_reuse_cache(seq_id))
        {
            self.record_fused_to_draft_window_best_effort(seq_id, first_pos, &fused_kept);
        }
        Ok(())
    }

    /// Validate a single scheduled verify row's target frontier and draft owner before packing it
    /// into a multi-lane verify wave.
    pub(crate) fn validate_scheduled_dspark_verify_row(
        &mut self,
        row: &ScheduledVerifyRow,
    ) -> Result<()> {
        LaneVerify(self).validate_scheduled_verify_row(row)
    }

    /// Execute one scheduled verify step across speculative lanes (grouping 2..=4 full 8-row lanes
    /// into stacked `[N * 8]` verify waves!) plus any solo lanes / AR peers.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn verify_scheduled_dspark(
        &mut self,
        rows: &[ScheduledVerifyRow],
    ) -> Result<MxArray> {
        LaneVerify(self).verify_scheduled_rows(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn verify_scheduled_dspark(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        LaneVerify(self).verify_scheduled_rows(rows)
    }

    /// Device-ID and optional greedy-argmax variant of [`Self::verify_scheduled_dspark`].
    pub(crate) fn verify_scheduled_dspark_device(
        &mut self,
        rows: &[ScheduledVerifyRow],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        LaneVerify(self).verify_scheduled_rows_device(rows, device_draft_ids, greedy_argmax)
    }

    /// Patch placeholder verify token records for `seq_id` with real host token IDs
    /// (`[anchor, draft_0, ...]`) before [`Self::commit_scheduled_dspark`].
    pub(crate) fn patch_scheduled_dspark_verify_tokens(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> Result<()> {
        LaneVerify(self).patch_scheduled_verify_tokens(seq_id, tokens)
    }

    /// Commit one scheduled verify step across all rows in the wave.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_dspark(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dspark_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_dspark(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dspark_inner(rows)
    }

    fn commit_scheduled_dspark_inner(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        let results = LaneVerify(self).commit_scheduled_rows(rows)?;
        // On Metal (`supports_async_overlap()`) and single-stream CUDA (`cuda_ops_available()`),
        // leave a SOLO continuing speculative lane's newly appended draft context & live
        // DraftContextWindow lazy so `commit (append_taps + draft_window)` merges with the next
        // cycle's `propose` and kicks together via the post-propose async overlap flush.
        //
        // Multi-lane waves (`active_spec_commits >= 2`, or a partial wave where a peer failed)
        // run `append_taps_batched` over a shared `fused_all` graph across peers, so they MUST
        // flush here before the next wave's `propose_blocks_batched` — keeping every lane's ring
        // handles and `draft_window` independent if a subsequent batched propose fails and falls
        // back to solo retry. On Metal and CUDA this flush is non-blocking single-stream
        // `async_eval_arrays_with_context` (subsequent GPU ops execute in stream FIFO order, and
        // any CPU read explicitly evaluates). Turn-ending / parking lanes flush in
        // `park_scheduled_dspark`. Non-speculative AR peers and CPU-only hosts also flush here
        // to bound lazy graph depth.
        let async_overlap = scheduled_async_overlap_available();
        let active_spec_commits = rows
            .iter()
            .zip(&results)
            .filter(|(row, res)| {
                res.is_ok()
                    && row.keep > 0
                    && self.scheduled_dspark.seq_lanes.contains_key(&row.seq_id)
            })
            .count();
        let any_failed_keep = rows
            .iter()
            .zip(&results)
            .any(|(row, res)| res.is_err() && row.keep > 0);
        let defer_solo_spec_commit = async_overlap && active_spec_commits == 1 && !any_failed_keep;
        let mut arrays: Vec<&MxArray> = Vec::new();
        for (row, res) in rows.iter().zip(&results) {
            if res.is_err() || row.keep == 0 {
                continue;
            }
            let lane = self.scheduled_dspark.seq_lanes.get(&row.seq_id);
            if defer_solo_spec_commit && lane.is_some() {
                continue;
            }
            if let Some(ref rt) = self.paged
                && let Some(dw) = rt.draft_windows.get(&row.seq_id)
            {
                dw.collect_arrays(&mut arrays);
            }
            if let Some(lane) = lane {
                lane.ctx.collect_arrays(&mut arrays);
            }
        }
        arrays.retain(|arr| !arr.is_available());
        if !arrays.is_empty() {
            let _no_graphs = (crate::accelerator::cuda_ops_available()
                && (active_spec_commits >= 2 || any_failed_keep))
                .then(crate::accelerator::CudaGraphsGuard::disable_for_dynamic_batch);
            flush_scheduled_graph_with_context(&arrays, "inkling2_scheduled_commit")?;
        }
        Ok(results)
    }

    /// Attempt one scheduled solo exact 4-child `SampledVerifyTree` + SAM cycle for `req.seq_id`.
    ///
    /// Returns `Ok(None)` cleanly BEFORE touching `req.rng` or KV state whenever any
    /// precondition misses (e.g. non-DFlash2, greedy, penalized, shortened `mtp_depth`,
    /// `Off` policy, open batch/cycle, frontier mismatch, or unreservable lookahead).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_verify_scheduled_solo_tree_dflash2(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        self.try_verify_scheduled_solo_tree_dflash2_inner(req)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_verify_scheduled_solo_tree_dflash2(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        self.try_verify_scheduled_solo_tree_dflash2_inner(req)
    }

    fn try_verify_scheduled_solo_tree_dflash2_inner(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        // 1. Check all preconditions BEFORE touching RNG or KV.
        let Some(draft_block_size) = self.dflash2.as_ref().map(|d| d.config.block_size) else {
            return Ok(None);
        };
        let sampling_cfg = req.params.sampling_config.unwrap_or_default();
        let temperature_f64 = sampling_cfg.temperature.unwrap_or(1.0);
        let neutral_penalties = req.params.repetition_penalty == 1.0
            && req.params.presence_penalty == 0.0
            && req.params.frequency_penalty == 0.0;
        let greedy = neutral_penalties && is_greedy_temperature(temperature_f64);
        if !greedy && !sampled_tree_params_supported(req.params) {
            return Ok(None);
        }
        if req.params.mtp_depth < draft_block_size.max(1) {
            return Ok(None);
        }
        if self.scheduled_dspark.lane_batch.is_some()
            || self.scheduled_dspark.open_multi_tree.is_some()
        {
            return Ok(None);
        }
        if req.max_nodes < 2 || req.max_depth < 1 {
            return Ok(None);
        }
        let (tree_policy, cost_overrides) = {
            let Some(lane) = self.scheduled_dspark.seq_lanes.get(&req.seq_id) else {
                return Ok(None);
            };
            if !lane.tree_policy.tree_path_active()
                || lane.open.is_some()
                || lane.open_tree.is_some()
                || !matches!(lane.ctx, Inkling2DraftContext::Dflash2(_))
                || lane.ctx.committed_len() as u32 != req.first_position
            {
                return Ok(None);
            }
            (lane.tree_policy, lane.cost_overrides)
        };
        let frontier_ok = self
            .paged
            .as_ref()
            .and_then(|rt| rt.coordinator.frontier(req.seq_id))
            .is_some_and(|f| f.attn_tokens == u64::from(req.first_position));
        if !frontier_ok {
            return Ok(None);
        }
        let (anchor_pos, max_cap_tokens, seq_salt) = {
            let Some(rt) = self.paged.as_mut() else {
                return Ok(None);
            };
            rt.ensure_conv_state(req.seq_id, &self.config)?;
            let pos = rt
                .coordinator
                .request_token_count_all(req.seq_id)
                .map_err(Error::from_reason)?;
            let cap_toks = rt.coordinator.max_capacity_tokens();
            let salt = rt
                .seq_cache_salt
                .get(&req.seq_id)
                .copied()
                .unwrap_or(req.params.cache_salt);
            (pos, cap_toks, salt)
        };
        if anchor_pos != req.first_position {
            return Ok(None);
        }

        // Hold turn-scoped decode cache limit while solo speculative verify runs.
        if self.scheduled_dspark.lane_decode_limit.is_none() {
            self.scheduled_dspark.lane_decode_limit = Some(
                crate::cache_limit::coordinator().push_decode_limit(
                    crate::cache_limit::decode_cache_limit(
                        super::memory::decode_transient_bytes(
                            &self.config,
                            INKLING2_WAVE_LANES as u32,
                        )
                        .max(64 << 20),
                    ),
                ),
            );
        }

        // 2. Multi -> Solo Decode-Ahead handoff (when L >= 2 drops to L = 1)
        //    + O(1) SAM sync skip + incremental `tool_sam` scan.
        if self.scheduled_dspark.seq_lanes.contains_key(&req.seq_id) {
            let promoted = self
                .scheduled_dspark
                .multi_lane_tree_decode_ahead
                .as_mut()
                .and_then(|ahead| {
                    let remaining_before = ahead.entries.len() as u32;
                    let entry = ahead.entries.remove(&req.seq_id)?;
                    let empty_after = ahead.entries.is_empty();
                    let share = if empty_after || remaining_before <= 1 {
                        std::mem::take(&mut ahead.build_elapsed)
                    } else {
                        let s = ahead.build_elapsed / remaining_before;
                        ahead.build_elapsed = ahead.build_elapsed.saturating_sub(s);
                        s
                    };
                    Some((
                        Inkling2TreeDecodeAhead {
                            anchor: entry.anchor,
                            committed: entry.committed,
                            draft_slots: ahead.draft_slots,
                            cands: entry.cands,
                            scores: entry.scores,
                            cache_salt: entry.cache_salt,
                            lookup_synced_len: entry.lookup_synced_len,
                            lookup_tail_len: entry.lookup_tail_len,
                            build_elapsed: share,
                        },
                        empty_after,
                    ))
                });
            if let Some((promoted, empty_after)) = promoted {
                if empty_after {
                    self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
                }
                if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id) {
                    lane.tree_decode_ahead = Some(promoted);
                }
            }
        }

        let chain32_plan = {
            let tokenizer = self.tokenizer.as_deref();
            let avail_window = max_cap_tokens.saturating_sub(anchor_pos) as usize;
            let vocab_size = self.config.effective_unpadded_vocab_size();
            let lane = self
                .scheduled_dspark
                .seq_lanes
                .get_mut(&req.seq_id)
                .ok_or_else(|| missing_lane(req.seq_id))?;
            if tree_policy.lookup_enabled {
                let ahead_meta = lane.tree_decode_ahead.as_ref().and_then(|a| {
                    (a.anchor == req.anchor && a.committed == anchor_pos).then_some((
                        a.cache_salt,
                        a.lookup_synced_len,
                        a.lookup_tail_len,
                    ))
                });
                sync_lane_lookup_o1(lane, req.token_history, seq_salt, ahead_meta, tokenizer);
            }
            if let Inkling2DraftContext::Dflash2(ref dctx) = lane.ctx {
                plan_solo_chain32(
                    inkling2_chain32_enabled(),
                    tree_policy.lookup_enabled,
                    tree_policy.fixed_rows,
                    lane.last_full_accept,
                    &dctx.lookup,
                    Some(&dctx.tool_sam),
                    req.anchor,
                    req.max_nodes,
                    req.max_depth,
                    avail_window,
                    vocab_size,
                    req.stop_tokens,
                )
            } else {
                None
            }
        };

        // 2b. Zero-training Solo Chain-32 SAM verify (`T = 17..=32`) on CUDA:
        //     skips DFlash2 propose completely (`propose_ms = 0`) when the
        //     3-condition gate triggers and paged KV reserves headroom; falls
        //     through to `<= 16`-node VerifyTree without consuming RNG on `Ok(false)`.
        if let Some((match_len, chain_tokens)) = chain32_plan {
            match self.try_reserve_scheduled_solo_tree_lookahead(req.seq_id, chain_tokens.len()) {
                Ok(true) => {
                    if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id) {
                        lane.tree_decode_ahead = None;
                    }
                    let chain_len = chain_tokens.len();
                    let draft_count = chain_len.saturating_sub(1);
                    let ticket = {
                        let rt = self.paged.as_mut().ok_or_else(|| {
                            Error::from_reason(
                                "Inkling2 scheduled solo Chain-32: paged runtime missing",
                            )
                        })?;
                        rt.coordinator
                            .record_verify(req.seq_id, &chain_tokens)
                            .map_err(Error::from_reason)?
                    };
                    let tap_visits = match self.active_draft_tap_visits() {
                        Some(visits) => visits.to_vec(),
                        None => {
                            if let Some(rt) = self.paged.as_mut() {
                                let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                            }
                            return Err(missing_draft());
                        }
                    };
                    let row = PagedRaggedRow {
                        seq_id: req.seq_id,
                        first_logical_position: anchor_pos,
                        query_len: chain_len as u32,
                    };
                    let use_fused_greedy = greedy && req.suppressed_open_token.is_none();
                    let pending_writes_snapshot = self
                        .paged
                        .as_ref()
                        .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());
                    let verify_started = Instant::now();
                    let (out, taps, mut tapes) = match self.paged_verify_ragged_taped_tree(
                        &[(row, chain_tokens.clone())],
                        None,
                        &tap_visits,
                        use_fused_greedy,
                    ) {
                        Ok(res) => res,
                        Err(err) => {
                            crate::array::synchronize();
                            if let Some(rt) = self.paged.as_mut() {
                                if let Some(snapshot) = pending_writes_snapshot {
                                    rt.coordinator.restore_pending_pool_writes_all(snapshot);
                                }
                                let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                            }
                            if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id)
                            {
                                lane.last_full_accept = false;
                            }
                            return Err(err);
                        }
                    };
                    let tape = match tapes.pop() {
                        Some(t) => t,
                        None => {
                            crate::array::synchronize();
                            if let Some(rt) = self.paged.as_mut() {
                                if let Some(snapshot) = pending_writes_snapshot {
                                    rt.coordinator.restore_pending_pool_writes_all(snapshot);
                                }
                                let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                            }
                            return Err(Error::from_reason(
                                "Inkling2 scheduled solo Chain-32 did not produce a ShortConvTape",
                            ));
                        }
                    };

                    let walk_res: Result<(Vec<usize>, Vec<u32>, Option<String>)> = if greedy {
                        (|| -> Result<(Vec<usize>, Vec<u32>, Option<String>)> {
                            let argmax = if use_fused_greedy {
                                if out.dtype()? == crate::array::DType::Int32 {
                                    out
                                } else {
                                    out.astype(crate::array::DType::Int32)?
                                }
                            } else {
                                let logits_2d = out.reshape(&[chain_len as i64, -1])?;
                                let masked = if let Some(open_id) = req.suppressed_open_token {
                                    mask_suppressed_token(&logits_2d, open_id)?
                                } else {
                                    logits_2d
                                };
                                masked
                                    .argmax(-1, None)?
                                    .astype(crate::array::DType::Int32)?
                            };
                            MxArray::eval_arrays_with_context(
                                &[&argmax],
                                "inkling2_scheduled_solo_chain32_greedy",
                            )?;
                            let raw = argmax.to_int32()?;
                            if raw.len() != chain_len {
                                return Err(Error::from_reason(format!(
                                    "Inkling2 scheduled solo Chain-32 argmax len {} != chain_len {chain_len}",
                                    raw.len()
                                )));
                            }
                            let mut accepted_nodes = Vec::with_capacity(chain_len);
                            let mut emitted_tokens = Vec::with_capacity(chain_len);
                            accepted_nodes.push(0);
                            for r in 0..chain_len {
                                let tok = raw[r] as u32;
                                emitted_tokens.push(tok);
                                if req.stop_tokens.contains(&tok) {
                                    break;
                                }
                                if r + 1 < chain_len && tok == chain_tokens[r + 1] {
                                    accepted_nodes.push(r + 1);
                                } else {
                                    break;
                                }
                            }
                            Ok((accepted_nodes, emitted_tokens, None))
                        })()
                    } else {
                        (|| -> Result<(Vec<usize>, Vec<u32>, Option<String>)> {
                            let logits_2d = out.reshape(&[chain_len as i64, -1])?;
                            let masked = if let Some(open_id) = req.suppressed_open_token {
                                mask_suppressed_token(&logits_2d, open_id)?
                            } else {
                                logits_2d
                            };
                            let drawn_arr = submit_sampled_point_mass_chain_rows(
                                &masked,
                                &chain_tokens,
                                sampling_cfg,
                                req.rng,
                            )?;
                            MxArray::eval_arrays_with_context(
                                &[&drawn_arr],
                                "inkling2_scheduled_solo_chain32_sampled",
                            )?;
                            let raw = drawn_arr.to_int32()?;
                            if raw.len() != chain_len {
                                return Err(Error::from_reason(format!(
                                    "Inkling2 scheduled solo Chain-32 sampled len {} != chain_len {chain_len}",
                                    raw.len()
                                )));
                            }
                            let walked =
                                walk_sampled_chain(&chain_tokens, raw.as_ref(), req.stop_tokens)?;
                            Ok((
                                walked.walk.accepted_nodes,
                                walked.walk.emitted_tokens,
                                walked.trailing_empty_row_error,
                            ))
                        })()
                    };

                    let (accepted_nodes, emitted_tokens, trailing_empty_row_error) = match walk_res
                    {
                        Ok(tuple) => tuple,
                        Err(err) => {
                            crate::array::synchronize();
                            if let Some(rt) = self.paged.as_mut() {
                                if let Some(snapshot) = pending_writes_snapshot {
                                    rt.coordinator.restore_pending_pool_writes_all(snapshot);
                                }
                                let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                                if let Some(conv) = rt.conv_states.get_mut(&req.seq_id) {
                                    let _ = tape.commit_prefix(0, conv);
                                }
                            }
                            if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id)
                            {
                                lane.last_full_accept = false;
                            }
                            return Err(err);
                        }
                    };
                    let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                    self.scheduled_dspark.wave_cost_model.observe_verify_ctx(
                        1,
                        chain_len,
                        verify_ms,
                        anchor_pos as usize,
                    );
                    let accepted_draft_count = accepted_nodes.len().saturating_sub(1);
                    if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id) {
                        if trailing_empty_row_error.is_none()
                            && draft_count > 0
                            && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
                        {
                            let agreements = vec![LookupAgreement::Unknown; draft_count];
                            dctx.lookup_acc.observe(
                                !greedy,
                                match_len,
                                &agreements,
                                accepted_draft_count,
                            );
                        }
                        lane.open_tree = Some(OpenScheduledTreeCycle {
                            ticket,
                            anchor_pos,
                            tree_len: chain_len,
                            is_linear_chain: true,
                            tree_tokens: chain_tokens,
                            tape,
                            taps,
                        });
                    } else {
                        crate::array::synchronize();
                        if let Some(rt) = self.paged.as_mut() {
                            if let Some(snapshot) = pending_writes_snapshot {
                                rt.coordinator.restore_pending_pool_writes_all(snapshot);
                            }
                            let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                            if let Some(conv) = rt.conv_states.get_mut(&req.seq_id) {
                                let _ = tape.commit_prefix(0, conv);
                            }
                        }
                        return Err(missing_lane(req.seq_id));
                    }
                    if tree_policy.log_stats {
                        eprintln!(
                            "[inkling2-tree] mode=scheduled_solo_chain32 greedy={greedy} T={chain_len} match={match_len} acc={accepted_draft_count}"
                        );
                    }
                    self.scheduled_dspark.total_verify_waves += 1;
                    self.scheduled_dspark.solo_tree_verifies += 1;
                    self.scheduled_dspark.max_verify_wave_lanes =
                        self.scheduled_dspark.max_verify_wave_lanes.max(1);
                    return Ok(Some(ScheduledSoloTreeVerifyResult {
                        tree: DsparkTreeGreedyResult {
                            emitted_tokens,
                            accepted_nodes,
                            is_contiguous_prefix: true,
                            draft_count,
                            tree_nodes: chain_len,
                            accepted_draft_count,
                        },
                        trailing_empty_row_error,
                    }));
                }
                Ok(false) => {
                    // Fall straight through to `<= 16`-node VerifyTree without consuming RNG.
                }
                Err(err) => return Err(err),
            }
        }

        // 3. Consume prefetched Decode-Ahead lattice or propose 7-slot DFlash2 transition lattice.
        let propose_started = Instant::now();
        let matched_ahead = self
            .scheduled_dspark
            .seq_lanes
            .get_mut(&req.seq_id)
            .and_then(|lane| {
                lane.tree_decode_ahead.take().filter(|ahead| {
                    ahead.anchor == req.anchor
                        && ahead.committed == anchor_pos
                        && ahead.draft_slots == draft_block_size
                })
            });
        let (lattice_res, ahead_build_elapsed) = if let Some(ahead) = matched_ahead {
            let draft = self.dflash2.as_ref().ok_or_else(missing_draft)?;
            let wait_refs: Vec<&MxArray> = [&ahead.cands, &ahead.scores]
                .into_iter()
                .filter(|a| !a.is_available())
                .collect();
            let res = if wait_refs.is_empty() {
                Ok(())
            } else {
                MxArray::eval_arrays_with_context(
                    &wait_refs,
                    "inkling2_solo_tree_decode_ahead_wait",
                )
            }
            .and_then(|()| {
                draft.lattice_from_arrays(&ahead.cands, &ahead.scores, draft_block_size)
            });
            match res {
                Ok(lat) => (Ok(lat), ahead.build_elapsed),
                Err(_) => {
                    // Decode-Ahead wait failed; fall back cleanly to fresh synchronous propose.
                    let lane = self
                        .scheduled_dspark
                        .seq_lanes
                        .get_mut(&req.seq_id)
                        .ok_or_else(|| missing_lane(req.seq_id))?;
                    let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx else {
                        return Ok(None);
                    };
                    let mut view = Inkling2TargetView {
                        embed_tokens: &self.embed_tokens,
                        embed_norm: &self.embed_norm,
                        lm_head: &self.lm_head,
                        lm_head_bf16_unpadded: self.lm_head_bf16_unpadded.as_ref(),
                        rms_norm_eps: self.config.rms_norm_eps as f32,
                        unpadded_vocab_size: self.config.effective_unpadded_vocab_size(),
                    };
                    dctx.cache.save_pre_propose_handles();
                    let fallback_res = dctx
                        .propose_tree_lattice(draft, &mut view, req.anchor, draft_block_size)
                        .and_then(|(candidates, scores)| {
                            draft.lattice_from_arrays(&candidates, &scores, draft_block_size)
                        });
                    (fallback_res, Duration::ZERO)
                }
            }
        } else {
            let lane = self
                .scheduled_dspark
                .seq_lanes
                .get_mut(&req.seq_id)
                .ok_or_else(|| missing_lane(req.seq_id))?;
            let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx else {
                return Ok(None);
            };
            let draft = self.dflash2.as_ref().ok_or_else(missing_draft)?;
            let mut view = Inkling2TargetView {
                embed_tokens: &self.embed_tokens,
                embed_norm: &self.embed_norm,
                lm_head: &self.lm_head,
                lm_head_bf16_unpadded: self.lm_head_bf16_unpadded.as_ref(),
                rms_norm_eps: self.config.rms_norm_eps as f32,
                unpadded_vocab_size: self.config.effective_unpadded_vocab_size(),
            };
            dctx.cache.save_pre_propose_handles();
            let res = dctx
                .propose_tree_lattice(draft, &mut view, req.anchor, draft_block_size)
                .and_then(|(candidates, scores)| {
                    draft.lattice_from_arrays(&candidates, &scores, draft_block_size)
                });
            (res, Duration::ZERO)
        };
        let lattice = match lattice_res {
            Ok(lattice) => {
                if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id)
                    && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
                {
                    dctx.cache.clear_pre_propose_handles();
                }
                lattice
            }
            Err(err) => {
                if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id)
                    && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
                {
                    dctx.cache.restore_pre_propose_handles();
                }
                self.scheduled_dspark.seq_lanes.remove(&req.seq_id);
                self.dspark_turn_contexts.remove(&req.seq_id);
                self.scheduled_dspark.sync_decode_limit();
                return Err(err);
            }
        };
        let propose_ms = (ahead_build_elapsed + propose_started.elapsed()).as_secs_f64() * 1e3;
        self.scheduled_dspark
            .wave_cost_model
            .observe_propose(1, propose_ms);

        // `lattice_from_arrays` materialized any deferred solo commit `fused_kept` + draft
        // ring updates; kick any unevaluated optional `draft_window` non-blocking now so
        // consecutive solo tree cycles never accumulate unbounded lazy graph depth.
        if scheduled_async_overlap_available() {
            let mut dw_refs: Vec<&MxArray> = Vec::with_capacity(2);
            if let Some(ref rt) = self.paged
                && let Some(dw) = rt.draft_windows.get(&req.seq_id)
            {
                dw.collect_arrays(&mut dw_refs);
            }
            dw_refs.retain(|arr| !arr.is_available());
            if !dw_refs.is_empty()
                && let Err(err) = MxArray::async_eval_arrays_with_context(
                    &dw_refs,
                    "inkling2_scheduled_solo_tree_draft_window",
                )
            {
                tracing::warn!(
                    target: "mlx_core::inkling2::paged",
                    seq_id = req.seq_id,
                    error = %err,
                    "Inkling2 scheduled solo tree: flushing optional draft window failed; invalidating"
                );
                if let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(req.seq_id);
                }
            }
        }

        // 4. Live-fitted MoE cost curve + deterministic tree sizing + lookahead reservation.
        let cost_model = self
            .scheduled_dspark
            .wave_cost_model
            .fit_solo_tree_cost_model(
                anchor_pos as usize,
                tree_policy.max_tree_rows,
                cost_overrides,
            );
        let cap = req
            .max_nodes
            .min(tree_policy.max_tree_rows)
            .min(req.max_depth.saturating_add(1))
            .clamp(1, MAX_TREE_NODES);
        let (effective_cap, cost_opt) = match tree_policy.fixed_rows {
            Some(fixed) => (cap.min(fixed).max(1), None),
            None => (cap, Some(&cost_model)),
        };

        if greedy {
            let (lookup, mut tree) = {
                let lane = self
                    .scheduled_dspark
                    .seq_lanes
                    .get(&req.seq_id)
                    .ok_or_else(|| missing_lane(req.seq_id))?;
                let Inkling2DraftContext::Dflash2(dctx) = &lane.ctx else {
                    return Ok(None);
                };
                let lookup = dctx.prepare_lookup(tree_policy.lookup_enabled, req.max_depth);
                let tree = match cost_opt {
                    Some(cm) => build_verify_tree_cost_aware(
                        req.anchor,
                        &lattice,
                        &lookup.proposals,
                        lookup.match_len,
                        effective_cap,
                        Some(lookup.eff_max_depth),
                        false,
                        &dctx.verify_budget,
                        &dctx.lookup_acc,
                        cm,
                    ),
                    None => build_verify_tree(
                        req.anchor,
                        &lattice,
                        &lookup.proposals,
                        lookup.match_len,
                        effective_cap,
                        Some(lookup.eff_max_depth),
                        false,
                        &dctx.verify_budget,
                        &dctx.lookup_acc,
                    ),
                };
                (lookup, tree)
            };

            let mut reserved =
                self.try_reserve_scheduled_solo_tree_lookahead(req.seq_id, tree.len())?;
            if !reserved && tree.len() > 1 {
                for fallback_cap in [8usize, 4, 1] {
                    if fallback_cap >= tree.len() {
                        continue;
                    }
                    let rebuilt = {
                        let lane = self
                            .scheduled_dspark
                            .seq_lanes
                            .get(&req.seq_id)
                            .ok_or_else(|| missing_lane(req.seq_id))?;
                        let Inkling2DraftContext::Dflash2(dctx) = &lane.ctx else {
                            return Ok(None);
                        };
                        match cost_opt {
                            Some(cm) => build_verify_tree_cost_aware(
                                req.anchor,
                                &lattice,
                                &lookup.proposals,
                                lookup.match_len,
                                effective_cap.min(fallback_cap),
                                Some(lookup.eff_max_depth),
                                false,
                                &dctx.verify_budget,
                                &dctx.lookup_acc,
                                cm,
                            ),
                            None => build_verify_tree(
                                req.anchor,
                                &lattice,
                                &lookup.proposals,
                                lookup.match_len,
                                effective_cap.min(fallback_cap),
                                Some(lookup.eff_max_depth),
                                false,
                                &dctx.verify_budget,
                                &dctx.lookup_acc,
                            ),
                        }
                    };
                    if rebuilt.len() >= tree.len() {
                        continue;
                    }
                    tree = rebuilt;
                    reserved =
                        self.try_reserve_scheduled_solo_tree_lookahead(req.seq_id, tree.len())?;
                    if reserved {
                        break;
                    }
                }
            }
            if !reserved {
                return Ok(None);
            }

            let tree_len = tree.len();
            let ticket = {
                let rt = self.paged.as_mut().ok_or_else(|| {
                    Error::from_reason(
                        "Inkling2 scheduled solo greedy verify_tree: paged runtime missing",
                    )
                })?;
                rt.coordinator
                    .record_verify(req.seq_id, &tree.tokens)
                    .map_err(Error::from_reason)?
            };
            let is_chain = is_strict_linear_chain(&tree);
            let encoded_tree = if is_chain {
                None
            } else {
                match verify_tree_to_inkling2_rows(&tree) {
                    Ok(pair) => Some(pair),
                    Err(err) => {
                        if let Some(rt) = self.paged.as_mut() {
                            let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                        }
                        return Err(err);
                    }
                }
            };
            let tree_input = encoded_tree
                .as_ref()
                .map(|(tree_rows, depths)| Inkling2VerifyTreeInput { tree_rows, depths });
            let tap_visits = match self.active_draft_tap_visits() {
                Some(visits) => visits.to_vec(),
                None => {
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                    }
                    return Err(missing_draft());
                }
            };
            let row = PagedRaggedRow {
                seq_id: req.seq_id,
                first_logical_position: anchor_pos,
                query_len: tree_len as u32,
            };
            let use_fused_greedy = req.suppressed_open_token.is_none();
            let pending_writes_snapshot = self
                .paged
                .as_ref()
                .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());
            let verify_started = Instant::now();
            let (out, taps, mut tapes) = match self.paged_verify_ragged_taped_tree(
                &[(row, tree.tokens.clone())],
                tree_input,
                &tap_visits,
                use_fused_greedy,
            ) {
                Ok(res) => res,
                Err(err) => {
                    crate::array::synchronize();
                    if let Some(rt) = self.paged.as_mut() {
                        if let Some(snapshot) = pending_writes_snapshot {
                            rt.coordinator.restore_pending_pool_writes_all(snapshot);
                        }
                        let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                    }
                    return Err(err);
                }
            };
            let tape = match tapes.pop() {
                Some(t) => t,
                None => {
                    crate::array::synchronize();
                    if let Some(rt) = self.paged.as_mut() {
                        if let Some(snapshot) = pending_writes_snapshot {
                            rt.coordinator.restore_pending_pool_writes_all(snapshot);
                        }
                        let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                    }
                    return Err(Error::from_reason(
                        "Inkling2 scheduled solo greedy verify_tree did not produce a ShortConvTape",
                    ));
                }
            };

            let target_argmax: Vec<u32> = match (|| -> Result<Vec<u32>> {
                let argmax = if use_fused_greedy {
                    if out.dtype()? == crate::array::DType::Int32 {
                        out
                    } else {
                        out.astype(crate::array::DType::Int32)?
                    }
                } else {
                    let masked = if let Some(open_id) = req.suppressed_open_token {
                        mask_suppressed_token(&out, open_id)?
                    } else {
                        out
                    };
                    masked
                        .argmax(-1, None)?
                        .astype(crate::array::DType::Int32)?
                };
                MxArray::eval_arrays_with_context(
                    &[&argmax],
                    "inkling2_scheduled_solo_greedy_tree_accept",
                )?;
                let raw = argmax.to_int32()?;
                if raw.len() != tree_len {
                    return Err(Error::from_reason(format!(
                        "Inkling2 scheduled solo greedy verify_tree argmax len {} != tree_len {tree_len}",
                        raw.len()
                    )));
                }
                Ok(raw.as_ref().iter().map(|&v| v as u32).collect())
            })() {
                Ok(ids) => ids,
                Err(err) => {
                    crate::array::synchronize();
                    if let Some(rt) = self.paged.as_mut() {
                        if let Some(snapshot) = pending_writes_snapshot {
                            rt.coordinator.restore_pending_pool_writes_all(snapshot);
                        }
                        let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                        if let Some(conv) = rt.conv_states.get_mut(&req.seq_id) {
                            let _ = tape.commit_prefix(0, conv);
                        }
                    }
                    return Err(err);
                }
            };
            let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
            self.scheduled_dspark.wave_cost_model.observe_verify_ctx(
                1,
                tree_len,
                verify_ms,
                anchor_pos as usize,
            );

            let walk_res = match self
                .scheduled_dspark
                .seq_lanes
                .get_mut(&req.seq_id)
                .map(|l| &mut l.ctx)
            {
                Some(Inkling2DraftContext::Dflash2(dctx)) => Ok(finalize_tree_greedy_walk(
                    &tree,
                    &target_argmax,
                    &lookup,
                    TreeLookupSource::Lattice(&lattice),
                    &mut dctx.verify_budget,
                    &mut dctx.lookup_acc,
                )),
                Some(_) => Err(Error::from_reason(
                    "Inkling2 scheduled solo greedy verify_tree lost DFlash2 context",
                )),
                None => Err(missing_lane(req.seq_id)),
            };
            let (walk, lookup_accepted) = match walk_res {
                Ok(pair) => pair,
                Err(err) => {
                    crate::array::synchronize();
                    if let Some(rt) = self.paged.as_mut() {
                        if let Some(snapshot) = pending_writes_snapshot {
                            rt.coordinator.restore_pending_pool_writes_all(snapshot);
                        }
                        let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                        if let Some(conv) = rt.conv_states.get_mut(&req.seq_id) {
                            let _ = tape.commit_prefix(0, conv);
                        }
                    }
                    return Err(err);
                }
            };

            let tree_depth = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
            let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
            if tree_policy.log_stats {
                eprintln!(
                    "[inkling2-tree] mode=scheduled_solo_greedy T={tree_len} chain={is_chain} depth={tree_depth} match={} acc={accepted_draft_count} lookup_acc={lookup_accepted} contig={}",
                    lookup.match_len, walk.is_contiguous_prefix,
                );
            }

            if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id) {
                lane.open_tree = Some(OpenScheduledTreeCycle {
                    ticket,
                    anchor_pos,
                    tree_len,
                    is_linear_chain: is_chain,
                    tree_tokens: tree.tokens,
                    tape,
                    taps,
                });
            } else {
                crate::array::synchronize();
                if let Some(rt) = self.paged.as_mut() {
                    if let Some(snapshot) = pending_writes_snapshot {
                        rt.coordinator.restore_pending_pool_writes_all(snapshot);
                    }
                    let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                    if let Some(conv) = rt.conv_states.get_mut(&req.seq_id) {
                        let _ = tape.commit_prefix(0, conv);
                    }
                }
                return Err(missing_lane(req.seq_id));
            }
            self.scheduled_dspark.total_verify_waves += 1;
            self.scheduled_dspark.solo_tree_verifies += 1;
            self.scheduled_dspark.max_verify_wave_lanes =
                self.scheduled_dspark.max_verify_wave_lanes.max(1);

            return Ok(Some(ScheduledSoloTreeVerifyResult {
                tree: DsparkTreeGreedyResult {
                    emitted_tokens: walk.emitted_tokens,
                    accepted_nodes: walk.accepted_nodes,
                    is_contiguous_prefix: walk.is_contiguous_prefix,
                    draft_count: tree_depth,
                    tree_nodes: tree_len,
                    accepted_draft_count,
                },
                trailing_empty_row_error: None,
            }));
        }

        // Sampled solo VerifyTree path (temp > 0):
        let temperature = temperature_f64 as f32;
        let (lookup, mut planned_nodes) = {
            let lane = self
                .scheduled_dspark
                .seq_lanes
                .get(&req.seq_id)
                .ok_or_else(|| missing_lane(req.seq_id))?;
            let Inkling2DraftContext::Dflash2(dctx) = &lane.ctx else {
                return Ok(None);
            };
            let lookup = dctx.prepare_lookup(tree_policy.lookup_enabled, req.max_depth);
            let planned_nodes = plan_sampled_verify_tree_size(
                req.anchor,
                &lattice,
                &lookup,
                effective_cap,
                temperature,
                &dctx.verify_budget,
                &dctx.lookup_acc,
                cost_opt,
            );
            (lookup, planned_nodes)
        };

        let mut reserved =
            self.try_reserve_scheduled_solo_tree_lookahead(req.seq_id, planned_nodes)?;
        if !reserved && planned_nodes > 1 {
            for fallback_cap in [8usize, 4, 1] {
                if fallback_cap >= planned_nodes {
                    continue;
                }
                let candidate_nodes = {
                    let lane = self
                        .scheduled_dspark
                        .seq_lanes
                        .get(&req.seq_id)
                        .ok_or_else(|| missing_lane(req.seq_id))?;
                    let Inkling2DraftContext::Dflash2(dctx) = &lane.ctx else {
                        return Ok(None);
                    };
                    plan_sampled_verify_tree_size(
                        req.anchor,
                        &lattice,
                        &lookup,
                        effective_cap.min(fallback_cap),
                        temperature,
                        &dctx.verify_budget,
                        &dctx.lookup_acc,
                        cost_opt,
                    )
                };
                if candidate_nodes >= planned_nodes {
                    continue;
                }
                planned_nodes = candidate_nodes;
                reserved =
                    self.try_reserve_scheduled_solo_tree_lookahead(req.seq_id, planned_nodes)?;
                if reserved {
                    break;
                }
            }
        }
        if !reserved {
            return Ok(None);
        }

        // 5. Build unbiased multi-child sampled verify tree with `req.rng` AFTER reservation.
        let reserved_nodes = planned_nodes;
        let sampled_tree = {
            let lane = self
                .scheduled_dspark
                .seq_lanes
                .get(&req.seq_id)
                .ok_or_else(|| missing_lane(req.seq_id))?;
            let Inkling2DraftContext::Dflash2(dctx) = &lane.ctx else {
                return Err(Error::from_reason(
                    "Inkling2 scheduled solo sampled verify_tree lost DFlash2 context",
                ));
            };
            build_sampled_verify_tree_with_budget(
                req.anchor,
                &lattice,
                &lookup,
                reserved_nodes,
                temperature,
                &dctx.verify_budget,
                &dctx.lookup_acc,
                req.rng,
            )
        };
        if sampled_tree.tree.len() > reserved_nodes {
            return Err(Error::from_reason(format!(
                "Inkling2 scheduled solo sampled verify_tree exceeded reserved budget: {} > {reserved_nodes}",
                sampled_tree.tree.len()
            )));
        }

        // 6. Record verify rows and run 48-visit target tree verification (full softcapped logits).
        let tree_len = sampled_tree.tree.len();
        let ticket = {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason(
                    "Inkling2 scheduled solo sampled verify_tree: paged runtime missing",
                )
            })?;
            rt.coordinator
                .record_verify(req.seq_id, &sampled_tree.tree.tokens)
                .map_err(Error::from_reason)?
        };

        let is_chain = is_strict_linear_chain(&sampled_tree.tree);
        let encoded_tree = if is_chain {
            None
        } else {
            match verify_tree_to_inkling2_rows(&sampled_tree.tree) {
                Ok(pair) => Some(pair),
                Err(err) => {
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                    }
                    return Err(err);
                }
            }
        };
        let tree_input = encoded_tree
            .as_ref()
            .map(|(tree_rows, depths)| Inkling2VerifyTreeInput { tree_rows, depths });

        let tap_visits = match self.active_draft_tap_visits() {
            Some(visits) => visits.to_vec(),
            None => {
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                }
                return Err(missing_draft());
            }
        };
        let row = PagedRaggedRow {
            seq_id: req.seq_id,
            first_logical_position: anchor_pos,
            query_len: tree_len as u32,
        };
        let pending_writes_snapshot = self
            .paged
            .as_ref()
            .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());
        let verify_started = Instant::now();
        let (logits, taps, mut tapes) = match self.paged_verify_ragged_taped_tree(
            &[(row, sampled_tree.tree.tokens.clone())],
            tree_input,
            &tap_visits,
            false,
        ) {
            Ok(out) => out,
            Err(err) => {
                crate::array::synchronize();
                if let Some(rt) = self.paged.as_mut() {
                    if let Some(snapshot) = pending_writes_snapshot {
                        rt.coordinator.restore_pending_pool_writes_all(snapshot);
                    }
                    let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                }
                return Err(err);
            }
        };
        let tape = match tapes.pop() {
            Some(t) => t,
            None => {
                crate::array::synchronize();
                if let Some(rt) = self.paged.as_mut() {
                    if let Some(snapshot) = pending_writes_snapshot {
                        rt.coordinator.restore_pending_pool_writes_all(snapshot);
                    }
                    let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                }
                return Err(Error::from_reason(
                    "Inkling2 scheduled solo sampled verify_tree did not produce a ShortConvTape",
                ));
            }
        };

        // 7. Optional `suppressed_open_token` mask + GPU multi-child rejection sampling.
        let drawn_tokens: Vec<i32> = match (|| -> Result<Vec<i32>> {
            let masked_logits = if let Some(open_id) = req.suppressed_open_token {
                mask_suppressed_token(&logits, open_id)?
            } else {
                logits
            };
            let drawn_arr =
                submit_sampled_tree_rows(&masked_logits, &sampled_tree, sampling_cfg, req.rng)?;
            MxArray::eval_arrays_with_context(
                &[&drawn_arr],
                "inkling2_scheduled_solo_sampled_tree_accept",
            )?;
            let raw = drawn_arr.to_int32()?;
            if raw.len() != tree_len {
                return Err(Error::from_reason(format!(
                    "Inkling2 scheduled solo sampled verify_tree drawn len {} != tree_len {tree_len}",
                    raw.len()
                )));
            }
            Ok(raw.as_ref().to_vec())
        })() {
            Ok(ids) => ids,
            Err(err) => {
                crate::array::synchronize();
                if let Some(rt) = self.paged.as_mut() {
                    if let Some(snapshot) = pending_writes_snapshot {
                        rt.coordinator.restore_pending_pool_writes_all(snapshot);
                    }
                    let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                    if let Some(conv) = rt.conv_states.get_mut(&req.seq_id) {
                        let _ = tape.commit_prefix(0, conv);
                    }
                }
                return Err(err);
            }
        };
        let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
        self.scheduled_dspark.wave_cost_model.observe_verify_ctx(
            1,
            tree_len,
            verify_ms,
            anchor_pos as usize,
        );

        // 8. Exact sampled tree walk + VerifyBudget / LookupAcceptance calibration update.
        let walk_res = {
            let lane = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id);
            match lane.map(|l| &mut l.ctx) {
                Some(Inkling2DraftContext::Dflash2(dctx)) => finalize_sampled_tree_walk_deferred(
                    &sampled_tree.tree,
                    &drawn_tokens,
                    req.stop_tokens,
                    &lookup,
                    &lattice,
                    &mut dctx.verify_budget,
                    &mut dctx.lookup_acc,
                ),
                _ => Err(Error::from_reason(
                    "Inkling2 scheduled solo sampled verify_tree lost DFlash2 context",
                )),
            }
        };
        let (walked, lookup_accepted) = match walk_res {
            Ok(pair) => pair,
            Err(err) => {
                crate::array::synchronize();
                if let Some(rt) = self.paged.as_mut() {
                    if let Some(snapshot) = pending_writes_snapshot {
                        rt.coordinator.restore_pending_pool_writes_all(snapshot);
                    }
                    let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                    if let Some(conv) = rt.conv_states.get_mut(&req.seq_id) {
                        let _ = tape.commit_prefix(0, conv);
                    }
                }
                return Err(err);
            }
        };
        let walk = walked.walk;
        let trailing_empty_row_error = walked.trailing_empty_row_error;

        let tree_depth = sampled_tree
            .tree
            .depth
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(0) as usize;
        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
        if tree_policy.log_stats {
            eprintln!(
                "[inkling2-tree] mode=scheduled_solo_sampled T={tree_len} chain={is_chain} depth={tree_depth} match={} acc={accepted_draft_count} lookup_acc={lookup_accepted} contig={}",
                lookup.match_len, walk.is_contiguous_prefix,
            );
        }

        if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id) {
            lane.open_tree = Some(OpenScheduledTreeCycle {
                ticket,
                anchor_pos,
                tree_len,
                is_linear_chain: is_chain,
                tree_tokens: sampled_tree.tree.tokens,
                tape,
                taps,
            });
        } else {
            crate::array::synchronize();
            if let Some(rt) = self.paged.as_mut() {
                if let Some(snapshot) = pending_writes_snapshot {
                    rt.coordinator.restore_pending_pool_writes_all(snapshot);
                }
                let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                if let Some(conv) = rt.conv_states.get_mut(&req.seq_id) {
                    let _ = tape.commit_prefix(0, conv);
                }
            }
            return Err(missing_lane(req.seq_id));
        }
        self.scheduled_dspark.total_verify_waves += 1;
        self.scheduled_dspark.solo_tree_verifies += 1;
        self.scheduled_dspark.max_verify_wave_lanes =
            self.scheduled_dspark.max_verify_wave_lanes.max(1);

        Ok(Some(ScheduledSoloTreeVerifyResult {
            tree: DsparkTreeGreedyResult {
                emitted_tokens: walk.emitted_tokens,
                accepted_nodes: walk.accepted_nodes,
                is_contiguous_prefix: walk.is_contiguous_prefix,
                draft_count: tree_depth,
                tree_nodes: tree_len,
                accepted_draft_count,
            },
            trailing_empty_row_error,
        }))
    }

    /// Commit the clamped accepted path from [`Self::try_verify_scheduled_solo_tree_dflash2`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_solo_verify_tree_dflash2(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_dflash2_inner(
            seq_id,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
            false,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_solo_verify_tree_dflash2(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_dflash2_inner(
            seq_id,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
            false,
        )
    }

    /// Commit the clamped accepted path from [`Self::try_verify_scheduled_solo_tree_dflash2`],
    /// launching fixed-topology Eval B Decode-Ahead on CUDA when `will_continue` is true
    /// and the next cycle will not jump straight to Chain-32.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_solo_verify_tree_dflash2_with_continue(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
        will_continue: bool,
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_dflash2_inner(
            seq_id,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
            will_continue,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_solo_verify_tree_dflash2_with_continue(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
        will_continue: bool,
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_dflash2_inner(
            seq_id,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
            will_continue,
        )
    }

    fn commit_scheduled_solo_verify_tree_dflash2_inner(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
        will_continue: bool,
    ) -> Result<()> {
        // 1. Take open tree cycle and clear any stale Decode-Ahead handle.
        let open = self
            .scheduled_dspark
            .seq_lanes
            .get_mut(&seq_id)
            .and_then(|lane| {
                lane.tree_decode_ahead = None;
                lane.open_tree.take()
            })
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Inkling2 scheduled solo commit_tree without open verify tree for seq {seq_id}"
                ))
            })?;
        if let Some(ref mut multi) = self.scheduled_dspark.multi_lane_tree_decode_ahead {
            multi.entries.remove(&seq_id);
            if multi.entries.is_empty() {
                self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
            }
        }
        let keep = keep_nodes.len();
        let valid_path = keep >= 1
            && keep <= open.tree_len
            && keep_nodes[0] == 0
            && keep_nodes.iter().all(|&row| row < open.tree_len)
            && keep_nodes.windows(2).all(|w| w[0] < w[1]);
        if !valid_path {
            if let Some(rt) = self.paged.as_mut() {
                let _ = rt.coordinator.commit_cycle(seq_id, open.ticket, 0);
                if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                    let _ = open.tape.commit_prefix(0, conv);
                }
            }
            if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id) {
                lane.invalidate_lookup_sync();
            }
            return Err(Error::from_reason(format!(
                "Inkling2 scheduled solo invalid tree commit keep_nodes={keep_nodes:?}, tree_len={}",
                open.tree_len
            )));
        }
        let contiguous =
            is_contiguous_prefix && keep_nodes.iter().enumerate().all(|(idx, &row)| row == idx);
        let keep_u32: Vec<u32> = keep_nodes.iter().map(|&n| n as u32).collect();

        // 2..5. Compact KV/recorded tokens -> commit_cycle -> batched 2-dispatch GPU ShortConv
        //       commit -> record block-boundary ShortConv snapshot (all BEFORE settle/prune!).
        let committed = {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Inkling2 scheduled solo commit_tree: paged runtime missing")
            })?;
            if !contiguous {
                if let Err(err) =
                    rt.coordinator
                        .compact_kv_path_all(seq_id, open.anchor_pos, keep_nodes)
                {
                    let _ = rt.coordinator.commit_cycle(seq_id, open.ticket, 0);
                    if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                        let _ = open.tape.commit_prefix(0, conv);
                    }
                    return Err(Error::from_reason(err));
                }
                if let Err(err) = rt.coordinator.compact_recorded_tree_tokens_all(
                    seq_id,
                    open.tree_len,
                    keep_nodes,
                ) {
                    let _ = rt.coordinator.commit_cycle(seq_id, open.ticket, 0);
                    if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                        let _ = open.tape.commit_prefix(0, conv);
                    }
                    return Err(Error::from_reason(err));
                }
            }
            rt.coordinator
                .commit_cycle(seq_id, open.ticket, keep)
                .map_err(Error::from_reason)?;

            let conv = rt.conv_states.get_mut(&seq_id).ok_or_else(|| {
                Error::from_reason("Inkling2 scheduled solo commit_tree: missing ShortConv state")
            })?;
            if contiguous && keep == open.tree_len && (open.is_linear_chain || open.tree_len == 1) {
                open.tape.commit_prefix_after_linear_forward(keep, conv)?;
            } else {
                open.tape.commit_tree(&keep_u32, contiguous, conv)?;
            }

            let committed = rt
                .coordinator
                .request_token_count_all(seq_id)
                .map_err(Error::from_reason)?;
            if contiguous {
                rt.record_block_boundary_conv_from_tape(seq_id, committed, keep, &open.tape)?;
            } else {
                rt.record_block_boundary_conv_from_tape_path(
                    seq_id, committed, keep_nodes, &open.tape,
                )?;
            }
            committed
        };

        // 6. Gather and fuse ONLY the accepted path's target taps into the DFlash2 KV ring.
        //    On error after target commit, drop the stale lane + invalidate draft_window cleanly.
        let kept_tokens: Vec<u32> = if contiguous {
            open.tree_tokens[..keep].to_vec()
        } else {
            keep_nodes
                .iter()
                .map(|&row| open.tree_tokens[row])
                .collect()
        };
        let mut lane = self
            .scheduled_dspark
            .seq_lanes
            .remove(&seq_id)
            .ok_or_else(|| missing_lane(seq_id))?;
        let append_res: Result<Option<MxArray>> = match &mut lane.ctx {
            Inkling2DraftContext::Dflash2(dctx) => match self.dflash2.as_ref() {
                Some(draft) => {
                    let fused =
                        dctx.append_taps_path(draft, &open.taps, keep_nodes, &kept_tokens)?;
                    debug_assert_eq!(dctx.committed_len() as u32, committed);
                    Ok(fused)
                }
                None => Err(missing_draft()),
            },
            Inkling2DraftContext::Dspark(_) => Err(Error::from_reason(
                "Inkling2 scheduled solo commit_tree encountered DSpark lane",
            )),
        };
        let (fused_kept, next_may_chain32) = match append_res {
            Ok(fused) => {
                lane.total_verifies += 1;
                lane.last_full_accept = open.tree_len >= 4 && keep == open.tree_len;
                let mut may_chain32 = false;
                if lane.tree_policy.lookup_enabled
                    && !emitted_tokens.is_empty()
                    && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
                {
                    dctx.observe_tokens(emitted_tokens);
                    lane.lookup_synced_len = Some(dctx.lookup.total_len());
                    lane.lookup_tail_len = emitted_tokens.len().max(1);
                    if lane.last_full_accept
                        && inkling2_chain32_enabled()
                        && lane.tree_policy.fixed_rows.is_none()
                    {
                        let (best_match, best_chain) = dctx.propose_best_chain(MAX_LOOKUP_CHAIN_32);
                        if best_match >= LookupIndex::MAX_MATCH
                            && best_chain.len() >= INKLING2_CHAIN32_MIN_CONTINUATION
                        {
                            may_chain32 = true;
                        }
                    }
                }
                self.scheduled_dspark.seq_lanes.insert(seq_id, lane);
                (fused, may_chain32)
            }
            Err(err) => {
                self.dspark_turn_contexts.remove(&seq_id);
                if let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(seq_id);
                    let _ = rt
                        .coordinator
                        .settle_committed(seq_id, u64::from(committed));
                }
                self.scheduled_dspark.sync_decode_limit();
                return Err(err);
            }
        };

        // 7. Record fused context into live 4-bit DraftContextWindow BEFORE rolling checkpoint.
        if let Some(fused_kept) = fused_kept
            && self
                .paged
                .as_ref()
                .is_some_and(|rt| rt.seq_reuse_cache(seq_id))
        {
            self.record_fused_to_draft_window_best_effort(seq_id, open.anchor_pos, &fused_kept);
        }

        // 8. Capture rolling checkpoint (4096-token boundary) BEFORE pruning SWA!
        self.maybe_capture_decode_rolling_checkpoint_best_effort(seq_id, open.anchor_pos);

        // 9. Split Eval A (target KV compaction + ShortConv + append_taps + draft_window +
        //    pending pool writes) -> Eval B (fixed-topology DFlash2 Decode-Ahead, CUDA Graphs ON).
        if crate::accelerator::cuda_ops_available() {
            let pool_writes = self
                .paged
                .as_ref()
                .map(|rt| collect_pending_pool_writes_all(&rt.coordinator))
                .unwrap_or_default();
            let mut had_draft_work = false;
            let eval_a_res = {
                let mut eval_a_refs: Vec<&MxArray> = Vec::with_capacity(256);
                let mut seen: HashSet<usize> = HashSet::with_capacity(256);
                for arr in &pool_writes {
                    push_unique_unevaluated(arr, &mut eval_a_refs, &mut seen);
                }
                if let Some(ref rt) = self.paged {
                    if let Some(conv) = rt.conv_states.get(&seq_id) {
                        for v in &conv.visits {
                            push_unique_unevaluated(&v.k, &mut eval_a_refs, &mut seen);
                            push_unique_unevaluated(&v.v, &mut eval_a_refs, &mut seen);
                            push_unique_unevaluated(&v.attn_post, &mut eval_a_refs, &mut seen);
                            push_unique_unevaluated(&v.mlp_post, &mut eval_a_refs, &mut seen);
                        }
                    }
                    if let Some(dw) = rt.draft_windows.get(&seq_id) {
                        let mut dw_refs = Vec::with_capacity(2);
                        dw.collect_arrays(&mut dw_refs);
                        for arr in dw_refs {
                            let before = eval_a_refs.len();
                            push_unique_unevaluated(arr, &mut eval_a_refs, &mut seen);
                            if eval_a_refs.len() > before {
                                had_draft_work = true;
                            }
                        }
                    }
                }
                if let Some(lane) = self.scheduled_dspark.seq_lanes.get(&seq_id) {
                    let mut draft_refs = Vec::new();
                    lane.ctx.collect_arrays(&mut draft_refs);
                    for arr in draft_refs {
                        let before = eval_a_refs.len();
                        push_unique_unevaluated(arr, &mut eval_a_refs, &mut seen);
                        if eval_a_refs.len() > before {
                            had_draft_work = true;
                        }
                    }
                }
                if eval_a_refs.is_empty() {
                    Ok(())
                } else {
                    // Keep CUDA Graphs ON across Eval A -> Eval B: toggling `set_use_cuda_graphs`
                    // calls `mlx::core::synchronize()` twice per commit, stalling the CPU for the
                    // entire GPU duration of Eval A.
                    MxArray::async_eval_arrays_with_context(
                        &eval_a_refs,
                        "inkling2_scheduled_solo_tree_eval_a",
                    )
                }
            };
            match eval_a_res {
                Ok(()) => {
                    if let Some(rt) = self.paged.as_mut() {
                        mark_pending_pool_writes_submitted_all(&mut rt.coordinator);
                        rt.coordinator
                            .prune_sliding_all_committed(seq_id, committed)
                            .map_err(Error::from_reason)?;
                    }
                }
                Err(err) => {
                    self.scheduled_dspark.seq_lanes.remove(&seq_id);
                    self.dspark_turn_contexts.remove(&seq_id);
                    self.scheduled_dspark.sync_decode_limit();
                    if let Some(rt) = self.paged.as_mut() {
                        rt.invalidate_draft_window(seq_id);
                    }
                    if !had_draft_work {
                        crate::array::synchronize();
                        if let Some(rt) = self.paged.as_mut() {
                            discard_pending_pool_writes_all(&mut rt.coordinator);
                        }
                        return Err(err);
                    }
                    tracing::warn!(
                        target: "mlx_core::inkling2::paged",
                        seq_id,
                        error = %err,
                        "Inkling2 scheduled solo CUDA Eval A failed; dropping draft lane and retrying target-only flush"
                    );
                    let mut target_only: Vec<&MxArray> = Vec::with_capacity(256);
                    let mut seen: HashSet<usize> = HashSet::with_capacity(256);
                    for arr in &pool_writes {
                        push_unique_unevaluated(arr, &mut target_only, &mut seen);
                    }
                    if let Some(ref rt) = self.paged
                        && let Some(conv) = rt.conv_states.get(&seq_id)
                    {
                        for v in &conv.visits {
                            push_unique_unevaluated(&v.k, &mut target_only, &mut seen);
                            push_unique_unevaluated(&v.v, &mut target_only, &mut seen);
                            push_unique_unevaluated(&v.attn_post, &mut target_only, &mut seen);
                            push_unique_unevaluated(&v.mlp_post, &mut target_only, &mut seen);
                        }
                    }
                    if !target_only.is_empty() {
                        let _no_graphs =
                            crate::accelerator::CudaGraphsGuard::disable_for_dynamic_batch();
                        MxArray::async_eval_arrays_with_context(
                            &target_only,
                            "inkling2_scheduled_solo_tree_target_fallback",
                        )?;
                    }
                    if let Some(rt) = self.paged.as_mut() {
                        mark_pending_pool_writes_submitted_all(&mut rt.coordinator);
                        rt.coordinator
                            .prune_sliding_all_committed(seq_id, committed)
                            .map_err(Error::from_reason)?;
                    }
                    return Ok(());
                }
            }

            // Eval B: Fixed-topology solo DFlash2 Decode-Ahead with CUDA Graphs ON!
            if will_continue
                && !next_may_chain32
                && let Some(&next_anchor) = emitted_tokens.last()
                && let Some(ref draft) = self.dflash2
                && let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id)
                && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
            {
                let draft_slots = draft.config.block_size;
                let ahead_started = Instant::now();
                let mut view = Inkling2TargetView {
                    embed_tokens: &self.embed_tokens,
                    embed_norm: &self.embed_norm,
                    lm_head: &self.lm_head,
                    lm_head_bf16_unpadded: self.lm_head_bf16_unpadded.as_ref(),
                    rms_norm_eps: self.config.rms_norm_eps as f32,
                    unpadded_vocab_size: self.config.effective_unpadded_vocab_size(),
                };
                dctx.cache.save_pre_propose_handles();
                match draft.propose_tree_lattice_arrays_embedded_graph_only(
                    &mut view,
                    &mut dctx.cache,
                    next_anchor,
                    draft_slots,
                ) {
                    Ok((cands, scores)) => {
                        let mut ahead_refs: Vec<&MxArray> = Vec::with_capacity(2);
                        ahead_refs.push(&cands);
                        if scores.as_raw_ptr() != cands.as_raw_ptr() {
                            ahead_refs.push(&scores);
                        }
                        match MxArray::async_eval_arrays_with_context(
                            &ahead_refs,
                            "inkling2_scheduled_solo_tree_eval_b",
                        ) {
                            Ok(()) => {
                                let build_elapsed = ahead_started.elapsed();
                                dctx.cache.clear_pre_propose_handles();
                                lane.tree_decode_ahead = Some(Inkling2TreeDecodeAhead {
                                    anchor: next_anchor,
                                    committed,
                                    draft_slots,
                                    cands,
                                    scores,
                                    cache_salt: lane.lookup_cache_salt,
                                    lookup_synced_len: lane.lookup_synced_len,
                                    lookup_tail_len: lane.lookup_tail_len,
                                    build_elapsed,
                                });
                            }
                            Err(err) => {
                                tracing::warn!(
                                    target: "mlx_core::inkling2::paged",
                                    seq_id,
                                    error = %err,
                                    "Inkling2 scheduled solo CUDA Decode-Ahead Eval B async_eval failed; restoring pre-propose handles"
                                );
                                dctx.cache.restore_pre_propose_handles();
                                lane.tree_decode_ahead = None;
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            target: "mlx_core::inkling2::paged",
                            seq_id,
                            error = %err,
                            "Inkling2 scheduled solo CUDA Decode-Ahead Eval B propose build failed; restoring pre-propose handles"
                        );
                        dctx.cache.restore_pre_propose_handles();
                        lane.tree_decode_ahead = None;
                    }
                }
            }
            return Ok(());
        }

        // Non-CUDA (Metal / CPU): settle committed frontier + optional CPU eval.
        if let Some(rt) = self.paged.as_mut() {
            rt.coordinator
                .settle_committed(seq_id, u64::from(committed))
                .map_err(Error::from_reason)?;
        }

        if !scheduled_async_overlap_available() {
            let mut arrays: Vec<&MxArray> = Vec::new();
            if let Some(ref rt) = self.paged
                && let Some(dw) = rt.draft_windows.get(&seq_id)
            {
                dw.collect_arrays(&mut arrays);
            }
            if let Some(lane) = self.scheduled_dspark.seq_lanes.get(&seq_id) {
                lane.ctx.collect_arrays(&mut arrays);
            }
            arrays.retain(|arr| !arr.is_available());
            if !arrays.is_empty() {
                MxArray::eval_arrays_with_context(&arrays, "inkling2_scheduled_solo_tree_commit")?;
            }
        }
        Ok(())
    }

    /// Abort and retract an uncommitted solo verify-tree cycle for `seq_id`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn abort_scheduled_solo_verify_tree_dflash2(&mut self, seq_id: SeqId) {
        self.abort_scheduled_solo_verify_tree_dflash2_inner(seq_id);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn abort_scheduled_solo_verify_tree_dflash2(&mut self, seq_id: SeqId) {
        self.abort_scheduled_solo_verify_tree_dflash2_inner(seq_id);
    }

    fn abort_scheduled_solo_verify_tree_dflash2_inner(&mut self, seq_id: SeqId) {
        if let Some(ref mut multi) = self.scheduled_dspark.multi_lane_tree_decode_ahead {
            multi.entries.remove(&seq_id);
            if multi.entries.is_empty() {
                self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
            }
        }
        if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id) {
            lane.invalidate_lookup_sync();
            if let Some(open) = lane.open_tree.take()
                && let Some(rt) = self.paged.as_mut()
            {
                let _ = rt.coordinator.commit_cycle(seq_id, open.ticket, 0);
                if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                    let _ = open.tape.commit_prefix(0, conv);
                }
            }
        }
    }

    /// Transactional all-or-none lookahead reservation across `L >= 2` lanes and all
    /// KV groups (with growth held across every group so optional speculation never
    /// grows pools outside the governor). Rolls back ALL earlier lanes' unrecorded
    /// tail blocks and restores every lane's prior refusal entry if ANY lane fails.
    fn try_reserve_scheduled_multi_lane_tree_lookahead(
        &mut self,
        seq_ids: &[SeqId],
        queries: &[usize],
    ) -> Result<bool> {
        if seq_ids.len() != queries.len() || seq_ids.is_empty() {
            return Ok(false);
        }
        let rt = self.paged.as_mut().ok_or_else(|| {
            Error::from_reason(
                "scheduled Inkling2 multi-lane tree reservation has no paged runtime",
            )
        })?;
        let num_groups = rt.coordinator.groups().len();
        let mut prior_blocks: Vec<Vec<usize>> = Vec::with_capacity(seq_ids.len());
        let mut prior_refusals = Vec::with_capacity(seq_ids.len());
        let mut group_total_needed = vec![0u32; num_groups];
        let mut any_widening = false;

        for (&seq_id, &q) in seq_ids.iter().zip(queries.iter()) {
            let Some(rows_u32) = u32::try_from(q).ok() else {
                return Ok(false);
            };
            if q > 8 {
                any_widening = true;
            }
            let mut lane_blocks = Vec::with_capacity(num_groups);
            let mut lane_refusals = Vec::with_capacity(num_groups);
            for (gid, total_needed) in group_total_needed.iter_mut().enumerate() {
                let adapter = rt.coordinator.adapter(gid).map_err(Error::from_reason)?;
                let Some(current_tokens) = adapter
                    .request_tokens_for(seq_id)
                    .map(|tokens| tokens.len() as u32)
                else {
                    return Ok(false);
                };
                let Some(new_total) = current_tokens.checked_add(rows_u32) else {
                    return Ok(false);
                };
                if new_total > adapter.max_capacity_tokens() {
                    return Ok(false);
                }
                let bs = adapter.block_size();
                if bs == 0 {
                    return Ok(false);
                }
                let Some(current_blocks) = adapter
                    .block_table_for(seq_id)
                    .map(|table| table.num_blocks())
                else {
                    return Ok(false);
                };
                lane_blocks.push(current_blocks);
                lane_refusals.push(adapter.block_refusal_for(seq_id));
                let cur_u32 = u32::try_from(current_blocks).unwrap_or(u32::MAX);
                let needed = new_total.div_ceil(bs).saturating_sub(cur_u32);
                *total_needed = total_needed.saturating_add(needed);
            }
            prior_blocks.push(lane_blocks);
            prior_refusals.push(lane_refusals);
        }

        for (gid, &needed) in group_total_needed.iter().enumerate() {
            if needed == 0 {
                continue;
            }
            let adapter = rt.coordinator.adapter(gid).map_err(Error::from_reason)?;
            let tel = adapter.block_telemetry().map_err(Error::from_reason)?;
            let available = if any_widening {
                tel.free_blocks
            } else {
                tel.free_blocks.saturating_add(tel.evictable_blocks)
            };
            if needed > available.saturating_sub(adapter.held_blocks()) {
                return Ok(false);
            }
        }

        let mut prior_growth_holds = Vec::with_capacity(num_groups);
        for gid in 0..num_groups {
            let adapter = rt
                .coordinator
                .adapter_mut(gid)
                .map_err(Error::from_reason)?;
            prior_growth_holds.push(adapter.growth_hold());
            adapter.set_growth_hold(true);
        }

        let mut failed_err: Option<std::result::Result<bool, String>> = None;
        for (&seq_id, &q) in seq_ids.iter().zip(queries.iter()) {
            match rt.coordinator.reserve_lookahead(seq_id, q) {
                Ok(true) => {}
                other => {
                    failed_err = Some(other);
                    break;
                }
            }
        }

        for (gid, prior_hold) in prior_growth_holds.into_iter().enumerate() {
            if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                adapter.set_growth_hold(prior_hold);
            }
        }

        let Some(failure) = failed_err else {
            return Ok(true);
        };

        let mut first_rb_err: Option<String> = None;
        for (lane_idx, &seq_id) in seq_ids.iter().enumerate() {
            for gid in 0..num_groups {
                match rt.coordinator.adapter_mut(gid) {
                    Ok(adapter) => {
                        if let Err(err) = adapter
                            .release_unrecorded_tail_blocks_for(seq_id, prior_blocks[lane_idx][gid])
                            && first_rb_err.is_none()
                        {
                            first_rb_err = Some(err);
                        }
                        adapter.restore_block_refusal_for(seq_id, prior_refusals[lane_idx][gid]);
                    }
                    Err(err) if first_rb_err.is_none() => first_rb_err = Some(err),
                    Err(_) => {}
                }
            }
        }

        match failure {
            Ok(false) => {
                if let Some(err) = first_rb_err {
                    return Err(Error::from_reason(err));
                }
                Ok(false)
            }
            Err(err)
                if err.contains("context_length_exceeded:")
                    || err.contains("could not reserve") =>
            {
                if let Some(rb_err) = first_rb_err {
                    return Err(Error::from_reason(rb_err));
                }
                Ok(false)
            }
            Err(err) => Err(Error::from_reason(err)),
            Ok(true) => Ok(true),
        }
    }

    /// Attempt one scheduled CUDA multi-lane VerifyTree wave (`L in 2..=4`,
    /// `sum(T_i) <= 32`, `per_lane <= 16`, mixed greedy/sampled/AR peers).
    ///
    /// Returns `Ok(None)` cleanly BEFORE consuming any lane's RNG or mutating
    /// KV/ShortConv state whenever any precondition misses so the scheduler
    /// falls back seamlessly to the 1D speculative wave.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_verify_scheduled_multi_lane_tree_dflash2(
        &mut self,
        lanes: &mut [ScheduledMultiLaneTreeLaneRequest<'_>],
    ) -> Result<Option<Vec<Result<ScheduledSoloTreeVerifyResult>>>> {
        self.try_verify_scheduled_multi_lane_tree_dflash2_inner(lanes)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_verify_scheduled_multi_lane_tree_dflash2(
        &mut self,
        lanes: &mut [ScheduledMultiLaneTreeLaneRequest<'_>],
    ) -> Result<Option<Vec<Result<ScheduledSoloTreeVerifyResult>>>> {
        self.try_verify_scheduled_multi_lane_tree_dflash2_inner(lanes)
    }

    fn try_verify_scheduled_multi_lane_tree_dflash2_inner(
        &mut self,
        lanes: &mut [ScheduledMultiLaneTreeLaneRequest<'_>],
    ) -> Result<Option<Vec<Result<ScheduledSoloTreeVerifyResult>>>> {
        // 1. Pre-flight eligibility across ALL lanes BEFORE touching RNG or KV.
        if !crate::accelerator::cuda_ops_available() {
            return Ok(None);
        }
        let Some(draft_block_size) = self.dflash2.as_ref().map(|d| d.config.block_size) else {
            return Ok(None);
        };
        let num_lanes = lanes.len();
        if !(2..=INKLING2_WAVE_LANES).contains(&num_lanes) {
            return Ok(None);
        }
        if self.scheduled_dspark.lane_batch.is_some()
            || self.scheduled_dspark.open_multi_tree.is_some()
        {
            return Ok(None);
        }
        let mut seen_seqs = HashSet::with_capacity(num_lanes);
        let mut per_lane_greedy = Vec::with_capacity(num_lanes);
        let mut lane_speculative = Vec::with_capacity(num_lanes);
        let mut lane_policies = Vec::with_capacity(num_lanes);
        let mut spec_count = 0usize;
        for req in lanes.iter() {
            if !seen_seqs.insert(req.seq_id) {
                return Ok(None);
            }
            let neutral_penalties = req.params.repetition_penalty == 1.0
                && req.params.presence_penalty == 0.0
                && req.params.frequency_penalty == 0.0;
            if !neutral_penalties {
                return Ok(None);
            }
            let sampling_cfg = req.params.sampling_config.unwrap_or_default();
            let temp = sampling_cfg.temperature.unwrap_or(1.0);
            let greedy = is_greedy_temperature(temp);
            if !greedy {
                let temp_f32 = temp as f32;
                let top_p_f32 = sampling_cfg.top_p.unwrap_or(1.0) as f32;
                let min_p_f32 = sampling_cfg.min_p.unwrap_or(0.0) as f32;
                if !temp_f32.is_finite()
                    || is_greedy_temperature(f64::from(temp_f32))
                    || !top_p_f32.is_finite()
                    || !min_p_f32.is_finite()
                    || !sampled_tree_params_supported(req.params)
                {
                    return Ok(None);
                }
            }
            let is_spec = req.speculative && req.max_nodes >= 2 && req.max_depth >= 1;
            if is_spec {
                if req.params.mtp_depth < draft_block_size.max(1) || req.rng.is_none() {
                    return Ok(None);
                }
                let Some(lane) = self.scheduled_dspark.seq_lanes.get(&req.seq_id) else {
                    return Ok(None);
                };
                if !lane.tree_policy.tree_path_active()
                    || lane.open.is_some()
                    || lane.open_tree.is_some()
                    || !matches!(lane.ctx, Inkling2DraftContext::Dflash2(_))
                    || lane.ctx.committed_len() as u32 != req.first_position
                {
                    return Ok(None);
                }
                lane_policies.push(Some(lane.tree_policy));
                spec_count += 1;
            } else {
                if req.max_nodes < 1 {
                    return Ok(None);
                }
                lane_policies.push(None);
            }
            per_lane_greedy.push(greedy);
            lane_speculative.push(is_spec);
        }
        if spec_count == 0 {
            return Ok(None);
        }

        let (lane_salts, max_cap_tokens) = {
            let Some(rt) = self.paged.as_mut() else {
                return Ok(None);
            };
            let mut salts = Vec::with_capacity(num_lanes);
            for req in lanes.iter() {
                let frontier_ok = rt
                    .coordinator
                    .frontier(req.seq_id)
                    .is_some_and(|f| f.attn_tokens == u64::from(req.first_position));
                if !frontier_ok {
                    return Ok(None);
                }
                rt.ensure_conv_state(req.seq_id, &self.config)?;
                let pos = rt
                    .coordinator
                    .request_token_count_all(req.seq_id)
                    .map_err(Error::from_reason)?;
                if pos != req.first_position {
                    return Ok(None);
                }
                salts.push(
                    rt.seq_cache_salt
                        .get(&req.seq_id)
                        .copied()
                        .unwrap_or(req.params.cache_salt),
                );
            }
            (salts, rt.coordinator.max_capacity_tokens())
        };

        if self.scheduled_dspark.lane_decode_limit.is_none() {
            self.scheduled_dspark.lane_decode_limit = Some(
                crate::cache_limit::coordinator().push_decode_limit(
                    crate::cache_limit::decode_cache_limit(
                        super::memory::decode_transient_bytes(
                            &self.config,
                            INKLING2_WAVE_LANES as u32,
                        )
                        .max(64 << 20),
                    ),
                ),
            );
        }

        // 2. O(1) SAM sync + incremental `tool_sam` scan + Decode-Ahead handoff.
        let mut prefetched_multi = self.scheduled_dspark.multi_lane_tree_decode_ahead.take();
        let mut solo_ahead_map: HashMap<SeqId, Inkling2TreeDecodeAhead> = HashMap::new();
        {
            let tokenizer = self.tokenizer.as_deref();
            for (idx, req) in lanes.iter().enumerate() {
                if !lane_speculative[idx] {
                    continue;
                }
                let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id) else {
                    return Ok(None);
                };
                if let Some(ahead) = lane.tree_decode_ahead.take() {
                    solo_ahead_map.insert(req.seq_id, ahead);
                }
                if lane.tree_policy.lookup_enabled {
                    let ahead_meta = prefetched_multi
                        .as_ref()
                        .and_then(|m| {
                            m.entries.get(&req.seq_id).and_then(|e| {
                                (e.anchor == req.anchor && e.committed == req.first_position)
                                    .then_some((
                                        e.cache_salt,
                                        e.lookup_synced_len,
                                        e.lookup_tail_len,
                                    ))
                            })
                        })
                        .or_else(|| {
                            solo_ahead_map.get(&req.seq_id).and_then(|e| {
                                (e.anchor == req.anchor && e.committed == req.first_position)
                                    .then_some((
                                        e.cache_salt,
                                        e.lookup_synced_len,
                                        e.lookup_tail_len,
                                    ))
                            })
                        });
                    sync_lane_lookup_o1(
                        lane,
                        req.token_history,
                        lane_salts[idx],
                        ahead_meta,
                        tokenizer,
                    );
                }
            }
        }

        // 3. Consume prefetched Multi/Solo Decode-Ahead lattices or run ONE batched
        //    `propose_tree_lattice_batched` for any missing speculative lanes.
        let propose_started = Instant::now();
        let mut ahead_build_elapsed = Duration::ZERO;
        let mut hit_entries: Vec<(usize, MxArray, MxArray)> = Vec::new();
        let mut missing_spec_indices: Vec<usize> = Vec::new();
        let mut used_multi_ahead = false;
        for (idx, req) in lanes.iter().enumerate() {
            if !lane_speculative[idx] {
                continue;
            }
            let from_multi = prefetched_multi.as_mut().and_then(|ahead| {
                if ahead.draft_slots != draft_block_size {
                    return None;
                }
                let matched = ahead
                    .entries
                    .get(&req.seq_id)
                    .is_some_and(|e| e.anchor == req.anchor && e.committed == req.first_position);
                matched.then(|| ahead.entries.remove(&req.seq_id)).flatten()
            });
            if let Some(entry) = from_multi {
                used_multi_ahead = true;
                hit_entries.push((idx, entry.cands, entry.scores));
            } else if solo_ahead_map.get(&req.seq_id).is_some_and(|e| {
                e.draft_slots == draft_block_size
                    && e.anchor == req.anchor
                    && e.committed == req.first_position
            }) && let Some(solo) = solo_ahead_map.remove(&req.seq_id)
            {
                ahead_build_elapsed += solo.build_elapsed;
                hit_entries.push((idx, solo.cands, solo.scores));
            } else {
                missing_spec_indices.push(idx);
            }
        }
        if used_multi_ahead && let Some(ref ahead) = prefetched_multi {
            ahead_build_elapsed += ahead.build_elapsed;
        }
        drop(prefetched_multi);
        drop(solo_ahead_map);

        let mut lattices: Vec<Option<DraftLattice>> = (0..num_lanes).map(|_| None).collect();
        if !hit_entries.is_empty() {
            let draft = self.dflash2.as_ref().ok_or_else(missing_draft)?;
            let wait_refs: Vec<&MxArray> = hit_entries
                .iter()
                .flat_map(|(_, c, s)| [c, s])
                .filter(|a| !a.is_available())
                .collect();
            let wait_res = if wait_refs.is_empty() {
                Ok(())
            } else {
                MxArray::eval_arrays_with_context(
                    &wait_refs,
                    "inkling2_multi_lane_tree_decode_ahead_wait",
                )
            };
            if wait_res.is_err() {
                for (idx, ..) in hit_entries {
                    missing_spec_indices.push(idx);
                }
            } else {
                for (idx, cands, scores) in hit_entries {
                    match draft.lattice_from_arrays(&cands, &scores, draft_block_size) {
                        Ok(lat) => lattices[idx] = Some(lat),
                        Err(_) => missing_spec_indices.push(idx),
                    }
                }
            }
        }

        if !missing_spec_indices.is_empty() {
            missing_spec_indices.sort_unstable();
            let mut extracted: Vec<(usize, SeqId, Inkling2ScheduledDsparkLane)> =
                Vec::with_capacity(missing_spec_indices.len());
            let mut anchors: Vec<u32> = Vec::with_capacity(missing_spec_indices.len());
            for &idx in &missing_spec_indices {
                let seq = lanes[idx].seq_id;
                if let Some(lane) = self.scheduled_dspark.seq_lanes.remove(&seq) {
                    extracted.push((idx, seq, lane));
                    anchors.push(lanes[idx].anchor);
                } else {
                    for (_, s, l) in extracted {
                        self.scheduled_dspark.seq_lanes.insert(s, l);
                    }
                    return Ok(None);
                }
            }
            let batch_lattices = {
                let draft = self.dflash2.as_ref().ok_or_else(missing_draft)?;
                let mut view = Inkling2TargetView {
                    embed_tokens: &self.embed_tokens,
                    embed_norm: &self.embed_norm,
                    lm_head: &self.lm_head,
                    lm_head_bf16_unpadded: self.lm_head_bf16_unpadded.as_ref(),
                    rms_norm_eps: self.config.rms_norm_eps as f32,
                    unpadded_vocab_size: self.config.effective_unpadded_vocab_size(),
                };
                let mut ctx_refs: Vec<&mut crate::models::qwen3_5::dflash2::DFlash2ContextCache> =
                    Vec::with_capacity(extracted.len());
                for (_, _, lane) in &mut extracted {
                    if let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx {
                        dctx.cache.save_pre_propose_handles();
                        ctx_refs.push(&mut dctx.cache);
                    }
                }
                draft.propose_tree_lattice_batched(
                    &mut view,
                    &mut ctx_refs,
                    &anchors,
                    draft_block_size,
                )
            };
            let mut res_iter = batch_lattices.into_iter();
            for (idx, seq, mut lane) in extracted {
                match res_iter.next() {
                    Some(Ok(lat)) => {
                        if let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx {
                            dctx.cache.clear_pre_propose_handles();
                        }
                        lattices[idx] = Some(lat);
                        self.scheduled_dspark.seq_lanes.insert(seq, lane);
                    }
                    Some(Err(_)) | None => {
                        // Isolate single-lane propose failure before reserving KV or touching RNG.
                        if let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx {
                            dctx.cache.restore_pre_propose_handles();
                        }
                        lane.invalidate_lookup_sync();
                        lane_speculative[idx] = false;
                        self.scheduled_dspark.seq_lanes.insert(seq, lane);
                    }
                }
            }
        }
        if !lane_speculative.iter().any(|&s| s) {
            return Ok(None);
        }
        let active_spec_count = lane_speculative.iter().filter(|&&s| s).count();
        let propose_ms = (ahead_build_elapsed + propose_started.elapsed()).as_secs_f64() * 1e3;
        self.scheduled_dspark
            .wave_cost_model
            .observe_propose(active_spec_count, propose_ms);

        // 4. Joint survival-probability ragged tree allocation via `Inkling2WaveCostModel`
        //    (100% deterministic, ZERO RNG!).
        enum MultiLanePlan {
            ArPeer,
            Greedy {
                plan: GreedyTreePlan,
            },
            Sampled {
                chances: Vec<f32>,
                chain_rates: SampledChainRates,
                temp: f32,
            },
        }
        impl MultiLanePlan {
            fn chances(&self) -> &[f32] {
                match self {
                    Self::ArPeer => &[],
                    Self::Greedy { plan } => plan.chances(),
                    Self::Sampled { chances, .. } => chances.as_slice(),
                }
            }
        }

        let max_ctx_len = lanes
            .iter()
            .map(|r| r.first_position as usize)
            .max()
            .unwrap_or(0);
        let mut effective_caps = Vec::with_capacity(num_lanes);
        let mut lookups: Vec<Option<crate::models::qwen3_5::verify_tree::cuda::TreeLookupQuery>> =
            Vec::with_capacity(num_lanes);
        let mut lane_plans: Vec<MultiLanePlan> = Vec::with_capacity(num_lanes);
        let mut any_fixed_rows = false;
        for (idx, req) in lanes.iter().enumerate() {
            if !lane_speculative[idx] {
                effective_caps.push(1);
                lookups.push(None);
                lane_plans.push(MultiLanePlan::ArPeer);
                continue;
            }
            let policy = lane_policies[idx].unwrap_or_default();
            let avail_window = max_cap_tokens.saturating_sub(req.first_position) as usize;
            let raw_cap = req
                .max_nodes
                .min(policy.max_tree_rows)
                .min(req.max_depth.saturating_add(1))
                .min(avail_window)
                .clamp(1, MAX_TREE_NODES);
            let cap = match policy.fixed_rows {
                Some(f) => {
                    any_fixed_rows = true;
                    raw_cap.min(f).max(1)
                }
                None => raw_cap,
            };
            effective_caps.push(cap);
            if cap <= 1 {
                lookups.push(None);
                lane_plans.push(MultiLanePlan::ArPeer);
                continue;
            }
            let lane = self
                .scheduled_dspark
                .seq_lanes
                .get(&req.seq_id)
                .ok_or_else(|| missing_lane(req.seq_id))?;
            let Inkling2DraftContext::Dflash2(dctx) = &lane.ctx else {
                return Ok(None);
            };
            let lookup = dctx.prepare_lookup(policy.lookup_enabled, req.max_depth);
            let lattice = lattices[idx].as_ref().ok_or_else(|| {
                Error::from_reason("Inkling2 multi-lane verify_tree missing lattice")
            })?;
            if per_lane_greedy[idx] {
                let plan = plan_greedy_tree(
                    req.anchor,
                    lattice,
                    &lookup.proposals,
                    lookup.match_len,
                    cap,
                    Some(lookup.eff_max_depth.min(req.max_depth)),
                    false,
                    &dctx.verify_budget,
                    &dctx.lookup_acc,
                );
                lane_plans.push(MultiLanePlan::Greedy { plan });
            } else {
                let temp = req
                    .params
                    .sampling_config
                    .unwrap_or_default()
                    .temperature
                    .unwrap_or(1.0) as f32;
                let chain_rates =
                    precompute_sampled_chain_rates(lattice, &lookup, cap, &dctx.lookup_acc);
                let chances = plan_sampled_tree_chances_with_rates(
                    req.anchor,
                    lattice,
                    &lookup,
                    cap,
                    temp,
                    &dctx.verify_budget,
                    &dctx.lookup_acc,
                    &chain_rates,
                );
                lane_plans.push(MultiLanePlan::Sampled {
                    chances,
                    chain_rates,
                    temp,
                });
            }
            lookups.push(Some(lookup));
        }

        let mut planned_nodes: Vec<usize> = if any_fixed_rows {
            let mut held = vec![1usize; num_lanes];
            let mut total_t = num_lanes;
            while total_t < INKLING2_MAX_WAVE_ROWS {
                let next = (0..num_lanes)
                    .filter_map(|l| {
                        let h = held[l];
                        if h >= effective_caps[l] {
                            return None;
                        }
                        let &p = lane_plans[l].chances().get(h - 1)?;
                        let score = if p.is_finite() { p } else { 0.0 };
                        Some((l, score, h))
                    })
                    .max_by(|(la, pa, ha), (lb, pb, hb)| {
                        pa.total_cmp(pb)
                            .then_with(|| hb.cmp(ha))
                            .then_with(|| lb.cmp(la))
                    });
                let Some((l_idx, _, _)) = next else {
                    break;
                };
                held[l_idx] += 1;
                total_t += 1;
            }
            held
        } else {
            let chance_refs: Vec<&[f32]> = lane_plans.iter().map(MultiLanePlan::chances).collect();
            let alloc = self
                .scheduled_dspark
                .wave_cost_model
                .choose_joint_tree_allocation(
                    &chance_refs,
                    INKLING2_MAX_WAVE_ROWS,
                    max_ctx_len,
                    false,
                );
            alloc
                .lane_nodes
                .into_iter()
                .zip(&effective_caps)
                .map(|(n, &cap)| n.clamp(1, cap))
                .collect()
        };

        if planned_nodes.iter().all(|&n| n <= 1) {
            return Ok(None);
        }

        // 5. Transactional lookahead reservation across ALL lanes BEFORE touching RNG!
        let seq_ids: Vec<SeqId> = lanes.iter().map(|r| r.seq_id).collect();
        let mut reserved =
            self.try_reserve_scheduled_multi_lane_tree_lookahead(&seq_ids, &planned_nodes)?;
        if !reserved {
            for shrink_cap in [8usize, 4, 2] {
                let candidate: Vec<usize> = planned_nodes
                    .iter()
                    .map(|&n| if n > 1 { n.min(shrink_cap) } else { 1 })
                    .collect();
                if candidate == planned_nodes {
                    continue;
                }
                planned_nodes = candidate;
                reserved =
                    self.try_reserve_scheduled_multi_lane_tree_lookahead(&seq_ids, &planned_nodes)?;
                if reserved {
                    break;
                }
            }
        }
        if !reserved {
            return Ok(None);
        }

        // 6. Build per-lane trees (consuming RNG ONLY after reservation succeeds!)
        //    and pack concatenated lane-local `Inkling2TreeRow`s (`sum(T_i) <= 32`).
        let mut final_trees: Vec<VerifyTree> = Vec::with_capacity(num_lanes);
        let mut sampled_trees: Vec<Option<SampledVerifyTree>> = Vec::with_capacity(num_lanes);
        for (idx, req) in lanes.iter_mut().enumerate() {
            let budget = planned_nodes[idx];
            if !lane_speculative[idx] || budget <= 1 {
                let ar_tree = VerifyTree {
                    tokens: vec![req.anchor],
                    parent: vec![-1],
                    depth: vec![0],
                    ancestors_mask: vec![1],
                    conv_taps: vec![[-3, -2, -1, 0]],
                    draft_probs: vec![1.0],
                    estimates: vec![1.0],
                    caps: vec![1.0],
                    on_chain: vec![false],
                };
                if !per_lane_greedy[idx] {
                    sampled_trees.push(Some(SampledVerifyTree {
                        tree: ar_tree.clone(),
                        candidates_width: 1,
                        candidate_ids: vec![-1],
                        candidate_probs: vec![0.0],
                        child_draws: vec![SAMPLED_TREE_NO_DRAW; SAMPLED_TREE_MAX_CHILDREN],
                    }));
                } else {
                    sampled_trees.push(None);
                }
                final_trees.push(ar_tree);
                continue;
            }
            match &lane_plans[idx] {
                MultiLanePlan::Greedy { plan } => {
                    let tree = plan.build(budget);
                    sampled_trees.push(None);
                    final_trees.push(tree);
                }
                MultiLanePlan::Sampled {
                    chain_rates, temp, ..
                } => {
                    let lane = self
                        .scheduled_dspark
                        .seq_lanes
                        .get(&req.seq_id)
                        .ok_or_else(|| missing_lane(req.seq_id))?;
                    let Inkling2DraftContext::Dflash2(dctx) = &lane.ctx else {
                        return Err(Error::from_reason(
                            "Inkling2 multi-lane verify_tree lost DFlash2 context",
                        ));
                    };
                    let lattice = lattices[idx].as_ref().ok_or_else(|| {
                        Error::from_reason("Inkling2 multi-lane verify_tree missing lattice")
                    })?;
                    let lookup = lookups[idx].as_ref().ok_or_else(|| {
                        Error::from_reason("Inkling2 multi-lane verify_tree missing lookup")
                    })?;
                    let rng = req.rng.as_deref_mut().ok_or_else(|| {
                        Error::from_reason("Inkling2 multi-lane sampled verify_tree missing RNG")
                    })?;
                    let st = build_sampled_verify_tree_with_budget_and_rates(
                        req.anchor,
                        lattice,
                        lookup,
                        budget,
                        *temp,
                        &dctx.verify_budget,
                        &dctx.lookup_acc,
                        chain_rates,
                        rng,
                    );
                    if st.tree.len() > budget {
                        return Err(Error::from_reason(format!(
                            "Inkling2 multi-lane sampled verify_tree exceeded reserved budget: {} > {budget}",
                            st.tree.len()
                        )));
                    }
                    final_trees.push(st.tree.clone());
                    sampled_trees.push(Some(st));
                }
                MultiLanePlan::ArPeer => {
                    let ar_tree = VerifyTree {
                        tokens: vec![req.anchor],
                        parent: vec![-1],
                        depth: vec![0],
                        ancestors_mask: vec![1],
                        conv_taps: vec![[-3, -2, -1, 0]],
                        draft_probs: vec![1.0],
                        estimates: vec![1.0],
                        caps: vec![1.0],
                        on_chain: vec![false],
                    };
                    sampled_trees.push((!per_lane_greedy[idx]).then(|| SampledVerifyTree {
                        tree: ar_tree.clone(),
                        candidates_width: 1,
                        candidate_ids: vec![-1],
                        candidate_probs: vec![0.0],
                        child_draws: vec![SAMPLED_TREE_NO_DRAW; SAMPLED_TREE_MAX_CHILDREN],
                    }));
                    final_trees.push(ar_tree);
                }
            }
        }

        let total_rows: usize = final_trees.iter().map(VerifyTree::len).sum();
        let all_chains = final_trees.iter().all(is_strict_linear_chain);
        let packed_tree = if all_chains {
            None
        } else {
            let tree_opts: Vec<Option<&VerifyTree>> = final_trees
                .iter()
                .map(|t| (t.len() > 1).then_some(t))
                .collect();
            Some(verify_trees_to_inkling2_rows(&tree_opts)?)
        };
        let tree_input = packed_tree
            .as_ref()
            .map(|(tree_rows, depths)| Inkling2VerifyTreeInput { tree_rows, depths });

        // 7. Record verify rows atomically across all lanes + run ONE target forward wave.
        let mut tickets: Vec<(SeqId, VerifyTicket)> = Vec::with_capacity(num_lanes);
        {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Inkling2 multi-lane verify_tree: paged runtime missing")
            })?;
            for (idx, req) in lanes.iter().enumerate() {
                match rt
                    .coordinator
                    .record_verify(req.seq_id, &final_trees[idx].tokens)
                {
                    Ok(ticket) => tickets.push((req.seq_id, ticket)),
                    Err(err) => {
                        for (prev_seq, prev_ticket) in tickets {
                            let _ = rt.coordinator.commit_cycle(prev_seq, prev_ticket, 0);
                        }
                        return Err(Error::from_reason(err));
                    }
                }
            }
        }

        let tap_visits = match self.active_draft_tap_visits() {
            Some(visits) => visits.to_vec(),
            None => {
                if let Some(rt) = self.paged.as_mut() {
                    for (seq, ticket) in tickets {
                        let _ = rt.coordinator.commit_cycle(seq, ticket, 0);
                    }
                }
                return Err(missing_draft());
            }
        };

        let ragged_wave_rows: Vec<(PagedRaggedRow, Vec<u32>)> = lanes
            .iter()
            .zip(&final_trees)
            .map(|(req, tree)| {
                (
                    PagedRaggedRow {
                        seq_id: req.seq_id,
                        first_logical_position: req.first_position,
                        query_len: tree.len() as u32,
                    },
                    tree.tokens.clone(),
                )
            })
            .collect();
        let all_greedy_unmasked = lanes
            .iter()
            .enumerate()
            .all(|(i, r)| per_lane_greedy[i] && r.suppressed_open_token.is_none());

        let pending_writes_snapshot = self
            .paged
            .as_ref()
            .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());
        let verify_started = Instant::now();
        let (out, wave_taps, wave_tapes) = match self.paged_verify_ragged_taped_tree(
            &ragged_wave_rows,
            tree_input,
            &tap_visits,
            all_greedy_unmasked,
        ) {
            Ok(res) => res,
            Err(err) => {
                crate::array::synchronize();
                if let Some(rt) = self.paged.as_mut() {
                    if let Some(snapshot) = pending_writes_snapshot {
                        rt.coordinator.restore_pending_pool_writes_all(snapshot);
                    }
                    for (seq, ticket) in tickets {
                        let _ = rt.coordinator.commit_cycle(seq, ticket, 0);
                    }
                }
                return Err(err);
            }
        };
        if wave_tapes.len() != num_lanes {
            crate::array::synchronize();
            if let Some(rt) = self.paged.as_mut() {
                if let Some(snapshot) = pending_writes_snapshot {
                    rt.coordinator.restore_pending_pool_writes_all(snapshot);
                }
                for (seq, ticket) in tickets {
                    let _ = rt.coordinator.commit_cycle(seq, ticket, 0);
                }
            }
            return Err(Error::from_reason(format!(
                "Inkling2 multi-lane verify_tree tape count {} != {num_lanes}",
                wave_tapes.len()
            )));
        }

        // Slice per-lane taps BEFORE acceptance eval so error rollback has all tapes ready.
        let d = self.config.hidden_size as i64;
        let mut per_lane_taps: Vec<Vec<MxArray>> = Vec::with_capacity(num_lanes);
        let mut row_off = 0i64;
        for tree in &final_trees {
            let len = tree.len() as i64;
            let mut lane_taps = Vec::with_capacity(wave_taps.len());
            for tap in &wave_taps {
                match tap.slice(&[row_off, 0], &[row_off + len, d]) {
                    Ok(s) => lane_taps.push(s),
                    Err(err) => {
                        crate::array::synchronize();
                        if let Some(rt) = self.paged.as_mut() {
                            if let Some(snapshot) = pending_writes_snapshot {
                                rt.coordinator.restore_pending_pool_writes_all(snapshot);
                            }
                            for ((seq, ticket), tape) in tickets.into_iter().zip(wave_tapes) {
                                let _ = rt.coordinator.commit_cycle(seq, ticket, 0);
                                if let Some(conv) = rt.conv_states.get_mut(&seq) {
                                    let _ = tape.commit_prefix(0, conv);
                                }
                            }
                        }
                        return Err(err);
                    }
                }
            }
            per_lane_taps.push(lane_taps);
            row_off += len;
        }

        // 8. ONE batched GPU acceptance eval across all lanes (greedy argmax + sampled
        //    `submit_sampled_tree_rows_batched` for same-config sampled lanes).
        let drawn_per_lane: Vec<Result<Vec<i32>>> = if all_greedy_unmasked {
            let eval_res = (|| -> Result<Vec<i32>> {
                let argmax = if out.dtype()? == crate::array::DType::Int32 {
                    out
                } else {
                    out.astype(crate::array::DType::Int32)?
                };
                MxArray::eval_arrays_with_context(
                    &[&argmax],
                    "inkling2_multi_lane_tree_greedy_accept",
                )?;
                let raw = argmax.to_int32()?;
                if raw.len() != total_rows {
                    return Err(Error::from_reason(format!(
                        "Inkling2 multi-lane greedy argmax len {} != total_rows {total_rows}",
                        raw.len()
                    )));
                }
                Ok(raw.as_ref().to_vec())
            })();
            match eval_res {
                Ok(all_ids) => {
                    let mut out_vecs = Vec::with_capacity(num_lanes);
                    let mut off = 0usize;
                    for tree in &final_trees {
                        let t_l = tree.len();
                        out_vecs.push(Ok(all_ids[off..off + t_l].to_vec()));
                        off += t_l;
                    }
                    out_vecs
                }
                Err(err) => {
                    crate::array::synchronize();
                    if let Some(rt) = self.paged.as_mut() {
                        if let Some(snapshot) = pending_writes_snapshot {
                            rt.coordinator.restore_pending_pool_writes_all(snapshot);
                        }
                        for ((seq, ticket), tape) in tickets.into_iter().zip(wave_tapes) {
                            let _ = rt.coordinator.commit_cycle(seq, ticket, 0);
                            if let Some(conv) = rt.conv_states.get_mut(&seq) {
                                let _ = tape.commit_prefix(0, conv);
                            }
                        }
                    }
                    return Err(err);
                }
            }
        } else {
            let cfg_key = |cfg: SamplingConfig| -> (u32, i32, u32, u32) {
                (
                    (cfg.temperature.unwrap_or(1.0) as f32).to_bits(),
                    cfg.top_k.unwrap_or(0),
                    (cfg.top_p.unwrap_or(1.0) as f32).to_bits(),
                    (cfg.min_p.unwrap_or(0.0) as f32).to_bits(),
                )
            };
            let all_sampled_same_cfg = per_lane_greedy.iter().all(|&g| !g) && {
                let first_key = cfg_key(lanes[0].params.sampling_config.unwrap_or_default());
                lanes[1..]
                    .iter()
                    .all(|r| cfg_key(r.params.sampling_config.unwrap_or_default()) == first_key)
            };
            let mut saved_uniforms: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; num_lanes];
            let mut fallback_rng = rand::rng();

            let batched_sampled_opt = if all_sampled_same_cfg {
                let shared_cfg = lanes[0].params.sampling_config.unwrap_or_default();
                let maybe_masked: Result<MxArray> =
                    if lanes.iter().any(|r| r.suppressed_open_token.is_some()) {
                        let mut parts = Vec::with_capacity(num_lanes);
                        let mut off = 0i64;
                        for (idx, req) in lanes.iter().enumerate() {
                            let t_l = final_trees[idx].len() as i64;
                            let slice = out.slice_axis(0, off, off + t_l)?;
                            off += t_l;
                            if let Some(open_id) = req.suppressed_open_token {
                                parts.push(mask_suppressed_token(&slice, open_id)?);
                            } else {
                                parts.push(slice);
                            }
                        }
                        let refs: Vec<&MxArray> = parts.iter().collect();
                        MxArray::concatenate_many(refs, Some(0))
                    } else {
                        Ok(out.clone())
                    };
                match maybe_masked.and_then(|batched_logits| {
                    let st_refs: Vec<&SampledVerifyTree> = sampled_trees
                        .iter()
                        .map(|opt| {
                            opt.as_ref().ok_or_else(|| {
                                Error::from_reason("Inkling2 multi-lane sampled tree missing entry")
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    submit_sampled_tree_rows_batched(
                        &batched_logits,
                        &st_refs,
                        shared_cfg,
                        |idx, t_l| {
                            let rng: &mut dyn rand::Rng = match lanes[idx].rng.as_deref_mut() {
                                Some(r) => r,
                                None => &mut fallback_rng,
                            };
                            let cu: Vec<f32> = (0..t_l * SAMPLED_TREE_MAX_CHILDREN)
                                .map(|_| rng.random::<f32>())
                                .collect();
                            let ru: Vec<f32> = (0..t_l).map(|_| rng.random::<f32>()).collect();
                            saved_uniforms[idx] = Some((cu.clone(), ru.clone()));
                            Ok((cu, ru))
                        },
                    )
                }) {
                    Ok(drawn) => Some(drawn),
                    Err(err) => {
                        tracing::warn!(
                            target: "mlx_core::inkling2::paged",
                            error = %err,
                            "Inkling2 multi-lane batched sampled submit failed; falling back per-lane"
                        );
                        None
                    }
                }
            } else {
                None
            };

            if let Some(drawn) = batched_sampled_opt {
                let eval_res = (|| -> Result<Vec<i32>> {
                    MxArray::eval_arrays_with_context(
                        &[&drawn],
                        "inkling2_multi_lane_tree_sampled_accept",
                    )?;
                    let raw = drawn.to_int32()?;
                    if raw.len() != total_rows {
                        return Err(Error::from_reason(format!(
                            "Inkling2 multi-lane batched sampled len {} != total_rows {total_rows}",
                            raw.len()
                        )));
                    }
                    Ok(raw.as_ref().to_vec())
                })();
                match eval_res {
                    Ok(all_ids) => {
                        let mut out_vecs = Vec::with_capacity(num_lanes);
                        let mut off = 0usize;
                        for tree in &final_trees {
                            let t_l = tree.len();
                            out_vecs.push(Ok(all_ids[off..off + t_l].to_vec()));
                            off += t_l;
                        }
                        out_vecs
                    }
                    Err(err) => {
                        crate::array::synchronize();
                        if let Some(rt) = self.paged.as_mut() {
                            if let Some(snapshot) = pending_writes_snapshot {
                                rt.coordinator.restore_pending_pool_writes_all(snapshot);
                            }
                            for ((seq, ticket), tape) in tickets.into_iter().zip(wave_tapes) {
                                let _ = rt.coordinator.commit_cycle(seq, ticket, 0);
                                if let Some(conv) = rt.conv_states.get_mut(&seq) {
                                    let _ = tape.commit_prefix(0, conv);
                                }
                            }
                        }
                        return Err(err);
                    }
                }
            } else {
                // Mixed greedy/sampled or heterogeneous SamplingConfig wave: submit every
                // lane's lazy acceptance array and evaluate ALL of them in ONE GPU sync!
                let mut lazy_per_lane: Vec<(usize, MxArray)> = Vec::with_capacity(num_lanes);
                let mut lane_outcomes: Vec<Option<Result<Vec<i32>>>> =
                    (0..num_lanes).map(|_| None).collect();
                let mut off = 0i64;
                for (idx, req) in lanes.iter_mut().enumerate() {
                    let t_l = final_trees[idx].len() as i64;
                    let lane_off = off;
                    off += t_l;
                    let submit_res = (|| -> Result<MxArray> {
                        let lane_logits = out.slice_axis(0, lane_off, lane_off + t_l)?;
                        let masked = if let Some(open_id) = req.suppressed_open_token {
                            mask_suppressed_token(&lane_logits, open_id)?
                        } else {
                            lane_logits
                        };
                        if per_lane_greedy[idx] {
                            masked.argmax(-1, None)?.astype(crate::array::DType::Int32)
                        } else {
                            let st = sampled_trees[idx].as_ref().ok_or_else(|| {
                                Error::from_reason("Inkling2 multi-lane missing sampled tree")
                            })?;
                            let scfg = req.params.sampling_config.unwrap_or_default();
                            if let Some((cu, ru)) = saved_uniforms[idx].take() {
                                submit_sampled_tree_rows_with_uniforms(&masked, st, scfg, &cu, &ru)
                            } else {
                                let rng: &mut dyn rand::Rng = match req.rng.as_deref_mut() {
                                    Some(r) => r,
                                    None => &mut fallback_rng,
                                };
                                submit_sampled_tree_rows(&masked, st, scfg, rng)
                            }
                        }
                    })();
                    match submit_res {
                        Ok(arr) => lazy_per_lane.push((idx, arr)),
                        Err(err) => lane_outcomes[idx] = Some(Err(err)),
                    }
                }
                if !lazy_per_lane.is_empty() {
                    let eval_refs: Vec<&MxArray> = lazy_per_lane.iter().map(|(_, a)| a).collect();
                    if let Err(err) = MxArray::eval_arrays_with_context(
                        &eval_refs,
                        "inkling2_multi_lane_tree_mixed_accept",
                    ) {
                        crate::array::synchronize();
                        if let Some(rt) = self.paged.as_mut() {
                            if let Some(snapshot) = pending_writes_snapshot {
                                rt.coordinator.restore_pending_pool_writes_all(snapshot);
                            }
                            for ((seq, ticket), tape) in tickets.into_iter().zip(wave_tapes) {
                                let _ = rt.coordinator.commit_cycle(seq, ticket, 0);
                                if let Some(conv) = rt.conv_states.get_mut(&seq) {
                                    let _ = tape.commit_prefix(0, conv);
                                }
                            }
                        }
                        return Err(err);
                    }
                    for (idx, arr) in lazy_per_lane {
                        let expected_len = final_trees[idx].len();
                        lane_outcomes[idx] = Some(arr.to_int32().and_then(|raw| {
                            if raw.len() != expected_len {
                                Err(Error::from_reason(format!(
                                    "Inkling2 multi-lane accept len {} != {expected_len}",
                                    raw.len()
                                )))
                            } else {
                                Ok(raw.as_ref().to_vec())
                            }
                        }));
                    }
                }
                lane_outcomes
                    .into_iter()
                    .map(|opt| {
                        opt.unwrap_or_else(|| {
                            Err(Error::from_reason("Inkling2 multi-lane missing outcome"))
                        })
                    })
                    .collect()
            }
        };

        let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
        self.scheduled_dspark.wave_cost_model.observe_verify_ctx(
            num_lanes,
            total_rows,
            verify_ms,
            max_ctx_len,
        );

        // 9. Per-lane walk + VerifyBudget/LookupAcceptance update; roll back ONLY any
        //    individual lane that errored while keeping healthy peers open for commit.
        let mut results: Vec<Result<ScheduledSoloTreeVerifyResult>> = Vec::with_capacity(num_lanes);
        let mut open_lanes: HashMap<SeqId, OpenMultiLaneTreeLane> =
            HashMap::with_capacity(num_lanes);

        for ((((idx, req), drawn_res), ((_, ticket), tape)), (tree, taps)) in lanes
            .iter()
            .enumerate()
            .zip(drawn_per_lane)
            .zip(tickets.into_iter().zip(wave_tapes))
            .zip(final_trees.into_iter().zip(per_lane_taps))
        {
            let seq_id = req.seq_id;
            let tree_len = tree.len();
            let walk_outcome: Result<ScheduledSoloTreeVerifyResult> = drawn_res.and_then(|drawn| {
                if tree_len == 1 {
                    let raw_tok = drawn[0];
                    if raw_tok < 0 {
                        return Err(Error::from_reason(
                            "speculative target distribution has no positive probability mass",
                        ));
                    }
                    return Ok(ScheduledSoloTreeVerifyResult {
                        tree: DsparkTreeGreedyResult {
                            emitted_tokens: vec![raw_tok as u32],
                            accepted_nodes: vec![0],
                            is_contiguous_prefix: true,
                            draft_count: 0,
                            tree_nodes: 1,
                            accepted_draft_count: 0,
                        },
                        trailing_empty_row_error: None,
                    });
                }
                let tree_depth = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
                let lookup = lookups[idx].as_ref().ok_or_else(|| {
                    Error::from_reason("Inkling2 multi-lane verify_tree missing lookup")
                })?;
                let lattice = lattices[idx].as_ref().ok_or_else(|| {
                    Error::from_reason("Inkling2 multi-lane verify_tree missing lattice")
                })?;
                let lane = self
                    .scheduled_dspark
                    .seq_lanes
                    .get_mut(&seq_id)
                    .ok_or_else(|| missing_lane(seq_id))?;
                let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx else {
                    return Err(Error::from_reason(
                        "Inkling2 multi-lane verify_tree lost DFlash2 context",
                    ));
                };
                if per_lane_greedy[idx] {
                    let target_argmax: Vec<u32> = drawn.iter().map(|&v| v as u32).collect();
                    let (walk, _) = finalize_tree_greedy_walk(
                        &tree,
                        &target_argmax,
                        lookup,
                        TreeLookupSource::Lattice(lattice),
                        &mut dctx.verify_budget,
                        &mut dctx.lookup_acc,
                    );
                    let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
                    Ok(ScheduledSoloTreeVerifyResult {
                        tree: DsparkTreeGreedyResult {
                            emitted_tokens: walk.emitted_tokens,
                            accepted_nodes: walk.accepted_nodes,
                            is_contiguous_prefix: walk.is_contiguous_prefix,
                            draft_count: tree_depth,
                            tree_nodes: tree_len,
                            accepted_draft_count,
                        },
                        trailing_empty_row_error: None,
                    })
                } else {
                    let (walked, _) = finalize_sampled_tree_walk_deferred(
                        &tree,
                        &drawn,
                        req.stop_tokens,
                        lookup,
                        lattice,
                        &mut dctx.verify_budget,
                        &mut dctx.lookup_acc,
                    )?;
                    let accepted_draft_count = walked.walk.accepted_nodes.len().saturating_sub(1);
                    Ok(ScheduledSoloTreeVerifyResult {
                        tree: DsparkTreeGreedyResult {
                            emitted_tokens: walked.walk.emitted_tokens,
                            accepted_nodes: walked.walk.accepted_nodes,
                            is_contiguous_prefix: walked.walk.is_contiguous_prefix,
                            draft_count: tree_depth,
                            tree_nodes: tree_len,
                            accepted_draft_count,
                        },
                        trailing_empty_row_error: walked.trailing_empty_row_error,
                    })
                }
            });

            match walk_outcome {
                Ok(res) => {
                    if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id) {
                        lane.last_full_accept = false;
                    }
                    let is_linear_chain = is_strict_linear_chain(&tree);
                    open_lanes.insert(
                        seq_id,
                        OpenMultiLaneTreeLane {
                            // Decouple commit-stage draft advancement from the planning hint:
                            // if a speculative lane degraded to a 1-row AR tree after a per-lane
                            // proposal failure, it still owns a `seq_lanes` entry and MUST append
                            // its 1 accepted anchor row so `dctx.committed_len()` stays aligned
                            // with the target frontier on the next step.
                            speculative: self.scheduled_dspark.seq_lanes.contains_key(&seq_id),
                            ticket,
                            anchor_pos: req.first_position,
                            tree_len,
                            is_linear_chain,
                            tree_tokens: tree.tokens,
                            tape,
                            taps,
                        },
                    );
                    results.push(Ok(res));
                }
                Err(err) => {
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt.coordinator.commit_cycle(seq_id, ticket, 0);
                        if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                            let _ = tape.commit_prefix(0, conv);
                        }
                    }
                    if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id) {
                        lane.invalidate_lookup_sync();
                    }
                    results.push(Err(err));
                }
            }
        }

        if !open_lanes.is_empty() {
            self.scheduled_dspark.open_multi_tree = Some(OpenMultiLaneTreeWave {
                wave_lanes: num_lanes,
                lanes: open_lanes,
            });
        } else if let Some(snapshot) = pending_writes_snapshot {
            crate::array::synchronize();
            if let Some(rt) = self.paged.as_mut() {
                rt.coordinator.restore_pending_pool_writes_all(snapshot);
            }
        }
        self.scheduled_dspark.total_verify_waves += 1;
        self.scheduled_dspark.multi_lane_verify_waves += 1;
        self.scheduled_dspark.max_verify_wave_lanes =
            self.scheduled_dspark.max_verify_wave_lanes.max(num_lanes);

        Ok(Some(results))
    }

    /// Commit clamped accepted paths from [`Self::try_verify_scheduled_multi_lane_tree_dflash2`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_multi_lane_verify_tree_dflash2(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
    ) -> Result<Vec<Result<()>>> {
        let all_false = vec![false; commits.len()];
        self.commit_scheduled_multi_lane_verify_tree_dflash2_with_continue(commits, &all_false)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_multi_lane_verify_tree_dflash2(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
    ) -> Result<Vec<Result<()>>> {
        let all_false = vec![false; commits.len()];
        self.commit_scheduled_multi_lane_verify_tree_dflash2_with_continue(commits, &all_false)
    }

    /// Commit clamped accepted paths from [`Self::try_verify_scheduled_multi_lane_tree_dflash2`]
    /// using Split Eval A -> Eval B (fixed-topology multi-lane or promoted solo Decode-Ahead,
    /// keeping CUDA Graphs ON across both waves).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_multi_lane_verify_tree_dflash2_with_continue(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        will_continue: &[bool],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_dflash2_inner(commits, will_continue)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_multi_lane_verify_tree_dflash2_with_continue(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        will_continue: &[bool],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_dflash2_inner(commits, will_continue)
    }

    fn commit_scheduled_multi_lane_verify_tree_dflash2_inner(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        will_continue: &[bool],
    ) -> Result<Vec<Result<()>>> {
        self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
        let Some(mut open_wave) = self.scheduled_dspark.open_multi_tree.take() else {
            return Ok(commits
                .iter()
                .map(|c| {
                    Err(Error::from_reason(format!(
                        "Inkling2 multi-lane commit_tree without open wave for seq {}",
                        c.seq_id
                    )))
                })
                .collect());
        };

        struct CommittedSpecStage {
            orig_idx: usize,
            seq_id: SeqId,
            anchor_pos: u32,
            committed: u32,
            keep_nodes: Vec<usize>,
            kept_tokens: Vec<u32>,
            emitted_tokens: Vec<u32>,
            taps: Vec<MxArray>,
            will_continue: bool,
        }

        let mut results: Vec<Option<Result<()>>> = (0..commits.len()).map(|_| None).collect();
        let mut committed_seqs: Vec<(SeqId, u32)> = Vec::with_capacity(commits.len());
        let mut spec_stages: Vec<CommittedSpecStage> = Vec::with_capacity(commits.len());

        struct PreparedCommitLane {
            orig_idx: usize,
            seq_id: SeqId,
            will_cont: bool,
            open: OpenMultiLaneTreeLane,
            contiguous: bool,
            keep: usize,
            kv_compacted: bool,
        }

        // 1A. Extract and validate every lane from `open_wave` before scheduling batched KV
        //     compaction so invalid or missing lanes never enter the shared compaction kernel.
        let mut prepared_lanes: Vec<PreparedCommitLane> = Vec::with_capacity(commits.len());
        for (orig_idx, commit) in commits.iter().enumerate() {
            let seq_id = commit.seq_id;
            let will_cont = will_continue.get(orig_idx).copied().unwrap_or(false);
            let Some(open) = open_wave.lanes.remove(&seq_id) else {
                results[orig_idx] = Some(Err(Error::from_reason(format!(
                    "Inkling2 multi-lane commit_tree missing open lane for seq {seq_id}"
                ))));
                continue;
            };
            let keep = commit.keep_nodes.len();
            let valid_path = keep >= 1
                && keep <= open.tree_len
                && commit.keep_nodes[0] == 0
                && commit.keep_nodes.iter().all(|&row| row < open.tree_len)
                && commit.keep_nodes.windows(2).all(|w| w[0] < w[1]);
            if !valid_path {
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt.coordinator.commit_cycle(seq_id, open.ticket, 0);
                    if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                        let _ = open.tape.commit_prefix(0, conv);
                    }
                }
                if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id) {
                    lane.invalidate_lookup_sync();
                }
                results[orig_idx] = Some(Err(Error::from_reason(format!(
                    "Inkling2 multi-lane invalid tree commit keep_nodes={:?}, tree_len={}",
                    commit.keep_nodes, open.tree_len
                ))));
                continue;
            }
            let contiguous = commit.is_contiguous_prefix
                && commit
                    .keep_nodes
                    .iter()
                    .enumerate()
                    .all(|(i, &row)| row == i);
            prepared_lanes.push(PreparedCommitLane {
                orig_idx,
                seq_id,
                will_cont,
                open,
                contiguous,
                keep,
                kv_compacted: false,
            });
        }

        // 1B. Batch all valid non-contiguous lanes into ONE cross-lane KV compaction call per KV
        //     group (2 launches total instead of 2L). `compact_kv_paths_batch_all` atomically
        //     restores `pending_pool_writes` on failure so per-lane fallback stays isolated.
        {
            let non_contig_batch: Vec<(SeqId, u32, &[usize])> = prepared_lanes
                .iter()
                .filter(|lane| !lane.contiguous)
                .map(|lane| {
                    (
                        lane.seq_id,
                        lane.open.anchor_pos,
                        commits[lane.orig_idx].keep_nodes,
                    )
                })
                .collect();
            if !non_contig_batch.is_empty()
                && let Some(rt) = self.paged.as_mut()
                && rt
                    .coordinator
                    .compact_kv_paths_batch_all(&non_contig_batch)
                    .is_ok()
            {
                for lane in &mut prepared_lanes {
                    if !lane.contiguous {
                        lane.kv_compacted = true;
                    }
                }
            }
        }

        // 1C. Per-lane token compaction + commit_cycle + ShortConv commit + block-boundary snap.
        let mut prepared_iter = prepared_lanes.into_iter();
        while let Some(PreparedCommitLane {
            orig_idx,
            seq_id,
            will_cont,
            open,
            contiguous,
            keep,
            kv_compacted,
        }) = prepared_iter.next()
        {
            let commit = &commits[orig_idx];
            let keep_u32: Vec<u32> = commit.keep_nodes.iter().map(|&n| n as u32).collect();

            let mut fatal_flush_err: Option<Error> = None;
            let target_res = (|| -> Result<u32> {
                let rt = self.paged.as_mut().ok_or_else(|| {
                    Error::from_reason("Inkling2 multi-lane commit_tree: paged runtime missing")
                })?;
                if !contiguous {
                    if !kv_compacted
                        && let Err(err) = rt.coordinator.compact_kv_path_all(
                            seq_id,
                            open.anchor_pos,
                            commit.keep_nodes,
                        )
                    {
                        let _ = rt.coordinator.commit_cycle(seq_id, open.ticket, 0);
                        if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                            let _ = open.tape.commit_prefix(0, conv);
                        }
                        return Err(Error::from_reason(err));
                    }
                    if let Err(err) = rt.coordinator.compact_recorded_tree_tokens_all(
                        seq_id,
                        open.tree_len,
                        commit.keep_nodes,
                    ) {
                        // Safety: if this lane already entered the shared lazy batched KV
                        // compaction op, flush + sync pending pool writes BEFORE releasing
                        // blocks via `commit_cycle(..., 0)` so a later Eval A cannot write
                        // into freed/reallocated blocks!
                        if kv_compacted {
                            let flush_res = rt.coordinator.eval_pending_pool_writes_all();
                            crate::array::synchronize();
                            if let Err(flush_err) = flush_res {
                                discard_pending_pool_writes_all(&mut rt.coordinator);
                                fatal_flush_err = Some(Error::from_reason(flush_err));
                            }
                        }
                        let _ = rt.coordinator.commit_cycle(seq_id, open.ticket, 0);
                        if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                            let _ = open.tape.commit_prefix(0, conv);
                        }
                        return Err(Error::from_reason(err));
                    }
                }
                if let Err(err) = rt.coordinator.commit_cycle(seq_id, open.ticket, keep) {
                    // `commit_cycle` consumes `open.ticket` on error without releasing blocks;
                    // flush + sync pending pool writes if this lane entered the shared batch
                    // compaction op before rolling back its ShortConv state.
                    if kv_compacted {
                        let flush_res = rt.coordinator.eval_pending_pool_writes_all();
                        crate::array::synchronize();
                        if let Err(flush_err) = flush_res {
                            discard_pending_pool_writes_all(&mut rt.coordinator);
                            fatal_flush_err = Some(Error::from_reason(flush_err));
                        }
                    }
                    if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                        let _ = open.tape.commit_prefix(0, conv);
                    }
                    return Err(Error::from_reason(err));
                }
                let conv = rt.conv_states.get_mut(&seq_id).ok_or_else(|| {
                    Error::from_reason("Inkling2 multi-lane commit_tree: missing ShortConv state")
                })?;
                if contiguous
                    && keep == open.tree_len
                    && (open.is_linear_chain || open.tree_len == 1)
                {
                    open.tape.commit_prefix_after_linear_forward(keep, conv)?;
                } else {
                    open.tape.commit_tree(&keep_u32, contiguous, conv)?;
                }
                let committed = rt
                    .coordinator
                    .request_token_count_all(seq_id)
                    .map_err(Error::from_reason)?;
                if contiguous {
                    rt.record_block_boundary_conv_from_tape(seq_id, committed, keep, &open.tape)?;
                } else {
                    rt.record_block_boundary_conv_from_tape_path(
                        seq_id,
                        committed,
                        commit.keep_nodes,
                        &open.tape,
                    )?;
                }
                Ok(committed)
            })();

            if let Some(flush_err) = fatal_flush_err {
                for rem in prepared_iter {
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt.coordinator.commit_cycle(rem.seq_id, rem.open.ticket, 0);
                        if let Some(conv) = rt.conv_states.get_mut(&rem.seq_id) {
                            let _ = rem.open.tape.commit_prefix(0, conv);
                        }
                    }
                    if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&rem.seq_id) {
                        lane.invalidate_lookup_sync();
                    }
                }
                if !open_wave.lanes.is_empty()
                    && let Some(rt) = self.paged.as_mut()
                {
                    for (rem_seq, rem_open) in open_wave.lanes {
                        let _ = rt.coordinator.commit_cycle(rem_seq, rem_open.ticket, 0);
                        if let Some(conv) = rt.conv_states.get_mut(&rem_seq) {
                            let _ = rem_open.tape.commit_prefix(0, conv);
                        }
                        if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&rem_seq) {
                            lane.invalidate_lookup_sync();
                        }
                    }
                }
                return Err(flush_err);
            }

            let committed = match target_res {
                Ok(c) => c,
                Err(err) => {
                    if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id) {
                        lane.invalidate_lookup_sync();
                    }
                    results[orig_idx] = Some(Err(err));
                    continue;
                }
            };
            committed_seqs.push((seq_id, committed));

            if open.speculative && self.scheduled_dspark.seq_lanes.contains_key(&seq_id) {
                let kept_tokens: Vec<u32> = if contiguous {
                    open.tree_tokens[..keep].to_vec()
                } else {
                    commit
                        .keep_nodes
                        .iter()
                        .map(|&row| open.tree_tokens[row])
                        .collect()
                };
                spec_stages.push(CommittedSpecStage {
                    orig_idx,
                    seq_id,
                    anchor_pos: open.anchor_pos,
                    committed,
                    keep_nodes: commit.keep_nodes.to_vec(),
                    kept_tokens,
                    emitted_tokens: commit.emitted_tokens.to_vec(),
                    taps: open.taps,
                    will_continue: will_cont,
                });
            } else {
                // Non-speculative AR peer row committed cleanly.
                if !open.taps.is_empty()
                    && self
                        .paged
                        .as_ref()
                        .is_some_and(|rt| rt.seq_reuse_cache(seq_id))
                {
                    self.record_taps_to_draft_window_best_effort(
                        seq_id,
                        open.anchor_pos,
                        &open.taps,
                        keep,
                        "scheduled multi-lane tree AR peer",
                    );
                }
                self.maybe_capture_decode_rolling_checkpoint_best_effort(seq_id, open.anchor_pos);
                results[orig_idx] = Some(Ok(()));
            }
        }

        // Retract any leftover open lane that was omitted from `commits`.
        if !open_wave.lanes.is_empty()
            && let Some(rt) = self.paged.as_mut()
        {
            for (seq_id, open) in open_wave.lanes {
                let _ = rt.coordinator.commit_cycle(seq_id, open.ticket, 0);
                if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                    let _ = open.tape.commit_prefix(0, conv);
                }
                if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id) {
                    lane.invalidate_lookup_sync();
                }
            }
        }

        // 2. ONE batched DFlash2 `append_taps_paths_batched` across all healthy speculative lanes.
        let mut continuing_ahead: Vec<(SeqId, u32, u32)> = Vec::new();
        let mut spec_committed_seqs: Vec<SeqId> = Vec::new();
        if !spec_stages.is_empty() {
            let mut extracted: Vec<(CommittedSpecStage, Inkling2ScheduledDsparkLane)> =
                Vec::with_capacity(spec_stages.len());
            for stage in spec_stages {
                if let Some(lane) = self.scheduled_dspark.seq_lanes.remove(&stage.seq_id) {
                    extracted.push((stage, lane));
                } else {
                    results[stage.orig_idx] = Some(Err(missing_lane(stage.seq_id)));
                }
            }
            let append_results: Vec<Result<Option<MxArray>>> = if let Some(ref draft) = self.dflash2
            {
                let mut call_args: Vec<(
                    &mut Inkling2Dflash2Context,
                    &[MxArray],
                    &[usize],
                    &[u32],
                )> = Vec::with_capacity(extracted.len());
                let mut dflash_indices: Vec<usize> = Vec::with_capacity(extracted.len());
                for (i, (stage, lane)) in extracted.iter_mut().enumerate() {
                    if let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx {
                        dflash_indices.push(i);
                        call_args.push((
                            dctx,
                            stage.taps.as_slice(),
                            stage.keep_nodes.as_slice(),
                            stage.kept_tokens.as_slice(),
                        ));
                    }
                }
                let batch_res =
                    Inkling2Dflash2Context::append_taps_paths_batched(draft, &mut call_args);
                let mut mapped: Vec<Option<Result<Option<MxArray>>>> =
                    (0..extracted.len()).map(|_| None).collect();
                for (i, res) in dflash_indices.into_iter().zip(batch_res) {
                    mapped[i] = Some(res);
                }
                mapped
                    .into_iter()
                    .map(|opt| {
                        opt.unwrap_or_else(|| {
                            Err(Error::from_reason(
                                "Inkling2 multi-lane commit_tree encountered non-DFlash2 lane",
                            ))
                        })
                    })
                    .collect()
            } else {
                (0..extracted.len()).map(|_| Err(missing_draft())).collect()
            };

            let mut captured_windows: Vec<(SeqId, u32, Option<MxArray>)> =
                Vec::with_capacity(extracted.len());
            let mut discarded_seqs: Vec<SeqId> = Vec::new();
            for ((stage, mut lane), res) in extracted.into_iter().zip(append_results) {
                match res {
                    Ok(fused_opt) => {
                        lane.total_verifies += 1;
                        if open_wave.wave_lanes >= 2 {
                            lane.multi_lane_wave_verifies += 1;
                        }
                        lane.last_full_accept = false;
                        lane.tree_decode_ahead = None;
                        if lane.tree_policy.lookup_enabled
                            && !stage.emitted_tokens.is_empty()
                            && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
                        {
                            dctx.observe_tokens(&stage.emitted_tokens);
                            lane.lookup_synced_len = Some(dctx.lookup.total_len());
                            lane.lookup_tail_len = stage.emitted_tokens.len().max(1);
                        }
                        if stage.will_continue
                            && let Some(&next_anchor) = stage.emitted_tokens.last()
                        {
                            continuing_ahead.push((stage.seq_id, next_anchor, stage.committed));
                        }
                        spec_committed_seqs.push(stage.seq_id);
                        self.scheduled_dspark.seq_lanes.insert(stage.seq_id, lane);
                        results[stage.orig_idx] = Some(Ok(()));
                        captured_windows.push((stage.seq_id, stage.anchor_pos, fused_opt));
                    }
                    Err(err) => {
                        self.dspark_turn_contexts.remove(&stage.seq_id);
                        discarded_seqs.push(stage.seq_id);
                        results[stage.orig_idx] = Some(Err(err));
                    }
                }
            }
            if !discarded_seqs.is_empty() {
                if let Some(rt) = self.paged.as_mut() {
                    for seq in discarded_seqs {
                        rt.invalidate_draft_window(seq);
                    }
                }
                self.scheduled_dspark.sync_decode_limit();
            }
            for (seq, anchor_pos, fused_opt) in captured_windows {
                if let Some(fused_kept) = fused_opt
                    && self
                        .paged
                        .as_ref()
                        .is_some_and(|rt| rt.seq_reuse_cache(seq))
                {
                    self.record_fused_to_draft_window_best_effort(seq, anchor_pos, &fused_kept);
                }
                self.maybe_capture_decode_rolling_checkpoint_best_effort(seq, anchor_pos);
            }
        }

        // 3. Split Eval A (target KV compaction + ShortConv + append_taps + draft_window +
        //    pending pool writes) -> Eval B (fixed-topology multi-lane OR promoted solo
        //    Decode-Ahead), keeping CUDA Graphs ON across both waves to avoid double
        //    `mlx::core::synchronize()` CPU stalls per commit.
        let pool_writes = self
            .paged
            .as_ref()
            .map(|rt| collect_pending_pool_writes_all(&rt.coordinator))
            .unwrap_or_default();
        let mut had_draft_work = false;
        let eval_a_res = {
            let mut eval_a_refs: Vec<&MxArray> = Vec::with_capacity(256 * committed_seqs.len());
            let mut seen: HashSet<usize> = HashSet::with_capacity(256 * committed_seqs.len());
            for arr in &pool_writes {
                push_unique_unevaluated(arr, &mut eval_a_refs, &mut seen);
            }
            if let Some(ref rt) = self.paged {
                for &(seq_id, _) in &committed_seqs {
                    if let Some(conv) = rt.conv_states.get(&seq_id) {
                        for v in &conv.visits {
                            push_unique_unevaluated(&v.k, &mut eval_a_refs, &mut seen);
                            push_unique_unevaluated(&v.v, &mut eval_a_refs, &mut seen);
                            push_unique_unevaluated(&v.attn_post, &mut eval_a_refs, &mut seen);
                            push_unique_unevaluated(&v.mlp_post, &mut eval_a_refs, &mut seen);
                        }
                    }
                    if let Some(dw) = rt.draft_windows.get(&seq_id) {
                        let mut dw_refs = Vec::with_capacity(2);
                        dw.collect_arrays(&mut dw_refs);
                        for arr in dw_refs {
                            let before = eval_a_refs.len();
                            push_unique_unevaluated(arr, &mut eval_a_refs, &mut seen);
                            if eval_a_refs.len() > before {
                                had_draft_work = true;
                            }
                        }
                    }
                }
            }
            for &seq_id in &spec_committed_seqs {
                if let Some(lane) = self.scheduled_dspark.seq_lanes.get(&seq_id) {
                    let mut draft_refs = Vec::new();
                    lane.ctx.collect_arrays(&mut draft_refs);
                    for arr in draft_refs {
                        let before = eval_a_refs.len();
                        push_unique_unevaluated(arr, &mut eval_a_refs, &mut seen);
                        if eval_a_refs.len() > before {
                            had_draft_work = true;
                        }
                    }
                }
            }
            if eval_a_refs.is_empty() {
                Ok(())
            } else {
                MxArray::async_eval_arrays_with_context(
                    &eval_a_refs,
                    "inkling2_scheduled_multi_tree_eval_a",
                )
            }
        };

        match eval_a_res {
            Ok(()) => {
                if let Some(rt) = self.paged.as_mut() {
                    mark_pending_pool_writes_submitted_all(&mut rt.coordinator);
                    for &(seq_id, committed) in &committed_seqs {
                        rt.coordinator
                            .prune_sliding_all_committed(seq_id, committed)
                            .map_err(Error::from_reason)?;
                    }
                }
            }
            Err(err) => {
                for &seq_id in &spec_committed_seqs {
                    self.scheduled_dspark.seq_lanes.remove(&seq_id);
                    self.dspark_turn_contexts.remove(&seq_id);
                    if let Some(rt) = self.paged.as_mut() {
                        rt.invalidate_draft_window(seq_id);
                    }
                }
                self.scheduled_dspark.sync_decode_limit();
                continuing_ahead.clear();
                if !had_draft_work {
                    crate::array::synchronize();
                    if let Some(rt) = self.paged.as_mut() {
                        discard_pending_pool_writes_all(&mut rt.coordinator);
                    }
                    return Err(err);
                }
                tracing::warn!(
                    target: "mlx_core::inkling2::paged",
                    error = %err,
                    "Inkling2 scheduled multi-lane CUDA Eval A failed; dropping draft lanes and retrying target-only flush"
                );
                let mut target_only: Vec<&MxArray> = Vec::with_capacity(256 * committed_seqs.len());
                let mut seen: HashSet<usize> = HashSet::with_capacity(256 * committed_seqs.len());
                for arr in &pool_writes {
                    push_unique_unevaluated(arr, &mut target_only, &mut seen);
                }
                if let Some(ref rt) = self.paged {
                    for &(seq_id, _) in &committed_seqs {
                        if let Some(conv) = rt.conv_states.get(&seq_id) {
                            for v in &conv.visits {
                                push_unique_unevaluated(&v.k, &mut target_only, &mut seen);
                                push_unique_unevaluated(&v.v, &mut target_only, &mut seen);
                                push_unique_unevaluated(&v.attn_post, &mut target_only, &mut seen);
                                push_unique_unevaluated(&v.mlp_post, &mut target_only, &mut seen);
                            }
                        }
                    }
                }
                if !target_only.is_empty() {
                    let _no_graphs =
                        crate::accelerator::CudaGraphsGuard::disable_for_dynamic_batch();
                    MxArray::async_eval_arrays_with_context(
                        &target_only,
                        "inkling2_scheduled_multi_tree_target_fallback",
                    )?;
                }
                if let Some(rt) = self.paged.as_mut() {
                    mark_pending_pool_writes_submitted_all(&mut rt.coordinator);
                    for &(seq_id, committed) in &committed_seqs {
                        rt.coordinator
                            .prune_sliding_all_committed(seq_id, committed)
                            .map_err(Error::from_reason)?;
                    }
                }
            }
        }

        // 4. Eval B: Fixed-topology DFlash2 Decode-Ahead with CUDA Graphs ON!
        if !continuing_ahead.is_empty()
            && let Some(ref draft) = self.dflash2
        {
            let draft_slots = draft.config.block_size;
            if continuing_ahead.len() == 1 {
                // Multi -> Solo handoff: 1 surviving lane gets a solo Decode-Ahead entry!
                let (seq_id, next_anchor, committed) = continuing_ahead[0];
                if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id)
                    && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
                {
                    let ahead_started = Instant::now();
                    let mut view = Inkling2TargetView {
                        embed_tokens: &self.embed_tokens,
                        embed_norm: &self.embed_norm,
                        lm_head: &self.lm_head,
                        lm_head_bf16_unpadded: self.lm_head_bf16_unpadded.as_ref(),
                        rms_norm_eps: self.config.rms_norm_eps as f32,
                        unpadded_vocab_size: self.config.effective_unpadded_vocab_size(),
                    };
                    dctx.cache.save_pre_propose_handles();
                    match draft.propose_tree_lattice_arrays_embedded_graph_only(
                        &mut view,
                        &mut dctx.cache,
                        next_anchor,
                        draft_slots,
                    ) {
                        Ok((cands, scores)) => {
                            let mut ahead_refs: Vec<&MxArray> = Vec::with_capacity(2);
                            ahead_refs.push(&cands);
                            if scores.as_raw_ptr() != cands.as_raw_ptr() {
                                ahead_refs.push(&scores);
                            }
                            match MxArray::async_eval_arrays_with_context(
                                &ahead_refs,
                                "inkling2_scheduled_multi_to_solo_eval_b",
                            ) {
                                Ok(()) => {
                                    let build_elapsed = ahead_started.elapsed();
                                    dctx.cache.clear_pre_propose_handles();
                                    lane.tree_decode_ahead = Some(Inkling2TreeDecodeAhead {
                                        anchor: next_anchor,
                                        committed,
                                        draft_slots,
                                        cands,
                                        scores,
                                        cache_salt: lane.lookup_cache_salt,
                                        lookup_synced_len: lane.lookup_synced_len,
                                        lookup_tail_len: lane.lookup_tail_len,
                                        build_elapsed,
                                    });
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        target: "mlx_core::inkling2::paged",
                                        seq_id,
                                        error = %err,
                                        "Inkling2 multi->solo Decode-Ahead Eval B async_eval failed; restoring pre-propose handles"
                                    );
                                    dctx.cache.restore_pre_propose_handles();
                                    lane.tree_decode_ahead = None;
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                target: "mlx_core::inkling2::paged",
                                seq_id,
                                error = %err,
                                "Inkling2 multi->solo Decode-Ahead Eval B build failed; restoring pre-propose handles"
                            );
                            dctx.cache.restore_pre_propose_handles();
                            lane.tree_decode_ahead = None;
                        }
                    }
                }
            } else {
                // Multi-lane Eval B: ONE batched `propose_tree_lattice_arrays_batched_graph_only`!
                let mut extracted: Vec<(SeqId, u32, u32, Inkling2ScheduledDsparkLane)> =
                    Vec::with_capacity(continuing_ahead.len());
                for (seq_id, next_anchor, committed) in continuing_ahead {
                    if let Some(lane) = self.scheduled_dspark.seq_lanes.remove(&seq_id) {
                        if matches!(lane.ctx, Inkling2DraftContext::Dflash2(_)) {
                            extracted.push((seq_id, next_anchor, committed, lane));
                        } else {
                            self.scheduled_dspark.seq_lanes.insert(seq_id, lane);
                        }
                    }
                }
                if extracted.len() >= 2 {
                    let ahead_started = Instant::now();
                    let anchors: Vec<u32> = extracted.iter().map(|(_, a, _, _)| *a).collect();
                    let pairs = {
                        let mut view = Inkling2TargetView {
                            embed_tokens: &self.embed_tokens,
                            embed_norm: &self.embed_norm,
                            lm_head: &self.lm_head,
                            lm_head_bf16_unpadded: self.lm_head_bf16_unpadded.as_ref(),
                            rms_norm_eps: self.config.rms_norm_eps as f32,
                            unpadded_vocab_size: self.config.effective_unpadded_vocab_size(),
                        };
                        let mut ctx_refs: Vec<
                            &mut crate::models::qwen3_5::dflash2::DFlash2ContextCache,
                        > = Vec::with_capacity(extracted.len());
                        for (_, _, _, lane) in &mut extracted {
                            if let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx {
                                dctx.cache.save_pre_propose_handles();
                                ctx_refs.push(&mut dctx.cache);
                            }
                        }
                        draft.propose_tree_lattice_arrays_batched_graph_only(
                            &mut view,
                            &mut ctx_refs,
                            &anchors,
                            draft_slots,
                        )
                    };
                    let mut ahead_pairs: Vec<(SeqId, u32, u32, MxArray, MxArray)> = Vec::new();
                    let mut propose_ok =
                        pairs.len() == extracted.len() && pairs.iter().all(Result::is_ok);
                    if propose_ok {
                        ahead_pairs.reserve(extracted.len());
                        for ((seq_id, anchor, committed, _), pair_res) in
                            extracted.iter().zip(pairs)
                        {
                            if let Ok((cands, scores)) = pair_res {
                                ahead_pairs.push((*seq_id, *anchor, *committed, cands, scores));
                            } else {
                                propose_ok = false;
                                break;
                            }
                        }
                    }
                    if propose_ok && !ahead_pairs.is_empty() {
                        let mut ahead_refs: Vec<&MxArray> =
                            Vec::with_capacity(ahead_pairs.len() * 2);
                        let mut seen: HashSet<usize> =
                            HashSet::with_capacity(ahead_pairs.len() * 2);
                        for (_, _, _, cands, scores) in &ahead_pairs {
                            if seen.insert(cands.as_raw_ptr() as usize) {
                                ahead_refs.push(cands);
                            }
                            if seen.insert(scores.as_raw_ptr() as usize) {
                                ahead_refs.push(scores);
                            }
                        }
                        let eval_b_res = MxArray::async_eval_arrays_with_context(
                            &ahead_refs,
                            "inkling2_scheduled_multi_tree_eval_b",
                        );
                        drop(ahead_refs);
                        match eval_b_res {
                            Ok(()) => {
                                let build_elapsed = ahead_started.elapsed();
                                let mut entries = HashMap::with_capacity(ahead_pairs.len());
                                for ((_, _, _, lane), (seq_id, anchor, committed, cands, scores)) in
                                    extracted.iter_mut().zip(ahead_pairs)
                                {
                                    if let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx {
                                        dctx.cache.clear_pre_propose_handles();
                                    }
                                    entries.insert(
                                        seq_id,
                                        Inkling2MultiLaneTreeDecodeAheadEntry {
                                            anchor,
                                            committed,
                                            cands,
                                            scores,
                                            cache_salt: lane.lookup_cache_salt,
                                            lookup_synced_len: lane.lookup_synced_len,
                                            lookup_tail_len: lane.lookup_tail_len,
                                        },
                                    );
                                }
                                self.scheduled_dspark.multi_lane_tree_decode_ahead =
                                    Some(Inkling2MultiLaneTreeDecodeAhead {
                                        draft_slots,
                                        build_elapsed,
                                        entries,
                                    });
                            }
                            Err(err) => {
                                tracing::warn!(
                                    target: "mlx_core::inkling2::paged",
                                    error = %err,
                                    "Inkling2 multi-lane Decode-Ahead Eval B async_eval failed; restoring pre-propose handles"
                                );
                                for (_, _, _, lane) in &mut extracted {
                                    if let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx {
                                        dctx.cache.restore_pre_propose_handles();
                                    }
                                }
                                self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
                            }
                        }
                    } else {
                        tracing::warn!(
                            target: "mlx_core::inkling2::paged",
                            "Inkling2 multi-lane Decode-Ahead Eval B propose build failed; restoring pre-propose handles"
                        );
                        for (_, _, _, lane) in &mut extracted {
                            if let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx {
                                dctx.cache.restore_pre_propose_handles();
                            }
                        }
                    }
                }
                for (seq_id, _, _, lane) in extracted {
                    self.scheduled_dspark.seq_lanes.insert(seq_id, lane);
                }
            }
        }

        Ok(results
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "Inkling2 multi-lane commit_tree missing result slot",
                    ))
                })
            })
            .collect())
    }

    /// Abort and retract uncommitted multi-lane verify-tree cycles for `seq_ids`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn abort_scheduled_multi_lane_verify_tree_dflash2(&mut self, seq_ids: &[SeqId]) {
        self.abort_scheduled_multi_lane_verify_tree_dflash2_inner(seq_ids);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn abort_scheduled_multi_lane_verify_tree_dflash2(&mut self, seq_ids: &[SeqId]) {
        self.abort_scheduled_multi_lane_verify_tree_dflash2_inner(seq_ids);
    }

    fn abort_scheduled_multi_lane_verify_tree_dflash2_inner(&mut self, seq_ids: &[SeqId]) {
        self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
        if let Some(ref mut open_wave) = self.scheduled_dspark.open_multi_tree {
            for &seq_id in seq_ids {
                if let Some(open) = open_wave.lanes.remove(&seq_id)
                    && let Some(rt) = self.paged.as_mut()
                {
                    let _ = rt.coordinator.commit_cycle(seq_id, open.ticket, 0);
                    if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                        let _ = open.tape.commit_prefix(0, conv);
                    }
                }
                if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id) {
                    lane.invalidate_lookup_sync();
                }
            }
            if open_wave.lanes.is_empty() {
                self.scheduled_dspark.open_multi_tree = None;
            }
        } else {
            for &seq_id in seq_ids {
                if let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&seq_id) {
                    lane.invalidate_lookup_sync();
                }
            }
        }
    }

    /// Retract any open scheduled verify wave (keeping 0 rows for every participant)
    /// and any open scheduled solo verify-tree cycles.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn retract_open_dspark_wave(&mut self) -> Result<()> {
        self.retract_open_dspark_wave_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn retract_open_dspark_wave(&mut self) -> Result<()> {
        self.retract_open_dspark_wave_inner()
    }

    fn retract_open_dspark_wave_inner(&mut self) -> Result<()> {
        self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
        if let Some(ref open_wave) = self.scheduled_dspark.open_multi_tree {
            let seq_ids: Vec<SeqId> = open_wave.lanes.keys().copied().collect();
            self.abort_scheduled_multi_lane_verify_tree_dflash2(&seq_ids);
        }
        let open_tree_seqs: Vec<SeqId> = self
            .scheduled_dspark
            .seq_lanes
            .iter()
            .filter_map(|(&seq_id, lane)| lane.open_tree.is_some().then_some(seq_id))
            .collect();
        for seq_id in open_tree_seqs {
            self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
        }
        match self.scheduled_dspark.lane_batch.take() {
            Some(batch) => LaneVerify(self).retract_verify_batch(batch),
            None => Ok(()),
        }
    }

    /// Park `seq_id`'s live draft context into `dspark_turn_contexts` while capping idle
    /// residency to `max_concurrent_sequences` (evicting the oldest idle peer by
    /// `turn_end_stamp`, tie-broken by `SeqId`). For DFlash2, `rt.draft_windows[other_seq]`
    /// stays intact so an evicted owner can still restore its ring on `SessionContinue`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn park_turn_draft_context(&mut self, seq_id: SeqId, ctx: Inkling2DraftContext) {
        self.park_turn_draft_context_inner(seq_id, ctx);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn park_turn_draft_context(&mut self, seq_id: SeqId, ctx: Inkling2DraftContext) {
        self.park_turn_draft_context_inner(seq_id, ctx);
    }

    fn park_turn_draft_context_inner(&mut self, seq_id: SeqId, mut ctx: Inkling2DraftContext) {
        if let Inkling2DraftContext::Dflash2(ref mut dctx) = ctx {
            // Drop the multi-MiB SAM `LookupIndex` immediately on park; the next turn
            // rebuilds it from conversation history anyway.
            dctx.reset_lookup_for_turn();
        }
        self.dspark_turn_contexts.insert(seq_id, ctx);
        let cap = self.paged.as_ref().map_or(4, |rt| {
            rt.coordinator.max_concurrent_sequences().max(1) as usize
        });
        while self.dspark_turn_contexts.len() > cap {
            let victim = self
                .dspark_turn_contexts
                .keys()
                .copied()
                .filter(|&other_seq| other_seq != seq_id)
                .min_by_key(|&other_seq| {
                    let stamp = self
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.coordinator.full_adapter().turn_end_stamp(other_seq))
                        .unwrap_or(0);
                    (stamp, other_seq)
                });
            let Some(victim_seq) = victim else {
                break;
            };
            self.dspark_turn_contexts.remove(&victim_seq);
        }
    }

    /// Park `seq_id`'s clean scheduled speculative lane back into `dspark_turn_contexts` so a
    /// subsequent `SessionContinue` reuses the live draft context without re-projecting. If an
    /// open verify batch or solo verify tree involves `seq_id`, retract it and drop the dirty
    /// lane instead of parking.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn park_scheduled_dspark(&mut self, seq_id: SeqId) {
        self.park_scheduled_dspark_inner(seq_id);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn park_scheduled_dspark(&mut self, seq_id: SeqId) {
        self.park_scheduled_dspark_inner(seq_id);
    }

    fn park_scheduled_dspark_inner(&mut self, seq_id: SeqId) {
        if let Some(ref mut multi) = self.scheduled_dspark.multi_lane_tree_decode_ahead {
            multi.entries.remove(&seq_id);
            if multi.entries.is_empty() {
                self.scheduled_dspark.multi_lane_tree_decode_ahead = None;
            }
        }
        if self
            .scheduled_dspark
            .open_multi_tree
            .as_ref()
            .is_some_and(|w| w.lanes.contains_key(&seq_id))
        {
            self.abort_scheduled_multi_lane_verify_tree_dflash2(&[seq_id]);
            self.scheduled_dspark.seq_lanes.remove(&seq_id);
            self.scheduled_dspark.peer_tapes.remove(&seq_id);
            self.dspark_turn_contexts.remove(&seq_id);
            self.scheduled_dspark.sync_decode_limit();
            return;
        }
        let had_open_tree = self
            .scheduled_dspark
            .seq_lanes
            .get(&seq_id)
            .is_some_and(|lane| lane.open_tree.is_some());
        if had_open_tree {
            self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
            self.scheduled_dspark.seq_lanes.remove(&seq_id);
            self.scheduled_dspark.peer_tapes.remove(&seq_id);
            self.dspark_turn_contexts.remove(&seq_id);
            self.scheduled_dspark.sync_decode_limit();
            return;
        }
        if self.scheduled_dspark.lane_batch.is_some()
            && (self.scheduled_dspark.seq_lanes.contains_key(&seq_id)
                || self.scheduled_dspark.peer_tapes.contains_key(&seq_id))
        {
            let _ = self.retract_open_dspark_wave();
            self.scheduled_dspark.seq_lanes.remove(&seq_id);
            self.scheduled_dspark.peer_tapes.remove(&seq_id);
            self.dspark_turn_contexts.remove(&seq_id);
            self.scheduled_dspark.sync_decode_limit();
            return;
        }
        if let Some(mut lane) = self.scheduled_dspark.seq_lanes.remove(&seq_id) {
            lane.invalidate_lookup_sync();
            if lane.open.is_none() && lane.open_tree.is_none() {
                // Flush any deferred commit work (draft context + live DraftContextWindow)
                // before parking so an idle turn never retains unevaluated target verify
                // tap tensors in MLX's graph.
                let flush_res = {
                    let mut arrays: Vec<&MxArray> = Vec::new();
                    lane.ctx.collect_arrays(&mut arrays);
                    if let Some(ref rt) = self.paged
                        && let Some(dw) = rt.draft_windows.get(&seq_id)
                    {
                        dw.collect_arrays(&mut arrays);
                    }
                    arrays.retain(|arr| !arr.is_available());
                    if arrays.is_empty() {
                        Ok(())
                    } else {
                        flush_scheduled_graph_with_context(&arrays, "inkling2_scheduled_park")
                    }
                };
                match flush_res {
                    Ok(()) => self.park_turn_draft_context(seq_id, lane.ctx),
                    Err(err) => {
                        tracing::warn!(
                            target: "mlx_core::inkling2::paged",
                            seq_id,
                            error = %err,
                            "Inkling2 scheduled park: flushing draft state failed; dropping parked draft context"
                        );
                        self.dspark_turn_contexts.remove(&seq_id);
                        if let Some(rt) = self.paged.as_mut() {
                            rt.invalidate_draft_window(seq_id);
                        }
                    }
                }
            } else {
                self.dspark_turn_contexts.remove(&seq_id);
            }
        }
        self.scheduled_dspark.peer_tapes.remove(&seq_id);
        self.scheduled_dspark.sync_decode_limit();
    }

    /// Release scheduled DSpark lane state for `seq_id`.
    pub(crate) fn release_scheduled_dspark(&mut self, seq_id: SeqId) {
        if self
            .scheduled_dspark
            .open_multi_tree
            .as_ref()
            .is_some_and(|w| w.lanes.contains_key(&seq_id))
        {
            self.abort_scheduled_multi_lane_verify_tree_dflash2(&[seq_id]);
        }
        self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
        if self.scheduled_dspark.lane_batch.is_some()
            && (self.scheduled_dspark.seq_lanes.contains_key(&seq_id)
                || self.scheduled_dspark.peer_tapes.contains_key(&seq_id))
        {
            let _ = self.retract_open_dspark_wave();
        }
        self.scheduled_dspark.seq_lanes.remove(&seq_id);
        self.scheduled_dspark.peer_tapes.remove(&seq_id);
        self.dspark_turn_contexts.remove(&seq_id);
        self.scheduled_dspark.sync_decode_limit();
    }
}

/// Partition `rows` into groups of `2..=4` speculative lanes (`ids.len() >= 2`, supporting ragged
/// adaptive per-lane `k`) that stack into one `[sum(1 + k_i)]` verify wave!
fn select_verify_wave_groups(
    inner: &Inkling2Inner,
    rows: &[(PagedRaggedRow, Vec<u32>)],
) -> Vec<Vec<usize>> {
    select_verify_wave_groups_from_lanes(&inner.scheduled_dspark.seq_lanes, rows)
}

pub fn select_verify_wave_groups_from_lanes(
    lanes: &HashMap<SeqId, Inkling2ScheduledDsparkLane>,
    rows: &[(PagedRaggedRow, Vec<u32>)],
) -> Vec<Vec<usize>> {
    crate::engine::scheduled_verify::partition_verify_wave_groups(
        rows,
        INKLING2_WAVE_LANES,
        |(row, ids)| {
            ids.len() >= 2
                && lanes
                    .get(&row.seq_id)
                    .is_some_and(|lane| lane.open.is_none() && lane.open_tree.is_none())
        },
    )
}

fn build_wave_device_ids(
    indices: &[usize],
    rows: &[(PagedRaggedRow, Vec<u32>)],
    device_draft_ids: &[Option<&MxArray>],
) -> Result<MxArray> {
    let mut parts: Vec<MxArray> = Vec::with_capacity(indices.len() * 2);
    for &idx in indices {
        let (_, ids) = &rows[idx];
        if let Some(dev_ids) = device_draft_ids[idx] {
            parts.push(MxArray::from_int32(&[ids[0] as i32], &[1])?);
            let dev_len = dev_ids.shape_at(0)?;
            if dev_len > 0 {
                let dev_i32 = if dev_ids.dtype()? == crate::array::DType::Int32 {
                    dev_ids.clone()
                } else {
                    dev_ids.astype(crate::array::DType::Int32)?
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

struct LaneVerify<'a>(&'a mut Inkling2Inner);

impl LaneVerify<'_> {
    fn run_packed_target_inner(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let inner = &mut *self.0;
        let tap_visits = inner
            .active_draft_tap_visits()
            .ok_or_else(missing_draft)?
            .to_vec();
        let drafting = rows
            .iter()
            .any(|(row, _)| inner.scheduled_dspark.seq_lanes.contains_key(&row.seq_id));
        if drafting && inner.scheduled_dspark.lane_decode_limit.is_none() {
            inner.scheduled_dspark.lane_decode_limit = Some(
                crate::cache_limit::coordinator().push_decode_limit(
                    crate::cache_limit::decode_cache_limit(
                        super::memory::decode_transient_bytes(
                            &inner.config,
                            INKLING2_WAVE_LANES as u32,
                        )
                        .max(64 << 20),
                    ),
                ),
            );
        }

        enum WaveOutputSlot {
            Pending,
            Owned(MxArray),
            Merged,
        }

        let mut outputs: Vec<WaveOutputSlot> =
            (0..rows.len()).map(|_| WaveOutputSlot::Pending).collect();

        // 1. Run 2..=4 lane stacked `[N * 8]` verify waves!
        for group in select_verify_wave_groups(inner, rows) {
            let n_lanes = group.len();
            let wave_has_device = group.iter().any(|&idx| device_draft_ids[idx].is_some());
            let (wave_out, wave_taps, wave_tapes) = if wave_has_device {
                let wave_ragged: Vec<PagedRaggedRow> =
                    group.iter().map(|&idx| rows[idx].0).collect();
                let wave_dev_ids = build_wave_device_ids(&group, rows, device_draft_ids)?;
                inner.paged_verify_ragged_taped_device(
                    &wave_ragged,
                    &wave_dev_ids,
                    &tap_visits,
                    greedy_argmax,
                )?
            } else {
                let wave_rows: Vec<(PagedRaggedRow, Vec<u32>)> =
                    group.iter().map(|&idx| rows[idx].clone()).collect();
                if greedy_argmax {
                    inner.paged_verify_ragged_taped_greedy(&wave_rows, &tap_visits)?
                } else {
                    inner.paged_verify_ragged_taped(&wave_rows, &tap_visits)?
                }
            };

            let d = inner.config.hidden_size as i64;
            let contiguous_group = group.windows(2).all(|w| w[1] == w[0] + 1);
            let mut row_off = 0i64;
            if greedy_argmax {
                let wave_argmax = if wave_out.dtype()? == crate::array::DType::Int32 {
                    wave_out
                } else {
                    wave_out.astype(crate::array::DType::Int32)?
                };
                for (&orig_idx, tape) in group.iter().zip(wave_tapes) {
                    let (row, ids) = &rows[orig_idx];
                    let len = ids.len() as i64;
                    let mut lane_taps = Vec::with_capacity(wave_taps.len());
                    for tap in &wave_taps {
                        lane_taps.push(tap.slice(&[row_off, 0], &[row_off + len, d])?);
                    }
                    let lane = inner
                        .scheduled_dspark
                        .seq_lanes
                        .get_mut(&row.seq_id)
                        .ok_or_else(|| missing_lane(row.seq_id))?;
                    lane.open = Some(OpenInkling2Verify {
                        tape,
                        tapped: lane_taps,
                        verify_tokens: ids.clone(),
                        lanes_in_wave: n_lanes,
                        drafted: ids.len().saturating_sub(1),
                    });
                    if !contiguous_group {
                        let lane_argmax = wave_argmax.slice(&[row_off], &[row_off + len])?;
                        outputs[orig_idx] = WaveOutputSlot::Owned(lane_argmax);
                    }
                    row_off += len;
                }
                if contiguous_group && let Some((&first, rest)) = group.split_first() {
                    outputs[first] = WaveOutputSlot::Owned(wave_argmax);
                    for &orig_idx in rest {
                        outputs[orig_idx] = WaveOutputSlot::Merged;
                    }
                }
            } else {
                let vocab = wave_out.shape()?[1];
                for (&orig_idx, tape) in group.iter().zip(wave_tapes) {
                    let (row, ids) = &rows[orig_idx];
                    let len = ids.len() as i64;
                    let mut lane_taps = Vec::with_capacity(wave_taps.len());
                    for tap in &wave_taps {
                        lane_taps.push(tap.slice(&[row_off, 0], &[row_off + len, d])?);
                    }
                    let lane = inner
                        .scheduled_dspark
                        .seq_lanes
                        .get_mut(&row.seq_id)
                        .ok_or_else(|| missing_lane(row.seq_id))?;
                    lane.open = Some(OpenInkling2Verify {
                        tape,
                        tapped: lane_taps,
                        verify_tokens: ids.clone(),
                        lanes_in_wave: n_lanes,
                        drafted: ids.len().saturating_sub(1),
                    });
                    if !contiguous_group {
                        let lane_logits = wave_out
                            .slice(&[row_off, 0], &[row_off + len, vocab])?
                            .reshape(&[len, 1, vocab])?;
                        outputs[orig_idx] = WaveOutputSlot::Owned(lane_logits);
                    }
                    row_off += len;
                }
                if contiguous_group && let Some((&first, rest)) = group.split_first() {
                    // `wave_out` is already contiguous `[sum(len_i), vocab]` in exact row order:
                    // reshape directly to `[sum(len_i), 1, vocab]` instead of slicing into `N`
                    // arrays and copying ~12-25 MB back through `MxArray::concatenate_many`.
                    let wave_3d = wave_out.reshape(&[row_off, 1, vocab])?;
                    outputs[first] = WaveOutputSlot::Owned(wave_3d);
                    for &orig_idx in rest {
                        outputs[orig_idx] = WaveOutputSlot::Merged;
                    }
                }
            }
            inner.scheduled_dspark.total_verify_waves += 1;
            inner.scheduled_dspark.multi_lane_verify_waves += 1;
            inner.scheduled_dspark.max_verify_wave_lanes =
                inner.scheduled_dspark.max_verify_wave_lanes.max(n_lanes);
        }

        // 2. Run any remaining solo speculative lane or non-speculative AR peer row
        for (idx, ((row, ids), out_slot)) in rows.iter().zip(outputs.iter_mut()).enumerate() {
            if !matches!(out_slot, WaveOutputSlot::Pending) {
                continue;
            }
            let seq_id = row.seq_id;
            let is_spec = inner.scheduled_dspark.seq_lanes.contains_key(&seq_id);
            let peer_reuse_cache = inner
                .paged
                .as_ref()
                .is_some_and(|rt| rt.seq_reuse_cache(seq_id));
            let taps_arg: &[usize] = if is_spec || (peer_reuse_cache && inner.dflash2.is_some()) {
                &tap_visits
            } else {
                &[]
            };
            let (out_raw, taps, mut tapes) = if device_draft_ids[idx].is_some() {
                let solo_dev_ids = build_wave_device_ids(&[idx], rows, device_draft_ids)?;
                inner.paged_verify_ragged_taped_device(
                    &[*row],
                    &solo_dev_ids,
                    taps_arg,
                    greedy_argmax,
                )?
            } else {
                let single = [(*row, ids.clone())];
                if greedy_argmax {
                    inner.paged_verify_ragged_taped_greedy(&single, taps_arg)?
                } else {
                    inner.paged_verify_ragged_taped(&single, taps_arg)?
                }
            };
            let tape = tapes.pop().ok_or_else(|| {
                Error::from_reason("scheduled Inkling2 verify produced no ShortConvTape")
            })?;
            let lane_out = if greedy_argmax {
                if out_raw.dtype()? == crate::array::DType::Int32 {
                    out_raw
                } else {
                    out_raw.astype(crate::array::DType::Int32)?
                }
            } else {
                let len = ids.len() as i64;
                let vocab = out_raw.shape()?[1];
                out_raw.reshape(&[len, 1, vocab])?
            };
            if is_spec {
                let lane = inner
                    .scheduled_dspark
                    .seq_lanes
                    .get_mut(&seq_id)
                    .ok_or_else(|| missing_lane(seq_id))?;
                lane.open = Some(OpenInkling2Verify {
                    tape,
                    tapped: taps,
                    verify_tokens: ids.clone(),
                    lanes_in_wave: 1,
                    drafted: ids.len().saturating_sub(1),
                });
                inner.scheduled_dspark.total_verify_waves += 1;
                inner.scheduled_dspark.max_verify_wave_lanes =
                    inner.scheduled_dspark.max_verify_wave_lanes.max(1);
            } else {
                inner
                    .scheduled_dspark
                    .peer_tapes
                    .insert(seq_id, (tape, taps));
            }
            *out_slot = WaveOutputSlot::Owned(lane_out);
        }

        let mut packed_parts: Vec<MxArray> = Vec::with_capacity(outputs.len());
        for slot in outputs {
            match slot {
                WaveOutputSlot::Owned(arr) => packed_parts.push(arr),
                WaveOutputSlot::Merged => {}
                WaveOutputSlot::Pending => {
                    return Err(Error::from_reason(
                        "scheduled Inkling2 DSpark verify left a row unrun",
                    ));
                }
            }
        }
        let packed_out = if packed_parts.len() == 1 {
            packed_parts.into_iter().next().ok_or_else(|| {
                Error::from_reason("scheduled Inkling2 DSpark verify produced empty outputs")
            })?
        } else {
            let refs: Vec<&MxArray> = packed_parts.iter().collect();
            MxArray::concatenate_many(refs, Some(0))?
        };
        Ok((packed_out, Vec::new()))
    }
}

impl ScheduledDraftVerify for LaneVerify<'_> {
    type Cache<'a>
        = CoordinatorCache<'a>
    where
        Self: 'a;

    fn verify_cache(&mut self) -> Self::Cache<'_> {
        CoordinatorCache(self.0.paged.as_mut().map(|rt| &mut rt.coordinator))
    }

    fn take_verify_batch(&mut self) -> Option<ScheduledVerifyBatch> {
        self.0.scheduled_dspark.lane_batch.take()
    }

    fn store_verify_batch(&mut self, batch: ScheduledVerifyBatch) {
        self.0.scheduled_dspark.lane_batch = Some(batch);
    }

    fn validate_draft_owner(&self, row: &ScheduledVerifyRow) -> Result<()> {
        if self.0.scheduled_dspark.open_multi_tree.is_some() {
            return Err(Error::from_reason(
                "scheduled Inkling2 verify: open multi-lane verify tree was not committed",
            ));
        }
        if !row.speculative {
            if row.tokens.len() != 1 || self.0.scheduled_dspark.seq_lanes.contains_key(&row.seq_id)
            {
                return Err(Error::from_reason(
                    "scheduled Inkling2 DSpark peer/verify row mismatch",
                ));
            }
            return Ok(());
        }
        let lane = self
            .0
            .scheduled_dspark
            .seq_lanes
            .get(&row.seq_id)
            .ok_or_else(|| missing_lane(row.seq_id))?;
        if lane.open.is_some()
            || lane.open_tree.is_some()
            || lane.ctx.committed_len() as u32 != row.first_position
        {
            return Err(Error::from_reason(format!(
                "scheduled Inkling2 lane/verify cursor mismatch for seq {}: draft={} target={}",
                row.seq_id,
                lane.ctx.committed_len(),
                row.first_position
            )));
        }
        Ok(())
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

    fn on_patch_verify_tokens(&mut self, seq_id: u32, tokens: &[u32]) -> Result<()> {
        if let Some(lane) = self.0.scheduled_dspark.seq_lanes.get_mut(&seq_id)
            && let Some(open) = lane.open.as_mut()
        {
            open.verify_tokens = tokens.to_vec();
        }
        Ok(())
    }

    fn commit_target_state(&mut self, seq: u32, keep: usize) -> Result<()> {
        if let Some((peer_tape, peer_taps)) = self.0.scheduled_dspark.peer_tapes.remove(&seq) {
            let mut committed_pos = None;
            if let Some(ref mut rt) = self.0.paged
                && let Some(conv) = rt.conv_states.get_mut(&seq)
            {
                peer_tape.commit_prefix_after_linear_forward(keep, conv)?;
                if keep > 0
                    && let Ok(committed) = rt.coordinator.request_token_count_all(seq)
                {
                    rt.record_block_boundary_conv_from_tape(seq, committed, keep, &peer_tape)?;
                    committed_pos = Some(committed);
                }
            }
            if keep > 0
                && let Some(committed) = committed_pos
            {
                let prev_pos = committed.saturating_sub(u32::try_from(keep).unwrap_or(u32::MAX));
                if !peer_taps.is_empty()
                    && self
                        .0
                        .paged
                        .as_ref()
                        .is_some_and(|rt| rt.seq_reuse_cache(seq))
                {
                    self.0.record_taps_to_draft_window_best_effort(
                        seq,
                        prev_pos,
                        &peer_taps,
                        keep,
                        "scheduled AR peer verify",
                    );
                }
                self.0
                    .maybe_capture_decode_rolling_checkpoint_best_effort(seq, prev_pos);
            }
            return Ok(());
        }
        // Split field borrows on `inner.scheduled_dspark` vs `inner.paged` to avoid
        // cloning `open.tape` (384 `MxArray` Arcs + Vec alloc) every single cycle while
        // keeping `lane.open` intact if `commit_prefix_after_linear_forward` errors and
        // triggers `abort_target_state`.
        let (is_dflash2, prev_pos) = {
            let inner = &mut *self.0;
            let lane = inner
                .scheduled_dspark
                .seq_lanes
                .get(&seq)
                .ok_or_else(|| missing_lane(seq))?;
            let is_dflash2 = matches!(lane.ctx, Inkling2DraftContext::Dflash2(_));
            let tape = &lane
                .open
                .as_ref()
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "scheduled Inkling2 DSpark commit missing ShortConvTape for seq {seq}"
                    ))
                })?
                .tape;
            let mut prev_pos = None;
            if let Some(ref mut rt) = inner.paged
                && let Some(conv) = rt.conv_states.get_mut(&seq)
            {
                tape.commit_prefix_after_linear_forward(keep, conv)?;
                if keep > 0
                    && let Ok(committed) = rt.coordinator.request_token_count_all(seq)
                {
                    rt.record_block_boundary_conv_from_tape(seq, committed, keep, tape)?;
                    prev_pos =
                        Some(committed.saturating_sub(u32::try_from(keep).unwrap_or(u32::MAX)));
                }
            }
            (is_dflash2, prev_pos)
        };
        // DSpark lanes have no DraftContextWindow, so capture their rolling checkpoint right
        // here before `settle_committed` prunes SWA. DFlash2 lanes capture right after
        // `record_fused_to_draft_window_best_effort` in `append_committed_taps*` (also before
        // `settle_committed`) so the rolling checkpoint carries its 4-bit draft window too.
        if !is_dflash2 && let Some(prev_pos) = prev_pos {
            self.0
                .maybe_capture_decode_rolling_checkpoint_best_effort(seq, prev_pos);
        }
        if keep == 0
            && let Some(lane) = self.0.scheduled_dspark.seq_lanes.get_mut(&seq)
        {
            lane.open = None;
        }
        Ok(())
    }

    fn abort_target_state(&mut self, seq: u32) {
        if let Some((peer_tape, _)) = self.0.scheduled_dspark.peer_tapes.remove(&seq) {
            if let Some(ref mut rt) = self.0.paged
                && let Some(conv) = rt.conv_states.get_mut(&seq)
            {
                let _ = peer_tape.commit_prefix(0, conv);
            }
            return;
        }
        if let Some(open) = self
            .0
            .scheduled_dspark
            .seq_lanes
            .get_mut(&seq)
            .and_then(|lane| lane.open.take())
            && let Some(ref mut rt) = self.0.paged
            && let Some(conv) = rt.conv_states.get_mut(&seq)
        {
            let _ = open.tape.commit_prefix(0, conv);
        }
    }

    fn supports_batched_append_taps(&self) -> bool {
        true
    }

    fn append_committed_taps_batch(
        &mut self,
        items: &[(u32, &[MxArray], usize)],
    ) -> Vec<Result<()>> {
        if items.len() <= 1 {
            return items
                .iter()
                .map(|&(seq, taps, keep)| self.append_committed_taps(seq, taps, keep))
                .collect();
        }
        if self.0.dflash2.is_some() {
            struct ExtractedDflash2 {
                orig_idx: usize,
                seq: u32,
                lane: Inkling2ScheduledDsparkLane,
                open: OpenInkling2Verify,
                keep: usize,
                prev_pos: u32,
            }
            let expected_taps = self
                .0
                .dflash2
                .as_ref()
                .map_or(0, |draft| draft.config.target_layers.len());
            let mut results: Vec<Option<Result<()>>> = (0..items.len()).map(|_| None).collect();
            let mut extracted: Vec<ExtractedDflash2> = Vec::with_capacity(items.len());
            let mut discarded_pre: Vec<SeqId> = Vec::new();

            for (i, &(seq, _, keep)) in items.iter().enumerate() {
                match self.0.scheduled_dspark.seq_lanes.remove(&seq) {
                    None => results[i] = Some(Err(missing_lane(seq))),
                    Some(mut lane) => {
                        if !matches!(lane.ctx, Inkling2DraftContext::Dflash2(_)) {
                            self.0.scheduled_dspark.seq_lanes.insert(seq, lane);
                            results[i] = Some(Err(Error::from_reason(
                                "scheduled Inkling2 DFlash2 batch encountered DSpark lane",
                            )));
                            continue;
                        }
                        let Some(open) = lane.open.take() else {
                            self.0.scheduled_dspark.seq_lanes.insert(seq, lane);
                            results[i] = Some(Err(Error::from_reason(format!(
                                "scheduled Inkling2 commit missing open taps for seq {seq}"
                            ))));
                            continue;
                        };
                        if keep == 0 {
                            lane.total_verifies += 1;
                            if open.lanes_in_wave >= 2 {
                                lane.multi_lane_wave_verifies += 1;
                            }
                            if open.drafted > 0 {
                                lane.adaptive_depth.observe(open.drafted, 0);
                                lane.dflash2_adaptive_depth.observe(open.drafted, 0);
                            }
                            self.0.scheduled_dspark.seq_lanes.insert(seq, lane);
                            results[i] = Some(Ok(()));
                            continue;
                        }
                        let validate_res: Result<u32> = (|| {
                            let Inkling2DraftContext::Dflash2(ref dctx) = lane.ctx else {
                                unreachable!()
                            };
                            if open.verify_tokens.len() < keep {
                                return Err(Error::from_reason(format!(
                                    "scheduled Inkling2 DFlash2 commit token provenance len {} < keep {keep}",
                                    open.verify_tokens.len()
                                )));
                            }
                            if open.tapped.len() != expected_taps || expected_taps == 0 {
                                return Err(Error::from_reason(format!(
                                    "Inkling2 DFlash2 append_taps expected {expected_taps} taps, got {}",
                                    open.tapped.len()
                                )));
                            }
                            for tap in &open.tapped {
                                let rows = tap.shape_at(0)? as usize;
                                if rows < keep {
                                    return Err(Error::from_reason(format!(
                                        "Inkling2 DFlash2 append_taps keep={keep} exceeds tap rows {rows}"
                                    )));
                                }
                            }
                            let base = dctx.cache.logical_len();
                            if usize::try_from(base).ok() != Some(dctx.cache.token_history().len())
                            {
                                return Err(Error::from_reason(format!(
                                    "DFlash2 context provenance length {} does not match logical length {base}",
                                    dctx.cache.token_history().len()
                                )));
                            }
                            let keep_i32 = i32::try_from(keep).map_err(|_| {
                                Error::from_reason(format!(
                                    "DFlash2 context append row count {keep} exceeds i32"
                                ))
                            })?;
                            base.checked_add(keep_i32).ok_or_else(|| {
                                Error::from_reason("DFlash2 context length overflow")
                            })?;
                            Ok(base as u32)
                        })();
                        match validate_res {
                            Ok(prev_pos) => extracted.push(ExtractedDflash2 {
                                orig_idx: i,
                                seq,
                                lane,
                                open,
                                keep,
                                prev_pos,
                            }),
                            Err(err) => {
                                // Target already committed `keep > 0`, so discard this lane's
                                // stale draft owner and invalidate its draft window without
                                // disturbing healthy peers.
                                self.0.dspark_turn_contexts.remove(&seq);
                                discarded_pre.push(seq);
                                results[i] = Some(Err(err));
                            }
                        }
                    }
                }
            }
            if !discarded_pre.is_empty() {
                if let Some(rt) = self.0.paged.as_mut() {
                    for seq in discarded_pre {
                        rt.invalidate_draft_window(seq);
                    }
                }
                self.0.scheduled_dspark.sync_decode_limit();
            }

            if !extracted.is_empty() {
                let mut per_extracted_res: Vec<Result<Option<MxArray>>> =
                    Vec::with_capacity(extracted.len());
                if let Some(ref draft) = self.0.dflash2 {
                    for chunk in extracted.chunks_mut(INKLING2_WAVE_LANES) {
                        if chunk.len() == 1 {
                            let e = &mut chunk[0];
                            let res = match &mut e.lane.ctx {
                                Inkling2DraftContext::Dflash2(dctx) => dctx.append_taps(
                                    draft,
                                    &e.open.tapped,
                                    &e.open.verify_tokens[..e.keep],
                                ),
                                Inkling2DraftContext::Dspark(_) => Err(Error::from_reason(
                                    "scheduled Inkling2 DFlash2 batch encountered DSpark lane",
                                )),
                            };
                            per_extracted_res.push(res);
                        } else {
                            let mut call_args: Vec<(
                                &mut Inkling2Dflash2Context,
                                &[MxArray],
                                &[u32],
                            )> = Vec::with_capacity(chunk.len());
                            for e in chunk.iter_mut() {
                                if let Inkling2DraftContext::Dflash2(dctx) = &mut e.lane.ctx {
                                    call_args.push((
                                        dctx,
                                        e.open.tapped.as_slice(),
                                        &e.open.verify_tokens[..e.keep],
                                    ));
                                }
                            }
                            let batch_results =
                                Inkling2Dflash2Context::append_taps_batched(draft, &mut call_args);
                            per_extracted_res.extend(batch_results);
                        }
                    }
                } else {
                    for _ in 0..extracted.len() {
                        per_extracted_res.push(Err(missing_draft()));
                    }
                }

                let mut captured_lanes: Vec<(SeqId, u32, Option<MxArray>)> =
                    Vec::with_capacity(extracted.len());
                let mut discarded_seqs: Vec<SeqId> = Vec::new();
                for (mut e, res) in extracted.into_iter().zip(per_extracted_res) {
                    match res {
                        Ok(fused_opt) => {
                            e.lane.total_verifies += 1;
                            e.lane.last_full_accept = false;
                            e.lane.tree_decode_ahead = None;
                            if e.open.lanes_in_wave >= 2 {
                                e.lane.multi_lane_wave_verifies += 1;
                            }
                            if e.open.drafted > 0 {
                                let acc = e.keep.saturating_sub(1);
                                e.lane.adaptive_depth.observe(e.open.drafted, acc);
                                e.lane.dflash2_adaptive_depth.observe(e.open.drafted, acc);
                            }
                            // Feed committed accepted tokens on 1D fallback commits into SAM so
                            // `L=2 -> L=1` VerifyTree transitions stay O(1) synced!
                            if e.lane.tree_policy.lookup_enabled
                                && e.keep > 0
                                && let Inkling2DraftContext::Dflash2(dctx) = &mut e.lane.ctx
                                && e.lane.lookup_synced_len == Some(e.prev_pos as usize + 1)
                                && dctx.lookup.total_len() == e.prev_pos as usize + 1
                                && dctx.lookup.tokens().last().copied()
                                    == e.open.verify_tokens.first().copied()
                            {
                                if e.keep > 1 {
                                    dctx.observe_tokens(&e.open.verify_tokens[1..e.keep]);
                                }
                                e.lane.lookup_synced_len = Some(dctx.lookup.total_len());
                                e.lane.lookup_tail_len = e.keep.max(1);
                            } else {
                                e.lane.lookup_synced_len = None;
                            }
                            self.0.scheduled_dspark.seq_lanes.insert(e.seq, e.lane);
                            results[e.orig_idx] = Some(Ok(()));
                            captured_lanes.push((e.seq, e.prev_pos, fused_opt));
                        }
                        Err(err) => {
                            // Discard any partially-advanced draft owner for the failing lane
                            // without disturbing healthy peer lanes in the wave.
                            self.0.dspark_turn_contexts.remove(&e.seq);
                            discarded_seqs.push(e.seq);
                            results[e.orig_idx] = Some(Err(err));
                        }
                    }
                }
                if !discarded_seqs.is_empty() {
                    if let Some(rt) = self.0.paged.as_mut() {
                        for seq in discarded_seqs {
                            rt.invalidate_draft_window(seq);
                        }
                    }
                    self.0.scheduled_dspark.sync_decode_limit();
                }

                for (seq, prev_pos, fused_opt) in captured_lanes {
                    if let Some(fused_kept) = fused_opt
                        && self
                            .0
                            .paged
                            .as_ref()
                            .is_some_and(|rt| rt.seq_reuse_cache(seq))
                    {
                        self.0
                            .record_fused_to_draft_window_best_effort(seq, prev_pos, &fused_kept);
                    }
                    self.0
                        .maybe_capture_decode_rolling_checkpoint_best_effort(seq, prev_pos);
                }
            }

            return results
                .into_iter()
                .map(|opt| {
                    opt.unwrap_or_else(|| {
                        Err(Error::from_reason(
                            "scheduled Inkling2 DFlash2 append missing slot",
                        ))
                    })
                })
                .collect();
        }
        let Some(ref draft) = self.0.dspark else {
            return items.iter().map(|_| Err(missing_draft())).collect();
        };

        // Extract each lane's owned `Inkling2DsparkContext` & `OpenInkling2Verify` so we can pass
        // disjoint `&mut Inkling2DsparkContext` refs to `append_taps_batched` without borrow conflict.
        struct Extracted {
            orig_idx: usize,
            seq: u32,
            lane: Inkling2ScheduledDsparkLane,
            open: OpenInkling2Verify,
            keep: usize,
        }
        let mut results: Vec<Option<Result<()>>> = (0..items.len()).map(|_| None).collect();
        let mut extracted: Vec<Extracted> = Vec::with_capacity(items.len());
        for (i, &(seq, _, keep)) in items.iter().enumerate() {
            match self.0.scheduled_dspark.seq_lanes.remove(&seq) {
                None => results[i] = Some(Err(missing_lane(seq))),
                Some(mut lane) => {
                    if !matches!(lane.ctx, Inkling2DraftContext::Dspark(_)) {
                        self.0.scheduled_dspark.seq_lanes.insert(seq, lane);
                        results[i] = Some(Err(Error::from_reason(
                            "scheduled Inkling2 DSpark batch encountered DFlash2 lane",
                        )));
                        continue;
                    }
                    match lane.open.take() {
                        None => {
                            self.0.scheduled_dspark.seq_lanes.insert(seq, lane);
                            results[i] = Some(Err(Error::from_reason(format!(
                                "scheduled Inkling2 DSpark commit missing open taps for seq {seq}"
                            ))));
                        }
                        Some(open) => extracted.push(Extracted {
                            orig_idx: i,
                            seq,
                            lane,
                            open,
                            keep,
                        }),
                    }
                }
            }
        }

        if !extracted.is_empty() {
            let batch_res = {
                let mut call_args: Vec<(&mut Inkling2DsparkContext, &[MxArray], usize)> =
                    Vec::with_capacity(extracted.len());
                for e in &mut extracted {
                    if let Inkling2DraftContext::Dspark(dctx) = &mut e.lane.ctx {
                        call_args.push((dctx, e.open.tapped.as_slice(), e.keep));
                    }
                }
                Inkling2DsparkContext::append_taps_batched(draft, &mut call_args)
            };
            match batch_res {
                Ok(()) => {
                    for mut e in extracted {
                        e.lane.total_verifies += 1;
                        if e.open.lanes_in_wave >= 2 {
                            e.lane.multi_lane_wave_verifies += 1;
                        }
                        if e.open.drafted > 0 {
                            e.lane
                                .adaptive_depth
                                .observe(e.open.drafted, e.keep.saturating_sub(1));
                        }
                        self.0.scheduled_dspark.seq_lanes.insert(e.seq, e.lane);
                        results[e.orig_idx] = Some(Ok(()));
                    }
                }
                Err(err) => {
                    for e in extracted {
                        self.0.scheduled_dspark.seq_lanes.insert(e.seq, e.lane);
                        results[e.orig_idx] = Some(Err(Error::from_reason(err.reason.clone())));
                    }
                }
            }
        }

        results
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "scheduled Inkling2 DSpark append missing slot",
                    ))
                })
            })
            .collect()
    }

    fn append_committed_taps(&mut self, seq: u32, _taps: &[MxArray], keep: usize) -> Result<()> {
        let mut lane = self
            .0
            .scheduled_dspark
            .seq_lanes
            .remove(&seq)
            .ok_or_else(|| missing_lane(seq))?;
        let Some(open) = lane.open.take() else {
            self.0.scheduled_dspark.seq_lanes.insert(seq, lane);
            return Err(Error::from_reason(format!(
                "scheduled Inkling2 commit missing open taps for seq {seq}"
            )));
        };
        let prev_pos = lane.ctx.committed_len() as u32;
        let is_dflash2 = matches!(lane.ctx, Inkling2DraftContext::Dflash2(_));
        let fused_res: Result<Option<MxArray>> = match &mut lane.ctx {
            Inkling2DraftContext::Dspark(dctx) => match self.0.dspark.as_ref() {
                Some(draft) => dctx.append_taps(draft, &open.tapped, keep).map(|()| None),
                None => Err(missing_draft()),
            },
            Inkling2DraftContext::Dflash2(dctx) => match self.0.dflash2.as_ref() {
                Some(draft) => {
                    if open.verify_tokens.len() < keep {
                        Err(Error::from_reason(format!(
                            "scheduled Inkling2 DFlash2 commit token provenance len {} < keep {keep}",
                            open.verify_tokens.len()
                        )))
                    } else {
                        dctx.append_taps(draft, &open.tapped, &open.verify_tokens[..keep])
                    }
                }
                None => Err(missing_draft()),
            },
        };
        let fused_kept = match fused_res {
            Ok(fused) => {
                lane.total_verifies += 1;
                lane.last_full_accept = false;
                lane.tree_decode_ahead = None;
                if open.lanes_in_wave >= 2 {
                    lane.multi_lane_wave_verifies += 1;
                }
                if open.drafted > 0 {
                    let acc = keep.saturating_sub(1);
                    lane.adaptive_depth.observe(open.drafted, acc);
                    if is_dflash2 {
                        lane.dflash2_adaptive_depth.observe(open.drafted, acc);
                    }
                }
                if is_dflash2
                    && lane.tree_policy.lookup_enabled
                    && keep > 0
                    && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
                    && lane.lookup_synced_len == Some(prev_pos as usize + 1)
                    && dctx.lookup.total_len() == prev_pos as usize + 1
                    && dctx.lookup.tokens().last().copied() == open.verify_tokens.first().copied()
                {
                    if keep > 1 {
                        dctx.observe_tokens(&open.verify_tokens[1..keep]);
                    }
                    lane.lookup_synced_len = Some(dctx.lookup.total_len());
                    lane.lookup_tail_len = keep.max(1);
                } else {
                    lane.lookup_synced_len = None;
                }
                self.0.scheduled_dspark.seq_lanes.insert(seq, lane);
                fused
            }
            Err(err) => {
                self.0.dspark_turn_contexts.remove(&seq);
                if keep > 0
                    && let Some(rt) = self.0.paged.as_mut()
                {
                    rt.invalidate_draft_window(seq);
                }
                self.0.scheduled_dspark.sync_decode_limit();
                return Err(err);
            }
        };
        if let Some(fused_kept) = fused_kept
            && self
                .0
                .paged
                .as_ref()
                .is_some_and(|rt| rt.seq_reuse_cache(seq))
        {
            self.0
                .record_fused_to_draft_window_best_effort(seq, prev_pos, &fused_kept);
        }
        if is_dflash2 && keep > 0 {
            self.0
                .maybe_capture_decode_rolling_checkpoint_best_effort(seq, prev_pos);
        }
        Ok(())
    }

    fn discard_draft_owner(&mut self, seq: u32) {
        if self
            .0
            .scheduled_dspark
            .open_multi_tree
            .as_ref()
            .is_some_and(|w| w.lanes.contains_key(&seq))
        {
            self.0
                .abort_scheduled_multi_lane_verify_tree_dflash2(&[seq]);
        }
        self.0.abort_scheduled_solo_verify_tree_dflash2(seq);
        self.0.scheduled_dspark.seq_lanes.remove(&seq);
        self.0.scheduled_dspark.peer_tapes.remove(&seq);
        self.0.scheduled_dspark.sync_decode_limit();
    }
}

#[cfg(test)]
mod track_c_tests {
    use super::*;
    use crate::models::inkling2::dflash2::{
        Inkling2Dflash2Context, TOOL_SAM_COMPACT_THRESHOLD, TOOL_SAM_MAX_TOKENS, TOOL_SAM_SENTINEL,
        json_escape_inner, strip_line_number_prefixes,
    };
    use crate::models::qwen3_5::dflash2::tiny_dflash2_config;
    use crate::tools::inkling::{
        CONTENT_INVOKE_TOOL_JSON_ID, CONTENT_MODEL_END_SAMPLING_ID, CONTENT_TEXT_ID,
        END_MESSAGE_ID, MESSAGE_MODEL_ID, MESSAGE_TOOL_ID,
    };

    #[test]
    fn wave_cost_model_prior_concave_unique_experts_and_ols_bounds() {
        let mut model = Inkling2WaveCostModel::new_cuda();
        // Concave unique-expert prior U(M, 128, 8) is strictly increasing with diminishing slope.
        let u1 = inkling2_expected_unique_experts(1);
        let u8 = inkling2_expected_unique_experts(8);
        let u16 = inkling2_expected_unique_experts(16);
        assert!((u1 - 8.0).abs() < 1e-9);
        assert!(u8 > u1 && u16 > u8);
        assert!((u16 - u8) < (u8 - u1) * 8.0 / 7.0);

        // One-shot `cell_count == 0` cold-spike guard ignores a single cold CUDA Graph capture
        // spike without seeding the cell, while allowing a second genuine slow sample through.
        let ctx = 4096;
        let prior_1_8 = inkling2_prior_verify_ms(1, 8, true);
        model.observe_verify_ctx(1, 8, prior_1_8 * 3.0, ctx);
        assert_eq!(
            model.obs_count_for_ctx(1, 8, ctx),
            0,
            "first cold spike at cell_count==0 must be ignored"
        );
        model.observe_verify_ctx(1, 8, prior_1_8 * 3.0, ctx);
        assert_eq!(
            model.obs_count_for_ctx(1, 8, ctx),
            1,
            "second sustained slow sample must be admitted"
        );

        // >= 35% shift reset preserves the triggering sample as fresh count == 1.
        let mut shift_model = Inkling2WaveCostModel::new_cuda();
        for _ in 0..3 {
            shift_model.observe_verify_ctx(2, 8, 50.0, ctx);
            shift_model.observe_verify_ctx(2, 16, 66.0, ctx);
        }
        assert_eq!(shift_model.obs_count_for_ctx(2, 8, ctx), 3);
        assert_eq!(shift_model.obs_count_for_ctx(2, 16, ctx), 3);
        // Trigger a +40% shift at T=8 (50ms -> 70ms): wipes stale sibling T=16 and keeps 70ms!
        shift_model.observe_verify_ctx(2, 8, 70.0, ctx);
        assert_eq!(shift_model.obs_count_for_ctx(2, 16, ctx), 0);
        assert_eq!(shift_model.obs_count_for_ctx(2, 8, ctx), 1);
        assert!((shift_model.verify_cost_for_ctx(2, 8, ctx) - 70.0).abs() < 1e-6);

        // Joint ragged allocation favors hot lane over cold lane while respecting total <= 32.
        let hot = [0.95f32; 15];
        let cold = [0.10f32; 15];
        let alloc = model.choose_joint_tree_allocation(
            &[hot.as_slice(), cold.as_slice(), &[]],
            32,
            ctx,
            false,
        );
        assert_eq!(alloc.lane_nodes.len(), 3);
        assert_eq!(alloc.lane_nodes[2], 1, "AR peer must remain pinned at 1");
        assert!(alloc.lane_nodes[0] > alloc.lane_nodes[1]);
        assert!(alloc.total_rows <= 32);
    }

    #[test]
    fn wave_cost_model_staleness_decay_and_six_ctx_buckets() {
        assert_eq!(inkling2_wave_ctx_bucket(512), 0);
        assert_eq!(inkling2_wave_ctx_bucket(4_096), 1);
        assert_eq!(inkling2_wave_ctx_bucket(32_768), 2);
        assert_eq!(inkling2_wave_ctx_bucket(80_000), 3);
        assert_eq!(inkling2_wave_ctx_bucket(110_000), 4);
        assert_eq!(inkling2_wave_ctx_bucket(160_000), 5);
        assert!((inkling2_staleness_factor(24, 0) - 1.0).abs() < 1e-9);
        let decayed = inkling2_staleness_factor(24 + 32, 0);
        assert!((decayed - 0.5).abs() < 1e-6);
        assert!(inkling2_staleness_factor(10_000, 0) >= INKLING2_COST_STALENESS_MIN_WEIGHT);
    }

    #[test]
    fn plan_solo_chain32_gates_and_tool_sam_sentinel_truncation() {
        // Build a primary SAM with a 64-token repeated suffix followed by 24 continuations.
        let mut primary = LookupIndex::new();
        let prefix: Vec<u32> = (100..164).collect();
        let cont: Vec<u32> = (200..224).collect();
        primary.append(&prefix);
        primary.append(&cont);
        primary.append(&prefix);

        let anchor = *prefix.last().unwrap();
        // Gate off when prev_full_accept == false or fixed_rows is Some.
        assert!(
            plan_solo_chain32(
                true,
                true,
                None,
                false,
                &primary,
                None,
                anchor,
                32,
                31,
                1024,
                1000,
                &[],
            )
            .is_none()
        );
        assert!(
            plan_solo_chain32(
                true,
                true,
                Some(12),
                true,
                &primary,
                None,
                anchor,
                32,
                31,
                1024,
                1000,
                &[],
            )
            .is_none()
        );

        // Triggers cleanly with T = 1 + 24 = 25 tokens when all 3 conditions hold.
        let (mlen, chain) = plan_solo_chain32(
            true,
            true,
            None,
            true,
            &primary,
            None,
            anchor,
            32,
            31,
            1024,
            1000,
            &[],
        )
        .expect("Chain-32 should trigger");
        assert_eq!(mlen, 64);
        assert_eq!(chain.len(), 32);
        assert_eq!(chain[0], anchor);
        assert_eq!(&chain[1..25], &cont[..]);

        // Stop token at index 18 truncates chain to 1 + 18 = 19 (>= 17).
        let (_, chain_stop) = plan_solo_chain32(
            true,
            true,
            None,
            true,
            &primary,
            None,
            anchor,
            32,
            31,
            1024,
            1000,
            &[cont[18]],
        )
        .expect("Chain-32 should truncate cleanly at stop token");
        assert_eq!(chain_stop.len(), 19);

        // Tool SAM with strictly longer match truncates at TOOL_SAM_SENTINEL.
        let mut short_primary = LookupIndex::new();
        short_primary.append(&prefix[56..64]);
        short_primary.append(&cont[..4]);
        short_primary.append(&prefix[56..64]);

        let mut tool_sam = LookupIndex::new();
        tool_sam.append(&prefix);
        let mut tool_cont: Vec<u32> = (300..318).collect();
        tool_cont.push(TOOL_SAM_SENTINEL);
        tool_cont.extend(400..410);
        tool_sam.append(&tool_cont);
        tool_sam.append(&prefix);

        let (tmlen, tchain) = plan_solo_chain32(
            true,
            true,
            None,
            true,
            &short_primary,
            Some(&tool_sam),
            anchor,
            32,
            31,
            1024,
            1000,
            &[],
        )
        .expect("tool_sam should win Chain-32 and truncate at sentinel");
        assert_eq!(tmlen, 64);
        assert_eq!(tchain.len(), 1 + 18);
        assert!(!tchain.contains(&TOOL_SAM_SENTINEL));
    }

    #[test]
    fn tool_sam_line_number_stripping_json_escape_and_lookup() {
        // Fewer than 3 numbered lines -> must NOT strip.
        let two_lines = "1\talpha\n2\tbeta";
        let (out2, stripped2) = strip_line_number_prefixes(two_lines);
        assert!(!stripped2);
        assert_eq!(out2, two_lines);

        // 3+ numbered lines across all 4 delimiters (\t, ": ", "| ", "→") -> strip!
        let numbered = "  1\tfn a() {\n  2: let x = \"hi\";\n  3| return x;\n  4→}";
        let (stripped, was_stripped) = strip_line_number_prefixes(numbered);
        assert!(was_stripped);
        assert_eq!(stripped, "fn a() {\nlet x = \"hi\";\nreturn x;\n}");

        let escaped = json_escape_inner(&stripped).expect("json_escape_inner");
        assert_eq!(escaped, "fn a() {\\nlet x = \\\"hi\\\";\\nreturn x;\\n}");

        // End-to-end `Inkling2Dflash2Context::sync_tool_sam` with a round-trip Fuse char tokenizer:
        let mut vocab = serde_json::Map::new();
        for (i, ch) in (32u8..=126u8).enumerate() {
            vocab.insert((ch as char).to_string(), serde_json::json!(i));
        }
        vocab.insert("\n".to_string(), serde_json::json!(95));
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": { "Regex": "[\\s\\S]" },
                "behavior": "Isolated",
                "invert": false
            },
            "post_processor": null,
            "decoder": { "type": "Fuse" },
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "?"
            }
        });
        let added: Vec<mlx_tokenizer::AddedToken> = crate::tools::inkling::INKLING2_CONTROL_TOKENS
            .iter()
            .map(|&s| mlx_tokenizer::AddedToken::from(s, true))
            .collect();
        let tok_inner = mlx_tokenizer::TokenizerSpec::from_bytes(tok_json.to_string())
            .expect("parse char tokenizer")
            .added_tokens(added)
            .build()
            .expect("build char tokenizer");
        let tok = crate::tokenizer::Qwen3Tokenizer::from_tokenizer(tok_inner, None)
            .expect("wrap Qwen3Tokenizer");
        let cfg = tiny_dflash2_config();
        let mut dctx = Inkling2Dflash2Context::new(&cfg);

        // Synthetic tokenizer maps printable ASCII (32..=126) + `\n` + Inkling2 control tokens.
        let payload_text = "1: alpha = \"one\"\n2: beta = \"two\"\n3: gamma = \"three\"";
        let payload_ids = tok.encode_ordinary_sync(payload_text).unwrap();
        let mut history = vec![MESSAGE_TOOL_ID, CONTENT_TEXT_ID];
        history.extend_from_slice(&payload_ids);
        history.push(END_MESSAGE_ID);
        history.push(MESSAGE_MODEL_ID);
        history.push(CONTENT_INVOKE_TOOL_JSON_ID);

        // Model starts emitting JSON-escaped stripped payload inside tool args:
        let json_prefix = "alpha = \\\"one\\\"\\nbeta = ";
        let json_prefix_ids = tok.encode_ordinary_sync(json_prefix).unwrap();
        history.extend_from_slice(&json_prefix_ids);

        dctx.lookup.sync_history(&history);
        dctx.sync_tool_sam(&history, Some(&tok));
        assert!(dctx.in_tool_json);
        assert!(!dctx.tool_sam.is_empty());
        assert!(dctx.tool_sam.len() <= TOOL_SAM_COMPACT_THRESHOLD);

        let query = dctx.prepare_lookup(true, 15);
        assert!(
            query.match_len >= json_prefix_ids.len(),
            "tool_sam should match JSON-escaped stripped payload (got match_len={})",
            query.match_len
        );
        assert!(!query.proposals.is_empty());
        assert!(!query.proposals.contains(&TOOL_SAM_SENTINEL));
        let proposed_text = tok.decode_sync(&query.proposals, true).unwrap();
        assert!(
            proposed_text.starts_with("\\\"two\\\"\\ngamma"),
            "expected JSON-escaped continuation, got {proposed_text:?}"
        );

        // Closing marker clears `in_tool_json`, and `reset_lookup_for_turn()` clears `tool_sam`.
        dctx.observe_tokens(&[CONTENT_MODEL_END_SAMPLING_ID]);
        assert!(!dctx.in_tool_json);
        dctx.reset_lookup_for_turn();
        assert!(dctx.tool_sam.is_empty());
        assert_eq!(dctx.last_scanned_tool_end, 0);
    }

    #[test]
    fn tool_sam_hysteresis_avoids_per_step_compaction_past_max_tokens() {
        let cfg = tiny_dflash2_config();
        let mut dctx = Inkling2Dflash2Context::new(&cfg);

        // Seed `tool_sam` right at `TOOL_SAM_MAX_TOKENS` (32,768).
        let seed: Vec<u32> = (0..TOOL_SAM_MAX_TOKENS as u32)
            .map(|i| 100 + (i % 1024))
            .collect();
        dctx.tool_sam.append(&seed);
        assert_eq!(dctx.tool_sam.len(), TOOL_SAM_MAX_TOKENS);

        // Appending 100 small decode chunks past `TOOL_SAM_MAX_TOKENS` must grow
        // monotonically without triggering compaction until `TOOL_SAM_COMPACT_THRESHOLD`.
        let chunk_len = 16usize;
        for step in 0..100u32 {
            let base = 10_000 + step * chunk_len as u32;
            let chunk: Vec<u32> = (0..chunk_len as u32).map(|k| base + k).collect();
            dctx.observe_tokens(&chunk);
            assert_eq!(
                dctx.tool_sam.len(),
                TOOL_SAM_MAX_TOKENS + (step as usize + 1) * chunk_len,
                "step {step} should append without compacting below TOOL_SAM_COMPACT_THRESHOLD"
            );
        }

        // Fill right up to `TOOL_SAM_COMPACT_THRESHOLD` — still no compaction.
        let to_threshold = TOOL_SAM_COMPACT_THRESHOLD - dctx.tool_sam.len();
        let filler: Vec<u32> = (0..to_threshold as u32)
            .map(|k| 50_000 + (k % 4096))
            .collect();
        dctx.observe_tokens(&filler);
        assert_eq!(dctx.tool_sam.len(), TOOL_SAM_COMPACT_THRESHOLD);

        // One more chunk crosses `TOOL_SAM_COMPACT_THRESHOLD` and compacts back to
        // `TOOL_SAM_MAX_TOKENS`, preserving the exact trailing tokens.
        let trigger: Vec<u32> = (90_000..90_008).collect();
        dctx.observe_tokens(&trigger);
        assert_eq!(dctx.tool_sam.len(), TOOL_SAM_MAX_TOKENS);
        assert_eq!(
            &dctx.tool_sam.tokens()[TOOL_SAM_MAX_TOKENS - trigger.len()..],
            trigger.as_slice()
        );
    }
}
