//! Exact `temp > 0` multi-child `VerifyTree` + SAM prompt lookup + calibrated
//! M5 Max MoE cost curve for Inkling-2-Mini DFlash2 speculative decoding.
//!
//! Follows Splash v1.7.0 (`runtime/metal/kernels/decode/sampling.metal:751-825,
//! 1615-1817`, Apache-2.0):
//! - Step 1 (deterministic, zero RNG): selects the throughput-optimal tree size
//!   `T*` via the context-aware MoE step-cost curve
//!   `Cost(T) = (14.0 + 0.09 * ctx_k) + 2.3 * T` over deterministic temperature-
//!   scaled lattice estimates and SAM lookup acceptance priors. Because `T*`
//!   does not depend on any RNG draw, no node is ever retroactively truncated
//!   based on its own children's draws.
//! - Step 2 (unbiased multi-child growth): grows a best-first tree up to `T*`
//!   nodes by drawing up to 4 candidate children sequentially without
//!   replacement from each expanded node's temperature-scaled draft distribution
//!   `q_T`, alongside the SAM lookup chain. Every expanded node retains all of
//!   its drawn children for GPU recursive rejection sampling without
//!   replacement, guaranteeing exact target-distribution preservation to
//!   floating-point precision.
//! - Step 3 (GPU rejection sampling + exact tree walk): evaluates `[T]` drawn
//!   token IDs (`<= 64` bytes GPU->CPU) via `dflash2_rows_tree_select`
//!   (`top_k in 1..=256`) or `dflash2_rows_tree_finalize` (`top_k == 0`), walks
//!   root `0` matching any child (draft-drawn or SAM-only residual hit), and
//!   updates `VerifyBudget` and `LookupAcceptance` in sampled mode (`true`).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use napi::bindgen_prelude::{Error, Result};
use rand::RngExt;

use crate::array::{DType, MxArray, PackedU32Builder};
use crate::engine::params::ChatParams;
use crate::models::qwen3_5::verify_tree::{
    DraftLattice, LookupAcceptance, LookupAgreement, LookupIndex, MAX_LOOKUP_CHAIN, MAX_TREE_NODES,
    TreeCostModel, TreeWalkResult, VerifyBudget, VerifyTree, cuda::TreeLookupQuery,
};
use crate::sampling::{SamplingConfig, default_filter_order, is_greedy_temperature};

/// Maximum drawn children tested per tree node (matches `DFLASH2_ROWS_TREE_CHILDREN`).
pub const SAMPLED_TREE_MAX_CHILDREN: usize = 4;
/// Sentinel in `child_draws` marking no further drawn draft child at a node.
pub const SAMPLED_TREE_NO_DRAW: i32 = -1;
/// Maximum `top_k` supported by `dflash2_rows_tree_select` (`DFLASH2_ROWS_MAX_TOP_K`).
pub const SAMPLED_TREE_MAX_TOP_K: i32 = 256;
/// Maximum candidate width (`DFLASH2_ROWS_MAX_CANDIDATES`).
pub const SAMPLED_TREE_MAX_CANDIDATES: usize = 64;
/// Maximum total rows across a batched multi-lane dispatch (`kMaximumRows`).
pub const SAMPLED_TREE_MAX_BATCH_ROWS: usize = 64;
/// Maximum vocabulary size supported by `dflash2_rows_tree_*`.
const SAMPLED_TREE_MAX_VOCAB: i64 = 1 << 24;

/// Calibrated Inkling-2-Mini M5 Max MoE verify-tree step-cost parameters:
/// measured `M=1: 15.4 ms`, `M=8: 31.8 ms`, `M=16: 50.2 ms` (`slope ≈ 2.3 ms`,
/// `base ≈ 14.0 ms + 0.09 ms / 1k ctx`), allowing compact `4..6`-node trees on
/// uncertain cycles and `8..12..16`-node bushy/SAM trees when branching or
/// prompt lookup pays off.
pub const INKLING2_CALIBRATED_COST_BASE_MS: f64 = 14.0;
pub const INKLING2_CALIBRATED_COST_SLOPE_MS: f64 = 2.3;
pub const INKLING2_CALIBRATED_COST_CTX_MS_PER_1K: f64 = 0.09;
pub const INKLING2_CALIBRATED_MIN_NODES: usize = 4;

/// Calibrated Inkling-2-Mini CUDA (RTX Spark) MoE verify-tree step-cost parameters:
/// matches `inkling2::cuda_spec::INKLING2_TREE_COST_DEFAULT` (`base = 36.0 ms + 0.09 ms/1k ctx`,
/// `slope = 1.41 ms/node`, `min_nodes = 4`, `bucketed = true` -> canonical CUDA Graph buckets
/// `[4, 6, 8, 12, 16]`).
pub const INKLING2_CUDA_CALIBRATED_COST_BASE_MS: f64 = 36.0;
pub const INKLING2_CUDA_CALIBRATED_COST_SLOPE_MS: f64 = 1.41;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Test-only thread-local override for `MLX_INKLING2_SAMPLED_TREE` so
    /// parallel unit tests never race on process-global environment variables.
    pub static TEST_SAMPLED_TREE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Batched multi-lane `submit_sampled_tree_rows_batched` dispatches on this thread.
    #[doc(hidden)]
    pub static TEST_SAMPLED_TREE_BATCHED_DISPATCHES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// Batched multi-lane `submit_sampled_tree_rows_batched` attempts that reached
    /// post-draw submission on this thread (incremented even when fault-injected).
    #[doc(hidden)]
    pub static TEST_SAMPLED_TREE_BATCHED_POST_DRAW_ATTEMPTS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// One-shot test hook: fail the next `submit_sampled_tree_rows_batched` call
    /// AFTER `draw_lane_uniforms` completes and BEFORE `dispatch_sampled_tree_rows_packed`.
    #[doc(hidden)]
    pub static TEST_FAIL_NEXT_SAMPLED_TREE_BATCHED_SUBMIT: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Arm a one-shot fault injection that fails the next
/// [`submit_sampled_tree_rows_batched`] call right AFTER `draw_lane_uniforms`
/// finishes and right BEFORE `dispatch_sampled_tree_rows_packed` (simulating a
/// packed-buffer or native kernel refusal after per-lane RNG draws).
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn with_fail_next_sampled_tree_batched_submit<T>(f: impl FnOnce() -> T) -> T {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_FAIL_NEXT_SAMPLED_TREE_BATCHED_SUBMIT.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_FAIL_NEXT_SAMPLED_TREE_BATCHED_SUBMIT.with(|c| c.replace(true));
    let _guard = Guard(prev);
    f()
}

/// Whether `MLX_INKLING2_SAMPLED_TREE` allows exact sampled multi-child verify
/// trees (defaults to `true`; `"0" | "false" | "off"` disables for A/B testing).
pub fn sampled_tree_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = TEST_SAMPLED_TREE_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    {
        !matches!(
            std::env::var("MLX_INKLING2_SAMPLED_TREE")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF")
        )
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| {
            !matches!(
                std::env::var("MLX_INKLING2_SAMPLED_TREE")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            )
        })
    }
}

/// Whether the GPU multi-child tree rejection sampling kernels launch on this GPU.
#[inline]
pub fn sampled_tree_kernel_supported() -> bool {
    unsafe { mlx_sys::mlx_dflash2_sampled_tree_supported() }
}

/// Whether the zero-DRAM sparse multi-child tree rejection sampling kernel
/// (`dflash2_rows_tree_select_sparse`) launches on this GPU.
#[inline]
pub fn sampled_tree_sparse_kernel_supported() -> bool {
    unsafe { mlx_sys::mlx_dflash2_sampled_tree_sparse_supported() }
}

/// Whether exact sampled multi-child VerifyTree is enabled and supported on this GPU.
#[inline]
pub fn sampled_tree_active() -> bool {
    sampled_tree_enabled() && sampled_tree_kernel_supported()
}

/// Whether a turn's `ChatParams` can run on the exact sampled multi-child VerifyTree lane:
/// active GPU kernels, non-greedy finite temperature, neutral penalties, `top_k in 0..=256`,
/// and mlx-node's default filter order.
pub fn sampled_tree_params_supported(params: &ChatParams) -> bool {
    if !sampled_tree_active() {
        return false;
    }
    if params.repetition_penalty != 1.0
        || params.presence_penalty != 0.0
        || params.frequency_penalty != 0.0
    {
        return false;
    }
    let cfg = params.sampling_config.unwrap_or_default();
    let temperature = cfg.temperature.unwrap_or(1.0);
    temperature.is_finite()
        && !is_greedy_temperature(temperature)
        && (0..=SAMPLED_TREE_MAX_TOP_K).contains(&cfg.top_k.unwrap_or(0))
        && default_filter_order()
}

/// Turn-entry snapshot of explicit MoE cost-curve environment overrides
/// (`MLX_INKLING2_TREE_COST_BASE`, `MLX_INKLING2_TREE_COST_SLOPE`,
/// `MLX_INKLING2_TREE_MIN_NODES`), avoiding per-cycle `getenv` syscalls while
/// replacing `dflash2.rs`'s legacy flat default with the real M5 Max curve.
#[derive(Clone, Copy, Debug, Default)]
pub struct Inkling2CostCurveOverrides {
    pub custom_base_ms: Option<f64>,
    pub custom_slope_ms: Option<f64>,
    pub custom_min_nodes: Option<usize>,
}

impl Inkling2CostCurveOverrides {
    pub fn from_env() -> Self {
        let custom_base_ms = std::env::var("MLX_INKLING2_TREE_COST_BASE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let custom_slope_ms = std::env::var("MLX_INKLING2_TREE_COST_SLOPE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0);
        let custom_min_nodes = std::env::var("MLX_INKLING2_TREE_MIN_NODES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        Self {
            custom_base_ms,
            custom_slope_ms,
            custom_min_nodes,
        }
    }

    /// Context-aware calibrated backend MoE [`TreeCostModel`] at `anchor_pos`.
    /// - Metal (M5 Max): `base = 14.0 + 0.09 * ctx_k`, `slope = 2.3`, `bucketed = false`.
    /// - CUDA (RTX Spark): `base = 36.0 + 0.09 * ctx_k`, `slope = 1.41`, `bucketed = true`
    ///   (canonical CUDA Graph buckets `[4, 6, 8, 12, 16]`).
    pub fn calibrated_cost_model_for_backend(
        &self,
        anchor_pos: u32,
        max_tree_rows: usize,
        is_cuda: bool,
    ) -> TreeCostModel {
        let ctx_k = f64::from(anchor_pos) / 1000.0;
        let (default_base_ms, default_slope_ms, bucketed) = if is_cuda {
            (
                INKLING2_CUDA_CALIBRATED_COST_BASE_MS,
                INKLING2_CUDA_CALIBRATED_COST_SLOPE_MS,
                true,
            )
        } else {
            (
                INKLING2_CALIBRATED_COST_BASE_MS,
                INKLING2_CALIBRATED_COST_SLOPE_MS,
                false,
            )
        };
        let base_ms = self.custom_base_ms.unwrap_or(default_base_ms)
            + INKLING2_CALIBRATED_COST_CTX_MS_PER_1K * ctx_k;
        let slope_ms = self.custom_slope_ms.unwrap_or(default_slope_ms);
        let min_nodes = self
            .custom_min_nodes
            .unwrap_or(INKLING2_CALIBRATED_MIN_NODES)
            .clamp(1, max_tree_rows.max(1));
        TreeCostModel {
            base_ms,
            slope_ms,
            min_nodes,
            bucketed,
        }
    }

    /// Context-aware calibrated MoE [`TreeCostModel`] at `anchor_pos` for the active backend.
    pub fn calibrated_cost_model(&self, anchor_pos: u32, max_tree_rows: usize) -> TreeCostModel {
        let is_cuda =
            crate::accelerator::cuda_ops_available() && !crate::accelerator::host_has_metal();
        self.calibrated_cost_model_for_backend(anchor_pos, max_tree_rows, is_cuda)
    }
}

/// DFS-preorder sampled multi-child verification tree (`T in 1..=16`) plus the
/// per-node draft distributions `q_T` and without-replacement drawn child slots
/// consumed by `dflash2_rows_tree_select` / `dflash2_rows_tree_finalize`.
#[derive(Clone, Debug)]
pub struct SampledVerifyTree {
    pub tree: VerifyTree,
    /// Candidate columns per node (`1..=64`, typically `lattice.top_k == 16`).
    pub candidates_width: usize,
    /// `[T * candidates_width]` deduplicated candidate vocabulary IDs (`-1` unused).
    pub candidate_ids: Vec<i32>,
    /// `[T * candidates_width]` temperature-scaled draft probabilities `q_T`.
    pub candidate_probs: Vec<f32>,
    /// `[T * 4]` ordered without-replacement drawn candidate slot indices (`-1` sentinel).
    pub child_draws: Vec<i32>,
}

pub fn compute_conv_taps(parent: &[i32]) -> Vec<[i32; 4]> {
    let step_back = |idx: i32| -> i32 {
        if idx >= 0 {
            parent[idx as usize]
        } else {
            idx - 1
        }
    };
    let mut conv_taps = Vec::with_capacity(parent.len());
    for i in 0..parent.len() {
        let t3 = i as i32;
        let t2 = step_back(t3);
        let t1 = step_back(t2);
        let t0 = step_back(t1);
        conv_taps.push([t0, t1, t2, t3]);
    }
    conv_taps
}

/// Compute deduplicated temperature-scaled draft probabilities `q_T` over
/// `lattice`'s candidates at `(position, predecessor)` matching Splash
/// `sampling.metal:1545-1552`: `w_i = exp((ln(q_i) - ln(q_max)) / T)`.
/// Preserves lattice candidate slot indices so `cand_index` indexes both
/// `cand_ids` and the next slot's `predecessor`.
///
/// Writes directly into fixed-size stack arrays (`<= SAMPLED_TREE_MAX_CANDIDATES`)
/// with zero heap allocations per node.
fn temperature_scaled_candidates(
    lattice: &DraftLattice,
    position: usize,
    predecessor: usize,
    temperature: f32,
    cand_width: usize,
) -> (
    [i32; SAMPLED_TREE_MAX_CANDIDATES],
    [f32; SAMPLED_TREE_MAX_CANDIDATES],
) {
    let mut ids = [-1i32; SAMPLED_TREE_MAX_CANDIDATES];
    let mut probs = [0.0f32; SAMPLED_TREE_MAX_CANDIDATES];
    if position >= lattice.slots || lattice.top_k == 0 || cand_width == 0 {
        return (ids, probs);
    }
    let k = lattice
        .top_k
        .min(cand_width)
        .min(SAMPLED_TREE_MAX_CANDIDATES);
    let mut raw_q = [0.0f32; SAMPLED_TREE_MAX_CANDIDATES];
    let mut top = 0.0f32;
    let mut seen = [0u32; SAMPLED_TREE_MAX_CANDIDATES];
    let mut seen_len = 0usize;

    for i in 0..k {
        let q1 = lattice.prob(position, predecessor, i);
        if !q1.is_finite() || q1 <= 0.0 {
            continue;
        }
        let tok = lattice.token(position, i);
        if tok > i32::MAX as u32 || seen[..seen_len].contains(&tok) {
            continue;
        }
        seen[seen_len] = tok;
        seen_len += 1;
        ids[i] = tok as i32;
        raw_q[i] = q1;
        if q1 > top {
            top = q1;
        }
    }
    if !top.is_finite() || top <= 0.0 {
        return (ids, probs);
    }

    let unit_temp = (temperature - 1.0).abs() <= 1.0e-6;
    let log_top = f64::from(top).ln();
    let inv_t = 1.0 / f64::from(temperature);
    let mut weights = [0.0f64; SAMPLED_TREE_MAX_CANDIDATES];
    let mut sum = 0.0f64;
    for i in 0..k {
        let q1 = raw_q[i];
        if !q1.is_finite() || q1 <= 0.0 {
            continue;
        }
        let w = if unit_temp {
            f64::from(q1)
        } else {
            ((f64::from(q1).ln() - log_top) * inv_t).exp()
        };
        if w.is_finite() && w > 0.0 {
            weights[i] = w;
            sum += w;
        }
    }
    if !sum.is_finite() || sum <= 0.0 {
        ids[..k].fill(-1);
        return (ids, probs);
    }
    let inv_sum = 1.0 / sum;
    for i in 0..k {
        if weights[i] > 0.0 {
            let p = (weights[i] * inv_sum) as f32;
            if p > 0.0 && p.is_finite() {
                probs[i] = p;
            } else {
                ids[i] = -1;
            }
        } else {
            ids[i] = -1;
        }
    }
    (ids, probs)
}

/// Precompute conditional SAM lookup chain acceptance rates (mirrors
/// `verify_tree/tree.rs:739-769` in sampled mode).
fn compute_chain_rates(
    lattice: &DraftLattice,
    lookup_proposals: &[u32],
    lookup_match_len: usize,
    chained: usize,
    lookup_acc: &LookupAcceptance,
) -> [f32; MAX_LOOKUP_CHAIN] {
    let mut chain_rates = [0.0f32; MAX_LOOKUP_CHAIN];
    if chained == 0 {
        return chain_rates;
    }
    let base_cand = lookup_acc.rate(true, lookup_match_len, 0, LookupAgreement::Candidate);
    let base_absent = lookup_acc.rate(true, lookup_match_len, 0, LookupAgreement::Absent);
    let mut diverged = false;
    let mut last_draft_top = true;
    for d in 0..chained {
        let agreement = lattice.lookup_agreement(lookup_proposals[d], d);
        let mut rate = lookup_acc.rate(true, lookup_match_len, d, agreement);
        if lattice.slots > 0 {
            if d < lattice.slots {
                last_draft_top = agreement == LookupAgreement::Top;
            }
            if (diverged
                && matches!(
                    agreement,
                    LookupAgreement::Absent | LookupAgreement::Unknown
                ))
                || (agreement == LookupAgreement::Unknown && !last_draft_top && base_absent < 0.40)
            {
                rate = 0.0;
            } else if agreement == LookupAgreement::Candidate {
                rate = rate.min(base_cand);
            } else if agreement == LookupAgreement::Absent {
                rate = rate.min(base_absent);
                if base_absent < 0.40 {
                    diverged = true;
                }
            }
        }
        chain_rates[d] = rate;
    }
    chain_rates
}

#[derive(Clone, Copy, Debug)]
struct SampledHeapEntry {
    score: f32,
    order: u32,
    from_chain: bool,
    parent: u16,
    position: u16,
    cand_index: u16,
    cap: f32,
    q: f32,
}

impl PartialEq for SampledHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.order == other.order
    }
}

impl Eq for SampledHeapEntry {}

impl PartialOrd for SampledHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SampledHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.order.cmp(&self.order))
    }
}

/// Step 1 helper (100% deterministic, zero RNG): compute the best-first
/// candidate survival estimates `[1.0, e_2, ..., e_n]` (`1 <= n <= most`) using
/// temperature-scaled top-4 draft probabilities + SAM chain.
#[allow(clippy::too_many_arguments)]
fn deterministic_sampled_tree_estimates(
    anchor: u32,
    lattice: &DraftLattice,
    lookup_proposals: &[u32],
    chained: usize,
    chain_rates: &[f32; MAX_LOOKUP_CHAIN],
    max_nodes: usize,
    deepest: usize,
    temperature: f32,
    budget: &VerifyBudget,
) -> ([f32; MAX_TREE_NODES], usize) {
    let most = max_nodes.clamp(1, MAX_TREE_NODES);
    let mut estimates = [0.0f32; MAX_TREE_NODES];
    estimates[0] = 1.0;
    if most <= 1 || deepest == 0 {
        return (estimates, 1);
    }
    let acceptance = budget.acceptance(true);
    let cand_width = lattice.top_k.clamp(1, SAMPLED_TREE_MAX_CANDIDATES);

    struct DetNode {
        token: u32,
        parent: i32,
        on_chain: bool,
        estimate: f32,
    }

    let mut grown = Vec::with_capacity(most);
    grown.push(DetNode {
        token: anchor,
        parent: -1,
        on_chain: true,
        estimate: 1.0,
    });

    let mut heap = BinaryHeap::new();
    let mut push_order = 0u32;

    let expand_det = |heap: &mut BinaryHeap<SampledHeapEntry>,
                      push_order: &mut u32,
                      parent_row: usize,
                      position: usize,
                      predecessor: usize,
                      parent_score: f32,
                      chain_token: Option<u32>,
                      chain_rate: f32| {
        if position >= lattice.slots || lattice.top_k == 0 {
            return;
        }
        let (ids, probs) =
            temperature_scaled_candidates(lattice, position, predecessor, temperature, cand_width);
        let mut taken = [false; SAMPLED_TREE_MAX_CANDIDATES];
        let mut bound = parent_score;
        let mut reserved = chain_rate.clamp(0.0, 1.0);
        let mut left = (1.0 - reserved).max(0.0);

        for _ in 0..SAMPLED_TREE_MAX_CHILDREN {
            let mut best_i: Option<usize> = None;
            for (i, &p) in probs[..cand_width].iter().enumerate() {
                if taken[i] || ids[i] < 0 || !p.is_finite() || p <= 0.0 {
                    continue;
                }
                if best_i.is_none_or(|cur| p > probs[cur]) {
                    best_i = Some(i);
                }
            }
            let Some(cand) = best_i else {
                break;
            };
            taken[cand] = true;
            let q = probs[cand];
            let tok = ids[cand] as u32;
            let joins_chain = chain_token == Some(tok);
            let cap = if joins_chain {
                (left + reserved).min(1.0)
            } else {
                left
            };
            let own = acceptance.estimate(q, position).min(cap);
            if joins_chain {
                left = (cap - own.max(reserved)).max(0.0);
                reserved = 0.0;
            } else {
                left = (left - own).max(0.0);
            }
            bound = bound.min(parent_score * own);
            if !bound.is_finite() || bound <= 0.0 {
                continue;
            }
            let order = *push_order;
            *push_order += 1;
            heap.push(SampledHeapEntry {
                score: bound,
                order,
                from_chain: false,
                parent: parent_row as u16,
                position: position as u16,
                cand_index: cand as u16,
                cap,
                q,
            });
        }
    };

    let root_chain_tok = (chained > 0).then(|| lookup_proposals[0]);
    let root_chain_rate = if chained > 0 { chain_rates[0] } else { 0.0 };
    expand_det(
        &mut heap,
        &mut push_order,
        0,
        0,
        0,
        1.0,
        root_chain_tok,
        root_chain_rate,
    );
    if chained > 0 && root_chain_rate > 0.0 && root_chain_rate.is_finite() {
        let order = push_order;
        push_order += 1;
        heap.push(SampledHeapEntry {
            score: root_chain_rate,
            order,
            from_chain: true,
            parent: 0,
            position: 0,
            cand_index: 0,
            cap: 1.0,
            q: -1.0,
        });
    }

    while grown.len() < most {
        let Some(entry) = heap.pop() else {
            break;
        };
        let parent = entry.parent as usize;
        let position = entry.position as usize;
        let cand_index = entry.cand_index as usize;
        let token = if entry.from_chain {
            lookup_proposals[position]
        } else {
            lattice.token(position, cand_index)
        };
        let existing = (1..grown.len())
            .find(|&other| grown[other].parent == parent as i32 && grown[other].token == token);
        let row = match existing {
            None => {
                let idx = grown.len();
                let on_chain = grown[parent].on_chain
                    && position < chained
                    && token == lookup_proposals[position];
                grown.push(DetNode {
                    token,
                    parent: parent as i32,
                    on_chain,
                    estimate: entry.score,
                });
                idx
            }
            Some(idx) => idx,
        };
        let next_pos = position + 1;
        if next_pos >= deepest {
            continue;
        }
        let has_chain_child = grown[row].on_chain && next_pos < chained;
        if !entry.from_chain && next_pos < lattice.slots {
            expand_det(
                &mut heap,
                &mut push_order,
                row,
                next_pos,
                cand_index,
                entry.score,
                has_chain_child.then(|| lookup_proposals[next_pos]),
                if has_chain_child {
                    chain_rates[next_pos]
                } else {
                    0.0
                },
            );
        } else if entry.from_chain && next_pos < chained {
            let next_score = entry.score * chain_rates[next_pos];
            if next_score > 0.0 && next_score.is_finite() {
                let order = push_order;
                push_order += 1;
                heap.push(SampledHeapEntry {
                    score: next_score,
                    order,
                    from_chain: true,
                    parent: row as u16,
                    position: next_pos as u16,
                    cand_index: 0,
                    cap: 1.0,
                    q: -1.0,
                });
            }
        }
    }

    for (slot, node) in estimates.iter_mut().zip(grown.iter()) {
        *slot = node.estimate;
    }
    (estimates, grown.len())
}

/// Step 1 (100% deterministic, zero RNG): compute the throughput-optimal node
/// count `T* in min_nodes..=max_nodes` using temperature-scaled top-4 draft
/// probabilities + SAM chain under `cost_model`.
///
/// Decoupling `T*` from the RNG draws in Step 2 guarantees zero selection bias:
/// once a node is added in Step 2, it is never retroactively dropped based on
/// the values of its own drawn children.
#[allow(clippy::too_many_arguments)]
fn choose_deterministic_sampled_tree_size(
    anchor: u32,
    lattice: &DraftLattice,
    lookup_proposals: &[u32],
    chained: usize,
    chain_rates: &[f32; MAX_LOOKUP_CHAIN],
    max_nodes: usize,
    deepest: usize,
    temperature: f32,
    budget: &VerifyBudget,
    cost_model: &TreeCostModel,
) -> usize {
    let most = max_nodes.clamp(1, MAX_TREE_NODES);
    if most <= 1 || deepest == 0 {
        return 1;
    }
    let (estimates, len) = deterministic_sampled_tree_estimates(
        anchor,
        lattice,
        lookup_proposals,
        chained,
        chain_rates,
        most,
        deepest,
        temperature,
        budget,
    );
    cost_model
        .choose_tree_size(&estimates[..len])
        .clamp(1, most)
}

/// Draw up to `SAMPLED_TREE_MAX_CHILDREN` distinct candidate indices sequentially
/// without replacement from `probs` (exact Plackett-Luce / Gumbel-top-k law).
pub fn draw_children_without_replacement(
    ids: &[i32],
    probs: &[f32],
    rng: &mut dyn rand::Rng,
) -> [i32; SAMPLED_TREE_MAX_CHILDREN] {
    let n = ids.len().min(probs.len());
    let mut stack_rem = [0.0f64; SAMPLED_TREE_MAX_CANDIDATES];
    let mut heap_rem = if n > SAMPLED_TREE_MAX_CANDIDATES {
        vec![0.0f64; n]
    } else {
        Vec::new()
    };
    let rem: &mut [f64] = if n <= SAMPLED_TREE_MAX_CANDIDATES {
        &mut stack_rem[..n]
    } else {
        &mut heap_rem
    };
    for i in 0..n {
        let id = ids[i];
        let p = probs[i];
        rem[i] = if id >= 0 && p.is_finite() && p > 0.0 {
            f64::from(p)
        } else {
            0.0
        };
    }
    let mut draws = [SAMPLED_TREE_NO_DRAW; SAMPLED_TREE_MAX_CHILDREN];
    for slot in &mut draws {
        let mass: f64 = rem.iter().sum();
        if !mass.is_finite() || mass <= 0.0 {
            break;
        }
        let target = rng.random::<f64>() * mass;
        let mut acc = 0.0f64;
        let mut chosen = None;
        for (i, &w) in rem.iter().enumerate() {
            if w > 0.0 {
                chosen = Some(i);
                acc += w;
                if acc > target {
                    break;
                }
            }
        }
        let Some(idx) = chosen else {
            break;
        };
        *slot = idx as i32;
        rem[idx] = 0.0;
    }
    draws
}

/// Precomputed SAM lookup chain acceptance rates shared across deterministic
/// Step 1 sizing ([`plan_sampled_verify_tree_size_with_rates`]) and Step 2
/// unbiased tree growth ([`build_sampled_verify_tree_with_budget_and_rates`])
/// so `compute_chain_rates` never runs twice per cycle.
#[derive(Clone, Copy, Debug)]
pub struct SampledChainRates {
    pub rates: [f32; MAX_LOOKUP_CHAIN],
    pub max_chained: usize,
}

pub fn precompute_sampled_chain_rates(
    lattice: &DraftLattice,
    lookup: &TreeLookupQuery,
    max_nodes: usize,
    lookup_acc: &LookupAcceptance,
) -> SampledChainRates {
    let hard_cap = max_nodes.clamp(1, MAX_TREE_NODES);
    let deepest_cap = lookup
        .eff_max_depth
        .min(MAX_LOOKUP_CHAIN)
        .min(hard_cap.saturating_sub(1));
    let max_chained = if lookup.match_len >= LookupIndex::MIN_MATCH {
        lookup
            .proposals
            .len()
            .min(MAX_LOOKUP_CHAIN)
            .min(deepest_cap)
    } else {
        0
    };
    let rates = compute_chain_rates(
        lattice,
        &lookup.proposals,
        lookup.match_len,
        max_chained,
        lookup_acc,
    );
    SampledChainRates { rates, max_chained }
}

/// Step 1 (100% deterministic, ZERO RNG) reusing precomputed [`SampledChainRates`].
#[allow(clippy::too_many_arguments)]
pub fn plan_sampled_verify_tree_size_with_rates(
    anchor: u32,
    lattice: &DraftLattice,
    lookup: &TreeLookupQuery,
    max_nodes: usize,
    temperature: f32,
    budget: &VerifyBudget,
    lookup_acc: &LookupAcceptance,
    cost_model: Option<&TreeCostModel>,
    chain: &SampledChainRates,
) -> usize {
    let hard_cap = max_nodes.clamp(1, MAX_TREE_NODES);
    let Some(cost) = cost_model else {
        return hard_cap;
    };
    let deepest_cap = lookup
        .eff_max_depth
        .min(MAX_LOOKUP_CHAIN)
        .min(hard_cap.saturating_sub(1));
    let chained_cap = if lookup.match_len >= LookupIndex::MIN_MATCH {
        lookup
            .proposals
            .len()
            .min(MAX_LOOKUP_CHAIN)
            .min(deepest_cap)
    } else {
        0
    };
    let recomputed;
    let rates = if chained_cap <= chain.max_chained {
        &chain.rates
    } else {
        recomputed = compute_chain_rates(
            lattice,
            &lookup.proposals,
            lookup.match_len,
            chained_cap,
            lookup_acc,
        );
        &recomputed
    };
    choose_deterministic_sampled_tree_size(
        anchor,
        lattice,
        &lookup.proposals,
        chained_cap,
        rates,
        hard_cap,
        deepest_cap,
        temperature,
        budget,
        cost,
    )
}

/// Step 1 (100% deterministic, ZERO RNG): compute descending marginal survival
/// probabilities (`len <= max_nodes - 1`) for sampled verify tree candidate
/// nodes `2..=max_nodes`, reusing precomputed [`SampledChainRates`].
///
/// Because this planner performs zero RNG draws, feeding its output into joint
/// multi-lane ragged allocation (`WaveCostModel::choose_joint_tree_allocation`)
/// determines each lane's tree size `T_l` with zero selection bias (100%
/// lossless).
#[allow(clippy::too_many_arguments)]
pub fn plan_sampled_tree_chances_with_rates(
    anchor: u32,
    lattice: &DraftLattice,
    lookup: &TreeLookupQuery,
    max_nodes: usize,
    temperature: f32,
    budget: &VerifyBudget,
    lookup_acc: &LookupAcceptance,
    chain: &SampledChainRates,
) -> Vec<f32> {
    let hard_cap = max_nodes.clamp(1, MAX_TREE_NODES);
    let deepest_cap = lookup
        .eff_max_depth
        .min(MAX_LOOKUP_CHAIN)
        .min(hard_cap.saturating_sub(1));
    if hard_cap <= 1 || deepest_cap == 0 {
        return Vec::new();
    }
    let chained_cap = if lookup.match_len >= LookupIndex::MIN_MATCH {
        lookup
            .proposals
            .len()
            .min(MAX_LOOKUP_CHAIN)
            .min(deepest_cap)
    } else {
        0
    };
    let recomputed;
    let rates = if chained_cap <= chain.max_chained {
        &chain.rates
    } else {
        recomputed = compute_chain_rates(
            lattice,
            &lookup.proposals,
            lookup.match_len,
            chained_cap,
            lookup_acc,
        );
        &recomputed
    };
    let (estimates, len) = deterministic_sampled_tree_estimates(
        anchor,
        lattice,
        &lookup.proposals,
        chained_cap,
        rates,
        hard_cap,
        deepest_cap,
        temperature,
        budget,
    );
    estimates[1..len]
        .iter()
        .map(|&e| {
            if e.is_finite() {
                e.clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

/// Step 1 (100% deterministic, ZERO RNG): compute descending marginal survival
/// probabilities (`len <= max_nodes - 1`) for sampled verify tree candidate
/// nodes `2..=max_nodes` matching [`choose_deterministic_sampled_tree_size`]'s
/// exact top-ranked candidate expansion.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(clippy::too_many_arguments)]
pub fn plan_sampled_tree_chances(
    anchor: u32,
    lattice: &DraftLattice,
    lookup: &TreeLookupQuery,
    max_nodes: usize,
    temperature: f32,
    budget: &VerifyBudget,
    lookup_acc: &LookupAcceptance,
) -> Vec<f32> {
    let hard_cap = max_nodes.clamp(1, MAX_TREE_NODES);
    if hard_cap <= 1 {
        return Vec::new();
    }
    let chain = precompute_sampled_chain_rates(lattice, lookup, hard_cap, lookup_acc);
    plan_sampled_tree_chances_with_rates(
        anchor,
        lattice,
        lookup,
        hard_cap,
        temperature,
        budget,
        lookup_acc,
        &chain,
    )
}

/// Step 1 (100% deterministic, ZERO RNG): plan the target node budget `T*`
/// in `1..=max_nodes.clamp(1, MAX_TREE_NODES)` for a sampled verify tree.
///
/// Because this planner never reads RNG, callers can reserve KV lookahead for
/// the returned node count (and deterministically shrink under KV pressure)
/// BEFORE drawing any draft children in [`build_sampled_verify_tree_with_budget`],
/// guaranteeing zero survival/selection bias from KV capacity limits.
#[allow(clippy::too_many_arguments)]
pub fn plan_sampled_verify_tree_size(
    anchor: u32,
    lattice: &DraftLattice,
    lookup: &TreeLookupQuery,
    max_nodes: usize,
    temperature: f32,
    budget: &VerifyBudget,
    lookup_acc: &LookupAcceptance,
    cost_model: Option<&TreeCostModel>,
) -> usize {
    let hard_cap = max_nodes.clamp(1, MAX_TREE_NODES);
    if cost_model.is_none() {
        return hard_cap;
    }
    let chain = precompute_sampled_chain_rates(lattice, lookup, hard_cap, lookup_acc);
    plan_sampled_verify_tree_size_with_rates(
        anchor,
        lattice,
        lookup,
        hard_cap,
        temperature,
        budget,
        lookup_acc,
        cost_model,
        &chain,
    )
}

/// Step 2 (unbiased multi-child growth): build a sampled verification tree up to
/// a fixed deterministic `target_nodes` budget (`1..=MAX_TREE_NODES`).
///
/// Guarantees `result.tree.len() <= target_nodes.clamp(1, MAX_TREE_NODES)` for
/// ALL RNG outcomes without ever retroactively truncating or retrying.
#[allow(clippy::too_many_arguments)]
pub fn build_sampled_verify_tree_with_budget(
    anchor: u32,
    lattice: &DraftLattice,
    lookup: &TreeLookupQuery,
    target_nodes: usize,
    temperature: f32,
    budget: &VerifyBudget,
    lookup_acc: &LookupAcceptance,
    rng: &mut dyn rand::Rng,
) -> SampledVerifyTree {
    let chain = precompute_sampled_chain_rates(lattice, lookup, target_nodes, lookup_acc);
    build_sampled_verify_tree_with_budget_and_rates(
        anchor,
        lattice,
        lookup,
        target_nodes,
        temperature,
        budget,
        lookup_acc,
        &chain,
        rng,
    )
}

/// Step 2 (unbiased multi-child growth) reusing precomputed [`SampledChainRates`].
#[allow(clippy::too_many_arguments)]
pub fn build_sampled_verify_tree_with_budget_and_rates(
    anchor: u32,
    lattice: &DraftLattice,
    lookup: &TreeLookupQuery,
    target_nodes: usize,
    temperature: f32,
    budget: &VerifyBudget,
    lookup_acc: &LookupAcceptance,
    chain: &SampledChainRates,
    rng: &mut dyn rand::Rng,
) -> SampledVerifyTree {
    let most = target_nodes.clamp(1, MAX_TREE_NODES);
    let deepest = lookup
        .eff_max_depth
        .min(MAX_LOOKUP_CHAIN)
        .min(most.saturating_sub(1));
    let chained = if lookup.match_len >= LookupIndex::MIN_MATCH {
        lookup.proposals.len().min(MAX_LOOKUP_CHAIN).min(deepest)
    } else {
        0
    };
    let recomputed;
    let chain_rates = if chained <= chain.max_chained {
        &chain.rates
    } else {
        recomputed = compute_chain_rates(
            lattice,
            &lookup.proposals,
            lookup.match_len,
            chained,
            lookup_acc,
        );
        &recomputed
    };
    let cand_width = lattice.top_k.clamp(1, SAMPLED_TREE_MAX_CANDIDATES);
    let acceptance = budget.acceptance(true);

    struct SampledGrownNode {
        token: u32,
        parent: i32,
        on_chain: bool,
        q: f32,
        estimate: f32,
        cap: f32,
        cand_ids: [i32; SAMPLED_TREE_MAX_CANDIDATES],
        cand_probs: [f32; SAMPLED_TREE_MAX_CANDIDATES],
        child_draws: [i32; SAMPLED_TREE_MAX_CHILDREN],
        expanded_draft: bool,
    }

    let make_empty_node =
        |token: u32, parent: i32, on_chain: bool, q: f32, estimate: f32, cap: f32| {
            SampledGrownNode {
                token,
                parent,
                on_chain,
                q,
                estimate,
                cap,
                cand_ids: [-1; SAMPLED_TREE_MAX_CANDIDATES],
                cand_probs: [0.0; SAMPLED_TREE_MAX_CANDIDATES],
                child_draws: [SAMPLED_TREE_NO_DRAW; SAMPLED_TREE_MAX_CHILDREN],
                expanded_draft: false,
            }
        };

    let mut grown = Vec::with_capacity(most);
    grown.push(make_empty_node(anchor, -1, true, 1.0, 1.0, 1.0));

    let mut heap = BinaryHeap::new();
    let mut push_order = 0u32;

    let expand_node = |node: &mut SampledGrownNode,
                       heap: &mut BinaryHeap<SampledHeapEntry>,
                       push_order: &mut u32,
                       parent_row: usize,
                       position: usize,
                       predecessor: usize,
                       parent_score: f32,
                       chain_token: Option<u32>,
                       chain_rate: f32,
                       rng: &mut dyn rand::Rng| {
        if node.expanded_draft || position >= lattice.slots || lattice.top_k == 0 {
            return;
        }
        node.expanded_draft = true;
        let (ids, probs) =
            temperature_scaled_candidates(lattice, position, predecessor, temperature, cand_width);
        let draws =
            draw_children_without_replacement(&ids[..cand_width], &probs[..cand_width], rng);
        node.cand_ids = ids;
        node.cand_probs = probs;
        node.child_draws = draws;

        let mut bound = parent_score;
        let mut reserved = chain_rate.clamp(0.0, 1.0);
        let mut left = (1.0 - reserved).max(0.0);

        for &drawn in &draws {
            if drawn < 0 {
                break;
            }
            let cand = drawn as usize;
            let q = node.cand_probs[cand];
            let tok = node.cand_ids[cand] as u32;
            let joins_chain = chain_token == Some(tok);
            let cap = if joins_chain {
                (left + reserved).min(1.0)
            } else {
                left
            };
            let own = acceptance.estimate(q, position).min(cap);
            if joins_chain {
                left = (cap - own.max(reserved)).max(0.0);
                reserved = 0.0;
            } else {
                left = (left - own).max(0.0);
            }
            bound = bound.min(parent_score * own);
            let score = if bound.is_finite() && bound > 0.0 {
                bound
            } else {
                1.0e-12
            };
            let order = *push_order;
            *push_order += 1;
            heap.push(SampledHeapEntry {
                score,
                order,
                from_chain: false,
                parent: parent_row as u16,
                position: position as u16,
                cand_index: cand as u16,
                cap,
                q,
            });
        }
    };

    // Step 2: unbiased growth up to fixed `most` (every added node stays permanently).
    if deepest > 0 && most > 1 {
        let root_chain_tok = (chained > 0).then(|| lookup.proposals[0]);
        let root_chain_rate = if chained > 0 { chain_rates[0] } else { 0.0 };
        expand_node(
            &mut grown[0],
            &mut heap,
            &mut push_order,
            0,
            0,
            0,
            1.0,
            root_chain_tok,
            root_chain_rate,
            rng,
        );
        if chained > 0 && root_chain_rate > 0.0 && root_chain_rate.is_finite() {
            let order = push_order;
            push_order += 1;
            heap.push(SampledHeapEntry {
                score: root_chain_rate,
                order,
                from_chain: true,
                parent: 0,
                position: 0,
                cand_index: 0,
                cap: 1.0,
                q: -1.0,
            });
        }
    }

    while grown.len() < most {
        let Some(entry) = heap.pop() else {
            break;
        };
        let parent = entry.parent as usize;
        let position = entry.position as usize;
        let cand_index = entry.cand_index as usize;
        let token = if entry.from_chain {
            lookup.proposals[position]
        } else {
            lattice.token(position, cand_index)
        };

        let existing = (1..grown.len())
            .find(|&other| grown[other].parent == parent as i32 && grown[other].token == token);

        let row = match existing {
            None => {
                let idx = grown.len();
                let on_chain = grown[parent].on_chain
                    && position < chained
                    && token == lookup.proposals[position];
                grown.push(make_empty_node(
                    token,
                    parent as i32,
                    on_chain,
                    if entry.from_chain { -1.0 } else { entry.q },
                    entry.score,
                    if entry.from_chain { 1.0 } else { entry.cap },
                ));
                idx
            }
            Some(idx) => {
                if !entry.from_chain && grown[idx].q < 0.0 {
                    grown[idx].q = entry.q;
                    grown[idx].cap = entry.cap;
                }
                idx
            }
        };

        // Once the fixed node budget is full, no further child can enter `grown`,
        // so leave this final leaf unexpanded (F_t-measurable -> zero bias!).
        if grown.len() >= most {
            continue;
        }
        let next_pos = position + 1;
        if next_pos >= deepest {
            continue;
        }
        let has_chain_child = grown[row].on_chain && next_pos < chained;
        if !entry.from_chain && next_pos < lattice.slots {
            expand_node(
                &mut grown[row],
                &mut heap,
                &mut push_order,
                row,
                next_pos,
                cand_index,
                entry.score,
                has_chain_child.then(|| lookup.proposals[next_pos]),
                if has_chain_child {
                    chain_rates[next_pos]
                } else {
                    0.0
                },
                rng,
            );
        } else if entry.from_chain && next_pos < chained {
            let next_score = entry.score * chain_rates[next_pos];
            if next_score > 0.0 && next_score.is_finite() {
                let order = push_order;
                push_order += 1;
                heap.push(SampledHeapEntry {
                    score: next_score,
                    order,
                    from_chain: true,
                    parent: row as u16,
                    position: next_pos as u16,
                    cand_index: 0,
                    cap: 1.0,
                    q: -1.0,
                });
            }
        }
    }

    // DFS preorder renumbering with highest-estimate child visited first
    // (guarantees topological `0 <= parent[i] < i` and contiguous hot path).
    let n = grown.len();
    let mut children = [[0usize; MAX_TREE_NODES]; MAX_TREE_NODES];
    let mut child_counts = [0usize; MAX_TREE_NODES];
    for (idx, node) in grown.iter().enumerate().skip(1) {
        let p = node.parent as usize;
        children[p][child_counts[p]] = idx;
        child_counts[p] += 1;
    }
    for p in 0..n {
        let len = child_counts[p];
        if len > 1 {
            children[p][..len].sort_by(|&a, &b| {
                grown[b]
                    .estimate
                    .total_cmp(&grown[a].estimate)
                    .then_with(|| a.cmp(&b))
            });
        }
    }

    let mut order = [0usize; MAX_TREE_NODES];
    let mut order_len = 0usize;
    let mut placed = [0usize; MAX_TREE_NODES];
    let mut stack = [0usize; MAX_TREE_NODES];
    let mut stack_len = 1usize;
    stack[0] = 0;
    while stack_len > 0 {
        stack_len -= 1;
        let row = stack[stack_len];
        placed[row] = order_len;
        order[order_len] = row;
        order_len += 1;
        let len = child_counts[row];
        for &child in children[row][..len].iter().rev() {
            stack[stack_len] = child;
            stack_len += 1;
        }
    }

    let mut tokens = Vec::with_capacity(n);
    let mut parent = Vec::with_capacity(n);
    let mut depth = Vec::with_capacity(n);
    let mut ancestors_mask = Vec::with_capacity(n);
    let mut draft_probs = Vec::with_capacity(n);
    let mut estimates = Vec::with_capacity(n);
    let mut caps = Vec::with_capacity(n);
    let mut on_chain = Vec::with_capacity(n);
    let mut candidate_ids = Vec::with_capacity(n * cand_width);
    let mut candidate_probs = Vec::with_capacity(n * cand_width);
    let mut child_draws = Vec::with_capacity(n * SAMPLED_TREE_MAX_CHILDREN);

    for (new_idx, &old_idx) in order[..order_len].iter().enumerate() {
        let node = &grown[old_idx];
        let new_parent = if new_idx == 0 {
            -1
        } else {
            placed[node.parent as usize] as i32
        };
        let new_depth = if new_idx == 0 {
            0
        } else {
            depth[new_parent as usize] + 1
        };
        let new_mask = if new_idx == 0 {
            1u32
        } else {
            ancestors_mask[new_parent as usize] | (1u32 << new_idx)
        };
        tokens.push(node.token);
        parent.push(new_parent);
        depth.push(new_depth);
        ancestors_mask.push(new_mask);
        draft_probs.push(node.q);
        estimates.push(node.estimate);
        caps.push(node.cap);
        on_chain.push(node.on_chain);
        candidate_ids.extend_from_slice(&node.cand_ids[..cand_width]);
        candidate_probs.extend_from_slice(&node.cand_probs[..cand_width]);
        child_draws.extend_from_slice(&node.child_draws);
    }

    let conv_taps = compute_conv_taps(&parent);
    SampledVerifyTree {
        tree: VerifyTree {
            tokens,
            parent,
            depth,
            ancestors_mask,
            conv_taps,
            draft_probs,
            estimates,
            caps,
            on_chain,
        },
        candidates_width: cand_width,
        candidate_ids,
        candidate_probs,
        child_draws,
    }
}

/// Build an exact, zero-bias multi-child sampled verification tree combining
/// DFlash2's candidate `lattice`, SAM prompt `lookup`, online `budget` and
/// `lookup_acc`, and either a fixed node cap or cost-aware sizing under
/// `cost_model`.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn build_sampled_verify_tree(
    anchor: u32,
    lattice: &DraftLattice,
    lookup: &TreeLookupQuery,
    max_nodes: usize,
    temperature: f32,
    budget: &VerifyBudget,
    lookup_acc: &LookupAcceptance,
    cost_model: Option<&TreeCostModel>,
    rng: &mut dyn rand::Rng,
) -> SampledVerifyTree {
    let chain = precompute_sampled_chain_rates(lattice, lookup, max_nodes, lookup_acc);
    let target_nodes = plan_sampled_verify_tree_size_with_rates(
        anchor,
        lattice,
        lookup,
        max_nodes,
        temperature,
        budget,
        lookup_acc,
        cost_model,
        &chain,
    );
    build_sampled_verify_tree_with_budget_and_rates(
        anchor,
        lattice,
        lookup,
        target_nodes,
        temperature,
        budget,
        lookup_acc,
        &chain,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_sampled_tree_rows_packed(
    logits_arg: &MxArray,
    rows: usize,
    cand_width: usize,
    candidate_ids: &[i32],
    candidate_probs: &[f32],
    child_draws: &[i32],
    child_uniforms: &[f32],
    residual_uniforms: &[f32],
    temperature: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
    handle_label: &'static str,
    err_prefix: &'static str,
) -> Result<MxArray> {
    // Pack all 5 host metadata/uniform buffers into ONE pinned uint32 upload
    // (16-byte aligned views, zero Slice primitives, zero graph nodes).
    let est_words = rows * (2 * cand_width + 2 * SAMPLED_TREE_MAX_CHILDREN + 1) + 20;
    let mut builder = PackedU32Builder::with_capacity(est_words, 5);
    let cand_ids_slot = builder.push_i32(candidate_ids, &[rows as i64, cand_width as i64])?;
    let cand_probs_slot = builder.push_f32(candidate_probs, &[rows as i64, cand_width as i64])?;
    let child_draws_slot = builder.push_i32(
        child_draws,
        &[rows as i64, SAMPLED_TREE_MAX_CHILDREN as i64],
    )?;
    let child_uniforms_slot = builder.push_f32(
        child_uniforms,
        &[rows as i64, SAMPLED_TREE_MAX_CHILDREN as i64],
    )?;
    let residual_uniforms_slot = builder.push_f32(residual_uniforms, &[rows as i64])?;
    let views = builder.finish()?;

    let mut output = std::ptr::null_mut();
    let taken = unsafe {
        mlx_sys::mlx_dflash2_sampled_tree_rows(
            logits_arg.handle.0,
            views[cand_ids_slot.index()].handle.0,
            views[cand_probs_slot.index()].handle.0,
            views[child_draws_slot.index()].handle.0,
            views[child_uniforms_slot.index()].handle.0,
            views[residual_uniforms_slot.index()].handle.0,
            temperature,
            top_k,
            top_p,
            min_p,
            &mut output,
        )
    };
    if taken != 1 {
        return Err(Error::from_reason(format!(
            "{err_prefix} kernel refused checked dispatch (status={taken})"
        )));
    }
    MxArray::from_handle(output, handle_label)
}

fn prepare_sampled_tree_rows_inputs(
    logits: &MxArray,
    sampled_tree: &SampledVerifyTree,
    config: SamplingConfig,
) -> Result<(MxArray, usize, usize, f32, i32, f32, f32)> {
    let rows = sampled_tree.tree.len();
    let cand_width = sampled_tree.candidates_width;
    if rows == 0
        || rows > MAX_TREE_NODES
        || cand_width == 0
        || cand_width > SAMPLED_TREE_MAX_CANDIDATES
    {
        return Err(Error::from_reason(format!(
            "sampled tree rows invalid dimensions: rows={rows} cand_width={cand_width}"
        )));
    }
    if sampled_tree.candidate_ids.len() != rows * cand_width
        || sampled_tree.candidate_probs.len() != rows * cand_width
        || sampled_tree.child_draws.len() != rows * SAMPLED_TREE_MAX_CHILDREN
    {
        return Err(Error::from_reason(format!(
            "sampled tree rows buffer length mismatch: rows={rows} cand_width={cand_width}"
        )));
    }
    let ndim = logits.ndim()?;
    if ndim < 2 {
        return Err(Error::from_reason(format!(
            "sampled tree rows expected >= 2D logits, got {ndim}D"
        )));
    }
    let vocab = logits.shape_at(ndim - 1)?;
    if vocab <= 0 || vocab > SAMPLED_TREE_MAX_VOCAB || logits.size()? != rows as u64 * vocab as u64
    {
        return Err(Error::from_reason(format!(
            "sampled tree rows logits shape mismatch: rows={rows}, vocab={vocab}"
        )));
    }

    let temperature = config.temperature.unwrap_or(1.0) as f32;
    let top_k = config.top_k.unwrap_or(0);
    let top_p = config.top_p.unwrap_or(1.0) as f32;
    let min_p = config.min_p.unwrap_or(0.0) as f32;
    if !temperature.is_finite() || is_greedy_temperature(f64::from(temperature)) {
        return Err(Error::from_reason(format!(
            "sampled tree rows require positive non-greedy temperature, got {temperature}"
        )));
    }
    if !(0..=SAMPLED_TREE_MAX_TOP_K).contains(&top_k) {
        return Err(Error::from_reason(format!(
            "sampled tree rows top_k={top_k} outside 0..={SAMPLED_TREE_MAX_TOP_K}"
        )));
    }
    if !top_p.is_finite() || !min_p.is_finite() {
        return Err(Error::from_reason(format!(
            "sampled tree rows require finite top_p/min_p, got top_p={top_p}, min_p={min_p}"
        )));
    }
    if !sampled_tree_kernel_supported() {
        return Err(Error::from_reason(
            "sampled tree rows kernel is not supported on this device",
        ));
    }

    let logits_2d = logits.reshape(&[rows as i64, vocab])?;
    let logits_dtype = logits_2d.dtype()?;
    let logits_arg = if logits_dtype == DType::Float32
        || ((crate::accelerator::metal_ops_available() || crate::accelerator::cuda_ops_available())
            && logits_dtype == DType::BFloat16)
    {
        logits_2d
    } else {
        logits_2d.astype(DType::Float32)?
    };
    Ok((
        logits_arg,
        rows,
        cand_width,
        temperature,
        top_k,
        top_p,
        min_p,
    ))
}

/// Queue exact GPU multi-child rejection sampling without replacement over a
/// [`SampledVerifyTree`]'s target `logits` (`[T, V]` FP32/BF16) using
/// caller-supplied uniforms `(child_uniforms[T * 4], residual_uniforms[T])`,
/// returning a lazy `[T]` `Int32` array of drawn vocabulary token IDs (`-1` on empty row).
pub fn submit_sampled_tree_rows_with_uniforms(
    logits: &MxArray,
    sampled_tree: &SampledVerifyTree,
    config: SamplingConfig,
    child_uniforms: &[f32],
    residual_uniforms: &[f32],
) -> Result<MxArray> {
    let (logits_arg, rows, cand_width, temperature, top_k, top_p, min_p) =
        prepare_sampled_tree_rows_inputs(logits, sampled_tree, config)?;
    let expected_cu = rows * SAMPLED_TREE_MAX_CHILDREN;
    if child_uniforms.len() != expected_cu || residual_uniforms.len() != rows {
        return Err(Error::from_reason(format!(
            "sampled tree rows uniform length mismatch: child={} (expected {expected_cu}), residual={} (expected {rows})",
            child_uniforms.len(),
            residual_uniforms.len()
        )));
    }
    dispatch_sampled_tree_rows_packed(
        &logits_arg,
        rows,
        cand_width,
        &sampled_tree.candidate_ids,
        &sampled_tree.candidate_probs,
        &sampled_tree.child_draws,
        child_uniforms,
        residual_uniforms,
        temperature,
        top_k,
        top_p,
        min_p,
        "dflash2_sampled_tree_rows",
        "sampled tree rows",
    )
}

/// Queue exact GPU multi-child rejection sampling without replacement over a
/// [`SampledVerifyTree`]'s target `logits` (`[T, V]` FP32/BF16), returning a
/// lazy `[T]` `Int32` array of drawn vocabulary token IDs (`-1` on empty row).
pub fn submit_sampled_tree_rows(
    logits: &MxArray,
    sampled_tree: &SampledVerifyTree,
    config: SamplingConfig,
    rng: &mut dyn rand::Rng,
) -> Result<MxArray> {
    let (logits_arg, rows, cand_width, temperature, top_k, top_p, min_p) =
        prepare_sampled_tree_rows_inputs(logits, sampled_tree, config)?;

    let child_uniforms_host: Vec<f32> = (0..rows * SAMPLED_TREE_MAX_CHILDREN)
        .map(|_| rng.random::<f32>())
        .collect();
    let residual_uniforms_host: Vec<f32> = (0..rows).map(|_| rng.random::<f32>()).collect();

    dispatch_sampled_tree_rows_packed(
        &logits_arg,
        rows,
        cand_width,
        &sampled_tree.candidate_ids,
        &sampled_tree.candidate_probs,
        &sampled_tree.child_draws,
        &child_uniforms_host,
        &residual_uniforms_host,
        temperature,
        top_k,
        top_p,
        min_p,
        "dflash2_sampled_tree_rows",
        "sampled tree rows",
    )
}

/// Queue exact GPU lossless rejection sampling over a 1D point-mass SAM chain
/// `chain_tokens = [anchor, sam_0, ..., sam_{k-1}]` (`rows = k + 1 <= 64`)
/// against target `logits` (`[rows, V]` FP32/BF16): each row `r < k` tests
/// `candidate_ids = [chain_tokens[r + 1]]`, `candidate_probs = [1.0]` (accepts
/// with exact probability `p_target(sam_r)`, else draws from the normalized
/// residual over `V \ {sam_r}`), and the bonus tail row `r == k` draws directly
/// from `p_target`. Returns a lazy `[rows]` `Int32` array of drawn token IDs
/// (`-1` on empty row).
pub fn submit_sampled_point_mass_chain_rows(
    logits: &MxArray,
    chain_tokens: &[u32],
    config: SamplingConfig,
    rng: &mut dyn rand::Rng,
) -> Result<MxArray> {
    let rows = chain_tokens.len();
    if rows == 0 || rows > SAMPLED_TREE_MAX_BATCH_ROWS {
        return Err(Error::from_reason(format!(
            "sampled point-mass chain invalid rows={rows} (must be 1..={SAMPLED_TREE_MAX_BATCH_ROWS})"
        )));
    }
    let ndim = logits.ndim()?;
    if ndim < 2 {
        return Err(Error::from_reason(format!(
            "sampled point-mass chain expected >= 2D logits, got {ndim}D"
        )));
    }
    let vocab = logits.shape_at(ndim - 1)?;
    if vocab <= 0 || vocab > SAMPLED_TREE_MAX_VOCAB || logits.size()? != rows as u64 * vocab as u64
    {
        return Err(Error::from_reason(format!(
            "sampled point-mass chain logits shape mismatch: rows={rows}, vocab={vocab}"
        )));
    }

    let temperature = config.temperature.unwrap_or(1.0) as f32;
    let top_k = config.top_k.unwrap_or(0);
    let top_p = config.top_p.unwrap_or(1.0) as f32;
    let min_p = config.min_p.unwrap_or(0.0) as f32;
    if !temperature.is_finite() || is_greedy_temperature(f64::from(temperature)) {
        return Err(Error::from_reason(format!(
            "sampled point-mass chain requires positive non-greedy temperature, got {temperature}"
        )));
    }
    if !(0..=SAMPLED_TREE_MAX_TOP_K).contains(&top_k) {
        return Err(Error::from_reason(format!(
            "sampled point-mass chain top_k={top_k} outside 0..={SAMPLED_TREE_MAX_TOP_K}"
        )));
    }
    if !top_p.is_finite() || !min_p.is_finite() {
        return Err(Error::from_reason(format!(
            "sampled point-mass chain requires finite top_p/min_p, got top_p={top_p}, min_p={min_p}"
        )));
    }
    if !sampled_tree_kernel_supported() {
        return Err(Error::from_reason(
            "sampled point-mass chain kernel is not supported on this device",
        ));
    }

    let mut candidate_ids = vec![-1i32; rows];
    let mut candidate_probs = vec![0.0f32; rows];
    let mut child_draws = vec![SAMPLED_TREE_NO_DRAW; rows * SAMPLED_TREE_MAX_CHILDREN];
    for r in 0..rows.saturating_sub(1) {
        let next_tok = chain_tokens[r + 1];
        if i64::from(next_tok) >= vocab {
            return Err(Error::from_reason(format!(
                "sampled point-mass chain token {next_tok} >= vocab {vocab}"
            )));
        }
        candidate_ids[r] = next_tok as i32;
        candidate_probs[r] = 1.0f32;
        child_draws[r * SAMPLED_TREE_MAX_CHILDREN] = 0;
    }

    let logits_2d = logits.reshape(&[rows as i64, vocab])?;
    let logits_dtype = logits_2d.dtype()?;
    let logits_arg = if logits_dtype == DType::Float32
        || ((crate::accelerator::metal_ops_available() || crate::accelerator::cuda_ops_available())
            && logits_dtype == DType::BFloat16)
    {
        logits_2d
    } else {
        logits_2d.astype(DType::Float32)?
    };

    let child_uniforms_host: Vec<f32> = (0..rows * SAMPLED_TREE_MAX_CHILDREN)
        .map(|_| rng.random::<f32>())
        .collect();
    let residual_uniforms_host: Vec<f32> = (0..rows).map(|_| rng.random::<f32>()).collect();

    dispatch_sampled_tree_rows_packed(
        &logits_arg,
        rows,
        1,
        &candidate_ids,
        &candidate_probs,
        &child_draws,
        &child_uniforms_host,
        &residual_uniforms_host,
        temperature,
        top_k,
        top_p,
        min_p,
        "dflash2_sampled_chain_rows",
        "sampled point-mass chain rows",
    )
}

/// Queue ONE batched GPU multi-child rejection sampling dispatch across `L >= 2`
/// [`SampledVerifyTree`] lanes sharing identical `config` over concatenated
/// target `logits` (`[sum(T_l), V]` FP32/BF16), returning a lazy `[sum(T_l)]`
/// `Int32` array of drawn vocabulary token IDs (`-1` on empty row).
///
/// Validates ALL inputs before invoking `draw_lane_uniforms`, so every lane's
/// RNG state remains untouched on validation error. Calls
/// `draw_lane_uniforms(lane_idx, lane_rows)` strictly in `0..sampled_trees.len()`
/// order, expecting `(child_uniforms[lane_rows * 4], residual_uniforms[lane_rows])`.
pub fn submit_sampled_tree_rows_batched(
    logits: &MxArray,
    sampled_trees: &[&SampledVerifyTree],
    config: SamplingConfig,
    mut draw_lane_uniforms: impl FnMut(usize, usize) -> Result<(Vec<f32>, Vec<f32>)>,
) -> Result<MxArray> {
    if sampled_trees.len() < 2 {
        return Err(Error::from_reason(format!(
            "batched sampled tree rows requires at least 2 lanes, got {}",
            sampled_trees.len()
        )));
    }

    let mut total_rows = 0usize;
    let mut max_c = 0usize;
    for (idx, st) in sampled_trees.iter().enumerate() {
        let rows = st.tree.len();
        let cw = st.candidates_width;
        if rows == 0 || rows > MAX_TREE_NODES || cw == 0 || cw > SAMPLED_TREE_MAX_CANDIDATES {
            return Err(Error::from_reason(format!(
                "batched sampled tree rows lane {idx} invalid dimensions: rows={rows} cand_width={cw}"
            )));
        }
        if st.candidate_ids.len() != rows * cw
            || st.candidate_probs.len() != rows * cw
            || st.child_draws.len() != rows * SAMPLED_TREE_MAX_CHILDREN
        {
            return Err(Error::from_reason(format!(
                "batched sampled tree rows lane {idx} buffer length mismatch: rows={rows} cand_width={cw}"
            )));
        }
        total_rows = total_rows.saturating_add(rows);
        max_c = max_c.max(cw);
    }
    if total_rows == 0 || total_rows > SAMPLED_TREE_MAX_BATCH_ROWS {
        return Err(Error::from_reason(format!(
            "batched sampled tree rows total_rows={total_rows} outside 1..={SAMPLED_TREE_MAX_BATCH_ROWS}"
        )));
    }

    let ndim = logits.ndim()?;
    if ndim < 2 {
        return Err(Error::from_reason(format!(
            "batched sampled tree rows expected >= 2D logits, got {ndim}D"
        )));
    }
    let vocab = logits.shape_at(ndim - 1)?;
    if vocab <= 0
        || vocab > SAMPLED_TREE_MAX_VOCAB
        || logits.size()? != total_rows as u64 * vocab as u64
    {
        return Err(Error::from_reason(format!(
            "batched sampled tree rows logits shape mismatch: total_rows={total_rows}, vocab={vocab}"
        )));
    }
    let logits_dtype = logits.dtype()?;
    if logits_dtype != DType::Float32 && logits_dtype != DType::BFloat16 {
        return Err(Error::from_reason(format!(
            "batched sampled tree rows expected Float32 or BFloat16 logits, got {logits_dtype:?}"
        )));
    }

    let temperature = config.temperature.unwrap_or(1.0) as f32;
    let top_k = config.top_k.unwrap_or(0);
    let top_p = config.top_p.unwrap_or(1.0) as f32;
    let min_p = config.min_p.unwrap_or(0.0) as f32;
    if !temperature.is_finite() || is_greedy_temperature(f64::from(temperature)) {
        return Err(Error::from_reason(format!(
            "batched sampled tree rows require positive non-greedy temperature, got {temperature}"
        )));
    }
    if !(0..=SAMPLED_TREE_MAX_TOP_K).contains(&top_k) {
        return Err(Error::from_reason(format!(
            "batched sampled tree rows top_k={top_k} outside 0..={SAMPLED_TREE_MAX_TOP_K}"
        )));
    }
    if !top_p.is_finite() || !min_p.is_finite() {
        return Err(Error::from_reason(format!(
            "batched sampled tree rows require finite top_p/min_p, got top_p={top_p}, min_p={min_p}"
        )));
    }
    if !sampled_tree_kernel_supported() {
        return Err(Error::from_reason(
            "batched sampled tree rows kernel is not supported on this device",
        ));
    }

    let logits_2d = logits.reshape(&[total_rows as i64, vocab])?;
    let logits_arg = if logits_dtype == DType::Float32
        || ((crate::accelerator::metal_ops_available() || crate::accelerator::cuda_ops_available())
            && logits_dtype == DType::BFloat16)
    {
        logits_2d
    } else {
        logits_2d.astype(DType::Float32)?
    };

    // Concatenate per-lane candidate & child-draw tables, padding narrower lanes
    // up to `max_c` with sentinel `(-1, 0.0)` matching kernel skipping rules.
    let mut cand_ids_all = Vec::with_capacity(total_rows * max_c);
    let mut cand_probs_all = Vec::with_capacity(total_rows * max_c);
    let mut child_draws_all = Vec::with_capacity(total_rows * SAMPLED_TREE_MAX_CHILDREN);
    for st in sampled_trees {
        let rows = st.tree.len();
        let cw = st.candidates_width;
        if cw == max_c {
            cand_ids_all.extend_from_slice(&st.candidate_ids);
            cand_probs_all.extend_from_slice(&st.candidate_probs);
            child_draws_all.extend_from_slice(&st.child_draws);
        } else {
            let pad = max_c - cw;
            for r in 0..rows {
                cand_ids_all.extend_from_slice(&st.candidate_ids[r * cw..(r + 1) * cw]);
                cand_ids_all.extend(std::iter::repeat_n(-1i32, pad));
                cand_probs_all.extend_from_slice(&st.candidate_probs[r * cw..(r + 1) * cw]);
                cand_probs_all.extend(std::iter::repeat_n(0.0f32, pad));
            }
            // Sanitize any out-of-range child draw index (`>= cw`) to `SAMPLED_TREE_NO_DRAW`
            // so widening `candidates_width` to `max_c` stays bit-exact with solo dispatch.
            child_draws_all.extend(st.child_draws.iter().map(|&d| {
                if d >= 0 && (d as usize) < cw {
                    d
                } else {
                    SAMPLED_TREE_NO_DRAW
                }
            }));
        }
    }

    // Draw per-lane uniforms strictly in `0..sampled_trees.len()` order only
    // after all validation and tensor assembly succeeded.
    let mut child_uniforms_all = Vec::with_capacity(total_rows * SAMPLED_TREE_MAX_CHILDREN);
    let mut residual_uniforms_all = Vec::with_capacity(total_rows);
    for (idx, st) in sampled_trees.iter().enumerate() {
        let t_l = st.tree.len();
        let (cu, ru) = draw_lane_uniforms(idx, t_l)?;
        let expected_cu = t_l * SAMPLED_TREE_MAX_CHILDREN;
        if cu.len() != expected_cu || ru.len() != t_l {
            return Err(Error::from_reason(format!(
                "batched sampled tree rows lane {idx} uniform length mismatch: child={} (expected {expected_cu}), residual={} (expected {t_l})",
                cu.len(),
                ru.len()
            )));
        }
        child_uniforms_all.extend_from_slice(&cu);
        residual_uniforms_all.extend_from_slice(&ru);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    {
        TEST_SAMPLED_TREE_BATCHED_POST_DRAW_ATTEMPTS.with(|c| c.set(c.get() + 1));
        if TEST_FAIL_NEXT_SAMPLED_TREE_BATCHED_SUBMIT.with(|c| c.replace(false)) {
            return Err(Error::from_reason(
                "injected batched sampled tree rows post-draw submit failure for test",
            ));
        }
    }

    let drawn = dispatch_sampled_tree_rows_packed(
        &logits_arg,
        total_rows,
        max_c,
        &cand_ids_all,
        &cand_probs_all,
        &child_draws_all,
        &child_uniforms_all,
        &residual_uniforms_all,
        temperature,
        top_k,
        top_p,
        min_p,
        "dflash2_sampled_tree_rows_batched",
        "batched sampled tree rows",
    )?;
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(|c| c.set(c.get() + 1));
    Ok(drawn)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_sampled_tree_rows_sparse_packed(
    top_ids: &MxArray,
    top_vals: &MxArray,
    masses: &MxArray,
    vocab: i32,
    rows: usize,
    cand_width: usize,
    candidate_ids: &[i32],
    candidate_probs: &[f32],
    child_draws: &[i32],
    child_uniforms: &[f32],
    residual_uniforms: &[f32],
    temperature: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
    handle_label: &'static str,
    err_prefix: &'static str,
) -> Result<MxArray> {
    let est_words = rows * (2 * cand_width + 2 * SAMPLED_TREE_MAX_CHILDREN + 1) + 20;
    let mut builder = PackedU32Builder::with_capacity(est_words, 5);
    let cand_ids_slot = builder.push_i32(candidate_ids, &[rows as i64, cand_width as i64])?;
    let cand_probs_slot = builder.push_f32(candidate_probs, &[rows as i64, cand_width as i64])?;
    let child_draws_slot = builder.push_i32(
        child_draws,
        &[rows as i64, SAMPLED_TREE_MAX_CHILDREN as i64],
    )?;
    let child_uniforms_slot = builder.push_f32(
        child_uniforms,
        &[rows as i64, SAMPLED_TREE_MAX_CHILDREN as i64],
    )?;
    let residual_uniforms_slot = builder.push_f32(residual_uniforms, &[rows as i64])?;
    let views = builder.finish()?;

    let mut output = std::ptr::null_mut();
    let taken = unsafe {
        mlx_sys::mlx_dflash2_sampled_tree_rows_sparse(
            top_ids.handle.0,
            top_vals.handle.0,
            masses.handle.0,
            vocab,
            views[cand_ids_slot.index()].handle.0,
            views[cand_probs_slot.index()].handle.0,
            views[child_draws_slot.index()].handle.0,
            views[child_uniforms_slot.index()].handle.0,
            views[residual_uniforms_slot.index()].handle.0,
            temperature,
            top_k,
            top_p,
            min_p,
            &mut output,
        )
    };
    if taken != 1 {
        return Err(Error::from_reason(format!(
            "{err_prefix} kernel refused checked dispatch (status={taken})"
        )));
    }
    MxArray::from_handle(output, handle_label)
}

#[allow(clippy::too_many_arguments)]
fn validate_sampled_tree_sparse_tensors(
    top_ids: &MxArray,
    top_vals: &MxArray,
    masses: &MxArray,
    vocab: usize,
    rows: usize,
    config: SamplingConfig,
    err_prefix: &'static str,
) -> Result<(i32, f32, i32, f32, f32)> {
    let vocab_i64 = i64::try_from(vocab).unwrap_or(0);
    if vocab_i64 <= 0 || vocab_i64 > SAMPLED_TREE_MAX_VOCAB {
        return Err(Error::from_reason(format!(
            "{err_prefix} invalid vocab={vocab}"
        )));
    }
    let temperature = config.temperature.unwrap_or(1.0) as f32;
    let top_k = config.top_k.unwrap_or(0);
    let top_p = config.top_p.unwrap_or(1.0) as f32;
    let min_p = config.min_p.unwrap_or(0.0) as f32;
    if !temperature.is_finite() || is_greedy_temperature(f64::from(temperature)) {
        return Err(Error::from_reason(format!(
            "{err_prefix} require positive non-greedy temperature, got {temperature}"
        )));
    }
    if !(1..=SAMPLED_TREE_MAX_TOP_K).contains(&top_k) {
        return Err(Error::from_reason(format!(
            "{err_prefix} top_k={top_k} outside 1..={SAMPLED_TREE_MAX_TOP_K}"
        )));
    }
    if !top_p.is_finite() || !min_p.is_finite() {
        return Err(Error::from_reason(format!(
            "{err_prefix} require finite top_p/min_p, got top_p={top_p}, min_p={min_p}"
        )));
    }
    let rows_i64 = rows as i64;
    let top_k_i64 = i64::from(top_k);
    if top_ids.ndim()? != 2
        || top_ids.dtype()? != DType::Int32
        || top_ids.shape_at(0)? != rows_i64
        || top_ids.shape_at(1)? != top_k_i64
    {
        return Err(Error::from_reason(format!(
            "{err_prefix} top_ids must be Int32 [{rows}, {top_k}]"
        )));
    }
    if top_vals.ndim()? != 2
        || top_vals.dtype()? != DType::Float32
        || top_vals.shape_at(0)? != rows_i64
        || top_vals.shape_at(1)? != top_k_i64
    {
        return Err(Error::from_reason(format!(
            "{err_prefix} top_vals must be Float32 [{rows}, {top_k}]"
        )));
    }
    if masses.ndim()? != 2
        || masses.dtype()? != DType::Uint32
        || masses.shape_at(0)? != rows_i64
        || masses.shape_at(1)? != 3
    {
        return Err(Error::from_reason(format!(
            "{err_prefix} masses must be Uint32 [{rows}, 3]"
        )));
    }
    if !sampled_tree_sparse_kernel_supported() {
        return Err(Error::from_reason(format!(
            "{err_prefix} kernel is not supported on this device"
        )));
    }
    Ok((vocab_i64 as i32, temperature, top_k, top_p, min_p))
}

fn prepare_sampled_tree_rows_sparse_inputs(
    top_ids: &MxArray,
    top_vals: &MxArray,
    masses: &MxArray,
    vocab: usize,
    sampled_tree: &SampledVerifyTree,
    config: SamplingConfig,
) -> Result<(i32, usize, usize, f32, i32, f32, f32)> {
    let rows = sampled_tree.tree.len();
    let cand_width = sampled_tree.candidates_width;
    if rows == 0
        || rows > MAX_TREE_NODES
        || cand_width == 0
        || cand_width > SAMPLED_TREE_MAX_CANDIDATES
    {
        return Err(Error::from_reason(format!(
            "sparse sampled tree rows invalid dimensions: rows={rows} cand_width={cand_width}"
        )));
    }
    if sampled_tree.candidate_ids.len() != rows * cand_width
        || sampled_tree.candidate_probs.len() != rows * cand_width
        || sampled_tree.child_draws.len() != rows * SAMPLED_TREE_MAX_CHILDREN
    {
        return Err(Error::from_reason(format!(
            "sparse sampled tree rows buffer length mismatch: rows={rows} cand_width={cand_width}"
        )));
    }
    let (vocab_i32, temperature, top_k, top_p, min_p) = validate_sampled_tree_sparse_tensors(
        top_ids,
        top_vals,
        masses,
        vocab,
        rows,
        config,
        "sparse sampled tree rows",
    )?;
    Ok((
        vocab_i32,
        rows,
        cand_width,
        temperature,
        top_k,
        top_p,
        min_p,
    ))
}

/// Zero-DRAM counterpart to [`submit_sampled_tree_rows_with_uniforms`] consuming
/// pre-selected `(top_ids [T, top_k] i32, top_vals [T, top_k] f32, masses [T, 3] u32)`.
#[allow(clippy::too_many_arguments)]
pub fn submit_sampled_tree_rows_sparse_with_uniforms(
    top_ids: &MxArray,
    top_vals: &MxArray,
    masses: &MxArray,
    vocab: usize,
    sampled_tree: &SampledVerifyTree,
    config: SamplingConfig,
    child_uniforms: &[f32],
    residual_uniforms: &[f32],
) -> Result<MxArray> {
    let (vocab_i32, rows, cand_width, temperature, top_k, top_p, min_p) =
        prepare_sampled_tree_rows_sparse_inputs(
            top_ids,
            top_vals,
            masses,
            vocab,
            sampled_tree,
            config,
        )?;
    let expected_cu = rows * SAMPLED_TREE_MAX_CHILDREN;
    if child_uniforms.len() != expected_cu || residual_uniforms.len() != rows {
        return Err(Error::from_reason(format!(
            "sparse sampled tree rows uniform length mismatch: child={} (expected {expected_cu}), residual={} (expected {rows})",
            child_uniforms.len(),
            residual_uniforms.len()
        )));
    }
    dispatch_sampled_tree_rows_sparse_packed(
        top_ids,
        top_vals,
        masses,
        vocab_i32,
        rows,
        cand_width,
        &sampled_tree.candidate_ids,
        &sampled_tree.candidate_probs,
        &sampled_tree.child_draws,
        child_uniforms,
        residual_uniforms,
        temperature,
        top_k,
        top_p,
        min_p,
        "dflash2_sampled_tree_rows_sparse",
        "sparse sampled tree rows",
    )
}

/// Zero-DRAM counterpart to [`submit_sampled_tree_rows`] consuming pre-selected
/// `(top_ids [T, top_k] i32, top_vals [T, top_k] f32, masses [T, 3] u32)`.
#[allow(clippy::too_many_arguments)]
pub fn submit_sampled_tree_rows_sparse(
    top_ids: &MxArray,
    top_vals: &MxArray,
    masses: &MxArray,
    vocab: usize,
    sampled_tree: &SampledVerifyTree,
    config: SamplingConfig,
    rng: &mut dyn rand::Rng,
) -> Result<MxArray> {
    let (vocab_i32, rows, cand_width, temperature, top_k, top_p, min_p) =
        prepare_sampled_tree_rows_sparse_inputs(
            top_ids,
            top_vals,
            masses,
            vocab,
            sampled_tree,
            config,
        )?;
    let child_uniforms_host: Vec<f32> = (0..rows * SAMPLED_TREE_MAX_CHILDREN)
        .map(|_| rng.random::<f32>())
        .collect();
    let residual_uniforms_host: Vec<f32> = (0..rows).map(|_| rng.random::<f32>()).collect();
    dispatch_sampled_tree_rows_sparse_packed(
        top_ids,
        top_vals,
        masses,
        vocab_i32,
        rows,
        cand_width,
        &sampled_tree.candidate_ids,
        &sampled_tree.candidate_probs,
        &sampled_tree.child_draws,
        &child_uniforms_host,
        &residual_uniforms_host,
        temperature,
        top_k,
        top_p,
        min_p,
        "dflash2_sampled_tree_rows_sparse",
        "sparse sampled tree rows",
    )
}

/// Zero-DRAM counterpart to [`submit_sampled_tree_rows_batched`] consuming
/// pre-selected `(top_ids [sum(T_l), top_k] i32, top_vals [sum(T_l), top_k] f32,
/// masses [sum(T_l), 3] u32)` across `L >= 2` lanes sharing identical `config`.
///
/// Validates ALL inputs before invoking `draw_lane_uniforms`, preserving every
/// lane's RNG state on validation error.
#[allow(clippy::too_many_arguments)]
pub fn submit_sampled_tree_rows_sparse_batched(
    top_ids: &MxArray,
    top_vals: &MxArray,
    masses: &MxArray,
    vocab: usize,
    sampled_trees: &[&SampledVerifyTree],
    config: SamplingConfig,
    mut draw_lane_uniforms: impl FnMut(usize, usize) -> Result<(Vec<f32>, Vec<f32>)>,
) -> Result<MxArray> {
    if sampled_trees.len() < 2 {
        return Err(Error::from_reason(format!(
            "batched sparse sampled tree rows requires at least 2 lanes, got {}",
            sampled_trees.len()
        )));
    }
    let mut total_rows = 0usize;
    let mut max_c = 0usize;
    for (idx, st) in sampled_trees.iter().enumerate() {
        let rows = st.tree.len();
        let cw = st.candidates_width;
        if rows == 0 || rows > MAX_TREE_NODES || cw == 0 || cw > SAMPLED_TREE_MAX_CANDIDATES {
            return Err(Error::from_reason(format!(
                "batched sparse sampled tree rows lane {idx} invalid dimensions: rows={rows} cand_width={cw}"
            )));
        }
        if st.candidate_ids.len() != rows * cw
            || st.candidate_probs.len() != rows * cw
            || st.child_draws.len() != rows * SAMPLED_TREE_MAX_CHILDREN
        {
            return Err(Error::from_reason(format!(
                "batched sparse sampled tree rows lane {idx} buffer length mismatch: rows={rows} cand_width={cw}"
            )));
        }
        total_rows = total_rows.saturating_add(rows);
        max_c = max_c.max(cw);
    }
    if total_rows == 0 || total_rows > SAMPLED_TREE_MAX_BATCH_ROWS {
        return Err(Error::from_reason(format!(
            "batched sparse sampled tree rows total_rows={total_rows} outside 1..={SAMPLED_TREE_MAX_BATCH_ROWS}"
        )));
    }
    let (vocab_i32, temperature, top_k, top_p, min_p) = validate_sampled_tree_sparse_tensors(
        top_ids,
        top_vals,
        masses,
        vocab,
        total_rows,
        config,
        "batched sparse sampled tree rows",
    )?;

    let mut cand_ids_all = Vec::with_capacity(total_rows * max_c);
    let mut cand_probs_all = Vec::with_capacity(total_rows * max_c);
    let mut child_draws_all = Vec::with_capacity(total_rows * SAMPLED_TREE_MAX_CHILDREN);
    for st in sampled_trees {
        let rows = st.tree.len();
        let cw = st.candidates_width;
        if cw == max_c {
            cand_ids_all.extend_from_slice(&st.candidate_ids);
            cand_probs_all.extend_from_slice(&st.candidate_probs);
            child_draws_all.extend_from_slice(&st.child_draws);
        } else {
            let pad = max_c - cw;
            for r in 0..rows {
                cand_ids_all.extend_from_slice(&st.candidate_ids[r * cw..(r + 1) * cw]);
                cand_ids_all.extend(std::iter::repeat_n(-1i32, pad));
                cand_probs_all.extend_from_slice(&st.candidate_probs[r * cw..(r + 1) * cw]);
                cand_probs_all.extend(std::iter::repeat_n(0.0f32, pad));
            }
            child_draws_all.extend(st.child_draws.iter().map(|&d| {
                if d >= 0 && (d as usize) < cw {
                    d
                } else {
                    SAMPLED_TREE_NO_DRAW
                }
            }));
        }
    }

    let mut child_uniforms_all = Vec::with_capacity(total_rows * SAMPLED_TREE_MAX_CHILDREN);
    let mut residual_uniforms_all = Vec::with_capacity(total_rows);
    for (idx, st) in sampled_trees.iter().enumerate() {
        let t_l = st.tree.len();
        let (cu, ru) = draw_lane_uniforms(idx, t_l)?;
        let expected_cu = t_l * SAMPLED_TREE_MAX_CHILDREN;
        if cu.len() != expected_cu || ru.len() != t_l {
            return Err(Error::from_reason(format!(
                "batched sparse sampled tree rows lane {idx} uniform length mismatch: child={} (expected {expected_cu}), residual={} (expected {t_l})",
                cu.len(),
                ru.len()
            )));
        }
        child_uniforms_all.extend_from_slice(&cu);
        residual_uniforms_all.extend_from_slice(&ru);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    {
        TEST_SAMPLED_TREE_BATCHED_POST_DRAW_ATTEMPTS.with(|c| c.set(c.get() + 1));
        if TEST_FAIL_NEXT_SAMPLED_TREE_BATCHED_SUBMIT.with(|c| c.replace(false)) {
            return Err(Error::from_reason(
                "injected batched sparse sampled tree rows post-draw submit failure for test",
            ));
        }
    }

    let drawn = dispatch_sampled_tree_rows_sparse_packed(
        top_ids,
        top_vals,
        masses,
        vocab_i32,
        total_rows,
        max_c,
        &cand_ids_all,
        &cand_probs_all,
        &child_draws_all,
        &child_uniforms_all,
        &residual_uniforms_all,
        temperature,
        top_k,
        top_p,
        min_p,
        "dflash2_sampled_tree_rows_sparse_batched",
        "batched sparse sampled tree rows",
    )?;
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(|c| c.set(c.get() + 1));
    Ok(drawn)
}

/// Outcome of [`walk_sampled_tree`]: the valid accepted prefix (`emitted_tokens.len() >= 1`,
/// `accepted_nodes.len() == emitted_tokens.len()`) plus an optional deferred empty-row error
/// when a **non-root** child matched by the last emitted token returned the `-1` sentinel
/// (`SAMPLED_TREE_NO_DRAW`).
///
/// Callers that apply post-walk stop/budget/repetition/cancel clamping ignore
/// `trailing_empty_row_error` when the cycle already stopped or cut within `walk.emitted_tokens`;
/// otherwise they abort the open verify tree and surface this error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampledTreeWalk {
    pub walk: TreeWalkResult,
    pub trailing_empty_row_error: Option<String>,
}

/// Walk `tree` from root `0` using per-node drawn token IDs (`-1` marks an
/// empty target distribution row).
///
/// - If root row `0` itself is `< 0`, returns `Err` immediately because no
///   valid token was drawn.
/// - Stops immediately once a terminal stop token (`stop_tokens`, i.e. `eos_id`
///   or `extra_eos_ids`) is emitted so the walk never steps into post-EOS child rows.
/// - If a **non-root** child `c` matched by `next_tok` has `drawn_tokens[c] < 0`,
///   stops walking cleanly (without pushing `c` into `accepted_nodes`) and returns
///   the valid non-empty accepted prefix together with
///   `trailing_empty_row_error: Some(...)` so callers can apply post-walk
///   stop/budget/repetition/cancel clamping before deciding whether `c` was needed.
/// - Unvisited branches with `-1` are cleanly ignored.
pub fn walk_sampled_tree(
    tree: &VerifyTree,
    drawn_tokens: &[i32],
    stop_tokens: &[u32],
) -> Result<SampledTreeWalk> {
    if drawn_tokens.len() != tree.tokens.len() {
        return Err(Error::from_reason(format!(
            "walk_sampled_tree drawn_tokens length ({}) != tree length ({})",
            drawn_tokens.len(),
            tree.tokens.len()
        )));
    }
    if tree.tokens.is_empty() {
        return Err(Error::from_reason(
            "walk_sampled_tree requires non-empty VerifyTree",
        ));
    }

    let mut cur = 0usize;
    let mut accepted_nodes = Vec::with_capacity(tree.tokens.len());
    let mut emitted_tokens = Vec::with_capacity(tree.tokens.len());
    accepted_nodes.push(0);

    let next_anchor;
    let mut trailing_empty_row_error: Option<String> = None;
    loop {
        let raw_tok = drawn_tokens[cur];
        if raw_tok < 0 {
            return Err(Error::from_reason(
                "speculative target distribution has no positive probability mass",
            ));
        }
        let next_tok = raw_tok as u32;
        emitted_tokens.push(next_tok);
        if stop_tokens.contains(&next_tok) {
            next_anchor = next_tok;
            break;
        }
        let child = ((cur + 1)..tree.tokens.len())
            .find(|&c| tree.parent[c] == cur as i32 && tree.tokens[c] == next_tok);
        match child {
            Some(c) => {
                if drawn_tokens[c] < 0 {
                    trailing_empty_row_error = Some(
                        "speculative target distribution has no positive probability mass"
                            .to_string(),
                    );
                    next_anchor = next_tok;
                    break;
                }
                cur = c;
                accepted_nodes.push(c);
            }
            None => {
                next_anchor = next_tok;
                break;
            }
        }
    }

    let is_contiguous_prefix = accepted_nodes
        .iter()
        .enumerate()
        .all(|(k, &node)| node == k);

    Ok(SampledTreeWalk {
        walk: TreeWalkResult {
            accepted_nodes,
            emitted_tokens,
            next_anchor,
            is_contiguous_prefix,
        },
        trailing_empty_row_error,
    })
}

/// Walk a 1D chain (`chain_tokens = [anchor, draft_0, ..., draft_{k-1}]`) using
/// per-row drawn token IDs from [`submit_sampled_point_mass_chain_rows`],
/// mirroring [`walk_sampled_tree`]'s exact stop-token and deferred empty-row
/// semantics.
pub fn walk_sampled_chain(
    chain_tokens: &[u32],
    drawn_tokens: &[i32],
    stop_tokens: &[u32],
) -> Result<SampledTreeWalk> {
    if drawn_tokens.len() != chain_tokens.len() {
        return Err(Error::from_reason(format!(
            "walk_sampled_chain drawn_tokens length ({}) != chain length ({})",
            drawn_tokens.len(),
            chain_tokens.len()
        )));
    }
    if chain_tokens.is_empty() {
        return Err(Error::from_reason(
            "walk_sampled_chain requires non-empty chain",
        ));
    }

    let mut cur = 0usize;
    let mut accepted_nodes = Vec::with_capacity(chain_tokens.len());
    let mut emitted_tokens = Vec::with_capacity(chain_tokens.len());
    accepted_nodes.push(0);

    let next_anchor;
    let mut trailing_empty_row_error: Option<String> = None;
    loop {
        let raw_tok = drawn_tokens[cur];
        if raw_tok < 0 {
            return Err(Error::from_reason(
                "speculative target distribution has no positive probability mass",
            ));
        }
        let next_tok = raw_tok as u32;
        emitted_tokens.push(next_tok);
        if stop_tokens.contains(&next_tok) {
            next_anchor = next_tok;
            break;
        }
        let next_idx = cur + 1;
        if next_idx < chain_tokens.len() && chain_tokens[next_idx] == next_tok {
            if drawn_tokens[next_idx] < 0 {
                trailing_empty_row_error = Some(
                    "speculative target distribution has no positive probability mass".to_string(),
                );
                next_anchor = next_tok;
                break;
            }
            cur = next_idx;
            accepted_nodes.push(next_idx);
        } else {
            next_anchor = next_tok;
            break;
        }
    }

    Ok(SampledTreeWalk {
        walk: TreeWalkResult {
            accepted_nodes,
            emitted_tokens,
            next_anchor,
            is_contiguous_prefix: true,
        },
        trailing_empty_row_error,
    })
}

/// Walk `tree` using the per-node drawn token IDs from `submit_sampled_tree_rows`,
/// returning both the valid accepted prefix and any deferred non-root empty-row error.
///
/// Updates `verify_budget` and `lookup_acceptance` in sampled mode (`samples = true`)
/// only when the walk completed cleanly (`trailing_empty_row_error.is_none()`) so a
/// walk paused before a `-1` child row never records a spurious draft rejection.
pub fn finalize_sampled_tree_walk_deferred(
    tree: &VerifyTree,
    drawn_tokens: &[i32],
    stop_tokens: &[u32],
    lookup: &TreeLookupQuery,
    lattice: &DraftLattice,
    verify_budget: &mut VerifyBudget,
    lookup_acceptance: &mut LookupAcceptance,
) -> Result<(SampledTreeWalk, usize)> {
    let walked = walk_sampled_tree(tree, drawn_tokens, stop_tokens)?;
    let mut lookup_accepted = 0usize;

    if walked.trailing_empty_row_error.is_none() {
        let labels = tree.budget_labels(&walked.walk.emitted_tokens);
        verify_budget.observe(true, &labels);

        if lookup.lookup_len > 0 {
            let proposals = &lookup.proposals[..lookup.lookup_len];
            let outcome = tree.lookup_outcome(proposals, &walked.walk.emitted_tokens, lattice);
            lookup_acceptance.observe(true, lookup.match_len, &outcome.verified, outcome.accepted);
            lookup_accepted = outcome.accepted;
        }
    }

    Ok((walked, lookup_accepted))
}

/// Walk `tree` using the per-node drawn token IDs from `submit_sampled_tree_rows`,
/// update `verify_budget` and `lookup_acceptance` in sampled mode (`samples = true`),
/// and return `Ok((walk, lookup_accepted))`.
///
/// When called inside [`crate::engine::dspark_turn::run_dspark_turn`]'s active tree
/// verification guard, a deferred non-root empty-row error is handed to the engine
/// loop so post-walk stop/budget/repetition/cancel clamping runs before failing;
/// outside that guard, the error is surfaced immediately.
pub fn finalize_sampled_tree_walk(
    tree: &VerifyTree,
    drawn_tokens: &[i32],
    stop_tokens: &[u32],
    lookup: &TreeLookupQuery,
    lattice: &DraftLattice,
    verify_budget: &mut VerifyBudget,
    lookup_acceptance: &mut LookupAcceptance,
) -> Result<(TreeWalkResult, usize)> {
    let (walked, lookup_accepted) = finalize_sampled_tree_walk_deferred(
        tree,
        drawn_tokens,
        stop_tokens,
        lookup,
        lattice,
        verify_budget,
        lookup_acceptance,
    )?;
    if let Some(err) = walked.trailing_empty_row_error {
        if crate::engine::dspark_turn::record_active_tree_trailing_empty_row_error(err.clone()) {
            return Ok((walked.walk, lookup_accepted));
        }
        return Err(Error::from_reason(err));
    }
    Ok((walked.walk, lookup_accepted))
}

#[cfg(test)]
mod inkling2_cost_model_tests {
    use super::*;

    #[test]
    fn inkling2_cost_model_calibrates_cuda_and_preserves_metal() {
        let defaults = Inkling2CostCurveOverrides::default();

        let metal_0 = defaults.calibrated_cost_model_for_backend(0, 16, false);
        assert!((metal_0.base_ms - 14.0).abs() < 1e-9);
        assert!((metal_0.slope_ms - 2.3).abs() < 1e-9);
        assert_eq!(metal_0.min_nodes, 4);
        assert!(!metal_0.bucketed);

        let cuda_0 = defaults.calibrated_cost_model_for_backend(0, 16, true);
        assert!((cuda_0.base_ms - 36.0).abs() < 1e-9);
        assert!((cuda_0.slope_ms - 1.41).abs() < 1e-9);
        assert_eq!(cuda_0.min_nodes, 4);
        assert!(cuda_0.bucketed);

        let cuda_75k = defaults.calibrated_cost_model_for_backend(75_000, 16, true);
        assert!((cuda_75k.base_ms - (36.0 + 0.09 * 75.0)).abs() < 1e-9);
        assert!((cuda_75k.slope_ms - 1.41).abs() < 1e-9);
        assert!(cuda_75k.bucketed);

        let overrides = Inkling2CostCurveOverrides {
            custom_base_ms: Some(42.0),
            custom_slope_ms: Some(1.75),
            custom_min_nodes: Some(6),
        };
        let custom_cuda = overrides.calibrated_cost_model_for_backend(10_000, 16, true);
        assert!((custom_cuda.base_ms - (42.0 + 0.9)).abs() < 1e-9);
        assert!((custom_cuda.slope_ms - 1.75).abs() < 1e-9);
        assert_eq!(custom_cuda.min_nodes, 6);
        assert!(custom_cuda.bucketed);
    }
}
