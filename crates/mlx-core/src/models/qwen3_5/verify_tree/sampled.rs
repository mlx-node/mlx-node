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

use crate::array::{DType, MxArray};
use crate::engine::params::ChatParams;
use crate::models::qwen3_5::verify_tree::{
    DraftLattice, LookupAcceptance, LookupAgreement, LookupIndex, MAX_LOOKUP_CHAIN, MAX_TREE_NODES,
    TreeCostModel, TreeWalkResult, VerifyBudget, VerifyTree, cuda::TreeLookupQuery,
};
use crate::sampling::{SamplingConfig, default_filter_order, is_greedy_temperature};

/// Maximum drawn children tested per tree node (matches `DFLASH2_ROWS_TREE_CHILDREN`).
pub(crate) const SAMPLED_TREE_MAX_CHILDREN: usize = 4;
/// Sentinel in `child_draws` marking no further drawn draft child at a node.
pub(crate) const SAMPLED_TREE_NO_DRAW: i32 = -1;
/// Maximum `top_k` supported by `dflash2_rows_tree_select` (`DFLASH2_ROWS_MAX_TOP_K`).
pub(crate) const SAMPLED_TREE_MAX_TOP_K: i32 = 256;
/// Maximum candidate width (`DFLASH2_ROWS_MAX_CANDIDATES`).
pub(crate) const SAMPLED_TREE_MAX_CANDIDATES: usize = 64;
/// Maximum vocabulary size supported by `dflash2_rows_tree_*`.
const SAMPLED_TREE_MAX_VOCAB: i64 = 1 << 24;

/// Calibrated Inkling-2-Mini M5 Max MoE verify-tree step-cost parameters:
/// measured `M=1: 15.4 ms`, `M=8: 31.8 ms`, `M=16: 50.2 ms` (`slope ≈ 2.3 ms`,
/// `base ≈ 14.0 ms + 0.09 ms / 1k ctx`), allowing compact `4..6`-node trees on
/// uncertain cycles and `8..12..16`-node bushy/SAM trees when branching or
/// prompt lookup pays off.
pub(crate) const INKLING2_CALIBRATED_COST_BASE_MS: f64 = 14.0;
pub(crate) const INKLING2_CALIBRATED_COST_SLOPE_MS: f64 = 2.3;
pub(crate) const INKLING2_CALIBRATED_COST_CTX_MS_PER_1K: f64 = 0.09;
pub(crate) const INKLING2_CALIBRATED_MIN_NODES: usize = 4;

#[cfg(test)]
thread_local! {
    /// Test-only thread-local override for `MLX_INKLING2_SAMPLED_TREE` so
    /// parallel unit tests never race on process-global environment variables.
    pub(crate) static TEST_SAMPLED_TREE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Whether `MLX_INKLING2_SAMPLED_TREE` allows exact sampled multi-child verify
/// trees (defaults to `true`; `"0" | "false" | "off"` disables for A/B testing).
pub(crate) fn sampled_tree_enabled() -> bool {
    #[cfg(test)]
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
pub(crate) fn sampled_tree_kernel_supported() -> bool {
    unsafe { mlx_sys::mlx_dflash2_sampled_tree_supported() }
}

/// Whether exact sampled multi-child VerifyTree is enabled and supported on this GPU.
#[inline]
pub(crate) fn sampled_tree_active() -> bool {
    sampled_tree_enabled() && sampled_tree_kernel_supported()
}

/// Whether a turn's `ChatParams` can run on the exact sampled multi-child VerifyTree lane:
/// active GPU kernels, non-greedy finite temperature, neutral penalties, `top_k in 0..=256`,
/// and mlx-node's default filter order.
pub(crate) fn sampled_tree_params_supported(params: &ChatParams) -> bool {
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
pub(crate) struct Inkling2CostCurveOverrides {
    pub(crate) custom_base_ms: Option<f64>,
    pub(crate) custom_slope_ms: Option<f64>,
    pub(crate) custom_min_nodes: Option<usize>,
}

impl Inkling2CostCurveOverrides {
    pub(crate) fn from_env() -> Self {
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

    /// Context-aware calibrated M5 Max MoE [`TreeCostModel`] at `anchor_pos`.
    pub(crate) fn calibrated_cost_model(
        &self,
        anchor_pos: u32,
        max_tree_rows: usize,
    ) -> TreeCostModel {
        let ctx_k = f64::from(anchor_pos) / 1000.0;
        let base_ms = self
            .custom_base_ms
            .unwrap_or(INKLING2_CALIBRATED_COST_BASE_MS)
            + INKLING2_CALIBRATED_COST_CTX_MS_PER_1K * ctx_k;
        let slope_ms = self
            .custom_slope_ms
            .unwrap_or(INKLING2_CALIBRATED_COST_SLOPE_MS);
        let min_nodes = self
            .custom_min_nodes
            .unwrap_or(INKLING2_CALIBRATED_MIN_NODES)
            .clamp(1, max_tree_rows.max(1));
        TreeCostModel {
            base_ms,
            slope_ms,
            min_nodes,
            bucketed: false,
        }
    }
}

/// DFS-preorder sampled multi-child verification tree (`T in 1..=16`) plus the
/// per-node draft distributions `q_T` and without-replacement drawn child slots
/// consumed by `dflash2_rows_tree_select` / `dflash2_rows_tree_finalize`.
#[derive(Clone, Debug)]
pub(crate) struct SampledVerifyTree {
    pub(crate) tree: VerifyTree,
    /// Candidate columns per node (`1..=64`, typically `lattice.top_k == 16`).
    pub(crate) candidates_width: usize,
    /// `[T * candidates_width]` deduplicated candidate vocabulary IDs (`-1` unused).
    pub(crate) candidate_ids: Vec<i32>,
    /// `[T * candidates_width]` temperature-scaled draft probabilities `q_T`.
    pub(crate) candidate_probs: Vec<f32>,
    /// `[T * 4]` ordered without-replacement drawn candidate slot indices (`-1` sentinel).
    pub(crate) child_draws: Vec<i32>,
}

fn compute_conv_taps(parent: &[i32]) -> Vec<[i32; 4]> {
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

    let mut estimates = [0.0f32; MAX_TREE_NODES];
    for (slot, node) in estimates.iter_mut().zip(grown.iter()) {
        *slot = node.estimate;
    }
    cost_model
        .choose_tree_size(&estimates[..grown.len()])
        .clamp(1, most)
}

/// Draw up to `SAMPLED_TREE_MAX_CHILDREN` distinct candidate indices sequentially
/// without replacement from `probs` (exact Plackett-Luce / Gumbel-top-k law).
fn draw_children_without_replacement(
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
pub(crate) struct SampledChainRates {
    pub(crate) rates: [f32; MAX_LOOKUP_CHAIN],
    pub(crate) max_chained: usize,
}

pub(crate) fn precompute_sampled_chain_rates(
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
pub(crate) fn plan_sampled_verify_tree_size_with_rates(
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

/// Step 1 (100% deterministic, ZERO RNG): plan the target node budget `T*`
/// in `1..=max_nodes.clamp(1, MAX_TREE_NODES)` for a sampled verify tree.
///
/// Because this planner never reads RNG, callers can reserve KV lookahead for
/// the returned node count (and deterministically shrink under KV pressure)
/// BEFORE drawing any draft children in [`build_sampled_verify_tree_with_budget`],
/// guaranteeing zero survival/selection bias from KV capacity limits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_sampled_verify_tree_size(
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
pub(crate) fn build_sampled_verify_tree_with_budget(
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
pub(crate) fn build_sampled_verify_tree_with_budget_and_rates(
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
pub(crate) fn build_sampled_verify_tree(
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

/// Queue exact GPU multi-child rejection sampling without replacement over a
/// [`SampledVerifyTree`]'s target `logits` (`[T, V]` FP32/BF16), returning a
/// lazy `[T]` `Int32` array of drawn vocabulary token IDs (`-1` on empty row).
pub(crate) fn submit_sampled_tree_rows(
    logits: &MxArray,
    sampled_tree: &SampledVerifyTree,
    config: SamplingConfig,
    rng: &mut dyn rand::Rng,
) -> Result<MxArray> {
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

    let child_uniforms_host: Vec<f32> = (0..rows * SAMPLED_TREE_MAX_CHILDREN)
        .map(|_| rng.random::<f32>())
        .collect();
    let residual_uniforms_host: Vec<f32> = (0..rows).map(|_| rng.random::<f32>()).collect();

    let logits_2d = logits.reshape(&[rows as i64, vocab])?;
    let logits_arg = if (crate::accelerator::metal_ops_available()
        || crate::accelerator::cuda_ops_available())
        && logits_2d.dtype()? == DType::BFloat16
    {
        logits_2d
    } else {
        logits_2d.astype(DType::Float32)?
    };
    let cand_ids_arr = MxArray::from_int32(
        &sampled_tree.candidate_ids,
        &[rows as i64, cand_width as i64],
    )?;
    let cand_probs_arr = MxArray::from_float32(
        &sampled_tree.candidate_probs,
        &[rows as i64, cand_width as i64],
    )?;
    let child_draws_arr = MxArray::from_int32(
        &sampled_tree.child_draws,
        &[rows as i64, SAMPLED_TREE_MAX_CHILDREN as i64],
    )?;
    let child_uniforms_arr = MxArray::from_float32(
        &child_uniforms_host,
        &[rows as i64, SAMPLED_TREE_MAX_CHILDREN as i64],
    )?;
    let residual_uniforms_arr = MxArray::from_float32(&residual_uniforms_host, &[rows as i64])?;

    let mut output = std::ptr::null_mut();
    let taken = unsafe {
        mlx_sys::mlx_dflash2_sampled_tree_rows(
            logits_arg.handle.0,
            cand_ids_arr.handle.0,
            cand_probs_arr.handle.0,
            child_draws_arr.handle.0,
            child_uniforms_arr.handle.0,
            residual_uniforms_arr.handle.0,
            temperature,
            top_k,
            top_p,
            min_p,
            &mut output,
        )
    };
    if taken != 1 {
        return Err(Error::from_reason(format!(
            "sampled tree rows kernel refused checked dispatch (status={taken})"
        )));
    }
    MxArray::from_handle(output, "dflash2_sampled_tree_rows")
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
pub(crate) struct SampledTreeWalk {
    pub(crate) walk: TreeWalkResult,
    pub(crate) trailing_empty_row_error: Option<String>,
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
pub(crate) fn walk_sampled_tree(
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

/// Walk `tree` using the per-node drawn token IDs from `submit_sampled_tree_rows`,
/// returning both the valid accepted prefix and any deferred non-root empty-row error.
///
/// Updates `verify_budget` and `lookup_acceptance` in sampled mode (`samples = true`)
/// only when the walk completed cleanly (`trailing_empty_row_error.is_none()`) so a
/// walk paused before a `-1` child row never records a spurious draft rejection.
pub(crate) fn finalize_sampled_tree_walk_deferred(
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
pub(crate) fn finalize_sampled_tree_walk(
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
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// Exact CPU reference of mlx-node's target distribution law
    /// (`top_k`, ascending `top_p`, `min_p`, `temperature` softmax).
    fn exact_target_probs(logits: &[f32], cfg: SamplingConfig) -> Vec<f64> {
        let v = logits.len();
        let temperature = cfg.temperature.unwrap_or(1.0);
        let top_k = cfg.top_k.unwrap_or(0) as usize;
        let top_p = cfg.top_p.unwrap_or(1.0);
        let min_p = cfg.min_p.unwrap_or(0.0);

        let mut selectable: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &x)| x.is_finite() || (x.is_infinite() && x.is_sign_positive()))
            .map(|(i, &x)| (i, x))
            .collect();
        if selectable.is_empty() {
            return vec![0.0; v];
        }
        let max_raw = selectable
            .iter()
            .map(|&(_, x)| x)
            .fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f64 = selectable
            .iter()
            .map(|&(_, x)| f64::from(x - max_raw).exp())
            .sum();
        let lse = f64::from(max_raw) + sum_exp.ln();

        // Sort descending by logprob, ascending by id for top_k.
        selectable.sort_by(|&(ia, xa), &(ib, xb)| {
            let la = f64::from(xa) - lse;
            let lb = f64::from(xb) - lse;
            lb.total_cmp(&la).then_with(|| ia.cmp(&ib))
        });
        if top_k > 0 && selectable.len() > top_k {
            selectable.truncate(top_k);
        }

        // Ascending cumulative top_p cut (ties keep larger ids, matching `dflash2_rows.metal`).
        let mut kept = vec![true; selectable.len()];
        if top_p > 0.0 && top_p < 1.0 {
            let threshold = 1.0 - (top_p - 1e-7);
            let mut asc: Vec<usize> = (0..selectable.len()).collect();
            asc.sort_by(|&a, &b| {
                let (ia, xa) = selectable[a];
                let (ib, xb) = selectable[b];
                let la = f64::from(xa) - lse;
                let lb = f64::from(xb) - lse;
                la.total_cmp(&lb).then_with(|| ia.cmp(&ib))
            });
            let mut cum = 0.0f64;
            for idx in asc {
                let lp = f64::from(selectable[idx].1) - lse;
                cum += lp.exp();
                kept[idx] = cum > threshold;
            }
        }

        // min_p relative to heaviest kept logprob.
        if min_p > 0.0
            && let Some(first) = (0..selectable.len()).find(|&i| kept[i])
        {
            let limit = (f64::from(selectable[first].1) - lse) + min_p.ln();
            for i in (first + 1)..selectable.len() {
                if kept[i] && (f64::from(selectable[i].1) - lse) < limit {
                    kept[i] = false;
                }
            }
        }

        let inv_t = 1.0 / temperature;
        let peak = selectable
            .iter()
            .enumerate()
            .filter(|&(i, _)| kept[i])
            .map(|(_, &(_, x))| (f64::from(x) - lse) * inv_t)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut probs = vec![0.0f64; v];
        let mut total = 0.0f64;
        for (i, &(tok, x)) in selectable.iter().enumerate() {
            if kept[i] {
                let w = ((f64::from(x) - lse) * inv_t - peak).exp();
                probs[tok] = w;
                total += w;
            }
        }
        if total > 0.0 {
            for p in &mut probs {
                *p /= total;
            }
        }
        probs
    }

    /// Pure-Rust mirror of `dflash2_rows_tree_finalize` / `dflash2_rows_tree_select`
    /// for high-sample-count Monte Carlo statistical law verification on any CPU.
    fn reference_tree_node_draw(
        target_p: &[f64],
        cand_ids: &[i32],
        cand_q: &[f32],
        child_draws: &[i32; SAMPLED_TREE_MAX_CHILDREN],
        child_uniforms: &[f32; SAMPLED_TREE_MAX_CHILDREN],
        residual_uniform: f32,
    ) -> u32 {
        let v = target_p.len();
        let c = cand_ids.len();
        let has_children = c > 0 && child_draws[0] >= 0 && (child_draws[0] as usize) < c;
        if !has_children {
            let total: f64 = target_p.iter().sum();
            let target = f64::from(residual_uniform) * total;
            let mut acc = 0.0f64;
            let mut last = 0usize;
            for (tok, &p) in target_p.iter().enumerate() {
                if p > 0.0 {
                    last = tok;
                    acc += p;
                    if acc > target {
                        return tok as u32;
                    }
                }
            }
            return last as u32;
        }

        let mut p = vec![0.0f32; c];
        let mut q = vec![0.0f32; c];
        let mut excluded = vec![false; v];
        for i in 0..c {
            let id = cand_ids[i];
            let qi = cand_q[i];
            if id < 0 || (id as usize) >= v || !qi.is_finite() || qi <= 0.0 {
                continue;
            }
            let tok = id as usize;
            if excluded[tok] {
                continue;
            }
            excluded[tok] = true;
            p[i] = target_p[tok] as f32;
            q[i] = qi;
        }
        let outside_orig: f32 = target_p
            .iter()
            .enumerate()
            .filter(|&(tok, _)| !excluded[tok])
            .map(|(_, &pt)| pt as f32)
            .sum();
        let mut outside = outside_orig;

        for child in 0..SAMPLED_TREE_MAX_CHILDREN {
            let drawn_i = child_draws[child];
            if drawn_i < 0 || (drawn_i as usize) >= c {
                break;
            }
            let drawn = drawn_i as usize;
            if !q[drawn].is_finite() || q[drawn] <= 0.0 {
                continue;
            }
            if child_uniforms[child] * q[drawn] < p[drawn] {
                return cand_ids[drawn] as u32;
            }
            let mut residual = outside;
            for i in 0..c {
                residual += (p[i] - q[i]).max(0.0);
            }
            if !residual.is_finite() || residual <= 0.0 {
                break;
            }
            let inv_res = 1.0f32 / residual;
            if !inv_res.is_finite() {
                break;
            }
            for i in 0..c {
                p[i] = (p[i] - q[i]).max(0.0) * inv_res;
            }
            outside *= inv_res;
            q[drawn] = 0.0;
            let rest: f32 = q.iter().sum();
            if !rest.is_finite() || rest <= 0.0 {
                break;
            }
            let inv_rest = 1.0f32 / rest;
            if !inv_rest.is_finite() {
                break;
            }
            for qi in &mut q {
                *qi *= inv_rest;
            }
        }

        let inside: f32 = p.iter().sum();
        let point = residual_uniform * (inside + outside);
        let mut walked = 0.0f32;
        let mut last_cand = None;
        for i in 0..c {
            if !p[i].is_finite() || p[i] <= 0.0 {
                continue;
            }
            last_cand = Some(i);
            walked += p[i];
            if walked > point {
                return cand_ids[i] as u32;
            }
        }
        if (!outside.is_finite()
            || outside <= 0.0
            || !outside_orig.is_finite()
            || outside_orig <= 0.0)
            && let Some(lc) = last_cand
        {
            return cand_ids[lc] as u32;
        }
        let out_target = (point - walked).max(0.0) / outside * outside_orig;
        let mut out_walked = 0.0f32;
        let mut last_out = 0usize;
        for (tok, &pt) in target_p.iter().enumerate() {
            if excluded[tok] || !pt.is_finite() || pt <= 0.0 {
                continue;
            }
            last_out = tok;
            out_walked += pt as f32;
            if out_walked > out_target {
                return tok as u32;
            }
        }
        last_out as u32
    }

    // Lanczos log-gamma for exact chi-square p-value computation.
    fn ln_gamma(z: f64) -> f64 {
        const COEFFS: [f64; 9] = [
            0.999_999_999_999_809_9,
            676.520_368_121_885_1,
            -1_259.139_216_722_402_8,
            771.323_428_777_653_1,
            -176.615_029_162_140_6,
            12.507_343_278_686_905,
            -0.138_571_095_265_720_12,
            9.984_369_578_019_572e-6,
            1.505_632_735_149_311_6e-7,
        ];
        if z < 0.5 {
            std::f64::consts::PI.ln() - (std::f64::consts::PI * z).sin().ln() - ln_gamma(1.0 - z)
        } else {
            let z = z - 1.0;
            let mut x = COEFFS[0];
            for (i, &c) in COEFFS.iter().enumerate().skip(1) {
                x += c / (z + i as f64);
            }
            let t = z + 7.5;
            0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
        }
    }

    /// Upper regularized incomplete gamma `Q(a, x)` -> exact chi-square p-value
    /// for statistic `chi2` with `df` degrees of freedom (`a = df/2, x = chi2/2`).
    fn chi_square_p_value(chi2: f64, df: usize) -> f64 {
        if df == 0 || chi2 <= 0.0 {
            return 1.0;
        }
        let a = 0.5 * (df as f64);
        let x = 0.5 * chi2;
        let gln = ln_gamma(a);
        if x < a + 1.0 {
            // Series representation for P(a, x), then Q = 1 - P.
            let mut ap = a;
            let mut term = 1.0 / a;
            let mut sum = term;
            for _ in 0..400 {
                ap += 1.0;
                term *= x / ap;
                sum += term;
                if term.abs() < sum.abs() * 1e-14 {
                    break;
                }
            }
            let p = sum * (-x + a * x.ln() - gln).exp();
            (1.0 - p).clamp(0.0, 1.0)
        } else {
            // Lentz continued fraction for Q(a, x).
            let mut b = x + 1.0 - a;
            let mut c = 1.0 / 1e-30;
            let mut d = 1.0 / b;
            let mut h = d;
            for i in 1..=400 {
                let an = -(i as f64) * ((i as f64) - a);
                b += 2.0;
                d = an * d + b;
                if d.abs() < 1e-30 {
                    d = 1e-30;
                }
                c = b + an / c;
                if c.abs() < 1e-30 {
                    c = 1e-30;
                }
                d = 1.0 / d;
                let del = d * c;
                h *= del;
                if (del - 1.0).abs() < 1e-14 {
                    break;
                }
            }
            ((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0)
        }
    }

    /// Pool rare tail categories (< 5 expected counts) into one tail bin and
    /// assert goodness-of-fit chi-square `p >= 1e-4` against `expected_p`.
    fn assert_chi_square_matches(counts: &[u64], expected_p: &[f64], label: &str) {
        let n: u64 = counts.iter().sum();
        assert!(n >= 5000, "{label}: sample size too small ({n})");
        let n_f = n as f64;
        let mut chi2 = 0.0f64;
        let mut bins = 0usize;
        let mut tail_obs = 0.0f64;
        let mut tail_exp = 0.0f64;

        for (tok, (&obs, &p)) in counts.iter().zip(expected_p.iter()).enumerate() {
            let exp = p * n_f;
            if p == 0.0 {
                assert_eq!(
                    obs, 0,
                    "{label}: zero-probability token {tok} was drawn {obs} times!"
                );
                continue;
            }
            if exp < 5.0 {
                tail_obs += obs as f64;
                tail_exp += exp;
            } else {
                let diff = (obs as f64) - exp;
                chi2 += diff * diff / exp;
                bins += 1;
            }
        }
        if tail_exp >= 5.0 {
            let diff = tail_obs - tail_exp;
            chi2 += diff * diff / tail_exp;
            bins += 1;
        }
        let df = bins.saturating_sub(1);
        let p_val = chi_square_p_value(chi2, df);
        assert!(
            p_val >= 1e-4,
            "{label}: chi-square failed (chi2={chi2:.2}, df={df}, p={p_val:.3e} < 1e-4, n={n})"
        );
    }

    fn build_synthetic_lattice(
        slots: usize,
        top_k: usize,
        logits_by_slot: &[Vec<f32>],
    ) -> DraftLattice {
        let mut candidates = Vec::with_capacity(slots * top_k);
        let mut scores = Vec::with_capacity(slots * top_k * top_k);
        for (slot, base) in logits_by_slot.iter().enumerate().take(slots) {
            for j in 0..top_k {
                candidates.push(j as u32);
            }
            for pred in 0..top_k {
                for (j, &b) in base.iter().enumerate().take(top_k) {
                    // Mild predecessor-dependent perturbation so transitions vary across branches.
                    let edge = if slot == 0 {
                        0.0
                    } else {
                        ((pred * 7 + j * 3) % 5) as f32 * 0.15 - 0.3
                    };
                    scores.push(b + edge);
                }
            }
        }
        DraftLattice::from_selector_scores(&candidates, &scores, slots, top_k)
    }

    #[test]
    fn monte_carlo_multi_child_tree_matches_exact_target_distribution_across_modes() {
        const TRIALS: usize = 60_000;
        const VOCAB: usize = 48;
        let mut rng = StdRng::seed_from_u64(0x5A17_F00D_2026);

        // Realistic target logits for root (depth 0) and depth-1 child token 0.
        let mut root_logits = vec![-2.5f32; VOCAB];
        let root_peaks = [
            (0, 2.4f32),
            (1, 2.0),
            (2, 1.7),
            (3, 1.4),
            (4, 1.1),
            (5, 0.8),
            (6, 0.4),
            (7, 0.2),
            (18, 1.3), // Outside draft top-16!
            (25, 0.9), // SAM-only token outside draft top-16!
            (33, 0.5),
        ];
        for (tok, val) in root_peaks {
            root_logits[tok] = val;
        }
        let mut child0_logits = vec![-2.8f32; VOCAB];
        for (tok, val) in [(0, 1.5f32), (1, 2.2), (2, 1.8), (3, 1.0), (20, 1.2)] {
            child0_logits[tok] = val;
        }

        // Draft lattice (top-16 over tokens 0..16), mildly mismatched from target.
        let slot0_draft = vec![
            2.1, 2.3, 1.4, 1.6, 0.9, 0.7, 0.5, 0.2, -0.3, -0.5, -0.8, -1.0, -1.2, -1.4, -1.6, -1.8,
        ];
        let slot1_draft = vec![
            1.7, 2.0, 1.9, 1.2, 0.4, 0.2, 0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.4, -1.6, -1.8,
        ];
        let lattice = build_synthetic_lattice(2, 16, &[slot0_draft.clone(), slot1_draft]);
        let budget = VerifyBudget::new();
        let lookup_acc = LookupAcceptance::new();
        let cost = Inkling2CostCurveOverrides::default().calibrated_cost_model(2048, 16);

        // Scenarios 1-4: top_k=0/top_p=1.0, top_k=0/top_p=0.95 (T=0.8), top_k=20 (T=1.0),
        // and SAM-only unbranched child outside draft top-16.
        let scenarios: Vec<(&str, SamplingConfig, Vec<u32>, usize)> = vec![
            (
                "full_vocab_t1_p1",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
                Vec::new(),
                0,
            ),
            (
                "nucleus_t08_p095",
                SamplingConfig {
                    temperature: Some(0.8),
                    top_k: Some(0),
                    top_p: Some(0.95),
                    min_p: Some(0.0),
                },
                Vec::new(),
                0,
            ),
            (
                "topk20_t1",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(20),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
                Vec::new(),
                0,
            ),
            (
                // SAM-only token 25 is OUTSIDE draft top-16 (0..16): with a long verbatim
                // match (match_len=40, Absent prior=0.439), it enters VerifyTree as an
                // unbranched child and accepts via residual draw while preserving exact law!
                "sam_only_unbranched_child",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
                vec![25, 26, 27],
                40,
            ),
        ];

        for (name, cfg, lookup_props, match_len) in scenarios {
            let expected_root = exact_target_probs(&root_logits, cfg);
            let expected_child0 = exact_target_probs(&child0_logits, cfg);
            let lookup = TreeLookupQuery {
                eff_max_depth: 7,
                match_len,
                proposals: lookup_props.clone(),
                lookup_len: lookup_props.len(),
            };
            let temp = cfg.temperature.unwrap_or(1.0) as f32;
            let mut root_counts = vec![0u64; VOCAB];
            let mut child0_counts = vec![0u64; VOCAB];
            let mut sam_only_hits = 0u64;

            for _ in 0..TRIALS {
                let st = build_sampled_verify_tree(
                    42,
                    &lattice,
                    &lookup,
                    12,
                    temp,
                    &budget,
                    &lookup_acc,
                    Some(&cost),
                    &mut rng,
                );
                let n = st.tree.len();
                let cw = st.candidates_width;
                let mut drawn = Vec::with_capacity(n);
                for node in 0..n {
                    let target = if node == 0 {
                        &expected_root
                    } else if st.tree.parent[node] == 0 && st.tree.tokens[node] == 0 {
                        &expected_child0
                    } else {
                        &expected_root
                    };
                    let draws_slice = &st.child_draws[node * 4..(node + 1) * 4];
                    let draws_arr = [
                        draws_slice[0],
                        draws_slice[1],
                        draws_slice[2],
                        draws_slice[3],
                    ];
                    let cu = [
                        rng.random::<f32>(),
                        rng.random::<f32>(),
                        rng.random::<f32>(),
                        rng.random::<f32>(),
                    ];
                    let ru = rng.random::<f32>();
                    let tok = reference_tree_node_draw(
                        target,
                        &st.candidate_ids[node * cw..(node + 1) * cw],
                        &st.candidate_probs[node * cw..(node + 1) * cw],
                        &draws_arr,
                        &cu,
                        ru,
                    );
                    drawn.push(tok);
                }
                let walk = st.tree.greedy_walk(&drawn);
                let root_tok = walk.emitted_tokens[0] as usize;
                root_counts[root_tok] += 1;
                if walk.accepted_nodes.len() >= 2 && st.tree.tokens[walk.accepted_nodes[1]] == 25 {
                    sam_only_hits += 1;
                }
                // Check depth-1 child 0's distribution whenever the tree walk actually
                // entered child 0 (verifying full multi-level unbiasedness!).
                if walk.accepted_nodes.len() >= 2 && st.tree.tokens[walk.accepted_nodes[1]] == 0 {
                    child0_counts[walk.emitted_tokens[1] as usize] += 1;
                }
            }
            assert_chi_square_matches(&root_counts, &expected_root, &format!("{name}_root"));
            if child0_counts.iter().sum::<u64>() >= 5000 {
                assert_chi_square_matches(
                    &child0_counts,
                    &expected_child0,
                    &format!("{name}_depth1_child0"),
                );
            }
            if !lookup_props.is_empty() {
                assert!(
                    sam_only_hits > 100,
                    "{name}: SAM-only child 25 must be accepted in tree walk via residual draw, got {sam_only_hits}"
                );
            }
        }
    }

    #[test]
    fn monte_carlo_1_to_4_children_adversarial_q_and_masked_open_id() {
        const TRIALS: usize = 60_000;
        const VOCAB: usize = 32;
        const OPEN_ID: usize = 3;
        let mut rng = StdRng::seed_from_u64(0xBAD_C0DE_9999);

        let mut logits = vec![-2.0f32; VOCAB];
        logits[0] = 2.0;
        logits[1] = 1.6;
        logits[2] = 1.2;
        logits[OPEN_ID] = f32::NEG_INFINITY; // Masked open_id!
        logits[4] = 0.9;
        logits[5] = 0.6;
        logits[10] = 1.4;
        logits[11] = 0.8;

        let cfg = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let target_p = exact_target_probs(&logits, cfg);
        assert_eq!(target_p[OPEN_ID], 0.0);

        // Adversarial mismatched draft q: puts massive weight on masked OPEN_ID (0.70)
        // and low-target tokens (20..23), tiny weight on high-target tokens (0, 1).
        for num_cands in 1..=4usize {
            let mut cand_ids = vec![-1i32; 8];
            let mut cand_q = vec![0.0f32; 8];
            let raw: &[(i32, f32)] = &[(OPEN_ID as i32, 0.70), (20, 0.15), (0, 0.10), (1, 0.05)];
            let sum: f32 = raw[..num_cands].iter().map(|&(_, q)| q).sum();
            for (i, &(id, q)) in raw[..num_cands].iter().enumerate() {
                cand_ids[i] = id;
                cand_q[i] = q / sum;
            }

            let mut counts = vec![0u64; VOCAB];
            for _ in 0..TRIALS {
                let draws = draw_children_without_replacement(&cand_ids, &cand_q, &mut rng);
                let cu = [
                    rng.random::<f32>(),
                    rng.random::<f32>(),
                    rng.random::<f32>(),
                    rng.random::<f32>(),
                ];
                let ru = rng.random::<f32>();
                let tok = reference_tree_node_draw(&target_p, &cand_ids, &cand_q, &draws, &cu, ru);
                counts[tok as usize] += 1;
            }
            assert_eq!(
                counts[OPEN_ID], 0,
                "masked open_id must NEVER be accepted even when draft assigns it 70%+ mass (k={num_cands})"
            );
            assert_chi_square_matches(
                &counts,
                &target_p,
                &format!("adversarial_q_k{num_cands}_masked_open"),
            );
        }
    }

    #[test]
    fn calibrated_moe_cost_curve_adapts_to_confidence_and_context_length() {
        let overrides = Inkling2CostCurveOverrides::default();
        let cost_2k = overrides.calibrated_cost_model(2_000, 16);
        let cost_100k = overrides.calibrated_cost_model(100_000, 16);
        assert!((cost_2k.slope_ms - 2.3).abs() < 1e-9);
        assert_eq!(cost_2k.min_nodes, 4);
        assert!((cost_100k.base_ms - cost_2k.base_ms - 0.09 * 98.0).abs() < 1e-6);

        // Low-confidence thinking estimates -> compact 4..6 node tree instead of 8..16.
        let low_conf = [
            1.0f32, 0.50, 0.25, 0.20, 0.12, 0.09, 0.06, 0.04, 0.03, 0.02, 0.01, 0.01,
        ];
        let low_t = cost_2k.choose_tree_size(&low_conf);
        assert!(
            (4..=6).contains(&low_t),
            "low-confidence cycle should choose compact 4..=6 tree, got {low_t}"
        );

        // High-confidence / SAM matching estimates -> expands to 12..16 nodes.
        let high_conf = [
            1.0f32, 0.96, 0.93, 0.90, 0.87, 0.84, 0.81, 0.78, 0.75, 0.72, 0.69, 0.66, 0.63, 0.60,
            0.57, 0.54,
        ];
        let high_t = cost_2k.choose_tree_size(&high_conf);
        assert!(
            high_t >= 12,
            "high-confidence / SAM cycle should expand to >=12 nodes, got {high_t}"
        );

        // Medium-confidence cycle widens at 100k context vs 2k context.
        let med_conf = [
            1.0f32, 0.70, 0.48, 0.35, 0.28, 0.23, 0.19, 0.16, 0.14, 0.12, 0.10, 0.08,
        ];
        assert!(
            cost_100k.choose_tree_size(&med_conf) >= cost_2k.choose_tree_size(&med_conf),
            "longer context must never shrink optimal tree width"
        );
    }

    #[test]
    fn gpu_sampled_tree_kernel_matches_exact_target_law_and_masks_open_id() {
        if !sampled_tree_kernel_supported() {
            return;
        }
        const VOCAB: usize = 512;
        const OPEN_ID: usize = 7;
        const BATCH: usize = 16;
        const BATCHES: usize = 600; // 9,600 GPU draws per mode
        let mut rng = StdRng::seed_from_u64(0x6900_72EE);

        let mut base_logits = vec![-4.0f32; VOCAB];
        for &(tok, val) in &[
            (0usize, 2.4f32),
            (1, 2.0),
            (2, 1.7),
            (3, 1.3),
            (4, 1.0),
            (5, 0.7),
            (OPEN_ID, f32::NEG_INFINITY),
            (20, 1.5),
            (300, 1.2),
            (500, 0.9),
        ] {
            base_logits[tok] = val;
        }
        let mut logits_rows = Vec::with_capacity(BATCH * VOCAB);
        for _ in 0..BATCH {
            logits_rows.extend_from_slice(&base_logits);
        }
        let logits_arr =
            MxArray::from_float32(&logits_rows, &[BATCH as i64, VOCAB as i64]).unwrap();

        let cand_ids_row: [i32; 8] = [0, 1, 2, OPEN_ID as i32, 3, 4, 20, 99];
        let cand_q_row: [f32; 8] = [0.22, 0.20, 0.15, 0.25, 0.08, 0.05, 0.03, 0.02];

        for &(label, cfg) in &[
            (
                "gpu_full_vocab_t1_p1",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
            ),
            (
                "gpu_full_vocab_t08_p095",
                SamplingConfig {
                    temperature: Some(0.8),
                    top_k: Some(0),
                    top_p: Some(0.95),
                    min_p: Some(0.0),
                },
            ),
            (
                "gpu_topk20_t1",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(20),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
            ),
        ] {
            let expected = exact_target_probs(&base_logits, cfg);
            let mut counts = vec![0u64; VOCAB];

            for _ in 0..BATCHES {
                let mut candidate_ids = Vec::with_capacity(BATCH * 8);
                let mut candidate_probs = Vec::with_capacity(BATCH * 8);
                let mut child_draws = Vec::with_capacity(BATCH * SAMPLED_TREE_MAX_CHILDREN);
                for row in 0..BATCH {
                    candidate_ids.extend_from_slice(&cand_ids_row);
                    candidate_probs.extend_from_slice(&cand_q_row);
                    if row % 4 == 3 {
                        // Exercise unexpanded/leaf row (`child_draws[0] == -1`) alongside branched rows!
                        child_draws
                            .extend_from_slice(&[SAMPLED_TREE_NO_DRAW; SAMPLED_TREE_MAX_CHILDREN]);
                    } else {
                        let d =
                            draw_children_without_replacement(&cand_ids_row, &cand_q_row, &mut rng);
                        child_draws.extend_from_slice(&d);
                    }
                }
                let st = SampledVerifyTree {
                    tree: VerifyTree::from_chain(&[0u32; BATCH]).unwrap(),
                    candidates_width: 8,
                    candidate_ids,
                    candidate_probs,
                    child_draws,
                };
                let drawn = submit_sampled_tree_rows(&logits_arr, &st, cfg, &mut rng).unwrap();
                let drawn_vec = drawn.to_int32().unwrap();
                assert_eq!(drawn_vec.len(), BATCH);
                for &tok in drawn_vec.as_ref() {
                    assert!(tok >= 0 && (tok as usize) < VOCAB);
                    counts[tok as usize] += 1;
                }
            }
            assert_eq!(
                counts[OPEN_ID], 0,
                "{label}: Metal kernel must never emit masked open_id"
            );
            assert_chi_square_matches(&counts, &expected, label);
        }
    }

    #[test]
    fn deterministic_pre_reservation_preserves_unbiased_root_distribution_under_tight_kv_cap() {
        const TRIALS: usize = 60_000;
        const TOP_K: usize = 5;
        const KV_CAP: usize = 9;
        let mut rng = StdRng::seed_from_u64(0xD37E_2026_5A17);

        // Synthetic lattice with 5 equally likely root tokens (0..5):
        // - Predecessor 0 has 2 viable depth-2 children -> total 1 + 4 + (2 + 1 + 1 + 1) = 10 nodes
        //   whenever token 0 is drawn among the 4 root children (prob 4/5).
        // - Predecessors 1..5 each have 1 viable depth-2 child -> total 1 + 4 + (1 + 1 + 1 + 1) = 9
        //   nodes whenever token 0 is NOT drawn (prob 1/5).
        // Under a 9-row KV cap, post-RNG reservation + retry would keep 9-node trees (where token 0
        // is absent) and retry 10-node trees, biasing P(token 0) from 0.20 down to 0.16.
        let candidates: Vec<u32> = vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4];
        let mut scores = vec![f32::NEG_INFINITY; 2 * TOP_K * TOP_K];
        // Slot 0, predecessor 0: uniform over tokens 0..5.
        for score in &mut scores[..TOP_K] {
            *score = 0.0;
        }
        // Slot 1, predecessor 0: 2 viable children (tokens 0 and 1).
        let slot1_base = TOP_K * TOP_K;
        scores[slot1_base] = 0.0;
        scores[slot1_base + 1] = 0.0;
        // Slot 1, predecessors 1..5: 1 viable child (token 0).
        for pred in 1..TOP_K {
            scores[slot1_base + pred * TOP_K] = 0.0;
        }
        let lattice = DraftLattice::from_selector_scores(&candidates, &scores, 2, TOP_K);
        let lookup = TreeLookupQuery {
            eff_max_depth: 7,
            match_len: 0,
            proposals: Vec::new(),
            lookup_len: 0,
        };
        let budget = VerifyBudget::new();
        let lookup_acc = LookupAcceptance::new();
        let cost = TreeCostModel {
            base_ms: 14.0,
            slope_ms: 0.05,
            min_nodes: 1,
            bucketed: false,
        };

        // First confirm the synthetic lattice genuinely has RNG-dependent tree sizes (9 vs 10)
        // when grown with an unconstrained budget of 12 nodes.
        let mut saw_9_without_tok0 = false;
        let mut saw_10_with_tok0 = false;
        let mut probe_rng = StdRng::seed_from_u64(0x1234_5678);
        for _ in 0..256 {
            let st = build_sampled_verify_tree_with_budget(
                42,
                &lattice,
                &lookup,
                12,
                1.0,
                &budget,
                &lookup_acc,
                &mut probe_rng,
            );
            let root_has_0 =
                (1..st.tree.len()).any(|i| st.tree.parent[i] == 0 && st.tree.tokens[i] == 0);
            if root_has_0 {
                assert_eq!(st.tree.len(), 10);
                saw_10_with_tok0 = true;
            } else {
                assert_eq!(st.tree.len(), 9);
                saw_9_without_tok0 = true;
            }
        }
        assert!(
            saw_9_without_tok0 && saw_10_with_tok0,
            "synthetic lattice must produce both 9-node (no token 0) and 10-node (with token 0) trees"
        );

        // Deterministic pre-reservation under KV_CAP = 9 (mirroring `verify_tree_sampled`):
        // plan size with ZERO RNG, shrink through `[8, 4, 1]` before touching RNG, then build ONCE.
        let effective_cap = 12usize;
        let mut planned_nodes = plan_sampled_verify_tree_size(
            42,
            &lattice,
            &lookup,
            effective_cap,
            1.0,
            &budget,
            &lookup_acc,
            Some(&cost),
        );
        assert_eq!(
            planned_nodes, 10,
            "deterministic planner must want 10 nodes before KV cap"
        );
        let mut reserved = planned_nodes <= KV_CAP;
        if !reserved && planned_nodes > 1 {
            for fallback_cap in [8usize, 4, 1] {
                if fallback_cap >= planned_nodes {
                    continue;
                }
                let candidate_nodes = plan_sampled_verify_tree_size(
                    42,
                    &lattice,
                    &lookup,
                    effective_cap.min(fallback_cap),
                    1.0,
                    &budget,
                    &lookup_acc,
                    Some(&cost),
                );
                if candidate_nodes >= planned_nodes {
                    continue;
                }
                planned_nodes = candidate_nodes;
                if planned_nodes <= KV_CAP {
                    reserved = true;
                    break;
                }
            }
        }
        assert!(reserved, "deterministic fallback must fit within KV_CAP");
        let reserved_nodes = planned_nodes;
        assert_eq!(reserved_nodes, 8);

        let target_p = [0.2f64; TOP_K];
        let mut root_counts = [0u64; TOP_K];
        for _ in 0..TRIALS {
            let st = build_sampled_verify_tree_with_budget(
                42,
                &lattice,
                &lookup,
                reserved_nodes,
                1.0,
                &budget,
                &lookup_acc,
                &mut rng,
            );
            assert!(
                st.tree.len() <= reserved_nodes && reserved_nodes <= KV_CAP,
                "sampled tree len {} must never exceed deterministic reservation {reserved_nodes}",
                st.tree.len()
            );
            let cw = st.candidates_width;
            let draws_arr = [
                st.child_draws[0],
                st.child_draws[1],
                st.child_draws[2],
                st.child_draws[3],
            ];
            let cu = [
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
            ];
            let ru = rng.random::<f32>();
            let root_tok = reference_tree_node_draw(
                &target_p,
                &st.candidate_ids[..cw],
                &st.candidate_probs[..cw],
                &draws_arr,
                &cu,
                ru,
            );
            root_counts[root_tok as usize] += 1;
        }
        assert_chi_square_matches(
            &root_counts,
            &target_p,
            "deterministic_pre_reservation_kv_cap_9",
        );
    }

    fn make_branching_test_tree() -> VerifyTree {
        // Root 0 (tok 10) -> child 1 (tok 20) -> grandchild 3 (tok 40)
        //                 -> child 2 (tok 30)
        let parent = vec![-1i32, 0, 0, 1];
        let conv_taps = compute_conv_taps(&parent);
        VerifyTree {
            tokens: vec![10, 20, 30, 40],
            parent,
            depth: vec![0, 1, 1, 2],
            ancestors_mask: vec![0b0001, 0b0011, 0b0101, 0b1011],
            conv_taps,
            draft_probs: vec![1.0, 0.5, 0.3, 0.4],
            estimates: vec![1.0, 0.5, 0.3, 0.2],
            caps: vec![1.0, 1.0, 0.5, 1.0],
            on_chain: vec![true, false, false, false],
        }
    }

    #[test]
    fn walk_sampled_tree_ignores_empty_sentinel_on_unvisited_child() {
        let tree = make_branching_test_tree();

        // Case 1: root draws valid bonus token 99 outside the tree; all unvisited child rows are -1.
        let walk_root = walk_sampled_tree(&tree, &[99, -1, -1, -1], &[])
            .expect("unvisited -1 child rows must not abort valid root draw");
        assert!(walk_root.trailing_empty_row_error.is_none());
        assert_eq!(walk_root.walk.accepted_nodes, vec![0]);
        assert_eq!(walk_root.walk.emitted_tokens, vec![99]);
        assert_eq!(walk_root.walk.next_anchor, 99);
        assert!(walk_root.walk.is_contiguous_prefix);

        // Case 2: walk accepts child 1 (tok 20), then draws bonus token 77; unvisited sibling 2
        // and unvisited grandchild 3 have -1.
        let walk_child1 = walk_sampled_tree(&tree, &[20, 77, -1, -1], &[])
            .expect("unvisited sibling/grandchild -1 rows must not abort walk");
        assert!(walk_child1.trailing_empty_row_error.is_none());
        assert_eq!(walk_child1.walk.accepted_nodes, vec![0, 1]);
        assert_eq!(walk_child1.walk.emitted_tokens, vec![20, 77]);
        assert_eq!(walk_child1.walk.next_anchor, 77);
        assert!(walk_child1.walk.is_contiguous_prefix);

        // Also confirm `finalize_sampled_tree_walk` succeeds cleanly on the same input.
        let lookup = TreeLookupQuery {
            eff_max_depth: 4,
            match_len: 0,
            proposals: Vec::new(),
            lookup_len: 0,
        };
        let lattice = DraftLattice::empty();
        let mut budget = VerifyBudget::new();
        let mut lookup_acc = LookupAcceptance::new();
        let (final_walk, lookup_accepted) = finalize_sampled_tree_walk(
            &tree,
            &[99, -1, -1, -1],
            &[],
            &lookup,
            &lattice,
            &mut budget,
            &mut lookup_acc,
        )
        .expect("finalize_sampled_tree_walk must succeed with unvisited -1 rows");
        assert_eq!(final_walk.emitted_tokens, vec![99]);
        assert_eq!(lookup_accepted, 0);
    }

    #[test]
    fn walk_sampled_tree_stops_on_eos_and_extra_eos_before_empty_post_eos_child_row() {
        let tree = make_branching_test_tree();
        const EOS: u32 = 20; // matches child node 1 of root
        const EXTRA_EOS: u32 = 30; // matches child node 2 of root

        // Case 1: root draws primary `eos_id` (20), which IS tree child node 1,
        // and post-EOS child node 1 has empty sentinel `-1`.
        let walk_eos = walk_sampled_tree(&tree, &[EOS as i32, -1, -1, -1], &[EOS, EXTRA_EOS])
            .expect("walk must stop on primary EOS without stepping into post-EOS child row");
        assert!(walk_eos.trailing_empty_row_error.is_none());
        assert_eq!(walk_eos.walk.emitted_tokens, vec![EOS]);
        assert_eq!(walk_eos.walk.accepted_nodes, vec![0]);
        assert_eq!(walk_eos.walk.next_anchor, EOS);
        assert!(walk_eos.walk.is_contiguous_prefix);

        // Case 2: root draws `extra_eos_id` (30), which IS tree child node 2,
        // and post-EOS child node 2 has empty sentinel `-1`.
        let walk_extra =
            walk_sampled_tree(&tree, &[EXTRA_EOS as i32, 99, -1, -1], &[EOS, EXTRA_EOS])
                .expect("walk must stop on extra EOS without stepping into post-EOS child row");
        assert!(walk_extra.trailing_empty_row_error.is_none());
        assert_eq!(walk_extra.walk.emitted_tokens, vec![EXTRA_EOS]);
        assert_eq!(walk_extra.walk.accepted_nodes, vec![0]);
        assert_eq!(walk_extra.walk.next_anchor, EXTRA_EOS);
        assert!(walk_extra.walk.is_contiguous_prefix);

        // Case 3: deeper stop — root accepts non-stop child 1 (20), child 1 draws
        // stop token 40 (matching grandchild node 3 whose row is `-1`).
        let walk_deep = walk_sampled_tree(&tree, &[20, 40, -1, -1], &[40])
            .expect("walk must stop on deeper stop token before stepping into grandchild -1 row");
        assert!(walk_deep.trailing_empty_row_error.is_none());
        assert_eq!(walk_deep.walk.emitted_tokens, vec![20, 40]);
        assert_eq!(walk_deep.walk.accepted_nodes, vec![0, 1]);
        assert_eq!(walk_deep.walk.next_anchor, 40);
        assert!(walk_deep.walk.is_contiguous_prefix);

        // Case 4: `finalize_sampled_tree_walk` threads `stop_tokens` through identically.
        let lookup = TreeLookupQuery {
            eff_max_depth: 4,
            match_len: 0,
            proposals: Vec::new(),
            lookup_len: 0,
        };
        let lattice = DraftLattice::empty();
        let mut budget = VerifyBudget::new();
        let mut lookup_acc = LookupAcceptance::new();
        let (final_walk, _) = finalize_sampled_tree_walk(
            &tree,
            &[EOS as i32, -1, -1, -1],
            &[EOS, EXTRA_EOS],
            &lookup,
            &lattice,
            &mut budget,
            &mut lookup_acc,
        )
        .expect("finalize_sampled_tree_walk must stop cleanly on EOS child with -1 row");
        assert_eq!(final_walk.emitted_tokens, vec![EOS]);
        assert_eq!(final_walk.accepted_nodes, vec![0]);
    }

    #[test]
    fn walk_sampled_tree_errors_on_root_sentinel_and_defers_non_root_empty_child_row() {
        let tree = make_branching_test_tree();

        // Case 1: root itself is -1 -> still returns immediate Err (no valid prefix).
        let err_root = walk_sampled_tree(&tree, &[-1, 20, 30, 40], &[])
            .expect_err("root -1 draw must return immediate error");
        assert!(
            err_root.reason.contains("no positive probability mass"),
            "unexpected error reason for root -1: {}",
            err_root.reason
        );

        // Case 2: root draws 30 (matches child 2), whose row is -1 -> returns valid
        // accepted prefix [30] with accepted_nodes=[0] PLUS deferred trailing_empty_row_error
        // so post-walk stop/budget/repetition/cancel clamping runs first.
        let deferred_child = walk_sampled_tree(&tree, &[30, 99, -1, 99], &[])
            .expect("non-root child -1 must return valid prefix + deferred error");
        assert_eq!(deferred_child.walk.emitted_tokens, vec![30]);
        assert_eq!(deferred_child.walk.accepted_nodes, vec![0]);
        assert_eq!(deferred_child.walk.next_anchor, 30);
        assert!(deferred_child.walk.is_contiguous_prefix);
        assert!(
            deferred_child
                .trailing_empty_row_error
                .as_deref()
                .is_some_and(|msg| msg.contains("no positive probability mass")),
            "expected deferred empty-row error, got {:?}",
            deferred_child.trailing_empty_row_error
        );

        // Case 3: deeper grandchild -1 -> returns valid prefix [20, 40] + deferred error
        // via `finalize_sampled_tree_walk_deferred`, while standalone `finalize_sampled_tree_walk`
        // outside `ActiveTreeVerifyGuard` still surfaces the error.
        let lookup = TreeLookupQuery {
            eff_max_depth: 4,
            match_len: 0,
            proposals: Vec::new(),
            lookup_len: 0,
        };
        let lattice = DraftLattice::empty();
        let mut budget = VerifyBudget::new();
        let mut lookup_acc = LookupAcceptance::new();
        let (deferred_deep, lookup_accepted) = finalize_sampled_tree_walk_deferred(
            &tree,
            &[20, 40, 99, -1],
            &[],
            &lookup,
            &lattice,
            &mut budget,
            &mut lookup_acc,
        )
        .expect(
            "finalize_sampled_tree_walk_deferred must preserve valid prefix before -1 grandchild",
        );
        assert_eq!(deferred_deep.walk.emitted_tokens, vec![20, 40]);
        assert_eq!(deferred_deep.walk.accepted_nodes, vec![0, 1]);
        assert_eq!(deferred_deep.walk.next_anchor, 40);
        assert!(deferred_deep.walk.is_contiguous_prefix);
        assert_eq!(lookup_accepted, 0);
        assert!(
            deferred_deep
                .trailing_empty_row_error
                .as_deref()
                .is_some_and(|msg| msg.contains("no positive probability mass"))
        );

        let err_finalize = finalize_sampled_tree_walk(
            &tree,
            &[20, 40, 99, -1],
            &[],
            &lookup,
            &lattice,
            &mut budget,
            &mut lookup_acc,
        )
        .expect_err(
            "standalone finalize_sampled_tree_walk outside ActiveTreeVerifyGuard must fail",
        );
        assert!(
            err_finalize.reason.contains("no positive probability mass"),
            "unexpected finalize error reason: {}",
            err_finalize.reason
        );
    }

    #[test]
    fn tree_reject_subnormal_residual_and_rest_stay_finite_and_unbiased() {
        const SUBNORMAL: f32 = 1.0e-40_f32;
        assert!(SUBNORMAL > 0.0 && SUBNORMAL.is_finite() && SUBNORMAL.is_subnormal());
        assert!(!(1.0f32 / SUBNORMAL).is_finite());

        // Case 1: Subnormal `residual` (1.0 / residual overflows to +inf).
        // Guard must break before `0.0 * +inf = NaN` corrupts `p`.
        let target_res = [0.5f64, 0.5, f64::from(SUBNORMAL), 0.0];
        let cand_ids = [0i32, 1, -1, -1];
        let cand_q_res = [0.6f32, 0.6, 0.0, 0.0];
        let child_draws = [0i32, 1, SAMPLED_TREE_NO_DRAW, SAMPLED_TREE_NO_DRAW];
        let child_u_reject = [0.95f32, 0.95, 0.5, 0.5];
        for (ru, expected_tok) in [(0.0f32, 0u32), (0.25, 0), (0.75, 1), (0.9999, 1)] {
            let tok = reference_tree_node_draw(
                &target_res,
                &cand_ids,
                &cand_q_res,
                &child_draws,
                &child_u_reject,
                ru,
            );
            assert_eq!(
                tok, expected_tok,
                "subnormal residual must break cleanly and draw finite token for ru={ru}"
            );
        }

        // Case 2: Subnormal `rest` (1.0 / rest overflows to +inf).
        // Guard must break immediately instead of leaving unnormalized subnormal `q[1]`
        // that would over-accept child 1, preserving exact residual law `(p', outside')`.
        let target_rest = [0.2f64, 0.3, 0.5, 0.0];
        let cand_q_rest = [1.0f32, SUBNORMAL, 0.0, 0.0];
        let child_u_mid = [0.5f32, 0.5, 0.5, 0.5];
        assert_eq!(
            reference_tree_node_draw(
                &target_rest,
                &cand_ids,
                &cand_q_rest,
                &child_draws,
                &child_u_mid,
                0.1,
            ),
            1,
            "residual draw below p'[1]=0.375 must select token 1"
        );
        assert_eq!(
            reference_tree_node_draw(
                &target_rest,
                &cand_ids,
                &cand_q_rest,
                &child_draws,
                &child_u_mid,
                0.9,
            ),
            2,
            "residual draw above p'[1]=0.375 must select outside token 2 (not over-accept child 1)"
        );

        let mut rng = StdRng::seed_from_u64(0x50B4_0207);
        let mut counts = [0u64; 4];
        for _ in 0..20_000 {
            let cu = [
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
            ];
            let ru = rng.random::<f32>();
            let tok = reference_tree_node_draw(
                &target_rest,
                &cand_ids,
                &cand_q_rest,
                &child_draws,
                &cu,
                ru,
            );
            assert!((tok as usize) < 3, "unexpected token {tok}");
            counts[tok as usize] += 1;
        }
        assert_chi_square_matches(&counts, &target_rest, "cpu_subnormal_rest_exact_law");
    }

    #[test]
    fn gpu_sampled_tree_subnormal_residual_and_rest_stay_valid_and_unbiased() {
        if !sampled_tree_kernel_supported() {
            return;
        }
        const VOCAB: usize = 64;
        const BATCH: usize = 16;
        const SUBNORMAL: f32 = 1.0e-40_f32;
        let mut rng = StdRng::seed_from_u64(0x50B4_97A1);

        let modes = [
            (
                "full_vocab",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
            ),
            (
                "top_k_16",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(16),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
            ),
        ];

        // Part 1: Subnormal `residual` (`exp(-90) / 2 ~= 4.1e-40`, `1 / residual = +inf`).
        let mut res_row = vec![f32::NEG_INFINITY; VOCAB];
        res_row[0] = 0.0;
        res_row[1] = 0.0;
        res_row[2] = -90.0;
        let mut res_logits = Vec::with_capacity(BATCH * VOCAB);
        for _ in 0..BATCH {
            res_logits.extend_from_slice(&res_row);
        }
        let res_logits_arr =
            MxArray::from_float32(&res_logits, &[BATCH as i64, VOCAB as i64]).unwrap();
        let res_st = SampledVerifyTree {
            tree: VerifyTree::from_chain(&[0u32; BATCH]).unwrap(),
            candidates_width: 4,
            candidate_ids: [0i32, 1, -1, -1].repeat(BATCH),
            candidate_probs: [0.6f32, 0.6, 0.0, 0.0].repeat(BATCH),
            child_draws: [0i32, 1, SAMPLED_TREE_NO_DRAW, SAMPLED_TREE_NO_DRAW].repeat(BATCH),
        };
        for &(label, cfg) in &modes {
            for _ in 0..8 {
                let drawn = submit_sampled_tree_rows(&res_logits_arr, &res_st, cfg, &mut rng)
                    .unwrap()
                    .to_int32()
                    .unwrap();
                assert_eq!(drawn.len(), BATCH);
                for &tok in drawn.as_ref() {
                    assert!(
                        (0..=2).contains(&tok),
                        "{label}: subnormal residual must yield valid token in 0..=2, got {tok}"
                    );
                }
            }
        }

        // Part 2: Subnormal `rest` (`q = [1.0, 1e-40]`) must preserve exact target law `[0.2, 0.3, 0.5]`.
        let mut rest_row = vec![f32::NEG_INFINITY; VOCAB];
        rest_row[0] = 0.2f32.ln();
        rest_row[1] = 0.3f32.ln();
        rest_row[2] = 0.5f32.ln();
        let mut rest_logits = Vec::with_capacity(BATCH * VOCAB);
        for _ in 0..BATCH {
            rest_logits.extend_from_slice(&rest_row);
        }
        let rest_logits_arr =
            MxArray::from_float32(&rest_logits, &[BATCH as i64, VOCAB as i64]).unwrap();
        let rest_st = SampledVerifyTree {
            tree: VerifyTree::from_chain(&[0u32; BATCH]).unwrap(),
            candidates_width: 4,
            candidate_ids: [0i32, 1, -1, -1].repeat(BATCH),
            candidate_probs: [1.0f32, SUBNORMAL, 0.0, 0.0].repeat(BATCH),
            child_draws: [0i32, 1, SAMPLED_TREE_NO_DRAW, SAMPLED_TREE_NO_DRAW].repeat(BATCH),
        };
        for &(label, cfg) in &modes {
            let expected = exact_target_probs(&rest_row, cfg);
            let mut counts = vec![0u64; VOCAB];
            for _ in 0..400 {
                let drawn = submit_sampled_tree_rows(&rest_logits_arr, &rest_st, cfg, &mut rng)
                    .unwrap()
                    .to_int32()
                    .unwrap();
                assert_eq!(drawn.len(), BATCH);
                for &tok in drawn.as_ref() {
                    assert!(
                        (0..=2).contains(&tok),
                        "{label}: subnormal rest must yield valid token in 0..=2, got {tok}"
                    );
                    counts[tok as usize] += 1;
                }
            }
            assert_chi_square_matches(&counts, &expected, &format!("metal_subnormal_rest_{label}"));
        }
    }

    #[test]
    fn bf16_sampled_tree_rows_matches_float32_bit_for_bit() {
        use rand::SeedableRng;
        if !crate::accelerator::metal_ops_available()
            || !unsafe { mlx_sys::mlx_dflash2_sampled_tree_supported() }
        {
            return;
        }
        const VOCAB: usize = 1024;
        const ROWS: usize = 8;
        let mut raw = vec![0.0f32; ROWS * VOCAB];
        let mut s = 0x73EE_BF16u64;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 6.0 - 3.0
        };
        for r in 0..ROWS {
            for v in 0..VOCAB {
                raw[r * VOCAB + v] = next();
            }
            raw[r * VOCAB + r * 11 + 2] = 7.5;
            raw[r * VOCAB + r * 11 + 5] = 7.5;
        }
        let logits_bf16 = MxArray::from_float32(&raw, &[ROWS as i64, VOCAB as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let logits_f32 = logits_bf16.astype(DType::Float32).unwrap();
        MxArray::eval_arrays(&[&logits_bf16, &logits_f32]).unwrap();

        let st = SampledVerifyTree {
            tree: VerifyTree::from_chain(&[0u32; ROWS]).unwrap(),
            candidates_width: 4,
            candidate_ids: (0..ROWS)
                .flat_map(|r| {
                    [
                        (r * 11 + 2) as i32,
                        (r * 11 + 5) as i32,
                        (r * 11 + 9) as i32,
                        -1,
                    ]
                })
                .collect(),
            candidate_probs: [0.35f32, 0.25, 0.15, 0.0].repeat(ROWS),
            child_draws: (0..ROWS)
                .flat_map(|r| {
                    if r % 2 == 0 {
                        [0i32, 1, 2, SAMPLED_TREE_NO_DRAW]
                    } else {
                        [SAMPLED_TREE_NO_DRAW; 4]
                    }
                })
                .collect(),
        };

        for (label, cfg) in [
            (
                "top_k",
                SamplingConfig {
                    temperature: Some(0.8),
                    top_k: Some(32),
                    top_p: Some(0.92),
                    min_p: Some(0.05),
                },
            ),
            (
                "full_vocab",
                SamplingConfig {
                    temperature: Some(0.9),
                    top_k: Some(0),
                    top_p: Some(0.9),
                    min_p: Some(0.04),
                },
            ),
        ] {
            let mut rng_bf16 = rand::rngs::StdRng::seed_from_u64(0x9876_5432);
            let mut rng_f32 = rand::rngs::StdRng::seed_from_u64(0x9876_5432);
            let got_bf16 = submit_sampled_tree_rows(&logits_bf16, &st, cfg, &mut rng_bf16)
                .unwrap()
                .to_int32()
                .unwrap();
            let got_f32 = submit_sampled_tree_rows(&logits_f32, &st, cfg, &mut rng_f32)
                .unwrap()
                .to_int32()
                .unwrap();
            assert_eq!(
                got_bf16.as_ref(),
                got_f32.as_ref(),
                "BF16 vs F32 sampled_tree_rows diverged for {label}"
            );
        }
    }
}
