//! Concurrency-aware per-`L` MoE verification cost model and joint ragged row
//! selection for scheduled multi-lane DFlash2 waves (`L in 1..=4`).
//!
//! At `L = 1` the standalone verify timings (`VERIFY_COST`) match single-lane
//! execution; at `L = 2..=4` the 512-expert top-10 MoE weight read grows with
//! the coupon-collector unique-expert count `E_unique(T) = 512 * (1 - (502/512)^T)`,
//! making wasteful speculative rows on uncertain lanes sharply more expensive
//! for peer lanes. `WaveCostModel` seeds a cold-start analytical prior anchored
//! to the measured `L = 1` curve, refines it online with monotonic EMA around
//! existing host boundaries (zero new GPU syncs), and jointly allocates ragged
//! verify row counts `[r_0, ..., r_{L-1}]` across active lanes.

use std::time::Instant;

use super::{CONFIDENCE_WEIGHT, DRAFT_VERIFY_ROWS, MINIMUM_SPEEDUP, PROPOSE_COST, VERIFY_COST};
use crate::engine::verification_budget::choose_verification_lengths;

pub const MAX_LANES: usize = super::super::super::LANES;
pub const MAX_ROWS_PER_LANE: usize = DRAFT_VERIFY_ROWS;
pub const MAX_WAVE_ROWS: usize = super::super::VERIFY_LANE_MAX_TOTAL_ROWS;

/// Default Qwen3.8-Flash-Next MoE routing geometry (512 routed experts, top-10/token).
/// Live decoders override this via [`WaveCostModel::for_config`] (e.g. Qwen4-35B: 256 / 8).
pub const DEFAULT_MOE_NUM_EXPERTS: usize = 512;
const DEFAULT_MOE_TOP_K: usize = 10;

/// Analytical prior coefficients calibrated against measured `L = 1` timings
/// (`VERIFY_COST[1..=4] = [19.293, 25.046, 30.894, 37.861]`) and Wave 1+2
/// multi-lane timings (`L=4, T=4` ~52 ms, `L=4, T=16` ~93 ms):
/// `prior_verify_ms(1, 1..=4) = [19.350, 25.576, 31.680, 37.665]`.
const C_FIXED_MS: f64 = 12.6;
const C_LANE_MS: f64 = 0.4;
const C_EXTRA_LANE_FIXED_MS: f64 = 7.4;
const C_EXPERT_MS: f64 = 0.635;
const C_EXTRA_LANE_EXPERT_DISCOUNT_MS: f64 = 0.075;
const PROPOSE_PER_EXTRA_LANE_MS: f64 = 0.55;

/// Compact Metal MoE (`num_experts <= 256 && top_k <= 8`, e.g. Qwen4-35B-A3B
/// on Apple Silicon Metal with `Tiled64` MoE) cold-start multi-lane verify
/// prior: `base_L = 15.7 + 2.5 * (L - 1)`, marginal `slope = 0.55 ms/row`.
/// At `L=3`: `T=3 -> 22.35 ms`, `T=9 -> 25.65 ms (1.15x)`, `T=15 -> 28.95 ms (1.29x)`.
const COMPACT_BASE_MS: f64 = 15.7;
const COMPACT_EXTRA_LANE_MS: f64 = 2.5;
const COMPACT_SLOPE_PER_ROW_MS: f64 = 0.55;
/// Minimum span (`max_t - min_t`) between directly observed multi-lane verify
/// widths (`L >= 2`) before fitting a live `(base, slope)` line for unvisited
/// widths instead of scaling the cold prior by a single `load_ratio`.
const MIN_WAVE_SLOPE_SPAN: usize = 3;

/// Online EMA update weight (`alpha = 0.15`).
pub const EMA_ALPHA: f64 = 0.15;
/// Bounds for cross-width host-load propagation relative to each entry's cold
/// prior (`base_prior(L, T)`): downward floor (`0.20`) lets fast Metal engines
/// scale all unvisited widths down proportionally without freezing wide widths
/// above narrow observed widths, while upward cap (`1.35`) bounds transient
/// host-contention spikes without inflating the unvisited AR baseline arbitrarily.
const PROPAGATE_MIN_RATIO: f64 = 0.20;
pub const PROPAGATE_MAX_RATIO: f64 = 1.35;
/// Default solo-tree marginal-cost ratio (`slope / base ≈ 0.073`), matching
/// `TreeCostModel::QWEN4_MOE_DEFAULT` (`3.5 / 48.0`) for 512-expert Flash-Next
/// until two distinct widths `>= 4` apart have been directly observed on lane 1.
pub const DEFAULT_TREE_SLOPE_RATIO: f64 =
    crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_MOE_DEFAULT.slope_ms
        / crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_MOE_DEFAULT.base_ms;
/// Cold-start solo-tree marginal-cost ratio (`slope / base ≈ 0.026`) for
/// compact MoE checkpoints (`num_experts <= 256 && top_k <= 8`, e.g. Qwen4-35B-A3B
/// on Apple Silicon Metal), preventing narrow `T=4..7` starvation before OLS fits.
pub const COMPACT_METAL_TREE_SLOPE_RATIO: f64 =
    crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_COMPACT_METAL_DEFAULT.slope_ms
        / crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_COMPACT_METAL_DEFAULT.base_ms;
/// Minimum span (`max_t - min_t`) between observed lane-1 verify widths before
/// fitting a live slope for `TreeCostModel`.
const MIN_TREE_SLOPE_SPAN: usize = 4;

/// Lightweight early-cycle width probe directive for solo Metal verify trees so
/// `fit_tree_cost_model()` acquires a width span `>= MIN_TREE_SLOPE_SPAN` (with
/// `>= 2` samples at each endpoint) and transitions cleanly from cold prior to
/// live OLS on any workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeExploreHint {
    None,
    /// Widen this early probe cycle to at least `target` nodes (`<= cap`).
    AtLeast(usize),
    /// Narrow this early probe cycle to at most `target` nodes when observations
    /// clustered near `cap`.
    AtMost(usize),
}
/// Sanity bounds for wall-clock EMA samples (rejects clock glitches / stalls).
const MIN_SAMPLE_MS: f64 = 0.05;
const MAX_SAMPLE_MS: f64 = 60_000.0;

/// Expected number of unique routed experts touched by `total_rows` tokens
/// under uniform `top_k` routing over `num_experts` experts.
pub fn expected_unique_experts_for(total_rows: usize, num_experts: usize, top_k: usize) -> f64 {
    if total_rows == 0 || num_experts == 0 || top_k == 0 {
        return 0.0;
    }
    let e = num_experts as f64;
    let k = (top_k.min(num_experts)) as f64;
    let p_miss = (e - k) / e;
    e * (1.0 - p_miss.powi(total_rows as i32))
}

/// Expected number of unique routed experts touched by `total_rows` tokens
/// under default Flash-Next top-10 routing over 512 experts.
#[cfg(any(test, feature = "test-hooks"))]
pub fn expected_unique_experts(total_rows: usize) -> f64 {
    expected_unique_experts_for(total_rows, DEFAULT_MOE_NUM_EXPERTS, DEFAULT_MOE_TOP_K)
}

#[inline]
fn is_compact_metal_moe_geometry(num_experts: usize, top_k: usize) -> bool {
    num_experts <= 256 && top_k <= 8
}

/// Cold-start analytical verify cost estimate (ms) for `lanes` concurrent lanes,
/// `total_rows` total verified tokens, and the given MoE geometry.
pub fn prior_verify_ms_for(
    lanes: usize,
    total_rows: usize,
    num_experts: usize,
    top_k: usize,
) -> f64 {
    if total_rows == 0 || lanes == 0 {
        return 0.0;
    }
    let extra_lanes = lanes.saturating_sub(1).min(MAX_LANES - 1) as f64;
    if is_compact_metal_moe_geometry(num_experts, top_k) {
        let base = COMPACT_BASE_MS + COMPACT_EXTRA_LANE_MS * extra_lanes;
        return base + COMPACT_SLOPE_PER_ROW_MS * (total_rows as f64);
    }
    let fixed = C_FIXED_MS + C_LANE_MS * (lanes as f64) + C_EXTRA_LANE_FIXED_MS * extra_lanes;
    let slope = (C_EXPERT_MS - C_EXTRA_LANE_EXPERT_DISCOUNT_MS * extra_lanes).max(0.2);
    fixed + slope * expected_unique_experts_for(total_rows, num_experts, top_k)
}

/// Cold-start analytical verify cost estimate (ms) for `lanes` concurrent lanes
/// and `total_rows` total verified tokens (Flash-Next default geometry).
#[cfg(any(test, feature = "test-hooks"))]
pub fn prior_verify_ms(lanes: usize, total_rows: usize) -> f64 {
    prior_verify_ms_for(
        lanes,
        total_rows,
        DEFAULT_MOE_NUM_EXPERTS,
        DEFAULT_MOE_TOP_K,
    )
}

/// Cold-start proposal cost estimate (ms) for `lanes` batched DFlash2 lanes.
pub fn prior_propose_ms(lanes: usize) -> f64 {
    if lanes == 0 {
        return 0.0;
    }
    PROPOSE_COST + PROPOSE_PER_EXTRA_LANE_MS * (lanes.saturating_sub(1) as f64)
}

/// Per-lane conditional keep probabilities `[p_0, ..., p_{cap-1}]` from the
/// lane's moving kept record blended with optional draft confidence.
pub(super) fn conditional_probs(
    kept: &[f64; DRAFT_VERIFY_ROWS - 1],
    confidence: Option<&[f32]>,
    cap: usize,
) -> Vec<f32> {
    let positions = cap.min(DRAFT_VERIFY_ROWS - 1);
    kept.iter()
        .take(positions)
        .enumerate()
        .map(|(position, &rate)| {
            let factor = confidence
                .and_then(|values| values.get(position))
                .filter(|value| (0.0..=1.0).contains(*value))
                .map_or(1.0, |&value| {
                    (1.0 + CONFIDENCE_WEIGHT * (2.0 * f64::from(value) - 1.0)).clamp(0.5, 1.5)
                });
            (rate * factor).clamp(0.0, 1.0) as f32
        })
        .collect()
}

/// Per-lane inputs for joint ragged wave row selection.
pub struct WaveLaneSpec<'a> {
    pub kept: [f64; DRAFT_VERIFY_ROWS - 1],
    pub confidence: Option<&'a [f32]>,
    /// Maximum draft tokens (`0..=DRAFT_VERIFY_ROWS - 1`); max verify rows is `cap + 1`.
    pub cap: usize,
    /// `true` for adaptive depth (`mtp_adaptive_depth`); `false` pins this lane
    /// at its fixed `cap + 1` rows.
    pub adaptive: bool,
}

#[derive(Clone, Copy, Debug)]
struct PendingVerifyWave {
    lanes: usize,
    total_rows: usize,
    started_at: Instant,
}

/// Per-`L` (`L in 1..=4`) verify & proposal wall-time cost model owned by
/// [`super::DraftSlot`].
#[derive(Clone, Debug)]
pub struct WaveCostModel {
    num_experts: usize,
    top_k: usize,
    /// `verify_ms[L][T]` for `L in 1..=MAX_LANES`, `T in 1..=MAX_WAVE_ROWS`.
    verify_ms: [[f64; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Whether `(L, T)` has ever been directly observed (`false` = unvisited,
    /// tracks bounded multiplicative load scaling; `true` = keeps its own EMA).
    observed: [[bool; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Prior-free per-`(L, T)` observation EMA (ms) for `L in 1..=MAX_LANES`,
    /// `T in 1..=MAX_WAVE_ROWS`, avoiding cold-prior lag when calibrating both
    /// solo verify trees (`L = 1`) and multi-lane live `(base, slope)` curves
    /// (`L >= 2`).
    obs_ema_ms: [[f64; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Direct verify observation counts at `(L, T)`.
    obs_count: [[u32; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// `propose_ms[L]` for `L in 1..=MAX_LANES`.
    propose_ms: [f64; MAX_LANES + 1],
    /// Prior-free proposal EMA (ms) and count for solo Metal trees (`L = 1`).
    lane1_propose_ema_ms: f64,
    lane1_propose_count: u32,
    pending_verify: Option<PendingVerifyWave>,
    pending_propose: Option<(usize, Instant)>,
}

impl Default for WaveCostModel {
    fn default() -> Self {
        Self::new()
    }
}

impl WaveCostModel {
    fn max_rows_for_lanes(lanes: usize) -> usize {
        if lanes == 1 {
            MAX_WAVE_ROWS
        } else {
            (lanes * MAX_ROWS_PER_LANE).min(MAX_WAVE_ROWS)
        }
    }

    pub fn new() -> Self {
        Self::with_moe(DEFAULT_MOE_NUM_EXPERTS, DEFAULT_MOE_TOP_K)
    }

    pub(super) fn for_config(config: &super::super::Config) -> Self {
        Self::with_moe(config.num_experts, config.num_experts_per_tok)
    }

    pub fn with_moe(num_experts: usize, top_k: usize) -> Self {
        let num_experts = num_experts.max(1);
        let top_k = top_k.clamp(1, num_experts);
        let is_default_moe = num_experts == DEFAULT_MOE_NUM_EXPERTS && top_k == DEFAULT_MOE_TOP_K;
        let mut verify_ms = [[0.0f64; MAX_WAVE_ROWS + 1]; MAX_LANES + 1];
        let mut propose_ms = [0.0f64; MAX_LANES + 1];
        for l in 1..=MAX_LANES {
            propose_ms[l] = prior_propose_ms(l);
            let max_t = Self::max_rows_for_lanes(l);
            for t in 1..=max_t {
                verify_ms[l][t] = if is_default_moe && l == 1 && t <= DRAFT_VERIFY_ROWS {
                    VERIFY_COST[t]
                } else {
                    prior_verify_ms_for(l, t, num_experts, top_k)
                };
            }
        }
        Self {
            num_experts,
            top_k,
            verify_ms,
            observed: [[false; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            obs_ema_ms: [[0.0; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            obs_count: [[0; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            propose_ms,
            lane1_propose_ema_ms: 0.0,
            lane1_propose_count: 0,
            pending_verify: None,
            pending_propose: None,
        }
    }

    #[inline]
    fn is_compact_metal_moe(&self) -> bool {
        is_compact_metal_moe_geometry(self.num_experts, self.top_k)
    }

    #[inline]
    fn tree_slope_prior_ratio(&self) -> f64 {
        if self.is_compact_metal_moe() {
            COMPACT_METAL_TREE_SLOPE_RATIO
        } else {
            DEFAULT_TREE_SLOPE_RATIO
        }
    }

    pub fn fit_tree_cost_model(&self) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        let p1 = if self.lane1_propose_count > 0 {
            self.lane1_propose_ema_ms
        } else {
            self.propose_ms[1]
        };
        let prior_ratio = self.tree_slope_prior_ratio();

        let mut min_t = usize::MAX;
        let mut max_t = 0usize;
        let mut w_sum = 0.0f64;
        let mut wt_sum = 0.0f64;
        let mut wv_sum = 0.0f64;
        for t in 1..=MAX_WAVE_ROWS {
            let count = self.obs_count[1][t];
            if count == 0 {
                continue;
            }
            min_t = min_t.min(t);
            max_t = max_t.max(t);
            let w = f64::from(count.min(8));
            w_sum += w;
            wt_sum += w * (t as f64);
            wv_sum += w * self.obs_ema_ms[1][t];
        }

        let (base, slope) = if w_sum == 0.0 {
            // Cold start: anchor scale to `verify_ms[1][1] + propose_ms[1]` with
            // the geometry-calibrated cold slope/base ratio (`~0.026` for compact
            // <=256E/top-8 Metal checkpoints, `~0.073` for 512E Flash-Next).
            let total_1 = self.verify_ms[1][1] + p1;
            let base = (total_1 / (1.0 + prior_ratio)).max(1.0);
            let slope = (base * prior_ratio).max(0.05);
            (base, slope)
        } else {
            let t_bar = wt_sum / w_sum;
            let v_bar = wv_sum / w_sum;
            let total_bar = v_bar + p1;
            let prior_base = (total_bar / (1.0 + prior_ratio * t_bar)).max(1.0);
            let prior_slope = (prior_base * prior_ratio).max(0.05);
            if max_t.saturating_sub(min_t) < MIN_TREE_SLOPE_SPAN {
                // Fewer than two observed widths >= 4 apart: preserve the
                // calibrated `slope/base` ratio anchored to the observed mean
                // instead of fitting `(unvisited_c8 - c1) / 7`.
                (prior_base, prior_slope)
            } else {
                // Weighted OLS across all directly observed lane-1 widths.
                let mut s_tt = 0.0f64;
                let mut s_tv = 0.0f64;
                for t in min_t..=max_t {
                    let count = self.obs_count[1][t];
                    if count == 0 {
                        continue;
                    }
                    let w = f64::from(count.min(8));
                    let dt = (t as f64) - t_bar;
                    let dv = self.obs_ema_ms[1][t] - v_bar;
                    s_tt += w * dt * dt;
                    s_tv += w * dt * dv;
                }
                let fitted_slope = if s_tt > 0.0 { s_tv / s_tt } else { prior_slope };
                let min_slope = (prior_base * 0.01).max(0.05);
                let clamped_fitted = fitted_slope.clamp(min_slope, total_bar.max(1.0));
                let min_end_count = self.obs_count[1][min_t].min(self.obs_count[1][max_t]);
                let fit_weight = f64::from(min_end_count.min(2)) / 2.0;
                let slope =
                    (fit_weight * clamped_fitted + (1.0 - fit_weight) * prior_slope).max(0.05);
                let base = (total_bar - slope * t_bar).max(1.0);
                (base, slope)
            }
        };

        let min_nodes = if self.is_compact_metal_moe() {
            crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_COMPACT_METAL_DEFAULT
                .min_nodes
        } else {
            crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_MOE_DEFAULT.min_nodes
        };
        crate::models::qwen3_5::verify_tree::TreeCostModel {
            base_ms: base,
            slope_ms: slope,
            min_nodes,
            bucketed: false,
        }
    }

    /// Whether the caller explicitly pinned any `MLX_QWEN4_TREE_COST_*` or
    /// `MLX_QWEN4_TREE_MIN_NODES` env override (disables automatic early-width
    /// exploration probes so manual sweeps stay deterministic).
    pub(super) fn tree_cost_model_has_env_override() -> bool {
        [
            "MLX_QWEN4_TREE_COST_BASE",
            "MLX_QWEN4_TREE_COST_SLOPE",
            "MLX_QWEN4_TREE_MIN_NODES",
        ]
        .iter()
        .any(|var| {
            std::env::var(var)
                .ok()
                .is_some_and(|v| !v.trim().is_empty())
        })
    }

    /// Lightweight early-width probe hint for solo Metal verify trees.
    ///
    /// Fires on at most 3 early cycles (`total_obs in {3, 6, 9}`) while lane-1
    /// verify observations either span `< MIN_TREE_SLOPE_SPAN` (4) or still
    /// have `< 2` observations at one span endpoint (`fit_weight < 1.0`),
    /// nudging a single cycle by `>= MIN_TREE_SLOPE_SPAN` so OLS locks onto
    /// the true live hardware slope instead of staying on the cold prior.
    pub fn tree_explore_hint(&self, cap: usize) -> TreeExploreHint {
        let cap = cap.min(MAX_WAVE_ROWS);
        if cap < 1 + MIN_TREE_SLOPE_SPAN {
            return TreeExploreHint::None;
        }
        let mut total_obs = 0u32;
        let mut min_t = usize::MAX;
        let mut max_t = 0usize;
        for (t, &count) in self.obs_count[1].iter().enumerate().skip(1) {
            if count == 0 {
                continue;
            }
            total_obs = total_obs.saturating_add(count);
            min_t = min_t.min(t);
            max_t = max_t.max(t);
        }
        if !(3..=10).contains(&total_obs) || !total_obs.is_multiple_of(3) {
            return TreeExploreHint::None;
        }
        let span = max_t.saturating_sub(min_t);
        if span < MIN_TREE_SLOPE_SPAN {
            let widen = min_t.saturating_add(MIN_TREE_SLOPE_SPAN);
            if widen <= cap {
                TreeExploreHint::AtLeast(widen)
            } else if max_t > MIN_TREE_SLOPE_SPAN {
                TreeExploreHint::AtMost(max_t - MIN_TREE_SLOPE_SPAN)
            } else {
                TreeExploreHint::None
            }
        } else if self.obs_count[1][max_t] < 2 && max_t <= cap {
            TreeExploreHint::AtLeast(max_t)
        } else if self.obs_count[1][min_t] < 2 && min_t >= 1 {
            TreeExploreHint::AtMost(min_t)
        } else {
            TreeExploreHint::None
        }
    }

    /// Build a live-calibrated `TreeCostModel` for Metal solo verify trees from
    /// this cost model's online 1L verify + propose curve (zero hardcoded GPU
    /// core counts; respects `MLX_QWEN4_TREE_COST_*` env overrides).
    pub(super) fn tree_cost_model(&self) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        let mut model = self.fit_tree_cost_model();
        if let Ok(v) = std::env::var("MLX_QWEN4_TREE_COST_BASE")
            && let Ok(parsed) = v.trim().parse::<f64>()
            && parsed.is_finite()
            && parsed >= 0.0
        {
            model.base_ms = parsed;
        }
        if let Ok(v) = std::env::var("MLX_QWEN4_TREE_COST_SLOPE")
            && let Ok(parsed) = v.trim().parse::<f64>()
            && parsed.is_finite()
            && parsed > 0.0
        {
            model.slope_ms = parsed;
        }
        if let Ok(v) = std::env::var("MLX_QWEN4_TREE_MIN_NODES")
            && let Ok(parsed) = v.trim().parse::<usize>()
        {
            model.min_nodes = parsed.clamp(1, crate::models::qwen3_5::verify_tree::MAX_TREE_NODES);
        }
        model.bucketed =
            super::tree_cuda::env_flag_default("MLX_QWEN4_TREE_BUCKETED", model.bucketed);
        model
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn verify_cost(&self, lanes: usize, total_rows: usize) -> f64 {
        self.verify_ms
            .get(lanes)
            .and_then(|row| row.get(total_rows))
            .copied()
            .unwrap_or(0.0)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn propose_cost(&self, lanes: usize) -> f64 {
        self.propose_ms.get(lanes).copied().unwrap_or(0.0)
    }

    /// Record an observed proposal wall time (ms) for an `L`-lane wave.
    pub fn observe_propose(&mut self, lanes: usize, elapsed_ms: f64) {
        if !(1..=MAX_LANES).contains(&lanes)
            || !elapsed_ms.is_finite()
            || !(MIN_SAMPLE_MS..=MAX_SAMPLE_MS).contains(&elapsed_ms)
        {
            return;
        }
        let slot = &mut self.propose_ms[lanes];
        *slot = (1.0 - EMA_ALPHA) * *slot + EMA_ALPHA * elapsed_ms;
        if lanes == 1 {
            let count = self.lane1_propose_count;
            let alpha = (1.0 / f64::from(count.saturating_add(1))).max(EMA_ALPHA);
            self.lane1_propose_ema_ms = if count == 0 {
                elapsed_ms
            } else {
                (1.0 - alpha) * self.lane1_propose_ema_ms + alpha * elapsed_ms
            };
            self.lane1_propose_count = count.saturating_add(1);
        }
    }

    /// Cold prior for `(lanes, total_rows)` (`VERIFY_COST[T]` at `L = 1` for Flash-Next).
    fn base_prior(&self, lanes: usize, total_rows: usize) -> f64 {
        if self.num_experts == DEFAULT_MOE_NUM_EXPERTS
            && self.top_k == DEFAULT_MOE_TOP_K
            && lanes == 1
            && total_rows <= DRAFT_VERIFY_ROWS
        {
            VERIFY_COST[total_rows]
        } else {
            prior_verify_ms_for(lanes, total_rows, self.num_experts, self.top_k)
        }
    }

    /// Fit a 2-parameter live linear curve `(obs_base, slope, fit_weight, mean_ratio)`
    /// across directly observed widths for a multi-lane row (`lanes >= 2`) once
    /// observed widths span at least [`MIN_WAVE_SLOPE_SPAN`] rows.
    fn fit_wave_line(&self, lanes: usize, max_rows: usize) -> Option<(f64, f64, f64, f64)> {
        if !(2..=MAX_LANES).contains(&lanes) {
            return None;
        }
        let mut min_t = usize::MAX;
        let mut max_t = 0usize;
        let mut w_sum = 0.0f64;
        let mut wt_sum = 0.0f64;
        let mut wv_sum = 0.0f64;
        let mut wp_sum = 0.0f64;
        for t in 1..=max_rows {
            let count = self.obs_count[lanes][t];
            if count == 0 {
                continue;
            }
            min_t = min_t.min(t);
            max_t = max_t.max(t);
            let w = f64::from(count.min(8));
            w_sum += w;
            wt_sum += w * (t as f64);
            wv_sum += w * self.obs_ema_ms[lanes][t];
            wp_sum += w * self.base_prior(lanes, t);
        }
        let span = max_t.saturating_sub(min_t);
        if w_sum == 0.0 || span < MIN_WAVE_SLOPE_SPAN {
            return None;
        }
        let t_bar = wt_sum / w_sum;
        let obs_v_bar = wv_sum / w_sum;
        let prior_bar = wp_sum / w_sum;
        let mean_ratio = if prior_bar > MIN_SAMPLE_MS {
            (obs_v_bar / prior_bar).clamp(PROPAGATE_MIN_RATIO, PROPAGATE_MAX_RATIO)
        } else {
            1.0
        };
        let mut s_tt = 0.0f64;
        let mut s_tv = 0.0f64;
        for t in min_t..=max_rows.min(max_t) {
            let count = self.obs_count[lanes][t];
            if count == 0 {
                continue;
            }
            let w = f64::from(count.min(8));
            let dt = (t as f64) - t_bar;
            let dv = self.obs_ema_ms[lanes][t] - obs_v_bar;
            s_tt += w * dt * dt;
            s_tv += w * dt * dv;
        }
        let prior_min = self.base_prior(lanes, min_t);
        let prior_max = self.base_prior(lanes, max_t);
        let scaled_prior_slope = (((prior_max - prior_min) / (span as f64)) * mean_ratio).max(0.05);
        let fitted_slope = if s_tt > 0.0 {
            s_tv / s_tt
        } else {
            scaled_prior_slope
        };
        let min_slope = (obs_v_bar / t_bar.max(1.0) * 0.01).max(0.05);
        let max_slope = (0.75 * obs_v_bar / t_bar.max(1.0)).max(min_slope);
        let clamped_fitted = fitted_slope.clamp(min_slope, max_slope);
        let min_end_count = self.obs_count[lanes][min_t].min(self.obs_count[lanes][max_t]);
        let fit_weight = f64::from(min_end_count.min(2)) / 2.0;
        let slope = (fit_weight * clamped_fitted
            + (1.0 - fit_weight) * scaled_prior_slope.min(max_slope))
        .max(0.05);
        let obs_base = (obs_v_bar - slope * t_bar)
            .max(0.25 * obs_v_bar)
            .max(MIN_SAMPLE_MS);
        Some((obs_base, slope, fit_weight, mean_ratio))
    }

    /// Effective monotonic verify cost vector for `lanes` (`1..=max_rows`).
    /// For `L >= 2`, once observed widths span `>= MIN_WAVE_SLOPE_SPAN`, blends
    /// directly observed widths toward their prior-free `obs_ema_ms` and
    /// interpolates unvisited widths smoothly along the live `(base, slope)` fit.
    fn effective_verify_row(&self, lanes: usize, max_rows: usize) -> [f64; MAX_WAVE_ROWS + 1] {
        let Some((obs_base, slope, fit_weight, mean_ratio)) = self.fit_wave_line(lanes, max_rows)
        else {
            return self.verify_ms[lanes];
        };
        let mut row = [0.0f64; MAX_WAVE_ROWS + 1];
        for t in 1..=max_rows {
            let val = if self.obs_count[lanes][t] > 0 {
                fit_weight * self.obs_ema_ms[lanes][t]
                    + (1.0 - fit_weight) * self.verify_ms[lanes][t]
            } else {
                let fitted = obs_base + slope * (t as f64);
                let prior_scaled = self.base_prior(lanes, t) * mean_ratio;
                fit_weight * fitted + (1.0 - fit_weight) * prior_scaled
            };
            row[t] = val.clamp(MIN_SAMPLE_MS, MAX_SAMPLE_MS);
        }
        for t in 2..=max_rows {
            if row[t] < row[t - 1] {
                row[t] = row[t - 1];
            }
        }
        row
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn effective_verify_cost(&self, lanes: usize, total_rows: usize) -> f64 {
        if !(1..=MAX_LANES).contains(&lanes) {
            return 0.0;
        }
        let max_rows = Self::max_rows_for_lanes(lanes);
        self.effective_verify_row(lanes, max_rows)
            .get(total_rows)
            .copied()
            .unwrap_or(0.0)
    }

    /// Record an observed verify wall time (ms) for `(lanes, total_rows)` with
    /// EMA (`alpha = 0.15`), update prior-free per-`(L, T)` observation EMAs,
    /// interpolate unvisited widths in row `L` from a live 2-parameter
    /// `(base, slope)` fit once `L >= 2` widths span `>= MIN_WAVE_SLOPE_SPAN`
    /// (falling back to bounded `load_ratio` scaling before that), and enforce
    /// monotonic `verify_ms[L][T] >= verify_ms[L][T - 1]`.
    pub fn observe_verify(&mut self, lanes: usize, total_rows: usize, elapsed_ms: f64) {
        if !(1..=MAX_LANES).contains(&lanes)
            || !elapsed_ms.is_finite()
            || !(MIN_SAMPLE_MS..=MAX_SAMPLE_MS).contains(&elapsed_ms)
        {
            return;
        }
        let max_rows = Self::max_rows_for_lanes(lanes);
        if !(1..=max_rows).contains(&total_rows) {
            return;
        }
        let count = self.obs_count[lanes][total_rows];
        let obs_alpha = (1.0 / f64::from(count.saturating_add(1))).max(EMA_ALPHA);
        self.obs_ema_ms[lanes][total_rows] = if count == 0 {
            elapsed_ms
        } else {
            (1.0 - obs_alpha) * self.obs_ema_ms[lanes][total_rows] + obs_alpha * elapsed_ms
        };
        self.obs_count[lanes][total_rows] = count.saturating_add(1);

        let prior_obs = self.base_prior(lanes, total_rows);
        let before = self.verify_ms[lanes][total_rows];
        let updated = (1.0 - EMA_ALPHA) * before + EMA_ALPHA * elapsed_ms;
        let load_ratio = if prior_obs > MIN_SAMPLE_MS {
            (updated / prior_obs).clamp(PROPAGATE_MIN_RATIO, PROPAGATE_MAX_RATIO)
        } else {
            1.0
        };
        self.verify_ms[lanes][total_rows] = updated;
        self.observed[lanes][total_rows] = true;

        let live_fit = self.fit_wave_line(lanes, max_rows);
        for t in 1..=max_rows {
            if t == total_rows || self.observed[lanes][t] {
                continue;
            }
            self.verify_ms[lanes][t] =
                if let Some((obs_base, slope, fit_weight, mean_ratio)) = live_fit {
                    let fitted = obs_base + slope * (t as f64);
                    let prior_scaled = self.base_prior(lanes, t) * mean_ratio;
                    (fit_weight * fitted + (1.0 - fit_weight) * prior_scaled)
                        .clamp(MIN_SAMPLE_MS, MAX_SAMPLE_MS)
                } else {
                    (self.base_prior(lanes, t) * load_ratio).clamp(MIN_SAMPLE_MS, MAX_SAMPLE_MS)
                };
        }
        let row = &mut self.verify_ms[lanes];
        for t in (total_rows + 1)..=max_rows {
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

    /// Record the start of a lazy batched proposal wave whose GPU evaluation
    /// completes at the scheduler's `eval_scheduled_draft_arrays` boundary.
    pub fn start_propose_wave(&mut self, lanes: usize, now: Instant) {
        if (1..=MAX_LANES).contains(&lanes) {
            self.pending_propose = Some((lanes, now));
        } else {
            self.pending_propose = None;
        }
    }

    /// Clear any pending proposal timer (e.g. on eval error, retry, release, or reset).
    pub fn clear_pending_propose(&mut self) {
        self.pending_propose = None;
    }

    /// Complete the in-flight lazy proposal wave at the scheduler's draft eval
    /// boundary and fold its elapsed wall time into `propose_ms[lanes]`.
    pub fn complete_propose_wave(&mut self, now: Instant) {
        let Some((lanes, started_at)) = self.pending_propose.take() else {
            return;
        };
        let elapsed_ms = now.saturating_duration_since(started_at).as_secs_f64() * 1e3;
        self.observe_propose(lanes, elapsed_ms);
    }

    /// Record the start of an actual executed verify wave (`verify_mtp`) with
    /// its true lane count (including anchor-only peers) and total verified rows.
    pub fn start_verify_wave(
        &mut self,
        actual_lanes: usize,
        actual_total_rows: usize,
        now: Instant,
    ) {
        self.pending_propose = None;
        let max_rows = (actual_lanes * MAX_ROWS_PER_LANE).min(MAX_WAVE_ROWS);
        if (1..=MAX_LANES).contains(&actual_lanes)
            && (actual_lanes..=max_rows).contains(&actual_total_rows)
        {
            self.pending_verify = Some(PendingVerifyWave {
                lanes: actual_lanes,
                total_rows: actual_total_rows,
                started_at: now,
            });
        } else {
            self.pending_verify = None;
        }
    }

    /// Clear any pending verify and proposal timers (e.g. on fallback or reset).
    pub fn clear_pending_verify(&mut self) {
        self.pending_verify = None;
        self.pending_propose = None;
    }

    /// Complete the in-flight verify wave at the `commit_mtp` host boundary and
    /// fold its elapsed wall time into `verify_ms[actual_lanes][actual_total_rows]`,
    /// independent of how many lanes committed `keep > 0` taps.
    pub fn complete_verify_wave(&mut self, now: Instant) {
        let Some(pending) = self.pending_verify.take() else {
            return;
        };
        let elapsed_ms = now
            .saturating_duration_since(pending.started_at)
            .as_secs_f64()
            * 1e3;
        self.observe_verify(pending.lanes, pending.total_rows, elapsed_ms);
    }

    /// Jointly select per-lane verify row counts `[r_0, ..., r_{L-1}]` (each in
    /// `1..=cap_i + 1`, capped at [`DRAFT_VERIFY_ROWS`]), charging full
    /// `propose_ms[L]` against speculative shapes (used pre-propose when
    /// deciding whether to run `propose_with_batched` at all).
    ///
    /// - For `L == 1`, delegates to the exact single-lane rule (`VERIFY_COST` /
    ///   `PROPOSE_COST`) so 1L tests remain bit-identical and deterministic.
    /// - For `L >= 2`, allocates ragged draft lengths jointly across adaptive
    ///   lanes against the live-fitted verify curve and `propose_ms[L]`,
    ///   holding any fixed-depth (`adaptive == false`) lanes pinned at
    ///   `cap_i + 1` rows.
    pub fn select_wave_rows(&self, lanes: &[WaveLaneSpec<'_>]) -> Vec<usize> {
        self.select_wave_rows_with_propose(lanes, false)
    }

    /// Jointly select per-lane verify row counts AFTER `propose_with_batched`
    /// has already executed: treats `propose_ms = 0.0` (sunk cost!) so already-
    /// computed drafts that beat `L / verify[L][L] * MINIMUM_SPEEDUP` are never
    /// discarded back to `[1; n]`.
    pub fn select_wave_rows_sunk(&self, lanes: &[WaveLaneSpec<'_>]) -> Vec<usize> {
        self.select_wave_rows_with_propose(lanes, true)
    }

    fn select_wave_rows_with_propose(
        &self,
        lanes: &[WaveLaneSpec<'_>],
        sunk_propose: bool,
    ) -> Vec<usize> {
        let n = lanes.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 || n > MAX_LANES {
            let propose_ms = if sunk_propose { 0.0 } else { PROPOSE_COST };
            return lanes
                .iter()
                .map(|spec| {
                    let max_rows = spec.cap.min(MAX_ROWS_PER_LANE - 1) + 1;
                    if !spec.adaptive {
                        return max_rows;
                    }
                    let cond = conditional_probs(&spec.kept, spec.confidence, spec.cap);
                    let costs: Vec<Option<f64>> = VERIFY_COST
                        .iter()
                        .map(|&cost| (cost > 0.0).then_some(cost))
                        .collect();
                    choose_verification_lengths(
                        &[cond.as_slice()],
                        &costs,
                        propose_ms,
                        VERIFY_COST[1],
                        MINIMUM_SPEEDUP,
                    )
                    .and_then(|lengths| lengths.first().copied())
                    .map_or(1, |proposals| proposals + 1)
                })
                .collect();
        }

        let max_t = (n * MAX_ROWS_PER_LANE).min(MAX_WAVE_ROWS);

        if lanes.iter().all(|spec| !spec.adaptive) {
            let mut rows: Vec<usize> = lanes
                .iter()
                .map(|spec| spec.cap.min(MAX_ROWS_PER_LANE - 1) + 1)
                .collect();
            let mut total: usize = rows.iter().sum();
            while total > max_t {
                if let Some((idx, _)) = rows
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| **r > 1)
                    .max_by_key(|(_, r)| **r)
                {
                    rows[idx] -= 1;
                    total -= 1;
                } else {
                    break;
                }
            }
            return rows;
        }

        let per_lane_cond: Vec<Vec<f32>> = lanes
            .iter()
            .map(|spec| conditional_probs(&spec.kept, spec.confidence, spec.cap))
            .collect();

        let propose_ms = if sunk_propose {
            0.0
        } else {
            self.propose_ms[n]
        };
        let verify_row = self.effective_verify_row(n, max_t);

        // Pure adaptive wave: invoke the shared engine optimizer directly.
        if lanes.iter().all(|spec| spec.adaptive) {
            let cond_refs: Vec<&[f32]> = per_lane_cond.iter().map(Vec::as_slice).collect();
            let costs: Vec<Option<f64>> = verify_row[..=max_t]
                .iter()
                .map(|&cost| (cost > 0.0).then_some(cost))
                .collect();
            let ar_ms = verify_row[n];
            return choose_verification_lengths(
                &cond_refs,
                &costs,
                propose_ms,
                ar_ms,
                MINIMUM_SPEEDUP,
            )
            .map(|drafts| drafts.into_iter().map(|d| d + 1).collect())
            .unwrap_or_else(|| vec![1; n]);
        }

        // Mixed wave: pin fixed-depth lanes at `cap_i + 1` rows (clamped fairly
        // if fixed lanes alone exceed `max_t - adaptive_lanes`) and run the
        // identical greedy prefix-survival allocation over adaptive lanes.
        let survival: Vec<Vec<f64>> = per_lane_cond
            .iter()
            .map(|cond| {
                let mut prod = 1.0f64;
                cond.iter()
                    .map(|&p| {
                        prod *= f64::from(p);
                        prod
                    })
                    .collect()
            })
            .collect();

        let mut drafts = vec![0usize; n];
        let mut queries = n;
        for (i, spec) in lanes.iter().enumerate() {
            if !spec.adaptive {
                let fixed_drafts = spec.cap.min(MAX_ROWS_PER_LANE - 1);
                drafts[i] = fixed_drafts;
                queries += fixed_drafts;
            }
        }
        while queries > max_t {
            if let Some((idx, _)) = drafts
                .iter()
                .enumerate()
                .filter(|&(i, d)| !lanes[i].adaptive && *d > 0)
                .max_by_key(|(_, d)| **d)
            {
                drafts[idx] -= 1;
                queries -= 1;
            } else {
                break;
            }
        }
        let mut expected = 0.0f64;
        for (i, spec) in lanes.iter().enumerate() {
            expected += 1.0;
            if !spec.adaptive {
                expected += survival[i][..drafts[i]].iter().sum::<f64>();
            }
        }

        let mut best = drafts.clone();
        let base_verify = verify_row[queries];
        let mut best_rate = if queries == n {
            expected / base_verify * MINIMUM_SPEEDUP
        } else {
            expected / (propose_ms + base_verify)
        };

        loop {
            let next = survival
                .iter()
                .enumerate()
                .filter(|&(i, _)| lanes[i].adaptive)
                .filter_map(|(i, s)| s.get(drafts[i]).map(|&p| (i, p)))
                .max_by(|(a, pa), (b, pb)| pa.total_cmp(pb).then_with(|| b.cmp(a)));
            let Some((lane_idx, probability)) = next else {
                break;
            };
            drafts[lane_idx] += 1;
            queries += 1;
            expected += probability;
            if queries > max_t {
                break;
            }
            let verify_ms = verify_row[queries];
            if !verify_ms.is_finite() || verify_ms <= 0.0 {
                continue;
            }
            let rate = expected / (propose_ms + verify_ms);
            if rate > best_rate {
                best_rate = rate;
                best.clone_from(&drafts);
            }
        }

        best.into_iter().map(|d| d + 1).collect()
    }
}
