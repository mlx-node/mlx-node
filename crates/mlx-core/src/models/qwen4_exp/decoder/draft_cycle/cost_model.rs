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
/// on Apple Silicon Metal) in the dense regime (`ctx <= 2048`).
pub const COMPACT_METAL_TREE_SLOPE_RATIO: f64 =
    crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_COMPACT_METAL_DEFAULT.slope_ms
        / crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_COMPACT_METAL_DEFAULT.base_ms;
/// Cold-start solo-tree marginal-cost ratio for compact Metal MoE in the
/// mid-context sparse QSA regime (`2049..=16384`).
pub const COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_MID: f64 = 0.045;
/// Cold-start solo-tree marginal-cost ratio for compact Metal MoE in the
/// long-context sparse QSA + indexer regime (`16385..=65536`).
pub const COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_LONG: f64 = 0.060;
/// Cold-start solo-tree marginal-cost ratio for compact Metal MoE in the
/// very-long-context sparse QSA + indexer regime (`> 65536`, e.g. 100K-200K).
pub const COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_XLONG: f64 = 0.055;
/// Number of context-length regimes for lane-1 solo Metal verify-tree calibration:
/// - Bucket 0 (`<= 2048`): dense QSA regime.
/// - Bucket 1 (`2049..=16384`): mid-context sparse QSA regime.
/// - Bucket 2 (`16385..=65536`): long-context sparse QSA + indexer regime.
/// - Bucket 3 (`> 65536`): very-long-context sparse QSA + indexer regime.
pub const NUM_TREE_CTX_BUCKETS: usize = 4;
pub const TREE_CTX_DENSE_MAX: usize = 2048;
pub const TREE_CTX_SPARSE_MID_MAX: usize = 16_384;
pub const TREE_CTX_SPARSE_LONG_MAX: usize = 65_536;
/// Relative latency shift threshold (`35%`) that resets stale lane-1 bucket EMAs
/// when context length or thermal state shifts abruptly within a bucket.
const TREE_BUCKET_SHIFT_RESET_FRAC: f64 = 0.35;
/// Minimum span (`max_t - min_t`) between observed lane-1 verify widths before
/// fitting a live slope for `TreeCostModel`.
const MIN_TREE_SLOPE_SPAN: usize = 4;

/// Map context length (`anchor_pos = history.len()`) to one of the 4 lane-1
/// solo verify-tree calibration regimes.
#[inline]
pub const fn tree_ctx_bucket(ctx_len: usize) -> usize {
    if ctx_len <= TREE_CTX_DENSE_MAX {
        0
    } else if ctx_len <= TREE_CTX_SPARSE_MID_MAX {
        1
    } else if ctx_len <= TREE_CTX_SPARSE_LONG_MAX {
        2
    } else {
        3
    }
}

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

/// Per-context-bucket prior-free lane-1 verify observation EMAs so dense
/// short-context turns (`<= 2K`) never contaminate long-context sparse QSA
/// (`> 16K`) slope fits.
#[derive(Clone, Copy, Debug)]
struct TreeCtxBucket {
    obs_ema_ms: [f64; MAX_WAVE_ROWS + 1],
    obs_count: [u32; MAX_WAVE_ROWS + 1],
}

impl TreeCtxBucket {
    const fn empty() -> Self {
        Self {
            obs_ema_ms: [0.0; MAX_WAVE_ROWS + 1],
            obs_count: [0; MAX_WAVE_ROWS + 1],
        }
    }

    fn reset(&mut self) {
        self.obs_ema_ms.fill(0.0);
        self.obs_count.fill(0);
    }
}

/// Cached env overrides for solo Metal `TreeCostModel` (evaluated once via
/// `OnceLock` in production; read live in tests so env-var sweeps stay exact).
#[derive(Clone, Copy, Debug)]
struct TreeCostEnvOverrides {
    base_ms: Option<f64>,
    slope_ms: Option<f64>,
    min_nodes: Option<usize>,
    bucketed: Option<bool>,
}

impl TreeCostEnvOverrides {
    fn read_live() -> Self {
        let base_ms = std::env::var("MLX_QWEN4_TREE_COST_BASE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0);
        let slope_ms = std::env::var("MLX_QWEN4_TREE_COST_SLOPE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let min_nodes = std::env::var("MLX_QWEN4_TREE_MIN_NODES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, crate::models::qwen3_5::verify_tree::MAX_TREE_NODES));
        let bucketed = std::env::var("MLX_QWEN4_TREE_BUCKETED").ok().and_then(|v| {
            let t = v.trim();
            if t.eq_ignore_ascii_case("0")
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("off")
                || t.eq_ignore_ascii_case("no")
            {
                Some(false)
            } else if t.eq_ignore_ascii_case("1")
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case("on")
                || t.eq_ignore_ascii_case("yes")
            {
                Some(true)
            } else {
                None
            }
        });
        Self {
            base_ms,
            slope_ms,
            min_nodes,
            bucketed,
        }
    }

    fn get() -> Self {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            Self::read_live()
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            static CACHED: std::sync::OnceLock<TreeCostEnvOverrides> = std::sync::OnceLock::new();
            *CACHED.get_or_init(Self::read_live)
        }
    }

    #[cfg(not(any(test, feature = "test-hooks")))]
    fn has_any_cost_override(&self) -> bool {
        self.base_ms.is_some() || self.slope_ms.is_some() || self.min_nodes.is_some()
    }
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
    /// Context-regime-bucketed lane-1 verify EMAs
    /// (`0: <=2K`, `1: 2K..16K`, `2: 16K..64K`, `3: >64K`).
    tree_ctx_buckets: [TreeCtxBucket; NUM_TREE_CTX_BUCKETS],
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
            tree_ctx_buckets: [TreeCtxBucket::empty(); NUM_TREE_CTX_BUCKETS],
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
    fn tree_slope_prior_ratio_for_bucket(&self, bucket: usize) -> f64 {
        if self.is_compact_metal_moe() {
            match bucket {
                0 => COMPACT_METAL_TREE_SLOPE_RATIO,
                1 => COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_MID,
                2 => COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_LONG,
                _ => COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_XLONG,
            }
        } else {
            DEFAULT_TREE_SLOPE_RATIO
        }
    }

    pub fn fit_tree_cost_model(&self) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        self.fit_tree_cost_model_for_ctx(0)
    }

    pub fn fit_tree_cost_model_for_ctx(
        &self,
        ctx_len: usize,
    ) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        let bucket_idx = tree_ctx_bucket(ctx_len);
        let bucket = &self.tree_ctx_buckets[bucket_idx];
        let p1 = if self.lane1_propose_count > 0 {
            self.lane1_propose_ema_ms
        } else {
            self.propose_ms[1]
        };
        let prior_ratio = self.tree_slope_prior_ratio_for_bucket(bucket_idx);

        let mut min_t = usize::MAX;
        let mut max_t = 0usize;
        let mut w_sum = 0.0f64;
        let mut wt_sum = 0.0f64;
        let mut wv_sum = 0.0f64;
        for t in 1..=MAX_WAVE_ROWS {
            let count = bucket.obs_count[t];
            if count == 0 {
                continue;
            }
            min_t = min_t.min(t);
            max_t = max_t.max(t);
            let w = f64::from(count.min(8));
            w_sum += w;
            wt_sum += w * (t as f64);
            wv_sum += w * bucket.obs_ema_ms[t];
        }

        let (base, slope) = if w_sum == 0.0 {
            // Cold start for this context bucket: anchor scale to
            // `verify_ms[1][1] + propose_ms[1]` with the context- and
            // geometry-calibrated cold slope/base ratio (`0.026` dense,
            // `0.045` sparse_mid, `0.060` sparse_long, `0.055` sparse_xlong
            // for compact Metal MoE; `~0.073` for 512E Flash-Next).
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
                // Fewer than two observed widths >= 4 apart in this context
                // bucket: preserve the calibrated `slope/base` ratio anchored
                // to the observed mean.
                (prior_base, prior_slope)
            } else {
                // Weighted OLS across all directly observed widths in this context bucket.
                let mut s_tt = 0.0f64;
                let mut s_tv = 0.0f64;
                for t in min_t..=max_t {
                    let count = bucket.obs_count[t];
                    if count == 0 {
                        continue;
                    }
                    let w = f64::from(count.min(8));
                    let dt = (t as f64) - t_bar;
                    let dv = bucket.obs_ema_ms[t] - v_bar;
                    s_tt += w * dt * dt;
                    s_tv += w * dt * dv;
                }
                let fitted_slope = if s_tt > 0.0 { s_tv / s_tt } else { prior_slope };
                // Floor OLS slope at 40% of the context bucket's prior slope in
                // Buckets 0..=2 (25% in Bucket 3 > 64K so flatter optimized
                // long-context kernels can adapt freely) so noisy negative/flat
                // fits cannot collapse slope to ~0 and lock trees at T=16.
                let min_slope_frac = if bucket_idx >= 3 { 0.25 } else { 0.40 };
                let min_slope = (prior_slope * min_slope_frac).max(0.05);
                let clamped_fitted = fitted_slope.clamp(min_slope, total_bar.max(1.0));
                let min_end_count = bucket.obs_count[min_t].min(bucket.obs_count[max_t]);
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
        #[cfg(any(test, feature = "test-hooks"))]
        {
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
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            TreeCostEnvOverrides::get().has_any_cost_override()
        }
    }

    /// Lightweight early-width probe hint for solo Metal verify trees in bucket 0.
    pub fn tree_explore_hint(&self, cap: usize) -> TreeExploreHint {
        self.tree_explore_hint_for_ctx(cap, 0)
    }

    /// Per-context-bucket early-width probe hint for solo Metal verify trees.
    ///
    /// Fires on at most 3 early cycles per bucket (`total_obs_in_bucket in {2, 5, 8}`)
    /// while that bucket's observations either span `< MIN_TREE_SLOPE_SPAN` (4)
    /// or still have `< 2` observations at one span endpoint (`fit_weight < 1.0`).
    /// When observations clustered high (`min_t >= 11`), probes `AtMost(8)`
    /// directly so OLS compares `T=8` against `T=14..16` across a `>= 6` span.
    pub fn tree_explore_hint_for_ctx(&self, cap: usize, ctx_len: usize) -> TreeExploreHint {
        let cap = cap.min(MAX_WAVE_ROWS);
        if cap < 1 + MIN_TREE_SLOPE_SPAN {
            return TreeExploreHint::None;
        }
        let bucket = &self.tree_ctx_buckets[tree_ctx_bucket(ctx_len)];
        let mut total_obs = 0u32;
        let mut min_t = usize::MAX;
        let mut max_t = 0usize;
        for (t, &count) in bucket.obs_count.iter().enumerate().skip(1) {
            if count == 0 {
                continue;
            }
            total_obs = total_obs.saturating_add(count);
            min_t = min_t.min(t);
            max_t = max_t.max(t);
        }
        if !matches!(total_obs, 2 | 5 | 8) {
            return TreeExploreHint::None;
        }
        let span = max_t.saturating_sub(min_t);
        if span < MIN_TREE_SLOPE_SPAN {
            if min_t >= 11 {
                TreeExploreHint::AtMost(8.min(cap))
            } else {
                let widen = min_t.saturating_add(MIN_TREE_SLOPE_SPAN);
                if widen <= cap {
                    TreeExploreHint::AtLeast(widen)
                } else if max_t > MIN_TREE_SLOPE_SPAN {
                    TreeExploreHint::AtMost(max_t - MIN_TREE_SLOPE_SPAN)
                } else {
                    TreeExploreHint::None
                }
            }
        } else if bucket.obs_count[max_t] < 2 && max_t <= cap {
            TreeExploreHint::AtLeast(max_t)
        } else if bucket.obs_count[min_t] < 2 && min_t >= 1 {
            TreeExploreHint::AtMost(min_t)
        } else {
            TreeExploreHint::None
        }
    }

    /// Build a live-calibrated `TreeCostModel` for Metal solo verify trees in
    /// context bucket 0 (delegates to [`Self::tree_cost_model_for_ctx`]).
    #[allow(dead_code)]
    pub(super) fn tree_cost_model(&self) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        self.tree_cost_model_for_ctx(0)
    }

    /// Build a live-calibrated `TreeCostModel` for Metal solo verify trees at
    /// context length `ctx_len` (zero hardcoded GPU core counts; respects
    /// `MLX_QWEN4_TREE_COST_*` env overrides).
    pub(super) fn tree_cost_model_for_ctx(
        &self,
        ctx_len: usize,
    ) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        let mut model = self.fit_tree_cost_model_for_ctx(ctx_len);
        let env = TreeCostEnvOverrides::get();
        if let Some(base_ms) = env.base_ms {
            model.base_ms = base_ms;
        }
        if let Some(slope_ms) = env.slope_ms {
            model.slope_ms = slope_ms;
        }
        if let Some(min_nodes) = env.min_nodes {
            model.min_nodes = min_nodes;
        }
        if let Some(bucketed) = env.bucketed {
            model.bucketed = bucketed;
        }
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

    /// Record an observed verify wall time (ms) for `(lanes, total_rows)` in
    /// context bucket 0 (delegates to [`Self::observe_verify_ctx`]).
    pub fn observe_verify(&mut self, lanes: usize, total_rows: usize, elapsed_ms: f64) {
        self.observe_verify_ctx(lanes, total_rows, elapsed_ms, 0);
    }

    /// Record an observed verify wall time (ms) for `(lanes, total_rows)` at
    /// context length `ctx_len`, bucketing lane-1 solo tree observations by
    /// context regime (`0: <= 2048`, `1: 2049..=16384`, `2: 16385..=65536`,
    /// `3: > 65536`) and resetting stale bucket EMAs when a new sample shifts
    /// `> 35%` from the bucket's expected latency at `total_rows`.
    pub fn observe_verify_ctx(
        &mut self,
        lanes: usize,
        total_rows: usize,
        elapsed_ms: f64,
        ctx_len: usize,
    ) {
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
        if lanes == 1 {
            let bucket_idx = tree_ctx_bucket(ctx_len);
            let bucket = &mut self.tree_ctx_buckets[bucket_idx];
            // Only trigger a >35% regime-shift reset against an already-measured
            // width EMA; comparing a first observation at a new exploratory width
            // against a cold prior extrapolation can erase valid measurements on
            // steep cost curves.
            if bucket.obs_count[total_rows] > 0 {
                let expected_ms = bucket.obs_ema_ms[total_rows];
                if expected_ms > MIN_SAMPLE_MS
                    && ((elapsed_ms - expected_ms).abs() / expected_ms)
                        > TREE_BUCKET_SHIFT_RESET_FRAC
                {
                    bucket.reset();
                }
            }
            let b_count = bucket.obs_count[total_rows];
            let b_alpha = (1.0 / f64::from(b_count.saturating_add(1))).max(EMA_ALPHA);
            bucket.obs_ema_ms[total_rows] = if b_count == 0 {
                elapsed_ms
            } else {
                (1.0 - b_alpha) * bucket.obs_ema_ms[total_rows] + b_alpha * elapsed_ms
            };
            bucket.obs_count[total_rows] = b_count.saturating_add(1);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn geometric(q: f32) -> [f32; MAX_WAVE_ROWS] {
        let mut estimates = [0.0f32; MAX_WAVE_ROWS];
        let mut p = 1.0f32;
        for slot in &mut estimates {
            *slot = p;
            p *= q;
        }
        estimates
    }

    #[test]
    fn context_buckets_prevent_2k_to_40k_cross_contamination() {
        let mut model = WaveCostModel::with_moe(256, 8);
        assert_eq!(tree_ctx_bucket(0), 0);
        assert_eq!(tree_ctx_bucket(2048), 0);
        assert_eq!(tree_ctx_bucket(2049), 1);
        assert_eq!(tree_ctx_bucket(16_384), 1);
        assert_eq!(tree_ctx_bucket(16_385), 2);
        assert_eq!(tree_ctx_bucket(40_000), 2);

        // Converge bucket 0 (dense <= 2K) on a very flat short-context curve:
        // verify(T) = 14.0 + 0.35 * T, propose = 2.0 ms.
        for _ in 0..8 {
            model.observe_propose(1, 2.0);
            model.observe_verify_ctx(1, 6, 16.1, 1_500);
            model.observe_verify_ctx(1, 14, 18.9, 1_500);
        }
        let fit_2k = model.fit_tree_cost_model_for_ctx(1_500);
        assert!(
            (fit_2k.slope_ms - 0.35).abs() < 0.05,
            "2K bucket should fit flat ~0.35 ms/node slope, got {fit_2k:?}"
        );

        // Entering a 40K-context turn (bucket 2) must start completely clean on
        // the 0.060 sparse-long prior — ZERO contamination from the 2K bucket!
        let cold_40k = model.fit_tree_cost_model_for_ctx(40_000);
        assert!(
            (cold_40k.slope_ms / cold_40k.base_ms - COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_LONG)
                .abs()
                < 1e-6,
            "40K bucket must start on 0.060 prior ratio without 2K contamination, got {cold_40k:?}"
        );
        // Mid-context bucket (8K) uses 0.045 prior cleanly.
        let cold_8k = model.fit_tree_cost_model_for_ctx(8_000);
        assert!(
            (cold_8k.slope_ms / cold_8k.base_ms - COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_MID).abs()
                < 1e-6,
            "8K bucket must start on 0.045 prior ratio, got {cold_8k:?}"
        );

        // Recording 40K observations must never alter bucket 0's converged 2K fit.
        for _ in 0..4 {
            model.observe_verify_ctx(1, 8, 36.0, 40_000);
            model.observe_verify_ctx(1, 14, 48.0, 40_000);
        }
        let fit_40k = model.fit_tree_cost_model_for_ctx(40_000);
        assert!(
            (fit_40k.slope_ms - 2.0).abs() < 0.1,
            "40K bucket should fit live ~2.0 ms/node slope, got {fit_40k:?}"
        );
        let fit_2k_after = model.fit_tree_cost_model_for_ctx(1_500);
        assert!(
            (fit_2k_after.slope_ms - fit_2k.slope_ms).abs() < 1e-9,
            "40K observations must never contaminate 2K bucket: before={fit_2k:?} after={fit_2k_after:?}"
        );
    }

    #[test]
    fn steep_40k_prior_selects_compact_tree_instead_of_oversized_14_to_16() {
        let model = WaveCostModel::with_moe(256, 8);
        let dense_cold = model.fit_tree_cost_model_for_ctx(1_024);
        let long_cold = model.fit_tree_cost_model_for_ctx(40_000);

        // Realistic bushy/high-confidence estimates (q = 0.82 geometric):
        // Old flat 0.026 dense prior picks T=12..14, whereas the 40K 0.060
        // sparse-long prior picks compact T=8..9.
        let est = geometric(0.82);
        let t_dense = dense_cold.choose_tree_size(&est);
        let t_40k = long_cold.choose_tree_size(&est);
        assert!(
            t_dense >= 12,
            "dense 0.026 prior should pick wide T >= 12 on q=0.82, got {t_dense}"
        );
        assert!(
            (8..=9).contains(&t_40k),
            "40K 0.060 sparse-long prior must pick compact T in 8..=9 instead of 14..16, got {t_40k} ({long_cold:?})"
        );
    }

    #[test]
    fn per_bucket_exploration_probes_at_most_8_when_min_t_ge_11_and_respects_floor_and_shift() {
        let mut model = WaveCostModel::with_moe(256, 8);
        let ctx = 40_000;

        // 1. High-cluster observations at T=14..15 in 40K bucket probe AtMost(8) at obs=2.
        assert_eq!(
            model.tree_explore_hint_for_ctx(16, ctx),
            TreeExploreHint::None
        );
        model.observe_verify_ctx(1, 14, 46.0, ctx);
        assert_eq!(
            model.tree_explore_hint_for_ctx(16, ctx),
            TreeExploreHint::None
        );
        model.observe_verify_ctx(1, 15, 48.0, ctx);
        assert_eq!(
            model.tree_explore_hint_for_ctx(16, ctx),
            TreeExploreHint::AtMost(8),
            "min_t=14 >= 11 at obs=2 must probe AtMost(8) for span >= 6 comparison"
        );
        // Bucket 0 remains independent (0 obs -> None).
        assert_eq!(
            model.tree_explore_hint_for_ctx(16, 1000),
            TreeExploreHint::None
        );

        // Execute probe at T=8 (obs=3 -> None), then obs=4 (None), then obs=5 probes endpoint with count < 2.
        model.observe_verify_ctx(1, 8, 34.0, ctx);
        assert_eq!(
            model.tree_explore_hint_for_ctx(16, ctx),
            TreeExploreHint::None
        );
        model.observe_verify_ctx(1, 10, 38.0, ctx);
        assert_eq!(
            model.tree_explore_hint_for_ctx(16, ctx),
            TreeExploreHint::None
        );
        model.observe_verify_ctx(1, 10, 38.0, ctx);
        assert_eq!(
            model.tree_explore_hint_for_ctx(16, ctx),
            TreeExploreHint::AtLeast(15),
            "at obs=5 with span=7 and obs_count[15]==1, probes AtLeast(15)"
        );
        model.observe_verify_ctx(1, 15, 48.0, ctx);
        model.observe_verify_ctx(1, 10, 38.0, ctx);
        model.observe_verify_ctx(1, 10, 38.0, ctx);
        assert_eq!(
            model.tree_explore_hint_for_ctx(16, ctx),
            TreeExploreHint::AtMost(8),
            "at obs=8 with obs_count[8]==1, probes AtMost(8) to reach full OLS weight"
        );
        model.observe_verify_ctx(1, 8, 34.0, ctx);
        let fit = model.fit_tree_cost_model_for_ctx(ctx);
        assert!(
            (fit.slope_ms - 2.0).abs() < 0.05,
            "converged 40K OLS must lock onto 2.0 ms/node, got {fit:?}"
        );

        // 2. OLS slope floor >= 0.40 * prior_slope prevents flat/negative noise collapse.
        let mut noisy = WaveCostModel::with_moe(256, 8);
        for _ in 0..3 {
            noisy.observe_propose(1, 2.0);
            noisy.observe_verify_ctx(1, 8, 36.0, ctx);
            noisy.observe_verify_ctx(1, 14, 35.0, ctx); // inverted noise!
        }
        let noisy_fit = noisy.fit_tree_cost_model_for_ctx(ctx);
        let expected_t_bar = 11.0;
        let expected_total_bar = 35.5 + 2.0;
        let prior_base = expected_total_bar
            / (1.0 + COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_LONG * expected_t_bar);
        let prior_slope = prior_base * COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_LONG;
        let expected_floor = (prior_slope * 0.40).max(0.05);
        assert!(
            noisy_fit.slope_ms + 1e-6 >= expected_floor,
            "OLS slope must not collapse below 0.40 * prior_slope ({expected_floor:.3}), got {noisy_fit:?}"
        );

        // 3. >35% regime shift within a bucket resets stale EMAs cleanly and re-enables exploration.
        let mut shifted = WaveCostModel::with_moe(256, 8);
        for _ in 0..5 {
            shifted.observe_propose(1, 2.0);
            shifted.observe_verify_ctx(1, 8, 22.0, ctx);
            shifted.observe_verify_ctx(1, 14, 28.0, ctx);
        }
        assert!((shifted.fit_tree_cost_model_for_ctx(ctx).slope_ms - 1.0).abs() < 0.05);
        // Sudden +80% latency jump (e.g. context grew from 20K -> 100K inside bucket 2).
        shifted.observe_verify_ctx(1, 14, 52.0, ctx);
        let after_shift = shifted.fit_tree_cost_model_for_ctx(ctx);
        assert!(
            (after_shift.slope_ms / after_shift.base_ms
                - COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_LONG)
                .abs()
                < 1e-6,
            ">35% shift must reset stale bucket EMAs back to calibrated prior ratio, got {after_shift:?}"
        );
        // One more observation triggers fresh exploration at obs=2!
        shifted.observe_verify_ctx(1, 14, 52.0, ctx);
        assert_eq!(
            shifted.tree_explore_hint_for_ctx(16, ctx),
            TreeExploreHint::AtMost(8)
        );

        // 4. Alternating exploratory widths on a stable steep curve (8 -> 20ms,
        //    14 -> 40ms) must NOT trigger spurious shift resets and must converge
        //    to the true 20/6 = 3.333 ms/node slope.
        let mut steep = WaveCostModel::with_moe(256, 8);
        steep.observe_propose(1, 2.0);
        for _ in 0..3 {
            steep.observe_verify_ctx(1, 8, 20.0, ctx);
            steep.observe_verify_ctx(1, 14, 40.0, ctx);
        }
        let steep_fit = steep.fit_tree_cost_model_for_ctx(ctx);
        assert!(
            (steep_fit.slope_ms - (20.0 / 6.0)).abs() < 0.05,
            "steep curve alternating widths must converge to 3.333 ms/node without reset ping-pong, got {steep_fit:?}"
        );
    }

    #[test]
    fn bucket3_long_context_isolated_from_bucket2_and_allows_flatter_ols_fit() {
        assert_eq!(NUM_TREE_CTX_BUCKETS, 4);
        assert_eq!(tree_ctx_bucket(TREE_CTX_SPARSE_LONG_MAX), 2);
        assert_eq!(tree_ctx_bucket(TREE_CTX_SPARSE_LONG_MAX + 1), 3);
        assert_eq!(tree_ctx_bucket(100_000), 3);
        assert_eq!(tree_ctx_bucket(200_000), 3);

        let mut model = WaveCostModel::with_moe(256, 8);

        // Converge Bucket 2 (40K) on a steep 2.0 ms/node curve.
        for _ in 0..6 {
            model.observe_propose(1, 2.0);
            model.observe_verify_ctx(1, 8, 36.0, 40_000);
            model.observe_verify_ctx(1, 14, 48.0, 40_000);
        }
        let fit_40k = model.fit_tree_cost_model_for_ctx(40_000);
        assert!(
            (fit_40k.slope_ms - 2.0).abs() < 0.05,
            "40K Bucket 2 should fit 2.0 ms/node, got {fit_40k:?}"
        );

        // Entering Bucket 3 (> 65_536, e.g. 128K) starts cleanly on its 0.055
        // prior ratio with zero contamination from Bucket 2.
        let cold_128k = model.fit_tree_cost_model_for_ctx(128_000);
        assert!(
            (cold_128k.slope_ms / cold_128k.base_ms - COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_XLONG)
                .abs()
                < 1e-6,
            "128K Bucket 3 must start on 0.055 prior ratio without Bucket 2 contamination, got {cold_128k:?}"
        );
        // Bucket 3 exploration starts independently of Bucket 2's observation count.
        assert_eq!(
            model.tree_explore_hint_for_ctx(16, 128_000),
            TreeExploreHint::None
        );

        // Record a flatter optimized long-context curve in Bucket 3 (slope = 0.40 ms/node,
        // below Bucket 2's 0.40 * prior_slope ≈ 0.48 ms/node floor, above Bucket 3's
        // 0.25 * prior_slope ≈ 0.30 ms/node floor).
        for _ in 0..4 {
            model.observe_verify_ctx(1, 8, 32.0, 128_000);
            model.observe_verify_ctx(1, 14, 34.4, 128_000);
        }
        let fit_128k = model.fit_tree_cost_model_for_ctx(128_000);
        assert!(
            (fit_128k.slope_ms - 0.40).abs() < 0.05,
            "128K Bucket 3 must adapt freely to flat 0.40 ms/node slope via 0.25 floor, got {fit_128k:?}"
        );

        // Bucket 3 observations must never contaminate Bucket 2's converged 40K fit.
        let fit_40k_after = model.fit_tree_cost_model_for_ctx(40_000);
        assert!(
            (fit_40k_after.slope_ms - fit_40k.slope_ms).abs() < 1e-9,
            "128K Bucket 3 observations must not contaminate Bucket 2: before={fit_40k:?} after={fit_40k_after:?}"
        );

        // Inverted noise in Bucket 3 still respects the 0.25 * prior_slope floor.
        let mut noisy = WaveCostModel::with_moe(256, 8);
        for _ in 0..3 {
            noisy.observe_propose(1, 2.0);
            noisy.observe_verify_ctx(1, 8, 36.0, 150_000);
            noisy.observe_verify_ctx(1, 14, 35.0, 150_000);
        }
        let noisy_fit = noisy.fit_tree_cost_model_for_ctx(150_000);
        let expected_t_bar = 11.0;
        let expected_total_bar = 35.5 + 2.0;
        let prior_base = expected_total_bar
            / (1.0 + COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_XLONG * expected_t_bar);
        let prior_slope = prior_base * COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_XLONG;
        let expected_floor = (prior_slope * 0.25).max(0.05);
        assert!(
            (noisy_fit.slope_ms - expected_floor).abs() < 1e-6,
            "Bucket 3 noisy OLS slope must clamp to 0.25 * prior_slope ({expected_floor:.4}), got {noisy_fit:?}"
        );
    }
}
