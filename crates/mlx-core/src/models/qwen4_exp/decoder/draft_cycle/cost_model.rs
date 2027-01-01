//! Concurrency-aware per-`L` MoE verification cost model and joint ragged row
//! selection for scheduled multi-lane DFlash2 waves (`L in 1..=8`).
//!
//! At `L = 1` the standalone verify timings (`VERIFY_COST`) match single-lane
//! execution; at `L = 2..=8` the 512-expert top-10 MoE weight read grows with
//! the coupon-collector unique-expert count `E_unique(T) = 512 * (1 - (502/512)^T)`,
//! making wasteful speculative rows on uncertain lanes sharply more expensive
//! for peer lanes. `WaveCostModel` seeds a cold-start analytical prior anchored
//! to the measured `L = 1` curve, refines it online with monotonic EMA around
//! existing host boundaries (zero new GPU syncs), and jointly allocates ragged
//! verify row counts `[r_0, ..., r_{L-1}]` across active lanes.

use std::time::Instant;

use super::{CONFIDENCE_WEIGHT, DRAFT_VERIFY_ROWS, MINIMUM_SPEEDUP, PROPOSE_COST, VERIFY_COST};
use crate::engine::verification_budget::choose_verification_lengths;

pub const MAX_LANES: usize = super::super::super::MAX_LANES;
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
/// Cold-start batched DFlash2 proposal cost prior (ms) on CUDA (`6.0 + 0.8 * (L - 1)`).
const CUDA_PROPOSE_BASE_MS: f64 = 6.0;
const CUDA_PROPOSE_PER_EXTRA_LANE_MS: f64 = 0.8;

/// Compact Metal MoE (`num_experts <= 256 && top_k <= 8`, e.g. Qwen4-35B-A3B
/// on Apple Silicon Metal with `Tiled64` MoE) cold-start multi-lane verify
/// prior: `base_L = 15.7 + 2.5 * (L - 1)`, marginal `slope = 0.55 ms/row`.
/// At `L=3`: `T=3 -> 22.35 ms`, `T=9 -> 25.65 ms (1.15x)`, `T=15 -> 28.95 ms (1.29x)`.
const COMPACT_BASE_MS: f64 = 15.7;
const COMPACT_EXTRA_LANE_MS: f64 = 2.5;
const COMPACT_SLOPE_PER_ROW_MS: f64 = 0.55;
/// Compact CUDA MoE (`num_experts <= 256 && top_k <= 8`, e.g. Qwen4-35B-A3B
/// NVFP4 / GGUF on CUDA, matching `tree_cuda.rs`) cold-start multi-lane verify
/// prior: `base_L = 26.0 + 3.5 * (L - 1)`, marginal `slope = 1.7 ms/row`.
const CUDA_COMPACT_BASE_MS: f64 = 26.0;
const CUDA_COMPACT_EXTRA_LANE_MS: f64 = 3.5;
const CUDA_COMPACT_SLOPE_PER_ROW_MS: f64 = 1.7;
/// Minimum span (`max_t - min_t`) between directly observed verify widths
/// before fitting a live `(base, slope)` line for unvisited widths instead of
/// scaling the cold prior by a single `load_ratio`.
const MIN_WAVE_SLOPE_SPAN: usize = 3;
/// Span threshold for full OLS slope weight when the AR baseline (`T = L`) has
/// not yet been directly observed. Narrower spans (`3..=5`) blend conservatively
/// with the scaled prior slope to prevent noisy downward extrapolation of `ar_ms`.
const MIN_WAVE_FULL_SLOPE_SPAN: usize = 6;

/// Online EMA update weight (`alpha = 0.15`).
pub const EMA_ALPHA: f64 = 0.15;
/// Bounds for cross-width host-load propagation relative to each entry's cold
/// prior (`base_prior(L, T)`): downward floor (`0.20`) lets fast Metal engines
/// scale all unvisited widths down proportionally without freezing wide widths
/// above narrow observed widths, while upward cap (`8.0`) lets CUDA / long-context
/// workloads scale unvisited AR baselines symmetrically instead of pinning them
/// below live wide verify times and triggering bogus `[1; n]` collapses.
const PROPAGATE_MIN_RATIO: f64 = 0.20;
pub const PROPAGATE_MAX_RATIO: f64 = 8.0;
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
/// Cold-start solo-tree marginal-cost ratio (`slope / base ≈ 0.065`) for
/// compact CUDA MoE checkpoints (`num_experts <= 256 && top_k <= 8`, e.g.
/// Qwen4-35B-A3B NVFP4 / GGUF on CUDA).
pub const CUDA_COMPACT_TREE_SLOPE_RATIO: f64 = CUDA_COMPACT_SLOPE_PER_ROW_MS / CUDA_COMPACT_BASE_MS;
/// Number of context-length regimes for lane-1 solo Metal verify-tree calibration:
/// - Bucket 0 (`<= 2048`): dense QSA regime.
/// - Bucket 1 (`2049..=16384`): mid-context sparse QSA regime.
/// - Bucket 2 (`16385..=65536`): long-context sparse QSA + indexer regime.
/// - Bucket 3 (`> 65536`): very-long-context sparse QSA + indexer regime.
pub const NUM_TREE_CTX_BUCKETS: usize = 4;
pub const TREE_CTX_DENSE_MAX: usize = 2048;
pub const TREE_CTX_SPARSE_MID_MAX: usize = 16_384;
pub const TREE_CTX_SPARSE_LONG_MAX: usize = 65_536;
/// Number of context-length regimes for multi-lane (and solo) wave verify-cost
/// tables (`WaveCtxBucket`), splitting `> 64K` into `64K..96K`, `96K..128K`, and
/// `> 128K` so KV-length latency climbs across 70K -> 120K+ never cross-contaminate
/// wide-width EMAs and lock waves into depth 7.
pub const NUM_WAVE_CTX_BUCKETS: usize = 6;
pub const WAVE_CTX_96K_MAX: usize = 98_304;
pub const WAVE_CTX_128K_MAX: usize = 131_072;
/// Relative latency shift threshold (`35%`) that resets stale lane-1 bucket EMAs
/// when context length or thermal state shifts abruptly within a bucket.
const TREE_BUCKET_SHIFT_RESET_FRAC: f64 = 0.35;
/// Relative latency shift threshold (`35%`) that invalidates stale sibling widths
/// inside a `WaveCtxBucket` lane row when context drifts inside an unbounded
/// bucket (e.g. `> 128K`) or thermal/load regime shifts abruptly.
const WAVE_BUCKET_SHIFT_RESET_FRAC: f64 = 0.35;
/// Number of consecutive narrower-and-slower observations required to invalidate
/// a stale wider width whose frozen EMA sits below current narrower latency
/// (2 waves filters single-sample stalls while breaking inversion lock-in fast).
const WAVE_STALE_INVERSION_HITS: u32 = 2;
/// Grace period (in waves for the same lane count & bucket) before unobserved
/// cell weights decay smoothly toward [`WAVE_STALENESS_MIN_WEIGHT`].
const WAVE_STALENESS_GRACE_STEPS: u64 = 24;
/// Half-life (in waves past [`WAVE_STALENESS_GRACE_STEPS`]) for gentle staleness
/// weight decay so old measurements never lock in OLS or `cell_w` forever.
const WAVE_STALENESS_HALF_LIFE: f64 = 32.0;
/// Floor for staleness weight decay (never zeros out a measurement on its own).
const WAVE_STALENESS_MIN_WEIGHT: f64 = 0.10;
/// Consecutive high-width waves (`L >= 2`) without recent narrower observations
/// before firing a 1-wave narrow-width re-probe.
const WAVE_HIGH_WIDTH_PROBE_STREAK: u32 = 16;
/// Minimum row delta for a narrow-width re-probe (exceeds `MIN_WAVE_SLOPE_SPAN`
/// so a single probe produces a clean OLS slope span).
const WAVE_PROBE_MIN_DELTA: usize = 4;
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

/// Map context length (`max_ctx_len`) to one of the 6 wave verify-cost
/// calibration regimes:
/// - `0`: `<= 2_048` (dense)
/// - `1`: `2_049..=16_384` (sparse short)
/// - `2`: `16_385..=65_536` (sparse long)
/// - `3`: `65_537..=98_304` (`64K..96K`)
/// - `4`: `98_305..=131_072` (`96K..128K`)
/// - `5`: `> 131_072` (`> 128K`)
#[inline]
pub const fn wave_ctx_bucket(ctx_len: usize) -> usize {
    if ctx_len <= TREE_CTX_DENSE_MAX {
        0
    } else if ctx_len <= TREE_CTX_SPARSE_MID_MAX {
        1
    } else if ctx_len <= TREE_CTX_SPARSE_LONG_MAX {
        2
    } else if ctx_len <= WAVE_CTX_96K_MAX {
        3
    } else if ctx_len <= WAVE_CTX_128K_MAX {
        4
    } else {
        5
    }
}

/// Smooth staleness decay multiplier in `[WAVE_STALENESS_MIN_WEIGHT, 1.0]` for a
/// cell last observed at `obs_step` when the lane's bucket clock is `wave_step`.
#[inline]
fn wave_staleness_factor(wave_step: u64, obs_step: u64) -> f64 {
    let age = wave_step.saturating_sub(obs_step);
    if age <= WAVE_STALENESS_GRACE_STEPS {
        return 1.0;
    }
    let excess = (age - WAVE_STALENESS_GRACE_STEPS) as f64;
    (-excess / WAVE_STALENESS_HALF_LIFE)
        .exp2()
        .max(WAVE_STALENESS_MIN_WEIGHT)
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
/// Minimum direct AR (`T = L`) observations in a bucket before disabling the
/// cold-prior-anchored `ar_floor` in OLS slope fitting (prevents 1-2 lucky fast
/// AR samples + noisy speculative samples from locking a wave into `[1; L]`).
const MIN_AR_OBS_FOR_UNANCHORED_SLOPE: u32 = 3;
/// Outlier rejection & Winsorizing multipliers for `observe_propose`:
/// - Reject `> 8x` extreme WDDM/OS stalls outright.
/// - Clamp first sample to `<= 3x` prior and subsequent samples to `<= 2.5x`
///   `max(current, prior)` so single spikes cannot blow up `propose_ms[L]` while
///   sustained regime shifts still adapt smoothly.
const PROPOSE_OUTLIER_REJECT_RATIO: f64 = 8.0;
const PROPOSE_FIRST_CLAMP_RATIO: f64 = 3.0;
const PROPOSE_OUTLIER_CLAMP_RATIO: f64 = 2.5;
/// Outlier rejection & Winsorizing multipliers for `observe_verify_ctx`:
/// once a cell or peer width in `(bucket, L)` has been observed, reject `> 4x`
/// WDDM/`pool_grow` stalls outright and Winsorize `2.5x..4x` spikes to `2.5x`.
const VERIFY_OUTLIER_REJECT_RATIO: f64 = 4.0;
const VERIFY_OUTLIER_CLAMP_RATIO: f64 = 2.5;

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
/// `total_rows` total verified tokens, the given MoE geometry, and backend (`cuda`).
pub fn prior_verify_ms_for_backend(
    lanes: usize,
    total_rows: usize,
    num_experts: usize,
    top_k: usize,
    cuda: bool,
) -> f64 {
    if total_rows == 0 || lanes == 0 {
        return 0.0;
    }
    let extra_lanes = lanes.saturating_sub(1).min(MAX_LANES - 1) as f64;
    if is_compact_metal_moe_geometry(num_experts, top_k) {
        if cuda {
            let base = CUDA_COMPACT_BASE_MS + CUDA_COMPACT_EXTRA_LANE_MS * extra_lanes;
            return base + CUDA_COMPACT_SLOPE_PER_ROW_MS * (total_rows as f64);
        }
        let base = COMPACT_BASE_MS + COMPACT_EXTRA_LANE_MS * extra_lanes;
        return base + COMPACT_SLOPE_PER_ROW_MS * (total_rows as f64);
    }
    let fixed = C_FIXED_MS + C_LANE_MS * (lanes as f64) + C_EXTRA_LANE_FIXED_MS * extra_lanes;
    let slope = (C_EXPERT_MS - C_EXTRA_LANE_EXPERT_DISCOUNT_MS * extra_lanes).max(0.2);
    fixed + slope * expected_unique_experts_for(total_rows, num_experts, top_k)
}

/// Cold-start analytical verify cost estimate (ms) for `lanes` concurrent lanes,
/// `total_rows` total verified tokens, and the given MoE geometry (Metal/default prior).
pub fn prior_verify_ms_for(
    lanes: usize,
    total_rows: usize,
    num_experts: usize,
    top_k: usize,
) -> f64 {
    prior_verify_ms_for_backend(lanes, total_rows, num_experts, top_k, false)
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

/// Cold-start proposal cost estimate (ms) for `lanes` batched DFlash2 lanes
/// on the given backend (`cuda`).
pub fn prior_propose_ms_for_backend(lanes: usize, cuda: bool) -> f64 {
    if lanes == 0 {
        return 0.0;
    }
    let extra_lanes = lanes.saturating_sub(1) as f64;
    if cuda {
        CUDA_PROPOSE_BASE_MS + CUDA_PROPOSE_PER_EXTRA_LANE_MS * extra_lanes
    } else {
        PROPOSE_COST + PROPOSE_PER_EXTRA_LANE_MS * extra_lanes
    }
}

/// Cold-start proposal cost estimate (ms) for `lanes` batched DFlash2 lanes
/// (Metal/default prior).
pub fn prior_propose_ms(lanes: usize) -> f64 {
    prior_propose_ms_for_backend(lanes, false)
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

/// Result of joint multi-lane survival-probability verify-tree allocation
/// ([`WaveCostModel::choose_joint_tree_allocation`], Splash `StepCosts::poolOf`).
#[derive(Clone, Debug, PartialEq)]
pub struct JointTreeAllocation {
    /// Chosen verify-tree node count per lane (`1..=MAX_TREE_NODES`; `1` = AR).
    pub lane_nodes: Vec<usize>,
    /// Total verified rows across all active lanes (`sum(lane_nodes) <= max_total_rows`).
    pub total_rows: usize,
    /// Expected accepted tokens across the wave under `lane_nodes`.
    pub expected_accepted: f64,
    /// Best speculative throughput rate `E[t] / (propose_ms + verify_row[t])`
    /// across `t in (L + 1)..=max_t` (or `0.0` when no lane offered speculative
    /// candidates).
    pub spec_rate: f64,
    /// Pure AR baseline throughput rate `L / verify_row[L]`.
    pub ar_rate: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HysteresisMode {
    Active,
    InAr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HysteresisEntry {
    mode: HysteresisMode,
    below_streak: u32,
    cooldown_period: u32,
    cooldown_remaining: u32,
}

impl HysteresisEntry {
    const fn new() -> Self {
        Self {
            mode: HysteresisMode::Active,
            below_streak: 0,
            cooldown_period: SpeculativeHysteresis::COOLDOWN_INIT,
            cooldown_remaining: 0,
        }
    }
}

/// Per-`(lanes, ctx_bucket)` hysteresis gate preventing speculative vs AR
/// thrashing on borderline waves:
/// - Enters AR cooldown after [`Self::ENTER_STREAK`] (3) consecutive waves
///   with `spec_rate / ar_rate < ENTER_AR_RATIO` (`1.00`).
/// - Skips proposal for [`Self::COOLDOWN_INIT`] (`16`) waves, then runs ONE
///   re-probe wave (`should_skip_propose` returns `false`).
/// - Exits AR back to active speculation only when `ratio >= EXIT_AR_RATIO`
///   (`1.10`, a 10% deadband over `1.00`), resetting cooldown to `16`.
/// - On a failed re-probe (`ratio < 1.10`), stays in AR with exponential
///   backoff `16 -> 32 -> 64` (capped at [`Self::COOLDOWN_MAX`]).
#[derive(Clone, Debug)]
pub struct SpeculativeHysteresis {
    entries: [[HysteresisEntry; NUM_WAVE_CTX_BUCKETS]; MAX_LANES + 1],
}

impl Default for SpeculativeHysteresis {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeculativeHysteresis {
    pub const ENTER_AR_RATIO: f64 = 1.00;
    pub const EXIT_AR_RATIO: f64 = 1.10;
    pub const ENTER_STREAK: u32 = 3;
    pub const COOLDOWN_INIT: u32 = 16;
    pub const COOLDOWN_MAX: u32 = 64;

    pub const fn new() -> Self {
        Self {
            entries: [[HysteresisEntry::new(); NUM_WAVE_CTX_BUCKETS]; MAX_LANES + 1],
        }
    }

    /// Reset all `(lanes, ctx_bucket)` hysteresis entries back to active state.
    pub fn reset(&mut self) {
        self.entries = [[HysteresisEntry::new(); NUM_WAVE_CTX_BUCKETS]; MAX_LANES + 1];
    }

    /// Check whether this `(lanes, ctx_len)` wave should skip proposal and run
    /// pure 1-row AR directly.
    ///
    /// - Returns `false` when active, or on the re-probe wave (`cooldown == 0`).
    /// - When in AR cooldown (`cooldown > 0`), decrements the remaining skip
    ///   counter and returns `true`.
    pub fn should_skip_propose(&mut self, lanes: usize, ctx_len: usize) -> bool {
        if !(1..=MAX_LANES).contains(&lanes) {
            return false;
        }
        let entry = &mut self.entries[lanes][wave_ctx_bucket(ctx_len)];
        match entry.mode {
            HysteresisMode::Active => false,
            HysteresisMode::InAr => {
                if entry.cooldown_remaining > 0 {
                    entry.cooldown_remaining -= 1;
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Record an observed speculative-to-AR throughput ratio (`spec_rate / ar_rate`)
    /// for `(lanes, ctx_len)` and update the entry streak / cooldown state.
    pub fn observe_ratio(&mut self, lanes: usize, ctx_len: usize, ratio: f64) {
        if !(1..=MAX_LANES).contains(&lanes) || !ratio.is_finite() {
            return;
        }
        let entry = &mut self.entries[lanes][wave_ctx_bucket(ctx_len)];
        match entry.mode {
            HysteresisMode::Active => {
                if ratio < Self::ENTER_AR_RATIO {
                    entry.below_streak = entry.below_streak.saturating_add(1);
                    if entry.below_streak >= Self::ENTER_STREAK {
                        entry.mode = HysteresisMode::InAr;
                        entry.below_streak = 0;
                        entry.cooldown_period = Self::COOLDOWN_INIT;
                        entry.cooldown_remaining = Self::COOLDOWN_INIT;
                    }
                } else {
                    entry.below_streak = 0;
                }
            }
            HysteresisMode::InAr => {
                if ratio >= Self::EXIT_AR_RATIO {
                    entry.mode = HysteresisMode::Active;
                    entry.below_streak = 0;
                    entry.cooldown_period = Self::COOLDOWN_INIT;
                    entry.cooldown_remaining = 0;
                } else {
                    entry.cooldown_period =
                        (entry.cooldown_period.saturating_mul(2)).min(Self::COOLDOWN_MAX);
                    entry.cooldown_remaining = entry.cooldown_period;
                }
            }
        }
    }

    /// Whether `(lanes, ctx_len)` is currently in the AR hysteresis state.
    pub fn is_in_ar(&self, lanes: usize, ctx_len: usize) -> bool {
        if !(1..=MAX_LANES).contains(&lanes) {
            return false;
        }
        self.entries[lanes][wave_ctx_bucket(ctx_len)].mode == HysteresisMode::InAr
    }

    /// Remaining AR skip waves before the next re-probe wave (`0` when active
    /// or when the next call to [`Self::should_skip_propose`] will re-probe).
    pub fn cooldown_remaining(&self, lanes: usize, ctx_len: usize) -> u32 {
        if !(1..=MAX_LANES).contains(&lanes) {
            return 0;
        }
        self.entries[lanes][wave_ctx_bucket(ctx_len)].cooldown_remaining
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingVerifyWave {
    lanes: usize,
    total_rows: usize,
    ctx_len: usize,
    started_at: Instant,
}

/// Per-context-bucket wave verify cost & observation EMAs for `L in 1..=MAX_LANES`
/// so shifting across `<=2K` -> `2K..16K` -> `16K..64K` -> `64K..96K` -> `96K..128K`
/// -> `>128K` context never poisons multi-lane (or solo) verify curves across regimes.
#[derive(Clone, Copy, Debug)]
struct WaveCtxBucket {
    /// `verify_ms[L][T]` for `L in 1..=MAX_LANES`, `T in 1..=MAX_WAVE_ROWS`.
    verify_ms: [[f64; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Whether `(L, T)` has ever been directly observed (and not invalidated) in this bucket.
    observed: [[bool; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Prior-free per-`(L, T)` observation EMA (ms) in this context bucket.
    obs_ema_ms: [[f64; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Clean (non-outlier-clamped) EMA baseline (ms) used for >=35% regime-shift
    /// detection so a single Winsorized spike cannot lift the baseline and make
    /// the next normal sample look like a downward shift.
    shift_ref_ms: [[f64; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Count of clean (non-outlier-clamped) observations contributing to
    /// `shift_ref_ms` so clamped samples never satisfy the `>= 2` clean-sample
    /// regime-shift reset gate.
    shift_ref_count: [[u32; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Direct verify observation counts at `(L, T)` in this context bucket.
    obs_count: [[u32; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Monotonic wave observation counter per lane count `L` in this bucket.
    wave_step: [u64; MAX_LANES + 1],
    /// `wave_step[L]` at which `(L, T)` was last directly observed.
    obs_step: [[u64; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Consecutive narrower-width observations slower than stale wider cell `(L, T)`.
    stale_inversion_hits: [[u32; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Consecutive high-width waves observed at lane count `L`.
    consecutive_high_width: [u32; MAX_LANES + 1],
    /// Remaining cooldown waves after a narrow-width re-probe fired for lane count `L`.
    probe_cooldown: [u32; MAX_LANES + 1],
}

/// Per-context-bucket prior-free lane-1 verify observation EMAs so dense
/// short-context turns (`<= 2K`) never contaminate long-context sparse QSA
/// (`> 16K`) slope fits.
#[derive(Clone, Copy, Debug)]
struct TreeCtxBucket {
    obs_ema_ms: [f64; MAX_WAVE_ROWS + 1],
    /// Clean (non-outlier-clamped) EMA baseline (ms) for >35% regime-shift detection.
    shift_ref_ms: [f64; MAX_WAVE_ROWS + 1],
    /// Count of clean (non-outlier-clamped) observations contributing to
    /// `shift_ref_ms` so clamped samples never satisfy the `>= 2` clean-sample
    /// regime-shift reset gate (matching `WaveCtxBucket`).
    shift_ref_count: [u32; MAX_WAVE_ROWS + 1],
    obs_count: [u32; MAX_WAVE_ROWS + 1],
    /// Monotonic lane-1 observation counter in this context bucket.
    step: u64,
    /// `step` at which width `t` was last directly observed.
    obs_step: [u64; MAX_WAVE_ROWS + 1],
    /// Consecutive lane-1 observations at or below `min_nodes_for_backend`.
    consecutive_low_width: u32,
}

impl TreeCtxBucket {
    const fn empty() -> Self {
        Self {
            obs_ema_ms: [0.0; MAX_WAVE_ROWS + 1],
            shift_ref_ms: [0.0; MAX_WAVE_ROWS + 1],
            shift_ref_count: [0; MAX_WAVE_ROWS + 1],
            obs_count: [0; MAX_WAVE_ROWS + 1],
            step: 0,
            obs_step: [0; MAX_WAVE_ROWS + 1],
            consecutive_low_width: 0,
        }
    }

    fn reset(&mut self) {
        self.obs_ema_ms.fill(0.0);
        self.shift_ref_ms.fill(0.0);
        self.shift_ref_count.fill(0);
        self.obs_count.fill(0);
        self.step = 0;
        self.obs_step.fill(0);
        self.consecutive_low_width = 0;
    }
}

/// Cached env overrides for `TreeCostModel` (evaluated once via `OnceLock` in
/// production; read live or from a thread-local test hook in tests so env-var
/// sweeps stay exact and thread-safe).
#[derive(Clone, Copy, Debug)]
struct TreeCostEnvOverrides {
    base_ms: Option<f64>,
    slope_ms: Option<f64>,
    min_nodes: Option<usize>,
    bucketed: Option<bool>,
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_TREE_COST_ENV_OVERRIDE: std::cell::Cell<Option<TreeCostEnvOverrides>> =
        const { std::cell::Cell::new(None) };
}

/// Temporarily inject parsed `MLX_QWEN4_TREE_*` env overrides on the current
/// thread for deterministic, race-free unit tests without mutating process env.
#[cfg(any(test, feature = "test-hooks"))]
pub fn with_tree_cost_env_for_test<T>(vars: &[(&str, &str)], f: impl FnOnce() -> T) -> T {
    struct Guard(Option<TreeCostEnvOverrides>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_TREE_COST_ENV_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let parsed = TreeCostEnvOverrides::read_with(|key| {
        vars.iter()
            .rev()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| (*v).to_string())
    });
    let prev = TEST_TREE_COST_ENV_OVERRIDE.with(|c| c.replace(Some(parsed)));
    let _guard = Guard(prev);
    f()
}

impl TreeCostEnvOverrides {
    fn read_with(get: impl Fn(&str) -> Option<String>) -> Self {
        let base_ms = get("MLX_QWEN4_TREE_COST_BASE")
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0);
        let slope_ms = get("MLX_QWEN4_TREE_COST_SLOPE")
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let min_nodes = get("MLX_QWEN4_TREE_MIN_NODES")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, crate::models::qwen3_5::verify_tree::MAX_TREE_NODES));
        let bucketed = get("MLX_QWEN4_TREE_BUCKETED").and_then(|v| {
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

    fn read_live() -> Self {
        Self::read_with(|key| std::env::var(key).ok())
    }

    fn get() -> Self {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            if let Some(ov) = TEST_TREE_COST_ENV_OVERRIDE.with(std::cell::Cell::get) {
                return ov;
            }
            Self::read_live()
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            static CACHED: std::sync::OnceLock<TreeCostEnvOverrides> = std::sync::OnceLock::new();
            *CACHED.get_or_init(Self::read_live)
        }
    }

    fn has_cost_pin(&self) -> bool {
        self.base_ms.is_some() || self.slope_ms.is_some()
    }

    fn has_any_cost_override(&self) -> bool {
        self.has_cost_pin() || self.min_nodes.is_some()
    }
}

/// Per-`L` (`L in 1..=MAX_LANES`) verify & proposal wall-time cost model owned
/// by [`super::DraftSlot`].
#[derive(Clone, Debug)]
pub struct WaveCostModel {
    num_experts: usize,
    top_k: usize,
    cuda: bool,
    /// Context-regime-bucketed verify tables for `L in 1..=MAX_LANES`
    /// (`0: <=2K`, `1: 2K..16K`, `2: 16K..64K`, `3: 64K..96K`, `4: 96K..128K`, `5: >128K`).
    /// Heap-boxed (`NUM_WAVE_CTX_BUCKETS` entries) to keep `WaveCostModel` small on stack.
    wave_ctx_buckets: Box<[WaveCtxBucket]>,
    /// Context-regime-bucketed lane-1 solo verify-tree EMAs
    /// (`0: <=2K`, `1: 2K..16K`, `2: 16K..64K`, `3: >64K`).
    tree_ctx_buckets: [TreeCtxBucket; NUM_TREE_CTX_BUCKETS],
    /// `propose_ms[L]` for `L in 1..=MAX_LANES`.
    propose_ms: [f64; MAX_LANES + 1],
    /// Direct proposal observation counts per `L in 1..=MAX_LANES`.
    propose_count: [u32; MAX_LANES + 1],
    /// Consecutive `[1; L]` pre-propose AR skip waves per `L in 1..=MAX_LANES`
    /// (used to gently relax elevated `propose_ms[L]` back toward its prior so
    /// a transient spike can never permanently freeze a wave in AR).
    ar_skip_streak: [usize; MAX_LANES + 1],
    /// Prior-free proposal EMA (ms) and count for solo Metal trees (`L = 1`).
    lane1_propose_ema_ms: f64,
    lane1_propose_count: u32,
    pending_verify: Option<PendingVerifyWave>,
    pending_propose: Option<(usize, Instant)>,
    /// Set when `commit_mtp` queues async Design-B checkpoint GPU work so the
    /// immediately following proposal eval skips `observe_propose` (avoiding
    /// charging checkpoint GPU drain carryover to `propose_ms[L]`).
    skip_next_propose_timing: bool,
}

impl Default for WaveCostModel {
    fn default() -> Self {
        Self::new()
    }
}

impl WaveCostModel {
    fn storage_max_rows_for_lanes(_lanes: usize) -> usize {
        MAX_WAVE_ROWS
    }

    /// Runtime wave row ceiling for this model's backend.
    #[inline]
    pub fn max_wave_rows(&self) -> usize {
        super::super::lanes::verify_lane_max_total_rows_for(self.cuda)
    }

    #[inline]
    fn high_width_threshold(&self, lanes: usize) -> usize {
        let lane_max = (lanes * MAX_ROWS_PER_LANE).min(self.max_wave_rows());
        lane_max.min(lanes.saturating_mul(4).saturating_add(4))
    }

    pub fn new() -> Self {
        Self::with_moe_for_backend(DEFAULT_MOE_NUM_EXPERTS, DEFAULT_MOE_TOP_K, false)
    }

    pub(super) fn for_config(config: &super::super::Config) -> Self {
        let cuda = super::super::super::cuda_qwen4_fast_enabled();
        Self::with_moe_for_backend(config.num_experts, config.num_experts_per_tok, cuda)
    }

    pub fn with_moe(num_experts: usize, top_k: usize) -> Self {
        Self::with_moe_for_backend(num_experts, top_k, false)
    }

    pub fn with_moe_cuda(num_experts: usize, top_k: usize) -> Self {
        Self::with_moe_for_backend(num_experts, top_k, true)
    }

    pub fn with_moe_for_backend(num_experts: usize, top_k: usize, cuda: bool) -> Self {
        let num_experts = num_experts.max(1);
        let top_k = top_k.clamp(1, num_experts);
        let is_default_moe = num_experts == DEFAULT_MOE_NUM_EXPERTS && top_k == DEFAULT_MOE_TOP_K;
        let mut verify_ms = [[0.0f64; MAX_WAVE_ROWS + 1]; MAX_LANES + 1];
        let mut propose_ms = [0.0f64; MAX_LANES + 1];
        for l in 1..=MAX_LANES {
            propose_ms[l] = prior_propose_ms_for_backend(l, cuda);
            let max_t = Self::storage_max_rows_for_lanes(l);
            for t in 1..=max_t {
                verify_ms[l][t] = if !cuda && is_default_moe && l == 1 && t <= DRAFT_VERIFY_ROWS {
                    VERIFY_COST[t]
                } else {
                    prior_verify_ms_for_backend(l, t, num_experts, top_k, cuda)
                };
            }
        }
        let initial_bucket = WaveCtxBucket {
            verify_ms,
            observed: [[false; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            obs_ema_ms: [[0.0; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            shift_ref_ms: [[0.0; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            shift_ref_count: [[0; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            obs_count: [[0; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            wave_step: [0; MAX_LANES + 1],
            obs_step: [[0; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            stale_inversion_hits: [[0; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            consecutive_high_width: [0; MAX_LANES + 1],
            probe_cooldown: [0; MAX_LANES + 1],
        };
        Self {
            num_experts,
            top_k,
            cuda,
            wave_ctx_buckets: vec![initial_bucket; NUM_WAVE_CTX_BUCKETS].into_boxed_slice(),
            tree_ctx_buckets: [TreeCtxBucket::empty(); NUM_TREE_CTX_BUCKETS],
            propose_ms,
            propose_count: [0; MAX_LANES + 1],
            ar_skip_streak: [0; MAX_LANES + 1],
            lane1_propose_ema_ms: 0.0,
            lane1_propose_count: 0,
            pending_verify: None,
            pending_propose: None,
            skip_next_propose_timing: false,
        }
    }

    #[inline]
    fn is_compact_metal_moe(&self) -> bool {
        !self.cuda && is_compact_metal_moe_geometry(self.num_experts, self.top_k)
    }

    #[inline]
    fn is_compact_cuda_moe(&self) -> bool {
        self.cuda && is_compact_metal_moe_geometry(self.num_experts, self.top_k)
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
        } else if self.is_compact_cuda_moe() {
            CUDA_COMPACT_TREE_SLOPE_RATIO
        } else {
            DEFAULT_TREE_SLOPE_RATIO
        }
    }

    #[inline]
    fn propose_ms_for_tree(&self, propose_lanes: usize) -> f64 {
        let p = propose_lanes.clamp(1, MAX_LANES);
        if p == 1 && self.lane1_propose_count > 0 {
            self.lane1_propose_ema_ms
        } else {
            self.propose_ms[p]
        }
    }

    #[inline]
    fn min_nodes_for_backend(&self) -> usize {
        if self.is_compact_metal_moe() {
            crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_COMPACT_METAL_DEFAULT
                .min_nodes
        } else {
            crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_MOE_DEFAULT.min_nodes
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
        let p1 = self.propose_ms_for_tree(1);
        let prior_ratio = self.tree_slope_prior_ratio_for_bucket(bucket_idx);
        let step = bucket.step;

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
            let staleness = wave_staleness_factor(step, bucket.obs_step[t]);
            let w = f64::from(count.min(8)) * staleness;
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
            let total_1 = self.wave_ctx_buckets[wave_ctx_bucket(ctx_len)].verify_ms[1][1] + p1;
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
                    let staleness = wave_staleness_factor(step, bucket.obs_step[t]);
                    let w = f64::from(count.min(8)) * staleness;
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
                let min_end_count = bucket.obs_count[min_t].min(bucket.obs_count[max_t]);
                let fit_weight = f64::from(min_end_count.min(2)) / 2.0;
                let (base, slope) = if min_end_count < 3 {
                    // Under-sampled endpoints (`min_end_count < 3`): enforce a
                    // physical verify-base lower floor (`>= 35%` of mean verify
                    // latency, `>= 1.0 ms`) and cap slope at `3.0 * prior_slope`
                    // so a noisy wider burst cannot collapse `verify_base < 0`
                    // or explode `slope` and pin solo trees at `min_nodes`.
                    let min_verify_base = (0.35 * v_bar).max(1.0);
                    let max_slope_from_base =
                        ((v_bar - min_verify_base) / t_bar.max(1.0)).max(min_slope);
                    let max_slope = max_slope_from_base.min((3.0 * prior_slope).max(min_slope));
                    let clamped_fitted = fitted_slope.clamp(min_slope, max_slope);
                    let slope =
                        (fit_weight * clamped_fitted + (1.0 - fit_weight) * prior_slope).max(0.05);
                    let verify_base = (v_bar - slope * t_bar).max(min_verify_base);
                    (p1 + verify_base, slope)
                } else {
                    // Well-sampled endpoints (`min_end_count >= 3`): allow
                    // genuinely steep curves up to `3.2 * prior_slope` without
                    // artificially clipping against `0.35 * v_bar`, while
                    // preventing negative verify base (`base >= p1.max(1.0)`).
                    let max_slope = (3.2 * prior_slope).max(min_slope);
                    let slope = fitted_slope.clamp(min_slope, max_slope).max(0.05);
                    let base = (total_bar - slope * t_bar).max(p1.max(1.0));
                    (base, slope)
                };
                (base, slope)
            }
        };

        let min_nodes = self.min_nodes_for_backend();
        crate::models::qwen3_5::verify_tree::TreeCostModel {
            base_ms: base,
            slope_ms: slope,
            min_nodes,
            bucketed: self.cuda,
        }
    }

    /// Fit a per-lane `TreeCostModel` for a VerifyTree wave of `verify_lanes`
    /// active verified lanes (`1..=MAX_LANES`) and `propose_lanes` speculative
    /// draft-proposed lanes (`1..=MAX_LANES`, clamped) at context length `ctx_len`.
    ///
    /// - At `verify_lanes <= 1`, delegates to [`Self::fit_tree_cost_model_for_ctx`].
    /// - At `verify_lanes >= 2`, fits the live verify curve for `verify_lanes`
    ///   from `wave_ctx_buckets[wave_ctx_bucket(ctx_len)]` (weighted OLS once
    ///   observed widths span `>= MIN_WAVE_SLOPE_SPAN`, or load-ratio-scaled
    ///   cold prior before that), adds the proposal cost estimate for
    ///   `propose_lanes` (so mixed speculative + AR waves use `propose_ms` for
    ///   `spec_indices.len()` rather than `num_lanes`), and maps it to the
    ///   per-lane throughput optimum:
    ///   `base_eff = (verify_base + propose_ms(propose_lanes)) / verify_lanes`,
    ///   `slope_eff = slope`.
    pub fn fit_tree_cost_model_for_wave_ctx(
        &self,
        verify_lanes: usize,
        propose_lanes: usize,
        ctx_len: usize,
    ) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        if verify_lanes <= 1 {
            return self.fit_tree_cost_model_for_ctx(ctx_len);
        }
        let l = verify_lanes.min(MAX_LANES);
        let bucket_idx = wave_ctx_bucket(ctx_len);
        let max_rows = Self::storage_max_rows_for_lanes(l);
        let propose_p = self.propose_ms_for_tree(propose_lanes);

        let (verify_base, slope) = if let Some((obs_base, fitted_slope, ..)) =
            self.fit_wave_line_for_bucket(bucket_idx, l, max_rows)
        {
            (obs_base, fitted_slope)
        } else {
            let t_lo = l;
            let t_hi = (l * MAX_ROWS_PER_LANE).min(max_rows).max(t_lo + 1);
            let p_lo = self.base_prior(l, t_lo);
            let p_hi = self.base_prior(l, t_hi);
            let prior_slope = ((p_hi - p_lo) / ((t_hi - t_lo) as f64)).max(0.05);
            let prior_base = (p_lo - prior_slope * (t_lo as f64)).max(1.0);

            let bucket = &self.wave_ctx_buckets[bucket_idx];
            let step = bucket.wave_step[l];
            let mut w_sum = 0.0f64;
            let mut wv_sum = 0.0f64;
            let mut wp_sum = 0.0f64;
            for t in 1..=max_rows {
                let count = bucket.obs_count[l][t];
                if count == 0 {
                    continue;
                }
                let staleness = wave_staleness_factor(step, bucket.obs_step[l][t]);
                let w = f64::from(count.min(8)) * staleness;
                w_sum += w;
                wv_sum += w * bucket.obs_ema_ms[l][t];
                wp_sum += w * self.base_prior(l, t);
            }
            let load_ratio = if w_sum > 0.0 && wp_sum > MIN_SAMPLE_MS {
                (wv_sum / wp_sum).clamp(PROPAGATE_MIN_RATIO, PROPAGATE_MAX_RATIO)
            } else {
                1.0
            };
            (
                (prior_base * load_ratio).max(1.0),
                (prior_slope * load_ratio).max(0.05),
            )
        };

        let wave_base = verify_base + propose_p;
        let base_eff = (wave_base / (l as f64)).max(1.0);
        let slope_eff = slope.max(0.05);
        let min_nodes =
            crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_MOE_DEFAULT.min_nodes;
        crate::models::qwen3_5::verify_tree::TreeCostModel {
            base_ms: base_eff,
            slope_ms: slope_eff,
            min_nodes,
            bucketed: self.cuda,
        }
    }

    /// Fit a per-lane `TreeCostModel` for a homogeneous VerifyTree wave of
    /// `lanes` active lanes (`verify_lanes == propose_lanes == lanes`) at
    /// context length `ctx_len`.
    pub fn fit_tree_cost_model_for_lanes_ctx(
        &self,
        lanes: usize,
        ctx_len: usize,
    ) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        self.fit_tree_cost_model_for_wave_ctx(lanes, lanes, ctx_len)
    }

    /// Whether the caller explicitly pinned `MLX_QWEN4_TREE_COST_BASE` or
    /// `MLX_QWEN4_TREE_COST_SLOPE` (disables online CUDA VerifyTree cost-model
    /// updates so manual sweeps stay static and deterministic).
    pub fn tree_cost_model_has_cost_env_override() -> bool {
        TreeCostEnvOverrides::get().has_cost_pin()
    }

    /// Whether the caller explicitly pinned any `MLX_QWEN4_TREE_COST_*` or
    /// `MLX_QWEN4_TREE_MIN_NODES` env override (disables automatic early-width
    /// exploration probes so manual sweeps stay deterministic).
    pub fn tree_cost_model_has_env_override() -> bool {
        TreeCostEnvOverrides::get().has_any_cost_override()
    }

    /// Record a CUDA VerifyTree proposal wall-time observation unless cost
    /// parameters are pinned via `MLX_QWEN4_TREE_COST_*`.
    pub fn observe_cuda_tree_propose(&mut self, lanes: usize, elapsed_ms: f64) {
        if Self::tree_cost_model_has_cost_env_override() {
            return;
        }
        self.observe_propose(lanes, elapsed_ms);
    }

    /// Record a CUDA VerifyTree verify wall-time observation unless cost
    /// parameters are pinned via `MLX_QWEN4_TREE_COST_*`.
    pub fn observe_cuda_tree_verify(
        &mut self,
        lanes: usize,
        total_rows: usize,
        elapsed_ms: f64,
        ctx_len: usize,
    ) {
        if Self::tree_cost_model_has_cost_env_override() {
            return;
        }
        self.observe_verify_ctx(lanes, total_rows, elapsed_ms, ctx_len);
    }

    /// Lightweight early-width probe hint for solo Metal verify trees in bucket 0.
    pub fn tree_explore_hint(&self, cap: usize) -> TreeExploreHint {
        self.tree_explore_hint_for_ctx(cap, 0)
    }

    /// Per-context-bucket width probe hint for solo verify trees.
    ///
    /// - Early cycles (`total_obs_in_bucket in {2, 5, 8}`): acquires a width span
    ///   `>= MIN_TREE_SLOPE_SPAN` (4) with `>= 2` observations at each endpoint.
    /// - Low-width escape re-probe: if `consecutive_low_width >= 32` (firing
    ///   periodically on multiples of 32) and no wider width
    ///   `t >= min_nodes + MIN_TREE_SLOPE_SPAN` has been observed within the last
    ///   32 steps, emits `AtLeast((min_nodes + MIN_TREE_SLOPE_SPAN).min(cap))` so
    ///   a stale steep fit can never lock solo trees at `min_nodes` permanently.
    pub fn tree_explore_hint_for_ctx(&self, cap: usize, ctx_len: usize) -> TreeExploreHint {
        const TREE_LOW_WIDTH_PROBE_INTERVAL: u32 = 32;
        let cap = cap.min(MAX_WAVE_ROWS);
        if cap < 1 + MIN_TREE_SLOPE_SPAN {
            return TreeExploreHint::None;
        }
        let min_nodes = self.min_nodes_for_backend();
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
        if matches!(total_obs, 2 | 5 | 8) {
            let span = max_t.saturating_sub(min_t);
            if span < MIN_TREE_SLOPE_SPAN {
                if min_t >= 11 {
                    return TreeExploreHint::AtMost(8.min(cap));
                } else {
                    let widen = min_t.saturating_add(MIN_TREE_SLOPE_SPAN);
                    if widen <= cap {
                        return TreeExploreHint::AtLeast(widen);
                    } else if max_t > MIN_TREE_SLOPE_SPAN {
                        return TreeExploreHint::AtMost(max_t - MIN_TREE_SLOPE_SPAN);
                    } else {
                        return TreeExploreHint::None;
                    }
                }
            } else if bucket.obs_count[max_t] < 2 && max_t <= cap {
                return TreeExploreHint::AtLeast(max_t);
            } else if bucket.obs_count[min_t] < 2 && min_t >= 1 {
                return TreeExploreHint::AtMost(min_t);
            }
        }
        if bucket.consecutive_low_width >= TREE_LOW_WIDTH_PROBE_INTERVAL
            && bucket
                .consecutive_low_width
                .is_multiple_of(TREE_LOW_WIDTH_PROBE_INTERVAL)
        {
            let wide_target = min_nodes.saturating_add(MIN_TREE_SLOPE_SPAN).min(cap);
            if wide_target > min_nodes {
                let has_fresh_wide = (wide_target..=MAX_WAVE_ROWS).any(|t| {
                    bucket.obs_count[t] > 0
                        && bucket.step.saturating_sub(bucket.obs_step[t])
                            < u64::from(TREE_LOW_WIDTH_PROBE_INTERVAL)
                });
                if !has_fresh_wide {
                    return TreeExploreHint::AtLeast(wide_target);
                }
            }
        }
        TreeExploreHint::None
    }

    /// Build a live-calibrated `TreeCostModel` for Metal solo verify trees in
    /// context bucket 0 (delegates to [`Self::tree_cost_model_for_ctx`]).
    #[allow(dead_code)]
    pub(super) fn tree_cost_model(&self) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        self.tree_cost_model_for_ctx(0)
    }

    /// Build a live-calibrated `TreeCostModel` for solo verify trees at
    /// context length `ctx_len` (zero hardcoded GPU core counts; respects
    /// `MLX_QWEN4_TREE_COST_*` env overrides).
    pub(super) fn tree_cost_model_for_ctx(
        &self,
        ctx_len: usize,
    ) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        self.tree_cost_model_for_lanes_ctx(1, ctx_len)
    }

    /// Build a live-calibrated per-lane `TreeCostModel` for a VerifyTree wave
    /// of `verify_lanes` active verified lanes and `propose_lanes` speculative
    /// draft-proposed lanes at context length `ctx_len`, applying any explicit
    /// `MLX_QWEN4_TREE_COST_*` / `MLX_QWEN4_TREE_MIN_NODES` /
    /// `MLX_QWEN4_TREE_BUCKETED` env overrides.
    pub fn tree_cost_model_for_wave_ctx(
        &self,
        verify_lanes: usize,
        propose_lanes: usize,
        ctx_len: usize,
    ) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        let mut model = self.fit_tree_cost_model_for_wave_ctx(verify_lanes, propose_lanes, ctx_len);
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

    /// Build a live-calibrated per-lane `TreeCostModel` for a homogeneous
    /// VerifyTree wave of `lanes` active lanes at context length `ctx_len`,
    /// applying any explicit `MLX_QWEN4_TREE_COST_*` / `MLX_QWEN4_TREE_MIN_NODES`
    /// / `MLX_QWEN4_TREE_BUCKETED` env overrides.
    pub fn tree_cost_model_for_lanes_ctx(
        &self,
        lanes: usize,
        ctx_len: usize,
    ) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        self.tree_cost_model_for_wave_ctx(lanes, lanes, ctx_len)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn verify_cost(&self, lanes: usize, total_rows: usize) -> f64 {
        self.verify_cost_for_ctx(lanes, total_rows, 0)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn verify_cost_for_ctx(&self, lanes: usize, total_rows: usize, ctx_len: usize) -> f64 {
        let bucket = &self.wave_ctx_buckets[wave_ctx_bucket(ctx_len)];
        bucket
            .verify_ms
            .get(lanes)
            .and_then(|row| row.get(total_rows))
            .copied()
            .unwrap_or(0.0)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn propose_cost(&self, lanes: usize) -> f64 {
        self.propose_ms.get(lanes).copied().unwrap_or(0.0)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn tree_bucket_obs_count(&self, ctx_len: usize, width: usize) -> u32 {
        self.tree_ctx_buckets[tree_ctx_bucket(ctx_len)]
            .obs_count
            .get(width)
            .copied()
            .unwrap_or(0)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn tree_bucket_shift_ref_count(&self, ctx_len: usize, width: usize) -> u32 {
        self.tree_ctx_buckets[tree_ctx_bucket(ctx_len)]
            .shift_ref_count
            .get(width)
            .copied()
            .unwrap_or(0)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn tree_bucket_consecutive_low_width(&self, ctx_len: usize) -> u32 {
        self.tree_ctx_buckets[tree_ctx_bucket(ctx_len)].consecutive_low_width
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn tree_bucket_staleness_factor(&self, ctx_len: usize, width: usize) -> f64 {
        let bucket = &self.tree_ctx_buckets[tree_ctx_bucket(ctx_len)];
        let obs_step = bucket.obs_step.get(width).copied().unwrap_or(0);
        wave_staleness_factor(bucket.step, obs_step)
    }

    /// Mark that the previous `commit_mtp` queued async checkpoint GPU work so
    /// the immediately following proposal timing sample is skipped cleanly.
    pub fn mark_skip_next_propose_timing(&mut self) {
        self.skip_next_propose_timing = true;
    }

    /// Track a consecutive `[1; L]` pre-propose AR skip wave for `lanes`. Every
    /// [`super::AR_RECOVERY_STREAK`] consecutive skips, gently relax an elevated
    /// `propose_ms[lanes]` back toward `prior_propose_ms_for_backend(lanes, cuda)`
    /// so a transient spike can never permanently lock a wave into AR.
    pub fn note_ar_skip_wave(&mut self, lanes: usize) {
        if !(1..=MAX_LANES).contains(&lanes) {
            return;
        }
        self.ar_skip_streak[lanes] = self.ar_skip_streak[lanes].saturating_add(1);
        if self.ar_skip_streak[lanes] >= super::AR_RECOVERY_STREAK {
            self.ar_skip_streak[lanes] = 0;
            let prior = prior_propose_ms_for_backend(lanes, self.cuda);
            if self.propose_ms[lanes] > prior {
                self.propose_ms[lanes] = (1.0 - super::AR_RECOVERY_BLEND) * self.propose_ms[lanes]
                    + super::AR_RECOVERY_BLEND * prior;
            }
        }
    }

    /// Record an observed proposal wall time (ms) for an `L`-lane wave.
    pub fn observe_propose(&mut self, lanes: usize, elapsed_ms: f64) {
        if std::mem::take(&mut self.skip_next_propose_timing) {
            return;
        }
        if !(1..=MAX_LANES).contains(&lanes)
            || !elapsed_ms.is_finite()
            || !(MIN_SAMPLE_MS..=MAX_SAMPLE_MS).contains(&elapsed_ms)
        {
            return;
        }
        self.ar_skip_streak[lanes] = 0;
        let prior = prior_propose_ms_for_backend(lanes, self.cuda);
        let current = self.propose_ms[lanes];
        let count = self.propose_count[lanes];
        let ref_ms = current.max(prior).max(MIN_SAMPLE_MS);
        if elapsed_ms > PROPOSE_OUTLIER_REJECT_RATIO * ref_ms {
            return;
        }
        let clamp_cap = if count == 0 {
            PROPOSE_FIRST_CLAMP_RATIO * prior
        } else {
            PROPOSE_OUTLIER_CLAMP_RATIO * ref_ms
        };
        let sample = elapsed_ms.min(clamp_cap);
        let slot = &mut self.propose_ms[lanes];
        *slot = (1.0 - EMA_ALPHA) * *slot + EMA_ALPHA * sample;
        self.propose_count[lanes] = count.saturating_add(1);
        if lanes == 1 {
            let l1_count = self.lane1_propose_count;
            let alpha = (1.0 / f64::from(l1_count.saturating_add(1))).max(EMA_ALPHA);
            self.lane1_propose_ema_ms = if l1_count == 0 {
                sample
            } else {
                (1.0 - alpha) * self.lane1_propose_ema_ms + alpha * sample
            };
            self.lane1_propose_count = l1_count.saturating_add(1);
        }
    }

    /// Cold prior for `(lanes, total_rows)` (`VERIFY_COST[T]` at `L = 1` for Flash-Next).
    fn base_prior(&self, lanes: usize, total_rows: usize) -> f64 {
        if !self.cuda
            && self.num_experts == DEFAULT_MOE_NUM_EXPERTS
            && self.top_k == DEFAULT_MOE_TOP_K
            && lanes == 1
            && total_rows <= DRAFT_VERIFY_ROWS
        {
            VERIFY_COST[total_rows]
        } else {
            prior_verify_ms_for_backend(lanes, total_rows, self.num_experts, self.top_k, self.cuda)
        }
    }

    /// Fit a 2-parameter live linear curve
    /// `(obs_base, slope, fit_weight, mean_ratio, min_slope)` across directly
    /// observed widths for `lanes` inside wave `bucket_idx` once observed widths
    /// span at least [`MIN_WAVE_SLOPE_SPAN`] rows.
    fn fit_wave_line_for_bucket(
        &self,
        bucket_idx: usize,
        lanes: usize,
        max_rows: usize,
    ) -> Option<(f64, f64, f64, f64, f64)> {
        if !(1..=MAX_LANES).contains(&lanes) {
            return None;
        }
        let bucket = &self.wave_ctx_buckets[bucket_idx];
        let step = bucket.wave_step[lanes];
        let mut min_t = usize::MAX;
        let mut max_t = 0usize;
        let mut w_sum = 0.0f64;
        let mut wt_sum = 0.0f64;
        let mut wv_sum = 0.0f64;
        let mut wp_sum = 0.0f64;
        for t in 1..=max_rows {
            let count = bucket.obs_count[lanes][t];
            if count == 0 {
                continue;
            }
            min_t = min_t.min(t);
            max_t = max_t.max(t);
            let staleness = wave_staleness_factor(step, bucket.obs_step[lanes][t]);
            let w = f64::from(count.min(8)) * staleness;
            w_sum += w;
            wt_sum += w * (t as f64);
            wv_sum += w * bucket.obs_ema_ms[lanes][t];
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
            let count = bucket.obs_count[lanes][t];
            if count == 0 {
                continue;
            }
            let staleness = wave_staleness_factor(step, bucket.obs_step[lanes][t]);
            let w = f64::from(count.min(8)) * staleness;
            let dt = (t as f64) - t_bar;
            let dv = bucket.obs_ema_ms[lanes][t] - obs_v_bar;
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
        // Long-context regimes (`> 64K`, wave buckets 3..=5) anchor the minimum
        // marginal slope to 20% of `scaled_prior_slope` so KV-drift jitter or
        // stale wide observations cannot collapse slope near zero and lock waves
        // into depth 7. Shorter contexts keep the 1% floor for exact flat-curve fits.
        let min_slope = if bucket_idx >= 3 {
            (0.20 * scaled_prior_slope).max(0.05)
        } else {
            (obs_v_bar / t_bar.max(1.0) * 0.01).max(0.05)
        };
        let mut max_slope = (0.75 * obs_v_bar / t_bar.max(1.0)).max(min_slope);
        let ar_observed = bucket.obs_count[lanes][lanes] >= MIN_AR_OBS_FOR_UNANCHORED_SLOPE;
        if !ar_observed && t_bar > (lanes as f64) && prior_bar > MIN_SAMPLE_MS {
            // Anchor unobserved or under-sampled AR (`T = L`, `obs_count < 3`)
            // against the scaled cold-prior ratio so narrow/noisy wide-only OLS
            // (or 1-2 lucky fast AR samples paired with noisy speculative runs)
            // cannot extrapolate `ar_ms` far below real AR latency and trigger
            // bogus `[1; n]` collapses.
            let prior_ar = self.base_prior(lanes, lanes);
            let ar_floor = (obs_v_bar * (prior_ar / prior_bar) * 0.80)
                .max(0.25 * obs_v_bar)
                .max(MIN_SAMPLE_MS);
            if obs_v_bar > ar_floor {
                let ar_max_slope =
                    ((obs_v_bar - ar_floor) / (t_bar - (lanes as f64))).max(min_slope);
                max_slope = max_slope.min(ar_max_slope);
            }
        }
        let clamped_fitted = fitted_slope.clamp(min_slope, max_slope);
        let min_end_count = bucket.obs_count[lanes][min_t].min(bucket.obs_count[lanes][max_t]);
        let fit_weight = f64::from(min_end_count.min(2)) / 2.0;
        let span_weight = if !ar_observed && span < MIN_WAVE_FULL_SLOPE_SPAN {
            (span as f64) / (MIN_WAVE_FULL_SLOPE_SPAN as f64)
        } else {
            1.0
        };
        let slope_weight = fit_weight * span_weight;
        let slope = (slope_weight * clamped_fitted
            + (1.0 - slope_weight) * scaled_prior_slope.min(max_slope))
        .max(min_slope);
        let obs_base = (obs_v_bar - slope * t_bar)
            .max(0.25 * obs_v_bar)
            .max(MIN_SAMPLE_MS);
        Some((obs_base, slope, fit_weight, mean_ratio, min_slope))
    }

    /// Fallback positive marginal step (ms/row) when `fit_wave_line_for_bucket`
    /// has fewer than `MIN_WAVE_SLOPE_SPAN` distinct observed widths.
    fn fallback_min_step(
        &self,
        bucket_idx: usize,
        lanes: usize,
        max_rows: usize,
        row: &[f64; MAX_WAVE_ROWS + 1],
    ) -> f64 {
        if bucket_idx < 3 || max_rows <= 1 {
            return 0.05;
        }
        let lo = lanes.clamp(1, max_rows.saturating_sub(1));
        let hi = max_rows;
        let prior_lo = self.base_prior(lanes, lo);
        let prior_hi = self.base_prior(lanes, hi);
        let prior_slope = ((prior_hi - prior_lo) / ((hi - lo) as f64)).max(0.05);
        let load_ratio = if prior_lo > MIN_SAMPLE_MS && row[lo] > MIN_SAMPLE_MS {
            (row[lo] / prior_lo).clamp(PROPAGATE_MIN_RATIO, PROPAGATE_MAX_RATIO)
        } else {
            1.0
        };
        (0.20 * prior_slope * load_ratio).max(0.05)
    }

    /// Effective monotonic verify cost vector for `lanes` (`1..=max_rows`) in
    /// `ctx_len`'s wave bucket. Once observed widths span `>= MIN_WAVE_SLOPE_SPAN`,
    /// blends directly observed widths toward their prior-free `obs_ema_ms`
    /// weighted by each cell's own sample count and staleness, interpolates
    /// unvisited widths smoothly along the live `(base, slope)` fit, and enforces
    /// a strictly positive marginal step floor (never a `0 ms` flat shelf).
    fn effective_verify_row_for_ctx(
        &self,
        lanes: usize,
        max_rows: usize,
        ctx_len: usize,
    ) -> [f64; MAX_WAVE_ROWS + 1] {
        let bucket_idx = wave_ctx_bucket(ctx_len);
        let bucket = &self.wave_ctx_buckets[bucket_idx];
        let Some((obs_base, slope, fit_weight, mean_ratio, min_slope)) =
            self.fit_wave_line_for_bucket(bucket_idx, lanes, max_rows)
        else {
            let mut row = bucket.verify_ms[lanes];
            let min_step = self.fallback_min_step(bucket_idx, lanes, max_rows, &row);
            for t in (lanes + 1).max(2)..=max_rows {
                if row[t] < row[t - 1] + min_step {
                    row[t] = (row[t - 1] + min_step).min(MAX_SAMPLE_MS);
                }
            }
            for t in (1..lanes.min(max_rows)).rev() {
                if row[t] > row[t + 1] {
                    row[t] = row[t + 1];
                }
            }
            return row;
        };
        let step = bucket.wave_step[lanes];
        let mut row = [0.0f64; MAX_WAVE_ROWS + 1];
        for t in 1..=max_rows {
            let fitted = obs_base + slope * (t as f64);
            let prior_scaled = self.base_prior(lanes, t) * mean_ratio;
            let line_val = fit_weight * fitted + (1.0 - fit_weight) * prior_scaled;
            let count = bucket.obs_count[lanes][t];
            let val = if count > 0 {
                // Smooth low-count cells (`count == 1` -> `0.0`, `count == 2` -> `0.5`,
                // `count >= 3` -> `1.0`, capped by `fit_weight`) toward the fitted line
                // and decay weight smoothly for stale cells so neither a single stall
                // nor an ancient observation can pin wider widths.
                let staleness = wave_staleness_factor(step, bucket.obs_step[lanes][t]);
                let cell_w =
                    (f64::from(count.saturating_sub(1).min(2)) / 2.0).min(fit_weight) * staleness;
                cell_w * bucket.obs_ema_ms[lanes][t] + (1.0 - cell_w) * line_val
            } else {
                line_val
            };
            row[t] = val.clamp(MIN_SAMPLE_MS, MAX_SAMPLE_MS);
        }
        // Enforce strictly positive monotonicity across valid wave widths
        // `lanes..=max_rows` (never a `0 ms` flat shelf) without letting
        // impossible `t < lanes` line extrapolations overwrite the measured
        // AR (`t == lanes`) cost, then clamp `t < lanes` downward.
        let invert_step = slope.max(min_slope).max(0.05);
        let floor_step = min_slope.max(0.05);
        for t in (lanes + 1).max(2)..=max_rows {
            if row[t] <= row[t - 1] {
                row[t] = (row[t - 1] + invert_step).min(MAX_SAMPLE_MS);
            } else if row[t] < row[t - 1] + floor_step {
                row[t] = (row[t - 1] + floor_step).min(MAX_SAMPLE_MS);
            }
        }
        for t in (1..lanes.min(max_rows)).rev() {
            if row[t] > row[t + 1] {
                row[t] = row[t + 1];
            }
        }
        row
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn effective_verify_cost(&self, lanes: usize, total_rows: usize) -> f64 {
        self.effective_verify_cost_for_ctx(lanes, total_rows, 0)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn effective_verify_cost_for_ctx(
        &self,
        lanes: usize,
        total_rows: usize,
        ctx_len: usize,
    ) -> f64 {
        if !(1..=MAX_LANES).contains(&lanes) {
            return 0.0;
        }
        let max_rows = Self::storage_max_rows_for_lanes(lanes);
        self.effective_verify_row_for_ctx(lanes, max_rows, ctx_len)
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
    /// context length `ctx_len`, bucketing lane-1 solo tree observations into
    /// [`NUM_TREE_CTX_BUCKETS`] (4 regimes) and `L = 1..=4` wave verify tables
    /// into [`NUM_WAVE_CTX_BUCKETS`] (6 regimes: `<=2K`, `2K..16K`, `16K..64K`,
    /// `64K..96K`, `96K..128K`, `>128K`).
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
        let max_rows = Self::storage_max_rows_for_lanes(lanes);
        if !(1..=max_rows).contains(&total_rows) {
            return;
        }
        let tree_bucket_idx = tree_ctx_bucket(ctx_len);
        let wave_bucket_idx = wave_ctx_bucket(ctx_len);
        let prior_obs = self.base_prior(lanes, total_rows);
        let (cell_count, cell_ema, expected_from_bucket, any_peer_observed) = {
            let bucket = &self.wave_ctx_buckets[wave_bucket_idx];
            let count = bucket.obs_count[lanes][total_rows];
            let ema = bucket.obs_ema_ms[lanes][total_rows];
            let expected = bucket.verify_ms[lanes][total_rows];
            let any_peer =
                (1..=max_rows).any(|t| t != total_rows && bucket.obs_count[lanes][t] > 0);
            (count, ema, expected, any_peer)
        };
        let (elapsed_ms, outlier_clamped) = if cell_count >= 1 {
            let ref_ms = if cell_count >= 3 {
                cell_ema
            } else {
                cell_ema.max(prior_obs)
            }
            .max(MIN_SAMPLE_MS);
            if elapsed_ms > VERIFY_OUTLIER_REJECT_RATIO * ref_ms {
                return;
            }
            let clamp_cap = VERIFY_OUTLIER_CLAMP_RATIO * ref_ms;
            if elapsed_ms > clamp_cap {
                (clamp_cap, true)
            } else {
                (elapsed_ms, false)
            }
        } else if any_peer_observed {
            let ref_ms = expected_from_bucket.max(MIN_SAMPLE_MS);
            if elapsed_ms > VERIFY_OUTLIER_REJECT_RATIO * ref_ms {
                return;
            }
            let clamp_cap = VERIFY_OUTLIER_CLAMP_RATIO * ref_ms;
            if elapsed_ms > clamp_cap {
                (clamp_cap, true)
            } else {
                (elapsed_ms, false)
            }
        } else {
            let ref_ms = prior_obs.max(MIN_SAMPLE_MS);
            if elapsed_ms > PROPAGATE_MAX_RATIO * ref_ms {
                return;
            }
            (elapsed_ms, false)
        };
        if lanes == 1 {
            let min_nodes = self.min_nodes_for_backend();
            let bucket = &mut self.tree_ctx_buckets[tree_bucket_idx];
            // Only trigger a >35% regime-shift reset against an established
            // clean baseline (`shift_ref_count >= 2`, matching `WaveCtxBucket`)
            // on non-outlier samples; Winsorized single-step spikes must blend
            // smoothly via EMA without erasing sibling widths on either the
            // spike itself or the first clean sample after it.
            let mut shifted_reset = false;
            if !outlier_clamped && bucket.shift_ref_count[total_rows] >= 2 {
                let expected_ms = bucket.shift_ref_ms[total_rows];
                if expected_ms > MIN_SAMPLE_MS
                    && ((elapsed_ms - expected_ms).abs() / expected_ms)
                        > TREE_BUCKET_SHIFT_RESET_FRAC
                {
                    bucket.reset();
                    shifted_reset = true;
                }
            }
            let b_count = bucket.obs_count[total_rows];
            let any_tree_peer = (1..=max_rows).any(|t| t != total_rows && bucket.obs_count[t] > 0);
            let tree_cold_spike = !shifted_reset
                && b_count == 0
                && (outlier_clamped
                    || (!any_tree_peer
                        && cell_count == 0
                        && elapsed_ms > VERIFY_OUTLIER_CLAMP_RATIO * prior_obs.max(MIN_SAMPLE_MS)));
            // Never let a one-off cold spike (e.g. cold CUDA Graph capture,
            // JIT, or OS preemption) seed a previously unobserved width at
            // `alpha = 1.0` in `TreeCtxBucket`.
            if !tree_cold_spike {
                let step = bucket.step.saturating_add(1);
                bucket.step = step;
                if total_rows <= min_nodes {
                    bucket.consecutive_low_width = bucket.consecutive_low_width.saturating_add(1);
                } else {
                    bucket.consecutive_low_width = 0;
                }
                let b_alpha = (1.0 / f64::from(b_count.saturating_add(1))).max(EMA_ALPHA);
                bucket.obs_ema_ms[total_rows] = if b_count == 0 {
                    elapsed_ms
                } else {
                    (1.0 - b_alpha) * bucket.obs_ema_ms[total_rows] + b_alpha * elapsed_ms
                };
                if !outlier_clamped {
                    let prev_ref_count = bucket.shift_ref_count[total_rows];
                    let prev_ref = bucket.shift_ref_ms[total_rows];
                    let ref_alpha =
                        (1.0 / f64::from(prev_ref_count.saturating_add(1))).max(EMA_ALPHA);
                    bucket.shift_ref_ms[total_rows] =
                        if prev_ref_count == 0 || prev_ref <= MIN_SAMPLE_MS {
                            elapsed_ms
                        } else {
                            (1.0 - ref_alpha) * prev_ref + ref_alpha * elapsed_ms
                        };
                    bucket.shift_ref_count[total_rows] = prev_ref_count.saturating_add(1);
                }
                bucket.obs_count[total_rows] = b_count.saturating_add(1);
                bucket.obs_step[total_rows] = step;
            }
        }

        let high_threshold = self.high_width_threshold(lanes);
        let updated = {
            let bucket = &mut self.wave_ctx_buckets[wave_bucket_idx];
            let step = bucket.wave_step[lanes].saturating_add(1);
            bucket.wave_step[lanes] = step;
            if total_rows >= high_threshold {
                bucket.consecutive_high_width[lanes] =
                    bucket.consecutive_high_width[lanes].saturating_add(1);
            } else {
                bucket.consecutive_high_width[lanes] = 0;
            }
            bucket.probe_cooldown[lanes] = bucket.probe_cooldown[lanes].saturating_sub(1);

            let count = bucket.obs_count[lanes][total_rows];
            let prev_ema = bucket.obs_ema_ms[lanes][total_rows];
            let prev_shift_ref = bucket.shift_ref_ms[lanes][total_rows];
            let prev_shift_count = bucket.shift_ref_count[lanes][total_rows];
            // Abrupt >=35% latency shift on an established cell (`>= 2` clean
            // observations, e.g. context growth inside an unbounded >128K bucket):
            // reset the entire lane row (including `total_rows` itself, mirroring
            // `TreeCtxBucket`) so outdated EMAs cannot poison OLS and subsequent
            // samples in the new regime do not re-trigger sibling erasures.
            // Compare against the clean (`!outlier_clamped`) baseline and clean
            // observation count so neither a Winsorized WDDM/OS spike nor the
            // first clean sample after a spike wipes sibling widths.
            let shifted = !outlier_clamped
                && prev_shift_count >= 2
                && prev_shift_ref > MIN_SAMPLE_MS
                && ((elapsed_ms - prev_shift_ref).abs() / prev_shift_ref)
                    >= WAVE_BUCKET_SHIFT_RESET_FRAC;
            if shifted {
                for t in 1..=max_rows {
                    bucket.observed[lanes][t] = false;
                    bucket.obs_count[lanes][t] = 0;
                    bucket.obs_ema_ms[lanes][t] = 0.0;
                    bucket.shift_ref_ms[lanes][t] = 0.0;
                    bucket.shift_ref_count[lanes][t] = 0;
                    bucket.obs_step[lanes][t] = 0;
                    bucket.stale_inversion_hits[lanes][t] = 0;
                }
            }

            let eff_count = if shifted { 0 } else { count };
            let alpha = (1.0 / f64::from(eff_count.saturating_add(1))).max(EMA_ALPHA);
            // Prior-free initialization on the first direct observation (or
            // regime-shift reset) of `(lanes, total_rows)` in this context
            // bucket (`eff_count == 0` -> `alpha = 1.0`), decaying smoothly to
            // `EMA_ALPHA` (0.15).
            let next_val = if eff_count == 0 {
                elapsed_ms
            } else {
                (1.0 - alpha) * bucket.verify_ms[lanes][total_rows] + alpha * elapsed_ms
            };
            let next_ema = if eff_count == 0 {
                elapsed_ms
            } else {
                (1.0 - alpha) * prev_ema + alpha * elapsed_ms
            };
            bucket.obs_ema_ms[lanes][total_rows] = next_ema;
            if !outlier_clamped {
                let clean_eff_count = if shifted { 0 } else { prev_shift_count };
                let clean_alpha =
                    (1.0 / f64::from(clean_eff_count.saturating_add(1))).max(EMA_ALPHA);
                bucket.shift_ref_ms[lanes][total_rows] =
                    if clean_eff_count == 0 || prev_shift_ref <= MIN_SAMPLE_MS {
                        elapsed_ms
                    } else {
                        (1.0 - clean_alpha) * prev_shift_ref + clean_alpha * elapsed_ms
                    };
                bucket.shift_ref_count[lanes][total_rows] = clean_eff_count.saturating_add(1);
            }
            bucket.obs_count[lanes][total_rows] = eff_count.saturating_add(1);
            bucket.verify_ms[lanes][total_rows] = next_val;
            bucket.observed[lanes][total_rows] = true;
            bucket.obs_step[lanes][total_rows] = step;

            // Any wave at `total_rows >= t` is NOT a narrower-and-slower
            // inversion of `t`, so reset its consecutive inversion counter so
            // isolated spikes separated by normal waves can never accumulate.
            bucket.stale_inversion_hits[lanes][1..=total_rows].fill(0);

            // Detect stale wider inversions using clean (non-outlier-clamped)
            // baselines: when narrower width `total_rows` has clean latency
            // `>=` wider cell `t > total_rows` across `WAVE_STALE_INVERSION_HITS`
            // consecutive clean waves without `t` refreshing (or non-inverting
            // waves intervening), invalidate the frozen wider cell so it
            // interpolates upward cleanly instead of pinning a 0 ms flat shelf.
            // Never count Winsorized spikes or spike-inflated EMAs as inversions.
            if !outlier_clamped {
                let clean_cur = bucket.shift_ref_ms[lanes][total_rows];
                for t in (total_rows + 1)..=max_rows {
                    if bucket.obs_count[lanes][t] == 0 {
                        continue;
                    }
                    // Prefer the wider cell's clean baseline once one exists;
                    // if `t` has only ever seen clamped samples (`shift_ref_ms == 0`),
                    // fall back to its provisional `obs_ema_ms` so repeated clean
                    // narrower samples above it can still evict it.
                    let wider_ref = if bucket.shift_ref_ms[lanes][t] > MIN_SAMPLE_MS {
                        bucket.shift_ref_ms[lanes][t]
                    } else {
                        bucket.obs_ema_ms[lanes][t]
                    };
                    if clean_cur > MIN_SAMPLE_MS
                        && wider_ref > MIN_SAMPLE_MS
                        && clean_cur >= wider_ref
                    {
                        bucket.stale_inversion_hits[lanes][t] =
                            bucket.stale_inversion_hits[lanes][t].saturating_add(1);
                        if bucket.stale_inversion_hits[lanes][t] >= WAVE_STALE_INVERSION_HITS {
                            bucket.observed[lanes][t] = false;
                            bucket.obs_count[lanes][t] = 0;
                            bucket.obs_ema_ms[lanes][t] = 0.0;
                            bucket.shift_ref_ms[lanes][t] = 0.0;
                            bucket.shift_ref_count[lanes][t] = 0;
                            bucket.obs_step[lanes][t] = 0;
                            bucket.stale_inversion_hits[lanes][t] = 0;
                        }
                    } else {
                        bucket.stale_inversion_hits[lanes][t] = 0;
                    }
                }
            }
            next_val
        };
        let load_ratio = if prior_obs > MIN_SAMPLE_MS {
            (updated / prior_obs).clamp(PROPAGATE_MIN_RATIO, PROPAGATE_MAX_RATIO)
        } else {
            1.0
        };

        let live_fit = self.fit_wave_line_for_bucket(wave_bucket_idx, lanes, max_rows);
        for t in 1..=max_rows {
            if t == total_rows || self.wave_ctx_buckets[wave_bucket_idx].observed[lanes][t] {
                continue;
            }
            let prior_t = self.base_prior(lanes, t);
            self.wave_ctx_buckets[wave_bucket_idx].verify_ms[lanes][t] =
                if let Some((obs_base, slope, fit_weight, mean_ratio, _)) = live_fit {
                    let fitted = obs_base + slope * (t as f64);
                    let prior_scaled = prior_t * mean_ratio;
                    (fit_weight * fitted + (1.0 - fit_weight) * prior_scaled)
                        .clamp(MIN_SAMPLE_MS, MAX_SAMPLE_MS)
                } else {
                    (prior_t * load_ratio).clamp(MIN_SAMPLE_MS, MAX_SAMPLE_MS)
                };
        }
        let row = &mut self.wave_ctx_buckets[wave_bucket_idx].verify_ms[lanes];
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

    /// Gentle periodic narrow-width re-probe for multi-lane waves (`lanes >= 2`)
    /// stuck at high verify width (`consecutive_high_width >= 16`) without any
    /// recent observation at narrower widths (`t <= chosen_total - MIN_WAVE_SLOPE_SPAN`)
    /// wide enough to form a valid OLS slope span.
    ///
    /// Delegates to [`Self::wave_explore_cap_for_ctx_with_floor`] with `min_total_rows = lanes`.
    pub fn wave_explore_cap_for_ctx(
        &mut self,
        lanes: usize,
        chosen_total: usize,
        ctx_len: usize,
    ) -> Option<usize> {
        self.wave_explore_cap_for_ctx_with_floor(lanes, chosen_total, lanes, ctx_len)
    }

    /// Floor-aware variant of [`Self::wave_explore_cap_for_ctx`] for mixed
    /// fixed+adaptive waves where fixed-depth lanes pin `min_total_rows`
    /// (`fixed_rows_sum + adaptive_lane_count`).
    ///
    /// Requires `chosen_total - min_total_rows.max(lanes) >= MIN_WAVE_SLOPE_SPAN`
    /// BEFORE arming cooldown so an un-trimmable mixed wave never wastes a probe
    /// or arms cooldown without acquiring a valid OLS slope span.
    pub fn wave_explore_cap_for_ctx_with_floor(
        &mut self,
        lanes: usize,
        chosen_total: usize,
        min_total_rows: usize,
        ctx_len: usize,
    ) -> Option<usize> {
        if !(2..=MAX_LANES).contains(&lanes) {
            return None;
        }
        let floor = min_total_rows.max(lanes);
        let high_threshold = self.high_width_threshold(lanes);
        if chosen_total < high_threshold || chosen_total.saturating_sub(floor) < MIN_WAVE_SLOPE_SPAN
        {
            return None;
        }
        let bucket = &mut self.wave_ctx_buckets[wave_ctx_bucket(ctx_len)];
        if bucket.probe_cooldown[lanes] > 0
            || bucket.consecutive_high_width[lanes] < WAVE_HIGH_WIDTH_PROBE_STREAK
        {
            return None;
        }
        let step = bucket.wave_step[lanes];
        let narrow_upper = chosen_total.saturating_sub(MIN_WAVE_SLOPE_SPAN);
        let has_fresh_narrow = (lanes..=narrow_upper).any(|t| {
            bucket.obs_count[lanes][t] > 0
                && step.saturating_sub(bucket.obs_step[lanes][t])
                    < u64::from(WAVE_HIGH_WIDTH_PROBE_STREAK)
        });
        if has_fresh_narrow {
            return None;
        }
        let delta = lanes.max(WAVE_PROBE_MIN_DELTA);
        let min_probe_total = (lanes * 2)
            .min(chosen_total.saturating_sub(MIN_WAVE_SLOPE_SPAN))
            .max(floor);
        let target = chosen_total.saturating_sub(delta).max(min_probe_total);
        if chosen_total.saturating_sub(target) < MIN_WAVE_SLOPE_SPAN {
            return None;
        }
        bucket.consecutive_high_width[lanes] = 0;
        bucket.probe_cooldown[lanes] = WAVE_HIGH_WIDTH_PROBE_STREAK;
        Some(target)
    }

    /// Trim adaptive lanes in `rows` down to at most `target_total` total rows,
    /// removing rows from the widest adaptive lanes first (never dropping below
    /// 1 row per lane and never altering fixed-depth lanes).
    pub fn trim_adaptive_wave_rows(rows: &mut [usize], adaptive: &[bool], target_total: usize) {
        let mut total: usize = rows.iter().sum();
        while total > target_total {
            let Some((idx, _)) = rows
                .iter()
                .enumerate()
                .filter(|&(i, r)| adaptive.get(i).copied().unwrap_or(false) && *r > 1)
                .max_by_key(|(_, r)| **r)
            else {
                break;
            };
            rows[idx] -= 1;
            total -= 1;
        }
    }

    /// Record the start of a lazy batched proposal wave whose GPU evaluation
    /// completes at the scheduler's `eval_scheduled_draft_arrays` boundary.
    pub fn start_propose_wave(&mut self, lanes: usize, now: Instant) {
        if (1..=MAX_LANES).contains(&lanes) {
            self.ar_skip_streak[lanes] = 0;
            self.pending_propose = Some((lanes, now));
        } else {
            self.pending_propose = None;
        }
    }

    /// Clear any pending proposal timer (e.g. on eval error, retry, release, or reset).
    pub fn clear_pending_propose(&mut self) {
        self.pending_propose = None;
        self.skip_next_propose_timing = false;
    }

    /// Complete the in-flight lazy proposal wave at the scheduler's draft eval
    /// boundary and fold its elapsed wall time into `propose_ms[lanes]`.
    pub fn complete_propose_wave(&mut self, now: Instant) {
        let Some((lanes, started_at)) = self.pending_propose.take() else {
            return;
        };
        if std::mem::take(&mut self.skip_next_propose_timing) {
            return;
        }
        let elapsed_ms = now.saturating_duration_since(started_at).as_secs_f64() * 1e3;
        self.observe_propose(lanes, elapsed_ms);
    }

    /// Record the start of an actual executed verify wave (`verify_mtp`) in
    /// context bucket 0 (delegates to [`Self::start_verify_wave_ctx`]).
    pub fn start_verify_wave(
        &mut self,
        actual_lanes: usize,
        actual_total_rows: usize,
        now: Instant,
    ) {
        self.start_verify_wave_ctx(actual_lanes, actual_total_rows, 0, now);
    }

    /// Record the start of an actual executed verify wave (`verify_mtp`) with
    /// its true lane count (including anchor-only peers), total verified rows,
    /// and maximum lane context length (`max_ctx_len`).
    pub fn start_verify_wave_ctx(
        &mut self,
        actual_lanes: usize,
        actual_total_rows: usize,
        max_ctx_len: usize,
        now: Instant,
    ) {
        self.pending_propose = None;
        // Any async checkpoint carryover from the prior commit is drained by
        // this verify wave even if the wave skipped proposing (AR or All-SAM),
        // so never let the skip flag leak across an entire wave.
        self.skip_next_propose_timing = false;
        let max_rows = Self::storage_max_rows_for_lanes(actual_lanes);
        if (1..=MAX_LANES).contains(&actual_lanes)
            && (actual_lanes..=max_rows).contains(&actual_total_rows)
        {
            self.pending_verify = Some(PendingVerifyWave {
                lanes: actual_lanes,
                total_rows: actual_total_rows,
                ctx_len: max_ctx_len,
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
    /// fold its elapsed wall time into `wave_ctx_buckets[ctx_bucket]` for
    /// `(actual_lanes, actual_total_rows)`, independent of how many lanes
    /// committed `keep > 0` taps.
    pub fn complete_verify_wave(&mut self, now: Instant) {
        let Some(pending) = self.pending_verify.take() else {
            return;
        };
        let elapsed_ms = now
            .saturating_duration_since(pending.started_at)
            .as_secs_f64()
            * 1e3;
        self.observe_verify_ctx(
            pending.lanes,
            pending.total_rows,
            elapsed_ms,
            pending.ctx_len,
        );
    }

    /// Solo (`L = 1`) adaptive verify row count (`1..=ceiling`, capped at
    /// [`DRAFT_VERIFY_ROWS`]) using this model's `L = 1` curve and `propose_ms[1]`
    /// in `ctx_len`'s context bucket.
    pub fn next_verify_rows_for_ctx(
        &self,
        confidence: Option<&[f32]>,
        record: &super::DraftRecord,
        ceiling: usize,
        ctx_len: usize,
    ) -> usize {
        let cap = ceiling.min(DRAFT_VERIFY_ROWS).saturating_sub(1);
        let spec = WaveLaneSpec {
            kept: record.kept,
            confidence,
            cap,
            adaptive: true,
        };
        self.select_wave_rows_for_ctx(std::slice::from_ref(&spec), ctx_len)
            .first()
            .copied()
            .unwrap_or(1)
    }

    /// Jointly select per-lane verify row counts `[r_0, ..., r_{L-1}]` in
    /// context bucket 0 (delegates to [`Self::select_wave_rows_for_ctx`]).
    pub fn select_wave_rows(&self, lanes: &[WaveLaneSpec<'_>]) -> Vec<usize> {
        self.select_wave_rows_for_ctx(lanes, 0)
    }

    /// Jointly select per-lane verify row counts `[r_0, ..., r_{L-1}]` (each in
    /// `1..=cap_i + 1`, capped at [`DRAFT_VERIFY_ROWS`]), charging full
    /// `propose_ms[L]` against speculative shapes in `ctx_len`'s context bucket.
    pub fn select_wave_rows_for_ctx(
        &self,
        lanes: &[WaveLaneSpec<'_>],
        ctx_len: usize,
    ) -> Vec<usize> {
        self.select_wave_rows_with_propose(lanes, false, ctx_len)
    }

    /// Jointly select per-lane verify row counts AFTER `propose_with_batched`
    /// has already executed in context bucket 0 (delegates to
    /// [`Self::select_wave_rows_sunk_for_ctx`]).
    pub fn select_wave_rows_sunk(&self, lanes: &[WaveLaneSpec<'_>]) -> Vec<usize> {
        self.select_wave_rows_sunk_for_ctx(lanes, 0)
    }

    /// Jointly select per-lane verify row counts AFTER `propose_with_batched`
    /// has already executed: sizes speculative depth against steady-state
    /// `propose_ms[L]` (avoiding the downward sizing bias caused by inflating
    /// `E / verify[T]` with `propose_ms = 0.0`), while falling back to sunk
    /// `propose_ms = 0.0` whenever steady-state would discard to `[1; n]` so
    /// already-computed drafts that beat `L / verify[L][L] * MINIMUM_SPEEDUP`
    /// are never discarded.
    pub fn select_wave_rows_sunk_for_ctx(
        &self,
        lanes: &[WaveLaneSpec<'_>],
        ctx_len: usize,
    ) -> Vec<usize> {
        self.select_wave_rows_with_propose(lanes, true, ctx_len)
    }

    fn select_wave_rows_with_propose(
        &self,
        lanes: &[WaveLaneSpec<'_>],
        sunk_propose: bool,
        ctx_len: usize,
    ) -> Vec<usize> {
        let n = lanes.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 || n > MAX_LANES {
            let steady_propose_ms = self.propose_ms[1];
            let verify_row = self.effective_verify_row_for_ctx(1, MAX_ROWS_PER_LANE, ctx_len);
            let ar_ms = verify_row[1];
            return lanes
                .iter()
                .map(|spec| {
                    let max_rows = spec.cap.min(MAX_ROWS_PER_LANE - 1) + 1;
                    if !spec.adaptive {
                        return max_rows;
                    }
                    let cond = conditional_probs(&spec.kept, spec.confidence, spec.cap);
                    let costs: Vec<Option<f64>> = verify_row[..=max_rows]
                        .iter()
                        .map(|&cost| (cost > 0.0).then_some(cost))
                        .collect();
                    let steady = choose_verification_lengths(
                        &[cond.as_slice()],
                        &costs,
                        steady_propose_ms,
                        ar_ms,
                        MINIMUM_SPEEDUP,
                    )
                    .and_then(|lengths| lengths.first().copied())
                    .unwrap_or(0);
                    let proposals = if steady > 0 || !sunk_propose {
                        steady
                    } else {
                        choose_verification_lengths(
                            &[cond.as_slice()],
                            &costs,
                            0.0,
                            ar_ms,
                            MINIMUM_SPEEDUP,
                        )
                        .and_then(|lengths| lengths.first().copied())
                        .unwrap_or(0)
                    };
                    proposals + 1
                })
                .collect();
        }

        let max_t = (n * MAX_ROWS_PER_LANE).min(self.max_wave_rows());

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

        let steady_propose_ms = self.propose_ms[n];
        let verify_row = self.effective_verify_row_for_ctx(n, max_t, ctx_len);

        // Pure adaptive wave: invoke the shared engine optimizer directly.
        // When `sunk_propose` is true, size speculative depth against
        // steady-state `steady_propose_ms` first so multi-wave optimal depth
        // is not shaved down by an inflated `E / verify[T]` hurdle; only fall
        // back to `propose_ms = 0.0` when steady-state would discard to
        // `[1; n]`, ensuring already-computed profitable drafts are kept.
        if lanes.iter().all(|spec| spec.adaptive) {
            let cond_refs: Vec<&[f32]> = per_lane_cond.iter().map(Vec::as_slice).collect();
            let costs: Vec<Option<f64>> = verify_row[..=max_t]
                .iter()
                .map(|&cost| (cost > 0.0).then_some(cost))
                .collect();
            let ar_ms = verify_row[n];
            let steady = choose_verification_lengths(
                &cond_refs,
                &costs,
                steady_propose_ms,
                ar_ms,
                MINIMUM_SPEEDUP,
            );
            let chosen = if !sunk_propose
                || steady
                    .as_ref()
                    .is_some_and(|drafts| drafts.iter().any(|&d| d > 0))
            {
                steady
            } else {
                choose_verification_lengths(&cond_refs, &costs, 0.0, ar_ms, MINIMUM_SPEEDUP)
            };
            return chosen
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

        let mut base_drafts = vec![0usize; n];
        let mut base_queries = n;
        for (i, spec) in lanes.iter().enumerate() {
            if !spec.adaptive {
                let fixed_drafts = spec.cap.min(MAX_ROWS_PER_LANE - 1);
                base_drafts[i] = fixed_drafts;
                base_queries += fixed_drafts;
            }
        }
        while base_queries > max_t {
            if let Some((idx, _)) = base_drafts
                .iter()
                .enumerate()
                .filter(|&(i, d)| !lanes[i].adaptive && *d > 0)
                .max_by_key(|(_, d)| **d)
            {
                base_drafts[idx] -= 1;
                base_queries -= 1;
            } else {
                break;
            }
        }
        let mut base_expected = 0.0f64;
        for (i, spec) in lanes.iter().enumerate() {
            base_expected += 1.0;
            if !spec.adaptive {
                base_expected += survival[i][..base_drafts[i]].iter().sum::<f64>();
            }
        }

        let solve_mixed = |propose_ms: f64| -> Vec<usize> {
            let mut drafts = base_drafts.clone();
            let mut queries = base_queries;
            let mut expected = base_expected;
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
            best
        };

        let steady = solve_mixed(steady_propose_ms);
        let best = if !sunk_propose || steady.iter().any(|&d| d > 0) {
            steady
        } else {
            solve_mixed(0.0)
        };

        best.into_iter().map(|d| d + 1).collect()
    }

    /// Jointly allocate ragged verify-tree node counts `[T_0, ..., T_{L-1}]`
    /// across `L` active lanes (`1..=MAX_TREE_NODES` each, `sum <= max_total_rows`)
    /// following Splash `StepCosts::poolOf`:
    ///
    /// - Starts at `held = [1; L]`, `total_t = L`, `expected = L`.
    /// - Greedily expands the lane `l*` with largest next marginal survival
    ///   probability `lane_chances[l][held[l] - 1]` (tie-breaking smallest
    ///   `held[l]`, then smallest `l`) up to `max_total_rows` (clamped to
    ///   [`MAX_WAVE_ROWS`], per-lane cap `MAX_TREE_NODES = 16`). AR peer lanes
    ///   pass `&[]` and remain pinned at `1` row.
    /// - Evaluates `rate(t) = E[t] / (propose_ms + verify_row[t])` across all
    ///   reachable `t in L..=max_t` against pure AR `ar_rate = L / verify_row[L]`,
    ///   selecting the global throughput optimum (allowing `[1; L]` AR when no
    ///   speculative allocation beats `ar_rate`).
    pub fn choose_joint_tree_allocation(
        &self,
        lane_chances: &[&[f32]],
        max_total_rows: usize,
        max_ctx_len: usize,
        propose_sunk: bool,
    ) -> JointTreeAllocation {
        let num_lanes = lane_chances.len();
        if num_lanes == 0 {
            return JointTreeAllocation {
                lane_nodes: Vec::new(),
                total_rows: 0,
                expected_accepted: 0.0,
                spec_rate: 0.0,
                ar_rate: 0.0,
            };
        }

        let max_per_lane = crate::models::qwen3_5::verify_tree::MAX_TREE_NODES;
        let l_cost = num_lanes.clamp(1, MAX_LANES);
        let storage_max = Self::storage_max_rows_for_lanes(l_cost);
        let max_t = max_total_rows.min(storage_max);
        let verify_row = self.effective_verify_row_for_ctx(l_cost, max_t.max(l_cost), max_ctx_len);
        let ar_ms = verify_row[l_cost].max(MIN_SAMPLE_MS);
        let ar_rate = (num_lanes as f64) / ar_ms;

        if max_t <= num_lanes {
            return JointTreeAllocation {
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
            self.propose_ms_for_tree(spec_lanes)
        };

        let mut held = vec![1usize; num_lanes];
        let mut total_t = num_lanes;
        let mut expected = num_lanes as f64;

        let span = max_t - num_lanes + 1;
        let mut alloc_at: Vec<Vec<usize>> = Vec::with_capacity(span);
        let mut expected_at: Vec<f64> = Vec::with_capacity(span);
        alloc_at.push(held.clone());
        expected_at.push(expected);

        while total_t < max_t {
            let next = (0..num_lanes)
                .filter_map(|l| {
                    let h = held[l];
                    if h >= max_per_lane {
                        return None;
                    }
                    let &raw_p = lane_chances[l].get(h - 1)?;
                    if !raw_p.is_finite() || raw_p <= 0.0 {
                        return None;
                    }
                    let p = f64::from(raw_p.clamp(0.0, 1.0));
                    Some((l, p, h))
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

        JointTreeAllocation {
            lane_nodes: alloc_at[best_offset].clone(),
            total_rows: num_lanes + best_offset,
            expected_accepted: expected_at[best_offset],
            spec_rate: if has_spec { best_spec_rate } else { 0.0 },
            ar_rate,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn lane(
        kept: [f64; DRAFT_VERIFY_ROWS - 1],
        cap: usize,
        adaptive: bool,
    ) -> WaveLaneSpec<'static> {
        WaveLaneSpec {
            kept,
            confidence: None,
            cap,
            adaptive,
        }
    }

    #[test]
    fn observe_propose_winsorizes_spikes_and_rejects_extreme_stalls() {
        let mut model = WaveCostModel::with_moe_cuda(256, 8);
        let prior_l4 = prior_propose_ms_for_backend(4, true); // 8.4 ms
        assert!((model.propose_cost(4) - prior_l4).abs() < 1e-9);

        // Extreme >8x WDDM stall (500ms vs 8.4ms) is rejected outright.
        model.observe_propose(4, 500.0);
        assert!(
            (model.propose_cost(4) - prior_l4).abs() < 1e-9,
            "extreme WDDM stall must be rejected outright, got {:.2}",
            model.propose_cost(4)
        );
        assert_eq!(model.propose_count[4], 0);

        // Initial sample spike (50ms, between 3x and 8x prior) is capped to 3.0 * prior.
        model.observe_propose(4, 50.0);
        let expected_first = (1.0 - EMA_ALPHA) * prior_l4 + EMA_ALPHA * (3.0 * prior_l4);
        assert!(
            (model.propose_cost(4) - expected_first).abs() < 1e-9,
            "first propose sample must clamp to 3x prior: got {:.3} vs {:.3}",
            model.propose_cost(4),
            expected_first
        );
        assert_eq!(model.propose_count[4], 1);

        // Subsequent sample spike (45ms) is Winsorized to 2.5 * max(current, prior).
        let before = model.propose_cost(4);
        model.observe_propose(4, 45.0);
        let expected_second = (1.0 - EMA_ALPHA) * before + EMA_ALPHA * (2.5 * before.max(prior_l4));
        assert!(
            (model.propose_cost(4) - expected_second).abs() < 1e-9,
            "subsequent propose spike must Winsorize to 2.5x ref: got {:.3} vs {:.3}",
            model.propose_cost(4),
            expected_second
        );
    }

    #[test]
    fn observe_verify_ctx_rejects_and_clamps_wddm_and_pool_grow_stalls() {
        let mut model = WaveCostModel::with_moe_cuda(256, 8);
        let ctx = 40_000;
        let prior_4_16 = prior_verify_ms_for_backend(4, 16, 256, 8, true); // 63.7 ms

        // 1. Cold-start extreme >8x pool_grow/WDDM hang (2000ms) is rejected outright.
        model.observe_verify_ctx(4, 16, 2_000.0, ctx);
        assert!(
            (model.verify_cost_for_ctx(4, 16, ctx) - prior_4_16).abs() < 1e-9,
            "cold-start >8x stall must be rejected, got {:.2}",
            model.verify_cost_for_ctx(4, 16, ctx)
        );

        // 2. Establish clean peer timings at T=8 (50ms) and T=16 (66ms).
        for _ in 0..4 {
            model.observe_verify_ctx(4, 8, 50.0, ctx);
            model.observe_verify_ctx(4, 16, 66.0, ctx);
        }

        // 3. Existing cell extreme >4x stall (400ms on T=16 where ema=66ms) is rejected.
        let before_16 = model.verify_cost_for_ctx(4, 16, ctx);
        model.observe_verify_ctx(4, 16, 400.0, ctx);
        assert!(
            (model.verify_cost_for_ctx(4, 16, ctx) - before_16).abs() < 1e-9,
            "existing cell >4x stall must be rejected, got {:.2} vs {:.2}",
            model.verify_cost_for_ctx(4, 16, ctx),
            before_16
        );

        // 4. First-time interior width (T=10, peer-predicted ~54ms) hit by >4x stall (600ms)
        //    is rejected outright so monotonic clamp never poisons T=10..=16!
        let before_10 = model.verify_cost_for_ctx(4, 10, ctx);
        model.observe_verify_ctx(4, 10, 600.0, ctx);
        assert!(
            (model.verify_cost_for_ctx(4, 10, ctx) - before_10).abs() < 1e-9,
            "peer-observed new width >4x stall must be rejected"
        );
        assert!(
            (model.verify_cost_for_ctx(4, 16, ctx) - before_16).abs() < 1e-9,
            "peer-observed new width >4x stall must never poison wider widths via monotonic clamp"
        );

        // 5. Moderate 3.3x stall at newly visited T=10 (180ms vs ~54ms expected) is Winsorized
        //    to <= 2.5x expected (~135ms) rather than stored raw at 180ms.
        model.observe_verify_ctx(4, 10, 180.0, ctx);
        assert!(
            model.verify_cost_for_ctx(4, 10, ctx) <= 2.5 * before_10 + 1e-6,
            "moderate stall at new width must clamp to <= 2.5x peer estimate: got {:.2} vs {:.2}",
            model.verify_cost_for_ctx(4, 10, ctx),
            2.5 * before_10
        );

        // 6. Clamped 3x WDDM spike on an established cell (200ms vs 66ms EMA, count=4)
        //    must blend smoothly via EMA (~85.8ms) instead of triggering the >=35%
        //    regime-shift reset and wiping sibling widths (T=8 at 50ms).
        let mut spike_model = WaveCostModel::with_moe_cuda(256, 8);
        for _ in 0..4 {
            spike_model.observe_verify_ctx(4, 8, 50.0, ctx);
            spike_model.observe_verify_ctx(4, 16, 66.0, ctx);
        }
        spike_model.observe_verify_ctx(4, 16, 200.0, ctx);
        let expected_blend = 0.80 * 66.0 + 0.20 * (VERIFY_OUTLIER_CLAMP_RATIO * 66.0);
        assert!(
            (spike_model.verify_cost_for_ctx(4, 16, ctx) - expected_blend).abs() < 1e-6,
            "clamped 3x spike must EMA-blend to {expected_blend:.2}ms instead of snapping, got {:.2}ms",
            spike_model.verify_cost_for_ctx(4, 16, ctx)
        );
        let w_idx = wave_ctx_bucket(ctx);
        assert!(
            spike_model.wave_ctx_buckets[w_idx].observed[4][8],
            "clamped 3x spike must not wipe sibling width T=8"
        );
        assert!(
            (spike_model.verify_cost_for_ctx(4, 8, ctx) - 50.0).abs() < 1e-6,
            "sibling width T=8 EMA must remain 50.0ms, got {:.2}ms",
            spike_model.verify_cost_for_ctx(4, 8, ctx)
        );

        // 7. Same guard on solo lane-1 `TreeCtxBucket`: clamped 3x spike blends via EMA
        //    without erasing sibling width T=8 on either the spike or the first clean
        //    sample immediately following the spike.
        let mut solo_spike = WaveCostModel::with_moe(256, 8);
        for _ in 0..2 {
            solo_spike.observe_verify_ctx(1, 8, 22.0, ctx);
            solo_spike.observe_verify_ctx(1, 14, 28.0, ctx);
        }
        solo_spike.observe_verify_ctx(1, 14, 85.0, ctx); // >2.5x -> clamped
        solo_spike.observe_verify_ctx(1, 14, 28.0, ctx); // first clean sample after spike
        let t_idx = tree_ctx_bucket(ctx);
        assert_eq!(
            solo_spike.tree_ctx_buckets[t_idx].obs_count[8], 2,
            "clamped solo spike + clean follow-up must not reset sibling width T=8 in TreeCtxBucket"
        );
        assert_eq!(
            solo_spike.tree_ctx_buckets[t_idx].obs_count[14], 4,
            "clamped solo spike + clean follow-up must increment obs_count instead of resetting"
        );

        // 8. Post-spike clean sample on `WaveCtxBucket` (2x 50ms -> 190ms clamped to
        //    159.25ms, lifting obs_ema to 86.42ms -> next normal 50ms looks like -42%
        //    vs obs_ema, but 0% vs clean shift_ref_ms): must NOT erase sibling T=8!
        let mut recovery_model = WaveCostModel::with_moe_cuda(256, 8);
        for _ in 0..2 {
            recovery_model.observe_verify_ctx(4, 8, 40.0, ctx);
            recovery_model.observe_verify_ctx(4, 16, 50.0, ctx);
        }
        recovery_model.observe_verify_ctx(4, 16, 190.0, ctx);
        recovery_model.observe_verify_ctx(4, 16, 50.0, ctx);
        assert!(
            recovery_model.wave_ctx_buckets[w_idx].observed[4][8],
            "first clean sample after a clamped spike must not wipe sibling width T=8"
        );
        assert!(
            (recovery_model.verify_cost_for_ctx(4, 8, ctx) - 40.0).abs() < 1e-6,
            "sibling width T=8 EMA must remain 40.0ms after post-spike clean recovery, got {:.2}ms",
            recovery_model.verify_cost_for_ctx(4, 8, ctx)
        );

        // 9. Narrow-width clamped spike + clean follow-up (T=8: 4x 50ms -> 150ms
        //    clamped to 125ms lifting obs_ema to 65ms -> clean 50ms leaves obs_ema
        //    at 62.5ms > wider T=16 at 60ms): stale-inversion check uses clean
        //    `shift_ref_ms` (50ms < 60ms), so wider T=16 survives intact!
        let mut narrow_spike = WaveCostModel::with_moe_cuda(256, 8);
        for _ in 0..4 {
            narrow_spike.observe_verify_ctx(4, 8, 50.0, ctx);
            narrow_spike.observe_verify_ctx(4, 16, 60.0, ctx);
        }
        narrow_spike.observe_verify_ctx(4, 8, 150.0, ctx); // 3x -> clamped to 125ms
        narrow_spike.observe_verify_ctx(4, 8, 50.0, ctx); // 1st clean recovery (obs_ema still > 60ms)
        narrow_spike.observe_verify_ctx(4, 8, 50.0, ctx); // 2nd clean recovery (obs_ema still > 60ms)
        assert!(
            narrow_spike.wave_ctx_buckets[w_idx].observed[4][16],
            "narrow-width clamped spike + clean follow-ups must not invalidate wider T=16"
        );
        assert_eq!(
            narrow_spike.wave_ctx_buckets[w_idx].obs_count[4][16], 4,
            "wider width T=16 obs_count must remain 4"
        );
        assert!(
            (narrow_spike.wave_ctx_buckets[w_idx].obs_ema_ms[4][16] - 60.0).abs() < 1e-6,
            "wider width T=16 obs_ema_ms must remain 60.0ms, got {:.2}ms",
            narrow_spike.wave_ctx_buckets[w_idx].obs_ema_ms[4][16]
        );

        // 10. A clamped-only first sample at wider T=16 (`shift_ref_ms == 0`) can
        //     still be evicted by two consecutive clean narrower samples at T=12
        //     that exceed its provisional EMA.
        let mut clamped_wider = WaveCostModel::with_moe_cuda(256, 8);
        for _ in 0..4 {
            clamped_wider.observe_verify_ctx(4, 8, 50.0, ctx);
        }
        clamped_wider.observe_verify_ctx(4, 16, 200.0, ctx); // clamped-only wider sample (~159ms)
        assert!(clamped_wider.wave_ctx_buckets[w_idx].observed[4][16]);
        assert_eq!(
            clamped_wider.wave_ctx_buckets[w_idx].shift_ref_ms[4][16],
            0.0
        );
        clamped_wider.observe_verify_ctx(4, 12, 165.0, ctx); // clean narrower > provisional T=16
        clamped_wider.observe_verify_ctx(4, 12, 165.0, ctx); // 2nd clean inversion -> evict T=16
        assert!(
            !clamped_wider.wave_ctx_buckets[w_idx].observed[4][16],
            "two clean narrower waves above a clamped-only wider cell must evict T=16"
        );

        // 11. Clamped first sample must NOT satisfy the `>= 2` clean-sample gate
        //     for wave-row shift resets: [200ms (clamped), 120ms (1st clean),
        //     165ms (+37.5% vs single clean)] must preserve sibling width T=8!
        let mut clamped_first = WaveCostModel::with_moe_cuda(256, 8);
        for _ in 0..4 {
            clamped_first.observe_verify_ctx(4, 8, 50.0, ctx);
        }
        clamped_first.observe_verify_ctx(4, 16, 200.0, ctx); // clamped (~159ms), shift_ref_count=0
        clamped_first.observe_verify_ctx(4, 16, 120.0, ctx); // 1st clean, shift_ref_count=1
        clamped_first.observe_verify_ctx(4, 16, 165.0, ctx); // 2nd clean, must not reset siblings
        assert!(
            clamped_first.wave_ctx_buckets[w_idx].observed[4][8],
            "clamped first sample must not let a single clean sample trigger a sibling-wiping reset"
        );
        assert_eq!(
            clamped_first.wave_ctx_buckets[w_idx].shift_ref_count[4][16],
            2
        );
    }

    #[test]
    fn skip_next_propose_timing_ignores_checkpoint_carryover_without_leaking_timer() {
        let mut model = WaveCostModel::with_moe_cuda(256, 8);
        let initial = model.propose_cost(4);
        let t0 = Instant::now();

        // Commit queued async checkpoint -> next lazy propose eval carries over
        // checkpoint drain (40ms), must be skipped while clearing `pending_propose`.
        model.mark_skip_next_propose_timing();
        model.start_propose_wave(4, t0);
        model.complete_propose_wave(t0 + Duration::from_millis(40));
        assert_eq!(model.propose_cost(4), initial);
        assert!(model.pending_propose.is_none());
        assert!(!model.skip_next_propose_timing);

        // A second `complete_propose_wave` is a no-op (timer was cleared).
        model.complete_propose_wave(t0 + Duration::from_millis(12));
        assert_eq!(model.propose_cost(4), initial);

        // Next wave's normal proposal (10ms) IS recorded cleanly.
        model.start_propose_wave(4, t0);
        model.complete_propose_wave(t0 + Duration::from_millis(10));
        assert!(model.propose_cost(4) > initial);

        // Direct `observe_propose` also honors one-shot `skip_next_propose_timing`.
        let after_normal = model.propose_cost(4);
        model.mark_skip_next_propose_timing();
        model.observe_propose(4, 20.0);
        assert_eq!(model.propose_cost(4), after_normal);
        assert!(!model.skip_next_propose_timing);

        // If a wave skips proposing (e.g. AR or All-SAM), `start_verify_wave_ctx`
        // clears the flag so it never bleeds into the wave after next.
        model.mark_skip_next_propose_timing();
        model.start_verify_wave_ctx(4, 4, 1024, t0);
        assert!(!model.skip_next_propose_timing);
    }

    #[test]
    fn ar_skip_recovery_relaxes_elevated_propose_ms_and_breaks_lock_in() {
        let mut model = WaveCostModel::with_moe_cuda(256, 8);
        let prior = prior_propose_ms_for_backend(4, true); // 8.4 ms
        // Simulate artificially elevated `propose_ms[4]` above break-even.
        model.propose_ms[4] = 45.0;
        let moderate = [0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25];
        let wave: Vec<_> = (0..4).map(|_| lane(moderate, 7, true)).collect();

        assert_eq!(
            model.select_wave_rows(&wave),
            vec![1, 1, 1, 1],
            "elevated propose_ms=45ms should initially trigger [1; 4] AR skip"
        );

        // Repeating AR skips decays `propose_ms[4]` toward `prior` every AR_RECOVERY_STREAK
        // cycles until speculation automatically recovers!
        let mut recovered = false;
        for _ in 0..(super::super::AR_RECOVERY_STREAK * 4) {
            model.note_ar_skip_wave(4);
            let rows = model.select_wave_rows(&wave);
            if rows.iter().any(|&r| r >= 2) {
                recovered = true;
                break;
            }
        }
        assert!(
            recovered,
            "AR skip recovery must relax elevated propose_ms ({:.2}ms -> prior {:.2}ms) and resume speculation",
            model.propose_cost(4),
            prior
        );
        assert!(model.propose_cost(4) >= prior);

        // Must never inflate a fast `propose_ms` that is already below `prior`.
        model.propose_ms[4] = 3.0;
        for _ in 0..(super::super::AR_RECOVERY_STREAK * 2) {
            model.note_ar_skip_wave(4);
        }
        assert_eq!(model.propose_cost(4), 3.0);
    }

    #[test]
    fn ar_floor_requires_at_least_three_ar_observations_before_disabling() {
        let mut model = WaveCostModel::with_moe_cuda(256, 8);
        let ctx = 40_000;
        let moderate = [0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30];
        let wave: Vec<_> = (0..4).map(|_| lane(moderate, 7, true)).collect();

        // Observe wide widths cleanly (T=12: 70ms, T=16: 90ms).
        for _ in 0..4 {
            model.observe_verify_ctx(4, 12, 70.0, ctx);
            model.observe_verify_ctx(4, 16, 90.0, ctx);
        }

        // Inject 1 fast noisy AR observation (T=4: 22ms) -> obs_count == 1 < 3,
        // so `ar_floor` stays active and does NOT collapse the wave to [1; 4]!
        model.observe_verify_ctx(4, 4, 22.0, ctx);
        let ar_after_1 = model.effective_verify_cost_for_ctx(4, 4, ctx);
        let rows_after_1 = model.select_wave_rows_for_ctx(&wave, ctx);
        assert!(
            ar_after_1 > 35.0,
            "1 fast AR sample must keep ar_floor active: got ar={ar_after_1:.2}ms"
        );
        assert!(
            rows_after_1.iter().all(|&r| r >= 2),
            "1 fast AR sample must not collapse wave to [1; 4], got {rows_after_1:?}"
        );

        // 2 fast AR samples: `ar_floor` still keeps OLS slope bounded (obs_count == 2 < 3).
        model.observe_verify_ctx(4, 4, 22.0, ctx);
        let ar_after_2 = model.effective_verify_cost_for_ctx(4, 4, ctx);
        assert!(
            ar_after_2 > 28.0,
            "2 fast AR samples must still blend with ar_floor-bounded line: got {ar_after_2:.2}ms"
        );

        // 3rd genuine AR observation (`obs_count == 3 >= MIN_AR_OBS_FOR_UNANCHORED_SLOPE`)
        // disables `ar_floor` cleanly and trusts the measured 22ms AR baseline.
        model.observe_verify_ctx(4, 4, 22.0, ctx);
        let ar_after_3 = model.effective_verify_cost_for_ctx(4, 4, ctx);
        assert!(
            (ar_after_3 - 22.0).abs() < 1.0,
            "3+ AR observations must disable ar_floor and track true AR 22ms, got {ar_after_3:.2}ms"
        );
    }

    #[test]
    fn mixed_wave_sunk_selection_avoids_double_charging_propose_cost() {
        let model = WaveCostModel::with_moe_cuda(256, 8);
        let hot = [0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82];
        let borderline = [0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05];
        let wave = vec![lane(hot, 7, true), lane(borderline, 7, true)];

        // Pre-propose (`sunk = false`) decides the wave should draft (not [1, 1]),
        // because lane 0 is hot.
        let pre = model.select_wave_rows(&wave);
        assert!(
            pre.iter().any(|&r| r >= 2),
            "pre-propose gate should not skip wave with hot lane 0: {pre:?}"
        );

        // Once `propose_with_batched` has executed, sunk-cost selection never drops
        // below `pre` and keeps at least as many total rows (no double-charging propose_ms).
        let sunk = model.select_wave_rows_sunk(&wave);
        assert!(
            sunk.iter().sum::<usize>() >= pre.iter().sum::<usize>(),
            "sunk selection ({sunk:?}) must never keep fewer rows than pre-propose ({pre:?})"
        );

        // With slightly higher propose_ms (still passing pre-propose due to hot lane 0),
        // sunk selection strictly improves borderline lane 1 vs reusing `pre_rows`.
        let mut higher_prop = WaveCostModel::with_moe_cuda(256, 8);
        higher_prop.propose_ms[2] = 18.0;
        let pre2 = higher_prop.select_wave_rows(&wave);
        let sunk2 = higher_prop.select_wave_rows_sunk(&wave);
        assert!(pre2[0] >= 2, "hot lane keeps wave active: {pre2:?}");
        assert!(
            sunk2.iter().sum::<usize>() >= pre2.iter().sum::<usize>(),
            "sunk selection ({sunk2:?}) avoids double-charging propose_ms vs pre ({pre2:?})"
        );
    }
}
