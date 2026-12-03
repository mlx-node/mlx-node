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

pub(super) const MAX_LANES: usize = super::super::super::LANES;
pub(super) const MAX_ROWS_PER_LANE: usize = DRAFT_VERIFY_ROWS;
pub(super) const MAX_WAVE_ROWS: usize = super::super::VERIFY_LANE_MAX_TOTAL_ROWS;

/// Qwen3.8-Flash-Next MoE routing geometry (512 routed experts, top-10/token).
const MOE_NUM_EXPERTS: f64 = 512.0;
const MOE_TOP_K: f64 = 10.0;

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

/// Online EMA update weight (`alpha = 0.15`).
const EMA_ALPHA: f64 = 0.15;
/// Bounds for cross-width host-load propagation relative to each entry's cold
/// prior (`base_prior(L, T)`): downward floor (`0.20`) lets fast Metal engines
/// scale all unvisited widths down proportionally without freezing wide widths
/// above narrow observed widths, while upward cap (`1.35`) bounds transient
/// host-contention spikes without inflating the unvisited AR baseline arbitrarily.
const PROPAGATE_MIN_RATIO: f64 = 0.20;
const PROPAGATE_MAX_RATIO: f64 = 1.35;
/// Default solo-tree marginal-cost ratio (`slope / base ≈ 0.073`), matching
/// `TreeCostModel::QWEN4_MOE_DEFAULT` (`3.5 / 48.0`) until two distinct widths
/// `>= 4` apart have been directly observed on lane 1.
const DEFAULT_TREE_SLOPE_RATIO: f64 =
    crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_MOE_DEFAULT.slope_ms
        / crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_MOE_DEFAULT.base_ms;
/// Minimum span (`max_t - min_t`) between observed lane-1 verify widths before
/// fitting a live slope for `TreeCostModel`.
const MIN_TREE_SLOPE_SPAN: usize = 4;
/// Sanity bounds for wall-clock EMA samples (rejects clock glitches / stalls).
const MIN_SAMPLE_MS: f64 = 0.05;
const MAX_SAMPLE_MS: f64 = 60_000.0;

/// Expected number of unique routed experts touched by `total_rows` tokens
/// under uniform top-10 routing over 512 experts.
pub(super) fn expected_unique_experts(total_rows: usize) -> f64 {
    if total_rows == 0 {
        return 0.0;
    }
    let p_miss = (MOE_NUM_EXPERTS - MOE_TOP_K) / MOE_NUM_EXPERTS;
    MOE_NUM_EXPERTS * (1.0 - p_miss.powi(total_rows as i32))
}

/// Cold-start analytical verify cost estimate (ms) for `lanes` concurrent lanes
/// and `total_rows` total verified tokens.
pub(super) fn prior_verify_ms(lanes: usize, total_rows: usize) -> f64 {
    if total_rows == 0 || lanes == 0 {
        return 0.0;
    }
    let extra_lanes = lanes.saturating_sub(1).min(MAX_LANES - 1) as f64;
    let fixed = C_FIXED_MS + C_LANE_MS * (lanes as f64) + C_EXTRA_LANE_FIXED_MS * extra_lanes;
    let slope = (C_EXPERT_MS - C_EXTRA_LANE_EXPERT_DISCOUNT_MS * extra_lanes).max(0.2);
    fixed + slope * expected_unique_experts(total_rows)
}

/// Cold-start proposal cost estimate (ms) for `lanes` batched DFlash2 lanes.
pub(super) fn prior_propose_ms(lanes: usize) -> f64 {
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
pub(super) struct WaveLaneSpec<'a> {
    pub(super) kept: [f64; DRAFT_VERIFY_ROWS - 1],
    pub(super) confidence: Option<&'a [f32]>,
    /// Maximum draft tokens (`0..=DRAFT_VERIFY_ROWS - 1`); max verify rows is `cap + 1`.
    pub(super) cap: usize,
    /// `true` for adaptive depth (`mtp_adaptive_depth`); `false` pins this lane
    /// at its fixed `cap + 1` rows.
    pub(super) adaptive: bool,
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
pub(super) struct WaveCostModel {
    /// `verify_ms[L][T]` for `L in 1..=MAX_LANES`, `T in 1..=MAX_WAVE_ROWS`.
    verify_ms: [[f64; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Whether `(L, T)` has ever been directly observed (`false` = unvisited,
    /// tracks bounded multiplicative load scaling; `true` = keeps its own EMA).
    observed: [[bool; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
    /// Prior-free per-width EMA (ms) for solo Metal verify trees (`L = 1`,
    /// `T in 1..=MAX_WAVE_ROWS`), avoiding bias from the steep 1D `VERIFY_COST`
    /// cold prior when calibrating `TreeCostModel`.
    lane1_ema_ms: [f64; MAX_WAVE_ROWS + 1],
    /// Direct verify observation counts at `(L = 1, T)`.
    lane1_obs_count: [u32; MAX_WAVE_ROWS + 1],
    /// `propose_ms[L]` for `L in 1..=MAX_LANES`.
    propose_ms: [f64; MAX_LANES + 1],
    /// Prior-free proposal EMA (ms) and count for solo Metal trees (`L = 1`).
    lane1_propose_ema_ms: f64,
    lane1_propose_count: u32,
    pending_verify: Option<PendingVerifyWave>,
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

    pub(super) fn new() -> Self {
        let mut verify_ms = [[0.0f64; MAX_WAVE_ROWS + 1]; MAX_LANES + 1];
        let mut propose_ms = [0.0f64; MAX_LANES + 1];
        for l in 1..=MAX_LANES {
            propose_ms[l] = prior_propose_ms(l);
            let max_t = Self::max_rows_for_lanes(l);
            for t in 1..=max_t {
                verify_ms[l][t] = if l == 1 && t <= DRAFT_VERIFY_ROWS {
                    VERIFY_COST[t]
                } else {
                    prior_verify_ms(l, t)
                };
            }
        }
        Self {
            verify_ms,
            observed: [[false; MAX_WAVE_ROWS + 1]; MAX_LANES + 1],
            lane1_ema_ms: [0.0; MAX_WAVE_ROWS + 1],
            lane1_obs_count: [0; MAX_WAVE_ROWS + 1],
            propose_ms,
            lane1_propose_ema_ms: 0.0,
            lane1_propose_count: 0,
            pending_verify: None,
        }
    }

    fn fit_tree_cost_model(&self) -> crate::models::qwen3_5::verify_tree::TreeCostModel {
        let p1 = if self.lane1_propose_count > 0 {
            self.lane1_propose_ema_ms
        } else {
            self.propose_ms[1]
        };

        let mut min_t = usize::MAX;
        let mut max_t = 0usize;
        let mut w_sum = 0.0f64;
        let mut wt_sum = 0.0f64;
        let mut wv_sum = 0.0f64;
        for t in 1..=MAX_WAVE_ROWS {
            let count = self.lane1_obs_count[t];
            if count == 0 {
                continue;
            }
            min_t = min_t.min(t);
            max_t = max_t.max(t);
            let w = f64::from(count.min(8));
            w_sum += w;
            wt_sum += w * (t as f64);
            wv_sum += w * self.lane1_ema_ms[t];
        }

        let (base, slope) = if w_sum == 0.0 {
            // Cold start: anchor scale to `verify_ms[1][1] + propose_ms[1]` with
            // the calibrated `QWEN4_MOE_DEFAULT` slope/base ratio (~0.073).
            let total_1 = self.verify_ms[1][1] + p1;
            let base = (total_1 / (1.0 + DEFAULT_TREE_SLOPE_RATIO)).max(1.0);
            let slope = (base * DEFAULT_TREE_SLOPE_RATIO).max(0.05);
            (base, slope)
        } else {
            let t_bar = wt_sum / w_sum;
            let v_bar = wv_sum / w_sum;
            let total_bar = v_bar + p1;
            let prior_base = (total_bar / (1.0 + DEFAULT_TREE_SLOPE_RATIO * t_bar)).max(1.0);
            let prior_slope = (prior_base * DEFAULT_TREE_SLOPE_RATIO).max(0.05);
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
                    let count = self.lane1_obs_count[t];
                    if count == 0 {
                        continue;
                    }
                    let w = f64::from(count.min(8));
                    let dt = (t as f64) - t_bar;
                    let dv = self.lane1_ema_ms[t] - v_bar;
                    s_tt += w * dt * dt;
                    s_tv += w * dt * dv;
                }
                let fitted_slope = if s_tt > 0.0 { s_tv / s_tt } else { prior_slope };
                let min_slope = (prior_base * 0.01).max(0.05);
                let clamped_fitted = fitted_slope.clamp(min_slope, total_bar.max(1.0));
                let min_end_count = self.lane1_obs_count[min_t].min(self.lane1_obs_count[max_t]);
                let fit_weight = f64::from(min_end_count.min(2)) / 2.0;
                let slope =
                    (fit_weight * clamped_fitted + (1.0 - fit_weight) * prior_slope).max(0.05);
                let base = (total_bar - slope * t_bar).max(1.0);
                (base, slope)
            }
        };

        crate::models::qwen3_5::verify_tree::TreeCostModel {
            base_ms: base,
            slope_ms: slope,
            min_nodes: crate::models::qwen3_5::verify_tree::TreeCostModel::QWEN4_MOE_DEFAULT
                .min_nodes,
            bucketed: false,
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

    #[cfg(test)]
    pub(super) fn verify_cost(&self, lanes: usize, total_rows: usize) -> f64 {
        self.verify_ms
            .get(lanes)
            .and_then(|row| row.get(total_rows))
            .copied()
            .unwrap_or(0.0)
    }

    #[cfg(test)]
    pub(super) fn propose_cost(&self, lanes: usize) -> f64 {
        self.propose_ms.get(lanes).copied().unwrap_or(0.0)
    }

    /// Record an observed proposal wall time (ms) for an `L`-lane wave.
    pub(super) fn observe_propose(&mut self, lanes: usize, elapsed_ms: f64) {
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

    /// Cold prior for `(lanes, total_rows)` (`VERIFY_COST[T]` at `L = 1`).
    fn base_prior(lanes: usize, total_rows: usize) -> f64 {
        if lanes == 1 && total_rows <= DRAFT_VERIFY_ROWS {
            VERIFY_COST[total_rows]
        } else {
            prior_verify_ms(lanes, total_rows)
        }
    }

    /// Record an observed verify wall time (ms) for `(lanes, total_rows)` with
    /// EMA (`alpha = 0.15`), propagate a bounded host-load ratio (`[0.20, 1.35]`
    /// relative to `base_prior`) to unvisited entries in the same row `L`
    /// (without overwriting previously measured widths), and enforce monotonic
    /// `verify_ms[L][T] >= verify_ms[L][T - 1]`.
    pub(super) fn observe_verify(&mut self, lanes: usize, total_rows: usize, elapsed_ms: f64) {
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
        let row = &mut self.verify_ms[lanes];
        let obs = &mut self.observed[lanes];
        let before = row[total_rows];
        let updated = (1.0 - EMA_ALPHA) * before + EMA_ALPHA * elapsed_ms;
        let prior_obs = Self::base_prior(lanes, total_rows);
        let load_ratio = if prior_obs > MIN_SAMPLE_MS {
            (updated / prior_obs).clamp(PROPAGATE_MIN_RATIO, PROPAGATE_MAX_RATIO)
        } else {
            1.0
        };
        row[total_rows] = updated;
        obs[total_rows] = true;
        for t in 1..=max_rows {
            if t == total_rows || obs[t] {
                continue;
            }
            row[t] = (Self::base_prior(lanes, t) * load_ratio).clamp(MIN_SAMPLE_MS, MAX_SAMPLE_MS);
        }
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
        if lanes == 1 {
            let count = self.lane1_obs_count[total_rows];
            let alpha = (1.0 / f64::from(count.saturating_add(1))).max(EMA_ALPHA);
            self.lane1_ema_ms[total_rows] = if count == 0 {
                elapsed_ms
            } else {
                (1.0 - alpha) * self.lane1_ema_ms[total_rows] + alpha * elapsed_ms
            };
            self.lane1_obs_count[total_rows] = count.saturating_add(1);
        }
    }

    /// Record the start of an actual executed verify wave (`verify_mtp`) with
    /// its true lane count (including anchor-only peers) and total verified rows.
    pub(super) fn start_verify_wave(
        &mut self,
        actual_lanes: usize,
        actual_total_rows: usize,
        now: Instant,
    ) {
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

    /// Clear any pending verify timer (e.g. on fallback or reset).
    pub(super) fn clear_pending_verify(&mut self) {
        self.pending_verify = None;
    }

    /// Complete the in-flight verify wave at the `commit_mtp` host boundary and
    /// fold its elapsed wall time into `verify_ms[actual_lanes][actual_total_rows]`,
    /// independent of how many lanes committed `keep > 0` taps.
    pub(super) fn complete_verify_wave(&mut self, now: Instant) {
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
    /// `1..=cap_i + 1`, capped at [`DRAFT_VERIFY_ROWS`]).
    ///
    /// - For `L == 1`, delegates to the exact single-lane rule (`VERIFY_COST` /
    ///   `PROPOSE_COST`) so 1L tests remain bit-identical and deterministic.
    /// - For `L >= 2`, allocates ragged draft lengths jointly across adaptive
    ///   lanes against `verify_ms[L][T]` and `propose_ms[L]`, holding any
    ///   fixed-depth (`adaptive == false`) lanes pinned at `cap_i + 1` rows.
    pub(super) fn select_wave_rows(&self, lanes: &[WaveLaneSpec<'_>]) -> Vec<usize> {
        let n = lanes.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 || n > MAX_LANES {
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
                        PROPOSE_COST,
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

        let propose_ms = self.propose_ms[n];

        // Pure adaptive wave: invoke the shared engine optimizer directly.
        if lanes.iter().all(|spec| spec.adaptive) {
            let cond_refs: Vec<&[f32]> = per_lane_cond.iter().map(Vec::as_slice).collect();
            let costs: Vec<Option<f64>> = self.verify_ms[n][..=max_t]
                .iter()
                .map(|&cost| (cost > 0.0).then_some(cost))
                .collect();
            let ar_ms = self.verify_ms[n][n];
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
        let base_verify = self.verify_ms[n][queries];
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
            let verify_ms = self.verify_ms[n][queries];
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
    use std::time::Duration;

    #[test]
    fn coupon_collector_prior_is_strictly_monotonic_and_anchored_to_1l() {
        let model = WaveCostModel::new();

        // Expected unique experts starts at 10 (T=1), grows strictly with diminishing
        // marginal slope (concave coupon collector), and stays below 512.
        let mut prev_e = 0.0;
        let mut prev_delta = f64::INFINITY;
        for t in 1..=MAX_WAVE_ROWS {
            let e = expected_unique_experts(t);
            let delta = e - prev_e;
            assert!(e > prev_e && e < MOE_NUM_EXPERTS, "t={t}: e={e}");
            assert!(
                delta < prev_delta,
                "coupon collector must be strictly concave at t={t}: {delta} >= {prev_delta}"
            );
            prev_e = e;
            prev_delta = delta;
        }
        assert!((expected_unique_experts(1) - 10.0).abs() < 1e-9);

        // Analytical L=1 prior closely tracks measured VERIFY_COST[1..=4].
        for (t, &measured) in VERIFY_COST.iter().enumerate().skip(1) {
            let prior = prior_verify_ms(1, t);
            assert!(
                (prior - measured).abs() < 1.0,
                "L=1 T={t}: prior {prior:.3} ms diverged from measured {measured:.3} ms"
            );
            assert_eq!(model.verify_cost(1, t), measured);
        }

        // Monotonic in T for every L in 1..=4, and steeper total cost at L=4 than L=1.
        for l in 1..=MAX_LANES {
            for t in 2..=(l * MAX_ROWS_PER_LANE).min(MAX_WAVE_ROWS) {
                assert!(
                    model.verify_cost(l, t) > model.verify_cost(l, t - 1),
                    "L={l} T={t}: verify cost must strictly increase"
                );
            }
            if l > 1 {
                assert!(
                    model.propose_cost(l) > model.propose_cost(l - 1),
                    "propose cost must increase gently with L"
                );
                assert!(
                    model.verify_cost(l, l) > model.verify_cost(l - 1, l - 1),
                    "AR baseline must increase with L"
                );
            }
        }
    }

    #[test]
    fn online_ema_updates_and_enforces_monotonicity_both_directions() {
        let mut model = WaveCostModel::new();
        let l = 4;
        let max_t = (l * MAX_ROWS_PER_LANE).min(MAX_WAVE_ROWS);

        // 1. Upward shock at T=8 pushes T=9..=16 up to maintain verify_ms[4][T] >= verify_ms[4][T-1].
        let before_8 = model.verify_cost(l, 8);
        model.observe_verify(l, 8, 500.0);
        let after_8 = model.verify_cost(l, 8);
        let expected_8 = (1.0 - EMA_ALPHA) * before_8 + EMA_ALPHA * 500.0;
        assert!((after_8 - expected_8).abs() < 1e-9);
        for t in 2..=max_t {
            assert!(
                model.verify_cost(l, t) >= model.verify_cost(l, t - 1),
                "upward EMA must keep monotonic at T={t}: {} < {}",
                model.verify_cost(l, t),
                model.verify_cost(l, t - 1)
            );
        }
        assert!(model.verify_cost(l, 9) >= after_8);

        // 2. Downward shock at T=12 pulls T=1..=11 down to keep verify_ms[4][T] <= verify_ms[4][12].
        let mut model2 = WaveCostModel::new();
        for _ in 0..10 {
            model2.observe_verify(l, 12, 20.0);
        }
        for t in 2..=max_t {
            assert!(
                model2.verify_cost(l, t) >= model2.verify_cost(l, t - 1),
                "downward EMA must keep monotonic at T={t}: {} < {}",
                model2.verify_cost(l, t),
                model2.verify_cost(l, t - 1)
            );
        }

        // 3. Propose EMA + verify timer boundaries (anchor-only peers & zero-keep commits).
        let before_prop = model2.propose_cost(4);
        model2.observe_propose(4, 10.0);
        assert!(
            (model2.propose_cost(4) - ((1.0 - EMA_ALPHA) * before_prop + EMA_ALPHA * 10.0)).abs()
                < 1e-9
        );

        // Anchor-only peer: 2 drafting lanes (4+4 rows) + 1 anchor-only peer (1 row)
        // execute as actual `(L=3, T=9)`. Must update `verify_ms[3][9]`, leaving
        // `verify_ms[2][8]` untouched.
        let before_2_8 = model2.verify_cost(2, 8);
        let before_3_9 = model2.verify_cost(3, 9);
        let t0 = Instant::now();
        model2.start_verify_wave(3, 9, t0);
        model2.complete_verify_wave(t0 + Duration::from_millis(90));
        let expected_3_9 = (1.0 - EMA_ALPHA) * before_3_9 + EMA_ALPHA * 90.0;
        assert!((model2.verify_cost(3, 9) - expected_3_9).abs() < 1e-9);
        assert_eq!(model2.verify_cost(2, 8), before_2_8);

        // Zero-keep commit (`keep == 0` on all lanes -> no draft taps recorded) still
        // completes and records the executed verify cost accurately; a second
        // `complete_verify_wave` with no active wave is a no-op.
        let before_2_6 = model2.verify_cost(2, 6);
        model2.start_verify_wave(2, 6, t0);
        model2.complete_verify_wave(t0 + Duration::from_millis(80));
        let after_2_6 = model2.verify_cost(2, 6);
        let expected_2_6 = (1.0 - EMA_ALPHA) * before_2_6 + EMA_ALPHA * 80.0;
        assert!((after_2_6 - expected_2_6).abs() < 1e-9);
        model2.complete_verify_wave(t0 + Duration::from_millis(200));
        assert_eq!(model2.verify_cost(2, 6), after_2_6);

        // Invalid samples are ignored.
        let snap = model2.verify_cost(2, 6);
        model2.observe_verify(2, 6, f64::NAN);
        model2.observe_verify(2, 6, -5.0);
        model2.observe_verify(0, 1, 10.0);
        assert_eq!(model2.verify_cost(2, 6), snap);
    }

    #[test]
    fn mixed_wave_scores_fixed_lane_using_observed_acceptance_not_stale_prior() {
        use super::super::{DraftRecord, KEPT_PRIOR};

        let model = WaveCostModel::new();
        let adaptive_40 = [0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        // Baseline with a fresh (unobserved) fixed 4-row lane carrying the optimistic
        // startup prior (`KEPT_PRIOR`, ~3.79 expected tokens/wave): adding a 40%
        // draft row on the adaptive peer dilutes wave tok/ms, so it selects `[4, 1]`.
        let stale_prior_wave = [
            WaveLaneSpec {
                kept: KEPT_PRIOR,
                confidence: None,
                cap: 3,
                adaptive: false,
            },
            WaveLaneSpec {
                kept: adaptive_40,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
        ];
        assert_eq!(
            model.select_wave_rows(&stale_prior_wave),
            vec![4, 1],
            "under optimistic prior on fixed lane, 40% adaptive draft dilutes wave rate"
        );

        // Now simulate the fixed 4-row lane repeatedly rejecting draft 0 (`keep = 1`
        // across 15 cycles) via zero-readback `offer_count` + `observe`: its tracked
        // `kept[0]` decays from 0.981 to ~0.144 while staying pinned at 4 rows.
        let mut fixed_record = DraftRecord::new();
        let mut history = vec![10u32, 11, 12];
        for cycle in 0..15u32 {
            let row = history.len();
            let anchor = 100 + cycle;
            fixed_record.offer_count(row, anchor, 3);
            // Verifier kept only the anchor (`keep = 1` -> draft 0 rejected).
            history.push(anchor);
            fixed_record.observe(&history, 200 + cycle);
        }
        assert!(
            fixed_record.kept()[0] < 0.20,
            "fixed lane draft-0 keep rate must decay after repeated rejections, got {:?}",
            fixed_record.kept()
        );

        // Scored against the fixed lane's observed rejection rate, the adaptive
        // lane's 40% draft now improves total wave tok/ms -> selects `[4, 2]`
        // while keeping the fixed lane pinned at 4 rows!
        let observed_wave = [
            WaveLaneSpec {
                kept: fixed_record.kept(),
                confidence: None,
                cap: 3,
                adaptive: false,
            },
            WaveLaneSpec {
                kept: adaptive_40,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
        ];
        assert_eq!(
            model.select_wave_rows(&observed_wave),
            vec![4, 2],
            "mixed wave must score fixed lane using observed acceptance record, selecting [4, 2]"
        );
    }

    #[test]
    fn joint_ragged_selection_allocates_rows_by_marginal_moe_efficiency() {
        let model = WaveCostModel::new();
        let hot = [0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82];
        let uncertain = [0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05];
        let dead = [0.15, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05];

        // 1. 2 hot + 2 uncertain lanes at L=4: picks [4, 4, 1, 1] instead of wasting 16 rows!
        let mixed_hot_uncertain = [
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: uncertain,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: uncertain,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
        ];
        assert_eq!(
            model.select_wave_rows(&mixed_hot_uncertain),
            vec![4, 4, 1, 1],
            "2 hot + 2 uncertain lanes at L=4 must pick [4, 4, 1, 1]"
        );

        // 2. 4 hot lanes at L=4: picks [4, 4, 4, 4].
        let all_hot = [
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
        ];
        assert_eq!(
            model.select_wave_rows(&all_hot),
            vec![4, 4, 4, 4],
            "4 hot lanes at L=4 must pick [4, 4, 4, 4]"
        );

        // 3. 4 dead lanes at L=4: drops to pure AR [1, 1, 1, 1].
        let all_dead = [
            WaveLaneSpec {
                kept: dead,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: dead,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: dead,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: dead,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
        ];
        assert_eq!(
            model.select_wave_rows(&all_dead),
            vec![1, 1, 1, 1],
            "4 uncertain lanes at L=4 must settle at AR [1, 1, 1, 1]"
        );

        // 4. Fixed-depth lane (`adaptive == false`) stays pinned at `cap + 1`
        //    while adaptive peers allocate raggedly around it and obey per-lane caps.
        let mixed_fixed = [
            WaveLaneSpec {
                kept: dead,
                confidence: None,
                cap: 3,
                adaptive: false,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 2,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: dead,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
        ];
        assert_eq!(
            model.select_wave_rows(&mixed_fixed),
            vec![4, 3, 1, 4],
            "fixed lane stays pinned at 4, capped hot lane at 3, dead adaptive at 1, uncapped hot at 4"
        );
    }

    #[test]
    fn host_contention_spike_scales_unvisited_ar_baseline_symmetrically() {
        let mut model = WaveCostModel::new();
        let base_ar = model.verify_cost(4, 4);
        let base_full = model.verify_cost(4, 16);
        // Anchored close to measured Wave 1+2 timings (L=4 T=4 ~50-55 ms, T=16 ~90-95 ms).
        assert!(
            (48.0..=56.0).contains(&base_ar),
            "L=4 AR baseline prior out of measured range: {base_ar:.2} ms"
        );
        assert!(
            (88.0..=98.0).contains(&base_full),
            "L=4 T=16 prior out of measured range: {base_full:.2} ms"
        );

        let hot = [0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82];
        let four_hot = [
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
        ];

        // 2x host-contention spike on (L=4, T=16) without ever visiting
        // (L=4, T=4): unvisited AR baseline absorbs the transient spike up to
        // `PROPAGATE_MAX_RATIO` (1.35x prior) so high-acceptance lanes stay
        // drafting and NEVER falsely collapse to 1-row [1, 1, 1, 1].
        let spiked_full = base_full * 2.0;
        let spiked_propose = model.propose_cost(4) * 2.0;
        for step in 0..25 {
            model.observe_verify(4, 16, spiked_full);
            model.observe_propose(4, spiked_propose);
            let chosen = model.select_wave_rows(&four_hot);
            assert!(
                chosen.iter().all(|&r| r >= 2) && chosen.iter().sum::<usize>() >= 12,
                "2x host contention at step {step} must NOT collapse 4 hot lanes to 1-row: got {chosen:?}"
            );
            assert!(
                model.verify_cost(4, 4) <= base_ar * PROPAGATE_MAX_RATIO + 1e-9,
                "unvisited AR baseline must stay bounded at <= 1.35x prior: got {:.2} vs {:.2}",
                model.verify_cost(4, 4),
                base_ar * PROPAGATE_MAX_RATIO
            );
        }
        assert!(
            (model.verify_cost(4, 4) - base_ar * PROPAGATE_MAX_RATIO).abs() < 1e-6,
            "unvisited AR baseline must saturate cleanly at 1.35x prior under 2x spike: got {:.2} vs {:.2}",
            model.verify_cost(4, 4),
            base_ar * PROPAGATE_MAX_RATIO
        );

        // Once host contention subsides back to 1x, both (L=4, T=16) and
        // unvisited (L=4, T=4) relax cleanly back to ~1.0x prior with zero undershoot.
        for _ in 0..30 {
            model.observe_verify(4, 16, base_full);
            model.observe_propose(4, prior_propose_ms(4));
        }
        assert!(
            (model.verify_cost(4, 4) - base_ar).abs() < 1.0,
            "AR baseline must recover cleanly to prior after contention ends: got {:.2} vs {:.2}",
            model.verify_cost(4, 4),
            base_ar
        );
        assert_eq!(model.select_wave_rows(&four_hot), vec![4, 4, 4, 4]);
    }

    #[test]
    fn sustained_wide_only_slowdown_bounds_ar_inflation_and_reduces_verify_width() {
        let mut model = WaveCostModel::new();
        let base_ar = model.verify_cost(4, 4);
        let moderate = [0.75; DRAFT_VERIFY_ROWS - 1];
        let four_moderate = [
            WaveLaneSpec {
                kept: moderate,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: moderate,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: moderate,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: moderate,
                confidence: None,
                cap: 3,
                adaptive: true,
            },
        ];

        // Baseline: under the cold prior, 4 lanes with 0.75 keep rates pick full 16 rows.
        assert_eq!(model.select_wave_rows(&four_moderate), vec![4, 4, 4, 4]);

        // Sustained wide-only slowdown (`160 ms` at L=4, T=16): unvisited
        // `verify_ms[4][4]` MUST NOT inflate past `1.35 * prior`, and the
        // selector MUST reduce total verify width below 16 rows instead of
        // staying stuck at slow 16-row verify!
        for _ in 0..25 {
            model.observe_verify(4, 16, 160.0);
        }
        assert!(
            model.verify_cost(4, 4) <= base_ar * PROPAGATE_MAX_RATIO + 1e-9,
            "wide-only 160ms slowdown must cap verify_ms[4][4] at <= 1.35x prior ({:.2} ms), got {:.2} ms",
            base_ar * PROPAGATE_MAX_RATIO,
            model.verify_cost(4, 4)
        );
        let chosen = model.select_wave_rows(&four_moderate);
        let total_rows: usize = chosen.iter().sum();
        assert!(
            total_rows < 16,
            "sustained 160ms wide-only slowdown on 0.75 keep-rate lanes must reduce width below 16, got {chosen:?}"
        );
    }

    #[test]
    fn m8_wave_cost_model_reaches_8_on_1l_16_on_2l_and_caps_4l_at_16() {
        let model = WaveCostModel::new();
        let hot = [0.98, 0.96, 0.95, 0.94, 0.92, 0.90, 0.88];

        // 1L reaches full M=8 (1 anchor + 7 proposals).
        let one_hot = [WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 7,
            adaptive: true,
        }];
        assert_eq!(model.select_wave_rows(&one_hot), vec![8]);

        // 2L reaches [8, 8] = 16 total rows.
        let two_hot = [
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
        ];
        assert_eq!(model.select_wave_rows(&two_hot), vec![8, 8]);

        // 4L adaptive with cap=7 caps total wave rows at MAX_WAVE_ROWS (16).
        let four_hot = [
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: hot,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
        ];
        let chosen_4l = model.select_wave_rows(&four_hot);
        assert_eq!(chosen_4l.iter().sum::<usize>(), MAX_WAVE_ROWS);
        assert_eq!(chosen_4l, vec![4, 4, 4, 4]);

        // 4L fixed with cap=7 fairly trims total wave rows to MAX_WAVE_ROWS (16).
        let four_fixed: Vec<WaveLaneSpec<'_>> = four_hot
            .into_iter()
            .map(|s| WaveLaneSpec {
                adaptive: false,
                ..s
            })
            .collect();
        let fixed_4l = model.select_wave_rows(&four_fixed);
        assert_eq!(fixed_4l.iter().sum::<usize>(), MAX_WAVE_ROWS);
        assert_eq!(fixed_4l, vec![4, 4, 4, 4]);
    }

    #[test]
    fn fast_metal_narrow_observations_do_not_inflate_tree_slope_or_lock_at_t2() {
        // Geometric chain of expected per-node acceptances at q = 0.80 (`T in 1..=16`).
        let mut estimates = [0.0f32; MAX_WAVE_ROWS];
        let mut prob = 1.0f32;
        for slot in &mut estimates {
            *slot = prob;
            prob *= 0.80;
        }

        // 1. Cold start must already produce a realistic slope/base ratio (~0.073)
        //    and select T* >= 8 on q = 0.80.
        let mut model = WaveCostModel::new();
        let cold_tree = model.fit_tree_cost_model();
        assert!(
            (cold_tree.slope_ms / cold_tree.base_ms - DEFAULT_TREE_SLOPE_RATIO).abs() < 1e-6,
            "cold tree_cost_model slope/base drifted: {cold_tree:?}"
        );
        assert!(
            cold_tree.choose_tree_size(&estimates) >= 8,
            "cold tree_cost_model must pick T* >= 8 on q=0.80, got {} ({cold_tree:?})",
            cold_tree.choose_tree_size(&estimates)
        );

        // 2. Fast Metal observations at narrow widths (`verify_ms = 12..18 ms`,
        //    `propose_ms = 2.5 ms` at T = 2, 3, 4): unvisited widths must scale
        //    proportionally without freezing verify_ms[1][8] at 0.75 * prior, and
        //    tree_cost_model must NOT inflate slope/base or lock at T* = 2.
        for _ in 0..25 {
            model.observe_propose(1, 2.5);
            model.observe_verify(1, 2, 12.0);
            model.observe_verify(1, 3, 15.0);
            model.observe_verify(1, 4, 18.0);
        }
        assert!(
            model.verify_cost(1, 8) < VERIFY_COST[8] * 0.60,
            "unvisited verify_ms[1][8] must scale down proportionally with fast Metal, got {:.2} vs cold {:.2}",
            model.verify_cost(1, 8),
            VERIFY_COST[8]
        );
        let narrow_tree = model.fit_tree_cost_model();
        let narrow_ratio = narrow_tree.slope_ms / narrow_tree.base_ms;
        assert!(
            narrow_ratio <= DEFAULT_TREE_SLOPE_RATIO + 1e-6,
            "narrow fast Metal observations must NOT inflate slope/base: got {narrow_ratio:.4} ({narrow_tree:?})"
        );
        let chosen_narrow = narrow_tree.choose_tree_size(&estimates);
        assert!(
            chosen_narrow >= 8,
            "narrow fast Metal observations must pick T* >= 8 on q=0.80 (never locked at T*=2), got {chosen_narrow} ({narrow_tree:?})"
        );

        // 3. Extreme fast T = 2 only (`9.0 ms`, `propose = 2.5 ms`) — the exact
        //    slope-runaway repro that previously produced slope/base = 0.823 -> T* = 2.
        let mut fast_t2 = WaveCostModel::new();
        for _ in 0..30 {
            fast_t2.observe_propose(1, 2.5);
            fast_t2.observe_verify(1, 2, 9.0);
        }
        assert!(
            fast_t2.verify_cost(1, 1) < fast_t2.verify_cost(1, 2),
            "unvisited verify_ms[1][1] must scale cleanly below observed T=2: {:.2} vs {:.2}",
            fast_t2.verify_cost(1, 1),
            fast_t2.verify_cost(1, 2)
        );
        assert!(
            fast_t2.verify_cost(1, 8) < VERIFY_COST[8] * 0.45,
            "unvisited verify_ms[1][8] must scale down proportionally: got {:.2}",
            fast_t2.verify_cost(1, 8)
        );
        let fast_t2_tree = fast_t2.fit_tree_cost_model();
        assert!(
            fast_t2_tree.choose_tree_size(&estimates) >= 8,
            "fast T=2-only observations must still pick T* >= 8 on q=0.80, got {} ({fast_t2_tree:?})",
            fast_t2_tree.choose_tree_size(&estimates)
        );

        // 4. Wide observations up to MAX_WAVE_ROWS (16) on a flat Metal curve
        //    (`T=4: 16 ms, T=8: 20 ms, T=12: 24 ms, T=16: 28 ms`) are recorded
        //    (not dropped past DRAFT_VERIFY_ROWS=8) and fit the true ~1.0 ms/node slope.
        let mut wide = WaveCostModel::new();
        for _ in 0..10 {
            wide.observe_propose(1, 2.5);
            wide.observe_verify(1, 4, 16.0);
            wide.observe_verify(1, 8, 20.0);
            wide.observe_verify(1, 12, 24.0);
            wide.observe_verify(1, 16, 28.0);
        }
        assert!(
            wide.verify_cost(1, 16) > 0.0
                && wide.verify_cost(1, 16) < prior_verify_ms(1, 16) * 0.65,
            "T=16 lane-1 verify observations must be recorded, got {:.2}",
            wide.verify_cost(1, 16)
        );
        let wide_tree = wide.fit_tree_cost_model();
        assert!(
            (wide_tree.slope_ms - 1.0).abs() < 0.05 && (wide_tree.base_ms - 14.5).abs() < 0.2,
            "live OLS fit on flat Metal curve must track (base=14.5, slope=1.0), got {wide_tree:?}"
        );
        assert!(
            wide_tree.choose_tree_size(&estimates) >= 8,
            "flat live Metal curve must select T* >= 8 on q=0.80, got {} ({wide_tree:?})",
            wide_tree.choose_tree_size(&estimates)
        );
    }
}
