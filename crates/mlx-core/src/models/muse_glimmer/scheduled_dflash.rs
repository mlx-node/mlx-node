//! Paged, owner-isolated DFlash2 (1.5) and legacy DFlash (1.0) context and target verification.
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{MuseGlimmerInner, MusePagedSettle};
use crate::accelerator::{ActiveBackend, active_backend};
use crate::array::{DType, MxArray};
use crate::engine::backend::{DsparkProposal, DsparkTreeGreedyResult, SpecFrontier};
use crate::engine::dspark_timeline::{self as timeline, Mark};
use crate::engine::hybrid_scheduler::{
    ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest, ScheduledProposalRequest,
    ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult, ScheduledVerifyCommit,
    ScheduledVerifyRow,
};
use crate::engine::params::ChatParams;
use crate::engine::penalties::mask_suppressed_token;
use crate::engine::scheduled_verify::{ScheduledDraftVerify, ScheduledVerifyBatch};
use crate::engine::spec_paged::SpecPagedCache;
use crate::models::gemma4::dspark::DsparkTap;
use crate::models::muse_glimmer::decoder_layer::MuseGlimmerDecoderLayer;
use crate::models::muse_glimmer::dflash::DFlashContextCache;
use crate::models::muse_glimmer::dflash2::{
    BatchedMuseDflash2Lane, MuseDflash2Context, MuseGlimmerTargetView, empty_proposal,
    slice_taps_3d_bf16,
};
use crate::models::muse_glimmer::kv_cache::PagedWindowSlot;
use crate::models::qwen3_5::dflash2::{DFlash2AppendRollback, DFlash2ContextCache};
use crate::models::qwen3_5::draft_context::DraftContextWindow;
use crate::models::qwen3_5::verify_tree::{
    DraftLattice, GreedyTreePlan, LookupAgreement, LookupIndex, MAX_LOOKUP_CHAIN_32,
    MAX_TREE_NODES, TreeCostModel, VerifyTree, build_verify_tree, build_verify_tree_cost_aware,
    cuda::{
        MAX_GPU_STOP_TOKENS, TreeLookupQuery, TreeLookupSource, finalize_tree_greedy_walk,
        select_tree_gpu_v2,
    },
    plan_greedy_tree,
    sampled::{
        SAMPLED_TREE_MAX_BATCH_ROWS, SAMPLED_TREE_MAX_CHILDREN, SampledChainRates,
        SampledVerifyTree, build_sampled_verify_tree_with_budget_and_rates,
        finalize_sampled_tree_walk_deferred, plan_sampled_tree_chances_with_rates,
        plan_sampled_verify_tree_size_with_rates, precompute_sampled_chain_rates,
        sampled_tree_params_supported, sampled_tree_sparse_kernel_supported,
        submit_sampled_point_mass_chain_rows, submit_sampled_tree_rows,
        submit_sampled_tree_rows_batched, submit_sampled_tree_rows_sparse,
        submit_sampled_tree_rows_sparse_batched, submit_sampled_tree_rows_with_uniforms,
        walk_sampled_chain,
    },
};
use crate::nn::rms_norm_unscaled;
use crate::sampling::{SamplingConfig, is_greedy_temperature};
use crate::transformer::KvFormat;
use crate::transformer::paged_kv_cache_adapter::{
    BlockRefusal, PagedRaggedRow, PendingPoolWritesSnapshot, SeqId,
    synchronize_active_gpu_stream_checked,
};
use napi::bindgen_prelude::{Error, Result};
use rand::RngExt;

/// Maximum speculative lanes stacked into one DFlash2 batched proposal/append/tree wave.
pub const MUSE_WAVE_LANES: usize = 4;

/// Maximum total rows stacked into one multi-lane VerifyTree forward pass.
const MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS: usize = 32;

/// Maximum rows for a solo CUDA 1D Chain-32 SAM verify pass (`T = 17..=32`, `tree_rows = None`).
const MUSE_CHAIN32_MAX_NODES: usize = 32;

/// Minimum SAM continuation length (`16..=31`, giving `T = 17..=32` including anchor)
/// to promote a solo CUDA cycle to 1D Chain-32 verify with zero DFlash2 propose cost.
const CHAIN32_MIN_CONTINUATION: usize = 16;

/// Dense 30B Metal solo verify-tree cost curve parameters (`Cost(T) = base + slope(ctx) * T`):
/// - Fixed per-wave overhead `base_ms = 31.0` covers 52L weight read (`16×32×16`
///   NAX tile), 39 SWA layers, and DFlash2 draft/selector.
/// - Per-node `slope_ms` starts at `0.06 ms/node` for `ctx <= 16K` (naturally
///   filling 12–16 nodes when viable candidates exist) and grows past 16K
///   (`+0.010 ms/node/1K` BF16, `+0.005 ms/node/1K` INT8) to reflect the 13
///   NAX compute-bound full-attention layers (`G=16`), shrinking low-confidence
///   trees cleanly to 4–9 nodes at long context (`44K–208K`).
const MUSE_TREE_COST_BASE_MS: f64 = 31.0;
const MUSE_TREE_COST_SLOPE_MS: f64 = 0.06;
const MUSE_TREE_COST_SLOPE_BF16_PER_1K: f64 = 0.010;
const MUSE_TREE_COST_SLOPE_INT8_PER_1K: f64 = 0.005;
const MUSE_TREE_COST_CTX_KNEE_K: f64 = 16.0;
const MUSE_TREE_COST_MIN_NODES: usize = 4;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static MUSE_DECODE_AHEAD_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static MUSE_DECODE_AHEAD_INVALIDATIONS: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static MUSE_SOLO_TREE_COMMIT_ASYNC_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static MUSE_SOLO_TREE_COMMIT_SWA_ONLY_SYNC_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static MUSE_SOLO_TREE_COMMIT_FULL_SYNC_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static MUSE_GPU_TREE_SELECT_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static MUSE_MULTI_LANE_EARLY_SUBMIT_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn take_muse_gpu_tree_select_count() -> u64 {
    MUSE_GPU_TREE_SELECT_COUNT.with(|c| c.replace(0))
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn take_muse_multi_lane_early_submit_count() -> u64 {
    MUSE_MULTI_LANE_EARLY_SUBMIT_COUNT.with(|c| c.replace(0))
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn take_muse_decode_ahead_counts() -> (u64, u64) {
    (
        MUSE_DECODE_AHEAD_HITS.with(|c| c.replace(0)),
        MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.replace(0)),
    )
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn take_muse_solo_tree_commit_settle_counts() -> (u64, u64, u64) {
    (
        MUSE_SOLO_TREE_COMMIT_ASYNC_COUNT.with(|c| c.replace(0)),
        MUSE_SOLO_TREE_COMMIT_SWA_ONLY_SYNC_COUNT.with(|c| c.replace(0)),
        MUSE_SOLO_TREE_COMMIT_FULL_SYNC_COUNT.with(|c| c.replace(0)),
    )
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_MUSE_VERIFY_TREE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_MUSE_VERIFY_TREE_FIXED_ROWS: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static TEST_MUSE_GPU_TREE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_FAIL_NEXT_SOLO_TREE_APPEND_TAPS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static TEST_FAIL_NEXT_MULTI_LANE_VERIFY_TREE_AFTER_LAYER: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn fail_next_solo_tree_append_taps_for_test(enabled: bool) {
    TEST_FAIL_NEXT_SOLO_TREE_APPEND_TAPS.with(|c| c.set(enabled));
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn fail_next_multi_lane_verify_tree_after_layer_for_test(layer: Option<usize>) {
    TEST_FAIL_NEXT_MULTI_LANE_VERIFY_TREE_AFTER_LAYER.with(|c| c.set(layer));
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn with_muse_gpu_tree_override<T>(enabled: Option<bool>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_MUSE_GPU_TREE_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_MUSE_GPU_TREE_OVERRIDE.with(|c| c.replace(enabled));
    let _guard = Guard(prev);
    f()
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn with_muse_verify_tree_override<T>(enabled: Option<bool>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_MUSE_VERIFY_TREE_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_MUSE_VERIFY_TREE_OVERRIDE.with(|c| c.replace(enabled));
    let _guard = Guard(prev);
    f()
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn with_muse_verify_tree_fixed_rows<T>(rows: Option<usize>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<usize>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_MUSE_VERIFY_TREE_FIXED_ROWS.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_MUSE_VERIFY_TREE_FIXED_ROWS.with(|c| c.replace(rows));
    let _guard = Guard(prev);
    f()
}

fn muse_verify_tree_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = TEST_MUSE_VERIFY_TREE_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    {
        !matches!(
            std::env::var("MLX_MUSE_VERIFY_TREE")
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
                std::env::var("MLX_MUSE_VERIFY_TREE")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            )
        })
    }
}

fn muse_tree_lookup_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        !matches!(
            std::env::var("MLX_MUSE_TREE_LOOKUP")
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
                std::env::var("MLX_MUSE_TREE_LOOKUP")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            )
        })
    }
}

fn muse_gpu_tree_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = TEST_MUSE_GPU_TREE_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    {
        !matches!(
            std::env::var("MLX_MUSE_GPU_TREE")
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
                std::env::var("MLX_MUSE_GPU_TREE")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            )
        })
    }
}

fn muse_tree_fixed_rows() -> Option<usize> {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = TEST_MUSE_VERIFY_TREE_FIXED_ROWS.with(std::cell::Cell::get) {
        return Some(v.clamp(1, MAX_TREE_NODES));
    }
    let raw = std::env::var("MLX_MUSE_VERIFY_ROWS").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    trimmed
        .parse::<usize>()
        .ok()
        .map(|n| n.clamp(1, MAX_TREE_NODES))
}

/// Whether solo CUDA 1D Chain-32 SAM verify (`T = 17..=32`) is enabled
/// (`MLX_MUSE_CHAIN32 != "0"`).
fn muse_chain32_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        !matches!(
            std::env::var("MLX_MUSE_CHAIN32")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
        )
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static CACHED: OnceLock<bool> = OnceLock::new();
        *CACHED.get_or_init(|| {
            !matches!(
                std::env::var("MLX_MUSE_CHAIN32")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
            )
        })
    }
}

/// Zero-training 3-condition gate for solo CUDA Chain-32 verify (`T = 17..=32`):
/// 1. CUDA active, `MLX_MUSE_CHAIN32 != "0"`, `lookup_enabled`, `fixed_rows.is_none()`,
///    and previous solo cycle accepted its full offered tree (`prev_full_accept`).
/// 2. Best SAM suffix match across `lookup` and `stripped_lookup` reached
///    [`LookupIndex::MAX_MATCH`] (`>= 64`).
/// 3. At least [`CHAIN32_MIN_CONTINUATION`] (`16`) valid non-stop continuation tokens
///    are available, yielding `chain_tokens = [anchor, proposals...]` of length `17..=32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_solo_chain32(
    chain32_enabled: bool,
    lookup_enabled: bool,
    fixed_rows: Option<usize>,
    prev_full_accept: bool,
    ctx: &MuseDflash2Context,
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
        .min(MUSE_CHAIN32_MAX_NODES)
        .min(avail_window)
        .saturating_sub(1)
        .min(max_depth)
        .min(MAX_LOOKUP_CHAIN_32);
    if max_chain_tokens < CHAIN32_MIN_CONTINUATION {
        return None;
    }
    let (match_len, mut proposals) = ctx.propose_best_lookup_chain(max_chain_tokens);
    if match_len < LookupIndex::MAX_MATCH {
        return None;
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
    if proposals.len() < CHAIN32_MIN_CONTINUATION {
        return None;
    }
    let mut chain_tokens = Vec::with_capacity(proposals.len() + 1);
    chain_tokens.push(anchor);
    chain_tokens.extend_from_slice(&proposals);
    Some((match_len, chain_tokens))
}

// ---------------------------------------------------------------------------
// Dense 30B Online OLS CUDA-Aware Wave Cost Model (`MuseWaveCostModel`)
// ---------------------------------------------------------------------------

const MUSE_COST_CTX_BUCKETS: usize = 6;
const MUSE_COST_MAX_ROWS: usize = MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS;
const MUSE_COST_EMA_ALPHA: f64 = 0.15;
const MUSE_COST_MIN_SAMPLE_MS: f64 = 0.05;
const MUSE_COST_MAX_SAMPLE_MS: f64 = 60_000.0;
const MUSE_COST_OUTLIER_REJECT_RATIO: f64 = 4.0;
const MUSE_COST_OUTLIER_CLAMP_RATIO: f64 = 2.5;
const MUSE_COST_SHIFT_RESET_FRAC: f64 = 0.35;
const MUSE_COST_STALENESS_GRACE: u64 = 24;
const MUSE_COST_STALENESS_HALF_LIFE: f64 = 32.0;
const MUSE_COST_STALENESS_MIN_WEIGHT: f64 = 0.10;
const MUSE_COST_SOLO_MIN_SPAN: usize = 4;
const MUSE_COST_MULTI_MIN_SPAN: usize = 3;

#[inline]
const fn muse_wave_ctx_bucket(ctx_len: usize) -> usize {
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
fn muse_staleness_factor(wave_step: u64, obs_step: u64) -> f64 {
    let age = wave_step.saturating_sub(obs_step);
    if age <= MUSE_COST_STALENESS_GRACE {
        return 1.0;
    }
    let excess = (age - MUSE_COST_STALENESS_GRACE) as f64;
    (-excess / MUSE_COST_STALENESS_HALF_LIFE)
        .exp2()
        .max(MUSE_COST_STALENESS_MIN_WEIGHT)
}

#[derive(Clone, Copy, Debug)]
struct MuseCostCtxBucket {
    obs_ema_ms: [[f64; MUSE_COST_MAX_ROWS + 1]; MUSE_WAVE_LANES + 1],
    shift_ref_ms: [[f64; MUSE_COST_MAX_ROWS + 1]; MUSE_WAVE_LANES + 1],
    shift_ref_count: [[u32; MUSE_COST_MAX_ROWS + 1]; MUSE_WAVE_LANES + 1],
    obs_count: [[u32; MUSE_COST_MAX_ROWS + 1]; MUSE_WAVE_LANES + 1],
    wave_step: [u64; MUSE_WAVE_LANES + 1],
    obs_step: [[u64; MUSE_COST_MAX_ROWS + 1]; MUSE_WAVE_LANES + 1],
    cold_spike_seen: [bool; MUSE_WAVE_LANES + 1],
}

impl MuseCostCtxBucket {
    const fn empty() -> Self {
        Self {
            obs_ema_ms: [[0.0; MUSE_COST_MAX_ROWS + 1]; MUSE_WAVE_LANES + 1],
            shift_ref_ms: [[0.0; MUSE_COST_MAX_ROWS + 1]; MUSE_WAVE_LANES + 1],
            shift_ref_count: [[0; MUSE_COST_MAX_ROWS + 1]; MUSE_WAVE_LANES + 1],
            obs_count: [[0; MUSE_COST_MAX_ROWS + 1]; MUSE_WAVE_LANES + 1],
            wave_step: [0; MUSE_WAVE_LANES + 1],
            obs_step: [[0; MUSE_COST_MAX_ROWS + 1]; MUSE_WAVE_LANES + 1],
            cold_spike_seen: [false; MUSE_WAVE_LANES + 1],
        }
    }

    fn reset_lane(&mut self, lanes: usize) {
        self.obs_ema_ms[lanes].fill(0.0);
        self.shift_ref_ms[lanes].fill(0.0);
        self.shift_ref_count[lanes].fill(0);
        self.obs_count[lanes].fill(0);
        self.obs_step[lanes].fill(0);
        self.cold_spike_seen[lanes] = false;
    }
}

/// Online OLS + EMA cost model for dense 30B Muse-Glimmer verify-tree waves
/// (`L in 1..=4`, `6` context buckets: `<=2K, 2K..16K, 16K..64K, 64K..96K,
/// 96K..128K, >128K`). Uses zero MoE coupon-collector terms: dense 30B verify
/// latency is `base(L, ctx) + slope(ctx) * T`.
#[derive(Clone, Debug)]
pub(crate) struct MuseWaveCostModel {
    cuda: bool,
    is_int8_kv: bool,
    buckets: Box<[MuseCostCtxBucket]>,
    propose_ms: [f64; MUSE_WAVE_LANES + 1],
    propose_count: [u32; MUSE_WAVE_LANES + 1],
}

impl MuseWaveCostModel {
    pub(crate) fn new(cuda: bool, is_int8_kv: bool) -> Self {
        let mut propose_ms = [0.0; MUSE_WAVE_LANES + 1];
        for (l, slot) in propose_ms.iter_mut().enumerate().skip(1) {
            *slot = Self::prior_propose_ms_for(cuda, l);
        }
        Self {
            cuda,
            is_int8_kv,
            buckets: vec![MuseCostCtxBucket::empty(); MUSE_COST_CTX_BUCKETS].into_boxed_slice(),
            propose_ms,
            propose_count: [0; MUSE_WAVE_LANES + 1],
        }
    }

    #[inline]
    fn prior_propose_ms_for(cuda: bool, lanes: usize) -> f64 {
        let extra = lanes.saturating_sub(1) as f64;
        if cuda {
            3.5 + 0.5 * extra
        } else {
            2.0 + 0.4 * extra
        }
    }

    #[inline]
    pub(crate) fn prior_base_ms(&self, lanes: usize, ctx_len: usize) -> f64 {
        if !self.cuda {
            return MUSE_TREE_COST_BASE_MS;
        }
        let extra = lanes.saturating_sub(1).min(MUSE_WAVE_LANES - 1) as f64;
        let ctx_k = (ctx_len as f64) / 1000.0;
        let ctx_kv_per_1k = if self.is_int8_kv { 0.14 } else { 0.25 };
        55.0 + 4.0 * extra + ctx_kv_per_1k * ctx_k
    }

    #[inline]
    pub(crate) fn prior_slope_ms(&self, ctx_len: usize) -> f64 {
        let ctx_k = (ctx_len as f64) / 1000.0;
        let over_knee = (ctx_k - MUSE_TREE_COST_CTX_KNEE_K).max(0.0);
        if self.cuda {
            let per_1k = if self.is_int8_kv { 0.008 } else { 0.015 };
            0.60 + per_1k * over_knee
        } else {
            let per_1k = if self.is_int8_kv {
                MUSE_TREE_COST_SLOPE_INT8_PER_1K
            } else {
                MUSE_TREE_COST_SLOPE_BF16_PER_1K
            };
            MUSE_TREE_COST_SLOPE_MS + per_1k * over_knee
        }
    }

    #[inline]
    pub(crate) fn prior_verify_ms(&self, lanes: usize, total_rows: usize, ctx_len: usize) -> f64 {
        self.prior_base_ms(lanes, ctx_len) + self.prior_slope_ms(ctx_len) * (total_rows as f64)
    }

    pub(crate) fn observe_propose(&mut self, lanes: usize, elapsed_ms: f64) {
        if !(1..=MUSE_WAVE_LANES).contains(&lanes)
            || !elapsed_ms.is_finite()
            || !(MUSE_COST_MIN_SAMPLE_MS..=MUSE_COST_MAX_SAMPLE_MS).contains(&elapsed_ms)
        {
            return;
        }
        let prior = Self::prior_propose_ms_for(self.cuda, lanes);
        let cur = self.propose_ms[lanes];
        let count = self.propose_count[lanes];
        let ref_ms = cur.max(prior).max(MUSE_COST_MIN_SAMPLE_MS);
        if elapsed_ms > 8.0 * ref_ms {
            return;
        }
        let cap = if count == 0 {
            3.0 * prior
        } else {
            MUSE_COST_OUTLIER_CLAMP_RATIO * ref_ms
        };
        let sample = elapsed_ms.min(cap);
        let alpha = (1.0 / f64::from(count.saturating_add(1))).max(MUSE_COST_EMA_ALPHA);
        self.propose_ms[lanes] = if count == 0 {
            sample
        } else {
            (1.0 - alpha) * cur + alpha * sample
        };
        self.propose_count[lanes] = count.saturating_add(1);
    }

    pub(crate) fn observe_verify(
        &mut self,
        lanes: usize,
        total_rows: usize,
        elapsed_ms: f64,
        ctx_len: usize,
    ) {
        if !(1..=MUSE_WAVE_LANES).contains(&lanes)
            || !(1..=MUSE_COST_MAX_ROWS).contains(&total_rows)
            || !elapsed_ms.is_finite()
            || !(MUSE_COST_MIN_SAMPLE_MS..=MUSE_COST_MAX_SAMPLE_MS).contains(&elapsed_ms)
        {
            return;
        }
        let b_idx = muse_wave_ctx_bucket(ctx_len);
        let prior_obs = self.prior_verify_ms(lanes, total_rows, ctx_len);

        // Compute reference expectation from existing observations in this `(bucket, lanes)`.
        let (cell_count, cell_ema, peer_expected, any_peer) = {
            let b = &self.buckets[b_idx];
            let cc = b.obs_count[lanes][total_rows];
            let ce = b.obs_ema_ms[lanes][total_rows];
            let mut w_sum = 0.0f64;
            let mut wv_sum = 0.0f64;
            let mut wp_sum = 0.0f64;
            let mut peers = false;
            for t in 1..=MUSE_COST_MAX_ROWS {
                if t == total_rows || b.obs_count[lanes][t] == 0 {
                    continue;
                }
                peers = true;
                let w = f64::from(b.obs_count[lanes][t].min(8))
                    * muse_staleness_factor(b.wave_step[lanes], b.obs_step[lanes][t]);
                w_sum += w;
                wv_sum += w * b.obs_ema_ms[lanes][t];
                wp_sum += w * self.prior_verify_ms(lanes, t, ctx_len);
            }
            let expected = if w_sum > 0.0 && wp_sum > MUSE_COST_MIN_SAMPLE_MS {
                prior_obs * (wv_sum / wp_sum).clamp(0.25, 4.0)
            } else {
                prior_obs
            };
            (cc, ce, expected, peers)
        };

        // Outlier rejection (> 4x reject, > 2.5x Winsorize) + one-shot cold-spike guard.
        let (sample_ms, outlier_clamped) = if cell_count >= 1 {
            let ref_ms = if cell_count >= 3 {
                cell_ema
            } else {
                cell_ema.max(prior_obs)
            }
            .max(MUSE_COST_MIN_SAMPLE_MS);
            if elapsed_ms > MUSE_COST_OUTLIER_REJECT_RATIO * ref_ms {
                return;
            }
            let clamp_cap = MUSE_COST_OUTLIER_CLAMP_RATIO * ref_ms;
            if elapsed_ms > clamp_cap {
                (clamp_cap, true)
            } else {
                (elapsed_ms, false)
            }
        } else if any_peer {
            let ref_ms = peer_expected.max(MUSE_COST_MIN_SAMPLE_MS);
            if elapsed_ms > MUSE_COST_OUTLIER_REJECT_RATIO * ref_ms {
                return;
            }
            let clamp_cap = MUSE_COST_OUTLIER_CLAMP_RATIO * ref_ms;
            if elapsed_ms > clamp_cap {
                (clamp_cap, true)
            } else {
                (elapsed_ms, false)
            }
        } else {
            let ref_ms = prior_obs.max(MUSE_COST_MIN_SAMPLE_MS);
            if elapsed_ms > MUSE_COST_OUTLIER_REJECT_RATIO * ref_ms {
                return;
            }
            // One-shot cold-spike guard (`cell_count == 0 && !any_peer`): drop the
            // first >2.5x cold CUDA Graph capture / JIT spike rather than seeding at
            // alpha = 1.0; if a second consecutive >2.5x sample arrives, accept it.
            if elapsed_ms > MUSE_COST_OUTLIER_CLAMP_RATIO * ref_ms {
                let b = &mut self.buckets[b_idx];
                if !b.cold_spike_seen[lanes] {
                    b.cold_spike_seen[lanes] = true;
                    return;
                }
                (MUSE_COST_OUTLIER_CLAMP_RATIO * ref_ms, true)
            } else {
                (elapsed_ms, false)
            }
        };

        let b = &mut self.buckets[b_idx];
        b.cold_spike_seen[lanes] = false;
        let step = b.wave_step[lanes].saturating_add(1);
        b.wave_step[lanes] = step;

        let prev_shift_ref = b.shift_ref_ms[lanes][total_rows];
        let prev_shift_count = b.shift_ref_count[lanes][total_rows];
        let shifted = !outlier_clamped
            && prev_shift_count >= 2
            && prev_shift_ref > MUSE_COST_MIN_SAMPLE_MS
            && ((sample_ms - prev_shift_ref).abs() / prev_shift_ref) >= MUSE_COST_SHIFT_RESET_FRAC;
        if shifted {
            // Reset stale sibling widths while preserving the triggering sample below.
            b.reset_lane(lanes);
        }

        let eff_count = if shifted {
            0
        } else {
            b.obs_count[lanes][total_rows]
        };
        let alpha = (1.0 / f64::from(eff_count.saturating_add(1))).max(MUSE_COST_EMA_ALPHA);
        b.obs_ema_ms[lanes][total_rows] = if eff_count == 0 {
            sample_ms
        } else {
            (1.0 - alpha) * b.obs_ema_ms[lanes][total_rows] + alpha * sample_ms
        };
        b.obs_count[lanes][total_rows] = eff_count.saturating_add(1);
        b.obs_step[lanes][total_rows] = step;

        if !outlier_clamped {
            let clean_count = if shifted { 0 } else { prev_shift_count };
            let clean_alpha =
                (1.0 / f64::from(clean_count.saturating_add(1))).max(MUSE_COST_EMA_ALPHA);
            b.shift_ref_ms[lanes][total_rows] =
                if clean_count == 0 || prev_shift_ref <= MUSE_COST_MIN_SAMPLE_MS {
                    sample_ms
                } else {
                    (1.0 - clean_alpha) * prev_shift_ref + clean_alpha * sample_ms
                };
            b.shift_ref_count[lanes][total_rows] = clean_count.saturating_add(1);
        }
    }

    /// Fit `(verify_base_ms, slope_ms)` for `(lanes, ctx_len)` using staleness-weighted
    /// OLS when observed widths span `>= min_span`, or load-ratio-scaled cold priors
    /// otherwise, with physical bounds preventing slope collapse at mid/long context.
    pub(crate) fn fit_verify_line(&self, lanes: usize, ctx_len: usize) -> (f64, f64) {
        let l = lanes.clamp(1, MUSE_WAVE_LANES);
        let b_idx = muse_wave_ctx_bucket(ctx_len);
        let b = &self.buckets[b_idx];
        let step = b.wave_step[l];
        let prior_base = self.prior_base_ms(l, ctx_len);
        let prior_slope = self.prior_slope_ms(ctx_len);
        let min_span = if l == 1 {
            MUSE_COST_SOLO_MIN_SPAN
        } else {
            MUSE_COST_MULTI_MIN_SPAN
        };

        let mut min_t = usize::MAX;
        let mut max_t = 0usize;
        let mut w_sum = 0.0f64;
        let mut wt_sum = 0.0f64;
        let mut wv_sum = 0.0f64;
        let mut wp_sum = 0.0f64;
        for t in 1..=MUSE_COST_MAX_ROWS {
            let count = b.obs_count[l][t];
            if count == 0 {
                continue;
            }
            min_t = min_t.min(t);
            max_t = max_t.max(t);
            let w = f64::from(count.min(8)) * muse_staleness_factor(step, b.obs_step[l][t]);
            w_sum += w;
            wt_sum += w * (t as f64);
            wv_sum += w * b.obs_ema_ms[l][t];
            wp_sum += w * self.prior_verify_ms(l, t, ctx_len);
        }

        if w_sum <= 0.0 {
            return (prior_base, prior_slope);
        }

        let t_bar = wt_sum / w_sum;
        let v_bar = wv_sum / w_sum;
        let load_ratio = if wp_sum > MUSE_COST_MIN_SAMPLE_MS {
            (wv_sum / wp_sum).clamp(0.25, 4.0)
        } else {
            1.0
        };
        let scaled_prior_base = (prior_base * load_ratio).max(1.0);
        let scaled_prior_slope = (prior_slope * load_ratio).max(0.05);

        if max_t.saturating_sub(min_t) < min_span {
            return (scaled_prior_base, scaled_prior_slope);
        }

        let mut s_tt = 0.0f64;
        let mut s_tv = 0.0f64;
        for t in min_t..=max_t {
            let count = b.obs_count[l][t];
            if count == 0 {
                continue;
            }
            let w = f64::from(count.min(8)) * muse_staleness_factor(step, b.obs_step[l][t]);
            let dt = (t as f64) - t_bar;
            let dv = b.obs_ema_ms[l][t] - v_bar;
            s_tt += w * dt * dt;
            s_tv += w * dt * dv;
        }
        let fitted_slope = if s_tt > 0.0 {
            s_tv / s_tt
        } else {
            scaled_prior_slope
        };

        // Physical bounds on base & slope (preventing slope collapse to 0.05 at mid/long ctx).
        let min_slope = (0.35 * scaled_prior_slope).max(0.05);
        let max_slope = (3.0 * scaled_prior_slope).max(min_slope);
        let min_end_count = b.obs_count[l][min_t].min(b.obs_count[l][max_t]);
        let fit_weight = f64::from(min_end_count.min(2)) / 2.0;

        if min_end_count < 3 {
            let min_verify_base = (0.35 * v_bar).max(1.0);
            let max_slope_from_base = ((v_bar - min_verify_base) / t_bar.max(1.0)).max(min_slope);
            let clamped = fitted_slope.clamp(min_slope, max_slope.min(max_slope_from_base));
            let slope = (fit_weight * clamped + (1.0 - fit_weight) * scaled_prior_slope)
                .clamp(min_slope, max_slope);
            let base = (v_bar - slope * t_bar).max(min_verify_base);
            (base, slope)
        } else {
            let slope = fitted_slope.clamp(min_slope, max_slope);
            let base = (v_bar - slope * t_bar).max((0.25 * v_bar).max(1.0));
            (base, slope)
        }
    }

    /// Calibrated solo (`L = 1`) [`TreeCostModel`] at `ctx_len`.
    pub(crate) fn fit_solo_tree_cost_model(
        &self,
        ctx_len: usize,
        max_nodes: usize,
    ) -> TreeCostModel {
        let (verify_base, slope) = self.fit_verify_line(1, ctx_len);
        let base_ms = if self.cuda {
            verify_base + self.propose_ms[1]
        } else {
            // Preserve Metal's historical base semantics (`31.0 ms` already includes draft).
            verify_base
        };
        TreeCostModel {
            base_ms: base_ms.max(1.0),
            slope_ms: slope.max(0.05),
            min_nodes: MUSE_TREE_COST_MIN_NODES.clamp(1, max_nodes.max(1)),
            bucketed: self.cuda,
        }
    }

    /// Calibrated multi-lane wave `(wave_base_ms, lane_slopes)` for `lanes` active
    /// lanes at per-lane `anchor_positions`.
    pub(crate) fn fit_multi_lane_wave_cost(
        &self,
        lanes: usize,
        anchor_positions: &[u32],
    ) -> (f64, Vec<f64>) {
        let l = lanes.clamp(1, MUSE_WAVE_LANES);
        let max_ctx = anchor_positions.iter().copied().max().unwrap_or(0) as usize;
        let (verify_base, wave_slope) = self.fit_verify_line(l, max_ctx);
        let max_prior_slope = self.prior_slope_ms(max_ctx).max(0.05);
        let slope_scale = (wave_slope / max_prior_slope).clamp(0.25, 4.0);
        let lane_slopes: Vec<f64> = anchor_positions
            .iter()
            .map(|&pos| (self.prior_slope_ms(pos as usize) * slope_scale).max(0.05))
            .collect();
        let wave_base_ms = if self.cuda {
            (verify_base + self.propose_ms[l]).max(1.0)
        } else {
            verify_base.max(1.0)
        };
        (wave_base_ms, lane_slopes)
    }

    /// CUDA GPU-tree (`select_tree_gpu_v2`) node budget sized from the online
    /// calibrated `(base, slope)` curve (snapping cleanly to `16 / 12 / 8`
    /// instead of Metal's hardcoded context step function).
    pub(crate) fn cuda_gpu_tree_node_budget(
        &self,
        lanes: usize,
        ctx_len: usize,
        cap: usize,
        lookup_len: usize,
    ) -> usize {
        let cap = cap.clamp(1, MAX_TREE_NODES);
        if cap <= 8 {
            return cap;
        }
        let l = lanes.clamp(1, MUSE_WAVE_LANES);
        let (verify_base, slope) = self.fit_verify_line(l, ctx_len);
        let total_base = (verify_base + self.propose_ms[l]).max(1.0);
        let ratio = slope / total_base;
        let target = if ratio <= 0.025 {
            16
        } else if ratio <= 0.045 {
            if lookup_len >= 8 { 16 } else { 12 }
        } else if lookup_len >= 6 {
            12
        } else {
            8
        };
        target.min(cap).max(1)
    }
}

static MUSE_WAVE_COST_MODELS: OnceLock<Mutex<HashMap<u64, MuseWaveCostModel>>> = OnceLock::new();

fn muse_wave_cost_registry() -> &'static Mutex<HashMap<u64, MuseWaveCostModel>> {
    MUSE_WAVE_COST_MODELS.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(not(feature = "test-hooks"))]
fn muse_tree_cost_model(anchor_pos: u32, max_nodes: usize, is_int8_kv: bool) -> TreeCostModel {
    muse_tree_cost_model_inner(anchor_pos, max_nodes, is_int8_kv)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn muse_tree_cost_model(anchor_pos: u32, max_nodes: usize, is_int8_kv: bool) -> TreeCostModel {
    muse_tree_cost_model_inner(anchor_pos, max_nodes, is_int8_kv)
}

fn muse_tree_cost_model_inner(
    anchor_pos: u32,
    max_nodes: usize,
    is_int8_kv: bool,
) -> TreeCostModel {
    let ctx_k = f64::from(anchor_pos) / 1000.0;
    let slope_ctx_per_1k = if is_int8_kv {
        MUSE_TREE_COST_SLOPE_INT8_PER_1K
    } else {
        MUSE_TREE_COST_SLOPE_BF16_PER_1K
    };
    let slope_ms =
        MUSE_TREE_COST_SLOPE_MS + slope_ctx_per_1k * (ctx_k - MUSE_TREE_COST_CTX_KNEE_K).max(0.0);
    TreeCostModel {
        base_ms: MUSE_TREE_COST_BASE_MS,
        slope_ms,
        min_nodes: MUSE_TREE_COST_MIN_NODES.clamp(1, max_nodes.max(1)),
        bucketed: false,
    }
}

/// Context-aware node budget cap for fixed-shape GPU-selected greedy trees
/// (`select_tree_gpu_v2`) when `fixed_rows` is not pinned: keeps full `cap`
/// (`16`) at short context, tightens to `12` at mid context and `8` at very
/// long context (with 2× longer thresholds for INT8 KV).
#[cfg(not(feature = "test-hooks"))]
fn muse_gpu_tree_max_nodes_for_ctx(anchor_pos: u32, cap: usize, is_int8_kv: bool) -> usize {
    muse_gpu_tree_max_nodes_for_ctx_inner(anchor_pos, cap, is_int8_kv)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn muse_gpu_tree_max_nodes_for_ctx(anchor_pos: u32, cap: usize, is_int8_kv: bool) -> usize {
    muse_gpu_tree_max_nodes_for_ctx_inner(anchor_pos, cap, is_int8_kv)
}

fn muse_gpu_tree_max_nodes_for_ctx_inner(anchor_pos: u32, cap: usize, is_int8_kv: bool) -> usize {
    let ctx_cap = if is_int8_kv {
        if anchor_pos < 65_536 {
            cap
        } else if anchor_pos < 163_840 {
            cap.min(12)
        } else {
            cap.min(8)
        }
    } else if anchor_pos < 32_768 {
        cap
    } else if anchor_pos < 98_304 {
        cap.min(12)
    } else {
        cap.min(8)
    };
    ctx_cap.max(1).min(cap)
}

/// Joint multi-lane ragged row allocation within `MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS`
/// (preserving 1 row per AR peer in `total_t`).
///
/// - When `fixed_rows.is_some()`: fills unconditionally up to per-lane `effective_caps`
///   and total wave budget.
/// - When `fixed_rows.is_none()`: maximizes wave throughput `E_total / Cost_wave`
///   using `muse_tree_cost_model(anchor_positions[l], effective_caps[l], is_int8_kv)`:
///   seeds mandatory `min_nodes` per speculative lane, then greedily admits the
///   candidate with highest `score / slope_l` iff it strictly improves `E_total / Cost_wave`.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn allocate_multi_lane_tree_rows(
    chances_per_lane: &[&[f32]],
    lane_speculative: &[bool],
    effective_caps: &[usize],
    anchor_positions: &[u32],
    fixed_rows: Option<usize>,
    is_int8_kv: bool,
) -> Vec<usize> {
    allocate_multi_lane_tree_rows_with_cost(
        chances_per_lane,
        lane_speculative,
        effective_caps,
        anchor_positions,
        fixed_rows,
        is_int8_kv,
        None,
    )
}

fn allocate_multi_lane_tree_rows_with_cost(
    chances_per_lane: &[&[f32]],
    lane_speculative: &[bool],
    effective_caps: &[usize],
    anchor_positions: &[u32],
    fixed_rows: Option<usize>,
    is_int8_kv: bool,
    wave_cost_override: Option<(f64, &[f64])>,
) -> Vec<usize> {
    let num_lanes = effective_caps.len();
    let mut planned_nodes = vec![1usize; num_lanes];
    let mut total_t = num_lanes;
    if fixed_rows.is_some() {
        while total_t < MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS {
            let next = (0..num_lanes)
                .filter_map(|l| {
                    if !lane_speculative[l] {
                        return None;
                    }
                    let h = planned_nodes[l];
                    if h >= effective_caps[l] {
                        return None;
                    }
                    let &p = chances_per_lane[l].get(h - 1)?;
                    let score = if p.is_finite() { p } else { 0.0 };
                    (score >= 0.0).then_some((l, score, h))
                })
                .max_by(|(la, pa, ha), (lb, pb, hb)| {
                    pa.total_cmp(pb)
                        .then_with(|| hb.cmp(ha))
                        .then_with(|| lb.cmp(la))
                });
            let Some((best_l, _, _)) = next else {
                break;
            };
            planned_nodes[best_l] += 1;
            total_t += 1;
        }
        return planned_nodes;
    }

    const MIN_MARGINAL_PROB: f64 = 1e-4;
    let (wave_base_ms, lane_slopes, lane_min_nodes): (f64, Vec<f64>, Vec<usize>) =
        if let Some((base_ms, slopes)) = wave_cost_override
            && slopes.len() == num_lanes
        {
            let mins = (0..num_lanes)
                .map(|l| MUSE_TREE_COST_MIN_NODES.clamp(1, effective_caps[l].max(1)))
                .collect();
            (base_ms.max(1.0), slopes.to_vec(), mins)
        } else {
            let lane_models: Vec<TreeCostModel> = (0..num_lanes)
                .map(|l| muse_tree_cost_model(anchor_positions[l], effective_caps[l], is_int8_kv))
                .collect();
            let slopes = lane_models.iter().map(|m| m.slope_ms).collect();
            let mins = lane_models.iter().map(|m| m.min_nodes).collect();
            (MUSE_TREE_COST_BASE_MS, slopes, mins)
        };
    // Every lane in the wave (speculative and AR peers alike) starts at
    // `planned_nodes[l] == 1` and emits 1 guaranteed anchor/AR token, matching
    // `cost_wave`'s sum over all `0..num_lanes`.
    let mut e_total = num_lanes as f64;

    // 1. Seed mandatory `min_nodes` per speculative lane (capped by per-lane cap,
    //    available positive-mass candidates, and total wave budget preserving AR rows).
    while total_t < MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS {
        let next_mandatory = (0..num_lanes)
            .filter_map(|l| {
                if !lane_speculative[l] {
                    return None;
                }
                let h = planned_nodes[l];
                let min_target = lane_min_nodes[l].min(effective_caps[l]);
                if h >= min_target {
                    return None;
                }
                let &p = chances_per_lane[l].get(h - 1)?;
                let score = if p.is_finite() { f64::from(p) } else { 0.0 };
                (score > MIN_MARGINAL_PROB).then_some((l, score, h))
            })
            .max_by(|(la, pa, ha), (lb, pb, hb)| {
                pa.total_cmp(pb)
                    .then_with(|| hb.cmp(ha))
                    .then_with(|| lb.cmp(la))
            });
        let Some((best_l, score, _)) = next_mandatory else {
            break;
        };
        planned_nodes[best_l] += 1;
        total_t += 1;
        e_total += score;
    }

    let mut cost_wave = wave_base_ms
        + (0..num_lanes)
            .map(|l| lane_slopes[l] * (planned_nodes[l] as f64))
            .sum::<f64>();

    // 2. Greedy marginal `tok/ms` expansion: pick the candidate lane maximizing
    //    `score / slope_l`, admitting iff `(e_total + score) / (cost_wave + slope_l) > e_total / cost_wave`.
    while total_t < MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS {
        let next = (0..num_lanes)
            .filter_map(|l| {
                if !lane_speculative[l] {
                    return None;
                }
                let h = planned_nodes[l];
                if h >= effective_caps[l] {
                    return None;
                }
                let &p = chances_per_lane[l].get(h - 1)?;
                let score = if p.is_finite() { f64::from(p) } else { 0.0 };
                if score <= MIN_MARGINAL_PROB {
                    return None;
                }
                let slope = lane_slopes[l].max(1e-9);
                let density = score / slope;
                Some((l, score, slope, density, h))
            })
            .max_by(|(la, _, _, da, ha), (lb, _, _, db, hb)| {
                da.total_cmp(db)
                    .then_with(|| hb.cmp(ha))
                    .then_with(|| lb.cmp(la))
            });
        let Some((best_l, score, slope, _, _)) = next else {
            break;
        };
        let cur_rate = e_total / cost_wave.max(1e-9);
        let new_rate = (e_total + score) / (cost_wave + slope).max(1e-9);
        if new_rate <= cur_rate {
            break;
        }
        planned_nodes[best_l] += 1;
        total_t += 1;
        e_total += score;
        cost_wave += slope;
    }

    planned_nodes
}

/// True iff `tree` is a strict linear chain `[0 -> 1 -> ... -> T-1]`.
pub(crate) fn is_strict_linear_chain(tree: &VerifyTree) -> bool {
    !tree.is_empty()
        && tree.parent[0] == -1
        && tree.depth[0] == 0
        && (1..tree.len()).all(|i| tree.parent[i] == (i as i32) - 1 && tree.depth[i] == i as i32)
}

/// Validate a DFS-preorder [`VerifyTree`] (`1..=16` nodes) and pack `[T, 2]`
/// `UInt32` rows `[ancestors_mask[i], depth[i] as u32]` for Metal
/// `paged_prefill_attention_tree` together with per-node `depths` (`Vec<i32>`).
pub(crate) fn verify_tree_to_muse_rows(tree: &VerifyTree) -> Result<(MxArray, Vec<i32>)> {
    let t = tree.len();
    if t == 0 || t > MAX_TREE_NODES {
        return Err(Error::from_reason(format!(
            "Muse-Glimmer verify tree length {t} outside 1..={MAX_TREE_NODES}"
        )));
    }
    let mut flat = Vec::with_capacity(t * 2);
    let mut depths = Vec::with_capacity(t);
    for i in 0..t {
        let parent_i32 = tree.parent[i];
        let depth_i32 = tree.depth[i];
        let mask = tree.ancestors_mask[i];
        if i == 0 {
            if parent_i32 != -1 || depth_i32 != 0 || mask != 1 {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer verify tree root invariant violated: parent={parent_i32} depth={depth_i32} mask={mask:#x}"
                )));
            }
        } else {
            if parent_i32 < 0 || (parent_i32 as usize) >= i {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer verify tree non-topological parent[{i}]={parent_i32}"
                )));
            }
            let parent_idx = parent_i32 as usize;
            let expected_depth = tree.depth[parent_idx] + 1;
            if depth_i32 != expected_depth || depth_i32 > MAX_TREE_NODES as i32 {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer verify tree invalid depth[{i}]={depth_i32} (expected {expected_depth})"
                )));
            }
            let parent_mask = tree.ancestors_mask[parent_idx];
            if (mask & (1u32 << i)) == 0 || (mask & parent_mask) != parent_mask {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer verify tree ancestors[{i}]={mask:#x} inconsistent with self/parent {parent_mask:#x}"
                )));
            }
        }
        flat.push(mask);
        flat.push(depth_i32 as u32);
        depths.push(depth_i32);
    }
    let encoded = MxArray::from_uint32(&flat, &[t as i64, 2])?;
    Ok((encoded, depths))
}

pub(crate) enum ScheduledDraftContext {
    Dflash2(Box<MuseDflash2Context>),
    Legacy(DFlashContextCache),
}

impl ScheduledDraftContext {
    pub(crate) fn logical_len(&self) -> i32 {
        match self {
            Self::Dflash2(ctx) => ctx.committed_len(),
            Self::Legacy(ctx) => ctx.logical_len(),
        }
    }

    pub(crate) fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Self::Dflash2(ctx) = self {
            ctx.collect_arrays(out);
        }
    }

    pub(crate) fn buffer_bytes(&self) -> u64 {
        match self {
            Self::Dflash2(ctx) => ctx.buffer_bytes(),
            Self::Legacy(_) => 0,
        }
    }
}

pub(crate) struct MuseOpenSoloTree {
    pub(crate) anchor_pos: u32,
    pub(crate) tree_len: usize,
    pub(crate) tree_tokens: Vec<u32>,
    pub(crate) target_taps: Vec<MxArray>,
    pub(crate) is_greedy: bool,
    /// Per-KV-group physical block counts before this cycle's lookahead reservation,
    /// used on abort/rollback to release (when GPU fence succeeds) or quarantine
    /// (when GPU fence fails) touched blocks from `anchor_pos` onward.
    pub(crate) prior_blocks: Vec<usize>,
}

/// `DecodeAhead` speculative next-cycle DFlash2 transition lattice prefetched
/// asynchronously during `commit_scheduled_solo_verify_tree_dflash2` for
/// `(anchor, committed, block_size)`.
pub(crate) struct PrefetchedTreeLattice {
    pub(crate) anchor: u32,
    pub(crate) committed: u32,
    pub(crate) block_size: usize,
    pub(crate) candidates: MxArray,
    pub(crate) scores: MxArray,
    pub(crate) build_elapsed: Duration,
    pub(crate) lookup_synced_len: Option<usize>,
    pub(crate) lookup_tail_len: usize,
    pub(crate) cache_salt: u64,
}

/// Per-lane open uncommitted entry inside [`MuseOpenMultiLaneTree`].
pub(crate) struct MuseOpenMultiLaneTreeLane {
    pub(crate) anchor_pos: u32,
    pub(crate) tree_len: usize,
    pub(crate) speculative: bool,
    pub(crate) is_greedy: bool,
    pub(crate) tree_tokens: Vec<u32>,
    /// Start row inside `shared_wave_taps` (`[total_rows, H]` per tap layer).
    pub(crate) row_start: usize,
    /// Shared target taps (`[total_rows, H]` per tap layer) across all lanes in the wave.
    pub(crate) shared_wave_taps: Arc<Vec<MxArray>>,
    /// Per-KV-group physical block counts before the wave's lookahead reservation,
    /// used on abort/rollback to release (when GPU fence succeeds) or quarantine
    /// (when GPU fence fails) unrecorded tail blocks.
    pub(crate) prior_blocks: Vec<usize>,
}

/// Open uncommitted multi-lane VerifyTree wave stored on [`MuseGlimmerInner`].
pub(crate) struct MuseOpenMultiLaneTree {
    pub(crate) lanes: HashMap<SeqId, MuseOpenMultiLaneTreeLane>,
}

/// Per-lane pre-wave KV reservation snapshot used to release (clean fence) or
/// quarantine from `anchor_pos` onward (failed fence) on multi-lane rollback.
#[derive(Clone)]
struct MultiLaneKvReservationSnapshot {
    seq_id: SeqId,
    anchor_pos: u32,
    per_group: Vec<(usize, Option<BlockRefusal>)>,
}

/// Per-lane rollback descriptor retained across Steps 2-5 of
/// `commit_scheduled_multi_lane_verify_tree_dflash2_inner`.
struct MultiLaneCommitRollbackLane {
    seq_id: SeqId,
    anchor_pos: u32,
    committed: u32,
    prior_blocks: Vec<usize>,
}

/// Per-lane prefetched DFlash2 transition lattice inside [`MusePrefetchedMultiLaneTree`].
pub(crate) struct MusePrefetchedMultiLaneTreeEntry {
    pub(crate) anchor: u32,
    pub(crate) committed: u32,
    pub(crate) block_size: usize,
    pub(crate) candidates: MxArray,
    pub(crate) scores: MxArray,
    pub(crate) lookup_synced_len: Option<usize>,
    pub(crate) lookup_tail_len: usize,
    pub(crate) cache_salt: u64,
}

/// Speculative next-cycle batched 5-layer DFlash2 transition lattices prefetched
/// asynchronously during `commit_scheduled_multi_lane_verify_tree_with_continue`.
pub(crate) struct MusePrefetchedMultiLaneTree {
    pub(crate) entries: HashMap<SeqId, MusePrefetchedMultiLaneTreeEntry>,
    pub(crate) build_elapsed: Duration,
}

impl MusePrefetchedMultiLaneTree {
    pub(crate) fn bytes_held(&self) -> u64 {
        self.entries.values().fold(0u64, |acc, entry| {
            acc.saturating_add(entry.candidates.nbytes() as u64)
                .saturating_add(entry.scores.nbytes() as u64)
        })
    }
}

pub(crate) struct ScheduledDFlashState {
    pub(crate) context: ScheduledDraftContext,
    pub(crate) open_verify_tokens: Option<Vec<u32>>,
    pub(crate) open_solo_tree: Option<MuseOpenSoloTree>,
    pub(crate) prefetched_tree_lattice: Option<PrefetchedTreeLattice>,
    /// True iff the previous solo verify-tree cycle accepted its full offered
    /// chain (`open.tree_len >= 4 && keep == open.tree_len`), enabling the
    /// solo CUDA Chain-32 SAM gate on the next cycle.
    pub(crate) last_full_accept: bool,
}

impl ScheduledDFlashState {
    pub(crate) fn logical_len(&self) -> i32 {
        self.context.logical_len()
    }

    pub(crate) fn has_open_verify(&self) -> bool {
        self.open_verify_tokens.is_some() || self.open_solo_tree.is_some()
    }

    pub(crate) fn clear_prefetched_tree_lattice(&mut self) {
        if self.prefetched_tree_lattice.take().is_some() {
            #[cfg(any(test, feature = "test-hooks"))]
            MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.set(c.get().saturating_add(1)));
        }
    }
}

pub struct MuseSpecPagedCache<'a>(&'a mut MuseGlimmerInner);

impl<'a> MuseSpecPagedCache<'a> {
    pub(crate) fn new(inner: &'a mut MuseGlimmerInner) -> Self {
        Self(inner)
    }
}

impl SpecPagedCache for MuseSpecPagedCache<'_> {
    fn reserve_lookahead(&mut self, seq: u32, rows: usize) -> std::result::Result<bool, String> {
        let paged = self.0.paged.as_mut().ok_or("Muse paged runtime missing")?;
        match paged.coordinator.reserve_rows_all(
            seq,
            u32::try_from(rows).map_err(|_| "verify width overflow")?,
        ) {
            Ok(_) => Ok(true),
            Err(error) if error.starts_with("context_length_exceeded:") => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn record_rows(&mut self, seq: u32, tokens: &[u32]) -> std::result::Result<(), String> {
        self.0
            .paged
            .as_mut()
            .ok_or("Muse paged runtime missing")?
            .coordinator
            .record_tokens_all(seq, tokens)
    }

    fn patch_recorded_tokens(
        &mut self,
        seq: u32,
        tokens: &[u32],
    ) -> std::result::Result<(), String> {
        self.0
            .paged
            .as_mut()
            .ok_or("Muse paged runtime missing")?
            .coordinator
            .patch_last_recorded_tokens_all(seq, tokens)
    }

    fn rollback_rows(&mut self, seq: u32, rows: usize) -> std::result::Result<(), String> {
        self.0
            .paged
            .as_mut()
            .ok_or("Muse paged runtime missing")?
            .coordinator
            .rollback_last_tokens_all(
                seq,
                u32::try_from(rows).map_err(|_| "rollback width overflow")?,
            )
    }

    fn settle_committed(&mut self, seq: u32, tokens: u64) -> std::result::Result<(), String> {
        let tokens = u32::try_from(tokens).map_err(|_| "committed frontier overflow")?;
        self.0
            .settle_paged_kv_step_for_verify_commit(seq, tokens)
            .map_err(|error| error.reason)
    }

    fn settle_captures_durable_state(&self) -> bool {
        true
    }

    fn frontier(&self, seq: u32) -> Option<SpecFrontier> {
        self.0.paged.as_ref()?.coordinator.spec_frontier(seq)
    }
}

#[inline]
fn scheduled_async_overlap_available() -> bool {
    crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available()
}

/// Target of a commit-time draft-state evaluation (used for per-lane fault isolation
/// and test-hook failure injection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitDraftEvalTarget {
    Batch,
    DraftWindow(SeqId),
    DraftContext(SeqId),
}

/// Phase of a commit-time draft-state evaluation hook invocation.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitDraftEvalPhase {
    /// Before submitting / executing the MLX eval call.
    PreEval,
    /// After the MLX eval call completed (simulates GPU completion-time failure).
    PostEval,
}

#[cfg(any(test, feature = "test-hooks"))]
type CommitDraftEvalHook =
    Box<dyn FnMut(CommitDraftEvalTarget, bool, CommitDraftEvalPhase) -> Result<()>>;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_COMMIT_DRAFT_EVAL_HOOK: std::cell::RefCell<Option<CommitDraftEvalHook>> =
        std::cell::RefCell::new(None);
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn set_commit_draft_eval_hook_for_test(
    hook: Option<Box<dyn FnMut(CommitDraftEvalTarget, bool, CommitDraftEvalPhase) -> Result<()>>>,
) {
    TEST_COMMIT_DRAFT_EVAL_HOOK.with(|slot| {
        *slot.borrow_mut() = hook;
    });
}

fn flush_commit_draft_arrays(
    arrays: &[&MxArray],
    async_overlap: bool,
    target: CommitDraftEvalTarget,
) -> Result<()> {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        let injected = TEST_COMMIT_DRAFT_EVAL_HOOK.with(|slot| {
            slot.borrow_mut()
                .as_mut()
                .map(|hook| hook(target, async_overlap, CommitDraftEvalPhase::PreEval))
        });
        if let Some(res) = injected {
            res?;
        }
    }

    if arrays.is_empty() {
        return Ok(());
    }
    let context = match target {
        CommitDraftEvalTarget::Batch => "muse_scheduled_commit_batch",
        CommitDraftEvalTarget::DraftWindow(_) => "muse_scheduled_commit_dw",
        CommitDraftEvalTarget::DraftContext(_) => "muse_scheduled_commit_ctx",
    };
    if async_overlap {
        MxArray::async_eval_arrays_with_context(arrays, context)?;
    } else {
        MxArray::eval_arrays_with_context(arrays, context)?;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    {
        let injected = TEST_COMMIT_DRAFT_EVAL_HOOK.with(|slot| {
            slot.borrow_mut()
                .as_mut()
                .map(|hook| hook(target, async_overlap, CommitDraftEvalPhase::PostEval))
        });
        if let Some(res) = injected {
            res?;
        }
    }

    Ok(())
}

fn collect_proposal_overlap_arrays<'a>(
    proposal: &'a DsparkProposal,
    draft_window: Option<&'a DraftContextWindow>,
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

fn build_wave_device_ids(
    rows: &[(PagedRaggedRow, Vec<u32>)],
    device_draft_ids: &[Option<&MxArray>],
) -> Result<MxArray> {
    let mut parts: Vec<MxArray> = Vec::with_capacity(rows.len() * 2);
    for ((_, ids), dev_opt) in rows.iter().zip(device_draft_ids) {
        if let Some(dev_ids) = dev_opt {
            parts.push(MxArray::from_int32(&[ids[0] as i32], &[1])?);
            let dev_len = dev_ids.shape_at(0)?;
            if dev_len > 0 {
                let dev_i32 = if dev_ids.dtype()? == DType::Int32 {
                    (*dev_ids).clone()
                } else {
                    dev_ids.astype(DType::Int32)?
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

impl MuseGlimmerInner {
    #[inline]
    pub(crate) fn is_int8_kv(&self) -> bool {
        matches!(self.kv_format, KvFormat::Int8)
    }

    #[inline]
    fn seq_cache_salt(&self, seq_id: SeqId, params_salt: Option<u64>) -> u64 {
        self.paged
            .as_ref()
            .and_then(|rt| rt.seq_cache_salt.get(&seq_id).copied())
            .or(params_salt)
            .unwrap_or(0)
    }

    fn with_wave_cost_model<R>(&self, f: impl FnOnce(&mut MuseWaveCostModel) -> R) -> R {
        let cuda = crate::accelerator::cuda_ops_available();
        let is_int8 = self.is_int8_kv();
        let mut guard = muse_wave_cost_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= 64 && !guard.contains_key(&self.model_id) {
            guard.clear();
        }
        let model = guard
            .entry(self.model_id)
            .or_insert_with(|| MuseWaveCostModel::new(cuda, is_int8));
        if model.cuda != cuda || model.is_int8_kv != is_int8 {
            *model = MuseWaveCostModel::new(cuda, is_int8);
        }
        f(model)
    }

    fn observe_wave_verify(
        &self,
        lanes: usize,
        total_rows: usize,
        elapsed_ms: f64,
        ctx_len: usize,
    ) {
        self.with_wave_cost_model(|m| m.observe_verify(lanes, total_rows, elapsed_ms, ctx_len));
    }

    fn observe_wave_propose(&self, lanes: usize, elapsed_ms: f64) {
        self.with_wave_cost_model(|m| m.observe_propose(lanes, elapsed_ms));
    }

    fn solo_tree_cost_model(&self, anchor_pos: u32, max_nodes: usize) -> TreeCostModel {
        if crate::accelerator::cuda_ops_available() {
            self.with_wave_cost_model(|m| {
                m.fit_solo_tree_cost_model(anchor_pos as usize, max_nodes)
            })
        } else {
            muse_tree_cost_model(anchor_pos, max_nodes, self.is_int8_kv())
        }
    }

    fn multi_lane_wave_cost(
        &self,
        lanes: usize,
        anchor_positions: &[u32],
    ) -> Option<(f64, Vec<f64>)> {
        if crate::accelerator::cuda_ops_available() {
            Some(self.with_wave_cost_model(|m| m.fit_multi_lane_wave_cost(lanes, anchor_positions)))
        } else {
            None
        }
    }

    fn gpu_tree_node_budget(
        &self,
        lanes: usize,
        anchor_pos: u32,
        cap: usize,
        lookup_len: usize,
    ) -> usize {
        if crate::accelerator::cuda_ops_available() {
            self.with_wave_cost_model(|m| {
                m.cuda_gpu_tree_node_budget(lanes, anchor_pos as usize, cap, lookup_len)
            })
        } else {
            muse_gpu_tree_max_nodes_for_ctx(anchor_pos, cap, self.is_int8_kv())
        }
    }

    pub(crate) fn clear_prefetched_multi_lane_tree_for(&mut self, seq_id: SeqId) {
        if let Some(ref mut pre) = self.prefetched_multi_lane_tree {
            if pre.entries.remove(&seq_id).is_some() {
                #[cfg(any(test, feature = "test-hooks"))]
                MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.set(c.get().saturating_add(1)));
            }
            if pre.entries.is_empty() {
                self.prefetched_multi_lane_tree = None;
            }
        }
    }

    pub(crate) fn clear_scheduled_dflash(&mut self) -> Result<()> {
        let open_tree_seqs: Vec<SeqId> = self
            .scheduled_dflash_states
            .iter()
            .filter_map(|(&seq_id, state)| state.open_solo_tree.is_some().then_some(seq_id))
            .collect();
        for seq_id in open_tree_seqs {
            self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
        }
        if let Some(open_multi) = self.open_multi_lane_tree.as_ref() {
            let seqs: Vec<SeqId> = open_multi.lanes.keys().copied().collect();
            self.abort_scheduled_multi_lane_verify_tree_dflash2(&seqs);
        }
        self.prefetched_multi_lane_tree = None;
        if let Some(batch) = self.scheduled_dflash_verify.take() {
            self.retract_verify_batch(batch)?;
        }
        self.scheduled_dflash_states.clear();
        Ok(())
    }

    /// Park a completed scheduled DFlash2 lane's context in `dflash2_turn_contexts`
    /// so Turn 2+ live continuations keep speculating with zero re-projection.
    pub(crate) fn park_scheduled_dflash(&mut self, seq: SeqId) {
        self.clear_prefetched_multi_lane_tree_for(seq);
        if self
            .open_multi_lane_tree
            .as_ref()
            .is_some_and(|w| w.lanes.contains_key(&seq))
        {
            self.abort_scheduled_multi_lane_verify_tree_dflash2(&[seq]);
            self.scheduled_dflash_states.remove(&seq);
            self.dflash2_turn_contexts.remove(&seq);
            return;
        }
        if self
            .scheduled_dflash_states
            .get(&seq)
            .is_some_and(|s| s.open_solo_tree.is_some())
        {
            self.abort_scheduled_solo_verify_tree_dflash2(seq);
            self.scheduled_dflash_states.remove(&seq);
            self.dflash2_turn_contexts.remove(&seq);
            return;
        }
        if let Some(mut state) = self.scheduled_dflash_states.remove(&seq)
            && !state.has_open_verify()
            && let ScheduledDraftContext::Dflash2(mut ctx) = state.context
        {
            state.prefetched_tree_lattice = None;
            ctx.cache.clear_pre_propose_handles();
            // Release SAM lookup heap before parking so idle contexts never hoard RAM.
            ctx.reset_lookup_for_turn();
            let mut arrays: Vec<&MxArray> = Vec::new();
            ctx.collect_arrays(&mut arrays);
            if let Some(ref rt) = self.paged
                && let Some(dw) = rt.draft_windows.get(&seq)
            {
                dw.collect_arrays(&mut arrays);
            }
            arrays.retain(|arr| !arr.is_available());
            let flush_ok = if arrays.is_empty() {
                true
            } else if scheduled_async_overlap_available() {
                MxArray::async_eval_arrays_with_context(&arrays, "muse_scheduled_park").is_ok()
            } else {
                MxArray::eval_arrays_with_context(&arrays, "muse_scheduled_park").is_ok()
            };
            if flush_ok {
                self.dflash2_turn_contexts.insert(seq, ctx);
            } else {
                self.dflash2_turn_contexts.remove(&seq);
                if let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(seq);
                }
            }
        }
    }

    pub(crate) fn release_scheduled_dflash_for(&mut self, seq: SeqId) {
        self.abort_scheduled_solo_verify_tree_dflash2(seq);
        self.abort_scheduled_multi_lane_verify_tree_dflash2(&[seq]);
        self.clear_prefetched_multi_lane_tree_for(seq);
        self.scheduled_dflash_states.remove(&seq);
        self.dflash2_turn_contexts.remove(&seq);
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn begin_scheduled_dflash(&mut self, seq: u32, position: u32) -> Result<bool> {
        self.begin_scheduled_dflash_inner(seq, position)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn begin_scheduled_dflash(&mut self, seq: u32, position: u32) -> Result<bool> {
        self.begin_scheduled_dflash_inner(seq, position)
    }

    fn begin_scheduled_dflash_inner(&mut self, seq: u32, position: u32) -> Result<bool> {
        if self.scheduled_dflash_verify.is_some() || self.open_multi_lane_tree.is_some() {
            return Err(Error::from_reason("cannot seed DFlash during verification"));
        }
        self.clear_prefetched_multi_lane_tree_for(seq);

        // 1. Muse-Glimmer 1.5 DFlash2 path (supports position == 0 AND position > 0!).
        if let Some(ref draft) = self.dflash2 {
            if position == 0 {
                self.dflash2_turn_contexts.remove(&seq);
                self.scheduled_dflash_states.insert(
                    seq,
                    ScheduledDFlashState {
                        context: ScheduledDraftContext::Dflash2(Box::new(MuseDflash2Context::new(
                            &draft.config,
                        ))),
                        open_verify_tokens: None,
                        open_solo_tree: None,
                        prefetched_tree_lattice: None,
                        last_full_accept: false,
                    },
                );
                return Ok(true);
            }

            // Already live at exact position (e.g. reused owner lane).
            if let Some(state) = self.scheduled_dflash_states.get_mut(&seq)
                && !state.has_open_verify()
                && state.logical_len() as u32 == position
            {
                state.clear_prefetched_tree_lattice();
                state.last_full_accept = false;
                if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                    ctx.invalidate_lookup_sync();
                }
                return Ok(true);
            }

            // Parked live context from previous turn at exact position (zero re-projection!).
            if let Some(ctx) = self.dflash2_turn_contexts.remove(&seq)
                && ctx.committed_len() as u32 == position
            {
                self.scheduled_dflash_states.insert(
                    seq,
                    ScheduledDFlashState {
                        context: ScheduledDraftContext::Dflash2(ctx),
                        open_verify_tokens: None,
                        open_solo_tree: None,
                        prefetched_tree_lattice: None,
                        last_full_accept: false,
                    },
                );
                return Ok(true);
            }

            // Restored from StateStore (RAM or SSD) or live 4-bit DraftContextWindow:
            // re-project the sliding draft KV ring (or `record_only` if the suffix alone
            // fills the entire DFlash2 sliding window) so Turn 2+ and prefix hits keep speculating!
            let restored = self
                .paged
                .as_mut()
                .and_then(|rt| rt.restored_draft_windows.remove(&seq))
                .filter(|r| r.depth == position);
            let lineage: Option<Vec<u32>> = self.paged.as_ref().and_then(|rt| {
                let tokens = rt.coordinator.full_adapter().request_tokens_for(seq)?;
                tokens.get(..position as usize).map(|s| s.to_vec())
            });
            if let Some(lineage) = lineage {
                if let Some(ref r) = restored
                    && r.suffix_len >= draft.config.sliding_window
                {
                    let mut ctx = MuseDflash2Context::new(&draft.config);
                    if ctx.record_only(&lineage).is_ok() {
                        self.scheduled_dflash_states.insert(
                            seq,
                            ScheduledDFlashState {
                                context: ScheduledDraftContext::Dflash2(Box::new(ctx)),
                                open_verify_tokens: None,
                                open_solo_tree: None,
                                prefetched_tree_lattice: None,
                                last_full_accept: false,
                            },
                        );
                        return Ok(true);
                    }
                }
                let live_covers = self
                    .paged
                    .as_ref()
                    .and_then(|rt| rt.draft_windows.get(&seq))
                    .is_some_and(|w| self.draft_window_covers_position(w, position));
                let snap_res: Result<Option<DraftContextWindow>> = if live_covers {
                    // Freeze a read-only snapshot BEFORE async restore so later
                    // `store_rows` writes into the live window cannot race with
                    // the in-flight async DFlash2 projection reads on Metal.
                    self.paged
                        .as_mut()
                        .and_then(|rt| rt.draft_windows.get_mut(&seq))
                        .map(DraftContextWindow::detach_snapshot)
                        .transpose()
                } else if let Some(packed) = restored.as_ref().and_then(|r| r.window.as_ref()) {
                    packed.to_window().map(Some)
                } else {
                    Ok(None)
                };
                let restore_res: Result<Option<MuseDflash2Context>> =
                    snap_res.and_then(|win_opt| {
                        let Some(win) = win_opt else {
                            return Ok(None);
                        };
                        MuseDflash2Context::restore_from_window_async(
                            &draft.config,
                            draft,
                            &win,
                            &lineage,
                            false,
                        )
                        .map(Some)
                    });
                match restore_res {
                    Ok(Some(ctx)) => {
                        self.scheduled_dflash_states.insert(
                            seq,
                            ScheduledDFlashState {
                                context: ScheduledDraftContext::Dflash2(Box::new(ctx)),
                                open_verify_tokens: None,
                                open_solo_tree: None,
                                prefetched_tree_lattice: None,
                                last_full_accept: false,
                            },
                        );
                        return Ok(true);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!(
                            seq,
                            position,
                            error = %err,
                            "Muse-Glimmer scheduled DFlash2 restore failed; continuing with scheduled AR"
                        );
                        if let Some(rt) = self.paged.as_mut() {
                            rt.invalidate_draft_window(seq);
                        }
                    }
                }
            }

            self.scheduled_dflash_states.remove(&seq);
            return Ok(false);
        }

        // 2. Legacy 1.0 DFlash path.
        if position != 0 {
            self.scheduled_dflash_states.remove(&seq);
            return Ok(false);
        }
        let draft = self
            .dflash
            .as_ref()
            .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
        self.scheduled_dflash_states.insert(
            seq,
            ScheduledDFlashState {
                context: ScheduledDraftContext::Legacy(DFlashContextCache::new_at(
                    &draft.config,
                    0,
                )),
                open_verify_tokens: None,
                open_solo_tree: None,
                prefetched_tree_lattice: None,
                last_full_accept: false,
            },
        );
        Ok(true)
    }

    pub(crate) fn restore_scheduled_dflash_handles(&mut self, seq: SeqId) {
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq)
            && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
        {
            ctx.cache.restore_pre_propose_handles();
        }
    }

    pub(crate) fn propose_scheduled_dflash(
        &mut self,
        seq: u32,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<DsparkProposal> {
        self.clear_prefetched_multi_lane_tree_for(seq);
        let (is_dflash2, res) = {
            let state = self
                .scheduled_dflash_states
                .get_mut(&seq)
                .ok_or_else(|| Error::from_reason("DFlash owner context missing"))?;
            state.clear_prefetched_tree_lattice();
            state.last_full_accept = false;
            match &mut state.context {
                ScheduledDraftContext::Dflash2(ctx) => {
                    ctx.invalidate_lookup_sync();
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    let mut view = MuseGlimmerTargetView {
                        embed_tokens: &self.embed_tokens,
                        lm_head: self.lm_head.as_ref(),
                    };
                    (
                        true,
                        ctx.propose_block(
                            draft, &mut view, anchor, max_drafts, params, rng, confidence,
                        ),
                    )
                }
                ScheduledDraftContext::Legacy(ctx) => {
                    let draft = self
                        .dflash
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
                    let prop = draft
                        .propose(
                            &self.embed_tokens,
                            self.lm_head.as_ref(),
                            &self.config.text_config,
                            ctx,
                            anchor,
                            max_drafts,
                            &params.sampling_config.unwrap_or_default(),
                            rng,
                        )
                        .map(|(draft_ids, draft_dists)| DsparkProposal {
                            draft_ids,
                            device_draft_ids: None,
                            device_draft_sparse: None,
                            draft_dists,
                            draft_sparse_dists: Vec::new(),
                            keep_probabilities: None,
                        });
                    (false, prop)
                }
            }
        };
        let res = match res {
            Ok(prop) => {
                let flush_res = if is_dflash2 && scheduled_async_overlap_available() {
                    let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(4);
                    let dw = self
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.draft_windows.get(&seq));
                    collect_proposal_overlap_arrays(&prop, dw, &mut submit_refs);
                    if submit_refs.is_empty() {
                        Ok(())
                    } else {
                        MxArray::async_eval_arrays_with_context(
                            &submit_refs,
                            "muse_scheduled_propose",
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
            self.restore_scheduled_dflash_handles(seq);
            self.scheduled_dflash_states.remove(&seq);
            self.dflash2_turn_contexts.remove(&seq);
        }
        res
    }

    pub(crate) fn propose_scheduled_dflash_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        if requests.len() <= 1 || self.dflash2.is_none() {
            return requests
                .iter_mut()
                .map(|req| {
                    self.propose_scheduled_dflash(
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

        let mut results: Vec<Option<Result<DsparkProposal>>> =
            (0..requests.len()).map(|_| None).collect();
        let mut extracted: Vec<(usize, SeqId, ScheduledDFlashState)> =
            Vec::with_capacity(requests.len());

        for (i, req) in requests.iter().enumerate() {
            self.clear_prefetched_multi_lane_tree_for(req.seq_id);
            match self.scheduled_dflash_states.remove(&req.seq_id) {
                None => {
                    results[i] = Some(Err(Error::from_reason("DFlash owner context missing")));
                }
                Some(state) if !matches!(state.context, ScheduledDraftContext::Dflash2(_)) => {
                    self.scheduled_dflash_states.insert(req.seq_id, state);
                    results[i] = Some(Err(Error::from_reason(
                        "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                    )));
                }
                Some(state) if req.max_drafts == 0 => {
                    self.scheduled_dflash_states.insert(req.seq_id, state);
                    results[i] = Some(Ok(empty_proposal()));
                }
                Some(mut state) => {
                    state.clear_prefetched_tree_lattice();
                    state.last_full_accept = false;
                    if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                        ctx.invalidate_lookup_sync();
                    }
                    extracted.push((i, req.seq_id, state));
                }
            }
        }

        if !extracted.is_empty() {
            let mut req_slots: Vec<Option<&mut ScheduledProposalRequest<'_>>> =
                requests.iter_mut().map(Some).collect();
            if let Some(ref draft) = self.dflash2 {
                let mut view = MuseGlimmerTargetView {
                    embed_tokens: &self.embed_tokens,
                    lm_head: self.lm_head.as_ref(),
                };
                for chunk in extracted.chunks_mut(MUSE_WAVE_LANES) {
                    if chunk.len() == 1 {
                        let (orig_idx, seq_id, state) = &mut chunk[0];
                        if let (ScheduledDraftContext::Dflash2(ctx), Some(req)) =
                            (&mut state.context, req_slots[*orig_idx].take())
                        {
                            let prop_res = ctx
                                .propose_block(
                                    draft,
                                    &mut view,
                                    req.anchor,
                                    req.max_drafts,
                                    req.params,
                                    req.rng,
                                    req.confidence,
                                )
                                .and_then(|prop| {
                                    if scheduled_async_overlap_available() {
                                        let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(4);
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
                                                "muse_scheduled_propose_batch",
                                            )?;
                                        }
                                    }
                                    Ok(prop)
                                });
                            if prop_res.is_err() {
                                ctx.cache.restore_pre_propose_handles();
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
                    {
                        let mut wave_indices = Vec::with_capacity(chunk.len());
                        let mut wave_lanes = Vec::with_capacity(chunk.len());
                        let mut wave_rngs: Vec<&mut dyn rand::Rng> =
                            Vec::with_capacity(chunk.len());
                        for ((orig_idx, _, state), req_opt) in
                            chunk.iter_mut().zip(chunk_reqs.iter_mut())
                        {
                            if let (ScheduledDraftContext::Dflash2(ctx), Some(req)) =
                                (&mut state.context, req_opt.as_deref_mut())
                            {
                                wave_indices.push(*orig_idx);
                                wave_lanes.push(BatchedMuseDflash2Lane {
                                    ctx,
                                    anchor_id: req.anchor,
                                    max_drafts: req.max_drafts,
                                    params: req.params,
                                    confidence: req.confidence,
                                });
                                wave_rngs.push(&mut *req.rng);
                            }
                        }
                        let prop_results = MuseDflash2Context::propose_blocks_batched(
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
                        let mut submitted_slots = Vec::with_capacity(chunk.len());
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
                                        submitted_slots.push(slot_idx);
                                    }
                                }
                            }
                            if submit_refs.is_empty() {
                                Ok(())
                            } else {
                                MxArray::async_eval_arrays_with_context(
                                    &submit_refs,
                                    "muse_scheduled_propose_batch",
                                )
                            }
                        };
                        if let Err(err) = flush_res {
                            for &slot_idx in &submitted_slots {
                                let (orig_idx, seq_id, state) = &mut chunk[slot_idx];
                                results[*orig_idx] =
                                    Some(Err(Error::from_reason(err.reason.clone())));
                                if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                                    ctx.cache.restore_pre_propose_handles();
                                }
                                if let Some(rt) = self.paged.as_mut() {
                                    rt.invalidate_draft_window(*seq_id);
                                }
                            }
                            for &slot_idx in &submitted_slots {
                                let (orig_idx, _, state) = &mut chunk[slot_idx];
                                if let (ScheduledDraftContext::Dflash2(ctx), Some(req)) =
                                    (&mut state.context, chunk_reqs[slot_idx].as_deref_mut())
                                {
                                    let solo = ctx.propose_block(
                                        draft,
                                        &mut view,
                                        req.anchor,
                                        req.max_drafts,
                                        req.params,
                                        &mut *req.rng,
                                        req.confidence,
                                    );
                                    if solo.is_err() {
                                        ctx.cache.restore_pre_propose_handles();
                                    }
                                    results[*orig_idx] = Some(solo);
                                }
                            }
                        }
                    }
                }
            } else {
                for &(orig_idx, _, _) in &extracted {
                    results[orig_idx] = Some(Err(Error::from_reason("DFlash2 is not loaded")));
                }
            }

            for (orig_idx, seq_id, state) in extracted {
                if results[orig_idx].as_ref().is_some_and(Result::is_ok) {
                    self.scheduled_dflash_states.insert(seq_id, state);
                } else {
                    self.dflash2_turn_contexts.remove(&seq_id);
                }
            }
        }

        results
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "Muse-Glimmer scheduled DFlash2 propose missing slot",
                    ))
                })
            })
            .collect()
    }

    #[allow(dead_code)]
    pub(crate) fn prefill_scheduled_dflash(
        &mut self,
        seq: u32,
        tokens: &[u32],
        position: u32,
        is_final: bool,
    ) -> Result<Option<MxArray>> {
        let ids = self
            .active_draft_tap_layers()
            .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?
            .to_vec();
        let mut tap = DsparkTap::new(&ids);
        let logits =
            self.run_paged_prefill_slice_opt(tokens, position, is_final, Some(&mut tap))?;
        let fused_opt = {
            let state = self
                .scheduled_dflash_states
                .get_mut(&seq)
                .ok_or_else(|| Error::from_reason("DFlash owner context missing"))?;
            match &mut state.context {
                ScheduledDraftContext::Dflash2(ctx) => {
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    ctx.append_taps(draft, &tap.captured, tokens)?
                }
                ScheduledDraftContext::Legacy(ctx) => {
                    let draft = self
                        .dflash
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
                    let fused = draft.fuse_context(&tap.captured)?;
                    let pos = ctx.logical_len();
                    ctx.append(draft, &fused, pos)?;
                    None
                }
            }
        };
        if let Some(fused) = fused_opt
            && self
                .paged
                .as_ref()
                .is_some_and(|rt| rt.seq_reuse_cache(seq))
        {
            self.record_fused_to_draft_window_best_effort(seq, position, &fused);
        }
        Ok(logits)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn verify_scheduled_dflash(
        &mut self,
        rows: &[ScheduledVerifyRow],
    ) -> Result<MxArray> {
        self.verify_scheduled_rows(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn verify_scheduled_dflash(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        self.verify_scheduled_rows(rows)
    }

    pub(crate) fn verify_scheduled_dflash_device(
        &mut self,
        rows: &[ScheduledVerifyRow],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        self.verify_scheduled_rows_device(rows, device_draft_ids, greedy_argmax)
    }

    pub(crate) fn patch_scheduled_dflash_verify_tokens(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> Result<()> {
        self.patch_scheduled_verify_tokens(seq_id, tokens)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_dflash(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dflash_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_dflash(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dflash_inner(rows)
    }

    fn commit_scheduled_dflash_inner(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_flushed_dflash_seqs.clear();
        let results = self.commit_scheduled_rows(rows)?;
        let flushed_ctx = std::mem::take(&mut self.commit_flushed_dflash_seqs);
        let async_overlap = scheduled_async_overlap_available();
        let pending_pool_writes = if async_overlap {
            self.collect_pending_pool_write_arrays()
        } else {
            Vec::new()
        };
        if self.dflash2.is_some() {
            let active_spec = rows
                .iter()
                .zip(&results)
                .filter(|(r, res)| {
                    res.is_ok()
                        && r.keep > 0
                        && self.scheduled_dflash_states.contains_key(&r.seq_id)
                })
                .count();
            let any_err = rows
                .iter()
                .zip(&results)
                .any(|(r, res)| res.is_err() && r.keep > 0);
            let defer_solo = async_overlap && active_spec == 1 && !any_err;

            struct EvalLane {
                seq_id: SeqId,
                has_pending_dw: bool,
                has_pending_ctx: bool,
            }

            let mut candidate_lanes: Vec<EvalLane> = Vec::new();
            let mut arrays: Vec<&MxArray> = Vec::with_capacity(pending_pool_writes.len() + 16);
            for arr in &pending_pool_writes {
                if !arr.is_available() {
                    arrays.push(arr);
                }
            }
            for (row, res) in rows.iter().zip(&results) {
                if res.is_err() || row.keep == 0 {
                    continue;
                }
                let state = self.scheduled_dflash_states.get(&row.seq_id);
                if defer_solo && state.is_some() {
                    continue;
                }
                let dw_start = arrays.len();
                if let Some(ref rt) = self.paged
                    && let Some(dw) = rt.draft_windows.get(&row.seq_id)
                {
                    dw.collect_arrays(&mut arrays);
                }
                let has_pending_dw = arrays[dw_start..].iter().any(|arr| !arr.is_available());
                let ctx_start = arrays.len();
                if !flushed_ctx.contains(&row.seq_id)
                    && let Some(state) = state
                {
                    state.context.collect_arrays(&mut arrays);
                }
                let has_pending_ctx = arrays[ctx_start..].iter().any(|arr| !arr.is_available());
                if has_pending_dw || has_pending_ctx {
                    candidate_lanes.push(EvalLane {
                        seq_id: row.seq_id,
                        has_pending_dw,
                        has_pending_ctx,
                    });
                }
            }
            arrays.retain(|arr| !arr.is_available());
            let batch_async = async_overlap;
            if !arrays.is_empty()
                && let Err(batch_err) =
                    flush_commit_draft_arrays(&arrays, batch_async, CommitDraftEvalTarget::Batch)
            {
                // Target KV commits ALREADY succeeded before draft state eval! Keep the
                // single fast batched async eval on the happy path; on failure, submit
                // target KV pool writes independently and isolate draft state per lane
                // synchronously, invalidating ONLY failing draft state while preserving
                // every lane's already-committed target KV `Ok(())` result.
                tracing::warn!(
                    error = %batch_err,
                    lanes = candidate_lanes.len(),
                    "Muse-Glimmer batched draft-state commit eval failed; isolating per lane"
                );
                if !pending_pool_writes.is_empty() {
                    self.submit_pending_pool_writes_async("muse_scheduled_commit_kv_fallback")?;
                }
                for lane in candidate_lanes {
                    if lane.has_pending_dw {
                        let dw_err = self
                            .paged
                            .as_ref()
                            .and_then(|rt| rt.draft_windows.get(&lane.seq_id))
                            .and_then(|dw| {
                                let mut lane_arrays: Vec<&MxArray> = Vec::new();
                                dw.collect_arrays(&mut lane_arrays);
                                flush_commit_draft_arrays(
                                    &lane_arrays,
                                    false,
                                    CommitDraftEvalTarget::DraftWindow(lane.seq_id),
                                )
                                .err()
                            });
                        if let Some(err) = dw_err {
                            tracing::warn!(
                                seq_id = lane.seq_id,
                                error = %err,
                                "Muse-Glimmer optional draft-window commit eval failed; \
                                 invalidating window while keeping lane alive"
                            );
                            if let Some(rt) = self.paged.as_mut() {
                                rt.invalidate_draft_window(lane.seq_id);
                            }
                        }
                    }
                    if lane.has_pending_ctx {
                        let ctx_err =
                            self.scheduled_dflash_states
                                .get(&lane.seq_id)
                                .and_then(|state| {
                                    let mut lane_arrays: Vec<&MxArray> = Vec::new();
                                    state.context.collect_arrays(&mut lane_arrays);
                                    flush_commit_draft_arrays(
                                        &lane_arrays,
                                        false,
                                        CommitDraftEvalTarget::DraftContext(lane.seq_id),
                                    )
                                    .err()
                                });
                        if let Some(err) = ctx_err {
                            tracing::warn!(
                                seq_id = lane.seq_id,
                                error = %err,
                                "Muse-Glimmer draft-context commit eval failed after target KV \
                                 commit; invalidating only failing lane's draft state while \
                                 preserving target commit"
                            );
                            self.scheduled_dflash_states.remove(&lane.seq_id);
                            self.dflash2_turn_contexts.remove(&lane.seq_id);
                            if let Some(rt) = self.paged.as_mut() {
                                rt.invalidate_draft_window(lane.seq_id);
                            }
                        }
                    }
                }
            }
        } else if !pending_pool_writes.is_empty() {
            self.submit_pending_pool_writes_async("muse_scheduled_commit_kv_async")?;
        }
        Ok(results)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn scheduled_dflash_context_len(&self, seq: u32) -> Option<i32> {
        self.scheduled_dflash_states
            .get(&seq)
            .map(ScheduledDFlashState::logical_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prefetched_tree_lattice_key(&self, seq: u32) -> Option<(u32, u32)> {
        self.scheduled_dflash_states
            .get(&seq)
            .and_then(|s| s.prefetched_tree_lattice.as_ref())
            .map(|p| (p.anchor, p.committed))
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_open_solo_tree_for_test(&self, seq: u32) -> bool {
        self.scheduled_dflash_states
            .get(&seq)
            .is_some_and(|s| s.open_solo_tree.is_some())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn scheduled_dflash_frontier(&mut self, seq: u32) -> Option<SpecFrontier> {
        self.verify_cache().frontier(seq)
    }

    /// Execute ragged `[sum(query_len), 1, H]` verification with cross-layer fused
    /// sandwich norms (`0..50` and into `self.final_norm` on layer `51`), supporting
    /// device-resident draft IDs and fused zero-DRAM greedy argmax.
    fn run_packed_target_inner(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let tap_layers = self
            .active_draft_tap_layers()
            .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?
            .to_vec();
        let has_device = device_draft_ids.iter().any(Option::is_some);
        let total_rows_usize: usize = rows.iter().map(|(row, _)| row.query_len as usize).sum();
        let mut tokens = if has_device {
            Vec::new()
        } else {
            Vec::with_capacity(total_rows_usize)
        };
        let mut positions = Vec::with_capacity(total_rows_usize);
        let mut metadata = Vec::with_capacity(rows.len());
        for (row, ids) in rows {
            if ids.is_empty() || ids.len() != row.query_len as usize {
                return Err(Error::from_reason("invalid Muse verifier width"));
            }
            metadata.push(*row);
            if !has_device {
                tokens.extend_from_slice(ids);
            }
            for offset in 0..row.query_len {
                positions.push(
                    row.first_logical_position
                        .checked_add(offset)
                        .and_then(|p| i32::try_from(p).ok())
                        .ok_or_else(|| Error::from_reason("Muse verifier position overflow"))?,
                );
            }
        }
        for (row, ids) in rows {
            if let Some(state) = self.scheduled_dflash_states.get_mut(&row.seq_id) {
                state.open_verify_tokens = Some(ids.clone());
            }
        }

        let total_rows = total_rows_usize as i64;
        let input = if has_device {
            build_wave_device_ids(rows, device_draft_ids)?.reshape(&[total_rows, 1])?
        } else {
            MxArray::from_uint32(&tokens, &[total_rows, 1])?
        };
        let offsets = MxArray::from_int32(&positions, &[total_rows])?;
        let hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(&input)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let mut taps = Vec::with_capacity(tap_layers.len());
        let n_layers = self.layers.len();

        let normed_final = if n_layers == 0 {
            self.final_norm.forward(&hidden)?
        } else {
            // Hoist per-KV-group ragged write slot mappings ONCE per wave (2 groups
            // instead of 52 layers × N requests + 52 `eval_arrays` stalls).
            let group_slot_mappings = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let num_groups = paged.decode_windows.len();
                let mut mappings: Vec<Option<(MxArray, u32)>> = vec![None; num_groups];
                for route in paged.routes.iter().take(n_layers) {
                    let gid = route.group_id;
                    if gid >= num_groups {
                        return Err(Error::from_reason(format!(
                            "Muse layer route group_id {gid} out of bounds ({num_groups})"
                        )));
                    }
                    if mappings[gid].is_none() {
                        let adapter = paged
                            .coordinator
                            .adapter_mut(gid)
                            .map_err(Error::from_reason)?;
                        mappings[gid] = Some(
                            adapter
                                .build_ragged_slot_mapping(&metadata)
                                .map_err(Error::from_reason)?,
                        );
                    }
                }
                mappings
            };

            let layer0: &MuseGlimmerDecoderLayer = unsafe { &*self.layers.as_ptr() };
            let normed0 = layer0.input_layernorm().forward(&hidden)?;
            let mut pending = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let (group_id, paged_idx) = {
                    let route = paged
                        .routes
                        .first()
                        .ok_or_else(|| Error::from_reason("Muse layer route missing"))?;
                    (route.group_id, route.physical_layer_ordinal as u32)
                };
                let window: PagedWindowSlot = paged.decode_windows[group_id];
                let slot_mapping = group_slot_mappings[group_id]
                    .as_ref()
                    .map(|(arr, total)| (arr, *total));
                let adapter = paged
                    .coordinator
                    .adapter_mut(group_id)
                    .map_err(Error::from_reason)?;
                layer0.forward_paged_ragged_pre_normed_pending_with_slot_mapping(
                    &hidden,
                    &normed0,
                    adapter,
                    paged_idx,
                    &metadata,
                    &offsets,
                    window,
                    self.row_exact_decode_projections,
                    slot_mapping,
                )?
            };

            for index in 1..n_layers {
                let prev_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index - 1) };
                let curr_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index) };
                let (prev_out, next_normed) = prev_layer
                    .fuse_post_ffn_with_next_norm(&pending, curr_layer.input_layernorm())?;
                if tap_layers.binary_search(&(index - 1)).is_ok() {
                    taps.push(prev_out.clone());
                }
                // Early-submit CB #0 after layers `0..8` on Metal so the GPU starts executing
                // target verify layers while the CPU encodes the remaining layers. Skip on
                // CUDA where splitting the 1D wave graph at Layer 8 adds CPU dispatch overhead
                // inside `mtp_verify_dispatch` without hiding GPU time.
                if index == 8
                    && n_layers > 16
                    && crate::accelerator::supports_async_overlap()
                    && !crate::accelerator::cuda_ops_available()
                {
                    MxArray::async_eval_arrays_with_context(
                        &[&prev_out, &next_normed],
                        "muse_packed_target_early_submit",
                    )?;
                }
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let (group_id, paged_idx) = {
                    let route = paged
                        .routes
                        .get(index)
                        .ok_or_else(|| Error::from_reason("Muse layer route missing"))?;
                    (route.group_id, route.physical_layer_ordinal as u32)
                };
                let window: PagedWindowSlot = paged.decode_windows[group_id];
                let slot_mapping = group_slot_mappings[group_id]
                    .as_ref()
                    .map(|(arr, total)| (arr, *total));
                let adapter = paged
                    .coordinator
                    .adapter_mut(group_id)
                    .map_err(Error::from_reason)?;
                pending = curr_layer.forward_paged_ragged_pre_normed_pending_with_slot_mapping(
                    &prev_out,
                    &next_normed,
                    adapter,
                    paged_idx,
                    &metadata,
                    &offsets,
                    window,
                    self.row_exact_decode_projections,
                    slot_mapping,
                )?
            }

            let last_idx = n_layers - 1;
            let last_layer: &MuseGlimmerDecoderLayer =
                unsafe { &*self.layers.as_ptr().add(last_idx) };
            let (last_h, normed) =
                last_layer.fuse_post_ffn_with_next_norm(&pending, &self.final_norm)?;
            if tap_layers.binary_search(&last_idx).is_ok() {
                taps.push(last_h);
            }
            normed
        };

        if taps.len() != tap_layers.len() {
            return Err(Error::from_reason("Muse verifier missed DFlash taps"));
        }

        let output = if greedy_argmax {
            self.project_logits_greedy_argmax(&normed_final)?
        } else if self.row_exact_decode_projections {
            crate::models::muse_glimmer::row_exact::forward_owner_spans(
                &normed_final,
                &metadata,
                |span| self.project_logits_from_normed(span),
            )?
        } else {
            self.project_logits_from_normed(&normed_final)?
        };
        Ok((output, taps))
    }

    /// True when this `MuseGlimmerInner` can execute 16-row GPU (Metal or CUDA)
    /// solo verify trees (`paged_prefill_attention_tree` + in-place
    /// `compact_kv_path_all` over vLLM BF16 SWA and INT8/BF16 Full KV pools).
    pub(crate) fn supports_metal_solo_verify_tree(&self) -> bool {
        let gpu_ok = (cfg!(target_os = "macos") && crate::accelerator::host_has_metal())
            || crate::accelerator::cuda_ops_available();
        if !gpu_ok || self.dflash2.is_none() {
            return false;
        }
        let text = &self.config.text_config;
        if text.num_key_value_heads == 0
            || !text
                .num_attention_heads
                .is_multiple_of(text.num_key_value_heads)
            || !matches!(
                text.num_attention_heads / text.num_key_value_heads,
                4 | 6 | 8 | 16
            )
            || !matches!(text.head_dim, 128 | 256)
        {
            return false;
        }
        let Some(rt) = self.paged.as_ref() else {
            return false;
        };
        if rt.routes.len() < self.layers.len() {
            return false;
        }
        for gid in 0..rt.coordinator.groups().len() {
            let Ok(adapter) = rt.coordinator.adapter(gid) else {
                return false;
            };
            if !adapter.paged_prefill_attention_supported() {
                return false;
            }
            if !matches!(adapter.block_size(), 16 | 32) {
                return false;
            }
            let layout = adapter.layer_kv_pool().layout();
            if layout.keys_token_major || layout.values_token_major {
                return false;
            }
            if !matches!(
                adapter.layer_kv_pool().cache_dtype(),
                mlx_paged_attn::metal::MetalDtype::BFloat16
                    | mlx_paged_attn::metal::MetalDtype::Int8
            ) {
                return false;
            }
        }
        true
    }

    /// Reserve `rows` speculative lookahead slots atomically across all KV
    /// groups without growing outside the governor.
    fn try_reserve_solo_tree_lookahead(&mut self, seq_id: SeqId, rows: usize) -> Result<bool> {
        MuseSpecPagedCache::new(self)
            .reserve_lookahead(seq_id, rows)
            .map_err(Error::from_reason)
    }

    /// Execute a single-sequence `1..=16`-row target verify-tree forward pass
    /// directly from device-resident GPU arrays (`input_tokens_2d: [T, 1] UInt32`,
    /// `offsets: [T] Int32`, optional `[T, 2]` UInt32 `tree_rows`) with zero CPU
    /// Execute a single-sequence `1..=16`-row verify-tree (or `1..=32`-row 1D
    /// causal chain when `tree_rows.is_none()`) target forward pass through
    /// final RMSNorm, returning `(normed_2d [T, H], taps)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_scheduled_verify_tree_normed_device(
        &mut self,
        seq_id: SeqId,
        anchor_pos: u32,
        input_tokens_2d: &MxArray,
        offsets: &MxArray,
        tree_rows: Option<&MxArray>,
        tree_len: usize,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let max_len = if tree_rows.is_some() {
            MAX_TREE_NODES
        } else {
            MUSE_CHAIN32_MAX_NODES
        };
        if tree_len == 0 || tree_len > max_len {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer solo verify tree invalid tree_len={tree_len} (expected 1..={max_len})"
            )));
        }
        let total_rows = tree_len as i64;
        if input_tokens_2d.ndim()? != 2
            || input_tokens_2d.shape_at(0)? != total_rows
            || input_tokens_2d.shape_at(1)? != 1
        {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer solo verify tree input_tokens_2d must be [{total_rows}, 1], got {:?}",
                input_tokens_2d.shape()?.as_ref()
            )));
        }
        if offsets.ndim()? != 1
            || offsets.shape_at(0)? != total_rows
            || offsets.dtype()? != DType::Int32
        {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer solo verify tree offsets must be Int32 [{total_rows}], got {:?} {:?}",
                offsets.dtype()?,
                offsets.shape()?.as_ref()
            )));
        }
        let tap_layers = self
            .active_draft_tap_layers()
            .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?
            .to_vec();
        let metadata = [PagedRaggedRow {
            seq_id,
            first_logical_position: anchor_pos,
            query_len: tree_len as u32,
        }];
        let hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(input_tokens_2d)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let hidden_dim = hidden.shape_at(2)?;
        let mut taps = Vec::with_capacity(tap_layers.len());
        let n_layers = self.layers.len();

        let normed_final = if n_layers == 0 {
            self.final_norm.forward(&hidden)?
        } else {
            let group_slot_mappings = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let num_groups = paged.decode_windows.len();
                let mut mappings: Vec<Option<(MxArray, u32)>> = vec![None; num_groups];
                for route in paged.routes.iter().take(n_layers) {
                    let gid = route.group_id;
                    if gid >= num_groups {
                        return Err(Error::from_reason(format!(
                            "Muse layer route group_id {gid} out of bounds ({num_groups})"
                        )));
                    }
                    if mappings[gid].is_none() {
                        let adapter = paged
                            .coordinator
                            .adapter_mut(gid)
                            .map_err(Error::from_reason)?;
                        mappings[gid] = Some(
                            adapter
                                .build_ragged_slot_mapping(&metadata)
                                .map_err(Error::from_reason)?,
                        );
                    }
                }
                mappings
            };

            let layer0: &MuseGlimmerDecoderLayer = unsafe { &*self.layers.as_ptr() };
            let normed0 = layer0.input_layernorm().forward(&hidden)?;
            let mut pending = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let (group_id, paged_idx) = {
                    let route = paged
                        .routes
                        .first()
                        .ok_or_else(|| Error::from_reason("Muse layer route missing"))?;
                    (route.group_id, route.physical_layer_ordinal as u32)
                };
                let window: PagedWindowSlot = paged.decode_windows[group_id];
                let slot_mapping = group_slot_mappings[group_id]
                    .as_ref()
                    .map(|(arr, total)| (arr, *total));
                let adapter = paged
                    .coordinator
                    .adapter_mut(group_id)
                    .map_err(Error::from_reason)?;
                layer0.forward_paged_ragged_pre_normed_pending_with_slot_mapping_tree(
                    &hidden,
                    &normed0,
                    adapter,
                    paged_idx,
                    &metadata,
                    offsets,
                    window,
                    self.row_exact_decode_projections,
                    slot_mapping,
                    tree_rows,
                )?
            };

            for index in 1..n_layers {
                let prev_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index - 1) };
                let curr_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index) };
                let (prev_out, next_normed) = prev_layer
                    .fuse_post_ffn_with_next_norm(&pending, curr_layer.input_layernorm())?;
                if tap_layers.binary_search(&(index - 1)).is_ok() {
                    taps.push(prev_out.reshape(&[total_rows, hidden_dim])?);
                }
                // Early-submit CB #0 after layers `0..8` on Metal so the GPU starts executing
                // target verify layers while the CPU encodes the remaining layers
                // (`prev_out` carries transitive dataflow edges through every layer
                // `0..8`'s KV pool write, prefill workspace, and optional `select_tree`).
                // Skip on CUDA so 52-layer verify captures as ONE single CUDA Graph instead
                // of splitting into 2 graphs!
                if index == 8
                    && n_layers > 16
                    && scheduled_async_overlap_available()
                    && !crate::accelerator::cuda_ops_available()
                {
                    MxArray::async_eval_arrays_with_context(
                        &[&prev_out, &next_normed],
                        "muse_verify_tree_early_submit",
                    )?;
                }
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let (group_id, paged_idx) = {
                    let route = paged
                        .routes
                        .get(index)
                        .ok_or_else(|| Error::from_reason("Muse layer route missing"))?;
                    (route.group_id, route.physical_layer_ordinal as u32)
                };
                let window: PagedWindowSlot = paged.decode_windows[group_id];
                let slot_mapping = group_slot_mappings[group_id]
                    .as_ref()
                    .map(|(arr, total)| (arr, *total));
                let adapter = paged
                    .coordinator
                    .adapter_mut(group_id)
                    .map_err(Error::from_reason)?;
                pending = curr_layer
                    .forward_paged_ragged_pre_normed_pending_with_slot_mapping_tree(
                        &prev_out,
                        &next_normed,
                        adapter,
                        paged_idx,
                        &metadata,
                        offsets,
                        window,
                        self.row_exact_decode_projections,
                        slot_mapping,
                        tree_rows,
                    )?;
            }

            let last_idx = n_layers - 1;
            let last_layer: &MuseGlimmerDecoderLayer =
                unsafe { &*self.layers.as_ptr().add(last_idx) };
            let (last_h, normed) =
                last_layer.fuse_post_ffn_with_next_norm(&pending, &self.final_norm)?;
            if tap_layers.binary_search(&last_idx).is_ok() {
                taps.push(last_h.reshape(&[total_rows, hidden_dim])?);
            }
            normed
        };

        if taps.len() != tap_layers.len() {
            return Err(Error::from_reason(
                "Muse-Glimmer solo verify tree missed DFlash2 taps",
            ));
        }
        let normed_2d = normed_final.reshape(&[total_rows, hidden_dim])?;
        Ok((normed_2d, taps))
    }

    /// sync, cross-layer fused sandwich norms, wave-hoisted per-group
    /// `slot_mapping`, and tap capture (returned as 2D `[T, H]` tensors).
    ///
    /// - When `greedy_argmax == true`: returns `[T]` Int32 argmax IDs.
    /// - When `greedy_argmax == false`: returns `[T, V]` softcapped logits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_scheduled_verify_tree_forward_device(
        &mut self,
        seq_id: SeqId,
        anchor_pos: u32,
        input_tokens_2d: &MxArray,
        offsets: &MxArray,
        tree_rows: Option<&MxArray>,
        tree_len: usize,
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let (normed_2d, taps) = self.run_scheduled_verify_tree_normed_device(
            seq_id,
            anchor_pos,
            input_tokens_2d,
            offsets,
            tree_rows,
            tree_len,
        )?;
        let output = self.project_logits_from_normed_2d(&normed_2d, greedy_argmax)?;
        Ok((output, taps))
    }

    /// Execute a single-sequence `1..=16`-row verify-tree (or `1..=32`-row 1D
    /// causal chain when `tree_rows.is_none()`) target forward pass from host
    /// `tree_tokens` and `depths` through final RMSNorm.
    pub(crate) fn run_scheduled_verify_tree_normed(
        &mut self,
        seq_id: SeqId,
        anchor_pos: u32,
        tree_tokens: &[u32],
        depths: &[i32],
        tree_rows: Option<&MxArray>,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let tree_len = tree_tokens.len();
        let max_len = if tree_rows.is_some() {
            MAX_TREE_NODES
        } else {
            MUSE_CHAIN32_MAX_NODES
        };
        if tree_len == 0 || tree_len > max_len || depths.len() != tree_len {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer solo verify tree invalid dimensions: tokens={tree_len} (max={max_len}), depths={}",
                depths.len()
            )));
        }
        let mut positions = Vec::with_capacity(tree_len);
        for &d in depths {
            let d_u32 = u32::try_from(d).map_err(|_| {
                Error::from_reason(format!("Muse-Glimmer verify tree negative depth {d}"))
            })?;
            let pos = anchor_pos
                .checked_add(d_u32)
                .and_then(|p| i32::try_from(p).ok())
                .ok_or_else(|| Error::from_reason("Muse-Glimmer verify tree position overflow"))?;
            positions.push(pos);
        }
        let total_rows = tree_len as i64;
        let input = MxArray::from_uint32(tree_tokens, &[total_rows, 1])?;
        let offsets = MxArray::from_int32(&positions, &[total_rows])?;
        self.run_scheduled_verify_tree_normed_device(
            seq_id, anchor_pos, &input, &offsets, tree_rows, tree_len,
        )
    }

    /// Execute a single-sequence `1..=16`-row target verify-tree forward pass
    /// from host `tree_tokens` and `depths` by uploading to device arrays and
    /// delegating to [`Self::run_scheduled_verify_tree_forward_device`].
    pub(crate) fn run_scheduled_verify_tree_forward(
        &mut self,
        seq_id: SeqId,
        anchor_pos: u32,
        tree_tokens: &[u32],
        depths: &[i32],
        tree_rows: Option<&MxArray>,
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let (normed_2d, taps) = self.run_scheduled_verify_tree_normed(
            seq_id,
            anchor_pos,
            tree_tokens,
            depths,
            tree_rows,
        )?;
        let output = self.project_logits_from_normed_2d(&normed_2d, greedy_argmax)?;
        Ok((output, taps))
    }

    /// Attempt one scheduled 16-row solo Metal verify-tree cycle (+ SAM prompt
    /// lookup) for BOTH greedy (`temperature <= 0`) and sampled (`temperature > 0`)
    /// turns. Returns `Ok(None)` BEFORE mutating RNG or KV state whenever any
    /// precondition misses, falling straight through to the 1D speculative wave.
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

    fn clear_prefetched_tree_lattice(&mut self, seq_id: SeqId) {
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
            state.clear_prefetched_tree_lattice();
        }
    }

    /// Kick any unevaluated optional `draft_window` async so consecutive solo
    /// tree cycles never accumulate unbounded lazy graph depth.
    fn flush_solo_tree_draft_window_async(&mut self, seq_id: SeqId) {
        if !scheduled_async_overlap_available() {
            return;
        }
        let mut dw_refs: Vec<&MxArray> = Vec::with_capacity(2);
        if let Some(ref rt) = self.paged
            && let Some(dw) = rt.draft_windows.get(&seq_id)
        {
            dw.collect_arrays(&mut dw_refs);
        }
        dw_refs.retain(|arr| !arr.is_available());
        if !dw_refs.is_empty()
            && let Err(err) = MxArray::async_eval_arrays_with_context(
                &dw_refs,
                "muse_scheduled_solo_tree_draft_window",
            )
        {
            tracing::warn!(
                seq_id,
                error = %err,
                "Muse-Glimmer solo tree: flushing optional draft window failed; invalidating"
            );
            if let Some(rt) = self.paged.as_mut() {
                rt.invalidate_draft_window(seq_id);
            }
        }
    }

    fn try_verify_scheduled_solo_tree_dflash2_inner(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        // 1. Check all preconditions BEFORE mutating RNG or KV state.
        if !muse_verify_tree_enabled() {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        }
        let Some(draft_block_size) = self.dflash2.as_ref().map(|d| d.config.block_size) else {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        };
        let sampling_cfg = req.params.sampling_config.unwrap_or_default();
        let temperature = sampling_cfg.temperature.unwrap_or(1.0);
        let penalties_no_op = req.params.repetition_penalty == 1.0
            && req.params.presence_penalty == 0.0
            && req.params.frequency_penalty == 0.0;
        let is_greedy = is_greedy_temperature(temperature) && penalties_no_op;
        let is_sampled =
            !is_greedy_temperature(temperature) && sampled_tree_params_supported(req.params);
        if (!is_greedy && !is_sampled) || req.max_nodes < 2 || req.max_depth < 1 {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        }
        if req.params.mtp_depth < draft_block_size.max(1) {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        }
        if self.scheduled_dflash_verify.is_some()
            || self.open_multi_lane_tree.is_some()
            || !self.supports_metal_solo_verify_tree()
        {
            self.clear_prefetched_tree_lattice(req.seq_id);
            self.clear_prefetched_multi_lane_tree_for(req.seq_id);
            return Ok(None);
        }
        {
            let Some(state) = self.scheduled_dflash_states.get(&req.seq_id) else {
                return Ok(None);
            };
            if state.has_open_verify()
                || !matches!(state.context, ScheduledDraftContext::Dflash2(_))
                || state.logical_len() as u32 != req.first_position
            {
                self.clear_prefetched_tree_lattice(req.seq_id);
                return Ok(None);
            }
        }
        let anchor_pos = {
            let Some(rt) = self.paged.as_ref() else {
                self.clear_prefetched_tree_lattice(req.seq_id);
                return Ok(None);
            };
            let frontier_ok = rt
                .coordinator
                .spec_frontier(req.seq_id)
                .is_some_and(|f| f.attn_tokens == u64::from(req.first_position));
            if !frontier_ok {
                self.clear_prefetched_tree_lattice(req.seq_id);
                return Ok(None);
            }
            rt.coordinator
                .request_token_count_all(req.seq_id)
                .map_err(Error::from_reason)?
        };
        if anchor_pos != req.first_position {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        }

        // 2. Promote `MultiLaneDecodeAhead` -> solo `DecodeAhead` when transitioning
        //    from a multi-lane wave down to a solo surviving lane, then perform
        //    O(1) SAM sync skip when length, salt, and trailing tokens match!
        let seq_salt = self.seq_cache_salt(req.seq_id, Some(req.params.cache_salt));
        let prefetched = self
            .scheduled_dflash_states
            .get_mut(&req.seq_id)
            .and_then(|state| state.prefetched_tree_lattice.take())
            .or_else(|| {
                let promoted = self.prefetched_multi_lane_tree.as_mut().and_then(|pre| {
                    let remaining_before = pre.entries.len() as u32;
                    let entry = pre.entries.remove(&req.seq_id)?;
                    let empty_after = pre.entries.is_empty();
                    let share = if empty_after || remaining_before <= 1 {
                        std::mem::take(&mut pre.build_elapsed)
                    } else {
                        let s = pre.build_elapsed / remaining_before;
                        pre.build_elapsed = pre.build_elapsed.saturating_sub(s);
                        s
                    };
                    Some((
                        PrefetchedTreeLattice {
                            anchor: entry.anchor,
                            committed: entry.committed,
                            block_size: entry.block_size,
                            candidates: entry.candidates,
                            scores: entry.scores,
                            build_elapsed: share,
                            lookup_synced_len: entry.lookup_synced_len,
                            lookup_tail_len: entry.lookup_tail_len,
                            cache_salt: entry.cache_salt,
                        },
                        empty_after,
                    ))
                });
                if let Some((p, empty_after)) = promoted {
                    if empty_after {
                        self.prefetched_multi_lane_tree = None;
                    }
                    Some(p)
                } else {
                    None
                }
            });
        self.clear_prefetched_multi_lane_tree_for(req.seq_id);
        let mut matched_prefetch = match prefetched {
            Some(pre)
                if pre.anchor == req.anchor
                    && pre.committed == req.first_position
                    && pre.block_size == draft_block_size =>
            {
                Some(pre)
            }
            Some(_stale) => {
                #[cfg(any(test, feature = "test-hooks"))]
                MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.set(c.get().saturating_add(1)));
                None
            }
            None => None,
        };

        let lookup_enabled = muse_tree_lookup_enabled();
        let fixed_rows = muse_tree_fixed_rows();
        if lookup_enabled {
            let tokenizer = self.tokenizer.as_deref();
            if let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id)
                && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
            {
                let (synced_len, tail_len, salt_ok) = match matched_prefetch.as_ref() {
                    Some(pre) => (
                        pre.lookup_synced_len,
                        pre.lookup_tail_len,
                        pre.cache_salt == seq_salt,
                    ),
                    None => (ctx.lookup_synced_len, ctx.lookup_tail_len, true),
                };
                let lookup_already_synced = ctx.lookup.total_len() == req.token_history.len()
                    && ctx.lookup_cache_salt == Some(seq_salt)
                    && salt_ok
                    && synced_len == Some(req.token_history.len())
                    && {
                        let lt = ctx.lookup.tokens();
                        let ht = req.token_history;
                        let tail = tail_len.min(lt.len()).min(ht.len());
                        tail > 0 && lt[lt.len() - tail..] == ht[ht.len() - tail..]
                    };
                if lookup_already_synced {
                    ctx.sync_stripped_lookup(req.token_history, tokenizer);
                } else {
                    ctx.sync_lookup_history_with_stripped(req.token_history, seq_salt, tokenizer);
                }
            }
        }

        // 2b. Solo CUDA Chain-32 SAM verify (`T = 17..=32`, `tree_rows = None`,
        //     `propose_ms = 0`) BEFORE DFlash2 propose: when the 3-condition gate
        //     triggers and paged KV has headroom, run a single 1D causal verify pass
        //     (greedy or sampled); if KV reservation fails, fall through cleanly to
        //     `<= 16`-node VerifyTree without consuming RNG!
        let chain32_plan = if crate::accelerator::cuda_ops_available() && muse_chain32_enabled() {
            let ctx_limit = self
                .max_context
                .map_or(self.config.text_config.max_position_embeddings, |m| {
                    (m as usize).min(self.config.text_config.max_position_embeddings)
                });
            let avail_window = ctx_limit.saturating_sub(anchor_pos as usize);
            let vocab_size = self.config.text_config.vocab_size;
            self.scheduled_dflash_states
                .get(&req.seq_id)
                .and_then(|state| match &state.context {
                    ScheduledDraftContext::Dflash2(ctx) => plan_solo_chain32(
                        true,
                        lookup_enabled,
                        fixed_rows,
                        state.last_full_accept,
                        ctx,
                        req.anchor,
                        req.max_nodes,
                        req.max_depth,
                        avail_window,
                        vocab_size,
                        req.stop_tokens,
                    ),
                    ScheduledDraftContext::Legacy(_) => None,
                })
        } else {
            None
        };

        if let Some((match_len, chain_tokens)) = chain32_plan {
            let chain_len = chain_tokens.len();
            let prior_kv =
                self.snapshot_multi_lane_kv_reservations(&[req.seq_id], &[anchor_pos])?;
            let reserved = match self.try_reserve_solo_tree_lookahead(req.seq_id, chain_len) {
                Ok(reserved) => reserved,
                Err(err) => {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    return Err(err);
                }
            };
            if reserved {
                if matched_prefetch.take().is_some() {
                    #[cfg(any(test, feature = "test-hooks"))]
                    MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.set(c.get().saturating_add(1)));
                }
                if let Err(err) = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| "Muse paged runtime missing".to_string())
                    .and_then(|rt| rt.coordinator.record_tokens_all(req.seq_id, &chain_tokens))
                {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    return Err(Error::from_reason(err));
                }
                timeline::lane_mark(req.seq_id, Mark::VerifyReserve);

                let mut prior_pool_writes = self
                    .paged
                    .as_ref()
                    .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());
                let depths: Vec<i32> = (0..chain_len as i32).collect();
                let draft_count = chain_len.saturating_sub(1);
                let verify_started = Instant::now();

                let chain_walk_res: Result<(Vec<MxArray>, Vec<usize>, Vec<u32>, Option<String>)> =
                    (|| {
                        if is_greedy {
                            let use_fused_argmax = req.suppressed_open_token.is_none();
                            let (out_arr, target_taps) = self.run_scheduled_verify_tree_forward(
                                req.seq_id,
                                anchor_pos,
                                &chain_tokens,
                                &depths,
                                None,
                                use_fused_argmax,
                            )?;
                            timeline::lane_mark(req.seq_id, Mark::VerifyGraph);
                            let argmax_arr = if use_fused_argmax {
                                out_arr
                            } else {
                                let masked = match req.suppressed_open_token {
                                    Some(open_id) => mask_suppressed_token(&out_arr, open_id)?,
                                    None => out_arr,
                                };
                                masked.argmax(-1, Some(false))?.astype(DType::Int32)?
                            };
                            MxArray::eval_arrays_with_context(
                                &[&argmax_arr],
                                "muse_scheduled_solo_chain32_greedy",
                            )?;
                            let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                            self.observe_wave_verify(1, chain_len, verify_ms, anchor_pos as usize);
                            let raw = argmax_arr.to_int32()?;
                            if raw.len() != chain_len {
                                return Err(Error::from_reason(format!(
                                    "Muse-Glimmer solo Chain-32 argmax len {} != chain_len {chain_len}",
                                    raw.len()
                                )));
                            }
                            let target_argmax: Vec<u32> =
                                raw.as_ref().iter().map(|&v| v as u32).collect();
                            let mut accepted_nodes = Vec::with_capacity(chain_len);
                            let mut emitted_tokens = Vec::with_capacity(chain_len);
                            accepted_nodes.push(0);
                            for r in 0..chain_len {
                                let tok = target_argmax[r];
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
                            Ok((target_taps, accepted_nodes, emitted_tokens, None))
                        } else {
                            let (normed_2d, target_taps) = self.run_scheduled_verify_tree_normed(
                                req.seq_id,
                                anchor_pos,
                                &chain_tokens,
                                &depths,
                                None,
                            )?;
                            timeline::lane_mark(req.seq_id, Mark::VerifyGraph);
                            let logits = self.project_logits_from_normed_2d(&normed_2d, false)?;
                            let masked_logits = if let Some(open_id) = req.suppressed_open_token {
                                mask_suppressed_token(&logits, open_id)?
                            } else {
                                logits
                            };
                            let drawn_arr = submit_sampled_point_mass_chain_rows(
                                &masked_logits,
                                &chain_tokens,
                                sampling_cfg,
                                req.rng,
                            )?;
                            MxArray::eval_arrays_with_context(
                                &[&drawn_arr],
                                "muse_scheduled_solo_chain32_sampled",
                            )?;
                            let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                            self.observe_wave_verify(1, chain_len, verify_ms, anchor_pos as usize);
                            let raw = drawn_arr.to_int32()?;
                            if raw.len() != chain_len {
                                return Err(Error::from_reason(format!(
                                    "Muse-Glimmer solo Chain-32 sampled drawn len {} != chain_len {chain_len}",
                                    raw.len()
                                )));
                            }
                            let walked =
                                walk_sampled_chain(&chain_tokens, raw.as_ref(), req.stop_tokens)?;
                            Ok((
                                target_taps,
                                walked.walk.accepted_nodes,
                                walked.walk.emitted_tokens,
                                walked.trailing_empty_row_error,
                            ))
                        }
                    })();

                let (target_taps, accepted_nodes, emitted_tokens, trailing_empty_row_error) =
                    match chain_walk_res {
                        Ok(tuple) => tuple,
                        Err(err) => {
                            if let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id) {
                                state.last_full_accept = false;
                            }
                            let fence_ok = self.rollback_recorded_solo_kv(
                                &[(req.seq_id, chain_len)],
                                prior_pool_writes.take(),
                            );
                            self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                            return Err(err);
                        }
                    };

                let accepted_draft_count = accepted_nodes.len().saturating_sub(1);
                let prior_blocks: Vec<usize> =
                    prior_kv[0].per_group.iter().map(|&(b, _)| b).collect();
                if let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id) {
                    if trailing_empty_row_error.is_none()
                        && draft_count > 0
                        && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                    {
                        let agreements = vec![LookupAgreement::Unknown; draft_count];
                        ctx.lookup_acc.observe(
                            !is_greedy,
                            match_len,
                            &agreements,
                            accepted_draft_count,
                        );
                    }
                    state.open_solo_tree = Some(MuseOpenSoloTree {
                        anchor_pos,
                        tree_len: chain_len,
                        tree_tokens: chain_tokens,
                        target_taps,
                        is_greedy,
                        prior_blocks,
                    });
                } else {
                    drop(target_taps);
                    let fence_ok = self.rollback_recorded_solo_kv(
                        &[(req.seq_id, chain_len)],
                        prior_pool_writes.take(),
                    );
                    self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                    return Err(Error::from_reason("DFlash2 owner context missing"));
                }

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
            // KV reservation failed for `chain_len`; release cleanly and fall through
            // to standard `<= 16`-node VerifyTree without consuming RNG.
            self.rollback_multi_lane_kv_reservations(&prior_kv, true);
        }

        // 3. Consume `DecodeAhead` prefetched transition lattice when matched;
        //    otherwise propose fresh WITHOUT evaluating `(candidates, scores)` on
        //    host so greedy zero-sync can chain `select_tree_gpu_v2` + target verify
        //    in one single eval.
        if matched_prefetch.is_some() {
            #[cfg(any(test, feature = "test-hooks"))]
            MUSE_DECODE_AHEAD_HITS.with(|c| c.set(c.get().saturating_add(1)));
        }
        let used_prefetched = matched_prefetch.is_some();
        let ahead_build_elapsed = matched_prefetch
            .as_ref()
            .map_or(Duration::ZERO, |p| p.build_elapsed);
        let propose_started = Instant::now();
        let arrays_res = if let Some(pre) = matched_prefetch {
            Ok((pre.candidates, pre.scores))
        } else {
            let state = self
                .scheduled_dflash_states
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
            let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                return Ok(None);
            };
            let draft = self
                .dflash2
                .as_ref()
                .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
            let view = MuseGlimmerTargetView {
                embed_tokens: &self.embed_tokens,
                lm_head: self.lm_head.as_ref(),
            };
            ctx.cache.save_pre_propose_handles();
            ctx.propose_tree_lattice(draft, &view, req.anchor, draft_block_size)
        };
        let (candidates, scores) = match arrays_res {
            Ok(pair) => pair,
            Err(err) => {
                self.restore_scheduled_dflash_handles(req.seq_id);
                self.scheduled_dflash_states.remove(&req.seq_id);
                self.dflash2_turn_contexts.remove(&req.seq_id);
                return Err(err);
            }
        };
        timeline::lane_mark(req.seq_id, Mark::DraftGraph);

        // 4. Deterministic tree sizing + lookup snapshot BEFORE touching `req.rng`.
        let cap = req
            .max_nodes
            .min(req.max_depth.saturating_add(1))
            .clamp(1, MAX_TREE_NODES);
        let cost_model = self.solo_tree_cost_model(anchor_pos, cap);
        let (effective_cap, cost_opt) = match fixed_rows {
            Some(fixed) => (cap.min(fixed).max(1), None),
            None => (cap, Some(&cost_model)),
        };
        let lookup = {
            let state = self
                .scheduled_dflash_states
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
            let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                return Ok(None);
            };
            ctx.prepare_lookup(lookup_enabled, req.max_depth)
        };

        // 4b. Zero-CPU-sync greedy GPU (Metal & CUDA) tree selection + target verify
        //     (1 single `eval_arrays` per cycle: on `DecodeAhead` hits
        //      (`used_prefetched == true`), `select_tree_gpu_v2` stays lazy and
        //      fuses directly into the start of the target verify CB with ZERO
        //      extra CB split / `select_fence`; on cold Cycle 0 (`!used_prefetched`),
        //      `async_eval` starts Draft + `select_tree` while CPU builds the 52L
        //      target graph).
        let gpu_tree_eligible = is_greedy
            && muse_gpu_tree_enabled()
            && matches!(
                active_backend(),
                ActiveBackend::MetalGpu | ActiveBackend::CudaGpu
            )
            && candidates.ndim().ok() == Some(3)
            && candidates.shape_at(0).ok() == Some(1)
            && candidates.shape_at(2).ok() == Some(16);
        if gpu_tree_eligible {
            let gpu_cap = match fixed_rows {
                Some(_) => effective_cap,
                None => self.gpu_tree_node_budget(1, anchor_pos, effective_cap, lookup.lookup_len),
            };
            let prior_kv =
                self.snapshot_multi_lane_kv_reservations(&[req.seq_id], &[anchor_pos])?;
            let reserve_res = (|| -> Result<Option<usize>> {
                let mut budget = gpu_cap;
                if self.try_reserve_solo_tree_lookahead(req.seq_id, budget)? {
                    return Ok(Some(budget));
                }
                for fallback_cap in [12usize, 8, 4, 1] {
                    if fallback_cap >= budget {
                        continue;
                    }
                    budget = fallback_cap;
                    if self.try_reserve_solo_tree_lookahead(req.seq_id, budget)? {
                        return Ok(Some(budget));
                    }
                }
                Ok(None)
            })();
            let Some(node_budget) = (match reserve_res {
                Ok(opt) => opt,
                Err(err) => {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    if !used_prefetched {
                        self.restore_scheduled_dflash_handles(req.seq_id);
                    }
                    return Err(err);
                }
            }) else {
                self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                if !used_prefetched {
                    self.restore_scheduled_dflash_handles(req.seq_id);
                }
                return Ok(None);
            };

            // Stop-token pruning inside `select_tree_gpu_v2` is an efficiency
            // optimization (`clamp_dspark_cycle` enforces all stop tokens on host),
            // so clamping to `MAX_GPU_STOP_TOKENS` is always safe and keeps zero-sync.
            // Pass `cost_model: None` because `select_tree_gpu_v2` runs fixed
            // shape `T = node_budget` on the static `M=16` tile, so filling all
            // slots with real candidates costs zero extra target GPU time.
            let stop_slice = &req.stop_tokens[..req.stop_tokens.len().min(MAX_GPU_STOP_TOKENS)];
            let select_res = {
                let state = self
                    .scheduled_dflash_states
                    .get(&req.seq_id)
                    .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    return Ok(None);
                };
                select_tree_gpu_v2(
                    &candidates,
                    &scores,
                    &lookup,
                    &ctx.lookup_acc,
                    &ctx.verify_budget,
                    req.anchor,
                    anchor_pos,
                    node_budget,
                    None,
                    stop_slice,
                )
            };
            let gpu_sel = match select_res {
                Ok(sel) => sel,
                Err(err) => {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    if !used_prefetched {
                        self.restore_scheduled_dflash_handles(req.seq_id);
                    }
                    return Err(err);
                }
            };

            if let Some(sel) = gpu_sel {
                // On cold Cycle 0 / DecodeAhead miss (`!used_prefetched`), submit
                // Draft + `dflash2_select_tree` asynchronously so the GPU runs them
                // while the CPU builds the 52-layer target verify graph. When
                // `used_prefetched == true`, `DecodeAhead` ALREADY submitted the
                // draft + ring + draft window async — leave `sel` lazy so the
                // 1-TG `dflash2_select_tree` kernel fuses directly into the start
                // of the target verify CommandBuffer with ZERO extra CB split and
                // ZERO `select_fence` across the 52 target layers.
                if !used_prefetched {
                    let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(16);
                    submit_refs.push(&sel.tree_tokens);
                    submit_refs.push(&sel.tree_rows);
                    submit_refs.push(&sel.offsets);
                    submit_refs.push(&sel.parent);
                    submit_refs.push(&sel.node_meta);
                    if let Some(state) = self.scheduled_dflash_states.get(&req.seq_id) {
                        state.context.collect_arrays(&mut submit_refs);
                    }
                    submit_refs.retain(|arr| !arr.is_available());
                    if !submit_refs.is_empty()
                        && let Err(err) = MxArray::async_eval_arrays_with_context(
                            &submit_refs,
                            "muse_solo_tree_gpu_select",
                        )
                    {
                        self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                        self.restore_scheduled_dflash_handles(req.seq_id);
                        self.scheduled_dflash_states.remove(&req.seq_id);
                        self.dflash2_turn_contexts.remove(&req.seq_id);
                        return Err(err);
                    }
                    if let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id)
                        && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                    {
                        ctx.cache.clear_pre_propose_handles();
                    }
                    self.flush_solo_tree_draft_window_async(req.seq_id);
                }
                timeline::lane_mark(req.seq_id, Mark::DraftSubmit);

                // Book `node_budget` placeholder (`u32::MAX`) KV slots across every
                // KV group, then build the 52-layer target verify graph from GPU
                // tensors; real `raw_tokens` patch those placeholders in-place
                // immediately after the single verify readback below.
                let placeholders = [u32::MAX; MAX_TREE_NODES];
                if let Err(err) = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| "Muse paged runtime missing".to_string())
                    .and_then(|rt| {
                        rt.coordinator
                            .record_tokens_all(req.seq_id, &placeholders[..node_budget])
                    })
                {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    return Err(Error::from_reason(err));
                }
                timeline::lane_mark(req.seq_id, Mark::VerifyReserve);

                let mut prior_pool_writes = self
                    .paged
                    .as_ref()
                    .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());

                let use_fused_argmax = req.suppressed_open_token.is_none();
                let verify_started = Instant::now();
                let (out_arr, target_taps) = match (|| -> Result<(MxArray, Vec<MxArray>)> {
                    let input_2d = sel.tree_tokens.reshape(&[node_budget as i64, 1])?;
                    self.run_scheduled_verify_tree_forward_device(
                        req.seq_id,
                        anchor_pos,
                        &input_2d,
                        &sel.offsets,
                        Some(&sel.tree_rows),
                        node_budget,
                        use_fused_argmax,
                    )
                })() {
                    Ok(out) => out,
                    Err(err) => {
                        let fence_ok = self.rollback_recorded_solo_kv(
                            &[(req.seq_id, node_budget)],
                            prior_pool_writes.take(),
                        );
                        self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                        return Err(err);
                    }
                };
                timeline::lane_mark(req.seq_id, Mark::VerifyGraph);

                // ONE SINGLE SYNC across `[argmax_arr, sel.tree_tokens, sel.parent,
                // sel.node_meta]`, read back, reconstruct `VerifyTree` + `agreements`.
                let (target_argmax_all, raw_tokens, tree, agreements) = match (|| -> Result<_> {
                    let argmax_arr = if use_fused_argmax {
                        out_arr
                    } else {
                        let masked = match req.suppressed_open_token {
                            Some(open_id) => mask_suppressed_token(&out_arr, open_id)?,
                            None => out_arr,
                        };
                        masked.argmax(-1, Some(false))?.astype(DType::Int32)?
                    };
                    MxArray::eval_arrays_with_context(
                        &[&argmax_arr, &sel.tree_tokens, &sel.parent, &sel.node_meta],
                        "muse_solo_tree_gpu_verify",
                    )?;
                    let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                    self.observe_wave_verify(1, node_budget, verify_ms, anchor_pos as usize);
                    let raw_argmax = argmax_arr.to_int32()?;
                    if raw_argmax.len() != node_budget {
                        return Err(Error::from_reason(format!(
                            "Muse-Glimmer solo GPU tree argmax len {} != node_budget {node_budget}",
                            raw_argmax.len()
                        )));
                    }
                    let target_argmax_all: Vec<u32> =
                        raw_argmax.as_ref().iter().map(|&v| v as u32).collect();
                    let raw_tokens: Vec<u32> = sel.tree_tokens.to_uint32()?.to_vec();
                    if raw_tokens.len() != node_budget {
                        return Err(Error::from_reason(format!(
                            "Muse-Glimmer solo GPU tree tokens len {} != node_budget {node_budget}",
                            raw_tokens.len()
                        )));
                    }
                    let raw_parent: Vec<i32> = sel.parent.to_int32()?.to_vec();
                    let raw_meta: Vec<f32> = sel.node_meta.to_float32()?.to_vec();
                    let (tree, agreements, _is_chain) =
                        VerifyTree::from_gpu_readback(&raw_tokens, &raw_parent, &raw_meta)?;
                    Ok((target_argmax_all, raw_tokens, tree, agreements))
                })() {
                    Ok(tuple) => tuple,
                    Err(err) => {
                        drop(target_taps);
                        let fence_ok = self.rollback_recorded_solo_kv(
                            &[(req.seq_id, node_budget)],
                            prior_pool_writes.take(),
                        );
                        self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                        return Err(err);
                    }
                };

                // Patch the `node_budget` placeholder (`u32::MAX`) entries in-place
                // across EVERY KV group (Full + SWA) with the real `raw_tokens`
                // without freeing/reallocating physical blocks or losing KV writes.
                if let Err(err) = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| "Muse paged runtime missing".to_string())
                    .and_then(|rt| {
                        rt.coordinator
                            .patch_last_recorded_tokens_all(req.seq_id, &raw_tokens)
                    })
                {
                    drop(target_taps);
                    let fence_ok = self.rollback_recorded_solo_kv(
                        &[(req.seq_id, node_budget)],
                        prior_pool_writes.take(),
                    );
                    self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                    return Err(Error::from_reason(err));
                }

                let prior_blocks: Vec<usize> =
                    prior_kv[0].per_group.iter().map(|&(b, _)| b).collect();
                let (walk, _lookup_accepted) = {
                    let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id) else {
                        drop(target_taps);
                        let fence_ok = self.rollback_recorded_solo_kv(
                            &[(req.seq_id, node_budget)],
                            prior_pool_writes.take(),
                        );
                        self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                        return Err(Error::from_reason("DFlash2 owner context missing"));
                    };
                    let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                        drop(target_taps);
                        let fence_ok = self.rollback_recorded_solo_kv(
                            &[(req.seq_id, node_budget)],
                            prior_pool_writes.take(),
                        );
                        self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                        return Err(Error::from_reason("Muse solo tree lost DFlash2 context"));
                    };
                    let pair = finalize_tree_greedy_walk(
                        &tree,
                        &target_argmax_all[..tree.len()],
                        &lookup,
                        TreeLookupSource::Agreements(&agreements),
                        &mut ctx.verify_budget,
                        &mut ctx.lookup_acc,
                    );
                    // `open.tree_len` MUST equal `node_budget` (the KV slots booked
                    // above), NOT `tree.len()`, so commit compaction and rollback
                    // account for any padded tail slots `tree.len()..node_budget`.
                    state.open_solo_tree = Some(MuseOpenSoloTree {
                        anchor_pos,
                        tree_len: node_budget,
                        tree_tokens: raw_tokens,
                        target_taps,
                        is_greedy: true,
                        prior_blocks,
                    });
                    pair
                };

                #[cfg(any(test, feature = "test-hooks"))]
                MUSE_GPU_TREE_SELECT_COUNT.with(|c| c.set(c.get().saturating_add(1)));

                let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
                let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
                return Ok(Some(ScheduledSoloTreeVerifyResult {
                    tree: DsparkTreeGreedyResult {
                        emitted_tokens: walk.emitted_tokens,
                        accepted_nodes: walk.accepted_nodes,
                        is_contiguous_prefix: walk.is_contiguous_prefix,
                        draft_count,
                        tree_nodes: tree.len(),
                        accepted_draft_count,
                    },
                    trailing_empty_row_error: None,
                }));
            }
            // GPU selection declined; release lookahead reservation before falling
            // through cleanly to the host-lattice path.
            self.rollback_multi_lane_kv_reservations(&prior_kv, true);
        }

        // Materialize host `DraftLattice` for the sampled solo tree path or when
        // Metal GPU tree selection is unavailable/declined.
        let lattice_res = {
            let draft = self
                .dflash2
                .as_ref()
                .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
            draft.lattice_from_arrays(&candidates, &scores, draft_block_size)
        };
        let lattice = match lattice_res {
            Ok(lattice) => {
                let propose_ms =
                    (ahead_build_elapsed + propose_started.elapsed()).as_secs_f64() * 1e3;
                self.observe_wave_propose(1, propose_ms);
                if !used_prefetched
                    && let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id)
                    && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                {
                    ctx.cache.clear_pre_propose_handles();
                }
                lattice
            }
            Err(err) => {
                self.restore_scheduled_dflash_handles(req.seq_id);
                self.scheduled_dflash_states.remove(&req.seq_id);
                self.dflash2_turn_contexts.remove(&req.seq_id);
                return Err(err);
            }
        };
        if !used_prefetched {
            self.flush_solo_tree_draft_window_async(req.seq_id);
        }
        timeline::lane_mark(req.seq_id, Mark::DraftSubmit);

        if is_greedy {
            let mut tree = {
                let state = self
                    .scheduled_dflash_states
                    .get(&req.seq_id)
                    .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                    return Ok(None);
                };
                if let Some(cost) = cost_opt {
                    build_verify_tree_cost_aware(
                        req.anchor,
                        &lattice,
                        &lookup.proposals,
                        lookup.match_len,
                        effective_cap,
                        Some(lookup.eff_max_depth),
                        false,
                        &ctx.verify_budget,
                        &ctx.lookup_acc,
                        cost,
                    )
                } else {
                    build_verify_tree(
                        req.anchor,
                        &lattice,
                        &lookup.proposals,
                        lookup.match_len,
                        effective_cap,
                        Some(lookup.eff_max_depth),
                        false,
                        &ctx.verify_budget,
                        &ctx.lookup_acc,
                    )
                }
            };
            let prior_kv =
                self.snapshot_multi_lane_kv_reservations(&[req.seq_id], &[anchor_pos])?;
            let reserve_res: Result<bool> = (|| {
                if self.try_reserve_solo_tree_lookahead(req.seq_id, tree.len())? {
                    return Ok(true);
                }
                if tree.len() > 1 {
                    for fallback_cap in [8usize, 4, 1] {
                        if fallback_cap >= tree.len() {
                            continue;
                        }
                        let rebuilt =
                            {
                                let state =
                                    self.scheduled_dflash_states.get(&req.seq_id).ok_or_else(
                                        || Error::from_reason("DFlash2 owner context missing"),
                                    )?;
                                let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                                    return Ok(false);
                                };
                                let c_cap = effective_cap.min(fallback_cap);
                                if let Some(cost) = cost_opt {
                                    build_verify_tree_cost_aware(
                                        req.anchor,
                                        &lattice,
                                        &lookup.proposals,
                                        lookup.match_len,
                                        c_cap,
                                        Some(lookup.eff_max_depth),
                                        false,
                                        &ctx.verify_budget,
                                        &ctx.lookup_acc,
                                        cost,
                                    )
                                } else {
                                    build_verify_tree(
                                        req.anchor,
                                        &lattice,
                                        &lookup.proposals,
                                        lookup.match_len,
                                        c_cap,
                                        Some(lookup.eff_max_depth),
                                        false,
                                        &ctx.verify_budget,
                                        &ctx.lookup_acc,
                                    )
                                }
                            };
                        if rebuilt.len() >= tree.len() {
                            continue;
                        }
                        tree = rebuilt;
                        if self.try_reserve_solo_tree_lookahead(req.seq_id, tree.len())? {
                            return Ok(true);
                        }
                    }
                }
                Ok(false)
            })();
            match reserve_res {
                Ok(true) => {}
                Ok(false) => {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    return Ok(None);
                }
                Err(err) => {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    return Err(err);
                }
            }

            let tree_len = tree.len();
            let is_chain = is_strict_linear_chain(&tree);
            let (tree_rows_arr, depths) = if is_chain {
                (None, tree.depth.clone())
            } else {
                match verify_tree_to_muse_rows(&tree) {
                    Ok((encoded, depths)) => (Some(encoded), depths),
                    Err(err) => {
                        self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                        return Err(err);
                    }
                }
            };

            if let Err(err) = self
                .paged
                .as_mut()
                .ok_or_else(|| "Muse paged runtime missing".to_string())
                .and_then(|rt| rt.coordinator.record_tokens_all(req.seq_id, &tree.tokens))
            {
                self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                return Err(Error::from_reason(err));
            }
            timeline::lane_mark(req.seq_id, Mark::VerifyReserve);

            let mut prior_pool_writes = self
                .paged
                .as_ref()
                .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());

            let use_fused_argmax = req.suppressed_open_token.is_none();
            let verify_started = Instant::now();
            let (out_arr, target_taps) = match self.run_scheduled_verify_tree_forward(
                req.seq_id,
                anchor_pos,
                &tree.tokens,
                &depths,
                tree_rows_arr.as_ref(),
                use_fused_argmax,
            ) {
                Ok(out) => out,
                Err(err) => {
                    let fence_ok = self.rollback_recorded_solo_kv(
                        &[(req.seq_id, tree_len)],
                        prior_pool_writes.take(),
                    );
                    self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                    return Err(err);
                }
            };
            timeline::lane_mark(req.seq_id, Mark::VerifyGraph);

            let target_argmax: Vec<u32> = match (|| -> Result<Vec<u32>> {
                let argmax_arr = if use_fused_argmax {
                    out_arr
                } else {
                    let masked = match req.suppressed_open_token {
                        Some(open_id) => mask_suppressed_token(&out_arr, open_id)?,
                        None => out_arr,
                    };
                    masked.argmax(-1, Some(false))?.astype(DType::Int32)?
                };
                MxArray::eval_arrays_with_context(
                    &[&argmax_arr],
                    "muse_scheduled_solo_tree_greedy",
                )?;
                let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                self.observe_wave_verify(1, tree_len, verify_ms, anchor_pos as usize);
                let raw = argmax_arr.to_int32()?;
                if raw.len() != tree_len {
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer solo tree greedy argmax len {} != tree_len {tree_len}",
                        raw.len()
                    )));
                }
                Ok(raw.as_ref().iter().map(|&v| v as u32).collect())
            })() {
                Ok(ids) => ids,
                Err(err) => {
                    drop(target_taps);
                    let fence_ok = self.rollback_recorded_solo_kv(
                        &[(req.seq_id, tree_len)],
                        prior_pool_writes.take(),
                    );
                    self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                    return Err(err);
                }
            };

            let prior_blocks: Vec<usize> = prior_kv[0].per_group.iter().map(|&(b, _)| b).collect();
            let (walk, _lookup_accepted) = {
                let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id) else {
                    drop(target_taps);
                    let fence_ok = self.rollback_recorded_solo_kv(
                        &[(req.seq_id, tree_len)],
                        prior_pool_writes.take(),
                    );
                    self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                    return Err(Error::from_reason("DFlash2 owner context missing"));
                };
                let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                    drop(target_taps);
                    let fence_ok = self.rollback_recorded_solo_kv(
                        &[(req.seq_id, tree_len)],
                        prior_pool_writes.take(),
                    );
                    self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                    return Err(Error::from_reason("Muse solo tree lost DFlash2 context"));
                };
                let pair = finalize_tree_greedy_walk(
                    &tree,
                    &target_argmax,
                    &lookup,
                    TreeLookupSource::Lattice(&lattice),
                    &mut ctx.verify_budget,
                    &mut ctx.lookup_acc,
                );
                state.open_solo_tree = Some(MuseOpenSoloTree {
                    anchor_pos,
                    tree_len,
                    tree_tokens: tree.tokens.clone(),
                    target_taps,
                    is_greedy: true,
                    prior_blocks,
                });
                pair
            };

            let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
            let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
            return Ok(Some(ScheduledSoloTreeVerifyResult {
                tree: DsparkTreeGreedyResult {
                    emitted_tokens: walk.emitted_tokens,
                    accepted_nodes: walk.accepted_nodes,
                    is_contiguous_prefix: walk.is_contiguous_prefix,
                    draft_count,
                    tree_nodes: tree_len,
                    accepted_draft_count,
                },
                trailing_empty_row_error: None,
            }));
        }

        // Exact 4-child Plackett-Luce sampled solo verify tree path.
        let temp_f32 = temperature as f32;
        let (sampled_chain_rates, mut planned_nodes) = {
            let state = self
                .scheduled_dflash_states
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
            let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                return Ok(None);
            };
            let rates =
                precompute_sampled_chain_rates(&lattice, &lookup, effective_cap, &ctx.lookup_acc);
            let planned = plan_sampled_verify_tree_size_with_rates(
                req.anchor,
                &lattice,
                &lookup,
                effective_cap,
                temp_f32,
                &ctx.verify_budget,
                &ctx.lookup_acc,
                cost_opt,
                &rates,
            );
            (rates, planned)
        };
        let prior_kv = self.snapshot_multi_lane_kv_reservations(&[req.seq_id], &[anchor_pos])?;
        let reserve_res: Result<bool> = (|| {
            if self.try_reserve_solo_tree_lookahead(req.seq_id, planned_nodes)? {
                return Ok(true);
            }
            if planned_nodes > 1 {
                for fallback_cap in [8usize, 4, 1] {
                    if fallback_cap >= planned_nodes {
                        continue;
                    }
                    let candidate_nodes = {
                        let state = self
                            .scheduled_dflash_states
                            .get(&req.seq_id)
                            .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                        let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                            return Ok(false);
                        };
                        plan_sampled_verify_tree_size_with_rates(
                            req.anchor,
                            &lattice,
                            &lookup,
                            effective_cap.min(fallback_cap),
                            temp_f32,
                            &ctx.verify_budget,
                            &ctx.lookup_acc,
                            cost_opt,
                            &sampled_chain_rates,
                        )
                    };
                    if candidate_nodes >= planned_nodes {
                        continue;
                    }
                    planned_nodes = candidate_nodes;
                    if self.try_reserve_solo_tree_lookahead(req.seq_id, planned_nodes)? {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        })();
        match reserve_res {
            Ok(true) => {}
            Ok(false) => {
                self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                return Ok(None);
            }
            Err(err) => {
                self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                return Err(err);
            }
        }

        // Build unbiased multi-child sampled verify tree with `req.rng` AFTER reservation.
        let sampled_tree = match (|| -> Result<SampledVerifyTree> {
            let state = self
                .scheduled_dflash_states
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
            let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                return Err(Error::from_reason(
                    "Muse-Glimmer solo sampled tree lost DFlash2 context",
                ));
            };
            let sampled = build_sampled_verify_tree_with_budget_and_rates(
                req.anchor,
                &lattice,
                &lookup,
                planned_nodes,
                temp_f32,
                &ctx.verify_budget,
                &ctx.lookup_acc,
                &sampled_chain_rates,
                req.rng,
            );
            if sampled.tree.len() > planned_nodes {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer solo sampled verify tree exceeded reserved budget: {} > {planned_nodes}",
                    sampled.tree.len()
                )));
            }
            Ok(sampled)
        })() {
            Ok(sampled) => sampled,
            Err(err) => {
                self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                return Err(err);
            }
        };

        let tree_len = sampled_tree.tree.len();
        let is_chain = is_strict_linear_chain(&sampled_tree.tree);
        let (tree_rows_arr, depths) = if is_chain {
            (None, sampled_tree.tree.depth.clone())
        } else {
            match verify_tree_to_muse_rows(&sampled_tree.tree) {
                Ok((encoded, depths)) => (Some(encoded), depths),
                Err(err) => {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    return Err(err);
                }
            }
        };

        if let Err(err) = self
            .paged
            .as_mut()
            .ok_or_else(|| "Muse paged runtime missing".to_string())
            .and_then(|rt| {
                rt.coordinator
                    .record_tokens_all(req.seq_id, &sampled_tree.tree.tokens)
            })
        {
            self.rollback_multi_lane_kv_reservations(&prior_kv, true);
            return Err(Error::from_reason(err));
        }
        timeline::lane_mark(req.seq_id, Mark::VerifyReserve);

        let mut prior_pool_writes = self
            .paged
            .as_ref()
            .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());

        let verify_started = Instant::now();
        let (normed_2d, target_taps) = match self.run_scheduled_verify_tree_normed(
            req.seq_id,
            anchor_pos,
            &sampled_tree.tree.tokens,
            &depths,
            tree_rows_arr.as_ref(),
        ) {
            Ok(out) => out,
            Err(err) => {
                let fence_ok = self
                    .rollback_recorded_solo_kv(&[(req.seq_id, tree_len)], prior_pool_writes.take());
                self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                return Err(err);
            }
        };
        timeline::lane_mark(req.seq_id, Mark::VerifyGraph);

        let drawn_tokens: Vec<i32> = match (|| -> Result<Vec<i32>> {
            let top_k = sampling_cfg.top_k.unwrap_or(0);
            let drawn_arr = if sampled_tree_sparse_kernel_supported()
                && (1..=64).contains(&top_k)
                && let Some((top_ids, top_vals, masses, vocab)) = self
                    .try_project_q4k_topk64_from_normed_2d(
                        &normed_2d,
                        top_k as usize,
                        req.suppressed_open_token,
                    )? {
                submit_sampled_tree_rows_sparse(
                    &top_ids,
                    &top_vals,
                    &masses,
                    vocab,
                    &sampled_tree,
                    sampling_cfg,
                    req.rng,
                )?
            } else {
                let logits = self.project_logits_from_normed_2d(&normed_2d, false)?;
                let masked_logits = if let Some(open_id) = req.suppressed_open_token {
                    mask_suppressed_token(&logits, open_id)?
                } else {
                    logits
                };
                submit_sampled_tree_rows(&masked_logits, &sampled_tree, sampling_cfg, req.rng)?
            };
            MxArray::eval_arrays_with_context(
                &[&drawn_arr],
                "muse_scheduled_solo_sampled_tree_accept",
            )?;
            let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
            self.observe_wave_verify(1, tree_len, verify_ms, anchor_pos as usize);
            let raw = drawn_arr.to_int32()?;
            if raw.len() != tree_len {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer solo sampled verify tree drawn len {} != tree_len {tree_len}",
                    raw.len()
                )));
            }
            Ok(raw.as_ref().to_vec())
        })() {
            Ok(ids) => ids,
            Err(err) => {
                drop(target_taps);
                let fence_ok = self
                    .rollback_recorded_solo_kv(&[(req.seq_id, tree_len)], prior_pool_writes.take());
                self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                return Err(err);
            }
        };

        let walk_res = (|| -> Result<_> {
            let state = self
                .scheduled_dflash_states
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
            let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                return Err(Error::from_reason(
                    "Muse-Glimmer solo sampled tree lost DFlash2 context",
                ));
            };
            finalize_sampled_tree_walk_deferred(
                &sampled_tree.tree,
                &drawn_tokens,
                req.stop_tokens,
                &lookup,
                &lattice,
                &mut ctx.verify_budget,
                &mut ctx.lookup_acc,
            )
        })();
        let (walked, _lookup_accepted) = match walk_res {
            Ok(pair) => pair,
            Err(err) => {
                drop(target_taps);
                let fence_ok = self
                    .rollback_recorded_solo_kv(&[(req.seq_id, tree_len)], prior_pool_writes.take());
                self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                return Err(err);
            }
        };
        let walk = walked.walk;
        let draft_count = sampled_tree
            .tree
            .depth
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(0) as usize;
        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
        let prior_blocks: Vec<usize> = prior_kv[0].per_group.iter().map(|&(b, _)| b).collect();
        if let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id) {
            state.open_solo_tree = Some(MuseOpenSoloTree {
                anchor_pos,
                tree_len,
                tree_tokens: sampled_tree.tree.tokens,
                target_taps,
                is_greedy: false,
                prior_blocks,
            });
        } else {
            drop(target_taps);
            let fence_ok =
                self.rollback_recorded_solo_kv(&[(req.seq_id, tree_len)], prior_pool_writes.take());
            self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
            return Err(Error::from_reason("DFlash2 owner context missing"));
        }

        Ok(Some(ScheduledSoloTreeVerifyResult {
            tree: DsparkTreeGreedyResult {
                emitted_tokens: walk.emitted_tokens,
                accepted_nodes: walk.accepted_nodes,
                is_contiguous_prefix: walk.is_contiguous_prefix,
                draft_count,
                tree_nodes: tree_len,
                accepted_draft_count,
            },
            trailing_empty_row_error: walked.trailing_empty_row_error,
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
            true,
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
            true,
        )
    }

    /// Commit the clamped accepted path from [`Self::try_verify_scheduled_solo_tree_dflash2`],
    /// skipping speculative next-cycle `DecodeAhead` when `will_continue == false`.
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
        self.clear_prefetched_multi_lane_tree_for(seq_id);
        let open = self
            .scheduled_dflash_states
            .get_mut(&seq_id)
            .and_then(|state| {
                state.prefetched_tree_lattice = None;
                state.open_solo_tree.take()
            })
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Muse-Glimmer scheduled solo tree commit without open verify tree for seq {seq_id}"
                ))
            })?;
        let (uses_state_disk, bs, active_seqs) =
            self.paged.as_ref().map_or((false, 16u32, 0usize), |rt| {
                (
                    rt.uses_state_disk(),
                    rt.coordinator.full_adapter().block_size().max(1),
                    rt.active_scheduled_seqs.len(),
                )
            });
        let max_solo_nodes = if crate::accelerator::cuda_ops_available() {
            MUSE_CHAIN32_MAX_NODES as u32
        } else {
            MAX_TREE_NODES as u32
        };
        let headroom_blocks = max_solo_nodes.div_ceil(bs.max(1)).saturating_add(2);
        let needed_headroom = headroom_blocks.saturating_mul(active_seqs.max(1) as u32);
        let needs_legacy_cold = !uses_state_disk && !self.cold_anchor_rungs().is_empty();

        // Pre-Step-1 zero-sync SWA headroom restoration: prior SWA writes are already
        // settled by the verify readback sync (zero pending SWA pool write arrays).
        // Prune strictly expired blocks older than `open.anchor_pos` BEFORE Step 1
        // queues new lazy SWA compaction writes so SWA headroom is restored with ZERO
        // GPU drain while staying 100% rollback-safe and rolling-checkpoint-safe
        // (`open.anchor_pos < boundary`).
        if scheduled_async_overlap_available()
            && !needs_legacy_cold
            && !self.swa_has_free_headroom(needed_headroom)
            && self.collect_sliding_pending_pool_write_arrays().is_empty()
            && self.has_prunable_sliding_blocks(seq_id, open.anchor_pos)
            && let Some(rt) = self.paged.as_mut()
        {
            let _ = rt
                .coordinator
                .prune_sliding_all_committed(seq_id, open.anchor_pos);
        }

        // Snapshot every KV group's pending pool writes BEFORE Step 1 runs
        // `compact_kv_path_all` so any Step 1, Step 3, or Step 4 failure drops
        // abandoned lazy compaction writes across all KV groups while preserving
        // prior committed peers' pending writes.
        let mut pre_commit_pool_snapshot = self
            .paged
            .as_ref()
            .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());

        let keep = keep_nodes.len();
        let valid_path = keep >= 1
            && keep <= open.tree_len
            && keep_nodes[0] == 0
            && keep_nodes.iter().all(|&row| row < open.tree_len)
            && keep_nodes.windows(2).all(|w| w[0] < w[1]);
        if !valid_path {
            if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                state.last_full_accept = false;
                if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                    ctx.invalidate_lookup_sync();
                }
            }
            let MuseOpenSoloTree {
                anchor_pos,
                tree_len,
                prior_blocks,
                ..
            } = open;
            let fence_ok = self
                .rollback_recorded_solo_kv(&[(seq_id, tree_len)], pre_commit_pool_snapshot.take());
            self.release_or_quarantine_tree_blocks(
                &[(seq_id, anchor_pos, prior_blocks.as_slice())],
                fence_ok,
            );
            return Err(Error::from_reason(format!(
                "Muse-Glimmer scheduled solo invalid tree commit keep_nodes={keep_nodes:?}, tree_len={tree_len}",
            )));
        }
        let contiguous =
            is_contiguous_prefix && keep_nodes.iter().enumerate().all(|(idx, &row)| row == idx);

        // 1. Compact non-contiguous KV paths (SWA BF16 kv_mode=1 + Full INT8 kv_mode=3)
        //    and recorded token provenance, then roll back rejected suffix slots.
        let mut remaining_to_rollback = open.tree_len;
        let kv_res: Result<u32> = (|| {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Muse-Glimmer scheduled solo tree commit: paged runtime missing")
            })?;
            if !contiguous {
                rt.coordinator
                    .compact_kv_path_all(seq_id, open.anchor_pos, keep_nodes)
                    .map_err(Error::from_reason)?;
                rt.coordinator
                    .compact_recorded_tree_tokens_all(seq_id, open.tree_len, keep_nodes)
                    .map_err(Error::from_reason)?;
            }
            let rejected = open.tree_len - keep;
            if rejected > 0 {
                rt.coordinator
                    .rollback_last_tokens_all(seq_id, rejected as u32)
                    .map_err(Error::from_reason)?;
                remaining_to_rollback = keep;
            }
            rt.coordinator
                .request_token_count_all(seq_id)
                .map_err(Error::from_reason)
        })();
        let committed = match kv_res {
            Ok(committed) => committed,
            Err(err) => {
                if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                    state.last_full_accept = false;
                    if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                        ctx.invalidate_lookup_sync();
                    }
                }
                let MuseOpenSoloTree {
                    anchor_pos,
                    prior_blocks,
                    ..
                } = open;
                let fence_ok = self.rollback_recorded_solo_kv(
                    &[(seq_id, remaining_to_rollback)],
                    pre_commit_pool_snapshot.take(),
                );
                self.release_or_quarantine_tree_blocks(
                    &[(seq_id, anchor_pos, prior_blocks.as_slice())],
                    fence_ok,
                );
                return Err(err);
            }
        };
        timeline::lane_mark(seq_id, Mark::CommitKv);

        // 2. Gather and fuse ONLY the accepted tree path's target taps into DFlash2,
        //    mirror into `DraftContextWindow`, and feed `emitted_tokens` to SAM `lookup`.
        let kept_tokens: Vec<u32> = if contiguous {
            open.tree_tokens[..keep].to_vec()
        } else {
            keep_nodes
                .iter()
                .map(|&row| open.tree_tokens[row])
                .collect()
        };
        let full_accept = open.tree_len >= 4 && keep == open.tree_len;
        let mut lookup_synced_len: Option<usize> = None;
        let lookup_tail_len = emitted_tokens.len().max(1);
        let mut lookup_salt = self.seq_cache_salt(seq_id, None);
        let append_res: Result<Option<MxArray>> = match self.scheduled_dflash_states.remove(&seq_id)
        {
            Some(mut state) => {
                let res = match &mut state.context {
                    ScheduledDraftContext::Dflash2(ctx) => match self.dflash2.as_ref() {
                        Some(draft) => {
                            #[cfg(any(test, feature = "test-hooks"))]
                            let inject_append_fail =
                                TEST_FAIL_NEXT_SOLO_TREE_APPEND_TAPS.with(|c| c.replace(false));
                            #[cfg(not(any(test, feature = "test-hooks")))]
                            let inject_append_fail = false;
                            if inject_append_fail {
                                Err(Error::from_reason(
                                    "simulated solo verify tree append_taps_path failure",
                                ))
                            } else {
                                ctx.append_taps_path(
                                    draft,
                                    &open.target_taps,
                                    keep_nodes,
                                    &kept_tokens,
                                    contiguous,
                                )
                                .inspect(|_| {
                                    debug_assert_eq!(ctx.committed_len() as u32, committed);
                                })
                            }
                        }
                        None => Err(Error::from_reason("DFlash2 is not loaded")),
                    },
                    ScheduledDraftContext::Legacy(_) => Err(Error::from_reason(
                        "Muse-Glimmer solo tree commit encountered legacy DFlash lane",
                    )),
                };
                match res {
                    Ok(fused_opt) => {
                        state.prefetched_tree_lattice = None;
                        state.last_full_accept = full_accept;
                        if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                            if muse_tree_lookup_enabled() && !emitted_tokens.is_empty() {
                                let pre_len = ctx.lookup.total_len();
                                let can_track = pre_len == open.anchor_pos as usize + 1
                                    && ctx.lookup_cache_salt.is_some();
                                ctx.observe_tokens(emitted_tokens);
                                if can_track {
                                    let synced = Some(ctx.lookup.total_len());
                                    ctx.lookup_synced_len = synced;
                                    ctx.lookup_tail_len = lookup_tail_len;
                                    lookup_synced_len = synced;
                                    if let Some(s) = ctx.lookup_cache_salt {
                                        lookup_salt = s;
                                    }
                                } else {
                                    ctx.invalidate_lookup_sync();
                                }
                            } else {
                                ctx.invalidate_lookup_sync();
                            }
                        }
                        self.scheduled_dflash_states.insert(seq_id, state);
                        Ok(fused_opt)
                    }
                    Err(err) => Err(err),
                }
            }
            None => Err(Error::from_reason("DFlash2 owner context missing")),
        };
        let append_succeeded = match append_res {
            Ok(fused_opt) => {
                if let Some(fused_kept) = fused_opt
                    && self
                        .paged
                        .as_ref()
                        .is_some_and(|rt| rt.seq_reuse_cache(seq_id))
                {
                    self.record_fused_to_draft_window_decode_best_effort(
                        seq_id,
                        open.anchor_pos,
                        &fused_kept,
                    );
                }
                // Capture rolling StateDisk checkpoint BEFORE SWA pruning.
                self.maybe_capture_decode_rolling_checkpoint_best_effort(seq_id, open.anchor_pos);
                true
            }
            Err(err) => {
                tracing::warn!(
                    seq_id,
                    error = %err,
                    "Muse-Glimmer solo tree draft-context append failed after target KV \
                     commit; invalidating draft state while preserving target commit"
                );
                self.dflash2_turn_contexts.remove(&seq_id);
                if let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(seq_id);
                }
                false
            }
        };
        timeline::lane_mark(seq_id, Mark::CommitRing);

        let make_rollback_lane = |prior_blocks: Vec<usize>| {
            [MultiLaneCommitRollbackLane {
                seq_id,
                anchor_pos: open.anchor_pos,
                committed,
                prior_blocks,
            }]
        };

        // 3. Settle KV compaction writes & prune expired SWA blocks at `committed`.
        //    - Non-overlap hosts: batch all KV groups in ONE sync eval, prune SWA,
        //      and flush draft state synchronously.
        //    - Metal / CUDA async overlap:
        //      * Group 0 (Full INT8) NEVER prunes SWA blocks and NEVER blocks here.
        //      * Group 1 (SWA BF16) only runs a blocking settle+prune when legacy
        //        cold sidecar rungs are active OR SWA has unpruned expired blocks
        //        without sufficient free headroom across all active sequences.
        //      * Otherwise BOTH Group 0 & Group 1 stay async and submit in ONE
        //        single merged `async_eval` together with `DecodeAhead`!
        if !scheduled_async_overlap_available() {
            #[cfg(any(test, feature = "test-hooks"))]
            MUSE_SOLO_TREE_COMMIT_FULL_SYNC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
            if let Err(err) =
                self.settle_paged_kv_step(seq_id, MusePagedSettle::Committed(committed))
            {
                let rollback_lanes = make_rollback_lane(open.prior_blocks);
                self.rollback_failed_solo_commit(&rollback_lanes, pre_commit_pool_snapshot.take());
                return Err(err);
            }
            let draft_eval_res = {
                let mut arrays: Vec<&MxArray> = Vec::new();
                if let Some(ref rt) = self.paged
                    && let Some(dw) = rt.draft_windows.get(&seq_id)
                {
                    dw.collect_arrays(&mut arrays);
                }
                if let Some(state) = self.scheduled_dflash_states.get(&seq_id) {
                    state.context.collect_arrays(&mut arrays);
                }
                arrays.retain(|arr| !arr.is_available());
                if arrays.is_empty() {
                    Ok(())
                } else {
                    MxArray::eval_arrays_with_context(&arrays, "muse_scheduled_solo_tree_commit")
                }
            };
            if let Err(err) = draft_eval_res {
                tracing::warn!(
                    seq_id,
                    error = %err,
                    "Muse-Glimmer solo tree sync draft eval failed after target KV settle; \
                     invalidating draft state while preserving target commit"
                );
                self.scheduled_dflash_states.remove(&seq_id);
                self.dflash2_turn_contexts.remove(&seq_id);
                if let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(seq_id);
                }
            }
            return Ok(());
        }

        let needs_swa_prune = needs_legacy_cold
            || (self.has_prunable_sliding_blocks(seq_id, committed)
                && !self.swa_has_free_headroom(needed_headroom));

        if needs_swa_prune {
            #[cfg(any(test, feature = "test-hooks"))]
            MUSE_SOLO_TREE_COMMIT_SWA_ONLY_SYNC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
            // Only Group 1 (SWA) settles before pruning Group 1's expired blocks;
            // Group 0 (Full INT8) NEVER prunes SWA blocks and stays async below.
            if let Err(err) =
                self.settle_sliding_kv_only(seq_id, MusePagedSettle::Committed(committed))
            {
                let rollback_lanes = make_rollback_lane(open.prior_blocks);
                self.rollback_failed_solo_commit(&rollback_lanes, pre_commit_pool_snapshot.take());
                return Err(err);
            }
        } else {
            #[cfg(any(test, feature = "test-hooks"))]
            MUSE_SOLO_TREE_COMMIT_ASYNC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        }

        // 4. `DecodeAhead` + async commit submission:
        //    - Skip Decode-Ahead when next cycle's solo CUDA Chain-32 SAM gate would
        //      trigger (saves 5-layer DFlash2 propose completely when SAM takes over).
        //    - On CUDA: Split Eval A (`[pending_pool_writes, draft_context, draft_window]`,
        //      CUDA Graphs ON; target-only error fallback under `CudaGraphsGuard`) FIRST,
        //      then build & submit Eval B (`[cands, scores]` alone, CUDA Graphs ON) AFTER
        //      Eval A so Eval B stays fixed-topology and Eval B errors only drop Decode-Ahead.
        //    - On Metal: preserve existing single-CB (greedy) / CB-A+CB-B (sampled) path.
        let turn_cancelled = self
            .turn_cancel
            .as_ref()
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed));
        let is_cuda = crate::accelerator::cuda_ops_available();
        let chain32_would_trigger = is_cuda
            && full_accept
            && append_succeeded
            && muse_chain32_enabled()
            && muse_tree_lookup_enabled()
            && muse_tree_fixed_rows().is_none()
            && self.scheduled_dflash_states.get(&seq_id).is_some_and(|st| {
                if let ScheduledDraftContext::Dflash2(ctx) = &st.context {
                    let (ml, props) = ctx.propose_best_lookup_chain(CHAIN32_MIN_CONTINUATION);
                    ml >= LookupIndex::MAX_MATCH && props.len() >= CHAIN32_MIN_CONTINUATION
                } else {
                    false
                }
            });
        let decode_ahead_target = if will_continue
            && append_succeeded
            && !turn_cancelled
            && !chain32_would_trigger
            && muse_verify_tree_enabled()
            && self.supports_metal_solo_verify_tree()
            && let Some(&next_anchor) = emitted_tokens.last()
            && let Some(draft_block_size) = self
                .dflash2
                .as_ref()
                .map(|d| d.config.block_size)
                .filter(|&b| b > 0)
        {
            Some((next_anchor, draft_block_size))
        } else {
            None
        };

        if is_cuda {
            // CUDA Eval A: submit `[pending_pool_writes, draft_context, draft_window]`
            // FIRST with CUDA Graphs ON (solo L=1 fits cleanly in `graph_cache_`).
            let pending_pool_writes = self.collect_pending_pool_write_arrays();
            let (eval_a_res, had_draft_work) = {
                let mut eval_a_refs: Vec<&MxArray> =
                    Vec::with_capacity(pending_pool_writes.len() + 16);
                let mut seen: HashSet<usize> =
                    HashSet::with_capacity(pending_pool_writes.len() + 16);
                for arr in &pending_pool_writes {
                    if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                        eval_a_refs.push(arr);
                    }
                }
                let draft_start = eval_a_refs.len();
                if let Some(state) = self.scheduled_dflash_states.get(&seq_id) {
                    let mut ctx_refs = Vec::with_capacity(12);
                    state.context.collect_arrays(&mut ctx_refs);
                    for arr in ctx_refs {
                        if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                            eval_a_refs.push(arr);
                        }
                    }
                }
                if let Some(ref rt) = self.paged
                    && let Some(dw) = rt.draft_windows.get(&seq_id)
                {
                    let mut dw_refs = Vec::with_capacity(2);
                    dw.collect_arrays(&mut dw_refs);
                    for arr in dw_refs {
                        if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                            eval_a_refs.push(arr);
                        }
                    }
                }
                let had_draft = eval_a_refs.len() > draft_start;
                let res = if eval_a_refs.is_empty() {
                    Ok(())
                } else {
                    MxArray::async_eval_arrays_with_context(
                        &eval_a_refs,
                        "muse_scheduled_solo_tree_commit_eval_a",
                    )
                };
                (res, had_draft)
            };

            if let Err(err) = eval_a_res {
                timeline::lane_mark(seq_id, Mark::BoundarySubmit);
                if had_draft_work {
                    tracing::warn!(
                        seq_id,
                        error = %err,
                        "Muse-Glimmer solo CUDA Eval A failed; dropping draft state and \
                         retrying target-only KV flush under CudaGraphsGuard"
                    );
                    self.scheduled_dflash_states.remove(&seq_id);
                    self.dflash2_turn_contexts.remove(&seq_id);
                    if let Some(rt) = self.paged.as_mut() {
                        rt.invalidate_draft_window(seq_id);
                    }
                    let kv_res = {
                        let _no_graphs =
                            crate::accelerator::CudaGraphsGuard::disable_for_dynamic_batch();
                        self.submit_pending_pool_writes_async(
                            "muse_scheduled_solo_tree_kv_fallback",
                        )
                    };
                    if let Err(kv_err) = kv_res {
                        drop(pending_pool_writes);
                        let rollback_lanes = make_rollback_lane(open.prior_blocks);
                        self.rollback_failed_solo_commit(
                            &rollback_lanes,
                            pre_commit_pool_snapshot.take(),
                        );
                        return Err(kv_err);
                    }
                    return Ok(());
                }
                drop(pending_pool_writes);
                let rollback_lanes = make_rollback_lane(open.prior_blocks);
                self.rollback_failed_solo_commit(&rollback_lanes, pre_commit_pool_snapshot.take());
                return Err(err);
            }
            drop(pending_pool_writes);

            // CUDA Eval B: build & submit fixed-topology Decode-Ahead `[cands, scores]`
            // AFTER Eval A with CUDA Graphs ON! Any Eval B failure restores draft
            // cache handles and discards ONLY the Decode-Ahead handle without touching
            // committed target state.
            if let Some((next_anchor, draft_block_size)) = decode_ahead_target {
                let ahead_started = Instant::now();
                let prefetch_res: Result<(MxArray, MxArray)> = (|| {
                    let state = self
                        .scheduled_dflash_states
                        .get_mut(&seq_id)
                        .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                    let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                        return Err(Error::from_reason(
                            "Muse-Glimmer solo tree lost DFlash2 context",
                        ));
                    };
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    let view = MuseGlimmerTargetView {
                        embed_tokens: &self.embed_tokens,
                        lm_head: self.lm_head.as_ref(),
                    };
                    ctx.cache.save_pre_propose_handles();
                    ctx.propose_tree_lattice_graph(draft, &view, next_anchor, draft_block_size)
                })();
                match prefetch_res {
                    Ok((candidates, scores)) => {
                        let mut ahead_refs: Vec<&MxArray> = Vec::with_capacity(2);
                        if !candidates.is_available() {
                            ahead_refs.push(&candidates);
                        }
                        if !scores.is_available() && scores.as_raw_ptr() != candidates.as_raw_ptr()
                        {
                            ahead_refs.push(&scores);
                        }
                        let eval_b_res = if ahead_refs.is_empty() {
                            Ok(())
                        } else {
                            MxArray::async_eval_arrays_with_context(
                                &ahead_refs,
                                "muse_scheduled_solo_tree_commit_eval_b",
                            )
                        };
                        match eval_b_res {
                            Ok(()) => {
                                let build_elapsed = ahead_started.elapsed();
                                if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                                    if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                                    {
                                        ctx.cache.clear_pre_propose_handles();
                                    }
                                    state.prefetched_tree_lattice = Some(PrefetchedTreeLattice {
                                        anchor: next_anchor,
                                        committed,
                                        block_size: draft_block_size,
                                        candidates,
                                        scores,
                                        build_elapsed,
                                        lookup_synced_len,
                                        lookup_tail_len,
                                        cache_salt: lookup_salt,
                                    });
                                }
                            }
                            Err(err) => {
                                tracing::warn!(
                                    seq_id,
                                    error = %err,
                                    "Muse-Glimmer solo CUDA DecodeAhead Eval B submit failed; \
                                     restoring pre-propose handles and discarding DecodeAhead"
                                );
                                self.restore_scheduled_dflash_handles(seq_id);
                                if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                                    state.prefetched_tree_lattice = None;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            seq_id,
                            error = %err,
                            "Muse-Glimmer solo CUDA DecodeAhead Eval B build failed; \
                             restoring pre-propose handles and discarding DecodeAhead"
                        );
                        self.restore_scheduled_dflash_handles(seq_id);
                    }
                }
            }
            timeline::lane_mark(seq_id, Mark::BoundarySubmit);
            return Ok(());
        }

        if let Some((next_anchor, draft_block_size)) = decode_ahead_target {
            let ahead_started = Instant::now();
            let prefetch_res: Result<(MxArray, MxArray)> = (|| {
                let state = self
                    .scheduled_dflash_states
                    .get_mut(&seq_id)
                    .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                    return Err(Error::from_reason(
                        "Muse-Glimmer solo tree lost DFlash2 context",
                    ));
                };
                let draft = self
                    .dflash2
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                let view = MuseGlimmerTargetView {
                    embed_tokens: &self.embed_tokens,
                    lm_head: self.lm_head.as_ref(),
                };
                ctx.cache.save_pre_propose_handles();
                ctx.propose_tree_lattice_graph(draft, &view, next_anchor, draft_block_size)
            })();
            match prefetch_res {
                Ok((candidates, scores)) => {
                    let build_elapsed = ahead_started.elapsed();
                    if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                        state.prefetched_tree_lattice = Some(PrefetchedTreeLattice {
                            anchor: next_anchor,
                            committed,
                            block_size: draft_block_size,
                            candidates,
                            scores,
                            build_elapsed,
                            lookup_synced_len,
                            lookup_tail_len,
                            cache_salt: lookup_salt,
                        });
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        seq_id,
                        error = %err,
                        "Muse-Glimmer solo tree DecodeAhead prefetch build failed; \
                         restoring pre-propose handles while preserving target commit"
                    );
                    self.restore_scheduled_dflash_handles(seq_id);
                }
            }
        }

        let pending_pool_writes = self.collect_pending_pool_write_arrays();
        let has_ahead = self
            .scheduled_dflash_states
            .get(&seq_id)
            .and_then(|s| s.prefetched_tree_lattice.as_ref())
            .is_some();

        if !open.is_greedy && has_ahead {
            // Sampled solo turn with `DecodeAhead`: split into two back-to-back async
            // CommandBuffers on the same GPU stream so next cycle's host lattice
            // readback (`eval_arrays([cands, scores])`) wakes up IMMEDIATELY when CB A
            // finishes while the GPU executes CB B (52L KV compaction + 4-bit
            // `DraftContextWindow` quantize) in parallel with CPU tree building!
            let cb_a_res = {
                let mut cb_a_refs: Vec<&MxArray> = Vec::with_capacity(16);
                let mut seen: HashSet<usize> = HashSet::with_capacity(16);
                let ahead_pair = self
                    .scheduled_dflash_states
                    .get(&seq_id)
                    .and_then(|s| s.prefetched_tree_lattice.as_ref())
                    .map(|pre| (&pre.candidates, &pre.scores));
                if let Some((cands, scores)) = ahead_pair {
                    seen.insert(cands.as_raw_ptr() as usize);
                    seen.insert(scores.as_raw_ptr() as usize);
                }
                if let Some(state) = self.scheduled_dflash_states.get(&seq_id) {
                    let mut ctx_refs = Vec::with_capacity(12);
                    state.context.collect_arrays(&mut ctx_refs);
                    for arr in ctx_refs {
                        if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                            cb_a_refs.push(arr);
                        }
                    }
                }
                if let Some((cands, scores)) = ahead_pair {
                    let mut tail_seen = HashSet::with_capacity(2);
                    if !cands.is_available() && tail_seen.insert(cands.as_raw_ptr() as usize) {
                        cb_a_refs.push(cands);
                    }
                    if !scores.is_available() && tail_seen.insert(scores.as_raw_ptr() as usize) {
                        cb_a_refs.push(scores);
                    }
                }
                if cb_a_refs.is_empty() {
                    Ok(())
                } else {
                    MxArray::async_eval_arrays_with_context(
                        &cb_a_refs,
                        "muse_solo_tree_commit_draft_ahead",
                    )
                }
            };
            match cb_a_res {
                Ok(()) => {
                    // Once CB A has submitted the post-prefetch ring handles, clear
                    // `pre_propose_handles` so subsequent graph operations ALWAYS observe
                    // the in-flight `store_window_tail` dataflow edge.
                    if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                        && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                    {
                        ctx.cache.clear_pre_propose_handles();
                    }
                    let cb_b_res = {
                        let mut cb_b_refs: Vec<&MxArray> =
                            Vec::with_capacity(pending_pool_writes.len() + 4);
                        let mut seen: HashSet<usize> =
                            HashSet::with_capacity(pending_pool_writes.len() + 4);
                        for arr in &pending_pool_writes {
                            if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                                cb_b_refs.push(arr);
                            }
                        }
                        if let Some(ref rt) = self.paged
                            && let Some(dw) = rt.draft_windows.get(&seq_id)
                        {
                            let mut dw_refs = Vec::with_capacity(2);
                            dw.collect_arrays(&mut dw_refs);
                            for arr in dw_refs {
                                if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                                    cb_b_refs.push(arr);
                                }
                            }
                        }
                        if cb_b_refs.is_empty() {
                            Ok(())
                        } else {
                            MxArray::async_eval_arrays_with_context(
                                &cb_b_refs,
                                "muse_solo_tree_commit_kv_window",
                            )
                        }
                    };
                    timeline::lane_mark(seq_id, Mark::BoundarySubmit);
                    if let Err(err) = cb_b_res {
                        tracing::warn!(
                            seq_id,
                            error = %err,
                            "Muse-Glimmer solo tree KV/DraftWindow async CB B failed; \
                             invalidating draft window and submitting KV pool writes directly"
                        );
                        if let Some(rt) = self.paged.as_mut() {
                            rt.invalidate_draft_window(seq_id);
                        }
                        if let Err(kv_err) = self.submit_pending_pool_writes_async(
                            "muse_scheduled_solo_tree_kv_fallback",
                        ) {
                            drop(pending_pool_writes);
                            let rollback_lanes = make_rollback_lane(open.prior_blocks);
                            self.rollback_failed_solo_commit(
                                &rollback_lanes,
                                pre_commit_pool_snapshot.take(),
                            );
                            return Err(kv_err);
                        }
                    }
                }
                Err(err) => {
                    timeline::lane_mark(seq_id, Mark::BoundarySubmit);
                    tracing::warn!(
                        seq_id,
                        error = %err,
                        "Muse-Glimmer solo tree DecodeAhead async CB A failed; \
                         dropping prefetched draft and submitting KV pool writes directly"
                    );
                    if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                        state.clear_prefetched_tree_lattice();
                    }
                    self.restore_scheduled_dflash_handles(seq_id);
                    self.scheduled_dflash_states.remove(&seq_id);
                    self.dflash2_turn_contexts.remove(&seq_id);
                    if let Some(rt) = self.paged.as_mut() {
                        rt.invalidate_draft_window(seq_id);
                    }
                    if let Err(kv_err) = self
                        .submit_pending_pool_writes_async("muse_scheduled_solo_tree_kv_fallback")
                    {
                        drop(pending_pool_writes);
                        let rollback_lanes = make_rollback_lane(open.prior_blocks);
                        self.rollback_failed_solo_commit(
                            &rollback_lanes,
                            pre_commit_pool_snapshot.take(),
                        );
                        return Err(kv_err);
                    }
                }
            }
        } else {
            let async_submit_res = {
                let mut submit_refs: Vec<&MxArray> =
                    Vec::with_capacity(pending_pool_writes.len() + 18);
                let mut seen: HashSet<usize> =
                    HashSet::with_capacity(pending_pool_writes.len() + 18);
                // Reserve DecodeAhead output pointers so they are placed unconditionally LAST
                // for MLX LIFO co-scheduling inside the single merged CommandBuffer.
                let ahead_pair = self
                    .scheduled_dflash_states
                    .get(&seq_id)
                    .and_then(|s| s.prefetched_tree_lattice.as_ref())
                    .map(|pre| (&pre.candidates, &pre.scores));
                if let Some((cands, scores)) = ahead_pair {
                    seen.insert(cands.as_raw_ptr() as usize);
                    seen.insert(scores.as_raw_ptr() as usize);
                }
                for arr in &pending_pool_writes {
                    if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                        submit_refs.push(arr);
                    }
                }
                if let Some(state) = self.scheduled_dflash_states.get(&seq_id) {
                    let mut ctx_refs = Vec::with_capacity(12);
                    state.context.collect_arrays(&mut ctx_refs);
                    for arr in ctx_refs {
                        if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                            submit_refs.push(arr);
                        }
                    }
                }
                if let Some(ref rt) = self.paged
                    && let Some(dw) = rt.draft_windows.get(&seq_id)
                {
                    let mut dw_refs = Vec::with_capacity(2);
                    dw.collect_arrays(&mut dw_refs);
                    for arr in dw_refs {
                        if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                            submit_refs.push(arr);
                        }
                    }
                }
                if let Some((cands, scores)) = ahead_pair {
                    let mut tail_seen = HashSet::with_capacity(2);
                    if !cands.is_available() && tail_seen.insert(cands.as_raw_ptr() as usize) {
                        submit_refs.push(cands);
                    }
                    if !scores.is_available() && tail_seen.insert(scores.as_raw_ptr() as usize) {
                        submit_refs.push(scores);
                    }
                }
                if submit_refs.is_empty() {
                    Ok(())
                } else {
                    MxArray::async_eval_arrays_with_context(
                        &submit_refs,
                        "muse_scheduled_solo_tree_commit_async",
                    )
                }
            };
            timeline::lane_mark(seq_id, Mark::BoundarySubmit);

            match async_submit_res {
                Ok(()) => {
                    // Once `async_eval` has submitted the post-prefetch ring handles, clear
                    // `pre_propose_handles` so subsequent graph operations ALWAYS observe the
                    // in-flight `store_window_tail` dataflow edge.
                    if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                        && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                    {
                        ctx.cache.clear_pre_propose_handles();
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        seq_id,
                        error = %err,
                        "Muse-Glimmer solo tree merged async commit/prefetch failed; \
                         dropping prefetched draft and submitting KV pool writes directly"
                    );
                    if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                        state.clear_prefetched_tree_lattice();
                    }
                    self.restore_scheduled_dflash_handles(seq_id);
                    self.scheduled_dflash_states.remove(&seq_id);
                    self.dflash2_turn_contexts.remove(&seq_id);
                    if let Some(rt) = self.paged.as_mut() {
                        rt.invalidate_draft_window(seq_id);
                    }
                    if let Err(kv_err) = self
                        .submit_pending_pool_writes_async("muse_scheduled_solo_tree_kv_fallback")
                    {
                        drop(pending_pool_writes);
                        let rollback_lanes = make_rollback_lane(open.prior_blocks);
                        self.rollback_failed_solo_commit(
                            &rollback_lanes,
                            pre_commit_pool_snapshot.take(),
                        );
                        return Err(kv_err);
                    }
                }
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
        self.clear_prefetched_multi_lane_tree_for(seq_id);
        let open = if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
            state.clear_prefetched_tree_lattice();
            state.last_full_accept = false;
            if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                ctx.invalidate_lookup_sync();
            }
            state.open_solo_tree.take()
        } else {
            None
        };
        if let Some(open) = open {
            let MuseOpenSoloTree {
                anchor_pos,
                tree_len,
                prior_blocks,
                ..
            } = open;
            let fence_ok = self.rollback_recorded_solo_kv(&[(seq_id, tree_len)], None);
            self.release_or_quarantine_tree_blocks(
                &[(seq_id, anchor_pos, prior_blocks.as_slice())],
                fence_ok,
            );
        }
    }

    /// Execute a concatenated multi-lane (`L in 2..=4`, `total_rows <= 32`)
    /// target verify-tree forward pass directly from device-resident GPU arrays
    /// (`input_tokens_2d: [total_rows, 1] UInt32`, `offsets: [total_rows] Int32`,
    /// Execute a multi-lane ragged verify-tree forward pass through final RMSNorm,
    /// returning `(normed_2d [total_rows, H], taps)`.
    #[allow(clippy::too_many_arguments)]
    fn run_scheduled_multi_lane_verify_tree_normed_device(
        &mut self,
        metadata: &[PagedRaggedRow],
        input_tokens_2d: &MxArray,
        offsets: &MxArray,
        lane_tree_rows: &[Option<&MxArray>],
        total_rows: usize,
        early_submit_layer: usize,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        if total_rows == 0 || total_rows > MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer multi-lane verify tree invalid total_rows={total_rows} (expected 1..={MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS})"
            )));
        }
        if metadata.is_empty() || metadata.len() != lane_tree_rows.len() {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer multi-lane verify tree metadata len {} != lane_tree_rows len {}",
                metadata.len(),
                lane_tree_rows.len()
            )));
        }
        let meta_rows: usize = metadata.iter().map(|row| row.query_len as usize).sum();
        if meta_rows != total_rows {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer multi-lane verify tree metadata rows {meta_rows} != total_rows {total_rows}"
            )));
        }
        for (lane_idx, (row, tr_opt)) in metadata.iter().zip(lane_tree_rows.iter()).enumerate() {
            if let Some(tr) = tr_opt
                && (tr.ndim()? != 2
                    || tr.shape_at(0)? != i64::from(row.query_len)
                    || tr.shape_at(1)? != 2
                    || tr.dtype()? != DType::Uint32)
            {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer multi-lane verify tree lane {lane_idx} tree_rows must be UInt32 [{}, 2], got {:?} {:?}",
                    row.query_len,
                    tr.dtype()?,
                    tr.shape()?.as_ref()
                )));
            }
        }
        let total_rows_i64 = total_rows as i64;
        if input_tokens_2d.ndim()? != 2
            || input_tokens_2d.shape_at(0)? != total_rows_i64
            || input_tokens_2d.shape_at(1)? != 1
        {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer multi-lane verify tree input_tokens_2d must be [{total_rows_i64}, 1], got {:?}",
                input_tokens_2d.shape()?.as_ref()
            )));
        }
        if offsets.ndim()? != 1
            || offsets.shape_at(0)? != total_rows_i64
            || offsets.dtype()? != DType::Int32
        {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer multi-lane verify tree offsets must be Int32 [{total_rows_i64}], got {:?} {:?}",
                offsets.dtype()?,
                offsets.shape()?.as_ref()
            )));
        }
        let tap_layers = self
            .active_draft_tap_layers()
            .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?
            .to_vec();
        let hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(input_tokens_2d)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let hidden_dim = hidden.shape_at(2)?;
        let mut taps = Vec::with_capacity(tap_layers.len());
        let n_layers = self.layers.len();
        #[cfg(any(test, feature = "test-hooks"))]
        let fail_after_layer =
            TEST_FAIL_NEXT_MULTI_LANE_VERIFY_TREE_AFTER_LAYER.with(|c| c.replace(None));

        let normed_final = if n_layers == 0 {
            self.final_norm.forward(&hidden)?
        } else {
            let group_slot_mappings = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let num_groups = paged.decode_windows.len();
                let mut mappings: Vec<Option<(MxArray, u32)>> = vec![None; num_groups];
                for route in paged.routes.iter().take(n_layers) {
                    let gid = route.group_id;
                    if gid >= num_groups {
                        return Err(Error::from_reason(format!(
                            "Muse layer route group_id {gid} out of bounds ({num_groups})"
                        )));
                    }
                    if mappings[gid].is_none() {
                        let adapter = paged
                            .coordinator
                            .adapter_mut(gid)
                            .map_err(Error::from_reason)?;
                        mappings[gid] = Some(
                            adapter
                                .build_ragged_slot_mapping(metadata)
                                .map_err(Error::from_reason)?,
                        );
                    }
                }
                mappings
            };

            let layer0: &MuseGlimmerDecoderLayer = unsafe { &*self.layers.as_ptr() };
            let normed0 = layer0.input_layernorm().forward(&hidden)?;
            let mut pending = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let (group_id, paged_idx) = {
                    let route = paged
                        .routes
                        .first()
                        .ok_or_else(|| Error::from_reason("Muse layer route missing"))?;
                    (route.group_id, route.physical_layer_ordinal as u32)
                };
                let window: PagedWindowSlot = paged.decode_windows[group_id];
                let slot_mapping = group_slot_mappings[group_id]
                    .as_ref()
                    .map(|(arr, total)| (arr, *total));
                let adapter = paged
                    .coordinator
                    .adapter_mut(group_id)
                    .map_err(Error::from_reason)?;
                layer0.forward_paged_ragged_pre_normed_pending_with_slot_mapping_trees(
                    &hidden,
                    &normed0,
                    adapter,
                    paged_idx,
                    metadata,
                    offsets,
                    window,
                    self.row_exact_decode_projections,
                    slot_mapping,
                    lane_tree_rows,
                )?
            };
            #[cfg(any(test, feature = "test-hooks"))]
            if fail_after_layer == Some(0) {
                return Err(Error::from_reason(
                    "simulated multi-lane verify tree failure after layer 0",
                ));
            }

            for index in 1..n_layers {
                let prev_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index - 1) };
                let curr_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index) };
                let (prev_out, next_normed) = prev_layer
                    .fuse_post_ffn_with_next_norm(&pending, curr_layer.input_layernorm())?;
                if tap_layers.binary_search(&(index - 1)).is_ok() {
                    taps.push(prev_out.reshape(&[total_rows_i64, hidden_dim])?);
                }
                if index == early_submit_layer
                    && n_layers > 16
                    && scheduled_async_overlap_available()
                    && !crate::accelerator::cuda_ops_available()
                {
                    MxArray::async_eval_arrays_with_context(
                        &[&prev_out, &next_normed],
                        "muse_multi_lane_verify_tree_early_submit",
                    )?;
                    #[cfg(any(test, feature = "test-hooks"))]
                    MUSE_MULTI_LANE_EARLY_SUBMIT_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                }
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let (group_id, paged_idx) = {
                    let route = paged
                        .routes
                        .get(index)
                        .ok_or_else(|| Error::from_reason("Muse layer route missing"))?;
                    (route.group_id, route.physical_layer_ordinal as u32)
                };
                let window: PagedWindowSlot = paged.decode_windows[group_id];
                let slot_mapping = group_slot_mappings[group_id]
                    .as_ref()
                    .map(|(arr, total)| (arr, *total));
                let adapter = paged
                    .coordinator
                    .adapter_mut(group_id)
                    .map_err(Error::from_reason)?;
                pending = curr_layer
                    .forward_paged_ragged_pre_normed_pending_with_slot_mapping_trees(
                        &prev_out,
                        &next_normed,
                        adapter,
                        paged_idx,
                        metadata,
                        offsets,
                        window,
                        self.row_exact_decode_projections,
                        slot_mapping,
                        lane_tree_rows,
                    )?;
                #[cfg(any(test, feature = "test-hooks"))]
                if fail_after_layer == Some(index) {
                    return Err(Error::from_reason(format!(
                        "simulated multi-lane verify tree failure after layer {index}"
                    )));
                }
            }

            let last_idx = n_layers - 1;
            let last_layer: &MuseGlimmerDecoderLayer =
                unsafe { &*self.layers.as_ptr().add(last_idx) };
            let (last_h, normed) =
                last_layer.fuse_post_ffn_with_next_norm(&pending, &self.final_norm)?;
            if tap_layers.binary_search(&last_idx).is_ok() {
                taps.push(last_h.reshape(&[total_rows_i64, hidden_dim])?);
            }
            normed
        };

        if taps.len() != tap_layers.len() {
            return Err(Error::from_reason(
                "Muse-Glimmer multi-lane verify tree missed DFlash2 taps",
            ));
        }
        let normed_2d = normed_final.reshape(&[total_rows_i64, hidden_dim])?;
        Ok((normed_2d, taps))
    }

    /// per-lane `lane_tree_rows: &[Option<&MxArray>]`) with wave-hoisted
    /// per-group `slot_mapping`, layer-8 early submit, cross-layer fused
    /// sandwich norms, and `[total_rows, H]` tap capture.
    ///
    /// - When `greedy_argmax == true`: returns `[total_rows]` Int32 argmax IDs.
    /// - When `greedy_argmax == false`: returns `[total_rows, V]` softcapped logits.
    #[allow(clippy::too_many_arguments)]
    fn run_scheduled_multi_lane_verify_tree_forward_device(
        &mut self,
        metadata: &[PagedRaggedRow],
        input_tokens_2d: &MxArray,
        offsets: &MxArray,
        lane_tree_rows: &[Option<&MxArray>],
        total_rows: usize,
        greedy_argmax: bool,
        early_submit_layer: usize,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let (normed_2d, taps) = self.run_scheduled_multi_lane_verify_tree_normed_device(
            metadata,
            input_tokens_2d,
            offsets,
            lane_tree_rows,
            total_rows,
            early_submit_layer,
        )?;
        let output = self.project_logits_from_normed_2d(&normed_2d, greedy_argmax)?;
        Ok((output, taps))
    }

    fn snapshot_multi_lane_kv_reservations(
        &self,
        seq_ids: &[SeqId],
        anchor_positions: &[u32],
    ) -> Result<Vec<MultiLaneKvReservationSnapshot>> {
        if seq_ids.len() != anchor_positions.len() {
            return Err(Error::from_reason(format!(
                "Muse multi-lane verify tree snapshot seq_ids len {} != anchor_positions len {}",
                seq_ids.len(),
                anchor_positions.len()
            )));
        }
        let rt = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
        let num_groups = rt.coordinator.groups().len();
        let mut out = Vec::with_capacity(seq_ids.len());
        for (&seq_id, &anchor_pos) in seq_ids.iter().zip(anchor_positions.iter()) {
            let mut per_group = Vec::with_capacity(num_groups);
            for gid in 0..num_groups {
                let adapter = rt.coordinator.adapter(gid).map_err(Error::from_reason)?;
                let blocks = adapter
                    .block_table_for(seq_id)
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "Muse multi-lane verify tree missing block table for seq {seq_id} group {gid}"
                        ))
                    })?
                    .num_blocks();
                per_group.push((blocks, adapter.block_refusal_for(seq_id)));
            }
            out.push(MultiLaneKvReservationSnapshot {
                seq_id,
                anchor_pos,
                per_group,
            });
        }
        Ok(out)
    }

    /// Record GPU sync fault state on every KV group after a rollback fence
    /// failure (`fence_ok == false`) and block quarantine pass:
    /// - Groups holding quarantined blocks record a recoverable quarantine sync
    ///   fault (preserving `non_quarantine_sync_faulted` so a later checked
    ///   stream drain can release the pins and re-enable `try_grow_pool`).
    /// - Groups with zero quarantined blocks conservatively latch a sticky
    ///   non-quarantine sync fault because `try_recover_quarantined_blocks`
    ///   fast-paths when `quarantined_blocks.is_empty()`.
    fn latch_rollback_fence_faults(&mut self) {
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        let num_groups = rt.coordinator.groups().len();
        for gid in 0..num_groups {
            if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                if adapter.has_quarantined_blocks() {
                    adapter.mark_quarantine_sync_faulted();
                } else {
                    adapter.mark_gpu_sync_faulted();
                }
            }
        }
    }

    fn release_or_quarantine_tree_blocks(
        &mut self,
        lanes: &[(SeqId, u32, &[usize])],
        fence_ok: bool,
    ) {
        if let Some(rt) = self.paged.as_mut() {
            let num_groups = rt.coordinator.groups().len();
            for &(seq_id, anchor_pos, prior_blocks) in lanes {
                for (gid, &keep_blocks) in prior_blocks.iter().enumerate().take(num_groups) {
                    if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                        if fence_ok {
                            let _ = adapter.release_unrecorded_tail_blocks_for(seq_id, keep_blocks);
                        } else {
                            let _ = adapter.quarantine_blocks_from_token_for(
                                seq_id,
                                anchor_pos,
                                keep_blocks,
                            );
                        }
                    }
                }
            }
        }
        if !fence_ok {
            self.latch_rollback_fence_faults();
        }
    }

    fn rollback_multi_lane_kv_reservations(
        &mut self,
        snapshots: &[MultiLaneKvReservationSnapshot],
        fence_ok: bool,
    ) {
        if let Some(rt) = self.paged.as_mut() {
            let num_groups = rt.coordinator.groups().len();
            for snap in snapshots {
                for (gid, &(keep_blocks, prior_refusal)) in
                    snap.per_group.iter().enumerate().take(num_groups)
                {
                    if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                        if fence_ok {
                            let _ = adapter
                                .release_unrecorded_tail_blocks_for(snap.seq_id, keep_blocks);
                        } else {
                            let _ = adapter.quarantine_blocks_from_token_for(
                                snap.seq_id,
                                snap.anchor_pos,
                                keep_blocks,
                            );
                        }
                        adapter.restore_block_refusal_for(snap.seq_id, prior_refusal);
                    }
                }
            }
        }
        if !fence_ok {
            self.latch_rollback_fence_faults();
        }
    }

    fn rollback_failed_tree_commit(
        &mut self,
        lanes: &[MultiLaneCommitRollbackLane],
        pre_commit_pool_snapshot: Option<Vec<(usize, PendingPoolWritesSnapshot)>>,
        fence_context: &str,
    ) {
        for lane in lanes {
            self.clear_prefetched_multi_lane_tree_for(lane.seq_id);
            if let Some(state) = self.scheduled_dflash_states.get_mut(&lane.seq_id) {
                state.clear_prefetched_tree_lattice();
            }
            self.scheduled_dflash_states.remove(&lane.seq_id);
            self.dflash2_turn_contexts.remove(&lane.seq_id);
        }
        let fence_ok = synchronize_active_gpu_stream_checked(fence_context).is_ok();
        if let Some(rt) = self.paged.as_mut() {
            rt.coordinator.clear_prefill_workspaces_all();
            if let Some(snapshot) = pre_commit_pool_snapshot {
                rt.coordinator.restore_pending_pool_writes_all(snapshot);
            }
            let num_groups = rt.coordinator.groups().len();
            for lane in lanes {
                rt.invalidate_draft_window(lane.seq_id);
                let rollback_tokens = lane.committed.saturating_sub(lane.anchor_pos);
                if rollback_tokens > 0 {
                    let _ = rt
                        .coordinator
                        .rollback_last_tokens_all(lane.seq_id, rollback_tokens);
                }
                for (gid, &keep_blocks) in lane.prior_blocks.iter().enumerate().take(num_groups) {
                    if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                        if fence_ok {
                            let _ = adapter
                                .release_unrecorded_tail_blocks_for(lane.seq_id, keep_blocks);
                        } else {
                            let _ = adapter.quarantine_blocks_from_token_for(
                                lane.seq_id,
                                lane.anchor_pos,
                                keep_blocks,
                            );
                        }
                    }
                }
            }
        }
        if !fence_ok {
            self.latch_rollback_fence_faults();
        }
    }

    fn rollback_failed_solo_commit(
        &mut self,
        lanes: &[MultiLaneCommitRollbackLane],
        pre_commit_pool_snapshot: Option<Vec<(usize, PendingPoolWritesSnapshot)>>,
    ) {
        self.rollback_failed_tree_commit(
            lanes,
            pre_commit_pool_snapshot,
            "muse_solo_tree_commit_rollback",
        );
    }

    fn rollback_failed_multi_lane_commit(
        &mut self,
        lanes: &[MultiLaneCommitRollbackLane],
        pre_commit_pool_snapshot: Option<Vec<(usize, PendingPoolWritesSnapshot)>>,
    ) {
        self.rollback_failed_tree_commit(
            lanes,
            pre_commit_pool_snapshot,
            "muse_multi_lane_tree_commit_rollback",
        );
    }

    fn rollback_recorded_tree_kv(
        &mut self,
        recorded: &[(SeqId, usize)],
        prior_pool_writes: Option<Vec<(usize, PendingPoolWritesSnapshot)>>,
        fence_context: &str,
    ) -> bool {
        if recorded.is_empty() && prior_pool_writes.is_none() {
            return true;
        }
        let fence_ok = synchronize_active_gpu_stream_checked(fence_context).is_ok();
        if let Some(rt) = self.paged.as_mut() {
            rt.coordinator.clear_prefill_workspaces_all();
            if let Some(snapshot) = prior_pool_writes {
                rt.coordinator.restore_pending_pool_writes_all(snapshot);
            }
            for &(seq_id, count) in recorded {
                if count > 0 {
                    let _ = rt
                        .coordinator
                        .rollback_last_tokens_all(seq_id, count as u32);
                }
            }
        }
        fence_ok
    }

    fn rollback_recorded_solo_kv(
        &mut self,
        recorded: &[(SeqId, usize)],
        prior_pool_writes: Option<Vec<(usize, PendingPoolWritesSnapshot)>>,
    ) -> bool {
        self.rollback_recorded_tree_kv(recorded, prior_pool_writes, "muse_solo_tree_rollback")
    }

    fn rollback_recorded_multi_lane_kv(
        &mut self,
        recorded: &[(SeqId, usize)],
        prior_pool_writes: Option<Vec<(usize, PendingPoolWritesSnapshot)>>,
    ) -> bool {
        self.rollback_recorded_tree_kv(recorded, prior_pool_writes, "muse_multi_lane_tree_rollback")
    }

    /// Attempt one scheduled multi-lane (`L in 2..=4`, `total_rows <= 32`)
    /// VerifyTree cycle across concurrent speculative and/or AR peer lanes in
    /// ONE concatenated 52-layer forward pass and ONE verify readback.
    ///
    /// Supports BOTH:
    /// - All-greedy multi-lane GPU trees (`select_tree_gpu_v2` per spec lane,
    ///   zero mid-cycle D2H sync)
    /// - Sampled (`temperature > 0`, including `temperature = 1.0`) and mixed
    ///   greedy+sampled multi-lane trees via joint survival-probability ragged
    ///   allocation + batched `submit_sampled_tree_rows_batched`.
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
        let num_lanes = lanes.len();
        if !muse_verify_tree_enabled() || !(2..=MUSE_WAVE_LANES).contains(&num_lanes) {
            return Ok(None);
        }
        let Some(draft_block_size) = self
            .dflash2
            .as_ref()
            .map(|d| d.config.block_size)
            .filter(|&b| b > 0)
        else {
            return Ok(None);
        };
        if self.scheduled_dflash_verify.is_some()
            || self.open_multi_lane_tree.is_some()
            || !self.supports_metal_solo_verify_tree()
        {
            return Ok(None);
        }

        // 1. Validate ALL lanes BEFORE mutating RNG or KV state.
        let mut seen_seqs: HashSet<SeqId> = HashSet::with_capacity(num_lanes);
        let mut per_lane_greedy = Vec::with_capacity(num_lanes);
        let mut lane_speculative = Vec::with_capacity(num_lanes);
        let mut anchor_positions = Vec::with_capacity(num_lanes);
        let mut seq_ids = Vec::with_capacity(num_lanes);
        for req in lanes.iter() {
            if !seen_seqs.insert(req.seq_id) {
                return Ok(None);
            }
            seq_ids.push(req.seq_id);
            let sampling_cfg = req.params.sampling_config.unwrap_or_default();
            let temperature = sampling_cfg.temperature.unwrap_or(1.0);
            let penalties_no_op = req.params.repetition_penalty == 1.0
                && req.params.presence_penalty == 0.0
                && req.params.frequency_penalty == 0.0;
            let is_greedy = is_greedy_temperature(temperature) && penalties_no_op;
            let is_sampled =
                !is_greedy_temperature(temperature) && sampled_tree_params_supported(req.params);
            if !is_greedy && !is_sampled {
                return Ok(None);
            }
            per_lane_greedy.push(is_greedy);

            let anchor_pos = {
                let Some(rt) = self.paged.as_ref() else {
                    return Ok(None);
                };
                let frontier_ok = rt
                    .coordinator
                    .spec_frontier(req.seq_id)
                    .is_some_and(|f| f.attn_tokens == u64::from(req.first_position));
                if !frontier_ok {
                    return Ok(None);
                }
                match rt.coordinator.request_token_count_all(req.seq_id) {
                    Ok(pos) if pos == req.first_position => pos,
                    _ => return Ok(None),
                }
            };
            anchor_positions.push(anchor_pos);

            let is_spec = req.speculative
                && req.max_nodes >= 2
                && req.max_depth >= 1
                && req.params.mtp_depth >= draft_block_size.max(1);
            if is_spec {
                let Some(state) = self.scheduled_dflash_states.get(&req.seq_id) else {
                    return Ok(None);
                };
                if state.has_open_verify()
                    || !matches!(state.context, ScheduledDraftContext::Dflash2(_))
                    || state.logical_len() as u32 != req.first_position
                {
                    return Ok(None);
                }
            }
            lane_speculative.push(is_spec);
        }

        let spec_indices: Vec<usize> = lane_speculative
            .iter()
            .enumerate()
            .filter_map(|(idx, &s)| s.then_some(idx))
            .collect();
        if spec_indices.is_empty() {
            return Ok(None);
        }

        // 2 & 3. Consume `MultiLaneDecodeAhead` (or lone solo `DecodeAhead`) entries
        //    matching `(anchor, first_position, draft_block_size)` FIRST so we can
        //    run O(1) SAM sync skip using the carried `(lookup_synced_len, tail, salt)`
        //    metadata, reset solo `last_full_accept = false` on multi-lane entry, and
        //    batch-propose only unmatched speculative lanes lazily without host sync.
        let mut prefetched_multi = self.prefetched_multi_lane_tree.take();
        let mut lane_arrays: Vec<Option<(MxArray, MxArray)>> =
            (0..num_lanes).map(|_| None).collect();
        let mut used_prefetched = vec![false; num_lanes];
        let mut lane_prefetch_meta: Vec<Option<(Option<usize>, usize, u64)>> =
            (0..num_lanes).map(|_| None).collect();
        let mut ahead_build_elapsed = Duration::ZERO;
        let mut missing_spec_indices: Vec<usize> = Vec::new();

        for &idx in &spec_indices {
            let req = &lanes[idx];
            let multi_hit = prefetched_multi.as_mut().and_then(|pre| {
                let remaining_before = pre.entries.len() as u32;
                let entry = pre.entries.remove(&req.seq_id)?;
                let share = if pre.entries.is_empty() || remaining_before <= 1 {
                    std::mem::take(&mut pre.build_elapsed)
                } else {
                    let s = pre.build_elapsed / remaining_before;
                    pre.build_elapsed = pre.build_elapsed.saturating_sub(s);
                    s
                };
                if entry.anchor == req.anchor
                    && entry.committed == req.first_position
                    && entry.block_size == draft_block_size
                {
                    #[cfg(any(test, feature = "test-hooks"))]
                    MUSE_DECODE_AHEAD_HITS.with(|c| c.set(c.get().saturating_add(1)));
                    ahead_build_elapsed += share;
                    Some((
                        (entry.candidates, entry.scores),
                        (
                            entry.lookup_synced_len,
                            entry.lookup_tail_len,
                            entry.cache_salt,
                        ),
                    ))
                } else {
                    #[cfg(any(test, feature = "test-hooks"))]
                    MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.set(c.get().saturating_add(1)));
                    None
                }
            });
            let solo_entry = self
                .scheduled_dflash_states
                .get_mut(&req.seq_id)
                .and_then(|s| s.prefetched_tree_lattice.take());
            let hit = if multi_hit.is_some() {
                if solo_entry.is_some() {
                    #[cfg(any(test, feature = "test-hooks"))]
                    MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.set(c.get().saturating_add(1)));
                }
                multi_hit
            } else {
                match solo_entry {
                    Some(pre)
                        if pre.anchor == req.anchor
                            && pre.committed == req.first_position
                            && pre.block_size == draft_block_size =>
                    {
                        #[cfg(any(test, feature = "test-hooks"))]
                        MUSE_DECODE_AHEAD_HITS.with(|c| c.set(c.get().saturating_add(1)));
                        ahead_build_elapsed += pre.build_elapsed;
                        Some((
                            (pre.candidates, pre.scores),
                            (pre.lookup_synced_len, pre.lookup_tail_len, pre.cache_salt),
                        ))
                    }
                    Some(_) => {
                        #[cfg(any(test, feature = "test-hooks"))]
                        MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.set(c.get().saturating_add(1)));
                        None
                    }
                    None => None,
                }
            };
            if let Some((pair, meta)) = hit {
                lane_arrays[idx] = Some(pair);
                lane_prefetch_meta[idx] = Some(meta);
                used_prefetched[idx] = true;
            } else {
                missing_spec_indices.push(idx);
            }
        }
        // Retain unmatched entries belonging to paused live peers still tracked in
        // `active_scheduled_seqs` (and not participating in this wave); drop & count
        // any genuinely stale entries.
        if let Some(mut remaining) = prefetched_multi {
            #[cfg(any(test, feature = "test-hooks"))]
            let before = remaining.entries.len();
            remaining.entries.retain(|&seq_id, _| {
                !seen_seqs.contains(&seq_id)
                    && self
                        .paged
                        .as_ref()
                        .is_some_and(|rt| rt.active_scheduled_seqs.contains(&seq_id))
                    && self.scheduled_dflash_states.contains_key(&seq_id)
            });
            #[cfg(any(test, feature = "test-hooks"))]
            {
                let dropped = before.saturating_sub(remaining.entries.len());
                if dropped > 0 {
                    MUSE_DECODE_AHEAD_INVALIDATIONS
                        .with(|c| c.set(c.get().saturating_add(dropped as u64)));
                }
            }
            if !remaining.entries.is_empty() {
                self.prefetched_multi_lane_tree = Some(remaining);
            }
        }

        // O(1) SAM sync skip & lookup snapshots for speculative lanes.
        let lookup_enabled = muse_tree_lookup_enabled();
        let mut lookups: Vec<Option<TreeLookupQuery>> = (0..num_lanes).map(|_| None).collect();
        for &idx in &spec_indices {
            let req = &lanes[idx];
            let seq_salt = self.seq_cache_salt(req.seq_id, Some(req.params.cache_salt));
            let tokenizer = self.tokenizer.as_deref();
            if let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id) {
                state.last_full_accept = false;
                if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                    if lookup_enabled {
                        let (synced_len, tail_len, salt_ok) = match lane_prefetch_meta[idx] {
                            Some((s_len, t_len, salt)) => (s_len, t_len, salt == seq_salt),
                            None => (ctx.lookup_synced_len, ctx.lookup_tail_len, true),
                        };
                        let lookup_already_synced = ctx.lookup.total_len()
                            == req.token_history.len()
                            && ctx.lookup_cache_salt == Some(seq_salt)
                            && salt_ok
                            && synced_len == Some(req.token_history.len())
                            && {
                                let lt = ctx.lookup.tokens();
                                let ht = req.token_history;
                                let tail = tail_len.min(lt.len()).min(ht.len());
                                tail > 0 && lt[lt.len() - tail..] == ht[ht.len() - tail..]
                            };
                        if lookup_already_synced {
                            ctx.sync_stripped_lookup(req.token_history, tokenizer);
                        } else {
                            ctx.sync_lookup_history_with_stripped(
                                req.token_history,
                                seq_salt,
                                tokenizer,
                            );
                        }
                    }
                    lookups[idx] = Some(ctx.prepare_lookup(lookup_enabled, req.max_depth));
                }
            }
        }

        let propose_started = Instant::now();
        let mut proposed_seqs: Vec<SeqId> = Vec::with_capacity(missing_spec_indices.len());
        if !missing_spec_indices.is_empty() {
            let mut extracted: Vec<(usize, SeqId, ScheduledDFlashState)> =
                Vec::with_capacity(missing_spec_indices.len());
            let mut anchors: Vec<u32> = Vec::with_capacity(missing_spec_indices.len());
            for &idx in &missing_spec_indices {
                let seq_id = lanes[idx].seq_id;
                let Some(state) = self.scheduled_dflash_states.remove(&seq_id) else {
                    for (_, s, st) in extracted {
                        self.scheduled_dflash_states.insert(s, st);
                    }
                    return Ok(None);
                };
                extracted.push((idx, seq_id, state));
                anchors.push(lanes[idx].anchor);
            }

            let pairs_res: Vec<Result<(MxArray, MxArray)>> = {
                let draft = self
                    .dflash2
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                let mut view = MuseGlimmerTargetView {
                    embed_tokens: &self.embed_tokens,
                    lm_head: self.lm_head.as_ref(),
                };
                if extracted.len() == 1 {
                    let (_, _, ref mut state) = extracted[0];
                    let res = match &mut state.context {
                        ScheduledDraftContext::Dflash2(ctx) => {
                            ctx.cache.save_pre_propose_handles();
                            ctx.propose_tree_lattice_graph(
                                draft,
                                &view,
                                anchors[0],
                                draft_block_size,
                            )
                        }
                        ScheduledDraftContext::Legacy(_) => Err(Error::from_reason(
                            "Muse multi-lane tree encountered legacy DFlash lane",
                        )),
                    };
                    vec![res]
                } else {
                    let extracted_len = extracted.len();
                    let mut ctx_refs: Vec<&mut DFlash2ContextCache> =
                        Vec::with_capacity(extracted_len);
                    for (_, _, state) in &mut extracted {
                        if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                            ctx.cache.save_pre_propose_handles();
                            ctx_refs.push(&mut ctx.cache);
                        }
                    }
                    if ctx_refs.len() != extracted_len {
                        (0..extracted_len)
                            .map(|_| {
                                Err(Error::from_reason(
                                    "Muse multi-lane tree encountered legacy DFlash lane",
                                ))
                            })
                            .collect()
                    } else {
                        draft.propose_tree_lattice_arrays_batched_graph_only(
                            &mut view,
                            &mut ctx_refs,
                            &anchors,
                            draft_block_size,
                        )
                    }
                }
            };

            let mut any_propose_err = false;
            for ((idx, seq_id, mut state), pair_res) in extracted.into_iter().zip(pairs_res) {
                match pair_res {
                    Ok(pair) => {
                        lane_arrays[idx] = Some(pair);
                        proposed_seqs.push(seq_id);
                        self.scheduled_dflash_states.insert(seq_id, state);
                    }
                    Err(err) => {
                        tracing::warn!(
                            seq_id,
                            error = %err,
                            "Muse-Glimmer multi-lane tree propose failed; dropping draft state \
                             and declining wave cleanly"
                        );
                        if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                            ctx.cache.restore_pre_propose_handles();
                        }
                        self.dflash2_turn_contexts.remove(&seq_id);
                        any_propose_err = true;
                    }
                }
            }
            if any_propose_err {
                for seq_id in proposed_seqs {
                    self.restore_scheduled_dflash_handles(seq_id);
                }
                return Ok(None);
            }
        }
        for &seq_id in &seq_ids {
            timeline::lane_mark(seq_id, Mark::DraftGraph);
        }

        let fixed_rows = muse_tree_fixed_rows();
        let effective_caps: Vec<usize> = lanes
            .iter()
            .enumerate()
            .map(|(idx, req)| {
                if !lane_speculative[idx] {
                    return 1;
                }
                let cap = req
                    .max_nodes
                    .min(req.max_depth.saturating_add(1))
                    .clamp(1, MAX_TREE_NODES);
                match fixed_rows {
                    Some(fixed) => cap.min(fixed).max(1),
                    None => cap,
                }
            })
            .collect();

        // 4A. Zero-mid-cycle-D2H-sync All-Greedy GPU Tree path (`temperature == 0`
        //     for all lanes): runs `select_tree_gpu_v2` per spec lane on GPU,
        //     concatenates all `L` lanes (spec + 1-row AR peers) into ONE 52-layer
        //     forward pass, and performs ONE SINGLE verify readback!
        let all_greedy = per_lane_greedy.iter().all(|&g| g);
        let gpu_tree_eligible = all_greedy
            && muse_gpu_tree_enabled()
            && matches!(
                active_backend(),
                ActiveBackend::MetalGpu | ActiveBackend::CudaGpu
            )
            && spec_indices.iter().all(|&idx| {
                lane_arrays[idx].as_ref().is_some_and(|(cands, _)| {
                    cands.ndim().ok() == Some(3)
                        && cands.shape_at(0).ok() == Some(1)
                        && cands.shape_at(2).ok() == Some(16)
                })
            });

        if gpu_tree_eligible {
            let max_ctx_len = anchor_positions.iter().copied().max().unwrap_or(0) as usize;
            let ar_rows = num_lanes - spec_indices.len();
            let spec_budget_total = MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS.saturating_sub(ar_rows);
            let spec_count = spec_indices.len();
            let base_share = (spec_budget_total / spec_count).clamp(1, MAX_TREE_NODES);
            let mut rem = spec_budget_total % spec_count;
            let mut gpu_budgets = vec![1usize; num_lanes];
            for &idx in &spec_indices {
                let extra = usize::from(rem > 0);
                rem = rem.saturating_sub(1);
                let lookup_len = lookups[idx].as_ref().map_or(0, |q| q.lookup_len);
                let lane_cap = match fixed_rows {
                    Some(_) => effective_caps[idx],
                    None => self.gpu_tree_node_budget(
                        num_lanes,
                        anchor_positions[idx],
                        effective_caps[idx],
                        lookup_len,
                    ),
                };
                gpu_budgets[idx] = (base_share + extra).min(lane_cap).max(1);
            }

            let prior_kv = self.snapshot_multi_lane_kv_reservations(&seq_ids, &anchor_positions)?;
            let reserve_ok: Result<bool> = (|| {
                for (idx, &seq_id) in seq_ids.iter().enumerate() {
                    let want = gpu_budgets[idx];
                    if self.try_reserve_solo_tree_lookahead(seq_id, want)? {
                        continue;
                    }
                    let mut ok = false;
                    if want > 1 && lane_speculative[idx] {
                        for fallback in [8usize, 4, 1] {
                            let cand = fallback.min(want.saturating_sub(1));
                            if cand == 0 || cand >= want {
                                continue;
                            }
                            if self.try_reserve_solo_tree_lookahead(seq_id, cand)? {
                                gpu_budgets[idx] = cand;
                                ok = true;
                                break;
                            }
                        }
                    }
                    if !ok {
                        return Ok(false);
                    }
                }
                let sum: usize = gpu_budgets.iter().sum();
                Ok(sum > num_lanes && sum <= MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS)
            })();
            match reserve_ok {
                Ok(true) => {}
                Ok(false) => {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    for seq_id in proposed_seqs {
                        self.restore_scheduled_dflash_handles(seq_id);
                    }
                    return Ok(None);
                }
                Err(err) => {
                    self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                    for seq_id in proposed_seqs {
                        self.restore_scheduled_dflash_handles(seq_id);
                    }
                    return Err(err);
                }
            }

            let mut gpu_sels: Vec<
                Option<crate::models::qwen3_5::verify_tree::cuda::GpuTreeSelection>,
            > = (0..num_lanes).map(|_| None).collect();
            let mut all_gpu_sels_ok = true;
            for &idx in &spec_indices {
                let node_budget = gpu_budgets[idx];
                if node_budget < 2 {
                    continue;
                }
                let req = &lanes[idx];
                let Some((cands, scores)) = lane_arrays[idx].as_ref() else {
                    all_gpu_sels_ok = false;
                    break;
                };
                let Some(lookup) = lookups[idx].as_ref() else {
                    all_gpu_sels_ok = false;
                    break;
                };
                let stop_slice = &req.stop_tokens[..req.stop_tokens.len().min(MAX_GPU_STOP_TOKENS)];
                let sel_res = {
                    let Some(state) = self.scheduled_dflash_states.get(&req.seq_id) else {
                        all_gpu_sels_ok = false;
                        break;
                    };
                    let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                        all_gpu_sels_ok = false;
                        break;
                    };
                    select_tree_gpu_v2(
                        cands,
                        scores,
                        lookup,
                        &ctx.lookup_acc,
                        &ctx.verify_budget,
                        req.anchor,
                        anchor_positions[idx],
                        node_budget,
                        None,
                        stop_slice,
                    )
                };
                match sel_res {
                    Ok(Some(sel)) => gpu_sels[idx] = Some(sel),
                    Ok(None) => {
                        all_gpu_sels_ok = false;
                        break;
                    }
                    Err(err) => {
                        self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                        for seq_id in proposed_seqs {
                            self.restore_scheduled_dflash_handles(seq_id);
                        }
                        return Err(err);
                    }
                }
            }

            if all_gpu_sels_ok {
                // On cold Cycle 0 / DecodeAhead miss, submit Draft + `select_tree`
                // asynchronously while CPU builds the 52L target graph. When EVERY
                // spec lane hit `MultiLaneDecodeAhead`, keep `sel` lazy so it fuses
                // straight into CB #0 of the 52L target forward!
                let any_cold = spec_indices.iter().any(|&idx| !used_prefetched[idx]);
                if any_cold {
                    let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(num_lanes * 16);
                    for (idx, sel_opt) in gpu_sels.iter().enumerate() {
                        if !used_prefetched[idx] {
                            if let Some(sel) = sel_opt {
                                submit_refs.push(&sel.tree_tokens);
                                submit_refs.push(&sel.tree_rows);
                                submit_refs.push(&sel.offsets);
                                submit_refs.push(&sel.parent);
                                submit_refs.push(&sel.node_meta);
                            }
                            if let Some(state) = self.scheduled_dflash_states.get(&seq_ids[idx]) {
                                state.context.collect_arrays(&mut submit_refs);
                            }
                        }
                    }
                    submit_refs.retain(|arr| !arr.is_available());
                    if !submit_refs.is_empty()
                        && let Err(err) = MxArray::async_eval_arrays_with_context(
                            &submit_refs,
                            "muse_multi_lane_tree_gpu_select",
                        )
                    {
                        self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                        for seq_id in proposed_seqs {
                            self.restore_scheduled_dflash_handles(seq_id);
                            self.scheduled_dflash_states.remove(&seq_id);
                            self.dflash2_turn_contexts.remove(&seq_id);
                        }
                        return Err(err);
                    }
                    for &seq_id in &proposed_seqs {
                        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                            && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                        {
                            ctx.cache.clear_pre_propose_handles();
                        }
                        self.flush_solo_tree_draft_window_async(seq_id);
                    }
                }
                for &seq_id in &seq_ids {
                    timeline::lane_mark(seq_id, Mark::DraftSubmit);
                }

                // Book placeholder KV slots for GPU-selected spec lanes and exact
                // `[anchor]` for 1-row AR peers.
                let placeholders = [u32::MAX; MAX_TREE_NODES];
                let mut recorded_lanes: Vec<(SeqId, usize)> = Vec::with_capacity(num_lanes);
                for (idx, req) in lanes.iter().enumerate() {
                    let count = gpu_budgets[idx];
                    let rec_res = if gpu_sels[idx].is_some() {
                        self.paged
                            .as_mut()
                            .ok_or_else(|| "Muse paged runtime missing".to_string())
                            .and_then(|rt| {
                                rt.coordinator
                                    .record_tokens_all(req.seq_id, &placeholders[..count])
                            })
                    } else {
                        self.paged
                            .as_mut()
                            .ok_or_else(|| "Muse paged runtime missing".to_string())
                            .and_then(|rt| {
                                rt.coordinator.record_tokens_all(req.seq_id, &[req.anchor])
                            })
                    };
                    if let Err(err) = rec_res {
                        let fence_ok = self.rollback_recorded_multi_lane_kv(&recorded_lanes, None);
                        self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                        return Err(Error::from_reason(err));
                    }
                    recorded_lanes.push((req.seq_id, count));
                }
                for &seq_id in &seq_ids {
                    timeline::lane_mark(seq_id, Mark::VerifyReserve);
                }

                // Snapshot pending pool writes across every KV group BEFORE building
                // the multi-lane verify graph so a mid-wave failure drops all abandoned
                // lazy writes targeting rolled-back tail blocks while preserving prior
                // committed peers' pending writes.
                let mut prior_pool_writes = self
                    .paged
                    .as_ref()
                    .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());

                let total_rows: usize = gpu_budgets.iter().sum();
                let any_suppressed = lanes.iter().any(|r| r.suppressed_open_token.is_some());
                let use_fused_argmax = !any_suppressed;
                let verify_started = Instant::now();
                let (out_arr, target_taps) = match (|| -> Result<(MxArray, Vec<MxArray>)> {
                    let mut token_parts: Vec<MxArray> = Vec::with_capacity(num_lanes);
                    let mut offset_parts: Vec<MxArray> = Vec::with_capacity(num_lanes);
                    let mut metadata: Vec<PagedRaggedRow> = Vec::with_capacity(num_lanes);
                    let mut lane_tree_rows: Vec<Option<&MxArray>> = Vec::with_capacity(num_lanes);
                    for (idx, req) in lanes.iter().enumerate() {
                        let count = gpu_budgets[idx];
                        metadata.push(PagedRaggedRow {
                            seq_id: req.seq_id,
                            first_logical_position: anchor_positions[idx],
                            query_len: count as u32,
                        });
                        if let Some(sel) = gpu_sels[idx].as_ref() {
                            token_parts.push(sel.tree_tokens.reshape(&[count as i64])?);
                            offset_parts.push(sel.offsets.clone());
                            lane_tree_rows.push(Some(&sel.tree_rows));
                        } else {
                            token_parts.push(MxArray::from_uint32(&[req.anchor], &[1])?);
                            offset_parts.push(MxArray::from_int32(
                                &[i32::try_from(anchor_positions[idx]).map_err(|_| {
                                    Error::from_reason("Muse multi-lane tree offset overflow")
                                })?],
                                &[1],
                            )?);
                            lane_tree_rows.push(None);
                        }
                    }
                    let tok_refs: Vec<&MxArray> = token_parts.iter().collect();
                    let off_refs: Vec<&MxArray> = offset_parts.iter().collect();
                    let input_2d = MxArray::concatenate_many(tok_refs, Some(0))?
                        .reshape(&[total_rows as i64, 1])?;
                    let offsets_all = MxArray::concatenate_many(off_refs, Some(0))?;
                    self.run_scheduled_multi_lane_verify_tree_forward_device(
                        &metadata,
                        &input_2d,
                        &offsets_all,
                        &lane_tree_rows,
                        total_rows,
                        use_fused_argmax,
                        8,
                    )
                })() {
                    Ok(out) => out,
                    Err(err) => {
                        let fence_ok = self.rollback_recorded_multi_lane_kv(
                            &recorded_lanes,
                            prior_pool_writes.take(),
                        );
                        self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                        return Err(err);
                    }
                };
                for &seq_id in &seq_ids {
                    timeline::lane_mark(seq_id, Mark::VerifyGraph);
                }

                // ONE SINGLE SYNC across `[argmax_arrs..., sel.tree_tokens...,
                // sel.parent..., sel.node_meta...]`.
                let readback_res = (|| -> Result<(
                    Vec<Vec<u32>>,
                    Vec<Option<(Vec<u32>, VerifyTree, Vec<crate::models::qwen3_5::verify_tree::LookupAgreement>)>>,
                )> {
                    let per_lane_argmax_arrs: Vec<MxArray> = if use_fused_argmax {
                        vec![out_arr]
                    } else {
                        let mut arrs = Vec::with_capacity(num_lanes);
                        let mut off = 0i64;
                        for (idx, req) in lanes.iter().enumerate() {
                            let len_i64 = gpu_budgets[idx] as i64;
                            let slice = out_arr.slice_axis(0, off, off + len_i64)?;
                            let masked = match req.suppressed_open_token {
                                Some(open_id) => mask_suppressed_token(&slice, open_id)?,
                                None => slice,
                            };
                            arrs.push(masked.argmax(-1, Some(false))?.astype(DType::Int32)?);
                            off += len_i64;
                        }
                        arrs
                    };
                    let mut eval_refs: Vec<&MxArray> =
                        Vec::with_capacity(per_lane_argmax_arrs.len() + num_lanes * 3);
                    for a in &per_lane_argmax_arrs {
                        eval_refs.push(a);
                    }
                    for sel in gpu_sels.iter().flatten() {
                        eval_refs.push(&sel.tree_tokens);
                        eval_refs.push(&sel.parent);
                        eval_refs.push(&sel.node_meta);
                    }
                    MxArray::eval_arrays_with_context(&eval_refs, "muse_multi_lane_tree_gpu_verify")?;
                    let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                    self.observe_wave_verify(num_lanes, total_rows, verify_ms, max_ctx_len);

                    let mut argmax_per_lane: Vec<Vec<u32>> = Vec::with_capacity(num_lanes);
                    if use_fused_argmax {
                        let raw_all = per_lane_argmax_arrs[0].to_int32()?;
                        if raw_all.len() != total_rows {
                            return Err(Error::from_reason(format!(
                                "Muse multi-lane GPU tree argmax len {} != total_rows {total_rows}",
                                raw_all.len()
                            )));
                        }
                        let mut off = 0usize;
                        for &count in &gpu_budgets {
                            argmax_per_lane.push(
                                raw_all.as_ref()[off..off + count]
                                    .iter()
                                    .map(|&v| v as u32)
                                    .collect(),
                            );
                            off += count;
                        }
                    } else {
                        for (idx, arr) in per_lane_argmax_arrs.iter().enumerate() {
                            let raw = arr.to_int32()?;
                            if raw.len() != gpu_budgets[idx] {
                                return Err(Error::from_reason(format!(
                                    "Muse multi-lane GPU tree lane {idx} argmax len {} != {}",
                                    raw.len(),
                                    gpu_budgets[idx]
                                )));
                            }
                            argmax_per_lane
                                .push(raw.as_ref().iter().map(|&v| v as u32).collect());
                        }
                    }

                    let mut parsed_trees = Vec::with_capacity(num_lanes);
                    for (idx, sel_opt) in gpu_sels.iter().enumerate() {
                        if let Some(sel) = sel_opt {
                            let raw_tokens: Vec<u32> = sel.tree_tokens.to_uint32()?.to_vec();
                            if raw_tokens.len() != gpu_budgets[idx] {
                                return Err(Error::from_reason(format!(
                                    "Muse multi-lane GPU tree lane {idx} tokens len {} != {}",
                                    raw_tokens.len(),
                                    gpu_budgets[idx]
                                )));
                            }
                            let raw_parent: Vec<i32> = sel.parent.to_int32()?.to_vec();
                            let raw_meta: Vec<f32> = sel.node_meta.to_float32()?.to_vec();
                            let (tree, agreements, _is_chain) =
                                VerifyTree::from_gpu_readback(&raw_tokens, &raw_parent, &raw_meta)?;
                            parsed_trees.push(Some((raw_tokens, tree, agreements)));
                        } else {
                            parsed_trees.push(None);
                        }
                    }
                    Ok((argmax_per_lane, parsed_trees))
                })();

                let (argmax_per_lane, parsed_trees) = match readback_res {
                    Ok(v) => v,
                    Err(err) => {
                        drop(target_taps);
                        let fence_ok = self.rollback_recorded_multi_lane_kv(
                            &recorded_lanes,
                            prior_pool_writes.take(),
                        );
                        self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                        return Err(err);
                    }
                };

                // Patch placeholder tokens across every KV group for GPU-selected lanes.
                for (idx, parsed_opt) in parsed_trees.iter().enumerate() {
                    if let Some((raw_tokens, _, _)) = parsed_opt
                        && let Err(err) = self
                            .paged
                            .as_mut()
                            .ok_or_else(|| "Muse paged runtime missing".to_string())
                            .and_then(|rt| {
                                rt.coordinator
                                    .patch_last_recorded_tokens_all(seq_ids[idx], raw_tokens)
                            })
                    {
                        drop(target_taps);
                        let fence_ok = self.rollback_recorded_multi_lane_kv(
                            &recorded_lanes,
                            prior_pool_writes.take(),
                        );
                        self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                        return Err(Error::from_reason(err));
                    }
                }

                let shared_taps = Arc::new(target_taps);
                let mut open_map = HashMap::with_capacity(num_lanes);
                let mut results_vec: Vec<Result<ScheduledSoloTreeVerifyResult>> =
                    Vec::with_capacity(num_lanes);
                let mut failed_rollbacks: Vec<(SeqId, usize)> = Vec::new();
                let mut failed_prior_kv: Vec<MultiLaneKvReservationSnapshot> = Vec::new();
                let mut row_start = 0usize;
                for (idx, (argmax_lane, parsed_opt)) in
                    argmax_per_lane.into_iter().zip(parsed_trees).enumerate()
                {
                    let seq_id = seq_ids[idx];
                    let node_budget = gpu_budgets[idx];
                    let anchor_pos = anchor_positions[idx];
                    let lane_row_start = row_start;
                    row_start += node_budget;
                    let lane_prior_blocks: Vec<usize> =
                        prior_kv[idx].per_group.iter().map(|&(b, _)| b).collect();
                    if let Some((raw_tokens, tree, agreements)) = parsed_opt {
                        let walk_res: Result<ScheduledSoloTreeVerifyResult> =
                            (|| {
                                let state =
                                    self.scheduled_dflash_states.get_mut(&seq_id).ok_or_else(
                                        || Error::from_reason("DFlash2 owner context missing"),
                                    )?;
                                let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                                    return Err(Error::from_reason(
                                        "Muse multi-lane tree lost DFlash2 context",
                                    ));
                                };
                                let lookup = lookups[idx].as_ref().ok_or_else(|| {
                                    Error::from_reason("Muse multi-lane tree missing lookup")
                                })?;
                                let (walk, _lookup_acc) = finalize_tree_greedy_walk(
                                    &tree,
                                    &argmax_lane[..tree.len()],
                                    lookup,
                                    TreeLookupSource::Agreements(&agreements),
                                    &mut ctx.verify_budget,
                                    &mut ctx.lookup_acc,
                                );
                                let draft_count =
                                    tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
                                let accepted_draft_count =
                                    walk.accepted_nodes.len().saturating_sub(1);
                                Ok(ScheduledSoloTreeVerifyResult {
                                    tree: DsparkTreeGreedyResult {
                                        emitted_tokens: walk.emitted_tokens,
                                        accepted_nodes: walk.accepted_nodes,
                                        is_contiguous_prefix: walk.is_contiguous_prefix,
                                        draft_count,
                                        tree_nodes: tree.len(),
                                        accepted_draft_count,
                                    },
                                    trailing_empty_row_error: None,
                                })
                            })();
                        match walk_res {
                            Ok(res) => {
                                open_map.insert(
                                    seq_id,
                                    MuseOpenMultiLaneTreeLane {
                                        anchor_pos,
                                        tree_len: node_budget,
                                        speculative: true,
                                        is_greedy: true,
                                        tree_tokens: raw_tokens,
                                        row_start: lane_row_start,
                                        shared_wave_taps: Arc::clone(&shared_taps),
                                        prior_blocks: lane_prior_blocks,
                                    },
                                );
                                results_vec.push(Ok(res));
                            }
                            Err(err) => {
                                failed_rollbacks.push((seq_id, node_budget));
                                failed_prior_kv.push(prior_kv[idx].clone());
                                results_vec.push(Err(err));
                            }
                        }
                    } else {
                        let tok = argmax_lane[0];
                        open_map.insert(
                            seq_id,
                            MuseOpenMultiLaneTreeLane {
                                anchor_pos,
                                tree_len: 1,
                                speculative: lane_speculative[idx],
                                is_greedy: true,
                                tree_tokens: vec![lanes[idx].anchor],
                                row_start: lane_row_start,
                                shared_wave_taps: Arc::clone(&shared_taps),
                                prior_blocks: lane_prior_blocks,
                            },
                        );
                        results_vec.push(Ok(ScheduledSoloTreeVerifyResult {
                            tree: DsparkTreeGreedyResult {
                                emitted_tokens: vec![tok],
                                accepted_nodes: vec![0],
                                is_contiguous_prefix: true,
                                draft_count: 0,
                                tree_nodes: 1,
                                accepted_draft_count: 0,
                            },
                            trailing_empty_row_error: None,
                        }));
                    }
                }
                if !failed_rollbacks.is_empty() {
                    let pool_snap = open_map
                        .is_empty()
                        .then(|| prior_pool_writes.take())
                        .flatten();
                    if open_map.is_empty() {
                        drop(shared_taps);
                    }
                    let fence_ok =
                        self.rollback_recorded_multi_lane_kv(&failed_rollbacks, pool_snap);
                    self.rollback_multi_lane_kv_reservations(&failed_prior_kv, fence_ok);
                }
                if !open_map.is_empty() {
                    self.open_multi_lane_tree = Some(MuseOpenMultiLaneTree { lanes: open_map });
                }
                #[cfg(any(test, feature = "test-hooks"))]
                MUSE_GPU_TREE_SELECT_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                return Ok(Some(results_vec));
            }
            // GPU selection declined for at least one lane; release reservations and
            // fall through cleanly to the host-lattice multi-lane tree path below.
            self.rollback_multi_lane_kv_reservations(&prior_kv, true);
        }

        // 4B. Sampled / Mixed / Host-Lattice multi-lane VerifyTree path
        //     (`temperature = 1.0` default in `mlx-agent`, or mixed greedy+sampled).
        //     Evaluate ALL speculative lanes' `(candidates, scores)` in ONE sync!
        {
            let eval_refs: Vec<&MxArray> = spec_indices
                .iter()
                .filter_map(|&idx| lane_arrays[idx].as_ref())
                .flat_map(|(c, s)| [c, s])
                .filter(|arr| !arr.is_available())
                .collect();
            if !eval_refs.is_empty()
                && let Err(err) = MxArray::eval_arrays_with_context(
                    &eval_refs,
                    "muse_multi_lane_tree_lattice_eval",
                )
            {
                for seq_id in proposed_seqs {
                    self.restore_scheduled_dflash_handles(seq_id);
                    self.scheduled_dflash_states.remove(&seq_id);
                    self.dflash2_turn_contexts.remove(&seq_id);
                }
                return Err(err);
            }
        }

        let mut lattices: Vec<Option<DraftLattice>> = (0..num_lanes).map(|_| None).collect();
        let lattice_build_res: Result<Vec<(usize, DraftLattice)>> = (|| {
            let draft = self
                .dflash2
                .as_ref()
                .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
            let mut built = Vec::with_capacity(spec_indices.len());
            for &idx in &spec_indices {
                let (cands, scores) = lane_arrays[idx].as_ref().ok_or_else(|| {
                    Error::from_reason("Muse multi-lane tree missing draft lattice arrays")
                })?;
                built.push((
                    idx,
                    draft.lattice_from_arrays(cands, scores, draft_block_size)?,
                ));
            }
            Ok(built)
        })();
        match lattice_build_res {
            Ok(built) => {
                let propose_ms =
                    (ahead_build_elapsed + propose_started.elapsed()).as_secs_f64() * 1e3;
                self.observe_wave_propose(spec_indices.len(), propose_ms);
                for (idx, lat) in built {
                    lattices[idx] = Some(lat);
                }
            }
            Err(err) => {
                for seq_id in proposed_seqs {
                    self.restore_scheduled_dflash_handles(seq_id);
                    self.scheduled_dflash_states.remove(&seq_id);
                    self.dflash2_turn_contexts.remove(&seq_id);
                }
                return Err(err);
            }
        }
        for &seq_id in &proposed_seqs {
            if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
            {
                ctx.cache.clear_pre_propose_handles();
            }
            self.flush_solo_tree_draft_window_async(seq_id);
        }
        for &seq_id in &seq_ids {
            timeline::lane_mark(seq_id, Mark::DraftSubmit);
        }

        enum MuseMultiLaneTreePlan {
            Greedy {
                plan: GreedyTreePlan,
            },
            Sampled {
                chances: Vec<f32>,
                chain_rates: SampledChainRates,
                temp: f32,
            },
            ArPeer,
        }
        impl MuseMultiLaneTreePlan {
            fn chances(&self) -> &[f32] {
                match self {
                    Self::Greedy { plan } => plan.chances(),
                    Self::Sampled { chances, .. } => chances.as_slice(),
                    Self::ArPeer => &[],
                }
            }
        }

        let mut lane_plans: Vec<MuseMultiLaneTreePlan> = Vec::with_capacity(num_lanes);
        for (idx, req) in lanes.iter().enumerate() {
            if !lane_speculative[idx] || effective_caps[idx] <= 1 {
                lane_plans.push(MuseMultiLaneTreePlan::ArPeer);
                continue;
            }
            let Some(lattice) = lattices[idx].as_ref() else {
                return Ok(None);
            };
            let Some(lookup) = lookups[idx].as_ref() else {
                return Ok(None);
            };
            let Some(state) = self.scheduled_dflash_states.get(&req.seq_id) else {
                return Ok(None);
            };
            let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                return Ok(None);
            };
            let cap = effective_caps[idx];
            if per_lane_greedy[idx] {
                let plan = plan_greedy_tree(
                    req.anchor,
                    lattice,
                    &lookup.proposals,
                    lookup.match_len,
                    cap,
                    Some(lookup.eff_max_depth.min(req.max_depth)),
                    false,
                    &ctx.verify_budget,
                    &ctx.lookup_acc,
                );
                lane_plans.push(MuseMultiLaneTreePlan::Greedy { plan });
            } else {
                let temp = req
                    .params
                    .sampling_config
                    .unwrap_or_default()
                    .temperature
                    .unwrap_or(1.0) as f32;
                let chain_rates =
                    precompute_sampled_chain_rates(lattice, lookup, cap, &ctx.lookup_acc);
                let chances = plan_sampled_tree_chances_with_rates(
                    req.anchor,
                    lattice,
                    lookup,
                    cap,
                    temp,
                    &ctx.verify_budget,
                    &ctx.lookup_acc,
                    &chain_rates,
                );
                lane_plans.push(MuseMultiLaneTreePlan::Sampled {
                    chances,
                    chain_rates,
                    temp,
                });
            }
        }

        // Wave-level throughput-calibrated ragged allocation within `total_rows <= 32`
        // (ZERO RNG draws!): maximizes `E_total / Cost_wave` across all speculative lanes
        // using online-calibrated `MuseWaveCostModel` (CUDA) or `muse_tree_cost_model`
        // (Metal), while preserving `fixed_rows` unconditional filling and 1-row AR peers.
        let is_int8_kv = self.is_int8_kv();
        let max_ctx_len = anchor_positions.iter().copied().max().unwrap_or(0) as usize;
        let wave_cost = self.multi_lane_wave_cost(num_lanes, &anchor_positions);
        let chances_refs: Vec<&[f32]> = lane_plans.iter().map(|p| p.chances()).collect();
        let mut planned_nodes = allocate_multi_lane_tree_rows_with_cost(
            &chances_refs,
            &lane_speculative,
            &effective_caps,
            &anchor_positions,
            fixed_rows,
            is_int8_kv,
            wave_cost.as_ref().map(|(b, s)| (*b, s.as_slice())),
        );
        let total_t: usize = planned_nodes.iter().sum();
        if total_t <= num_lanes {
            return Ok(None);
        }

        // Snapshot & reserve KV lookahead rows across every group BEFORE touching RNG.
        let prior_kv = self.snapshot_multi_lane_kv_reservations(&seq_ids, &anchor_positions)?;
        let reserve_ok: Result<bool> = (|| {
            for (idx, &seq_id) in seq_ids.iter().enumerate() {
                let want = planned_nodes[idx];
                if self.try_reserve_solo_tree_lookahead(seq_id, want)? {
                    continue;
                }
                let mut ok = false;
                if want > 1 && lane_speculative[idx] {
                    for fallback in [8usize, 4, 1] {
                        let cand = fallback.min(want.saturating_sub(1));
                        if cand == 0 || cand >= want {
                            continue;
                        }
                        if self.try_reserve_solo_tree_lookahead(seq_id, cand)? {
                            planned_nodes[idx] = cand;
                            ok = true;
                            break;
                        }
                    }
                }
                if !ok {
                    return Ok(false);
                }
            }
            let sum: usize = planned_nodes.iter().sum();
            Ok(sum > num_lanes && sum <= MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS)
        })();
        match reserve_ok {
            Ok(true) => {}
            Ok(false) => {
                self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                return Ok(None);
            }
            Err(err) => {
                self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                return Err(err);
            }
        }

        // Materialize final per-lane `VerifyTree` / `SampledVerifyTree`
        // (consuming lane RNGs ONLY now that admission & KV reservation succeeded!).
        let (final_trees, sampled_trees, total_rows) = match (|| -> Result<_> {
            let mut final_trees: Vec<VerifyTree> = Vec::with_capacity(num_lanes);
            let mut sampled_trees: Vec<Option<SampledVerifyTree>> =
                (0..num_lanes).map(|_| None).collect();
            for (idx, req) in lanes.iter_mut().enumerate() {
                let n_nodes = planned_nodes[idx].clamp(1, MAX_TREE_NODES);
                if !lane_speculative[idx] || n_nodes == 1 {
                    let tree = VerifyTree::from_chain(&[req.anchor])?;
                    if !per_lane_greedy[idx] {
                        sampled_trees[idx] = Some(SampledVerifyTree {
                            tree: tree.clone(),
                            candidates_width: 1,
                            candidate_ids: vec![-1],
                            candidate_probs: vec![0.0],
                            child_draws: vec![-1; SAMPLED_TREE_MAX_CHILDREN],
                        });
                    }
                    final_trees.push(tree);
                } else {
                    match &mut lane_plans[idx] {
                        MuseMultiLaneTreePlan::Greedy { plan } => {
                            final_trees.push(plan.build(n_nodes));
                        }
                        MuseMultiLaneTreePlan::Sampled {
                            chain_rates, temp, ..
                        } => {
                            let lattice = lattices[idx].as_ref().ok_or_else(|| {
                                Error::from_reason("Muse multi-lane tree missing lattice")
                            })?;
                            let lookup = lookups[idx].as_ref().ok_or_else(|| {
                                Error::from_reason("Muse multi-lane tree missing lookup")
                            })?;
                            let rng = req.rng.as_deref_mut().ok_or_else(|| {
                                Error::from_reason("Muse multi-lane tree missing lane RNG")
                            })?;
                            let state =
                                self.scheduled_dflash_states
                                    .get(&req.seq_id)
                                    .ok_or_else(|| {
                                        Error::from_reason("DFlash2 owner context missing")
                                    })?;
                            let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                                return Err(Error::from_reason(
                                    "Muse multi-lane tree lost DFlash2 context",
                                ));
                            };
                            let sampled = build_sampled_verify_tree_with_budget_and_rates(
                                req.anchor,
                                lattice,
                                lookup,
                                n_nodes,
                                *temp,
                                &ctx.verify_budget,
                                &ctx.lookup_acc,
                                chain_rates,
                                rng,
                            );
                            if sampled.tree.len() > n_nodes {
                                return Err(Error::from_reason(format!(
                                    "Muse multi-lane sampled tree exceeded budget: {} > {n_nodes}",
                                    sampled.tree.len()
                                )));
                            }
                            final_trees.push(sampled.tree.clone());
                            sampled_trees[idx] = Some(sampled);
                        }
                        MuseMultiLaneTreePlan::ArPeer => {
                            final_trees.push(VerifyTree::from_chain(&[req.anchor])?);
                        }
                    }
                }
            }
            let total_rows: usize = final_trees.iter().map(VerifyTree::len).sum();
            if !(1..=MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS).contains(&total_rows) {
                return Err(Error::from_reason(format!(
                    "Muse multi-lane tree total_rows={total_rows} outside 1..={MUSE_MULTI_LANE_TREE_MAX_TOTAL_ROWS}"
                )));
            }
            Ok((final_trees, sampled_trees, total_rows))
        })() {
            Ok(v) => v,
            Err(err) => {
                self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                return Err(err);
            }
        };

        // Pack per-lane tree rows, concatenated tokens, and RoPE offsets.
        let (packed_tree_rows, all_tokens, all_positions, metadata) = match (|| -> Result<_> {
            let mut packed_tree_rows: Vec<Option<MxArray>> = Vec::with_capacity(num_lanes);
            let mut all_tokens: Vec<u32> = Vec::with_capacity(total_rows);
            let mut all_positions: Vec<i32> = Vec::with_capacity(total_rows);
            let mut metadata: Vec<PagedRaggedRow> = Vec::with_capacity(num_lanes);
            for (idx, tree) in final_trees.iter().enumerate() {
                let anchor_pos = anchor_positions[idx];
                let t_l = tree.len();
                let (tree_rows_opt, depths) = if is_strict_linear_chain(tree) {
                    (None, tree.depth.clone())
                } else {
                    let (enc, d) = verify_tree_to_muse_rows(tree)?;
                    (Some(enc), d)
                };
                packed_tree_rows.push(tree_rows_opt);
                all_tokens.extend_from_slice(&tree.tokens);
                for &d in &depths {
                    let d_u32 = u32::try_from(d).map_err(|_| {
                        Error::from_reason(format!("Muse verify tree negative depth {d}"))
                    })?;
                    let pos = anchor_pos
                        .checked_add(d_u32)
                        .and_then(|p| i32::try_from(p).ok())
                        .ok_or_else(|| {
                            Error::from_reason("Muse multi-lane verify tree position overflow")
                        })?;
                    all_positions.push(pos);
                }
                metadata.push(PagedRaggedRow {
                    seq_id: seq_ids[idx],
                    first_logical_position: anchor_pos,
                    query_len: t_l as u32,
                });
            }
            Ok((packed_tree_rows, all_tokens, all_positions, metadata))
        })() {
            Ok(v) => v,
            Err(err) => {
                self.rollback_multi_lane_kv_reservations(&prior_kv, true);
                return Err(err);
            }
        };

        // Record every lane's tree tokens across all KV groups.
        let mut recorded_lanes: Vec<(SeqId, usize)> = Vec::with_capacity(num_lanes);
        for (idx, tree) in final_trees.iter().enumerate() {
            let rec_res = self
                .paged
                .as_mut()
                .ok_or_else(|| "Muse paged runtime missing".to_string())
                .and_then(|rt| rt.coordinator.record_tokens_all(seq_ids[idx], &tree.tokens));
            if let Err(err) = rec_res {
                let fence_ok = self.rollback_recorded_multi_lane_kv(&recorded_lanes, None);
                self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                return Err(Error::from_reason(err));
            }
            recorded_lanes.push((seq_ids[idx], tree.len()));
        }
        for &seq_id in &seq_ids {
            timeline::lane_mark(seq_id, Mark::VerifyReserve);
        }

        // Snapshot pending pool writes across every KV group BEFORE building
        // the multi-lane verify graph so a mid-wave failure drops all abandoned
        // lazy writes targeting rolled-back tail blocks while preserving prior
        // committed peers' pending writes.
        let mut prior_pool_writes = self
            .paged
            .as_ref()
            .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());

        let any_suppressed = lanes.iter().any(|r| r.suppressed_open_token.is_some());
        let use_fused_greedy = all_greedy && !any_suppressed;
        let verify_started = Instant::now();
        let (normed_2d, target_taps) = match (|| -> Result<(MxArray, Vec<MxArray>)> {
            let input_2d = MxArray::from_uint32(&all_tokens, &[total_rows as i64, 1])?;
            let offsets_arr = MxArray::from_int32(&all_positions, &[total_rows as i64])?;
            let lane_tree_refs: Vec<Option<&MxArray>> =
                packed_tree_rows.iter().map(Option::as_ref).collect();
            self.run_scheduled_multi_lane_verify_tree_normed_device(
                &metadata,
                &input_2d,
                &offsets_arr,
                &lane_tree_refs,
                total_rows,
                4,
            )
        })() {
            Ok(out) => out,
            Err(err) => {
                let fence_ok =
                    self.rollback_recorded_multi_lane_kv(&recorded_lanes, prior_pool_writes.take());
                self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                return Err(err);
            }
        };
        for &seq_id in &seq_ids {
            timeline::lane_mark(seq_id, Mark::VerifyGraph);
        }

        // ONE SINGLE verify readback across all lanes (fused greedy, zero-DRAM
        // sparse Q4_K top-K<=64 batched sampled, dense batched homogeneous
        // sampled via `submit_sampled_tree_rows_batched`, or mixed per-lane
        // lazy ops evaluated together in one `eval_arrays_with_context`).
        let per_lane_drawn: Vec<Result<Vec<i32>>> = match (|| -> Result<Vec<Result<Vec<i32>>>> {
            if use_fused_greedy {
                let out_arr = self.project_logits_from_normed_2d(&normed_2d, true)?;
                MxArray::eval_arrays_with_context(&[&out_arr], "muse_multi_lane_tree_greedy")?;
                let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                self.observe_wave_verify(num_lanes, total_rows, verify_ms, max_ctx_len);
                let raw = out_arr.to_int32()?;
                if raw.len() != total_rows {
                    return Err(Error::from_reason(format!(
                        "Muse multi-lane tree greedy argmax len {} != total_rows {total_rows}",
                        raw.len()
                    )));
                }
                let slice = raw.as_ref();
                let mut out_vecs = Vec::with_capacity(num_lanes);
                let mut off = 0usize;
                for tree in &final_trees {
                    let t_l = tree.len();
                    out_vecs.push(Ok(slice[off..off + t_l].to_vec()));
                    off += t_l;
                }
                return Ok(out_vecs);
            }

            let sampling_key = |cfg: SamplingConfig| -> (u32, i32, u32, u32) {
                (
                    (cfg.temperature.unwrap_or(1.0) as f32).to_bits(),
                    cfg.top_k.unwrap_or(0),
                    (cfg.top_p.unwrap_or(1.0) as f32).to_bits(),
                    (cfg.min_p.unwrap_or(0.0) as f32).to_bits(),
                )
            };
            let shared_cfg = lanes
                .first()
                .map(|r| r.params.sampling_config.unwrap_or_default())
                .unwrap_or_default();
            let shared_key = sampling_key(shared_cfg);
            let shared_suppressed = lanes.first().and_then(|r| r.suppressed_open_token);
            let homogeneous_sampled = num_lanes >= 2
                && total_rows <= SAMPLED_TREE_MAX_BATCH_ROWS
                && !per_lane_greedy.iter().any(|&g| g)
                && sampled_trees.iter().all(Option::is_some)
                && lanes.iter().all(|req| {
                    sampling_key(req.params.sampling_config.unwrap_or_default()) == shared_key
                        && req.suppressed_open_token == shared_suppressed
                });

            let mut saved_uniforms: Vec<Option<(Vec<f32>, Vec<f32>)>> =
                (0..num_lanes).map(|_| None).collect();

            // Zero-DRAM fused Q4_K softcap + suppressed_token + top-K (K <= 64) +
            // sparse batched multi-child VerifyTree rejection sampling.
            let shared_top_k = shared_cfg.top_k.unwrap_or(0);
            let mut tried_sparse_batched = false;
            if homogeneous_sampled
                && sampled_tree_sparse_kernel_supported()
                && (1..=64).contains(&shared_top_k)
                && let Some((top_ids, top_vals, masses, vocab)) = self
                    .try_project_q4k_topk64_from_normed_2d(
                        &normed_2d,
                        shared_top_k as usize,
                        shared_suppressed,
                    )?
            {
                tried_sparse_batched = true;
                let mut fallback_rng = rand::rng();
                let batched_res: Result<MxArray> = (|| {
                    let st_refs: Vec<&SampledVerifyTree> = sampled_trees
                        .iter()
                        .map(|st| {
                            st.as_ref().ok_or_else(|| {
                                Error::from_reason("Muse multi-lane tree missing sampled tree")
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    submit_sampled_tree_rows_sparse_batched(
                        &top_ids,
                        &top_vals,
                        &masses,
                        vocab,
                        &st_refs,
                        shared_cfg,
                        |idx, t_l| {
                            let rng: &mut dyn rand::Rng = match lanes[idx].rng.as_deref_mut() {
                                Some(r) => r,
                                None => &mut fallback_rng,
                            };
                            let child_uniforms: Vec<f32> = (0..t_l * SAMPLED_TREE_MAX_CHILDREN)
                                .map(|_| rng.random::<f32>())
                                .collect();
                            let residual_uniforms: Vec<f32> =
                                (0..t_l).map(|_| rng.random::<f32>()).collect();
                            saved_uniforms[idx] =
                                Some((child_uniforms.clone(), residual_uniforms.clone()));
                            Ok((child_uniforms, residual_uniforms))
                        },
                    )
                })();
                if let Ok(drawn_arr) = batched_res {
                    MxArray::eval_arrays_with_context(
                        &[&drawn_arr],
                        "muse_multi_lane_tree_sampled_sparse",
                    )?;
                    let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                    self.observe_wave_verify(num_lanes, total_rows, verify_ms, max_ctx_len);
                    let raw = drawn_arr.to_int32()?;
                    if raw.len() != total_rows {
                        return Err(Error::from_reason(format!(
                            "Muse multi-lane sparse sampled tree drawn len {} != total_rows {total_rows}",
                            raw.len()
                        )));
                    }
                    let slice = raw.as_ref();
                    let mut out_vecs = Vec::with_capacity(num_lanes);
                    let mut off = 0usize;
                    for tree in &final_trees {
                        let t_l = tree.len();
                        out_vecs.push(Ok(slice[off..off + t_l].to_vec()));
                        off += t_l;
                    }
                    return Ok(out_vecs);
                }
            }

            let out_arr = self.project_logits_from_normed_2d(&normed_2d, false)?;
            let out_dtype = out_arr.dtype().ok();
            let batched_sampled_eligible = !tried_sparse_batched
                && homogeneous_sampled
                && matches!(out_dtype, Some(DType::Float32 | DType::BFloat16));
            if batched_sampled_eligible {
                let mut fallback_rng = rand::rng();
                let batched_res: Result<MxArray> = (|| {
                    let masked_owned;
                    let batched_logits = if let Some(open_id) = shared_suppressed {
                        masked_owned = mask_suppressed_token(&out_arr, open_id)?;
                        &masked_owned
                    } else {
                        &out_arr
                    };
                    let st_refs: Vec<&SampledVerifyTree> = sampled_trees
                        .iter()
                        .map(|st| {
                            st.as_ref().ok_or_else(|| {
                                Error::from_reason("Muse multi-lane tree missing sampled tree")
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    submit_sampled_tree_rows_batched(
                        batched_logits,
                        &st_refs,
                        shared_cfg,
                        |idx, t_l| {
                            let rng: &mut dyn rand::Rng = match lanes[idx].rng.as_deref_mut() {
                                Some(r) => r,
                                None => &mut fallback_rng,
                            };
                            let child_uniforms: Vec<f32> = (0..t_l * SAMPLED_TREE_MAX_CHILDREN)
                                .map(|_| rng.random::<f32>())
                                .collect();
                            let residual_uniforms: Vec<f32> =
                                (0..t_l).map(|_| rng.random::<f32>()).collect();
                            saved_uniforms[idx] =
                                Some((child_uniforms.clone(), residual_uniforms.clone()));
                            Ok((child_uniforms, residual_uniforms))
                        },
                    )
                })();
                if let Ok(drawn_arr) = batched_res {
                    MxArray::eval_arrays_with_context(
                        &[&drawn_arr],
                        "muse_multi_lane_tree_sampled",
                    )?;
                    let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                    self.observe_wave_verify(num_lanes, total_rows, verify_ms, max_ctx_len);
                    let raw = drawn_arr.to_int32()?;
                    if raw.len() != total_rows {
                        return Err(Error::from_reason(format!(
                            "Muse multi-lane sampled tree drawn len {} != total_rows {total_rows}",
                            raw.len()
                        )));
                    }
                    let slice = raw.as_ref();
                    let mut out_vecs = Vec::with_capacity(num_lanes);
                    let mut off = 0usize;
                    for tree in &final_trees {
                        let t_l = tree.len();
                        out_vecs.push(Ok(slice[off..off + t_l].to_vec()));
                        off += t_l;
                    }
                    return Ok(out_vecs);
                }
            }

            // Heterogeneous greedy + sampled or differing sampling configs / fallback.
            let mut per_lane_arrs: Vec<Result<MxArray>> = Vec::with_capacity(num_lanes);
            let mut fallback_rng = rand::rng();
            let mut off = 0i64;
            for (idx, req) in lanes.iter_mut().enumerate() {
                let t_l = final_trees[idx].len() as i64;
                let lane_off = off;
                off += t_l;
                let submit_res = (|| -> Result<MxArray> {
                    let lane_logits = out_arr.slice_axis(0, lane_off, lane_off + t_l)?;
                    let masked_logits = if let Some(open_id) = req.suppressed_open_token {
                        mask_suppressed_token(&lane_logits, open_id)?
                    } else {
                        lane_logits
                    };
                    if per_lane_greedy[idx] {
                        masked_logits.argmax(-1, Some(false))?.astype(DType::Int32)
                    } else {
                        let st = sampled_trees[idx].as_ref().ok_or_else(|| {
                            Error::from_reason("Muse multi-lane tree missing sampled tree")
                        })?;
                        let sampling_cfg = req.params.sampling_config.unwrap_or_default();
                        if let Some((cu, ru)) = saved_uniforms[idx].take() {
                            submit_sampled_tree_rows_with_uniforms(
                                &masked_logits,
                                st,
                                sampling_cfg,
                                &cu,
                                &ru,
                            )
                        } else {
                            let rng: &mut dyn rand::Rng = match req.rng.as_deref_mut() {
                                Some(r) => r,
                                None => &mut fallback_rng,
                            };
                            submit_sampled_tree_rows(&masked_logits, st, sampling_cfg, rng)
                        }
                    }
                })();
                per_lane_arrs.push(submit_res);
            }
            let eval_refs: Vec<&MxArray> = per_lane_arrs
                .iter()
                .filter_map(|r| r.as_ref().ok())
                .collect();
            if !eval_refs.is_empty() {
                MxArray::eval_arrays_with_context(&eval_refs, "muse_multi_lane_tree_accept")?;
                let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                self.observe_wave_verify(num_lanes, total_rows, verify_ms, max_ctx_len);
            }
            let mut out_vecs = Vec::with_capacity(num_lanes);
            for (idx, arr_res) in per_lane_arrs.into_iter().enumerate() {
                let t_l = final_trees[idx].len();
                out_vecs.push(arr_res.and_then(|arr| {
                    let raw = arr.to_int32()?;
                    if raw.len() != t_l {
                        return Err(Error::from_reason(format!(
                            "Muse multi-lane tree lane {idx} drawn len {} != tree_len {t_l}",
                            raw.len()
                        )));
                    }
                    Ok(raw.as_ref().to_vec())
                }));
            }
            Ok(out_vecs)
        })() {
            Ok(v) => v,
            Err(err) => {
                drop((normed_2d, target_taps));
                let fence_ok =
                    self.rollback_recorded_multi_lane_kv(&recorded_lanes, prior_pool_writes.take());
                self.rollback_multi_lane_kv_reservations(&prior_kv, fence_ok);
                return Err(err);
            }
        };
        drop(normed_2d);

        // Walk each lane on CPU and register healthy open entries.
        let shared_taps = Arc::new(target_taps);
        let mut open_map: HashMap<SeqId, MuseOpenMultiLaneTreeLane> =
            HashMap::with_capacity(num_lanes);
        let mut results_vec: Vec<Result<ScheduledSoloTreeVerifyResult>> =
            Vec::with_capacity(num_lanes);
        let mut failed_rollbacks: Vec<(SeqId, usize)> = Vec::new();
        let mut failed_prior_kv: Vec<MultiLaneKvReservationSnapshot> = Vec::new();
        let mut row_start = 0usize;

        for ((idx, tree), drawn_res) in final_trees.into_iter().enumerate().zip(per_lane_drawn) {
            let seq_id = seq_ids[idx];
            let anchor_pos = anchor_positions[idx];
            let tree_nodes = tree.len();
            let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
            let lane_row_start = row_start;
            row_start += tree_nodes;
            let req = &lanes[idx];

            let lane_res: Result<ScheduledSoloTreeVerifyResult> = (|| {
                let drawn = drawn_res?;
                if !lane_speculative[idx] || tree_nodes == 1 {
                    let tok = drawn[0];
                    if tok < 0 {
                        return Err(Error::from_reason(format!(
                            "Muse multi-lane tree AR peer seq {seq_id} returned empty sampled row"
                        )));
                    }
                    Ok(ScheduledSoloTreeVerifyResult {
                        tree: DsparkTreeGreedyResult {
                            emitted_tokens: vec![tok as u32],
                            accepted_nodes: vec![0],
                            is_contiguous_prefix: true,
                            draft_count: 0,
                            tree_nodes,
                            accepted_draft_count: 0,
                        },
                        trailing_empty_row_error: None,
                    })
                } else {
                    let state = self
                        .scheduled_dflash_states
                        .get_mut(&seq_id)
                        .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                    let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                        return Err(Error::from_reason(
                            "Muse multi-lane tree lost DFlash2 context",
                        ));
                    };
                    let lattice = lattices[idx].as_ref().ok_or_else(|| {
                        Error::from_reason("Muse multi-lane tree missing lattice")
                    })?;
                    let lookup = lookups[idx]
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("Muse multi-lane tree missing lookup"))?;
                    if per_lane_greedy[idx] {
                        let target_argmax: Vec<u32> = drawn.iter().map(|&v| v as u32).collect();
                        let (walk, _lookup_acc) = finalize_tree_greedy_walk(
                            &tree,
                            &target_argmax,
                            lookup,
                            TreeLookupSource::Lattice(lattice),
                            &mut ctx.verify_budget,
                            &mut ctx.lookup_acc,
                        );
                        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
                        Ok(ScheduledSoloTreeVerifyResult {
                            tree: DsparkTreeGreedyResult {
                                emitted_tokens: walk.emitted_tokens,
                                accepted_nodes: walk.accepted_nodes,
                                is_contiguous_prefix: walk.is_contiguous_prefix,
                                draft_count,
                                tree_nodes,
                                accepted_draft_count,
                            },
                            trailing_empty_row_error: None,
                        })
                    } else {
                        let (walked, _lookup_acc) = finalize_sampled_tree_walk_deferred(
                            &tree,
                            &drawn,
                            req.stop_tokens,
                            lookup,
                            lattice,
                            &mut ctx.verify_budget,
                            &mut ctx.lookup_acc,
                        )?;
                        let walk = walked.walk;
                        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
                        Ok(ScheduledSoloTreeVerifyResult {
                            tree: DsparkTreeGreedyResult {
                                emitted_tokens: walk.emitted_tokens,
                                accepted_nodes: walk.accepted_nodes,
                                is_contiguous_prefix: walk.is_contiguous_prefix,
                                draft_count,
                                tree_nodes,
                                accepted_draft_count,
                            },
                            trailing_empty_row_error: walked.trailing_empty_row_error,
                        })
                    }
                }
            })();

            match lane_res {
                Ok(res) => {
                    let lane_prior_blocks: Vec<usize> =
                        prior_kv[idx].per_group.iter().map(|&(b, _)| b).collect();
                    open_map.insert(
                        seq_id,
                        MuseOpenMultiLaneTreeLane {
                            anchor_pos,
                            tree_len: tree_nodes,
                            speculative: lane_speculative[idx],
                            is_greedy: per_lane_greedy[idx],
                            tree_tokens: tree.tokens,
                            row_start: lane_row_start,
                            shared_wave_taps: Arc::clone(&shared_taps),
                            prior_blocks: lane_prior_blocks,
                        },
                    );
                    results_vec.push(Ok(res));
                }
                Err(err) => {
                    failed_rollbacks.push((seq_id, tree_nodes));
                    failed_prior_kv.push(prior_kv[idx].clone());
                    results_vec.push(Err(err));
                }
            }
        }
        if !failed_rollbacks.is_empty() {
            let pool_snap = open_map
                .is_empty()
                .then(|| prior_pool_writes.take())
                .flatten();
            if open_map.is_empty() {
                drop(shared_taps);
            }
            let fence_ok = self.rollback_recorded_multi_lane_kv(&failed_rollbacks, pool_snap);
            self.rollback_multi_lane_kv_reservations(&failed_prior_kv, fence_ok);
        }
        if !open_map.is_empty() {
            self.open_multi_lane_tree = Some(MuseOpenMultiLaneTree { lanes: open_map });
        }
        Ok(Some(results_vec))
    }

    /// Commit clamped accepted paths from [`Self::try_verify_scheduled_multi_lane_tree_dflash2`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_multi_lane_verify_tree_dflash2(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_dflash2_inner(commits, None)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_multi_lane_verify_tree_dflash2(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_dflash2_inner(commits, None)
    }

    /// Commit clamped accepted paths from [`Self::try_verify_scheduled_multi_lane_tree_dflash2`],
    /// limiting `MultiLaneDecodeAhead` to lanes with `will_continue[i] == true`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_multi_lane_verify_tree_dflash2_with_continue(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        will_continue: &[bool],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_dflash2_inner(commits, Some(will_continue))
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_multi_lane_verify_tree_dflash2_with_continue(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        will_continue: &[bool],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_dflash2_inner(commits, Some(will_continue))
    }

    fn commit_scheduled_multi_lane_verify_tree_dflash2_inner(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        will_continue: Option<&[bool]>,
    ) -> Result<Vec<Result<()>>> {
        if commits.is_empty() {
            return Ok(Vec::new());
        }
        for commit in commits {
            self.clear_prefetched_multi_lane_tree_for(commit.seq_id);
        }

        let (uses_state_disk, bs, active_seqs) =
            self.paged.as_ref().map_or((false, 16u32, 0usize), |rt| {
                (
                    rt.uses_state_disk(),
                    rt.coordinator.full_adapter().block_size().max(1),
                    rt.active_scheduled_seqs.len(),
                )
            });
        let headroom_blocks = (MAX_TREE_NODES as u32)
            .div_ceil(bs.max(1))
            .saturating_add(2);
        let needed_headroom = headroom_blocks.saturating_mul(active_seqs.max(1) as u32);
        let needs_legacy_cold = !uses_state_disk && !self.cold_anchor_rungs().is_empty();

        // Pre-Step-1 zero-sync SWA headroom restoration: prior SWA writes are already
        // settled by the verify readback sync (zero pending SWA pool write arrays).
        // Prune strictly expired blocks older than each open lane's pre-wave
        // `anchor_pos` BEFORE Step 1 queues new lazy SWA compaction writes so SWA
        // headroom is restored with ZERO GPU drain while staying 100% rollback-safe
        // and rolling-checkpoint-safe (`anchor_pos < boundary`).
        if scheduled_async_overlap_available()
            && !needs_legacy_cold
            && !self.swa_has_free_headroom(needed_headroom)
            && self.collect_sliding_pending_pool_write_arrays().is_empty()
        {
            let pre_prune_targets: Vec<(SeqId, u32)> = commits
                .iter()
                .filter_map(|commit| {
                    let anchor_pos = self
                        .open_multi_lane_tree
                        .as_ref()?
                        .lanes
                        .get(&commit.seq_id)?
                        .anchor_pos;
                    self.has_prunable_sliding_blocks(commit.seq_id, anchor_pos)
                        .then_some((commit.seq_id, anchor_pos))
                })
                .collect();
            if !pre_prune_targets.is_empty()
                && let Some(rt) = self.paged.as_mut()
            {
                for (seq_id, anchor_pos) in pre_prune_targets {
                    let _ = rt
                        .coordinator
                        .prune_sliding_all_committed(seq_id, anchor_pos);
                }
            }
        }

        // Snapshot every KV group's pending pool writes BEFORE Step 1 queues
        // non-contiguous KV compaction so any Step 3 settle failure or Step 5
        // unrecoverable submit failure drops all abandoned compaction writes
        // across both Full and SWA pools before request teardown frees blocks.
        let mut pre_commit_pool_snapshot = self
            .paged
            .as_ref()
            .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());

        struct CommittedMultiLane<'a> {
            seq_id: SeqId,
            anchor_pos: u32,
            committed: u32,
            prior_blocks: Vec<usize>,
            speculative: bool,
            is_greedy: bool,
            keep_nodes: &'a [usize],
            contiguous: bool,
            kept_tokens: Vec<u32>,
            emitted_tokens: &'a [u32],
            will_continue: bool,
            row_start: usize,
            shared_wave_taps: Arc<Vec<MxArray>>,
            append_succeeded: bool,
            lookup_synced_len: Option<usize>,
            lookup_tail_len: usize,
            lookup_salt: u64,
        }

        let make_rollback_lanes = |lanes: &[CommittedMultiLane<'_>]| {
            lanes
                .iter()
                .map(|lane| MultiLaneCommitRollbackLane {
                    seq_id: lane.seq_id,
                    anchor_pos: lane.anchor_pos,
                    committed: lane.committed,
                    prior_blocks: lane.prior_blocks.clone(),
                })
                .collect::<Vec<_>>()
        };

        let mut results_slots: Vec<Option<Result<()>>> = (0..commits.len()).map(|_| None).collect();
        let mut committed_lanes: Vec<CommittedMultiLane<'_>> = Vec::with_capacity(commits.len());

        // 1A. Pre-validate every lane's open entry and `keep_nodes` BEFORE cross-lane
        //     batched KV compaction so invalid lanes are isolated and rolled back
        //     immediately without affecting healthy peers.
        struct ValidatedMultiLane<'a> {
            commit_idx: usize,
            commit: &'a ScheduledMultiLaneTreeCommit<'a>,
            open: MuseOpenMultiLaneTreeLane,
            contiguous: bool,
            kv_compacted: bool,
        }
        let mut validated_lanes: Vec<ValidatedMultiLane<'_>> = Vec::with_capacity(commits.len());

        for (commit_idx, commit) in commits.iter().enumerate() {
            let seq_id = commit.seq_id;
            if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                state.prefetched_tree_lattice = None;
                state.last_full_accept = false;
            }
            let open_opt = self
                .open_multi_lane_tree
                .as_mut()
                .and_then(|wave| wave.lanes.remove(&seq_id));
            let Some(open) = open_opt else {
                results_slots[commit_idx] = Some(Err(Error::from_reason(format!(
                    "Muse-Glimmer scheduled multi-lane tree commit without open verify tree for seq {seq_id}"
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
                if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                    && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                {
                    ctx.invalidate_lookup_sync();
                }
                let MuseOpenMultiLaneTreeLane {
                    anchor_pos,
                    tree_len,
                    prior_blocks,
                    ..
                } = open;
                let fence_ok = self.rollback_recorded_multi_lane_kv(&[(seq_id, tree_len)], None);
                self.release_or_quarantine_tree_blocks(
                    &[(seq_id, anchor_pos, prior_blocks.as_slice())],
                    fence_ok,
                );
                results_slots[commit_idx] = Some(Err(Error::from_reason(format!(
                    "Muse-Glimmer scheduled multi-lane invalid tree commit keep_nodes={:?}, tree_len={}",
                    commit.keep_nodes, tree_len
                ))));
                continue;
            }
            let contiguous = commit.is_contiguous_prefix
                && commit
                    .keep_nodes
                    .iter()
                    .enumerate()
                    .all(|(idx, &row)| row == idx);
            validated_lanes.push(ValidatedMultiLane {
                commit_idx,
                commit,
                open,
                contiguous,
                kv_compacted: false,
            });
        }

        // 1B. Cross-lane batched KV path compaction across `>= 2` non-contiguous lanes
        //     (`compact_kv_paths_batch_all`), restoring pool write snapshots and falling
        //     back per lane on any error to keep per-lane fault isolation intact.
        let non_contig_indices: Vec<usize> = validated_lanes
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (!v.contiguous).then_some(i))
            .collect();
        if non_contig_indices.len() >= 2 {
            let batch_snap = self
                .paged
                .as_ref()
                .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all());
            let batch_res = if let Some(rt) = self.paged.as_mut() {
                let batch_lanes: Vec<(SeqId, u32, &[usize])> = non_contig_indices
                    .iter()
                    .map(|&i| {
                        let v = &validated_lanes[i];
                        (v.commit.seq_id, v.open.anchor_pos, v.commit.keep_nodes)
                    })
                    .collect();
                rt.coordinator.compact_kv_paths_batch_all(&batch_lanes)
            } else {
                Err(
                    "Muse-Glimmer scheduled multi-lane tree commit: paged runtime missing"
                        .to_string(),
                )
            };
            match batch_res {
                Ok(()) => {
                    for &i in &non_contig_indices {
                        validated_lanes[i].kv_compacted = true;
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        lanes = non_contig_indices.len(),
                        "Muse-Glimmer cross-lane batched KV path compaction failed; \
                         restoring snapshot and falling back per lane"
                    );
                    if let Some(snap) = batch_snap
                        && let Some(rt) = self.paged.as_mut()
                    {
                        rt.coordinator.restore_pending_pool_writes_all(snap);
                    }
                }
            }
        }

        // 1C. Per-lane remaining KV compaction fallback, recorded token compaction,
        //     and rejected-suffix rollback.
        for validated in validated_lanes {
            let ValidatedMultiLane {
                commit_idx,
                commit,
                open,
                contiguous,
                kv_compacted,
            } = validated;
            let seq_id = commit.seq_id;
            let keep = commit.keep_nodes.len();
            let mut lane_pool_snapshot = (!contiguous && !kv_compacted)
                .then(|| {
                    self.paged
                        .as_ref()
                        .map(|rt| rt.coordinator.snapshot_pending_pool_writes_all())
                })
                .flatten();
            let mut remaining_to_rollback = open.tree_len;
            let kv_res: Result<u32> = (|| {
                let rt = self.paged.as_mut().ok_or_else(|| {
                    Error::from_reason(
                        "Muse-Glimmer scheduled multi-lane tree commit: paged runtime missing",
                    )
                })?;
                if !contiguous {
                    if !kv_compacted
                        && let Err(err) = rt.coordinator.compact_kv_path_all(
                            seq_id,
                            open.anchor_pos,
                            commit.keep_nodes,
                        )
                    {
                        return Err(Error::from_reason(err));
                    }
                    if let Err(err) = rt.coordinator.compact_recorded_tree_tokens_all(
                        seq_id,
                        open.tree_len,
                        commit.keep_nodes,
                    ) {
                        return Err(Error::from_reason(err));
                    }
                }
                let rejected = open.tree_len - keep;
                if rejected > 0 {
                    rt.coordinator
                        .rollback_last_tokens_all(seq_id, rejected as u32)
                        .map_err(Error::from_reason)?;
                    remaining_to_rollback = keep;
                }
                rt.coordinator
                    .request_token_count_all(seq_id)
                    .map_err(Error::from_reason)
            })();
            match kv_res {
                Ok(committed) => {
                    timeline::lane_mark(seq_id, Mark::CommitKv);
                    let kept_tokens: Vec<u32> = if contiguous {
                        open.tree_tokens[..keep].to_vec()
                    } else {
                        commit
                            .keep_nodes
                            .iter()
                            .map(|&row| open.tree_tokens[row])
                            .collect()
                    };
                    let lane_will_continue = will_continue
                        .is_none_or(|flags| flags.get(commit_idx).copied().unwrap_or(false));
                    let lane_salt = self.seq_cache_salt(seq_id, None);
                    committed_lanes.push(CommittedMultiLane {
                        seq_id,
                        anchor_pos: open.anchor_pos,
                        committed,
                        prior_blocks: open.prior_blocks,
                        speculative: open.speculative,
                        is_greedy: open.is_greedy,
                        keep_nodes: commit.keep_nodes,
                        contiguous,
                        kept_tokens,
                        emitted_tokens: commit.emitted_tokens,
                        will_continue: lane_will_continue,
                        row_start: open.row_start,
                        shared_wave_taps: open.shared_wave_taps,
                        append_succeeded: false,
                        lookup_synced_len: None,
                        lookup_tail_len: commit.emitted_tokens.len().max(1),
                        lookup_salt: lane_salt,
                    });
                    results_slots[commit_idx] = Some(Ok(()));
                }
                Err(err) => {
                    if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                        && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                    {
                        ctx.invalidate_lookup_sync();
                    }
                    let MuseOpenMultiLaneTreeLane {
                        anchor_pos,
                        prior_blocks,
                        ..
                    } = open;
                    // When this lane was already included in 1B's batched lazy KV
                    // compaction (`kv_compacted == true`), its compaction writes remain
                    // pending in `native_pool_arrays` alongside healthy sibling lanes and
                    // cannot be rolled back via snapshot. Flush pending pool writes BEFORE
                    // releasing tail blocks so GPU writes finish and `dirty` is cleared;
                    // if the flush fails, pass `fence_ok = false` so
                    // `release_or_quarantine_tree_blocks` quarantines the blocks instead
                    // of returning them to the allocator while writes are pending.
                    let batch_flushed = if kv_compacted {
                        self.paged
                            .as_mut()
                            .is_some_and(|rt| rt.coordinator.eval_pending_pool_writes_all().is_ok())
                    } else {
                        true
                    };
                    let rollback_fence_ok = self.rollback_recorded_multi_lane_kv(
                        &[(seq_id, remaining_to_rollback)],
                        lane_pool_snapshot.take(),
                    );
                    let fence_ok = batch_flushed && rollback_fence_ok;
                    self.release_or_quarantine_tree_blocks(
                        &[(seq_id, anchor_pos, prior_blocks.as_slice())],
                        fence_ok,
                    );
                    results_slots[commit_idx] = Some(Err(err));
                }
            }
        }
        let results: Vec<Result<()>> = results_slots
            .into_iter()
            .map(|slot| {
                slot.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "Muse-Glimmer scheduled multi-lane tree commit missing slot",
                    ))
                })
            })
            .collect();
        if self
            .open_multi_lane_tree
            .as_ref()
            .is_some_and(|wave| wave.lanes.is_empty())
        {
            self.open_multi_lane_tree = None;
        }
        if committed_lanes.is_empty() {
            return Ok(results);
        }

        // 2. ONE batched `append_taps_batched_store_multi_with_fused` across all
        //    committed speculative lanes + lazy `draft_windows` update + rolling
        //    4096-token checkpoint check BEFORE SWA pruning.
        let lookup_on = muse_tree_lookup_enabled();
        let mut spec_commit_indices: Vec<usize> = Vec::with_capacity(committed_lanes.len());
        for (idx, lane) in committed_lanes.iter().enumerate() {
            if lane.speculative && self.scheduled_dflash_states.contains_key(&lane.seq_id) {
                spec_commit_indices.push(idx);
            }
        }

        if !spec_commit_indices.is_empty() {
            // Prepare `[1, keep_i, H]` BF16 accepted tap slices per speculative lane
            // using one shared `take(axis=0)` per tap layer across >= 2 non-contiguous
            // lanes sharing `shared_wave_taps`.
            let expected_taps = self
                .dflash2
                .as_ref()
                .map_or(0, |d| d.config.target_layers.len());
            let mut per_lane_taps_3d: Vec<Option<Vec<MxArray>>> =
                (0..spec_commit_indices.len()).map(|_| None).collect();

            let mut shared_noncontig_arc: Option<Arc<Vec<MxArray>>> = None;
            let mut noncontig_slots: Vec<(usize, usize, usize)> = Vec::new();
            let mut all_gather_indices: Vec<i32> = Vec::new();
            for (slot_i, &c_idx) in spec_commit_indices.iter().enumerate() {
                let lane = &committed_lanes[c_idx];
                if lane.contiguous || lane.shared_wave_taps.len() != expected_taps {
                    continue;
                }
                match &shared_noncontig_arc {
                    None => shared_noncontig_arc = Some(Arc::clone(&lane.shared_wave_taps)),
                    Some(first) if Arc::ptr_eq(first, &lane.shared_wave_taps) => {}
                    Some(_) => continue,
                }
                let off = all_gather_indices.len();
                for &node in lane.keep_nodes {
                    all_gather_indices.push((lane.row_start + node) as i32);
                }
                noncontig_slots.push((slot_i, off, lane.keep_nodes.len()));
            }
            if noncontig_slots.len() >= 2
                && !all_gather_indices.is_empty()
                && let Some(wave_taps) = shared_noncontig_arc
                && let Ok(idx_arr) =
                    MxArray::from_int32(&all_gather_indices, &[all_gather_indices.len() as i64])
            {
                let mut per_slot_vecs: Vec<Vec<MxArray>> = (0..noncontig_slots.len())
                    .map(|_| Vec::with_capacity(wave_taps.len()))
                    .collect();
                let mut ok = true;
                for tap in wave_taps.iter() {
                    let Ok(gathered_raw) = tap.take(&idx_arr, 0) else {
                        ok = false;
                        break;
                    };
                    let gathered = match gathered_raw.dtype() {
                        Ok(DType::BFloat16) => gathered_raw,
                        Ok(_) => match gathered_raw.astype(DType::BFloat16) {
                            Ok(bf) => bf,
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        },
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    };
                    for (slot_vec, &(_, off, keep)) in
                        per_slot_vecs.iter_mut().zip(&noncontig_slots)
                    {
                        match gathered
                            .slice_axis(0, off as i64, (off + keep) as i64)
                            .and_then(|s| s.expand_dims(0))
                        {
                            Ok(t3d) => slot_vec.push(t3d),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if ok {
                    for ((slot_i, _, _), vecs) in noncontig_slots.into_iter().zip(per_slot_vecs) {
                        per_lane_taps_3d[slot_i] = Some(vecs);
                    }
                }
            }

            for (slot_i, &c_idx) in spec_commit_indices.iter().enumerate() {
                if per_lane_taps_3d[slot_i].is_some() {
                    continue;
                }
                let lane = &committed_lanes[c_idx];
                if lane.shared_wave_taps.len() != expected_taps {
                    continue;
                }
                let built = (|| -> Result<Vec<MxArray>> {
                    let mut vecs = Vec::with_capacity(expected_taps);
                    if lane.contiguous {
                        let start = lane.row_start as i64;
                        let end = (lane.row_start + lane.keep_nodes.len()) as i64;
                        for tap in lane.shared_wave_taps.iter() {
                            let sliced = tap.slice_axis(0, start, end)?;
                            let bf16 = if sliced.dtype()? == DType::BFloat16 {
                                sliced
                            } else {
                                sliced.astype(DType::BFloat16)?
                            };
                            vecs.push(bf16.expand_dims(0)?);
                        }
                    } else {
                        let indices: Vec<i32> = lane
                            .keep_nodes
                            .iter()
                            .map(|&n| (lane.row_start + n) as i32)
                            .collect();
                        let idx_arr = MxArray::from_int32(&indices, &[indices.len() as i64])?;
                        for tap in lane.shared_wave_taps.iter() {
                            let gathered = tap.take(&idx_arr, 0)?;
                            let bf16 = if gathered.dtype()? == DType::BFloat16 {
                                gathered
                            } else {
                                gathered.astype(DType::BFloat16)?
                            };
                            vecs.push(bf16.expand_dims(0)?);
                        }
                    }
                    Ok(vecs)
                })();
                if let Ok(vecs) = built {
                    per_lane_taps_3d[slot_i] = Some(vecs);
                }
            }

            // Extract speculative states & prepare rollbacks for batched append.
            struct ExtractedTreeAppend {
                c_idx: usize,
                seq_id: SeqId,
                state: ScheduledDFlashState,
                taps_3d: Vec<MxArray>,
                rollback: DFlash2AppendRollback,
            }
            let mut batch_ready: Vec<ExtractedTreeAppend> =
                Vec::with_capacity(spec_commit_indices.len());
            let mut solo_fallback: Vec<(usize, SeqId, ScheduledDFlashState, Option<Vec<MxArray>>)> =
                Vec::new();

            for (&c_idx, taps_opt) in spec_commit_indices.iter().zip(per_lane_taps_3d) {
                let seq_id = committed_lanes[c_idx].seq_id;
                let keep = committed_lanes[c_idx].kept_tokens.len();
                let Some(state) = self.scheduled_dflash_states.remove(&seq_id) else {
                    continue;
                };
                let rb_opt = match (&taps_opt, &state.context) {
                    (Some(_), ScheduledDraftContext::Dflash2(ctx)) => {
                        ctx.snapshot_for_append_lazy(keep).ok()
                    }
                    _ => None,
                };
                match (taps_opt, rb_opt) {
                    (Some(taps_3d), Some(rb)) => {
                        batch_ready.push(ExtractedTreeAppend {
                            c_idx,
                            seq_id,
                            state,
                            taps_3d,
                            rollback: rb,
                        });
                    }
                    (taps_opt, _) => {
                        solo_fallback.push((c_idx, seq_id, state, taps_opt));
                    }
                }
            }

            if batch_ready.len() >= 2 {
                let rb_refs: Vec<&DFlash2AppendRollback> =
                    batch_ready.iter().map(|e| &e.rollback).collect();
                let mat_res = {
                    let _no_graphs =
                        crate::accelerator::CudaGraphsGuard::disable_for_dynamic_batch();
                    DFlash2ContextCache::materialize_append_rollbacks(
                        &rb_refs,
                        "dflash2::snapshot_for_multi_tree_commit",
                    )
                };
                if mat_res.is_err() {
                    for e in batch_ready.drain(..) {
                        solo_fallback.push((e.c_idx, e.seq_id, e.state, Some(e.taps_3d)));
                    }
                }
            } else if batch_ready.len() == 1 {
                let e = batch_ready.remove(0);
                solo_fallback.push((e.c_idx, e.seq_id, e.state, Some(e.taps_3d)));
            }

            let mut recorded_fused: Vec<(usize, MxArray)> =
                Vec::with_capacity(spec_commit_indices.len());

            if batch_ready.len() >= 2 {
                let batch_res: Result<Vec<MxArray>> = (|| {
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    let mut tap_refs: Vec<&[MxArray]> = Vec::with_capacity(batch_ready.len());
                    let mut before_lens: Vec<i32> = Vec::with_capacity(batch_ready.len());
                    let mut cache_lanes: Vec<(&mut DFlash2ContextCache, &[u32])> =
                        Vec::with_capacity(batch_ready.len());
                    for e in batch_ready.iter_mut() {
                        tap_refs.push(e.taps_3d.as_slice());
                        before_lens.push(e.state.logical_len());
                        match &mut e.state.context {
                            ScheduledDraftContext::Dflash2(ctx) => {
                                cache_lanes.push((
                                    &mut ctx.cache,
                                    committed_lanes[e.c_idx].kept_tokens.as_slice(),
                                ));
                            }
                            ScheduledDraftContext::Legacy(_) => {
                                return Err(Error::from_reason(
                                    "Muse multi-lane tree commit encountered legacy DFlash",
                                ));
                            }
                        }
                    }
                    let fused_vec = draft
                        .append_taps_batched_store_multi_with_fused(&tap_refs, &mut cache_lanes)?;
                    if fused_vec.len() != batch_ready.len() {
                        return Err(Error::from_reason(format!(
                            "Muse multi-lane tree append returned {} fused tensors for {} lanes",
                            fused_vec.len(),
                            batch_ready.len()
                        )));
                    }
                    for ((e, &before_len), fused_i) in batch_ready
                        .iter_mut()
                        .zip(&before_lens)
                        .zip(fused_vec.iter())
                    {
                        if let ScheduledDraftContext::Dflash2(ctx) = &mut e.state.context
                            && let Some(ref mut win) = ctx.window
                        {
                            let first_row = u32::try_from(before_len).map_err(|_| {
                                Error::from_reason("Muse-Glimmer DFlash2 negative base position")
                            })?;
                            if win.end() != first_row {
                                win.restart(first_row);
                            }
                            win.store_rows(fused_i, first_row)?;
                        }
                    }
                    Ok(fused_vec)
                })();

                match batch_res {
                    Ok(fused_vec) => {
                        for (mut e, fused_i) in batch_ready.into_iter().zip(fused_vec) {
                            let lane = &mut committed_lanes[e.c_idx];
                            e.state.last_full_accept = false;
                            if let ScheduledDraftContext::Dflash2(ctx) = &mut e.state.context {
                                if lookup_on && !lane.emitted_tokens.is_empty() {
                                    let pre_len = ctx.lookup.total_len();
                                    let can_track = pre_len == lane.anchor_pos as usize + 1
                                        && ctx.lookup_cache_salt.is_some();
                                    ctx.observe_tokens(lane.emitted_tokens);
                                    if can_track {
                                        let synced = Some(ctx.lookup.total_len());
                                        ctx.lookup_synced_len = synced;
                                        ctx.lookup_tail_len = lane.lookup_tail_len;
                                        lane.lookup_synced_len = synced;
                                        if let Some(s) = ctx.lookup_cache_salt {
                                            lane.lookup_salt = s;
                                        }
                                    } else {
                                        ctx.invalidate_lookup_sync();
                                    }
                                } else {
                                    ctx.invalidate_lookup_sync();
                                }
                            }
                            self.scheduled_dflash_states.insert(e.seq_id, e.state);
                            lane.append_succeeded = true;
                            recorded_fused.push((e.c_idx, fused_i));
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            lanes = batch_ready.len(),
                            "Muse-Glimmer multi-lane tree batched draft append failed; \
                             rolling back and falling back per lane"
                        );
                        for mut e in batch_ready {
                            let rb_ok = match &mut e.state.context {
                                ScheduledDraftContext::Dflash2(ctx) => {
                                    ctx.restore_append_rollback(e.rollback).is_ok()
                                }
                                ScheduledDraftContext::Legacy(_) => false,
                            };
                            if rb_ok {
                                solo_fallback.push((e.c_idx, e.seq_id, e.state, Some(e.taps_3d)));
                            } else {
                                self.dflash2_turn_contexts.remove(&e.seq_id);
                                if let Some(rt) = self.paged.as_mut() {
                                    rt.invalidate_draft_window(e.seq_id);
                                }
                            }
                        }
                    }
                }
            }

            for (c_idx, seq_id, mut state, taps_opt) in solo_fallback {
                let res: Result<Option<MxArray>> = (|| {
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    let taps_3d = taps_opt.ok_or_else(|| {
                        Error::from_reason("Muse multi-lane tree missing gathered taps")
                    })?;
                    let lane = &committed_lanes[c_idx];
                    match &mut state.context {
                        ScheduledDraftContext::Dflash2(ctx) => {
                            ctx.append_taps(draft, &taps_3d, &lane.kept_tokens)
                        }
                        ScheduledDraftContext::Legacy(_) => Err(Error::from_reason(
                            "Muse multi-lane tree commit encountered legacy DFlash",
                        )),
                    }
                })();
                match res {
                    Ok(fused_opt) => {
                        let lane = &mut committed_lanes[c_idx];
                        state.last_full_accept = false;
                        if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                            if lookup_on && !lane.emitted_tokens.is_empty() {
                                let pre_len = ctx.lookup.total_len();
                                let can_track = pre_len == lane.anchor_pos as usize + 1
                                    && ctx.lookup_cache_salt.is_some();
                                ctx.observe_tokens(lane.emitted_tokens);
                                if can_track {
                                    let synced = Some(ctx.lookup.total_len());
                                    ctx.lookup_synced_len = synced;
                                    ctx.lookup_tail_len = lane.lookup_tail_len;
                                    lane.lookup_synced_len = synced;
                                    if let Some(s) = ctx.lookup_cache_salt {
                                        lane.lookup_salt = s;
                                    }
                                } else {
                                    ctx.invalidate_lookup_sync();
                                }
                            } else {
                                ctx.invalidate_lookup_sync();
                            }
                        }
                        self.scheduled_dflash_states.insert(seq_id, state);
                        lane.append_succeeded = true;
                        if let Some(fused) = fused_opt {
                            recorded_fused.push((c_idx, fused));
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            seq_id,
                            error = %err,
                            "Muse-Glimmer multi-lane tree solo draft append failed after \
                             target KV commit; invalidating draft state while preserving \
                             target commit"
                        );
                        self.dflash2_turn_contexts.remove(&seq_id);
                        if let Some(rt) = self.paged.as_mut() {
                            rt.invalidate_draft_window(seq_id);
                        }
                    }
                }
            }

            for (c_idx, fused_kept) in recorded_fused {
                let seq_id = committed_lanes[c_idx].seq_id;
                let anchor_pos = committed_lanes[c_idx].anchor_pos;
                if self
                    .paged
                    .as_ref()
                    .is_some_and(|rt| rt.seq_reuse_cache(seq_id))
                {
                    self.record_fused_to_draft_window_decode_best_effort(
                        seq_id,
                        anchor_pos,
                        &fused_kept,
                    );
                }
            }
        }

        // Capture rolling StateDisk checkpoints BEFORE SWA pruning for every committed lane.
        for lane in &committed_lanes {
            self.maybe_capture_decode_rolling_checkpoint_best_effort(lane.seq_id, lane.anchor_pos);
            timeline::lane_mark(lane.seq_id, Mark::CommitRing);
        }

        // 3. Settle KV compaction writes & prune expired SWA blocks.
        if !scheduled_async_overlap_available() {
            for lane in &committed_lanes {
                if let Err(err) = self
                    .settle_paged_kv_step(lane.seq_id, MusePagedSettle::Committed(lane.committed))
                {
                    let rollback_lanes = make_rollback_lanes(&committed_lanes);
                    self.rollback_failed_multi_lane_commit(
                        &rollback_lanes,
                        pre_commit_pool_snapshot.take(),
                    );
                    return Err(err);
                }
            }
            for lane in &committed_lanes {
                let eval_res = {
                    let mut arrays: Vec<&MxArray> = Vec::new();
                    if let Some(ref rt) = self.paged
                        && let Some(dw) = rt.draft_windows.get(&lane.seq_id)
                    {
                        dw.collect_arrays(&mut arrays);
                    }
                    if let Some(state) = self.scheduled_dflash_states.get(&lane.seq_id) {
                        state.context.collect_arrays(&mut arrays);
                    }
                    arrays.retain(|arr| !arr.is_available());
                    if arrays.is_empty() {
                        Ok(())
                    } else {
                        MxArray::eval_arrays_with_context(
                            &arrays,
                            "muse_scheduled_multi_lane_tree_commit",
                        )
                    }
                };
                if let Err(err) = eval_res {
                    tracing::warn!(
                        seq_id = lane.seq_id,
                        error = %err,
                        "Muse-Glimmer multi-lane tree sync draft eval failed; invalidating draft state"
                    );
                    self.scheduled_dflash_states.remove(&lane.seq_id);
                    self.dflash2_turn_contexts.remove(&lane.seq_id);
                    if let Some(rt) = self.paged.as_mut() {
                        rt.invalidate_draft_window(lane.seq_id);
                    }
                }
            }
            return Ok(results);
        }

        for lane in &committed_lanes {
            let needs_swa_prune = needs_legacy_cold
                || (self.has_prunable_sliding_blocks(lane.seq_id, lane.committed)
                    && !self.swa_has_free_headroom(needed_headroom));
            if needs_swa_prune
                && let Err(err) = self
                    .settle_sliding_kv_only(lane.seq_id, MusePagedSettle::Committed(lane.committed))
            {
                let rollback_lanes = make_rollback_lanes(&committed_lanes);
                self.rollback_failed_multi_lane_commit(
                    &rollback_lanes,
                    pre_commit_pool_snapshot.take(),
                );
                return Err(err);
            }
        }

        // 4 & 5. CUDA Split Eval A (under `CudaGraphsGuard::disable_for_dynamic_batch()`)
        //        -> Eval B (`MultiLaneDecodeAhead` / lone-survivor `DecodeAhead` with
        //        CUDA Graphs ON); Metal preserves its existing CB-A/CB-B & merged CB path!
        let turn_cancelled = self
            .turn_cancel
            .as_ref()
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed));

        if crate::accelerator::cuda_ops_available() {
            // CUDA Eval A: `[pending_pool_writes, draft_ctxs, draft_windows]` under
            // `CudaGraphsGuard::disable_for_dynamic_batch()`, then drop `_no_graphs`
            // so Eval B captures fixed-topology Decode-Ahead with CUDA Graphs ON!
            let pending_pool_writes = self.collect_pending_pool_write_arrays();
            let eval_a_res = {
                let cap = pending_pool_writes.len() + committed_lanes.len() * 14;
                let mut eval_a_refs: Vec<&MxArray> = Vec::with_capacity(cap);
                let mut seen: HashSet<usize> = HashSet::with_capacity(cap);
                for arr in &pending_pool_writes {
                    if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                        eval_a_refs.push(arr);
                    }
                }
                for lane in &committed_lanes {
                    if let Some(state) = self.scheduled_dflash_states.get(&lane.seq_id) {
                        let mut ctx_refs = Vec::with_capacity(12);
                        state.context.collect_arrays(&mut ctx_refs);
                        for arr in ctx_refs {
                            if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                                eval_a_refs.push(arr);
                            }
                        }
                    }
                    if let Some(ref rt) = self.paged
                        && let Some(dw) = rt.draft_windows.get(&lane.seq_id)
                    {
                        let mut dw_refs = Vec::with_capacity(2);
                        dw.collect_arrays(&mut dw_refs);
                        for arr in dw_refs {
                            if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                                eval_a_refs.push(arr);
                            }
                        }
                    }
                }
                let _no_graphs = crate::accelerator::CudaGraphsGuard::disable_for_dynamic_batch();
                if eval_a_refs.is_empty() {
                    Ok(())
                } else {
                    MxArray::async_eval_arrays_with_context(
                        &eval_a_refs,
                        "muse_scheduled_multi_lane_tree_commit_eval_a",
                    )
                }
            };

            if let Err(err) = eval_a_res {
                for lane in &committed_lanes {
                    timeline::lane_mark(lane.seq_id, Mark::BoundarySubmit);
                }
                tracing::warn!(
                    error = %err,
                    lanes = committed_lanes.len(),
                    "Muse-Glimmer multi-lane CUDA Eval A failed; submitting target KV \
                     writes and isolating draft state per lane under CudaGraphsGuard"
                );
                let _no_graphs = crate::accelerator::CudaGraphsGuard::disable_for_dynamic_batch();
                if let Err(kv_err) = self
                    .submit_pending_pool_writes_async("muse_scheduled_multi_lane_tree_kv_fallback")
                {
                    drop(_no_graphs);
                    drop(pending_pool_writes);
                    let rollback_lanes = make_rollback_lanes(&committed_lanes);
                    self.rollback_failed_multi_lane_commit(
                        &rollback_lanes,
                        pre_commit_pool_snapshot.take(),
                    );
                    return Err(kv_err);
                }
                for lane in &committed_lanes {
                    let dw_err = self
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.draft_windows.get(&lane.seq_id))
                        .and_then(|dw| {
                            let mut arrs = Vec::new();
                            dw.collect_arrays(&mut arrs);
                            arrs.retain(|a| !a.is_available());
                            if arrs.is_empty() {
                                None
                            } else {
                                MxArray::eval_arrays_with_context(
                                    &arrs,
                                    "muse_multi_lane_tree_dw_fallback",
                                )
                                .err()
                            }
                        });
                    if dw_err.is_some()
                        && let Some(rt) = self.paged.as_mut()
                    {
                        rt.invalidate_draft_window(lane.seq_id);
                    }
                    let ctx_err =
                        self.scheduled_dflash_states
                            .get(&lane.seq_id)
                            .and_then(|state| {
                                let mut arrs = Vec::new();
                                state.context.collect_arrays(&mut arrs);
                                arrs.retain(|a| !a.is_available());
                                if arrs.is_empty() {
                                    None
                                } else {
                                    MxArray::eval_arrays_with_context(
                                        &arrs,
                                        "muse_multi_lane_tree_ctx_fallback",
                                    )
                                    .err()
                                }
                            });
                    if ctx_err.is_some() {
                        self.scheduled_dflash_states.remove(&lane.seq_id);
                        self.dflash2_turn_contexts.remove(&lane.seq_id);
                        if let Some(rt) = self.paged.as_mut() {
                            rt.invalidate_draft_window(lane.seq_id);
                        }
                    }
                }
                return Ok(results);
            }
            drop(pending_pool_writes);

            // CUDA Eval B: build & submit `MultiLaneDecodeAhead` (or lone-survivor
            // solo `DecodeAhead`) with CUDA Graphs ON! Any Eval B failure restores
            // draft handles and discards ONLY Decode-Ahead without touching committed KV.
            if !turn_cancelled
                && muse_verify_tree_enabled()
                && self.supports_metal_solo_verify_tree()
                && let Some(draft_block_size) = self
                    .dflash2
                    .as_ref()
                    .map(|d| d.config.block_size)
                    .filter(|&b| b > 0)
            {
                struct AheadTarget {
                    seq_id: SeqId,
                    next_anchor: u32,
                    committed: u32,
                    lookup_synced_len: Option<usize>,
                    lookup_tail_len: usize,
                    lookup_salt: u64,
                }
                let ahead_targets: Vec<AheadTarget> = committed_lanes
                    .iter()
                    .filter_map(|lane| {
                        if lane.will_continue
                            && lane.append_succeeded
                            && self.scheduled_dflash_states.contains_key(&lane.seq_id)
                            && let Some(&next_anchor) = lane.emitted_tokens.last()
                        {
                            Some(AheadTarget {
                                seq_id: lane.seq_id,
                                next_anchor,
                                committed: lane.committed,
                                lookup_synced_len: lane.lookup_synced_len,
                                lookup_tail_len: lane.lookup_tail_len,
                                lookup_salt: lane.lookup_salt,
                            })
                        } else {
                            None
                        }
                    })
                    .collect();

                if ahead_targets.len() == 1 {
                    let t = &ahead_targets[0];
                    let ahead_started = Instant::now();
                    let prefetch_res: Result<(MxArray, MxArray)> = (|| {
                        let state = self
                            .scheduled_dflash_states
                            .get_mut(&t.seq_id)
                            .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                        let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                            return Err(Error::from_reason(
                                "Muse multi-lane tree lost DFlash2 context",
                            ));
                        };
                        let draft = self
                            .dflash2
                            .as_ref()
                            .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                        let view = MuseGlimmerTargetView {
                            embed_tokens: &self.embed_tokens,
                            lm_head: self.lm_head.as_ref(),
                        };
                        ctx.cache.save_pre_propose_handles();
                        ctx.propose_tree_lattice_graph(
                            draft,
                            &view,
                            t.next_anchor,
                            draft_block_size,
                        )
                    })();
                    match prefetch_res {
                        Ok((candidates, scores)) => {
                            let mut ahead_refs: Vec<&MxArray> = Vec::with_capacity(2);
                            if !candidates.is_available() {
                                ahead_refs.push(&candidates);
                            }
                            if !scores.is_available()
                                && scores.as_raw_ptr() != candidates.as_raw_ptr()
                            {
                                ahead_refs.push(&scores);
                            }
                            let eval_b_res = if ahead_refs.is_empty() {
                                Ok(())
                            } else {
                                MxArray::async_eval_arrays_with_context(
                                    &ahead_refs,
                                    "muse_scheduled_multi_lane_tree_eval_b_solo",
                                )
                            };
                            match eval_b_res {
                                Ok(()) => {
                                    let build_elapsed = ahead_started.elapsed();
                                    if let Some(state) =
                                        self.scheduled_dflash_states.get_mut(&t.seq_id)
                                    {
                                        if let ScheduledDraftContext::Dflash2(ctx) =
                                            &mut state.context
                                        {
                                            ctx.cache.clear_pre_propose_handles();
                                        }
                                        state.prefetched_tree_lattice =
                                            Some(PrefetchedTreeLattice {
                                                anchor: t.next_anchor,
                                                committed: t.committed,
                                                block_size: draft_block_size,
                                                candidates,
                                                scores,
                                                build_elapsed,
                                                lookup_synced_len: t.lookup_synced_len,
                                                lookup_tail_len: t.lookup_tail_len,
                                                cache_salt: t.lookup_salt,
                                            });
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        seq_id = t.seq_id,
                                        error = %err,
                                        "Muse-Glimmer multi-lane solo-survivor CUDA Eval B failed; \
                                         restoring pre-propose handles and discarding DecodeAhead"
                                    );
                                    self.restore_scheduled_dflash_handles(t.seq_id);
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                seq_id = t.seq_id,
                                error = %err,
                                "Muse-Glimmer multi-lane solo-survivor CUDA Eval B build failed; \
                                 restoring pre-propose handles"
                            );
                            self.restore_scheduled_dflash_handles(t.seq_id);
                        }
                    }
                } else if ahead_targets.len() >= 2 {
                    let ahead_started = Instant::now();
                    let mut extracted: Vec<(AheadTarget, ScheduledDFlashState)> =
                        Vec::with_capacity(ahead_targets.len());
                    let mut anchors: Vec<u32> = Vec::with_capacity(ahead_targets.len());
                    for target in ahead_targets {
                        if let Some(state) = self.scheduled_dflash_states.remove(&target.seq_id) {
                            anchors.push(target.next_anchor);
                            extracted.push((target, state));
                        }
                    }
                    if extracted.len() >= 2 {
                        let pairs = if let Some(draft) = self.dflash2.as_ref() {
                            let mut view = MuseGlimmerTargetView {
                                embed_tokens: &self.embed_tokens,
                                lm_head: self.lm_head.as_ref(),
                            };
                            let extracted_len = extracted.len();
                            let mut ctx_refs: Vec<&mut DFlash2ContextCache> =
                                Vec::with_capacity(extracted_len);
                            for (_, state) in &mut extracted {
                                if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                                    ctx.cache.save_pre_propose_handles();
                                    ctx_refs.push(&mut ctx.cache);
                                }
                            }
                            if ctx_refs.len() == extracted_len {
                                draft.propose_tree_lattice_arrays_batched_graph_only(
                                    &mut view,
                                    &mut ctx_refs,
                                    &anchors,
                                    draft_block_size,
                                )
                            } else {
                                (0..extracted_len)
                                    .map(|_| {
                                        Err(Error::from_reason(
                                            "Muse multi-lane DecodeAhead encountered non-DFlash2 lane",
                                        ))
                                    })
                                    .collect()
                            }
                        } else {
                            (0..extracted.len())
                                .map(|_| Err(Error::from_reason("DFlash2 is not loaded")))
                                .collect()
                        };

                        let mut built: Vec<(AheadTarget, ScheduledDFlashState, MxArray, MxArray)> =
                            Vec::with_capacity(extracted.len());
                        for ((target, mut state), pair_res) in extracted.into_iter().zip(pairs) {
                            match pair_res {
                                Ok((candidates, scores)) => {
                                    built.push((target, state, candidates, scores));
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        seq_id = target.seq_id,
                                        error = %err,
                                        "Muse-Glimmer MultiLaneDecodeAhead CUDA Eval B build failed; \
                                         restoring pre-propose handles"
                                    );
                                    if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                                    {
                                        ctx.cache.restore_pre_propose_handles();
                                    }
                                    self.scheduled_dflash_states.insert(target.seq_id, state);
                                }
                            }
                        }

                        if !built.is_empty() {
                            let eval_b_res = {
                                let mut ahead_refs: Vec<&MxArray> =
                                    Vec::with_capacity(built.len() * 2);
                                let mut seen: HashSet<usize> =
                                    HashSet::with_capacity(built.len() * 2);
                                for (_, _, cands, scores) in &built {
                                    if !cands.is_available()
                                        && seen.insert(cands.as_raw_ptr() as usize)
                                    {
                                        ahead_refs.push(cands);
                                    }
                                    if !scores.is_available()
                                        && seen.insert(scores.as_raw_ptr() as usize)
                                    {
                                        ahead_refs.push(scores);
                                    }
                                }
                                if ahead_refs.is_empty() {
                                    Ok(())
                                } else {
                                    MxArray::async_eval_arrays_with_context(
                                        &ahead_refs,
                                        "muse_scheduled_multi_lane_tree_eval_b_multi",
                                    )
                                }
                            };
                            match eval_b_res {
                                Ok(()) => {
                                    let build_elapsed = ahead_started.elapsed();
                                    let mut entries = HashMap::with_capacity(built.len());
                                    for (target, mut state, candidates, scores) in built {
                                        if let ScheduledDraftContext::Dflash2(ctx) =
                                            &mut state.context
                                        {
                                            ctx.cache.clear_pre_propose_handles();
                                        }
                                        entries.insert(
                                            target.seq_id,
                                            MusePrefetchedMultiLaneTreeEntry {
                                                anchor: target.next_anchor,
                                                committed: target.committed,
                                                block_size: draft_block_size,
                                                candidates,
                                                scores,
                                                lookup_synced_len: target.lookup_synced_len,
                                                lookup_tail_len: target.lookup_tail_len,
                                                cache_salt: target.lookup_salt,
                                            },
                                        );
                                        self.scheduled_dflash_states.insert(target.seq_id, state);
                                    }
                                    match self.prefetched_multi_lane_tree.as_mut() {
                                        Some(existing) => {
                                            existing.entries.extend(entries);
                                            existing.build_elapsed += build_elapsed;
                                        }
                                        None => {
                                            self.prefetched_multi_lane_tree =
                                                Some(MusePrefetchedMultiLaneTree {
                                                    entries,
                                                    build_elapsed,
                                                });
                                        }
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        error = %err,
                                        lanes = built.len(),
                                        "Muse-Glimmer MultiLaneDecodeAhead CUDA Eval B submit failed; \
                                         restoring pre-propose handles and discarding DecodeAhead"
                                    );
                                    for (target, mut state, _, _) in built {
                                        if let ScheduledDraftContext::Dflash2(ctx) =
                                            &mut state.context
                                        {
                                            ctx.cache.restore_pre_propose_handles();
                                        }
                                        self.scheduled_dflash_states.insert(target.seq_id, state);
                                    }
                                }
                            }
                        }
                    } else {
                        for (target, state) in extracted {
                            self.scheduled_dflash_states.insert(target.seq_id, state);
                        }
                    }
                }
            }
            for lane in &committed_lanes {
                timeline::lane_mark(lane.seq_id, Mark::BoundarySubmit);
            }
            return Ok(results);
        }

        let mut ahead_seqs: Vec<SeqId> = Vec::new();
        if !turn_cancelled
            && muse_verify_tree_enabled()
            && self.supports_metal_solo_verify_tree()
            && let Some(draft_block_size) = self
                .dflash2
                .as_ref()
                .map(|d| d.config.block_size)
                .filter(|&b| b > 0)
        {
            let ahead_targets: Vec<(SeqId, u32, u32, Option<usize>, usize, u64)> = committed_lanes
                .iter()
                .filter_map(|lane| {
                    if lane.will_continue
                        && lane.append_succeeded
                        && self.scheduled_dflash_states.contains_key(&lane.seq_id)
                        && let Some(&next_anchor) = lane.emitted_tokens.last()
                    {
                        Some((
                            lane.seq_id,
                            next_anchor,
                            lane.committed,
                            lane.lookup_synced_len,
                            lane.lookup_tail_len,
                            lane.lookup_salt,
                        ))
                    } else {
                        None
                    }
                })
                .collect();
            if ahead_targets.len() == 1 {
                let (
                    seq_id,
                    next_anchor,
                    committed,
                    lookup_synced_len,
                    lookup_tail_len,
                    lookup_salt,
                ) = ahead_targets[0];
                let ahead_started = Instant::now();
                let prefetch_res: Result<(MxArray, MxArray)> = (|| {
                    let state = self
                        .scheduled_dflash_states
                        .get_mut(&seq_id)
                        .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                    let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                        return Err(Error::from_reason(
                            "Muse multi-lane tree lost DFlash2 context",
                        ));
                    };
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    let view = MuseGlimmerTargetView {
                        embed_tokens: &self.embed_tokens,
                        lm_head: self.lm_head.as_ref(),
                    };
                    ctx.cache.save_pre_propose_handles();
                    ctx.propose_tree_lattice_graph(draft, &view, next_anchor, draft_block_size)
                })();
                match prefetch_res {
                    Ok((candidates, scores)) => {
                        let build_elapsed = ahead_started.elapsed();
                        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                            state.prefetched_tree_lattice = Some(PrefetchedTreeLattice {
                                anchor: next_anchor,
                                committed,
                                block_size: draft_block_size,
                                candidates,
                                scores,
                                build_elapsed,
                                lookup_synced_len,
                                lookup_tail_len,
                                cache_salt: lookup_salt,
                            });
                            ahead_seqs.push(seq_id);
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            seq_id,
                            error = %err,
                            "Muse-Glimmer multi-lane solo-survivor DecodeAhead build failed; \
                             restoring pre-propose handles"
                        );
                        self.restore_scheduled_dflash_handles(seq_id);
                    }
                }
            } else if ahead_targets.len() >= 2 {
                let ahead_started = Instant::now();
                let mut extracted: Vec<(
                    SeqId,
                    u32,
                    u32,
                    Option<usize>,
                    usize,
                    u64,
                    ScheduledDFlashState,
                )> = Vec::with_capacity(ahead_targets.len());
                let mut anchors: Vec<u32> = Vec::with_capacity(ahead_targets.len());
                for (
                    seq_id,
                    next_anchor,
                    committed,
                    lookup_synced_len,
                    lookup_tail_len,
                    lookup_salt,
                ) in ahead_targets
                {
                    if let Some(state) = self.scheduled_dflash_states.remove(&seq_id) {
                        extracted.push((
                            seq_id,
                            next_anchor,
                            committed,
                            lookup_synced_len,
                            lookup_tail_len,
                            lookup_salt,
                            state,
                        ));
                        anchors.push(next_anchor);
                    }
                }
                if extracted.len() >= 2 {
                    let pairs = if let Some(draft) = self.dflash2.as_ref() {
                        let mut view = MuseGlimmerTargetView {
                            embed_tokens: &self.embed_tokens,
                            lm_head: self.lm_head.as_ref(),
                        };
                        let extracted_len = extracted.len();
                        let mut ctx_refs: Vec<&mut DFlash2ContextCache> =
                            Vec::with_capacity(extracted_len);
                        for (_, _, _, _, _, _, state) in &mut extracted {
                            if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                                ctx.cache.save_pre_propose_handles();
                                ctx_refs.push(&mut ctx.cache);
                            }
                        }
                        if ctx_refs.len() == extracted_len {
                            draft.propose_tree_lattice_arrays_batched_graph_only(
                                &mut view,
                                &mut ctx_refs,
                                &anchors,
                                draft_block_size,
                            )
                        } else {
                            (0..extracted_len)
                                .map(|_| {
                                    Err(Error::from_reason(
                                        "Muse multi-lane DecodeAhead encountered non-DFlash2 lane",
                                    ))
                                })
                                .collect()
                        }
                    } else {
                        (0..extracted.len())
                            .map(|_| Err(Error::from_reason("DFlash2 is not loaded")))
                            .collect()
                    };
                    let build_elapsed = ahead_started.elapsed();
                    let mut entries = HashMap::with_capacity(extracted.len());
                    for (
                        (
                            seq_id,
                            next_anchor,
                            committed,
                            lookup_synced_len,
                            lookup_tail_len,
                            lookup_salt,
                            mut state,
                        ),
                        pair_res,
                    ) in extracted.into_iter().zip(pairs)
                    {
                        match pair_res {
                            Ok((candidates, scores)) => {
                                entries.insert(
                                    seq_id,
                                    MusePrefetchedMultiLaneTreeEntry {
                                        anchor: next_anchor,
                                        committed,
                                        block_size: draft_block_size,
                                        candidates,
                                        scores,
                                        lookup_synced_len,
                                        lookup_tail_len,
                                        cache_salt: lookup_salt,
                                    },
                                );
                                ahead_seqs.push(seq_id);
                            }
                            Err(err) => {
                                tracing::warn!(
                                    seq_id,
                                    error = %err,
                                    "Muse-Glimmer MultiLaneDecodeAhead build failed for lane; \
                                     restoring pre-propose handles"
                                );
                                if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                                    ctx.cache.restore_pre_propose_handles();
                                }
                            }
                        }
                        self.scheduled_dflash_states.insert(seq_id, state);
                    }
                    if !entries.is_empty() {
                        match self.prefetched_multi_lane_tree.as_mut() {
                            Some(existing) => {
                                existing.entries.extend(entries);
                                existing.build_elapsed += build_elapsed;
                            }
                            None => {
                                self.prefetched_multi_lane_tree =
                                    Some(MusePrefetchedMultiLaneTree {
                                        entries,
                                        build_elapsed,
                                    });
                            }
                        }
                    }
                } else {
                    for (seq_id, _, _, _, _, _, state) in extracted {
                        self.scheduled_dflash_states.insert(seq_id, state);
                    }
                }
            }
        }

        // 5. Async GPU submission:
        //    - When at least one continuing lane is sampled (`!all_continuing_greedy`)
        //      and `MultiLaneDecodeAhead` (or lone-survivor solo `DecodeAhead`) ran,
        //      split into two back-to-back async CommandBuffers on the same GPU stream:
        //        * CB A (`muse_multi_tree_commit_draft_ahead`):
        //          `[draft_ctxs..., cands..., scores...]` (DecodeAhead outputs LAST
        //          for exact MLX dependency/LIFO ordering). Next cycle's Path 4B
        //          `eval_arrays([cands, scores])` wakes up IMMEDIATELY when CB A
        //          finishes!
        //        * CB B (`muse_multi_tree_commit_kv_window`):
        //          `[pending_pool_writes..., draft_windows...]` executes on GPU in
        //          parallel with next cycle's CPU tree building!
        //    - Otherwise (all continuing lanes greedy — Path 4A GPU-tree fuses
        //      `select_tree` with zero host readback — or `ahead_seqs.is_empty()`),
        //      submit EVERYTHING in ONE single merged CommandBuffer (`async_eval`)
        //      with `ahead_seqs` `(candidates, scores)` placed unconditionally LAST.
        let pending_pool_writes = self.collect_pending_pool_write_arrays();
        let all_continuing_greedy = committed_lanes
            .iter()
            .filter(|lane| lane.will_continue)
            .all(|lane| lane.is_greedy);
        if !all_continuing_greedy && !ahead_seqs.is_empty() {
            let cb_a_res = {
                let cap = committed_lanes.len() * 14 + ahead_seqs.len() * 2;
                let mut cb_a_refs: Vec<&MxArray> = Vec::with_capacity(cap);
                let mut seen: HashSet<usize> = HashSet::with_capacity(cap);
                let mut tail_outputs: Vec<&MxArray> = Vec::with_capacity(ahead_seqs.len() * 2);
                for &seq_id in &ahead_seqs {
                    if let Some(ref pre) = self.prefetched_multi_lane_tree
                        && let Some(entry) = pre.entries.get(&seq_id)
                    {
                        if !entry.candidates.is_available() {
                            seen.insert(entry.candidates.as_raw_ptr() as usize);
                            tail_outputs.push(&entry.candidates);
                        }
                        if !entry.scores.is_available() {
                            seen.insert(entry.scores.as_raw_ptr() as usize);
                            tail_outputs.push(&entry.scores);
                        }
                    }
                    if let Some(state) = self.scheduled_dflash_states.get(&seq_id)
                        && let Some(ref pre) = state.prefetched_tree_lattice
                    {
                        if !pre.candidates.is_available() {
                            seen.insert(pre.candidates.as_raw_ptr() as usize);
                            tail_outputs.push(&pre.candidates);
                        }
                        if !pre.scores.is_available() {
                            seen.insert(pre.scores.as_raw_ptr() as usize);
                            tail_outputs.push(&pre.scores);
                        }
                    }
                }
                for lane in &committed_lanes {
                    if let Some(state) = self.scheduled_dflash_states.get(&lane.seq_id) {
                        let mut ctx_refs = Vec::with_capacity(12);
                        state.context.collect_arrays(&mut ctx_refs);
                        for arr in ctx_refs {
                            if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                                cb_a_refs.push(arr);
                            }
                        }
                    }
                }
                let mut tail_seen: HashSet<usize> = HashSet::with_capacity(tail_outputs.len());
                for arr in tail_outputs {
                    if tail_seen.insert(arr.as_raw_ptr() as usize) {
                        cb_a_refs.push(arr);
                    }
                }
                if cb_a_refs.is_empty() {
                    Ok(())
                } else {
                    MxArray::async_eval_arrays_with_context(
                        &cb_a_refs,
                        "muse_multi_tree_commit_draft_ahead",
                    )
                }
            };

            match cb_a_res {
                Ok(()) => {
                    for &seq_id in &ahead_seqs {
                        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                            && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                        {
                            ctx.cache.clear_pre_propose_handles();
                        }
                    }
                    let cb_b_res = {
                        let cap = pending_pool_writes.len() + committed_lanes.len() * 2;
                        let mut cb_b_refs: Vec<&MxArray> = Vec::with_capacity(cap);
                        let mut seen: HashSet<usize> = HashSet::with_capacity(cap);
                        for arr in &pending_pool_writes {
                            if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                                cb_b_refs.push(arr);
                            }
                        }
                        for lane in &committed_lanes {
                            if let Some(ref rt) = self.paged
                                && let Some(dw) = rt.draft_windows.get(&lane.seq_id)
                            {
                                let mut dw_refs = Vec::with_capacity(2);
                                dw.collect_arrays(&mut dw_refs);
                                for arr in dw_refs {
                                    if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize)
                                    {
                                        cb_b_refs.push(arr);
                                    }
                                }
                            }
                        }
                        if cb_b_refs.is_empty() {
                            Ok(())
                        } else {
                            MxArray::async_eval_arrays_with_context(
                                &cb_b_refs,
                                "muse_multi_tree_commit_kv_window",
                            )
                        }
                    };
                    for lane in &committed_lanes {
                        timeline::lane_mark(lane.seq_id, Mark::BoundarySubmit);
                    }
                    if let Err(err) = cb_b_res {
                        tracing::warn!(
                            error = %err,
                            lanes = committed_lanes.len(),
                            "Muse-Glimmer multi-lane tree KV/DraftWindow async CB B failed; \
                             submitting target KV writes and isolating draft windows per lane"
                        );
                        if let Err(kv_err) = self.submit_pending_pool_writes_async(
                            "muse_scheduled_multi_lane_tree_kv_fallback",
                        ) {
                            drop(pending_pool_writes);
                            let rollback_lanes = make_rollback_lanes(&committed_lanes);
                            self.rollback_failed_multi_lane_commit(
                                &rollback_lanes,
                                pre_commit_pool_snapshot.take(),
                            );
                            return Err(kv_err);
                        }
                        for lane in &committed_lanes {
                            let dw_err = self
                                .paged
                                .as_ref()
                                .and_then(|rt| rt.draft_windows.get(&lane.seq_id))
                                .and_then(|dw| {
                                    let mut arrs = Vec::new();
                                    dw.collect_arrays(&mut arrs);
                                    arrs.retain(|a| !a.is_available());
                                    if arrs.is_empty() {
                                        None
                                    } else {
                                        MxArray::eval_arrays_with_context(
                                            &arrs,
                                            "muse_multi_lane_tree_dw_fallback",
                                        )
                                        .err()
                                    }
                                });
                            if dw_err.is_some()
                                && let Some(rt) = self.paged.as_mut()
                            {
                                rt.invalidate_draft_window(lane.seq_id);
                            }
                        }
                    }
                }
                Err(err) => {
                    for lane in &committed_lanes {
                        timeline::lane_mark(lane.seq_id, Mark::BoundarySubmit);
                    }
                    tracing::warn!(
                        error = %err,
                        lanes = committed_lanes.len(),
                        "Muse-Glimmer multi-lane tree DecodeAhead async CB A failed; \
                         dropping prefetched drafts, submitting target KV writes, and isolating per lane"
                    );
                    for seq_id in ahead_seqs {
                        self.clear_prefetched_multi_lane_tree_for(seq_id);
                        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                            state.clear_prefetched_tree_lattice();
                        }
                        self.restore_scheduled_dflash_handles(seq_id);
                    }
                    if let Err(kv_err) = self.submit_pending_pool_writes_async(
                        "muse_scheduled_multi_lane_tree_kv_fallback",
                    ) {
                        drop(pending_pool_writes);
                        let rollback_lanes = make_rollback_lanes(&committed_lanes);
                        self.rollback_failed_multi_lane_commit(
                            &rollback_lanes,
                            pre_commit_pool_snapshot.take(),
                        );
                        return Err(kv_err);
                    }
                    for lane in &committed_lanes {
                        let dw_err = self
                            .paged
                            .as_ref()
                            .and_then(|rt| rt.draft_windows.get(&lane.seq_id))
                            .and_then(|dw| {
                                let mut arrs = Vec::new();
                                dw.collect_arrays(&mut arrs);
                                arrs.retain(|a| !a.is_available());
                                if arrs.is_empty() {
                                    None
                                } else {
                                    MxArray::eval_arrays_with_context(
                                        &arrs,
                                        "muse_multi_lane_tree_dw_fallback",
                                    )
                                    .err()
                                }
                            });
                        if dw_err.is_some()
                            && let Some(rt) = self.paged.as_mut()
                        {
                            rt.invalidate_draft_window(lane.seq_id);
                        }
                        let ctx_err =
                            self.scheduled_dflash_states
                                .get(&lane.seq_id)
                                .and_then(|state| {
                                    let mut arrs = Vec::new();
                                    state.context.collect_arrays(&mut arrs);
                                    arrs.retain(|a| !a.is_available());
                                    if arrs.is_empty() {
                                        None
                                    } else {
                                        MxArray::eval_arrays_with_context(
                                            &arrs,
                                            "muse_multi_lane_tree_ctx_fallback",
                                        )
                                        .err()
                                    }
                                });
                        if ctx_err.is_some() {
                            self.scheduled_dflash_states.remove(&lane.seq_id);
                            self.dflash2_turn_contexts.remove(&lane.seq_id);
                            if let Some(rt) = self.paged.as_mut() {
                                rt.invalidate_draft_window(lane.seq_id);
                            }
                        }
                    }
                }
            }
        } else {
            let async_submit_res = {
                let cap =
                    pending_pool_writes.len() + committed_lanes.len() * 16 + ahead_seqs.len() * 2;
                let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(cap);
                let mut seen: HashSet<usize> = HashSet::with_capacity(cap);
                // Reserve DecodeAhead output pointers so they are placed unconditionally
                // LAST for MLX LIFO co-scheduling inside the single merged CommandBuffer.
                let mut tail_outputs: Vec<&MxArray> = Vec::with_capacity(ahead_seqs.len() * 2);
                for &seq_id in &ahead_seqs {
                    if let Some(ref pre) = self.prefetched_multi_lane_tree
                        && let Some(entry) = pre.entries.get(&seq_id)
                    {
                        if !entry.candidates.is_available() {
                            seen.insert(entry.candidates.as_raw_ptr() as usize);
                            tail_outputs.push(&entry.candidates);
                        }
                        if !entry.scores.is_available() {
                            seen.insert(entry.scores.as_raw_ptr() as usize);
                            tail_outputs.push(&entry.scores);
                        }
                    }
                    if let Some(state) = self.scheduled_dflash_states.get(&seq_id)
                        && let Some(ref pre) = state.prefetched_tree_lattice
                    {
                        if !pre.candidates.is_available() {
                            seen.insert(pre.candidates.as_raw_ptr() as usize);
                            tail_outputs.push(&pre.candidates);
                        }
                        if !pre.scores.is_available() {
                            seen.insert(pre.scores.as_raw_ptr() as usize);
                            tail_outputs.push(&pre.scores);
                        }
                    }
                }
                for arr in &pending_pool_writes {
                    if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                        submit_refs.push(arr);
                    }
                }
                for lane in &committed_lanes {
                    if let Some(state) = self.scheduled_dflash_states.get(&lane.seq_id) {
                        let mut ctx_refs = Vec::with_capacity(12);
                        state.context.collect_arrays(&mut ctx_refs);
                        for arr in ctx_refs {
                            if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                                submit_refs.push(arr);
                            }
                        }
                    }
                    if let Some(ref rt) = self.paged
                        && let Some(dw) = rt.draft_windows.get(&lane.seq_id)
                    {
                        let mut dw_refs = Vec::with_capacity(2);
                        dw.collect_arrays(&mut dw_refs);
                        for arr in dw_refs {
                            if !arr.is_available() && seen.insert(arr.as_raw_ptr() as usize) {
                                submit_refs.push(arr);
                            }
                        }
                    }
                }
                let mut tail_seen: HashSet<usize> = HashSet::with_capacity(tail_outputs.len());
                for arr in tail_outputs {
                    if tail_seen.insert(arr.as_raw_ptr() as usize) {
                        submit_refs.push(arr);
                    }
                }
                if submit_refs.is_empty() {
                    Ok(())
                } else {
                    MxArray::async_eval_arrays_with_context(
                        &submit_refs,
                        "muse_scheduled_multi_lane_tree_commit_async",
                    )
                }
            };
            for lane in &committed_lanes {
                timeline::lane_mark(lane.seq_id, Mark::BoundarySubmit);
            }
            match async_submit_res {
                Ok(()) => {
                    // Once `async_eval` has submitted the post-prefetch ring handles, clear
                    // `pre_propose_handles` so subsequent graph operations ALWAYS observe
                    // the in-flight `store_window_tail` dataflow edge.
                    for &seq_id in &ahead_seqs {
                        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                            && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                        {
                            ctx.cache.clear_pre_propose_handles();
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        lanes = committed_lanes.len(),
                        "Muse-Glimmer multi-lane tree merged async commit failed; \
                         dropping prefetched drafts, submitting target KV writes, and isolating per lane"
                    );
                    for seq_id in ahead_seqs {
                        self.clear_prefetched_multi_lane_tree_for(seq_id);
                        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                            state.clear_prefetched_tree_lattice();
                        }
                        self.restore_scheduled_dflash_handles(seq_id);
                    }
                    if let Err(kv_err) = self.submit_pending_pool_writes_async(
                        "muse_scheduled_multi_lane_tree_kv_fallback",
                    ) {
                        drop(pending_pool_writes);
                        let rollback_lanes = make_rollback_lanes(&committed_lanes);
                        self.rollback_failed_multi_lane_commit(
                            &rollback_lanes,
                            pre_commit_pool_snapshot.take(),
                        );
                        return Err(kv_err);
                    }
                    for lane in &committed_lanes {
                        let dw_err = self
                            .paged
                            .as_ref()
                            .and_then(|rt| rt.draft_windows.get(&lane.seq_id))
                            .and_then(|dw| {
                                let mut arrs = Vec::new();
                                dw.collect_arrays(&mut arrs);
                                arrs.retain(|a| !a.is_available());
                                if arrs.is_empty() {
                                    None
                                } else {
                                    MxArray::eval_arrays_with_context(
                                        &arrs,
                                        "muse_multi_lane_tree_dw_fallback",
                                    )
                                    .err()
                                }
                            });
                        if dw_err.is_some()
                            && let Some(rt) = self.paged.as_mut()
                        {
                            rt.invalidate_draft_window(lane.seq_id);
                        }
                        let ctx_err =
                            self.scheduled_dflash_states
                                .get(&lane.seq_id)
                                .and_then(|state| {
                                    let mut arrs = Vec::new();
                                    state.context.collect_arrays(&mut arrs);
                                    arrs.retain(|a| !a.is_available());
                                    if arrs.is_empty() {
                                        None
                                    } else {
                                        MxArray::eval_arrays_with_context(
                                            &arrs,
                                            "muse_multi_lane_tree_ctx_fallback",
                                        )
                                        .err()
                                    }
                                });
                        if ctx_err.is_some() {
                            self.scheduled_dflash_states.remove(&lane.seq_id);
                            self.dflash2_turn_contexts.remove(&lane.seq_id);
                            if let Some(rt) = self.paged.as_mut() {
                                rt.invalidate_draft_window(lane.seq_id);
                            }
                        }
                    }
                }
            }
        }
        Ok(results)
    }

    /// Abort and retract uncommitted multi-lane verify-tree entries for `seq_ids`.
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
        let mut removed: Vec<(SeqId, u32, usize, Vec<usize>)> = Vec::new();
        for &seq_id in seq_ids {
            self.clear_prefetched_multi_lane_tree_for(seq_id);
            if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                state.clear_prefetched_tree_lattice();
                state.last_full_accept = false;
                if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                    ctx.invalidate_lookup_sync();
                }
            }
            if let Some(wave) = self.open_multi_lane_tree.as_mut()
                && let Some(open) = wave.lanes.remove(&seq_id)
            {
                removed.push((seq_id, open.anchor_pos, open.tree_len, open.prior_blocks));
            }
        }
        if self
            .open_multi_lane_tree
            .as_ref()
            .is_some_and(|wave| wave.lanes.is_empty())
        {
            self.open_multi_lane_tree = None;
        }
        if !removed.is_empty() {
            let recorded: Vec<(SeqId, usize)> = removed
                .iter()
                .map(|&(seq_id, _, tree_len, _)| (seq_id, tree_len))
                .collect();
            let fence_ok = self.rollback_recorded_multi_lane_kv(&recorded, None);
            let block_lanes: Vec<(SeqId, u32, &[usize])> = removed
                .iter()
                .map(|(seq_id, anchor_pos, _, prior_blocks)| {
                    (*seq_id, *anchor_pos, prior_blocks.as_slice())
                })
                .collect();
            self.release_or_quarantine_tree_blocks(&block_lanes, fence_ok);
        }
    }
}

impl ScheduledDraftVerify for MuseGlimmerInner {
    type Cache<'a> = MuseSpecPagedCache<'a>;

    fn verify_cache(&mut self) -> Self::Cache<'_> {
        MuseSpecPagedCache(self)
    }

    fn take_verify_batch(&mut self) -> Option<ScheduledVerifyBatch> {
        self.scheduled_dflash_verify.take()
    }

    fn store_verify_batch(&mut self, batch: ScheduledVerifyBatch) {
        self.scheduled_dflash_verify = Some(batch);
    }

    fn validate_draft_owner(&self, row: &ScheduledVerifyRow) -> Result<()> {
        let state = self.scheduled_dflash_states.get(&row.seq_id);
        if row.speculative != state.is_some()
            || state.is_some_and(|state| state.logical_len() != row.first_position as i32)
        {
            return Err(Error::from_reason(
                "DFlash owner or context frontier mismatch",
            ));
        }
        Ok(())
    }

    fn discard_draft_owner(&mut self, seq: u32) {
        self.clear_prefetched_multi_lane_tree_for(seq);
        self.scheduled_dflash_states.remove(&seq);
        self.dflash2_turn_contexts.remove(&seq);
    }

    fn abort_target_state(&mut self, seq: u32) {
        self.clear_prefetched_multi_lane_tree_for(seq);
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq) {
            state.open_verify_tokens = None;
            state.clear_prefetched_tree_lattice();
            state.last_full_accept = false;
            if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                ctx.invalidate_lookup_sync();
            }
        }
    }

    fn on_patch_verify_tokens(&mut self, seq_id: u32, tokens: &[u32]) -> Result<()> {
        self.clear_prefetched_multi_lane_tree_for(seq_id);
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
            state.open_verify_tokens = Some(tokens.to_vec());
            state.clear_prefetched_tree_lattice();
            state.last_full_accept = false;
            if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                ctx.invalidate_lookup_sync();
            }
        }
        Ok(())
    }

    fn supports_batched_append_taps(&self) -> bool {
        self.dflash2.is_some()
    }

    fn append_committed_taps_batch(
        &mut self,
        items: &[(u32, &[MxArray], usize)],
    ) -> Vec<Result<()>> {
        if items.len() <= 1 || self.dflash2.is_none() {
            return items
                .iter()
                .map(|&(seq, taps, keep)| self.append_committed_taps(seq, taps, keep))
                .collect();
        }

        struct ExtractedDflash2<'a> {
            orig_idx: usize,
            seq: u32,
            state: ScheduledDFlashState,
            taps: &'a [MxArray],
            verify_tokens: Vec<u32>,
            keep: usize,
            prev_pos: u32,
        }

        let mut results: Vec<Option<Result<()>>> = (0..items.len()).map(|_| None).collect();
        let mut extracted: Vec<ExtractedDflash2<'_>> = Vec::with_capacity(items.len());
        let mut discarded_pre: Vec<SeqId> = Vec::new();

        for (i, &(seq, taps, keep)) in items.iter().enumerate() {
            match self.scheduled_dflash_states.remove(&seq) {
                None => results[i] = Some(Err(Error::from_reason("DFlash owner context missing"))),
                Some(mut state) => {
                    let verify_tokens = state.open_verify_tokens.take().unwrap_or_default();
                    state.clear_prefetched_tree_lattice();
                    state.last_full_accept = false;
                    if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                        ctx.invalidate_lookup_sync();
                    }
                    if !matches!(state.context, ScheduledDraftContext::Dflash2(_)) {
                        self.scheduled_dflash_states.insert(seq, state);
                        results[i] = Some(Err(Error::from_reason(
                            "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                        )));
                        continue;
                    }
                    if keep == 0 {
                        self.scheduled_dflash_states.insert(seq, state);
                        results[i] = Some(Ok(()));
                        continue;
                    }
                    if verify_tokens.len() < keep {
                        self.dflash2_turn_contexts.remove(&seq);
                        discarded_pre.push(seq);
                        results[i] = Some(Err(Error::from_reason(format!(
                            "Muse-Glimmer DFlash2 commit token provenance len {} < keep {keep}",
                            verify_tokens.len()
                        ))));
                        continue;
                    }
                    let prev_pos = state.logical_len().max(0) as u32;
                    extracted.push(ExtractedDflash2 {
                        orig_idx: i,
                        seq,
                        state,
                        taps,
                        verify_tokens,
                        keep,
                        prev_pos,
                    });
                }
            }
        }
        if !discarded_pre.is_empty()
            && let Some(rt) = self.paged.as_mut()
        {
            for seq in discarded_pre {
                rt.invalidate_draft_window(seq);
            }
        }

        if !extracted.is_empty() {
            let mut captured_lanes: Vec<(SeqId, u32, Option<MxArray>)> =
                Vec::with_capacity(extracted.len());
            let mut discarded_seqs: Vec<SeqId> = Vec::new();

            if let Some(ref draft) = self.dflash2 {
                let mut remaining = extracted;
                while !remaining.is_empty() {
                    let take = remaining.len().min(MUSE_WAVE_LANES);
                    let tail = remaining.split_off(take);
                    let chunk = std::mem::replace(&mut remaining, tail);

                    let mut batch_chunk: Vec<ExtractedDflash2<'_>> =
                        Vec::with_capacity(chunk.len());
                    let mut rollbacks: Vec<DFlash2AppendRollback> = Vec::with_capacity(chunk.len());
                    let mut solo_chunk: Vec<ExtractedDflash2<'_>> = Vec::new();

                    if chunk.len() == 1 {
                        solo_chunk = chunk;
                    } else {
                        for e in chunk {
                            let snap = match &e.state.context {
                                ScheduledDraftContext::Dflash2(ctx) => {
                                    ctx.snapshot_for_append_lazy(e.keep)
                                }
                                ScheduledDraftContext::Legacy(_) => Err(Error::from_reason(
                                    "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                                )),
                            };
                            match snap {
                                Ok(rb) => {
                                    batch_chunk.push(e);
                                    rollbacks.push(rb);
                                }
                                Err(_) => solo_chunk.push(e),
                            }
                        }
                        if batch_chunk.len() == 1 {
                            rollbacks.clear();
                            solo_chunk.append(&mut batch_chunk);
                        } else if batch_chunk.len() >= 2 {
                            let rb_refs: Vec<&DFlash2AppendRollback> = rollbacks.iter().collect();
                            if DFlash2ContextCache::materialize_append_rollbacks(
                                &rb_refs,
                                "dflash2::snapshot_for_append_batch",
                            )
                            .is_err()
                            {
                                rollbacks.clear();
                                solo_chunk.append(&mut batch_chunk);
                            }
                        }
                    }

                    let async_overlap = scheduled_async_overlap_available();
                    let expected_taps = draft.config.target_layers.len();
                    let hidden_size = draft.config.hidden_size;

                    let run_solo_append = |e: &mut ExtractedDflash2<'_>,
                                           sync_flush: bool|
                     -> Result<Option<MxArray>> {
                        let fused_opt = match &mut e.state.context {
                            ScheduledDraftContext::Dflash2(ctx) => {
                                let fused =
                                    ctx.append_taps(draft, e.taps, &e.verify_tokens[..e.keep])?;
                                if e.keep > 1
                                    && !ctx.lookup.is_empty()
                                    && ctx.lookup.tokens().last().copied()
                                        == Some(e.verify_tokens[0])
                                {
                                    ctx.observe_tokens(&e.verify_tokens[1..e.keep]);
                                }
                                fused
                            }
                            ScheduledDraftContext::Legacy(_) => {
                                return Err(Error::from_reason(
                                    "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                                ));
                            }
                        };
                        if sync_flush {
                            let mut solo_arrays: Vec<&MxArray> = Vec::new();
                            e.state.context.collect_arrays(&mut solo_arrays);
                            solo_arrays.retain(|arr| !arr.is_available());
                            if !solo_arrays.is_empty() {
                                flush_commit_draft_arrays(
                                    &solo_arrays,
                                    false,
                                    CommitDraftEvalTarget::DraftContext(e.seq),
                                )?;
                            }
                        }
                        Ok(fused_opt)
                    };

                    for mut e in solo_chunk {
                        match run_solo_append(&mut e, !async_overlap) {
                            Ok(fused_opt) => {
                                self.scheduled_dflash_states.insert(e.seq, e.state);
                                if !async_overlap {
                                    self.commit_flushed_dflash_seqs.insert(e.seq);
                                }
                                results[e.orig_idx] = Some(Ok(()));
                                captured_lanes.push((e.seq, e.prev_pos, fused_opt));
                            }
                            Err(err) => {
                                tracing::warn!(
                                    seq_id = e.seq,
                                    error = %err,
                                    "Muse-Glimmer solo draft-context append/eval failed after \
                                     target KV commit; invalidating draft state while preserving \
                                     target commit"
                                );
                                self.dflash2_turn_contexts.remove(&e.seq);
                                discarded_seqs.push(e.seq);
                                results[e.orig_idx] = Some(Ok(()));
                            }
                        }
                    }

                    if batch_chunk.is_empty() {
                        continue;
                    }

                    // Build `[1, keep_i, H]` BF16 tap slices per lane and run ONE
                    // compiled shapeless graph + ONE batched `mlx_kv_store_rows`
                    // returning each lane's `fused_kept` tensor with zero extra `fc`.
                    let batch_fused_res: Result<Vec<MxArray>> = (|| {
                        let mut prepared_taps: Vec<Vec<MxArray>> =
                            Vec::with_capacity(batch_chunk.len());
                        let mut before_lens: Vec<i32> = Vec::with_capacity(batch_chunk.len());
                        for e in &batch_chunk {
                            prepared_taps.push(slice_taps_3d_bf16(
                                e.taps,
                                e.keep,
                                expected_taps,
                                hidden_size,
                            )?);
                            before_lens.push(e.state.logical_len());
                        }
                        let tap_refs: Vec<&[MxArray]> =
                            prepared_taps.iter().map(Vec::as_slice).collect();
                        let mut cache_lanes: Vec<(&mut DFlash2ContextCache, &[u32])> =
                            Vec::with_capacity(batch_chunk.len());
                        for e in batch_chunk.iter_mut() {
                            match &mut e.state.context {
                                ScheduledDraftContext::Dflash2(ctx) => {
                                    cache_lanes.push((&mut ctx.cache, &e.verify_tokens[..e.keep]));
                                }
                                ScheduledDraftContext::Legacy(_) => {
                                    return Err(Error::from_reason(
                                        "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                                    ));
                                }
                            }
                        }
                        let fused_vec = draft.append_taps_batched_store_multi_with_fused(
                            &tap_refs,
                            &mut cache_lanes,
                        )?;
                        if fused_vec.len() != batch_chunk.len() {
                            return Err(Error::from_reason(format!(
                                "Muse-Glimmer batched DFlash2 append returned {} fused tensors for {} lanes",
                                fused_vec.len(),
                                batch_chunk.len()
                            )));
                        }
                        for ((e, &before_len), fused_i) in batch_chunk
                            .iter_mut()
                            .zip(&before_lens)
                            .zip(fused_vec.iter())
                        {
                            if let ScheduledDraftContext::Dflash2(ctx) = &mut e.state.context
                                && let Some(ref mut win) = ctx.window
                            {
                                let first_row = u32::try_from(before_len).map_err(|_| {
                                    Error::from_reason(
                                        "Muse-Glimmer DFlash2 negative base position",
                                    )
                                })?;
                                if win.end() != first_row {
                                    win.restart(first_row);
                                }
                                win.store_rows(fused_i, first_row)?;
                            }
                        }
                        Ok(fused_vec)
                    })();

                    // On async-overlap hosts (Metal / CUDA), defer evaluation of the
                    // batched draft context + lazy `draft_windows` to the single merged
                    // `async_eval` in `commit_scheduled_dflash_inner` (eliminating SYNC #3!).
                    // On non-overlap hosts, flush synchronously before dropping `rollbacks`.
                    let batch_outcome: Result<Vec<MxArray>> = match batch_fused_res {
                        Ok(fused_vec) if async_overlap => Ok(fused_vec),
                        Ok(fused_vec) => {
                            let mut batch_arrays: Vec<&MxArray> = Vec::new();
                            for e in &batch_chunk {
                                e.state.context.collect_arrays(&mut batch_arrays);
                            }
                            batch_arrays.retain(|arr| !arr.is_available());
                            let flush_res = if batch_arrays.is_empty() {
                                Ok(())
                            } else {
                                flush_commit_draft_arrays(
                                    &batch_arrays,
                                    false,
                                    CommitDraftEvalTarget::Batch,
                                )
                            };
                            flush_res.map(|()| fused_vec)
                        }
                        Err(err) => Err(err),
                    };

                    match batch_outcome {
                        Ok(fused_vec) => {
                            drop(rollbacks);
                            for (mut e, fused_i) in batch_chunk.into_iter().zip(fused_vec) {
                                if e.keep > 1
                                    && let ScheduledDraftContext::Dflash2(ctx) =
                                        &mut e.state.context
                                    && !ctx.lookup.is_empty()
                                    && ctx.lookup.tokens().last().copied()
                                        == Some(e.verify_tokens[0])
                                {
                                    ctx.observe_tokens(&e.verify_tokens[1..e.keep]);
                                }
                                self.scheduled_dflash_states.insert(e.seq, e.state);
                                if !async_overlap {
                                    self.commit_flushed_dflash_seqs.insert(e.seq);
                                }
                                results[e.orig_idx] = Some(Ok(()));
                                captured_lanes.push((e.seq, e.prev_pos, Some(fused_i)));
                            }
                        }
                        Err(batch_err) => {
                            // Never re-evaluate ring arrays produced by the failed shared
                            // batched graph: roll every lane back to its pre-append
                            // handles/slots and rebuild each lane independently.
                            tracing::warn!(
                                error = %batch_err,
                                lanes = batch_chunk.len(),
                                "Muse-Glimmer batched draft append/eval failed; rolling back \
                                 shared graph and rebuilding per lane independently"
                            );
                            for (mut e, rollback) in batch_chunk.into_iter().zip(rollbacks) {
                                let rb_res = match &mut e.state.context {
                                    ScheduledDraftContext::Dflash2(ctx) => {
                                        ctx.restore_append_rollback(rollback)
                                    }
                                    ScheduledDraftContext::Legacy(_) => Err(Error::from_reason(
                                        "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                                    )),
                                };
                                let lane_res = rb_res.and_then(|()| run_solo_append(&mut e, true));
                                match lane_res {
                                    Ok(fused_opt) => {
                                        self.scheduled_dflash_states.insert(e.seq, e.state);
                                        self.commit_flushed_dflash_seqs.insert(e.seq);
                                        results[e.orig_idx] = Some(Ok(()));
                                        captured_lanes.push((e.seq, e.prev_pos, fused_opt));
                                    }
                                    Err(err) => {
                                        tracing::warn!(
                                            seq_id = e.seq,
                                            error = %err,
                                            "Muse-Glimmer draft rollback/solo rebuild failed after \
                                             target KV commit; invalidating draft state while \
                                             preserving target commit"
                                        );
                                        self.dflash2_turn_contexts.remove(&e.seq);
                                        discarded_seqs.push(e.seq);
                                        results[e.orig_idx] = Some(Ok(()));
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for e in extracted {
                    self.dflash2_turn_contexts.remove(&e.seq);
                    discarded_seqs.push(e.seq);
                    results[e.orig_idx] = Some(Err(Error::from_reason("DFlash2 is not loaded")));
                }
            }

            if !discarded_seqs.is_empty()
                && let Some(rt) = self.paged.as_mut()
            {
                for seq in discarded_seqs {
                    rt.invalidate_draft_window(seq);
                }
            }
            for (seq, prev_pos, fused_opt) in captured_lanes {
                if let Some(fused_kept) = fused_opt
                    && self
                        .paged
                        .as_ref()
                        .is_some_and(|rt| rt.seq_reuse_cache(seq))
                {
                    self.record_fused_to_draft_window_decode_best_effort(
                        seq,
                        prev_pos,
                        &fused_kept,
                    );
                }
                self.maybe_capture_decode_rolling_checkpoint_best_effort(seq, prev_pos);
            }
        }

        results
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "Muse-Glimmer scheduled DFlash2 append missing slot",
                    ))
                })
            })
            .collect()
    }

    fn append_committed_taps(&mut self, seq: u32, taps: &[MxArray], keep: usize) -> Result<()> {
        let mut state = self
            .scheduled_dflash_states
            .remove(&seq)
            .ok_or_else(|| Error::from_reason("DFlash owner context missing"))?;
        let verify_tokens = state.open_verify_tokens.take().unwrap_or_default();
        state.clear_prefetched_tree_lattice();
        state.last_full_accept = false;
        if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
            ctx.invalidate_lookup_sync();
        }
        let prev_pos = state.logical_len().max(0) as u32;

        match &mut state.context {
            ScheduledDraftContext::Dflash2(ctx) => {
                let Some(draft) = self.dflash2.as_ref() else {
                    self.dflash2_turn_contexts.remove(&seq);
                    if keep > 0
                        && let Some(rt) = self.paged.as_mut()
                    {
                        rt.invalidate_draft_window(seq);
                    }
                    return Err(Error::from_reason("DFlash2 is not loaded"));
                };
                if verify_tokens.len() < keep {
                    self.dflash2_turn_contexts.remove(&seq);
                    if keep > 0
                        && let Some(rt) = self.paged.as_mut()
                    {
                        rt.invalidate_draft_window(seq);
                    }
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer DFlash2 commit token provenance len {} < keep {keep}",
                        verify_tokens.len()
                    )));
                }
                match ctx.append_taps(draft, taps, &verify_tokens[..keep]) {
                    Ok(fused_opt) => {
                        if keep > 1
                            && !ctx.lookup.is_empty()
                            && ctx.lookup.tokens().last().copied() == Some(verify_tokens[0])
                        {
                            ctx.observe_tokens(&verify_tokens[1..keep]);
                        }
                        self.scheduled_dflash_states.insert(seq, state);
                        if let Some(fused_kept) = fused_opt
                            && self
                                .paged
                                .as_ref()
                                .is_some_and(|rt| rt.seq_reuse_cache(seq))
                        {
                            self.record_fused_to_draft_window_decode_best_effort(
                                seq,
                                prev_pos,
                                &fused_kept,
                            );
                        }
                        if keep > 0 {
                            self.maybe_capture_decode_rolling_checkpoint_best_effort(seq, prev_pos);
                        }
                        Ok(())
                    }
                    Err(err) => {
                        tracing::warn!(
                            seq_id = seq,
                            error = %err,
                            "Muse-Glimmer solo draft-context append failed after target KV \
                             commit; invalidating draft state while preserving target commit"
                        );
                        self.dflash2_turn_contexts.remove(&seq);
                        if keep > 0
                            && let Some(rt) = self.paged.as_mut()
                        {
                            rt.invalidate_draft_window(seq);
                        }
                        Ok(())
                    }
                }
            }
            ScheduledDraftContext::Legacy(ctx) => {
                let append_res: Result<()> = (|| {
                    let draft = self
                        .dflash
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
                    let kept = taps
                        .iter()
                        .map(|tap| tap.slice_axis(1, 0, keep as i64))
                        .collect::<Result<Vec<_>>>()?;
                    let fused = draft.fuse_context(&kept)?;
                    let position = ctx.logical_len();
                    ctx.append(draft, &fused, position)?;
                    Ok(())
                })();
                match append_res {
                    Ok(()) => {
                        self.scheduled_dflash_states.insert(seq, state);
                        Ok(())
                    }
                    Err(err) => {
                        self.dflash2_turn_contexts.remove(&seq);
                        Err(err)
                    }
                }
            }
        }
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
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod tests {
    use super::*;
    use crate::models::gemma4::quantized_linear::LinearProj;
    use crate::models::muse_glimmer::{
        attention::MuseGlimmerAttention,
        config::MuseGlimmerDFlashConfig,
        decoder_layer::MuseGlimmerDecoderLayer,
        dflash::{DFlashAttention, DFlashLayer, DFlashModel},
        kv_cache::{WindowCarrier, paged_window_for_kind},
        mlp::MuseGlimmerMlp,
    };
    use crate::nn::{Linear, RMSNorm};
    use crate::transformer::AttentionKind;

    fn linear(input: u32, output: u32) -> LinearProj {
        let weight = Linear::new(input, output, Some(false))
            .unwrap()
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        LinearProj::Standard(Linear::from_weights(&weight, None).unwrap())
    }
    fn norm(width: u32) -> RMSNorm {
        let weight = MxArray::from_float32(&vec![1.0; width as usize], &[i64::from(width)])
            .unwrap()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        RMSNorm::from_weight(&weight, Some(1e-5)).unwrap()
    }
    fn mlp() -> MuseGlimmerMlp {
        MuseGlimmerMlp::new(linear(8, 16), linear(8, 16), linear(16, 8))
    }

    pub fn seeded_inner(seed: u64) -> Option<MuseGlimmerInner> {
        unsafe { mlx_sys::mlx_seed(seed) };
        let mut inner = super::super::spec_paged_settle_tests::maybe_tiny_inner()?;
        let embedding = inner
            .embed_tokens
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        inner.embed_tokens.set_weight(&embedding).unwrap();
        inner.final_norm = norm(8);
        for index in 0..4 {
            let attention = MuseGlimmerAttention::from_projections(
                &inner.config.text_config,
                index,
                false,
                linear(8, 64),
                linear(8, 32),
                linear(8, 32),
                linear(64, 8),
                linear(8, 64),
            )
            .unwrap();
            inner.layers.push(MuseGlimmerDecoderLayer::new(
                attention,
                mlp(),
                norm(8),
                norm(8),
                norm(8),
                norm(8),
            ));
        }
        let draft = MuseGlimmerDFlashConfig {
            num_hidden_layers: 1,
            block_size: 3,
            hidden_size: 8,
            intermediate_size: 16,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            sliding_window: 16,
            max_position_embeddings: 256,
            rms_norm_eps: 1e-5,
            rope_theta: 500000.0,
            target_layers: vec![0, 2],
            mask_token_id: 63,
            causal: false,
            conv_kernel_size: None,
            conv_group_size: None,
            selector_rank: None,
            selector_top_k: None,
            rope_layout: None,
        };
        let attention = DFlashAttention::new(
            &draft,
            linear(8, 64),
            linear(8, 32),
            linear(8, 32),
            linear(64, 8),
            norm(32),
            norm(32),
        );
        inner.dflash = Some(DFlashModel::from_loaded(
            draft,
            linear(16, 8),
            norm(8),
            vec![DFlashLayer::new(attention, mlp(), norm(8), norm(8))],
            norm(8),
        ));
        let paged = inner.paged.as_mut().unwrap();
        let kinds = [
            AttentionKind::Full,
            AttentionKind::SlidingWindow { sliding_window: 16 },
        ];
        paged.prefill_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::ExplicitMask).unwrap())
            .collect();
        paged.decode_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap())
            .collect();
        Some(inner)
    }

    pub fn seeded_dflash2_inner(seed: u64) -> Option<MuseGlimmerInner> {
        unsafe { mlx_sys::mlx_seed(seed) };
        let mut inner =
            super::super::spec_paged_settle_tests::maybe_tiny_inner_with_shape(64, 256, 256)?;
        let embedding = inner
            .embed_tokens
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        inner.embed_tokens.set_weight(&embedding).unwrap();
        inner.final_norm = norm(256);
        for index in 0..4 {
            let attention = MuseGlimmerAttention::from_projections(
                &inner.config.text_config,
                index,
                false,
                linear(256, 64),
                linear(256, 32),
                linear(256, 32),
                linear(64, 256),
                linear(256, 64),
            )
            .unwrap();
            let mlp256 = MuseGlimmerMlp::new(linear(256, 256), linear(256, 256), linear(256, 256));
            inner.layers.push(MuseGlimmerDecoderLayer::new(
                attention,
                mlp256,
                norm(256),
                norm(256),
                norm(256),
                norm(256),
            ));
        }
        let paged = inner.paged.as_mut().unwrap();
        let kinds = [
            AttentionKind::Full,
            AttentionKind::SlidingWindow { sliding_window: 16 },
        ];
        paged.prefill_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::ExplicitMask).unwrap())
            .collect();
        paged.decode_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap())
            .collect();
        Some(inner)
    }

    /// Build a realistic `D = 128`, `G = 16` (`16` Q heads / `1` KV head),
    /// `block_size = 16`, 4-layer `[Sliding, Sliding, Sliding, Full]` Muse-Glimmer
    /// runtime with BF16 SWA (`sliding_window = 32`) and optional INT8 Full KV
    /// (`kv_mode = 3`) + 4-way row-merged `qkv_gate_proj` so tests directly
    /// exercise `muse_qkv_prep_d128`, pre-staged `q_staged`, `paged_prefill_attention_tree`,
    /// Tile-1 (`row >= 8`) KV path compaction, and greedy + sampled solo verify trees.
    pub fn seeded_d128_tree_inner(
        seed: u64,
        full_int8: bool,
        rope_traditional: bool,
    ) -> Option<MuseGlimmerInner> {
        seeded_d128_tree_inner_with_layers(seed, full_int8, rope_traditional, 4)
    }

    /// Generalized [`seeded_d128_tree_inner`] supporting `num_layers` (a positive
    /// multiple of 4, e.g. `20 > 16` to trigger real production layer-8 early
    /// submission on `[Sliding, Sliding, Sliding, Full]` cycles).
    pub fn seeded_d128_tree_inner_with_layers(
        seed: u64,
        full_int8: bool,
        rope_traditional: bool,
        num_layers: usize,
    ) -> Option<MuseGlimmerInner> {
        seeded_d128_tree_inner_with_capacity(seed, full_int8, rope_traditional, num_layers, 64, 64)
    }

    /// Generalized [`seeded_d128_tree_inner_with_layers`] supporting growable
    /// KV pools (`max_blocks > initial_blocks`) for testing `try_grow_pool`
    /// gating and post-quarantine recovery.
    pub fn seeded_d128_tree_inner_with_capacity(
        seed: u64,
        full_int8: bool,
        rope_traditional: bool,
        num_layers: usize,
        initial_blocks: u32,
        max_blocks: u32,
    ) -> Option<MuseGlimmerInner> {
        assert!(
            num_layers >= 4 && num_layers.is_multiple_of(4),
            "num_layers must be a positive multiple of 4, got {num_layers}"
        );
        use crate::models::muse_glimmer::{
            config::MuseGlimmerConfig,
            kv_cache::{compute_layer_kv_cache_groups_hybrid, compute_layer_kv_cache_specs_hybrid},
            output_parser::{ResponseTemplate, SPEC_JSON},
        };
        use crate::nn::Embedding;
        use crate::transformer::{
            Activations, HybridKVCacheCoordinator, KVCacheDType, KvFormat,
            paged_kv_cache_adapter::PagedKVCacheAdapter,
        };
        use mlx_paged_attn::{BlockAllocator, CacheRecency, LayerKVPool, PagedAttentionConfig};
        use std::collections::{HashMap, HashSet};
        use std::sync::Arc;

        if !crate::engine::persistence::paged_kv_backend_available()
            || !(crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available())
            || !crate::transformer::paged_kv_cache_adapter::device_prefill_mpp_builds()
            || !unsafe { mlx_sys::mlx_paged_prefill_swa_supported() }
        {
            return None;
        }
        unsafe { mlx_sys::mlx_seed(seed) };

        let hidden_size = 256usize;
        let intermediate_size = 256usize;
        let num_heads = 16usize;
        let num_kv_heads = 1usize;
        let head_dim = 128usize;
        let vocab_size = 64usize;
        let sliding_window = 32usize;
        let block_size = 16u32;
        let q_dim = (num_heads * head_dim) as u32;
        let kv_dim = (num_kv_heads * head_dim) as u32;
        let layer_types_json = (0..num_layers)
            .map(|i| {
                if (i + 1).is_multiple_of(4) {
                    "\"full_attention\""
                } else {
                    "\"sliding_attention\""
                }
            })
            .collect::<Vec<_>>()
            .join(",");
        let layer_rope_theta_json = (0..num_layers)
            .map(|i| {
                if (i + 1).is_multiple_of(4) {
                    "0"
                } else {
                    "500000.0"
                }
            })
            .collect::<Vec<_>>()
            .join(",");

        let json = format!(
            r#"{{"model_type":"muse_glimmer","image_token_id":60,
                "video_token_id":61,"out_hidden_size":{hidden_size},
                "projector_hidden_size":{hidden_size},"projector_hidden_act":"gelu",
                "text_config":{{
                  "model_type":"muse_glimmer_text",
                  "hidden_size":{hidden_size},"intermediate_size":{intermediate_size},
                  "num_hidden_layers":{num_layers},
                  "num_attention_heads":{num_heads},"num_key_value_heads":{num_kv_heads},
                  "head_dim":{head_dim},
                  "vocab_size":{vocab_size},"sliding_window":{sliding_window},
                  "max_position_embeddings":512,
                  "rms_norm_eps":1e-5,"post_norm_eps":1e-8,
                  "qk_scale_factor":3.87,"output_multiplier":1.0,
                  "final_logit_softcapping":20.0,
                  "tie_word_embeddings":true,
                  "layer_types":[{layer_types_json}],
                  "layer_rope_theta":[{layer_rope_theta_json}]}},
                "vision_config":{{"model_type":"muse_glimmer_vision",
                  "hidden_size":1536,"num_hidden_layers":50,
                  "intermediate_size":8960,"num_attention_heads":16,
                  "patch_size":14,"merge_size":2,"patch_temporal":2,
                  "pos_emb_height":32,"pos_emb_width":32,
                  "layer_norm_eps":1e-5}}}}"#
        );
        let config = MuseGlimmerConfig::from_json_str(&json).unwrap();
        let full_spec_dtype = if full_int8 {
            KVCacheDType::Int8
        } else {
            KVCacheDType::BFloat16
        };
        let specs = compute_layer_kv_cache_specs_hybrid(
            &config,
            block_size,
            full_spec_dtype,
            KVCacheDType::BFloat16,
        )
        .unwrap();
        let groups = compute_layer_kv_cache_groups_hybrid(
            &config,
            block_size,
            full_spec_dtype,
            KVCacheDType::BFloat16,
            512,
        )
        .unwrap();

        let mut adapters = Vec::with_capacity(groups.len());
        let mut group_kinds = Vec::with_capacity(groups.len());
        for group in &groups {
            let num_blocks = initial_blocks;
            let group_num_layers = group.layer_indices.len() as u32;
            let metal_dtype = match group.attention_kind {
                AttentionKind::Full if full_int8 => mlx_paged_attn::metal::MetalDtype::Int8,
                _ => mlx_paged_attn::metal::MetalDtype::BFloat16,
            };
            let pool_cfg = PagedAttentionConfig {
                block_size,
                num_kv_heads: num_kv_heads as u32,
                head_size: head_dim as u32,
                num_layers: group_num_layers,
                ..PagedAttentionConfig::default()
            };
            let pool_res = if max_blocks > num_blocks {
                LayerKVPool::new(pool_cfg, num_blocks, max_blocks, metal_dtype)
            } else {
                LayerKVPool::new_for_test(pool_cfg, num_blocks, group_num_layers, metal_dtype)
            };
            let pool = match pool_res {
                Ok(p) => Arc::new(p),
                Err(err) if err.contains("No Metal device found") => return None,
                Err(err) => panic!("unexpected LayerKVPool construction failure: {err}"),
            };
            let allocator = Arc::new(std::sync::Mutex::new(BlockAllocator::new(
                num_blocks, max_blocks, block_size,
            )));
            let adapter = match group.attention_kind {
                AttentionKind::Full => PagedKVCacheAdapter::new(allocator, pool, block_size),
                AttentionKind::SlidingWindow { sliding_window } => {
                    PagedKVCacheAdapter::new_sliding(
                        allocator,
                        pool,
                        block_size,
                        sliding_window,
                        512,
                    )
                }
            }
            .unwrap();
            adapters.push(adapter);
            group_kinds.push(group.attention_kind);
        }
        let coordinator = HybridKVCacheCoordinator::new(&specs, groups, adapters, 4).unwrap();
        let mut paged = super::super::MusePagedRuntime::from_coordinator(
            coordinator,
            Vec::new(),
            Vec::new(),
            512,
            Arc::new(CacheRecency::new()),
        );
        paged.prefill_windows = group_kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap())
            .collect();
        paged.decode_windows = group_kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap())
            .collect();

        let mut embed_tokens = Embedding::new(vocab_size as u32, hidden_size as u32).unwrap();
        let emb_w = embed_tokens
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        embed_tokens.set_weight(&emb_w).unwrap();
        let final_norm = norm(hidden_size as u32);
        let mut layers = Vec::with_capacity(num_layers);
        for index in 0..num_layers {
            let attention = MuseGlimmerAttention::from_projections(
                &config.text_config,
                index,
                rope_traditional,
                linear(hidden_size as u32, q_dim),
                linear(hidden_size as u32, kv_dim),
                linear(hidden_size as u32, kv_dim),
                linear(q_dim, hidden_size as u32),
                linear(hidden_size as u32, q_dim),
            )
            .unwrap();
            let mlp256 = MuseGlimmerMlp::new(
                linear(hidden_size as u32, intermediate_size as u32),
                linear(hidden_size as u32, intermediate_size as u32),
                linear(intermediate_size as u32, hidden_size as u32),
            );
            layers.push(MuseGlimmerDecoderLayer::new(
                attention,
                mlp256,
                norm(hidden_size as u32),
                norm(hidden_size as u32),
                norm(hidden_size as u32),
                norm(hidden_size as u32),
            ));
        }

        Some(MuseGlimmerInner {
            model_id: super::super::next_muse_model_id(),
            embed_tokens,
            layers,
            final_norm,
            lm_head: None,
            caches: Vec::new(),
            tokenizer: None,
            response_template: Arc::new(
                ResponseTemplate::from_tokenizer_config_str(SPEC_JSON).unwrap(),
            ),
            cached_token_history: Vec::new(),
            turn_cancel: None,
            gen_defaults: crate::engine::ModelGenerationDefaults::default(),
            dflash: None,
            dflash_turn_state: None,
            dflash_context: None,
            dflash2: None,
            dflash2_identity: None,
            dflash2_turn_contexts: HashMap::new(),
            scheduled_dflash_states: HashMap::new(),
            scheduled_dflash_verify: None,
            open_multi_lane_tree: None,
            prefetched_multi_lane_tree: None,
            cache_recency: Arc::new(CacheRecency::new()),
            paged: Some(paged),
            pool_guards: Vec::new(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            decode_share: super::super::DEFAULT_DECODE_SHARE,
            max_context: None,
            activations: Activations::Auto,
            kv_format: if full_int8 {
                KvFormat::Int8
            } else {
                KvFormat::Bf16
            },
            disk_options: crate::disk_tier::DiskTierOptions::default(),
            weight_bytes_cached: 0,
            row_exact_decode_projections: false,
            output_multiplier_folded: false,
            decode_tuning: crate::engine::decode_tuning::DecodeTuning::default(),
            decode_timing: None,
            active_paged_seq: 0,
            active_flat_session: false,
            sliding_cold_checkpoints: HashMap::new(),
            commit_flushed_dflash_seqs: HashSet::new(),
            prefill_runs: HashMap::new(),
            last_contended_prefill_window: None,
            config,
        })
    }

    /// Open a custom solo verify tree (without committing yet) for unit tests
    /// exercising commit-time failure recovery after non-contiguous KV compaction.
    pub fn open_custom_solo_tree_for_test(
        inner: &mut MuseGlimmerInner,
        seq_id: SeqId,
        tree: &VerifyTree,
        suppressed_open_token: Option<u32>,
    ) -> Result<Vec<u32>> {
        let anchor_pos = inner
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("paged runtime missing"))?
            .coordinator
            .request_token_count_all(seq_id)
            .map_err(Error::from_reason)?;
        let prior_kv = inner.snapshot_multi_lane_kv_reservations(&[seq_id], &[anchor_pos])?;
        let prior_blocks: Vec<usize> = prior_kv[0].per_group.iter().map(|&(b, _)| b).collect();
        assert!(inner.try_reserve_solo_tree_lookahead(seq_id, tree.len())?);
        let (tree_rows_arr, depths) = if is_strict_linear_chain(tree) {
            (None, tree.depth.clone())
        } else {
            let (enc, d) = verify_tree_to_muse_rows(tree)?;
            (Some(enc), d)
        };
        inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .record_tokens_all(seq_id, &tree.tokens)
            .map_err(Error::from_reason)?;
        let use_fused = suppressed_open_token.is_none();
        let (out_arr, target_taps) = inner.run_scheduled_verify_tree_forward(
            seq_id,
            anchor_pos,
            &tree.tokens,
            &depths,
            tree_rows_arr.as_ref(),
            use_fused,
        )?;
        let argmax_arr = if use_fused {
            out_arr
        } else {
            mask_suppressed_token(&out_arr, suppressed_open_token.unwrap())?
                .argmax(-1, Some(false))?
                .astype(DType::Int32)?
        };
        MxArray::eval_arrays_with_context(&[&argmax_arr], "muse_test_custom_tree")?;
        let argmax: Vec<u32> = argmax_arr
            .to_int32()?
            .as_ref()
            .iter()
            .map(|&v| v as u32)
            .collect();
        if let Some(state) = inner.scheduled_dflash_states.get_mut(&seq_id) {
            state.open_solo_tree = Some(MuseOpenSoloTree {
                anchor_pos,
                tree_len: tree.len(),
                tree_tokens: tree.tokens.clone(),
                target_taps,
                is_greedy: true,
                prior_blocks,
            });
        }
        Ok(argmax)
    }

    /// Clear `target_taps` on an open solo verify tree so `append_taps_path`
    /// returns `Err(...)` during commit after target KV compaction has committed.
    pub fn clear_open_solo_tree_taps_for_test(inner: &mut MuseGlimmerInner, seq_id: SeqId) {
        if let Some(state) = inner.scheduled_dflash_states.get_mut(&seq_id)
            && let Some(open) = state.open_solo_tree.as_mut()
        {
            open.target_taps.clear();
        }
    }

    /// Expose direct verify-tree forward + non-contiguous commit for unit tests
    /// verifying Tile-1 (`row >= 8`) SWA BF16 + Full INT8 KV path compaction.
    pub fn verify_and_compact_custom_tree_for_test(
        inner: &mut MuseGlimmerInner,
        seq_id: SeqId,
        tree: &VerifyTree,
        keep_nodes: &[usize],
        emitted_tokens: &[u32],
        suppressed_open_token: Option<u32>,
    ) -> Result<Vec<u32>> {
        let argmax = open_custom_solo_tree_for_test(inner, seq_id, tree, suppressed_open_token)?;
        let is_contig = keep_nodes.iter().enumerate().all(|(i, &r)| i == r);
        inner.commit_scheduled_solo_verify_tree_dflash2(
            seq_id,
            keep_nodes,
            is_contig,
            emitted_tokens,
        )?;
        Ok(argmax)
    }
}

#[cfg(test)]
mod cuda_opt_tests {
    use super::*;

    #[test]
    fn wave_cost_model_cuda_vs_metal_priors_and_ols_bounds() {
        let metal = MuseWaveCostModel::new(false, false);
        let m_solo = metal.fit_solo_tree_cost_model(0, 16);
        assert!((m_solo.base_ms - 31.0).abs() < 1e-6);
        assert!(!m_solo.bucketed);

        let cuda_bf16 = MuseWaveCostModel::new(true, false);
        let c_solo = cuda_bf16.fit_solo_tree_cost_model(120_000, 16);
        assert!(c_solo.bucketed);
        // 55 + 0.25 * 120 + 3.5 = 88.5 ms
        assert!((c_solo.base_ms - 88.5).abs() < 1e-6);
        // 0.60 + 0.015 * (120 - 16) = 2.16 ms/node
        assert!((c_solo.slope_ms - 2.16).abs() < 1e-6);

        // One-shot cold-spike guard ignores a single >2.5x first spike,
        // then normal samples calibrate smoothly without slope collapse.
        let mut model = MuseWaveCostModel::new(true, true);
        let ctx = 120_000usize;
        // Cold spike (>2.5x prior ~90ms -> 280ms) must be ignored on first observation.
        model.observe_verify(1, 8, 280.0, ctx);
        let (base_after_spike, _) = model.fit_verify_line(1, ctx);
        assert!((base_after_spike - model.prior_base_ms(1, ctx)).abs() < 1e-6);

        // Feed flat-ish noisy samples at widths 4 and 16: physical slope floor
        // must prevent slope collapse down to 0.05 at 120K ctx!
        for _ in 0..4 {
            model.observe_verify(1, 4, 82.0, ctx);
            model.observe_verify(1, 16, 82.5, ctx);
        }
        let (_b, slope) = model.fit_verify_line(1, ctx);
        assert!(
            slope > 0.40,
            "slope at 120K ctx must respect physical floor, got {slope}"
        );

        // Shift-reset (>=35% jump after >=2 clean obs) preserves triggering sample.
        model.observe_verify(1, 16, 130.0, ctx);
        let (base_shifted, slope_shifted) = model.fit_verify_line(1, ctx);
        let pred_at_16 = base_shifted + 16.0 * slope_shifted;
        assert!(
            pred_at_16 > 120.0 && base_shifted > 90.0,
            "shift-reset must preserve triggering sample, got base={base_shifted}, slope={slope_shifted}, pred16={pred_at_16}"
        );
    }

    #[test]
    fn wave_cost_model_cuda_c4_long_ctx_does_not_shrink_to_4_nodes() {
        let cuda_int8 = MuseWaveCostModel::new(true, true);
        let anchor_positions = [128_000u32, 140_000, 150_000, 160_000];
        let (wave_base, slopes) = cuda_int8.fit_multi_lane_wave_cost(4, &anchor_positions);
        // Realistic moderate-confidence candidates: 7 extra slots per lane.
        let chances = [0.70f32, 0.50, 0.35, 0.25, 0.18, 0.14, 0.10];
        let chances_refs: [&[f32]; 4] = [&chances, &chances, &chances, &chances];
        let spec = [true; 4];
        let caps = [8usize; 4];
        let planned = allocate_multi_lane_tree_rows_with_cost(
            &chances_refs,
            &spec,
            &caps,
            &anchor_positions,
            None,
            true,
            Some((wave_base, &slopes)),
        );
        let total: usize = planned.iter().sum();
        assert!(
            total >= 24,
            "CUDA calibrated c=4 128-160K wave should allocate >= 24 rows (6+/lane), got {planned:?}"
        );
    }

    #[test]
    fn plan_solo_chain32_enforces_three_condition_gate_and_stop_truncation() {
        let root =
            std::env::temp_dir().join(format!("muse_sched_chain32_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let cfg_json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 64,
                "conv_kernel_size": 2,
                "mask_token_id": 0,
                "selector_rank": 16,
                "selector_top_k": 4,
                "target_layer_ids": [0]
            },
            "hidden_size": 128,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 4096,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_target_layers": 2,
            "head_dim": 64,
            "vocab_size": 1024,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "sliding_window": 64
        });
        std::fs::write(root.join("config.json"), cfg_json.to_string()).unwrap();
        let cfg = crate::models::qwen3_5::dflash2::read_dflash2_config(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);

        let mut ctx = MuseDflash2Context::new(&cfg);
        // Build a 64-token repeated suffix + 24 continuation tokens.
        let mut hist: Vec<u32> = (100..164).collect();
        hist.extend(200..224);
        hist.push(999);
        hist.extend(100..164);
        ctx.lookup.append(&hist);

        // Gate off when prev_full_accept is false or fixed_rows is Some.
        assert!(
            plan_solo_chain32(true, true, None, false, &ctx, 163, 32, 31, 512, 1024, &[]).is_none()
        );
        assert!(
            plan_solo_chain32(
                true,
                true,
                Some(16),
                true,
                &ctx,
                163,
                32,
                31,
                512,
                1024,
                &[]
            )
            .is_none()
        );

        // Gate fires with full 1 + 31 = 32 tokens when all 3 conditions hold
        // (24 continuation tokens + 999 + first 6 tokens of repeated prefix).
        let (ml, chain) =
            plan_solo_chain32(true, true, None, true, &ctx, 163, 32, 31, 512, 1024, &[])
                .expect("expected Chain-32 trigger");
        assert_eq!(ml, LookupIndex::MAX_MATCH);
        assert_eq!(chain.len(), 32);
        assert_eq!(chain[0], 163);
        assert_eq!(&chain[1..25], &(200..224).collect::<Vec<u32>>()[..]);
        assert_eq!(chain[25], 999);

        // Stop token at offset 18 truncates chain to 1 + 18 = 19 tokens (>= 17).
        let (_, trunc) =
            plan_solo_chain32(true, true, None, true, &ctx, 163, 32, 31, 512, 1024, &[218])
                .expect("expected truncated Chain-32");
        assert_eq!(trunc.len(), 19);

        // Stop token at offset 10 leaves < 16 continuations -> declines cleanly.
        assert!(
            plan_solo_chain32(true, true, None, true, &ctx, 163, 32, 31, 512, 1024, &[210])
                .is_none()
        );
    }
}
