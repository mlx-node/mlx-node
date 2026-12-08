//! Scheduled continuous-batching DSpark lanes for Inkling-2-Mini with Qwen 3.8-style
//! **2..=4 lane stacked `[N * 8]` verify waves**.
//!
//! Each scheduled speculative sequence owns its own [`Inkling2DsparkContext`] (3 BF16 KV layers
//! and Markov `f_rnn` + cursor). When `2..=4` speculative lanes reach verify in the same scheduler
//! step, they stack `[N * 8, 2304]` rows through every dense Q8_0 projection and NVFP4/Q8_0 MoE
//! expert projection while running ShortConv (with per-lane [`Inkling2ShortConvTape`]) and
//! paged attention — delivering high-throughput batched verification.

use std::collections::HashMap;

use napi::bindgen_prelude::{Error, Result};

use crate::array::MxArray;
use crate::engine::backend::{DsparkProposal, DsparkTreeGreedyResult, SpecFrontier};
use crate::engine::hybrid_scheduler::{
    ScheduledProposalRequest, ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult,
    ScheduledVerifyCommit, ScheduledVerifyRow,
};
use crate::engine::params::ChatParams;
use crate::engine::penalties::mask_suppressed_token;
use crate::engine::scheduled_verify::{ScheduledDraftVerify, ScheduledVerifyBatch};
use crate::engine::spec_paged::{SpecPagedCache, VerifyTicket};
use crate::models::qwen3_5::verify_tree::MAX_TREE_NODES;
use crate::transformer::paged_kv_cache_adapter::{PagedRaggedRow, SeqId};

use super::dflash2::{
    BatchedDflash2Lane, Inkling2Dflash2Context, Inkling2DraftContext, Inkling2TargetView,
    Inkling2VerifyTreePolicy, empty_proposal, is_strict_linear_chain, verify_tree_to_inkling2_rows,
};
use super::dspark::{AdaptiveDraftDepth, BatchedDsparkLane, Inkling2DsparkContext};
use super::kv_cache::Inkling2KVCacheCoordinator;
use super::model::Inkling2Inner;
use super::paged_forward::Inkling2VerifyTreeInput;
use super::sampled_tree::{
    Inkling2CostCurveOverrides, build_sampled_verify_tree_with_budget,
    finalize_sampled_tree_walk_deferred, plan_sampled_verify_tree_size,
    sampled_tree_params_supported, submit_sampled_tree_rows,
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

/// Open verify state held between `run_scheduled_verify` and `commit_scheduled_verify`.
pub struct OpenInkling2Verify {
    pub tape: Inkling2ShortConvTape,
    pub tapped: Vec<MxArray>,
    pub verify_tokens: Vec<u32>,
    pub lanes_in_wave: usize,
    pub drafted: usize,
}

/// Open solo verify-tree cycle held between `try_verify_scheduled_solo_tree` and
/// `commit_scheduled_solo_verify_tree` / `abort_scheduled_solo_verify_tree`.
pub struct OpenScheduledTreeCycle {
    pub ticket: VerifyTicket,
    pub anchor_pos: u32,
    pub tree_len: usize,
    pub tree_tokens: Vec<u32>,
    pub tape: Inkling2ShortConvTape,
    pub taps: Vec<MxArray>,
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
            total_verifies: 0,
            multi_lane_wave_verifies: 0,
        }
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
        self.lane_decode_limit = None;
    }

    pub fn sync_decode_limit(&mut self) {
        if self.seq_lanes.is_empty() {
            self.lane_decode_limit = None;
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
        if self.scheduled_dspark.lane_batch.is_some() {
            return Err(Error::from_reason(
                "cannot begin scheduled Inkling2 speculation during an open verify batch",
            ));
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
                    Some(lane) if req.max_drafts == 0 => {
                        self.scheduled_dspark.seq_lanes.insert(req.seq_id, lane);
                        results[i] = Some(Ok(empty_proposal()));
                    }
                    Some(lane) => extracted.push((i, req.seq_id, lane)),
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
        if !sampled_tree_params_supported(req.params) {
            return Ok(None);
        }
        if req.params.mtp_depth < draft_block_size.max(1) {
            return Ok(None);
        }
        if self.scheduled_dspark.lane_batch.is_some() {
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
        let anchor_pos = {
            let Some(rt) = self.paged.as_mut() else {
                return Ok(None);
            };
            rt.ensure_conv_state(req.seq_id, &self.config)?;
            rt.coordinator
                .request_token_count_all(req.seq_id)
                .map_err(Error::from_reason)?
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

        // 2. Lazy O(1) SAM sync from `req.token_history`.
        if tree_policy.lookup_enabled
            && let Some(lane) = self.scheduled_dspark.seq_lanes.get_mut(&req.seq_id)
            && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
        {
            dctx.lookup.sync_history(req.token_history);
        }

        // 3. Propose 7-slot DFlash2 transition lattice (with post-edge softcap=30.0).
        let lattice_res = {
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
            dctx.propose_tree_lattice(draft, &mut view, req.anchor, draft_block_size)
                .and_then(|(candidates, scores)| {
                    draft.lattice_from_arrays(&candidates, &scores, draft_block_size)
                })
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

        // 4. Deterministic tree size planning (ZERO RNG!) + strict lookahead reservation
        //    against `free + evictable` without growing outside the governor.
        let cost_model =
            cost_overrides.calibrated_cost_model(anchor_pos, tree_policy.max_tree_rows);
        let sampling_cfg = req.params.sampling_config.unwrap_or_default();
        let temperature = sampling_cfg.temperature.unwrap_or(1.0) as f32;
        // Bound `cap` by `req.max_depth + 1` so `tree.len() <= remaining` ALWAYS holds:
        // that guarantees `walk.emitted_tokens.len() <= remaining` (zero contract
        // violations on tail cycles) and `accepted_drafts_k <= remaining - 1` (exact AR
        // KV-cache parity on `CycleStop::Length`).
        let cap = req
            .max_nodes
            .min(tree_policy.max_tree_rows)
            .min(req.max_depth.saturating_add(1))
            .clamp(1, MAX_TREE_NODES);
        let (effective_cap, cost_opt) = match tree_policy.fixed_rows {
            Some(fixed) => (cap.min(fixed).max(1), None),
            None => (cap, Some(&cost_model)),
        };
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
                    let _ = rt.coordinator.commit_cycle(req.seq_id, ticket, 0);
                    if let Some(conv) = rt.conv_states.get_mut(&req.seq_id) {
                        let _ = tape.commit_prefix(0, conv);
                    }
                }
                return Err(err);
            }
        };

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
                tree_tokens: sampled_tree.tree.tokens,
                tape,
                taps,
            });
        } else {
            if let Some(rt) = self.paged.as_mut() {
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
        )
    }

    fn commit_scheduled_solo_verify_tree_dflash2_inner(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        // 1. Take open tree cycle.
        let open = self
            .scheduled_dspark
            .seq_lanes
            .get_mut(&seq_id)
            .and_then(|lane| lane.open_tree.take())
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Inkling2 scheduled solo commit_tree without open verify tree for seq {seq_id}"
                ))
            })?;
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
            return Err(Error::from_reason(format!(
                "Inkling2 scheduled solo invalid tree commit keep_nodes={keep_nodes:?}, tree_len={}",
                open.tree_len
            )));
        }
        let contiguous =
            is_contiguous_prefix && keep_nodes.iter().enumerate().all(|(idx, &row)| row == idx);
        let keep_u32: Vec<u32> = keep_nodes.iter().map(|&n| n as u32).collect();

        // 2..5. Compact KV/recorded tokens -> commit_cycle -> batched 2-dispatch GPU ShortConv
        //       commit -> record block-boundary ShortConv snapshot (all BEFORE settle_committed!).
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
            open.tape.commit_tree(&keep_u32, contiguous, conv)?;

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
        let fused_kept = match append_res {
            Ok(fused) => {
                lane.total_verifies += 1;
                // 10. Feed emitted tokens into SAM lookup index for O(1) next-cycle sync.
                //     Do NOT feed solo tree / SAM acceptances into `dflash2_adaptive_depth`:
                //     the 1D adaptive depth estimator must train exclusively on actual 1D
                //     linear proposals and acceptances (`append_committed_taps*`).
                if lane.tree_policy.lookup_enabled
                    && !emitted_tokens.is_empty()
                    && let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx
                {
                    dctx.observe_tokens(emitted_tokens);
                }
                self.scheduled_dspark.seq_lanes.insert(seq_id, lane);
                fused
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

        // 8. Capture rolling checkpoint (4096-token boundary) BEFORE settle_committed prunes SWA!
        self.maybe_capture_decode_rolling_checkpoint_best_effort(seq_id, open.anchor_pos);

        // 9. Settle committed frontier (eval pending pool writes + prune expired SWA blocks).
        if let Some(rt) = self.paged.as_mut() {
            rt.coordinator
                .settle_committed(seq_id, u64::from(committed))
                .map_err(Error::from_reason)?;
        }

        // 12. Async overlap: leave solo continuing lane's dctx + draft_window lazy on Metal
        //     and single-stream CUDA (`scheduled_async_overlap_available()`) just like
        //     `commit_scheduled_dspark`; flush on CPU-only hosts to bound lazy graph depth.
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
        if let Some(open) = self
            .scheduled_dspark
            .seq_lanes
            .get_mut(&seq_id)
            .and_then(|lane| lane.open_tree.take())
            && let Some(rt) = self.paged.as_mut()
        {
            let _ = rt.coordinator.commit_cycle(seq_id, open.ticket, 0);
            if let Some(conv) = rt.conv_states.get_mut(&seq_id) {
                let _ = open.tape.commit_prefix(0, conv);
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
        if let Some(lane) = self.scheduled_dspark.seq_lanes.remove(&seq_id) {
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
                            if e.open.lanes_in_wave >= 2 {
                                e.lane.multi_lane_wave_verifies += 1;
                            }
                            if e.open.drafted > 0 {
                                let acc = e.keep.saturating_sub(1);
                                e.lane.adaptive_depth.observe(e.open.drafted, acc);
                                e.lane.dflash2_adaptive_depth.observe(e.open.drafted, acc);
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
        self.0.abort_scheduled_solo_verify_tree_dflash2(seq);
        self.0.scheduled_dspark.seq_lanes.remove(&seq);
        self.0.scheduled_dspark.peer_tapes.remove(&seq);
        self.0.scheduled_dspark.sync_decode_limit();
    }
}
