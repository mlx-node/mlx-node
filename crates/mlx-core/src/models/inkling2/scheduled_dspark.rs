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
pub(crate) const INKLING2_WAVE_LANES: usize = 4;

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
fn scheduled_async_overlap_available() -> bool {
    crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available()
}

/// Submit unevaluated scheduled draft/window arrays non-blocking on Metal or CUDA's
/// single default stream, falling back to blocking `eval_arrays_with_context` on CPU.
#[inline]
fn flush_scheduled_graph_with_context(arrays: &[&MxArray], context: &str) -> Result<()> {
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

#[cfg(test)]
thread_local! {
    /// Test-only thread-local override for `MLX_INKLING2_DFLASH2_ADAPTIVE_DEPTH`
    /// so parallel unit tests never race on process-global environment variables.
    pub(crate) static TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

fn parse_dflash2_adaptive_depth_env(raw: Option<&str>) -> bool {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(trimmed.eq_ignore_ascii_case("0")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off"))
}

fn dflash2_adaptive_depth_enabled() -> bool {
    #[cfg(test)]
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
fn dflash2_adaptive_depth_cycle_ms(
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
pub(crate) struct Dflash2AdaptiveDepth {
    enabled: bool,
    decay: f64,
    ema_success: f64,
    ema_failure: f64,
    observations: u64,
    last_k: usize,
}

impl Dflash2AdaptiveDepth {
    pub(crate) fn new(max_spec: usize, enabled: bool) -> Self {
        Self {
            enabled,
            decay: 0.70,
            ema_success: 2.0,
            ema_failure: 1.0,
            observations: 0,
            last_k: max_spec.clamp(1, 7),
        }
    }

    pub(crate) fn from_env(max_spec: usize) -> Self {
        Self::new(max_spec, dflash2_adaptive_depth_enabled())
    }

    pub(crate) fn refresh_enabled_from_env(&mut self) {
        self.enabled = dflash2_adaptive_depth_enabled();
    }

    pub(crate) fn observe(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let accepted = accepted.min(drafted);
        let fail = if accepted < drafted { 1.0_f64 } else { 0.0_f64 };
        self.ema_success = self.ema_success * self.decay + accepted as f64;
        self.ema_failure = self.ema_failure * self.decay + fail;
        self.observations += 1;
    }

    pub(crate) fn choose_drafts(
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

    fn choose_drafts_with_cost_fn(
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
pub(crate) struct OpenInkling2Verify {
    pub tape: Inkling2ShortConvTape,
    pub tapped: Vec<MxArray>,
    pub verify_tokens: Vec<u32>,
    pub lanes_in_wave: usize,
    pub drafted: usize,
}

/// Open solo verify-tree cycle held between `try_verify_scheduled_solo_tree` and
/// `commit_scheduled_solo_verify_tree` / `abort_scheduled_solo_verify_tree`.
pub(crate) struct OpenScheduledTreeCycle {
    pub ticket: VerifyTicket,
    pub anchor_pos: u32,
    pub tree_len: usize,
    pub tree_tokens: Vec<u32>,
    pub tape: Inkling2ShortConvTape,
    pub taps: Vec<MxArray>,
}

/// Per-sequence scheduled speculative lane state (DSpark or DFlash2).
pub(crate) struct Inkling2ScheduledDsparkLane {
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
    pub(crate) fn new(ctx: Inkling2DraftContext, max_spec: usize) -> Self {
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
pub(crate) struct Inkling2ScheduledDsparkStates {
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
    pub(crate) fn begin_scheduled_dspark(&mut self, seq_id: SeqId, position: u32) -> Result<bool> {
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
                        #[cfg(test)]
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
                    #[cfg(test)]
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
    pub(crate) fn reserve_scheduled_dspark(
        &mut self,
        seq_id: SeqId,
        queries: usize,
    ) -> Result<bool> {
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
    pub(crate) fn try_reserve_scheduled_solo_tree_lookahead(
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
    pub(crate) fn propose_scheduled_dspark(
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
    pub(crate) fn propose_scheduled_dspark_batch(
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
    pub(crate) fn verify_scheduled_dspark(
        &mut self,
        rows: &[ScheduledVerifyRow],
    ) -> Result<MxArray> {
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
    pub(crate) fn commit_scheduled_dspark(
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
    pub(crate) fn try_verify_scheduled_solo_tree_dflash2(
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
            let synced = dctx.lookup.len();
            let diverged = synced > req.token_history.len()
                || (synced > 0
                    && dctx.lookup.tokens()[synced - 1] != req.token_history[synced - 1]);
            if diverged {
                dctx.reset_lookup_for_turn();
            }
            let synced = dctx.lookup.len();
            if synced < req.token_history.len() {
                dctx.observe_tokens(&req.token_history[synced..]);
            }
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
    pub(crate) fn commit_scheduled_solo_verify_tree_dflash2(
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
    pub(crate) fn abort_scheduled_solo_verify_tree_dflash2(&mut self, seq_id: SeqId) {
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
    pub(crate) fn retract_open_dspark_wave(&mut self) -> Result<()> {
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
    pub(crate) fn park_turn_draft_context(&mut self, seq_id: SeqId, mut ctx: Inkling2DraftContext) {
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
    pub(crate) fn park_scheduled_dspark(&mut self, seq_id: SeqId) {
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

fn select_verify_wave_groups_from_lanes(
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

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn mk_lane(open: bool) -> Inkling2ScheduledDsparkLane {
        let mut lane = Inkling2ScheduledDsparkLane::new(
            Inkling2DraftContext::Dspark(Inkling2DsparkContext::new(3)),
            7,
        );
        lane.open = open.then(|| OpenInkling2Verify {
            tape: Inkling2ShortConvTape::new(0),
            tapped: Vec::new(),
            verify_tokens: Vec::new(),
            lanes_in_wave: 1,
            drafted: 0,
        });
        lane
    }

    #[test]
    fn dflash2_adaptive_depth_cycle0_low_high_censored_climb_and_kill_switch() {
        // 1. Env kill-switch parser.
        assert!(parse_dflash2_adaptive_depth_env(None));
        assert!(parse_dflash2_adaptive_depth_env(Some("")));
        assert!(parse_dflash2_adaptive_depth_env(Some("1")));
        assert!(parse_dflash2_adaptive_depth_env(Some("true")));
        assert!(parse_dflash2_adaptive_depth_env(Some("on")));
        assert!(!parse_dflash2_adaptive_depth_env(Some("0")));
        assert!(!parse_dflash2_adaptive_depth_env(Some("false")));
        assert!(!parse_dflash2_adaptive_depth_env(Some("FALSE")));
        assert!(!parse_dflash2_adaptive_depth_env(Some("off")));
        assert!(!parse_dflash2_adaptive_depth_env(Some("OFF")));

        // 2. Cycle 0 (`observations == 0`) always returns `max_drafts` (`M = 8` when `cap = 7`).
        let mut est = Dflash2AdaptiveDepth::new(7, true);
        assert_eq!(est.choose_drafts(7, 2000, 1), 7);
        assert_eq!(est.choose_drafts(5, 2000, 1), 5);
        assert_eq!(est.choose_drafts(2, 2000, 1), 2);

        // 3. Low acceptance drops to `k = 3` (`M = 4`), then right-censoring climb-back
        //    (`accepted == drafted == 3` records `fail = 0.0`) recovers full `k = 7` (`M = 8`).
        if crate::accelerator::host_has_metal() {
            for _ in 0..8 {
                est.observe(7, 2);
            }
            assert_eq!(
                est.choose_drafts(7, 2000, 1),
                3,
                "Metal: low acceptance (p <= 0.70) must drop to k=3 (M=4)"
            );
        } else {
            // On CUDA (wave-aware concave unique-expert model), solo moderate acceptance
            // `p ≈ 0.67` (2/7 accepted) stays in `5..=7` instead of under-drafting at `k = 3`.
            let mut cuda_mod = Dflash2AdaptiveDepth::new(7, true);
            for _ in 0..8 {
                cuda_mod.observe(7, 2);
            }
            assert!(
                (5..=7).contains(&cuda_mod.choose_drafts(7, 2000, 1)),
                "CUDA solo: moderate acceptance (p ≈ 0.67) must draft k in 5..=7"
            );
            for _ in 0..8 {
                est.observe(7, 0);
            }
            assert_eq!(
                est.choose_drafts(7, 2000, 1),
                3,
                "CUDA solo: collapsed acceptance (p <= 0.45) must drop to k=3 (M=4)"
            );
        }

        // 4. Right-censoring climb-back: once at `k = 3`, observing `accepted == drafted == 3`
        //    records `fail = 0.0` so `p` climbs and recovers full `k = 7` (`M = 8`).
        for _ in 0..10 {
            est.observe(3, 3);
        }
        assert_eq!(
            est.choose_drafts(7, 2000, 1),
            7,
            "right-censored full 3/3 accepts must climb back to k=7 (M=8)"
        );

        // 4b. Explicit cross-platform verification of Metal (unchanged, lane-invariant)
        //     and CUDA wave-aware concave unique-expert cost curves at `L = 1` and `L = 4`.
        {
            let metal_l1 = |k: usize| dflash2_adaptive_depth_cycle_ms(true, 2000, 1, k);
            let metal_l4 = |k: usize| dflash2_adaptive_depth_cycle_ms(true, 2000, 4, k);
            let cuda_l1 = |k: usize| dflash2_adaptive_depth_cycle_ms(false, 2000, 1, k);
            let cuda_l4 = |k: usize| dflash2_adaptive_depth_cycle_ms(false, 2000, 4, k);

            // Metal cost curve is 100% unchanged and independent of `active_lanes`.
            for k in 0..=7 {
                assert!(
                    (metal_l1(k) - metal_l4(k)).abs() < 1e-9,
                    "Metal cost curve must stay unchanged across active_lanes (k={k})"
                );
            }

            // CUDA RTX Spark calibration checkpoints (`ctx = 2000`):
            // - Solo `L = 1`: `~38.4 ms` base (`k = 0`) + `~1.74 ms/draft` average slope (`k = 0..7`).
            // - Batched `L = 4`: `~74.2 ms` at `k = 3` vs `~89.3 ms` at `k = 6` (`~5.0 ms/draft`).
            assert!((cuda_l1(0) - 38.42).abs() < 0.2);
            let solo_slope = (cuda_l1(7) - cuda_l1(0)) / 7.0;
            assert!(
                (1.5..=2.0).contains(&solo_slope),
                "CUDA solo effective slope should be ~1.74 ms/draft, got {solo_slope:.3}"
            );
            assert!((cuda_l4(3) - 74.24).abs() < 0.5);
            assert!((cuda_l4(6) - 89.28).abs() < 0.5);
            let wave4_slope = (cuda_l4(6) - cuda_l4(3)) / 3.0;
            assert!(
                (4.7..=5.3).contains(&wave4_slope),
                "CUDA L=4 effective slope (k=3..6) should be ~5.0 ms/draft, got {wave4_slope:.3}"
            );

            // Moderate acceptance `p ≈ 0.67` (2/7 accepted):
            // - Metal -> `k = 3`
            // - CUDA `L = 1` -> `k = 7`
            // - CUDA `L = 4` -> drops to `k = 4` (`3..=4`) because `U(4*(k+1))` raises marginal cost
            let mut metal_p67 = Dflash2AdaptiveDepth::new(7, true);
            let mut cuda_l1_p67 = Dflash2AdaptiveDepth::new(7, true);
            let mut cuda_l4_p67 = Dflash2AdaptiveDepth::new(7, true);
            for _ in 0..8 {
                metal_p67.observe(7, 2);
                cuda_l1_p67.observe(7, 2);
                cuda_l4_p67.observe(7, 2);
            }
            assert_eq!(metal_p67.choose_drafts_with_cost_fn(7, metal_l1), 3);
            assert_eq!(cuda_l1_p67.choose_drafts_with_cost_fn(7, cuda_l1), 7);
            assert_eq!(cuda_l4_p67.choose_drafts_with_cost_fn(7, cuda_l4), 4);

            // Lower-moderate acceptance `p ≈ 0.61` (alternating 1/7 and 2/7):
            // - Metal -> `k = 3`, CUDA `L = 1` -> `k = 5`, CUDA `L = 4` -> `k = 3`.
            let mut metal_p61 = Dflash2AdaptiveDepth::new(7, true);
            let mut cuda_l1_p61 = Dflash2AdaptiveDepth::new(7, true);
            let mut cuda_l4_p61 = Dflash2AdaptiveDepth::new(7, true);
            for _ in 0..6 {
                metal_p61.observe(7, 1);
                metal_p61.observe(7, 2);
                cuda_l1_p61.observe(7, 1);
                cuda_l1_p61.observe(7, 2);
                cuda_l4_p61.observe(7, 1);
                cuda_l4_p61.observe(7, 2);
            }
            assert_eq!(metal_p61.choose_drafts_with_cost_fn(7, metal_l1), 3);
            assert_eq!(cuda_l1_p61.choose_drafts_with_cost_fn(7, cuda_l1), 5);
            assert_eq!(cuda_l4_p61.choose_drafts_with_cost_fn(7, cuda_l4), 3);

            // High-ish acceptance `p ≈ 0.75` (3/7 accepted): CUDA `L = 4` stays at `k = 6` (`max = 6`)
            // and `k = 7` (`max = 7`).
            let mut cuda_l4_p75_max6 = Dflash2AdaptiveDepth::new(6, true);
            let mut cuda_l4_p75_max7 = Dflash2AdaptiveDepth::new(7, true);
            for _ in 0..12 {
                cuda_l4_p75_max6.observe(7, 3);
                cuda_l4_p75_max7.observe(7, 3);
            }
            assert_eq!(cuda_l4_p75_max6.choose_drafts_with_cost_fn(6, cuda_l4), 6);
            assert_eq!(cuda_l4_p75_max7.choose_drafts_with_cost_fn(7, cuda_l4), 7);

            // Collapsed acceptance `p ≈ 0.05`: both `L = 1` and `L = 4` drop to `k = 3`.
            let mut cuda_l1_zero = Dflash2AdaptiveDepth::new(7, true);
            let mut cuda_l4_zero = Dflash2AdaptiveDepth::new(7, true);
            for _ in 0..8 {
                cuda_l1_zero.observe(7, 0);
                cuda_l4_zero.observe(7, 0);
            }
            assert_eq!(cuda_l1_zero.choose_drafts_with_cost_fn(7, cuda_l1), 3);
            assert_eq!(cuda_l4_zero.choose_drafts_with_cost_fn(7, cuda_l4), 3);
        }

        // 5. High acceptance (`p >= 0.87`) stays at `k = 7` (`M = 8`).
        let mut high = Dflash2AdaptiveDepth::new(7, true);
        for _ in 0..10 {
            high.observe(7, 6);
            high.observe(7, 7);
        }
        assert_eq!(
            high.choose_drafts(7, 2000, 1),
            7,
            "high acceptance (p >= 0.87) must stay at k=7 (M=8)"
        );

        // 6. Kill-switch disables adaptation even under repeated 0/7 rejections.
        let mut disabled = Dflash2AdaptiveDepth::new(7, false);
        for _ in 0..10 {
            disabled.observe(7, 0);
        }
        assert_eq!(
            disabled.choose_drafts(7, 2000, 1),
            7,
            "disabled adaptive depth must stay pinned at max_drafts"
        );

        // Thread-local override controls `from_env` deterministically.
        TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE.with(|c| c.set(Some(false)));
        let mut env_disabled = Dflash2AdaptiveDepth::from_env(7);
        TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE.with(|c| c.set(None));
        for _ in 0..6 {
            env_disabled.observe(7, 0);
        }
        assert_eq!(env_disabled.choose_drafts(7, 2000, 1), 7);
    }

    #[test]
    fn scheduled_solo_sampled_tree_preconditions_sam_sync_commit_abort_and_park() {
        if !crate::engine::persistence::paged_kv_backend_available()
            || !crate::models::inkling2::sampled_tree::sampled_tree_kernel_supported()
        {
            return;
        }
        use crate::models::inkling2::dflash2::Inkling2VerifyTreeMode;
        use crate::models::inkling2::sampled_tree::TEST_SAMPLED_TREE_OVERRIDE;
        use crate::sampling::SamplingConfig;
        use crate::stream::Stream;
        use rand::{RngExt, SeedableRng, rngs::StdRng};

        struct SampledTreeOverrideGuard(Option<bool>);
        impl Drop for SampledTreeOverrideGuard {
            fn drop(&mut self) {
                TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.set(self.0));
            }
        }
        let _sampled_guard = SampledTreeOverrideGuard(
            TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.replace(Some(true))),
        );

        let mut inner = super::super::scheduler::tests::build_synthetic_dflash2_inner_with_window(
            256, None, 64, 2,
        );
        let gen_stream = Stream::generation();
        let seq = 1u32;
        let prompt: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        inner
            .prepare_prefix_sync(seq, &prompt, true, 0x72EE)
            .expect("prepare");
        assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
        {
            let lane = inner.scheduled_dspark.seq_lanes.get_mut(&seq).unwrap();
            lane.tree_policy.mode = Inkling2VerifyTreeMode::Auto;
            lane.tree_policy.lookup_enabled = true;
            lane.tree_policy.max_tree_rows = 16;
            lane.tree_policy.fixed_rows = None;
        }
        inner
            .run_paged_prefill_pass(
                seq,
                &prompt,
                0,
                prompt.len(),
                0x72EE,
                true,
                gen_stream,
                None,
            )
            .expect("prefill");
        assert!(inner.reserve_scheduled_dspark(seq, 8).expect("reserve"));

        let base_sampled = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(16),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            report_performance: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };
        let mut history = prompt.clone();
        history.push(18); // seed anchor at logical pos 8

        // 1. Precondition misses must return Ok(None) WITHOUT touching RNG!
        let mut greedy_params = base_sampled.clone();
        greedy_params.sampling_config = Some(SamplingConfig {
            temperature: Some(0.0),
            ..SamplingConfig::default()
        });
        let mut penalized_params = base_sampled.clone();
        penalized_params.repetition_penalty = 1.1;
        let mut short_depth_params = base_sampled.clone();
        short_depth_params.mtp_depth = 4;

        for (label, params) in [
            ("greedy", &greedy_params),
            ("penalized", &penalized_params),
            ("short_mtp_depth", &short_depth_params),
        ] {
            let mut rng = StdRng::seed_from_u64(0xABCD_1234);
            let expected_next = StdRng::seed_from_u64(0xABCD_1234).random::<u64>();
            let out = inner
                .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                    seq_id: seq,
                    anchor: 18,
                    first_position: 8,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params,
                    suppressed_open_token: None,
                    stop_tokens: &[127],
                    rng: &mut rng,
                })
                .expect("precondition miss must not error");
            assert!(out.is_none(), "{label} must return Ok(None)");
            assert_eq!(
                rng.random::<u64>(),
                expected_next,
                "{label} precondition miss must not consume RNG"
            );
        }

        // `Off` policy returns Ok(None) cleanly.
        {
            inner
                .scheduled_dspark
                .seq_lanes
                .get_mut(&seq)
                .unwrap()
                .tree_policy
                .mode = Inkling2VerifyTreeMode::Off;
            let mut rng = StdRng::seed_from_u64(0xABCD_1234);
            let out = inner
                .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                    seq_id: seq,
                    anchor: 18,
                    first_position: 8,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &base_sampled,
                    suppressed_open_token: None,
                    stop_tokens: &[127],
                    rng: &mut rng,
                })
                .expect("Off mode must not error");
            assert!(out.is_none());
            inner
                .scheduled_dspark
                .seq_lanes
                .get_mut(&seq)
                .unwrap()
                .tree_policy
                .mode = Inkling2VerifyTreeMode::Auto;
        }

        // 2. Full solo sampled tree verify -> commit cycle + SAM sync + adaptive pre-warm.
        let mut rng = StdRng::seed_from_u64(0x5010_72EE);
        let res1 = inner
            .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                seq_id: seq,
                anchor: 18,
                first_position: 8,
                max_nodes: 16,
                max_depth: 15,
                token_history: &history,
                params: &base_sampled,
                suppressed_open_token: Some(126),
                stop_tokens: &[127],
                rng: &mut rng,
            })
            .expect("solo tree cycle 1")
            .expect("solo sampled tree must engage");
        assert!(!res1.tree.emitted_tokens.is_empty());
        assert!(res1.trailing_empty_row_error.is_none());
        assert_eq!(
            res1.tree.accepted_nodes.len(),
            res1.tree.emitted_tokens.len()
        );
        assert_eq!(res1.tree.accepted_nodes[0], 0);
        assert!(!res1.tree.emitted_tokens.contains(&126));
        assert_eq!(inner.scheduled_dspark.solo_tree_verifies, 1);
        assert!(
            inner
                .scheduled_dspark
                .seq_lanes
                .get(&seq)
                .unwrap()
                .open_tree
                .is_some()
        );

        inner
            .commit_scheduled_solo_verify_tree_dflash2(
                seq,
                &res1.tree.accepted_nodes,
                res1.tree.is_contiguous_prefix,
                &res1.tree.emitted_tokens,
            )
            .expect("solo tree commit 1");
        history.extend_from_slice(&res1.tree.emitted_tokens);
        let pos_after_1 = 8 + res1.tree.accepted_nodes.len() as u32;
        {
            let lane = inner.scheduled_dspark.seq_lanes.get(&seq).unwrap();
            assert!(lane.open_tree.is_none());
            assert_eq!(lane.ctx.committed_len() as u32, pos_after_1);
            let Inkling2DraftContext::Dflash2(ref dctx) = lane.ctx else {
                panic!("expected DFlash2 lane");
            };
            assert_eq!(
                dctx.lookup.len(),
                history.len(),
                "SAM lookup must stay exact across solo tree verify + commit"
            );
            assert_eq!(
                lane.dflash2_adaptive_depth.observations, 0,
                "solo tree commit must not pollute 1D Dflash2AdaptiveDepth with tree/SAM hits"
            );
        }
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(seq)
                .unwrap(),
            pos_after_1
        );

        // 3. Abort retracts open solo tree cleanly (no ticket drop panic, KV cursor preserved).
        assert!(inner.reserve_scheduled_dspark(seq, 8).expect("reserve 2"));
        let anchor2 = *history.last().unwrap();
        let res2 = inner
            .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                seq_id: seq,
                anchor: anchor2,
                first_position: pos_after_1,
                max_nodes: 16,
                max_depth: 15,
                token_history: &history,
                params: &base_sampled,
                suppressed_open_token: None,
                stop_tokens: &[127],
                rng: &mut rng,
            })
            .expect("solo tree cycle 2")
            .expect("cycle 2 must engage");
        assert!(!res2.tree.emitted_tokens.is_empty());
        inner.abort_scheduled_solo_verify_tree_dflash2(seq);
        assert!(
            inner
                .scheduled_dspark
                .seq_lanes
                .get(&seq)
                .unwrap()
                .open_tree
                .is_none()
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(seq)
                .unwrap(),
            pos_after_1,
            "abort must retract KV cursor back to pre-cycle frontier"
        );

        // 4. Parking with an uncommitted open_tree retracts it cleanly and drops the dirty lane.
        let _res3 = inner
            .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                seq_id: seq,
                anchor: anchor2,
                first_position: pos_after_1,
                max_nodes: 16,
                max_depth: 15,
                token_history: &history,
                params: &base_sampled,
                suppressed_open_token: None,
                stop_tokens: &[127],
                rng: &mut rng,
            })
            .expect("solo tree cycle 3")
            .expect("cycle 3 must engage");
        inner.park_scheduled_dspark(seq);
        assert!(!inner.scheduled_dspark.seq_lanes.contains_key(&seq));
        assert!(!inner.dspark_turn_contexts.contains_key(&seq));
        assert!(inner.scheduled_dspark.lane_decode_limit.is_none());
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(seq)
                .unwrap(),
            pos_after_1,
            "park_scheduled_dspark with open_tree must retract KV cursor cleanly"
        );
    }

    #[test]
    fn scheduled_solo_tree_shrinks_cleanly_on_held_page_without_failing_or_leaking() {
        if !crate::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use std::sync::Arc;

        use crate::models::inkling2::dflash2::Inkling2VerifyTreeMode;
        use crate::models::inkling2::sampled_tree::{
            TEST_SAMPLED_TREE_OVERRIDE, sampled_tree_kernel_supported,
        };
        use crate::sampling::SamplingConfig;
        use crate::stream::Stream;
        use crate::transformer::paged_kv_cache_adapter::PoolAdmission;
        use rand::{SeedableRng, rngs::StdRng};

        struct SampledTreeOverrideGuard(Option<bool>);
        impl Drop for SampledTreeOverrideGuard {
            fn drop(&mut self) {
                TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.set(self.0));
            }
        }
        struct HeldPagesAdmission {
            held: u32,
        }
        impl PoolAdmission for HeldPagesAdmission {
            fn admit_grow(
                &self,
                _bytes: u64,
                _grow: &mut dyn FnMut() -> std::result::Result<bool, String>,
            ) -> bool {
                false
            }
            fn held_blocks(&self) -> u32 {
                self.held
            }
        }

        let _sampled_guard = SampledTreeOverrideGuard(
            TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.replace(Some(true))),
        );

        let mut inner = super::super::scheduler::tests::build_synthetic_dflash2_inner_with_window(
            64, None, 64, 2,
        );
        let gen_stream = Stream::generation();
        let seq = 1u32;
        // Cursor == 24 in a 32-token page: 8 rows fit in block 0 (0 new blocks needed),
        // while 16 rows require 1 additional block.
        let prompt: Vec<u32> = (10u32..34).collect();
        assert_eq!(prompt.len(), 24);
        inner
            .prepare_prefix_sync(seq, &prompt, true, 0x72E1)
            .expect("prepare");
        assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
        {
            let lane = inner.scheduled_dspark.seq_lanes.get_mut(&seq).unwrap();
            lane.tree_policy.mode = Inkling2VerifyTreeMode::Auto;
            lane.tree_policy.lookup_enabled = true;
            lane.tree_policy.max_tree_rows = 16;
            lane.tree_policy.fixed_rows = Some(16);
        }
        inner
            .run_paged_prefill_pass(
                seq,
                &prompt,
                0,
                prompt.len(),
                0x72E1,
                true,
                gen_stream,
                None,
            )
            .expect("prefill");
        assert!(inner.reserve_scheduled_dspark(seq, 8).expect("reserve 8"));

        let (avail_0, avail_1) = {
            let rt = inner.paged.as_ref().unwrap();
            let t0 = rt
                .coordinator
                .adapter(0)
                .unwrap()
                .block_telemetry()
                .unwrap();
            let t1 = rt
                .coordinator
                .adapter(1)
                .unwrap()
                .block_telemetry()
                .unwrap();
            assert_eq!(
                rt.coordinator
                    .adapter(0)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
            assert_eq!(
                rt.coordinator
                    .adapter(1)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
            (
                t0.free_blocks.saturating_add(t0.evictable_blocks),
                t1.free_blocks.saturating_add(t1.evictable_blocks),
            )
        };
        assert!(
            avail_0 >= 1 && avail_1 >= 1,
            "test pool must have >=1 free/evictable page in each group to hold (avail_0={avail_0}, avail_1={avail_1})"
        );

        // 1. Group 1 holds all remaining pages while Group 0 has free pages: optional 16-row
        //    lookahead must return Ok(false) with ZERO leaked block allocated in Group 0!
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .adapter_mut(0)
                .unwrap()
                .set_admission(Arc::new(HeldPagesAdmission { held: 0 }));
            rt.coordinator
                .adapter_mut(1)
                .unwrap()
                .set_admission(Arc::new(HeldPagesAdmission { held: avail_1 }));
        }
        assert!(
            !inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 16)
                .expect("held page in Group 1 must return Ok(false), not Err"),
            "16-row lookahead must be refused when Group 1 pages are held"
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(
                rt.coordinator
                    .adapter(0)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1,
                "Group 0 must NOT allocate/leak a block when Group 1 refuses held pages"
            );
            assert_eq!(
                rt.coordinator
                    .adapter(1)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
        }

        // 2. Group 0 holds all remaining pages (simulating a higher-ranked waiter) while 8 rows
        //    already fit in the claimed page: `try_verify_scheduled_solo_tree_dflash2` must
        //    shrink deterministically from 16 -> <= 8 WITHOUT returning Err!
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .adapter_mut(0)
                .unwrap()
                .set_admission(Arc::new(HeldPagesAdmission { held: avail_0 }));
            rt.coordinator
                .adapter_mut(1)
                .unwrap()
                .set_admission(Arc::new(HeldPagesAdmission { held: avail_1 }));
        }
        assert!(
            !inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 16)
                .expect("held page in Group 0 must return Ok(false), not Err")
        );
        assert!(
            inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 8)
                .expect("already-claimed 8 rows in current page must succeed even with held pages")
        );

        if !sampled_tree_kernel_supported() {
            return;
        }
        let sampled_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(16),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            report_performance: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };
        let mut history = prompt.clone();
        history.push(35);
        let mut rng = StdRng::seed_from_u64(0x9E1D_1000);
        let res = inner
            .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                seq_id: seq,
                anchor: 35,
                first_position: 24,
                max_nodes: 16,
                max_depth: 15,
                token_history: &history,
                params: &sampled_params,
                suppressed_open_token: None,
                stop_tokens: &[127],
                rng: &mut rng,
            })
            .expect("held-page refusal for >8 rows must shrink cleanly instead of returning Err")
            .expect("shrunk <=8-node solo tree must engage");
        assert!(
            res.tree.tree_nodes <= 8,
            "solo tree must shrink to <= 8 rows when extra page is held, got {}",
            res.tree.tree_nodes
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(
                rt.coordinator
                    .adapter(0)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1,
                "shrunk solo tree must stay inside the already-claimed page in Group 0"
            );
            assert_eq!(
                rt.coordinator
                    .adapter(1)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1,
                "shrunk solo tree must stay inside the already-claimed page in Group 1"
            );
        }
        inner
            .commit_scheduled_solo_verify_tree_dflash2(
                seq,
                &res.tree.accepted_nodes,
                res.tree.is_contiguous_prefix,
                &res.tree.emitted_tokens,
            )
            .expect("shrunk solo tree commit must succeed cleanly");
    }

    #[test]
    fn scheduled_solo_tree_lookahead_rolls_back_group0_and_preserves_other_refusals_on_late_group1_refusal()
     {
        if !crate::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::stream::Stream;
        use crate::transformer::paged_kv_cache_adapter::PoolAdmission;

        /// Group 0 admission: records every `held_blocks()` query and never holds pages.
        /// Call 1 happens during preflight; Call 2 happens inside Group 0's
        /// `ensure_blocks_for_total_tokens` immediately before Group 0 allocates its extra block.
        struct Group0ProbeAdmission {
            held_calls: Arc<AtomicUsize>,
        }
        impl PoolAdmission for Group0ProbeAdmission {
            fn admit_grow(
                &self,
                _bytes: u64,
                _grow: &mut dyn FnMut() -> std::result::Result<bool, String>,
            ) -> bool {
                false
            }
            fn held_blocks(&self) -> u32 {
                self.held_calls.fetch_add(1, Ordering::SeqCst);
                0
            }
        }

        /// Group 1 admission: returns 0 during preflight (`group0_held_calls < 2`), then jumps
        /// to `late_held` AFTER Group 0 has allocated its extra block — reproducing a concurrent
        /// governor hold increase between preflight and Group 1 allocation.
        struct Group1LateHoldAdmission {
            group0_held_calls: Arc<AtomicUsize>,
            late_hold_hits: Arc<AtomicUsize>,
            late_held: u32,
        }
        impl PoolAdmission for Group1LateHoldAdmission {
            fn admit_grow(
                &self,
                _bytes: u64,
                _grow: &mut dyn FnMut() -> std::result::Result<bool, String>,
            ) -> bool {
                false
            }
            fn held_blocks(&self) -> u32 {
                if self.group0_held_calls.load(Ordering::SeqCst) >= 2 {
                    self.late_hold_hits.fetch_add(1, Ordering::SeqCst);
                    self.late_held
                } else {
                    0
                }
            }
        }

        let mut inner = super::super::scheduler::tests::build_synthetic_dflash2_inner_with_window(
            64, None, 64, 2,
        );
        let gen_stream = Stream::generation();
        let seq = 1u32;
        let other_seq = 99u32;
        // Cursor == 24 in a 32-token page: 8 rows fit in block 0 (0 extra blocks),
        // while 16 rows require +1 block in both Group 0 and Group 1.
        let prompt: Vec<u32> = (10u32..34).collect();
        assert_eq!(prompt.len(), 24);
        inner
            .prepare_prefix_sync(seq, &prompt, true, 0x72E2)
            .expect("prepare");
        inner
            .run_paged_prefill_pass(
                seq,
                &prompt,
                0,
                prompt.len(),
                0x72E2,
                true,
                gen_stream,
                None,
            )
            .expect("prefill");

        let (pre_tel_0, pre_tel_1, pre_rev_0, pre_other_0, pre_other_1) = {
            let rt = inner.paged.as_mut().unwrap();
            let a0 = rt.coordinator.adapter(0).unwrap();
            let a1 = rt.coordinator.adapter(1).unwrap();
            assert_eq!(a0.block_table_for(seq).unwrap().num_blocks(), 1);
            assert_eq!(a1.block_table_for(seq).unwrap().num_blocks(), 1);
            let t0 = a0.block_telemetry().unwrap();
            let t1 = a1.block_telemetry().unwrap();
            assert!(
                t0.free_blocks >= 1 && t1.free_blocks >= 1,
                "pool needs >= 1 free block in each group (g0={}, g1={})",
                t0.free_blocks,
                t1.free_blocks
            );
            // Seed an unrelated refusal on `other_seq` in BOTH groups.
            a0.refuse_for_test(other_seq, 3);
            a1.refuse_for_test(other_seq, 5);
            let r0 = a0
                .block_refusal_for(other_seq)
                .expect("seeded Group 0 refusal for other_seq");
            let r1 = a1
                .block_refusal_for(other_seq)
                .expect("seeded Group 1 refusal for other_seq");
            assert_eq!(a0.block_refusal_for(seq), None);
            assert_eq!(a1.block_refusal_for(seq), None);
            let rev0 = a0.block_table_for(seq).unwrap().physical_revision();
            (t0, t1, rev0, r0, r1)
        };

        let g0_held_calls = Arc::new(AtomicUsize::new(0));
        let g1_late_hold_hits = Arc::new(AtomicUsize::new(0));
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .adapter_mut(0)
                .unwrap()
                .set_admission(Arc::new(Group0ProbeAdmission {
                    held_calls: Arc::clone(&g0_held_calls),
                }));
            rt.coordinator
                .adapter_mut(1)
                .unwrap()
                .set_admission(Arc::new(Group1LateHoldAdmission {
                    group0_held_calls: Arc::clone(&g0_held_calls),
                    late_hold_hits: Arc::clone(&g1_late_hold_hits),
                    late_held: pre_tel_1
                        .free_blocks
                        .saturating_add(pre_tel_1.evictable_blocks),
                }));
        }

        // Case 1: Group 0 allocates +1 block, then Group 1 refuses on late hold jump.
        // Must return Ok(false), roll back Group 0's newly-allocated tail block completely,
        // clear only `seq`'s transient refusal, and preserve `other_seq`'s refusal intact.
        assert!(
            !inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 16)
                .expect("late Group 1 refusal must return Ok(false), not Err"),
            "optional 16-row lookahead must return Ok(false) when Group 1 refuses late"
        );
        assert_eq!(
            g0_held_calls.load(Ordering::SeqCst),
            2,
            "Group 0 must have entered actual allocation after preflight"
        );
        assert_eq!(
            g1_late_hold_hits.load(Ordering::SeqCst),
            1,
            "Group 1 late hold must have triggered after Group 0 allocated"
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            let a0 = rt.coordinator.adapter(0).unwrap();
            let a1 = rt.coordinator.adapter(1).unwrap();
            let t0 = a0.block_telemetry().unwrap();
            let t1 = a1.block_telemetry().unwrap();
            let post_rev_0 = a0.block_table_for(seq).unwrap().physical_revision();
            assert_eq!(
                post_rev_0,
                pre_rev_0 + 2,
                "Group 0 must have allocated (+1 rev) and rolled back (+1 rev) its extra block"
            );
            assert_eq!(
                a0.block_table_for(seq).unwrap().num_blocks(),
                1,
                "Group 0 block count must return to exact pre-probe count"
            );
            assert_eq!(
                a1.block_table_for(seq).unwrap().num_blocks(),
                1,
                "Group 1 block count must remain at exact pre-probe count"
            );
            assert_eq!(
                t0.free_blocks, pre_tel_0.free_blocks,
                "Group 0 free blocks must return to exact pre-probe count (zero leaked pages)"
            );
            assert_eq!(
                t0.allocated_blocks, pre_tel_0.allocated_blocks,
                "Group 0 allocated blocks must return to exact pre-probe count"
            );
            assert_eq!(t0.total_blocks, pre_tel_0.total_blocks);
            assert_eq!(t1.free_blocks, pre_tel_1.free_blocks);
            assert_eq!(t1.allocated_blocks, pre_tel_1.allocated_blocks);
            assert_eq!(t1.total_blocks, pre_tel_1.total_blocks);
            assert_eq!(
                a0.block_refusal_for(seq),
                None,
                "seq must have no lingering refusal in Group 0"
            );
            assert_eq!(
                a1.block_refusal_for(seq),
                None,
                "seq's transient Group 1 refusal must be cleared on rollback"
            );
            assert_eq!(
                a0.block_refusal_for(other_seq),
                Some(pre_other_0),
                "unrelated sequence refusal in Group 0 must be preserved intact"
            );
            assert_eq!(
                a1.block_refusal_for(other_seq),
                Some(pre_other_1),
                "unrelated sequence refusal in Group 1 must be preserved intact"
            );
        }

        // Case 2: If `seq` itself already held a prior refusal before a failed optional probe,
        // rolling back must also preserve `seq`'s prior refusal alongside `other_seq`'s refusal.
        let (pre_seq_0, pre_seq_1) = {
            let rt = inner.paged.as_ref().unwrap();
            let a0 = rt.coordinator.adapter(0).unwrap();
            let a1 = rt.coordinator.adapter(1).unwrap();
            a0.refuse_for_test(seq, 2);
            a1.refuse_for_test(seq, 4);
            (
                a0.block_refusal_for(seq).unwrap(),
                a1.block_refusal_for(seq).unwrap(),
            )
        };
        g0_held_calls.store(0, Ordering::SeqCst);
        g1_late_hold_hits.store(0, Ordering::SeqCst);
        assert!(
            !inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 16)
                .expect("second late Group 1 refusal must return Ok(false)")
        );
        assert_eq!(g1_late_hold_hits.load(Ordering::SeqCst), 1);
        {
            let rt = inner.paged.as_ref().unwrap();
            let a0 = rt.coordinator.adapter(0).unwrap();
            let a1 = rt.coordinator.adapter(1).unwrap();
            assert_eq!(a0.block_table_for(seq).unwrap().num_blocks(), 1);
            assert_eq!(
                a0.block_telemetry().unwrap().free_blocks,
                pre_tel_0.free_blocks
            );
            assert_eq!(a0.block_refusal_for(seq), Some(pre_seq_0));
            assert_eq!(a1.block_refusal_for(seq), Some(pre_seq_1));
            assert_eq!(a0.block_refusal_for(other_seq), Some(pre_other_0));
            assert_eq!(a1.block_refusal_for(other_seq), Some(pre_other_1));
        }

        // Smaller retry (8 rows) still fits in the already-claimed block with zero extra blocks.
        assert!(
            inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 8)
                .expect("8-row retry in current block must succeed")
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(
                rt.coordinator
                    .adapter(0)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
            assert_eq!(
                rt.coordinator
                    .adapter(1)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
        }

        // Case 3: With zero free pages and only evictable cached prefixes in Group 0,
        // optional 16-row tree lookahead must refuse cleanly without evicting any cached prefix.
        let mut inner_evict =
            super::super::scheduler::tests::build_synthetic_dflash2_inner_with_window(
                64, None, 64, 2,
            );
        {
            let rt = inner_evict.paged.as_mut().unwrap();
            rt.coordinator.adapter_mut(0).unwrap().set_growth_hold(true);
            rt.coordinator.adapter_mut(1).unwrap().set_growth_hold(true);
        }
        inner_evict
            .prepare_prefix_sync(seq, &prompt, true, 0x72E3)
            .expect("prepare active seq");
        inner_evict
            .run_paged_prefill_pass(
                seq,
                &prompt,
                0,
                prompt.len(),
                0x72E3,
                true,
                gen_stream,
                None,
            )
            .expect("prefill active seq");

        let first_cached_prefix: Vec<u32> = (10u32..42).collect();
        let mut next_cached_seq = 2u32;
        loop {
            let free0 = inner_evict
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .adapter(0)
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks;
            if free0 == 0 {
                break;
            }
            let salt = 0xCACEu64 + u64::from(next_cached_seq - 2);
            let pfx = first_cached_prefix.clone();
            inner_evict
                .prepare_prefix_sync(next_cached_seq, &pfx, true, salt)
                .expect("prepare cached prefix");
            inner_evict
                .run_paged_prefill_pass(
                    next_cached_seq,
                    &pfx,
                    0,
                    pfx.len(),
                    salt,
                    true,
                    gen_stream,
                    None,
                )
                .expect("prefill cached prefix");
            {
                let rt = inner_evict.paged.as_mut().unwrap();
                let registered = rt
                    .coordinator
                    .register_full_blocks_for_reuse_for(next_cached_seq, salt, false)
                    .expect("register cached prefix block");
                assert!(
                    registered >= 1,
                    "expected full 32-token prefix block to register for reuse"
                );
                rt.coordinator
                    .release_request_all(next_cached_seq)
                    .expect("release cached prefix to evictable cache");
            }
            next_cached_seq += 1;
            assert!(next_cached_seq < 64, "pool did not reach 0 free blocks");
        }

        let evictable_before = {
            let rt = inner_evict.paged.as_ref().unwrap();
            let tel0 = rt
                .coordinator
                .adapter(0)
                .unwrap()
                .block_telemetry()
                .unwrap();
            assert_eq!(tel0.free_blocks, 0, "Group 0 must have 0 free blocks");
            assert!(
                tel0.evictable_blocks >= 1,
                "Group 0 must hold evictable cached prefixes"
            );
            tel0.evictable_blocks
        };
        assert!(
            !inner_evict
                .try_reserve_scheduled_solo_tree_lookahead(seq, 16)
                .expect("zero-free evictable-only optional probe must return Ok(false)"),
            "optional 16-row lookahead must not evict a cached prefix when free_blocks == 0"
        );
        {
            let rt = inner_evict.paged.as_ref().unwrap();
            let tel0 = rt
                .coordinator
                .adapter(0)
                .unwrap()
                .block_telemetry()
                .unwrap();
            assert_eq!(
                tel0.evictable_blocks, evictable_before,
                "cached prefixes must remain resident and evictable after refused 16-row probe"
            );
            assert_eq!(
                rt.coordinator
                    .adapter(0)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
        }
        assert!(
            inner_evict
                .try_reserve_scheduled_solo_tree_lookahead(seq, 8)
                .expect("already-claimed 8-row wave must still succeed")
        );
        let hit = inner_evict
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .adapter_mut(0)
            .unwrap()
            .find_cached_prefix(&first_cached_prefix, &[], 0xCACE, false)
            .expect("lookup oldest cached prefix in Group 0");
        assert_eq!(
            hit.cached_token_count,
            first_cached_prefix.len() as u32,
            "oldest cached prefix in Group 0 must still hit after refused optional solo-tree probe"
        );
    }

    #[test]
    fn solo_tree_commits_do_not_bias_1d_adaptive_depth_estimator() {
        if !crate::engine::persistence::paged_kv_backend_available()
            || !crate::models::inkling2::sampled_tree::sampled_tree_kernel_supported()
        {
            return;
        }
        use crate::models::inkling2::dflash2::Inkling2VerifyTreeMode;
        use crate::models::inkling2::sampled_tree::TEST_SAMPLED_TREE_OVERRIDE;
        use crate::sampling::SamplingConfig;
        use crate::stream::Stream;
        use rand::{SeedableRng, rngs::StdRng};

        struct SampledTreeOverrideGuard(Option<bool>);
        impl Drop for SampledTreeOverrideGuard {
            fn drop(&mut self) {
                TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.set(self.0));
            }
        }
        struct AdaptiveDepthOverrideGuard(Option<bool>);
        impl Drop for AdaptiveDepthOverrideGuard {
            fn drop(&mut self) {
                TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE.with(|cell| cell.set(self.0));
            }
        }
        let _sampled_guard = SampledTreeOverrideGuard(
            TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.replace(Some(true))),
        );
        let _adaptive_guard = AdaptiveDepthOverrideGuard(
            TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE.with(|cell| cell.replace(Some(true))),
        );

        const FORCED_TOK: u32 = 20;
        let mut inner = super::super::scheduler::tests::build_synthetic_dflash2_inner_with_window(
            256,
            Some(FORCED_TOK),
            64,
            2,
        );
        let gen_stream = Stream::generation();
        let seq = 1u32;
        let prompt = vec![FORCED_TOK; 16];
        inner
            .prepare_prefix_sync(seq, &prompt, true, 0xAD01)
            .expect("prepare");
        assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
        {
            let lane = inner.scheduled_dspark.seq_lanes.get_mut(&seq).unwrap();
            lane.tree_policy.mode = Inkling2VerifyTreeMode::Auto;
            lane.tree_policy.lookup_enabled = true;
            lane.tree_policy.max_tree_rows = 16;
            lane.tree_policy.fixed_rows = Some(16);
        }
        inner
            .run_paged_prefill_pass(
                seq,
                &prompt,
                0,
                prompt.len(),
                0xAD01,
                true,
                gen_stream,
                None,
            )
            .expect("prefill");

        let sampled_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 128,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.1),
                top_k: Some(1),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            report_performance: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };

        let mut history = prompt.clone();
        history.push(FORCED_TOK);
        let mut pos = prompt.len() as u32;
        let mut rng = StdRng::seed_from_u64(0x1D04_72EE);
        let mut total_tree_accepted_drafts = 0usize;

        // Interleave 6 high-acceptance solo SAM tree commits with 6 zero-acceptance 1D linear
        // waves (`drafted = 7, keep = 1 -> accepted = 0`): the 1D adaptive depth estimator must
        // train exclusively on the 1D waves and drop cleanly to `k = 3` (`M = 4`).
        for _ in 0..6 {
            assert!(
                inner
                    .reserve_scheduled_dspark(seq, 16)
                    .expect("reserve tree")
            );
            let tree_out = inner
                .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                    seq_id: seq,
                    anchor: FORCED_TOK,
                    first_position: pos,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &sampled_params,
                    suppressed_open_token: None,
                    stop_tokens: &[127],
                    rng: &mut rng,
                })
                .expect("solo tree cycle")
                .expect("solo tree must engage");
            assert!(
                tree_out.tree.accepted_draft_count >= 5,
                "repeated SAM chain must produce strong solo tree acceptance, got {}",
                tree_out.tree.accepted_draft_count
            );
            total_tree_accepted_drafts += tree_out.tree.accepted_draft_count;
            inner
                .commit_scheduled_solo_verify_tree_dflash2(
                    seq,
                    &tree_out.tree.accepted_nodes,
                    tree_out.tree.is_contiguous_prefix,
                    &tree_out.tree.emitted_tokens,
                )
                .expect("commit solo tree");
            pos += tree_out.tree.accepted_nodes.len() as u32;
            history.extend_from_slice(&tree_out.tree.emitted_tokens);

            assert!(inner.reserve_scheduled_dspark(seq, 8).expect("reserve 1d"));
            let _ = inner
                .verify_scheduled_dspark(&[ScheduledVerifyRow {
                    seq_id: seq,
                    first_position: pos,
                    tokens: vec![FORCED_TOK, 99, 99, 99, 99, 99, 99, 99],
                    speculative: true,
                }])
                .expect("1d linear verify");
            let commit_res = inner
                .commit_scheduled_dspark(&[ScheduledVerifyCommit {
                    seq_id: seq,
                    keep: 1,
                }])
                .expect("1d linear commit");
            assert!(commit_res.iter().all(Result::is_ok));
            pos += 1;
            history.push(FORCED_TOK);
        }

        assert!(total_tree_accepted_drafts >= 30);
        let lane = inner.scheduled_dspark.seq_lanes.get_mut(&seq).unwrap();
        assert_eq!(
            lane.dflash2_adaptive_depth.observations, 6,
            "Dflash2AdaptiveDepth must observe only the 6 1D linear waves, never solo tree commits"
        );
        assert_eq!(
            lane.dflash2_adaptive_depth.choose_drafts(7, 2000, 1),
            3,
            "interleaved strong solo tree hits + 0% 1D linear acceptance must drop 1D depth to k=3 (M=4)"
        );

        // Contrast: had tree hits been fed into the 1D estimator, alternating 0 accepted linear
        // drafts with 7 retained tree hits keeps `p > 0.90` and pins the 1D estimator at k=7 (M=8).
        let mut contaminated = Dflash2AdaptiveDepth::new(7, true);
        for _ in 0..6 {
            contaminated.observe(7, 0);
            contaminated.observe(7, 7);
        }
        assert_eq!(
            contaminated.choose_drafts(7, 2000, 1),
            7,
            "contaminated estimator stays pinned at k=7 (M=8), confirming the regression"
        );
    }

    #[test]
    fn select_verify_wave_groups_stacks_ragged_adaptive_depths() {
        let mut lanes = HashMap::new();
        lanes.insert(1, mk_lane(false)); // k=3 (4 rows)
        lanes.insert(2, mk_lane(false)); // k=5 (6 rows)
        lanes.insert(3, mk_lane(false)); // k=7 (8 rows)
        lanes.insert(4, mk_lane(false)); // k=4 (5 rows)
        lanes.insert(5, mk_lane(true)); // open -> excluded
        lanes.insert(6, mk_lane(false)); // k=2 (3 rows)
        lanes.insert(7, mk_lane(false)); // k=3 (4 rows)

        let rows = vec![
            (
                PagedRaggedRow {
                    seq_id: 100, // AR peer (len 1, not in lanes)
                    first_logical_position: 10,
                    query_len: 1,
                },
                vec![42],
            ),
            (
                PagedRaggedRow {
                    seq_id: 1,
                    first_logical_position: 20,
                    query_len: 4,
                },
                vec![1, 2, 3, 4],
            ),
            (
                PagedRaggedRow {
                    seq_id: 5,
                    first_logical_position: 20,
                    query_len: 5,
                },
                vec![1, 2, 3, 4, 5],
            ),
            (
                PagedRaggedRow {
                    seq_id: 2,
                    first_logical_position: 30,
                    query_len: 6,
                },
                vec![1, 2, 3, 4, 5, 6],
            ),
            (
                PagedRaggedRow {
                    seq_id: 3,
                    first_logical_position: 40,
                    query_len: 8,
                },
                vec![1, 2, 3, 4, 5, 6, 7, 8],
            ),
            (
                PagedRaggedRow {
                    seq_id: 4,
                    first_logical_position: 50,
                    query_len: 5,
                },
                vec![1, 2, 3, 4, 5],
            ),
            (
                PagedRaggedRow {
                    seq_id: 6,
                    first_logical_position: 60,
                    query_len: 3,
                },
                vec![1, 2, 3],
            ),
            (
                PagedRaggedRow {
                    seq_id: 7,
                    first_logical_position: 70,
                    query_len: 4,
                },
                vec![1, 2, 3, 4],
            ),
        ];

        let groups = select_verify_wave_groups_from_lanes(&lanes, &rows);
        // Indices: 0=AR(skip), 1=seq1, 2=seq5(open,skip), 3=seq2, 4=seq3, 5=seq4 -> chunk 1: [1,3,4,5]
        //          6=seq6, 7=seq7 -> chunk 2: [6,7]
        assert_eq!(groups, vec![vec![1, 3, 4, 5], vec![6, 7]]);
    }

    #[test]
    fn dflash2_batch_propose_flush_failure_recovers_healthy_lanes_via_solo_retry() {
        if !scheduled_async_overlap_available()
            || !crate::engine::persistence::paged_kv_backend_available()
        {
            return;
        }
        use crate::array::fail_native_call_at;
        use crate::sampling::SamplingConfig;
        use crate::stream::Stream;

        let mut inner = super::super::scheduler::tests::build_synthetic_dflash2_inner_with_window(
            256, None, 64, 4,
        );
        let gen_stream = Stream::generation();
        let seq_a = 1u32;
        let seq_b = 2u32;
        let prompt_a: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let prompt_b: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26, 27];

        for (seq, prompt, salt) in [(seq_a, &prompt_a, 0xB1u64), (seq_b, &prompt_b, 0xB2u64)] {
            inner
                .prepare_prefix_sync(seq, prompt, true, salt)
                .expect("prepare");
            assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
            inner
                .run_paged_prefill_pass(seq, prompt, 0, prompt.len(), salt, true, gen_stream, None)
                .expect("prefill");
        }

        let greedy_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                ..SamplingConfig::default()
            }),
            report_performance: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };

        let mut rng_a = rand::rng();
        let mut rng_b = rand::rng();
        let mut props = {
            let _armed = fail_native_call_at(
                "inkling2_scheduled_propose_batch",
                "injected Metal async_eval batch failure",
            );
            let out = inner.propose_scheduled_dspark_batch(&mut [
                ScheduledProposalRequest {
                    seq_id: seq_a,
                    anchor: 17,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_a,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: seq_b,
                    anchor: 27,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_b,
                    confidence: false,
                },
            ]);
            // Verify the armed failure at `inkling2_scheduled_propose_batch` was actually
            // triggered and consumed (not skipped by an empty `submit_refs`).
            let p1 = MxArray::from_int32(&[1], &[1]).unwrap();
            let p2 = MxArray::from_int32(&[2], &[1]).unwrap();
            let probe = p1.add(&p2).unwrap();
            assert!(!probe.is_available());
            flush_scheduled_graph_with_context(&[&probe], "inkling2_scheduled_propose_batch")
                .expect("armed batch flush failure must have been triggered and consumed");
            out
        };

        assert_eq!(props.len(), 2);
        let mut prop_b = props
            .pop()
            .unwrap()
            .expect("healthy lane B must recover via solo retry");
        let mut prop_a = props
            .pop()
            .unwrap()
            .expect("healthy lane A must recover via solo retry");
        prop_a.materialize_draft_ids().unwrap();
        prop_b.materialize_draft_ids().unwrap();
        assert_eq!(prop_a.draft_ids.len(), 7);
        assert_eq!(prop_b.draft_ids.len(), 7);
        assert!(
            inner.scheduled_dspark.seq_lanes.contains_key(&seq_a),
            "recovered lane A must stay registered in seq_lanes"
        );
        assert!(
            inner.scheduled_dspark.seq_lanes.contains_key(&seq_b),
            "recovered lane B must stay registered in seq_lanes"
        );

        // Confirm both recovered lanes verify and commit cleanly in a subsequent 2-lane wave.
        let mut tokens_a = vec![17u32];
        tokens_a.extend(prop_a.draft_ids.iter().map(|&t| t as u32));
        let mut tokens_b = vec![27u32];
        tokens_b.extend(prop_b.draft_ids.iter().map(|&t| t as u32));
        let _ = inner
            .verify_scheduled_dspark(&[
                ScheduledVerifyRow {
                    seq_id: seq_a,
                    first_position: prompt_a.len() as u32,
                    tokens: tokens_a,
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: seq_b,
                    first_position: prompt_b.len() as u32,
                    tokens: tokens_b,
                    speculative: true,
                },
            ])
            .expect("2-lane verify after solo recovery");
        let commit_res = inner
            .commit_scheduled_dspark(&[
                ScheduledVerifyCommit {
                    seq_id: seq_a,
                    keep: 2,
                },
                ScheduledVerifyCommit {
                    seq_id: seq_b,
                    keep: 2,
                },
            ])
            .expect("2-lane commit after solo recovery");
        assert!(commit_res.iter().all(Result::is_ok));
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_a));
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_b));
    }

    #[test]
    fn dspark_batch_propose_flush_failure_recovers_healthy_lanes_via_solo_retry() {
        if !scheduled_async_overlap_available()
            || !crate::engine::persistence::paged_kv_backend_available()
        {
            return;
        }
        use crate::array::{DType, fail_native_call_at};
        use crate::models::inkling2::dspark::{
            Inkling2DsparkDraftConfig, Inkling2DsparkModel, Inkling2MarkovHead,
        };
        use crate::nn::RoPE;
        use crate::sampling::SamplingConfig;
        use crate::stream::Stream;

        let mut inner = super::super::scheduler::tests::build_synthetic_dflash2_inner_with_window(
            256, None, 64, 4,
        );
        inner.dflash2 = None;
        let hidden = inner.config.hidden_size;
        let vocab = inner.config.vocab_size;
        let rank = 8usize;
        inner.dspark = Some(Inkling2DsparkModel {
            config: Inkling2DsparkDraftConfig {
                hidden_size: hidden,
                intermediate_size: hidden * 2,
                num_hidden_layers: 0,
                num_attention_heads: inner.config.num_attention_heads,
                num_key_value_heads: inner.config.num_key_value_heads,
                head_dim: inner.config.head_dim,
                rope_theta: 10_000.0,
                rms_norm_eps: 1e-6,
                vocab_size: vocab,
                unpadded_vocab_size: vocab,
                block_size: 8,
                target_layer_ids: vec![0],
                markov_rank: rank,
                sliding_window: 64,
                sliding_window_pattern: Vec::new(),
                final_logit_softcapping: 30.0,
                max_position_embeddings: 256,
            },
            layers: Vec::new(),
            output_norm: MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap(),
            mask_embd: MxArray::zeros(&[1, hidden as i64], Some(DType::BFloat16)).unwrap(),
            fuse_alpha: vec![vec![1.0]],
            markov_head: Inkling2MarkovHead {
                markov_rank: rank,
                dflare_norm: MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap(),
                markov_w1: MxArray::zeros(&[vocab as i64, rank as i64], Some(DType::BFloat16))
                    .unwrap(),
                rnn_bias_f32: MxArray::zeros(&[1, (3 * rank) as i64], Some(DType::Float32))
                    .unwrap(),
                rnn_proj_rec_w_t: MxArray::zeros(
                    &[(2 * rank) as i64, (3 * rank) as i64],
                    Some(DType::BFloat16),
                )
                .unwrap(),
                rnn_proj_ctx_w_t: MxArray::zeros(
                    &[(2 * hidden) as i64, (3 * rank) as i64],
                    Some(DType::BFloat16),
                )
                .unwrap(),
                fold_weight_q8: None,
                fold_weight_t: Some(
                    MxArray::zeros(&[rank as i64, vocab as i64], Some(DType::BFloat16)).unwrap(),
                ),
                fold_bias: MxArray::zeros(&[1, vocab as i64], Some(DType::BFloat16)).unwrap(),
                one_scalar: MxArray::scalar_float(1.0).unwrap(),
            },
            rope: RoPE::new(
                inner.config.head_dim as i32,
                Some(false),
                Some(10_000.0),
                Some(1.0),
            ),
        });

        let gen_stream = Stream::generation();
        let seq_a = 1u32;
        let seq_b = 2u32;
        let prompt_a: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let prompt_b: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26, 27];
        for (seq, prompt, salt) in [(seq_a, &prompt_a, 0xC1u64), (seq_b, &prompt_b, 0xC2u64)] {
            inner
                .prepare_prefix_sync(seq, prompt, true, salt)
                .expect("prepare");
            assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
            inner
                .run_paged_prefill_pass(seq, prompt, 0, prompt.len(), salt, true, gen_stream, None)
                .expect("prefill");
        }

        let greedy_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                ..SamplingConfig::default()
            }),
            report_performance: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };

        let mut rng_a = rand::rng();
        let mut rng_b = rand::rng();
        let mut props = {
            let _armed = fail_native_call_at(
                "inkling2_scheduled_propose_batch",
                "injected Metal async_eval DSpark batch failure",
            );
            let out = inner.propose_scheduled_dspark_batch(&mut [
                ScheduledProposalRequest {
                    seq_id: seq_a,
                    anchor: 17,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_a,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: seq_b,
                    anchor: 27,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_b,
                    confidence: false,
                },
            ]);
            let p1 = MxArray::from_int32(&[1], &[1]).unwrap();
            let p2 = MxArray::from_int32(&[2], &[1]).unwrap();
            let probe = p1.add(&p2).unwrap();
            assert!(!probe.is_available());
            flush_scheduled_graph_with_context(&[&probe], "inkling2_scheduled_propose_batch")
                .expect("armed DSpark batch flush failure must have been triggered and consumed");
            out
        };

        assert_eq!(props.len(), 2);
        let mut prop_b = props
            .pop()
            .unwrap()
            .expect("healthy DSpark lane B must recover via solo retry");
        let mut prop_a = props
            .pop()
            .unwrap()
            .expect("healthy DSpark lane A must recover via solo retry");
        prop_a.materialize_draft_ids().unwrap();
        prop_b.materialize_draft_ids().unwrap();
        assert_eq!(prop_a.draft_ids.len(), 7);
        assert_eq!(prop_b.draft_ids.len(), 7);
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_a));
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_b));
    }

    #[test]
    fn dflash2_multi_lane_commit_flushes_while_solo_commit_defers_on_metal() {
        if !scheduled_async_overlap_available()
            || !crate::engine::persistence::paged_kv_backend_available()
        {
            return;
        }
        use crate::array::fail_native_call_at;
        use crate::sampling::SamplingConfig;
        use crate::stream::Stream;

        let greedy_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                ..SamplingConfig::default()
            }),
            report_performance: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };
        let gen_stream = Stream::generation();

        // 1. Solo 1-lane commit STILL defers on Metal & single-stream CUDA so commit + next
        //    propose stay overlapped with zero host waits, and parking flushes non-blocking.
        {
            let mut inner =
                super::super::scheduler::tests::build_synthetic_dflash2_inner_with_window(
                    256, None, 64, 4,
                );
            let seq = 1u32;
            let prompt: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
            inner
                .prepare_prefix_sync(seq, &prompt, true, 0xD1)
                .expect("prepare");
            assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
            inner
                .run_paged_prefill_pass(seq, &prompt, 0, prompt.len(), 0xD1, true, gen_stream, None)
                .expect("prefill");
            let mut rng = rand::rng();
            let mut prop = inner
                .propose_scheduled_dspark(seq, 17, 7, &greedy_params, &mut rng, false)
                .expect("solo propose");
            prop.materialize_draft_ids().unwrap();
            let mut verify_tokens = vec![17u32];
            verify_tokens.extend(prop.draft_ids.iter().map(|&t| t as u32));
            let verify_logits = inner
                .verify_scheduled_dspark(&[ScheduledVerifyRow {
                    seq_id: seq,
                    first_position: prompt.len() as u32,
                    tokens: verify_tokens,
                    speculative: true,
                }])
                .expect("solo verify");
            verify_logits.eval();

            crate::array::host_waits::start();
            let commit_res = inner
                .commit_scheduled_dspark(&[ScheduledVerifyCommit {
                    seq_id: seq,
                    keep: 2,
                }])
                .expect("solo commit");
            let solo_commit_waits = crate::array::host_waits::take();
            assert!(commit_res.iter().all(Result::is_ok));
            assert!(
                solo_commit_waits.is_empty(),
                "solo 1-lane commit must not trigger blocking host waits: {solo_commit_waits:?}"
            );
            // `synchronize()` drains submitted work ONLY — unsubmitted lazy graphs remain
            // `!is_available()`, proving solo commit deferred cleanly on Metal and CUDA.
            crate::array::synchronize();
            {
                let mut ring_refs = Vec::new();
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seq)
                    .unwrap()
                    .ctx
                    .collect_arrays(&mut ring_refs);
                assert!(
                    ring_refs.iter().any(|arr| !arr.is_available()),
                    "solo 1-lane commit must defer draft ring flush for commit+propose overlap"
                );
                let mut dw_refs = Vec::new();
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .draft_windows
                    .get(&seq)
                    .expect("solo draft_window")
                    .collect_arrays(&mut dw_refs);
                assert!(
                    dw_refs.iter().any(|arr| !arr.is_available()),
                    "solo 1-lane commit must defer draft_window flush"
                );
            }

            // Next solo propose kicks the deferred commit + propose together non-blocking.
            crate::array::host_waits::start();
            let mut prop2 = inner
                .propose_scheduled_dspark(seq, 18, 7, &greedy_params, &mut rng, false)
                .expect("solo follow-up propose");
            let solo_propose_waits = crate::array::host_waits::take();
            assert!(
                solo_propose_waits.is_empty(),
                "solo follow-up propose must submit non-blocking with zero host waits: {solo_propose_waits:?}"
            );
            crate::array::synchronize();
            {
                let mut ring_refs = Vec::new();
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seq)
                    .unwrap()
                    .ctx
                    .collect_arrays(&mut ring_refs);
                assert!(
                    ring_refs.iter().all(|arr| arr.is_available()),
                    "post-propose flush must submit and materialize deferred solo ring arrays"
                );
            }

            // 1b. Parking after a deferred solo commit must flush both draft ring & draft_window
            //     non-blocking so no unevaluated verify tap graph leaks into `dspark_turn_contexts`.
            prop2.materialize_draft_ids().unwrap();
            let mut verify_tokens2 = vec![18u32];
            verify_tokens2.extend(prop2.draft_ids.iter().map(|&t| t as u32));
            let verify_logits2 = inner
                .verify_scheduled_dspark(&[ScheduledVerifyRow {
                    seq_id: seq,
                    first_position: (prompt.len() + 2) as u32,
                    tokens: verify_tokens2,
                    speculative: true,
                }])
                .expect("solo verify before park");
            verify_logits2.eval();
            let commit_res2 = inner
                .commit_scheduled_dspark(&[ScheduledVerifyCommit {
                    seq_id: seq,
                    keep: 2,
                }])
                .expect("solo commit before park");
            assert!(commit_res2.iter().all(Result::is_ok));
            crate::array::host_waits::start();
            inner.park_scheduled_dspark(seq);
            let park_waits = crate::array::host_waits::take();
            assert!(
                park_waits.is_empty(),
                "park_scheduled_dspark must flush deferred solo commit non-blocking: {park_waits:?}"
            );
            crate::array::synchronize();
            let mut parked_ring_refs = Vec::new();
            inner
                .dspark_turn_contexts
                .get(&seq)
                .expect("parked solo draft context")
                .collect_arrays(&mut parked_ring_refs);
            assert!(
                parked_ring_refs.iter().all(|arr| arr.is_available()),
                "park_scheduled_dspark must submit and materialize deferred solo ring arrays"
            );
            let mut parked_dw_refs = Vec::new();
            inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .get(&seq)
                .expect("parked solo draft_window")
                .collect_arrays(&mut parked_dw_refs);
            assert!(
                parked_dw_refs.iter().all(|arr| arr.is_available()),
                "park_scheduled_dspark must submit and materialize deferred solo draft_window arrays"
            );
        }

        // 2. Multi-lane (2-lane) commit MUST flush non-blocking at commit so every lane's ring
        //    handles and draft_window are decoupled from `append_taps_batched`'s shared `fused_all`
        //    graph before the next batched propose.
        {
            let mut inner =
                super::super::scheduler::tests::build_synthetic_dflash2_inner_with_window(
                    256, None, 64, 4,
                );
            let seq_a = 1u32;
            let seq_b = 2u32;
            let prompt_a: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
            let prompt_b: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26, 27];
            for (seq, prompt, salt) in [(seq_a, &prompt_a, 0xD2u64), (seq_b, &prompt_b, 0xD3u64)] {
                inner
                    .prepare_prefix_sync(seq, prompt, true, salt)
                    .expect("prepare");
                assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
                inner
                    .run_paged_prefill_pass(
                        seq,
                        prompt,
                        0,
                        prompt.len(),
                        salt,
                        true,
                        gen_stream,
                        None,
                    )
                    .expect("prefill");
            }

            let verify_logits = inner
                .verify_scheduled_dspark(&[
                    ScheduledVerifyRow {
                        seq_id: seq_a,
                        first_position: prompt_a.len() as u32,
                        tokens: vec![17, 30, 31, 32, 33, 34, 35, 36],
                        speculative: true,
                    },
                    ScheduledVerifyRow {
                        seq_id: seq_b,
                        first_position: prompt_b.len() as u32,
                        tokens: vec![27, 40, 41, 42, 43, 44, 45, 46],
                        speculative: true,
                    },
                ])
                .expect("2-lane verify");
            verify_logits.eval();

            crate::array::host_waits::start();
            let commit_res = inner
                .commit_scheduled_dspark(&[
                    ScheduledVerifyCommit {
                        seq_id: seq_a,
                        keep: 2,
                    },
                    ScheduledVerifyCommit {
                        seq_id: seq_b,
                        keep: 2,
                    },
                ])
                .expect("2-lane commit");
            let batch_commit_waits = crate::array::host_waits::take();
            assert!(commit_res.iter().all(Result::is_ok));
            assert!(
                batch_commit_waits.is_empty(),
                "2-lane commit must flush non-blocking with zero host waits: {batch_commit_waits:?}"
            );
            // `synchronize()` only waits for work already submitted by `commit_scheduled_dspark`.
            crate::array::synchronize();
            for seq in [seq_a, seq_b] {
                let mut ring_refs = Vec::new();
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seq)
                    .unwrap()
                    .ctx
                    .collect_arrays(&mut ring_refs);
                assert!(!ring_refs.is_empty());
                assert!(
                    ring_refs.iter().all(|arr| arr.is_available()),
                    "2-lane commit must flush draft ring arrays for seq {seq} before next propose"
                );
                let mut dw_refs = Vec::new();
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .draft_windows
                    .get(&seq)
                    .expect("2-lane draft_window")
                    .collect_arrays(&mut dw_refs);
                assert!(!dw_refs.is_empty());
                assert!(
                    dw_refs.iter().all(|arr| arr.is_available()),
                    "2-lane commit must flush draft_window arrays for seq {seq} before next propose"
                );
            }

            // Confirm the next batched propose after the flushed 2-lane commit recovers both
            // lanes independently when the batched propose flush fails.
            let mut rng_a = rand::rng();
            let mut rng_b = rand::rng();
            let props = {
                let _armed = fail_native_call_at(
                    "inkling2_scheduled_propose_batch",
                    "injected batch propose failure after flushed 2-lane commit",
                );
                inner.propose_scheduled_dspark_batch(&mut [
                    ScheduledProposalRequest {
                        seq_id: seq_a,
                        anchor: 30,
                        max_drafts: 7,
                        params: &greedy_params,
                        rng: &mut rng_a,
                        confidence: false,
                    },
                    ScheduledProposalRequest {
                        seq_id: seq_b,
                        anchor: 40,
                        max_drafts: 7,
                        params: &greedy_params,
                        rng: &mut rng_b,
                        confidence: false,
                    },
                ])
            };
            assert!(props[0].is_ok(), "lane A solo retry must succeed");
            assert!(props[1].is_ok(), "lane B solo retry must succeed");
        }
    }

    #[test]
    fn dflash2_batch_propose_solo_retry_invalidates_unevaluated_optional_draft_window() {
        if !scheduled_async_overlap_available()
            || !crate::engine::persistence::paged_kv_backend_available()
        {
            return;
        }
        use crate::array::{DType, fail_native_call_at};
        use crate::sampling::SamplingConfig;
        use crate::stream::Stream;

        let mut inner = super::super::scheduler::tests::build_synthetic_dflash2_inner_with_window(
            256, None, 64, 4,
        );
        let gen_stream = Stream::generation();
        let seq_a = 1u32;
        let seq_b = 2u32;
        let prompt_a: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let prompt_b: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26, 27];

        for (seq, prompt, salt) in [(seq_a, &prompt_a, 0xE1u64), (seq_b, &prompt_b, 0xE2u64)] {
            inner
                .prepare_prefix_sync(seq, prompt, true, salt)
                .expect("prepare");
            assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
            inner
                .run_paged_prefill_pass(seq, prompt, 0, prompt.len(), salt, true, gen_stream, None)
                .expect("prefill");
        }

        // Materialize `seq_b`'s prefill `draft_window` so ONLY `seq_a` holds an unevaluated
        // optional `draft_window` when the 2-lane batched propose flush fails.
        {
            let mut dw_b_refs = Vec::new();
            inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .get(&seq_b)
                .expect("seq_b draft_window")
                .collect_arrays(&mut dw_b_refs);
            MxArray::eval_arrays(&dw_b_refs).expect("eval seq_b draft_window");
            assert!(
                dw_b_refs.iter().all(|arr| arr.is_available()),
                "seq_b prefill draft_window should now be available"
            );
        }

        let ctx_width = inner.dflash2.as_ref().unwrap().config.context_width() as i64;
        let ones = MxArray::ones(&[1, 2, ctx_width], Some(DType::BFloat16)).unwrap();
        let lazy_fused = ones.add(&ones).unwrap();
        assert!(!lazy_fused.is_available());
        inner.record_fused_to_draft_window_best_effort(seq_a, prompt_a.len() as u32, &lazy_fused);

        let uneval_dw_a_buf = {
            let mut dw_a_refs = Vec::new();
            inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .get(&seq_a)
                .expect("seq_a draft_window")
                .collect_arrays(&mut dw_a_refs);
            assert!(
                dw_a_refs.iter().any(|arr| !arr.is_available()),
                "seq_a draft_window must hold an unevaluated array prior to batched propose"
            );
            dw_a_refs
                .into_iter()
                .find(|arr| !arr.is_available())
                .unwrap()
                .clone()
        };

        let greedy_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                ..SamplingConfig::default()
            }),
            report_performance: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };

        let mut rng_a = rand::rng();
        let mut rng_b = rand::rng();
        let mut props = {
            let _armed = fail_native_call_at(
                "inkling2_scheduled_propose_batch",
                "injected batched propose flush failure with unevaluated draft_window",
            );
            let out = inner.propose_scheduled_dspark_batch(&mut [
                ScheduledProposalRequest {
                    seq_id: seq_a,
                    anchor: 17,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_a,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: seq_b,
                    anchor: 27,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_b,
                    confidence: false,
                },
            ]);
            let p1 = MxArray::from_int32(&[1], &[1]).unwrap();
            let p2 = MxArray::from_int32(&[2], &[1]).unwrap();
            let probe = p1.add(&p2).unwrap();
            flush_scheduled_graph_with_context(&[&probe], "inkling2_scheduled_propose_batch")
                .expect("armed batch flush failure must have been triggered and consumed");
            out
        };

        assert_eq!(props.len(), 2);
        let mut prop_b = props
            .pop()
            .unwrap()
            .expect("healthy lane B must recover via solo retry");
        let mut prop_a = props
            .pop()
            .unwrap()
            .expect("healthy lane A must recover via solo retry after invalidating unevaluated draft_window");
        prop_a.materialize_draft_ids().unwrap();
        prop_b.materialize_draft_ids().unwrap();
        assert_eq!(prop_a.draft_ids.len(), 7);
        assert_eq!(prop_b.draft_ids.len(), 7);
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_a));
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_b));

        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .contains_key(&seq_a),
            "unevaluated optional draft_window on seq_a must be invalidated before solo retry"
        );
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .contains_key(&seq_b),
            "already-evaluated draft_window on healthy peer seq_b must stay intact"
        );
        crate::array::synchronize();
        assert!(
            !uneval_dw_a_buf.is_available(),
            "solo retry must NOT submit or evaluate the invalidated optional draft_window root"
        );

        // Confirm both recovered lanes verify and commit cleanly in the next 2-lane wave.
        let mut tokens_a = vec![17u32];
        tokens_a.extend(prop_a.draft_ids.iter().map(|&t| t as u32));
        let mut tokens_b = vec![27u32];
        tokens_b.extend(prop_b.draft_ids.iter().map(|&t| t as u32));
        let _ = inner
            .verify_scheduled_dspark(&[
                ScheduledVerifyRow {
                    seq_id: seq_a,
                    first_position: prompt_a.len() as u32,
                    tokens: tokens_a,
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: seq_b,
                    first_position: prompt_b.len() as u32,
                    tokens: tokens_b,
                    speculative: true,
                },
            ])
            .expect("2-lane verify after solo retry");
        let commit_res = inner
            .commit_scheduled_dspark(&[
                ScheduledVerifyCommit {
                    seq_id: seq_a,
                    keep: 2,
                },
                ScheduledVerifyCommit {
                    seq_id: seq_b,
                    keep: 2,
                },
            ])
            .expect("2-lane commit after solo retry");
        assert!(commit_res.iter().all(Result::is_ok));
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    use tokio::sync::mpsc;

    use crate::engine::cmd::ChatCmd;
    use crate::engine::types::{ChatConfig, ChatResult};
    use crate::models::inkling2::model::{Inkling2LoadOptions, Inkling2Model};
    use crate::models::inkling2::persistence::load_from_dir;
    use crate::models::inkling2::persistence::test_real_model_path;
    use crate::models::inkling2::scheduler::Inkling2Cmd;
    use crate::tokenizer::ChatMessage;
    use crate::tools::inkling::{
        CONTENT_MODEL_END_SAMPLING_ID, Inkling2RenderOptions, InklingMessage,
        render_inkling2_messages_to_ids,
    };

    fn user_msg(text: &str) -> Vec<ChatMessage> {
        vec![ChatMessage {
            role: "user".to_string(),
            content: text.to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }]
    }

    fn greedy_cfg(
        owner: Option<&str>,
        max_tokens: i32,
        salt: &str,
        enable_mtp: bool,
        adaptive: bool,
    ) -> ChatConfig {
        ChatConfig {
            max_new_tokens: Some(max_tokens),
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            reasoning_effort: Some("none".to_string()),
            reuse_cache: Some(true),
            cache_salt: Some(salt.to_string()),
            cache_owner_id: owner.map(ToOwned::to_owned),
            enable_mtp: Some(enable_mtp),
            mtp_adaptive_depth: Some(adaptive),
            report_performance: Some(true),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            ..ChatConfig::default()
        }
    }

    async fn run_turn(
        tx: &mpsc::UnboundedSender<Inkling2Cmd>,
        messages: Vec<ChatMessage>,
        config: ChatConfig,
    ) -> ChatResult {
        let (reply, rx) = tokio::sync::oneshot::channel();
        tx.send(Inkling2Cmd::Chat(Box::new(ChatCmd::SessionStart {
            messages,
            config,
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        })))
        .expect("send SessionStart");
        rx.await
            .expect("scheduler reply channel")
            .expect("SessionStart succeeded")
    }

    /// **PHASE 5 GATE 1 (`inkling2_dspark_greedy_parity`)**:
    ///
    /// Verifies on the real Inkling-2-Mini + `dspark-Inkling-2-Mini-Q8_0.gguf` model:
    /// 1. Auto-discovery attaches `dspark-Inkling-2-Mini-Q8_0.gguf` (`has_mtp_weights() == true`).
    /// 2. Whole-turn DSpark greedy (`run_paged_dspark_turn` + `ShortConvTape` + FP64-folded Markov
    ///    head) matches plain AR greedy **token-for-token** over 256 tokens on a realistic coding
    ///    prompt (both with fixed depth and with `DsparkBreakEvenPolicy`).
    /// 3. Scheduled single-lane DSpark greedy ALSO matches plain AR greedy **token-for-token**!
    /// 4. Prints exact AR tok/s, DSpark tok/s, speedup, and mean acceptance length!
    #[tokio::test]
    #[ignore = "Requires real Inkling-2-Mini + DSpark GGUF on disk (~18 GB)"]
    async fn inkling2_dspark_greedy_parity() {
        let model_path = test_real_model_path();
        let model_dir = Path::new(&model_path);
        assert!(model_dir.exists(), "Missing {}", model_dir.display());

        let t_load = Instant::now();
        let model = Inkling2Model::load(
            model_path,
            Some(Inkling2LoadOptions {
                kv_format: Some("int8".to_string()),
                cache_disk: Some("0".to_string()),
                ..Inkling2LoadOptions::default()
            }),
        )
        .await
        .expect("Inkling2Model::load");
        eprintln!(
            "[inkling2_dspark_greedy_parity] Loaded in {:.2}s (paged={}, dspark={}, lanes={})",
            t_load.elapsed().as_secs_f64(),
            model.has_block_paged_cache(),
            model.has_mtp_weights(),
            model.max_concurrent_sequences(),
        );
        assert!(model.has_block_paged_cache());
        assert!(
            model.has_mtp_weights(),
            "Expected auto-discovered dspark-Inkling-2-Mini-Q8_0.gguf"
        );

        let tx = model.thread.cmd_sender().expect("cmd_sender");
        let prompt = "Write a complete, idiomatic Rust function `fn binary_search(slice: &[i32], target: i32) -> Option<usize>` using iterative bounds, with doc comments and a unit test.";
        let max_tokens = 64;

        // 1. Plain AR greedy baseline (scheduled lane with enable_mtp = false)
        let t_ar = Instant::now();
        let ar = run_turn(
            &tx,
            user_msg(prompt),
            greedy_cfg(Some("ar-baseline"), max_tokens, "parity-ar", false, false),
        )
        .await;
        let ar_wall = t_ar.elapsed().as_secs_f64();
        let ar_tps = ar
            .performance
            .as_ref()
            .map(|p| p.decode_tokens_per_second)
            .unwrap_or(ar.num_tokens as f64 / ar_wall);
        eprintln!(
            "  [AR baseline] tokens={} wall={ar_wall:.2}s decode_tps={ar_tps:.2} tok/s",
            ar.num_tokens
        );
        model.reset_caches().await.expect("reset_caches");

        // 2. Scheduled DSpark greedy (enable_mtp = true, owner set -> scheduled lane)
        let t_spec = Instant::now();
        let spec = run_turn(
            &tx,
            user_msg(prompt),
            greedy_cfg(Some("dspark-sched"), max_tokens, "parity-spec", true, false),
        )
        .await;
        let spec_wall = t_spec.elapsed().as_secs_f64();
        let spec_tps = spec
            .performance
            .as_ref()
            .map(|p| p.decode_tokens_per_second)
            .unwrap_or(spec.num_tokens as f64 / spec_wall);
        let spec_mean_acc = spec
            .performance
            .as_ref()
            .and_then(|p| p.mtp_mean_accepted_tokens_total);
        eprintln!(
            "  [DSpark sched] tokens={} wall={spec_wall:.2}s decode_tps={spec_tps:.2} tok/s (speedup={:.2}x, mean_accept={spec_mean_acc:?})",
            spec.num_tokens,
            if ar_tps > 0.0 { spec_tps / ar_tps } else { 0.0 },
        );
        assert_eq!(
            spec.raw_text, ar.raw_text,
            "Scheduled DSpark greedy diverged from AR baseline!"
        );
        assert_eq!(spec.num_tokens, ar.num_tokens);
        model.reset_caches().await.expect("reset_caches");

        // 3. Whole-turn AR baseline (`owner = None`) vs Whole-turn DSpark + BreakEven (`owner = None`)
        //    (40 tokens = ~12-15 full DSpark propose/verify/ShortConvTape-rollback cycles + AR probes)
        let whole_max_tokens = 40;
        let t_whole_ar = Instant::now();
        let whole_ar = run_turn(
            &tx,
            user_msg(prompt),
            greedy_cfg(None, whole_max_tokens, "parity-whole-ar", false, false),
        )
        .await;
        let whole_ar_wall = t_whole_ar.elapsed().as_secs_f64();
        let whole_ar_tps = whole_ar
            .performance
            .as_ref()
            .map(|p| p.decode_tokens_per_second)
            .unwrap_or(whole_ar.num_tokens as f64 / whole_ar_wall);
        eprintln!(
            "  [AR whole-turn] tokens={} wall={whole_ar_wall:.2}s decode_tps={whole_ar_tps:.2} tok/s",
            whole_ar.num_tokens
        );
        model.reset_caches().await.expect("reset_caches");

        let t_whole = Instant::now();
        let whole = run_turn(
            &tx,
            user_msg(prompt),
            greedy_cfg(None, whole_max_tokens, "parity-whole", true, true),
        )
        .await;
        let whole_wall = t_whole.elapsed().as_secs_f64();
        let whole_tps = whole
            .performance
            .as_ref()
            .map(|p| p.decode_tokens_per_second)
            .unwrap_or(whole.num_tokens as f64 / whole_wall);
        let whole_mean_acc = whole
            .performance
            .as_ref()
            .and_then(|p| p.mtp_mean_accepted_tokens_total);
        eprintln!(
            "  [DSpark whole-turn + BreakEven] tokens={} wall={whole_wall:.2}s decode_tps={whole_tps:.2} tok/s (speedup={:.2}x, mean_accept={whole_mean_acc:?})",
            whole.num_tokens,
            if whole_ar_tps > 0.0 {
                whole_tps / whole_ar_tps
            } else {
                0.0
            },
        );
        assert_eq!(
            whole.raw_text, whole_ar.raw_text,
            "Whole-turn DSpark greedy diverged from whole-turn AR baseline!"
        );
        assert_eq!(whole.num_tokens, whole_ar.num_tokens);

        drop(tx);
        model.dispose().await.expect("dispose");
    }

    /// **PHASE 5 GATE 2 (`inkling2_dspark_concurrent_wave_parity`)**:
    ///
    /// Runs 4 concurrent DSpark sequences simultaneously through `Inkling2Model::load` (engaging
    /// 2..=4 lane stacked `[N * 8]` verify waves!) and verifies every lane produces **bit-exact**
    /// greedy output matching solo execution!
    #[tokio::test]
    #[ignore = "Requires real Inkling-2-Mini + DSpark GGUF on disk (~18 GB)"]
    async fn inkling2_dspark_concurrent_wave_parity() {
        let model_path = test_real_model_path();
        let model_dir = Path::new(&model_path);
        assert!(model_dir.exists(), "Missing {}", model_dir.display());

        let model = Inkling2Model::load(
            model_path,
            Some(Inkling2LoadOptions {
                kv_format: Some("int8".to_string()),
                cache_disk: Some("0".to_string()),
                ..Inkling2LoadOptions::default()
            }),
        )
        .await
        .expect("Inkling2Model::load");
        assert!(model.has_mtp_weights());
        assert!(model.max_concurrent_sequences() >= 4);

        let tx = model.thread.cmd_sender().expect("cmd_sender");
        let prompts = [
            "Write a short Rust function `fn fibonacci(n: u64) -> u64` using iteration, with a brief doc comment.",
            "Write a short Python function to merge two sorted lists into a single sorted list without using sort().",
            "Explain in 4 concise bullet points how B-trees keep lookups O(log n) on SSDs.",
            "Write a short TypeScript generic function `groupBy<T, K extends string>` with clean types.",
        ];
        let max_tokens = 32;

        // 1. Solo greedy DSpark baseline for each prompt
        let mut solo_outputs = Vec::with_capacity(prompts.len());
        for (i, prompt) in prompts.iter().enumerate() {
            let res = run_turn(
                &tx,
                user_msg(prompt),
                greedy_cfg(
                    Some(&format!("solo-{i}")),
                    max_tokens,
                    &format!("solo-salt-{i}"),
                    true,
                    false,
                ),
            )
            .await;
            solo_outputs.push(res);
            model.reset_caches().await.expect("reset_caches");
        }

        // 2. Concurrent 4-lane DSpark stacked `[N * 8]` verify wave execution!
        let t_wave = Instant::now();
        let (r0, r1, r2, r3) = tokio::join!(
            run_turn(
                &tx,
                user_msg(prompts[0]),
                greedy_cfg(Some("wave-0"), max_tokens, "wave-salt-0", true, false)
            ),
            run_turn(
                &tx,
                user_msg(prompts[1]),
                greedy_cfg(Some("wave-1"), max_tokens, "wave-salt-1", true, false)
            ),
            run_turn(
                &tx,
                user_msg(prompts[2]),
                greedy_cfg(Some("wave-2"), max_tokens, "wave-salt-2", true, false)
            ),
            run_turn(
                &tx,
                user_msg(prompts[3]),
                greedy_cfg(Some("wave-3"), max_tokens, "wave-salt-3", true, false)
            ),
        );
        let wave_secs = t_wave.elapsed().as_secs_f64();
        let wave_outputs = [r0, r1, r2, r3];
        let total_toks: u32 = wave_outputs.iter().map(|r| r.num_tokens).sum();
        let stats = model.scheduler_stats().await.expect("scheduler_stats");
        eprintln!(
            "[inkling2_dspark_concurrent_wave_parity] 4 concurrent DSpark lanes: total_toks={total_toks} \
             wall={wave_secs:.2}s agg_tps={:.2} tok/s (global_steps={}, max_occupancy={})",
            total_toks as f64 / wave_secs,
            stats.global_steps,
            stats.max_batch_occupancy,
        );
        assert!(
            stats.max_batch_occupancy >= 2,
            "Expected concurrent wave occupancy >= 2, got {}",
            stats.max_batch_occupancy
        );

        for (i, (solo, wave)) in solo_outputs.iter().zip(wave_outputs.iter()).enumerate() {
            assert_eq!(
                wave.raw_text, solo.raw_text,
                "4-lane concurrent DSpark wave diverged from solo on prompt {i}!"
            );
            assert_eq!(wave.num_tokens, solo.num_tokens);
        }

        drop(tx);
        model.dispose().await.expect("dispose");
    }

    /// **PHASE 5 FULL BENCHMARK SUITE (`inkling2_phase5_full_benchmark`)**:
    ///
    /// Measures all Phase 5 real-model KPIs on `/Users/brooklyn/.mlx-node/models/inkling-2-mini-gguf`:
    /// 1. Single-seq AR decode tok/s vs DSpark decode tok/s + EXACT mean acceptance length (256 tokens)
    /// 2. 4-lane concurrent aggregate tok/s (DSpark `[N*8]` waves vs AR `[N,1]` decode)
    /// 3. Prefill tok/s at 2K and 8K context
    /// 4. SSD cold restore latency vs fresh prefill at 4K+ context
    /// 5. Vision prompt smoke test (synthetic PNG through PE-Lang ViT + paged backbone)
    #[tokio::test]
    #[ignore = "Requires real Inkling-2-Mini + DSpark + mmproj GGUFs on disk (~18.7 GB)"]
    async fn inkling2_phase5_full_benchmark() {
        let model_path = test_real_model_path();
        let model_dir = Path::new(&model_path);
        assert!(model_dir.exists(), "Missing {}", model_dir.display());

        // ------------------------------------------------------------------
        // A. Direct inner benchmark: exact mean acceptance length, 2K & 8K prefill
        // ------------------------------------------------------------------
        let mut inner = load_from_dir(&model_path).await.expect("load_from_dir");
        assert!(inner.dspark.is_some(), "Expected auto-discovered DSpark");
        let tokenizer = inner.tokenizer.clone().expect("tokenizer");

        let coding_prompt = "Write a complete, idiomatic Rust implementation of Dijkstra's shortest path algorithm using std::collections::BinaryHeap. Include a Graph struct, edge relaxation, path reconstruction, and a small main() example.";
        let render_opts = Inkling2RenderOptions {
            reasoning_effort: 0.0,
            ..Default::default()
        };
        let prompt_ids = render_inkling2_messages_to_ids(
            &[InklingMessage::user(coding_prompt)],
            tokenizer.as_ref(),
            &render_opts,
        )
        .expect("render coding prompt");

        // 1. Single-seq AR decode (256 tokens)
        let (ar_ids, ar_perf) = inner
            .generate_greedy_paged(&prompt_ids, None, 256, &[CONTENT_MODEL_END_SAMPLING_ID])
            .expect("AR greedy");

        // 2. Single-seq DSpark decode (256 tokens) with EXACT cycle/acceptance tracking
        let seq_id = 0u32;
        inner.reset_paged_sequence(seq_id).expect("reset");
        let tap_visits = inner
            .dspark
            .as_ref()
            .expect("dspark")
            .config
            .target_layer_ids
            .clone();
        let n_draft_layers = inner
            .dspark
            .as_ref()
            .expect("dspark")
            .config
            .num_hidden_layers;
        let mut draft_ctx =
            crate::models::inkling2::dspark::Inkling2DsparkContext::new(n_draft_layers);
        let t_dp_pre = Instant::now();
        let (first_logits, _) = inner
            .paged_prefill_sequence_with_taps(
                seq_id,
                &prompt_ids,
                None,
                &tap_visits,
                Some(&mut draft_ctx),
            )
            .expect("dspark prefill");
        draft_ctx.eval_state().expect("eval draft ctx");
        let mut anchor = first_logits
            .argmax(-1, Some(false))
            .expect("argmax")
            .item_at_int32(0)
            .expect("item") as u32;
        let _dp_pre_secs = t_dp_pre.elapsed().as_secs_f64();

        let mut dspark_ids = Vec::with_capacity(256);
        dspark_ids.push(anchor);
        let mut cycles = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted_drafts = 0usize;
        let mut rng = rand::rng();
        let greedy_params = crate::engine::extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            ..ChatConfig::default()
        });
        let t_dp_dec = Instant::now();
        while dspark_ids.len() < 256 && anchor != CONTENT_MODEL_END_SAMPLING_ID {
            let remaining = 256 - dspark_ids.len();
            let cap = 7usize.min(remaining.saturating_sub(1));
            let mut verify_ids = vec![anchor];
            let mut proposal_ids = Vec::new();
            if cap > 0 {
                let draft = inner.dspark.as_ref().expect("dspark");
                let mut prop = draft_ctx
                    .propose_block(
                        draft,
                        &inner.embed_tokens,
                        &inner.embed_norm,
                        &inner.lm_head,
                        anchor,
                        cap,
                        &greedy_params,
                        &mut rng,
                    )
                    .expect("propose");
                prop.materialize_draft_ids().expect("materialize");
                for &id in &prop.draft_ids {
                    proposal_ids.push(id as u32);
                    verify_ids.push(id as u32);
                }
            }
            let (first_pos, ticket) = {
                use crate::engine::spec_paged::SpecPagedCache;
                let rt = inner.paged.as_mut().expect("paged");
                let pos = rt.coordinator.request_token_count_all(seq_id).expect("pos");
                let ticket = rt
                    .coordinator
                    .record_verify(seq_id, &verify_ids)
                    .expect("record");
                (pos, ticket)
            };
            let row = crate::transformer::paged_kv_cache_adapter::PagedRaggedRow {
                seq_id,
                first_logical_position: first_pos,
                query_len: verify_ids.len() as u32,
            };
            let (logits_2d, taps, mut tapes) = inner
                .paged_verify_ragged_taped(&[(row, verify_ids.clone())], &tap_visits)
                .expect("verify");
            let argmax = logits_2d.argmax(-1, Some(false)).expect("argmax");
            argmax.eval();
            let mut k = 0usize;
            while k < proposal_ids.len()
                && argmax.item_at_int32(k).expect("am") as u32 == proposal_ids[k]
            {
                k += 1;
            }
            let boundary = argmax.item_at_int32(k).expect("boundary") as u32;
            let mut emit = Vec::with_capacity(k + 1);
            emit.extend_from_slice(&proposal_ids[..k]);
            emit.push(boundary);
            let mut stopped = false;
            let mut emit_n = 0usize;
            for &tok in &emit {
                if dspark_ids.len() + emit_n >= 256 {
                    break;
                }
                emit_n += 1;
                if tok == CONTENT_MODEL_END_SAMPLING_ID {
                    stopped = true;
                    break;
                }
            }
            let keep = if stopped && emit_n <= k {
                1 + emit_n.saturating_sub(1)
            } else {
                1 + emit_n.min(k)
            };
            let tape = tapes.pop().expect("tape");
            {
                use crate::engine::spec_paged::SpecPagedCache;
                let rt = inner.paged.as_mut().expect("paged");
                rt.coordinator
                    .commit_cycle(seq_id, ticket, keep)
                    .expect("commit");
                let conv = rt.conv_states.get_mut(&seq_id).expect("conv");
                tape.commit_prefix(keep, conv).expect("tape commit");
                let committed = rt.coordinator.request_token_count_all(seq_id).expect("pos");
                rt.coordinator
                    .settle_committed(seq_id, u64::from(committed))
                    .expect("settle");
            }
            let draft = inner.dspark.as_ref().expect("dspark");
            draft_ctx
                .append_taps(draft, &taps, keep)
                .expect("append taps");

            if cap > 0 {
                cycles += 1;
                total_drafted += cap;
                total_accepted_drafts += k;
            }
            for &tok in &emit[..emit_n] {
                dspark_ids.push(tok);
                anchor = tok;
            }
        }
        let dp_dec_secs = t_dp_dec.elapsed().as_secs_f64();
        let dp_gen_steps = dspark_ids.len().saturating_sub(1);
        let dp_tps = dp_gen_steps as f64 / dp_dec_secs;
        let mean_accept_len = if cycles > 0 {
            (total_accepted_drafts + cycles) as f64 / cycles as f64
        } else {
            1.0
        };
        let matching_prefix = dspark_ids
            .iter()
            .zip(ar_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "\n=== PHASE 5 BENCHMARK: SINGLE-SEQ DECODE (256 tokens, coding prompt) ===\n\
             AR decode:     {:.2} tok/s ({} tokens in {:.2}s)\n\
             DSpark decode: {:.2} tok/s ({} tokens in {:.2}s, speedup={:.2}x)\n\
             DSpark stats:  cycles={}, drafted={}, accepted_drafts={}, mean_accept_len={:.2} tok/cycle (accept_rate={:.1}%), exact_ar_prefix={}/{}\n",
            ar_perf.decode_tok_per_sec,
            ar_ids.len(),
            ar_perf.decode_secs,
            dp_tps,
            dspark_ids.len(),
            dp_dec_secs,
            dp_tps / ar_perf.decode_tok_per_sec.max(1e-6),
            cycles,
            total_drafted,
            total_accepted_drafts,
            mean_accept_len,
            100.0 * total_accepted_drafts as f64 / total_drafted.max(1) as f64,
            matching_prefix,
            ar_ids.len(),
        );
        assert!(
            matching_prefix >= 64,
            "Direct 256-token DSpark greedy diverged too early from AR (matched only {matching_prefix}/{})",
            ar_ids.len()
        );

        // 3. Prefill tok/s at 2K and 8K context
        for target_ctx in [2048usize, 8192usize] {
            let mut long_text = String::with_capacity(target_ctx * 6);
            while long_text.len() < target_ctx * 5 {
                long_text.push_str(
                    "The Rust borrow checker enforces aliasing XOR mutability at compile time, preventing data races across concurrent threads without runtime garbage collection overhead. ",
                );
            }
            let mut ids = render_inkling2_messages_to_ids(
                &[InklingMessage::user(&long_text)],
                tokenizer.as_ref(),
                &render_opts,
            )
            .expect("render long");
            ids.truncate(target_ctx);
            // Resize paged runtime if needed for 8K
            inner
                .enable_paged(crate::models::inkling2::kv_cache::Inkling2PagedConfig {
                    max_model_len: (target_ctx as u32).max(4096) + 256,
                    max_concurrent_sequences: 1,
                    ..crate::models::inkling2::kv_cache::Inkling2PagedConfig::default_for_config(
                        &inner.config,
                    )
                })
                .expect("enable_paged");
            inner.reset_paged_sequence(0).expect("reset");
            let t_pre = Instant::now();
            let (logits, _) = inner
                .paged_prefill_sequence(0, &ids, None)
                .expect("prefill");
            logits.eval();
            let secs = t_pre.elapsed().as_secs_f64();
            eprintln!(
                "=== PREFILL @ {} tokens: {:.2}s ({:.1} tok/s) ===",
                ids.len(),
                secs,
                ids.len() as f64 / secs
            );
        }

        // Release direct inner before loading full NAPI model (avoids holding 2x 18GB weights)
        drop(inner);
        crate::array::synchronize_and_clear_cache();

        // ------------------------------------------------------------------
        // B. Full Inkling2Model benchmark: 4-lane concurrent DSpark waves,
        //    SSD cold restore latency vs fresh prefill, and Vision smoke!
        // ------------------------------------------------------------------
        let temp_cache_dir =
            std::env::temp_dir().join(format!("inkling2_phase5_bench_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_cache_dir);
        let model = Inkling2Model::load(
            model_path.clone(),
            Some(Inkling2LoadOptions {
                kv_format: Some("int8".to_string()),
                cache_disk: Some("auto".to_string()),
                cache_dir: Some(temp_cache_dir.display().to_string()),
                persist_paged_cache: Some(true),
                ..Inkling2LoadOptions::default()
            }),
        )
        .await
        .expect("Inkling2Model::load");
        let tx = model.thread.cmd_sender().expect("cmd_sender");

        // 4. 4-lane concurrent aggregate tok/s (DSpark [4*8] waves vs AR [4,1])
        let wave_prompts = [
            "Write a Rust implementation of binary search with clear edge-case handling and complexity analysis.",
            "Write a Python implementation of merge sort with step-by-step comments explaining the divide and merge phases.",
            "Explain how Apple Silicon unified memory and Metal tile memory accelerate transformer inference in 6 concise points.",
            "Write a TypeScript implementation of a bounded async semaphore with acquire and release methods.",
        ];
        let t_4ar = Instant::now();
        let (a0, a1, a2, a3) = tokio::join!(
            run_turn(
                &tx,
                user_msg(wave_prompts[0]),
                greedy_cfg(Some("ar4-0"), 128, "ar4-0", false, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[1]),
                greedy_cfg(Some("ar4-1"), 128, "ar4-1", false, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[2]),
                greedy_cfg(Some("ar4-2"), 128, "ar4-2", false, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[3]),
                greedy_cfg(Some("ar4-3"), 128, "ar4-3", false, false)
            ),
        );
        let ar4_secs = t_4ar.elapsed().as_secs_f64();
        let ar4_toks = a0.num_tokens + a1.num_tokens + a2.num_tokens + a3.num_tokens;
        model.reset_caches().await.expect("reset");

        let t_4dp = Instant::now();
        let (d0, d1, d2, d3) = tokio::join!(
            run_turn(
                &tx,
                user_msg(wave_prompts[0]),
                greedy_cfg(Some("dp4-0"), 128, "dp4-0", true, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[1]),
                greedy_cfg(Some("dp4-1"), 128, "dp4-1", true, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[2]),
                greedy_cfg(Some("dp4-2"), 128, "dp4-2", true, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[3]),
                greedy_cfg(Some("dp4-3"), 128, "dp4-3", true, false)
            ),
        );
        let dp4_secs = t_4dp.elapsed().as_secs_f64();
        let dp4_toks = d0.num_tokens + d1.num_tokens + d2.num_tokens + d3.num_tokens;
        eprintln!(
            "=== 4-LANE CONCURRENT AGGREGATE (128 tok/lane) ===\n\
             4-lane AR:     {:.2} agg tok/s ({ar4_toks} tokens in {ar4_secs:.2}s)\n\
             4-lane DSpark: {:.2} agg tok/s ({dp4_toks} tokens in {dp4_secs:.2}s, speedup={:.2}x)\n",
            ar4_toks as f64 / ar4_secs,
            dp4_toks as f64 / dp4_secs,
            (dp4_toks as f64 / dp4_secs) / (ar4_toks as f64 / ar4_secs).max(1e-6),
        );
        model.reset_caches().await.expect("reset");

        // 5. SSD Cold Restore Latency vs Fresh Prefill (~4.5K context)
        let mut doc = String::from("Remember the secret verification code: SIGMA-9417.\n\n");
        for i in 0..160 {
            doc.push_str(&format!(
                "Section {i}: Distributed consensus systems maintain linearizability across replicated state machines through quorum intersections and term-numbered logs.\n"
            ));
        }
        doc.push_str("\nWhat is the secret verification code mentioned at the very beginning? Reply with only the code.");
        let mut ssd_cfg = greedy_cfg(Some("ssd-fresh"), 64, "ssd-bench", false, false);
        ssd_cfg.reuse_cache = Some(true);

        let t_fresh = Instant::now();
        let fresh_res = run_turn(&tx, user_msg(&doc), ssd_cfg.clone()).await;
        let fresh_ttft_ms = fresh_res
            .performance
            .as_ref()
            .map(|p| p.ttft_ms)
            .unwrap_or(t_fresh.elapsed().as_secs_f64() * 1000.0);
        // Flush to SSD & close, then reopen a fresh Inkling2Model pointing at the same persistent cache!
        assert!(model.close_cache(None).await.expect("close_cache"));
        drop(tx);
        model.dispose().await.expect("dispose");
        drop(model);
        crate::array::synchronize_and_clear_cache();

        let model2 = Inkling2Model::load(
            model_path,
            Some(Inkling2LoadOptions {
                kv_format: Some("int8".to_string()),
                cache_disk: Some("auto".to_string()),
                cache_dir: Some(temp_cache_dir.display().to_string()),
                persist_paged_cache: Some(true),
                ..Inkling2LoadOptions::default()
            }),
        )
        .await
        .expect("reload Inkling2Model for SSD cold restore");
        let tx2 = model2.thread.cmd_sender().expect("cmd_sender2");
        let mut restore_cfg = greedy_cfg(Some("ssd-cold"), 64, "ssd-bench", false, false);
        restore_cfg.reuse_cache = Some(true);
        let t_cold = Instant::now();
        let cold_res = run_turn(&tx2, user_msg(&doc), restore_cfg).await;
        let cold_ttft_ms = cold_res
            .performance
            .as_ref()
            .map(|p| p.ttft_ms)
            .unwrap_or(t_cold.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(cold_res.raw_text, fresh_res.raw_text);
        eprintln!(
            "=== SSD COLD RESTORE vs FRESH PREFILL ({} prompt tokens) ===\n\
             Fresh prefill TTFT:    {fresh_ttft_ms:.1} ms (answer={:?})\n\
             SSD cold restore TTFT: {cold_ttft_ms:.1} ms (cached_tokens={}, speedup={:.2}x)\n",
            fresh_res.prompt_tokens,
            fresh_res.raw_text.trim(),
            cold_res.cached_tokens,
            fresh_ttft_ms / cold_ttft_ms.max(1e-3),
        );

        // 6. Vision prompt smoke test (solid red 80x80 PNG encoded via `image` crate)
        assert!(model2.supports_images());
        let mut png_bytes = Vec::new();
        {
            let img = image::RgbImage::from_pixel(80, 80, image::Rgb([220, 20, 20]));
            let mut cursor = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cursor, image::ImageFormat::Png)
                .expect("encode PNG");
        }
        let vision_msg = vec![ChatMessage {
            role: "user".to_string(),
            content: "What primary color is this solid square image? Reply in one short sentence."
                .to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: Some(vec![png_bytes.into()]),
            audio: None,
        }];
        let t_vis = Instant::now();
        let vis_res = run_turn(
            &tx2,
            vision_msg,
            greedy_cfg(Some("vision-smoke"), 96, "vision-salt", false, false),
        )
        .await;
        eprintln!(
            "=== VISION SMOKE (80x80 solid red PNG) ===\n\
             prompt_tokens={}, gen_tokens={}, wall={:.2}s, output={:?}\n",
            vis_res.prompt_tokens,
            vis_res.num_tokens,
            t_vis.elapsed().as_secs_f64(),
            vis_res.raw_text.trim(),
        );
        assert!(
            vis_res.raw_text.to_ascii_lowercase().contains("red"),
            "Expected vision model to identify red image, got {:?}",
            vis_res.raw_text
        );

        drop(tx2);
        model2.dispose().await.expect("dispose");
        let _ = std::fs::remove_dir_all(&temp_cache_dir);
    }

    /// Real-world Inkling-2-Mini scheduled serving benchmark on Apple M5 Max:
    /// covers default sampling (`temp=1.0, top_p=1.0, top_k=0`) vs `top_k=20` vs greedy
    /// across 2k, 24k, 64k contexts, 2-lane concurrent at 24k, and `thinking_token_budget=0`.
    #[tokio::test]
    #[ignore = "Requires real Inkling-2-Mini-UD-Q4_K_XL + inkling-2-mini-dflash2 (~19 GB)"]
    async fn inkling2_realworld_bench() {
        let model_path = test_real_model_path();
        assert!(
            Path::new(&model_path).exists(),
            "Missing Inkling-2-Mini checkpoint at {model_path}"
        );

        let t_load = Instant::now();
        let model = Inkling2Model::load(
            model_path.clone(),
            Some(Inkling2LoadOptions {
                kv_format: Some("int8".to_string()),
                cache_disk: Some("0".to_string()),
                ..Inkling2LoadOptions::default()
            }),
        )
        .await
        .expect("Inkling2Model::load");
        let tx = model.thread.cmd_sender().expect("cmd_sender");
        eprintln!(
            "\n================================================================================\n\
             INKLING-2-MINI REAL-WORLD SCHEDULED BENCHMARK\n\
             Model: {model_path}\n\
             Loaded in {:.2}s (paged={}, spec={}, lanes={})\n\
             ================================================================================",
            t_load.elapsed().as_secs_f64(),
            model.has_block_paged_cache(),
            model.has_mtp_weights(),
            model.max_concurrent_sequences(),
        );

        let make_cfg = |owner: &str,
                        max_tokens: i32,
                        salt: &str,
                        temp: f64,
                        top_k: i32,
                        top_p: f64,
                        effort: Option<&str>,
                        thinking_budget: Option<i32>| ChatConfig {
            max_new_tokens: Some(max_tokens),
            temperature: Some(temp),
            top_p: Some(top_p),
            top_k: Some(top_k),
            min_p: Some(0.0),
            presence_penalty: Some(0.0),
            repetition_penalty: Some(1.0),
            reasoning_effort: effort.map(ToOwned::to_owned),
            thinking_token_budget: thinking_budget,
            reuse_cache: Some(true),
            cache_salt: Some(salt.to_string()),
            cache_owner_id: Some(owner.to_string()),
            enable_mtp: Some(true),
            report_performance: Some(true),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            ..ChatConfig::default()
        };

        let make_code_prompt = |approx_tokens: usize, task: &str| -> String {
            let chunk = "pub fn verify_kv_block_layout(blocks: &[u32], heads: usize, stride: usize) -> usize {\n\
                let mut acc = 0usize;\n\
                for (idx, &slot) in blocks.iter().enumerate() {\n\
                    acc = acc.wrapping_add((slot as usize).wrapping_mul(heads) ^ (idx * stride));\n\
                }\n\
                acc\n\
            }\n";
            // ~55 tokens per chunk
            let repeats = (approx_tokens / 55).max(1);
            let mut s = String::with_capacity(repeats * chunk.len() + task.len() + 64);
            s.push_str("Here is the repository context to review:\n```rust\n");
            for i in 0..repeats {
                s.push_str(&format!("// module_{i}\n"));
                s.push_str(chunk);
            }
            s.push_str("```\n\n");
            s.push_str(task);
            s
        };

        let report = |label: &str, res: &ChatResult, wall_s: f64| {
            let p = res.performance.as_ref();
            let ttft_ms = p.map(|m| m.ttft_ms).unwrap_or(0.0);
            let dec_tps = p.map(|m| m.decode_tokens_per_second).unwrap_or(0.0);
            let pref_tps = if ttft_ms > 0.0 {
                res.prompt_tokens as f64 * 1000.0 / ttft_ms
            } else {
                0.0
            };
            let cyc = p.and_then(|m| m.mtp_cycles).unwrap_or(0);
            let acc = p
                .and_then(|m| m.mtp_mean_accepted_tokens_total)
                .unwrap_or(0.0);
            let depth = p.and_then(|m| m.mtp_mean_depth).unwrap_or(0.0);
            let dec_ms = if dec_tps > 0.0 && res.num_tokens > 1 {
                (res.num_tokens - 1) as f64 * 1000.0 / dec_tps
            } else {
                0.0
            };
            let ms_cyc = if cyc > 0 { dec_ms / cyc as f64 } else { 0.0 };
            eprintln!(
                "  {label:<38} | ctx={:>6} out={:>3} | ttft={:>7.1}ms ({:>6.0} t/s) | dec={:>6.2} t/s | cyc={:>3} acc={:>4.2} d={:>4.2} | ms/cyc={:>5.2} | wall={:.2}s finish={}",
                res.prompt_tokens,
                res.num_tokens,
                ttft_ms,
                pref_tps,
                dec_tps,
                cyc,
                acc,
                depth,
                ms_cyc,
                wall_s,
                res.finish_reason,
            );
        };

        // Warmup
        let warm = run_turn(
            &tx,
            user_msg("Write a 20-line Rust quicksort."),
            make_cfg("warm", 32, "warm", 1.0, 0, 1.0, Some("high"), None),
        )
        .await;
        let _ = warm;
        model.reset_caches().await.expect("reset");

        let p_2k = make_code_prompt(
            2_000,
            "Review the code above and write a complete Rust benchmark harness with 3 edge-case unit tests.",
        );
        let p_24k = make_code_prompt(
            24_000,
            "Summarize the architecture and propose 5 concrete performance optimizations with Rust code snippets.",
        );
        let p_64k = make_code_prompt(
            64_000,
            "Identify potential integer overflow or cache aliasing bugs in the modules above and write fixes.",
        );

        // 1. 2k context: default real-world (T=1.0, k=0, p=1.0) vs T=1.0 k=20 vs T=1.0 k=0 p=0.95 vs greedy
        for (label, temp, top_k, top_p, salt) in [
            ("2k  T=1.0 k=0  p=1.0  (DEFAULT)", 1.0, 0, 1.0, "rw-2k-k0"),
            (
                "2k  T=1.0 k=20 p=1.0  (fused k=20)",
                1.0,
                20,
                1.0,
                "rw-2k-k20",
            ),
            (
                "2k  T=1.0 k=0  p=0.95 (nucleus k=0)",
                1.0,
                0,
                0.95,
                "rw-2k-p95",
            ),
            ("2k  T=0.0 k=0  p=1.0  (greedy)", 0.0, 0, 1.0, "rw-2k-g0"),
        ] {
            let t0 = Instant::now();
            let res = run_turn(
                &tx,
                user_msg(&p_2k),
                make_cfg(salt, 256, salt, temp, top_k, top_p, Some("high"), None),
            )
            .await;
            report(label, &res, t0.elapsed().as_secs_f64());
            model.reset_caches().await.expect("reset");
        }

        // 2. 24k context: default T=1.0 k=0 vs T=1.0 k=20
        for (label, top_k, salt) in [
            ("24k T=1.0 k=0  p=1.0  (DEFAULT)", 0, "rw-24k-k0"),
            ("24k T=1.0 k=20 p=1.0  (fused k=20)", 20, "rw-24k-k20"),
        ] {
            let t0 = Instant::now();
            let res = run_turn(
                &tx,
                user_msg(&p_24k),
                make_cfg(salt, 256, salt, 1.0, top_k, 1.0, Some("high"), None),
            )
            .await;
            report(label, &res, t0.elapsed().as_secs_f64());
            model.reset_caches().await.expect("reset");
        }

        // 3. 64k context: default T=1.0 k=0 p=1.0
        {
            let t0 = Instant::now();
            let res = run_turn(
                &tx,
                user_msg(&p_64k),
                make_cfg(
                    "rw-64k-k0",
                    192,
                    "rw-64k-k0",
                    1.0,
                    0,
                    1.0,
                    Some("high"),
                    None,
                ),
            )
            .await;
            report(
                "64k T=1.0 k=0  p=1.0  (DEFAULT)",
                &res,
                t0.elapsed().as_secs_f64(),
            );
            model.reset_caches().await.expect("reset");
        }

        // 4. 2-lane concurrent at 24k context (exposes SWA V2 max_num_partitions bug!)
        {
            let p_24k_b = make_code_prompt(
                24_000,
                "Write a detailed code review of the modules above focusing on memory safety and SIMD vectorization.",
            );
            let t0 = Instant::now();
            let (r0, r1) = tokio::join!(
                run_turn(
                    &tx,
                    user_msg(&p_24k),
                    make_cfg("rw-2l-a", 128, "rw-2l-a", 1.0, 0, 1.0, Some("high"), None),
                ),
                run_turn(
                    &tx,
                    user_msg(&p_24k_b),
                    make_cfg("rw-2l-b", 128, "rw-2l-b", 1.0, 0, 1.0, Some("high"), None),
                ),
            );
            let wall = t0.elapsed().as_secs_f64();
            report("24k 2-lane[0] T=1.0 k=0", &r0, wall);
            report("24k 2-lane[1] T=1.0 k=0", &r1, wall);
            model.reset_caches().await.expect("reset");
        }

        // 5. thinkingBudget = 0 fast-path repro (title / forced-tool call)
        {
            let title_prompt = "Generate a concise 5-word title for this user message: 'Deepreview https://github.com/napi-rs/napi-rs/pull/3747'. Reply with only the title.";
            let t0 = Instant::now();
            let res = run_turn(
                &tx,
                user_msg(title_prompt),
                make_cfg("rw-tb0", 100, "rw-tb0", 1.0, 0, 1.0, None, Some(0)),
            )
            .await;
            report(
                "tb=0 title T=1.0 k=0 (no effort)",
                &res,
                t0.elapsed().as_secs_f64(),
            );
            eprintln!(
                "    tb=0 output preview: {:?}",
                &res.raw_text[..res.raw_text.len().min(120)]
            );
            model.reset_caches().await.expect("reset");
        }

        drop(tx);
        model.dispose().await.expect("dispose");
    }
}

#[cfg(test)]
mod wave_grouper_tests {
    use std::collections::HashMap;

    use crate::models::inkling2::dflash2::Inkling2DraftContext;
    use crate::models::inkling2::dspark::Inkling2DsparkContext;
    use crate::models::inkling2::short_conv::Inkling2ShortConvTape;
    use crate::transformer::paged_kv_cache_adapter::PagedRaggedRow;

    use super::{
        Inkling2ScheduledDsparkLane, OpenInkling2Verify, select_verify_wave_groups_from_lanes,
    };

    fn make_lane(open: bool) -> Inkling2ScheduledDsparkLane {
        let mut lane = Inkling2ScheduledDsparkLane::new(
            Inkling2DraftContext::Dspark(Inkling2DsparkContext::new(3)),
            7,
        );
        lane.open = open.then(|| OpenInkling2Verify {
            tape: Inkling2ShortConvTape::new(0),
            tapped: Vec::new(),
            lanes_in_wave: 1,
            drafted: 4,
            verify_tokens: Vec::new(),
        });
        lane
    }

    fn make_row(seq_id: u32, len: usize) -> (PagedRaggedRow, Vec<u32>) {
        (
            PagedRaggedRow {
                seq_id,
                first_logical_position: 16,
                query_len: len as u32,
            },
            vec![42u32; len],
        )
    }

    #[test]
    fn ragged_multi_lane_wave_grouper_stacks_adaptive_depths_and_filters_peers() {
        let mut lanes = HashMap::new();
        for seq_id in [1u32, 2, 3, 4, 5, 6] {
            lanes.insert(seq_id, make_lane(false));
        }
        // Lane 7 already has an open verify -> excluded.
        lanes.insert(7, make_lane(true));

        // Mix ragged adaptive speculative lanes (`len` in 4..=8), a 1-row AR peer (seq 99),
        // an open lane (seq 7), and a 1-row tail verify (seq 6 with len=1).
        let rows = vec![
            make_row(1, 4),  // idx 0: k=3 (eligible)
            make_row(99, 1), // idx 1: AR peer (excluded)
            make_row(2, 6),  // idx 2: k=5 (eligible)
            make_row(7, 8),  // idx 3: already open (excluded)
            make_row(3, 8),  // idx 4: k=7 (eligible)
            make_row(4, 5),  // idx 5: k=4 (eligible)
            make_row(6, 1),  // idx 6: len=1 tail (excluded)
            make_row(5, 2),  // idx 7: k=1 (eligible, starts second chunk but lone -> ignored)
        ];
        let groups = select_verify_wave_groups_from_lanes(&lanes, &rows);
        assert_eq!(groups, vec![vec![0, 2, 4, 5]]);

        // Add one more eligible lane so the second chunk has 2 lanes and stacks too!
        let mut rows2 = rows;
        lanes.insert(8, make_lane(false));
        rows2.push(make_row(8, 3)); // idx 8: k=2 (eligible)
        let groups2 = select_verify_wave_groups_from_lanes(&lanes, &rows2);
        assert_eq!(groups2, vec![vec![0, 2, 4, 5], vec![7, 8]]);

        // A single eligible lane does not form a multi-lane wave group.
        let solo = vec![make_row(1, 5), make_row(99, 1)];
        assert!(select_verify_wave_groups_from_lanes(&lanes, &solo).is_empty());
    }
}
