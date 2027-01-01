use super::super::{
    LayerCache, TappedRows, TreeVerifyTicket, VERIFY_LANE_MAX_TOTAL_ROWS, VerifyLane,
    VerifyLaneTicket, VerifyTreeLane, tapped_tree_rows,
};
use super::{DraftStepper, Verified};
use crate::array::MxArray;
use crate::engine::backend::DsparkTreeGreedyResult;
use crate::engine::dspark_turn::{ActiveTreeVerifyContext, active_tree_verify_context};
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest,
    ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult,
};
use crate::engine::penalties::mask_suppressed_token;
use crate::models::qwen3_5::dflash2::{DFlash2AppendRollback, DFlash2ContextCache};
use crate::models::qwen3_5::verify_tree::cuda::{
    TreeLookupSource, finalize_tree_greedy_walk, prepare_tree_lookup, select_tree_gpu,
};
use crate::models::qwen3_5::verify_tree::sampled::{
    SAMPLED_TREE_MAX_BATCH_ROWS, SAMPLED_TREE_MAX_CHILDREN, SampledChainRates, SampledVerifyTree,
    build_sampled_verify_tree_with_budget, build_sampled_verify_tree_with_budget_and_rates,
    finalize_sampled_tree_walk, finalize_sampled_tree_walk_deferred,
    plan_sampled_tree_chances_with_rates, plan_sampled_verify_tree_size,
    precompute_sampled_chain_rates, sampled_tree_params_supported,
    submit_sampled_point_mass_chain_rows, submit_sampled_tree_rows,
    submit_sampled_tree_rows_batched, submit_sampled_tree_rows_with_uniforms, walk_sampled_chain,
};
use crate::models::qwen3_5::verify_tree::{
    DraftLattice, GreedyTreePlan, LookupAgreement, LookupIndex, MAX_LOOKUP_CHAIN_32,
    MAX_TREE_NODES, TreeCostModel, TreeDeviceViews, VerifyTree, build_verify_tree,
    build_verify_tree_cost_aware, plan_greedy_tree,
};
use crate::sampling::{SamplingConfig, is_greedy_temperature};
use crate::transformer::paged_kv_cache_adapter::SeqId;
use napi::{Error, Result};
use rand::{RngExt, SeedableRng};

/// Minimum SAM continuation length (`16..=31`, giving `T = 17..=32` total
/// verify rows including the anchor) to promote a solo CUDA cycle from
/// `<= 16`-node VerifyTree to a 1D Chain-32 verify pass with zero DFlash2
/// proposal overhead.
pub(in super::super) const CHAIN32_MIN_CONTINUATION: usize = 16;

/// Zero-training 3-condition gate for solo CUDA Chain-32 verify (`T = 17..=32`):
/// 1. Previous solo cycle accepted its full offered chain (`prev_full_accept`).
/// 2. SAM suffix match length reached [`LookupIndex::MAX_MATCH`] (`>= 64`).
/// 3. At least [`CHAIN32_MIN_CONTINUATION`] (`16`) valid continuation tokens are
///    available (`chain_len in 16..=31`, bounded by `req_max_nodes - 1`,
///    `max_depth`, `avail_window - 1`, and `vocab_size`, stopping at the first
///    known stop token so we never speculate past EOS).
///
/// Returns `Some((match_len, chain_tokens))` where `chain_tokens[0] == anchor`
/// and `chain_tokens.len() in 17..=32`.
#[allow(clippy::too_many_arguments)]
pub fn plan_solo_chain32(
    chain32_enabled: bool,
    lookup_enabled: bool,
    tree_fixed_max_nodes: Option<usize>,
    prev_full_accept: bool,
    lookup_index: &LookupIndex,
    anchor: u32,
    req_max_nodes: usize,
    max_depth: usize,
    avail_window: usize,
    vocab_size: usize,
    stop_tokens: &[u32],
) -> Option<(usize, Vec<u32>)> {
    if !chain32_enabled || !lookup_enabled || tree_fixed_max_nodes.is_some() || !prev_full_accept {
        return None;
    }
    let max_chain_tokens = req_max_nodes
        .min(VERIFY_LANE_MAX_TOTAL_ROWS)
        .min(avail_window)
        .saturating_sub(1)
        .min(max_depth)
        .min(MAX_LOOKUP_CHAIN_32);
    if max_chain_tokens < CHAIN32_MIN_CONTINUATION {
        return None;
    }
    let (match_len, mut proposals) = lookup_index.propose_chain(max_chain_tokens);
    if match_len < LookupIndex::MAX_MATCH {
        return None;
    }
    if !stop_tokens.is_empty()
        && let Some(eos_idx) = proposals.iter().position(|t| stop_tokens.contains(t))
    {
        // Row `eos_idx` already predicts the stop token as its bonus token;
        // do not append the stop token itself as a wasted post-EOS forward row.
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

/// Ticket variant held by an open uncommitted scheduled solo CUDA cycle:
/// either a standard `<= 16`-node [`TreeVerifyTicket`] or a 1D Chain-32
/// (`T = 17..=32`) [`VerifyLaneTicket`].
pub(in super::super::super) enum SoloPendingTicket {
    Tree {
        is_chain: bool,
        ticket: TreeVerifyTicket,
    },
    Chain32 {
        ticket: VerifyLaneTicket,
    },
}

/// Open uncommitted scheduled solo CUDA VerifyTree (or Chain-32) cycle held on [`super::DraftSlot`].
pub(in super::super::super) struct PendingScheduledSoloTree {
    pub(in super::super::super) seq_id: SeqId,
    pub(in super::super::super) position: usize,
    pub(in super::super::super) offered_depth: usize,
    pub(in super::super::super) ticket: SoloPendingTicket,
    pub(in super::super::super) taps: Vec<TappedRows>,
}

/// Per-lane open uncommitted entry inside [`PendingScheduledMultiLaneTree`].
pub(in super::super::super) struct PendingScheduledMultiLaneTreeEntry {
    pub(in super::super::super) seq_id: SeqId,
    pub(in super::super::super) position: usize,
    pub(in super::super::super) is_chain: bool,
    pub(in super::super::super) ticket: TreeVerifyTicket,
    pub(in super::super::super) taps: Vec<TappedRows>,
}

/// Open uncommitted scheduled multi-lane CUDA VerifyTree wave held on [`super::DraftSlot`].
pub(in super::super::super) struct PendingScheduledMultiLaneTree {
    pub(in super::super::super) wave_lanes: usize,
    pub(in super::super::super) lanes:
        std::collections::HashMap<SeqId, PendingScheduledMultiLaneTreeEntry>,
}

impl PendingScheduledMultiLaneTree {
    pub(super) fn seq_ids(&self) -> Vec<SeqId> {
        self.lanes.keys().copied().collect()
    }
}

pub(super) fn env_flag_default(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let trimmed = v.trim();
            if trimmed.eq_ignore_ascii_case("0")
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("no")
            {
                false
            } else if trimmed.eq_ignore_ascii_case("1")
                || trimmed.eq_ignore_ascii_case("true")
                || trimmed.eq_ignore_ascii_case("on")
                || trimmed.eq_ignore_ascii_case("yes")
            {
                true
            } else {
                default
            }
        }
        Err(_) => default,
    }
}

/// Read a single row (`<= 2 KiB`) from Layer 39's already-evaluated
/// [`PagedQsaBlockSelection`] when a lane is ready for a 16K archive virtual
/// window refresh (at most once per 128 committed tokens).
///
/// Returns `Ok(None)` when the row fell back to dense attention or selected
/// zero blocks.
fn extract_row_qsa_blocks(
    sel: &crate::kernels::qwen4::PagedQsaBlockSelection,
    row: usize,
) -> Result<Option<Vec<i32>>> {
    let row_is_dense = sel.row_is_dense.to_int32()?;
    let num_selected = sel.num_selected.to_int32()?;
    let Some(&dense_flag) = row_is_dense.get(row) else {
        return Ok(None);
    };
    let Some(&n_sel) = num_selected.get(row) else {
        return Ok(None);
    };
    if dense_flag != 0 || n_sel <= 0 {
        return Ok(None);
    }
    let row_i64 = row as i64;
    let max_cols = sel.block_ids.shape_at(1)?;
    let cols = i64::from(n_sel).min(max_cols);
    if cols <= 0 {
        return Ok(None);
    }
    let row_slice = sel.block_ids.slice(&[row_i64, 0], &[row_i64 + 1, cols])?;
    let vals = row_slice.to_int32()?;
    Ok(Some(vals.as_ref().to_vec()))
}

/// Per-turn scheduled solo VerifyTree phase timing & acceptance stats, printed
/// on `end_draft_turn` when `MLX_QWEN4_TREE_STATS=1`.
#[derive(Default)]
pub(in super::super::super) struct SoloTreeStats {
    cycles: usize,
    chain32_cycles: usize,
    nodes_sum: usize,
    accepted_sum: usize,
    noncontig_commits: usize,
    propose_ms: f64,
    verify_ms: f64,
    commit_ms: f64,
    archive_refreshes: u64,
    archive_retrieved_blocks_sum: u64,
}

impl SoloTreeStats {
    pub(super) fn record_verify(&mut self, tree_nodes: usize, propose_ms: f64, verify_ms: f64) {
        self.cycles += 1;
        self.nodes_sum += tree_nodes;
        self.propose_ms += propose_ms;
        self.verify_ms += verify_ms;
    }

    pub(super) fn record_verify_chain32(&mut self, chain_nodes: usize, verify_ms: f64) {
        self.cycles += 1;
        self.chain32_cycles += 1;
        self.nodes_sum += chain_nodes;
        self.verify_ms += verify_ms;
    }

    pub(super) fn record_commit(&mut self, accepted: usize, noncontig: bool, commit_ms: f64) {
        self.accepted_sum += accepted;
        if noncontig {
            self.noncontig_commits += 1;
        }
        self.commit_ms += commit_ms;
    }

    pub(super) fn record_archive_refresh(&mut self, retrieved_blocks: usize) {
        self.archive_refreshes += 1;
        self.archive_retrieved_blocks_sum += retrieved_blocks as u64;
    }

    pub(super) fn print_and_reset(&mut self, cost: &TreeCostModel, fixed: Option<usize>) {
        if self.cycles > 0 && env_flag_default("MLX_QWEN4_TREE_STATS", false) {
            let c = self.cycles as f64;
            let avg_ret_blk = if self.archive_refreshes > 0 {
                self.archive_retrieved_blocks_sum as f64 / self.archive_refreshes as f64
            } else {
                0.0
            };
            eprintln!(
                "[qwen4-solo-tree-stats] cycles={} chain32={} mean_T={:.2} mean_acc={:.2} noncontig={} propose_ms={:.2} verify_ms={:.2} commit_ms={:.2} cost=({:.1}+{:.2}*T) fixed={:?} arch_ref={} avg_ret_blk={:.1}",
                self.cycles,
                self.chain32_cycles,
                self.nodes_sum as f64 / c,
                self.accepted_sum as f64 / c,
                self.noncontig_commits,
                self.propose_ms / c,
                self.verify_ms / c,
                self.commit_ms / c,
                cost.base_ms,
                cost.slope_ms,
                fixed,
                self.archive_refreshes,
                avg_ret_blk,
            );
        }
        *self = Self::default();
    }
}

#[derive(Clone, Copy)]
struct MultiTreeLaneStats {
    waves: usize,
    total_nodes_sum: usize,
    accepted_sum: usize,
    committed_lanes: usize,
    noncontig_commits: usize,
    propose_ms: f64,
    verify_ms: f64,
    commit_ms: f64,
    archive_refreshes: u64,
    archive_retrieved_blocks_sum: u64,
    last_cost: TreeCostModel,
}

impl Default for MultiTreeLaneStats {
    fn default() -> Self {
        Self {
            waves: 0,
            total_nodes_sum: 0,
            accepted_sum: 0,
            committed_lanes: 0,
            noncontig_commits: 0,
            propose_ms: 0.0,
            verify_ms: 0.0,
            commit_ms: 0.0,
            archive_refreshes: 0,
            archive_retrieved_blocks_sum: 0,
            last_cost: TreeCostModel::QWEN4_MOE_DEFAULT,
        }
    }
}

/// Per-lane-count scheduled multi-lane VerifyTree phase timing & acceptance
/// stats, printed on `end_draft_turn` when `MLX_QWEN4_TREE_STATS=1`.
pub(in super::super::super) struct MultiTreeStats {
    by_lanes: [MultiTreeLaneStats; super::cost_model::MAX_LANES + 1],
}

impl Default for MultiTreeStats {
    fn default() -> Self {
        Self {
            by_lanes: [MultiTreeLaneStats::default(); super::cost_model::MAX_LANES + 1],
        }
    }
}

impl MultiTreeStats {
    pub(super) fn record_verify(
        &mut self,
        lanes: usize,
        total_nodes: usize,
        propose_ms: f64,
        verify_ms: f64,
        cost: TreeCostModel,
    ) {
        if let Some(entry) = self.by_lanes.get_mut(lanes) {
            entry.waves += 1;
            entry.total_nodes_sum += total_nodes;
            entry.propose_ms += propose_ms;
            entry.verify_ms += verify_ms;
            entry.last_cost = cost;
        }
    }

    pub(super) fn record_commit(
        &mut self,
        lanes: usize,
        accepted_sum: usize,
        committed_lanes: usize,
        noncontig_commits: usize,
        commit_ms: f64,
    ) {
        if let Some(entry) = self.by_lanes.get_mut(lanes) {
            entry.accepted_sum += accepted_sum;
            entry.committed_lanes += committed_lanes;
            entry.noncontig_commits += noncontig_commits;
            entry.commit_ms += commit_ms;
        }
    }

    pub(super) fn record_archive_refresh(&mut self, lanes: usize, retrieved_blocks: usize) {
        if let Some(entry) = self.by_lanes.get_mut(lanes) {
            entry.archive_refreshes += 1;
            entry.archive_retrieved_blocks_sum += retrieved_blocks as u64;
        }
    }

    pub(super) fn print_and_reset(&mut self, fixed: Option<usize>) {
        let enabled = env_flag_default("MLX_QWEN4_TREE_STATS", false);
        for (l, entry) in self.by_lanes.iter_mut().enumerate().skip(2) {
            if entry.waves > 0 {
                if enabled {
                    let w = entry.waves as f64;
                    let mean_wave_t = entry.total_nodes_sum as f64 / w;
                    let mean_t = mean_wave_t / (l as f64);
                    let mean_acc = if entry.committed_lanes > 0 {
                        entry.accepted_sum as f64 / (entry.committed_lanes as f64)
                    } else {
                        0.0
                    };
                    let avg_ret_blk = if entry.archive_refreshes > 0 {
                        entry.archive_retrieved_blocks_sum as f64 / entry.archive_refreshes as f64
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[qwen4-multi-tree-stats] L={l} waves={} mean_T={:.2} mean_wave_T={:.2} mean_acc={:.2} noncontig={} propose_ms={:.2} verify_ms={:.2} commit_ms={:.2} cost=({:.1}+{:.2}*T) fixed={:?} arch_ref={} avg_ret_blk={:.1}",
                        entry.waves,
                        mean_t,
                        mean_wave_t,
                        mean_acc,
                        entry.noncontig_commits,
                        entry.propose_ms / w,
                        entry.verify_ms / w,
                        entry.commit_ms / w,
                        entry.last_cost.base_ms,
                        entry.last_cost.slope_ms,
                        fixed,
                        entry.archive_refreshes,
                        avg_ret_blk,
                    );
                }
                *entry = MultiTreeLaneStats::default();
            }
        }
    }
}

/// Observe solo CUDA VerifyTree propose wall time and compute
/// `(fallback_cost_model, primary_cost_model, primary_cap)` with lightweight
/// early-width probing mirroring Metal's `plan_metal_tree_cost`.
fn plan_cuda_solo_tree_cost(
    wave_cost_model: &mut super::cost_model::WaveCostModel,
    propose_ms: f64,
    anchor_pos: usize,
    effective_cap: usize,
    fixed_max_nodes: Option<usize>,
) -> (TreeCostModel, TreeCostModel, usize) {
    wave_cost_model.observe_cuda_tree_propose(1, propose_ms);
    let tree_cost_model = wave_cost_model.tree_cost_model_for_lanes_ctx(1, anchor_pos);
    let explore_hint = if fixed_max_nodes.is_none()
        && !super::cost_model::WaveCostModel::tree_cost_model_has_env_override()
    {
        wave_cost_model.tree_explore_hint_for_ctx(effective_cap, anchor_pos)
    } else {
        super::cost_model::TreeExploreHint::None
    };
    let mut primary_cost_model = tree_cost_model;
    let primary_cap = match explore_hint {
        super::cost_model::TreeExploreHint::None => effective_cap,
        super::cost_model::TreeExploreHint::AtLeast(target) => {
            primary_cost_model.min_nodes =
                primary_cost_model.min_nodes.max(target.min(effective_cap));
            effective_cap
        }
        super::cost_model::TreeExploreHint::AtMost(target) => {
            effective_cap.min(target.max(primary_cost_model.min_nodes))
        }
    };
    (tree_cost_model, primary_cost_model, primary_cap)
}

pub(super) fn env_qwen4_tree_fixed_max_nodes() -> Option<usize> {
    std::env::var("MLX_QWEN4_TREE_MAX_NODES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, MAX_TREE_NODES))
}

impl DraftStepper<'_> {
    pub(super) fn print_tree_stats(&self) {
        if self.tree_cycles > 0
            && (std::env::var("MLX_QWEN4_TREE_STATS").is_ok()
                || std::env::var("MLX_DFLASH2_PHASE_TIME").is_ok())
        {
            let c = self.tree_cycles as f64;
            let avg_ret_blk = if self.tree_archive_refreshes > 0 {
                self.tree_archive_retrieved_blocks_sum as f64 / self.tree_archive_refreshes as f64
            } else {
                0.0
            };
            eprintln!(
                "[qwen4-tree-stats] cycles={} mean_T={:.2} mean_acc={:.2} noncontig={} lookup_acc={} propose_ms={:.2} verify_ms={:.2} cost=({:.1}+{:.2}*T) fixed={:?} arch_ref={} avg_ret_blk={:.1}",
                self.tree_cycles,
                self.tree_nodes_sum as f64 / c,
                self.tree_accepted_sum as f64 / c,
                self.tree_noncontig_commits,
                self.tree_lookup_accepted,
                (self.tree_propose_us as f64 / c) / 1000.0,
                (self.tree_verify_us as f64 / c) / 1000.0,
                self.tree_cost_model.base_ms,
                self.tree_cost_model.slope_ms,
                self.tree_fixed_max_nodes,
                self.tree_archive_refreshes,
                avg_ret_blk,
            );
        }
    }

    fn verify_tree_sampled_impl(
        &mut self,
        anchor: u32,
        max_nodes: usize,
        max_depth: usize,
        ctx: ActiveTreeVerifyContext,
    ) -> Result<DsparkTreeGreedyResult> {
        if !self.tree_enabled {
            return Err(Error::from_reason(
                "Qwen4 DFlash2 tree verification is not enabled on this stepper",
            ));
        }
        if self.verified.is_some() {
            return Err(Error::from_reason(
                "Qwen4 draft: the last verify was not committed",
            ));
        }
        let position = self.decoder.history.len();
        if usize::try_from(self.context.logical_len()).ok() != Some(position) {
            return Err(Error::from_reason(format!(
                "Qwen4 draft tree: context ends at {}, target at {position}",
                self.context.logical_len()
            )));
        }
        let avail_window = self.decoder.context_window.saturating_sub(position);
        if avail_window == 0 {
            return Err(Error::from_reason(
                "Qwen4 draft sampled tree: flat context window exhausted",
            ));
        }

        let t_propose = std::time::Instant::now();
        let draft_slots = self.draft.config.block_size;
        let (candidates, scores) = self.draft.propose_tree_lattice_arrays_embedded(
            &mut self.decoder.draft_view_with_limit(None),
            self.context,
            anchor,
            draft_slots,
        )?;
        let lattice = self
            .draft
            .lattice_from_arrays(&candidates, &scores, draft_slots)?;
        let lattice_propose_ms = t_propose.elapsed().as_secs_f64() * 1e3;
        let lookup = prepare_tree_lookup(&self.lookup_index, self.lookup_enabled, max_depth);

        let temperature = ctx.sampling.temperature.unwrap_or(1.0) as f32;
        let max_cap = max_nodes.clamp(1, MAX_TREE_NODES).min(avail_window);
        let effective_cap = match self.tree_fixed_max_nodes {
            Some(fixed) => max_cap.min(fixed).max(1),
            None => max_cap,
        };
        let (tree_cost_model, primary_cost_model, primary_cap) = plan_cuda_solo_tree_cost(
            &mut self.wave_cost_model,
            lattice_propose_ms,
            position,
            effective_cap,
            self.tree_fixed_max_nodes,
        );
        self.tree_cost_model = tree_cost_model;
        let primary_cost_opt = self
            .tree_fixed_max_nodes
            .is_none()
            .then_some(&primary_cost_model);
        let cost_opt = self
            .tree_fixed_max_nodes
            .is_none()
            .then_some(&tree_cost_model);

        // Plan tree width deterministically BEFORE seeding/touching RNG so no
        // branch size depends on RNG draws under tight context caps.
        let mut planned_nodes = plan_sampled_verify_tree_size(
            anchor,
            &lattice,
            &lookup,
            primary_cap,
            temperature,
            &self.verify_budget,
            &self.lookup_acceptance,
            primary_cost_opt,
        );
        if self.decoder.paged.is_some() {
            let mut reserved = false;
            for candidate_cap in [planned_nodes, 8, 4, 1] {
                if candidate_cap > planned_nodes {
                    continue;
                }
                let want = if candidate_cap == planned_nodes {
                    planned_nodes
                } else {
                    plan_sampled_verify_tree_size(
                        anchor,
                        &lattice,
                        &lookup,
                        effective_cap.min(candidate_cap),
                        temperature,
                        &self.verify_budget,
                        &self.lookup_acceptance,
                        cost_opt,
                    )
                };
                if let Some(barrier) = self.barrier.as_mut() {
                    barrier.ensure_kv_headroom(self.decoder, position.saturating_add(want))?;
                }
                if let Some(adapter) = self.decoder.paged.as_mut()
                    && adapter.reserve_rows(want as u32).is_ok()
                {
                    planned_nodes = want;
                    reserved = true;
                    break;
                }
            }
            if !reserved {
                return Err(Error::from_reason(
                    "Qwen4 draft sampled tree: paged KV pool has no headroom",
                ));
            }
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(ctx.cycle_seed);
        let sampled_tree = build_sampled_verify_tree_with_budget(
            anchor,
            &lattice,
            &lookup,
            planned_nodes,
            temperature,
            &self.verify_budget,
            &self.lookup_acceptance,
            &mut rng,
        );
        let views = sampled_tree.tree.to_device_views()?;
        let propose_us = t_propose.elapsed().as_micros() as u64;

        let t_verify = std::time::Instant::now();
        let (logits, ticket) = self
            .decoder
            .verify_tree_deferred(&sampled_tree.tree, &views)?;
        let verify_forward_ms = t_verify.elapsed().as_secs_f64() * 1e3;
        let tree_nodes = sampled_tree.tree.len();

        let mut verify_eval_ms = 0.0;
        let drawn_tokens: Vec<i32> = match (|| -> Result<Vec<i32>> {
            let masked_logits = if let Some(open_id) = ctx.suppressed_open_token {
                mask_suppressed_token(&logits, open_id)?
            } else {
                logits
            };
            let drawn_arr =
                submit_sampled_tree_rows(&masked_logits, &sampled_tree, ctx.sampling, &mut rng)?;
            let eval_started = std::time::Instant::now();
            MxArray::eval_arrays_with_context(&[&drawn_arr], "qwen4::tree_sampled_accept")?;
            verify_eval_ms = eval_started.elapsed().as_secs_f64() * 1e3;
            let raw = drawn_arr.to_int32()?;
            if raw.len() != tree_nodes {
                return Err(Error::from_reason(format!(
                    "Qwen4 DFlash2 sampled tree drawn len {} != tree length {tree_nodes}",
                    raw.len()
                )));
            }
            Ok(raw.as_ref().to_vec())
        })() {
            Ok(ids) => ids,
            Err(err) => {
                self.decoder.abort_tree_deferred(ticket);
                return Err(err);
            }
        };
        let verify_us = t_verify.elapsed().as_micros() as u64;
        self.decoder.weights.live.record_solo_tree(
            tree_nodes,
            propose_us as f64 / 1000.0,
            verify_us as f64 / 1000.0,
            verify_forward_ms,
            verify_eval_ms,
        );
        self.wave_cost_model.observe_cuda_tree_verify(
            1,
            tree_nodes,
            verify_us as f64 / 1000.0,
            position,
        );
        self.tree_cost_model = self
            .wave_cost_model
            .tree_cost_model_for_lanes_ctx(1, position);

        let (walk, lookup_accepted) = match finalize_sampled_tree_walk(
            &sampled_tree.tree,
            &drawn_tokens,
            &ctx.stop_tokens,
            &lookup,
            &lattice,
            &mut self.verify_budget,
            &mut self.lookup_acceptance,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                self.decoder.abort_tree_deferred(ticket);
                return Err(err);
            }
        };
        self.tree_lookup_accepted += lookup_accepted;

        let is_chain = sampled_tree.tree.is_chain();
        let draft_count = sampled_tree
            .tree
            .depth
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(0) as usize;
        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
        self.tree_cycles += 1;
        self.tree_nodes_sum += tree_nodes;
        self.tree_accepted_sum += walk.emitted_tokens.len();
        self.tree_propose_us += propose_us;
        self.tree_verify_us += verify_us;

        self.verified = Some(Verified::TreeDeferred {
            position,
            is_chain,
            ticket,
        });
        Ok(DsparkTreeGreedyResult {
            accepted_nodes: walk.accepted_nodes,
            emitted_tokens: walk.emitted_tokens,
            is_contiguous_prefix: walk.is_contiguous_prefix,
            draft_count,
            tree_nodes,
            accepted_draft_count,
        })
    }

    pub(super) fn verify_tree_greedy_impl(
        &mut self,
        anchor: u32,
        max_nodes: usize,
        max_depth: usize,
    ) -> Result<DsparkTreeGreedyResult> {
        let suppressed_open = match active_tree_verify_context() {
            Some(ctx) if ctx.is_sampled => {
                return self.verify_tree_sampled_impl(anchor, max_nodes, max_depth, ctx);
            }
            Some(ctx) => ctx.suppressed_open_token,
            None => None,
        };

        if !self.tree_enabled {
            return Err(Error::from_reason(
                "Qwen4 DFlash2 tree verification is not enabled on this stepper",
            ));
        }
        if self.verified.is_some() {
            return Err(Error::from_reason(
                "Qwen4 draft: the last verify was not committed",
            ));
        }
        let position = self.decoder.history.len();
        if usize::try_from(self.context.logical_len()).ok() != Some(position) {
            return Err(Error::from_reason(format!(
                "Qwen4 draft tree: context ends at {}, target at {position}",
                self.context.logical_len()
            )));
        }
        let avail_window = self.decoder.context_window.saturating_sub(position);
        if avail_window == 0 {
            return Err(Error::from_reason(
                "Qwen4 draft tree: flat context window exhausted",
            ));
        }

        let t_propose = std::time::Instant::now();
        let draft_slots = self.draft.config.block_size;
        let (candidates, scores) = self.draft.propose_tree_lattice_arrays_embedded(
            &mut self.decoder.draft_view_with_limit(None),
            self.context,
            anchor,
            draft_slots,
        )?;

        let lookup = prepare_tree_lookup(&self.lookup_index, self.lookup_enabled, max_depth);
        let max_cap = max_nodes.clamp(1, MAX_TREE_NODES).min(avail_window);

        enum TreeLookupBacking {
            Lattice(DraftLattice),
            Agreements(Vec<LookupAgreement>),
        }

        // Optional GPU `select_tree_cuda` when a fixed tree width is pinned and
        // `MLX_QWEN4_GPU_TREE=1`; otherwise evaluate the 7.6 KB lattice on host
        // and run MoE-cost-aware adaptive sizing `T* = argmax E[T] / Cost(T)`
        // (or fixed-width `build_verify_tree` when `MLX_QWEN4_TREE_MAX_NODES` is set).
        let (tree, views, lookup_backing) = if let Some(fixed) = self.tree_fixed_max_nodes
            && self.gpu_tree_enabled
            && crate::accelerator::cuda_ops_available()
        {
            let node_budget = max_cap.min(fixed);
            if let Some(sel) = select_tree_gpu(
                &candidates,
                &scores,
                &lookup,
                &self.lookup_acceptance,
                &self.verify_budget,
                anchor,
                node_budget,
            )? {
                MxArray::eval_arrays_with_context(
                    &[&sel.tree_tokens, &sel.parent, &sel.node_meta],
                    "qwen4::gpu_tree_select",
                )?;
                let raw_tokens = sel.tree_tokens.to_uint32()?.to_vec();
                let raw_parent = sel.parent.to_int32()?.to_vec();
                let raw_meta = sel.node_meta.to_float32()?.to_vec();
                let (tree, agreements, _) =
                    VerifyTree::from_gpu_readback(&raw_tokens, &raw_parent, &raw_meta)?;
                let views = if tree.len() == node_budget {
                    TreeDeviceViews {
                        depths_i32: sel.depths,
                        mask_u32: sel.ancestors_mask,
                        parent_i32: sel.parent,
                        conv_taps_i32: sel.conv_taps,
                        tree_len: node_budget,
                    }
                } else {
                    tree.to_device_views()?
                };
                (tree, views, TreeLookupBacking::Agreements(agreements))
            } else {
                let lattice = self
                    .draft
                    .lattice_from_arrays(&candidates, &scores, draft_slots)?;
                let tree = build_verify_tree(
                    anchor,
                    &lattice,
                    &lookup.proposals,
                    lookup.match_len,
                    node_budget,
                    Some(lookup.eff_max_depth),
                    false,
                    &self.verify_budget,
                    &self.lookup_acceptance,
                );
                let views = tree.to_device_views()?;
                (tree, views, TreeLookupBacking::Lattice(lattice))
            }
        } else {
            let lattice = self
                .draft
                .lattice_from_arrays(&candidates, &scores, draft_slots)?;
            let lattice_propose_ms = t_propose.elapsed().as_secs_f64() * 1e3;
            let (tree_cost_model, primary_cost_model, primary_cap) = plan_cuda_solo_tree_cost(
                &mut self.wave_cost_model,
                lattice_propose_ms,
                position,
                max_cap,
                self.tree_fixed_max_nodes,
            );
            self.tree_cost_model = tree_cost_model;
            let tree = if let Some(fixed) = self.tree_fixed_max_nodes {
                build_verify_tree(
                    anchor,
                    &lattice,
                    &lookup.proposals,
                    lookup.match_len,
                    max_cap.min(fixed),
                    Some(lookup.eff_max_depth),
                    false,
                    &self.verify_budget,
                    &self.lookup_acceptance,
                )
            } else {
                build_verify_tree_cost_aware(
                    anchor,
                    &lattice,
                    &lookup.proposals,
                    lookup.match_len,
                    primary_cap,
                    Some(lookup.eff_max_depth),
                    false,
                    &self.verify_budget,
                    &self.lookup_acceptance,
                    &primary_cost_model,
                )
            };
            let views = tree.to_device_views()?;
            (tree, views, TreeLookupBacking::Lattice(lattice))
        };
        let propose_us = t_propose.elapsed().as_micros() as u64;
        if self.tree_fixed_max_nodes.is_some()
            && self.gpu_tree_enabled
            && crate::accelerator::cuda_ops_available()
        {
            self.wave_cost_model
                .observe_cuda_tree_propose(1, propose_us as f64 / 1000.0);
        }

        let (tree, views) = if self.decoder.paged.is_some() {
            let want = tree.len();
            if let Some(barrier) = self.barrier.as_mut() {
                barrier.ensure_kv_headroom(self.decoder, position.saturating_add(want))?;
            }
            let ok = self
                .decoder
                .paged
                .as_mut()
                .is_some_and(|adapter| adapter.reserve_rows(want as u32).is_ok());
            if ok {
                (tree, views)
            } else {
                // Shrink tree to fit remaining paged headroom (down to root-only).
                let mut chosen: Option<(VerifyTree, TreeDeviceViews)> = None;
                let lattice_opt = match &lookup_backing {
                    TreeLookupBacking::Lattice(l) => Some(l),
                    TreeLookupBacking::Agreements(_) => None,
                };
                for fallback in [8usize, 4, 1] {
                    if fallback >= want {
                        continue;
                    }
                    if let Some(barrier) = self.barrier.as_mut() {
                        barrier
                            .ensure_kv_headroom(self.decoder, position.saturating_add(fallback))?;
                    }
                    if let Some(adapter) = self.decoder.paged.as_mut()
                        && adapter.reserve_rows(fallback as u32).is_ok()
                    {
                        let shrunk = if let Some(lat) = lattice_opt {
                            build_verify_tree(
                                anchor,
                                lat,
                                &lookup.proposals,
                                lookup.match_len,
                                fallback,
                                Some(lookup.eff_max_depth),
                                false,
                                &self.verify_budget,
                                &self.lookup_acceptance,
                            )
                        } else {
                            VerifyTree::from_chain(&[anchor])?
                        };
                        let sv = shrunk.to_device_views()?;
                        chosen = Some((shrunk, sv));
                        break;
                    }
                }
                chosen.ok_or_else(|| {
                    Error::from_reason("Qwen4 draft greedy tree: paged KV pool has no headroom")
                })?
            }
        } else {
            (tree, views)
        };

        let use_fused_greedy = suppressed_open.is_none() && self.decoder.supports_lm_head_greedy();
        let t_verify = std::time::Instant::now();
        let (out, ticket) =
            self.decoder
                .verify_tree_deferred_head(&tree, &views, use_fused_greedy)?;
        let verify_forward_ms = t_verify.elapsed().as_secs_f64() * 1e3;
        let mut verify_eval_ms = 0.0;
        let target_argmax: Vec<u32> = match (|| -> Result<Vec<u32>> {
            let argmax = if use_fused_greedy {
                if out.dtype()? == crate::array::DType::Int32 {
                    out
                } else {
                    out.astype(crate::array::DType::Int32)?
                }
            } else {
                let masked_logits = if let Some(open_id) = suppressed_open {
                    mask_suppressed_token(&out, open_id)?
                } else {
                    out
                };
                masked_logits
                    .argmax(-1, None)?
                    .astype(crate::array::DType::Int32)?
            };
            let eval_started = std::time::Instant::now();
            MxArray::eval_arrays_with_context(&[&argmax], "qwen4::tree_greedy_accept")?;
            verify_eval_ms = eval_started.elapsed().as_secs_f64() * 1e3;
            let raw = argmax.to_int32()?;
            if raw.len() != tree.len() {
                return Err(Error::from_reason(format!(
                    "Qwen4 DFlash2 tree argmax length {} != tree length {}",
                    raw.len(),
                    tree.len()
                )));
            }
            Ok(raw.as_ref().iter().map(|&v| v as u32).collect())
        })() {
            Ok(ids) => ids,
            Err(err) => {
                self.decoder.abort_tree_deferred(ticket);
                return Err(err);
            }
        };
        let verify_us = t_verify.elapsed().as_micros() as u64;
        self.decoder.weights.live.record_solo_tree(
            tree.len(),
            propose_us as f64 / 1000.0,
            verify_us as f64 / 1000.0,
            verify_forward_ms,
            verify_eval_ms,
        );
        self.wave_cost_model.observe_cuda_tree_verify(
            1,
            tree.len(),
            verify_us as f64 / 1000.0,
            position,
        );
        self.tree_cost_model = self
            .wave_cost_model
            .tree_cost_model_for_lanes_ctx(1, position);

        let lookup_source = match &lookup_backing {
            TreeLookupBacking::Lattice(lattice) => TreeLookupSource::Lattice(lattice),
            TreeLookupBacking::Agreements(agreements) => TreeLookupSource::Agreements(agreements),
        };
        let (walk, lookup_accepted) = finalize_tree_greedy_walk(
            &tree,
            &target_argmax,
            &lookup,
            lookup_source,
            &mut self.verify_budget,
            &mut self.lookup_acceptance,
        );
        self.tree_lookup_accepted += lookup_accepted;

        let is_chain = tree.is_chain();
        let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
        let tree_nodes = tree.len();
        self.tree_cycles += 1;
        self.tree_nodes_sum += tree_nodes;
        self.tree_accepted_sum += walk.emitted_tokens.len();
        self.tree_propose_us += propose_us;
        self.tree_verify_us += verify_us;

        self.verified = Some(Verified::TreeDeferred {
            position,
            is_chain,
            ticket,
        });
        Ok(DsparkTreeGreedyResult {
            accepted_nodes: walk.accepted_nodes,
            emitted_tokens: walk.emitted_tokens,
            is_contiguous_prefix: walk.is_contiguous_prefix,
            draft_count,
            tree_nodes,
            accepted_draft_count,
        })
    }

    pub(super) fn commit_tree_impl(
        &mut self,
        accepted_nodes: &[usize],
        is_contiguous_prefix: bool,
    ) -> Result<()> {
        let commit_started = std::time::Instant::now();
        let verified = self
            .verified
            .take()
            .ok_or_else(|| Error::from_reason("Qwen4 draft tree commit has no verify"))?;
        let Verified::TreeDeferred {
            position,
            is_chain,
            mut ticket,
        } = verified
        else {
            return Err(Error::from_reason(
                "Qwen4 draft tree commit called on a non-tree verify",
            ));
        };
        let keep = accepted_nodes.len();
        let total = ticket.tree_tokens.len();
        if keep == 0 {
            self.decoder.abort_tree_deferred(ticket);
            return Ok(());
        }
        if keep > total || accepted_nodes[0] != 0 || accepted_nodes.iter().any(|&idx| idx >= total)
        {
            self.decoder.abort_tree_deferred(ticket);
            return Err(Error::from_reason(format!(
                "Qwen4 draft tree commit invalid accepted_nodes {accepted_nodes:?} for T={total}"
            )));
        }
        let accepted_tokens: Vec<u32> = accepted_nodes
            .iter()
            .map(|&idx| ticket.tree_tokens[idx])
            .collect();
        if !is_contiguous_prefix {
            self.tree_noncontig_commits += 1;
        }
        let mut boundary_capture: Option<(usize, super::super::super::prefix_state::Cell)> = None;
        let stride = super::super::super::Inner::bf16_decode_checkpoint_stride();
        let end_len = position + keep;
        if self.exclusive_decode_checkpoint.is_some()
            && position / stride < end_len / stride
            && !end_len.is_multiple_of(stride)
        {
            let boundary = (end_len / stride) * stride;
            let keep_b = boundary - position;
            if super::exclusive_checkpoint_fits_live(self.decoder, boundary) {
                let grid = self.decoder.prefill_slice_size();
                if let Ok(Some(cell)) = self.decoder.cell_from_tree_prefix(
                    &ticket,
                    &accepted_nodes[..keep_b],
                    is_contiguous_prefix,
                    grid,
                ) {
                    boundary_capture = Some((boundary, cell));
                }
            }
        }
        let passes = self.decoder.take_hidden_taps();
        let rows = match tapped_tree_rows(&passes, position, accepted_nodes, is_contiguous_prefix) {
            Ok(rows) => rows,
            Err(err) => {
                self.decoder.abort_tree_deferred(ticket);
                return Err(err);
            }
        };
        drop(passes);
        let qsa_block_sel = ticket.qsa_block_selection.take();
        let last_accepted_row = accepted_nodes.last().copied().unwrap_or(0);
        self.decoder.commit_tree_deferred(
            ticket,
            accepted_nodes,
            is_contiguous_prefix,
            is_chain,
        )?;
        let mut refreshed_blocks: Option<usize> = None;
        let post_commit = (|| -> Result<()> {
            let fused = self.draft.fuse_context(&rows)?;
            self.context
                .append(self.draft, &fused, position as i32, &accepted_tokens)?;
            if self.context.needs_virtual_refresh()
                && let Some((ref sel, row_off)) = qsa_block_sel
            {
                match extract_row_qsa_blocks(sel, row_off + last_accepted_row)? {
                    Some(row_blocks) => {
                        if self
                            .context
                            .maybe_refresh_virtual_window(self.draft, &row_blocks)?
                        {
                            refreshed_blocks = Some(self.context.last_retrieved_blocks());
                        }
                    }
                    None => {
                        self.context.note_virtual_refresh_skipped();
                    }
                }
            }
            if let Some(adapter) = self.decoder.paged.as_ref() {
                let pool_writes = adapter.pending_pool_write_arrays_for_eval();
                if !pool_writes.is_empty() {
                    let refs: Vec<&MxArray> = pool_writes.iter().collect();
                    MxArray::async_eval_arrays_with_context(&refs, "qwen4::draft::commit_tree")?;
                }
            }
            if let Some(adapter) = self.decoder.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
            Ok(())
        })();
        if let Some(ret_blks) = refreshed_blocks {
            self.tree_archive_refreshes += 1;
            self.tree_archive_retrieved_blocks_sum += ret_blks as u64;
        }
        if let Err(err) = post_commit {
            crate::array::synchronize();
            if let Some(adapter) = self.decoder.paged.as_mut() {
                adapter.discard_pending_pool_writes();
            }
            return Err(err);
        }
        if let Some((cp_seq, cp_slot)) = self.exclusive_decode_checkpoint.as_mut() {
            if let Some((boundary, cell)) = boundary_capture {
                if cp_slot.as_ref().is_none_or(|(_, prev, _)| boundary > *prev) {
                    **cp_slot = Some((*cp_seq, boundary, cell));
                }
            } else if end_len > 0
                && end_len.is_multiple_of(stride)
                && cp_slot.as_ref().is_none_or(|(_, prev, _)| end_len > *prev)
                && super::exclusive_checkpoint_fits_live(self.decoder, end_len)
            {
                let grid = self.decoder.prefill_slice_size();
                if let Ok(Some(cell)) = self.decoder.cell(grid) {
                    **cp_slot = Some((*cp_seq, end_len, cell));
                }
            }
        }
        // Leave commit + context append lazy on CUDA: `eval_boundary` flushes
        // caches + context + boundary token asynchronously via `cuda_async_eval`,
        // overlapping commit with the next cycle's draft proposal.
        self.decoder
            .weights
            .live
            .record_solo_tree_commit(commit_started.elapsed().as_secs_f64() * 1e3);
        Ok(())
    }
}

impl super::super::super::Inner {
    fn scheduled_solo_tree_eligible(
        &self,
        req: &ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Option<bool> {
        if self.decoder.paged.is_none()
            || !self.decoder.weights.plan.direct
            || self.mtp.has_any_pending()
            || !super::cuda_tree_capable(&self.decoder)
            || req.max_nodes < 2
            || req.max_depth < 1
        {
            return None;
        }
        if req.params.repetition_penalty != 1.0
            || req.params.presence_penalty != 0.0
            || req.params.frequency_penalty != 0.0
        {
            return None;
        }
        let temperature = req
            .params
            .sampling_config
            .unwrap_or_default()
            .temperature
            .unwrap_or(1.0);
        let greedy = is_greedy_temperature(temperature);
        if !greedy && !sampled_tree_params_supported(req.params) {
            return None;
        }
        let slot = self.draft.as_ref()?;
        let full_depth = (super::DRAFT_VERIFY_ROWS - 1).min(slot.model.config.block_size.max(1));
        if req.params.mtp_depth < full_depth {
            return None;
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if slot.forced.is_some()
            || slot.drawn.is_some()
            || slot.drawn_once.is_some()
            || slot.confidence.is_some()
            || slot.capture_context
        {
            return None;
        }
        if !slot.tree_enabled
            || slot.pending_solo_tree.is_some()
            || slot.pending_multi_lane_tree.is_some()
            || slot.pending_multi_lane_tree_metal.is_some()
        {
            return None;
        }
        let lane = slot.lanes.get(&req.seq_id)?;
        if !lane.active_turn || lane.pre_propose_rollback.is_some() {
            return None;
        }
        let pos = req.first_position as usize;
        if self.decoder.context_window.saturating_sub(pos) < 2 {
            return None;
        }
        let state_ok = if self.active_seq == Some(req.seq_id) {
            self.decoder.history.len() == pos && !self.decoder.has_media_rope()
        } else if let Some(st) = self.rows.get(&req.seq_id) {
            st.history.len() == pos && st.positions.is_empty() && st.rope_delta == 0
        } else {
            false
        };
        if !state_ok {
            return None;
        }
        let adapter = self.decoder.paged.as_ref()?;
        if adapter
            .request_tokens_for(req.seq_id)
            .is_none_or(|toks| toks.len() != pos)
        {
            return None;
        }
        Some(greedy)
    }

    /// Scheduled solo (`L == 1`) paged BF16 CUDA DFlash2 VerifyTree (`M <= 16`,
    /// both greedy and sampled). Returns `Ok(None)` cleanly BEFORE touching
    /// `req.rng` or KV whenever any precondition misses so the scheduler falls
    /// straight through to the 1D speculative wave.
    pub(in super::super::super) fn try_verify_scheduled_solo_tree_impl(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        let Some(greedy) = self.scheduled_solo_tree_eligible(&req) else {
            return Ok(None);
        };
        let position = req.first_position as usize;
        let seq_id = req.seq_id;
        let anchor = req.anchor;
        let max_depth = req.max_depth;
        let sampling_cfg = req.params.sampling_config.unwrap_or_default();
        let temperature = sampling_cfg.temperature.unwrap_or(1.0) as f32;
        let suppressed_open_token = req.suppressed_open_token;
        let stop_tokens = req.stop_tokens;
        let token_history = req.token_history;
        let req_max_nodes = req.max_nodes;
        let rng = req.rng;

        self.in_decode_pass(|inner| {
            inner.activate_paged_seq(seq_id)?;
            inner.drain_active_taps_to_lane(seq_id);
            let seq_salt = inner.resolved_seq_cache_salt(seq_id, Some(req.params.cache_salt));
            let (draft_model, tree_fixed_max_nodes, lookup_enabled, chain32_plan) = {
                let slot = inner.draft.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                })?;
                let lane = slot.lanes.get_mut(&seq_id).ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled solo tree missing draft lane")
                })?;
                let passes = std::mem::take(&mut lane.pending_taps);
                if (!passes.is_empty()
                    || usize::try_from(lane.context.logical_len()).ok() != Some(position))
                    && super::follow_history(
                        &slot.model,
                        &mut lane.context,
                        &passes,
                        &inner.decoder.history,
                    )
                    .is_err()
                {
                    lane.context.reset();
                    return Ok(None);
                }
                if usize::try_from(lane.context.logical_len()).ok() != Some(position) {
                    return Ok(None);
                }
                if slot.lookup_enabled {
                    slot.adopt_matching_idle_lookup(seq_id, token_history, seq_salt);
                    let lane = slot.lanes.get_mut(&seq_id).ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled solo tree missing draft lane")
                    })?;
                    lane.lookup_index.sync_history(token_history);
                }
                let avail_window = inner.decoder.context_window.saturating_sub(position);
                let vocab_size = inner.decoder.config.vocab_size;
                let lane = slot.lanes.get(&seq_id).ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled solo tree missing draft lane")
                })?;
                let chain32_plan = plan_solo_chain32(
                    slot.chain32_enabled,
                    slot.lookup_enabled,
                    slot.tree_fixed_max_nodes,
                    lane.last_full_accept,
                    &lane.lookup_index,
                    anchor,
                    req_max_nodes,
                    max_depth,
                    avail_window,
                    vocab_size,
                    stop_tokens,
                );
                (
                    slot.model.clone(),
                    slot.tree_fixed_max_nodes,
                    slot.lookup_enabled,
                    chain32_plan,
                )
            };

            // Zero-training Single-Lane Chain-32 verify (`T = 17..=32`) on CUDA:
            // skips DFlash2 propose completely (`propose_ms = 0`) when the
            // 3-condition gate triggers and paged KV has headroom; falls straight
            // through to normal `<= 16`-node VerifyTree if KV reservation fails.
            if let Some((match_len, chain_tokens)) = chain32_plan
                && inner
                    .decoder
                    .paged
                    .as_mut()
                    .is_some_and(|a| a.reserve_rows(chain_tokens.len() as u32).is_ok())
            {
                let chain_len = chain_tokens.len();
                let draft_count = chain_len.saturating_sub(1);
                let capture_taps =
                    inner.draft.is_some() && inner.decoder.hidden_tap_layers().is_some();
                let state = inner.take_active_state(seq_id);
                let mut vlanes = [VerifyLane {
                    seq: seq_id,
                    tokens: chain_tokens.clone(),
                    state,
                    ticket: None,
                }];
                let use_fused_greedy = greedy
                    && suppressed_open_token.is_none()
                    && inner.decoder.supports_lm_head_greedy();
                let verify_started = std::time::Instant::now();
                let forward_res = if use_fused_greedy {
                    inner.decoder.verify_lanes_greedy(&mut vlanes, capture_taps)
                } else {
                    inner.decoder.verify_lanes(&mut vlanes, capture_taps)
                };
                let verify_forward_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                let [mut lane] = vlanes;
                inner.rows.insert(lane.seq, lane.state);
                let out = match forward_res {
                    Ok(out) => out,
                    Err(err) => {
                        if let Some(slot) = inner.draft.as_mut()
                            && let Some(draft_lane) = slot.lanes.get_mut(&seq_id)
                        {
                            draft_lane.last_full_accept = false;
                        }
                        return Err(err);
                    }
                };
                let mut ticket = match lane.ticket.take() {
                    Some(t) => t,
                    None => {
                        inner.abort_uncommitted_chain32(seq_id, chain_len);
                        return Err(Error::from_reason(
                            "Qwen4 Chain-32 verify_lanes did not produce a ticket",
                        ));
                    }
                };
                let taps: Vec<TappedRows> = ticket.taps.take().into_iter().collect();

                let mut verify_eval_ms = 0.0;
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
                            let masked_logits = if let Some(open_id) = suppressed_open_token {
                                mask_suppressed_token(&logits_2d, open_id)?
                            } else {
                                logits_2d
                            };
                            masked_logits
                                .argmax(-1, None)?
                                .astype(crate::array::DType::Int32)?
                        };
                        let eval_started = std::time::Instant::now();
                        MxArray::eval_arrays_with_context(
                            &[&argmax],
                            "qwen4::scheduled_solo_chain32_greedy",
                        )?;
                        verify_eval_ms = eval_started.elapsed().as_secs_f64() * 1e3;
                        let raw = argmax.to_int32()?;
                        if raw.len() != chain_len {
                            return Err(Error::from_reason(format!(
                                "Qwen4 scheduled solo Chain-32 argmax len {} != chain len {chain_len}",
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
                            if stop_tokens.contains(&tok) {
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
                        let masked_logits = if let Some(open_id) = suppressed_open_token {
                            mask_suppressed_token(&logits_2d, open_id)?
                        } else {
                            logits_2d
                        };
                        let drawn_arr = submit_sampled_point_mass_chain_rows(
                            &masked_logits,
                            &chain_tokens,
                            sampling_cfg,
                            &mut *rng,
                        )?;
                        let eval_started = std::time::Instant::now();
                        MxArray::eval_arrays_with_context(
                            &[&drawn_arr],
                            "qwen4::scheduled_solo_chain32_sampled",
                        )?;
                        verify_eval_ms = eval_started.elapsed().as_secs_f64() * 1e3;
                        let raw = drawn_arr.to_int32()?;
                        if raw.len() != chain_len {
                            return Err(Error::from_reason(format!(
                                "Qwen4 scheduled solo Chain-32 sampled drawn len {} != chain len {chain_len}",
                                raw.len()
                            )));
                        }
                        let walked = walk_sampled_chain(&chain_tokens, raw.as_ref(), stop_tokens)?;
                        Ok((
                            walked.walk.accepted_nodes,
                            walked.walk.emitted_tokens,
                            walked.trailing_empty_row_error,
                        ))
                    })()
                };
                let (accepted_nodes, emitted_tokens, trailing_empty_row_error) = match walk_res {
                    Ok(tuple) => tuple,
                    Err(err) => {
                        drop(ticket);
                        inner.abort_uncommitted_chain32(seq_id, chain_len);
                        return Err(err);
                    }
                };
                let accepted_draft_count = accepted_nodes.len().saturating_sub(1);
                let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                inner.decoder.weights.live.record_solo_tree(
                    chain_len,
                    0.0,
                    verify_ms,
                    verify_forward_ms,
                    verify_eval_ms,
                );
                if let Some(slot) = inner.draft.as_mut() {
                    if trailing_empty_row_error.is_none() && draft_count > 0 {
                        let agreements = vec![LookupAgreement::Unknown; draft_count];
                        slot.lookup_acceptance.observe(
                            !greedy,
                            match_len,
                            &agreements,
                            accepted_draft_count,
                        );
                    }
                    slot.solo_tree_stats
                        .record_verify_chain32(chain_len, verify_ms);
                    slot.pending_solo_tree = Some(PendingScheduledSoloTree {
                        seq_id,
                        position,
                        offered_depth: draft_count,
                        ticket: SoloPendingTicket::Chain32 { ticket },
                        taps,
                    });
                }
                return Ok(Some(ScheduledSoloTreeVerifyResult {
                    tree: DsparkTreeGreedyResult {
                        accepted_nodes,
                        emitted_tokens,
                        is_contiguous_prefix: true,
                        draft_count,
                        tree_nodes: chain_len,
                        accepted_draft_count,
                    },
                    trailing_empty_row_error,
                }));
            }

            let propose_started = std::time::Instant::now();
            let draft_slots = draft_model.config.block_size;
            let (candidates, scores) = {
                let slot = inner.draft.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                })?;
                let lane = slot.lanes.get_mut(&seq_id).ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled solo tree missing draft lane")
                })?;
                draft_model.propose_tree_lattice_arrays_embedded(
                    &mut inner.decoder.draft_view_with_limit(None),
                    &mut lane.context,
                    anchor,
                    draft_slots,
                )?
            };
            let lattice = draft_model.lattice_from_arrays(&candidates, &scores, draft_slots)?;
            let lattice_propose_ms = propose_started.elapsed().as_secs_f64() * 1e3;

            let avail_window = inner.decoder.context_window.saturating_sub(position);
            // Bound `cap` by `max_depth + 1` so `tree.len() <= remaining` ALWAYS holds.
            let max_cap = req_max_nodes
                .min(max_depth.saturating_add(1))
                .min(avail_window)
                .clamp(1, MAX_TREE_NODES);
            let effective_cap = match tree_fixed_max_nodes {
                Some(fixed) => max_cap.min(fixed).max(1),
                None => max_cap,
            };
            let (tree_cost_model, primary_cost_model, primary_cap) = {
                let slot = inner.draft.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                })?;
                let planned = plan_cuda_solo_tree_cost(
                    &mut slot.cost_model,
                    lattice_propose_ms,
                    position,
                    effective_cap,
                    tree_fixed_max_nodes,
                );
                slot.tree_cost_model = planned.0;
                planned
            };
            let primary_cost_opt = tree_fixed_max_nodes.is_none().then_some(&primary_cost_model);
            let cost_opt = tree_fixed_max_nodes.is_none().then_some(&tree_cost_model);
            let lookup = {
                let slot = inner.draft.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                })?;
                let lane = slot.lanes.get(&seq_id).ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled solo tree missing draft lane")
                })?;
                prepare_tree_lookup(&lane.lookup_index, lookup_enabled, max_depth)
            };

            if greedy {
                let mut tree = {
                    let slot = inner.draft.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                    })?;
                    if let Some(fixed) = tree_fixed_max_nodes {
                        build_verify_tree(
                            anchor,
                            &lattice,
                            &lookup.proposals,
                            lookup.match_len,
                            max_cap.min(fixed),
                            Some(lookup.eff_max_depth.min(max_depth)),
                            false,
                            &slot.verify_budget,
                            &slot.lookup_acceptance,
                        )
                    } else {
                        build_verify_tree_cost_aware(
                            anchor,
                            &lattice,
                            &lookup.proposals,
                            lookup.match_len,
                            primary_cap,
                            Some(lookup.eff_max_depth.min(max_depth)),
                            false,
                            &slot.verify_budget,
                            &slot.lookup_acceptance,
                            &primary_cost_model,
                        )
                    }
                };
                let mut reserved = inner
                    .decoder
                    .paged
                    .as_mut()
                    .is_some_and(|a| a.reserve_rows(tree.len() as u32).is_ok());
                if !reserved && tree.len() > 1 {
                    for fallback in [8usize, 4, 1] {
                        if fallback >= tree.len() {
                            continue;
                        }
                        if inner
                            .decoder
                            .paged
                            .as_mut()
                            .is_some_and(|a| a.reserve_rows(fallback as u32).is_ok())
                        {
                            let slot = inner.draft.as_ref().ok_or_else(|| {
                                Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                            })?;
                            tree = build_verify_tree(
                                anchor,
                                &lattice,
                                &lookup.proposals,
                                lookup.match_len,
                                fallback,
                                Some(lookup.eff_max_depth.min(max_depth)),
                                false,
                                &slot.verify_budget,
                                &slot.lookup_acceptance,
                            );
                            reserved = true;
                            break;
                        }
                    }
                }
                if !reserved {
                    return Ok(None);
                }
                let views = tree.to_device_views()?;
                let propose_ms = propose_started.elapsed().as_secs_f64() * 1e3;
                let use_fused_greedy =
                    suppressed_open_token.is_none() && inner.decoder.supports_lm_head_greedy();
                let verify_started = std::time::Instant::now();
                let (out, ticket) = inner
                    .decoder
                    .verify_tree_deferred_head(&tree, &views, use_fused_greedy)?;
                let verify_forward_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                let mut verify_eval_ms = 0.0;
                let target_argmax: Vec<u32> = match (|| -> Result<Vec<u32>> {
                    let argmax = if use_fused_greedy {
                        if out.dtype()? == crate::array::DType::Int32 {
                            out
                        } else {
                            out.astype(crate::array::DType::Int32)?
                        }
                    } else {
                        let masked_logits = if let Some(open_id) = suppressed_open_token {
                            mask_suppressed_token(&out, open_id)?
                        } else {
                            out
                        };
                        masked_logits
                            .argmax(-1, None)?
                            .astype(crate::array::DType::Int32)?
                    };
                    let eval_started = std::time::Instant::now();
                    MxArray::eval_arrays_with_context(
                        &[&argmax],
                        "qwen4::scheduled_solo_tree_greedy",
                    )?;
                    verify_eval_ms = eval_started.elapsed().as_secs_f64() * 1e3;
                    let raw = argmax.to_int32()?;
                    if raw.len() != tree.len() {
                        return Err(Error::from_reason(format!(
                            "Qwen4 scheduled solo tree argmax len {} != tree len {}",
                            raw.len(),
                            tree.len()
                        )));
                    }
                    Ok(raw.as_ref().iter().map(|&v| v as u32).collect())
                })() {
                    Ok(ids) => ids,
                    Err(err) => {
                        inner.decoder.abort_tree_deferred(ticket);
                        return Err(err);
                    }
                };
                let taps = inner.decoder.take_hidden_taps();
                let is_chain = tree.is_chain();
                let tree_nodes = tree.len();
                let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
                let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                inner.decoder.weights.live.record_solo_tree(
                    tree_nodes,
                    propose_ms,
                    verify_ms,
                    verify_forward_ms,
                    verify_eval_ms,
                );
                let (walk, _lookup_acc) = {
                    let slot = inner.draft.as_mut().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                    })?;
                    let pair = finalize_tree_greedy_walk(
                        &tree,
                        &target_argmax,
                        &lookup,
                        TreeLookupSource::Lattice(&lattice),
                        &mut slot.verify_budget,
                        &mut slot.lookup_acceptance,
                    );
                    slot.cost_model
                        .observe_cuda_tree_verify(1, tree_nodes, verify_ms, position);
                    slot.tree_cost_model = slot
                        .cost_model
                        .tree_cost_model_for_lanes_ctx(1, position);
                    slot.solo_tree_stats
                        .record_verify(tree_nodes, propose_ms, verify_ms);
                    slot.pending_solo_tree = Some(PendingScheduledSoloTree {
                        seq_id,
                        position,
                        offered_depth: draft_count,
                        ticket: SoloPendingTicket::Tree { is_chain, ticket },
                        taps,
                    });
                    pair
                };
                let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
                Ok(Some(ScheduledSoloTreeVerifyResult {
                    tree: DsparkTreeGreedyResult {
                        accepted_nodes: walk.accepted_nodes,
                        emitted_tokens: walk.emitted_tokens,
                        is_contiguous_prefix: walk.is_contiguous_prefix,
                        draft_count,
                        tree_nodes,
                        accepted_draft_count,
                    },
                    trailing_empty_row_error: None,
                }))
            } else {
                // Sampled solo tree: plan width deterministically BEFORE reserving or touching RNG!
                let mut planned_nodes = {
                    let slot = inner.draft.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                    })?;
                    plan_sampled_verify_tree_size(
                        anchor,
                        &lattice,
                        &lookup,
                        primary_cap,
                        temperature,
                        &slot.verify_budget,
                        &slot.lookup_acceptance,
                        primary_cost_opt,
                    )
                };
                let mut reserved = inner
                    .decoder
                    .paged
                    .as_mut()
                    .is_some_and(|a| a.reserve_rows(planned_nodes as u32).is_ok());
                if !reserved && planned_nodes > 1 {
                    for fallback in [8usize, 4, 1] {
                        if fallback >= planned_nodes {
                            continue;
                        }
                        let candidate = {
                            let slot = inner.draft.as_ref().ok_or_else(|| {
                                Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                            })?;
                            plan_sampled_verify_tree_size(
                                anchor,
                                &lattice,
                                &lookup,
                                effective_cap.min(fallback),
                                temperature,
                                &slot.verify_budget,
                                &slot.lookup_acceptance,
                                cost_opt,
                            )
                        };
                        if candidate >= planned_nodes {
                            continue;
                        }
                        if inner
                            .decoder
                            .paged
                            .as_mut()
                            .is_some_and(|a| a.reserve_rows(candidate as u32).is_ok())
                        {
                            planned_nodes = candidate;
                            reserved = true;
                            break;
                        }
                    }
                }
                if !reserved {
                    return Ok(None);
                }
                let sampled_tree = {
                    let slot = inner.draft.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                    })?;
                    build_sampled_verify_tree_with_budget(
                        anchor,
                        &lattice,
                        &lookup,
                        planned_nodes,
                        temperature,
                        &slot.verify_budget,
                        &slot.lookup_acceptance,
                        rng,
                    )
                };
                let views = sampled_tree.tree.to_device_views()?;
                let propose_ms = propose_started.elapsed().as_secs_f64() * 1e3;
                let verify_started = std::time::Instant::now();
                let tree_nodes = sampled_tree.tree.len();
                let (logits, ticket) = inner
                    .decoder
                    .verify_tree_deferred(&sampled_tree.tree, &views)?;
                let verify_forward_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                let mut verify_eval_ms = 0.0;
                let drawn_tokens: Vec<i32> = match (|| -> Result<Vec<i32>> {
                    let masked_logits = if let Some(open_id) = suppressed_open_token {
                        mask_suppressed_token(&logits, open_id)?
                    } else {
                        logits
                    };
                    let drawn_arr =
                        submit_sampled_tree_rows(&masked_logits, &sampled_tree, sampling_cfg, rng)?;
                    let eval_started = std::time::Instant::now();
                    MxArray::eval_arrays_with_context(
                        &[&drawn_arr],
                        "qwen4::scheduled_solo_tree_sampled",
                    )?;
                    verify_eval_ms = eval_started.elapsed().as_secs_f64() * 1e3;
                    let raw = drawn_arr.to_int32()?;
                    if raw.len() != tree_nodes {
                        return Err(Error::from_reason(format!(
                            "Qwen4 scheduled solo sampled tree drawn len {} != tree len {tree_nodes}",
                            raw.len()
                        )));
                    }
                    Ok(raw.as_ref().to_vec())
                })() {
                    Ok(ids) => ids,
                    Err(err) => {
                        inner.decoder.abort_tree_deferred(ticket);
                        return Err(err);
                    }
                };
                let walk_res = {
                    let slot = inner.draft.as_mut().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled solo tree missing draft slot")
                    })?;
                    finalize_sampled_tree_walk_deferred(
                        &sampled_tree.tree,
                        &drawn_tokens,
                        stop_tokens,
                        &lookup,
                        &lattice,
                        &mut slot.verify_budget,
                        &mut slot.lookup_acceptance,
                    )
                };
                let (walked, _lookup_acc) = match walk_res {
                    Ok(pair) => pair,
                    Err(err) => {
                        inner.decoder.abort_tree_deferred(ticket);
                        return Err(err);
                    }
                };
                let walk = walked.walk;
                let trailing_empty_row_error = walked.trailing_empty_row_error;
                let taps = inner.decoder.take_hidden_taps();
                let is_chain = sampled_tree.tree.is_chain();
                let draft_count = sampled_tree
                    .tree
                    .depth
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(0) as usize;
                let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
                let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                inner.decoder.weights.live.record_solo_tree(
                    tree_nodes,
                    propose_ms,
                    verify_ms,
                    verify_forward_ms,
                    verify_eval_ms,
                );
                if let Some(slot) = inner.draft.as_mut() {
                    slot.cost_model
                        .observe_cuda_tree_verify(1, tree_nodes, verify_ms, position);
                    slot.tree_cost_model = slot
                        .cost_model
                        .tree_cost_model_for_lanes_ctx(1, position);
                    slot.solo_tree_stats
                        .record_verify(tree_nodes, propose_ms, verify_ms);
                    slot.pending_solo_tree = Some(PendingScheduledSoloTree {
                        seq_id,
                        position,
                        offered_depth: draft_count,
                        ticket: SoloPendingTicket::Tree { is_chain, ticket },
                        taps,
                    });
                }
                Ok(Some(ScheduledSoloTreeVerifyResult {
                    tree: DsparkTreeGreedyResult {
                        accepted_nodes: walk.accepted_nodes,
                        emitted_tokens: walk.emitted_tokens,
                        is_contiguous_prefix: walk.is_contiguous_prefix,
                        draft_count,
                        tree_nodes,
                        accepted_draft_count,
                    },
                    trailing_empty_row_error,
                }))
            }
        })
    }

    fn abort_uncommitted_chain32(&mut self, seq_id: SeqId, total: usize) {
        crate::array::synchronize();
        if let Some(adapter) = self.decoder.paged.as_mut() {
            adapter.discard_pending_pool_writes();
            if adapter.activate_request(seq_id).is_ok() {
                let _ = adapter.rollback_last_tokens(total as u32);
            }
        }
        if let Some(slot) = self.draft.as_mut()
            && let Some(lane) = slot.lanes.get_mut(&seq_id)
        {
            lane.last_full_accept = false;
        }
    }

    fn abort_pending_solo_tree(&mut self, pending: PendingScheduledSoloTree) {
        let seq_id = pending.seq_id;
        match pending.ticket {
            SoloPendingTicket::Tree { ticket, .. } => {
                let total = ticket.tree_tokens.len();
                if self.activate_paged_seq(seq_id).is_ok() {
                    self.decoder.abort_tree_deferred(ticket);
                } else {
                    crate::array::synchronize();
                    if let Some(adapter) = self.decoder.paged.as_mut() {
                        adapter.discard_pending_pool_writes();
                        if adapter.activate_request(seq_id).is_ok() {
                            let _ = adapter.rollback_last_tokens(total as u32);
                        }
                    }
                }
                if let Some(slot) = self.draft.as_mut()
                    && let Some(lane) = slot.lanes.get_mut(&seq_id)
                {
                    lane.last_full_accept = false;
                }
            }
            SoloPendingTicket::Chain32 { ticket } => {
                let total = ticket.tokens.len();
                drop(ticket);
                self.abort_uncommitted_chain32(seq_id, total);
            }
        }
    }

    /// Commit an open scheduled solo CUDA VerifyTree (or Chain-32) cycle and flush
    /// updated caches + pool writes + draft context asynchronously on CUDA.
    pub(in super::super::super) fn commit_scheduled_solo_verify_tree_impl(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        _emitted_tokens: &[u32],
    ) -> Result<()> {
        let commit_started = std::time::Instant::now();
        let pending = self
            .draft
            .as_mut()
            .and_then(|s| s.pending_solo_tree.take())
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Qwen4 scheduled solo commit_tree without open verify tree for seq {seq_id}"
                ))
            })?;
        if pending.seq_id != seq_id {
            let other_seq = pending.seq_id;
            self.abort_pending_solo_tree(pending);
            return Err(Error::from_reason(format!(
                "Qwen4 scheduled solo commit_tree seq mismatch ({seq_id} != {other_seq})"
            )));
        }
        let keep = keep_nodes.len();
        // Require `offered_depth >= 3` so shallow depth-1/2 branching trees
        // never spuriously arm Chain-32 (Chain-32 itself always has depth >= 16).
        let full_accept =
            pending.offered_depth >= 3 && keep.saturating_sub(1) >= pending.offered_depth;

        match pending.ticket {
            SoloPendingTicket::Tree {
                is_chain,
                mut ticket,
            } => {
                let total = ticket.tree_tokens.len();
                if keep == 0
                    || keep > total
                    || keep_nodes[0] != 0
                    || keep_nodes.iter().any(|&idx| idx >= total)
                {
                    if self.activate_paged_seq(seq_id).is_ok() {
                        self.decoder.abort_tree_deferred(ticket);
                    } else {
                        crate::array::synchronize();
                        if let Some(adapter) = self.decoder.paged.as_mut() {
                            adapter.discard_pending_pool_writes();
                            if adapter.activate_request(seq_id).is_ok() {
                                let _ = adapter.rollback_last_tokens(total as u32);
                            }
                        }
                    }
                    if let Some(slot) = self.draft.as_mut()
                        && let Some(lane) = slot.lanes.get_mut(&seq_id)
                    {
                        lane.last_full_accept = false;
                    }
                    return Err(Error::from_reason(format!(
                        "Qwen4 scheduled solo commit_tree invalid keep_nodes={keep_nodes:?} for T={total}"
                    )));
                }
                let accepted_tokens: Vec<u32> = keep_nodes
                    .iter()
                    .map(|&idx| ticket.tree_tokens[idx])
                    .collect();
                self.in_decode_pass(|inner| {
                    if let Err(err) = inner.activate_paged_seq(seq_id) {
                        crate::array::synchronize();
                        if let Some(adapter) = inner.decoder.paged.as_mut() {
                            adapter.discard_pending_pool_writes();
                            if adapter.activate_request(seq_id).is_ok() {
                                let _ = adapter.rollback_last_tokens(total as u32);
                            }
                        }
                        if let Some(slot) = inner.draft.as_mut()
                            && let Some(lane) = slot.lanes.get_mut(&seq_id)
                        {
                            lane.last_full_accept = false;
                        }
                        return Err(err);
                    }
                    let mut boundary_capture: Option<(
                        usize,
                        super::super::super::prefix_state::Cell,
                    )> = None;
                    if inner.design_b_bf16_enabled() {
                        let base_len = pending.position;
                        let end_len = base_len + keep;
                        let stride = super::super::super::Inner::bf16_decode_checkpoint_stride();
                        if base_len / stride < end_len / stride && !end_len.is_multiple_of(stride) {
                            let boundary = (end_len / stride) * stride;
                            let keep_b = boundary - base_len;
                            if inner.preflight_bf16_decode_checkpoint(seq_id, boundary) {
                                let grid = inner.decoder.prefill_slice_size();
                                if let Ok(Some(cell)) = inner.decoder.cell_from_tree_prefix(
                                    &ticket,
                                    &keep_nodes[..keep_b],
                                    is_contiguous_prefix,
                                    grid,
                                ) {
                                    boundary_capture = Some((boundary, cell));
                                }
                            }
                        }
                    }
                    let rows = match tapped_tree_rows(
                        &pending.taps,
                        pending.position,
                        keep_nodes,
                        is_contiguous_prefix,
                    ) {
                        Ok(rows) => rows,
                        Err(err) => {
                            inner.decoder.abort_tree_deferred(ticket);
                            if let Some(slot) = inner.draft.as_mut()
                                && let Some(lane) = slot.lanes.get_mut(&seq_id)
                            {
                                lane.last_full_accept = false;
                            }
                            return Err(err);
                        }
                    };
                    let qsa_block_sel = ticket.qsa_block_selection.take();
                    let last_accepted_row = keep_nodes.last().copied().unwrap_or(0);
                    inner.decoder.commit_tree_deferred(
                        ticket,
                        keep_nodes,
                        is_contiguous_prefix,
                        is_chain,
                    )?;
                    let mut refreshed_blocks: Option<usize> = None;
                    let post_commit = (|| -> Result<()> {
                        let mut flush_extra: Vec<MxArray> = Vec::new();
                        if let Some(slot) = inner.draft.as_mut()
                            && let Some(lane) = slot.lanes.get_mut(&seq_id)
                        {
                            let fused = slot.model.fuse_context(&rows)?;
                            lane.context.append(
                                &slot.model,
                                &fused,
                                pending.position as i32,
                                &accepted_tokens,
                            )?;
                            if lane.context.needs_virtual_refresh()
                                && let Some((ref sel, row_off)) = qsa_block_sel
                            {
                                match extract_row_qsa_blocks(sel, row_off + last_accepted_row)? {
                                    Some(row_blocks) => {
                                        if lane.context.maybe_refresh_virtual_window(
                                            &slot.model,
                                            &row_blocks,
                                        )? {
                                            refreshed_blocks =
                                                Some(lane.context.last_retrieved_blocks());
                                        }
                                    }
                                    None => {
                                        lane.context.note_virtual_refresh_skipped();
                                    }
                                }
                            }
                            let mut ctx_refs: Vec<&MxArray> = Vec::new();
                            lane.context.collect_arrays(&mut ctx_refs);
                            flush_extra.extend(ctx_refs.into_iter().cloned());
                        }
                        if let Some(adapter) = inner.decoder.paged.as_ref() {
                            flush_extra.extend(adapter.pending_pool_write_arrays_for_eval());
                        }
                        let mut to_flush: Vec<&MxArray> = inner
                            .decoder
                            .caches
                            .iter()
                            .flat_map(LayerCache::arrays)
                            .collect();
                        to_flush.extend(flush_extra.iter());
                        MxArray::async_eval_arrays_with_context(
                            &to_flush,
                            "qwen4::draft::commit_solo_tree",
                        )?;
                        if let Some(adapter) = inner.decoder.paged.as_mut() {
                            adapter.mark_pending_pool_writes_submitted();
                        }
                        Ok(())
                    })();
                    if let Err(err) = post_commit {
                        crate::array::synchronize();
                        if let Some(slot) = inner.draft.as_mut()
                            && let Some(lane) = slot.lanes.get_mut(&seq_id)
                        {
                            lane.last_full_accept = false;
                        }
                        if let Some(adapter) = inner.decoder.paged.as_mut() {
                            adapter.discard_pending_pool_writes();
                        }
                        return Err(err);
                    }
                    if let Some(slot) = inner.draft.as_mut()
                        && let Some(lane) = slot.lanes.get_mut(&seq_id)
                    {
                        lane.last_full_accept = full_accept;
                    }
                    if let Some((boundary, cell)) = boundary_capture {
                        inner.store_bf16_decode_checkpoint(seq_id, boundary, cell);
                    } else {
                        inner.maybe_capture_bf16_decode_checkpoint(seq_id);
                    }
                    let commit_ms = commit_started.elapsed().as_secs_f64() * 1e3;
                    inner
                        .decoder
                        .weights
                        .live
                        .record_solo_tree_commit(commit_ms);
                    if let Some(slot) = inner.draft.as_mut() {
                        slot.solo_tree_stats
                            .record_commit(keep, !is_contiguous_prefix, commit_ms);
                        if let Some(ret_blks) = refreshed_blocks {
                            slot.solo_tree_stats.record_archive_refresh(ret_blks);
                        }
                    }
                    Ok(())
                })
            }
            SoloPendingTicket::Chain32 { ticket } => {
                let total = ticket.tokens.len();
                let valid_prefix = keep > 0
                    && keep <= total
                    && is_contiguous_prefix
                    && keep_nodes.iter().enumerate().all(|(idx, &n)| idx == n);
                if !valid_prefix {
                    drop(ticket);
                    self.abort_uncommitted_chain32(seq_id, total);
                    return Err(Error::from_reason(format!(
                        "Qwen4 scheduled solo Chain-32 commit invalid keep_nodes={keep_nodes:?} (contig={is_contiguous_prefix}) for T={total}"
                    )));
                }
                let accepted_tokens = ticket.tokens[..keep].to_vec();
                self.in_decode_pass(|inner| {
                    if let Err(err) = inner.activate_paged_seq(seq_id) {
                        drop(ticket);
                        inner.abort_uncommitted_chain32(seq_id, total);
                        return Err(err);
                    }
                    let mut boundary_capture: Option<(
                        usize,
                        super::super::super::prefix_state::Cell,
                    )> = None;
                    if inner.design_b_bf16_enabled() {
                        let base_len = pending.position;
                        let end_len = base_len + keep;
                        let stride = super::super::super::Inner::bf16_decode_checkpoint_stride();
                        if base_len / stride < end_len / stride && !end_len.is_multiple_of(stride) {
                            let boundary = (end_len / stride) * stride;
                            let keep_b = boundary - base_len;
                            if inner.preflight_bf16_decode_checkpoint(seq_id, boundary) {
                                let grid = inner.decoder.prefill_slice_size();
                                if let Ok(prep_b) = ticket.prepare_commit(
                                    &inner.decoder.caches,
                                    keep_b,
                                    &inner.decoder.config,
                                ) && let Ok(Some(cell)) =
                                    inner.decoder.cell_from_prepared_commit(prep_b, grid)
                                {
                                    boundary_capture = Some((boundary, cell));
                                }
                            }
                        }
                    }
                    let prepared = match ticket.prepare_commit(
                        &inner.decoder.caches,
                        keep,
                        &inner.decoder.config,
                    ) {
                        Ok(p) => p,
                        Err(err) => {
                            drop(ticket);
                            inner.abort_uncommitted_chain32(seq_id, total);
                            return Err(err);
                        }
                    };
                    let rows =
                        match tapped_tree_rows(&pending.taps, pending.position, keep_nodes, true) {
                            Ok(rows) => rows,
                            Err(err) => {
                                drop(prepared);
                                drop(ticket);
                                inner.abort_uncommitted_chain32(seq_id, total);
                                return Err(err);
                            }
                        };
                    if let Err(err) = inner
                        .decoder
                        .paged
                        .as_mut()
                        .ok_or_else(|| {
                            Error::from_reason("Qwen4 Chain-32 commit missing paged cache")
                        })
                        .and_then(|adapter| {
                            adapter
                                .rollback_last_tokens((total - keep) as u32)
                                .map_err(Error::from_reason)
                        })
                    {
                        drop(prepared);
                        drop(ticket);
                        inner.abort_uncommitted_chain32(seq_id, total);
                        return Err(err);
                    }
                    prepared.apply_to_decoder(&mut inner.decoder);
                    inner.sync_saved_history_from_decoder();
                    let post_commit = (|| -> Result<()> {
                        let mut flush_extra: Vec<MxArray> = Vec::new();
                        if let Some(slot) = inner.draft.as_mut()
                            && let Some(lane) = slot.lanes.get_mut(&seq_id)
                        {
                            let fused = slot.model.fuse_context(&rows)?;
                            lane.context.append(
                                &slot.model,
                                &fused,
                                pending.position as i32,
                                &accepted_tokens,
                            )?;
                            let mut ctx_refs: Vec<&MxArray> = Vec::new();
                            lane.context.collect_arrays(&mut ctx_refs);
                            flush_extra.extend(ctx_refs.into_iter().cloned());
                        }
                        if let Some(adapter) = inner.decoder.paged.as_ref() {
                            flush_extra.extend(adapter.pending_pool_write_arrays_for_eval());
                        }
                        let mut to_flush: Vec<&MxArray> = inner
                            .decoder
                            .caches
                            .iter()
                            .flat_map(LayerCache::arrays)
                            .chain(
                                inner
                                    .decoder
                                    .metal_pending_gdn
                                    .iter()
                                    .flatten()
                                    .flat_map(super::super::MetalPendingGdn::arrays),
                            )
                            .collect();
                        to_flush.extend(flush_extra.iter());
                        MxArray::async_eval_arrays_with_context(
                            &to_flush,
                            "qwen4::draft::commit_solo_chain32",
                        )?;
                        if let Some(adapter) = inner.decoder.paged.as_mut() {
                            adapter.mark_pending_pool_writes_submitted();
                        }
                        Ok(())
                    })();
                    if let Err(err) = post_commit {
                        crate::array::synchronize();
                        if let Some(slot) = inner.draft.as_mut()
                            && let Some(lane) = slot.lanes.get_mut(&seq_id)
                        {
                            lane.last_full_accept = false;
                        }
                        if let Some(adapter) = inner.decoder.paged.as_mut() {
                            adapter.discard_pending_pool_writes();
                        }
                        return Err(err);
                    }
                    if let Some(slot) = inner.draft.as_mut()
                        && let Some(lane) = slot.lanes.get_mut(&seq_id)
                    {
                        lane.last_full_accept = full_accept;
                    }
                    if let Some((boundary, cell)) = boundary_capture {
                        inner.store_bf16_decode_checkpoint(seq_id, boundary, cell);
                    } else {
                        inner.maybe_capture_bf16_decode_checkpoint(seq_id);
                    }
                    let commit_ms = commit_started.elapsed().as_secs_f64() * 1e3;
                    inner
                        .decoder
                        .weights
                        .live
                        .record_solo_tree_commit(commit_ms);
                    if let Some(slot) = inner.draft.as_mut() {
                        slot.solo_tree_stats.record_commit(keep, false, commit_ms);
                    }
                    Ok(())
                })
            }
        }
    }

    /// Abort an uncommitted scheduled solo CUDA VerifyTree (or Chain-32) cycle (if any) for `seq_id`.
    pub(in super::super::super) fn abort_scheduled_solo_verify_tree_impl(&mut self, seq_id: SeqId) {
        let pending = self.draft.as_mut().and_then(|s| {
            if s.pending_solo_tree
                .as_ref()
                .is_some_and(|p| p.seq_id == seq_id)
            {
                s.pending_solo_tree.take()
            } else {
                None
            }
        });
        if let Some(pending) = pending {
            self.abort_pending_solo_tree(pending);
        }
    }

    fn scheduled_multi_lane_tree_eligible(
        &self,
        lanes: &[ScheduledMultiLaneTreeLaneRequest<'_>],
    ) -> Option<Vec<bool>> {
        if !super::super::super::cuda_qwen4_fast_enabled()
            || !self.decoder.weights.plan.direct
            || self.decoder.paged.is_none()
            || self.mtp.has_any_pending()
            || !super::cuda_tree_capable(&self.decoder)
            || !env_flag_default("MLX_QWEN4_MULTI_LANE_TREE", true)
            || !(2..=super::super::LANE_ROWS).contains(&lanes.len())
        {
            return None;
        }
        let max_total_rows = super::super::lanes::verify_lane_max_total_rows();
        if lanes.len() > max_total_rows {
            return None;
        }
        if !lanes
            .iter()
            .any(|l| l.speculative && l.max_nodes >= 2 && l.max_depth >= 1)
        {
            return None;
        }
        let slot = self.draft.as_ref()?;
        let full_depth = (super::DRAFT_VERIFY_ROWS - 1).min(slot.model.config.block_size.max(1));
        #[cfg(any(test, feature = "test-hooks"))]
        if slot.forced.is_some()
            || slot.drawn.is_some()
            || slot.drawn_once.is_some()
            || slot.confidence.is_some()
            || slot.capture_context
        {
            return None;
        }
        if !slot.tree_enabled
            || slot.pending_solo_tree.is_some()
            || slot.pending_multi_lane_tree.is_some()
            || slot.pending_multi_lane_tree_metal.is_some()
        {
            return None;
        }
        let adapter = self.decoder.paged.as_ref()?;
        let mut seen = std::collections::HashSet::with_capacity(lanes.len());
        let mut per_lane_greedy = Vec::with_capacity(lanes.len());
        for req in lanes {
            if !seen.insert(req.seq_id) {
                return None;
            }
            if req.params.repetition_penalty != 1.0
                || req.params.presence_penalty != 0.0
                || req.params.frequency_penalty != 0.0
            {
                return None;
            }
            let sampling_cfg = req.params.sampling_config.unwrap_or_default();
            let temperature = sampling_cfg.temperature.unwrap_or(1.0);
            let greedy = is_greedy_temperature(temperature);
            if !greedy {
                let temp_f32 = temperature as f32;
                let top_p_f32 = sampling_cfg.top_p.unwrap_or(1.0) as f32;
                let min_p_f32 = sampling_cfg.min_p.unwrap_or(0.0) as f32;
                if !temp_f32.is_finite()
                    || is_greedy_temperature(f64::from(temp_f32))
                    || !top_p_f32.is_finite()
                    || !min_p_f32.is_finite()
                    || !sampled_tree_params_supported(req.params)
                {
                    return None;
                }
            }
            let pos = req.first_position as usize;
            if req.speculative {
                if !(2..=MAX_TREE_NODES).contains(&req.max_nodes)
                    || req.max_depth < 1
                    || req.params.mtp_depth < full_depth
                    || req.rng.is_none()
                {
                    return None;
                }
                let lane = slot.lanes.get(&req.seq_id)?;
                if !lane.active_turn || lane.pre_propose_rollback.is_some() {
                    return None;
                }
                if self.decoder.context_window.saturating_sub(pos) < 2 {
                    return None;
                }
            } else {
                if req.max_nodes != 1 {
                    return None;
                }
                if self.decoder.context_window.saturating_sub(pos) < 1 {
                    return None;
                }
            }
            let state_ok = if self.active_seq == Some(req.seq_id) {
                self.decoder.history.len() == pos && !self.decoder.has_media_rope()
            } else if let Some(st) = self.rows.get(&req.seq_id) {
                st.history.len() == pos && st.positions.is_empty() && st.rope_delta == 0
            } else {
                false
            };
            if !state_ok {
                return None;
            }
            if adapter
                .request_tokens_for(req.seq_id)
                .is_none_or(|toks| toks.len() != pos)
            {
                return None;
            }
            per_lane_greedy.push(greedy);
        }
        Some(per_lane_greedy)
    }

    /// Scheduled multi-lane (`L in 2..=4`, `total_rows <= 32`) paged BF16 CUDA
    /// DFlash2 VerifyTree (greedy, sampled, or mixed with AR peers).
    ///
    /// Returns `Ok(None)` cleanly BEFORE consuming any lane's RNG or mutating
    /// KV/GDN state whenever any precondition misses so `speculative.rs` falls
    /// back seamlessly to the 1D speculative wave.
    pub(in super::super::super) fn try_verify_scheduled_multi_lane_tree_impl(
        &mut self,
        lanes: &mut [ScheduledMultiLaneTreeLaneRequest<'_>],
    ) -> Result<Option<Vec<Result<ScheduledSoloTreeVerifyResult>>>> {
        if let Some(slot) = self.draft.as_mut() {
            slot.hysteresis_ar_passthrough = false;
        }
        let Some(per_lane_greedy) = self.scheduled_multi_lane_tree_eligible(lanes) else {
            return Ok(None);
        };
        let num_lanes = lanes.len();
        let max_total_rows = super::super::lanes::verify_lane_max_total_rows();
        let max_ctx_len = lanes
            .iter()
            .map(|r| r.first_position as usize)
            .max()
            .unwrap_or(0);

        self.in_decode_pass(|inner| {
            // 1. Drain active hidden taps into each speculative lane and sync
            //    DFlash2 contexts (batching contiguous pending taps through ONE
            //    `fuse_context_batched` + `append_batched` pass when >= 2 lanes
            //    are ready, with exact rollback fallback to solo `follow_history`).
            for req in lanes.iter() {
                if req.speculative && inner.active_seq == Some(req.seq_id) {
                    inner.drain_active_taps_to_lane(req.seq_id);
                }
            }
            let lane_salts: Vec<u64> = lanes
                .iter()
                .map(|req| inner.resolved_seq_cache_salt(req.seq_id, Some(req.params.cache_salt)))
                .collect();
            let (draft_model, tree_fixed_max_nodes, lookup_enabled) = {
                let slot = inner.draft.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled multi-lane tree missing draft slot")
                })?;
                let model = std::sync::Arc::clone(&slot.model);
                let expected_taps = model.config.target_layers.len();
                let active_seq = inner.active_seq;
                let decoder_history = inner.decoder.history.as_slice();
                let rows_map = &inner.rows;

                // Identify speculative lanes ready for ONE batched `append_batched`.
                let mut batch_append_ready: Vec<(SeqId, Vec<u32>)> = Vec::new();
                for req in lanes.iter() {
                    if !req.speculative {
                        continue;
                    }
                    let Some(history) =
                        super::seq_history_ref(active_seq, decoder_history, rows_map, req.seq_id)
                    else {
                        continue;
                    };
                    let Some(lane) = slot.lanes.get(&req.seq_id) else {
                        continue;
                    };
                    let ctx_len = usize::try_from(lane.context.logical_len()).ok();
                    if lane.pending_taps.len() == 1
                        && let Some(base) = ctx_len
                        && base < history.len()
                        && lane.context.token_history() == &history[..base]
                        && lane.pending_taps[0].first == base
                        && lane.pending_taps[0].rows().ok() == Some(history.len() - base)
                        && lane.pending_taps[0].hidden.len() == expected_taps
                        && expected_taps > 0
                        && model
                            .validate_context_for_append(&lane.context, history.len() - base)
                            .is_ok()
                    {
                        batch_append_ready.push((req.seq_id, history[base..].to_vec()));
                    }
                }
                if batch_append_ready.len() >= 2 {
                    let mut extracted: Vec<(
                        SeqId,
                        super::DraftLane,
                        Vec<u32>,
                        DFlash2AppendRollback,
                    )> = Vec::with_capacity(batch_append_ready.len());
                    for (seq, kept_tokens) in batch_append_ready {
                        if let Some(lane) = slot.lanes.remove(&seq) {
                            match lane.context.snapshot_for_append_lazy(kept_tokens.len()) {
                                Ok(rb) => extracted.push((seq, lane, kept_tokens, rb)),
                                Err(_) => {
                                    slot.lanes.insert(seq, lane);
                                }
                            }
                        }
                    }
                    if extracted.len() < 2 {
                        for (seq, lane, ..) in extracted {
                            slot.lanes.insert(seq, lane);
                        }
                    } else {
                        let rb_refs: Vec<&DFlash2AppendRollback> =
                            extracted.iter().map(|(_, _, _, rb)| rb).collect();
                        if DFlash2ContextCache::materialize_append_rollbacks(
                            &rb_refs,
                            "dflash2::snapshot_for_multi_lane_tree_append",
                        )
                        .is_err()
                        {
                            for (seq, lane, ..) in extracted {
                                slot.lanes.insert(seq, lane);
                            }
                        } else {
                            let fused_all = {
                                let lane_taps: Vec<&[MxArray]> = extracted
                                    .iter()
                                    .map(|(_, lane, _, _)| lane.pending_taps[0].hidden.as_slice())
                                    .collect();
                                model.fuse_context_batched(&lane_taps)
                            };
                            let batch_res = fused_all.and_then(|fused| {
                                let mut refs: Vec<(&mut DFlash2ContextCache, &[u32])> = extracted
                                    .iter_mut()
                                    .map(|(_, lane, toks, _)| (&mut lane.context, toks.as_slice()))
                                    .collect();
                                DFlash2ContextCache::append_batched(&model, &fused, &mut refs)
                            });
                            match batch_res {
                                Ok(()) => {
                                    for (seq, mut lane, _, _) in extracted {
                                        lane.pending_taps.clear();
                                        lane.pre_propose_rollback = None;
                                        lane.context.clear_pre_propose_handles();
                                        slot.lanes.insert(seq, lane);
                                    }
                                }
                                Err(_) => {
                                    for (seq, mut lane, _, rb) in extracted {
                                        if lane.context.restore_append_rollback(rb).is_err() {
                                            lane.context.reset();
                                        }
                                        slot.lanes.insert(seq, lane);
                                    }
                                }
                            }
                        }
                    }
                }

                // Catch up any remaining speculative lanes via solo `follow_history`
                // and sync each speculative lane's SAM lookup index.
                for (idx, req) in lanes.iter().enumerate() {
                    if !req.speculative {
                        continue;
                    }
                    let pos = req.first_position as usize;
                    let Some(history) =
                        super::seq_history_ref(active_seq, decoder_history, rows_map, req.seq_id)
                    else {
                        return Ok(None);
                    };
                    let Some(lane) = slot.lanes.get_mut(&req.seq_id) else {
                        return Ok(None);
                    };
                    let passes = std::mem::take(&mut lane.pending_taps);
                    if (!passes.is_empty()
                        || usize::try_from(lane.context.logical_len()).ok() != Some(pos))
                        && super::follow_history(&model, &mut lane.context, &passes, history)
                            .is_err()
                    {
                        lane.context.reset();
                        return Ok(None);
                    }
                    if usize::try_from(lane.context.logical_len()).ok() != Some(pos) {
                        return Ok(None);
                    }
                    if slot.lookup_enabled {
                        slot.adopt_matching_idle_lookup(
                            req.seq_id,
                            req.token_history,
                            lane_salts[idx],
                        );
                        let Some(lane) = slot.lanes.get_mut(&req.seq_id) else {
                            return Ok(None);
                        };
                        lane.lookup_index.sync_history(req.token_history);
                    }
                }
                (
                    model,
                    slot.tree_fixed_max_nodes,
                    slot.lookup_enabled,
                )
            };

            // 2. Prepare CPU SAM lookups up front, run SpeculativeHysteresis
            //    pre-propose gate (with CPU-only SAM rescue), and otherwise run
            //    ONE batched DFlash2 lattice proposal across all speculative lanes!
            let spec_indices: Vec<usize> = lanes
                .iter()
                .enumerate()
                .filter_map(|(idx, req)| req.speculative.then_some(idx))
                .collect();
            let mut lattices: Vec<Option<DraftLattice>> = (0..num_lanes).map(|_| None).collect();
            let mut lane_speculative: Vec<bool> = lanes.iter().map(|req| req.speculative).collect();
            let lookups: Vec<Option<crate::models::qwen3_5::verify_tree::cuda::TreeLookupQuery>> = {
                let slot = inner.draft.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled multi-lane tree missing draft slot")
                })?;
                let mut out = Vec::with_capacity(num_lanes);
                for (idx, req) in lanes.iter().enumerate() {
                    if lane_speculative[idx] {
                        let lane = slot.lanes.get(&req.seq_id).ok_or_else(|| {
                            Error::from_reason("Qwen4 scheduled multi-lane tree missing draft lane")
                        })?;
                        out.push(Some(prepare_tree_lookup(
                            &lane.lookup_index,
                            lookup_enabled,
                            req.max_depth,
                        )));
                    } else {
                        out.push(None);
                    }
                }
                out
            };

            enum CudaLaneTreePlan {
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
            impl CudaLaneTreePlan {
                fn chances(&self) -> &[f32] {
                    match self {
                        Self::ArPeer => &[],
                        Self::Greedy { plan } => plan.chances(),
                        Self::Sampled { chances, .. } => chances.as_slice(),
                    }
                }
            }

            let compute_caps = |inner: &Self,
                                lanes: &[ScheduledMultiLaneTreeLaneRequest<'_>],
                                lane_speculative: &[bool],
                                fixed: Option<usize>|
             -> Vec<usize> {
                lanes
                    .iter()
                    .enumerate()
                    .map(|(idx, req)| {
                        if !lane_speculative[idx] {
                            return 1;
                        }
                        let pos = req.first_position as usize;
                        let avail_window = inner.decoder.context_window.saturating_sub(pos);
                        let max_cap = req
                            .max_nodes
                            .min(req.max_depth.saturating_add(1))
                            .min(avail_window)
                            .clamp(1, MAX_TREE_NODES);
                        match fixed {
                            Some(f) => max_cap.min(f).max(1),
                            None => max_cap,
                        }
                    })
                    .collect()
            };

            let build_lane_plans = |slot: &super::DraftSlot,
                                    lanes: &[ScheduledMultiLaneTreeLaneRequest<'_>],
                                    lane_speculative: &[bool],
                                    per_lane_greedy: &[bool],
                                    effective_caps: &[usize],
                                    lattices: &[Option<DraftLattice>],
                                    lookups: &[Option<
                crate::models::qwen3_5::verify_tree::cuda::TreeLookupQuery,
            >]|
             -> Result<Vec<CudaLaneTreePlan>> {
                let mut plans = Vec::with_capacity(lanes.len());
                for (idx, req) in lanes.iter().enumerate() {
                    if !lane_speculative[idx] || effective_caps[idx] <= 1 {
                        plans.push(CudaLaneTreePlan::ArPeer);
                        continue;
                    }
                    let lattice = lattices[idx].as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled multi-lane tree missing lattice")
                    })?;
                    let lookup = lookups[idx].as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled multi-lane tree missing lookup")
                    })?;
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
                            &slot.verify_budget,
                            &slot.lookup_acceptance,
                        );
                        plans.push(CudaLaneTreePlan::Greedy { plan });
                    } else {
                        let temp = req
                            .params
                            .sampling_config
                            .unwrap_or_default()
                            .temperature
                            .unwrap_or(1.0) as f32;
                        let chain_rates = precompute_sampled_chain_rates(
                            lattice,
                            lookup,
                            cap,
                            &slot.lookup_acceptance,
                        );
                        let chances = plan_sampled_tree_chances_with_rates(
                            req.anchor,
                            lattice,
                            lookup,
                            cap,
                            temp,
                            &slot.verify_budget,
                            &slot.lookup_acceptance,
                            &chain_rates,
                        );
                        plans.push(CudaLaneTreePlan::Sampled {
                            chances,
                            chain_rates,
                            temp,
                        });
                    }
                }
                Ok(plans)
            };

            let any_adaptive = lanes
                .iter()
                .enumerate()
                .any(|(idx, req)| lane_speculative[idx] && req.params.mtp_adaptive_depth);
            let skip_propose = tree_fixed_max_nodes.is_none()
                && any_adaptive
                && inner
                    .draft
                    .as_mut()
                    .is_some_and(|slot| slot.hysteresis.should_skip_propose(num_lanes, max_ctx_len));
            let mut ran_dflash2 = false;
            let mut propose_ms = 0.0f64;

            if skip_propose {
                let any_sam_hit = lookups.iter().any(|opt| {
                    opt.as_ref().is_some_and(|q| {
                        q.match_len >= LookupIndex::MIN_MATCH && !q.proposals.is_empty()
                    })
                });
                if !any_sam_hit {
                    if let Some(slot) = inner.draft.as_mut() {
                        slot.hysteresis_ar_passthrough = true;
                        slot.cost_model.note_ar_skip_wave(num_lanes);
                    }
                    return Ok(None);
                }
                for idx in 0..num_lanes {
                    if lane_speculative[idx] {
                        lattices[idx] = Some(DraftLattice::empty());
                    }
                }
                let caps = compute_caps(inner, lanes, &lane_speculative, None);
                let sam_total_rows = {
                    let slot = inner.draft.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled multi-lane tree missing draft slot")
                    })?;
                    let sam_plans = build_lane_plans(
                        slot,
                        lanes,
                        &lane_speculative,
                        &per_lane_greedy,
                        &caps,
                        &lattices,
                        &lookups,
                    )?;
                    let chance_refs: Vec<&[f32]> =
                        sam_plans.iter().map(CudaLaneTreePlan::chances).collect();
                    slot.cost_model
                        .choose_joint_tree_allocation(&chance_refs, max_total_rows, max_ctx_len, true)
                        .total_rows
                };
                if sam_total_rows <= num_lanes {
                    if let Some(slot) = inner.draft.as_mut() {
                        slot.hysteresis_ar_passthrough = true;
                        slot.cost_model.note_ar_skip_wave(num_lanes);
                    }
                    return Ok(None);
                }
            } else {
                ran_dflash2 = true;
                let propose_started = std::time::Instant::now();
                let draft_slots = draft_model.config.block_size;
                let mut extracted: Vec<(usize, SeqId, super::DraftLane)> =
                    Vec::with_capacity(spec_indices.len());
                let mut anchors: Vec<u32> = Vec::with_capacity(spec_indices.len());
                {
                    let slot = inner.draft.as_mut().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled multi-lane tree missing draft slot")
                    })?;
                    for &idx in &spec_indices {
                        let seq = lanes[idx].seq_id;
                        if let Some(lane) = slot.lanes.remove(&seq) {
                            extracted.push((idx, seq, lane));
                            anchors.push(lanes[idx].anchor);
                        } else {
                            for (_, s, l) in extracted {
                                slot.lanes.insert(s, l);
                            }
                            return Ok(None);
                        }
                    }
                }
                let batch_lattices = {
                    let mut ctx_refs: Vec<&mut DFlash2ContextCache> = extracted
                        .iter_mut()
                        .map(|(_, _, lane)| &mut lane.context)
                        .collect();
                    draft_model.propose_tree_lattice_batched(
                        &mut inner.decoder.draft_view_with_limit(None),
                        &mut ctx_refs,
                        &anchors,
                        draft_slots,
                    )
                };
                if let Some(slot) = inner.draft.as_mut() {
                    let mut res_iter = batch_lattices.into_iter();
                    for (idx, seq, mut lane) in extracted {
                        match res_iter.next() {
                            Some(Ok(lattice)) => {
                                lane.context.clear_pre_propose_handles();
                                lattices[idx] = Some(lattice);
                            }
                            Some(Err(_)) | None => {
                                // Isolate lane-local draft failures before reserving KV or
                                // touching RNG: replace ONLY this lane's draft context with
                                // a clean ring cache (dropping any corrupted buffers) and
                                // downgrade it to a 1-node anchor-only step for this wave.
                                lane.context = DFlash2ContextCache::new_with_guard_slots(
                                    &draft_model.config,
                                    crate::models::qwen3_5::dflash2::DRAFT_RING_GUARD_SLOTS,
                                );
                                lane.pending_taps.clear();
                                lane.pre_propose_rollback = None;
                                lane_speculative[idx] = false;
                            }
                        }
                        slot.lanes.insert(seq, lane);
                    }
                }
                if !lane_speculative.iter().any(|&s| s) {
                    return Ok(None);
                }
                propose_ms = propose_started.elapsed().as_secs_f64() * 1e3;
            }

            // 3. Joint survival-probability ragged allocation across all lanes
            //    BEFORE reserving KV or touching ANY lane's RNG!
            let effective_caps =
                compute_caps(inner, lanes, &lane_speculative, tree_fixed_max_nodes);
            let mut lane_plans = {
                let slot = inner.draft.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled multi-lane tree missing draft slot")
                })?;
                build_lane_plans(
                    slot,
                    lanes,
                    &lane_speculative,
                    &per_lane_greedy,
                    &effective_caps,
                    &lattices,
                    &lookups,
                )?
            };

            let mut planned_nodes: Vec<usize> = if tree_fixed_max_nodes.is_some() {
                if ran_dflash2 && let Some(slot) = inner.draft.as_mut() {
                    slot.cost_model
                        .observe_cuda_tree_propose(spec_indices.len(), propose_ms);
                }
                let mut held = vec![1usize; num_lanes];
                let mut total_t = num_lanes;
                while total_t < max_total_rows {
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
                let slot = inner.draft.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled multi-lane tree missing draft slot")
                })?;
                if ran_dflash2 {
                    slot.cost_model
                        .observe_cuda_tree_propose(spec_indices.len(), propose_ms);
                }
                let chance_refs: Vec<&[f32]> =
                    lane_plans.iter().map(CudaLaneTreePlan::chances).collect();
                let alloc = slot.cost_model.choose_joint_tree_allocation(
                    &chance_refs,
                    max_total_rows,
                    max_ctx_len,
                    !ran_dflash2,
                );
                if ran_dflash2 && any_adaptive {
                    let ratio = if alloc.ar_rate > 0.0 {
                        alloc.spec_rate / alloc.ar_rate
                    } else {
                        1.0
                    };
                    slot.hysteresis
                        .observe_ratio(num_lanes, max_ctx_len, ratio);
                }
                let mut chosen = if alloc.total_rows > num_lanes {
                    alloc.lane_nodes
                } else if ran_dflash2 {
                    let sunk = slot.cost_model.choose_joint_tree_allocation(
                        &chance_refs,
                        max_total_rows,
                        max_ctx_len,
                        true,
                    );
                    if sunk.total_rows > num_lanes {
                        sunk.lane_nodes
                    } else if any_adaptive {
                        slot.hysteresis_ar_passthrough = true;
                        slot.cost_model.note_ar_skip_wave(num_lanes);
                        return Ok(None);
                    } else {
                        vec![1usize; num_lanes]
                    }
                } else if any_adaptive {
                    slot.hysteresis_ar_passthrough = true;
                    slot.cost_model.note_ar_skip_wave(num_lanes);
                    return Ok(None);
                } else {
                    vec![1usize; num_lanes]
                };
                // When callers explicitly disable adaptive depth
                // (`mtp_adaptive_depth == false`), ensure each non-adaptive
                // speculative lane with candidates gets at least
                // `min(4, effective_caps[l], available)` nodes within
                // `max_total_rows` (matching `TreeCostModel::min_nodes`).
                let mut total_t: usize = chosen.iter().sum();
                let floor_targets: Vec<usize> = (0..num_lanes)
                    .map(|l| {
                        if lane_speculative[l] && !lanes[l].params.mtp_adaptive_depth {
                            let avail = lane_plans[l].chances().len().saturating_add(1);
                            4usize.min(effective_caps[l]).min(avail).max(1)
                        } else {
                            1
                        }
                    })
                    .collect();
                while total_t < max_total_rows {
                    let next = (0..num_lanes)
                        .filter_map(|l| {
                            let h = chosen[l];
                            if h >= floor_targets[l] {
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
                    chosen[l_idx] += 1;
                    total_t += 1;
                }
                if total_t <= num_lanes {
                    slot.hysteresis_ar_passthrough = true;
                    slot.cost_model.note_ar_skip_wave(num_lanes);
                    return Ok(None);
                }
                chosen
            };

            // 4. Snapshot each lane's pre-tree block count and refusal state, then
            //    reserve paged KV rows for ALL lanes upfront (shrinking per-lane
            //    trees on tight pool headroom) BEFORE touching ANY lane's RNG!
            //    On any pre-forward fallback (`Ok(None)` or `Err`), release ONLY
            //    the newly-added unrecorded tail blocks above each lane's pre-tree
            //    count so scheduler pre-reservations are preserved intact.
            let prior_kv: Vec<(
                SeqId,
                usize,
                Option<crate::transformer::paged_kv_cache_adapter::BlockRefusal>,
            )> = {
                let adapter = inner.decoder.paged.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled multi-lane tree missing paged KV adapter")
                })?;
                let mut snap = Vec::with_capacity(num_lanes);
                for req in lanes.iter() {
                    let blocks = adapter
                        .block_table_for(req.seq_id)
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen4 scheduled multi-lane tree missing block table for seq {}",
                                req.seq_id
                            ))
                        })?
                        .num_blocks();
                    snap.push((req.seq_id, blocks, adapter.block_refusal_for(req.seq_id)));
                }
                snap
            };
            let rollback_reservations = |inner: &mut Self| {
                if let Some(adapter) = inner.decoder.paged.as_mut() {
                    for &(seq_id, keep_blocks, prior_refusal) in &prior_kv {
                        let _ = adapter.release_unrecorded_tail_blocks_for(seq_id, keep_blocks);
                        adapter.restore_block_refusal_for(seq_id, prior_refusal);
                    }
                    if let Some(active) = inner.active_seq {
                        let _ = adapter.activate_request(active);
                    }
                }
            };
            let reserve_res: Result<bool> = (|| {
                for (idx, req) in lanes.iter().enumerate() {
                    let want = planned_nodes[idx];
                    let mut reserved = inner.decoder.paged.as_mut().is_some_and(|a| {
                        a.activate_request(req.seq_id).is_ok()
                            && a.reserve_rows(want as u32).is_ok()
                    });
                    if !reserved && want > 1 && lane_speculative[idx] {
                        for fallback in [8usize, 4, 1] {
                            let candidate = fallback.min(want.saturating_sub(1));
                            if candidate == 0 || candidate >= want {
                                continue;
                            }
                            if inner.decoder.paged.as_mut().is_some_and(|a| {
                                a.activate_request(req.seq_id).is_ok()
                                    && a.reserve_rows(candidate as u32).is_ok()
                            }) {
                                planned_nodes[idx] = candidate;
                                reserved = true;
                                break;
                            }
                        }
                    }
                    if !reserved {
                        return Ok(false);
                    }
                }
                let planned_total_rows: usize = planned_nodes.iter().sum();
                Ok((1..=max_total_rows).contains(&planned_total_rows))
            })();
            match reserve_res {
                Ok(true) => {}
                Ok(false) => {
                    rollback_reservations(inner);
                    return Ok(None);
                }
                Err(err) => {
                    rollback_reservations(inner);
                    return Err(err);
                }
            }

            // 5. Materialize final per-lane VerifyTree / SampledVerifyTree
            //    (consuming RNG only now that admission is final!). Skip
            //    per-lane `to_device_views()` because `verify_lanes_tree_deferred`
            //    packs all wave metadata into one shared pinned buffer.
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
                            CudaLaneTreePlan::Greedy { plan } => {
                                final_trees.push(plan.build(n_nodes));
                            }
                            CudaLaneTreePlan::Sampled {
                                chain_rates, temp, ..
                            } => {
                                let lattice = lattices[idx].as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 scheduled multi-lane tree missing lattice",
                                    )
                                })?;
                                let lookup = lookups[idx].as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 scheduled multi-lane tree missing lookup",
                                    )
                                })?;
                                let rng = req.rng.as_deref_mut().ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 scheduled multi-lane tree missing lane RNG",
                                    )
                                })?;
                                let sampled = {
                                    let slot = inner.draft.as_ref().ok_or_else(|| {
                                        Error::from_reason(
                                            "Qwen4 scheduled multi-lane tree missing draft slot",
                                        )
                                    })?;
                                    build_sampled_verify_tree_with_budget_and_rates(
                                        req.anchor,
                                        lattice,
                                        lookup,
                                        n_nodes,
                                        *temp,
                                        &slot.verify_budget,
                                        &slot.lookup_acceptance,
                                        chain_rates,
                                        rng,
                                    )
                                };
                                final_trees.push(sampled.tree.clone());
                                sampled_trees[idx] = Some(sampled);
                            }
                            CudaLaneTreePlan::ArPeer => {
                                final_trees.push(VerifyTree::from_chain(&[req.anchor])?);
                            }
                        }
                    }
                }
                let total_rows: usize = final_trees.iter().map(VerifyTree::len).sum();
                if !(1..=max_total_rows).contains(&total_rows) {
                    return Err(Error::from_reason(format!(
                        "Qwen4 scheduled multi-lane tree total_rows={total_rows} exceeds {max_total_rows}"
                    )));
                }
                Ok((final_trees, sampled_trees, total_rows))
            })() {
                Ok(v) => v,
                Err(err) => {
                    rollback_reservations(inner);
                    return Err(err);
                }
            };

            // 6. Extract lane states and run ONE batched 48-layer CUDA forward pass!
            let capture_taps =
                inner.draft.is_some() && inner.decoder.hidden_tap_layers().is_some();
            let all_greedy = per_lane_greedy.iter().all(|&g| g);
            let any_suppressed = lanes.iter().any(|req| req.suppressed_open_token.is_some());
            let use_fused_greedy =
                all_greedy && !any_suppressed && inner.decoder.supports_lm_head_greedy();

            let mut vlanes: Vec<VerifyTreeLane<'_>> = Vec::with_capacity(num_lanes);
            let setup = (|| -> Result<()> {
                for (idx, req) in lanes.iter().enumerate() {
                    inner.activate_paged_seq(req.seq_id)?;
                    let state = inner.take_active_state(req.seq_id);
                    vlanes.push(VerifyTreeLane {
                        seq: req.seq_id,
                        tree: &final_trees[idx],
                        views: None,
                        state,
                        ticket: None,
                        taps: None,
                    });
                }
                Ok(())
            })();
            if let Err(err) = setup {
                for lane in vlanes {
                    inner.rows.insert(lane.seq, lane.state);
                }
                rollback_reservations(inner);
                return Err(err);
            }
            let export_multi_blocks = inner
                .draft
                .as_ref()
                .is_some_and(|s| s.draft_archive_multi_lane);
            let verify_started = std::time::Instant::now();
            let forward_res = inner.decoder.verify_lanes_tree_deferred_with_export(
                &mut vlanes,
                capture_taps,
                use_fused_greedy,
                export_multi_blocks,
            );
            let forward_ms = verify_started.elapsed().as_secs_f64() * 1e3;
            let out = match forward_res {
                Ok(out) => out,
                Err(err) => {
                    for lane in vlanes {
                        inner.rows.insert(lane.seq, lane.state);
                    }
                    rollback_reservations(inner);
                    return Err(err);
                }
            };
            let mut open_entries: Vec<PendingScheduledMultiLaneTreeEntry> =
                Vec::with_capacity(num_lanes);
            for (idx, mut lane) in vlanes.into_iter().enumerate() {
                inner.rows.insert(lane.seq, lane.state);
                let ticket = lane.ticket.take().ok_or_else(|| {
                    Error::from_reason("Qwen4 verify_lanes_tree_deferred did not produce a ticket")
                })?;
                let taps = lane.taps.take().into_iter().collect();
                open_entries.push(PendingScheduledMultiLaneTreeEntry {
                    seq_id: lane.seq,
                    position: lanes[idx].first_position as usize,
                    is_chain: final_trees[idx].is_chain(),
                    ticket,
                    taps,
                });
            }

            let abort_all_open = |inner: &mut Self, entries: Vec<PendingScheduledMultiLaneTreeEntry>| {
                for entry in entries {
                    let total = entry.ticket.tree_tokens.len();
                    if inner.activate_paged_seq(entry.seq_id).is_ok() {
                        inner.decoder.abort_tree_deferred(entry.ticket);
                    } else {
                        crate::array::synchronize();
                        if let Some(adapter) = inner.decoder.paged.as_mut() {
                            adapter.discard_pending_pool_writes();
                            if adapter.activate_request(entry.seq_id).is_ok() {
                                let _ = adapter.rollback_last_tokens(total as u32);
                            }
                        }
                    }
                }
            };

            // 7. ONE single GPU eval for acceptance across ALL lanes (greedy, sampled,
            //    or mixed greedy + sampled + AR)! Per-lane submission errors (e.g.
            //    `submit_sampled_tree_rows` rejection) are isolated into `lane_outcomes[idx]`
            //    so ONLY the failed lane rolls back in Step 8 while healthy peers evaluate,
            //    walk, and commit cleanly.
            let per_lane_tokens: Vec<Result<Vec<i32>>> = match (|| -> Result<Vec<Result<Vec<i32>>>> {
                if use_fused_greedy || (all_greedy && !any_suppressed) {
                    let argmax = if use_fused_greedy {
                        if out.dtype()? == crate::array::DType::Int32 {
                            out
                        } else {
                            out.astype(crate::array::DType::Int32)?
                        }
                    } else {
                        out.argmax(-1, None)?
                            .astype(crate::array::DType::Int32)?
                    };
                    let eval_started = std::time::Instant::now();
                    MxArray::eval_arrays_with_context(
                        &[&argmax],
                        "qwen4::scheduled_multi_lane_tree_greedy",
                    )?;
                    inner
                        .decoder
                        .weights
                        .live
                        .record_multi_tree_verify_eval(eval_started.elapsed());
                    let raw = argmax.to_int32()?;
                    if raw.len() != total_rows {
                        return Err(Error::from_reason(format!(
                            "Qwen4 scheduled multi-lane tree argmax len {} != total_rows {total_rows}",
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
                    Ok(out_vecs)
                } else {
                    let sampling_key = |cfg: SamplingConfig| -> (u32, i32, u32, u32) {
                        (
                            (cfg.temperature.unwrap_or(1.0) as f32).to_bits(),
                            cfg.top_k.unwrap_or(0),
                            (cfg.top_p.unwrap_or(1.0) as f32).to_bits(),
                            (cfg.min_p.unwrap_or(0.0) as f32).to_bits(),
                        )
                    };
                    #[cfg(any(test, feature = "test-hooks"))]
                    let has_injected_submit_fail = inner.draft.as_ref().is_some_and(|s| {
                        s.fail_sampled_tree_submit_seq
                            .is_some_and(|bad_seq| lanes.iter().any(|req| req.seq_id == bad_seq))
                    });
                    #[cfg(not(any(test, feature = "test-hooks")))]
                    let has_injected_submit_fail = false;

                    let shared_cfg = lanes
                        .first()
                        .map(|req| req.params.sampling_config.unwrap_or_default())
                        .unwrap_or_default();
                    let shared_key = sampling_key(shared_cfg);
                    let shared_suppressed_open_token =
                        lanes.first().and_then(|req| req.suppressed_open_token);
                    let out_dtype = out.dtype().ok();
                    let batched_sampled_eligible = num_lanes >= 2
                        && total_rows <= SAMPLED_TREE_MAX_BATCH_ROWS
                        && !per_lane_greedy.iter().any(|&g| g)
                        && !has_injected_submit_fail
                        && matches!(
                            out_dtype,
                            Some(crate::array::DType::Float32 | crate::array::DType::BFloat16)
                        )
                        && sampled_trees.iter().all(Option::is_some)
                        && lanes.iter().all(|req| {
                            sampling_key(req.params.sampling_config.unwrap_or_default())
                                == shared_key
                                && req.suppressed_open_token == shared_suppressed_open_token
                        });

                    let mut saved_uniforms: Vec<Option<(Vec<f32>, Vec<f32>)>> =
                        (0..num_lanes).map(|_| None).collect();
                    let batched_drawn: Option<MxArray> = if batched_sampled_eligible {
                        let mut fallback_rng = rand::rng();
                        let batched_res: Result<MxArray> = (|| {
                            let masked_batched_logits;
                            let batched_logits =
                                if let Some(open_id) = shared_suppressed_open_token {
                                    masked_batched_logits = mask_suppressed_token(&out, open_id)?;
                                    &masked_batched_logits
                                } else {
                                    &out
                                };
                            let st_refs: Vec<&SampledVerifyTree> = sampled_trees
                                .iter()
                                .map(|st| {
                                    st.as_ref().ok_or_else(|| {
                                        Error::from_reason(
                                            "Qwen4 scheduled multi-lane tree missing sampled tree",
                                        )
                                    })
                                })
                                .collect::<Result<Vec<_>>>()?;
                            submit_sampled_tree_rows_batched(
                                batched_logits,
                                &st_refs,
                                shared_cfg,
                                |idx, t_l| {
                                    let rng: &mut dyn rand::Rng =
                                        match lanes[idx].rng.as_deref_mut() {
                                            Some(r) => r,
                                            None => &mut fallback_rng,
                                        };
                                    let child_uniforms: Vec<f32> = (0..t_l
                                        * SAMPLED_TREE_MAX_CHILDREN)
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
                        match batched_res {
                            Ok(drawn) => Some(drawn),
                            Err(err) => {
                                tracing::warn!(
                                    "Qwen4Exp scheduled multi-lane tree batched sampled submit failed ({err}); falling back to per-lane submission"
                                );
                                None
                            }
                        }
                    } else {
                        None
                    };

                    if let Some(drawn) = batched_drawn {
                        let eval_started = std::time::Instant::now();
                        MxArray::eval_arrays_with_context(
                            &[&drawn],
                            "qwen4::scheduled_multi_lane_tree_accept",
                        )?;
                        inner
                            .decoder
                            .weights
                            .live
                            .record_multi_tree_verify_eval(eval_started.elapsed());
                        let raw = drawn.to_int32()?;
                        if raw.len() != total_rows {
                            return Err(Error::from_reason(format!(
                                "Qwen4 scheduled multi-lane tree batched sampled len {} != total_rows {total_rows}",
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
                        Ok(out_vecs)
                    } else {
                        let mut lazy_per_lane: Vec<(usize, MxArray)> = Vec::with_capacity(num_lanes);
                        let mut lane_outcomes: Vec<Option<Result<Vec<i32>>>> =
                            (0..num_lanes).map(|_| None).collect();
                        let mut fallback_rng = rand::rng();
                        let mut off = 0i64;
                        for (idx, req) in lanes.iter_mut().enumerate() {
                            let t_l = final_trees[idx].len() as i64;
                            let lane_off = off;
                            off += t_l;
                            let submit_res = (|| -> Result<MxArray> {
                                let lane_logits = out.slice_axis(0, lane_off, lane_off + t_l)?;
                                let masked_logits =
                                    if let Some(open_id) = req.suppressed_open_token {
                                        mask_suppressed_token(&lane_logits, open_id)?
                                    } else {
                                        lane_logits
                                    };
                                if per_lane_greedy[idx] {
                                    masked_logits
                                        .argmax(-1, None)?
                                        .astype(crate::array::DType::Int32)
                                } else {
                                    #[cfg(any(test, feature = "test-hooks"))]
                                    if inner.draft.as_mut().is_some_and(|s| {
                                        s.fail_sampled_tree_submit_seq == Some(req.seq_id)
                                    }) {
                                        if let Some(s) = inner.draft.as_mut() {
                                            s.fail_sampled_tree_submit_seq = None;
                                        }
                                        return Err(Error::from_reason(format!(
                                            "Qwen4 scheduled multi-lane tree injected sampled submit error for seq {}",
                                            req.seq_id
                                        )));
                                    }
                                    let st = sampled_trees[idx].as_ref().ok_or_else(|| {
                                        Error::from_reason(
                                            "Qwen4 scheduled multi-lane tree missing sampled tree",
                                        )
                                    })?;
                                    let sampling_cfg =
                                        req.params.sampling_config.unwrap_or_default();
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
                                        submit_sampled_tree_rows(
                                            &masked_logits,
                                            st,
                                            sampling_cfg,
                                            rng,
                                        )
                                    }
                                }
                            })();
                            match submit_res {
                                Ok(arr) => lazy_per_lane.push((idx, arr)),
                                Err(err) => lane_outcomes[idx] = Some(Err(err)),
                            }
                        }
                        if !lazy_per_lane.is_empty() {
                            let eval_refs: Vec<&MxArray> =
                                lazy_per_lane.iter().map(|(_, arr)| arr).collect();
                            let eval_started = std::time::Instant::now();
                            MxArray::eval_arrays_with_context(
                                &eval_refs,
                                "qwen4::scheduled_multi_lane_tree_accept",
                            )?;
                            inner
                                .decoder
                                .weights
                                .live
                                .record_multi_tree_verify_eval(eval_started.elapsed());
                            for (idx, arr) in lazy_per_lane {
                                let t_l = final_trees[idx].len();
                                let draw_res = (|| -> Result<Vec<i32>> {
                                    let raw = arr.to_int32()?;
                                    if raw.len() != t_l {
                                        return Err(Error::from_reason(format!(
                                            "Qwen4 scheduled multi-lane tree lane {idx} drawn len {} != tree len {t_l}",
                                            raw.len()
                                        )));
                                    }
                                    Ok(raw.as_ref().to_vec())
                                })();
                                lane_outcomes[idx] = Some(draw_res);
                            }
                        }
                        let out_vecs: Vec<Result<Vec<i32>>> = lane_outcomes
                            .into_iter()
                            .enumerate()
                            .map(|(idx, outcome)| {
                                outcome.unwrap_or_else(|| {
                                    Err(Error::from_reason(format!(
                                        "Qwen4 scheduled multi-lane tree lane {idx} missing eval outcome"
                                    )))
                                })
                            })
                            .collect();
                        Ok(out_vecs)
                    }
                }
            })() {
                Ok(v) => v,
                Err(err) => {
                    abort_all_open(inner, open_entries);
                    return Err(err);
                }
            };
            let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
            if let Some(slot) = inner.draft.as_mut() {
                slot.cost_model.observe_cuda_tree_verify(
                    num_lanes,
                    total_rows,
                    verify_ms,
                    max_ctx_len,
                );
                let calibrated_cost = slot.cost_model.tree_cost_model_for_wave_ctx(
                    num_lanes,
                    spec_indices.len(),
                    max_ctx_len,
                );
                slot.multi_tree_stats.record_verify(
                    num_lanes,
                    total_rows,
                    propose_ms,
                    verify_ms,
                    calibrated_cost,
                );
            }
            inner.decoder.weights.live.record_multi_tree_verify(
                num_lanes,
                total_rows,
                propose_ms,
                verify_ms,
            );
            inner
                .decoder
                .weights
                .live
                .record_multi_tree_verify_forward(forward_ms);

            // 8. Walk each lane's tree on CPU and record pending commits.
            //    Per-lane submission or walk errors (e.g. `submit_sampled_tree_rows`
            //    failure or empty sampled root row) roll back ONLY the failed lane
            //    and leave healthy peers ready to commit.
            if inner.draft.is_none() {
                abort_all_open(inner, open_entries);
                return Err(Error::from_reason(
                    "Qwen4 scheduled multi-lane tree missing draft slot",
                ));
            }
            let mut results_vec: Vec<Result<ScheduledSoloTreeVerifyResult>> =
                Vec::with_capacity(num_lanes);
            let mut pending_map = std::collections::HashMap::with_capacity(num_lanes);
            let mut failed_entries: Vec<PendingScheduledMultiLaneTreeEntry> = Vec::new();
            for (((idx, req), entry), drawn_res) in lanes
                .iter()
                .enumerate()
                .zip(open_entries)
                .zip(per_lane_tokens)
            {
                let tree = &final_trees[idx];
                let tree_nodes = tree.len();
                let draft_count =
                    tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
                let lane_res: Result<ScheduledSoloTreeVerifyResult> = (|| {
                    let drawn = drawn_res?;
                    let slot = inner.draft.as_mut().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled multi-lane tree missing draft slot")
                    })?;
                    if !lane_speculative[idx] || tree_nodes == 1 {
                        let tok = drawn[0];
                        if tok < 0 {
                            return Err(Error::from_reason(format!(
                                "Qwen4 scheduled multi-lane tree AR peer seq {} returned empty sampled row",
                                req.seq_id
                            )));
                        }
                        Ok(ScheduledSoloTreeVerifyResult {
                            tree: DsparkTreeGreedyResult {
                                accepted_nodes: vec![0],
                                emitted_tokens: vec![tok as u32],
                                is_contiguous_prefix: true,
                                draft_count: 0,
                                tree_nodes,
                                accepted_draft_count: 0,
                            },
                            trailing_empty_row_error: None,
                        })
                    } else if per_lane_greedy[idx] {
                        let target_argmax: Vec<u32> =
                            drawn.iter().map(|&v| v as u32).collect();
                        let lattice = lattices[idx].as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 scheduled multi-lane tree missing lattice")
                        })?;
                        let lookup = lookups[idx].as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 scheduled multi-lane tree missing lookup")
                        })?;
                        let (walk, _lookup_acc) = finalize_tree_greedy_walk(
                            tree,
                            &target_argmax,
                            lookup,
                            TreeLookupSource::Lattice(lattice),
                            &mut slot.verify_budget,
                            &mut slot.lookup_acceptance,
                        );
                        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
                        Ok(ScheduledSoloTreeVerifyResult {
                            tree: DsparkTreeGreedyResult {
                                accepted_nodes: walk.accepted_nodes,
                                emitted_tokens: walk.emitted_tokens,
                                is_contiguous_prefix: walk.is_contiguous_prefix,
                                draft_count,
                                tree_nodes,
                                accepted_draft_count,
                            },
                            trailing_empty_row_error: None,
                        })
                    } else {
                        let lattice = lattices[idx].as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 scheduled multi-lane tree missing lattice")
                        })?;
                        let lookup = lookups[idx].as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 scheduled multi-lane tree missing lookup")
                        })?;
                        let (walked, _lookup_acc) = finalize_sampled_tree_walk_deferred(
                            tree,
                            &drawn,
                            req.stop_tokens,
                            lookup,
                            lattice,
                            &mut slot.verify_budget,
                            &mut slot.lookup_acceptance,
                        )?;
                        let walk = walked.walk;
                        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
                        Ok(ScheduledSoloTreeVerifyResult {
                            tree: DsparkTreeGreedyResult {
                                accepted_nodes: walk.accepted_nodes,
                                emitted_tokens: walk.emitted_tokens,
                                is_contiguous_prefix: walk.is_contiguous_prefix,
                                draft_count,
                                tree_nodes,
                                accepted_draft_count,
                            },
                            trailing_empty_row_error: walked.trailing_empty_row_error,
                        })
                    }
                })();
                match lane_res {
                    Ok(res) => {
                        pending_map.insert(entry.seq_id, entry);
                        results_vec.push(Ok(res));
                    }
                    Err(err) => {
                        failed_entries.push(entry);
                        results_vec.push(Err(err));
                    }
                }
            }
            if !failed_entries.is_empty() {
                abort_all_open(inner, failed_entries);
            }
            if !pending_map.is_empty()
                && let Some(slot) = inner.draft.as_mut()
            {
                slot.pending_multi_lane_tree = Some(PendingScheduledMultiLaneTree {
                    wave_lanes: num_lanes,
                    lanes: pending_map,
                });
            }
            Ok(Some(results_vec))
        })
    }

    /// Commit clamped accepted paths from a scheduled multi-lane CUDA VerifyTree
    /// wave, queueing compacted accepted target hidden taps onto each draft
    /// lane's `pending_taps` for the next wave's `append_batched`, and flushing
    /// all updated caches + taps + pool writes in ONE CUDA async eval batch.
    pub(in super::super::super) fn commit_scheduled_multi_lane_verify_tree_impl(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
    ) -> Result<Vec<Result<()>>> {
        if commits.is_empty() {
            return Ok(Vec::new());
        }
        let commit_started = std::time::Instant::now();
        let mut results: Vec<Result<()>> = Vec::with_capacity(commits.len());
        let mut committed_seqs: Vec<SeqId> = Vec::with_capacity(commits.len());
        let mut tap_flush_by_seq: Vec<(SeqId, Vec<MxArray>)> = Vec::with_capacity(commits.len());
        let mut block_sels_by_seq: std::collections::HashMap<
            SeqId,
            (crate::kernels::qwen4::PagedQsaBlockSelection, usize),
        > = std::collections::HashMap::with_capacity(commits.len());
        let mut any_war_eval = false;
        let mut committed_keep_sum = 0usize;
        let mut committed_draft_accepted_sum = 0usize;
        let mut committed_lane_count = 0usize;
        let mut noncontig_count = 0usize;

        self.in_decode_pass(|inner| {
            let keep_window = inner
                .draft
                .as_ref()
                .map(|s| super::ring_rows(&s.model))
                .unwrap_or(0);
            let wave_lanes = inner
                .draft
                .as_ref()
                .and_then(|s| s.pending_multi_lane_tree.as_ref())
                .map(|p| p.wave_lanes);
            // Do NOT toggle `CudaGraphsGuard` here: `mlx::core::cu::set_use_cuda_graphs`
            // runs an unconditional `mlx::core::synchronize(default_stream)` on both entry
            // and drop, forcing 2x `cudaStreamSynchronize()` stalls per cycle and defeating
            // the async target-commit + eager DFlash2 context-append flushes below. All
            // commit ops are CUDA-graph-safe (matching `commit_scheduled_solo_verify_tree_impl`).
            for commit in commits {
                let seq_id = commit.seq_id;
                let pool_snapshot = inner
                    .decoder
                    .paged
                    .as_ref()
                    .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::snapshot_pending_pool_writes);
                let res = (|| -> Result<()> {
                    let mut pending = inner
                        .draft
                        .as_mut()
                        .and_then(|s| s.pending_multi_lane_tree.as_mut())
                        .and_then(|p| p.lanes.remove(&seq_id))
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen4 scheduled multi-lane commit_tree without open verify tree for seq {seq_id}"
                            ))
                        })?;
                    // Multi-lane verify-tree cycles never count as solo full-accept for Chain-32.
                    inner.reset_lane_last_full_accept(seq_id);
                    let keep = commit.keep_nodes.len();
                    let total = pending.ticket.tree_tokens.len();
                    if keep == 0
                        || keep > total
                        || commit.keep_nodes[0] != 0
                        || commit.keep_nodes.iter().any(|&idx| idx >= total)
                    {
                        if inner.activate_paged_seq(seq_id).is_ok() {
                            inner.decoder.abort_tree_deferred(pending.ticket);
                        } else {
                            crate::array::synchronize();
                            if let Some(adapter) = inner.decoder.paged.as_mut() {
                                adapter.discard_pending_pool_writes();
                                if adapter.activate_request(seq_id).is_ok() {
                                    let _ = adapter.rollback_last_tokens(total as u32);
                                }
                            }
                        }
                        return Err(Error::from_reason(format!(
                            "Qwen4 scheduled multi-lane commit_tree invalid keep_nodes={:?} for T={total}",
                            commit.keep_nodes
                        )));
                    }
                    if let Err(err) = inner.activate_paged_seq(seq_id) {
                        crate::array::synchronize();
                        if let Some(adapter) = inner.decoder.paged.as_mut() {
                            adapter.discard_pending_pool_writes();
                            if adapter.activate_request(seq_id).is_ok() {
                                let _ = adapter.rollback_last_tokens(total as u32);
                            }
                        }
                        return Err(err);
                    }
                    let mut boundary_capture: Option<(
                        usize,
                        super::super::super::prefix_state::Cell,
                    )> = None;
                    if inner.design_b_bf16_enabled() {
                        let base_len = pending.position;
                        let end_len = base_len + keep;
                        let stride = super::super::super::Inner::bf16_decode_checkpoint_stride();
                        if base_len / stride < end_len / stride && !end_len.is_multiple_of(stride) {
                            let boundary = (end_len / stride) * stride;
                            let keep_b = boundary - base_len;
                            if inner.preflight_bf16_decode_checkpoint(seq_id, boundary) {
                                let grid = inner.decoder.prefill_slice_size();
                                if let Ok(Some(cell)) = inner.decoder.cell_from_tree_prefix(
                                    &pending.ticket,
                                    &commit.keep_nodes[..keep_b],
                                    commit.is_contiguous_prefix,
                                    grid,
                                ) {
                                    boundary_capture = Some((boundary, cell));
                                }
                            }
                        }
                    }
                    let is_active_draft_lane = inner
                        .draft
                        .as_ref()
                        .and_then(|s| s.lanes.get(&seq_id))
                        .is_some_and(|l| l.active_turn);
                    let compacted_rows = if is_active_draft_lane && !pending.taps.is_empty() {
                        match tapped_tree_rows(
                            &pending.taps,
                            pending.position,
                            commit.keep_nodes,
                            commit.is_contiguous_prefix,
                        ) {
                            Ok(rows) => Some(rows),
                            Err(err) => {
                                inner.decoder.abort_tree_deferred(pending.ticket);
                                return Err(err);
                            }
                        }
                    } else {
                        None
                    };
                    let qsa_block_sel = pending.ticket.qsa_block_selection.take();
                    let last_accepted_row = commit.keep_nodes.last().copied().unwrap_or(0);
                    let needs_war_eval = inner.decoder.commit_tree_deferred_inner(
                        pending.ticket,
                        commit.keep_nodes,
                        commit.is_contiguous_prefix,
                        pending.is_chain,
                        true,
                    )?;
                    any_war_eval |= needs_war_eval;
                    if let Some((sel, row_off)) = qsa_block_sel {
                        block_sels_by_seq.insert(seq_id, (sel, row_off + last_accepted_row));
                    }
                    inner.sync_saved_history_from_decoder();
                    if let Some(rows) = compacted_rows {
                        tap_flush_by_seq.push((seq_id, rows.clone()));
                        if let Some(slot) = inner.draft.as_mut()
                            && let Some(lane) = slot.lanes.get_mut(&seq_id).filter(|l| l.active_turn)
                        {
                            lane.pre_propose_rollback = None;
                            lane.context.clear_pre_propose_handles();
                            lane.push_taps(
                                vec![TappedRows {
                                    first: pending.position,
                                    hidden: rows,
                                }],
                                keep_window,
                            );
                        }
                    }
                    if let Some((boundary, cell)) = boundary_capture {
                        inner.store_bf16_decode_checkpoint(seq_id, boundary, cell);
                    } else {
                        inner.maybe_capture_bf16_decode_checkpoint(seq_id);
                    }
                    committed_seqs.push(seq_id);
                    committed_keep_sum += keep;
                    committed_draft_accepted_sum += keep.saturating_sub(1);
                    committed_lane_count += 1;
                    if !commit.is_contiguous_prefix {
                        noncontig_count += 1;
                    }
                    Ok(())
                })();
                if res.is_err()
                    && let Some(snapshot) = pool_snapshot
                    && let Some(adapter) = inner.decoder.paged.as_mut()
                {
                    // Restore prior committed lanes' pending KV compactions so a
                    // later lane's abort/discard never drops a successful peer's
                    // lazy pool writes (and drops any partial writes from this
                    // failed lane).
                    adapter.restore_pending_pool_writes(snapshot);
                }
                results.push(res);
            }
            if let Some(slot) = inner.draft.as_mut()
                && slot
                    .pending_multi_lane_tree
                    .as_ref()
                    .is_some_and(|p| p.lanes.is_empty())
            {
                slot.pending_multi_lane_tree = None;
            }
            if !committed_seqs.is_empty() {
                // Determine which committed lanes qualify for Stage A eager
                // DFlash2 context append before submitting the target batch so
                // their raw taps can be held in `eager_tap_fallback` instead of
                // being flushed redundantly with target state.
                let mut eager_ready: Vec<(SeqId, Vec<u32>)> = Vec::new();
                if let Some(slot) = inner.draft.as_ref() {
                    let expected_taps = slot.model.config.target_layers.len();
                    let active_seq = inner.active_seq;
                    let decoder_history = inner.decoder.history.as_slice();
                    let rows_map = &inner.rows;
                    for &seq_id in &committed_seqs {
                        let Some(history) = super::seq_history_ref(
                            active_seq,
                            decoder_history,
                            rows_map,
                            seq_id,
                        ) else {
                            continue;
                        };
                        let Some(lane) = slot.lanes.get(&seq_id).filter(|l| l.active_turn) else {
                            continue;
                        };
                        let ctx_len = usize::try_from(lane.context.logical_len()).ok();
                        if lane.pending_taps.len() == 1
                            && let Some(base) = ctx_len
                            && base < history.len()
                            && lane.context.token_history() == &history[..base]
                            && lane.pending_taps[0].first == base
                            && lane.pending_taps[0].rows().ok() == Some(history.len() - base)
                            && lane.pending_taps[0].hidden.len() == expected_taps
                            && expected_taps > 0
                            && slot
                                .model
                                .validate_context_for_append(&lane.context, history.len() - base)
                                .is_ok()
                        {
                            eager_ready.push((seq_id, history[base..].to_vec()));
                        }
                    }
                }

                let (eager_tap_fallback, non_eager_taps): (
                    Vec<(SeqId, Vec<MxArray>)>,
                    Vec<(SeqId, Vec<MxArray>)>,
                ) = tap_flush_by_seq
                    .into_iter()
                    .partition(|(seq_id, _)| eager_ready.iter().any(|(s, _)| s == seq_id));

                // 1. Submit committed target state (KV writes, caches, pending
                //    GDN, and non-eager taps) FIRST as an independent async eval
                //    batch so target progress is committed before any eager
                //    draft append work runs.
                let target_flush_res = (|| -> Result<()> {
                    let pool_writes = inner
                        .decoder
                        .paged
                        .as_ref()
                        .map(|a| a.pending_pool_write_arrays_for_eval())
                        .unwrap_or_default();
                    let mut target_flush: Vec<&MxArray> = Vec::new();
                    for &seq_id in &committed_seqs {
                        if inner.active_seq == Some(seq_id) {
                            target_flush
                                .extend(inner.decoder.caches.iter().flat_map(LayerCache::arrays));
                            target_flush.extend(
                                inner
                                    .decoder
                                    .cuda_pending_gdn
                                    .iter()
                                    .flatten()
                                    .flat_map(super::super::CudaPendingGdn::arrays),
                            );
                        } else if let Some(st) = inner.rows.get(&seq_id) {
                            target_flush.extend(st.arrays());
                        }
                    }
                    for (_, rows) in &non_eager_taps {
                        target_flush.extend(rows.iter());
                    }
                    target_flush.extend(pool_writes.iter());
                    if !target_flush.is_empty() {
                        if any_war_eval && !crate::accelerator::cuda_ops_available() {
                            // Non-CUDA fallback: drain in-place KV compactions synchronously.
                            MxArray::eval_arrays_with_context(
                                &target_flush,
                                "qwen4::draft::commit_multi_lane_tree_war",
                            )?;
                        } else {
                            // On CUDA, every cross-stream op (`mlx_cuda_kv_copy_{d2d,d2h,h2d}_batch`,
                            // `try_grow_pool`, `shrink_to`) unconditionally synchronizes
                            // `default_stream(Device::gpu)` before touching recycled blocks, and
                            // same-stream next-wave writes execute strictly after compaction on
                            // CUDA's FIFO default stream.
                            MxArray::async_eval_arrays_with_context(
                                &target_flush,
                                "qwen4::draft::commit_multi_lane_tree",
                            )?;
                        }
                    }
                    if let Some(adapter) = inner.decoder.paged.as_mut() {
                        adapter.mark_pending_pool_writes_submitted();
                    }
                    Ok(())
                })();
                if let Err(err) = target_flush_res {
                    crate::array::synchronize();
                    if let Some(adapter) = inner.decoder.paged.as_mut() {
                        adapter.discard_pending_pool_writes();
                    }
                    return Err(err);
                }

                // 2. Stage A eager DFlash2 context append: fuse + project +
                //    write accepted target taps into each ready draft lane's
                //    ring KV cache and submit its draft ring arrays in an
                //    isolated async eval batch. Keep `DFlash2AppendRollback`
                //    and `pending_taps` intact until the draft submission
                //    succeeds; any draft error rolls back cleanly, flushes
                //    `eager_tap_fallback` best-effort, logs a warning, and
                //    NEVER fails the already-committed target turns.
                let mut fallback_tap_seqs: Vec<SeqId> = Vec::new();
                if !eager_ready.is_empty()
                    && let Some(slot) = inner.draft.as_mut()
                {
                    let model = std::sync::Arc::clone(&slot.model);
                    let mut extracted: Vec<(
                        SeqId,
                        super::DraftLane,
                        Vec<u32>,
                        DFlash2AppendRollback,
                    )> = Vec::with_capacity(eager_ready.len());
                    for (seq, kept_tokens) in eager_ready {
                        if let Some(lane) = slot.lanes.remove(&seq) {
                            match lane.context.snapshot_for_append_lazy(kept_tokens.len()) {
                                Ok(rb) => extracted.push((seq, lane, kept_tokens, rb)),
                                Err(err) => {
                                    tracing::warn!(
                                        "Qwen4Exp draft: eager commit snapshot failed for seq {seq} ({err}); deferring to next wave"
                                    );
                                    slot.lanes.insert(seq, lane);
                                    fallback_tap_seqs.push(seq);
                                }
                            }
                        }
                    }
                    if !extracted.is_empty() {
                        let rb_refs: Vec<&DFlash2AppendRollback> =
                            extracted.iter().map(|(_, _, _, rb)| rb).collect();
                        if let Err(err) = DFlash2ContextCache::materialize_append_rollbacks(
                            &rb_refs,
                            "dflash2::snapshot_for_commit_eager_append",
                        ) {
                            tracing::warn!(
                                "Qwen4Exp draft: eager commit rollback materialization failed ({err}); deferring to next wave"
                            );
                            for (seq, lane, ..) in extracted {
                                slot.lanes.insert(seq, lane);
                                fallback_tap_seqs.push(seq);
                            }
                        } else {
                            let fused_all = {
                                let lane_taps: Vec<&[MxArray]> = extracted
                                    .iter()
                                    .map(|(_, lane, _, _)| lane.pending_taps[0].hidden.as_slice())
                                    .collect();
                                model.fuse_context_batched(&lane_taps)
                            };
                            let batch_res = fused_all.and_then(|fused| {
                                let mut refs: Vec<(&mut DFlash2ContextCache, &[u32])> = extracted
                                    .iter_mut()
                                    .map(|(_, lane, toks, _)| (&mut lane.context, toks.as_slice()))
                                    .collect();
                                DFlash2ContextCache::append_batched(&model, &fused, &mut refs)
                            });
                            let allow_multi_refresh = slot.draft_archive_multi_lane;
                            let mut refreshed_counts: Vec<usize> = Vec::new();
                            let draft_res = batch_res.and_then(|()| {
                                if allow_multi_refresh {
                                    for (seq, lane, _, _) in &mut extracted {
                                        if lane.context.needs_virtual_refresh()
                                            && let Some((sel, abs_row)) = block_sels_by_seq.get(seq)
                                        {
                                            match extract_row_qsa_blocks(sel, *abs_row) {
                                                Ok(Some(row_blocks)) => {
                                                    if lane
                                                        .context
                                                        .maybe_refresh_virtual_window(
                                                            &model,
                                                            &row_blocks,
                                                        )
                                                        .unwrap_or(false)
                                                    {
                                                        refreshed_counts.push(
                                                            lane.context.last_retrieved_blocks(),
                                                        );
                                                    }
                                                }
                                                Ok(None) | Err(_) => {
                                                    lane.context.note_virtual_refresh_skipped();
                                                }
                                            }
                                        }
                                    }
                                }
                                let mut draft_flush: Vec<&MxArray> = Vec::new();
                                for (_, lane, _, _) in &extracted {
                                    lane.context.collect_arrays(&mut draft_flush);
                                }
                                if let Err(err) = submit_eager_draft_flush(&draft_flush) {
                                    crate::array::synchronize();
                                    return Err(err);
                                }
                                Ok(())
                            });
                            match draft_res {
                                Ok(()) => {
                                    if let Some(lanes) = wave_lanes {
                                        for ret_blks in refreshed_counts {
                                            slot.multi_tree_stats
                                                .record_archive_refresh(lanes, ret_blks);
                                        }
                                    }
                                    for (seq, mut lane, _, _) in extracted {
                                        lane.pending_taps.clear();
                                        lane.pre_propose_rollback = None;
                                        lane.context.clear_pre_propose_handles();
                                        slot.lanes.insert(seq, lane);
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        "Qwen4Exp draft: eager commit append_batched failed ({err}); restoring draft rollbacks and keeping pending_taps"
                                    );
                                    for (seq, mut lane, _, rb) in extracted {
                                        if let Err(rb_err) = lane.context.restore_append_rollback(rb)
                                        {
                                            tracing::warn!(
                                                "Qwen4Exp draft: eager commit rollback failed for seq {seq} ({rb_err}); resetting draft context"
                                            );
                                            lane.context.reset();
                                        }
                                        slot.lanes.insert(seq, lane);
                                        fallback_tap_seqs.push(seq);
                                    }
                                }
                            }
                        }
                    }
                }
                if !fallback_tap_seqs.is_empty() {
                    let mut fallback_flush: Vec<&MxArray> = Vec::new();
                    for (seq_id, rows) in &eager_tap_fallback {
                        if fallback_tap_seqs.contains(seq_id) {
                            fallback_flush.extend(rows.iter());
                        }
                    }
                    if !fallback_flush.is_empty() {
                        let _ = MxArray::async_eval_arrays_with_context(
                            &fallback_flush,
                            "qwen4::draft::eager_append_tap_fallback",
                        );
                    }
                }
            }
            if committed_lane_count > 0
                && let Some(lanes) = wave_lanes
            {
                let commit_ms = commit_started.elapsed().as_secs_f64() * 1e3;
                if let Some(slot) = inner.draft.as_mut() {
                    slot.multi_tree_stats.record_commit(
                        lanes,
                        committed_keep_sum,
                        committed_lane_count,
                        noncontig_count,
                        commit_ms,
                    );
                }
                inner
                    .decoder
                    .weights
                    .live
                    .record_multi_tree_commit(commit_ms);
                inner
                    .decoder
                    .weights
                    .live
                    .record_multi_tree_accepted(lanes, committed_draft_accepted_sum);
            }
            Ok(results)
        })
    }

    /// Abort uncommitted scheduled multi-lane CUDA VerifyTree entries for `seq_ids`.
    pub(in super::super::super) fn abort_scheduled_multi_lane_verify_tree_impl(
        &mut self,
        seq_ids: &[SeqId],
    ) {
        let mut to_abort = Vec::new();
        if let Some(slot) = self.draft.as_mut()
            && let Some(pending) = slot.pending_multi_lane_tree.as_mut()
        {
            for &seq_id in seq_ids {
                if let Some(entry) = pending.lanes.remove(&seq_id) {
                    to_abort.push(entry);
                }
            }
            if pending.lanes.is_empty() {
                slot.pending_multi_lane_tree = None;
            }
        }
        for entry in to_abort {
            self.reset_lane_last_full_accept(entry.seq_id);
            if self.activate_paged_seq(entry.seq_id).is_ok() {
                self.decoder.abort_tree_deferred(entry.ticket);
            } else {
                crate::array::synchronize();
            }
        }
    }

    /// Arm a one-shot fault injection that fails the eager DFlash2 draft
    /// `async_eval` submission inside `commit_scheduled_multi_lane_verify_tree`
    /// after target commit and target submission have succeeded.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn with_fail_next_eager_draft_async_eval<T>(f: impl FnOnce() -> T) -> T {
        struct Guard(bool);
        impl Drop for Guard {
            fn drop(&mut self) {
                FAIL_NEXT_EAGER_DRAFT_ASYNC_EVAL.with(|c| c.set(self.0));
            }
        }
        let prev = FAIL_NEXT_EAGER_DRAFT_ASYNC_EVAL.with(|c| c.replace(true));
        let _guard = Guard(prev);
        f()
    }
}

#[cfg(any(test, feature = "test-hooks"))]
std::thread_local! {
    static FAIL_NEXT_EAGER_DRAFT_ASYNC_EVAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn submit_eager_draft_flush(draft_flush: &[&MxArray]) -> Result<()> {
    #[cfg(any(test, feature = "test-hooks"))]
    if FAIL_NEXT_EAGER_DRAFT_ASYNC_EVAL.with(|c| c.replace(false)) {
        return Err(Error::from_reason(
            "injected eager DFlash2 async_eval failure for test",
        ));
    }
    if !draft_flush.is_empty() {
        MxArray::async_eval_arrays_with_context(draft_flush, "qwen4::draft::eager_append_batched")?;
    }
    Ok(())
}

pub(super) fn submit_eager_draft_flush_metal(draft_flush: &[&MxArray]) -> Result<()> {
    #[cfg(any(test, feature = "test-hooks"))]
    if FAIL_NEXT_EAGER_DRAFT_ASYNC_EVAL.with(|c| c.replace(false)) {
        return Err(Error::from_reason(
            "injected eager DFlash2 async_eval failure for test",
        ));
    }
    if !draft_flush.is_empty() {
        MxArray::flush_graph_barrier_with_context(
            draft_flush,
            "qwen4::draft::eager_append_batched_metal",
        )?;
    }
    Ok(())
}
