use super::super::{LayerCache, TappedRows, TreeVerifyTicket, tapped_tree_rows};
use super::{DraftStepper, Verified};
use crate::array::MxArray;
use crate::engine::backend::DsparkTreeGreedyResult;
use crate::engine::dspark_turn::{ActiveTreeVerifyContext, active_tree_verify_context};
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult,
};
use crate::engine::penalties::mask_suppressed_token;
use crate::models::qwen3_5::verify_tree::cuda::{
    TreeLookupSource, finalize_tree_greedy_walk, prepare_tree_lookup, select_tree_gpu,
};
use crate::models::qwen3_5::verify_tree::sampled::{
    build_sampled_verify_tree_with_budget, finalize_sampled_tree_walk,
    finalize_sampled_tree_walk_deferred, plan_sampled_verify_tree_size,
    sampled_tree_params_supported, submit_sampled_tree_rows,
};
use crate::models::qwen3_5::verify_tree::{
    DraftLattice, LookupAgreement, MAX_TREE_NODES, TreeCostModel, TreeDeviceViews, VerifyTree,
    build_verify_tree, build_verify_tree_cost_aware,
};
use crate::sampling::is_greedy_temperature;
use crate::transformer::paged_kv_cache_adapter::SeqId;
use napi::{Error, Result};
use rand::SeedableRng;

/// Open uncommitted scheduled solo CUDA VerifyTree cycle held on [`super::DraftSlot`].
pub(in super::super::super) struct PendingScheduledSoloTree {
    pub(in super::super::super) seq_id: SeqId,
    pub(in super::super::super) position: usize,
    pub(in super::super::super) is_chain: bool,
    pub(in super::super::super) ticket: TreeVerifyTicket,
    pub(in super::super::super) taps: Vec<TappedRows>,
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

/// Per-turn scheduled solo VerifyTree phase timing & acceptance stats, printed
/// on `end_draft_turn` when `MLX_QWEN4_TREE_STATS=1`.
#[derive(Default)]
pub(in super::super::super) struct SoloTreeStats {
    cycles: usize,
    nodes_sum: usize,
    accepted_sum: usize,
    noncontig_commits: usize,
    propose_ms: f64,
    verify_ms: f64,
    commit_ms: f64,
}

impl SoloTreeStats {
    pub(super) fn record_verify(&mut self, tree_nodes: usize, propose_ms: f64, verify_ms: f64) {
        self.cycles += 1;
        self.nodes_sum += tree_nodes;
        self.propose_ms += propose_ms;
        self.verify_ms += verify_ms;
    }

    pub(super) fn record_commit(&mut self, accepted: usize, noncontig: bool, commit_ms: f64) {
        self.accepted_sum += accepted;
        if noncontig {
            self.noncontig_commits += 1;
        }
        self.commit_ms += commit_ms;
    }

    pub(super) fn print_and_reset(&mut self, cost: &TreeCostModel, fixed: Option<usize>) {
        if self.cycles > 0 && env_flag_default("MLX_QWEN4_TREE_STATS", false) {
            let c = self.cycles as f64;
            eprintln!(
                "[qwen4-solo-tree-stats] cycles={} mean_T={:.2} mean_acc={:.2} noncontig={} propose_ms={:.2} verify_ms={:.2} commit_ms={:.2} cost=({:.1}+{:.2}*T) fixed={:?}",
                self.cycles,
                self.nodes_sum as f64 / c,
                self.accepted_sum as f64 / c,
                self.noncontig_commits,
                self.propose_ms / c,
                self.verify_ms / c,
                self.commit_ms / c,
                cost.base_ms,
                cost.slope_ms,
                fixed,
            );
        }
        *self = Self::default();
    }
}

pub(super) fn env_qwen4_tree_cost_model(decoder: &super::super::Decoder) -> TreeCostModel {
    let mut model = if !cfg!(any(test, feature = "test-hooks"))
        && !crate::accelerator::host_has_metal()
        && super::super::super::cuda_qwen4_fast_enabled()
    {
        let c = &decoder.config;
        if c.hidden_size <= 2048 && c.num_hidden_layers <= 40 && c.num_experts <= 256 {
            if decoder.weights.has_any_nvfp4_experts() {
                // Qwen4-35B-A3B ModelOpt NVFP4 (grouped BF16-TC MMA) calibrated on RTX Spark N1X
                TreeCostModel {
                    base_ms: 26.0,
                    slope_ms: 1.7,
                    min_nodes: 8,
                    bucketed: true,
                }
            } else {
                // Qwen4-35B-A3B GGUF UD-Q4_K_XL calibrated on RTX Spark N1X
                TreeCostModel {
                    base_ms: 24.0,
                    slope_ms: 2.0,
                    min_nodes: 8,
                    bucketed: true,
                }
            }
        } else {
            TreeCostModel {
                base_ms: 46.0,
                slope_ms: 1.7,
                min_nodes: 6,
                bucketed: true,
            }
        }
    } else {
        TreeCostModel::QWEN4_MOE_DEFAULT
    };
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
        model.min_nodes = parsed.clamp(1, MAX_TREE_NODES);
    }
    model.bucketed = env_flag_default("MLX_QWEN4_TREE_BUCKETED", model.bucketed);
    model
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
            eprintln!(
                "[qwen4-tree-stats] cycles={} mean_T={:.2} mean_acc={:.2} noncontig={} lookup_acc={} propose_ms={:.2} verify_ms={:.2} cost=({:.1}+{:.2}*T) fixed={:?}",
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
        let lookup = prepare_tree_lookup(&self.lookup_index, self.lookup_enabled, max_depth);

        let temperature = ctx.sampling.temperature.unwrap_or(1.0) as f32;
        let max_cap = max_nodes.clamp(1, MAX_TREE_NODES).min(avail_window);
        let (effective_cap, cost_opt) = match self.tree_fixed_max_nodes {
            Some(fixed) => (max_cap.min(fixed).max(1), None),
            None => (max_cap, Some(&self.tree_cost_model)),
        };

        // Plan tree width deterministically BEFORE seeding/touching RNG so no
        // branch size depends on RNG draws under tight context caps.
        let mut planned_nodes = plan_sampled_verify_tree_size(
            anchor,
            &lattice,
            &lookup,
            effective_cap,
            temperature,
            &self.verify_budget,
            &self.lookup_acceptance,
            cost_opt,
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
        let tree_nodes = sampled_tree.tree.len();

        let drawn_tokens: Vec<i32> = match (|| -> Result<Vec<i32>> {
            let masked_logits = if let Some(open_id) = ctx.suppressed_open_token {
                mask_suppressed_token(&logits, open_id)?
            } else {
                logits
            };
            let drawn_arr =
                submit_sampled_tree_rows(&masked_logits, &sampled_tree, ctx.sampling, &mut rng)?;
            MxArray::eval_arrays_with_context(&[&drawn_arr], "qwen4::tree_sampled_accept")?;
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
                    max_cap,
                    Some(lookup.eff_max_depth),
                    false,
                    &self.verify_budget,
                    &self.lookup_acceptance,
                    &self.tree_cost_model,
                )
            };
            let views = tree.to_device_views()?;
            (tree, views, TreeLookupBacking::Lattice(lattice))
        };
        let propose_us = t_propose.elapsed().as_micros() as u64;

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
            MxArray::eval_arrays_with_context(&[&argmax], "qwen4::tree_greedy_accept")?;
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
        let verified = self
            .verified
            .take()
            .ok_or_else(|| Error::from_reason("Qwen4 draft tree commit has no verify"))?;
        let Verified::TreeDeferred {
            position,
            is_chain,
            ticket,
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
        self.decoder.commit_tree_deferred(
            ticket,
            accepted_nodes,
            is_contiguous_prefix,
            is_chain,
        )?;
        let post_commit = (|| -> Result<()> {
            let fused = self.draft.fuse_context(&rows)?;
            self.context
                .append(self.draft, &fused, position as i32, &accepted_tokens)?;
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
        if !slot.tree_enabled || slot.pending_solo_tree.is_some() {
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
            let (draft_model, tree_fixed_max_nodes, lookup_enabled, tree_cost_model) = {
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
                    let synced = lane.lookup_index.len();
                    let diverged = synced > token_history.len()
                        || (synced > 0
                            && lane.lookup_index.tokens()[synced - 1]
                                != token_history[synced - 1]);
                    if diverged {
                        lane.lookup_index.reset();
                    }
                    let synced = lane.lookup_index.len();
                    if synced < token_history.len() {
                        lane.lookup_index.append(&token_history[synced..]);
                    }
                }
                (
                    slot.model.clone(),
                    slot.tree_fixed_max_nodes,
                    slot.lookup_enabled,
                    slot.tree_cost_model,
                )
            };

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

            let avail_window = inner.decoder.context_window.saturating_sub(position);
            // Bound `cap` by `max_depth + 1` so `tree.len() <= remaining` ALWAYS holds.
            let max_cap = req_max_nodes
                .min(max_depth.saturating_add(1))
                .min(avail_window)
                .clamp(1, MAX_TREE_NODES);
            let (effective_cap, cost_opt) = match tree_fixed_max_nodes {
                Some(fixed) => (max_cap.min(fixed).max(1), None),
                None => (max_cap, Some(&tree_cost_model)),
            };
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
                            max_cap,
                            Some(lookup.eff_max_depth.min(max_depth)),
                            false,
                            &slot.verify_budget,
                            &slot.lookup_acceptance,
                            &tree_cost_model,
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
                    MxArray::eval_arrays_with_context(
                        &[&argmax],
                        "qwen4::scheduled_solo_tree_greedy",
                    )?;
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
                    let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                    slot.solo_tree_stats
                        .record_verify(tree_nodes, propose_ms, verify_ms);
                    slot.pending_solo_tree = Some(PendingScheduledSoloTree {
                        seq_id,
                        position,
                        is_chain,
                        ticket,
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
                        effective_cap,
                        temperature,
                        &slot.verify_budget,
                        &slot.lookup_acceptance,
                        cost_opt,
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
                let drawn_tokens: Vec<i32> = match (|| -> Result<Vec<i32>> {
                    let masked_logits = if let Some(open_id) = suppressed_open_token {
                        mask_suppressed_token(&logits, open_id)?
                    } else {
                        logits
                    };
                    let drawn_arr =
                        submit_sampled_tree_rows(&masked_logits, &sampled_tree, sampling_cfg, rng)?;
                    MxArray::eval_arrays_with_context(
                        &[&drawn_arr],
                        "qwen4::scheduled_solo_tree_sampled",
                    )?;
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
                if let Some(slot) = inner.draft.as_mut() {
                    let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
                    slot.solo_tree_stats
                        .record_verify(tree_nodes, propose_ms, verify_ms);
                    slot.pending_solo_tree = Some(PendingScheduledSoloTree {
                        seq_id,
                        position,
                        is_chain,
                        ticket,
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

    /// Commit an open scheduled solo CUDA VerifyTree cycle and flush updated
    /// caches + pool writes + draft context asynchronously on CUDA.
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
            if self.activate_paged_seq(other_seq).is_ok() {
                self.decoder.abort_tree_deferred(pending.ticket);
            }
            return Err(Error::from_reason(format!(
                "Qwen4 scheduled solo commit_tree seq mismatch ({seq_id} != {other_seq})"
            )));
        }
        let keep = keep_nodes.len();
        let total = pending.ticket.tree_tokens.len();
        if keep == 0
            || keep > total
            || keep_nodes[0] != 0
            || keep_nodes.iter().any(|&idx| idx >= total)
        {
            if self.activate_paged_seq(seq_id).is_ok() {
                self.decoder.abort_tree_deferred(pending.ticket);
            } else {
                crate::array::synchronize();
                if let Some(adapter) = self.decoder.paged.as_mut() {
                    adapter.discard_pending_pool_writes();
                    if adapter.activate_request(seq_id).is_ok() {
                        let _ = adapter.rollback_last_tokens(total as u32);
                    }
                }
            }
            return Err(Error::from_reason(format!(
                "Qwen4 scheduled solo commit_tree invalid keep_nodes={keep_nodes:?} for T={total}"
            )));
        }
        let accepted_tokens: Vec<u32> = keep_nodes
            .iter()
            .map(|&idx| pending.ticket.tree_tokens[idx])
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
                return Err(err);
            }
            let mut boundary_capture: Option<(usize, super::super::super::prefix_state::Cell)> =
                None;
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
                    inner.decoder.abort_tree_deferred(pending.ticket);
                    return Err(err);
                }
            };
            inner.decoder.commit_tree_deferred(
                pending.ticket,
                keep_nodes,
                is_contiguous_prefix,
                pending.is_chain,
            )?;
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
                if let Some(adapter) = inner.decoder.paged.as_mut() {
                    adapter.discard_pending_pool_writes();
                }
                return Err(err);
            }
            if let Some((boundary, cell)) = boundary_capture {
                inner.store_bf16_decode_checkpoint(seq_id, boundary, cell);
            } else {
                inner.maybe_capture_bf16_decode_checkpoint(seq_id);
            }
            if let Some(slot) = inner.draft.as_mut() {
                let commit_ms = commit_started.elapsed().as_secs_f64() * 1e3;
                slot.solo_tree_stats
                    .record_commit(keep, !is_contiguous_prefix, commit_ms);
            }
            Ok(())
        })
    }

    /// Abort an uncommitted scheduled solo CUDA VerifyTree cycle (if any) for `seq_id`.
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
            if self.activate_paged_seq(seq_id).is_ok() {
                self.decoder.abort_tree_deferred(pending.ticket);
            } else {
                crate::array::synchronize();
            }
        }
    }
}
