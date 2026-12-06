//! Metal scheduled solo verify tree (`T <= 16`, +SAM prompt lookup, greedy AND
//! 4-child sampled Plackett-Luce tree) for `qwen4_exp`.
//!
//! Zero recurrent-state copies during verify:
//! - Layer-1 PLE: `ple_hash_ids_tree` + `ple_conv_stateless_tree`, rebuilt along
//!   `keep_nodes` on commit.
//! - 36× GDN: `qwen4::metal::gdn_verify_tree_deferred` folds prior accepted
//!   `prev_path_mask: u32` in registers and emits a lightweight tape; commit
//!   arms `MetalPendingGdn { path_mask }` with ZERO GPU work.
//! - 12× Paged QSA: depth-indexed RoPE + `qwen4::metal::paged_qsa_attention_tree_batch`
//!   with exact AR sparse top-k parity across newly completed tree blocks (GPU-lazy
//!   top-k merge + `HAS_PRE_TAIL_MASK` upper bits in `tree_ancestors`); commit compacts
//!   paged KV via `compact_kv_path_for` (`kv_mode = 2` BF16 / `kv_mode = 4` INT8) and
//!   rebuilds `index_blocks` / `index_tail` along `keep_nodes`.
//! - Final head: pure-greedy unmasked turns call `lm_head_greedy` directly
//!   without materializing `[T, 248320]` logits; 4-child sampled turns call
//!   `submit_sampled_tree_rows` (`mlx_dflash2_sampled_tree_rows`).

use std::sync::Arc;
use std::time::Instant;

use napi::{Error, Result};

use super::super::super::Inner;
use super::super::super::paged;
use super::super::*;
use super::tree_cuda::{env_flag_default, env_qwen4_tree_fixed_max_nodes};
use super::{DFlash2Model, DRAFT_VERIFY_ROWS, flush_draft_context, follow_history_lazy, ring_rows};
use crate::array::{DType, MxArray};
use crate::engine::backend::DsparkTreeGreedyResult;
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult,
};
use crate::engine::penalties::mask_suppressed_token;
use crate::models::inkling2::sampled_tree::{
    build_sampled_verify_tree_with_budget, finalize_sampled_tree_walk_deferred,
    plan_sampled_verify_tree_size, sampled_tree_params_supported, submit_sampled_tree_rows,
};
use crate::models::qwen3_5::verify_tree::cuda::{
    TreeLookupSource, finalize_tree_greedy_walk, prepare_tree_lookup,
};
use crate::models::qwen3_5::verify_tree::{
    MAX_TREE_NODES, TreeDeviceViews, VerifyTree, build_verify_tree, build_verify_tree_cost_aware,
};
use crate::sampling::is_greedy_temperature;
use crate::transformer::paged_kv_cache_adapter::SeqId;

/// Zero-clone speculative tree ticket held across `try_verify_scheduled_solo_tree`
/// -> `commit_scheduled_solo_verify_tree` (or `abort_scheduled_solo_verify_tree`).
pub(in super::super::super) struct MetalTreeVerifyTicket {
    pub(super) base_history_len: usize,
    pub(super) tree_tokens: Vec<u32>,
    pub(super) hidden_rows: Vec<MxArray>,
    pub(super) ple_tapes: Vec<Option<PleVerifyTape>>,
    pub(super) gdn_tapes: Vec<Option<GdnVerifyTape>>,
    pub(super) qsa_tapes: Vec<Option<QsaVerifyTape>>,
    pub(in super::super) taps: Option<TappedRows>,
    pub(super) logits: MxArray,
}

impl MetalTreeVerifyTicket {
    fn arrays(&self) -> Vec<&MxArray> {
        let mut out = Vec::new();
        out.extend(self.hidden_rows.iter());
        for tape in self.ple_tapes.iter().flatten() {
            if let Some(pre) = &tape.pre_conv {
                out.push(pre);
            }
            out.push(&tape.conv_in);
        }
        for tape in self.gdn_tapes.iter().flatten() {
            out.extend(tape.arrays());
        }
        for tape in self.qsa_tapes.iter().flatten() {
            out.extend(tape.pre_index_tail.iter());
            out.push(&tape.ik_rows);
        }
        if let Some(taps) = &self.taps {
            out.extend(taps.hidden.iter());
        }
        out
    }
}

/// Open uncommitted scheduled solo verify-tree cycle stored on `DraftLane`.
pub(in super::super) struct OpenMetalSoloTree {
    pub(super) anchor_pos: usize,
    pub(super) tree_len: usize,
    pub(super) ticket: MetalTreeVerifyTicket,
}

#[cfg(test)]
thread_local! {
    static TEST_FAIL_SOLO_TREE_PROPOSE: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct SoloTreeProposeFailGuard(Option<&'static str>);

#[cfg(test)]
impl Drop for SoloTreeProposeFailGuard {
    fn drop(&mut self) {
        TEST_FAIL_SOLO_TREE_PROPOSE.with(|cell| cell.set(self.0));
    }
}

#[cfg(test)]
fn fail_solo_tree_propose_once(reason: &'static str) -> SoloTreeProposeFailGuard {
    let prev = TEST_FAIL_SOLO_TREE_PROPOSE.with(|cell| cell.replace(Some(reason)));
    SoloTreeProposeFailGuard(prev)
}

#[cfg(test)]
fn check_fail_solo_tree_propose() -> Result<()> {
    if let Some(reason) = TEST_FAIL_SOLO_TREE_PROPOSE.with(|cell| cell.take()) {
        return Err(Error::from_reason(reason));
    }
    Ok(())
}

impl Decoder {
    /// Whether this decoder can run the AOT Metal paged verify-tree kernels.
    pub(in super::super::super) fn metal_tree_capable(&mut self) -> bool {
        let c = &self.config;
        let ple_ok = c.ple_layer_ids.is_empty()
            || (c.ple_conv_kernel_size == 4 && c.ngram_size == 3 && c.hc_count == 4);
        let static_ok = self.paged.is_some()
            && crate::accelerator::host_has_metal()
            && crate::engine::persistence::compiled_forward_backend_available()
            && self.weights.plan.direct
            && !self.weights.direct_fill_pass()
            && self.yarn.is_none()
            && c.gdn_metal_heads_supported()
            && c.linear_conv_kernel_dim == 4
            && matches!(c.head_dim, 128 | 256)
            && c.num_key_value_heads > 0
            && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
            && c.indexer_compress_ratio > 0
            && c.indexer_compress_ratio <= 16
            && c.indexer_budget >= c.indexer_compress_ratio
            && c.output_gate_type == "sigmoid"
            && c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.0
            && ple_ok
            && env_flag_default("MLX_QWEN4_TREE", true);
        if !static_ok {
            return false;
        }
        // `gdn_verify_tree_deferred` requires F32 GDN norm & conv1d weights
        // (matching `qsa_batch.rs::gdn_verify_lanes_layer`). Reject up front so
        // non-F32 checkpoints route cleanly to linear verification instead of
        // declining mid-tree. Cache this immutable weight-dtype check once.
        if let Some(all_f32) = self.metal_gdn_weights_f32 {
            return all_f32;
        }
        let layers = self.config.num_hidden_layers;
        let mut all_f32 = true;
        for i in 0..layers {
            if !self.config.linear(i) {
                continue;
            }
            let p = format!("layers.{i}.linear_attn");
            let g = format!("blk.{i}");
            let norm_f32 = self
                .dense(&format!("{p}.norm.weight"), &format!("{g}.ssm_norm.weight"))
                .and_then(|w| w.dtype())
                .is_ok_and(|dt| dt == DType::Float32);
            let conv_f32 = self
                .dense(
                    &format!("{p}.conv1d.weight"),
                    &format!("{g}.ssm_conv1d.weight"),
                )
                .and_then(|w| w.dtype())
                .is_ok_and(|dt| dt == DType::Float32);
            if !norm_f32 || !conv_f32 {
                all_f32 = false;
                break;
            }
        }
        self.metal_gdn_weights_f32 = Some(all_f32);
        all_f32
    }

    /// Execute one single-sequence Metal verify-tree forward pass (`T in 1..=16`)
    /// without mutating `caches[i]`, `metal_pending_gdn[i]`, `history`, or
    /// `last_chunk_hidden`. Only `adapter.record_tokens` + KV pool writes occur;
    /// on any error, `record_tokens` is rolled back cleanly.
    pub(in super::super::super) fn verify_tree_metal(
        &mut self,
        seq: SeqId,
        tree: &VerifyTree,
        views: &TreeDeviceViews,
        greedy_argmax: bool,
        capture_taps: bool,
    ) -> Result<(MxArray, MetalTreeVerifyTicket)> {
        let t = tree.len();
        if t == 0 || t > MAX_TREE_NODES {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal verify tree width {t} outside 1..={MAX_TREE_NODES}"
            )));
        }
        if self.has_media_rope() || self.yarn.is_some() {
            return Err(Error::from_reason(
                "Qwen4 Metal verify tree does not support MRoPE or YaRN",
            ));
        }
        let base = self.history.len();
        if base + t > self.context_window {
            return Err(Error::from_reason(
                "Qwen4 Metal verify tree tokens exceed context window",
            ));
        }
        if tree
            .tokens
            .iter()
            .any(|&tok| tok as usize >= self.config.vocab_size)
        {
            return Err(Error::from_reason(
                "Qwen4 Metal verify tree tokens exceed vocabulary",
            ));
        }
        self.flush_pending_tree_commit("qwen4::decoder::verify_tree_entry")?;
        self.settle_cuda_pending_gdn()?;
        self.rotary_tables.get_mut().clear();
        let started = Instant::now();
        self.verification = Some(Vec::new());
        if self.verify_routes_on_device() {
            self.device_routes = DeviceRouteMode::DirectIdentity;
        }
        self.index_planes = Some(Vec::new());
        let prev_pass = std::mem::replace(&mut self.decode_pass, true);
        let mut recorded = false;
        let result = (|| -> Result<(MxArray, MetalTreeVerifyTicket)> {
            self.check_verify_forward_headroom()?;
            self.paged_chunk_start = base;
            {
                let adapter = self.paged.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 Metal verify tree has no paged cache")
                })?;
                adapter.activate_request(seq).map_err(Error::from_reason)?;
                if adapter.request_tokens() != self.history {
                    return Err(Error::from_reason(
                        "Qwen4 Metal verify tree frontier mismatch",
                    ));
                }
                adapter
                    .record_tokens(&tree.tokens)
                    .map_err(Error::from_reason)?;
                recorded = true;
            }
            self.verify_tree_metal_pass(seq, base, tree, views, greedy_argmax, capture_taps)
        })();
        self.decode_pass = prev_pass;
        self.verification = None;
        self.device_routes = DeviceRouteMode::Off;
        self.index_planes = None;
        self.rotary_tables.get_mut().clear();
        if result.is_ok() {
            self.observe_pass(t, started.elapsed());
        } else {
            crate::array::synchronize();
            if let Some(adapter) = &mut self.paged {
                adapter.discard_pending_pool_writes();
                if recorded && adapter.activate_request(seq).is_ok() {
                    let _ = adapter.rollback_last_tokens(t as u32);
                }
            }
        }
        result
    }

    fn verify_tree_metal_pass(
        &mut self,
        seq: SeqId,
        base: usize,
        tree: &VerifyTree,
        views: &TreeDeviceViews,
        greedy_argmax: bool,
        capture_taps: bool,
    ) -> Result<(MxArray, MetalTreeVerifyTicket)> {
        let c = self.config.clone();
        let layers = c.num_hidden_layers;
        let t = tree.len();

        // Prefetch token embeddings only, then hash tree PLE ONCE and start
        // parallel `pread` + NEON decoding before Layer 0 so I/O overlaps with
        // Layer 0 GPU compute and joins at Layer 1.
        let emb_key = self.embed_key();
        let rows: Vec<usize> = tree.tokens.iter().map(|&tok| tok as usize).collect();
        if !self.weights.skips_row_prefetch(&emb_key) {
            self.weights.prefetch_table_rows(&emb_key, &rows)?;
        }
        let mut pending_ple = self.begin_async_ple_tree(&tree.tokens, &tree.parent)?;
        if pending_ple.is_none() {
            self.prefetch_tree_ple_rows(&tree.tokens, &tree.parent)?;
        }

        let emb = self.weights.lookup_rows(&emb_key, &rows)?.reshape(&[
            1,
            t as i64,
            c.hidden_size as i64,
        ])?;
        let mut x = MxArray::tile(&emb, &[1, 1, c.hc_count as i32])?;
        let dtype = x.dtype()?;

        let (tap_layers, tap_mode): (Vec<usize>, hidden_taps::TapMode) = if capture_taps {
            (
                self.hidden_tap_layers()
                    .map(<[usize]>::to_vec)
                    .unwrap_or_default(),
                self.hidden_tap_mode()
                    .unwrap_or(hidden_taps::TapMode::StreamMean),
            )
        } else {
            (Vec::new(), hidden_taps::TapMode::StreamMean)
        };
        let mut tap_buffers: Vec<Option<MxArray>> = vec![None; tap_layers.len()];

        // Build tree-invariant QSA metadata ONCE across all 12 QSA layers.
        let (page_size, block_tables, tree_slot_mapping) = {
            let adapter = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 Metal verify tree has no paged cache"))?;
            let page_size = adapter.block_size() as usize;
            let table = adapter
                .block_table_for(seq)
                .ok_or_else(|| Error::from_reason("Qwen4 Metal verify tree missing block table"))?;
            let bt = self.gather_block_cache.borrow_mut().get_or_build_row(
                table,
                page_size,
                base + t,
            )?;
            let mut slots = Vec::with_capacity(t);
            for j in 0..t {
                let slot = table
                    .absolute_slot_index((base + j) as u32)
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "Qwen4 Metal verify tree missing slot for token {}",
                            base + j
                        ))
                    })?;
                slots.push(slot);
            }
            let slot_mapping = MxArray::from_int64(&slots, &[t as i64])?;
            (page_size, bt, slot_mapping)
        };
        let tree_positions: Vec<[i64; 3]> = tree
            .depth
            .iter()
            .map(|&d| [base as i64 + i64::from(d); 3])
            .collect();
        let tree_positions_i32_vals: Vec<i32> = tree
            .depth
            .iter()
            .map(|&d| {
                i32::try_from(base as i64 + i64::from(d)).map_err(|_| {
                    Error::from_reason(format!(
                        "Qwen4 Metal verify tree position overflow at base={base} depth={d}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let tree_positions_i32 = MxArray::from_int32(&tree_positions_i32_vals, &[t as i64])?;
        let row_to_lane = MxArray::from_int32(&vec![0i32; t], &[t as i64])?;
        let query_ends_vals: Vec<i32> = (0..t).map(|j| (base + j + 1) as i32).collect();
        let query_ends = MxArray::from_int32(&query_ends_vals, &[t as i64])?;
        let tree_anchors = MxArray::from_int32(&vec![base as i32; t], &[t as i64])?;
        let max_active_tokens = base + t;

        let mut ple_tapes: Vec<Option<PleVerifyTape>> = (0..layers).map(|_| None).collect();
        let mut gdn_tapes: Vec<Option<GdnVerifyTape>> = (0..layers).map(|_| None).collect();
        let mut qsa_tapes: Vec<Option<QsaVerifyTape>> = (0..layers).map(|_| None).collect();

        let direct_metal = self.weights.direct_identity_ready(layers)
            && crate::engine::persistence::compiled_forward_backend_available();
        let mut next_normed: Option<MxArray> = None;

        for i in 0..layers {
            let has_ple = c.ple_layer_ids.contains(&(i + 1));
            let layer_x = if has_ple {
                let width = x.shape_at(2)?;
                let ple_emb = match self.finish_async_ple(&mut pending_ple, i, dtype)? {
                    Some(emb) => emb,
                    None => self.ple_embeddings_tree(&tree.tokens, &tree.parent, i, dtype)?,
                };
                let (key, value) = self.ple_projections(&ple_emb, i)?;
                let pre_conv = self.caches[i].ple_conv.clone();
                let (out, conv_in_2d) = if let Some((fused_out, fused_conv_in)) = self
                    .ple_mix_tree_metal(&x, &key, &value, i, pre_conv.as_ref(), &views.parent_i32)?
                {
                    (fused_out, fused_conv_in)
                } else {
                    let (gated_value, conv_in) = self.ple_pre_conv(&x, &key, &value, i)?;
                    let convolved =
                        self.ple_conv_stateless_tree(&conv_in, pre_conv.as_ref(), &tree.parent, i)?;
                    let out = x.add(&gated_value.add(&convolved)?)?;
                    (out, conv_in.reshape(&[t as i64, width])?)
                };
                ple_tapes[i] = Some(PleVerifyTape {
                    pre_conv,
                    conv_in: conv_in_2d,
                });
                out
            } else {
                x.clone()
            };

            let (mixed, gate) = self.hyper_rows(
                &layer_x,
                &format!("layers.{i}.attn_hyper_connection"),
                &format!("blk.{i}.hc_attn"),
                true,
                if has_ple { None } else { next_normed.as_ref() },
            )?;
            if !tap_layers.is_empty()
                && tap_mode == hidden_taps::TapMode::NextAttnMix
                && i > 0
                && let Some(slot) = tap_layers.iter().position(|&l| l + 1 == i)
            {
                tap_buffers[slot] = Some(hidden_taps::to_bf16(&mixed)?);
            }

            let branch = if c.linear(i) {
                let p = format!("layers.{i}.linear_attn");
                let g = format!("blk.{i}");
                let projections = self.gdn_projections(&mixed, &p, &g)?;
                let (out, tape) = self.gdn_verify_tree_metal_layer(&projections, views, i)?;
                gdn_tapes[i] = Some(tape);
                self.linear_rows(
                    &out,
                    &format!("{p}.out_proj.weight"),
                    &format!("{g}.ssm_out.weight"),
                )?
            } else {
                let projections = self.attention_projections(&mixed, i)?;
                let (out, tape) = self.qsa_verify_tree_metal_layer(
                    seq,
                    base,
                    dtype,
                    tree,
                    &projections,
                    &tree_positions,
                    &tree_positions_i32,
                    &tree_slot_mapping,
                    &block_tables,
                    &row_to_lane,
                    &query_ends,
                    &views.mask_u32,
                    &tree_anchors,
                    page_size,
                    max_active_tokens,
                    i,
                )?;
                qsa_tapes[i] = Some(tape);
                self.linear_rows(
                    &out,
                    &format!("layers.{i}.self_attn.o_proj.weight"),
                    &format!("blk.{i}.attn_output.weight"),
                )?
            };

            let gate = gate
                .ok_or_else(|| Error::from_reason("Qwen4 tree attention missing injection gate"))?;
            let (after_attn, mlp_normed) =
                self.inject_for_mlp(&layer_x, &branch, &gate, i, true)?;
            let (mixed_mlp, mlp_gate) = self.hyper_rows(
                &after_attn,
                &format!("layers.{i}.mlp_hyper_connection"),
                &format!("blk.{i}.hc_ffn"),
                true,
                mlp_normed.as_ref(),
            )?;
            let mlp_branch = self.moe_rows(&mixed_mlp, i)?;
            let mlp_gate = mlp_gate
                .ok_or_else(|| Error::from_reason("Qwen4 tree MLP missing injection gate"))?;
            let (next, carried_normed) =
                self.inject_for_next_layer_or_output(&after_attn, &mlp_branch, &mlp_gate, i)?;

            if !tap_layers.is_empty()
                && tap_mode == hidden_taps::TapMode::StreamMean
                && let Some(slot) = tap_layers.iter().position(|&l| l == i)
            {
                let mean = hidden_taps::stream_mean(&next, c.hc_count, c.hidden_size)?;
                tap_buffers[slot] = Some(mean);
            }
            // On direct Metal: submit early overlap flushes after L0 and L3 so
            // Metal starts executing immediately while the CPU builds L4..L39 in
            // parallel (skipping later mid-pass flushes).
            if !direct_metal || matches!(i, 0 | 3) {
                if let Some(ref normed) = carried_normed {
                    self.submit(&[&next, normed], "qwen4::decoder::verify_tree_layer")?;
                } else {
                    self.submit(&[&next], "qwen4::decoder::verify_tree_layer")?;
                }
            }
            x = next;
            next_normed = carried_normed;
        }

        super::super::super::memory::maintain_freelist(self.weights.plan.physical_bytes);
        let (mixed, _) = self.hyper_rows(
            &x,
            "hyper_connection_mixer",
            "output_hc",
            false,
            next_normed.as_ref(),
        )?;
        let logits = if greedy_argmax {
            if let Some(ids) = self.lm_head_greedy(&mixed)? {
                ids
            } else {
                self.linear_rows(&mixed, "lm_head.weight", "output.weight")?
                    .reshape(&[t as i64, -1])?
                    .argmax(-1, Some(false))?
            }
        } else {
            self.linear_rows(&mixed, "lm_head.weight", "output.weight")?
                .reshape(&[t as i64, -1])?
        };

        let mut hidden_rows = Vec::with_capacity(t);
        for j in 0..t {
            hidden_rows.push(x.slice_axis(1, j as i64, j as i64 + 1)?);
        }
        let taps = if !tap_layers.is_empty() {
            let hidden = tap_buffers
                .into_iter()
                .zip(&tap_layers)
                .map(|(buf, &layer)| {
                    buf.ok_or_else(|| {
                        Error::from_reason(format!(
                            "Qwen4 verify_tree tap at layer {layer} was not taken"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Some(TappedRows {
                first: base,
                hidden,
            })
        } else {
            None
        };

        let ticket = MetalTreeVerifyTicket {
            base_history_len: base,
            tree_tokens: tree.tokens.clone(),
            hidden_rows,
            ple_tapes,
            gdn_tapes,
            qsa_tapes,
            taps,
            logits: logits.clone(),
        };

        let routes = self.device_routes.take_tentative();
        let planes = self.index_planes.take().unwrap_or_default();
        if routes.is_none() && direct_metal {
            let pool_writes = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_tree has no paged cache"))?
                .pending_pool_write_arrays_for_eval();
            let mut flush_list: Vec<&MxArray> = Vec::new();
            flush_list.push(&x);
            flush_list.extend(pool_writes.iter());
            flush_list.extend(self.caches.iter().flat_map(LayerCache::arrays));
            flush_list.extend(ticket.arrays());
            flush_list.extend(planes.iter());
            // Co-schedule `&logits` unconditionally LAST in both greedy and
            // sampled modes so `output_hc + lm_head` execute in the same CB as
            // layers + tapes + pool writes.
            flush_list.push(&logits);
            MxArray::flush_graph_barrier_with_context(&flush_list, "qwen4::decoder::verify_tree")?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        } else {
            let mut completed: Vec<&MxArray> = Vec::new();
            completed.push(&logits);
            completed.push(&x);
            completed.extend(self.caches.iter().flat_map(LayerCache::arrays));
            completed.extend(ticket.arrays());
            completed.extend(planes.iter());
            MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::verify_tree")?;
            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_tree has no paged cache"))?
                .eval_pending_pool_writes()
                .map_err(Error::from_reason)?;
        }
        Ok((logits, ticket))
    }

    fn gdn_verify_tree_metal_layer(
        &mut self,
        projections: &GdnProjections,
        views: &TreeDeviceViews,
        i: usize,
    ) -> Result<(MxArray, GdnVerifyTape)> {
        let c = self.config.clone();
        let nh = c.linear_num_value_heads as i64;
        let kh = c.linear_num_key_heads as i64;
        let kd = c.linear_key_head_dim as i64;
        let vd = c.linear_value_head_dim as i64;
        let hist_len = (c.linear_conv_kernel_dim - 1) as i64;
        let width = 2 * kh * kd + nh * vd;
        let p = format!("layers.{i}.linear_attn");
        let g = format!("blk.{i}");
        let conv_w = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ssm_conv1d.weight"),
        )?;
        let (scale, dt) = self.gdn_scale_dt(i, &p, &g)?;
        let norm_w = self.dense(&format!("{p}.norm.weight"), &format!("{g}.ssm_norm.weight"))?;

        let state_in = match &self.caches[i].recurrent {
            Some(s) => s.clone(),
            None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
        };
        let conv_in = match &self.caches[i].conv {
            Some(h) => h.reshape(&[1, hist_len, width])?,
            None => MxArray::zeros(&[1, hist_len, width], Some(DType::BFloat16))?,
        };

        let (prev_qkv, prev_k, prev_v, prev_g, prev_beta, prev_mask) = if let Some(pend) =
            self.metal_pending_gdn.get(i).and_then(Option::as_ref)
            && pend.path_mask != 0
        {
            (
                pend.qkv.clone(),
                pend.k.clone(),
                pend.v.clone(),
                pend.g.clone(),
                pend.beta.clone(),
                pend.path_mask,
            )
        } else {
            (
                MxArray::zeros(&[1, width], Some(DType::BFloat16))?,
                MxArray::zeros(&[1, kh, kd], Some(DType::BFloat16))?,
                MxArray::zeros(&[1, nh, vd], Some(DType::BFloat16))?,
                MxArray::zeros(&[1, nh], Some(DType::Float32))?,
                MxArray::zeros(&[1, nh], Some(DType::Float32))?,
                0u32,
            )
        };
        let prev_mask_arr = MxArray::from_uint32(&[prev_mask], &[1])?;
        let res = crate::kernels::qwen4::metal::gdn_verify_tree_deferred(
            &projections.qkv,
            &projections.z,
            &projections.a,
            &projections.b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &state_in,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            &prev_mask_arr,
            &views.mask_u32,
            &views.conv_taps_i32,
            c.rms_norm_eps,
            self.gguf(),
            c.output_gate_type == "sigmoid",
        )?
        .ok_or_else(|| Error::from_reason("Qwen4 Metal gdn_verify_tree_deferred declined"))?;

        let t = views.tree_len as i64;
        let qkv_2d = projections.qkv.reshape(&[t, width])?;
        let tape = GdnVerifyTape::Deferred {
            settled_state: res.state_out,
            settled_conv: res.conv_out.reshape(&[hist_len, width])?,
            settled_conv_origin: None,
            qkv: qkv_2d,
            k: res.k_tape,
            v: res.v_tape,
            g: res.g_tape,
            beta: res.beta_tape,
            shared_batch: None,
        };
        Ok((res.out, tape))
    }

    #[allow(clippy::too_many_arguments)]
    fn qsa_verify_tree_metal_layer(
        &mut self,
        seq: SeqId,
        base: usize,
        dtype: DType,
        tree: &VerifyTree,
        projections: &AttentionProjections,
        tree_positions: &[[i64; 3]],
        tree_positions_i32: &MxArray,
        tree_slot_mapping: &MxArray,
        block_tables: &MxArray,
        row_to_lane: &MxArray,
        query_ends: &MxArray,
        tree_ancestors: &MxArray,
        tree_anchors: &MxArray,
        page_size: usize,
        max_active_tokens: usize,
        i: usize,
    ) -> Result<(MxArray, QsaVerifyTape)> {
        let c = self.config.clone();
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let hd = c.head_dim as i64;
        let nh = c.num_attention_heads as i64;
        let kh = c.num_key_value_heads as i64;
        let ih = c.indexer_n_heads as i64;
        let id = c.indexer_head_dim as i64;
        let ratio = c.indexer_compress_ratio;
        if ratio == 0 || ratio > 16 || c.indexer_budget < ratio {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal tree QSA unsupported indexer config: ratio={ratio} budget={}",
                c.indexer_budget
            )));
        }
        let topk = c.indexer_budget / ratio;
        let t = tree_positions.len();

        let ik_rows = projections.ik.reshape(&[t as i64, id])?;
        let layer = self.pool_layer(i);
        let q_all = if let Some(q_fused) = self.metal_qsa_qkv_prep_store_indexed(
            i,
            layer,
            &projections.qg,
            &projections.k,
            &projections.v,
            tree_slot_mapping,
            tree_positions,
            false,
            Some(tree_positions_i32),
        )? {
            q_fused
        } else {
            let qg_all = projections.qg.reshape(&[1, t as i64, nh, 2 * hd])?;
            let q_pre = qg_all
                .slice_axis(3, 0, hd)?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let k_pre = projections
                .k
                .reshape(&[1, t as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let v_all = projections
                .v
                .reshape(&[1, t as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;

            let q_normed = self.norm(
                &q_pre,
                &format!("{p}.q_norm.weight"),
                &format!("{g}.attn_q_norm.weight"),
                c.head_dim,
                true,
            )?;
            let k_normed = self.norm(
                &k_pre,
                &format!("{p}.k_norm.weight"),
                &format!("{g}.attn_k_norm.weight"),
                c.head_dim,
                true,
            )?;
            let q_all = self.apply_rotary_explicit(&q_normed, tree_positions.to_vec(), false)?;
            let k_all = self.apply_rotary_explicit(&k_normed, tree_positions.to_vec(), false)?;

            let k_write = k_all
                .transpose(Some(&[0, 2, 1, 3]))?
                .reshape(&[t as i64, kh, hd])?;
            let v_write = v_all
                .transpose(Some(&[0, 2, 1, 3]))?
                .reshape(&[t as i64, kh, hd])?;

            let adapter = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 tree QSA lost paged cache"))?;
            adapter.activate_request(seq).map_err(Error::from_reason)?;
            paged::write_rows(adapter, layer, &k_write, &v_write, base as u32, base as u32)?;
            q_all
        };

        // Exact AR sparse QSA mask parity without mutating `index_blocks` or
        // `index_tail` during tree verify:
        // - Node `j` has `nb[j] = (base + depth[j] + 1) / ratio` complete blocks.
        // - Regime 1 (`!any_sparse`): all rows dense, zero indexer work.
        // - Regime 2 (`any_sparse` && no sparse row completes a new block):
        //   `pre_index_blocks` is already the exact complete block set for every
        //   row; run `paged_indexer_select` directly.
        // - Regime 3 (`any_sparse` && >= 1 sparse row completes `extra >= 1` new
        //   blocks): GPU-lazy top-k merge of `top_k(old) U new_blocks(j)` with
        //   exact earliest-block-ID tie-breaking, setting evicted old slots to
        //   `-1` and clearing losing new blocks' bits in `eff_tree_ancestors`
        //   (with bit 31 = `HAS_PRE_TAIL_MASK` and bits 16..30 for pre-tail).
        let pre_index_blocks = self.caches[i].index_blocks;
        let pre_index_tail = self.caches[i].index_tail.clone();
        let tail_len = pre_index_tail.len();
        if tail_len >= ratio || pre_index_blocks * ratio + tail_len != base {
            return Err(Error::from_reason(format!(
                "Qwen4 tree QSA indexer state mismatch: pre_blocks={pre_index_blocks} ratio={ratio} tail={tail_len} base={base}"
            )));
        }

        let mut nb_per_row = Vec::with_capacity(t);
        let mut dense_mode_vals = Vec::with_capacity(t);
        let mut any_sparse = false;
        let mut max_extra_sparse = 0usize;
        for &depth_i32 in &tree.depth {
            let depth = usize::try_from(depth_i32).map_err(|_| {
                Error::from_reason(format!("Qwen4 Metal tree invalid depth {depth_i32}"))
            })?;
            let nb = (base + depth + 1) / ratio;
            nb_per_row.push(nb);
            if nb > topk {
                any_sparse = true;
                dense_mode_vals.push(0i32);
                max_extra_sparse = max_extra_sparse.max(nb - pre_index_blocks);
            } else {
                dense_mode_vals.push(1i32);
            }
        }

        let (dense_arr, selected_blocks, eff_tree_ancestors) = if !any_sparse {
            (
                MxArray::from_int32(&vec![1i32; t], &[t as i64])?,
                MxArray::zeros(&[t as i64, 1], Some(DType::Int32))?,
                tree_ancestors.clone(),
            )
        } else {
            let iq_rot_bf16 = if let Some(iq_fused) = self.metal_block_indexer_q_prep_explicit(
                i,
                &projections.iq,
                tree_positions,
                false,
                Some(tree_positions_i32),
                None,
            )? {
                iq_fused
            } else {
                let iq_4d = projections
                    .iq
                    .reshape(&[1, t as i64, ih, id])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let iq_norm = self.norm(
                    &iq_4d,
                    &format!("{p}.indexer.q_layernorm.weight"),
                    &format!("{g}.indexer.q_norm.weight"),
                    c.indexer_head_dim,
                    true,
                )?;
                self.apply_rotary_explicit(&iq_norm, tree_positions.to_vec(), false)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[t as i64, ih, id])?
            };
            let idx_scale = (1.0f32 / (c.indexer_head_dim as f32).sqrt()) as f64;
            let plane_opt = self
                .paged
                .as_ref()
                .and_then(|a| a.index_pool_array(layer).ok());

            if max_extra_sparse == 0 {
                // Regime 2: every sparse node sees `nb == pre_index_blocks > topk`.
                let mut selected_opt: Option<MxArray> = None;
                if dtype == DType::BFloat16
                    && c.indexer_n_heads == 4
                    && c.indexer_head_dim == 128
                    && !super::super::super::cuda_qwen4_fast_enabled()
                    && crate::engine::persistence::compiled_forward_backend_available()
                    && let Some(plane) = plane_opt.as_ref()
                {
                    let nb_arr =
                        MxArray::from_int32(&vec![pre_index_blocks as i32; t], &[t as i64])?;
                    selected_opt = crate::kernels::qwen4::metal::paged_indexer_select(
                        &iq_rot_bf16,
                        plane,
                        block_tables,
                        row_to_lane,
                        &nb_arr,
                        topk,
                        pre_index_blocks,
                    )?;
                }
                let selected = if let Some(sel) = selected_opt {
                    sel
                } else {
                    let index_keys = self
                        .paged
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("Qwen4 tree QSA lost paged cache"))?
                        .index_rows(layer, pre_index_blocks as u32)
                        .map_err(Error::from_reason)?;
                    let blocks_t = index_keys.astype(DType::Float32)?.transpose(None)?;
                    let iq_rot_f32 = iq_rot_bf16.astype(DType::Float32)?;
                    let scores = iq_rot_f32
                        .matmul(&blocks_t)?
                        .clip(Some(0.0), None)?
                        .sum(Some(&[1]), Some(false))?
                        .mul_scalar(idx_scale)?;
                    scores
                        .argpartition(-(topk as i32), Some(-1))?
                        .slice_axis(1, (pre_index_blocks - topk) as i64, pre_index_blocks as i64)?
                        .astype(DType::Int32)?
                        .sort(Some(1))?
                };
                (
                    MxArray::from_int32(&dense_mode_vals, &[t as i64])?,
                    selected,
                    tree_ancestors.clone(),
                )
            } else {
                // Regime 3: exact GPU-lazy top-k merge across newly completed blocks.
                let iq_rot_f32 = iq_rot_bf16.astype(DType::Float32)?;
                let native_indexer_eligible = dtype == DType::BFloat16
                    && c.indexer_n_heads == 4
                    && c.indexer_head_dim == 128
                    && !super::super::super::cuda_qwen4_fast_enabled()
                    && crate::engine::persistence::compiled_forward_backend_available()
                    && plane_opt.as_ref().is_some_and(|plane| {
                        plane.dtype().ok() == Some(DType::BFloat16)
                            && plane.shape_at(2).ok() == Some(128)
                    });
                let (sel_old, scores_old, used_native_indexer) = if pre_index_blocks > topk {
                    let mut selected_opt: Option<MxArray> = None;
                    if native_indexer_eligible && let Some(plane) = plane_opt.as_ref() {
                        let nb_arr =
                            MxArray::from_int32(&vec![pre_index_blocks as i32; t], &[t as i64])?;
                        selected_opt = crate::kernels::qwen4::metal::paged_indexer_select(
                            &iq_rot_bf16,
                            plane,
                            block_tables,
                            row_to_lane,
                            &nb_arr,
                            topk,
                            pre_index_blocks,
                        )?;
                    }
                    if let Some(sel) = selected_opt {
                        // Gather ONLY the `<= topk` selected old block keys from the paged
                        // index plane (zero full-context scan).
                        let old_keys = if let Some(plane) = plane_opt.as_ref() {
                            gather_plane_blocks(plane, block_tables, &sel)?
                        } else {
                            let all_old = self
                                .paged
                                .as_ref()
                                .ok_or_else(|| {
                                    Error::from_reason("Qwen4 tree QSA lost paged cache")
                                })?
                                .index_rows(layer, pre_index_blocks as u32)
                                .map_err(Error::from_reason)?;
                            all_old.take(&sel.reshape(&[-1])?, 0)?.reshape(&[
                                t as i64,
                                topk as i64,
                                id,
                            ])?
                        };
                        let old_keys_t = old_keys
                            .astype(DType::Float32)?
                            .transpose(Some(&[0, 2, 1]))?;
                        let scores = iq_rot_f32
                            .matmul(&old_keys_t)?
                            .clip(Some(0.0), None)?
                            .sum(Some(&[1]), Some(false))?
                            .mul_scalar(idx_scale)?;
                        (sel, scores, true)
                    } else {
                        let index_keys = self
                            .paged
                            .as_ref()
                            .ok_or_else(|| Error::from_reason("Qwen4 tree QSA lost paged cache"))?
                            .index_rows(layer, pre_index_blocks as u32)
                            .map_err(Error::from_reason)?;
                        let blocks_t = index_keys.astype(DType::Float32)?.transpose(None)?;
                        let all_scores = iq_rot_f32
                            .matmul(&blocks_t)?
                            .clip(Some(0.0), None)?
                            .sum(Some(&[1]), Some(false))?
                            .mul_scalar(idx_scale)?;
                        let sel = all_scores
                            .argpartition(-(topk as i32), Some(-1))?
                            .slice_axis(
                                1,
                                (pre_index_blocks - topk) as i64,
                                pre_index_blocks as i64,
                            )?
                            .astype(DType::Int32)?
                            .sort(Some(1))?;
                        let scores = all_scores.take_along_axis(&sel, 1)?;
                        (sel, scores, false)
                    }
                } else {
                    // Boundary case (`pre_index_blocks <= topk`): every old block fits in `sel_old`,
                    // remaining slots padded with `-1` at score `-1.0`. Match whichever selector
                    // ordinary AR decode (`paged_indexer_select_single`) uses once `nb > topk`.
                    let mut sel_row = Vec::with_capacity(topk);
                    for b in 0..pre_index_blocks {
                        sel_row.push(b as i32);
                    }
                    sel_row.resize(topk, -1i32);
                    let sel_old = MxArray::tile(
                        &MxArray::from_int32(&sel_row, &[1, topk as i64])?,
                        &[t as i32, 1],
                    )?;
                    let scores_old = if pre_index_blocks == 0 {
                        MxArray::full(
                            &[t as i64, topk as i64],
                            napi::Either::A(-1.0),
                            Some(DType::Float32),
                        )?
                    } else {
                        let old_keys = if let Some(plane) = plane_opt.as_ref() {
                            let ids: Vec<i32> = (0..pre_index_blocks as i32).collect();
                            let id_arr = MxArray::from_int32(&ids, &[1, pre_index_blocks as i64])?;
                            gather_plane_blocks(plane, block_tables, &id_arr)?
                                .reshape(&[pre_index_blocks as i64, id])?
                        } else {
                            self.paged
                                .as_ref()
                                .ok_or_else(|| {
                                    Error::from_reason("Qwen4 tree QSA lost paged cache")
                                })?
                                .index_rows(layer, pre_index_blocks as u32)
                                .map_err(Error::from_reason)?
                        };
                        let old_keys_t = old_keys.astype(DType::Float32)?.transpose(None)?;
                        let valid_scores = iq_rot_f32
                            .matmul(&old_keys_t)?
                            .clip(Some(0.0), None)?
                            .sum(Some(&[1]), Some(false))?
                            .mul_scalar(idx_scale)?;
                        if pre_index_blocks == topk {
                            valid_scores
                        } else {
                            let pad = MxArray::full(
                                &[t as i64, (topk - pre_index_blocks) as i64],
                                napi::Either::A(-1.0),
                                Some(DType::Float32),
                            )?;
                            MxArray::concatenate(&valid_scores, &pad, 1)?
                        }
                    };
                    (sel_old, scores_old, native_indexer_eligible)
                };

                // Collect unique newly completed blocks across all sparse tree nodes.
                struct NewTreeBlock {
                    sources: Vec<i32>,
                    start_pos: usize,
                }
                let max_extra = max_extra_sparse;
                let mut unique_blocks: Vec<NewTreeBlock> = Vec::new();
                let mut row_new_uid = vec![0i32; t * max_extra];
                let mut row_new_valid = vec![0i32; t * max_extra];
                let mut bmasks_per_e: Vec<Vec<u32>> = vec![vec![0u32; t]; max_extra];
                let pre_tail_bits: u32 = if tail_len == 0 {
                    0
                } else {
                    ((1u32 << tail_len) - 1) << 16
                };
                let mut init_anc_vals = Vec::with_capacity(t);

                for j in 0..t {
                    if nb_per_row[j] <= topk {
                        init_anc_vals.push(tree.ancestors_mask[j]);
                        continue;
                    }
                    init_anc_vals.push(0x8000_0000u32 | pre_tail_bits | tree.ancestors_mask[j]);
                    let extra_j = nb_per_row[j] - pre_index_blocks;
                    if extra_j == 0 {
                        continue;
                    }
                    let depth_j = tree.depth[j] as usize;
                    let mut path_j = Vec::with_capacity(depth_j + 1);
                    let mut cur = j as i32;
                    while cur >= 0 {
                        path_j.push(cur as usize);
                        cur = tree.parent[cur as usize];
                    }
                    path_j.reverse();
                    if path_j.len() != depth_j + 1 {
                        return Err(Error::from_reason(format!(
                            "Qwen4 Metal tree path len {} != depth+1 {}",
                            path_j.len(),
                            depth_j + 1
                        )));
                    }
                    for e in 0..extra_j {
                        let mut sources = Vec::with_capacity(ratio);
                        let mut bmask = 0u32;
                        for u in (e * ratio)..((e + 1) * ratio) {
                            if u < tail_len {
                                sources.push(u as i32);
                                bmask |= 1u32 << (16 + u);
                            } else {
                                let node = path_j[u - tail_len];
                                sources.push((tail_len + node) as i32);
                                bmask |= 1u32 << node;
                            }
                        }
                        let start_pos = (pre_index_blocks + e) * ratio;
                        let uid = if let Some(pos) = unique_blocks
                            .iter()
                            .position(|b| b.start_pos == start_pos && b.sources == sources)
                        {
                            pos
                        } else {
                            let id_new = unique_blocks.len();
                            unique_blocks.push(NewTreeBlock { sources, start_pos });
                            id_new
                        };
                        row_new_uid[j * max_extra + e] = uid as i32;
                        row_new_valid[j * max_extra + e] = 1i32;
                        bmasks_per_e[e][j] = bmask;
                    }
                }

                // Batch-compute `new_block_keys [K_new, id]` with exact AR formula:
                // mean(F32) -> cast(dtype) -> indexer.k_layernorm -> RoPE(b_start_pos).
                let k_new = unique_blocks.len();
                let ik_pool = if tail_len == 0 {
                    ik_rows.clone()
                } else {
                    let mut parts: Vec<&MxArray> = pre_index_tail.iter().collect();
                    parts.push(&ik_rows);
                    MxArray::concatenate_many(parts, Some(0))?
                };
                let mut gather_idx = Vec::with_capacity(k_new * ratio);
                let mut block_positions = Vec::with_capacity(k_new);
                for blk in &unique_blocks {
                    gather_idx.extend_from_slice(&blk.sources);
                    block_positions.push([blk.start_pos as i64; 3]);
                }
                let gather_idx_arr = MxArray::from_int32(&gather_idx, &[(k_new * ratio) as i64])?;
                let new_block_keys = if let Some(fused_keys) = self
                    .metal_block_indexer_k_pool_explicit(
                        i,
                        &ik_pool,
                        Some(&gather_idx_arr),
                        k_new,
                        ratio,
                        &block_positions,
                        false,
                    )? {
                    fused_keys
                } else {
                    let pooled = ik_pool
                        .take(&gather_idx_arr, 0)?
                        .reshape(&[k_new as i64, ratio as i64, id])?
                        .astype(DType::Float32)?
                        .mean(Some(&[1]), Some(false))?
                        .astype(dtype)?;
                    let normed = self.norm(
                        &pooled,
                        &format!("{p}.indexer.k_layernorm.weight"),
                        &format!("{g}.indexer.k_norm.weight"),
                        c.indexer_head_dim,
                        true,
                    )?;
                    self.apply_rotary_explicit(
                        &normed.reshape(&[1, 1, k_new as i64, id])?,
                        block_positions,
                        false,
                    )?
                    .reshape(&[k_new as i64, id])?
                };

                let new_keys_t = new_block_keys.astype(DType::Float32)?.transpose(None)?;
                let all_new_scores = iq_rot_f32
                    .matmul(&new_keys_t)?
                    .clip(Some(0.0), None)?
                    .sum(Some(&[1]), Some(false))?
                    .mul_scalar(idx_scale)?;
                let row_new_uid_arr =
                    MxArray::from_int32(&row_new_uid, &[t as i64, max_extra as i64])?;
                let zero_i32 = MxArray::from_int32(&[0], &[1])?;
                let neg_one_f32 = MxArray::from_float32(&[-1.0], &[1])?;
                let valid_new_arr =
                    MxArray::from_int32(&row_new_valid, &[t as i64, max_extra as i64])?
                        .not_equal(&zero_i32)?;
                let scores_new = valid_new_arr.where_(
                    &all_new_scores.take_along_axis(&row_new_uid_arr, 1)?,
                    &neg_one_f32,
                )?;

                let init_anc_arr = MxArray::from_uint32(&init_anc_vals, &[t as i64])?;
                let bmasks_arr: Vec<MxArray> = bmasks_per_e
                    .iter()
                    .map(|m| MxArray::from_uint32(m, &[t as i64]))
                    .collect::<Result<Vec<_>>>()?;

                let (final_selected, eff_anc) = merge_sparse_tree_topk(
                    &sel_old,
                    &scores_old,
                    &scores_new,
                    &valid_new_arr,
                    &init_anc_arr,
                    &bmasks_arr,
                    t,
                    topk,
                    !used_native_indexer,
                )?;
                (
                    MxArray::from_int32(&dense_mode_vals, &[t as i64])?,
                    final_selected,
                    eff_anc,
                )
            }
        };

        let adapter = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 tree QSA lost paged cache"))?;
        let kp = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
        let vp = adapter
            .value_pool_array(layer)
            .map_err(Error::from_reason)?;
        let (ks, vs) = adapter
            .scale_pool_arrays(layer)
            .map_err(Error::from_reason)?;
        let scale = (c.head_dim as f32).powf(-0.5);
        let out = if let Some(gated_out) =
            crate::kernels::qwen4::metal::paged_qsa_attention_tree_gated_batch(
                &q_all,
                &kp,
                &vp,
                &ks,
                &vs,
                block_tables,
                row_to_lane,
                query_ends,
                &selected_blocks,
                &dense_arr,
                &eff_tree_ancestors,
                tree_anchors,
                scale,
                page_size,
                ratio,
                max_active_tokens,
                &projections.qg,
                crate::kernels::qwen4::metal::PAGED_QSA_GATE_INTERLEAVED_QG,
            )? {
            gated_out
        } else {
            let attn_all = crate::kernels::qwen4::metal::paged_qsa_attention_tree_batch(
                &q_all,
                &kp,
                &vp,
                &ks,
                &vs,
                block_tables,
                row_to_lane,
                query_ends,
                &selected_blocks,
                &dense_arr,
                &eff_tree_ancestors,
                tree_anchors,
                scale,
                page_size,
                ratio,
                max_active_tokens,
            )?
            .ok_or_else(|| {
                Error::from_reason("Qwen4 Metal paged_qsa_attention_tree_batch declined")
            })?;
            let qg_all = projections.qg.reshape(&[1, t as i64, nh, 2 * hd])?;
            math::attention_output(&attn_all, &qg_all)?
        };
        let tape = QsaVerifyTape {
            pre_index_blocks,
            pre_index_tail,
            ik_rows,
            flat_fallback: None,
        };
        Ok((out, tape))
    }

    /// Commit `keep_nodes` from an open [`MetalTreeVerifyTicket`]:
    /// 1. Compact paged KV & recorded tokens when `!is_contiguous_prefix`, then
    ///    roll back `T - keep` trailing slots.
    /// 2. Rebuild Layer-1 PLE conv history along `keep_nodes`.
    /// 3. Install settled GDN pre-tree state and arm `metal_pending_gdn` with
    ///    `path_mask = mask_from_nodes(keep_nodes)` (ZERO GPU work for GDN!).
    /// 4. Rebuild 12L QSA `index_blocks` + `index_tail` along `keep_nodes` and
    ///    store any completed compressed blocks into the paged index pool.
    /// 5. Advance `self.history` and `self.last_chunk_hidden`.
    #[cfg(test)]
    pub(in super::super::super) fn commit_tree_metal(
        &mut self,
        seq: SeqId,
        ticket: MetalTreeVerifyTicket,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
    ) -> Result<Option<TappedRows>> {
        self.commit_tree_metal_with_flush(seq, ticket, keep_nodes, is_contiguous_prefix, false)
    }

    pub(in super::super::super) fn commit_tree_metal_with_flush(
        &mut self,
        seq: SeqId,
        ticket: MetalTreeVerifyTicket,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        defer_flush: bool,
    ) -> Result<Option<TappedRows>> {
        let total = ticket.tree_tokens.len();
        let keep = keep_nodes.len();
        if keep == 0
            || keep > total
            || keep_nodes[0] != 0
            || keep_nodes.iter().any(|&n| n >= total)
            || keep_nodes.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal tree commit invalid keep_nodes={keep_nodes:?} for T={total}"
            )));
        }
        let contiguous = is_contiguous_prefix
            && keep_nodes
                .iter()
                .enumerate()
                .all(|(idx, &node)| idx == node);
        let base = ticket.base_history_len;
        if self.history.len() != base {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal tree commit frontier mismatch: history={} base={base}",
                self.history.len()
            )));
        }

        // Wait for verify output if still async before mutating KV pool pages.
        if !unsafe { mlx_sys::mlx_array_is_available(ticket.logits.as_raw_ptr()) } {
            MxArray::eval_arrays_with_context(&[&ticket.logits], "qwen4::tree_commit_wait")?;
        }

        // 1. Paged KV compaction (when branched) + rollback of rejected slots.
        {
            let adapter = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 Metal tree commit has no paged cache"))?;
            adapter.activate_request(seq).map_err(Error::from_reason)?;
            if !contiguous {
                adapter
                    .compact_kv_path_for(seq, base as u32, keep_nodes)
                    .map_err(Error::from_reason)?;
                adapter
                    .compact_recorded_tree_tokens_for(seq, total, keep_nodes)
                    .map_err(Error::from_reason)?;
            }
            if total > keep {
                adapter
                    .rollback_last_tokens((total - keep) as u32)
                    .map_err(Error::from_reason)?;
            }
        }

        let c = self.config.clone();
        let layers = c.num_hidden_layers;
        let ratio = c.indexer_compress_ratio;
        let ple_keep = c.ple_conv_kernel_size.saturating_sub(1) * c.ngram_size;
        let path_mask = MetalPendingGdn::mask_from_nodes(keep_nodes);
        let accepted_i32 = if contiguous {
            None
        } else {
            let vals: Vec<i32> = keep_nodes.iter().map(|&n| n as i32).collect();
            Some(MxArray::from_int32(&vals, &[keep as i64])?)
        };
        let mut flush_arrays: Vec<MxArray> = Vec::new();
        if self.metal_pending_gdn.len() != layers {
            self.metal_pending_gdn.resize(layers, None);
        }

        // 2-4. Per-layer PLE, GDN (deferred mask), and QSA indexer updates.
        for i in 0..layers {
            if let Some(ple) = &ticket.ple_tapes[i] {
                let width = ple.conv_in.shape_at(1)?;
                let next_ple = if keep >= ple_keep {
                    if contiguous {
                        ple.conv_in
                            .slice_axis(0, (keep - ple_keep) as i64, keep as i64)?
                            .deep_copy()?
                    } else {
                        let tail_vals: Vec<i32> = keep_nodes[keep - ple_keep..]
                            .iter()
                            .map(|&n| n as i32)
                            .collect();
                        let tail_idx = MxArray::from_int32(&tail_vals, &[ple_keep as i64])?;
                        ple.conv_in.take(&tail_idx, 0)?.deep_copy()?
                    }
                } else {
                    let old = match &ple.pre_conv {
                        Some(s) => s.clone(),
                        None => {
                            MxArray::zeros(&[ple_keep as i64, width], Some(ple.conv_in.dtype()?))?
                        }
                    };
                    let kept_rows = if let Some(idx) = &accepted_i32 {
                        ple.conv_in.take(idx, 0)?
                    } else {
                        ple.conv_in.slice_axis(0, 0, keep as i64)?
                    };
                    let old_tail = old.slice_axis(0, keep as i64, ple_keep as i64)?;
                    MxArray::concatenate(&old_tail, &kept_rows, 0)?.deep_copy()?
                };
                flush_arrays.push(next_ple.clone());
                self.caches[i].ple_conv = Some(next_ple);
            }

            if let Some(gdn) = &ticket.gdn_tapes[i]
                && let GdnVerifyTape::Deferred {
                    settled_state,
                    settled_conv,
                    qkv,
                    k,
                    v,
                    g,
                    beta,
                    ..
                } = gdn
            {
                self.caches[i].recurrent = Some(settled_state.clone());
                self.caches[i].conv = Some(settled_conv.clone());
                self.caches[i].conv_origin = None;
                self.metal_pending_gdn[i] = Some(MetalPendingGdn {
                    qkv: qkv.clone(),
                    k: k.clone(),
                    v: v.clone(),
                    g: g.clone(),
                    beta: beta.clone(),
                    path_mask,
                    shared_batch: None,
                });
            }

            if let Some(qsa) = &ticket.qsa_tapes[i] {
                let dtype = qsa.ik_rows.dtype()?;
                let kept_ik = if let Some(idx) = &accepted_i32 {
                    qsa.ik_rows.take(idx, 0)?
                } else {
                    qsa.ik_rows.slice_axis(0, 0, keep as i64)?
                };
                let pre_tail_len = qsa.pre_index_tail.len();
                let total_ik = pre_tail_len + keep;
                let new_blocks = total_ik / ratio;
                let rem = total_ik % ratio;
                if new_blocks == 0 {
                    if !contiguous {
                        flush_arrays.push(kept_ik.clone());
                    }
                    let mut next_tail = qsa.pre_index_tail.clone();
                    for j in 0..keep {
                        next_tail.push(kept_ik.slice_axis(0, j as i64, j as i64 + 1)?);
                    }
                    self.caches[i].index_blocks = qsa.pre_index_blocks;
                    self.caches[i].index_tail = next_tail;
                } else {
                    let raw = if pre_tail_len == 0 {
                        kept_ik.clone()
                    } else {
                        let mut parts: Vec<&MxArray> = qsa.pre_index_tail.iter().collect();
                        parts.push(&kept_ik);
                        MxArray::concatenate_many(parts, Some(0))?
                    };
                    let used = new_blocks * ratio;
                    let first_block_pos = base.saturating_sub(pre_tail_len);
                    let block_positions: Vec<[i64; 3]> = (0..new_blocks)
                        .map(|b| [(first_block_pos + b * ratio) as i64; 3])
                        .collect();
                    let rotated_all = if let Some(fused_keys) = self
                        .metal_block_indexer_k_pool_explicit(
                            i,
                            &raw,
                            None,
                            new_blocks,
                            ratio,
                            &block_positions,
                            false,
                        )? {
                        fused_keys
                    } else {
                        let p = format!("layers.{i}.self_attn");
                        let g = format!("blk.{i}");
                        let pooled = raw
                            .slice_axis(0, 0, used as i64)?
                            .reshape(&[new_blocks as i64, ratio as i64, c.indexer_head_dim as i64])?
                            .astype(DType::Float32)?
                            .mean(Some(&[1]), Some(false))?
                            .astype(dtype)?;
                        let normed = self.norm(
                            &pooled,
                            &format!("{p}.indexer.k_layernorm.weight"),
                            &format!("{g}.indexer.k_norm.weight"),
                            c.indexer_head_dim,
                            true,
                        )?;
                        let mut rot_blocks = Vec::with_capacity(new_blocks);
                        for b in 0..new_blocks {
                            let row = normed.slice_axis(0, b as i64, b as i64 + 1)?;
                            let rotated = self.rope(&row, first_block_pos + b * ratio)?;
                            rot_blocks.push(rotated);
                        }
                        if rot_blocks.len() == 1 {
                            rot_blocks.remove(0)
                        } else {
                            MxArray::concatenate_many(rot_blocks.iter().collect(), Some(0))?
                        }
                    };
                    let layer = self.pool_layer(i);
                    let plane = self
                        .paged
                        .as_mut()
                        .ok_or_else(|| {
                            Error::from_reason("Qwen4 Metal tree commit lost paged cache")
                        })?
                        .store_index_rows(layer, &rotated_all, qsa.pre_index_blocks as u32)
                        .map_err(Error::from_reason)?;
                    flush_arrays.push(plane);

                    let mut next_tail = Vec::with_capacity(rem);
                    for j in used..total_ik {
                        let tail_row = raw.slice_axis(0, j as i64, j as i64 + 1)?;
                        flush_arrays.push(tail_row.clone());
                        next_tail.push(tail_row);
                    }
                    self.caches[i].index_blocks = qsa.pre_index_blocks + new_blocks;
                    self.caches[i].index_tail = next_tail;
                }
            }
        }

        // On scheduled solo Metal direct mode with `defer_flush == true`, defer
        // PLE conv, QSA index pool writes, and KV compaction pool writes so the
        // next wave's `propose_tree_lattice` evaluates them in ONE fused CB
        // (and every non-tree boundary drains via `flush_pending_tree_commit`).
        if defer_flush
            && self
                .weights
                .direct_identity_ready(self.config.num_hidden_layers)
            && crate::engine::persistence::compiled_forward_backend_available()
        {
            self.pending_tree_commit_flush.extend(flush_arrays);
            self.has_deferred_tree_commit_pool_writes = true;
            self.pending_tree_commit_seq = Some(seq);
        } else {
            // Flush PLE conv updates, index pool writes, and any KV compaction writes
            // in ONE barrier (no extra CPU sync or redundant pool-write barrier on Metal!).
            let pool_writes = self
                .paged
                .as_ref()
                .map(
                    crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                )
                .unwrap_or_default();
            let all_refs: Vec<&MxArray> = self
                .pending_tree_commit_flush
                .iter()
                .chain(flush_arrays.iter())
                .chain(pool_writes.iter())
                .collect();
            if !all_refs.is_empty() {
                MxArray::flush_graph_barrier_with_context(
                    &all_refs,
                    "qwen4::decoder::tree_commit",
                )?;
            }
            self.pending_tree_commit_flush.clear();
            self.has_deferred_tree_commit_pool_writes = false;
            self.pending_tree_commit_seq = None;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        }

        // 5. Advance history & last_chunk_hidden along the accepted path.
        for &node in keep_nodes {
            self.history.push(ticket.tree_tokens[node]);
        }
        let last_node = keep_nodes[keep - 1];
        self.last_chunk_hidden = vec![ticket.hidden_rows[last_node].clone()];

        // 6. Gather accepted hidden taps along `keep_nodes`.
        let accepted_taps = match ticket.taps {
            Some(pass) => {
                let rows =
                    tapped_tree_rows(std::slice::from_ref(&pass), base, keep_nodes, contiguous)?;
                Some(TappedRows {
                    first: base,
                    hidden: rows,
                })
            }
            None => None,
        };
        Ok(accepted_taps)
    }
}

impl Inner {
    fn seq_has_media_rope(&self, seq: SeqId) -> bool {
        if self.active_seq == Some(seq) {
            self.decoder.has_media_rope()
        } else if let Some(state) = self.rows.get(&seq) {
            !state.positions.is_empty() || state.rope_delta != 0
        } else {
            true
        }
    }

    /// Attempt one scheduled solo Metal verify-tree cycle (`T <= 16`, +SAM
    /// prompt lookup, greedy OR unbiased 4-child Plackett-Luce sampled tree).
    ///
    /// Returns `Ok(None)` BEFORE touching `req.rng` or KV state whenever any
    /// precondition misses, falling straight through to the 1D M=8 wave.
    pub(in super::super::super) fn try_verify_scheduled_solo_tree_metal(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        // 1. Check all preconditions BEFORE mutating RNG or KV state.
        let sampling_cfg = req.params.sampling_config.unwrap_or_default();
        let temperature = sampling_cfg.temperature.unwrap_or(1.0);
        let penalties_no_op = req.params.repetition_penalty == 1.0
            && req.params.presence_penalty == 0.0
            && req.params.frequency_penalty == 0.0;
        let is_greedy = is_greedy_temperature(temperature) && penalties_no_op;
        let is_sampled =
            !is_greedy_temperature(temperature) && sampled_tree_params_supported(req.params);

        let precondition = (|| -> Option<(Arc<DFlash2Model>, usize)> {
            if self.mtp.has_any_pending() || self.exclusive_turn {
                return None;
            }
            if req.max_nodes < 2 || req.max_depth < 1 || (!is_greedy && !is_sampled) {
                return None;
            }
            if !self.decoder.metal_tree_capable() || self.seq_has_media_rope(req.seq_id) {
                return None;
            }
            let slot = self.draft.as_ref()?;
            #[cfg(test)]
            if slot.forced.is_some()
                || slot.drawn.is_some()
                || slot.drawn_once.is_some()
                || slot.capture_context
                || slot.fail_at.is_some()
                || slot.confidence.is_some()
            {
                return None;
            }
            let draft_slots = slot.model.config.block_size.max(1);
            let min_tree_depth = draft_slots.min(DRAFT_VERIFY_ROWS - 1);
            if req.params.mtp_depth < min_tree_depth || !slot.is_drafting(req.seq_id) {
                return None;
            }
            if slot
                .lanes
                .get(&req.seq_id)
                .is_some_and(|l| l.open_tree.is_some())
            {
                return None;
            }
            let history_len = self.seq_history(req.seq_id).map(<[u32]>::len);
            if history_len != Some(req.first_position as usize) {
                return None;
            }
            Some((Arc::clone(&slot.model), draft_slots))
        })();
        let Some((model, draft_slots)) = precondition else {
            self.decoder
                .flush_pending_tree_commit("qwen4::decoder::solo_tree_fallback")?;
            return Ok(None);
        };

        self.decoder.check_tree_commit_failed(req.seq_id)?;
        let fixed_max_nodes = env_qwen4_tree_fixed_max_nodes();
        let lookup_enabled = env_flag_default("MLX_QWEN4_TREE_LOOKUP", true);

        // 2. Activate sequence, sync pending taps lazily into DFlash2 context, and sync SAM.
        if self.active_seq == Some(req.seq_id) {
            self.drain_active_taps_to_lane(req.seq_id);
        }
        self.activate_paged_seq(req.seq_id)?;
        let anchor_pos = self.decoder.history.len();
        if anchor_pos != req.first_position as usize {
            self.decoder
                .flush_pending_tree_commit("qwen4::decoder::solo_tree_fallback")?;
            return Ok(None);
        }

        let mut follow_dirty = false;
        let lookup = {
            let slot = self
                .draft
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            let lane = slot
                .lanes
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            lane.pre_propose_rollback = None;
            let passes = std::mem::take(&mut lane.pending_taps);
            if !passes.is_empty()
                || usize::try_from(lane.context.logical_len()).ok() != Some(anchor_pos)
            {
                if let Err(err) =
                    follow_history_lazy(&model, &mut lane.context, &passes, &self.decoder.history)
                {
                    let _ = flush_draft_context(&lane.context, "qwen4::draft::follow_rollback");
                    let _ = self
                        .decoder
                        .flush_pending_tree_commit("qwen4::decoder::tree_commit_rollback");
                    return Err(err);
                }
                follow_dirty = true;
            }
            if usize::try_from(lane.context.logical_len()).ok() != Some(anchor_pos) {
                if follow_dirty {
                    flush_draft_context(&lane.context, "qwen4::draft::follow_rollback")?;
                }
                self.decoder
                    .flush_pending_tree_commit("qwen4::decoder::tree_commit_rollback")?;
                return Ok(None);
            }
            if lookup_enabled {
                let synced = lane.lookup_index.len();
                let diverged = synced > req.token_history.len()
                    || (synced > 0
                        && lane.lookup_index.tokens()[synced - 1] != req.token_history[synced - 1]);
                if diverged {
                    lane.lookup_index.reset();
                }
                let synced = lane.lookup_index.len();
                if synced < req.token_history.len() {
                    lane.lookup_index.append(&req.token_history[synced..]);
                }
            }
            prepare_tree_lookup(&lane.lookup_index, lookup_enabled, req.max_depth)
        };

        let cap = req
            .max_nodes
            .min(req.max_depth.saturating_add(1))
            .clamp(1, MAX_TREE_NODES);
        let effective_cap = match fixed_max_nodes {
            Some(fixed) => cap.min(fixed).max(1),
            None => cap,
        };

        // Overlap anchor + SAM proposal token embedding & PLE row prefetch with
        // the 5-layer DFlash2 lattice proposal forward.
        let mut prefetch_tokens = Vec::with_capacity(1 + lookup.proposals.len());
        if (req.anchor as usize) < self.decoder.config.vocab_size {
            prefetch_tokens.push(req.anchor);
        }
        for &tok in &lookup.proposals {
            if (tok as usize) < self.decoder.config.vocab_size {
                prefetch_tokens.push(tok);
            }
        }
        if !prefetch_tokens.is_empty() {
            let _ = self
                .decoder
                .prefetch_window_rows(&prefetch_tokens, &[], true);
        }

        // 3. Propose 7-slot DFlash2 transition lattice using fast Q4/spanned head,
        //    fusing deferred `tree_commit` + `follow_history_lazy` + `[&cands, &scores]`
        //    into ONE `eval_arrays_with_context`.
        let t_propose = Instant::now();
        let lattice = {
            let slot = self
                .draft
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            let lane = slot
                .lanes
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            lane.context.save_pre_propose_handles();
            #[cfg(test)]
            let injected_err = check_fail_solo_tree_propose().err();
            #[cfg(not(test))]
            let injected_err: Option<Error> = None;
            let propose_res = match injected_err {
                Some(err) => Err(err),
                None => model.propose_tree_lattice_arrays_embedded(
                    &mut self.decoder.draft_view_with_limit(None),
                    &mut lane.context,
                    req.anchor,
                    draft_slots,
                ),
            };
            let (cands, scores) = match propose_res {
                Ok(pair) => pair,
                Err(err) => {
                    lane.context.restore_pre_propose_handles();
                    if follow_dirty {
                        let _ = flush_draft_context(&lane.context, "qwen4::draft::follow_rollback");
                    }
                    if self
                        .decoder
                        .flush_pending_tree_commit("qwen4::decoder::tree_commit_rollback")
                        .is_err()
                    {
                        crate::array::synchronize();
                        if let Some(adapter) = self.decoder.paged.as_mut() {
                            adapter.discard_pending_pool_writes();
                        }
                        self.decoder.discard_pending_tree_commit();
                    }
                    return Err(err);
                }
            };
            let eval_res = {
                let pool_writes = if self.decoder.has_deferred_tree_commit_pool_writes {
                    self.decoder
                        .paged
                        .as_ref()
                        .map(
                            crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                        )
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let mut eval_list: Vec<&MxArray> = Vec::with_capacity(
                    2 + self.decoder.pending_tree_commit_flush.len() + pool_writes.len() + 16,
                );
                eval_list.push(&cands);
                eval_list.push(&scores);
                if follow_dirty {
                    lane.context.collect_arrays(&mut eval_list);
                }
                eval_list.extend(self.decoder.pending_tree_commit_flush.iter());
                eval_list.extend(pool_writes.iter());
                MxArray::eval_arrays_with_context(&eval_list, "qwen4::solo_tree_propose_fused")
            };
            if let Err(err) = eval_res {
                lane.context.restore_pre_propose_handles();
                if follow_dirty {
                    let _ = flush_draft_context(&lane.context, "qwen4::draft::follow_rollback");
                }
                if self
                    .decoder
                    .eval_pending_tree_commit("qwen4::decoder::tree_commit_rollback")
                    .is_err()
                {
                    crate::array::synchronize();
                    if let Some(adapter) = self.decoder.paged.as_mut() {
                        adapter.discard_pending_pool_writes();
                    }
                    self.decoder.discard_pending_tree_commit();
                }
                return Err(err);
            }
            // Also fail closed if the paged KV adapter already latched a GPU
            // sync fault while this deferred commit had dirty pool writes.
            if self.decoder.has_deferred_tree_commit_pool_writes
                && self.decoder.paged.as_ref().is_some_and(
                    crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::is_gpu_sync_faulted,
                )
            {
                lane.context.restore_pre_propose_handles();
                let err = Error::from_reason(
                    "paged KV adapter hit a GPU sync fault before solo tree propose commit",
                );
                crate::array::synchronize();
                self.decoder.discard_pending_tree_commit();
                self.decoder
                    .mark_tree_commit_failed(req.seq_id, err.reason.clone());
                return Err(err);
            }
            // Clear deferred tree-commit state and mark pool writes submitted
            // ONLY after the fused eval returned `Ok(())`.
            self.decoder.clear_pending_tree_commit_submitted();
            match model.lattice_from_arrays(&cands, &scores, draft_slots) {
                Ok(lattice) => {
                    lane.context.clear_pre_propose_handles();
                    lattice
                }
                Err(err) => {
                    lane.context.restore_pre_propose_handles();
                    return Err(err);
                }
            }
        };
        let propose_ms = t_propose.elapsed().as_secs_f64() * 1e3;
        let (tree_cost_model, explore_hint) = {
            let slot = self
                .draft
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            slot.cost_model.observe_propose(1, propose_ms);
            let model = slot.cost_model.tree_cost_model();
            let hint = if fixed_max_nodes.is_none()
                && !super::cost_model::WaveCostModel::tree_cost_model_has_env_override()
            {
                slot.cost_model.tree_explore_hint(effective_cap)
            } else {
                super::cost_model::TreeExploreHint::None
            };
            (model, hint)
        };

        // 4. Deterministic tree sizing + KV lookahead reservation BEFORE RNG draws.
        // Apply lightweight early-width probe hint (if any) on the primary sizing
        // attempt while keeping the un-nudged `tree_cost_model` for KV-pressure
        // fallback retries so memory pressure can always shrink cleanly.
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
        let primary_cost_opt = fixed_max_nodes.is_none().then_some(&primary_cost_model);
        let cost_opt = fixed_max_nodes.is_none().then_some(&tree_cost_model);

        if is_greedy {
            let mut tree = {
                let slot = self
                    .draft
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
                let lane = slot
                    .lanes
                    .get(&req.seq_id)
                    .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
                if let Some(cost) = primary_cost_opt {
                    build_verify_tree_cost_aware(
                        req.anchor,
                        &lattice,
                        &lookup.proposals,
                        lookup.match_len,
                        primary_cap,
                        Some(lookup.eff_max_depth),
                        false,
                        &lane.verify_budget,
                        &lane.lookup_acceptance,
                        cost,
                    )
                } else {
                    build_verify_tree(
                        req.anchor,
                        &lattice,
                        &lookup.proposals,
                        lookup.match_len,
                        primary_cap,
                        Some(lookup.eff_max_depth),
                        false,
                        &lane.verify_budget,
                        &lane.lookup_acceptance,
                    )
                }
            };
            let mut reserved = self.reserve_scheduled_speculation(req.seq_id, tree.len())?;
            if !reserved && tree.len() > 1 {
                for fallback_cap in [8usize, 4, 1] {
                    if fallback_cap >= tree.len() {
                        continue;
                    }
                    let rebuilt =
                        {
                            let slot = self.draft.as_ref().ok_or_else(|| {
                                Error::from_reason("Qwen4 solo tree lost draft slot")
                            })?;
                            let lane = slot.lanes.get(&req.seq_id).ok_or_else(|| {
                                Error::from_reason("Qwen4 solo tree lost draft lane")
                            })?;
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
                                    &lane.verify_budget,
                                    &lane.lookup_acceptance,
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
                                    &lane.verify_budget,
                                    &lane.lookup_acceptance,
                                )
                            }
                        };
                    if rebuilt.len() >= tree.len() {
                        continue;
                    }
                    tree = rebuilt;
                    reserved = self.reserve_scheduled_speculation(req.seq_id, tree.len())?;
                    if reserved {
                        break;
                    }
                }
            }
            if !reserved {
                return Ok(None);
            }

            let views = tree.to_device_views()?;
            let tree_len = tree.len();
            let capture_taps = self.decoder.hidden_tap_layers().is_some();
            let use_fused_greedy =
                req.suppressed_open_token.is_none() && self.decoder.supports_lm_head_greedy();
            let t_verify = Instant::now();
            let (out, ticket) = self.decoder.verify_tree_metal(
                req.seq_id,
                &tree,
                &views,
                use_fused_greedy,
                capture_taps,
            )?;

            let target_argmax: Vec<u32> = match (|| -> Result<Vec<u32>> {
                let argmax_arr = if use_fused_greedy {
                    if out.dtype()? == DType::Int32 {
                        out
                    } else {
                        out.astype(DType::Int32)?
                    }
                } else {
                    let masked = if let Some(open_id) = req.suppressed_open_token {
                        mask_suppressed_token(&out, open_id)?
                    } else {
                        out
                    };
                    masked.argmax(-1, Some(false))?.astype(DType::Int32)?
                };
                MxArray::eval_arrays_with_context(&[&argmax_arr], "qwen4::solo_tree_greedy")?;
                let raw = argmax_arr.to_int32()?;
                if raw.len() != tree_len {
                    return Err(Error::from_reason(format!(
                        "Qwen4 solo tree greedy argmax len {} != tree_len {tree_len}",
                        raw.len()
                    )));
                }
                Ok(raw.as_ref().iter().map(|&v| v as u32).collect())
            })() {
                Ok(ids) => ids,
                Err(err) => {
                    crate::array::synchronize();
                    if let Some(adapter) = self.decoder.paged.as_mut()
                        && adapter.activate_request(req.seq_id).is_ok()
                    {
                        let _ = adapter.rollback_last_tokens(tree_len as u32);
                    }
                    return Err(err);
                }
            };
            let verify_ms = t_verify.elapsed().as_secs_f64() * 1e3;

            let slot = self
                .draft
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            if tree_len <= super::cost_model::MAX_WAVE_ROWS {
                slot.cost_model.observe_verify(1, tree_len, verify_ms);
            }
            let lane = slot
                .lanes
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            let (walk, _lookup_accepted) = finalize_tree_greedy_walk(
                &tree,
                &target_argmax,
                &lookup,
                TreeLookupSource::Lattice(&lattice),
                &mut lane.verify_budget,
                &mut lane.lookup_acceptance,
            );
            let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
            let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
            lane.open_tree = Some(OpenMetalSoloTree {
                anchor_pos,
                tree_len,
                ticket,
            });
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

        // Exact 4-child sampled Plackett-Luce tree path.
        let temp_f32 = temperature as f32;
        let mut planned_nodes = {
            let slot = self
                .draft
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            let lane = slot
                .lanes
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            plan_sampled_verify_tree_size(
                req.anchor,
                &lattice,
                &lookup,
                primary_cap,
                temp_f32,
                &lane.verify_budget,
                &lane.lookup_acceptance,
                primary_cost_opt,
            )
        };
        let mut reserved = self.reserve_scheduled_speculation(req.seq_id, planned_nodes)?;
        if !reserved && planned_nodes > 1 {
            for fallback_cap in [8usize, 4, 1] {
                if fallback_cap >= planned_nodes {
                    continue;
                }
                let candidate_nodes = {
                    let slot = self
                        .draft
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
                    let lane = slot
                        .lanes
                        .get(&req.seq_id)
                        .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
                    plan_sampled_verify_tree_size(
                        req.anchor,
                        &lattice,
                        &lookup,
                        effective_cap.min(fallback_cap),
                        temp_f32,
                        &lane.verify_budget,
                        &lane.lookup_acceptance,
                        cost_opt,
                    )
                };
                if candidate_nodes >= planned_nodes {
                    continue;
                }
                planned_nodes = candidate_nodes;
                reserved = self.reserve_scheduled_speculation(req.seq_id, planned_nodes)?;
                if reserved {
                    break;
                }
            }
        }
        if !reserved {
            return Ok(None);
        }

        // Build unbiased 4-child sampled verify tree with `req.rng` AFTER reservation.
        let sampled_tree = {
            let slot = self
                .draft
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            let lane = slot
                .lanes
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            build_sampled_verify_tree_with_budget(
                req.anchor,
                &lattice,
                &lookup,
                planned_nodes,
                temp_f32,
                &lane.verify_budget,
                &lane.lookup_acceptance,
                req.rng,
            )
        };
        if sampled_tree.tree.len() > planned_nodes {
            return Err(Error::from_reason(format!(
                "Qwen4 solo sampled verify tree exceeded reserved budget: {} > {planned_nodes}",
                sampled_tree.tree.len()
            )));
        }

        let views = sampled_tree.tree.to_device_views()?;
        let tree_len = sampled_tree.tree.len();
        let capture_taps = self.decoder.hidden_tap_layers().is_some();
        let t_verify = Instant::now();
        let (logits, ticket) = self.decoder.verify_tree_metal(
            req.seq_id,
            &sampled_tree.tree,
            &views,
            false,
            capture_taps,
        )?;

        let drawn_tokens: Vec<i32> = match (|| -> Result<Vec<i32>> {
            let masked_logits = if let Some(open_id) = req.suppressed_open_token {
                mask_suppressed_token(&logits, open_id)?
            } else {
                logits
            };
            let drawn_arr =
                submit_sampled_tree_rows(&masked_logits, &sampled_tree, sampling_cfg, req.rng)?;
            MxArray::eval_arrays_with_context(&[&drawn_arr], "qwen4::solo_sampled_tree_accept")?;
            let raw = drawn_arr.to_int32()?;
            if raw.len() != tree_len {
                return Err(Error::from_reason(format!(
                    "Qwen4 solo sampled verify tree drawn len {} != tree_len {tree_len}",
                    raw.len()
                )));
            }
            Ok(raw.as_ref().to_vec())
        })() {
            Ok(ids) => ids,
            Err(err) => {
                crate::array::synchronize();
                if let Some(adapter) = self.decoder.paged.as_mut()
                    && adapter.activate_request(req.seq_id).is_ok()
                {
                    let _ = adapter.rollback_last_tokens(tree_len as u32);
                }
                return Err(err);
            }
        };
        let verify_ms = t_verify.elapsed().as_secs_f64() * 1e3;

        let walk_res = {
            let slot = self
                .draft
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            if tree_len <= super::cost_model::MAX_WAVE_ROWS {
                slot.cost_model.observe_verify(1, tree_len, verify_ms);
            }
            let lane = slot
                .lanes
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            finalize_sampled_tree_walk_deferred(
                &sampled_tree.tree,
                &drawn_tokens,
                req.stop_tokens,
                &lookup,
                &lattice,
                &mut lane.verify_budget,
                &mut lane.lookup_acceptance,
            )
        };
        let (walked, _lookup_accepted) = match walk_res {
            Ok(pair) => pair,
            Err(err) => {
                crate::array::synchronize();
                if let Some(adapter) = self.decoder.paged.as_mut()
                    && adapter.activate_request(req.seq_id).is_ok()
                {
                    let _ = adapter.rollback_last_tokens(tree_len as u32);
                }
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
        if let Some(slot) = self.draft.as_mut()
            && let Some(lane) = slot.lanes.get_mut(&req.seq_id)
        {
            lane.open_tree = Some(OpenMetalSoloTree {
                anchor_pos,
                tree_len,
                ticket,
            });
        } else {
            if let Some(adapter) = self.decoder.paged.as_mut()
                && adapter.activate_request(req.seq_id).is_ok()
            {
                let _ = adapter.rollback_last_tokens(tree_len as u32);
            }
            return Err(Error::from_reason("Qwen4 solo tree lost draft lane"));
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

    /// Commit the clamped accepted path from [`Self::try_verify_scheduled_solo_tree_metal`].
    pub(in super::super::super) fn commit_scheduled_solo_verify_tree_metal(
        &mut self,
        seq: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        let open = self
            .draft
            .as_mut()
            .and_then(|slot| slot.lanes.get_mut(&seq))
            .and_then(|lane| lane.open_tree.take())
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Qwen4 scheduled solo tree commit without open verify tree for seq {seq}"
                ))
            })?;
        self.activate_paged_seq(seq)?;
        let accepted_taps = match self.decoder.commit_tree_metal_with_flush(
            seq,
            open.ticket,
            keep_nodes,
            is_contiguous_prefix,
            true,
        ) {
            Ok(taps) => taps,
            Err(err) => {
                crate::array::synchronize();
                self.decoder.discard_pending_tree_commit();
                if let Some(adapter) = self.decoder.paged.as_mut() {
                    adapter.discard_pending_pool_writes();
                    if adapter.activate_request(seq).is_ok()
                        && adapter.request_tokens().len() == open.anchor_pos + open.tree_len
                    {
                        let _ = adapter.rollback_last_tokens(open.tree_len as u32);
                    }
                }
                return Err(err);
            }
        };
        if let Some(slot) = self.draft.as_mut() {
            let keep_window = ring_rows(&slot.model);
            if let Some(lane) = slot.lanes.get_mut(&seq) {
                lane.pre_propose_rollback = None;
                lane.context.clear_pre_propose_handles();
                if let Some(taps) = accepted_taps {
                    lane.push_taps(vec![taps], keep_window);
                }
                if !emitted_tokens.is_empty() && env_flag_default("MLX_QWEN4_TREE_LOOKUP", true) {
                    lane.lookup_index.append(emitted_tokens);
                }
            }
        }
        let _ = open.anchor_pos;
        Ok(())
    }

    /// Abort and retract an **uncommitted** Metal solo verify-tree cycle for
    /// `seq`. Committed deferred tree-commit writes are NOT touched here —
    /// normal turn completion flushes/invalidates them in `finalize_paged_turn`,
    /// and sequence release/preemption handles only its own `pending_tree_commit_owner`.
    pub(in super::super::super) fn abort_scheduled_solo_verify_tree_metal(&mut self, seq: SeqId) {
        let Some(open) = self
            .draft
            .as_mut()
            .and_then(|slot| slot.lanes.get_mut(&seq))
            .and_then(|lane| lane.open_tree.take())
        else {
            return;
        };
        crate::array::synchronize();
        if self.decoder.pending_tree_commit_owner() == Some(seq) {
            self.decoder.discard_pending_tree_commit();
        }
        if let Some(adapter) = self.decoder.paged.as_mut() {
            adapter.discard_pending_pool_writes();
            if adapter.activate_request(seq).is_ok() {
                let _ = adapter.rollback_last_tokens(open.tree_len as u32);
            }
        }
    }
}

/// Gather indexer block keys from the paged index plane `[num_pages, rows_per_page, id]`
/// for `[rows, k]` block IDs (`0 <= id < pre_index_blocks`) via `block_tables [1, max_pages]`,
/// touching ONLY the `rows * k` requested blocks (zero full-context scan).
fn gather_plane_blocks(
    plane: &MxArray,
    block_tables: &MxArray,
    block_ids: &MxArray,
) -> Result<MxArray> {
    let num_pages = plane.shape_at(0)?;
    let rows_per_page = plane.shape_at(1)?;
    let id = plane.shape_at(2)?;
    let rows = block_ids.shape_at(0)?;
    let k = block_ids.shape_at(1)?;
    let rpp = MxArray::from_int32(&[rows_per_page as i32], &[1])?;
    let bt_1d = block_tables.reshape(&[-1])?;
    let flat_ids = block_ids.reshape(&[-1])?;
    let page_idx = flat_ids.floor_divide(&rpp)?.astype(DType::Int32)?;
    let slot = flat_ids.sub(&page_idx.mul(&rpp)?)?;
    let phys_page = bt_1d.take(&page_idx, 0)?;
    let flat_plane_idx = phys_page.mul(&rpp)?.add(&slot)?;
    let plane_2d = plane.reshape(&[num_pages * rows_per_page, id])?;
    plane_2d.take(&flat_plane_idx, 0)?.reshape(&[rows, k, id])
}

/// Exact GPU-lazy top-`topk` merge of `sel_old [t, topk]` (`scores_old [t, topk]`)
/// with `max_extra` per-row newly completed blocks (`scores_new [t, max_extra]`,
/// `valid_new [t, max_extra]` Bool, `bmasks_new[e]` `[t]` UInt32).
///
/// Tie-breaking matches the active indexer selector bit-for-bit:
/// - `prefer_latest_on_tie == false` (native Metal `qwen4_paged_indexer_select_radix11`):
///   earliest block IDs win ties (strict `cand > min`, evicting max rank on ties).
/// - `prefer_latest_on_tie == true` (MLX stable ascending `argpartition` fallback):
///   latest block IDs win ties (`cand >= min`, evicting min rank on ties).
///
/// Returns `(final_selected [t, topk] Int32, eff_ancestors [t] UInt32)` with zero
/// CPU synchronization.
#[allow(clippy::too_many_arguments)]
fn merge_sparse_tree_topk(
    sel_old: &MxArray,
    scores_old: &MxArray,
    scores_new: &MxArray,
    valid_new: &MxArray,
    init_ancestors: &MxArray,
    bmasks_new: &[MxArray],
    t: usize,
    topk: usize,
    prefer_latest_on_tie: bool,
) -> Result<(MxArray, MxArray)> {
    let max_extra = bmasks_new.len();
    let neg_one_i32 = MxArray::from_int32(&[-1], &[1, 1])?;
    let high_rank_sentinel = MxArray::from_int32(&[(topk + max_extra + 1) as i32], &[1, 1])?;
    let zero_i32_1d = MxArray::from_int32(&[0], &[1])?;
    let zero_u32_1d = MxArray::from_uint32(&[0], &[1])?;

    let mut cur_scores = scores_old.clone();
    let mut cur_origin = MxArray::full(
        &[t as i64, topk as i64],
        napi::Either::A(-1.0),
        Some(DType::Int32),
    )?;
    let rank_row: Vec<i32> = (0..topk as i32).collect();
    let mut cur_rank = MxArray::tile(
        &MxArray::from_int32(&rank_row, &[1, topk as i64])?,
        &[t as i32, 1],
    )?;

    for e in 0..max_extra {
        let min_s = cur_scores.min(Some(&[1]), Some(true))?;
        let is_min = cur_scores.equal(&min_s)?;
        let worst_idx = if prefer_latest_on_tie {
            let tied_rank = is_min.where_(&cur_rank, &high_rank_sentinel)?;
            tied_rank.argmin(1, Some(true))?.astype(DType::Int32)?
        } else {
            let tied_rank = is_min.where_(&cur_rank, &neg_one_i32)?;
            tied_rank.argmax(1, Some(true))?.astype(DType::Int32)?
        };

        let cand_s = scores_new.slice_axis(1, e as i64, e as i64 + 1)?;
        let cand_valid = valid_new.slice_axis(1, e as i64, e as i64 + 1)?;
        let beats_min = if prefer_latest_on_tie {
            cand_s.greater_equal(&min_s)?
        } else {
            cand_s.greater(&min_s)?
        };
        let wins = cand_valid.logical_and(&beats_min)?;

        let old_origin = cur_origin.take_along_axis(&worst_idx, 1)?;
        let old_rank = cur_rank.take_along_axis(&worst_idx, 1)?;
        let e_const = MxArray::from_int32(&[e as i32], &[1, 1])?;
        let rank_e_const = MxArray::from_int32(&[(topk + e) as i32], &[1, 1])?;

        let next_s = wins.where_(&cand_s, &min_s)?;
        let next_origin = wins.where_(&e_const, &old_origin)?;
        let next_rank = wins.where_(&rank_e_const, &old_rank)?;

        cur_scores = cur_scores.put_along_axis(&worst_idx, &next_s, 1)?;
        cur_origin = cur_origin.put_along_axis(&worst_idx, &next_origin, 1)?;
        cur_rank = cur_rank.put_along_axis(&worst_idx, &next_rank, 1)?;
    }

    let kept_old = cur_origin.equal(&neg_one_i32)?;
    let final_selected = kept_old.where_(sel_old, &neg_one_i32)?;

    let mut eff_anc = init_ancestors.clone();
    for (e, bmask_e) in bmasks_new.iter().enumerate() {
        let e_const = MxArray::from_int32(&[e as i32], &[1, 1])?;
        let survived = cur_origin
            .equal(&e_const)?
            .astype(DType::Int32)?
            .sum(Some(&[1]), Some(false))?
            .greater(&zero_i32_1d)?;
        let clear_mask = survived.where_(&zero_u32_1d, bmask_e)?;
        eff_anc = eff_anc.sub(&clear_mask)?;
    }

    Ok((final_selected, eff_anc))
}

#[cfg(test)]
mod sparse_merge_tests {
    use super::*;

    /// Verifies `merge_sparse_tree_topk` handles exact earliest-ID tie-breaking
    /// (`prefer_latest_on_tie == false`, native radix11), latest-ID tie-breaking
    /// (`prefer_latest_on_tie == true`, MLX `argpartition` fallback), winning/losing
    /// new blocks, empty `-1` pre-tree slots, dense passthrough, and exact ReLU-0
    /// cutoff ties against MLX `argpartition`.
    #[test]
    fn merge_sparse_tree_topk_exact_ties_evictions_and_empty_slots() {
        let t = 5usize;
        let topk = 2usize;
        // Row 0: old=[0,1] scores=[2.0, 2.0], new=[2.0, 5.0]
        //   earliest: new0 loses tie, new1 evicts old1 (largest tied ID) -> [0,-1] + b1
        //   latest:   new0 evicts old0 (smallest tied ID), new1 evicts old1 -> [-1,-1] + b0|b1
        // Row 1: old=[0,1] scores=[3.0, 1.0], new=[0.5, 1.0]
        //   earliest: both new0 & new1 lose -> [0,1] + none
        //   latest:   new0 loses, new1 ties old1 (1.0 >= 1.0) and evicts old1 -> [0,-1] + b1
        // Row 2: old=[0,-1] scores=[1.0, -1.0], new=[1.0, 4.0]
        //   earliest: new0 fills -1, then new1 evicts new0 (larger tied ID than old0) -> [0,-1] + b1
        //   latest:   new0 fills -1, then new1 evicts old0 (smaller tied ID than new0) -> [-1,-1] + b0|b1
        // Row 3: old=[0,1] scores=[0.0, 0.0], new=[3.0, 4.0] -> both modes evict both old0 & old1
        // Row 4: dense row (valid_new=[0,0], bmask=[0,0]) -> untouched in both modes!
        let sel_old =
            MxArray::from_int32(&[0, 1, 0, 1, 0, -1, 0, 1, 0, 1], &[t as i64, 2]).unwrap();
        let scores_old = MxArray::from_float32(
            &[2.0, 2.0, 3.0, 1.0, 1.0, -1.0, 0.0, 0.0, 1.0, 1.0],
            &[t as i64, 2],
        )
        .unwrap();
        let scores_new = MxArray::from_float32(
            &[2.0, 5.0, 0.5, 1.0, 1.0, 4.0, 3.0, 4.0, -1.0, -1.0],
            &[t as i64, 2],
        )
        .unwrap();
        let zero = MxArray::from_int32(&[0], &[1]).unwrap();
        let valid_new = MxArray::from_int32(&[1, 1, 1, 1, 1, 1, 1, 1, 0, 0], &[t as i64, 2])
            .unwrap()
            .not_equal(&zero)
            .unwrap();

        let b0 = 0x0003_0003u32; // pre-tail bits 16,17 + tree bits 0,1
        let b1 = 0x0000_003Cu32; // tree bits 2,3,4,5
        let tail_bit = 0x0000_0040u32; // unindexed tree bit 6
        let sparse_init = 0x8000_0000u32 | b0 | b1 | tail_bit;
        let dense_init = 0x0000_000Fu32;
        let init_anc = MxArray::from_uint32(
            &[
                sparse_init,
                sparse_init,
                sparse_init,
                sparse_init,
                dense_init,
            ],
            &[t as i64],
        )
        .unwrap();
        let bm0 = MxArray::from_uint32(&[b0, b0, b0, b0, 0], &[t as i64]).unwrap();
        let bm1 = MxArray::from_uint32(&[b1, b1, b1, b1, 0], &[t as i64]).unwrap();

        // 1. Native radix11 mode (`prefer_latest_on_tie == false`): earliest IDs win ties.
        let (sel, anc) = merge_sparse_tree_topk(
            &sel_old,
            &scores_old,
            &scores_new,
            &valid_new,
            &init_anc,
            &[bm0.clone(), bm1.clone()],
            t,
            topk,
            false,
        )
        .unwrap();
        let sel_v = sel.to_int32().unwrap();
        let anc_v = anc.to_uint32().unwrap();

        assert_eq!(
            sel_v.as_ref(),
            &[
                0, -1, // Row 0: old0 kept, old1 evicted by new1
                0, 1, // Row 1: both old kept
                0, -1, // Row 2: old0 kept, empty slot taken by new1
                -1, -1, // Row 3: both old evicted by new0 & new1
                0, 1, // Row 4: dense untouched
            ]
        );
        assert_eq!(
            anc_v.as_ref(),
            &[
                0x8000_0000 | b1 | tail_bit,      // Row 0: new0 cleared, new1 + tail kept
                0x8000_0000 | tail_bit,           // Row 1: both new0 & new1 cleared, tail kept
                0x8000_0000 | b1 | tail_bit,      // Row 2: new0 evicted by new1 -> cleared!
                0x8000_0000 | b0 | b1 | tail_bit, // Row 3: both new0 & new1 kept
                dense_init,                       // Row 4: dense untouched (bit 31 == 0)
            ]
        );

        // 2. MLX `argpartition` fallback mode (`prefer_latest_on_tie == true`): latest IDs win ties.
        let (sel_l, anc_l) = merge_sparse_tree_topk(
            &sel_old,
            &scores_old,
            &scores_new,
            &valid_new,
            &init_anc,
            &[bm0, bm1],
            t,
            topk,
            true,
        )
        .unwrap();
        let sel_lv = sel_l.to_int32().unwrap();
        let anc_lv = anc_l.to_uint32().unwrap();

        assert_eq!(
            sel_lv.as_ref(),
            &[
                -1, -1, // Row 0: new0 evicts old0, new1 evicts old1
                0, -1, // Row 1: new1 ties old1 (1.0) and evicts old1
                -1, -1, // Row 2: new0 fills -1, new1 evicts old0 (smaller tied ID)
                -1, -1, // Row 3: both old evicted by new0 & new1
                0, 1, // Row 4: dense untouched
            ]
        );
        assert_eq!(
            anc_lv.as_ref(),
            &[
                0x8000_0000 | b0 | b1 | tail_bit, // Row 0: new0 + new1 + tail kept
                0x8000_0000 | b1 | tail_bit,      // Row 1: new0 cleared, new1 + tail kept
                0x8000_0000 | b0 | b1 | tail_bit, // Row 2: old0 evicted, new0 + new1 + tail kept
                0x8000_0000 | b0 | b1 | tail_bit, // Row 3: both new0 & new1 kept
                dense_init,                       // Row 4: dense untouched (bit 31 == 0)
            ]
        );

        // 3. ReLU-0 cutoff tie across 3 blocks (`topk = 2`, scores = [0.0, 0.0, 0.0]):
        //    `prefer_latest_on_tie == true` MUST match MLX `argpartition(-2)[-2:]` (`[1, 2]`),
        //    while `prefer_latest_on_tie == false` matches radix11 (`[0, 1]`).
        let zero3 = MxArray::from_float32(&[0.0, 0.0, 0.0], &[1, 3]).unwrap();
        let mlx_picks = zero3
            .argpartition(-2, Some(-1))
            .unwrap()
            .slice_axis(1, 1, 3)
            .unwrap()
            .astype(DType::Int32)
            .unwrap()
            .sort(Some(1))
            .unwrap()
            .to_int32()
            .unwrap()
            .to_vec();
        assert_eq!(mlx_picks, vec![1, 2]);

        let tie_sel_old = MxArray::from_int32(&[0, 1], &[1, 2]).unwrap();
        let tie_scores_old = MxArray::from_float32(&[0.0, 0.0], &[1, 2]).unwrap();
        let tie_scores_new = MxArray::from_float32(&[0.0], &[1, 1]).unwrap();
        let tie_valid_new = MxArray::from_int32(&[1], &[1, 1])
            .unwrap()
            .not_equal(&zero)
            .unwrap();
        let tie_b0 = 0x0000_000Fu32;
        let tie_init = MxArray::from_uint32(&[0x8000_0000 | tie_b0], &[1]).unwrap();
        let tie_bm0 = MxArray::from_uint32(&[tie_b0], &[1]).unwrap();

        let (sel_native, anc_native) = merge_sparse_tree_topk(
            &tie_sel_old,
            &tie_scores_old,
            &tie_scores_new,
            &tie_valid_new,
            &tie_init,
            std::slice::from_ref(&tie_bm0),
            1,
            2,
            false,
        )
        .unwrap();
        assert_eq!(sel_native.to_int32().unwrap().as_ref(), &[0, 1]);
        assert_eq!(anc_native.to_uint32().unwrap().as_ref(), &[0x8000_0000]);

        let (sel_fallback, anc_fallback) = merge_sparse_tree_topk(
            &tie_sel_old,
            &tie_scores_old,
            &tie_scores_new,
            &tie_valid_new,
            &tie_init,
            std::slice::from_ref(&tie_bm0),
            1,
            2,
            true,
        )
        .unwrap();
        // Kept old block 1 + kept new block 2 (`tie_b0`) == MLX `argpartition` `[1, 2]`!
        assert_eq!(sel_fallback.to_int32().unwrap().as_ref(), &[-1, 1]);
        assert_eq!(
            anc_fallback.to_uint32().unwrap().as_ref(),
            &[0x8000_0000 | tie_b0]
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod deferred_tree_commit_tests {
    use super::*;
    use crate::engine::backend::PagedBackend;
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;
    use std::path::Path;

    fn fixture_decoder() -> Decoder {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp/bf16/paged");
        let raw_cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path.join("config.json")).unwrap())
                .unwrap();
        let cfg = crate::models::qwen4_exp::config::Config::parse(&raw_cfg).unwrap();
        let mut store =
            crate::models::qwen4_exp::weights::Store::open_fixture(&path, None).unwrap();
        store.finish_fixture_load().unwrap();
        let mut decoder = Decoder::new(cfg.clone(), store).unwrap();
        decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
        decoder
    }

    fn test_tokenizer() -> Arc<crate::tokenizer::Qwen3Tokenizer> {
        static TOKENIZER: std::sync::OnceLock<Arc<crate::tokenizer::Qwen3Tokenizer>> =
            std::sync::OnceLock::new();
        Arc::clone(TOKENIZER.get_or_init(|| {
            let dir = std::env::temp_dir().join(format!(
                "mlx-qwen4-tree-metal-tok-{}",
                uuid::Uuid::new_v4()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let tokenizer_path = dir.join("tokenizer.json");
            std::fs::write(dir.join("tokenizer_config.json"), r#"{"chat_template":"a"}"#).unwrap();
            std::fs::write(
                &tokenizer_path,
                r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"<unk>":2},"unk_token":"<unk>"}}"#,
            )
            .unwrap();
            let tok = Arc::new(
                crate::tokenizer::Qwen3Tokenizer::load_from_file_sync(
                    tokenizer_path.to_str().unwrap(),
                )
                .unwrap(),
            );
            let _ = std::fs::remove_dir_all(&dir);
            tok
        }))
    }

    fn fixture_inner() -> Inner {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp/bf16/paged");
        let raw_cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path.join("config.json")).unwrap())
                .unwrap();
        let cfg = crate::models::qwen4_exp::config::Config::parse(&raw_cfg).unwrap();
        let mut store =
            crate::models::qwen4_exp::weights::Store::open_fixture(&path, None).unwrap();
        store.finish_fixture_load().unwrap();
        let vision = crate::models::qwen4_exp::media::Vision::metadata(
            &serde_json::Value::Null,
            &store,
            &cfg,
        )
        .unwrap();
        let mut decoder = Decoder::new(cfg.clone(), store).unwrap();
        decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
        Inner {
            decoder,
            tokenizer: test_tokenizer(),
            defaults: Default::default(),
            saved_history: crate::models::qwen4_exp::SavedHistory::default(),
            rows: Default::default(),
            row_access_seq: 0,
            row_last_used: Default::default(),
            evicted_barrier_seqs: Vec::new(),
            in_chat_barrier: false,
            pending_turn_salt: std::cell::Cell::new(None),
            active_seq: None,
            mtp: Default::default(),
            has_mtp: false,
            vision,
            media_prefill: None,
            media_specs: Default::default(),
            exclusive_draft_armed: false,
            _pool_guard: None,
            memory_plan: crate::engine::memory_plan::MemoryPlan::with_dynamic(
                crate::models::qwen4_exp::memory::WORKING_BYTES,
            ),
            max_context: None,
            open_turns: Default::default(),
            exclusive_turn: false,
            wired: None,
            prefix_states: crate::models::qwen4_exp::prefix_state::States::new(Vec::new()),
            prefill_runs: Default::default(),
            disk: None,
            telemetry: Arc::new(crate::models::qwen4_exp::prefix_disk::Telemetry::default()),
            draft: None,
        }
    }

    fn arm_synthetic_deferred_tree_commit(decoder: &mut Decoder) -> MxArray {
        arm_synthetic_deferred_tree_commit_for(decoder, 1)
    }

    fn arm_synthetic_deferred_tree_commit_for(decoder: &mut Decoder, seq: SeqId) -> MxArray {
        let a = MxArray::ones(&[2, 8], Some(DType::BFloat16)).unwrap();
        let b = MxArray::ones(&[2, 8], Some(DType::BFloat16)).unwrap();
        let lazy = a.add(&b).unwrap();
        decoder.pending_tree_commit_flush.push(lazy.clone());
        decoder.has_deferred_tree_commit_pool_writes = true;
        decoder.pending_tree_commit_seq = Some(seq);
        assert!(decoder.has_pending_tree_commit());
        assert_eq!(decoder.pending_tree_commit_owner(), Some(seq));
        lazy
    }

    #[test]
    fn deferred_tree_commit_drains_across_decoder_and_turn_switch_boundaries() {
        if !crate::accelerator::host_has_metal() {
            return;
        }
        // 1. `take_state` and `step` and `cell` and `verify_lanes` and `reset`
        //    must all drain `pending_tree_commit_flush` cleanly.
        let mut decoder = fixture_decoder();
        decoder.paged.as_mut().unwrap().begin_request(1).unwrap();
        let lazy = arm_synthetic_deferred_tree_commit(&mut decoder);
        let state = decoder.take_state();
        assert!(
            !decoder.has_pending_tree_commit(),
            "take_state must drain deferred tree commit"
        );
        assert_eq!(
            lazy.astype(DType::Float32).unwrap().to_float32().unwrap()[0],
            2.0
        );
        decoder.restore_state(state);

        // `step` drains deferred tree commit before running.
        let _ = arm_synthetic_deferred_tree_commit(&mut decoder);
        let _ = decoder.step(3).unwrap();
        assert!(
            !decoder.has_pending_tree_commit(),
            "step must drain deferred tree commit"
        );

        // `cell` drains deferred tree commit before taking snapshot.
        let _ = arm_synthetic_deferred_tree_commit(&mut decoder);
        let _ = decoder.cell(32).unwrap();
        assert!(
            !decoder.has_pending_tree_commit(),
            "cell must drain deferred tree commit"
        );

        // `reset` discards cleanly.
        let _ = arm_synthetic_deferred_tree_commit(&mut decoder);
        decoder.reset();
        assert!(
            !decoder.has_pending_tree_commit(),
            "reset must clear deferred tree commit"
        );

        // 2. `Inner` turn-switch (`activate_paged_seq` to peer seq 2),
        //    `scheduled_turn_closed`, `finalize_paged_turn`, `release_scheduled_*`,
        //    and `abort_paged_turn` must drain deferred tree commit cleanly.
        let mut inner = fixture_inner();
        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let lazy_switch = arm_synthetic_deferred_tree_commit(&mut inner.decoder);
        // Same-seq activate keeps deferred commit intact for solo tree wave fusion.
        inner.activate_paged_seq(1).unwrap();
        assert!(
            inner.decoder.has_pending_tree_commit(),
            "same-seq activate_paged_seq must preserve deferred tree commit for fusion"
        );
        // Switching to seq 2 must drain seq 1's deferred commit before parking!
        inner.scheduled_turn_opened(2);
        inner.activate_paged_seq(2).unwrap();
        assert!(
            !inner.decoder.has_pending_tree_commit(),
            "switching to peer sequence must drain deferred tree commit"
        );
        assert_eq!(
            lazy_switch
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()[0],
            2.0
        );

        // `scheduled_turn_closed` preserves committed deferred writes until
        // `finalize_paged_turn` flushes or invalidates them cleanly.
        let lazy_fin = arm_synthetic_deferred_tree_commit_for(&mut inner.decoder, 2);
        inner.scheduled_turn_closed(2);
        assert_eq!(
            inner.decoder.pending_tree_commit_owner(),
            Some(2),
            "scheduled_turn_closed must preserve committed deferred tree commit for finalize_paged_turn"
        );
        inner.finalize_paged_turn(true, 0);
        assert!(
            !inner.decoder.has_pending_tree_commit(),
            "finalize_paged_turn must drain deferred tree commit"
        );
        assert_eq!(
            lazy_fin
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()[0],
            2.0
        );

        // `abort_paged_turn` drains/clears cleanly.
        inner.activate_paged_seq(1).unwrap();
        let _ = arm_synthetic_deferred_tree_commit(&mut inner.decoder);
        inner.abort_paged_turn();
        assert!(
            !inner.decoder.has_pending_tree_commit(),
            "abort_paged_turn must clear deferred tree commit"
        );
    }

    #[test]
    fn solo_tree_fallback_and_propose_failure_hook_drain_deferred_tree_commit() {
        if !crate::accelerator::host_has_metal() {
            return;
        }
        let mut inner = fixture_inner();
        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let _ = inner.decoder.step(5).unwrap();

        // 1. Precondition miss (`try_verify_scheduled_solo_tree_metal` -> `Ok(None)`)
        //    must flush any deferred tree commit before returning `Ok(None)` so
        //    1D fallback starts clean.
        let lazy = arm_synthetic_deferred_tree_commit(&mut inner.decoder);
        let params =
            crate::engine::params::extract_chat_params(&crate::engine::types::ChatConfig {
                temperature: Some(0.0),
                ..Default::default()
            });
        let mut rng = rand::rng();
        let out = inner
            .try_verify_scheduled_solo_tree_metal(ScheduledSoloTreeVerifyRequest {
                seq_id: 1,
                anchor: 5,
                first_position: 1,
                token_history: &[5],
                max_nodes: 8,
                max_depth: 4,
                suppressed_open_token: None,
                stop_tokens: &[],
                params: &params,
                rng: &mut rng,
            })
            .unwrap();
        assert!(out.is_none());
        assert!(
            !inner.decoder.has_pending_tree_commit(),
            "solo tree Ok(None) fallback must flush deferred tree commit"
        );
        assert_eq!(
            lazy.astype(DType::Float32).unwrap().to_float32().unwrap()[0],
            2.0
        );

        // 2. Fault-injection guard fires once and restores cleanly on drop.
        {
            let _guard = fail_solo_tree_propose_once("injected solo tree propose failure");
            let err = check_fail_solo_tree_propose().unwrap_err();
            assert!(err.reason.contains("injected solo tree propose failure"));
            assert!(check_fail_solo_tree_propose().is_ok());
        }

        // 3. `metal_tree_capable` caches `metal_gdn_weights_f32` while keeping
        //    dynamic checks (like `self.paged.is_some()`) live.
        let mut dec = fixture_decoder();
        dec.metal_gdn_weights_f32 = Some(true);
        dec.paged = None;
        assert!(
            !dec.metal_tree_capable(),
            "dynamic paged check must stay live even when metal_gdn_weights_f32 is cached"
        );

        // 4. `check_verify_forward_headroom` throttles waves 1..63 on direct stores.
        dec.weights.plan.direct = true;
        dec.verify_headroom_wave = 0;
        for _ in 0..65 {
            dec.check_verify_forward_headroom().unwrap();
        }
        assert_eq!(dec.verify_headroom_wave, 65);

        // 5. Codex R1 + R8 regression: a failing deferred Metal tree-commit flush
        //    in `park_row` while switching to healthy peer seq 2 must quarantine
        //    ONLY outgoing owner seq 1, sync & discard seq 1's failed dirty pool
        //    writes so nothing leaks into seq 2, and allow healthy peer seq 2 to
        //    activate, validate, and step cleanly while seq 1 fails closed in
        //    `validate_verify_row` (preventing zero-draft verification from
        //    failing healthy peers) and invalidates its warm cache on turn close.
        let mut inner2 = fixture_inner();
        inner2.scheduled_turn_opened(1);
        inner2.scheduled_turn_opened(2);
        inner2.activate_paged_seq(1).unwrap();
        let _ = inner2.decoder.step(5).unwrap();
        let _lazy2 = arm_synthetic_deferred_tree_commit_for(&mut inner2.decoder, 1);
        inner2.decoder.has_deferred_tree_commit_pool_writes = true;
        {
            let _fail_park = crate::array::fail_native_call_at(
                "qwen4::decoder::park_row",
                "injected_park_row_flush_fail",
            );
            inner2
                .activate_paged_seq(2)
                .expect("healthy peer seq 2 must activate cleanly when outgoing seq 1's park_row flush fails");
        }
        assert_eq!(
            inner2.active_seq,
            Some(2),
            "active sequence must advance to healthy peer seq 2"
        );
        assert!(
            !inner2.decoder.has_pending_tree_commit(),
            "failed park_row flush must discard seq 1's dirty deferred writes before activating peer"
        );
        // Healthy peer seq 2 steps and validates cleanly!
        let _ = inner2.decoder.step(6).unwrap();
        inner2
            .validate_verify_row(&crate::engine::hybrid_scheduler::ScheduledVerifyRow {
                seq_id: 2,
                first_position: 1,
                tokens: vec![6],
                speculative: false,
            })
            .expect("healthy peer seq 2 must pass zero-draft validate_verify_row");
        // Quarantined seq 1 fails closed per-row in `validate_verify_row` BEFORE
        // entering a shared verification wave!
        let val_err = inner2
            .validate_verify_row(&crate::engine::hybrid_scheduler::ScheduledVerifyRow {
                seq_id: 1,
                first_position: 1,
                tokens: vec![5],
                speculative: false,
            })
            .expect_err("quarantined seq 1 must fail closed per-row in validate_verify_row");
        assert!(val_err.reason.contains("injected_park_row_flush_fail"));
        // Finalizing seq 1 clears its quarantine and releases its paged request.
        inner2.activate_paged_seq(1).unwrap();
        inner2.scheduled_turn_closed(1);
        inner2.finalize_paged_turn(true, 0);
        assert!(inner2.decoder.check_tree_commit_failed(1).is_ok());
        assert!(
            inner2
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_none(),
            "failed park_row owner seq 1 must release its paged request on turn close"
        );

        // 6. Codex R2 regression #1: normal `scheduled_turn_closed(1)` followed by
        //    `finalize_paged_turn(true, 0)` where flushing seq 1's deferred commit
        //    fails MUST invalidate seq 1's warm cache (paged block table released,
        //    decoder history & saved history cleared) rather than retaining stale
        //    KV/index state for reuse.
        let mut inner3 = fixture_inner();
        inner3.scheduled_turn_opened(1);
        inner3.activate_paged_seq(1).unwrap();
        let _ = inner3.decoder.step(5).unwrap();
        let _ = arm_synthetic_deferred_tree_commit_for(&mut inner3.decoder, 1);
        inner3.scheduled_turn_closed(1);
        // `scheduled_turn_closed` must NOT swallow or discard a committed deferred
        // commit; it remains pending until `finalize_paged_turn` flushes or invalidates it.
        assert_eq!(
            inner3.decoder.pending_tree_commit_owner(),
            Some(1),
            "scheduled_turn_closed must leave committed deferred writes to finalize_paged_turn"
        );
        {
            let _fail_fin = crate::array::fail_native_call_at(
                "qwen4::decoder::finalize_paged_turn",
                "injected_finalize_flush_fail",
            );
            inner3.finalize_paged_turn(true, 0);
        }
        assert!(
            !inner3.decoder.has_pending_tree_commit(),
            "failed finalize_paged_turn must clear pending deferred commit"
        );
        assert!(
            inner3.decoder.history.is_empty(),
            "failed finalize_paged_turn must reset decoder history so warm cache is never reused"
        );
        assert!(
            inner3
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_none(),
            "failed finalize_paged_turn must release seq 1's paged request"
        );

        // 6b. Codex R4 regression: even when `eval_arrays_with_context` succeeds
        //     (simulating Metal's completion handler signaling the event before
        //     `array::wait()` ran), a Metal stream error caught by
        //     `synchronize_gpu_streams_checked` MUST still invalidate warm reuse.
        let mut inner3b = fixture_inner();
        inner3b.scheduled_turn_opened(1);
        inner3b.activate_paged_seq(1).unwrap();
        let _ = inner3b.decoder.step(5).unwrap();
        let _ = arm_synthetic_deferred_tree_commit_for(&mut inner3b.decoder, 1);
        inner3b.scheduled_turn_closed(1);
        {
            let _fail_sync = crate::array::fail_native_call_at(
                "qwen4::decoder::finalize_paged_turn::sync",
                "injected_metal_stream_error_post_eval",
            );
            inner3b.finalize_paged_turn(true, 0);
        }
        assert!(
            !inner3b.decoder.has_pending_tree_commit(),
            "failed post-eval stream sync in finalize_paged_turn must clear pending commit"
        );
        assert!(
            inner3b.decoder.history.is_empty(),
            "failed post-eval stream sync in finalize_paged_turn must invalidate warm cache"
        );
        assert!(
            inner3b
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_none(),
            "failed post-eval stream sync in finalize_paged_turn must release paged request"
        );

        // 7. Codex R2 + R5 + R6 regression:
        //    (a) Evicting parked peer seq 2 via `release_scheduled_recurrent_for(2)`
        //        MUST NOT touch active seq 1's deferred commit.
        //    (b) Injecting a Metal execution failure AFTER submission during
        //        `preempt_scheduled_cache(2)` (`::sync`) MUST catch the error BEFORE
        //        `drain_paged_writes_before_release` can swallow it via unchecked
        //        `Stream::synchronize()`, latch the failure on owner seq 1, AND STILL
        //        release healthy victim seq 2's block table immediately so preemption
        //        under memory pressure never strands victim pages.
        //    (c) Even with the one-shot fault guard dropped, owner seq 1 must fail
        //        closed on further steps and invalidate its warm cache in
        //        `finalize_paged_turn(true, 0)`.
        let mut inner4 = fixture_inner();
        inner4.scheduled_turn_opened(2);
        inner4.activate_paged_seq(2).unwrap();
        let _ = inner4.decoder.step(4).unwrap();
        inner4.scheduled_turn_opened(1);
        inner4.activate_paged_seq(1).unwrap();
        let _ = inner4.decoder.step(5).unwrap();
        let _lazy4 = arm_synthetic_deferred_tree_commit_for(&mut inner4.decoder, 1);
        inner4.release_scheduled_recurrent_for(2);
        assert_eq!(
            inner4.decoder.pending_tree_commit_owner(),
            Some(1),
            "evicting parked peer seq 2 must preserve active seq 1's deferred commit"
        );
        {
            let _fail_preempt_sync = crate::array::fail_native_call_at(
                "qwen4::decoder::preempt_cache::sync",
                "injected_metal_exec_fail_peer_preempt",
            );
            inner4
                .preempt_scheduled_cache(
                    2,
                    0,
                    crate::engine::scheduler::PreemptionMode::Recompute,
                )
                .expect(
                    "preempting healthy victim seq 2 must succeed even if active seq 1's commit fails",
                );
        }
        assert!(
            inner4
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(2)
                .is_none(),
            "victim seq 2's paged block table must be released immediately on preemption"
        );
        assert!(
            !inner4.decoder.has_pending_tree_commit(),
            "failed owner buffers must be synced and discarded so peers are not blocked"
        );
        assert!(
            inner4.decoder.check_tree_commit_failed(1).is_err(),
            "failed owner commit during peer preemption must quarantine seq 1"
        );
        // Codex R7 regression: healthy peer seq 3 in a mixed `propose_draft_batch`
        // alongside quarantined seq 1 MUST succeed while ONLY seq 1 gets its
        // quarantined error!
        inner4.scheduled_turn_opened(3);
        inner4.activate_paged_seq(3).unwrap();
        let _ = inner4.decoder.step(7).unwrap();
        let mut rng_batch_1 = rand::rng();
        let mut rng_batch_2 = rand::rng();
        let mut batch_reqs = [
            crate::engine::hybrid_scheduler::ScheduledProposalRequest {
                seq_id: 3,
                anchor: 7,
                max_drafts: 4,
                params: &params,
                rng: &mut rng_batch_1,
                confidence: false,
            },
            crate::engine::hybrid_scheduler::ScheduledProposalRequest {
                seq_id: 1,
                anchor: 5,
                max_drafts: 4,
                params: &params,
                rng: &mut rng_batch_2,
                confidence: false,
            },
        ];
        let batch_out = inner4.propose_draft_batch(&mut batch_reqs);
        // `fixture_inner()` has no draft/MTP head attached, so healthy seq 3
        // proceeds past deferred-commit checks into `propose_mtp` (never seeing
        // seq 1's quarantined error) and continues decoding normally, while
        // quarantined seq 1 fails closed with its exact commit error.
        if let Err(ref err) = batch_out[0] {
            assert!(
                !err.reason.contains("injected_metal_exec_fail_peer_preempt"),
                "healthy peer seq 3 must not inherit seq 1's quarantined error: {}",
                err.reason
            );
        }
        let _ = inner4
            .decoder
            .step(8)
            .expect("healthy peer seq 3 must continue decoding while seq 1 is quarantined");
        assert!(
            batch_out[1]
                .as_ref()
                .map(|_| ())
                .unwrap_err()
                .reason
                .contains("injected_metal_exec_fail_peer_preempt"),
            "quarantined seq 1 must fail closed in mixed propose_draft_batch"
        );
        // Re-activating seq 1 and stepping fails closed; finalizing seq 1
        // invalidates its warm cache and releases its block table!
        inner4.activate_paged_seq(1).unwrap();
        let step_err = inner4
            .decoder
            .step(6)
            .map(|_| ())
            .expect_err("seq 1 must fail closed after quarantined deferred commit sync error");
        assert!(
            step_err
                .reason
                .contains("injected_metal_exec_fail_peer_preempt")
        );
        inner4.scheduled_turn_closed(1);
        inner4.finalize_paged_turn(true, 0);
        assert!(
            inner4.decoder.check_tree_commit_failed(1).is_ok(),
            "finalize_paged_turn must clear seq 1's quarantine after invalidating its cache"
        );
        assert!(
            inner4.decoder.history.is_empty(),
            "seq 1 must not retain warm decoder history after latched peer-preempt sync failure"
        );
        assert!(
            inner4
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_none(),
            "seq 1 must release its paged request after latched peer-preempt sync failure"
        );

        // 8. Codex R6 regression: if the paged KV adapter's `gpu_sync_faulted`
        //    latch was tripped while a deferred tree commit had pending pool
        //    writes (e.g. by a background SSD writeback or pool resize), turn
        //    close MUST still treat the deferred commit as failed and invalidate
        //    warm cache reuse.
        let mut inner5 = fixture_inner();
        inner5.scheduled_turn_opened(1);
        inner5.activate_paged_seq(1).unwrap();
        let _ = inner5.decoder.step(5).unwrap();
        let _ = arm_synthetic_deferred_tree_commit_for(&mut inner5.decoder, 1);
        inner5.decoder.has_deferred_tree_commit_pool_writes = true;
        inner5
            .decoder
            .paged
            .as_mut()
            .unwrap()
            .mark_gpu_sync_faulted();
        inner5.scheduled_turn_closed(1);
        inner5.finalize_paged_turn(true, 0);
        assert!(
            !inner5.decoder.has_pending_tree_commit(),
            "gpu_sync_faulted deferred commit must be cleared on finalize_paged_turn"
        );
        assert!(
            inner5.decoder.history.is_empty(),
            "gpu_sync_faulted deferred commit must invalidate warm decoder history"
        );
        assert!(
            inner5
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_none(),
            "gpu_sync_faulted deferred commit must release paged request"
        );
    }
}
