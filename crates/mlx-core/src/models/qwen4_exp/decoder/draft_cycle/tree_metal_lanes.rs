//! Metal scheduled multi-lane (`L in 2..=8`, `T_tot <= 32`, per-lane `T_l <= 16`)
//! DFlash2 VerifyTree + SAM prompt lookup + joint survival ragged allocation +
//! Track D3-C async commit & Stage-A eager DFlash2 context append.
//!
//! Runs a single concatenated 40/48-layer forward pass across `L in 2..=8`
//! heterogeneous trees (greedy, 4-child sampled Plackett-Luce, dense/sparse QSA,
//! and mixed 1-node AR peers):
//! - Layer-1 PLE: `prefetch_tree_ple_rows_lanes` + `ple_embeddings_tree_lanes`
//!   + batched `ple_projections` + per-lane `ple_mix_tree_metal`.
//! - 36x GDN: `qwen4::metal::gdn_verify_tree_deferred_lanes_owned` with inline
//!   `tree_ancestors[32]` + `conv_taps[32 * kc]`, `SharedGdnBatchTape` &
//!   `conv_origin` zero-concat coalescing, and per-lane in-place state donation.
//! - 12x Paged QSA: `HoistedMultiLaneQsaTreeState` supporting mixed dense +
//!   sparse lanes, `any_sparse` gating of `indexer.q_proj`, Regime 1/2/3 top-k
//!   merge, and one `paged_qsa_attention_tree_gated_batch` dispatch over `T_tot`.
//! - Fused final-CB consumer: `lm_head_greedy` (all greedy unmasked),
//!   `submit_sampled_tree_rows_batched` (homogeneous sampled), or per-lane lazy
//!   slices evaluated in the same final CB (mixed greedy + sampled).
//! - Commit: wave-level single checked GPU sync (already satisfied at readback),
//!   per-lane KV compaction / PLE / QSA index direct store / zero-GPU deferred
//!   GDN mask arming, async target flush, and Track D3-C Stage-A eager
//!   `fuse_context_batched` + `append_batched` flushed asynchronously before
//!   returning so GPU overlaps CPU detokenization & scheduler work.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use napi::{Error, Result};
use rand::RngExt;

use super::super::super::Inner;
use super::super::super::paged;
use super::super::qsa_batch::SharedGdnBatchTape;
use super::super::*;
use super::tree_cuda::{env_flag_default, submit_eager_draft_flush_metal};
use super::tree_metal::{
    bump_mutated_tree_gpu_sync_count, format_abort_gdn_failure_reason, merge_sparse_tree_topk,
    metal_tree_fixed_max_nodes, metal_tree_lookup_enabled, round_trip_fp8_e4m3fn_like_pool,
};
use super::{DFlash2ContextCache, DRAFT_VERIFY_ROWS, follow_history, ring_rows, seq_history_ref};
use crate::array::{DType, MxArray};
use crate::engine::backend::DsparkTreeGreedyResult;
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest,
    ScheduledSoloTreeVerifyResult,
};
use crate::engine::penalties::mask_suppressed_token;
use crate::models::qwen3_5::dflash2::DFlash2AppendRollback;
use crate::models::qwen3_5::verify_tree::cuda::{
    TreeLookupQuery, TreeLookupSource, finalize_tree_greedy_walk, prepare_tree_lookup,
};
use crate::models::qwen3_5::verify_tree::sampled::{
    SAMPLED_TREE_MAX_BATCH_ROWS, SAMPLED_TREE_MAX_CHILDREN, SampledChainRates, SampledVerifyTree,
    build_sampled_verify_tree_with_budget_and_rates, finalize_sampled_tree_walk_deferred,
    plan_sampled_tree_chances_with_rates, precompute_sampled_chain_rates,
    sampled_tree_params_supported, submit_sampled_tree_rows, submit_sampled_tree_rows_batched,
    submit_sampled_tree_rows_with_uniforms,
};
use crate::models::qwen3_5::verify_tree::{
    DraftLattice, GreedyTreePlan, LookupIndex, MAX_TREE_NODES, VerifyTree, plan_greedy_tree,
};
use crate::sampling::{SamplingConfig, is_greedy_temperature};
use crate::transformer::paged_kv_cache_adapter::SeqId;

/// Hard total-row ceiling enforced by `GdnVerifyTreeLanesParams` (`tree_ancestors[32]`).
const METAL_MULTI_LANE_TREE_MAX_TOTAL_ROWS: usize = 32;

#[inline]
fn push_unique_unevaluated<'a>(
    arr: &'a MxArray,
    out: &mut Vec<&'a MxArray>,
    seen: &mut HashSet<usize>,
) {
    let ptr = arr.as_raw_ptr() as usize;
    if seen.insert(ptr) && !arr.is_available() {
        out.push(arr);
    }
}

/// Per-lane zero-clone verify-tree ticket produced by [`Decoder::verify_lanes_tree_metal`].
pub struct MetalMultiLaneTreeLaneTicket {
    pub(super) base_history_len: usize,
    pub(super) row_start: usize,
    pub(super) tree_tokens: Vec<u32>,
    pub(super) hidden_x: MxArray,
    pub(super) ple_tapes: Vec<Option<PleVerifyTape>>,
    pub(super) gdn_tapes: Vec<Option<GdnVerifyTape>>,
    pub(super) qsa_tapes: Vec<Option<QsaVerifyTape>>,
    /// Wave-shared `[1, T_tot, H]` BF16 hidden tap buffers across all lanes
    /// (indexed by `row_start .. row_start + tree_tokens.len()`), enabling a
    /// single batched `Take` per tap layer across all non-contiguous lanes on
    /// commit instead of per-lane `Take` dispatches.
    pub(super) shared_wave_taps: Option<Arc<Vec<MxArray>>>,
    pub(super) gdn_in_place_mutated: bool,
}

impl MetalMultiLaneTreeLaneTicket {
    fn push_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>, seen: &mut HashSet<usize>) {
        push_unique_unevaluated(&self.hidden_x, out, seen);
        for tape in self.ple_tapes.iter().flatten() {
            if let Some(pre) = &tape.pre_conv {
                push_unique_unevaluated(pre, out, seen);
            }
            push_unique_unevaluated(&tape.conv_in, out, seen);
        }
        for tape in self.gdn_tapes.iter().flatten() {
            for arr in tape.arrays() {
                push_unique_unevaluated(arr, out, seen);
            }
        }
        for tape in self.qsa_tapes.iter().flatten() {
            for arr in &tape.pre_index_tail {
                push_unique_unevaluated(arr, out, seen);
            }
            push_unique_unevaluated(&tape.ik_rows, out, seen);
        }
        if let Some(wave_taps) = &self.shared_wave_taps {
            for arr in wave_taps.iter() {
                push_unique_unevaluated(arr, out, seen);
            }
        }
    }
}

/// Input/output bundle for one lane participating in [`Decoder::verify_lanes_tree_metal`].
pub struct MetalMultiLaneTreeLane<'a> {
    pub seq: SeqId,
    pub tree: &'a VerifyTree,
    pub state: DecoderState,
    pub ticket: Option<MetalMultiLaneTreeLaneTicket>,
    pub gdn_in_place_mutated: bool,
    /// `true` when the preceding cycle's DecodeAhead inductively proved
    /// `adapter.request_tokens() == state.history` so verify can run an O(1)
    /// length + tail check instead of a full-history `memcmp`.
    pub frontier_verified: bool,
}

/// Open uncommitted per-lane entry inside [`PendingScheduledMultiLaneTreeMetal`].
pub(in super::super::super) struct PendingMetalMultiLaneTreeLane {
    pub(super) seq_id: SeqId,
    pub(super) anchor_pos: usize,
    pub(super) tree_len: usize,
    pub(super) ticket: MetalMultiLaneTreeLaneTicket,
    /// `true` when the preceding cycle's DecodeAhead inductively proved
    /// `lane.context.token_history() == history[..anchor_pos]`.
    pub(super) context_history_verified: bool,
}

/// Open uncommitted scheduled multi-lane Metal VerifyTree wave stored on [`super::DraftSlot`].
pub(in super::super::super) struct PendingScheduledMultiLaneTreeMetal {
    pub(in super::super::super) wave_lanes: usize,
    pub(in super::super::super) any_gdn_in_place_mutated: bool,
    pub(in super::super::super) gdn_gpu_completed: bool,
    pub(in super::super::super) start_fault_epoch: u64,
    pub(in super::super::super) lanes: HashMap<SeqId, PendingMetalMultiLaneTreeLane>,
}

impl PendingScheduledMultiLaneTreeMetal {
    pub(super) fn seq_ids(&self) -> Vec<SeqId> {
        self.lanes.keys().copied().collect()
    }
}

/// Per-lane prefetched DFlash2 lattice entry inside [`MetalMultiLaneDecodeAhead`].
pub(super) struct MetalMultiLaneDecodeAheadEntry {
    pub(super) anchor: u32,
    pub(super) committed: usize,
    pub(super) cands: MxArray,
    pub(super) scores: MxArray,
    /// Cache-salt domain bound to `lookup_index` when this entry was committed.
    pub(super) cache_salt: u64,
    /// Exact `lookup_index.total_len()` immediately after commit appended
    /// `emitted_tokens` (`None` when lookup was disabled or empty).
    pub(super) lookup_synced_len: Option<usize>,
    /// Number of newly appended tokens to verify in O(1) at the tail of
    /// `req.token_history` before skipping full-history SAM `memcmp`.
    pub(super) lookup_tail_len: usize,
    /// `true` when commit inductively preserved `adapter.request_tokens() == history`.
    pub(super) frontier_verified: bool,
    /// `true` when eager append inductively preserved
    /// `lane.context.token_history() == history[..committed]`.
    pub(super) context_history_verified: bool,
}

/// Speculative next-cycle batched 5-layer DFlash2 transition lattices kicked
/// asynchronously alongside `[target_refs, pool_writes, non_eager_taps,
/// draft_ctx]` in ONE merged Metal CB at the end of
/// `commit_scheduled_multi_lane_verify_tree_metal_with_continue`.
pub(in super::super::super) struct MetalMultiLaneDecodeAhead {
    pub(super) draft_slots: usize,
    /// Host build + async-submit time of `propose_tree_lattice_arrays_batched`
    /// paid inside `commit_scheduled_multi_lane_verify_tree_metal_with_continue`,
    /// added to post-emit wait on consumption so `WaveCostModel::observe_propose`
    /// observes the true effective propose overhead without distortion. Refunded
    /// back to `live.record_multi_tree_commit` on `Drop` if ever discarded unused.
    pub(super) build_elapsed: Duration,
    pub(super) live: Arc<super::super::super::live::Live>,
    pub(super) consumed: bool,
    pub(super) entries: HashMap<SeqId, MetalMultiLaneDecodeAheadEntry>,
}

impl Drop for MetalMultiLaneDecodeAhead {
    fn drop(&mut self) {
        if !self.consumed && !self.build_elapsed.is_zero() {
            self.live
                .record_multi_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
        }
    }
}

/// Ensures GPU wait time captured on `confirm_pending_tree_commit_active_stream`
/// is always attributed — either into `propose_ms` when `MetalMultiLaneDecodeAhead`
/// is actually consumed in `record_multi_tree_verify`, or back to
/// `live.record_tree_commit_wait` on early exit / cache miss / quarantine.
struct UnattributedTreeCommitWaitGuard {
    live: Arc<super::super::super::live::Live>,
    wait: Duration,
}

impl UnattributedTreeCommitWaitGuard {
    fn take(&mut self) -> Duration {
        std::mem::take(&mut self.wait)
    }
}

impl Drop for UnattributedTreeCommitWaitGuard {
    fn drop(&mut self) {
        if !self.wait.is_zero() {
            self.live.record_tree_commit_wait(self.wait);
        }
    }
}

/// Direct-Metal multi-lane verify-tree flush schedule: ALWAYS submits at Layer 0
/// (launching GPU compute in ~0.15 ms while CPU encodes L1..L3) and uses clean
/// 12-layer QSA wave boundaries (`0 | 3 | 15 | 27` for `layers >= 32`, matching
/// solo's `verify_tree_solo_metal_should_submit`) so waves stay under MLX's
/// 153-dispatch ops CB cap with zero 1-dispatch orphan finalize CBs.
#[inline]
const fn verify_lanes_tree_direct_metal_should_submit(layer_idx: usize, num_layers: usize) -> bool {
    if layer_idx == 0 {
        return true;
    }
    if num_layers >= 32 {
        matches!(layer_idx, 3 | 15 | 27)
    } else if num_layers > 8 {
        layer_idx == 3 || layer_idx == num_layers / 2
    } else {
        layer_idx == 3
    }
}

impl MetalMultiLaneDecodeAhead {
    pub(super) fn remove_seq(&mut self, seq: SeqId) {
        self.entries.remove(&seq);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn bytes_held(&self) -> u64 {
        self.entries.values().fold(0u64, |acc, entry| {
            acc.saturating_add(entry.cands.nbytes() as u64)
                .saturating_add(entry.scores.nbytes() as u64)
        })
    }
}

/// Layer-invariant zero buffers hoisted once per multi-lane Metal GDN verify-tree wave.
struct HoistedMultiLaneGdnTreeState {
    zero_prev_buffers: Option<(MxArray, MxArray, MxArray, MxArray, MxArray)>,
    zero_state: Option<MxArray>,
    zero_conv: Option<MxArray>,
}

impl HoistedMultiLaneGdnTreeState {
    fn new() -> Self {
        Self {
            zero_prev_buffers: None,
            zero_state: None,
            zero_conv: None,
        }
    }

    fn zero_prev(
        &mut self,
        width: i64,
        kh: i64,
        kd: i64,
        nh: i64,
        vd: i64,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, MxArray)> {
        if let Some((qkv, k, v, g, beta)) = &self.zero_prev_buffers {
            return Ok((qkv.clone(), k.clone(), v.clone(), g.clone(), beta.clone()));
        }
        let bufs = (
            MxArray::zeros(&[1, width], Some(DType::BFloat16))?,
            MxArray::zeros(&[1, kh, kd], Some(DType::BFloat16))?,
            MxArray::zeros(&[1, nh, vd], Some(DType::BFloat16))?,
            MxArray::zeros(&[1, nh], Some(DType::Float32))?,
            MxArray::zeros(&[1, nh], Some(DType::Float32))?,
        );
        self.zero_prev_buffers = Some((
            bufs.0.clone(),
            bufs.1.clone(),
            bufs.2.clone(),
            bufs.3.clone(),
            bufs.4.clone(),
        ));
        Ok(bufs)
    }

    fn zero_state(&mut self, nh: i64, vd: i64, kd: i64) -> Result<MxArray> {
        if let Some(arr) = &self.zero_state {
            return Ok(arr.clone());
        }
        let arr = MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?;
        self.zero_state = Some(arr.clone());
        Ok(arr)
    }

    fn zero_conv(&mut self, hist_len: i64, width: i64) -> Result<MxArray> {
        if let Some(arr) = &self.zero_conv {
            return Ok(arr.clone());
        }
        let arr = MxArray::zeros(&[1, hist_len, width], Some(DType::BFloat16))?;
        self.zero_conv = Some(arr.clone());
        Ok(arr)
    }
}

/// Per-lane unique newly completed indexer blocks in Regime 3.
struct HoistedMultiLaneRegime3LaneMeta {
    k_new_l: usize,
    block_positions: Vec<[i64; 3]>,
    block_start_pos_i32: Option<MxArray>,
    block_base_pos: i32,
    gather_idx_arr: MxArray,
}

/// Lazily populated Regime 3 fallback arrays (never built on the fused Metal hot path).
struct HoistedMultiLaneRegime3Fallback {
    valid_new_bool: MxArray,
    neg_one_f32: MxArray,
    bmasks_per_e: Vec<MxArray>,
}

/// Layer-invariant multi-lane Regime 3 metadata hoisted once per wave across all QSA layers.
struct HoistedMultiLaneRegime3Meta {
    lane_metas: Vec<Option<HoistedMultiLaneRegime3LaneMeta>>,
    row_new_uid_arr: MxArray,
    row_new_valid_i32_arr: MxArray,
    init_anc_arr: MxArray,
    bmasks_flat_arr: MxArray,
    bmasks_per_e_vals: Vec<Vec<u32>>,
    fallback_cache: Option<HoistedMultiLaneRegime3Fallback>,
}

impl HoistedMultiLaneRegime3Meta {
    fn fallback_arrays(&mut self, total_rows: usize) -> Result<&HoistedMultiLaneRegime3Fallback> {
        if self.fallback_cache.is_none() {
            let zero_i32 = MxArray::from_int32(&[0], &[1])?;
            let valid_new_bool = self.row_new_valid_i32_arr.not_equal(&zero_i32)?;
            let neg_one_f32 = MxArray::from_float32(&[-1.0], &[1])?;
            let bmasks_per_e: Vec<MxArray> = self
                .bmasks_per_e_vals
                .iter()
                .map(|m| MxArray::from_uint32(m, &[total_rows as i64]))
                .collect::<Result<Vec<_>>>()?;
            self.fallback_cache = Some(HoistedMultiLaneRegime3Fallback {
                valid_new_bool,
                neg_one_f32,
                bmasks_per_e,
            });
        }
        self.fallback_cache.as_ref().ok_or_else(|| {
            Error::from_reason("Qwen4 multi-lane tree QSA failed to build Regime 3 fallback")
        })
    }
}

/// Layer-invariant multi-lane QSA tree metadata hoisted once per wave outside the 40/48-layer loop.
struct HoistedMultiLaneQsaTreeState {
    ratio: usize,
    topk: usize,
    any_sparse: bool,
    max_pre_index_blocks: usize,
    lane_pre_index_blocks: Vec<usize>,
    lane_tail_lens: Vec<usize>,
    lane_any_sparse: Vec<bool>,
    dense_mode_arr: MxArray,
    dummy_selected_blocks: Option<MxArray>,
    pre_nb_arr: Option<MxArray>,
    regime3: Option<HoistedMultiLaneRegime3Meta>,
}

impl HoistedMultiLaneQsaTreeState {
    fn build(
        c: &Config,
        lanes: &[MetalMultiLaneTreeLane<'_>],
        row_offsets: &[i32],
        total_rows: usize,
    ) -> Result<Self> {
        let ratio = c.indexer_compress_ratio;
        if ratio == 0 || ratio > 16 || c.indexer_budget < ratio {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal multi-lane tree QSA unsupported indexer config: ratio={ratio} budget={}",
                c.indexer_budget
            )));
        }
        let topk = c.indexer_budget / ratio;
        let num_lanes = lanes.len();

        let mut lane_pre_index_blocks = Vec::with_capacity(num_lanes);
        let mut lane_tail_lens = Vec::with_capacity(num_lanes);
        let mut lane_any_sparse = vec![false; num_lanes];
        let mut nb_per_row = Vec::with_capacity(total_rows);
        let mut dense_mode_vals = Vec::with_capacity(total_rows);
        let mut pre_nb_vals = Vec::with_capacity(total_rows);
        let mut any_sparse = false;
        let mut max_extra_sparse = 0usize;
        let mut max_pre_index_blocks = 0usize;

        for (l, lane) in lanes.iter().enumerate() {
            let base = lane.state.history.len();
            let pre_blocks = base / ratio;
            let tail_len = base % ratio;
            lane_pre_index_blocks.push(pre_blocks);
            lane_tail_lens.push(tail_len);
            for &depth_i32 in &lane.tree.depth {
                let depth = usize::try_from(depth_i32).map_err(|_| {
                    Error::from_reason(format!(
                        "Qwen4 Metal multi-lane tree invalid depth {depth_i32}"
                    ))
                })?;
                let nb = (base + depth + 1) / ratio;
                nb_per_row.push(nb);
                if nb > topk {
                    any_sparse = true;
                    lane_any_sparse[l] = true;
                    dense_mode_vals.push(0i32);
                    pre_nb_vals.push(pre_blocks as i32);
                    max_extra_sparse = max_extra_sparse.max(nb - pre_blocks);
                    max_pre_index_blocks = max_pre_index_blocks.max(pre_blocks);
                } else {
                    dense_mode_vals.push(1i32);
                    pre_nb_vals.push(0i32);
                }
            }
        }

        let dense_mode_arr = MxArray::from_int32(&dense_mode_vals, &[total_rows as i64])?;
        if !any_sparse {
            let dummy_selected_blocks =
                MxArray::zeros(&[total_rows as i64, 1], Some(DType::Int32))?;
            return Ok(Self {
                ratio,
                topk,
                any_sparse: false,
                max_pre_index_blocks: 0,
                lane_pre_index_blocks,
                lane_tail_lens,
                lane_any_sparse,
                dense_mode_arr,
                dummy_selected_blocks: Some(dummy_selected_blocks),
                pre_nb_arr: None,
                regime3: None,
            });
        }

        let pre_nb_arr = MxArray::from_int32(&pre_nb_vals, &[total_rows as i64])?;
        let regime3 = if max_extra_sparse == 0 {
            None
        } else {
            struct NewTreeBlock {
                sources: Vec<i32>,
                start_pos: usize,
            }
            let max_extra = max_extra_sparse;
            let mut row_new_uid = vec![0i32; total_rows * max_extra];
            let mut row_new_valid = vec![0i32; total_rows * max_extra];
            let mut bmasks_per_e_vals: Vec<Vec<u32>> = vec![vec![0u32; total_rows]; max_extra];
            let mut bmasks_row_major = vec![0u32; total_rows * max_extra];
            let mut init_anc_vals = Vec::with_capacity(total_rows);
            let mut lane_metas: Vec<Option<HoistedMultiLaneRegime3LaneMeta>> =
                Vec::with_capacity(num_lanes);
            let mut global_uid_offset = 0usize;

            for (l, lane) in lanes.iter().enumerate() {
                let row_start = row_offsets[l] as usize;
                let t_l = lane.tree.len();
                let pre_blocks = lane_pre_index_blocks[l];
                let tail_len = lane_tail_lens[l];
                let rope_delta = lane.state.rope_delta;
                let pre_tail_bits: u32 = if tail_len == 0 {
                    0
                } else {
                    ((1u32 << tail_len) - 1) << 16
                };
                let mut lane_unique_blocks: Vec<NewTreeBlock> = Vec::new();

                for j in 0..t_l {
                    let grow = row_start + j;
                    if nb_per_row[grow] <= topk {
                        init_anc_vals.push(lane.tree.ancestors_mask[j]);
                        continue;
                    }
                    init_anc_vals
                        .push(0x8000_0000u32 | pre_tail_bits | lane.tree.ancestors_mask[j]);
                    let extra_j = nb_per_row[grow] - pre_blocks;
                    if extra_j == 0 {
                        continue;
                    }
                    let depth_j = lane.tree.depth[j] as usize;
                    let mut path_j = Vec::with_capacity(depth_j + 1);
                    let mut cur = j as i32;
                    while cur >= 0 {
                        path_j.push(cur as usize);
                        cur = lane.tree.parent[cur as usize];
                    }
                    path_j.reverse();
                    if path_j.len() != depth_j + 1 {
                        return Err(Error::from_reason(format!(
                            "Qwen4 Metal multi-lane tree path len {} != depth+1 {}",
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
                        let start_pos = (pre_blocks + e) * ratio;
                        let local_uid = if let Some(pos) = lane_unique_blocks
                            .iter()
                            .position(|b| b.start_pos == start_pos && b.sources == sources)
                        {
                            pos
                        } else {
                            let id_new = lane_unique_blocks.len();
                            lane_unique_blocks.push(NewTreeBlock { sources, start_pos });
                            id_new
                        };
                        let uid = global_uid_offset + local_uid;
                        row_new_uid[grow * max_extra + e] = uid as i32;
                        row_new_valid[grow * max_extra + e] = 1i32;
                        bmasks_per_e_vals[e][grow] = bmask;
                        bmasks_row_major[grow * max_extra + e] = bmask;
                    }
                }

                let k_new_l = lane_unique_blocks.len();
                if k_new_l == 0 {
                    lane_metas.push(None);
                } else {
                    let mut gather_idx = Vec::with_capacity(k_new_l * ratio);
                    let mut block_positions = Vec::with_capacity(k_new_l);
                    let mut pos_1d = Vec::with_capacity(k_new_l);
                    for blk in &lane_unique_blocks {
                        gather_idx.extend_from_slice(&blk.sources);
                        let rope_pos = i64::try_from(blk.start_pos)
                            .ok()
                            .and_then(|p| p.checked_add(rope_delta))
                            .ok_or_else(|| {
                                Error::from_reason(format!(
                                    "Qwen4 Metal multi-lane tree Regime 3 rope_pos overflow: start_pos={} rope_delta={rope_delta}",
                                    blk.start_pos
                                ))
                            })?;
                        block_positions.push([rope_pos; 3]);
                        pos_1d.push(i32::try_from(rope_pos).map_err(|_| {
                            Error::from_reason(format!(
                                "Qwen4 Metal multi-lane tree Regime 3 pos_1d overflow: start_pos={} rope_delta={rope_delta}",
                                blk.start_pos
                            ))
                        })?);
                    }
                    let (block_start_pos_i32, block_base_pos) = if c.rope_dims() > 0 {
                        let p0 = pos_1d[0];
                        let stride = i32::try_from(ratio).ok();
                        let contiguous = stride.is_some_and(|st| {
                            pos_1d.iter().enumerate().all(|(b, &p)| {
                                i32::try_from(b)
                                    .ok()
                                    .and_then(|bi| bi.checked_mul(st))
                                    .and_then(|off| p0.checked_add(off))
                                    == Some(p)
                            })
                        });
                        if contiguous {
                            (None, p0)
                        } else {
                            (Some(MxArray::from_int32(&pos_1d, &[k_new_l as i64])?), 0)
                        }
                    } else {
                        (None, 0)
                    };
                    lane_metas.push(Some(HoistedMultiLaneRegime3LaneMeta {
                        k_new_l,
                        block_positions,
                        block_start_pos_i32,
                        block_base_pos,
                        gather_idx_arr: MxArray::from_int32(
                            &gather_idx,
                            &[(k_new_l * ratio) as i64],
                        )?,
                    }));
                    global_uid_offset += k_new_l;
                }
            }

            Some(HoistedMultiLaneRegime3Meta {
                lane_metas,
                row_new_uid_arr: MxArray::from_int32(
                    &row_new_uid,
                    &[total_rows as i64, max_extra as i64],
                )?,
                row_new_valid_i32_arr: MxArray::from_int32(
                    &row_new_valid,
                    &[total_rows as i64, max_extra as i64],
                )?,
                init_anc_arr: MxArray::from_uint32(&init_anc_vals, &[total_rows as i64])?,
                bmasks_flat_arr: MxArray::from_uint32(
                    &bmasks_row_major,
                    &[total_rows as i64, max_extra as i64],
                )?,
                bmasks_per_e_vals,
                fallback_cache: None,
            })
        };

        Ok(Self {
            ratio,
            topk,
            any_sparse: true,
            max_pre_index_blocks,
            lane_pre_index_blocks,
            lane_tail_lens,
            lane_any_sparse,
            dense_mode_arr,
            dummy_selected_blocks: None,
            pre_nb_arr: Some(pre_nb_arr),
            regime3,
        })
    }
}

/// Output returned by the caller's lazy logits consumer in [`Decoder::verify_lanes_tree_metal`].
pub(super) struct MultiLaneConsumerOutput<P> {
    eval_arrays: Vec<MxArray>,
    eval_ctx: &'static str,
    payload: P,
}

fn collect_multi_lane_direct_flush_list<'a>(
    x: &'a MxArray,
    pool_writes: &'a [MxArray],
    lanes: &'a [MetalMultiLaneTreeLane<'_>],
    planes: &'a [MxArray],
    eval_arrays: &'a [MxArray],
) -> Vec<&'a MxArray> {
    let cap = 2 + pool_writes.len() + lanes.len() * 64 + planes.len() + eval_arrays.len();
    let mut flush_list: Vec<&'a MxArray> = Vec::with_capacity(cap);
    let mut seen: HashSet<usize> = HashSet::with_capacity(cap);
    for a in eval_arrays {
        seen.insert(a.as_raw_ptr() as usize);
    }
    if seen.insert(x.as_raw_ptr() as usize) {
        flush_list.push(x);
    }
    for a in pool_writes {
        if seen.insert(a.as_raw_ptr() as usize) {
            flush_list.push(a);
        }
    }
    for lane in lanes {
        for a in lane.state.caches.iter().flat_map(LayerCache::arrays) {
            push_unique_unevaluated(a, &mut flush_list, &mut seen);
        }
        if let Some(ticket) = lane.ticket.as_ref() {
            ticket.push_eval_arrays(&mut flush_list, &mut seen);
        }
    }
    for p in planes {
        push_unique_unevaluated(p, &mut flush_list, &mut seen);
    }
    // Place consumer outputs unconditionally LAST so MLX LIFO co-scheduling
    // runs the forward + lm_head + sampler inside the same final CB.
    let mut tail_seen: HashSet<usize> = HashSet::with_capacity(eval_arrays.len());
    for a in eval_arrays {
        if tail_seen.insert(a.as_raw_ptr() as usize) {
            flush_list.push(a);
        }
    }
    flush_list
}

fn collect_multi_lane_fallback_eval_list<'a>(
    eval_arrays: &'a [MxArray],
    x: &'a MxArray,
    lanes: &'a [MetalMultiLaneTreeLane<'_>],
    planes: &'a [MxArray],
) -> Vec<&'a MxArray> {
    let cap = 2 + eval_arrays.len() + lanes.len() * 64 + planes.len();
    let mut completed: Vec<&'a MxArray> = Vec::with_capacity(cap);
    let mut seen: HashSet<usize> = HashSet::with_capacity(cap);
    for a in eval_arrays {
        if seen.insert(a.as_raw_ptr() as usize) {
            completed.push(a);
        }
    }
    if seen.insert(x.as_raw_ptr() as usize) {
        completed.push(x);
    }
    for lane in lanes {
        for a in lane.state.caches.iter().flat_map(LayerCache::arrays) {
            push_unique_unevaluated(a, &mut completed, &mut seen);
        }
        if let Some(ticket) = lane.ticket.as_ref() {
            ticket.push_eval_arrays(&mut completed, &mut seen);
        }
    }
    for p in planes {
        push_unique_unevaluated(p, &mut completed, &mut seen);
    }
    completed
}

fn clear_state_gdn_caches(state: &mut DecoderState) {
    for cache in &mut state.caches {
        cache.recurrent = None;
        cache.conv = None;
        cache.conv_origin = None;
    }
    state.metal_pending_gdn.fill(None);
    state.cuda_pending_gdn.fill(None);
}

impl Decoder {
    /// Check that every parked/extracted lane's live GDN caches have BF16 conv
    /// history and F32 recurrent state (required by `gdn_verify_tree_deferred_lanes`).
    fn lane_gdn_cache_dtypes_metal_ok(&self, caches: &[LayerCache]) -> bool {
        for (i, cache) in caches.iter().enumerate() {
            if !self.config.linear(i) {
                continue;
            }
            let conv_ok = cache
                .conv
                .as_ref()
                .is_none_or(|a| a.dtype().is_ok_and(|dt| dt == DType::BFloat16));
            let recurrent_ok = cache
                .recurrent
                .as_ref()
                .is_none_or(|a| a.dtype().is_ok_and(|dt| dt == DType::Float32));
            if !conv_ok || !recurrent_ok {
                return false;
            }
        }
        true
    }

    /// Execute one concatenated multi-lane (`L in 1..=4`, `T_tot <= 32`,
    /// per-lane `T_l in 1..=16`) Metal verify-tree forward pass with a fused
    /// final-CB logits `consumer`.
    ///
    /// On error after any lane donated its GDN recurrent state in-place, clears
    /// GDN caches and quarantines ONLY the mutated lanes before synchronizing
    /// and rolling back `record_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_lanes_tree_metal_with_ple<F, P>(
        &mut self,
        lanes: &mut [MetalMultiLaneTreeLane<'_>],
        greedy_argmax: bool,
        capture_taps: bool,
        consumer: F,
        prestarted_ple: Option<ple::PendingPleBatch>,
    ) -> Result<(P, u64)>
    where
        F: FnOnce(&MxArray) -> Result<MultiLaneConsumerOutput<P>>,
    {
        let num_lanes = lanes.len();
        if !(1..=super::super::LANE_ROWS).contains(&num_lanes) {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal multi-lane verify tree lane count {num_lanes} outside 1..={}",
                super::super::LANE_ROWS
            )));
        }
        if self.yarn.is_some() {
            return Err(Error::from_reason(
                "Qwen4 Metal multi-lane verify tree does not support YaRN",
            ));
        }
        if self.config.linear_conv_kernel_dim != 4 {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal multi-lane verify tree requires linear_conv_kernel_dim == 4 (got {})",
                self.config.linear_conv_kernel_dim
            )));
        }
        let mut total_rows = 0usize;
        for lane in lanes.iter() {
            let t_l = lane.tree.len();
            if !(1..=MAX_TREE_NODES).contains(&t_l) {
                return Err(Error::from_reason(format!(
                    "Qwen4 Metal multi-lane verify tree seq {} width {t_l} outside 1..={MAX_TREE_NODES}",
                    lane.seq
                )));
            }
            if !lane.state.positions.is_empty() {
                return Err(Error::from_reason(format!(
                    "Qwen4 Metal multi-lane verify tree seq {} has active 3D MRoPE positions",
                    lane.seq
                )));
            }
            let base = lane.state.history.len();
            if base + t_l > self.context_window {
                return Err(Error::from_reason(format!(
                    "Qwen4 Metal multi-lane verify tree seq {} exceeds context window",
                    lane.seq
                )));
            }
            if lane
                .tree
                .tokens
                .iter()
                .any(|&tok| tok as usize >= self.config.vocab_size)
            {
                return Err(Error::from_reason(format!(
                    "Qwen4 Metal multi-lane verify tree seq {} token exceeds vocabulary",
                    lane.seq
                )));
            }
            self.check_tree_commit_failed(lane.seq)?;
            total_rows += t_l;
        }
        if !(1..=METAL_MULTI_LANE_TREE_MAX_TOTAL_ROWS).contains(&total_rows) {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal multi-lane verify tree total_rows={total_rows} outside 1..={METAL_MULTI_LANE_TREE_MAX_TOTAL_ROWS}"
            )));
        }

        if self.has_pending_tree_commit()
            && let Err(err) = self.eval_and_quarantine_pending_tree_commit(
                lanes[0].seq,
                "qwen4::decoder::verify_lanes_tree_entry",
            )
        {
            for lane in lanes.iter() {
                self.check_tree_commit_failed(lane.seq)?;
            }
            let _ = err;
        }

        self.rotary_tables.get_mut().clear();
        let started = Instant::now();
        self.verification = Some(Vec::new());
        if self.verify_routes_on_device() {
            self.device_routes = DeviceRouteMode::DirectIdentity;
        }
        self.index_planes = Some(Vec::new());
        let prev_pass = std::mem::replace(&mut self.decode_pass, true);
        let mut recorded_lanes: Vec<(SeqId, usize)> = Vec::with_capacity(num_lanes);
        let start_fault_epoch = self.paged.as_ref().map_or(
            0,
            crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::gpu_sync_fault_epoch,
        );

        let result = (|| -> Result<P> {
            // Start offloaded async PLE BEFORE headroom check, KV record_tokens,
            // and embedding lookup if caller did not already prestart it.
            let pending_ple = match prestarted_ple {
                Some(pending) => Some(pending),
                None => {
                    let ple_refs: Vec<(&[u32], &[u32], &[i32])> = lanes
                        .iter()
                        .map(|l| {
                            (
                                l.state.history.as_slice(),
                                l.tree.tokens.as_slice(),
                                l.tree.parent.as_slice(),
                            )
                        })
                        .collect();
                    self.begin_async_ple_tree_lanes(&ple_refs)?
                }
            };
            self.check_verify_forward_headroom()?;
            {
                let adapter = self.paged.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 Metal multi-lane verify tree has no paged cache")
                })?;
                for lane in lanes.iter() {
                    adapter
                        .activate_request(lane.seq)
                        .map_err(Error::from_reason)?;
                    let req_tokens = adapter.request_tokens();
                    let hist = lane.state.history.as_slice();
                    let frontier_ok = if lane.frontier_verified {
                        let n = hist.len();
                        let tail = n.min(8);
                        req_tokens.len() == n && req_tokens[n - tail..] == hist[n - tail..]
                    } else {
                        req_tokens == hist
                    };
                    if !frontier_ok {
                        return Err(Error::from_reason(format!(
                            "Qwen4 Metal multi-lane verify tree frontier mismatch for seq {}",
                            lane.seq
                        )));
                    }
                    adapter
                        .record_tokens(&lane.tree.tokens)
                        .map_err(Error::from_reason)?;
                    recorded_lanes.push((lane.seq, lane.tree.len()));
                }
            }
            self.verify_lanes_tree_metal_pass(
                lanes,
                total_rows,
                greedy_argmax,
                capture_taps,
                consumer,
                pending_ple,
            )
        })();

        self.decode_pass = prev_pass;
        self.verification = None;
        self.device_routes = DeviceRouteMode::Off;
        self.index_planes = None;
        self.rotary_tables.get_mut().clear();

        match result {
            Ok(payload) => {
                self.observe_pass(total_rows, started.elapsed());
                Ok((payload, start_fault_epoch))
            }
            Err(err) => {
                for lane in lanes.iter_mut() {
                    if lane.gdn_in_place_mutated {
                        clear_state_gdn_caches(&mut lane.state);
                        self.mark_tree_commit_failed(
                            lane.seq,
                            format!(
                                "verify_lanes_tree_metal failed after in-place GDN mutation: {}",
                                err.reason
                            ),
                        );
                    }
                }
                crate::array::synchronize();
                if let Some(adapter) = &mut self.paged {
                    adapter.discard_pending_pool_writes();
                    for &(seq, t_l) in &recorded_lanes {
                        if adapter.activate_request(seq).is_ok() {
                            let _ = adapter.rollback_last_tokens(t_l as u32);
                        }
                    }
                }
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_lanes_tree_metal_pass<F, P>(
        &mut self,
        lanes: &mut [MetalMultiLaneTreeLane<'_>],
        total_rows: usize,
        greedy_argmax: bool,
        capture_taps: bool,
        consumer: F,
        mut pending_ple: Option<ple::PendingPleBatch>,
    ) -> Result<P>
    where
        F: FnOnce(&MxArray) -> Result<MultiLaneConsumerOutput<P>>,
    {
        let layers = self.config.num_hidden_layers;
        let hidden_size = self.config.hidden_size;
        let hc_count = self.config.hc_count;
        let num_lanes = lanes.len();
        let kc = self.config.linear_conv_kernel_dim;

        // 1. Prefetch token embeddings; offloaded async PLE was already started
        //    before KV setup (and pinned PLE defers to Layer 1 so Layer 0
        //    submits to GPU immediately).
        let emb_key = self.embed_key();
        let mut all_emb_rows: Vec<usize> = Vec::with_capacity(total_rows);
        for lane in lanes.iter() {
            all_emb_rows.extend(lane.tree.tokens.iter().map(|&tok| tok as usize));
        }
        if !self.weights.skips_row_prefetch(&emb_key) {
            self.weights.prefetch_table_rows(&emb_key, &all_emb_rows)?;
        }
        if pending_ple.is_none() {
            let ple_refs: Vec<(&[u32], &[u32], &[i32])> = lanes
                .iter()
                .map(|l| {
                    (
                        l.state.history.as_slice(),
                        l.tree.tokens.as_slice(),
                        l.tree.parent.as_slice(),
                    )
                })
                .collect();
            self.prefetch_tree_ple_rows_lanes(&ple_refs)?;
        }

        let emb = self
            .weights
            .lookup_rows(&emb_key, &all_emb_rows)?
            .reshape(&[1, total_rows as i64, hidden_size as i64])?;
        let mut x = MxArray::tile(&emb, &[1, 1, hc_count as i32])?;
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
        let mut wave_tap_buffers: Vec<Option<MxArray>> = vec![None; tap_layers.len()];

        // 2. Build ONLY Layer-0 GDN metadata before Layer 0 submits to GPU;
        //    defer `lane_parent_i32` (PLE) to the first `has_ple` layer (i == 1)
        //    and ALL QSA metadata + `HoistedMultiLaneQsaTreeState` to the first
        //    `!self.config.linear(i)` layer (i == 3) so host setup overlaps 100%
        //    with Layer 0 GPU compute!
        let mut row_offsets = Vec::with_capacity(num_lanes + 1);
        row_offsets.push(0i32);
        let mut gdn_ancestors_u16 = Vec::with_capacity(total_rows);
        let mut gdn_conv_taps_i8 = Vec::with_capacity(total_rows * kc);

        for (l, lane) in lanes.iter().enumerate() {
            let t_l = lane.tree.len();
            row_offsets.push(row_offsets[l] + t_l as i32);
            for j in 0..t_l {
                gdn_ancestors_u16.push(lane.tree.ancestors_mask[j] as u16);
                let taps4 = lane.tree.conv_taps[j];
                for &tap in taps4.iter().take(kc) {
                    gdn_conv_taps_i8.push(tap as i8);
                }
            }
        }

        struct DeferredMultiLaneQsaMeta {
            page_size: usize,
            block_tables: MxArray,
            tree_slot_mapping: MxArray,
            tree_positions: Vec<[i64; 3]>,
            tree_positions_i32: MxArray,
            row_to_lane: MxArray,
            query_ends: MxArray,
            tree_anchors: MxArray,
            tree_ancestors_u32: MxArray,
            max_active_tokens: usize,
            hoisted: HoistedMultiLaneQsaTreeState,
        }

        let mut gdn_hoisted = HoistedMultiLaneGdnTreeState::new();
        let mut lane_parent_i32: Option<Vec<MxArray>> = None;
        let mut deferred_qsa: Option<DeferredMultiLaneQsaMeta> = None;

        let mut ple_tapes: Vec<Vec<Option<PleVerifyTape>>> = (0..num_lanes)
            .map(|_| (0..layers).map(|_| None).collect())
            .collect();
        let mut gdn_tapes: Vec<Vec<Option<GdnVerifyTape>>> = (0..num_lanes)
            .map(|_| (0..layers).map(|_| None).collect())
            .collect();
        let mut qsa_tapes: Vec<Vec<Option<QsaVerifyTape>>> = (0..num_lanes)
            .map(|_| (0..layers).map(|_| None).collect())
            .collect();

        let direct_metal = self.weights.direct_identity_ready(layers)
            && crate::engine::persistence::compiled_forward_backend_available();
        let mut next_normed: Option<MxArray> = None;

        // 3. Single concatenated 40/48-layer forward pass across all lanes!
        for i in 0..layers {
            let has_ple = self.config.ple_layer_ids.contains(&(i + 1));
            let layer_x = if has_ple {
                let width = x.shape_at(2)?;
                let ple_emb = {
                    let ple_started = Instant::now();
                    let ple_emb = match self.finish_async_ple(&mut pending_ple, i, dtype)? {
                        Some(emb) => emb,
                        None => {
                            let ple_refs: Vec<(&[u32], &[u32], &[i32])> = lanes
                                .iter()
                                .map(|l| {
                                    (
                                        l.state.history.as_slice(),
                                        l.tree.tokens.as_slice(),
                                        l.tree.parent.as_slice(),
                                    )
                                })
                                .collect();
                            self.ple_embeddings_tree_lanes(&ple_refs, i, dtype)?
                        }
                    };
                    self.weights.live.record_tree_ple(ple_started.elapsed());
                    ple_emb
                };
                let (key, value) = self.ple_projections(&ple_emb, i)?;
                let parent_views = match lane_parent_i32.as_ref() {
                    Some(v) => v,
                    None => {
                        let mut views = Vec::with_capacity(num_lanes);
                        for lane in lanes.iter() {
                            views.push(MxArray::from_int32(
                                &lane.tree.parent,
                                &[lane.tree.len() as i64],
                            )?);
                        }
                        lane_parent_i32.insert(views)
                    }
                };
                let mut lane_outs: Vec<MxArray> = Vec::with_capacity(num_lanes);
                for l in 0..num_lanes {
                    let rs = i64::from(row_offsets[l]);
                    let re = i64::from(row_offsets[l + 1]);
                    let t_l = re - rs;
                    let x_l = x.slice_axis(1, rs, re)?;
                    let k_l = key.slice_axis(1, rs, re)?;
                    let v_l = value.slice_axis(1, rs, re)?;
                    let pre_conv = lanes[l].state.caches[i].ple_conv.clone();
                    let (out_l, conv_in_2d) = if let Some((fused_out, fused_conv_in)) = self
                        .ple_mix_tree_metal(
                            &x_l,
                            &k_l,
                            &v_l,
                            i,
                            pre_conv.as_ref(),
                            &parent_views[l],
                        )? {
                        (fused_out, fused_conv_in)
                    } else {
                        let (gated_value, conv_in) = self.ple_pre_conv(&x_l, &k_l, &v_l, i)?;
                        let convolved = self.ple_conv_stateless_tree(
                            &conv_in,
                            pre_conv.as_ref(),
                            &lanes[l].tree.parent,
                            i,
                        )?;
                        let out_l = x_l.add(&gated_value.add(&convolved)?)?;
                        (out_l, conv_in.reshape(&[t_l, width])?)
                    };
                    ple_tapes[l][i] = Some(PleVerifyTape {
                        pre_conv,
                        conv_in: conv_in_2d,
                    });
                    lane_outs.push(out_l);
                }
                if lane_outs.len() == 1 {
                    lane_outs.remove(0)
                } else {
                    MxArray::concatenate_many(lane_outs.iter().collect(), Some(1))?
                }
            } else {
                x.clone()
            };

            let (mixed, gate) = self.hyper_rows_attn(
                &layer_x,
                i,
                if has_ple { None } else { next_normed.as_ref() },
            )?;
            if !tap_layers.is_empty()
                && tap_mode == hidden_taps::TapMode::NextAttnMix
                && i > 0
                && let Some(slot) = tap_layers.iter().position(|&l| l + 1 == i)
            {
                wave_tap_buffers[slot] = Some(hidden_taps::to_bf16(&mixed)?);
            }

            let branch = if self.config.linear(i) {
                let projections = self.gdn_projections_for_layer(&mixed, i)?;
                let (out, lane_tapes) = self.gdn_verify_tree_lanes_metal_layer(
                    &projections,
                    lanes,
                    &row_offsets,
                    &gdn_ancestors_u16,
                    &gdn_conv_taps_i8,
                    &mut gdn_hoisted,
                    i,
                )?;
                for (l, tape) in lane_tapes.into_iter().enumerate() {
                    gdn_tapes[l][i] = Some(tape);
                }
                self.gdn_out_proj_rows(&out, i)?
            } else {
                let qsa_meta = match deferred_qsa.as_mut() {
                    Some(meta) => meta,
                    None => {
                        let mut qsa_ancestors_u32 = Vec::with_capacity(total_rows);
                        let mut row_to_lane_vals = Vec::with_capacity(total_rows);
                        let mut query_ends_vals = Vec::with_capacity(total_rows);
                        let mut tree_anchors_vals = Vec::with_capacity(total_rows);
                        let mut tree_positions: Vec<[i64; 3]> = Vec::with_capacity(total_rows);
                        let mut tree_positions_i32_vals = Vec::with_capacity(total_rows);
                        let mut max_active_tokens = 0usize;

                        for (l, lane) in lanes.iter().enumerate() {
                            let t_l = lane.tree.len();
                            let base = lane.state.history.len();
                            let base_i32 = i32::try_from(base).map_err(|_| {
                                Error::from_reason(format!(
                                    "Qwen4 Metal multi-lane tree anchor overflow at base={base}"
                                ))
                            })?;
                            let base_i64 = i64::try_from(base).map_err(|_| {
                                Error::from_reason(format!(
                                    "Qwen4 Metal multi-lane tree base overflow at base={base}"
                                ))
                            })?;
                            let rope_delta = lane.state.rope_delta;
                            max_active_tokens = max_active_tokens.max(base + t_l);
                            for j in 0..t_l {
                                qsa_ancestors_u32.push(lane.tree.ancestors_mask[j]);
                                row_to_lane_vals.push(l as i32);
                                query_ends_vals.push((base + j + 1) as i32);
                                tree_anchors_vals.push(base_i32);
                                let pos = base_i64
                                    .checked_add(i64::from(lane.tree.depth[j]))
                                    .and_then(|v| v.checked_add(rope_delta))
                                    .ok_or_else(|| {
                                        Error::from_reason(format!(
                                            "Qwen4 Metal multi-lane tree position overflow at seq {} base={base} depth={} rope_delta={rope_delta}",
                                            lane.seq, lane.tree.depth[j]
                                        ))
                                    })?;
                                tree_positions.push([pos; 3]);
                                tree_positions_i32_vals.push(i32::try_from(pos).map_err(|_| {
                                    Error::from_reason(format!(
                                        "Qwen4 Metal multi-lane tree position i32 overflow at seq {} pos={pos}",
                                        lane.seq
                                    ))
                                })?);
                            }
                        }

                        let (page_size, block_tables, tree_slot_mapping) = {
                            let adapter = self.paged.as_ref().ok_or_else(|| {
                                Error::from_reason(
                                    "Qwen4 Metal multi-lane verify tree has no paged cache",
                                )
                            })?;
                            let page_size = adapter.block_size() as usize;
                            let mut lane_tables: Vec<(&mlx_paged_attn::SequenceBlockTable, usize)> =
                                Vec::with_capacity(num_lanes);
                            let mut slot_vals = Vec::with_capacity(total_rows);
                            for lane in lanes.iter() {
                                let base = lane.state.history.len();
                                let t_l = lane.tree.len();
                                let table = adapter.block_table_for(lane.seq).ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "Qwen4 Metal multi-lane verify tree missing block table for seq {}",
                                        lane.seq
                                    ))
                                })?;
                                lane_tables.push((table, base + t_l));
                                for j in 0..t_l {
                                    let slot = table
                                        .absolute_slot_index((base + j) as u32)
                                        .ok_or_else(|| {
                                            Error::from_reason(format!(
                                                "Qwen4 Metal multi-lane verify tree missing slot {} for seq {}",
                                                base + j,
                                                lane.seq
                                            ))
                                        })?;
                                    slot_vals.push(slot);
                                }
                            }
                            let bt = self
                                .gather_block_cache
                                .borrow_mut()
                                .get_or_build_batch(&lane_tables, page_size)?;
                            let slot_mapping =
                                MxArray::from_int64(&slot_vals, &[total_rows as i64])?;
                            (page_size, bt, slot_mapping)
                        };

                        let tree_positions_i32 =
                            MxArray::from_int32(&tree_positions_i32_vals, &[total_rows as i64])?;
                        let row_to_lane =
                            MxArray::from_int32(&row_to_lane_vals, &[total_rows as i64])?;
                        let query_ends =
                            MxArray::from_int32(&query_ends_vals, &[total_rows as i64])?;
                        let tree_anchors =
                            MxArray::from_int32(&tree_anchors_vals, &[total_rows as i64])?;
                        let tree_ancestors_u32 =
                            MxArray::from_uint32(&qsa_ancestors_u32, &[total_rows as i64])?;
                        let hoisted = HoistedMultiLaneQsaTreeState::build(
                            &self.config,
                            lanes,
                            &row_offsets,
                            total_rows,
                        )?;
                        deferred_qsa.insert(DeferredMultiLaneQsaMeta {
                            page_size,
                            block_tables,
                            tree_slot_mapping,
                            tree_positions,
                            tree_positions_i32,
                            row_to_lane,
                            query_ends,
                            tree_anchors,
                            tree_ancestors_u32,
                            max_active_tokens,
                            hoisted,
                        })
                    }
                };
                let need_indexer_q = qsa_meta.hoisted.any_sparse;
                let projections =
                    self.attention_projections_with_indexer_q(&mixed, i, need_indexer_q)?;
                let (out, lane_tapes) = self.qsa_verify_tree_lanes_metal_layer(
                    lanes,
                    &row_offsets,
                    total_rows,
                    dtype,
                    &projections,
                    &qsa_meta.tree_positions,
                    &qsa_meta.tree_positions_i32,
                    &qsa_meta.tree_slot_mapping,
                    &qsa_meta.block_tables,
                    &qsa_meta.row_to_lane,
                    &qsa_meta.query_ends,
                    &qsa_meta.tree_ancestors_u32,
                    &qsa_meta.tree_anchors,
                    qsa_meta.page_size,
                    qsa_meta.max_active_tokens,
                    &mut qsa_meta.hoisted,
                    i,
                )?;
                for (l, tape) in lane_tapes.into_iter().enumerate() {
                    qsa_tapes[l][i] = Some(tape);
                }
                self.qsa_out_proj_rows(&out, i)?
            };

            let gate = gate.ok_or_else(|| {
                Error::from_reason("Qwen4 multi-lane tree attention missing injection gate")
            })?;
            let (after_attn, mlp_normed) =
                self.inject_for_mlp(&layer_x, &branch, &gate, i, true)?;
            let (mixed_mlp, mlp_gate) = self.hyper_rows_mlp(&after_attn, i, mlp_normed.as_ref())?;
            let mlp_branch = self.moe_rows(&mixed_mlp, i)?;
            let mlp_gate = mlp_gate.ok_or_else(|| {
                Error::from_reason("Qwen4 multi-lane tree MLP missing injection gate")
            })?;
            let (next, carried_normed) =
                self.inject_for_next_layer_or_output(&after_attn, &mlp_branch, &mlp_gate, i)?;

            if !tap_layers.is_empty()
                && tap_mode == hidden_taps::TapMode::StreamMean
                && let Some(slot) = tap_layers.iter().position(|&l| l == i)
            {
                wave_tap_buffers[slot] =
                    Some(hidden_taps::stream_mean(&next, hc_count, hidden_size)?);
            }

            if !direct_metal || verify_lanes_tree_direct_metal_should_submit(i, layers) {
                if let Some(ref normed) = carried_normed {
                    self.submit(&[&next, normed], "qwen4::decoder::verify_lanes_tree_layer")?;
                } else {
                    self.submit(&[&next], "qwen4::decoder::verify_lanes_tree_layer")?;
                }
            }
            x = next;
            next_normed = carried_normed;
        }

        // 4. Final output head + fused single-CB consumer.
        let (mixed, _) = self.hyper_rows_output(&x, next_normed.as_ref())?;
        let logits = if greedy_argmax {
            if let Some(ids) = self.lm_head_greedy(&mixed)? {
                ids
            } else {
                self.lm_head_linear_rows(&mixed)?
                    .reshape(&[total_rows as i64, -1])?
                    .argmax(-1, Some(false))?
            }
        } else {
            self.lm_head_linear_rows(&mixed)?
                .reshape(&[total_rows as i64, -1])?
        };

        let consumer_out = consumer(&logits)?;
        drop(logits);

        let shared_wave_taps: Option<Arc<Vec<MxArray>>> = if !tap_layers.is_empty() {
            let hidden = wave_tap_buffers
                .into_iter()
                .zip(&tap_layers)
                .map(|(buf, &layer)| {
                    buf.ok_or_else(|| {
                        Error::from_reason(format!(
                            "Qwen4 verify_lanes_tree_metal tap at layer {layer} missing"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Some(Arc::new(hidden))
        } else {
            None
        };

        // Attach per-lane tickets before building the direct-Metal flush list.
        for (l, ((ple_l, gdn_l), qsa_l)) in ple_tapes
            .into_iter()
            .zip(gdn_tapes)
            .zip(qsa_tapes)
            .enumerate()
        {
            let base = lanes[l].state.history.len();
            lanes[l].ticket = Some(MetalMultiLaneTreeLaneTicket {
                base_history_len: base,
                row_start: row_offsets[l] as usize,
                tree_tokens: lanes[l].tree.tokens.clone(),
                hidden_x: x.clone(),
                ple_tapes: ple_l,
                gdn_tapes: gdn_l,
                qsa_tapes: qsa_l,
                shared_wave_taps: shared_wave_taps.as_ref().map(Arc::clone),
                gdn_in_place_mutated: lanes[l].gdn_in_place_mutated,
            });
        }

        let routes = self.device_routes.take_tentative();
        let planes = self.index_planes.take().unwrap_or_default();
        if routes.is_none() && direct_metal {
            let pool_writes = self
                .paged
                .as_ref()
                .ok_or_else(|| {
                    Error::from_reason("Qwen4 verify_lanes_tree_metal has no paged cache")
                })?
                .pending_pool_write_arrays_for_eval();
            let flush_list = collect_multi_lane_direct_flush_list(
                &x,
                &pool_writes,
                lanes,
                &planes,
                &consumer_out.eval_arrays,
            );
            let eval_started = Instant::now();
            MxArray::eval_arrays_with_context(&flush_list, consumer_out.eval_ctx)?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
            self.weights
                .live
                .record_multi_tree_verify_eval(eval_started.elapsed());
        } else {
            let completed = collect_multi_lane_fallback_eval_list(
                &consumer_out.eval_arrays,
                &x,
                lanes,
                &planes,
            );
            let eval_started = Instant::now();
            MxArray::eval_arrays_with_context(&completed, consumer_out.eval_ctx)?;
            self.paged
                .as_mut()
                .ok_or_else(|| {
                    Error::from_reason("Qwen4 verify_lanes_tree_metal has no paged cache")
                })?
                .eval_pending_pool_writes()
                .map_err(Error::from_reason)?;
            self.weights
                .live
                .record_multi_tree_verify_eval(eval_started.elapsed());
        }

        Ok(consumer_out.payload)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_verify_tree_lanes_metal_layer(
        &mut self,
        projections: &GdnProjections,
        lanes: &mut [MetalMultiLaneTreeLane<'_>],
        row_offsets: &[i32],
        tree_ancestors_u16: &[u16],
        conv_taps_i8: &[i8],
        hoisted: &mut HoistedMultiLaneGdnTreeState,
        i: usize,
    ) -> Result<(MxArray, Vec<GdnVerifyTape>)> {
        let num_lanes = lanes.len();
        let nh = self.config.linear_num_value_heads as i64;
        let kh = self.config.linear_num_key_heads as i64;
        let kd = self.config.linear_key_head_dim as i64;
        let vd = self.config.linear_value_head_dim as i64;
        let hist_len = (self.config.linear_conv_kernel_dim - 1) as i64;
        let rms_norm_eps = self.config.rms_norm_eps;
        let sigmoid_gate = self.config.output_gate_type == "sigmoid";
        let width = 2 * kh * kd + nh * vd;
        let total_rows = *row_offsets.last().unwrap_or(&0) as i64;

        let conv_w = self.gdn_conv1d_weight(i)?;
        let (scale, dt) = self.gdn_scale_dt_for_layer(i)?;
        let norm_w = self.gdn_norm_weight(i)?;

        let mut prev_masks = Vec::with_capacity(num_lanes);
        let mut active_prev_mask = 0u32;
        for (l, lane) in lanes.iter().enumerate() {
            if let Some(pend) = lane.state.metal_pending_gdn.get(i).and_then(Option::as_ref)
                && pend.path_mask != 0
            {
                active_prev_mask |= 1u32 << l;
                prev_masks.push(pend.path_mask);
            } else {
                prev_masks.push(0u32);
            }
        }

        let cat = |items: &[MxArray]| -> Result<MxArray> {
            if items.len() == 1 {
                Ok(items[0].clone())
            } else {
                MxArray::concatenate_many(items.iter().collect(), Some(0))
            }
        };

        // Coalesce `conv_in` via `LayerCache::conv_origin` when all lanes share
        // the prior wave's `[N_prev, hist_len, width]` buffer (zero concat).
        let mut shared_conv: Option<Arc<MxArray>> = None;
        let mut conv_lane_idx: Vec<u32> = Vec::with_capacity(num_lanes);
        let mut conv_coalesced = num_lanes >= 2;
        if conv_coalesced {
            for lane in lanes.iter() {
                let Some(conv) = &lane.state.caches[i].conv else {
                    conv_coalesced = false;
                    break;
                };
                let Some((weak_h, shared_buf, orig_idx)) = &lane.state.caches[i].conv_origin else {
                    conv_coalesced = false;
                    break;
                };
                let same_handle = weak_h
                    .upgrade()
                    .is_some_and(|h| Arc::ptr_eq(&h, &conv.handle));
                if !same_handle {
                    conv_coalesced = false;
                    break;
                }
                match &shared_conv {
                    None => {
                        if shared_buf.ndim()? != 3
                            || shared_buf.dtype()? != DType::BFloat16
                            || shared_buf.shape_at(1)? != hist_len
                            || shared_buf.shape_at(2)? != width
                            || (*orig_idx as i64) >= shared_buf.shape_at(0)?
                        {
                            conv_coalesced = false;
                            break;
                        }
                        shared_conv = Some(Arc::clone(shared_buf));
                    }
                    Some(first_buf) => {
                        if !Arc::ptr_eq(first_buf, shared_buf)
                            || (*orig_idx as i64) >= first_buf.shape_at(0)?
                        {
                            conv_coalesced = false;
                            break;
                        }
                    }
                }
                conv_lane_idx.push(*orig_idx);
            }
        }
        let (conv_in_for_lanes, conv_in_idx) = if conv_coalesced && let Some(buf) = shared_conv {
            ((*buf).clone(), conv_lane_idx)
        } else {
            let mut convs_in = Vec::with_capacity(num_lanes);
            for lane in lanes.iter() {
                let c_in = match &lane.state.caches[i].conv {
                    Some(h) => h.reshape(&[1, hist_len, width])?,
                    None => hoisted.zero_conv(hist_len, width)?,
                };
                convs_in.push(c_in);
            }
            let idxs: Vec<u32> = (0..num_lanes as u32).collect();
            (cat(&convs_in)?, idxs)
        };

        // Coalesce `prev_*` via `SharedGdnBatchTape` when all active lanes come
        // from the same prior verify wave (zero concat, zero per-lane slice).
        let mut shared_prev: Option<Arc<SharedGdnBatchTape>> = None;
        let mut shared_prev_offs = vec![0i32; num_lanes];
        let mut shared_p_tot = 0i32;
        let mut prev_coalesced = active_prev_mask != 0;
        if prev_coalesced {
            for (l, lane) in lanes.iter().enumerate() {
                if prev_masks[l] == 0 {
                    continue;
                }
                let Some(pend) = lane.state.metal_pending_gdn.get(i).and_then(Option::as_ref)
                else {
                    prev_coalesced = false;
                    break;
                };
                let Some((sb, row_off)) = &pend.shared_batch else {
                    prev_coalesced = false;
                    break;
                };
                match &shared_prev {
                    None => {
                        if sb.qkv.ndim()? != 2 || sb.qkv.shape_at(1)? != width {
                            prev_coalesced = false;
                            break;
                        }
                        shared_p_tot = sb.qkv.shape_at(0)? as i32;
                        if shared_p_tot < 1
                            || sb.k.shape_at(0)? as i32 != shared_p_tot
                            || sb.v.shape_at(0)? as i32 != shared_p_tot
                            || sb.g.shape_at(0)? as i32 != shared_p_tot
                            || sb.beta.shape_at(0)? as i32 != shared_p_tot
                        {
                            prev_coalesced = false;
                            break;
                        }
                        shared_prev = Some(Arc::clone(sb));
                    }
                    Some(first_sb) => {
                        if !Arc::ptr_eq(first_sb, sb) {
                            prev_coalesced = false;
                            break;
                        }
                    }
                }
                let hi_bit = 31 - pend.path_mask.leading_zeros() as i32;
                if *row_off < 0 || *row_off + hi_bit >= shared_p_tot {
                    prev_coalesced = false;
                    break;
                }
                shared_prev_offs[l] = *row_off;
            }
        }
        let (pqkv_b, pk_b, pv_b, pg_b, pb_b, lanes_proffs) = if active_prev_mask == 0 {
            let (zq, zk, zv, zg, zb) = hoisted.zero_prev(width, kh, kd, nh, vd)?;
            (zq, zk, zv, zg, zb, vec![0i32; num_lanes])
        } else if prev_coalesced && let Some(sb) = shared_prev {
            (
                sb.qkv.clone(),
                sb.k.clone(),
                sb.v.clone(),
                sb.g.clone(),
                sb.beta.clone(),
                shared_prev_offs,
            )
        } else {
            let mut pqkvs = Vec::with_capacity(num_lanes);
            let mut pks = Vec::with_capacity(num_lanes);
            let mut pvs = Vec::with_capacity(num_lanes);
            let mut pgs = Vec::with_capacity(num_lanes);
            let mut pbs = Vec::with_capacity(num_lanes);
            let mut packed_offs = vec![0i32; num_lanes];
            let mut prev_cursor = 0i32;
            for (l, lane) in lanes.iter().enumerate() {
                if prev_masks[l] != 0
                    && let Some(pend) = lane.state.metal_pending_gdn.get(i).and_then(Option::as_ref)
                {
                    let (pqkv, pk, pv, pg, pb) = pend.lane_slices()?;
                    packed_offs[l] = prev_cursor;
                    prev_cursor += pqkv.shape_at(0)? as i32;
                    pqkvs.push(pqkv);
                    pks.push(pk);
                    pvs.push(pv);
                    pgs.push(pg);
                    pbs.push(pb);
                }
            }
            (
                cat(&pqkvs)?,
                cat(&pks)?,
                cat(&pvs)?,
                cat(&pgs)?,
                cat(&pbs)?,
                packed_offs,
            )
        };

        // Perform all fallible prep BEFORE taking any lane's `recurrent` state
        // for in-place donation (`S_pre -> S_settled`).
        let qkv_2d = projections.qkv.reshape(&[total_rows, width])?;
        let mut fallback_zeros: Vec<Option<MxArray>> = Vec::with_capacity(num_lanes);
        for lane in lanes.iter() {
            if lane.state.caches[i].recurrent.is_some() {
                fallback_zeros.push(None);
            } else {
                fallback_zeros.push(Some(hoisted.zero_state(nh, vd, kd)?));
            }
        }
        let mut took_donated = Vec::with_capacity(num_lanes);
        let mut owned_states_in = Vec::with_capacity(num_lanes);
        for (l, (lane, zero)) in lanes.iter_mut().zip(fallback_zeros).enumerate() {
            let can_donate = prev_masks[l] != 0
                && lane.state.caches[i]
                    .recurrent
                    .as_ref()
                    .is_some_and(crate::kernels::qwen4::metal::can_donate_gdn_state);
            if can_donate {
                match lane.state.caches[i].recurrent.take() {
                    Some(s) => {
                        took_donated.push(true);
                        owned_states_in.push(s);
                    }
                    None => {
                        took_donated.push(false);
                        owned_states_in.push(zero.ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 multi-lane tree GDN missing preallocated zero state",
                            )
                        })?);
                    }
                }
            } else {
                took_donated.push(false);
                match &lane.state.caches[i].recurrent {
                    Some(s) => owned_states_in.push(s.clone()),
                    None => owned_states_in.push(zero.ok_or_else(|| {
                        Error::from_reason(
                            "Qwen4 multi-lane tree GDN missing preallocated zero state",
                        )
                    })?),
                }
            }
        }

        let res = match crate::kernels::qwen4::metal::gdn_verify_tree_deferred_lanes_owned(
            &projections.qkv,
            &projections.z,
            &projections.a,
            &projections.b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            owned_states_in,
            &conv_in_for_lanes,
            &pqkv_b,
            &pk_b,
            &pv_b,
            &pg_b,
            &pb_b,
            row_offsets,
            &lanes_proffs,
            &prev_masks,
            &conv_in_idx,
            tree_ancestors_u16,
            conv_taps_i8,
            rms_norm_eps,
            self.gguf(),
            sigmoid_gate,
        )? {
            crate::kernels::qwen4::GdnDeferredLanesOutcome::Ready(r) => r,
            crate::kernels::qwen4::GdnDeferredLanesOutcome::Unsupported(returned_states) => {
                for ((lane, &took), s) in lanes.iter_mut().zip(&took_donated).zip(returned_states) {
                    if took {
                        lane.state.caches[i].recurrent = Some(s);
                    }
                }
                return Err(Error::from_reason(
                    "Qwen4 Metal gdn_verify_tree_deferred_lanes declined",
                ));
            }
        };

        let crate::kernels::qwen4::GdnVerifyBatchLanesOutputs {
            out,
            state_outs,
            conv_out,
            k_tape,
            v_tape,
            g_tape,
            beta_tape,
        } = res;
        let conv_out_arc = Arc::new(conv_out.clone());
        let shared_tape = Arc::new(SharedGdnBatchTape {
            qkv: qkv_2d.clone(),
            k: k_tape.clone(),
            v: v_tape.clone(),
            g: g_tape.clone(),
            beta: beta_tape.clone(),
        });

        // Install settled `(recurrent, conv, conv_origin)` and clear
        // `metal_pending_gdn[i]` ONLY on lanes that donated in-place so they
        // can never double-fold on retry/abort while non-donated lanes keep
        // their pre-wave caches and replay tapes intact until commit.
        let mut ticket_states: Vec<MxArray> = Vec::with_capacity(num_lanes);
        for (l, (lane, s_l)) in lanes.iter_mut().zip(state_outs).enumerate() {
            if took_donated[l] {
                lane.gdn_in_place_mutated = true;
                lane.state.caches[i].recurrent = Some(s_l.clone());
                if let Some(slot) = lane.state.metal_pending_gdn.get_mut(i) {
                    *slot = None;
                }
                let l_i64 = l as i64;
                let c_l = if num_lanes == 1 {
                    conv_out_arc.reshape(&[hist_len, width])?
                } else {
                    conv_out_arc
                        .slice_axis(0, l_i64, l_i64 + 1)?
                        .reshape(&[hist_len, width])?
                };
                let origin = (
                    Arc::downgrade(&c_l.handle),
                    Arc::clone(&conv_out_arc),
                    l as u32,
                );
                lane.state.caches[i].conv = Some(c_l);
                lane.state.caches[i].conv_origin = Some(origin);
                ticket_states.push(s_l);
            } else if prev_masks[l] != 0 {
                ticket_states.push(s_l);
            } else if let Some(orig) = &lane.state.caches[i].recurrent {
                ticket_states.push(orig.clone());
            } else {
                ticket_states.push(s_l);
            }
        }

        let mut tapes = Vec::with_capacity(num_lanes);
        for (l, s_l) in ticket_states.into_iter().enumerate() {
            tapes.push(GdnVerifyTape::Deferred {
                settled_state: s_l,
                settled_conv: conv_out.clone(),
                settled_conv_origin: Some((Arc::clone(&conv_out_arc), l as u32)),
                qkv: qkv_2d.clone(),
                k: k_tape.clone(),
                v: v_tape.clone(),
                g: g_tape.clone(),
                beta: beta_tape.clone(),
                shared_batch: Some((Arc::clone(&shared_tape), row_offsets[l])),
            });
        }
        Ok((out, tapes))
    }

    #[allow(clippy::too_many_arguments)]
    fn qsa_verify_tree_lanes_metal_layer(
        &mut self,
        lanes: &[MetalMultiLaneTreeLane<'_>],
        row_offsets: &[i32],
        total_rows: usize,
        dtype: DType,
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
        hoisted: &mut HoistedMultiLaneQsaTreeState,
        i: usize,
    ) -> Result<(MxArray, Vec<QsaVerifyTape>)> {
        let num_lanes = lanes.len();
        let head_dim = self.config.head_dim;
        let hd = head_dim as i64;
        let nh = self.config.num_attention_heads as i64;
        let kh = self.config.num_key_value_heads as i64;
        let indexer_n_heads = self.config.indexer_n_heads;
        let indexer_head_dim = self.config.indexer_head_dim;
        let ih = indexer_n_heads as i64;
        let id = indexer_head_dim as i64;
        let rope_dims = self.config.rope_dims();
        let rope_theta = self.config.rope_theta() as f32;
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
        let ratio = hoisted.ratio;
        let topk = hoisted.topk;

        let ik_rows_all = projections.ik.reshape(&[total_rows as i64, id])?;
        let layer = self.pool_layer(i);

        // 1. Q/K norm + depth-indexed RoPE + KV pool store across all `total_rows`.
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
            let qg_all = projections
                .qg
                .reshape(&[1, total_rows as i64, nh, 2 * hd])?;
            let q_pre = qg_all
                .slice_axis(3, 0, hd)?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let k_pre = projections
                .k
                .reshape(&[1, total_rows as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let v_all = projections
                .v
                .reshape(&[1, total_rows as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;

            let q_normed = self.qsa_norm_q(&q_pre, i)?;
            let k_normed = self.qsa_norm_k(&k_pre, i)?;
            let q_all = self.apply_rotary_explicit(&q_normed, tree_positions.to_vec(), false)?;
            let k_all = self.apply_rotary_explicit(&k_normed, tree_positions.to_vec(), false)?;

            let k_write_all =
                k_all
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[total_rows as i64, kh, hd])?;
            let v_write_all =
                v_all
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[total_rows as i64, kh, hd])?;

            let adapter = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 multi-lane tree QSA lost paged cache"))?;
            for (l, lane) in lanes.iter().enumerate() {
                let rs = i64::from(row_offsets[l]);
                let re = i64::from(row_offsets[l + 1]);
                let base = lane.state.history.len() as u32;
                let k_l = k_write_all.slice_axis(0, rs, re)?;
                let v_l = v_write_all.slice_axis(0, rs, re)?;
                adapter
                    .activate_request(lane.seq)
                    .map_err(Error::from_reason)?;
                paged::write_rows(adapter, layer, &k_l, &v_l, base, base)?;
            }
            q_all
        };

        // Validate every lane's indexer state and capture per-lane `ik_rows` slices for tapes.
        let mut lane_ik_rows: Vec<MxArray> = Vec::with_capacity(num_lanes);
        for (l, lane) in lanes.iter().enumerate() {
            let base = lane.state.history.len();
            let pre_blocks = lane.state.caches[i].index_blocks;
            let tail_len = lane.state.caches[i].index_tail.len();
            if tail_len >= ratio
                || pre_blocks * ratio + tail_len != base
                || pre_blocks != hoisted.lane_pre_index_blocks[l]
                || tail_len != hoisted.lane_tail_lens[l]
            {
                return Err(Error::from_reason(format!(
                    "Qwen4 multi-lane tree QSA indexer state mismatch for seq {}: pre_blocks={pre_blocks} ratio={ratio} tail={tail_len} base={base}",
                    lane.seq
                )));
            }
            let rs = i64::from(row_offsets[l]);
            let re = i64::from(row_offsets[l + 1]);
            lane_ik_rows.push(ik_rows_all.slice_axis(0, rs, re)?);
        }

        // 2. Regimes 1/2/3 sparse indexer selection & top-k merge across all `total_rows`.
        let (selected_blocks, eff_tree_ancestors) = if !hoisted.any_sparse {
            (
                hoisted
                    .dummy_selected_blocks
                    .as_ref()
                    .ok_or_else(|| {
                        Error::from_reason(
                            "Qwen4 multi-lane tree QSA missing dummy_selected_blocks",
                        )
                    })?
                    .clone(),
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
                    .reshape(&[1, total_rows as i64, ih, id])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let iq_norm = self.qsa_norm_iq(&iq_4d, i)?;
                self.apply_rotary_explicit(&iq_norm, tree_positions.to_vec(), false)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[total_rows as i64, ih, id])?
            };
            let idx_scale = (1.0f32 / (indexer_head_dim as f32).sqrt()) as f64;
            let plane_opt = self
                .paged
                .as_ref()
                .and_then(|a| a.index_pool_array(layer).ok());
            let pre_nb_arr = hoisted.pre_nb_arr.as_ref().ok_or_else(|| {
                Error::from_reason("Qwen4 multi-lane tree QSA missing hoisted pre_nb_arr")
            })?;
            let metal_fast_ok = !super::super::super::cuda_qwen4_fast_enabled()
                && crate::engine::persistence::compiled_forward_backend_available();
            let native_indexer_eligible = dtype == DType::BFloat16
                && indexer_n_heads == 4
                && indexer_head_dim == 128
                && metal_fast_ok
                && hoisted.max_pre_index_blocks > 0
                && plane_opt.as_ref().is_some_and(|plane| {
                    matches!(plane.dtype().ok(), Some(DType::BFloat16 | DType::Uint8))
                        && plane.shape_at(2).ok() == Some(128)
                });

            if let Some(r3) = hoisted.regime3.as_mut() {
                // Regime 3: select old blocks + scores across all lanes, build per-lane
                // new block keys, then merge via one `merge_sparse_tree_topk_qk` dispatch.
                let mut iq_rot_f32_cache: Option<MxArray> = None;
                let (sel_old, scores_old, used_native_indexer) = if native_indexer_eligible
                    && let Some(plane) = plane_opt.as_ref()
                    && let Some((sel, scores)) =
                        crate::kernels::qwen4::metal::paged_indexer_select_with_scores(
                            &iq_rot_bf16,
                            plane,
                            block_tables,
                            row_to_lane,
                            pre_nb_arr,
                            topk,
                            hoisted.max_pre_index_blocks,
                        )? {
                    (sel, scores, true)
                } else {
                    let iq_rot_f32 = iq_rot_bf16.astype(DType::Float32)?;
                    let mut sel_parts = Vec::with_capacity(num_lanes);
                    let mut score_parts = Vec::with_capacity(num_lanes);
                    for (l, lane) in lanes.iter().enumerate() {
                        let rs = i64::from(row_offsets[l]);
                        let re = i64::from(row_offsets[l + 1]);
                        let t_l = (re - rs) as usize;
                        let pre_blocks = hoisted.lane_pre_index_blocks[l];
                        if !hoisted.lane_any_sparse[l] || pre_blocks == 0 {
                            sel_parts.push(MxArray::full(
                                &[t_l as i64, topk as i64],
                                napi::Either::A(-1.0),
                                Some(DType::Int32),
                            )?);
                            score_parts.push(MxArray::full(
                                &[t_l as i64, topk as i64],
                                napi::Either::A(-1.0),
                                Some(DType::Float32),
                            )?);
                        } else {
                            let iq_l = iq_rot_f32.slice_axis(0, rs, re)?;
                            let index_keys = {
                                let adapter = self.paged.as_mut().ok_or_else(|| {
                                    Error::from_reason("Qwen4 multi-lane tree QSA lost paged cache")
                                })?;
                                adapter
                                    .activate_request(lane.seq)
                                    .map_err(Error::from_reason)?;
                                adapter
                                    .index_rows(layer, pre_blocks as u32)
                                    .map_err(Error::from_reason)?
                            };
                            let blocks_t = index_keys.astype(DType::Float32)?.transpose(None)?;
                            let all_scores = iq_l
                                .matmul(&blocks_t)?
                                .clip(Some(0.0), None)?
                                .sum(Some(&[1]), Some(false))?
                                .mul_scalar(idx_scale)?;
                            if pre_blocks > topk {
                                let sel_l = all_scores
                                    .argpartition(-(topk as i32), Some(-1))?
                                    .slice_axis(1, (pre_blocks - topk) as i64, pre_blocks as i64)?
                                    .astype(DType::Int32)?
                                    .sort(Some(1))?;
                                let sc_l = all_scores.take_along_axis(&sel_l, 1)?;
                                sel_parts.push(sel_l);
                                score_parts.push(sc_l);
                            } else {
                                let mut sel_row = Vec::with_capacity(topk);
                                for b in 0..pre_blocks {
                                    sel_row.push(b as i32);
                                }
                                sel_row.resize(topk, -1i32);
                                let sel_l = MxArray::tile(
                                    &MxArray::from_int32(&sel_row, &[1, topk as i64])?,
                                    &[t_l as i32, 1],
                                )?;
                                let sc_l = if pre_blocks < topk {
                                    let pad = MxArray::full(
                                        &[t_l as i64, (topk - pre_blocks) as i64],
                                        napi::Either::A(-1.0),
                                        Some(DType::Float32),
                                    )?;
                                    MxArray::concatenate(&all_scores, &pad, 1)?
                                } else {
                                    all_scores
                                };
                                sel_parts.push(sel_l);
                                score_parts.push(sc_l);
                            }
                        }
                    }
                    let sel_cat = if sel_parts.len() == 1 {
                        sel_parts.remove(0)
                    } else {
                        MxArray::concatenate_many(sel_parts.iter().collect(), Some(0))?
                    };
                    let sc_cat = if score_parts.len() == 1 {
                        score_parts.remove(0)
                    } else {
                        MxArray::concatenate_many(score_parts.iter().collect(), Some(0))?
                    };
                    iq_rot_f32_cache = Some(iq_rot_f32);
                    (sel_cat, sc_cat, false)
                };

                // Compute newly completed block keys per sparse lane with `k_new_l > 0`.
                let k_norm_w =
                    if let Some(key) = self.qsa_keys_for(i).map(|k| Arc::clone(&k.ik_norm)) {
                        self.dense_by_key(&key)?
                    } else {
                        self.dense(
                            &format!("layers.{i}.self_attn.indexer.k_layernorm.weight"),
                            &format!("blk.{i}.indexer.k_norm.weight"),
                        )?
                    };
                let mut key_parts: Vec<MxArray> = Vec::with_capacity(num_lanes);
                for (l, lane_meta_opt) in r3.lane_metas.iter().enumerate() {
                    let Some(meta) = lane_meta_opt.as_ref() else {
                        continue;
                    };
                    let pre_tail = &lanes[l].state.caches[i].index_tail;
                    let tail_len = pre_tail.len();
                    let ik_l = &lane_ik_rows[l];
                    let mut ik_pool_opt: Option<MxArray> = None;
                    let fused_keys = if metal_fast_ok && ik_l.dtype()? == DType::BFloat16 {
                        let direct = if tail_len == 0 {
                            crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                                ik_l,
                                Some(&meta.gather_idx_arr),
                                &k_norm_w,
                                meta.block_start_pos_i32.as_ref(),
                                None,
                                None,
                                None,
                                None,
                                meta.k_new_l,
                                ratio,
                                meta.block_base_pos,
                                rope_dims,
                                rope_theta,
                                rms_norm_eps,
                                weight_offset,
                                true,
                            )?
                        } else if tail_len <= 3 {
                            let tail_refs_buf: [&MxArray; 3] = [
                                &pre_tail[0],
                                pre_tail.get(1).unwrap_or(&pre_tail[0]),
                                pre_tail.get(2).unwrap_or(&pre_tail[0]),
                            ];
                            crate::kernels::qwen4::metal::block_indexer_k_pool_store_tail(
                                ik_l,
                                &tail_refs_buf[..tail_len],
                                Some(&meta.gather_idx_arr),
                                &k_norm_w,
                                meta.block_start_pos_i32.as_ref(),
                                None,
                                None,
                                None,
                                None,
                                meta.k_new_l,
                                ratio,
                                meta.block_base_pos,
                                rope_dims,
                                rope_theta,
                                rms_norm_eps,
                                weight_offset,
                                true,
                            )?
                        } else {
                            None
                        };
                        if let Some((Some(keys), _)) = direct {
                            Some(keys)
                        } else if tail_len > 0 {
                            let mut parts: Vec<&MxArray> = Vec::with_capacity(tail_len + 1);
                            parts.extend(pre_tail.iter());
                            parts.push(ik_l);
                            let ik_pool = MxArray::concatenate_many(parts, Some(0))?;
                            let fallback = if ik_pool.dtype()? == DType::BFloat16 {
                                crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                                    &ik_pool,
                                    Some(&meta.gather_idx_arr),
                                    &k_norm_w,
                                    meta.block_start_pos_i32.as_ref(),
                                    None,
                                    None,
                                    None,
                                    None,
                                    meta.k_new_l,
                                    ratio,
                                    meta.block_base_pos,
                                    rope_dims,
                                    rope_theta,
                                    rms_norm_eps,
                                    weight_offset,
                                    true,
                                )?
                            } else {
                                None
                            };
                            ik_pool_opt = Some(ik_pool);
                            fallback.and_then(|(keys, _)| keys)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let lane_keys = if let Some(keys) = fused_keys {
                        keys
                    } else {
                        let ik_pool = match ik_pool_opt {
                            Some(pool) => pool,
                            None if tail_len == 0 => ik_l.clone(),
                            None => {
                                let mut parts: Vec<&MxArray> = Vec::with_capacity(tail_len + 1);
                                parts.extend(pre_tail.iter());
                                parts.push(ik_l);
                                MxArray::concatenate_many(parts, Some(0))?
                            }
                        };
                        let pooled = ik_pool
                            .take(&meta.gather_idx_arr, 0)?
                            .reshape(&[meta.k_new_l as i64, ratio as i64, id])?
                            .astype(DType::Float32)?
                            .mean(Some(&[1]), Some(false))?
                            .astype(dtype)?;
                        let normed = self.qsa_norm_ik(&pooled, i)?;
                        self.apply_rotary_explicit(
                            &normed.reshape(&[1, 1, meta.k_new_l as i64, id])?,
                            meta.block_positions.clone(),
                            false,
                        )?
                        .reshape(&[meta.k_new_l as i64, id])?
                    };
                    key_parts.push(lane_keys);
                }
                let new_block_keys = if key_parts.len() == 1 {
                    key_parts.remove(0)
                } else {
                    MxArray::concatenate_many(key_parts.iter().collect(), Some(0))?
                };

                let plane_is_fp8 = plane_opt
                    .as_ref()
                    .is_some_and(|plane| plane.dtype().ok() == Some(DType::Uint8));
                let new_block_keys = if plane_is_fp8 {
                    round_trip_fp8_e4m3fn_like_pool(&new_block_keys)?
                } else {
                    new_block_keys
                };

                let fused_merge = if used_native_indexer
                    && metal_fast_ok
                    && iq_rot_bf16.dtype()? == DType::BFloat16
                    && new_block_keys.dtype()? == DType::BFloat16
                {
                    crate::kernels::qwen4::metal::merge_sparse_tree_topk_qk(
                        &sel_old,
                        &scores_old,
                        &iq_rot_bf16,
                        &new_block_keys,
                        &r3.row_new_uid_arr,
                        &r3.row_new_valid_i32_arr,
                        &r3.init_anc_arr,
                        &r3.bmasks_flat_arr,
                        idx_scale as f32,
                        false,
                    )?
                } else {
                    None
                };

                if let Some((final_selected, eff_anc)) = fused_merge {
                    (final_selected, eff_anc)
                } else {
                    let iq_rot_f32 = match iq_rot_f32_cache {
                        Some(arr) => arr,
                        None => iq_rot_bf16.astype(DType::Float32)?,
                    };
                    let new_keys_t = new_block_keys.astype(DType::Float32)?.transpose(None)?;
                    let all_new_scores = iq_rot_f32
                        .matmul(&new_keys_t)?
                        .clip(Some(0.0), None)?
                        .sum(Some(&[1]), Some(false))?
                        .mul_scalar(idx_scale)?;
                    r3.fallback_arrays(total_rows)?;
                    let fb = r3.fallback_cache.as_ref().ok_or_else(|| {
                        Error::from_reason(
                            "Qwen4 multi-lane tree QSA missing Regime 3 fallback cache",
                        )
                    })?;
                    let scores_new = fb.valid_new_bool.where_(
                        &all_new_scores.take_along_axis(&r3.row_new_uid_arr, 1)?,
                        &fb.neg_one_f32,
                    )?;
                    if metal_fast_ok
                        && let Some((final_selected, eff_anc)) =
                            crate::kernels::qwen4::metal::merge_sparse_tree_topk(
                                &sel_old,
                                &scores_old,
                                &scores_new,
                                &fb.valid_new_bool,
                                &r3.init_anc_arr,
                                &r3.bmasks_flat_arr,
                                !used_native_indexer,
                            )?
                    {
                        (final_selected, eff_anc)
                    } else {
                        merge_sparse_tree_topk(
                            &sel_old,
                            &scores_old,
                            &scores_new,
                            &fb.valid_new_bool,
                            &r3.init_anc_arr,
                            &fb.bmasks_per_e,
                            total_rows,
                            topk,
                            !used_native_indexer,
                        )?
                    }
                }
            } else {
                // Regime 2: every sparse row has `nb == pre_index_blocks_l > topk`.
                let selected_opt =
                    if native_indexer_eligible && let Some(plane) = plane_opt.as_ref() {
                        crate::kernels::qwen4::metal::paged_indexer_select(
                            &iq_rot_bf16,
                            plane,
                            block_tables,
                            row_to_lane,
                            pre_nb_arr,
                            topk,
                            hoisted.max_pre_index_blocks,
                        )?
                    } else {
                        None
                    };
                let selected = if let Some(sel) = selected_opt {
                    sel
                } else {
                    let iq_rot_f32 = iq_rot_bf16.astype(DType::Float32)?;
                    let mut parts = Vec::with_capacity(num_lanes);
                    for (l, lane) in lanes.iter().enumerate() {
                        let rs = i64::from(row_offsets[l]);
                        let re = i64::from(row_offsets[l + 1]);
                        let t_l = (re - rs) as usize;
                        let pre_blocks = hoisted.lane_pre_index_blocks[l];
                        if !hoisted.lane_any_sparse[l] || pre_blocks <= topk {
                            parts.push(MxArray::full(
                                &[t_l as i64, topk as i64],
                                napi::Either::A(-1.0),
                                Some(DType::Int32),
                            )?);
                        } else {
                            let iq_l = iq_rot_f32.slice_axis(0, rs, re)?;
                            let index_keys = {
                                let adapter = self.paged.as_mut().ok_or_else(|| {
                                    Error::from_reason("Qwen4 multi-lane tree QSA lost paged cache")
                                })?;
                                adapter
                                    .activate_request(lane.seq)
                                    .map_err(Error::from_reason)?;
                                adapter
                                    .index_rows(layer, pre_blocks as u32)
                                    .map_err(Error::from_reason)?
                            };
                            let blocks_t = index_keys.astype(DType::Float32)?.transpose(None)?;
                            let scores = iq_l
                                .matmul(&blocks_t)?
                                .clip(Some(0.0), None)?
                                .sum(Some(&[1]), Some(false))?
                                .mul_scalar(idx_scale)?;
                            parts.push(
                                scores
                                    .argpartition(-(topk as i32), Some(-1))?
                                    .slice_axis(1, (pre_blocks - topk) as i64, pre_blocks as i64)?
                                    .astype(DType::Int32)?
                                    .sort(Some(1))?,
                            );
                        }
                    }
                    if parts.len() == 1 {
                        parts.remove(0)
                    } else {
                        MxArray::concatenate_many(parts.iter().collect(), Some(0))?
                    }
                };
                (selected, tree_ancestors.clone())
            }
        };

        // 3. Single multi-lane paged QSA tree attention dispatch across all `total_rows`.
        let dense_arr = &hoisted.dense_mode_arr;
        let adapter = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 multi-lane tree QSA lost paged cache"))?;
        let kp = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
        let vp = adapter
            .value_pool_array(layer)
            .map_err(Error::from_reason)?;
        let (ks, vs) = adapter
            .scale_pool_arrays(layer)
            .map_err(Error::from_reason)?;
        let scale = (head_dim as f32).powf(-0.5);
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
                dense_arr,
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
                dense_arr,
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
            let qg_all = projections
                .qg
                .reshape(&[1, total_rows as i64, nh, 2 * hd])?;
            math::attention_output(&attn_all, &qg_all)?
        };

        let mut tapes = Vec::with_capacity(num_lanes);
        for (l, ik_l) in lane_ik_rows.into_iter().enumerate() {
            tapes.push(QsaVerifyTape {
                pre_index_blocks: lanes[l].state.caches[i].index_blocks,
                pre_index_tail: lanes[l].state.caches[i].index_tail.clone(),
                ik_rows: ik_l,
                flat_fallback: None,
            });
        }
        Ok((out, tapes))
    }

    /// Stage one lane's multi-lane Metal verify-tree commit onto the active
    /// `self` decoder state (`seq` must already be active), appending lazy
    /// target flush arrays (PLE conv + QSA index planes) into `flush_arrays`
    /// without issuing a per-lane barrier.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_multi_lane_tree_metal_lane(
        &mut self,
        seq: SeqId,
        ticket: MetalMultiLaneTreeLaneTicket,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        kv_already_compacted: bool,
        pre_gathered_taps: Option<Vec<MxArray>>,
        flush_arrays: &mut Vec<MxArray>,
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
                "Qwen4 Metal multi-lane tree commit invalid keep_nodes={keep_nodes:?} for T={total}"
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
                "Qwen4 Metal multi-lane tree commit frontier mismatch for seq {seq}: history={} base={base}",
                self.history.len()
            )));
        }

        // 1. Paged KV compaction (when branched and not already batch-compacted)
        //    + rollback of rejected slots.
        {
            let adapter = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Qwen4 Metal multi-lane tree commit has no paged cache")
            })?;
            adapter.activate_request(seq).map_err(Error::from_reason)?;
            if !contiguous {
                if !kv_already_compacted {
                    adapter
                        .compact_kv_path_for(seq, base as u32, keep_nodes)
                        .map_err(Error::from_reason)?;
                }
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

        let layers = self.config.num_hidden_layers;
        let ratio = self.config.indexer_compress_ratio;
        let ple_keep = self.config.ple_conv_kernel_size.saturating_sub(1) * self.config.ngram_size;
        let indexer_head_dim = self.config.indexer_head_dim;
        let rope_dims = self.config.rope_dims();
        let rope_theta = self.config.rope_theta() as f32;
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let weight_offset = if self.gguf() { 0.0f32 } else { 1.0f32 };
        let hist_len = self.config.linear_conv_kernel_dim.saturating_sub(1) as i64;
        let gdn_width = 2
            * self.config.linear_num_key_heads as i64
            * self.config.linear_key_head_dim as i64
            + self.config.linear_num_value_heads as i64 * self.config.linear_value_head_dim as i64;
        let path_mask = MetalPendingGdn::mask_from_nodes(keep_nodes);
        let mut accepted_i32: Option<MxArray> = None;

        // Precompute direct in-place `block_indexer_k_pool_store[_tail]` metadata ONCE.
        let expected_pre_blocks = base.checked_div(ratio).unwrap_or(0);
        let expected_pre_tail = base.checked_rem(ratio).unwrap_or(0);
        let expected_new_blocks = (expected_pre_tail + keep).checked_div(ratio).unwrap_or(0);
        let direct_k_pool_meta: Option<(i32, MxArray, Option<MxArray>)> =
            (|| -> Result<Option<_>> {
                if ratio == 0
                    || expected_new_blocks == 0
                    || super::super::super::cuda_qwen4_fast_enabled()
                    || !crate::engine::persistence::compiled_forward_backend_available()
                    || self.yarn.is_some()
                {
                    return Ok(None);
                }
                let Some(first_block_rope_pos) =
                    i64::try_from(base.saturating_sub(expected_pre_tail))
                        .ok()
                        .and_then(|p| p.checked_add(self.rope_delta))
                else {
                    return Ok(None);
                };
                let Ok(first_block_pos_i32) = i32::try_from(first_block_rope_pos) else {
                    return Ok(None);
                };
                let Some(last_block_offset) = i64::try_from((expected_new_blocks - 1) * ratio).ok()
                else {
                    return Ok(None);
                };
                if first_block_rope_pos
                    .checked_add(last_block_offset)
                    .and_then(|p| i32::try_from(p).ok())
                    .is_none()
                {
                    return Ok(None);
                }
                let Some(sample_layer) = (0..layers)
                    .find(|&i| ticket.qsa_tapes[i].is_some())
                    .map(|i| self.pool_layer(i))
                else {
                    return Ok(None);
                };
                let Some(adapter) = self.paged.as_ref() else {
                    return Ok(None);
                };
                let Ok(sample_plane) = adapter.index_pool_array(sample_layer) else {
                    return Ok(None);
                };
                if sample_plane.ndim().ok() != Some(3)
                    || !matches!(
                        sample_plane.dtype().ok(),
                        Some(DType::BFloat16 | DType::Uint8)
                    )
                    || sample_plane.shape_at(2).ok() != Some(indexer_head_dim as i64)
                {
                    return Ok(None);
                }
                let Ok(index_rows) = sample_plane.shape_at(1).and_then(|r| {
                    u32::try_from(r).map_err(|_| Error::from_reason("index_rows overflow"))
                }) else {
                    return Ok(None);
                };
                let page_size = adapter.block_size();
                if index_rows == 0
                    || !page_size.is_multiple_of(index_rows)
                    || (page_size / index_rows) as usize != ratio
                {
                    return Ok(None);
                }
                let Some(table) = adapter.block_table_for(seq) else {
                    return Ok(None);
                };
                let mut slot_vals = Vec::with_capacity(expected_new_blocks);
                for b in 0..expected_new_blocks {
                    let Some(block) = u32::try_from(expected_pre_blocks + b).ok() else {
                        return Ok(None);
                    };
                    let Some(token) = block.checked_mul(page_size / index_rows) else {
                        return Ok(None);
                    };
                    let Some(slot) = table.absolute_slot_index(token) else {
                        return Ok(None);
                    };
                    let page = slot / i64::from(page_size);
                    let Some(plane_row) =
                        i32::try_from(page * i64::from(index_rows) + i64::from(block % index_rows))
                            .ok()
                    else {
                        return Ok(None);
                    };
                    slot_vals.push(plane_row);
                }
                let block_slots = MxArray::from_int32(&slot_vals, &[expected_new_blocks as i64])?;
                let row_indices = if contiguous {
                    None
                } else {
                    let used = expected_new_blocks * ratio;
                    let mut ridx = Vec::with_capacity(used);
                    for j in 0..expected_pre_tail {
                        ridx.push(j as i32);
                    }
                    for &node in &keep_nodes[..used - expected_pre_tail] {
                        ridx.push((expected_pre_tail + node) as i32);
                    }
                    Some(MxArray::from_int32(&ridx, &[used as i64])?)
                };
                Ok(Some((first_block_pos_i32, block_slots, row_indices)))
            })()?;

        if self.metal_pending_gdn.len() != layers {
            self.metal_pending_gdn.resize(layers, None);
        }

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
                        // `Gather` allocates a fresh owned contiguous buffer.
                        ple.conv_in.take(&tail_idx, 0)?
                    }
                } else {
                    let old = match &ple.pre_conv {
                        Some(s) => s.clone(),
                        None => {
                            MxArray::zeros(&[ple_keep as i64, width], Some(ple.conv_in.dtype()?))?
                        }
                    };
                    let kept_rows = if contiguous {
                        ple.conv_in.slice_axis(0, 0, keep as i64)?
                    } else {
                        let idx = match &accepted_i32 {
                            Some(arr) => arr,
                            None => {
                                let vals: Vec<i32> = keep_nodes.iter().map(|&n| n as i32).collect();
                                accepted_i32.insert(MxArray::from_int32(&vals, &[keep as i64])?)
                            }
                        };
                        ple.conv_in.take(idx, 0)?
                    };
                    let old_tail = old.slice_axis(0, keep as i64, ple_keep as i64)?;
                    // `Concatenate` allocates a fresh owned contiguous buffer.
                    MxArray::concatenate(&old_tail, &kept_rows, 0)?
                };
                flush_arrays.push(next_ple.clone());
                self.caches[i].ple_conv = Some(next_ple);
            }

            if let Some(gdn) = &ticket.gdn_tapes[i]
                && let GdnVerifyTape::Deferred {
                    settled_state,
                    settled_conv,
                    settled_conv_origin,
                    qkv,
                    k,
                    v,
                    g,
                    beta,
                    shared_batch,
                } = gdn
            {
                self.caches[i].recurrent = Some(settled_state.clone());
                if let Some((conv_out_arc, lane_idx)) = settled_conv_origin {
                    // Donated lanes ALREADY installed the evaluated `(c_l, origin)`
                    // slice during `gdn_verify_tree_lanes_metal_layer`; avoid
                    // re-slicing 30 GDN layers × 4 lanes (240 FFI calls + 120 lazy nodes).
                    let already_installed = self.caches[i].conv.as_ref().is_some_and(|conv| {
                        self.caches[i].conv_origin.as_ref().is_some_and(
                            |(weak_h, shared_buf, orig_idx)| {
                                *orig_idx == *lane_idx
                                    && Arc::ptr_eq(shared_buf, conv_out_arc)
                                    && weak_h
                                        .upgrade()
                                        .is_some_and(|h| Arc::ptr_eq(&h, &conv.handle))
                            },
                        )
                    });
                    if !already_installed {
                        let l = *lane_idx as i64;
                        let c_l = if conv_out_arc.shape_at(0)? == 1 && l == 0 {
                            conv_out_arc.reshape(&[hist_len, gdn_width])?
                        } else {
                            conv_out_arc
                                .slice_axis(0, l, l + 1)?
                                .reshape(&[hist_len, gdn_width])?
                        };
                        let origin = (
                            Arc::downgrade(&c_l.handle),
                            Arc::clone(conv_out_arc),
                            *lane_idx,
                        );
                        self.caches[i].conv = Some(c_l);
                        self.caches[i].conv_origin = Some(origin);
                    }
                } else {
                    self.caches[i].conv = Some(settled_conv.clone());
                    self.caches[i].conv_origin = None;
                }
                self.metal_pending_gdn[i] = Some(MetalPendingGdn {
                    qkv: qkv.clone(),
                    k: k.clone(),
                    v: v.clone(),
                    g: g.clone(),
                    beta: beta.clone(),
                    path_mask,
                    shared_batch: shared_batch.clone(),
                });
            }

            if let Some(qsa) = &ticket.qsa_tapes[i] {
                let pre_tail_len = qsa.pre_index_tail.len();
                let total_ik = pre_tail_len + keep;
                let new_blocks = total_ik / ratio;
                let rem = total_ik % ratio;
                if new_blocks == 0 {
                    let mut next_tail = qsa.pre_index_tail.clone();
                    next_tail.reserve(keep);
                    for &node in keep_nodes {
                        next_tail.push(qsa.ik_rows.slice_axis(0, node as i64, node as i64 + 1)?);
                    }
                    self.caches[i].index_blocks = qsa.pre_index_blocks;
                    self.caches[i].index_tail = next_tail;
                } else {
                    let dtype = qsa.ik_rows.dtype()?;
                    let used = new_blocks * ratio;
                    let mut stored_direct = false;
                    if dtype == DType::BFloat16
                        && qsa.pre_index_blocks == expected_pre_blocks
                        && pre_tail_len == expected_pre_tail
                        && let Some((first_block_pos_i32, block_slots, row_indices)) =
                            direct_k_pool_meta.as_ref()
                    {
                        let layer = self.pool_layer(i);
                        let plane_opt = self
                            .paged
                            .as_ref()
                            .and_then(|a| a.index_pool_array(layer).ok());
                        if let Some(plane) = plane_opt {
                            let k_norm_w = if let Some(key) =
                                self.qsa_keys_for(i).map(|k| Arc::clone(&k.ik_norm))
                            {
                                self.dense_by_key(&key)?
                            } else {
                                self.dense(
                                    &format!("layers.{i}.self_attn.indexer.k_layernorm.weight"),
                                    &format!("blk.{i}.indexer.k_norm.weight"),
                                )?
                            };
                            let direct_res = if pre_tail_len == 0 {
                                crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                                    &qsa.ik_rows,
                                    row_indices.as_ref(),
                                    &k_norm_w,
                                    None,
                                    None,
                                    None,
                                    Some(block_slots),
                                    Some(&plane),
                                    new_blocks,
                                    ratio,
                                    *first_block_pos_i32,
                                    rope_dims,
                                    rope_theta,
                                    rms_norm_eps,
                                    weight_offset,
                                    false,
                                )?
                            } else if pre_tail_len <= 3 {
                                let tail_refs_buf: [&MxArray; 3] = [
                                    &qsa.pre_index_tail[0],
                                    qsa.pre_index_tail.get(1).unwrap_or(&qsa.pre_index_tail[0]),
                                    qsa.pre_index_tail.get(2).unwrap_or(&qsa.pre_index_tail[0]),
                                ];
                                crate::kernels::qwen4::metal::block_indexer_k_pool_store_tail(
                                    &qsa.ik_rows,
                                    &tail_refs_buf[..pre_tail_len],
                                    row_indices.as_ref(),
                                    &k_norm_w,
                                    None,
                                    None,
                                    None,
                                    Some(block_slots),
                                    Some(&plane),
                                    new_blocks,
                                    ratio,
                                    *first_block_pos_i32,
                                    rope_dims,
                                    rope_theta,
                                    rms_norm_eps,
                                    weight_offset,
                                    false,
                                )?
                            } else {
                                None
                            };
                            let written_plane_opt = match direct_res {
                                Some((_, Some(written_plane))) => Some(written_plane),
                                _ if pre_tail_len > 0 => {
                                    let mut parts: Vec<&MxArray> =
                                        Vec::with_capacity(pre_tail_len + 1);
                                    parts.extend(qsa.pre_index_tail.iter());
                                    parts.push(&qsa.ik_rows);
                                    let k_rows = MxArray::concatenate_many(parts, Some(0))?;
                                    crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                                        &k_rows,
                                        row_indices.as_ref(),
                                        &k_norm_w,
                                        None,
                                        None,
                                        None,
                                        Some(block_slots),
                                        Some(&plane),
                                        new_blocks,
                                        ratio,
                                        *first_block_pos_i32,
                                        rope_dims,
                                        rope_theta,
                                        rms_norm_eps,
                                        weight_offset,
                                        false,
                                    )?
                                    .and_then(|(_, written_plane)| written_plane)
                                }
                                _ => None,
                            };
                            if let Some(written_plane) = written_plane_opt {
                                if let Some(adapter) = self.paged.as_mut() {
                                    adapter
                                        .commit_native_index_write(layer, written_plane.clone())
                                        .map_err(Error::from_reason)?;
                                }
                                flush_arrays.push(written_plane);
                                stored_direct = true;
                            }
                        }
                    }
                    if !stored_direct {
                        let kept_ik = if contiguous {
                            qsa.ik_rows.slice_axis(0, 0, keep as i64)?
                        } else {
                            let idx = match &accepted_i32 {
                                Some(arr) => arr,
                                None => {
                                    let vals: Vec<i32> =
                                        keep_nodes.iter().map(|&n| n as i32).collect();
                                    accepted_i32.insert(MxArray::from_int32(&vals, &[keep as i64])?)
                                }
                            };
                            qsa.ik_rows.take(idx, 0)?
                        };
                        let raw = if pre_tail_len == 0 {
                            kept_ik
                        } else {
                            let mut parts: Vec<&MxArray> = qsa.pre_index_tail.iter().collect();
                            parts.push(&kept_ik);
                            MxArray::concatenate_many(parts, Some(0))?
                        };
                        let first_block_pos = base.saturating_sub(pre_tail_len);
                        let block_positions: Vec<[i64; 3]> = (0..new_blocks)
                            .map(|b| {
                                let logical = first_block_pos + b * ratio;
                                let rope_pos = i64::try_from(logical)
                                    .ok()
                                    .and_then(|p| p.checked_add(self.rope_delta))
                                    .ok_or_else(|| {
                                        Error::from_reason(format!(
                                            "Qwen4 Metal multi-lane tree commit rope_pos overflow: pos={logical} rope_delta={}",
                                            self.rope_delta
                                        ))
                                    })?;
                                Ok([rope_pos; 3])
                            })
                            .collect::<Result<Vec<_>>>()?;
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
                            let pooled = raw
                                .slice_axis(0, 0, used as i64)?
                                .reshape(&[
                                    new_blocks as i64,
                                    ratio as i64,
                                    indexer_head_dim as i64,
                                ])?
                                .astype(DType::Float32)?
                                .mean(Some(&[1]), Some(false))?
                                .astype(dtype)?;
                            let normed = self.qsa_norm_ik(&pooled, i)?;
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
                                Error::from_reason(
                                    "Qwen4 Metal multi-lane tree commit lost paged cache",
                                )
                            })?
                            .store_index_rows(layer, &rotated_all, qsa.pre_index_blocks as u32)
                            .map_err(Error::from_reason)?;
                        flush_arrays.push(plane);
                    }

                    let mut next_tail = Vec::with_capacity(rem);
                    for j in used..total_ik {
                        let tail_row = if j < pre_tail_len {
                            qsa.pre_index_tail[j].clone()
                        } else {
                            let node = keep_nodes[j - pre_tail_len];
                            qsa.ik_rows.slice_axis(0, node as i64, node as i64 + 1)?
                        };
                        next_tail.push(tail_row);
                    }
                    self.caches[i].index_blocks = qsa.pre_index_blocks + new_blocks;
                    self.caches[i].index_tail = next_tail;
                }
            }
        }

        // 5. Advance history & last_chunk_hidden along the accepted path.
        let last_row = (ticket.row_start + keep_nodes[keep - 1]) as i64;
        let last_hidden = ticket.hidden_x.slice_axis(1, last_row, last_row + 1)?;
        for &node in keep_nodes {
            self.history.push(ticket.tree_tokens[node]);
        }
        self.last_chunk_hidden = vec![last_hidden];

        // 6. Gather accepted hidden taps along `keep_nodes` (reusing the
        //    wave-batched `Take` slices when available, zero-copy slicing on
        //    contiguous prefixes, or single-lane `Take` otherwise).
        let accepted_taps = if let Some(rows) = pre_gathered_taps {
            Some(TappedRows {
                first: base,
                hidden: rows,
            })
        } else if let Some(wave_taps) = ticket.shared_wave_taps {
            let rows = if contiguous {
                let start = ticket.row_start as i64;
                let end = (ticket.row_start + keep) as i64;
                wave_taps
                    .iter()
                    .map(|tap| tap.slice_axis(1, start, end))
                    .collect::<Result<Vec<_>>>()?
            } else {
                let indices: Vec<i32> = keep_nodes
                    .iter()
                    .map(|&n| (ticket.row_start + n) as i32)
                    .collect();
                let idx = MxArray::from_int32(&indices, &[indices.len() as i64])?;
                wave_taps
                    .iter()
                    .map(|tap| tap.take(&idx, 1))
                    .collect::<Result<Vec<_>>>()?
            };
            Some(TappedRows {
                first: base,
                hidden: rows,
            })
        } else {
            None
        };
        Ok(accepted_taps)
    }
}

/// Execute ONE batched `mlx_inkling2_paged_kv_path_commit_batch` call across
/// all layers for the combined, verified-disjoint `(src_slots, dst_slots)` of
/// multiple non-contiguous lanes (reducing up to 8 GPU dispatches to at most 2).
fn compact_kv_slots_batched(
    adapter: &mut crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
    src_slots: &[i64],
    dst_slots: &[i64],
) -> std::result::Result<(), String> {
    if src_slots.is_empty() || src_slots.len() != dst_slots.len() {
        return Ok(());
    }
    let num_layers = adapter.layer_kv_pool().num_layers();
    let num_kv_heads = adapter.layer_kv_pool().config().num_kv_heads;
    let head_size = adapter.layer_kv_pool().config().head_size;
    let block_size = adapter.block_size();
    let n_copies = src_slots.len() as i64;
    let src_arr = MxArray::from_int64(src_slots, &[n_copies])
        .map_err(|e| format!("compact_kv_slots_batched src_slots: {e}"))?;
    let dst_arr = MxArray::from_int64(dst_slots, &[n_copies])
        .map_err(|e| format!("compact_kv_slots_batched dst_slots: {e}"))?;
    const MAX_BATCH_LAYERS: usize = 512;
    let mut l0 = 0usize;
    while l0 < num_layers {
        let chunk = (num_layers - l0).min(MAX_BATCH_LAYERS);
        let mut k_pools = Vec::with_capacity(chunk);
        let mut v_pools = Vec::with_capacity(chunk);
        let mut k_scales = Vec::with_capacity(chunk);
        let mut v_scales = Vec::with_capacity(chunk);
        let mut kv_mode = 0u32;
        for offset in 0..chunk {
            let layer_idx = (l0 + offset) as u32;
            let (kp, vp, ks, vs, mode) = adapter.native_path_commit_pool_arrays(layer_idx)?;
            if offset == 0 {
                kv_mode = mode;
            } else if mode != kv_mode {
                return Err(format!(
                    "compact_kv_slots_batched: mismatched kv_mode {mode} != {kv_mode} at layer {layer_idx}"
                ));
            }
            k_pools.push(kp);
            v_pools.push(vp);
            k_scales.push(ks);
            v_scales.push(vs);
        }
        let has_scales = matches!(kv_mode, 0 | 3 | 4);
        let k_in: Vec<*mut mlx_sys::mlx_array> = k_pools.iter().map(MxArray::as_raw_ptr).collect();
        let v_in: Vec<*mut mlx_sys::mlx_array> = v_pools.iter().map(MxArray::as_raw_ptr).collect();
        let ks_in: Vec<*mut mlx_sys::mlx_array> = if has_scales {
            k_scales.iter().map(MxArray::as_raw_ptr).collect()
        } else {
            Vec::new()
        };
        let vs_in: Vec<*mut mlx_sys::mlx_array> = if has_scales {
            v_scales.iter().map(MxArray::as_raw_ptr).collect()
        } else {
            Vec::new()
        };
        let mut k_out = vec![std::ptr::null_mut::<mlx_sys::mlx_array>(); chunk];
        let mut v_out = vec![std::ptr::null_mut::<mlx_sys::mlx_array>(); chunk];
        let mut ks_out = if has_scales {
            vec![std::ptr::null_mut::<mlx_sys::mlx_array>(); chunk]
        } else {
            Vec::new()
        };
        let mut vs_out = if has_scales {
            vec![std::ptr::null_mut::<mlx_sys::mlx_array>(); chunk]
        } else {
            Vec::new()
        };
        // SAFETY: all input MxArray vectors and output pointer buffers remain
        // live for the full duration of the FFI call.
        let ok = unsafe {
            mlx_sys::mlx_inkling2_paged_kv_path_commit_batch(
                k_in.as_ptr(),
                v_in.as_ptr(),
                if has_scales {
                    ks_in.as_ptr()
                } else {
                    std::ptr::null()
                },
                if has_scales {
                    vs_in.as_ptr()
                } else {
                    std::ptr::null()
                },
                chunk,
                src_arr.as_raw_ptr(),
                dst_arr.as_raw_ptr(),
                num_kv_heads,
                head_size,
                block_size,
                kv_mode,
                k_out.as_mut_ptr(),
                v_out.as_mut_ptr(),
                if has_scales {
                    ks_out.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if has_scales {
                    vs_out.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
            )
        };
        // Wrap EVERY non-null returned handle unconditionally first so an
        // early error cannot leak any remaining raw `mlx_array*` handles.
        let mut wrapped_k: Vec<std::result::Result<MxArray, String>> = Vec::with_capacity(chunk);
        let mut wrapped_v: Vec<std::result::Result<MxArray, String>> = Vec::with_capacity(chunk);
        let mut wrapped_ks: Vec<std::result::Result<MxArray, String>> =
            Vec::with_capacity(if has_scales { chunk } else { 0 });
        let mut wrapped_vs: Vec<std::result::Result<MxArray, String>> =
            Vec::with_capacity(if has_scales { chunk } else { 0 });
        for i in 0..chunk {
            wrapped_k.push(
                MxArray::from_handle(k_out[i], "compact_kv_slots_batched.k_pool")
                    .map_err(|e| format!("compact_kv_slots_batched k_pool: {e}")),
            );
            wrapped_v.push(
                MxArray::from_handle(v_out[i], "compact_kv_slots_batched.v_pool")
                    .map_err(|e| format!("compact_kv_slots_batched v_pool: {e}")),
            );
            if has_scales {
                wrapped_ks.push(
                    MxArray::from_handle(ks_out[i], "compact_kv_slots_batched.k_scale")
                        .map_err(|e| format!("compact_kv_slots_batched k_scale: {e}")),
                );
                wrapped_vs.push(
                    MxArray::from_handle(vs_out[i], "compact_kv_slots_batched.v_scale")
                        .map_err(|e| format!("compact_kv_slots_batched v_scale: {e}")),
                );
            }
        }
        if !ok {
            return Err(format!(
                "compact_kv_slots_batched: mlx_inkling2_paged_kv_path_commit_batch failed \
                 (layers={l0}..{}, kv_mode={kv_mode})",
                l0 + chunk
            ));
        }
        if has_scales {
            for (((offset, kp_res), vp_res), (ks_res, vs_res)) in wrapped_k
                .into_iter()
                .enumerate()
                .zip(wrapped_v)
                .zip(wrapped_ks.into_iter().zip(wrapped_vs))
            {
                let layer_idx = (l0 + offset) as u32;
                adapter.commit_native_fused_write(layer_idx, kp_res?, vp_res?, ks_res?, vs_res?)?;
            }
        } else {
            for (offset, (kp_res, vp_res)) in wrapped_k.into_iter().zip(wrapped_v).enumerate() {
                let layer_idx = (l0 + offset) as u32;
                adapter.commit_native_fused_kv_planes(layer_idx, kp_res?, vp_res?)?;
            }
        }
        l0 += chunk;
    }
    Ok(())
}

/// Per-lane candidate plan computed deterministically (ZERO RNG) before joint
/// ragged allocation across the wave.
enum LaneTreePlan {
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

impl LaneTreePlan {
    fn chances(&self) -> &[f32] {
        match self {
            Self::ArPeer => &[],
            Self::Greedy { plan } => plan.chances(),
            Self::Sampled { chances, .. } => chances.as_slice(),
        }
    }
}

impl Inner {
    fn scheduled_multi_lane_tree_metal_eligible(
        &mut self,
        lanes: &[ScheduledMultiLaneTreeLaneRequest<'_>],
    ) -> Option<Vec<bool>> {
        if !crate::accelerator::host_has_metal()
            || super::super::super::cuda_qwen4_fast_enabled()
            || !self.decoder.metal_tree_capable()
            || self.mtp.has_any_pending()
            || self.exclusive_turn
            || !env_flag_default("MLX_QWEN4_MULTI_LANE_TREE", true)
            || !(2..=super::super::LANE_ROWS).contains(&lanes.len())
        {
            return None;
        }
        let max_total_rows = super::super::lanes::verify_lane_max_total_rows()
            .min(METAL_MULTI_LANE_TREE_MAX_TOTAL_ROWS);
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
        let full_depth = (DRAFT_VERIFY_ROWS - 1).min(slot.model.config.block_size.max(1));
        #[cfg(any(test, feature = "test-hooks"))]
        if slot.forced.is_some()
            || slot.drawn.is_some()
            || slot.drawn_once.is_some()
            || slot.confidence.is_some()
            || slot.capture_context
            || slot.fail_at.is_some()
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
        let mut seen = HashSet::with_capacity(lanes.len());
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
                if !lane.active_turn
                    || lane.pre_propose_rollback.is_some()
                    || lane.open_tree.is_some()
                {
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
                if slot
                    .lanes
                    .get(&req.seq_id)
                    .is_some_and(|l| l.open_tree.is_some())
                {
                    return None;
                }
            }
            let (state_ok, gdn_dtypes_ok) = if self.active_seq == Some(req.seq_id) {
                (
                    self.decoder.history.len() == pos && self.decoder.positions.is_empty(),
                    self.decoder
                        .lane_gdn_cache_dtypes_metal_ok(&self.decoder.caches),
                )
            } else if let Some(st) = self.rows.get(&req.seq_id) {
                (
                    st.history.len() == pos && st.positions.is_empty(),
                    self.decoder.lane_gdn_cache_dtypes_metal_ok(&st.caches),
                )
            } else {
                (false, false)
            };
            if !state_ok || !gdn_dtypes_ok {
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

    /// Clear GDN caches for `seq` (whether active on `self.decoder` or parked
    /// in `self.rows`) and quarantine `seq` via `mark_tree_commit_failed`.
    fn quarantine_metal_multi_lane_seq(&mut self, seq: SeqId, reason: String) {
        if self.active_seq == Some(seq) {
            self.decoder.clear_active_gdn_caches();
        } else if let Some(state) = self.rows.get_mut(&seq) {
            clear_state_gdn_caches(state);
        }
        self.decoder.mark_tree_commit_failed(seq, reason);
    }

    /// Confirm GPU completion ONCE for a multi-lane Metal wave that had at
    /// least one in-place GDN mutation. On failure, drains streams, quarantines
    /// ONLY mutated lanes, and returns `Err`.
    fn ensure_mutated_metal_wave_gpu_completed(
        &mut self,
        any_mutated: bool,
        gpu_completed: &mut bool,
        start_fault_epoch: u64,
        mutated_seqs: &[SeqId],
        context: &str,
        all_streams: bool,
    ) -> Result<()> {
        if !any_mutated || *gpu_completed {
            return Ok(());
        }
        bump_mutated_tree_gpu_sync_count();
        let sync_res = if all_streams {
            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(context)
        } else {
            crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked(
                context,
            )
        };
        let faulted = self
            .decoder
            .paged
            .as_ref()
            .is_some_and(|adapter| adapter.gpu_sync_fault_epoch() != start_fault_epoch);
        if sync_res.is_err() || faulted {
            if sync_res.is_err() {
                crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                    "qwen4::multi_lane_tree_mutated_gpu_drain",
                );
            }
            let reason = match sync_res {
                Err(sync_err) => format!(
                    "{context}: GPU completion failed after in-place GDN mutation: {}",
                    sync_err.reason
                ),
                Ok(()) => format!(
                    "{context}: paged KV adapter hit a GPU sync fault after in-place GDN mutation"
                ),
            };
            for &seq in mutated_seqs {
                self.quarantine_metal_multi_lane_seq(seq, reason.clone());
            }
            return Err(Error::from_reason(reason));
        }
        *gpu_completed = true;
        Ok(())
    }

    /// Synchronously evaluate and confirm any pending Metal tree-commit writes
    /// on the thread's active GPU stream (avoiding an empty `Stream::generation()`
    /// synchronize CB on hot multi-lane entry). On failure, drains, discards
    /// pending commit/pool-write state, and quarantines EVERY owning sequence.
    fn confirm_pending_tree_commit_active_stream(
        &mut self,
        default_owner: SeqId,
        ctx: &str,
    ) -> Result<()> {
        if !self.decoder.has_pending_tree_commit() {
            return Ok(());
        }
        let owners = self.decoder.pending_tree_commit_owners().to_vec();
        let res = (|| -> Result<()> {
            if self.decoder.has_new_tree_commit_pool_fault() {
                return Err(Error::from_reason(format!(
                    "paged KV adapter already hit a GPU sync fault before deferred tree commit in {ctx}"
                )));
            }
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
            let refs: Vec<&MxArray> = self
                .decoder
                .pending_tree_commit_flush
                .iter()
                .chain(pool_writes.iter())
                .filter(|a| !a.is_available())
                .collect();
            if !refs.is_empty() {
                MxArray::eval_arrays_with_context(&refs, ctx)?;
            }
            let sync_ctx = format!("{ctx}::sync");
            crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked(
                &sync_ctx,
            )?;
            self.decoder.clear_pending_tree_commit_confirmed();
            Ok(())
        })();
        if let Err(err) = res {
            crate::array::synchronize();
            self.decoder.discard_pending_tree_commit();
            if owners.is_empty() {
                self.decoder
                    .mark_tree_commit_failed(default_owner, err.reason.clone());
            } else {
                for owner in owners {
                    self.decoder
                        .mark_tree_commit_failed(owner, err.reason.clone());
                }
            }
            return Err(err);
        }
        Ok(())
    }

    /// Roll back `record_tokens` for a single aborted multi-lane Metal tree lane
    /// without disturbing other sequences' active adapter selection.
    fn rollback_aborted_metal_tree_lane_kv(&mut self, seq: SeqId, tree_len: usize) {
        if let Some(adapter) = self.decoder.paged.as_mut() {
            let prev_active = adapter.active_seq_id();
            if adapter.activate_request(seq).is_ok() {
                let _ = adapter.rollback_last_tokens(tree_len as u32);
            }
            if let Some(prev) = prev_active
                && prev != seq
            {
                let _ = adapter.activate_request(prev);
            }
        }
    }

    /// Confirm any open in-place-GDN multi-lane Metal tree wave via checked GPU
    /// sync BEFORE an unchecked drain (`drain_paged_writes_before_release` /
    /// `synchronize`) can swallow a Metal execution error while surviving peers
    /// are still waiting to commit.
    pub(in super::super::super) fn sync_open_metal_multi_lane_tree_before_drain(
        &mut self,
        context: &str,
    ) {
        let info = self
            .draft
            .as_ref()
            .and_then(|slot| slot.pending_multi_lane_tree_metal.as_ref())
            .and_then(|wave| {
                (wave.any_gdn_in_place_mutated && !wave.gdn_gpu_completed).then(|| {
                    let mutated: Vec<SeqId> = wave
                        .lanes
                        .values()
                        .filter(|e| e.ticket.gdn_in_place_mutated)
                        .map(|e| e.seq_id)
                        .collect();
                    (wave.start_fault_epoch, mutated)
                })
            });
        let Some((start_fault_epoch, mutated_seqs)) = info else {
            return;
        };
        let mut completed = false;
        let res = self.ensure_mutated_metal_wave_gpu_completed(
            true,
            &mut completed,
            start_fault_epoch,
            &mutated_seqs,
            context,
            true,
        );
        if res.is_ok()
            && let Some(slot) = self.draft.as_mut()
            && let Some(wave) = slot.pending_multi_lane_tree_metal.as_mut()
        {
            wave.gdn_gpu_completed = true;
        }
    }

    /// Scheduled multi-lane (`L in 2..=8`, `T_tot <= 32`) Metal paged DFlash2
    /// VerifyTree with joint survival ragged allocation, `SpeculativeHysteresis`
    /// AR cooldown (+ CPU-only SAM rescue), and single wave-level GPU sync.
    pub(in super::super::super) fn try_verify_scheduled_multi_lane_tree_metal<'a>(
        &mut self,
        lanes: &mut [ScheduledMultiLaneTreeLaneRequest<'a>],
    ) -> Result<Option<Vec<Result<ScheduledSoloTreeVerifyResult>>>> {
        if let Some(slot) = self.draft.as_mut() {
            slot.hysteresis_ar_passthrough = false;
        }
        let Some(per_lane_greedy) = self.scheduled_multi_lane_tree_metal_eligible(lanes) else {
            return Ok(None);
        };
        // Confirm any prior pending Metal tree commit (solo deferred or prior
        // multi-lane async commit + merged DecodeAhead) cleanly via checked
        // active-stream GPU sync BEFORE checking per-lane quarantines so a
        // failed prior commit quarantines ONLY its own committed owners without
        // collaterally failing healthy peers.
        let had_any_decode_ahead = self.draft.as_ref().is_some_and(|s| {
            s.metal_multi_lane_decode_ahead.is_some()
                || lanes.iter().any(|req| {
                    req.speculative
                        && s.lanes
                            .get(&req.seq_id)
                            .is_some_and(|lane| lane.metal_decode_ahead.is_some())
                })
        });
        let mut decode_ahead_wait = Duration::ZERO;
        if self.decoder.has_pending_tree_commit() {
            let wait_started = Instant::now();
            let wait_res = self.confirm_pending_tree_commit_active_stream(
                lanes[0].seq_id,
                "qwen4::decoder::multi_lane_tree_entry",
            );
            let waited = wait_started.elapsed();
            if wait_res.is_err() {
                if let Some(slot) = self.draft.as_mut() {
                    slot.metal_multi_lane_decode_ahead = None;
                    for req in lanes.iter() {
                        if let Some(lane) = slot.lanes.get_mut(&req.seq_id) {
                            lane.metal_decode_ahead = None;
                        }
                    }
                }
                self.decoder.weights.live.record_tree_commit_wait(waited);
            } else if had_any_decode_ahead {
                decode_ahead_wait = waited;
            } else {
                self.decoder.weights.live.record_tree_commit_wait(waited);
            }
        }
        let mut wait_guard = UnattributedTreeCommitWaitGuard {
            live: Arc::clone(&self.decoder.weights.live),
            wait: decode_ahead_wait,
        };
        let mut quarantined: Vec<(usize, Error)> = Vec::new();
        let mut healthy_indices: Vec<usize> = Vec::with_capacity(lanes.len());
        let mut is_healthy = vec![false; lanes.len()];
        for (idx, req) in lanes.iter().enumerate() {
            match self.decoder.check_tree_commit_failed(req.seq_id) {
                Ok(()) => {
                    is_healthy[idx] = true;
                    healthy_indices.push(idx);
                }
                Err(err) => quarantined.push((idx, err)),
            }
        }
        if quarantined.is_empty() {
            return self.try_verify_scheduled_multi_lane_tree_metal_inner(
                lanes,
                &per_lane_greedy,
                false,
                &mut wait_guard,
            );
        }
        if healthy_indices.is_empty() {
            if let Some(slot) = self.draft.as_mut() {
                slot.metal_multi_lane_decode_ahead = None;
            }
            let mut out: Vec<Option<Result<ScheduledSoloTreeVerifyResult>>> =
                (0..lanes.len()).map(|_| None).collect();
            for (idx, err) in quarantined {
                out[idx] = Some(Err(err));
            }
            return Ok(Some(
                out.into_iter()
                    .map(|slot| {
                        slot.unwrap_or_else(|| {
                            Err(Error::from_reason(
                                "Qwen4 scheduled multi-lane Metal tree missing quarantine result",
                            ))
                        })
                    })
                    .collect(),
            ));
        }

        // Partial quarantine: move only healthy lane requests (preserving exact
        // `'a` RNG borrows via `Option::take`) into a healthy sub-wave so
        // unaffected speculative OR AR peers continue uninterrupted while
        // quarantined owners fail cleanly per-lane.
        let mut healthy_lanes: Vec<ScheduledMultiLaneTreeLaneRequest<'a>> =
            Vec::with_capacity(healthy_indices.len());
        let mut healthy_greedy: Vec<bool> = Vec::with_capacity(healthy_indices.len());
        for (idx, req) in lanes.iter_mut().enumerate() {
            if is_healthy[idx] {
                healthy_greedy.push(per_lane_greedy[idx]);
                healthy_lanes.push(ScheduledMultiLaneTreeLaneRequest {
                    seq_id: req.seq_id,
                    anchor: req.anchor,
                    first_position: req.first_position,
                    max_nodes: req.max_nodes,
                    max_depth: req.max_depth,
                    speculative: req.speculative,
                    token_history: req.token_history,
                    params: req.params,
                    suppressed_open_token: req.suppressed_open_token,
                    stop_tokens: req.stop_tokens,
                    rng: req.rng.take(),
                });
            }
        }
        let inner_res = self.try_verify_scheduled_multi_lane_tree_metal_inner(
            &mut healthy_lanes,
            &healthy_greedy,
            true,
            &mut wait_guard,
        );
        for (&orig_idx, h_req) in healthy_indices.iter().zip(healthy_lanes) {
            lanes[orig_idx].rng = h_req.rng;
        }
        let Some(healthy_outs) = inner_res? else {
            return Ok(None);
        };
        let mut merged: Vec<Option<Result<ScheduledSoloTreeVerifyResult>>> =
            (0..lanes.len()).map(|_| None).collect();
        for (idx, err) in quarantined {
            merged[idx] = Some(Err(err));
        }
        for (orig_idx, res) in healthy_indices.into_iter().zip(healthy_outs) {
            merged[orig_idx] = Some(res);
        }
        Ok(Some(
            merged
                .into_iter()
                .map(|slot| {
                    slot.unwrap_or_else(|| {
                        Err(Error::from_reason(
                            "Qwen4 scheduled multi-lane Metal tree missing merged lane result",
                        ))
                    })
                })
                .collect(),
        ))
    }

    fn try_verify_scheduled_multi_lane_tree_metal_inner(
        &mut self,
        lanes: &mut [ScheduledMultiLaneTreeLaneRequest<'_>],
        per_lane_greedy: &[bool],
        allow_ar_only: bool,
        wait_guard: &mut UnattributedTreeCommitWaitGuard,
    ) -> Result<Option<Vec<Result<ScheduledSoloTreeVerifyResult>>>> {
        let num_lanes = lanes.len();
        let max_total_rows = super::super::lanes::verify_lane_max_total_rows()
            .min(METAL_MULTI_LANE_TREE_MAX_TOTAL_ROWS);
        let max_ctx_len = lanes
            .iter()
            .map(|r| r.first_position as usize)
            .max()
            .unwrap_or(0);

        self.in_decode_pass(|inner| {
            // Confirm any prior pending Metal tree commit if one somehow
            // survived into the inner pass.
            if inner.decoder.has_pending_tree_commit() {
                let wait_started = Instant::now();
                let wait = inner.confirm_pending_tree_commit_active_stream(
                    lanes[0].seq_id,
                    "qwen4::decoder::multi_lane_tree_entry",
                );
                inner
                    .decoder
                    .weights
                    .live
                    .record_tree_commit_wait(wait_started.elapsed());
                if let Err(err) = wait {
                    if let Some(slot) = inner.draft.as_mut() {
                        slot.metal_multi_lane_decode_ahead = None;
                    }
                    for req in lanes.iter() {
                        inner.decoder.check_tree_commit_failed(req.seq_id)?;
                    }
                    let _ = err;
                }
            }

            let mut lane_speculative: Vec<bool> = lanes.iter().map(|req| req.speculative).collect();
            let mut lane_follow_dirty = vec![false; num_lanes];
            let mut lane_frontier_verified = vec![false; num_lanes];
            let mut lane_context_history_verified = vec![false; num_lanes];

            // 1. Drain active taps + batch-sync DFlash2 contexts + sync SAM lookup.
            for req in lanes.iter() {
                if req.speculative && inner.active_seq == Some(req.seq_id) {
                    inner.drain_active_taps_to_lane(req.seq_id);
                }
            }
            let lane_salts: Vec<u64> = lanes
                .iter()
                .map(|req| inner.resolved_seq_cache_salt(req.seq_id, Some(req.params.cache_salt)))
                .collect();
            let mut solo_ahead_map: HashMap<SeqId, super::tree_metal::MetalDecodeAhead> =
                HashMap::new();
            let (draft_model, tree_fixed_max_nodes, lookup_enabled) = {
                let slot = inner.draft.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled multi-lane Metal tree missing draft slot")
                })?;
                let model = Arc::clone(&slot.model);
                let expected_taps = model.config.target_layers.len();
                let active_seq = inner.active_seq;
                let decoder_history = inner.decoder.history.as_slice();
                let rows_map = &inner.rows;

                let mut batch_append_ready: Vec<(usize, SeqId, Vec<u32>)> = Vec::new();
                for (idx, req) in lanes.iter().enumerate() {
                    if let Some(lane) = slot.lanes.get_mut(&req.seq_id)
                        && let Some(ahead) = lane.metal_decode_ahead.take()
                        && req.speculative
                    {
                        solo_ahead_map.insert(req.seq_id, ahead);
                    }
                    if !req.speculative {
                        continue;
                    }
                    let Some(history) =
                        seq_history_ref(active_seq, decoder_history, rows_map, req.seq_id)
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
                        batch_append_ready.push((idx, req.seq_id, history[base..].to_vec()));
                    }
                }
                if batch_append_ready.len() >= 2 {
                    let mut extracted: Vec<(
                        usize,
                        SeqId,
                        super::DraftLane,
                        Vec<u32>,
                        DFlash2AppendRollback,
                    )> = Vec::with_capacity(batch_append_ready.len());
                    for (idx, seq, kept_tokens) in batch_append_ready {
                        if let Some(lane) = slot.lanes.remove(&seq) {
                            match lane.context.snapshot_for_append_lazy(kept_tokens.len()) {
                                Ok(rb) => extracted.push((idx, seq, lane, kept_tokens, rb)),
                                Err(_) => {
                                    slot.lanes.insert(seq, lane);
                                }
                            }
                        }
                    }
                    if extracted.len() < 2 {
                        for (_, seq, lane, ..) in extracted {
                            slot.lanes.insert(seq, lane);
                        }
                    } else {
                        let rb_refs: Vec<&DFlash2AppendRollback> =
                            extracted.iter().map(|(_, _, _, _, rb)| rb).collect();
                        if DFlash2ContextCache::materialize_append_rollbacks(
                            &rb_refs,
                            "dflash2::snapshot_for_multi_lane_tree_metal_append",
                        )
                        .is_err()
                        {
                            for (_, seq, lane, ..) in extracted {
                                slot.lanes.insert(seq, lane);
                            }
                        } else {
                            let fused_all = {
                                let lane_taps: Vec<&[MxArray]> = extracted
                                    .iter()
                                    .map(|(_, _, lane, _, _)| {
                                        lane.pending_taps[0].hidden.as_slice()
                                    })
                                    .collect();
                                model.fuse_context_batched(&lane_taps)
                            };
                            let batch_res = fused_all.and_then(|fused| {
                                let mut refs: Vec<(&mut DFlash2ContextCache, &[u32])> = extracted
                                    .iter_mut()
                                    .map(|(_, _, lane, toks, _)| {
                                        (&mut lane.context, toks.as_slice())
                                    })
                                    .collect();
                                DFlash2ContextCache::append_batched(&model, &fused, &mut refs)
                            });
                            match batch_res {
                                Ok(()) => {
                                    for (idx, seq, mut lane, _, _) in extracted {
                                        lane.pending_taps.clear();
                                        lane.pre_propose_rollback = None;
                                        lane.context.clear_pre_propose_handles();
                                        lane_follow_dirty[idx] = true;
                                        slot.lanes.insert(seq, lane);
                                    }
                                }
                                Err(_) => {
                                    for (_, seq, mut lane, _, rb) in extracted {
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

                let lookup_on = slot.lookup_enabled && metal_tree_lookup_enabled();
                for (idx, req) in lanes.iter().enumerate() {
                    if !lane_speculative[idx] {
                        continue;
                    }
                    let pos = req.first_position as usize;
                    let Some(history) =
                        seq_history_ref(active_seq, decoder_history, rows_map, req.seq_id)
                    else {
                        if allow_ar_only {
                            lane_speculative[idx] = false;
                            continue;
                        }
                        return Ok(None);
                    };
                    let Some(lane) = slot.lanes.get_mut(&req.seq_id) else {
                        if allow_ar_only {
                            lane_speculative[idx] = false;
                            continue;
                        }
                        return Ok(None);
                    };
                    let passes = std::mem::take(&mut lane.pending_taps);
                    if !passes.is_empty()
                        || usize::try_from(lane.context.logical_len()).ok() != Some(pos)
                    {
                        lane_follow_dirty[idx] = true;
                        if follow_history(&model, &mut lane.context, &passes, history).is_err() {
                            lane.context.reset();
                            if allow_ar_only {
                                lane_speculative[idx] = false;
                                continue;
                            }
                            return Ok(None);
                        }
                    }
                    if usize::try_from(lane.context.logical_len()).ok() != Some(pos) {
                        if allow_ar_only {
                            lane_speculative[idx] = false;
                            continue;
                        }
                        return Ok(None);
                    }
                    if lookup_on {
                        let lookup_already_synced = !lane_follow_dirty[idx]
                            && slot.lanes.get(&req.seq_id).is_some_and(|lane| {
                                lane.lookup_cache_salt == lane_salts[idx]
                                    && lane.lookup_index.total_len() == req.token_history.len()
                                    && (slot.metal_multi_lane_decode_ahead.as_ref().is_some_and(
                                        |ahead| {
                                            ahead.entries.get(&req.seq_id).is_some_and(|e| {
                                                e.anchor == req.anchor
                                                    && e.committed == pos
                                                    && e.cache_salt == lane_salts[idx]
                                                    && e.lookup_synced_len
                                                        == Some(req.token_history.len())
                                                    && {
                                                        let lt = lane.lookup_index.tokens();
                                                        let ht = req.token_history;
                                                        let tail = e
                                                            .lookup_tail_len
                                                            .min(lt.len())
                                                            .min(ht.len());
                                                        tail > 0
                                                            && lt[lt.len() - tail..]
                                                                == ht[ht.len() - tail..]
                                                    }
                                            })
                                        },
                                    ) || solo_ahead_map.get(&req.seq_id).is_some_and(|e| {
                                        e.anchor == req.anchor
                                            && e.committed == pos
                                            && e.cache_salt == lane_salts[idx]
                                            && e.lookup_synced_len
                                                == Some(req.token_history.len())
                                            && {
                                                let lt = lane.lookup_index.tokens();
                                                let ht = req.token_history;
                                                let tail = e
                                                    .lookup_tail_len
                                                    .min(lt.len())
                                                    .min(ht.len());
                                                tail > 0
                                                    && lt[lt.len() - tail..]
                                                        == ht[ht.len() - tail..]
                                            }
                                    }))
                            });
                        if !lookup_already_synced {
                            slot.adopt_matching_idle_lookup(
                                req.seq_id,
                                req.token_history,
                                lane_salts[idx],
                            );
                            let Some(lane) = slot.lanes.get_mut(&req.seq_id) else {
                                if allow_ar_only {
                                    lane_speculative[idx] = false;
                                    continue;
                                }
                                return Ok(None);
                            };
                            lane.lookup_index.sync_history(req.token_history);
                        }
                    }
                }
                (
                    model,
                    slot.tree_fixed_max_nodes.or_else(metal_tree_fixed_max_nodes),
                    lookup_on,
                )
            };

            let spec_indices: Vec<usize> = lane_speculative
                .iter()
                .enumerate()
                .filter_map(|(idx, &spec)| spec.then_some(idx))
                .collect();

            // Prepare CPU SAM lookups up front so hysteresis AR cooldown can
            // still take CPU-only SAM rescue (`propose_ms = 0.0`) without
            // launching DFlash2.
            let lookups: Vec<Option<TreeLookupQuery>> = {
                let slot = inner.draft.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled multi-lane Metal tree missing draft slot")
                })?;
                let mut out = Vec::with_capacity(num_lanes);
                for (idx, req) in lanes.iter().enumerate() {
                    if lane_speculative[idx] {
                        let lane = slot.lanes.get(&req.seq_id).ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 scheduled multi-lane Metal tree missing draft lane",
                            )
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
                                    lookups: &[Option<TreeLookupQuery>]|
             -> Result<Vec<LaneTreePlan>> {
                let mut plans = Vec::with_capacity(lanes.len());
                for (idx, req) in lanes.iter().enumerate() {
                    if !lane_speculative[idx] || effective_caps[idx] <= 1 {
                        plans.push(LaneTreePlan::ArPeer);
                        continue;
                    }
                    let lattice = lattices[idx].as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled multi-lane Metal tree missing lattice")
                    })?;
                    let lookup = lookups[idx].as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 scheduled multi-lane Metal tree missing lookup")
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
                        plans.push(LaneTreePlan::Greedy { plan });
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
                        plans.push(LaneTreePlan::Sampled {
                            chances,
                            chain_rates,
                            temp,
                        });
                    }
                }
                Ok(plans)
            };

            // 2. SpeculativeHysteresis pre-propose gate (with CPU-only SAM rescue).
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

            let mut lattices: Vec<Option<DraftLattice>> = (0..num_lanes).map(|_| None).collect();
            let mut ran_dflash2 = false;
            let mut propose_ms = 0.0f64;
            let mut used_decode_ahead = false;
            struct SoloToMultiAheadRefund {
                build_elapsed: Duration,
                live: Arc<super::super::super::live::Live>,
                from_multi_lane: bool,
                consumed: bool,
            }
            impl Drop for SoloToMultiAheadRefund {
                fn drop(&mut self) {
                    if !self.consumed && !self.build_elapsed.is_zero() {
                        if self.from_multi_lane {
                            self.live
                                .record_multi_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
                        } else {
                            self.live
                                .record_solo_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
                        }
                    }
                }
            }
            let mut solo_ahead_refunds: Vec<SoloToMultiAheadRefund> = Vec::new();
            let mut prefetched_multi = inner
                .draft
                .as_mut()
                .and_then(|slot| slot.metal_multi_lane_decode_ahead.take());

            if spec_indices.is_empty() {
                prefetched_multi = None;
                solo_ahead_map.clear();
                // Only healthy AR peer(s) remain after isolating quarantined
                // lanes: skip DFlash2 propose completely and execute 1-node AR
                // trees via `verify_lanes_tree_metal`.
            } else if skip_propose {
                prefetched_multi = None;
                solo_ahead_map.clear();
                let any_sam_hit = lookups.iter().any(|opt| {
                    opt.as_ref().is_some_and(|q| {
                        q.match_len >= LookupIndex::MIN_MATCH && !q.proposals.is_empty()
                    })
                });
                if !any_sam_hit {
                    if allow_ar_only {
                        lane_speculative.fill(false);
                    } else {
                        if let Some(slot) = inner.draft.as_mut() {
                            slot.hysteresis_ar_passthrough = true;
                            slot.cost_model.note_ar_skip_wave(num_lanes);
                        }
                        return Ok(None);
                    }
                } else {
                    for idx in 0..num_lanes {
                        if lane_speculative[idx] {
                            lattices[idx] = Some(DraftLattice::empty());
                        }
                    }
                    let caps = compute_caps(inner, lanes, &lane_speculative, None);
                    let sam_total_rows = {
                        let slot = inner.draft.as_ref().ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 scheduled multi-lane Metal tree missing draft slot",
                            )
                        })?;
                        let sam_plans = build_lane_plans(
                            slot,
                            lanes,
                            &lane_speculative,
                            per_lane_greedy,
                            &caps,
                            &lattices,
                            &lookups,
                        )?;
                        let chance_refs: Vec<&[f32]> =
                            sam_plans.iter().map(LaneTreePlan::chances).collect();
                        slot.cost_model
                            .choose_joint_tree_allocation(
                                &chance_refs,
                                max_total_rows,
                                max_ctx_len,
                                true,
                            )
                            .total_rows
                    };
                    if sam_total_rows <= num_lanes {
                        if allow_ar_only {
                            lane_speculative.fill(false);
                        } else {
                            if let Some(slot) = inner.draft.as_mut() {
                                slot.hysteresis_ar_passthrough = true;
                                slot.cost_model.note_ar_skip_wave(num_lanes);
                            }
                            return Ok(None);
                        }
                    }
                }
            } else {
                // Consume `MetalMultiLaneDecodeAhead` entries prefetched during
                // the previous wave's commit when `(seq_id, anchor, committed,
                // draft_slots)` match, and only run batched DFlash2 for any
                // remaining unmatched speculative lanes.
                let propose_started = Instant::now();
                let draft_slots = draft_model.config.block_size;
                let mut ahead_build_elapsed = prefetched_multi
                    .as_ref()
                    .map_or(Duration::ZERO, |ahead| ahead.build_elapsed);
                let mut missing_spec_indices: Vec<usize> = Vec::with_capacity(spec_indices.len());
                let mut hit_entries: Vec<(usize, MxArray, MxArray, bool, bool)> = Vec::new();
                let mut used_multi_ahead = false;
                for &idx in &spec_indices {
                    let req = &lanes[idx];
                    let from_multi = prefetched_multi.as_mut().and_then(|ahead| {
                        if ahead.draft_slots != draft_slots || lane_follow_dirty[idx] {
                            return None;
                        }
                        let matched = ahead.entries.get(&req.seq_id).is_some_and(|e| {
                            e.anchor == req.anchor && e.committed == req.first_position as usize
                        });
                        matched.then(|| ahead.entries.remove(&req.seq_id)).flatten()
                    });
                    if let Some(entry) = from_multi {
                        used_multi_ahead = true;
                        hit_entries.push((
                            idx,
                            entry.cands,
                            entry.scores,
                            entry.frontier_verified,
                            entry.context_history_verified,
                        ));
                    } else if !lane_follow_dirty[idx]
                        && solo_ahead_map.get(&req.seq_id).is_some_and(|e| {
                            e.draft_slots == draft_slots
                                && e.anchor == req.anchor
                                && e.committed == req.first_position as usize
                        })
                        && let Some(mut solo_ahead) = solo_ahead_map.remove(&req.seq_id)
                    {
                        solo_ahead.consumed = true;
                        ahead_build_elapsed += solo_ahead.build_elapsed;
                        solo_ahead_refunds.push(SoloToMultiAheadRefund {
                            build_elapsed: solo_ahead.build_elapsed,
                            live: Arc::clone(&solo_ahead.live),
                            from_multi_lane: solo_ahead.from_multi_lane,
                            consumed: false,
                        });
                        hit_entries.push((
                            idx,
                            solo_ahead.cands.clone(),
                            solo_ahead.scores.clone(),
                            solo_ahead.frontier_verified,
                            solo_ahead.context_history_verified,
                        ));
                    } else {
                        missing_spec_indices.push(idx);
                    }
                }
                // Free any unmatched GPU tensors immediately while retaining
                // `build_elapsed` + `live` until `record_multi_tree_verify`.
                if let Some(ref mut ahead) = prefetched_multi {
                    ahead.entries.clear();
                }
                solo_ahead_map.clear();
                if !used_multi_ahead {
                    if let Some(ref ahead) = prefetched_multi {
                        ahead_build_elapsed = ahead_build_elapsed.saturating_sub(ahead.build_elapsed);
                    }
                    prefetched_multi = None;
                }

                let mut succeeded_ahead = 0usize;
                if !hit_entries.is_empty() {
                    let wait_refs: Vec<&MxArray> = hit_entries
                        .iter()
                        .flat_map(|(_, c, s, _, _)| [c, s])
                        .filter(|a| !a.is_available())
                        .collect();
                    let wait_res = if wait_refs.is_empty() {
                        Ok(())
                    } else {
                        MxArray::eval_arrays_with_context(
                            &wait_refs,
                            "qwen4::multi_lane_tree_decode_ahead_wait",
                        )
                    };
                    if wait_res.is_err() {
                        for (idx, ..) in hit_entries {
                            missing_spec_indices.push(idx);
                        }
                    } else {
                        for (idx, cands, scores, fv, chv) in hit_entries {
                            match draft_model.lattice_from_arrays(&cands, &scores, draft_slots) {
                                Ok(lattice) => {
                                    lattices[idx] = Some(lattice);
                                    lane_frontier_verified[idx] = fv;
                                    lane_context_history_verified[idx] = chv;
                                    ran_dflash2 = true;
                                    succeeded_ahead += 1;
                                }
                                Err(_) => {
                                    missing_spec_indices.push(idx);
                                }
                            }
                        }
                    }
                }
                used_decode_ahead = succeeded_ahead > 0;
                if !used_decode_ahead {
                    prefetched_multi = None;
                    solo_ahead_refunds.clear();
                    ahead_build_elapsed = Duration::ZERO;
                }

                let mut missing_lane = false;
                if !missing_spec_indices.is_empty() {
                    missing_spec_indices.sort_unstable();
                    let mut extracted: Vec<(usize, SeqId, super::DraftLane)> =
                        Vec::with_capacity(missing_spec_indices.len());
                    let mut anchors: Vec<u32> = Vec::with_capacity(missing_spec_indices.len());
                    {
                        let slot = inner.draft.as_mut().ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 scheduled multi-lane Metal tree missing draft slot",
                            )
                        })?;
                        for &idx in &missing_spec_indices {
                            let seq = lanes[idx].seq_id;
                            if let Some(lane) = slot.lanes.remove(&seq) {
                                extracted.push((idx, seq, lane));
                                anchors.push(lanes[idx].anchor);
                            } else {
                                for (_, s, l) in extracted.drain(..) {
                                    slot.lanes.insert(s, l);
                                }
                                missing_lane = true;
                                break;
                            }
                        }
                    }
                    if !missing_lane {
                        ran_dflash2 = true;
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
                    }
                }

                if missing_lane {
                    if allow_ar_only {
                        lane_speculative.fill(false);
                    } else {
                        return Ok(None);
                    }
                } else if !lane_speculative.iter().any(|&s| s) {
                    if !allow_ar_only {
                        return Ok(None);
                    }
                    ran_dflash2 = false;
                } else if ran_dflash2 {
                    let ahead_prefix = if used_decode_ahead {
                        ahead_build_elapsed + wait_guard.wait
                    } else {
                        Duration::ZERO
                    };
                    propose_ms = (ahead_prefix + propose_started.elapsed()).as_secs_f64() * 1e3;
                }
            }

            // 3. Joint survival-probability ragged allocation across all lanes
            //    (ZERO RNG draws; sum(planned_nodes) <= max_total_rows <= 32).
            let effective_caps =
                compute_caps(inner, lanes, &lane_speculative, tree_fixed_max_nodes);
            let mut lane_plans = {
                let slot = inner.draft.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 scheduled multi-lane Metal tree missing draft slot")
                })?;
                build_lane_plans(
                    slot,
                    lanes,
                    &lane_speculative,
                    per_lane_greedy,
                    &effective_caps,
                    &lattices,
                    &lookups,
                )?
            };

            let mut planned_nodes: Vec<usize> = if !lane_speculative.iter().any(|&s| s) {
                vec![1usize; num_lanes]
            } else if tree_fixed_max_nodes.is_some() {
                if ran_dflash2 && let Some(slot) = inner.draft.as_mut() {
                    slot.cost_model
                        .observe_propose(spec_indices.len(), propose_ms);
                }
                // Honor explicit fixed-node test pin by greedily packing the
                // highest-chance nodes across lanes up to `max_total_rows`.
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
                    Error::from_reason("Qwen4 scheduled multi-lane Metal tree missing draft slot")
                })?;
                if ran_dflash2 {
                    slot.cost_model
                        .observe_propose(spec_indices.len(), propose_ms);
                }
                let chance_refs: Vec<&[f32]> =
                    lane_plans.iter().map(LaneTreePlan::chances).collect();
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
                    // DFlash2 already ran: check sunk-cost allocation before giving up.
                    let sunk = slot.cost_model.choose_joint_tree_allocation(
                        &chance_refs,
                        max_total_rows,
                        max_ctx_len,
                        true,
                    );
                    if sunk.total_rows > num_lanes {
                        sunk.lane_nodes
                    } else if any_adaptive && !allow_ar_only {
                        slot.hysteresis_ar_passthrough = true;
                        slot.cost_model.note_ar_skip_wave(num_lanes);
                        return Ok(None);
                    } else {
                        vec![1usize; num_lanes]
                    }
                } else if any_adaptive && !allow_ar_only {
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
                if total_t <= num_lanes && !allow_ar_only {
                    slot.hysteresis_ar_passthrough = true;
                    slot.cost_model.note_ar_skip_wave(num_lanes);
                    return Ok(None);
                }
                chosen
            };

            // 4. Snapshot pre-tree KV block counts & reserve rows upfront
            //    (shrinking tight lanes BEFORE consuming any RNG!).
            let prior_kv: Vec<(
                SeqId,
                usize,
                Option<crate::transformer::paged_kv_cache_adapter::BlockRefusal>,
            )> = {
                let adapter = inner.decoder.paged.as_ref().ok_or_else(|| {
                    Error::from_reason(
                        "Qwen4 scheduled multi-lane Metal tree missing paged KV adapter",
                    )
                })?;
                let mut snap = Vec::with_capacity(num_lanes);
                for req in lanes.iter() {
                    let blocks = adapter
                        .block_table_for(req.seq_id)
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen4 scheduled multi-lane Metal tree missing block table for seq {}",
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
                let planned_total: usize = planned_nodes.iter().sum();
                Ok((1..=max_total_rows).contains(&planned_total))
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
            //    (consuming RNG ONLY now that admission & KV reservation are final!).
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
                            LaneTreePlan::Greedy { plan } => {
                                final_trees.push(plan.build(n_nodes));
                            }
                            LaneTreePlan::Sampled {
                                chain_rates, temp, ..
                            } => {
                                let lattice = lattices[idx].as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 scheduled multi-lane Metal tree missing lattice",
                                    )
                                })?;
                                let lookup = lookups[idx].as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 scheduled multi-lane Metal tree missing lookup",
                                    )
                                })?;
                                let rng = req.rng.as_deref_mut().ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 scheduled multi-lane Metal tree missing lane RNG",
                                    )
                                })?;
                                let sampled = {
                                    let slot = inner.draft.as_ref().ok_or_else(|| {
                                        Error::from_reason(
                                            "Qwen4 scheduled multi-lane Metal tree missing draft slot",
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
                                if sampled.tree.len() > n_nodes {
                                    return Err(Error::from_reason(format!(
                                        "Qwen4 scheduled multi-lane Metal sampled tree exceeded budget: {} > {n_nodes}",
                                        sampled.tree.len()
                                    )));
                                }
                                final_trees.push(sampled.tree.clone());
                                sampled_trees[idx] = Some(sampled);
                            }
                            LaneTreePlan::ArPeer => {
                                final_trees.push(VerifyTree::from_chain(&[req.anchor])?);
                            }
                        }
                    }
                }
                let total_rows: usize = final_trees.iter().map(VerifyTree::len).sum();
                if !(1..=max_total_rows).contains(&total_rows) {
                    return Err(Error::from_reason(format!(
                        "Qwen4 scheduled multi-lane Metal tree total_rows={total_rows} exceeds {max_total_rows}"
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

            // 6. Start offloaded async PLE BEFORE lane state extraction /
            //    activate_paged_seq / record_tokens / lookup_rows so `PlePool`
            //    gets an extra 0.2-0.4 ms head start before Layer 1!
            let early_pending_ple = {
                let ple_need = inner.decoder.config.ngram_size.saturating_sub(1);
                let history_tails: Vec<ple::HistoryTail> = lanes
                    .iter()
                    .map(|req| {
                        let hist = seq_history_ref(
                            inner.active_seq,
                            inner.decoder.history.as_slice(),
                            &inner.rows,
                            req.seq_id,
                        )
                        .unwrap_or(&[]);
                        ple::HistoryTail::from_slice(hist, ple_need)
                    })
                    .collect();
                let ple_refs: Vec<(&[u32], &[u32], &[i32])> = history_tails
                    .iter()
                    .zip(&final_trees)
                    .map(|(tail, tree)| {
                        (
                            tail.as_slice(),
                            tree.tokens.as_slice(),
                            tree.parent.as_slice(),
                        )
                    })
                    .collect();
                match inner.decoder.begin_async_ple_tree_lanes(&ple_refs) {
                    Ok(pending) => pending,
                    Err(err) => {
                        rollback_reservations(inner);
                        return Err(err);
                    }
                }
            };

            // Extract lane states & run ONE concatenated Metal forward pass
            // with fused single-CB acceptance consumer!
            let capture_taps =
                inner.draft.is_some() && inner.decoder.hidden_tap_layers().is_some();
            let all_greedy = per_lane_greedy.iter().all(|&g| g);
            let any_suppressed = lanes.iter().any(|req| req.suppressed_open_token.is_some());
            let use_fused_greedy =
                all_greedy && !any_suppressed && inner.decoder.supports_lm_head_greedy();
            #[cfg(any(test, feature = "test-hooks"))]
            let injected_submit_fail_seq = inner
                .draft
                .as_mut()
                .and_then(|s| s.fail_sampled_tree_submit_seq.take());
            #[cfg(not(any(test, feature = "test-hooks")))]
            let injected_submit_fail_seq: Option<SeqId> = None;

            let mut vlanes: Vec<MetalMultiLaneTreeLane<'_>> = Vec::with_capacity(num_lanes);
            let setup = (|| -> Result<()> {
                for (idx, req) in lanes.iter().enumerate() {
                    inner.activate_paged_seq(req.seq_id)?;
                    let state = inner.take_active_state(req.seq_id);
                    vlanes.push(MetalMultiLaneTreeLane {
                        seq: req.seq_id,
                        tree: &final_trees[idx],
                        state,
                        ticket: None,
                        gdn_in_place_mutated: false,
                        frontier_verified: lane_frontier_verified[idx],
                    });
                }
                Ok(())
            })();
            if let Err(err) = setup {
                drop(early_pending_ple);
                for lane in vlanes {
                    inner.rows.insert(lane.seq, lane.state);
                }
                rollback_reservations(inner);
                return Err(err);
            }

            enum ConsumerPayload {
                Whole(MxArray),
                PerLane(Vec<Result<MxArray>>),
            }

            let verify_started = Instant::now();
            let forward_res = inner.decoder.verify_lanes_tree_metal_with_ple(
                &mut vlanes,
                use_fused_greedy,
                capture_taps,
                |out: &MxArray| -> Result<MultiLaneConsumerOutput<ConsumerPayload>> {
                    if use_fused_greedy || (all_greedy && !any_suppressed) {
                        let argmax = if use_fused_greedy {
                            if out.dtype()? == DType::Int32 {
                                out.clone()
                            } else {
                                out.astype(DType::Int32)?
                            }
                        } else {
                            out.argmax(-1, Some(false))?.astype(DType::Int32)?
                        };
                        return Ok(MultiLaneConsumerOutput {
                            eval_arrays: vec![argmax.clone()],
                            eval_ctx: "qwen4::scheduled_multi_lane_tree_metal_greedy",
                            payload: ConsumerPayload::Whole(argmax),
                        });
                    }

                    let sampling_key = |cfg: SamplingConfig| -> (u32, i32, u32, u32) {
                        (
                            (cfg.temperature.unwrap_or(1.0) as f32).to_bits(),
                            cfg.top_k.unwrap_or(0),
                            (cfg.top_p.unwrap_or(1.0) as f32).to_bits(),
                            (cfg.min_p.unwrap_or(0.0) as f32).to_bits(),
                        )
                    };
                    let has_injected_submit_fail = injected_submit_fail_seq
                        .is_some_and(|bad_seq| lanes.iter().any(|req| req.seq_id == bad_seq));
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
                        && matches!(out_dtype, Some(DType::Float32 | DType::BFloat16))
                        && sampled_trees.iter().all(Option::is_some)
                        && lanes.iter().all(|req| {
                            sampling_key(req.params.sampling_config.unwrap_or_default())
                                == shared_key
                                && req.suppressed_open_token == shared_suppressed_open_token
                        });

                    let mut saved_uniforms: Vec<Option<(Vec<f32>, Vec<f32>)>> =
                        (0..num_lanes).map(|_| None).collect();
                    if batched_sampled_eligible {
                        let mut fallback_rng = rand::rng();
                        let batched_res: Result<MxArray> = (|| {
                            let masked_batched_logits;
                            let batched_logits =
                                if let Some(open_id) = shared_suppressed_open_token {
                                    masked_batched_logits = mask_suppressed_token(out, open_id)?;
                                    &masked_batched_logits
                                } else {
                                    out
                                };
                            let st_refs: Vec<&SampledVerifyTree> = sampled_trees
                                .iter()
                                .map(|st| {
                                    st.as_ref().ok_or_else(|| {
                                        Error::from_reason(
                                            "Qwen4 scheduled multi-lane Metal tree missing sampled tree",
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
                                    saved_uniforms[idx] = Some((
                                        child_uniforms.clone(),
                                        residual_uniforms.clone(),
                                    ));
                                    Ok((child_uniforms, residual_uniforms))
                                },
                            )
                        })();
                        if let Ok(drawn) = batched_res {
                            return Ok(MultiLaneConsumerOutput {
                                eval_arrays: vec![drawn.clone()],
                                eval_ctx: "qwen4::scheduled_multi_lane_tree_metal_sampled",
                                payload: ConsumerPayload::Whole(drawn),
                            });
                        }
                    }

                    // Heterogeneous greedy+sampled / differing sampling configs / fallback.
                    let mut eval_arrays = Vec::with_capacity(num_lanes);
                    let mut per_lane_arrs = Vec::with_capacity(num_lanes);
                    let mut fallback_rng = rand::rng();
                    let mut off = 0i64;
                    for (idx, req) in lanes.iter_mut().enumerate() {
                        let t_l = final_trees[idx].len() as i64;
                        let lane_off = off;
                        off += t_l;
                        let submit_res = (|| -> Result<MxArray> {
                            let lane_logits = out.slice_axis(0, lane_off, lane_off + t_l)?;
                            let masked_logits = if let Some(open_id) = req.suppressed_open_token {
                                mask_suppressed_token(&lane_logits, open_id)?
                            } else {
                                lane_logits
                            };
                            if per_lane_greedy[idx] {
                                masked_logits
                                    .argmax(-1, Some(false))?
                                    .astype(DType::Int32)
                            } else {
                                if injected_submit_fail_seq == Some(req.seq_id) {
                                    return Err(Error::from_reason(format!(
                                        "Qwen4 scheduled multi-lane Metal tree injected sampled submit error for seq {}",
                                        req.seq_id
                                    )));
                                }
                                let st = sampled_trees[idx].as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 scheduled multi-lane Metal tree missing sampled tree",
                                    )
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
                            Ok(arr) => {
                                eval_arrays.push(arr.clone());
                                per_lane_arrs.push(Ok(arr));
                            }
                            Err(err) => per_lane_arrs.push(Err(err)),
                        }
                    }
                    Ok(MultiLaneConsumerOutput {
                        eval_arrays,
                        eval_ctx: "qwen4::scheduled_multi_lane_tree_metal_accept",
                        payload: ConsumerPayload::PerLane(per_lane_arrs),
                    })
                },
                early_pending_ple,
            );

            let (consumer_payload, start_fault_epoch) = match forward_res {
                Ok(v) => v,
                Err(err) => {
                    for lane in vlanes {
                        inner.rows.insert(lane.seq, lane.state);
                    }
                    rollback_reservations(inner);
                    return Err(err);
                }
            };
            let forward_ms = verify_started.elapsed().as_secs_f64() * 1e3;

            let mut open_entries: Vec<PendingMetalMultiLaneTreeLane> =
                Vec::with_capacity(num_lanes);
            let mut any_gdn_in_place_mutated = false;
            let mut mutated_seqs: Vec<SeqId> = Vec::new();
            for (idx, mut lane) in vlanes.into_iter().enumerate() {
                let mutated = lane.gdn_in_place_mutated;
                if mutated {
                    any_gdn_in_place_mutated = true;
                    mutated_seqs.push(lane.seq);
                }
                inner.rows.insert(lane.seq, lane.state);
                let ticket = lane.ticket.take().ok_or_else(|| {
                    Error::from_reason(
                        "Qwen4 verify_lanes_tree_metal did not produce a lane ticket",
                    )
                })?;
                open_entries.push(PendingMetalMultiLaneTreeLane {
                    seq_id: lane.seq,
                    anchor_pos: lanes[idx].first_position as usize,
                    tree_len: final_trees[idx].len(),
                    ticket,
                    context_history_verified: lane_context_history_verified[idx],
                });
            }

            // 7. Single wave-level checked GPU completion BEFORE trusting
            //    readback or committing any lane!
            let mut wave_gdn_gpu_completed = false;
            if let Err(err) = inner.ensure_mutated_metal_wave_gpu_completed(
                any_gdn_in_place_mutated,
                &mut wave_gdn_gpu_completed,
                start_fault_epoch,
                &mutated_seqs,
                "qwen4::multi_lane_tree_verify_readback::sync",
                false,
            ) {
                for entry in open_entries {
                    inner.rollback_aborted_metal_tree_lane_kv(entry.seq_id, entry.tree_len);
                }
                return Err(err);
            }

            // Read back evaluated token vectors (already available from CB #4).
            let per_lane_tokens: Vec<Result<Vec<i32>>> = match (|| -> Result<Vec<Result<Vec<i32>>>> {
                match consumer_payload {
                    ConsumerPayload::Whole(arr) => {
                        let raw = arr.to_int32()?;
                        if raw.len() != total_rows {
                            return Err(Error::from_reason(format!(
                                "Qwen4 scheduled multi-lane Metal tree output len {} != total_rows {total_rows}",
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
                    }
                    ConsumerPayload::PerLane(arr_results) => {
                        let mut out_vecs = Vec::with_capacity(num_lanes);
                        for (idx, arr_res) in arr_results.into_iter().enumerate() {
                            let t_l = final_trees[idx].len();
                            let draw_res = arr_res.and_then(|arr| {
                                let raw = arr.to_int32()?;
                                if raw.len() != t_l {
                                    return Err(Error::from_reason(format!(
                                        "Qwen4 scheduled multi-lane Metal tree lane {idx} drawn len {} != tree len {t_l}",
                                        raw.len()
                                    )));
                                }
                                Ok(raw.as_ref().to_vec())
                            });
                            out_vecs.push(draw_res);
                        }
                        Ok(out_vecs)
                    }
                }
            })() {
                Ok(v) => v,
                Err(err) => {
                    if any_gdn_in_place_mutated {
                        for &seq in &mutated_seqs {
                            inner.quarantine_metal_multi_lane_seq(
                                seq,
                                format!(
                                    "verify_lanes_tree_metal readback failed after in-place GDN mutation: {}",
                                    err.reason
                                ),
                            );
                        }
                    }
                    for entry in open_entries {
                        inner.rollback_aborted_metal_tree_lane_kv(entry.seq_id, entry.tree_len);
                    }
                    return Err(err);
                }
            };

            let verify_ms = verify_started.elapsed().as_secs_f64() * 1e3;
            if let Some(slot) = inner.draft.as_mut() {
                if total_rows <= super::cost_model::MAX_WAVE_ROWS {
                    slot.cost_model.observe_verify_ctx(
                        num_lanes,
                        total_rows,
                        verify_ms,
                        max_ctx_len,
                    );
                }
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
            if used_decode_ahead && ran_dflash2 {
                if let Some(ref mut ahead) = prefetched_multi {
                    ahead.consumed = true;
                }
                for refund in &mut solo_ahead_refunds {
                    refund.consumed = true;
                }
                let _ = wait_guard.take();
            }
            inner
                .decoder
                .weights
                .live
                .record_multi_tree_verify_forward(forward_ms);

            // 8. Walk each lane's tree on CPU and register healthy pending commits.
            if inner.draft.is_none() {
                for entry in open_entries {
                    inner.rollback_aborted_metal_tree_lane_kv(entry.seq_id, entry.tree_len);
                }
                return Err(Error::from_reason(
                    "Qwen4 scheduled multi-lane Metal tree missing draft slot",
                ));
            }
            let mut results_vec: Vec<Result<ScheduledSoloTreeVerifyResult>> =
                Vec::with_capacity(num_lanes);
            let mut pending_map = HashMap::with_capacity(num_lanes);
            let mut failed_entries: Vec<PendingMetalMultiLaneTreeLane> = Vec::new();
            for (((idx, req), entry), drawn_res) in lanes
                .iter()
                .enumerate()
                .zip(open_entries)
                .zip(per_lane_tokens)
            {
                let tree = &final_trees[idx];
                let tree_nodes = tree.len();
                let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
                let lane_res: Result<ScheduledSoloTreeVerifyResult> = (|| {
                    let drawn = drawn_res?;
                    let slot = inner.draft.as_mut().ok_or_else(|| {
                        Error::from_reason(
                            "Qwen4 scheduled multi-lane Metal tree missing draft slot",
                        )
                    })?;
                    if !lane_speculative[idx] || tree_nodes == 1 {
                        let tok = drawn[0];
                        if tok < 0 {
                            return Err(Error::from_reason(format!(
                                "Qwen4 scheduled multi-lane Metal tree AR peer seq {} returned empty sampled row",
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
                        let target_argmax: Vec<u32> = drawn.iter().map(|&v| v as u32).collect();
                        let lattice = lattices[idx].as_ref().ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 scheduled multi-lane Metal tree missing lattice",
                            )
                        })?;
                        let lookup = lookups[idx].as_ref().ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 scheduled multi-lane Metal tree missing lookup",
                            )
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
                            Error::from_reason(
                                "Qwen4 scheduled multi-lane Metal tree missing lattice",
                            )
                        })?;
                        let lookup = lookups[idx].as_ref().ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 scheduled multi-lane Metal tree missing lookup",
                            )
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
            for entry in failed_entries {
                inner.rollback_aborted_metal_tree_lane_kv(entry.seq_id, entry.tree_len);
            }
            if !pending_map.is_empty()
                && let Some(slot) = inner.draft.as_mut()
            {
                slot.pending_multi_lane_tree_metal = Some(PendingScheduledMultiLaneTreeMetal {
                    wave_lanes: num_lanes,
                    any_gdn_in_place_mutated,
                    gdn_gpu_completed: wave_gdn_gpu_completed,
                    start_fault_epoch,
                    lanes: pending_map,
                });
            }
            Ok(Some(results_vec))
        })
    }

    /// Commit clamped accepted paths from an open multi-lane Metal VerifyTree
    /// wave with Track D3-C async commit flush + Stage-A eager DFlash2 context
    /// append (`append_taps_batched_store_multi`) + single-CB merged
    /// `MetalMultiLaneDecodeAhead`.
    pub(in super::super::super) fn commit_scheduled_multi_lane_verify_tree_metal(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_metal_inner(commits, None)
    }

    /// Commit clamped accepted paths from an open multi-lane Metal VerifyTree
    /// wave, filtering speculative next-cycle `MetalMultiLaneDecodeAhead` to
    /// ONLY lanes with `will_continue[i] == true` (skipping multi-lane
    /// DecodeAhead completely whenever `< 2` lanes will continue).
    pub(in super::super::super) fn commit_scheduled_multi_lane_verify_tree_metal_with_continue(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        will_continue: &[bool],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree_metal_inner(commits, Some(will_continue))
    }

    fn commit_scheduled_multi_lane_verify_tree_metal_inner(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        will_continue: Option<&[bool]>,
    ) -> Result<Vec<Result<()>>> {
        if commits.is_empty() {
            return Ok(Vec::new());
        }
        let commit_started = Instant::now();
        let mut results: Vec<Result<()>> = Vec::with_capacity(commits.len());
        let mut committed_seqs: Vec<SeqId> = Vec::with_capacity(commits.len());
        let mut target_flush_arrays: Vec<MxArray> = Vec::new();
        let mut tap_flush_by_seq: Vec<(SeqId, Vec<MxArray>)> = Vec::with_capacity(commits.len());
        let mut committed_keep_sum = 0usize;
        let mut committed_draft_accepted_sum = 0usize;
        let mut committed_lane_count = 0usize;
        let mut noncontig_count = 0usize;

        self.in_decode_pass(|inner| {
            if let Some(slot) = inner.draft.as_mut() {
                slot.metal_multi_lane_decode_ahead = None;
            }
            // Confirm wave-level GPU completion ONCE if not already verified at readback.
            let sync_check_info = inner
                .draft
                .as_ref()
                .and_then(|s| s.pending_multi_lane_tree_metal.as_ref())
                .and_then(|wave| {
                    (wave.any_gdn_in_place_mutated && !wave.gdn_gpu_completed).then(|| {
                        let mutated: Vec<SeqId> = wave
                            .lanes
                            .values()
                            .filter(|e| e.ticket.gdn_in_place_mutated)
                            .map(|e| e.seq_id)
                            .collect();
                        (wave.start_fault_epoch, mutated)
                    })
                });
            if let Some((start_fault_epoch, mutated_seqs)) = sync_check_info {
                let mut completed = false;
                if let Err(err) = inner.ensure_mutated_metal_wave_gpu_completed(
                    true,
                    &mut completed,
                    start_fault_epoch,
                    &mutated_seqs,
                    "qwen4::multi_lane_tree_commit_wait::sync",
                    false,
                ) {
                    let abort_seqs: Vec<(SeqId, usize)> = inner
                        .draft
                        .as_mut()
                        .and_then(|s| s.pending_multi_lane_tree_metal.take())
                        .map(|w| {
                            w.lanes
                                .into_values()
                                .map(|e| (e.seq_id, e.tree_len))
                                .collect()
                        })
                        .unwrap_or_default();
                    for (seq, t_l) in abort_seqs {
                        inner.rollback_aborted_metal_tree_lane_kv(seq, t_l);
                    }
                    return Err(err);
                }
                if let Some(slot) = inner.draft.as_mut()
                    && let Some(wave) = slot.pending_multi_lane_tree_metal.as_mut()
                {
                    wave.gdn_gpu_completed = true;
                }
            }

            let keep_window = inner
                .draft
                .as_ref()
                .map(|s| ring_rows(&s.model))
                .unwrap_or(0);
            let lookup_on = inner
                .draft
                .as_ref()
                .is_some_and(|s| s.lookup_enabled && metal_tree_lookup_enabled());
            let wave_lanes = inner
                .draft
                .as_ref()
                .and_then(|s| s.pending_multi_lane_tree_metal.as_ref())
                .map(|p| p.wave_lanes);
            struct PendingLaneCheckpoint {
                seq_id: SeqId,
                commit_idx: usize,
                keep: usize,
                is_noncontig: bool,
                capture: Option<(usize, super::super::super::prefix_state::Cell)>,
            }
            let mut pending_checkpoints: Vec<PendingLaneCheckpoint> = Vec::new();
            let mut committed_anchors: HashMap<SeqId, (u32, usize)> =
                HashMap::with_capacity(commits.len());
            let mut committed_will_continue: HashMap<SeqId, bool> =
                HashMap::with_capacity(commits.len());
            let mut committed_context_history_verified: HashMap<SeqId, bool> =
                HashMap::with_capacity(commits.len());
            let mut committed_lookup_meta: HashMap<SeqId, (u64, Option<usize>, usize)> =
                HashMap::with_capacity(commits.len());

            // Pre-pass A: Batch `compact_kv_path` across all >= 2 valid
            // non-contiguous lanes into ONE `mlx_inkling2_paged_kv_path_commit_batch`
            // call (at most 2 dispatches total instead of up to 8) after
            // verifying strict physical slot disjointness across lanes.
            let mut pre_compacted_seqs: HashSet<SeqId> = HashSet::new();
            let batched_kv_plan: Option<(Vec<SeqId>, Vec<i64>, Vec<i64>)> = if commits.len() >= 2
                && (crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available())
                && let Some(adapter) = inner.decoder.paged.as_ref()
                && adapter.layer_kv_pool().num_layers() > 1
                && matches!(
                    adapter.cache_dtype(),
                    mlx_paged_attn::metal::MetalDtype::BFloat16
                        | mlx_paged_attn::metal::MetalDtype::Int8
                ) {
                let mut candidate_seqs: Vec<SeqId> = Vec::with_capacity(commits.len());
                let mut seen_seqs: HashSet<SeqId> = HashSet::with_capacity(commits.len());
                let mut all_src_slots: Vec<i64> = Vec::new();
                let mut all_dst_slots: Vec<i64> = Vec::new();
                let mut seen_other_lane_slots: HashSet<i64> = HashSet::new();
                if let Some(wave) = inner
                    .draft
                    .as_ref()
                    .and_then(|s| s.pending_multi_lane_tree_metal.as_ref())
                {
                    for commit in commits {
                        let seq_id = commit.seq_id;
                        if !seen_seqs.insert(seq_id) {
                            continue;
                        }
                        let Some(pending) = wave.lanes.get(&seq_id) else {
                            continue;
                        };
                        let keep = commit.keep_nodes.len();
                        let total = pending.tree_len;
                        if keep == 0
                            || keep > total
                            || commit.keep_nodes[0] != 0
                            || commit.keep_nodes.iter().any(|&idx| idx >= total)
                            || commit.keep_nodes.windows(2).any(|w| w[0] >= w[1])
                        {
                            continue;
                        }
                        let contiguous = commit.is_contiguous_prefix
                            && commit
                                .keep_nodes
                                .iter()
                                .enumerate()
                                .all(|(idx, &n)| idx == n);
                        if contiguous {
                            continue;
                        }
                        let base = pending.ticket.base_history_len;
                        let Some(hist) = seq_history_ref(
                            inner.active_seq,
                            inner.decoder.history.as_slice(),
                            &inner.rows,
                            seq_id,
                        ) else {
                            continue;
                        };
                        if hist.len() != base {
                            continue;
                        }
                        let Some(table) = adapter.block_table_for(seq_id) else {
                            continue;
                        };
                        let recorded = table.num_tokens();
                        let Ok(anchor_u32) = u32::try_from(base) else {
                            continue;
                        };
                        let mut lane_src: Vec<i64> = Vec::with_capacity(keep);
                        let mut lane_dst: Vec<i64> = Vec::with_capacity(keep);
                        let mut lane_slots_ok = true;
                        for (d, &row) in commit.keep_nodes.iter().enumerate() {
                            if row == d {
                                continue;
                            }
                            let (Ok(row_u32), Ok(d_u32)) =
                                (u32::try_from(row), u32::try_from(d))
                            else {
                                lane_slots_ok = false;
                                break;
                            };
                            let (Some(src_pos), Some(dst_pos)) =
                                (anchor_u32.checked_add(row_u32), anchor_u32.checked_add(d_u32))
                            else {
                                lane_slots_ok = false;
                                break;
                            };
                            if src_pos >= recorded || dst_pos >= recorded {
                                lane_slots_ok = false;
                                break;
                            }
                            let (Some(s_slot), Some(d_slot)) = (
                                table.absolute_slot_index(src_pos),
                                table.absolute_slot_index(dst_pos),
                            ) else {
                                lane_slots_ok = false;
                                break;
                            };
                            if seen_other_lane_slots.contains(&s_slot)
                                || seen_other_lane_slots.contains(&d_slot)
                            {
                                lane_slots_ok = false;
                                break;
                            }
                            lane_src.push(s_slot);
                            lane_dst.push(d_slot);
                        }
                        if lane_slots_ok && !lane_src.is_empty() {
                            for &s in lane_src.iter().chain(lane_dst.iter()) {
                                seen_other_lane_slots.insert(s);
                            }
                            all_src_slots.extend_from_slice(&lane_src);
                            all_dst_slots.extend_from_slice(&lane_dst);
                            candidate_seqs.push(seq_id);
                        }
                    }
                }
                (candidate_seqs.len() >= 2 && !all_src_slots.is_empty())
                    .then_some((candidate_seqs, all_src_slots, all_dst_slots))
            } else {
                None
            };
            if let Some((candidate_seqs, all_src_slots, all_dst_slots)) = batched_kv_plan
                && let Some(adapter) = inner.decoder.paged.as_mut()
                && compact_kv_slots_batched(adapter, &all_src_slots, &all_dst_slots).is_ok()
            {
                pre_compacted_seqs.extend(candidate_seqs);
            }

            // Pre-pass B: Batch `tapped_tree_rows` `Take` across all >= 2 valid
            // non-contiguous draft lanes sharing the same wave tap buffers
            // (at most 8 `Take` dispatches total instead of up to 32!).
            let mut pre_gathered_taps_by_seq: HashMap<SeqId, Vec<MxArray>> = HashMap::new();
            if commits.len() >= 2
                && let Some(slot) = inner.draft.as_ref()
                && let Some(wave) = slot.pending_multi_lane_tree_metal.as_ref()
            {
                let mut shared_taps_arc: Option<Arc<Vec<MxArray>>> = None;
                let mut seen_tap_seqs: HashSet<SeqId> = HashSet::with_capacity(commits.len());
                let mut tap_lanes: Vec<(SeqId, usize, usize)> = Vec::with_capacity(commits.len());
                let mut all_tap_indices: Vec<i32> = Vec::new();
                for commit in commits {
                    let seq_id = commit.seq_id;
                    if !seen_tap_seqs.insert(seq_id) {
                        continue;
                    }
                    if !slot
                        .lanes
                        .get(&seq_id)
                        .is_some_and(|lane| lane.active_turn)
                    {
                        continue;
                    }
                    let Some(pending) = wave.lanes.get(&seq_id) else {
                        continue;
                    };
                    let Some(taps_arc) = pending.ticket.shared_wave_taps.as_ref() else {
                        continue;
                    };
                    if taps_arc.is_empty() {
                        continue;
                    }
                    let keep = commit.keep_nodes.len();
                    let total = pending.tree_len;
                    if keep == 0
                        || keep > total
                        || commit.keep_nodes[0] != 0
                        || commit.keep_nodes.iter().any(|&idx| idx >= total)
                        || commit.keep_nodes.windows(2).any(|w| w[0] >= w[1])
                    {
                        continue;
                    }
                    let contiguous = commit.is_contiguous_prefix
                        && commit
                            .keep_nodes
                            .iter()
                            .enumerate()
                            .all(|(idx, &n)| idx == n);
                    if contiguous {
                        continue;
                    }
                    match &shared_taps_arc {
                        None => shared_taps_arc = Some(Arc::clone(taps_arc)),
                        Some(first) if Arc::ptr_eq(first, taps_arc) => {}
                        Some(_) => continue,
                    }
                    let off = all_tap_indices.len();
                    let row_start = pending.ticket.row_start;
                    for &node in commit.keep_nodes {
                        all_tap_indices.push((row_start + node) as i32);
                    }
                    tap_lanes.push((seq_id, off, keep));
                }
                if tap_lanes.len() >= 2
                    && !all_tap_indices.is_empty()
                    && let Some(wave_taps) = shared_taps_arc
                {
                    let max_idx = all_tap_indices.iter().copied().max().unwrap_or(0) as i64;
                    let bounds_ok = wave_taps
                        .iter()
                        .all(|tap| tap.shape_at(1).is_ok_and(|rows| max_idx < rows));
                    if bounds_ok
                        && let Ok(idx_arr) = MxArray::from_int32(
                            &all_tap_indices,
                            &[all_tap_indices.len() as i64],
                        )
                    {
                        let mut per_lane_vecs: Vec<Vec<MxArray>> = (0..tap_lanes.len())
                            .map(|_| Vec::with_capacity(wave_taps.len()))
                            .collect();
                        let mut gather_ok = true;
                        for tap in wave_taps.iter() {
                            let Ok(gathered) = tap.take(&idx_arr, 1) else {
                                gather_ok = false;
                                break;
                            };
                            for (lane_vecs, &(_, off, keep)) in
                                per_lane_vecs.iter_mut().zip(&tap_lanes)
                            {
                                match gathered.slice_axis(1, off as i64, (off + keep) as i64) {
                                    Ok(slice) => lane_vecs.push(slice),
                                    Err(_) => {
                                        gather_ok = false;
                                        break;
                                    }
                                }
                            }
                            if !gather_ok {
                                break;
                            }
                        }
                        if gather_ok {
                            for ((seq_id, _, _), vecs) in tap_lanes.into_iter().zip(per_lane_vecs) {
                                pre_gathered_taps_by_seq.insert(seq_id, vecs);
                            }
                        }
                    }
                }
            }

            for (commit_idx, commit) in commits.iter().enumerate() {
                let seq_id = commit.seq_id;
                let pool_snapshot = inner
                    .decoder
                    .paged
                    .as_ref()
                    .map(
                        crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::snapshot_pending_pool_writes,
                    );
                let flush_len_before = target_flush_arrays.len();
                let res = (|| -> Result<()> {
                    let pending = inner
                        .draft
                        .as_mut()
                        .and_then(|s| s.pending_multi_lane_tree_metal.as_mut())
                        .and_then(|p| p.lanes.remove(&seq_id))
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen4 scheduled multi-lane Metal commit_tree without open verify tree for seq {seq_id}"
                            ))
                        })?;
                    let keep = commit.keep_nodes.len();
                    let total = pending.tree_len;
                    if keep == 0
                        || keep > total
                        || commit.keep_nodes[0] != 0
                        || commit.keep_nodes.iter().any(|&idx| idx >= total)
                        || commit.keep_nodes.windows(2).any(|w| w[0] >= w[1])
                    {
                        inner.rollback_aborted_metal_tree_lane_kv(seq_id, total);
                        return Err(Error::from_reason(format!(
                            "Qwen4 scheduled multi-lane Metal commit_tree invalid keep_nodes={:?} for T={total}",
                            commit.keep_nodes
                        )));
                    }
                    if let Err(err) = inner.activate_paged_seq(seq_id) {
                        inner.rollback_aborted_metal_tree_lane_kv(seq_id, total);
                        return Err(err);
                    }
                    let mut boundary_capture: Option<(
                        usize,
                        super::super::super::prefix_state::Cell,
                    )> = None;
                    if inner.decode_checkpoint_enabled() {
                        let base_len = pending.ticket.base_history_len;
                        let end_len = base_len.saturating_add(keep);
                        let stride =
                            super::super::super::Inner::bf16_decode_checkpoint_stride();
                        if base_len / stride < end_len / stride
                            && !end_len.is_multiple_of(stride)
                        {
                            let boundary = (end_len / stride) * stride;
                            let keep_b = boundary.saturating_sub(base_len);
                            if keep_b > 0
                                && keep_b <= commit.keep_nodes.len()
                                && inner.preflight_bf16_decode_checkpoint_inner(
                                    seq_id, boundary, true,
                                )
                            {
                                let grid = inner.decoder.prefill_slice_size();
                                match inner.decoder.cell_from_metal_tree_prefix(
                                    base_len,
                                    &pending.ticket.ple_tapes,
                                    &pending.ticket.gdn_tapes,
                                    &commit.keep_nodes[..keep_b],
                                    grid,
                                ) {
                                    Ok(Some(cell)) => boundary_capture = Some((boundary, cell)),
                                    Ok(None) => {}
                                    Err(err) => {
                                        crate::array::synchronize();
                                        inner.rollback_aborted_metal_tree_lane_kv(seq_id, total);
                                        inner
                                            .decoder
                                            .mark_tree_commit_failed(seq_id, err.reason.clone());
                                        return Err(err);
                                    }
                                }
                            }
                        }
                    }
                    let pending_ctx_verified = pending.context_history_verified;
                    let accepted_taps = match inner.decoder.commit_multi_lane_tree_metal_lane(
                        seq_id,
                        pending.ticket,
                        commit.keep_nodes,
                        commit.is_contiguous_prefix,
                        pre_compacted_seqs.contains(&seq_id),
                        pre_gathered_taps_by_seq.remove(&seq_id),
                        &mut target_flush_arrays,
                    ) {
                        Ok(taps) => taps,
                        Err(err) => {
                            if let Some(adapter) = inner.decoder.paged.as_mut()
                                && adapter.activate_request(seq_id).is_ok()
                                && adapter.request_tokens().len() == pending.anchor_pos + total
                            {
                                let _ = adapter.rollback_last_tokens(total as u32);
                            }
                            return Err(err);
                        }
                    };
                    inner.sync_saved_history_from_decoder();
                    if let Some(&next_anchor) = commit.emitted_tokens.last() {
                        committed_anchors.insert(seq_id, (next_anchor, inner.decoder.history.len()));
                    }
                    committed_context_history_verified.insert(seq_id, pending_ctx_verified);
                    if let Some(slot) = inner.draft.as_mut()
                        && let Some(lane) = slot.lanes.get_mut(&seq_id)
                    {
                        lane.pre_propose_rollback = None;
                        lane.context.clear_pre_propose_handles();
                        lane.metal_decode_ahead = None;
                        if lane.active_turn
                            && let Some(taps) = accepted_taps
                        {
                            tap_flush_by_seq.push((seq_id, taps.hidden.clone()));
                            lane.push_taps(vec![taps], keep_window);
                        }
                        if !commit.emitted_tokens.is_empty() && lookup_on {
                            lane.lookup_index.append(commit.emitted_tokens);
                        }
                        let synced_len = (!commit.emitted_tokens.is_empty() && lookup_on)
                            .then_some(lane.lookup_index.total_len());
                        committed_lookup_meta.insert(
                            seq_id,
                            (
                                lane.lookup_cache_salt,
                                synced_len,
                                commit.emitted_tokens.len().max(1),
                            ),
                        );
                    }
                    if let Some((boundary, cell)) = boundary_capture {
                        pending_checkpoints.push(PendingLaneCheckpoint {
                            seq_id,
                            commit_idx,
                            keep,
                            is_noncontig: !commit.is_contiguous_prefix,
                            capture: Some((boundary, cell)),
                        });
                    } else {
                        let stride =
                            super::super::super::Inner::bf16_decode_checkpoint_stride();
                        let history_len = inner.decoder.history.len();
                        if inner.decode_checkpoint_enabled()
                            && history_len > 0
                            && history_len.is_multiple_of(stride)
                            && inner.prefix_states.decode_tracks.get(&seq_id).is_some_and(|t| {
                                t.reuse
                                    && !t.is_media
                                    && t.checkpoint
                                        .is_none_or(|(_, _, prev)| history_len > prev)
                            })
                        {
                            pending_checkpoints.push(PendingLaneCheckpoint {
                                seq_id,
                                commit_idx,
                                keep,
                                is_noncontig: !commit.is_contiguous_prefix,
                                capture: None,
                            });
                        }
                    }
                    committed_seqs.push(seq_id);
                    let lane_will_continue = will_continue
                        .is_none_or(|flags| flags.get(commit_idx).copied().unwrap_or(false));
                    committed_will_continue.insert(seq_id, lane_will_continue);
                    committed_keep_sum += keep;
                    committed_draft_accepted_sum += keep.saturating_sub(1);
                    committed_lane_count += 1;
                    if !commit.is_contiguous_prefix {
                        noncontig_count += 1;
                    }
                    Ok(())
                })();
                if res.is_err() {
                    target_flush_arrays.truncate(flush_len_before);
                    if let Some(snapshot) = pool_snapshot
                        && let Some(adapter) = inner.decoder.paged.as_mut()
                    {
                        adapter.restore_pending_pool_writes(snapshot);
                    }
                }
                results.push(res);
            }

            if let Some(slot) = inner.draft.as_mut()
                && slot
                    .pending_multi_lane_tree_metal
                    .as_ref()
                    .is_some_and(|p| p.lanes.is_empty())
            {
                slot.pending_multi_lane_tree_metal = None;
            }

            let mut ahead_build_elapsed = Duration::ZERO;
            if !committed_seqs.is_empty() {
                // Determine committed lanes qualifying for Track D3-C Stage-A
                // eager DFlash2 context append.
                let mut eager_ready: Vec<(SeqId, Vec<u32>)> = Vec::new();
                if let Some(slot) = inner.draft.as_ref() {
                    let expected_taps = slot.model.config.target_layers.len();
                    let active_seq = inner.active_seq;
                    let decoder_history = inner.decoder.history.as_slice();
                    let rows_map = &inner.rows;
                    for &seq_id in &committed_seqs {
                        let Some(history) =
                            seq_history_ref(active_seq, decoder_history, rows_map, seq_id)
                        else {
                            continue;
                        };
                        let Some(lane) = slot.lanes.get(&seq_id).filter(|l| l.active_turn) else {
                            continue;
                        };
                        let ctx_len = usize::try_from(lane.context.logical_len()).ok();
                        if lane.pending_taps.len() == 1
                            && let Some(base) = ctx_len
                            && base < history.len()
                            && {
                                if committed_context_history_verified
                                    .get(&seq_id)
                                    .copied()
                                    .unwrap_or(false)
                                {
                                    let tok_hist = lane.context.token_history();
                                    tok_hist.len() == base
                                        && (base == 0 || tok_hist.last() == history.get(base - 1))
                                } else {
                                    lane.context.token_history() == &history[..base]
                                }
                            }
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

                // Steady-state fast path (no decode checkpoint boundary and at
                // least one eager draft lane) — ONE SINGLE merged CB for
                // `[target_flush_arrays, pool_writes, non_eager_taps,
                // fallback_tap_seqs, draft_flush, cands..., scores...]`:
                // - Builds compiled context append (`append_taps_batched_store_multi`)
                //   AND, when `>= 2` continuing lanes qualify (`will_continue == true`),
                //   builds next-cycle batched 5L DFlash2
                //   `propose_tree_lattice_arrays_batched_graph_only`
                //   lazily BEFORE submitting anything to MLX.
                // - If `propose` graph build fails BEFORE calling `async_eval`:
                //   restore pre-propose handles and submit `[target_flush_arrays,
                //   pool_writes, non_eager_taps, fallback_tap_seqs, draft_flush]`
                //   cleanly in ONE CB.
                // - If `with_fail_next_eager_draft_async_eval` injects a synthetic
                //   failure BEFORE MLX runs: restore pre-propose + append rollbacks
                //   and fall through to the dedicated target-only flush so existing
                //   fault-isolation invariants stay intact.
                // - If a REAL `async_eval` fails after target commit writes were
                //   included in the eval list: NEVER swallow it — restore draft
                //   lanes, synchronize, discard pending commit/pool writes,
                //   quarantine EVERY owner, and fail closed (`Err`).
                let mut merged_submitted = false;
                let mut fallback_tap_seqs: Vec<SeqId> = Vec::new();
                if pending_checkpoints.is_empty()
                    && !eager_ready.is_empty()
                    && let Some(slot) = inner.draft.as_mut()
                {
                    let decoder = &mut inner.decoder;
                    let model = Arc::clone(&slot.model);
                    let mut extracted: Vec<(
                        SeqId,
                        super::DraftLane,
                        Vec<u32>,
                        DFlash2AppendRollback,
                    )> = Vec::with_capacity(eager_ready.len());
                    for &(seq, ref kept_tokens) in &eager_ready {
                        if let Some(lane) = slot.lanes.remove(&seq) {
                            match lane.context.snapshot_for_append_lazy(kept_tokens.len()) {
                                Ok(rb) => {
                                    extracted.push((seq, lane, kept_tokens.clone(), rb));
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        "Qwen4Exp draft: Metal eager commit snapshot failed for seq {seq} ({err}); deferring to next wave"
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
                            "dflash2::snapshot_for_commit_eager_append_metal",
                        ) {
                            tracing::warn!(
                                "Qwen4Exp draft: Metal eager commit rollback materialization failed ({err}); falling back to target-only commit"
                            );
                            for (seq, lane, ..) in extracted {
                                slot.lanes.insert(seq, lane);
                                fallback_tap_seqs.push(seq);
                            }
                        } else {
                            let batch_res = {
                                let mut lane_taps: Vec<&[MxArray]> =
                                    Vec::with_capacity(extracted.len());
                                let mut refs: Vec<(&mut DFlash2ContextCache, &[u32])> =
                                    Vec::with_capacity(extracted.len());
                                for (_, lane, toks, _) in &mut extracted {
                                    lane_taps.push(lane.pending_taps[0].hidden.as_slice());
                                    refs.push((&mut lane.context, toks.as_slice()));
                                }
                                model.append_taps_batched_store_multi(&lane_taps, &mut refs)
                            };
                            match batch_res {
                                Ok(()) => {
                                    // Build optional next-cycle batched 5L DFlash2 lattice lazily
                                    // ONLY for lanes with `will_continue == true` (skipping
                                    // multi-lane DecodeAhead whenever `< 2` lanes continue).
                                    let draft_slots = model.config.block_size;
                                    #[cfg(any(test, feature = "test-hooks"))]
                                    let hooks_clear = slot.forced.is_none()
                                        && slot.drawn.is_none()
                                        && slot.drawn_once.is_none()
                                        && slot.confidence.is_none()
                                        && !slot.capture_context
                                        && slot.fail_at.is_none();
                                    #[cfg(not(any(test, feature = "test-hooks")))]
                                    let hooks_clear = true;
                                    let direct_metal = decoder
                                        .weights
                                        .direct_identity_ready(decoder.config.num_hidden_layers)
                                        && crate::engine::persistence::compiled_forward_backend_available();
                                    let vocab_size = decoder.config.vocab_size;
                                    let ctx_window = decoder.context_window;
                                    let ahead_meta: Vec<(usize, SeqId, u32, usize)> = extracted
                                        .iter()
                                        .enumerate()
                                        .filter_map(|(idx, (seq, ..))| {
                                            if !committed_will_continue
                                                .get(seq)
                                                .copied()
                                                .unwrap_or(false)
                                            {
                                                return None;
                                            }
                                            committed_anchors.get(seq).copied().and_then(
                                                |(anchor, pos)| {
                                                    ((anchor as usize) < vocab_size
                                                        && pos < ctx_window)
                                                        .then_some((idx, *seq, anchor, pos))
                                                },
                                            )
                                        })
                                        .collect();
                                    let ahead_lanes_count = ahead_meta.len();
                                    let ahead_max_ctx_len = ahead_meta
                                        .iter()
                                        .map(|&(_, _, _, pos)| pos)
                                        .max()
                                        .unwrap_or(0);
                                    let hysteresis_skips = ahead_lanes_count >= 2
                                        && slot.tree_fixed_max_nodes.is_none()
                                        && metal_tree_fixed_max_nodes().is_none()
                                        && slot
                                            .hysteresis
                                            .is_in_ar(ahead_lanes_count, ahead_max_ctx_len)
                                        && slot
                                            .hysteresis
                                            .cooldown_remaining(
                                                ahead_lanes_count,
                                                ahead_max_ctx_len,
                                            )
                                            > 0;

                                    let mut ahead_pairs: Vec<(
                                        SeqId,
                                        u32,
                                        usize,
                                        MxArray,
                                        MxArray,
                                    )> = Vec::new();
                                    let mut ahead_started_opt: Option<Instant> = None;
                                    if ahead_lanes_count >= 2
                                        && draft_slots > 0
                                        && direct_metal
                                        && slot.tree_enabled
                                        && hooks_clear
                                        && !hysteresis_skips
                                    {
                                        let ahead_started = Instant::now();
                                        let anchors: Vec<u32> = ahead_meta
                                            .iter()
                                            .map(|&(_, _, anchor, _)| anchor)
                                            .collect();
                                        let _ = decoder.prefetch_window_rows(&anchors, &[], true);
                                        let pairs = {
                                            let mut ctx_refs: Vec<&mut DFlash2ContextCache> =
                                                Vec::with_capacity(ahead_meta.len());
                                            let mut next_ahead = 0usize;
                                            for (idx, (_, lane, _, _)) in
                                                extracted.iter_mut().enumerate()
                                            {
                                                if next_ahead < ahead_meta.len()
                                                    && ahead_meta[next_ahead].0 == idx
                                                {
                                                    lane.context.save_pre_propose_handles();
                                                    ctx_refs.push(&mut lane.context);
                                                    next_ahead += 1;
                                                }
                                            }
                                            model.propose_tree_lattice_arrays_batched_graph_only(
                                                &mut decoder.draft_view_with_limit(None),
                                                &mut ctx_refs,
                                                &anchors,
                                                draft_slots,
                                            )
                                        };
                                        let mut propose_ok = pairs.len() == ahead_meta.len()
                                            && pairs.iter().all(Result::is_ok);
                                        if propose_ok {
                                            ahead_pairs.reserve(ahead_meta.len());
                                            for (&(_, seq, anchor, pos), pair_res) in
                                                ahead_meta.iter().zip(pairs)
                                            {
                                                if let Ok((cands, scores)) = pair_res {
                                                    ahead_pairs.push((
                                                        seq, anchor, pos, cands, scores,
                                                    ));
                                                } else {
                                                    propose_ok = false;
                                                    break;
                                                }
                                            }
                                        }
                                        if propose_ok && !ahead_pairs.is_empty() {
                                            ahead_started_opt = Some(ahead_started);
                                        } else {
                                            // Propose graph build failed BEFORE `async_eval`:
                                            // nothing has been submitted yet; restore pre-propose
                                            // handles and still flush commit + draft append cleanly
                                            // in the single CB below.
                                            tracing::warn!(
                                                "Qwen4Exp draft: multi-lane Metal DecodeAhead propose build failed; restoring pre-propose handles and flushing commit + draft append"
                                            );
                                            ahead_pairs.clear();
                                            for &(idx, ..) in &ahead_meta {
                                                extracted[idx].1.context.restore_pre_propose_handles();
                                            }
                                        }
                                    }

                                    // Check synthetic fault injection BEFORE calling MLX `async_eval`.
                                    if let Err(err) = submit_eager_draft_flush_metal(&[]) {
                                        tracing::warn!(
                                            "Qwen4Exp draft: Metal commit synthetic eager draft flush failure ({err}); restoring draft rollbacks and flushing target commit alone"
                                        );
                                        slot.metal_multi_lane_decode_ahead = None;
                                        for (seq, mut lane, _, rb) in extracted {
                                            lane.context.restore_pre_propose_handles();
                                            if let Err(rb_err) =
                                                lane.context.restore_append_rollback(rb)
                                            {
                                                tracing::warn!(
                                                    "Qwen4Exp draft: Metal eager commit rollback failed for seq {seq} ({rb_err}); resetting draft context"
                                                );
                                                lane.context.reset();
                                            }
                                            slot.lanes.insert(seq, lane);
                                            fallback_tap_seqs.push(seq);
                                        }
                                    } else {
                                        // ONE SINGLE merged CB: `[target_flush_arrays, pool_writes,
                                        // non_eager_taps, fallback_tap_seqs, draft_flush, cands...,
                                        // scores...]` with DecodeAhead outputs placed LAST for MLX
                                        // LIFO execution order.
                                        let (submit_res, submitted_target, had_pool_writes) = {
                                            let pool_writes = decoder
                                                .paged
                                                .as_ref()
                                                .map(
                                                    crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                                                )
                                                .unwrap_or_default();
                                            let had_pool_writes = !pool_writes.is_empty();
                                            let mut draft_flush: Vec<&MxArray> =
                                                Vec::with_capacity(extracted.len() * 12);
                                            for (_, lane, _, _) in &extracted {
                                                lane.context.collect_arrays(&mut draft_flush);
                                            }
                                            let cap = target_flush_arrays.len()
                                                + pool_writes.len()
                                                + non_eager_taps.len() * 8
                                                + fallback_tap_seqs.len() * 8
                                                + draft_flush.len()
                                                + ahead_pairs.len() * 2;
                                            let mut merged_refs: Vec<&MxArray> =
                                                Vec::with_capacity(cap);
                                            let mut seen: HashSet<usize> =
                                                HashSet::with_capacity(cap);
                                            // Reserve DecodeAhead output pointers up front so they
                                            // appear unconditionally LAST.
                                            for (_, _, _, cands, scores) in &ahead_pairs {
                                                seen.insert(cands.as_raw_ptr() as usize);
                                                seen.insert(scores.as_raw_ptr() as usize);
                                            }
                                            let mut submitted_target = had_pool_writes;
                                            for a in
                                                target_flush_arrays.iter().chain(pool_writes.iter())
                                            {
                                                submitted_target = true;
                                                if seen.insert(a.as_raw_ptr() as usize) {
                                                    merged_refs.push(a);
                                                }
                                            }
                                            for (_, rows) in &non_eager_taps {
                                                for a in rows {
                                                    submitted_target = true;
                                                    if seen.insert(a.as_raw_ptr() as usize) {
                                                        merged_refs.push(a);
                                                    }
                                                }
                                            }
                                            if !fallback_tap_seqs.is_empty() {
                                                for (seq_id, rows) in &eager_tap_fallback {
                                                    if fallback_tap_seqs.contains(seq_id) {
                                                        for a in rows {
                                                            submitted_target = true;
                                                            if seen.insert(a.as_raw_ptr() as usize)
                                                            {
                                                                merged_refs.push(a);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            for &a in &draft_flush {
                                                push_unique_unevaluated(
                                                    a,
                                                    &mut merged_refs,
                                                    &mut seen,
                                                );
                                            }
                                            let mut tail_seen: HashSet<usize> =
                                                HashSet::with_capacity(ahead_pairs.len() * 2);
                                            for (_, _, _, cands, scores) in &ahead_pairs {
                                                if tail_seen.insert(cands.as_raw_ptr() as usize) {
                                                    merged_refs.push(cands);
                                                }
                                                if tail_seen.insert(scores.as_raw_ptr() as usize) {
                                                    merged_refs.push(scores);
                                                }
                                            }
                                            let submit_ctx = if !ahead_pairs.is_empty() {
                                                "qwen4::multi_lane_tree_decode_ahead"
                                            } else {
                                                "qwen4::draft::eager_append_batched_metal"
                                            };
                                            let res = if decoder.has_new_tree_commit_pool_fault() {
                                                Err(Error::from_reason(
                                                    "paged KV adapter already hit a GPU sync fault before multi-lane tree commit",
                                                ))
                                            } else if !merged_refs.is_empty() {
                                                MxArray::async_eval_arrays_with_context(
                                                    &merged_refs,
                                                    submit_ctx,
                                                )
                                            } else {
                                                Ok(())
                                            };
                                            drop(merged_refs);
                                            drop(draft_flush);
                                            (res, submitted_target, had_pool_writes)
                                        };

                                        match submit_res {
                                            Ok(()) => {
                                                if let Some(adapter) = decoder.paged.as_mut() {
                                                    adapter.mark_pending_pool_writes_submitted();
                                                }
                                                if submitted_target {
                                                    decoder.record_pending_tree_commit_seqs(
                                                        &committed_seqs,
                                                    );
                                                    if had_pool_writes {
                                                        decoder
                                                            .has_submitted_tree_commit_pool_writes =
                                                            true;
                                                        decoder
                                                            .record_pending_tree_commit_pool_fault_epoch();
                                                    }
                                                }
                                                for (_, lane, _, _) in &mut extracted {
                                                    lane.pending_taps.clear();
                                                    lane.pre_propose_rollback = None;
                                                    lane.context.clear_pre_propose_handles();
                                                    lane.metal_decode_ahead = None;
                                                }
                                                if !ahead_pairs.is_empty()
                                                    && let Some(ahead_started) = ahead_started_opt
                                                {
                                                    let build_elapsed = ahead_started.elapsed();
                                                    let mut entries =
                                                        HashMap::with_capacity(ahead_pairs.len());
                                                    for (seq, anchor, committed, cands, scores) in
                                                        ahead_pairs
                                                    {
                                                        let (
                                                            cache_salt,
                                                            lookup_synced_len,
                                                            lookup_tail_len,
                                                        ) = committed_lookup_meta
                                                            .get(&seq)
                                                            .copied()
                                                            .unwrap_or((0, None, 1));
                                                        entries.insert(
                                                            seq,
                                                            MetalMultiLaneDecodeAheadEntry {
                                                                anchor,
                                                                committed,
                                                                cands,
                                                                scores,
                                                                cache_salt,
                                                                lookup_synced_len,
                                                                lookup_tail_len,
                                                                frontier_verified: true,
                                                                context_history_verified: true,
                                                            },
                                                        );
                                                    }
                                                    slot.metal_multi_lane_decode_ahead =
                                                        Some(MetalMultiLaneDecodeAhead {
                                                            draft_slots,
                                                            build_elapsed,
                                                            live: Arc::clone(
                                                                &decoder.weights.live,
                                                            ),
                                                            consumed: false,
                                                            entries,
                                                        });
                                                    ahead_build_elapsed = build_elapsed;
                                                }
                                                for (seq, lane, _, _) in extracted {
                                                    slot.lanes.insert(seq, lane);
                                                }
                                                merged_submitted = true;
                                            }
                                            Err(err) => {
                                                slot.metal_multi_lane_decode_ahead = None;
                                                for (seq, mut lane, _, rb) in extracted {
                                                    lane.context.restore_pre_propose_handles();
                                                    if let Err(rb_err) =
                                                        lane.context.restore_append_rollback(rb)
                                                    {
                                                        tracing::warn!(
                                                            "Qwen4Exp draft: Metal eager commit rollback failed for seq {seq} ({rb_err}); resetting draft context"
                                                        );
                                                        lane.context.reset();
                                                    }
                                                    slot.lanes.insert(seq, lane);
                                                    fallback_tap_seqs.push(seq);
                                                }
                                                if submitted_target
                                                    || decoder.has_pending_tree_commit()
                                                {
                                                    tracing::warn!(
                                                        "Qwen4Exp draft: Metal merged multi-lane commit async_eval failed ({err}); quarantining all committed owners"
                                                    );
                                                    let existing_owners = decoder
                                                        .pending_tree_commit_owners()
                                                        .to_vec();
                                                    crate::array::synchronize();
                                                    if let Some(adapter) = decoder.paged.as_mut() {
                                                        adapter.discard_pending_pool_writes();
                                                    }
                                                    decoder.discard_pending_tree_commit();
                                                    for owner in existing_owners {
                                                        decoder.mark_tree_commit_failed(
                                                            owner,
                                                            err.reason.clone(),
                                                        );
                                                    }
                                                    for &seq_id in &committed_seqs {
                                                        decoder.mark_tree_commit_failed(
                                                            seq_id,
                                                            err.reason.clone(),
                                                        );
                                                    }
                                                    return Err(err);
                                                }
                                                if let Err(sync_err) = crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                                                    "qwen4::draft::merged_multi_err_sync",
                                                ) {
                                                    crate::array::synchronize();
                                                    for &seq_id in &committed_seqs {
                                                        decoder.mark_tree_commit_failed(
                                                            seq_id,
                                                            sync_err.reason.clone(),
                                                        );
                                                    }
                                                    return Err(sync_err);
                                                }
                                                tracing::warn!(
                                                    "Qwen4Exp draft: Metal draft-only eager commit async_eval failed ({err}); restored draft rollbacks and falling back to target flush"
                                                );
                                            }
                                        }
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        "Qwen4Exp draft: Metal eager commit append_batched failed ({err}); restoring draft rollbacks and flushing target commit alone"
                                    );
                                    for (seq, mut lane, _, rb) in extracted {
                                        if let Err(rb_err) =
                                            lane.context.restore_append_rollback(rb)
                                        {
                                            tracing::warn!(
                                                "Qwen4Exp draft: Metal eager commit rollback failed for seq {seq} ({rb_err}); resetting draft context"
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

                if !merged_submitted {
                    // 1. Flush target commit writes (PLE conv + QSA index planes + KV
                    //    compaction pool writes + non-eager / fallback taps).
                    //    When `pending_checkpoints` is non-empty, we immediately confirm
                    //    them synchronously below, so queue the lazy handles directly
                    //    into `pending_tree_commit_flush` instead of issuing an extra
                    //    `async_eval` CB split right before the blocking eval + active-
                    //    stream sync.
                    if !pending_checkpoints.is_empty() {
                        let had_pool_writes = inner
                            .decoder
                            .paged
                            .as_ref()
                            .is_some_and(|a| !a.pending_pool_write_arrays_for_eval().is_empty());
                        let mut seen: HashSet<usize> = HashSet::new();
                        for a in &target_flush_arrays {
                            if seen.insert(a.as_raw_ptr() as usize) {
                                inner.decoder.pending_tree_commit_flush.push(a.clone());
                            }
                        }
                        for (_, rows) in &non_eager_taps {
                            for a in rows {
                                if seen.insert(a.as_raw_ptr() as usize) {
                                    inner.decoder.pending_tree_commit_flush.push(a.clone());
                                }
                            }
                        }
                        if !fallback_tap_seqs.is_empty() {
                            for (seq_id, rows) in &eager_tap_fallback {
                                if fallback_tap_seqs.contains(seq_id) {
                                    for a in rows {
                                        if seen.insert(a.as_raw_ptr() as usize) {
                                            inner.decoder.pending_tree_commit_flush.push(a.clone());
                                        }
                                    }
                                }
                            }
                        }
                        if !seen.is_empty() || had_pool_writes {
                            inner
                                .decoder
                                .record_pending_tree_commit_seqs(&committed_seqs);
                            if had_pool_writes {
                                inner.decoder.has_deferred_tree_commit_pool_writes = true;
                                inner.decoder.record_pending_tree_commit_pool_fault_epoch();
                            }
                        }
                    } else {
                        let target_flush_res = (|| -> Result<(bool, bool)> {
                            let pool_writes = inner
                                .decoder
                                .paged
                                .as_ref()
                                .map(
                                    crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                                )
                                .unwrap_or_default();
                            let had_pool_writes = !pool_writes.is_empty();
                            let cap = target_flush_arrays.len()
                                + pool_writes.len()
                                + non_eager_taps.len() * 8
                                + fallback_tap_seqs.len() * 8;
                            let mut target_refs: Vec<&MxArray> = Vec::with_capacity(cap);
                            let mut seen: HashSet<usize> = HashSet::with_capacity(cap);
                            for a in target_flush_arrays.iter().chain(pool_writes.iter()) {
                                if seen.insert(a.as_raw_ptr() as usize) {
                                    target_refs.push(a);
                                }
                            }
                            for (_, rows) in &non_eager_taps {
                                for a in rows {
                                    if seen.insert(a.as_raw_ptr() as usize) {
                                        target_refs.push(a);
                                    }
                                }
                            }
                            if !fallback_tap_seqs.is_empty() {
                                for (seq_id, rows) in &eager_tap_fallback {
                                    if fallback_tap_seqs.contains(seq_id) {
                                        for a in rows {
                                            if seen.insert(a.as_raw_ptr() as usize) {
                                                target_refs.push(a);
                                            }
                                        }
                                    }
                                }
                            }
                            let submitted_any = !target_refs.is_empty();
                            if submitted_any {
                                MxArray::flush_graph_barrier_with_context(
                                    &target_refs,
                                    "qwen4::draft::commit_multi_lane_tree_metal",
                                )?;
                            }
                            if let Some(adapter) = inner.decoder.paged.as_mut() {
                                adapter.mark_pending_pool_writes_submitted();
                            }
                            Ok((submitted_any, had_pool_writes))
                        })();
                        match target_flush_res {
                            Ok((submitted_any, had_pool_writes)) => {
                                if submitted_any || had_pool_writes {
                                    inner
                                        .decoder
                                        .record_pending_tree_commit_seqs(&committed_seqs);
                                    if had_pool_writes {
                                        inner.decoder.has_submitted_tree_commit_pool_writes = true;
                                        inner.decoder.record_pending_tree_commit_pool_fault_epoch();
                                    }
                                }
                            }
                            Err(err) => {
                                crate::array::synchronize();
                                if let Some(adapter) = inner.decoder.paged.as_mut() {
                                    adapter.discard_pending_pool_writes();
                                }
                                inner.decoder.discard_pending_tree_commit();
                                for &seq_id in &committed_seqs {
                                    inner
                                        .decoder
                                        .mark_tree_commit_failed(seq_id, err.reason.clone());
                                }
                                return Err(err);
                            }
                        }
                    }

                    if !pending_checkpoints.is_empty() {
                        if inner.decoder.has_pending_tree_commit() {
                            let owners = inner.decoder.pending_tree_commit_owners().to_vec();
                            if let Err(err) = inner
                                .decoder
                                .eval_pending_tree_commit_active_stream(
                                    "qwen4::prefix::multi_lane_tree_checkpoint",
                                )
                            {
                                crate::array::synchronize();
                                if let Some(adapter) = inner.decoder.paged.as_mut() {
                                    adapter.discard_pending_pool_writes();
                                }
                                inner.decoder.discard_pending_tree_commit();
                                for owner in owners {
                                    inner
                                        .decoder
                                        .mark_tree_commit_failed(owner, err.reason.clone());
                                }
                                for &seq_id in &committed_seqs {
                                    inner
                                        .decoder
                                        .mark_tree_commit_failed(seq_id, err.reason.clone());
                                }
                                return Err(err);
                            }
                        }
                        let mut failed_ckpt_seqs: Vec<SeqId> = Vec::new();
                        let prev_active = inner.active_seq;
                        for ckpt in pending_checkpoints {
                            let seq_id = ckpt.seq_id;
                            if inner.decoder.check_tree_commit_failed(seq_id).is_err() {
                                continue;
                            }
                            let ckpt_res = inner.activate_paged_seq(seq_id).and_then(|()| {
                                if let Some((boundary, cell)) = ckpt.capture {
                                    inner.store_bf16_decode_checkpoint_checked_inner(
                                        seq_id, boundary, cell, true,
                                    )
                                } else {
                                    inner.maybe_capture_bf16_decode_checkpoint_checked(seq_id)
                                }
                            });
                            if let Err(err) = ckpt_res {
                                crate::array::synchronize();
                                inner
                                    .decoder
                                    .mark_tree_commit_failed(seq_id, err.reason.clone());
                                results[ckpt.commit_idx] = Err(err);
                                committed_seqs.retain(|&s| s != seq_id);
                                committed_keep_sum = committed_keep_sum.saturating_sub(ckpt.keep);
                                committed_draft_accepted_sum = committed_draft_accepted_sum
                                    .saturating_sub(ckpt.keep.saturating_sub(1));
                                committed_lane_count = committed_lane_count.saturating_sub(1);
                                if ckpt.is_noncontig {
                                    noncontig_count = noncontig_count.saturating_sub(1);
                                }
                                failed_ckpt_seqs.push(seq_id);
                            }
                        }
                        if let Some(prev) = prev_active
                            && inner.active_seq != Some(prev)
                        {
                            let _ = inner.activate_paged_seq(prev);
                        }
                        if !failed_ckpt_seqs.is_empty() {
                            eager_ready.retain(|(seq_id, _)| !failed_ckpt_seqs.contains(seq_id));
                        }

                        // 2. Post-checkpoint eager DFlash2 context append.
                        let mut ckpt_fallback_tap_seqs: Vec<SeqId> = Vec::new();
                        if !eager_ready.is_empty()
                            && let Some(slot) = inner.draft.as_mut()
                        {
                            let decoder = &mut inner.decoder;
                            let model = Arc::clone(&slot.model);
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
                                                "Qwen4Exp draft: Metal eager commit snapshot failed for seq {seq} ({err}); deferring to next wave"
                                            );
                                            slot.lanes.insert(seq, lane);
                                            ckpt_fallback_tap_seqs.push(seq);
                                        }
                                    }
                                }
                            }
                            if !extracted.is_empty() {
                                let rb_refs: Vec<&DFlash2AppendRollback> =
                                    extracted.iter().map(|(_, _, _, rb)| rb).collect();
                                if let Err(err) = DFlash2ContextCache::materialize_append_rollbacks(
                                    &rb_refs,
                                    "dflash2::snapshot_for_commit_eager_append_metal",
                                ) {
                                    tracing::warn!(
                                        "Qwen4Exp draft: Metal eager commit rollback materialization failed ({err}); deferring to next wave"
                                    );
                                    for (seq, lane, ..) in extracted {
                                        slot.lanes.insert(seq, lane);
                                        ckpt_fallback_tap_seqs.push(seq);
                                    }
                                } else {
                                    let batch_res = {
                                        let mut lane_taps: Vec<&[MxArray]> =
                                            Vec::with_capacity(extracted.len());
                                        let mut refs: Vec<(&mut DFlash2ContextCache, &[u32])> =
                                            Vec::with_capacity(extracted.len());
                                        for (_, lane, toks, _) in &mut extracted {
                                            lane_taps.push(lane.pending_taps[0].hidden.as_slice());
                                            refs.push((&mut lane.context, toks.as_slice()));
                                        }
                                        model.append_taps_batched_store_multi(&lane_taps, &mut refs)
                                    };
                                    let draft_res = batch_res.and_then(|()| {
                                        let mut draft_flush: Vec<&MxArray> = Vec::new();
                                        for (_, lane, _, _) in &extracted {
                                            lane.context.collect_arrays(&mut draft_flush);
                                        }
                                        if let Err(err) =
                                            submit_eager_draft_flush_metal(&draft_flush)
                                        {
                                            match crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                                                "qwen4::draft::eager_flush_err_sync",
                                            ) {
                                                Ok(()) => {
                                                    if !decoder.has_deferred_tree_commit_writes() {
                                                        if decoder.has_new_tree_commit_pool_fault()
                                                        {
                                                            let owners = decoder
                                                                .pending_tree_commit_owners()
                                                                .to_vec();
                                                            decoder.discard_pending_tree_commit();
                                                            for owner in owners {
                                                                decoder.mark_tree_commit_failed(
                                                                    owner,
                                                                    "paged KV adapter hit a GPU sync fault during multi-lane tree commit".to_string(),
                                                                );
                                                            }
                                                        } else {
                                                            decoder
                                                                .clear_pending_tree_commit_confirmed();
                                                        }
                                                    }
                                                }
                                                Err(sync_err) => {
                                                    let owners = decoder
                                                        .pending_tree_commit_owners()
                                                        .to_vec();
                                                    crate::array::synchronize();
                                                    decoder.discard_pending_tree_commit();
                                                    for owner in owners {
                                                        decoder.mark_tree_commit_failed(
                                                            owner,
                                                            sync_err.reason.clone(),
                                                        );
                                                    }
                                                }
                                            }
                                            return Err(err);
                                        }
                                        Ok(())
                                    });
                                    match draft_res {
                                        Ok(()) => {
                                            for (seq, mut lane, _, _) in extracted {
                                                lane.pending_taps.clear();
                                                lane.pre_propose_rollback = None;
                                                lane.context.clear_pre_propose_handles();
                                                slot.lanes.insert(seq, lane);
                                            }
                                        }
                                        Err(err) => {
                                            tracing::warn!(
                                                "Qwen4Exp draft: Metal eager commit append_batched failed ({err}); restoring draft rollbacks and keeping pending_taps"
                                            );
                                            for (seq, mut lane, _, rb) in extracted {
                                                if let Err(rb_err) =
                                                    lane.context.restore_append_rollback(rb)
                                                {
                                                    tracing::warn!(
                                                        "Qwen4Exp draft: Metal eager commit rollback failed for seq {seq} ({rb_err}); resetting draft context"
                                                    );
                                                    lane.context.reset();
                                                }
                                                slot.lanes.insert(seq, lane);
                                                ckpt_fallback_tap_seqs.push(seq);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !ckpt_fallback_tap_seqs.is_empty() {
                            let mut fallback_flush: Vec<&MxArray> = Vec::new();
                            for (seq_id, rows) in &eager_tap_fallback {
                                if ckpt_fallback_tap_seqs.contains(seq_id) {
                                    fallback_flush.extend(rows.iter());
                                }
                            }
                            if !fallback_flush.is_empty() {
                                let _ = MxArray::flush_graph_barrier_with_context(
                                    &fallback_flush,
                                    "qwen4::draft::eager_append_tap_fallback_metal",
                                );
                            }
                        }
                    }
                }
            }

            let commit_ms = commit_started
                .elapsed()
                .saturating_sub(ahead_build_elapsed)
                .as_secs_f64()
                * 1e3;
            if committed_lane_count > 0
                && let Some(lanes_cnt) = wave_lanes
                && let Some(slot) = inner.draft.as_mut()
            {
                slot.multi_tree_stats.record_commit(
                    lanes_cnt,
                    committed_keep_sum,
                    committed_lane_count,
                    noncontig_count,
                    commit_ms,
                );
            }
            if committed_lane_count > 0 && wave_lanes.is_some() {
                inner
                    .decoder
                    .weights
                    .live
                    .record_multi_tree_commit(commit_ms);
                if let Some(lanes_cnt) = wave_lanes {
                    inner
                        .decoder
                        .weights
                        .live
                        .record_multi_tree_accepted(lanes_cnt, committed_draft_accepted_sum);
                }
            }
            Ok(results)
        })
    }

    /// Test-only access to an open multi-lane Metal verify-tree lane's node
    /// tokens, for deterministic partial-boundary capture tests.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn pending_multi_lane_tree_tokens_for_test(&self, seq: SeqId) -> Option<Vec<u32>> {
        self.draft
            .as_ref()?
            .pending_multi_lane_tree_metal
            .as_ref()?
            .lanes
            .get(&seq)
            .map(|entry| entry.ticket.tree_tokens.clone())
    }

    /// Abort uncommitted scheduled multi-lane Metal VerifyTree entries for
    /// `seq_ids`, verifying wave GPU completion once if any mutated lane is
    /// still unconfirmed, quarantining ONLY faulted mutated lanes, and rolling
    /// back `record_tokens` for the aborted lanes while preserving healthy peers.
    pub(in super::super::super) fn abort_scheduled_multi_lane_verify_tree_metal(
        &mut self,
        seq_ids: &[SeqId],
    ) {
        if seq_ids.is_empty() {
            return;
        }
        let mut to_abort: Vec<PendingMetalMultiLaneTreeLane> = Vec::new();
        let mut needs_sync_info: Option<(u64, Vec<SeqId>)> = None;
        if let Some(slot) = self.draft.as_mut() {
            for &seq_id in seq_ids {
                slot.clear_multi_lane_decode_ahead_for(seq_id);
                if let Some(lane) = slot.lanes.get_mut(&seq_id) {
                    lane.metal_decode_ahead = None;
                }
            }
            if let Some(pending) = slot.pending_multi_lane_tree_metal.as_mut() {
                let matches_any = seq_ids.iter().any(|seq| pending.lanes.contains_key(seq));
                if matches_any && pending.any_gdn_in_place_mutated && !pending.gdn_gpu_completed {
                    let mutated: Vec<SeqId> = pending
                        .lanes
                        .values()
                        .filter(|e| e.ticket.gdn_in_place_mutated)
                        .map(|e| e.seq_id)
                        .collect();
                    needs_sync_info = Some((pending.start_fault_epoch, mutated));
                }
                for &seq_id in seq_ids {
                    if let Some(entry) = pending.lanes.remove(&seq_id) {
                        to_abort.push(entry);
                    }
                }
                if pending.lanes.is_empty() {
                    slot.pending_multi_lane_tree_metal = None;
                }
            }
        }
        if to_abort.is_empty() {
            return;
        }
        if let Some((start_fault_epoch, mutated_seqs)) = needs_sync_info {
            let sync_res =
                crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                    "qwen4::decoder::abort_multi_lane_tree_metal",
                );
            if sync_res.is_err() {
                crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                    "qwen4::decoder::abort_multi_lane_tree_metal_drain",
                );
            }
            let gpu_sync_faulted = self
                .decoder
                .paged
                .as_ref()
                .is_some_and(|adapter| adapter.gpu_sync_fault_epoch() != start_fault_epoch);
            if sync_res.is_err() || gpu_sync_faulted {
                let reason = format_abort_gdn_failure_reason(None, &sync_res, gpu_sync_faulted);
                for seq in mutated_seqs {
                    self.quarantine_metal_multi_lane_seq(seq, reason.clone());
                }
            } else if let Some(slot) = self.draft.as_mut()
                && let Some(pending) = slot.pending_multi_lane_tree_metal.as_mut()
            {
                pending.gdn_gpu_completed = true;
            }
        }
        for entry in to_abort {
            self.rollback_aborted_metal_tree_lane_kv(entry.seq_id, entry.tree_len);
        }
    }
}
