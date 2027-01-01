//! Built-in Multi-Token Prediction (MTP) drafter for Mistral 5 / NemoChonk
//! (`mtp_linear`, `mtp_norm_e`, `mtp_norm_h`, `mtp_layers.0`, `mtp_norm`).
//!
//! Uses a lightweight 1-layer flat DSA cache (~1.28 KB/token) with O(1) snapshot
//! cloning and truncation so draft proposals never mutate the live committed state.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use napi::{Error, Result};

use crate::array::attention::scaled_dot_product_attention;
use crate::array::{DType, MxArray, PackedU32Builder, PackedU32Slot};
use crate::engine::backend::{DeviceSparseRows, DsparkProposal};
use crate::engine::mtp_decode::mtp_draft_sampling_config;
use crate::kernels::dflash2 as dflash2_kernels;
use crate::kernels::nemochonk as nc_kernels;
use crate::nn::Activations;
use crate::nn::normalization::rms_norm_scaled;
use crate::sampling::{self, SamplingConfig};

use super::cache::NemoChonkFlatDsaLayerCache;
use super::config::{DsaConfig, DsaMode};
use super::forward::{
    compute_lm_argmax, compute_lm_logits, fast_layer_norm, forward_dsa_flat_layer,
    forward_moe_routed_and_shared,
};
use super::weights::{NemoChonkMtpFfn, NemoChonkWeights};

/// Lightweight flat KV/index state for the built-in NemoChonk MTP drafter.
#[derive(Clone)]
pub struct NemoChonkMtpState {
    /// One flat DSA cache per MTP layer (1 layer in NemoChonk Nano -> 1.28 KB/tok).
    pub dsa_caches: Vec<NemoChonkFlatDsaLayerCache>,
    /// Number of verified tokens committed into this MTP state.
    pub committed_len: usize,
}

impl NemoChonkMtpState {
    /// Create an empty MTP state for `num_layers` MTP decoder layers (BF16 index mode).
    pub fn new(num_layers: usize) -> Self {
        Self::new_with_index_mode(num_layers, false)
    }

    /// Create an empty MTP state for `num_layers` MTP decoder layers with explicit
    /// FP8 E4M3FN+UE8M0 vs BF16 flat indexer storage mode.
    pub fn new_with_index_mode(num_layers: usize, use_fp8_index: bool) -> Self {
        Self {
            dsa_caches: vec![
                NemoChonkFlatDsaLayerCache::new_with_index_mode(use_fp8_index);
                num_layers.max(1)
            ],
            committed_len: 0,
        }
    }

    #[inline]
    pub fn committed_len(&self) -> usize {
        self.committed_len
    }

    /// Truncate every MTP layer's cache to `new_len` tokens (O(1) lazy slice).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        for c in &mut self.dsa_caches {
            c.truncate(new_len)?;
        }
        self.committed_len = self.committed_len.min(new_len);
        Ok(())
    }

    /// Clear all cached KV/index entries.
    pub fn reset(&mut self) {
        for c in &mut self.dsa_caches {
            c.reset();
        }
        self.committed_len = 0;
    }

    /// O(1) read-only base + overlay snapshot for speculative rollout without
    /// mutating or copying the live committed slab.
    pub fn clone_snapshot(&self) -> Self {
        Self {
            dsa_caches: self
                .dsa_caches
                .iter()
                .map(NemoChonkFlatDsaLayerCache::clone_snapshot)
                .collect(),
            committed_len: self.committed_len,
        }
    }
}

/// Run one MTP forward step (prefill of `T >= 1` shifted tokens or single-token decode)
/// on `state`, updating `state.dsa_caches` and `state.committed_len`.
///
/// - `token_ids`: shifted token IDs (`[T]`, pairing `t_{k+1}` with `hidden_h[k]`).
/// - `hidden_h`: trunk (or previous draft) final hidden states `[T, D]` BFloat16.
/// - Returns `(h_draft [T, D] BFloat16, last_logits_f32 [1, vocab_size] Float32)`.
///
/// Pure lazy GPU graph ops (zero `eval()` / CPU sync).
pub fn forward_mtp_step(
    weights: &NemoChonkWeights,
    token_ids: &[u32],
    hidden_h: &MxArray,
    state: &mut NemoChonkMtpState,
    is_prefill: bool,
) -> Result<(MxArray, MxArray)> {
    forward_mtp_step_with_embeds(weights, token_ids, None, hidden_h, state, is_prefill)
}

/// Shared MTP trunk pass: `mtp_norm_e`/`mtp_norm_h` -> `mtp_linear` -> `mtp_layers` -> `mtp_norm`.
/// Updates `state.dsa_caches` and `state.committed_len` and returns `h_draft [T, D]` BFloat16.
fn forward_mtp_trunk(
    weights: &NemoChonkWeights,
    emb: &MxArray,
    hidden_h: &MxArray,
    state: &mut NemoChonkMtpState,
) -> Result<MxArray> {
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| Error::from_reason("forward_mtp_step: model has no MTP weights loaded"))?;
    let mtp_cfg =
        weights.config.mtp.as_ref().ok_or_else(|| {
            Error::from_reason("forward_mtp_step: model config has no mtp section")
        })?;
    if state.dsa_caches.len() != mtp.layers.len() {
        return Err(Error::from_reason(format!(
            "forward_mtp_step: state has {} caches, expected {}",
            state.dsa_caches.len(),
            mtp.layers.len()
        )));
    }

    let config = &weights.config;
    let eps = config.norm_eps;
    let clamp_scale = config.squared_relu_tanh_clamp_scale;

    let t_i64 = emb.shape_at(0)?;
    let d_i64 = config.dim as i64;
    if hidden_h.ndim()? != 2 || hidden_h.shape_at(0)? != t_i64 || hidden_h.shape_at(1)? != d_i64 {
        return Err(Error::from_reason(format!(
            "forward_mtp_step: hidden_h shape {:?} does not match [{t_i64}, {d_i64}]",
            hidden_h.shape()?.as_ref()
        )));
    }

    // 1. Optional Megatron input norms (`mtp_norm_e`, `mtp_norm_h`) + projection `mtp_linear`.
    let (e_in, h_in) = match (&mtp.norm_e_w, &mtp.norm_h_w) {
        (Some(ne), Some(nh)) => (
            rms_norm_scaled(emb, ne, eps)?,
            rms_norm_scaled(hidden_h, nh, eps)?,
        ),
        _ => (emb.clone(), hidden_h.clone()),
    };
    let cat = MxArray::concatenate(&e_in, &h_in, -1)?; // [T, 2 * D] BF16
    let mut res = mtp.mtp_linear.forward(&cat)?; // [T, D] BF16

    // 2. Single-stream MTP decoder layer(s): DSA + MoE/Dense FFN.
    let mtp_dsa_cfg = mtp_cfg.dsa.as_ref().or(config.dsa.as_ref());
    let dsa_mode = if mtp_dsa_cfg.is_some() {
        DsaMode::Full
    } else {
        DsaMode::Off
    };

    for (li, layer) in mtp.layers.iter().enumerate() {
        let x_attn = rms_norm_scaled(&res, &layer.attention_norm_w, eps)?;
        let u_attn = forward_dsa_flat_layer(
            &x_attn,
            &layer.dsa,
            &mut state.dsa_caches[li],
            dsa_mode,
            config.n_heads,
            config.head_dim,
            mtp_dsa_cfg,
            None,
            li,
        )?;
        let res_mid = res.add(&u_attn)?;

        res = match &layer.ffn {
            NemoChonkMtpFfn::Moe(moe) => {
                let moe_cfg = config.moe.as_ref().ok_or_else(|| {
                    Error::from_reason("forward_mtp_step: MTP MoE layer missing moe config")
                })?;
                let x_ffn = rms_norm_scaled(&res_mid, &moe.ffn_norm_w, eps)?;
                let x_sc = if let Some(ref sc_w) = moe.shortcut_pre_norm_w {
                    rms_norm_scaled(&res, sc_w, eps)?
                } else {
                    x_ffn.clone()
                };
                let (u_routed, u_shared) =
                    forward_moe_routed_and_shared(&x_sc, &x_ffn, moe, moe_cfg, clamp_scale, eps)?;
                let u_ffn = u_routed.add(&u_shared)?;
                res_mid.add(&u_ffn)?
            }
            NemoChonkMtpFfn::Dense { ffn_norm_w, w1, w2 } => {
                let x_ffn = rms_norm_scaled(&res_mid, ffn_norm_w, eps)?;
                let act = w1.forward_clamped_relu2(&x_ffn, clamp_scale)?;
                let u_ffn = w2.forward(&act)?;
                res_mid.add(&u_ffn)?
            }
        };
    }

    // 3. Final MTP RMSNorm.
    let h_draft = rms_norm_scaled(&res, &mtp.norm_w, eps)?;
    if let Some(c0) = state.dsa_caches.first() {
        state.committed_len = c0.len();
    }
    Ok(h_draft)
}

/// Single-query (`Q = 1`) flat/overlay DSA attention step for one lane inside
/// [`forward_mtp_trunk_batched`], matching [`forward_dsa_flat_layer`] and
/// `forward_dsa_flat_split_overlay` bit-for-bit across dense/sparse regimes,
/// contiguous base vs split overlay slabs, and both `head_dim == 256` Metal
/// kernels and generic non-256 SDPA fallback.
#[allow(clippy::too_many_arguments)]
fn forward_mtp_lane_dsa_attn_q1(
    q_i: &MxArray,
    dsa_cache: &NemoChonkFlatDsaLayerCache,
    dsa_mode: DsaMode,
    h_q: i64,
    hd: i64,
    start_pos: usize,
    total_len: usize,
    sm_scale: f32,
    idx_dim: i64,
    idx_heads: i64,
    idx_scale: f32,
    fp8_indexer: bool,
    topk: usize,
    w_proj_i: Option<&MxArray>,
    q_idx_i: Option<&MxArray>,
    block_tables_1: Option<&MxArray>,
    q_seq_ids_1: Option<&MxArray>,
    q_positions_i: Option<&MxArray>,
) -> Result<MxArray> {
    let base_len = dsa_cache.base_len();
    let ov_len = dsa_cache.overlay_len();
    let total_i64 = total_len as i64;

    // Fast path 1: Split read-only committed base + speculative overlay.
    if base_len > 0 && ov_len > 0 {
        let base_i64 = base_len as i64;
        let ov_i64 = ov_len as i64;
        let (k_base, v_base) = dsa_cache.active_base_kv()?.ok_or_else(|| {
            Error::from_reason("forward_mtp_trunk_batched: missing base KV in split overlay")
        })?;
        let (k_ov, v_ov) = dsa_cache.overlay_kv()?.ok_or_else(|| {
            Error::from_reason("forward_mtp_trunk_batched: missing overlay KV in split overlay")
        })?;

        let need_sparse = hd == 256 && total_len > topk && !matches!(dsa_mode, DsaMode::Off);
        if !need_sparse {
            if hd == 256 {
                return nc_kernels::dsa_flat_overlay_mqa(
                    q_i,
                    &k_base,
                    &v_base,
                    Some(&k_ov),
                    Some(&v_ov),
                    None,
                    start_pos as u32,
                    sm_scale,
                );
            }
            // Generic non-256 fallback (synthetic tests).
            let q_bf = q_i.reshape(&[h_q, hd])?;
            let s_base =
                nc_kernels::lm_head_f32(&q_bf, &k_base)?.mul_scalar(f64::from(sm_scale))?;
            let s_ov = nc_kernels::lm_head_f32(&q_bf, &k_ov)?.mul_scalar(f64::from(sm_scale))?;
            let s_all = MxArray::concatenate(&s_base, &s_ov, -1)?;
            let p_all = Activations::softmax(&s_all, Some(-1))?;
            let p_base = p_all.slice_axis(1, 0, base_i64)?;
            let p_ov = p_all.slice_axis(1, base_i64, total_i64)?;
            let out_base = p_base.matmul(&v_base.astype(DType::Float32)?)?;
            let out_ov = p_ov.matmul(&v_ov.astype(DType::Float32)?)?;
            return out_base
                .add(&out_ov)?
                .astype(DType::BFloat16)?
                .reshape(&[1, h_q, hd]);
        }

        // Sparse split overlay (`hd == 256 && total_len > topk && DsaMode::Full`):
        // resolve global logical top-k across `base[0..base_len] U overlay[0..ov_len]`
        // in ONE fused `dsa_indexer_topk_with_overlay` call, then ONE `dsa_flat_overlay_mqa`.
        let _ = (idx_heads, ov_i64);
        let idx_weights = w_proj_i.ok_or_else(|| {
            Error::from_reason("forward_mtp_trunk_batched: missing idx_weights in sparse overlay")
        })?;
        let q_idx = q_idx_i.ok_or_else(|| {
            Error::from_reason("forward_mtp_trunk_batched: missing q_idx in sparse overlay")
        })?;
        let k_idx_base = dsa_cache.active_base_index_keys()?.ok_or_else(|| {
            Error::from_reason("forward_mtp_trunk_batched: missing base index_keys")
        })?;
        let k_idx_ov = dsa_cache.overlay_index_keys().ok_or_else(|| {
            Error::from_reason("forward_mtp_trunk_batched: missing overlay index_keys")
        })?;
        let block_tables = block_tables_1.ok_or_else(|| {
            Error::from_reason("forward_mtp_trunk_batched: missing block_tables_1")
        })?;
        let q_seq_ids = q_seq_ids_1
            .ok_or_else(|| Error::from_reason("forward_mtp_trunk_batched: missing q_seq_ids_1"))?;

        let q_positions_owned;
        let q_positions = match q_positions_i {
            Some(qp) => qp,
            None => {
                q_positions_owned = MxArray::from_int32(&[start_pos as i32], &[1])?;
                &q_positions_owned
            }
        };
        let idx_view = k_idx_base.reshape(&[1, base_i64, idx_dim])?;
        let idx_scales_view = dsa_cache
            .active_base_index_scales()?
            .map(|s| s.reshape(&[1, base_i64, 1]))
            .transpose()?;
        let k_idx_ov_scales = dsa_cache.overlay_index_scales();
        let topk_indices = nc_kernels::dsa_indexer_topk_with_overlay(
            q_idx,
            idx_weights,
            &idx_view,
            idx_scales_view.as_ref(),
            Some(k_idx_ov),
            k_idx_ov_scales,
            block_tables,
            q_seq_ids,
            q_positions,
            topk as u32,
            idx_scale,
            fp8_indexer,
            Some(total_len as u32),
        )?;

        return nc_kernels::dsa_flat_overlay_mqa(
            q_i,
            &k_base,
            &v_base,
            Some(&k_ov),
            Some(&v_ov),
            Some(&topk_indices),
            start_pos as u32,
            sm_scale,
        );
    }

    // Fast path 2: Contiguous single-slab view (base-only or overlay-only).
    let ((k_slab, v_slab), k_idx_cached, k_idx_scales_cached) = if base_len > 0 {
        (
            dsa_cache.active_base_kv()?.ok_or_else(|| {
                Error::from_reason("forward_mtp_trunk_batched: missing base KV after append")
            })?,
            dsa_cache.active_base_index_keys()?,
            dsa_cache.active_base_index_scales()?,
        )
    } else {
        (
            dsa_cache.overlay_kv()?.ok_or_else(|| {
                Error::from_reason("forward_mtp_trunk_batched: missing overlay KV after append")
            })?,
            dsa_cache.overlay_index_keys().cloned(),
            dsa_cache.overlay_index_scales().cloned(),
        )
    };

    if hd == 256 {
        let block_tables = block_tables_1.ok_or_else(|| {
            Error::from_reason("forward_mtp_trunk_batched: missing block_tables_1")
        })?;
        let q_seq_ids = q_seq_ids_1
            .ok_or_else(|| Error::from_reason("forward_mtp_trunk_batched: missing q_seq_ids_1"))?;
        let q_positions_owned;
        let q_positions = match q_positions_i {
            Some(qp) => qp,
            None => {
                q_positions_owned = MxArray::from_int32(&[start_pos as i32], &[1])?;
                &q_positions_owned
            }
        };

        let need_sparse = total_len > topk && !matches!(dsa_mode, DsaMode::Off);
        let topk_indices = if need_sparse {
            let idx_weights = w_proj_i.ok_or_else(|| {
                Error::from_reason("forward_mtp_trunk_batched: missing idx_weights")
            })?;
            let q_idx = q_idx_i
                .ok_or_else(|| Error::from_reason("forward_mtp_trunk_batched: missing q_idx"))?;
            let k_idx_all = k_idx_cached.as_ref().ok_or_else(|| {
                Error::from_reason("forward_mtp_trunk_batched: missing cached index_keys")
            })?;
            let idx_view = k_idx_all.reshape(&[1, total_i64, idx_dim])?;
            let idx_scales_view = k_idx_scales_cached
                .as_ref()
                .map(|s| s.reshape(&[1, total_i64, 1]))
                .transpose()?;
            Some(nc_kernels::dsa_indexer_topk(
                q_idx,
                idx_weights,
                &idx_view,
                idx_scales_view.as_ref(),
                block_tables,
                q_seq_ids,
                q_positions,
                topk as u32,
                idx_scale,
                fp8_indexer,
                Some(total_len as u32),
            )?)
        } else {
            None
        };

        let k_view = k_slab.reshape(&[1, 1, total_i64, hd])?;
        let v_view = v_slab.reshape(&[1, 1, total_i64, hd])?;
        nc_kernels::dsa_paged_mqa(
            q_i,
            &k_view,
            &v_view,
            None,
            None,
            block_tables,
            q_seq_ids,
            q_positions,
            topk_indices.as_ref(),
            sm_scale,
            Some(total_len as u32),
        )
    } else {
        // Generic SDPA fallback for non-256 head dims (synthetic tests).
        let q_sdpa = q_i.transpose(Some(&[1, 0, 2]))?.expand_dims(0)?;
        let k_sdpa = k_slab.reshape(&[1, 1, total_i64, hd])?;
        let v_sdpa = v_slab.reshape(&[1, 1, total_i64, hd])?;
        let out_4d =
            scaled_dot_product_attention(&q_sdpa, &k_sdpa, &v_sdpa, f64::from(sm_scale), None)?;
        out_4d.squeeze(Some(&[0]))?.transpose(Some(&[1, 0, 2]))
    }
}

/// Per-MTP-layer staged batched overlay for zero-`concatenate` multi-lane CUDA rollout
/// (`1 <= B <= 8`, `ov_len` grows `1..=max_depth` across draft steps).
struct BatchedMtpOverlayLayer {
    /// Per-lane read-only committed base KV views (`len == B`): each `[base_lens[i], 256]` BF16.
    k_base: Vec<MxArray>,
    v_base: Vec<MxArray>,
    /// Per-lane read-only committed base indexer key views (`len == B`) when indexer is present:
    /// each `[base_lens[i], 128]` BF16 or FP8 E4M3FN UInt8.
    idx_k_base: Option<Vec<MxArray>>,
    /// Per-lane read-only committed base FP8 indexer scale views (`len == B`) when `is_fp8_index`:
    /// each `[base_lens[i], 1]` UE8M0 UInt8.
    idx_ks_base: Option<Vec<MxArray>>,
    /// Per-lane committed base lengths (`len == B`).
    base_lens: Vec<i32>,
    /// Whether all tracked lanes store native FP8 E4M3FN+UE8M0 index keys.
    is_fp8_index: bool,
    /// Staged draft step K tensors (`ov_len <= max_depth`): each `[B, 256]` BF16.
    ov_k_steps: Vec<MxArray>,
    /// Staged draft step V tensors (`ov_len <= max_depth`): each `[B, 256]` BF16.
    ov_v_steps: Vec<MxArray>,
    /// Staged draft step indexer K tensors (`ov_len <= max_depth`): each `[B, 128]` BF16 or UInt8.
    ov_idx_k_steps: Vec<MxArray>,
    /// Staged draft step FP8 indexer scale tensors (`ov_len <= max_depth`): each `[B, 1]` UInt8.
    ov_idx_ks_steps: Vec<MxArray>,
}

/// Multi-layer staged batched overlay shared across `0..max_depth` draft steps inside
/// [`propose_mtp_batch_lazy`]. Avoids `4 * B` per-step `concatenate` launches and runs
/// ONE batched CUDA indexer + ONE batched CUDA MQA kernel per draft step across `1..=8` lanes.
struct BatchedMtpOverlayState {
    active_lanes: Vec<usize>,
    layers: Vec<BatchedMtpOverlayLayer>,
}

impl BatchedMtpOverlayState {
    fn try_new(
        weights: &NemoChonkWeights,
        lanes: &[MtpBatchProposalLane<'_>],
        first_active: &[usize],
        dsa_mode: DsaMode,
        fp8_indexer: bool,
        topk: usize,
    ) -> Result<Option<Self>> {
        if !crate::accelerator::cuda_ops_available() || !nc_kernels::cuda_kernels_available() {
            return Ok(None);
        }
        if weights.config.head_dim != 256 || first_active.is_empty() || first_active.len() > 8 {
            return Ok(None);
        }
        if matches!(dsa_mode, DsaMode::Full) && i32::try_from(topk).is_err() {
            return Ok(None);
        }
        let Some(mtp) = weights.mtp.as_ref() else {
            return Ok(None);
        };

        let b = first_active.len();
        let mut layers = Vec::with_capacity(mtp.layers.len());
        for (li, layer) in mtp.layers.iter().enumerate() {
            let is_fp8_index = lanes[first_active[0]].state.dsa_caches[li].uses_fp8_index();
            if is_fp8_index && !fp8_indexer {
                // Contrived mismatch (native FP8 storage without FP8 Q rounding): keep per-lane fallback.
                return Ok(None);
            }
            let has_indexer = layer.dsa.indexer.is_some();
            let mut k_base = Vec::with_capacity(b);
            let mut v_base = Vec::with_capacity(b);
            let mut idx_k_base = if has_indexer {
                Some(Vec::with_capacity(b))
            } else {
                None
            };
            let mut idx_ks_base = if has_indexer && is_fp8_index {
                Some(Vec::with_capacity(b))
            } else {
                None
            };
            let mut base_lens = Vec::with_capacity(b);

            for &lane_i in first_active {
                let cache = &lanes[lane_i].state.dsa_caches[li];
                if cache.uses_fp8_index() != is_fp8_index
                    || cache.base_len() == 0
                    || cache.overlay_len() != 0
                {
                    return Ok(None);
                }
                let Ok(bl_i32) = i32::try_from(cache.base_len()) else {
                    return Ok(None);
                };
                let Some((kb, vb)) = cache.active_base_kv()? else {
                    return Ok(None);
                };
                k_base.push(kb);
                v_base.push(vb);
                base_lens.push(bl_i32);

                if let Some(ref mut ik_vec) = idx_k_base {
                    let Some(ik) = cache.active_base_index_keys()? else {
                        return Ok(None);
                    };
                    ik_vec.push(ik);
                }
                if let Some(ref mut iks_vec) = idx_ks_base {
                    let Some(iks) = cache.active_base_index_scales()? else {
                        return Ok(None);
                    };
                    iks_vec.push(iks);
                }
            }

            layers.push(BatchedMtpOverlayLayer {
                k_base,
                v_base,
                idx_k_base,
                idx_ks_base,
                base_lens,
                is_fp8_index,
                ov_k_steps: Vec::with_capacity(3),
                ov_v_steps: Vec::with_capacity(3),
                ov_idx_k_steps: Vec::with_capacity(3),
                ov_idx_ks_steps: Vec::with_capacity(3),
            });
        }

        Ok(Some(Self {
            active_lanes: first_active.to_vec(),
            layers,
        }))
    }

    /// Shrink tracked lanes in-place when heterogeneous `max_drafts` drops finished lanes
    /// between steps. Returns `Ok(true)` on success (no-op when `active` is unchanged).
    fn restrict_to_active(&mut self, active: &[usize]) -> Result<bool> {
        if self.active_lanes == active {
            return Ok(true);
        }
        if active.is_empty() || active.len() > self.active_lanes.len() {
            return Ok(false);
        }
        let mut keep_pos = Vec::with_capacity(active.len());
        for &lane_i in active {
            let Some(pos) = self.active_lanes.iter().position(|&x| x == lane_i) else {
                return Ok(false);
            };
            keep_pos.push(pos);
        }
        let new_b = keep_pos.len();
        let is_prefix = keep_pos.iter().enumerate().all(|(i, &p)| i == p);
        let gather_idx = if is_prefix {
            None
        } else {
            let idx_i32: Vec<i32> = keep_pos.iter().map(|&p| p as i32).collect();
            Some(MxArray::from_int32(&idx_i32, &[new_b as i64])?)
        };

        let shrink_steps = |steps: &mut Vec<MxArray>| -> Result<()> {
            for arr in steps.iter_mut() {
                *arr = if let Some(ref idx) = gather_idx {
                    arr.take(idx, 0)?
                } else {
                    arr.slice_axis(0, 0, new_b as i64)?
                };
            }
            Ok(())
        };

        for layer in &mut self.layers {
            layer.k_base = keep_pos.iter().map(|&p| layer.k_base[p].clone()).collect();
            layer.v_base = keep_pos.iter().map(|&p| layer.v_base[p].clone()).collect();
            layer.base_lens = keep_pos.iter().map(|&p| layer.base_lens[p]).collect();
            if let Some(ref mut ik) = layer.idx_k_base {
                *ik = keep_pos.iter().map(|&p| ik[p].clone()).collect();
            }
            if let Some(ref mut iks) = layer.idx_ks_base {
                *iks = keep_pos.iter().map(|&p| iks[p].clone()).collect();
            }
            shrink_steps(&mut layer.ov_k_steps)?;
            shrink_steps(&mut layer.ov_v_steps)?;
            shrink_steps(&mut layer.ov_idx_k_steps)?;
            shrink_steps(&mut layer.ov_idx_ks_steps)?;
        }
        self.active_lanes = active.to_vec();
        Ok(true)
    }

    /// Losslessly replay all staged overlay steps into `states` before falling back to
    /// the per-lane flat+overlay loop.
    fn flush_to_states(&self, states: &mut [&mut NemoChonkMtpState]) -> Result<()> {
        let b = states.len();
        for (li, layer) in self.layers.iter().enumerate() {
            let n_steps = layer.ov_k_steps.len();
            for s in 0..n_steps {
                let k_step = &layer.ov_k_steps[s];
                let v_step = &layer.ov_v_steps[s];
                let ik_step = layer.ov_idx_k_steps.get(s);
                let iks_step = layer.ov_idx_ks_steps.get(s);
                for (lane_idx, st) in states.iter_mut().enumerate() {
                    let i_i64 = lane_idx as i64;
                    let (k_i, v_i, ik_i, iks_i) = if b == 1 {
                        (
                            k_step.clone(),
                            v_step.clone(),
                            ik_step.cloned(),
                            iks_step.cloned(),
                        )
                    } else {
                        (
                            k_step.slice_axis(0, i_i64, i_i64 + 1)?,
                            v_step.slice_axis(0, i_i64, i_i64 + 1)?,
                            match ik_step {
                                Some(a) => Some(a.slice_axis(0, i_i64, i_i64 + 1)?),
                                None => None,
                            },
                            match iks_step {
                                Some(a) => Some(a.slice_axis(0, i_i64, i_i64 + 1)?),
                                None => None,
                            },
                        )
                    };
                    st.dsa_caches[li].append_with_scales(
                        &k_i,
                        &v_i,
                        ik_i.as_ref(),
                        iks_i.as_ref(),
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// Batched multi-lane single-token MTP trunk pass:
/// `mtp_norm_e`/`mtp_norm_h` -> `mtp_linear` -> `mtp_layers` -> `mtp_norm`.
///
/// - `embs`: `[B, D]` BFloat16 token embeddings for the `B >= 1` active lanes.
/// - `hidden_hs`: `[B, D]` BFloat16 conditioning hidden states for the `B` active lanes.
/// - `states`: `B` mutable MTP states (typically O(1) overlay snapshots from
///   [`NemoChonkMtpState::clone_snapshot`]).
///
/// When `B == 1`, delegates directly to single-lane [`forward_mtp_trunk`] with zero
/// batching overhead. When `B >= 2`, batches all shared weight GEMMs (`mtp_linear`,
/// `wqkv`, `wk_wproj`, optional `wq_b`, `wo`, and MoE/Dense FFN) across `[B, D]` in
/// ONE pass while executing each lane's flat/overlay DSA attention identically to
/// [`forward_dsa_flat_layer`] (supporting both dense and sparse regimes and both
/// contiguous base and split overlay caches).
///
/// Updates every `states[i].dsa_caches` and `states[i].committed_len`, returning
/// `h_draft [B, D]` BFloat16. Pure lazy GPU graph ops (zero `eval()` / CPU sync).
pub fn forward_mtp_trunk_batched(
    weights: &NemoChonkWeights,
    embs: &MxArray,
    hidden_hs: &MxArray,
    states: &mut [&mut NemoChonkMtpState],
) -> Result<MxArray> {
    forward_mtp_trunk_batched_with_meta(weights, embs, hidden_hs, states, None, None, None, None)
}

#[allow(clippy::too_many_arguments)]
fn forward_mtp_trunk_batched_with_meta(
    weights: &NemoChonkWeights,
    embs: &MxArray,
    hidden_hs: &MxArray,
    states: &mut [&mut NemoChonkMtpState],
    prebuilt_block_tables_1: Option<&MxArray>,
    prebuilt_q_seq_ids_1: Option<&MxArray>,
    prebuilt_q_positions: Option<&[Vec<Option<&MxArray>>]>,
    mut batched_overlay: Option<&mut Option<BatchedMtpOverlayState>>,
) -> Result<MxArray> {
    let b = states.len();
    if b == 0 {
        return Err(Error::from_reason(
            "forward_mtp_trunk_batched: states must not be empty",
        ));
    }
    let config = &weights.config;
    let b_i64 = b as i64;
    let d_i64 = config.dim as i64;
    if embs.ndim()? != 2 || embs.shape_at(0)? != b_i64 || embs.shape_at(1)? != d_i64 {
        return Err(Error::from_reason(format!(
            "forward_mtp_trunk_batched: embs shape {:?} does not match [{b_i64}, {d_i64}]",
            embs.shape()?.as_ref()
        )));
    }
    if hidden_hs.ndim()? != 2 || hidden_hs.shape_at(0)? != b_i64 || hidden_hs.shape_at(1)? != d_i64
    {
        return Err(Error::from_reason(format!(
            "forward_mtp_trunk_batched: hidden_hs shape {:?} does not match [{b_i64}, {d_i64}]",
            hidden_hs.shape()?.as_ref()
        )));
    }
    if b == 1
        && prebuilt_block_tables_1.is_none()
        && prebuilt_q_seq_ids_1.is_none()
        && prebuilt_q_positions.is_none()
        && batched_overlay.as_ref().is_none_or(|o| o.is_none())
    {
        return forward_mtp_trunk(weights, embs, hidden_hs, states[0]);
    }

    let mtp = weights.mtp.as_ref().ok_or_else(|| {
        Error::from_reason("forward_mtp_trunk_batched: model has no MTP weights loaded")
    })?;
    let mtp_cfg = weights.config.mtp.as_ref().ok_or_else(|| {
        Error::from_reason("forward_mtp_trunk_batched: model config has no mtp section")
    })?;
    if mtp.layers.is_empty() {
        return Err(Error::from_reason(
            "forward_mtp_trunk_batched: model MTP has 0 layers",
        ));
    }
    for (idx, st) in states.iter().enumerate() {
        if st.dsa_caches.len() != mtp.layers.len() {
            return Err(Error::from_reason(format!(
                "forward_mtp_trunk_batched: lane {idx} has {} caches, expected {}",
                st.dsa_caches.len(),
                mtp.layers.len()
            )));
        }
    }

    let eps = config.norm_eps;
    let clamp_scale = config.squared_relu_tanh_clamp_scale;
    let h_q = config.n_heads as i64;
    let hd = config.head_dim as i64;
    let q_dim = h_q * hd;
    let sm_scale = (config.head_dim as f32).sqrt().recip();

    // 1. Batched Megatron input norms (`mtp_norm_e`, `mtp_norm_h`) + `mtp_linear` on [B, D].
    let (e_in, h_in) = match (&mtp.norm_e_w, &mtp.norm_h_w) {
        (Some(ne), Some(nh)) => (
            rms_norm_scaled(embs, ne, eps)?,
            rms_norm_scaled(hidden_hs, nh, eps)?,
        ),
        _ => (embs.clone(), hidden_hs.clone()),
    };
    let cat = MxArray::concatenate(&e_in, &h_in, -1)?; // [B, 2 * D] BF16
    let mut res = mtp.mtp_linear.forward(&cat)?; // [B, D] BF16

    // 2. MTP decoder layers: batched projections + per-lane DSA attention + batched wo & FFN.
    let mtp_dsa_cfg = mtp_cfg.dsa.as_ref().or(config.dsa.as_ref());
    let dsa_mode = if mtp_dsa_cfg.is_some() {
        DsaMode::Full
    } else {
        DsaMode::Off
    };
    let idx_dim = mtp_dsa_cfg.map_or(128, |d| d.head_dim) as i64;
    let idx_heads = mtp_dsa_cfg.map_or(4, |d| d.n_heads) as i64;
    let idx_eps = mtp_dsa_cfg.map_or(1e-6_f32, |d| d.norm_eps);
    let fp8_indexer = mtp_dsa_cfg.is_some_and(|d| d.fp8_indexer);
    let topk = mtp_dsa_cfg.map_or(usize::MAX, |d| d.topk);
    let idx_scale = mtp_dsa_cfg.map_or_else(
        || ((idx_dim * idx_heads) as f32).sqrt().recip(),
        DsaConfig::indexer_weight_scale,
    );

    let (block_tables_1_owned, q_seq_ids_1_owned) = if config.head_dim == 256 {
        (
            if prebuilt_block_tables_1.is_some() {
                None
            } else {
                Some(MxArray::zeros(&[1, 1], Some(DType::Int32))?)
            },
            if prebuilt_q_seq_ids_1.is_some() {
                None
            } else {
                Some(MxArray::zeros(&[1], Some(DType::Int32))?)
            },
        )
    } else {
        (None, None)
    };
    let block_tables_1 = prebuilt_block_tables_1.or(block_tables_1_owned.as_ref());
    let q_seq_ids_1 = prebuilt_q_seq_ids_1.or(q_seq_ids_1_owned.as_ref());

    for (li, layer) in mtp.layers.iter().enumerate() {
        let x_attn = rms_norm_scaled(&res, &layer.attention_norm_w, eps)?; // [B, D]
        let qkv = layer.dsa.wqkv.forward(&x_attn)?; // [B, q_dim + 2 * hd]
        let q_all = qkv
            .slice(&[0, 0], &[b_i64, q_dim])?
            .reshape(&[b_i64, h_q, hd])?;
        let k_all = qkv.slice(&[0, q_dim], &[b_i64, q_dim + hd])?;
        let v_all = qkv.slice(&[0, q_dim + hd], &[b_i64, q_dim + 2 * hd])?;

        let all_fp8_index = states.iter().all(|st| st.dsa_caches[li].uses_fp8_index());
        let any_fp8_index = states.iter().any(|st| st.dsa_caches[li].uses_fp8_index());
        let (k_idx_bf16_all_opt, k_idx_fp8_all_opt, w_proj_all_opt) =
            if let Some(ref idx_w) = layer.dsa.indexer {
                let (k_raw, w_proj) =
                    nc_kernels::bf16_linear_split2(&x_attn, &idx_w.wk_wproj, idx_dim as usize)?;
                let k_normed = fast_layer_norm(&k_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, idx_eps)?;
                let fp8_pair = if any_fp8_index {
                    Some(nc_kernels::fp8_quantize_128(&k_normed)?)
                } else {
                    None
                };
                let bf16_k = if !all_fp8_index {
                    Some(if fp8_indexer {
                        nc_kernels::fp8_roundtrip_128(&k_normed)?
                    } else {
                        k_normed
                    })
                } else {
                    None
                };
                (bf16_k, fp8_pair, Some(w_proj))
            } else {
                (None, None, None)
            };

        // Batch `q_input_norm + wq_b` across all [B, D] once whenever ANY lane enters
        // the sparse DSA regime (`total_len > topk` after appending this step).
        let any_need_sparse = config.head_dim == 256
            && matches!(dsa_mode, DsaMode::Full)
            && if let Some(Some(ov_state)) = batched_overlay.as_deref() {
                let ov_layer = &ov_state.layers[li];
                let next_ov = ov_layer.ov_k_steps.len() + 1;
                ov_layer
                    .base_lens
                    .iter()
                    .any(|&bl| (bl as usize) + next_ov > topk)
            } else {
                states.iter().any(|st| st.dsa_caches[li].len() + 1 > topk)
            };
        let q_idx_all_opt = if any_need_sparse {
            let idx_w = layer.dsa.indexer.as_ref().ok_or_else(|| {
                Error::from_reason("forward_mtp_trunk_batched: Full DSA missing indexer")
            })?;
            let q_in = fast_layer_norm(
                &x_attn,
                &idx_w.q_input_norm_w,
                &idx_w.q_input_norm_b,
                idx_eps,
            )?;
            let q_idx = idx_w
                .wq_b
                .forward(&q_in)?
                .reshape(&[b_i64, idx_heads, idx_dim])?;
            Some(q_idx)
        } else {
            None
        };

        // CUDA zero-`concatenate` batched multi-lane flat+overlay fast path (`1 <= B <= 8`):
        // stages each draft step's `[B, 256]` K/V and `[B, 128]` indexer K (+ optional `[B, 1]`
        // FP8 scale) in lightweight `Vec<MxArray>` and dispatches ONE indexer + ONE MQA kernel
        // across all `B` lanes. Falls back losslessly to the per-lane loop if either wrapper
        // returns `Ok(None)`.
        let mut batched_attn_flat: Option<MxArray> = None;
        let mut fallback_flush_needed = false;
        if let Some(Some(ov_state)) = batched_overlay.as_deref_mut() {
            let ov_layer = &mut ov_state.layers[li];
            let next_ov_len = ov_layer.ov_k_steps.len() + 1;
            let k_base_refs: Vec<&MxArray> = ov_layer.k_base.iter().collect();
            let v_base_refs: Vec<&MxArray> = ov_layer.v_base.iter().collect();
            let mut ov_k_refs: Vec<&MxArray> = Vec::with_capacity(next_ov_len);
            ov_k_refs.extend(ov_layer.ov_k_steps.iter());
            ov_k_refs.push(&k_all);
            let mut ov_v_refs: Vec<&MxArray> = Vec::with_capacity(next_ov_len);
            ov_v_refs.extend(ov_layer.ov_v_steps.iter());
            ov_v_refs.push(&v_all);

            let topk_result: Option<Option<MxArray>> = if any_need_sparse {
                let q_idx_all = q_idx_all_opt.as_ref().ok_or_else(|| {
                    Error::from_reason("forward_mtp_trunk_batched: missing q_idx_all")
                })?;
                let w_proj_all = w_proj_all_opt.as_ref().ok_or_else(|| {
                    Error::from_reason("forward_mtp_trunk_batched: missing w_proj_all")
                })?;
                let q_idx_rounded;
                let q_idx_in = if !ov_layer.is_fp8_index && fp8_indexer {
                    q_idx_rounded = nc_kernels::fp8_roundtrip_128(q_idx_all)?;
                    &q_idx_rounded
                } else {
                    q_idx_all
                };
                if let Some(ref ik_base_vec) = ov_layer.idx_k_base {
                    let idx_k_base_refs: Vec<&MxArray> = ik_base_vec.iter().collect();
                    let idx_ks_base_refs: Option<Vec<&MxArray>> =
                        ov_layer.idx_ks_base.as_ref().map(|v| v.iter().collect());
                    let cur_idx_k = if ov_layer.is_fp8_index {
                        k_idx_fp8_all_opt.as_ref().map(|(kq, _)| kq)
                    } else {
                        k_idx_bf16_all_opt.as_ref()
                    };
                    let cur_idx_ks = if ov_layer.is_fp8_index {
                        k_idx_fp8_all_opt.as_ref().map(|(_, ks)| ks)
                    } else {
                        None
                    };
                    if let Some(cur_ik) = cur_idx_k {
                        let mut ov_ik_refs: Vec<&MxArray> = Vec::with_capacity(next_ov_len);
                        ov_ik_refs.extend(ov_layer.ov_idx_k_steps.iter());
                        ov_ik_refs.push(cur_ik);
                        let ov_iks_refs: Option<Vec<&MxArray>> = if ov_layer.is_fp8_index {
                            cur_idx_ks.map(|cur_iks| {
                                let mut v = Vec::with_capacity(next_ov_len);
                                v.extend(ov_layer.ov_idx_ks_steps.iter());
                                v.push(cur_iks);
                                v
                            })
                        } else {
                            None
                        };
                        nc_kernels::dsa_flat_overlay_indexer_topk_lanes_cuda(
                            q_idx_in,
                            w_proj_all,
                            &idx_k_base_refs,
                            idx_ks_base_refs.as_deref(),
                            &ov_ik_refs,
                            ov_iks_refs.as_deref(),
                            &ov_layer.base_lens,
                            topk as i32,
                            ov_layer.is_fp8_index,
                        )?
                        .map(Some)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                Some(None)
            };

            if let Some(topk_indices_opt) = topk_result {
                let eff_topk = if matches!(dsa_mode, DsaMode::Full) {
                    topk as i32
                } else {
                    let max_base = ov_layer.base_lens.iter().copied().max().unwrap_or(0);
                    max_base.saturating_add(next_ov_len as i32).max(1)
                };
                if let Some(attn_out) = nc_kernels::dsa_flat_overlay_mqa_lanes_cuda(
                    &q_all,
                    &k_base_refs,
                    &v_base_refs,
                    &ov_k_refs,
                    &ov_v_refs,
                    topk_indices_opt.as_ref(),
                    &ov_layer.base_lens,
                    eff_topk,
                    sm_scale,
                )? {
                    ov_layer.ov_k_steps.push(k_all.clone());
                    ov_layer.ov_v_steps.push(v_all.clone());
                    if ov_layer.is_fp8_index {
                        if let Some((ref kq, ref ks)) = k_idx_fp8_all_opt {
                            ov_layer.ov_idx_k_steps.push(kq.clone());
                            ov_layer.ov_idx_ks_steps.push(ks.clone());
                        }
                    } else if let Some(ref ki) = k_idx_bf16_all_opt {
                        ov_layer.ov_idx_k_steps.push(ki.clone());
                    }
                    batched_attn_flat = Some(attn_out.reshape(&[b_i64, q_dim])?);
                } else {
                    fallback_flush_needed = true;
                }
            } else {
                fallback_flush_needed = true;
            }
        }
        if fallback_flush_needed
            && let Some(ov_slot) = batched_overlay.as_deref_mut()
            && let Some(ov_state) = ov_slot.take()
        {
            ov_state.flush_to_states(states)?;
        }

        // Batched `wo`, residual add, and MoE/Dense FFN across [B, D].
        let attn_flat = if let Some(flat) = batched_attn_flat {
            flat
        } else {
            // Per-lane KV/index append + flat/overlay single-query DSA attention.
            let mut lane_attns: Vec<MxArray> = Vec::with_capacity(b);
            for (lane_idx, st) in states.iter_mut().enumerate() {
                let i_i64 = lane_idx as i64;
                let lane_fp8_idx = st.dsa_caches[li].uses_fp8_index();
                let (q_i, k_i, v_i, k_idx_i, k_idx_s_i, w_proj_i, q_idx_i) = if b == 1 {
                    let (ki_i, kis_i) = if lane_fp8_idx {
                        match k_idx_fp8_all_opt.as_ref() {
                            Some((kq, ks)) => (Some(kq.clone()), Some(ks.clone())),
                            None => (None, None),
                        }
                    } else {
                        (k_idx_bf16_all_opt.clone(), None)
                    };
                    (
                        q_all.clone(),
                        k_all.clone(),
                        v_all.clone(),
                        ki_i,
                        kis_i,
                        w_proj_all_opt.clone(),
                        q_idx_all_opt.clone(),
                    )
                } else {
                    let (ki_i, kis_i) = if lane_fp8_idx {
                        match k_idx_fp8_all_opt.as_ref() {
                            Some((kq, ks)) => (
                                Some(kq.slice(&[i_i64, 0], &[i_i64 + 1, idx_dim])?),
                                Some(ks.slice(&[i_i64, 0], &[i_i64 + 1, 1])?),
                            ),
                            None => (None, None),
                        }
                    } else {
                        (
                            match k_idx_bf16_all_opt.as_ref() {
                                Some(ki) => Some(ki.slice(&[i_i64, 0], &[i_i64 + 1, idx_dim])?),
                                None => None,
                            },
                            None,
                        )
                    };
                    (
                        q_all.slice(&[i_i64, 0, 0], &[i_i64 + 1, h_q, hd])?,
                        k_all.slice(&[i_i64, 0], &[i_i64 + 1, hd])?,
                        v_all.slice(&[i_i64, 0], &[i_i64 + 1, hd])?,
                        ki_i,
                        kis_i,
                        match w_proj_all_opt.as_ref() {
                            Some(wp) => Some(wp.slice(&[i_i64, 0], &[i_i64 + 1, idx_heads])?),
                            None => None,
                        },
                        match q_idx_all_opt.as_ref() {
                            Some(qi) => {
                                Some(qi.slice(&[i_i64, 0, 0], &[i_i64 + 1, idx_heads, idx_dim])?)
                            }
                            None => None,
                        },
                    )
                };

                let dsa_cache = &mut st.dsa_caches[li];
                let start_pos = dsa_cache.len();
                dsa_cache.append_with_scales(&k_i, &v_i, k_idx_i.as_ref(), k_idx_s_i.as_ref())?;
                let total_len = dsa_cache.len();
                let q_pos_i = prebuilt_q_positions
                    .and_then(|layers| layers.get(li))
                    .and_then(|lanes| lanes.get(lane_idx))
                    .and_then(|opt| *opt);

                let attn_i = forward_mtp_lane_dsa_attn_q1(
                    &q_i,
                    dsa_cache,
                    dsa_mode,
                    h_q,
                    hd,
                    start_pos,
                    total_len,
                    sm_scale,
                    idx_dim,
                    idx_heads,
                    idx_scale,
                    fp8_indexer,
                    topk,
                    w_proj_i.as_ref(),
                    q_idx_i.as_ref(),
                    block_tables_1,
                    q_seq_ids_1,
                    q_pos_i,
                )?;
                lane_attns.push(attn_i.reshape(&[1, q_dim])?);
            }

            if lane_attns.len() == 1 {
                lane_attns.swap_remove(0)
            } else {
                let attn_refs: Vec<&MxArray> = lane_attns.iter().collect();
                MxArray::concatenate_many(attn_refs, Some(0))? // [B, q_dim]
            }
        };
        let u_attn = layer.dsa.wo.forward(&attn_flat)?; // [B, D]
        let res_mid = res.add(&u_attn)?;

        res = match &layer.ffn {
            NemoChonkMtpFfn::Moe(moe) => {
                let moe_cfg = config.moe.as_ref().ok_or_else(|| {
                    Error::from_reason(
                        "forward_mtp_trunk_batched: MTP MoE layer missing moe config",
                    )
                })?;
                let x_ffn = rms_norm_scaled(&res_mid, &moe.ffn_norm_w, eps)?;
                let x_sc = if let Some(ref sc_w) = moe.shortcut_pre_norm_w {
                    rms_norm_scaled(&res, sc_w, eps)?
                } else {
                    x_ffn.clone()
                };
                let (u_routed, u_shared) =
                    forward_moe_routed_and_shared(&x_sc, &x_ffn, moe, moe_cfg, clamp_scale, eps)?;
                let u_ffn = u_routed.add(&u_shared)?;
                res_mid.add(&u_ffn)?
            }
            NemoChonkMtpFfn::Dense { ffn_norm_w, w1, w2 } => {
                let x_ffn = rms_norm_scaled(&res_mid, ffn_norm_w, eps)?;
                let act = w1.forward_clamped_relu2(&x_ffn, clamp_scale)?;
                let u_ffn = w2.forward(&act)?;
                res_mid.add(&u_ffn)?
            }
        };
    }

    // 3. Final MTP RMSNorm on [B, D].
    let h_draft = rms_norm_scaled(&res, &mtp.norm_w, eps)?;
    for (lane_idx, st) in states.iter_mut().enumerate() {
        if let Some(Some(ov_state)) = batched_overlay.as_deref() {
            if let Some(l0) = ov_state.layers.first() {
                st.committed_len = l0.base_lens[lane_idx] as usize + l0.ov_k_steps.len();
            }
        } else if let Some(c0) = st.dsa_caches.first() {
            st.committed_len = c0.len();
        }
    }
    Ok(h_draft)
}

/// Same as [`forward_mtp_step`], accepting pre-computed `inputs_embeds [T, D]`
/// (for multimodal prompts whose `[IMG]` positions already contain vision embeddings).
pub fn forward_mtp_step_with_embeds(
    weights: &NemoChonkWeights,
    token_ids: &[u32],
    inputs_embeds: Option<&MxArray>,
    hidden_h: &MxArray,
    state: &mut NemoChonkMtpState,
    _is_prefill: bool,
) -> Result<(MxArray, MxArray)> {
    let emb = match inputs_embeds {
        Some(e) => e.clone(),
        None => {
            if token_ids.is_empty() {
                return Err(Error::from_reason(
                    "forward_mtp_step: token_ids must not be empty",
                ));
            }
            let ids_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
            let ids_arr = MxArray::from_int32(&ids_i32, &[ids_i32.len() as i64])?;
            weights.tok_embeddings.take(&ids_arr, 0)?
        }
    };

    let t_i64 = emb.shape_at(0)?;
    let d_i64 = weights.config.dim as i64;
    let h_draft = forward_mtp_trunk(weights, &emb, hidden_h, state)?;
    let h_last = h_draft.slice(&[t_i64 - 1, 0], &[t_i64, d_i64])?;
    let logits_f32 = compute_lm_logits(weights, &h_last)?;
    Ok((h_draft, logits_f32))
}

/// KV-only MTP cache advance for prefill & post-verify commit where draft hidden states
/// and logits are discarded.
///
/// Runs `mtp_norm_e`, `mtp_norm_h`, `mtp_linear`, `attention_norm`, projects ONLY
/// `wkv` (`[2 * head_dim, D]`, 9x smaller than `wqkv`) and `indexer_wk` (`[idx_dim, D]`)
/// with `k_norm` (plus optional FP8 roundtrip), and appends `(k, v, k_idx)` to
/// `state.dsa_caches` — completely skipping `wq`, DSA attention, `wo`, MoE/Dense FFN,
/// `mtp_norm`, and `lm_head` on the final (or sole) MTP layer!
///
/// Produces bit-identical `state.dsa_caches` as [`forward_mtp_step`].
/// Pure lazy GPU graph ops (zero `eval()` / CPU sync).
pub fn forward_mtp_kv_only(
    weights: &NemoChonkWeights,
    token_ids: &[u32],
    hidden_h: &MxArray,
    state: &mut NemoChonkMtpState,
) -> Result<()> {
    let mtp = weights.mtp.as_ref().ok_or_else(|| {
        Error::from_reason("forward_mtp_kv_only: model has no MTP weights loaded")
    })?;
    let mtp_cfg = weights.config.mtp.as_ref().ok_or_else(|| {
        Error::from_reason("forward_mtp_kv_only: model config has no mtp section")
    })?;
    if state.dsa_caches.len() != mtp.layers.len() {
        return Err(Error::from_reason(format!(
            "forward_mtp_kv_only: state has {} caches, expected {}",
            state.dsa_caches.len(),
            mtp.layers.len()
        )));
    }
    if token_ids.is_empty() {
        return Err(Error::from_reason(
            "forward_mtp_kv_only: token_ids must not be empty",
        ));
    }

    let config = &weights.config;
    let eps = config.norm_eps;
    let clamp_scale = config.squared_relu_tanh_clamp_scale;
    let hd = config.head_dim as i64;
    let d_i64 = config.dim as i64;

    let ids_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
    let t_i64 = ids_i32.len() as i64;
    if hidden_h.ndim()? != 2 || hidden_h.shape_at(0)? != t_i64 || hidden_h.shape_at(1)? != d_i64 {
        return Err(Error::from_reason(format!(
            "forward_mtp_kv_only: hidden_h shape {:?} does not match [{t_i64}, {d_i64}]",
            hidden_h.shape()?.as_ref()
        )));
    }
    let ids_arr = MxArray::from_int32(&ids_i32, &[t_i64])?;
    let emb = weights.tok_embeddings.take(&ids_arr, 0)?;

    let (e_in, h_in) = match (&mtp.norm_e_w, &mtp.norm_h_w) {
        (Some(ne), Some(nh)) => (
            rms_norm_scaled(&emb, ne, eps)?,
            rms_norm_scaled(hidden_h, nh, eps)?,
        ),
        _ => (emb, hidden_h.clone()),
    };
    let cat = MxArray::concatenate(&e_in, &h_in, -1)?;
    let mut res = mtp.mtp_linear.forward(&cat)?;

    let mtp_dsa_cfg = mtp_cfg.dsa.as_ref().or(config.dsa.as_ref());
    let dsa_mode = if mtp_dsa_cfg.is_some() {
        DsaMode::Full
    } else {
        DsaMode::Off
    };
    let idx_eps = mtp_dsa_cfg.map_or(1e-6_f32, |d| d.norm_eps);
    let fp8_indexer = mtp_dsa_cfg.is_some_and(|d| d.fp8_indexer);

    let last_li = mtp.layers.len().saturating_sub(1);
    for (li, layer) in mtp.layers.iter().enumerate() {
        let x_attn = rms_norm_scaled(&res, &layer.attention_norm_w, eps)?;
        if li < last_li {
            // Hypothetical multi-layer MTP: earlier layers must emit `res` for the next layer.
            let u_attn = forward_dsa_flat_layer(
                &x_attn,
                &layer.dsa,
                &mut state.dsa_caches[li],
                dsa_mode,
                config.n_heads,
                config.head_dim,
                mtp_dsa_cfg,
                None,
                li,
            )?;
            let res_mid = res.add(&u_attn)?;
            res = match &layer.ffn {
                NemoChonkMtpFfn::Moe(moe) => {
                    let moe_cfg = config.moe.as_ref().ok_or_else(|| {
                        Error::from_reason("forward_mtp_kv_only: MTP MoE layer missing moe config")
                    })?;
                    let x_ffn = rms_norm_scaled(&res_mid, &moe.ffn_norm_w, eps)?;
                    let x_sc = if let Some(ref sc_w) = moe.shortcut_pre_norm_w {
                        rms_norm_scaled(&res, sc_w, eps)?
                    } else {
                        x_ffn.clone()
                    };
                    let (u_routed, u_shared) = forward_moe_routed_and_shared(
                        &x_sc,
                        &x_ffn,
                        moe,
                        moe_cfg,
                        clamp_scale,
                        eps,
                    )?;
                    let u_ffn = u_routed.add(&u_shared)?;
                    res_mid.add(&u_ffn)?
                }
                NemoChonkMtpFfn::Dense { ffn_norm_w, w1, w2 } => {
                    let x_ffn = rms_norm_scaled(&res_mid, ffn_norm_w, eps)?;
                    let act = w1.forward_clamped_relu2(&x_ffn, clamp_scale)?;
                    let u_ffn = w2.forward(&act)?;
                    res_mid.add(&u_ffn)?
                }
            };
        } else {
            // Final (or sole) MTP layer: KV + indexer-K projection ONLY!
            let kv = layer.wkv.forward(&x_attn)?; // [T, 2 * hd] BF16
            let k = kv.slice(&[0, 0], &[t_i64, hd])?;
            let v = kv.slice(&[0, hd], &[t_i64, 2 * hd])?;
            let use_fp8_index = state.dsa_caches[li].uses_fp8_index();
            let (k_idx_opt, k_idx_s_opt) = if let (Some(idx_w), Some(wk)) =
                (&layer.dsa.indexer, &layer.indexer_wk)
            {
                let k_raw = nc_kernels::bf16_linear(&x_attn, wk, 0.0)?;
                let k_normed = fast_layer_norm(&k_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, idx_eps)?;
                if use_fp8_index {
                    let (kq, ks) = nc_kernels::fp8_quantize_128(&k_normed)?;
                    (Some(kq), Some(ks))
                } else if fp8_indexer {
                    (Some(nc_kernels::fp8_roundtrip_128(&k_normed)?), None)
                } else {
                    (Some(k_normed), None)
                }
            } else {
                (None, None)
            };
            state.dsa_caches[li].append_with_scales(
                &k,
                &v,
                k_idx_opt.as_ref(),
                k_idx_s_opt.as_ref(),
            )?;
        }
    }

    if let Some(c0) = state.dsa_caches.first() {
        state.committed_len = c0.len();
    }
    Ok(())
}

/// Batched multi-lane KV-only MTP cache advance for post-verify commit where draft
/// hidden states and logits are discarded.
///
/// Concatenates all lanes' committed `(tokens, hiddens)` (`total_t = sum(keep_i)`)
/// and executes ONE batched pass through `tok_embeddings.take` -> `mtp_norm_e/h` ->
/// `mtp_linear` -> `attention_norm` -> `wkv` -> `indexer_wk` + `k_norm` + optional
/// `nc_kernels::fp8_roundtrip_128` when `mtp.layers.len() == 1` (falling back to a per-lane
/// loop when `mtp.layers.len() > 1`), then slices each lane's `[offset..offset + t_i]`
/// `(k, v, k_idx)` and appends to `states[i].dsa_caches[0]`.
///
/// When `lane_tokens.len() == 1`, delegates directly to [`forward_mtp_kv_only`].
/// Pure lazy GPU graph ops (zero `eval()` / CPU sync).
pub fn forward_mtp_kv_only_batched(
    weights: &NemoChonkWeights,
    lane_tokens: &[&[u32]],
    lane_hiddens: &[&MxArray],
    states: &mut [&mut NemoChonkMtpState],
) -> Result<()> {
    let pairs: Vec<(&MxArray, Option<&MxArray>)> =
        lane_hiddens.iter().map(|&h| (h, None)).collect();
    forward_mtp_kv_only_batched_segments(weights, lane_tokens, &pairs, states)
}

/// Batched multi-lane KV-only MTP cache advance accepting per-lane
/// `(prev_h, optional prefix_h)` hidden segments directly so all lanes'
/// segments flatten into ONE `MxArray::concatenate_many` (avoiding `B`
/// per-lane `Concatenate` launches) and all `3 * B` `(K, V, K_idx)` slab
/// stores execute in ONE `mlx_kv_store_rows` primitive via
/// [`NemoChonkFlatDsaLayerCache::append_batch`].
pub(crate) fn forward_mtp_kv_only_batched_segments(
    weights: &NemoChonkWeights,
    lane_tokens: &[&[u32]],
    lane_hidden_pairs: &[(&MxArray, Option<&MxArray>)],
    states: &mut [&mut NemoChonkMtpState],
) -> Result<()> {
    let n = lane_tokens.len();
    if lane_hidden_pairs.len() != n || states.len() != n {
        return Err(Error::from_reason(format!(
            "forward_mtp_kv_only_batched: length mismatch (tokens={n}, hiddens={}, states={})",
            lane_hidden_pairs.len(),
            states.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        let (prev_h, prefix_h) = lane_hidden_pairs[0];
        let h_owned;
        let h_ref = match prefix_h {
            Some(pref) => {
                h_owned = MxArray::concatenate(prev_h, pref, 0)?;
                &h_owned
            }
            None => prev_h,
        };
        return forward_mtp_kv_only(weights, lane_tokens[0], h_ref, states[0]);
    }

    let mtp = weights.mtp.as_ref().ok_or_else(|| {
        Error::from_reason("forward_mtp_kv_only_batched: model has no MTP weights loaded")
    })?;
    let mtp_cfg = weights.config.mtp.as_ref().ok_or_else(|| {
        Error::from_reason("forward_mtp_kv_only_batched: model config has no mtp section")
    })?;
    if mtp.layers.is_empty() {
        return Err(Error::from_reason(
            "forward_mtp_kv_only_batched: model MTP has 0 layers",
        ));
    }
    if mtp.layers.len() > 1 {
        for ((&toks, &(prev_h, prefix_h)), st) in lane_tokens
            .iter()
            .zip(lane_hidden_pairs.iter())
            .zip(states.iter_mut())
        {
            let h_owned;
            let h_ref = match prefix_h {
                Some(pref) => {
                    h_owned = MxArray::concatenate(prev_h, pref, 0)?;
                    &h_owned
                }
                None => prev_h,
            };
            forward_mtp_kv_only(weights, toks, h_ref, st)?;
        }
        return Ok(());
    }

    let config = &weights.config;
    let eps = config.norm_eps;
    let hd = config.head_dim as i64;
    let d_i64 = config.dim as i64;
    let mtp_dsa_cfg = mtp_cfg.dsa.as_ref().or(config.dsa.as_ref());
    let idx_eps = mtp_dsa_cfg.map_or(1e-6_f32, |d| d.norm_eps);
    let fp8_indexer = mtp_dsa_cfg.is_some_and(|d| d.fp8_indexer);

    // Validate every lane upfront before mutating any state, and flatten all
    // `(prev_h, prefix_h?)` segments into ONE `concatenate_many` list.
    let mut total_t: usize = 0;
    let mut flat_hiddens: Vec<&MxArray> = Vec::with_capacity(n * 2);
    for (i, ((&toks, &(prev_h, prefix_h)), st)) in lane_tokens
        .iter()
        .zip(lane_hidden_pairs.iter())
        .zip(states.iter())
        .enumerate()
    {
        if st.dsa_caches.len() != 1 {
            return Err(Error::from_reason(format!(
                "forward_mtp_kv_only_batched: lane {i} has {} caches, expected 1",
                st.dsa_caches.len()
            )));
        }
        let t_i = toks.len();
        if t_i == 0 {
            return Err(Error::from_reason(format!(
                "forward_mtp_kv_only_batched: lane {i} token_ids must not be empty"
            )));
        }
        if prev_h.ndim()? != 2 || prev_h.shape_at(1)? != d_i64 {
            return Err(Error::from_reason(format!(
                "forward_mtp_kv_only_batched: lane {i} hidden_h shape {:?} does not match [{t_i}, {d_i64}]",
                prev_h.shape()?.as_ref()
            )));
        }
        let mut rows_i = prev_h.shape_at(0)?;
        flat_hiddens.push(prev_h);
        if let Some(pref) = prefix_h {
            if pref.ndim()? != 2 || pref.shape_at(1)? != d_i64 {
                return Err(Error::from_reason(format!(
                    "forward_mtp_kv_only_batched: lane {i} prefix_h shape {:?} has invalid dim (expected {d_i64})",
                    pref.shape()?.as_ref()
                )));
            }
            rows_i += pref.shape_at(0)?;
            flat_hiddens.push(pref);
        }
        if rows_i != t_i as i64 {
            return Err(Error::from_reason(format!(
                "forward_mtp_kv_only_batched: lane {i} hidden_h rows {rows_i} != {t_i}"
            )));
        }
        total_t = total_t.checked_add(t_i).ok_or_else(|| {
            Error::from_reason("forward_mtp_kv_only_batched: total token count overflow")
        })?;
    }

    let mut all_ids_i32 = Vec::with_capacity(total_t);
    for toks in lane_tokens {
        all_ids_i32.extend(toks.iter().map(|&id| id as i32));
    }
    let total_i64 = total_t as i64;
    let ids_arr = MxArray::from_int32(&all_ids_i32, &[total_i64])?;
    let emb = weights.tok_embeddings.take(&ids_arr, 0)?;
    let all_hiddens = MxArray::concatenate_many(flat_hiddens, Some(0))?;

    let (e_in, h_in) = match (&mtp.norm_e_w, &mtp.norm_h_w) {
        (Some(ne), Some(nh)) => (
            rms_norm_scaled(&emb, ne, eps)?,
            rms_norm_scaled(&all_hiddens, nh, eps)?,
        ),
        _ => (emb, all_hiddens),
    };
    let cat = MxArray::concatenate(&e_in, &h_in, -1)?;
    let res = mtp.mtp_linear.forward(&cat)?;

    let layer = &mtp.layers[0];
    let x_attn = rms_norm_scaled(&res, &layer.attention_norm_w, eps)?;
    let kv = layer.wkv.forward(&x_attn)?; // [total_t, 2 * hd] BF16
    let k_all = kv.slice(&[0, 0], &[total_i64, hd])?;
    let v_all = kv.slice(&[0, hd], &[total_i64, 2 * hd])?;

    let all_fp8_index = states.iter().all(|st| st.dsa_caches[0].uses_fp8_index());
    let any_fp8_index = states.iter().any(|st| st.dsa_caches[0].uses_fp8_index());
    let (k_idx_bf16_all_opt, k_idx_fp8_all_opt) =
        if let (Some(idx_w), Some(wk)) = (&layer.dsa.indexer, &layer.indexer_wk) {
            let k_raw = nc_kernels::bf16_linear(&x_attn, wk, 0.0)?;
            let k_normed = fast_layer_norm(&k_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, idx_eps)?;
            let fp8_pair = if any_fp8_index {
                Some(nc_kernels::fp8_quantize_128(&k_normed)?)
            } else {
                None
            };
            let bf16_k = if !all_fp8_index {
                Some(if fp8_indexer {
                    nc_kernels::fp8_roundtrip_128(&k_normed)?
                } else {
                    k_normed
                })
            } else {
                None
            };
            (bf16_k, fp8_pair)
        } else {
            (None, None)
        };

    // Pre-slice every lane before mutating any state so partial slicing errors cannot diverge lanes.
    let mut lane_slices: Vec<(MxArray, MxArray, Option<MxArray>, Option<MxArray>)> =
        Vec::with_capacity(n);
    let mut offset: i64 = 0;
    for (toks, st) in lane_tokens.iter().zip(states.iter()) {
        let end = offset + toks.len() as i64;
        let k_i = k_all.slice_axis(0, offset, end)?;
        let v_i = v_all.slice_axis(0, offset, end)?;
        let (k_idx_i, k_idx_s_i) = if st.dsa_caches[0].uses_fp8_index() {
            match k_idx_fp8_all_opt.as_ref() {
                Some((kq, ks)) => (
                    Some(kq.slice_axis(0, offset, end)?),
                    Some(ks.slice_axis(0, offset, end)?),
                ),
                None => (None, None),
            }
        } else {
            (
                match k_idx_bf16_all_opt.as_ref() {
                    Some(ki) => Some(ki.slice_axis(0, offset, end)?),
                    None => None,
                },
                None,
            )
        };
        lane_slices.push((k_i, v_i, k_idx_i, k_idx_s_i));
        offset = end;
    }

    {
        let mut cache_refs: Vec<&mut NemoChonkFlatDsaLayerCache> =
            states.iter_mut().map(|st| &mut st.dsa_caches[0]).collect();
        let append_items: Vec<(&MxArray, &MxArray, Option<&MxArray>, Option<&MxArray>)> =
            lane_slices
                .iter()
                .map(|(k_i, v_i, k_idx_i, k_idx_s_i)| {
                    (k_i, v_i, k_idx_i.as_ref(), k_idx_s_i.as_ref())
                })
                .collect();
        NemoChonkFlatDsaLayerCache::append_batch(&mut cache_refs, &append_items)?;
    }
    for st in states.iter_mut() {
        st.committed_len = st.dsa_caches[0].len();
    }
    Ok(())
}

/// Single-token greedy MTP draft step taking a device-resident `[1]` Int32 token ID
/// and `[1, D]` BF16 hidden state, returning `(h_next [1, D] BF16, next_tok_i32 [1] Int32)`.
///
/// Uses the MXFP4 draft shadow LM head (`mxfp4_lm_head_argmax`) when available
/// (4x lower LM-head bandwidth vs BF16, zero 1 MB FP32 logits DRAM write), falling back
/// to BF16 `lm_head_argmax` otherwise. Pure lazy GPU ops (zero `eval()` / CPU sync).
pub fn forward_mtp_draft_step_greedy(
    weights: &NemoChonkWeights,
    token_id_arr: &MxArray,
    hidden_h: &MxArray,
    state: &mut NemoChonkMtpState,
) -> Result<(MxArray, MxArray)> {
    let emb = weights.tok_embeddings.take(token_id_arr, 0)?; // [1, D] BF16
    let h_next = forward_mtp_trunk(weights, &emb, hidden_h, state)?; // [1, D] BF16
    let next_tok_i32 = if let Some((ref w_q, ref w_s)) = weights.draft_lm_head_mxfp4 {
        nc_kernels::mxfp4_lm_head_argmax(&h_next, w_q, w_s)?
    } else {
        compute_lm_argmax(weights, &h_next)?
    };
    Ok((h_next, next_tok_i32))
}

/// Autoregressively propose `depth` (`1..=3` typically) speculative draft tokens
/// starting from `(anchor_token, anchor_hidden [1, D])` on a lightweight O(1)
/// snapshot of `state` so the live committed MTP cache is never mutated.
pub fn propose_draft_tokens(
    weights: &NemoChonkWeights,
    anchor_token: u32,
    anchor_hidden: &MxArray,
    state: &NemoChonkMtpState,
    depth: usize,
) -> Result<Vec<u32>> {
    if depth == 0 {
        return Ok(Vec::new());
    }
    let d_i64 = weights.config.dim as i64;
    let mut cur_hidden = if anchor_hidden.ndim()? == 1 {
        anchor_hidden.reshape(&[1, d_i64])?
    } else if anchor_hidden.ndim()? == 2 && anchor_hidden.shape_at(0)? == 1 {
        anchor_hidden.clone()
    } else {
        let rows = anchor_hidden.shape_at(0)?;
        anchor_hidden.slice(&[rows - 1, 0], &[rows, d_i64])?
    };
    let mut cur_token = anchor_token;
    let mut draft_state = state.clone_snapshot();
    let mut proposed = Vec::with_capacity(depth);

    for _ in 0..depth {
        let (h_next, logits) =
            forward_mtp_step(weights, &[cur_token], &cur_hidden, &mut draft_state, false)?;
        let argmax = logits.argmax(-1, None)?;
        let next_ids = argmax.to_int32()?;
        let next_tok = u32::try_from(next_ids[0]).map_err(|_| {
            Error::from_reason(format!(
                "propose_draft_tokens: negative argmax token {}",
                next_ids[0]
            ))
        })?;
        proposed.push(next_tok);
        cur_token = next_tok;
        cur_hidden = h_next;
    }

    Ok(proposed)
}

// ============================================================================
// Batched Multi-Lane Lazy MTP Drafting + MXFP4 Draft LM Head + Top-16 Sparse
// ============================================================================

/// Input descriptor for one lane in [`propose_mtp_batch_lazy`].
pub struct MtpBatchProposalLane<'a> {
    /// Last emitted (anchor) token ID for this lane.
    pub anchor: u32,
    /// Post-final-norm target hidden state `[1, D]` (or `[D]`) BFloat16 at the anchor frontier.
    pub seed_hidden: &'a MxArray,
    /// Live committed MTP state (borrowed read-only; snapshotted via O(1) overlay internally).
    pub state: &'a NemoChonkMtpState,
    /// Number of speculative draft tokens to propose (`0` produces an empty proposal).
    pub max_drafts: usize,
    /// Target turn sampling configuration (determines greedy vs sampled mode and
    /// `mtp_draft_sampling_config` overrides).
    pub sampling_config: SamplingConfig,
    /// Per-lane RNG (advanced ONLY on non-greedy sampled draft steps; untouched on greedy lanes).
    pub rng: &'a mut dyn rand::Rng,
}

#[derive(Clone, Copy)]
struct MtpLanePlan {
    greedy: bool,
    draft_cfg: SamplingConfig,
    draft_greedy: bool,
    use_sparse: bool,
}

struct SparseSampleScalars {
    zero_f32: MxArray,
    one_f32: MxArray,
    inf_f32: MxArray,
    zero_i32: MxArray,
    neg_one_i32: MxArray,
    vocab_i32: MxArray,
}

impl SparseSampleScalars {
    fn new(vocab_size: usize) -> Result<Self> {
        let vocab_i32 = i32::try_from(vocab_size)
            .map_err(|_| Error::from_reason("NemoChonk MTP vocabulary exceeds Int32 range"))?;
        Ok(Self {
            zero_f32: MxArray::scalar_float(0.0)?,
            one_f32: MxArray::scalar_float(1.0)?,
            inf_f32: MxArray::scalar_float(f64::INFINITY)?,
            zero_i32: MxArray::scalar_int(0)?,
            neg_one_i32: MxArray::scalar_int(-1)?,
            vocab_i32: MxArray::scalar_int(vocab_i32)?,
        })
    }
}

fn empty_dspark_proposal() -> DsparkProposal {
    DsparkProposal {
        draft_ids: Vec::new(),
        device_draft_ids: None,
        device_draft_sparse: None,
        draft_dists: Vec::new(),
        draft_sparse_dists: Vec::new(),
        keep_probabilities: None,
    }
}

fn concat_axis0(parts: &[MxArray]) -> Result<MxArray> {
    match parts.len() {
        0 => Err(Error::from_reason("NemoChonk MTP empty axis-0 concat")),
        1 => Ok(parts[0].clone()),
        _ => MxArray::concatenate_many(parts.iter().collect(), Some(0)),
    }
}

fn build_device_sparse_rows(
    steps: Vec<(MxArray, MxArray)>,
    vocab_size: usize,
) -> Result<Option<DeviceSparseRows>> {
    if steps.is_empty() {
        return Ok(None);
    }
    if steps.len() == 1 {
        let (ids, probs) = steps
            .into_iter()
            .next()
            .ok_or_else(|| Error::from_reason("NemoChonk MTP empty sparse steps"))?;
        return Ok(Some(DeviceSparseRows {
            ids,
            probs,
            vocab_size,
        }));
    }
    let id_refs: Vec<&MxArray> = steps.iter().map(|(i, _)| i).collect();
    let prob_refs: Vec<&MxArray> = steps.iter().map(|(_, p)| p).collect();
    let ids = MxArray::concatenate_many(id_refs, Some(0))?;
    let probs = MxArray::concatenate_many(prob_refs, Some(0))?;
    Ok(Some(DeviceSparseRows {
        ids,
        probs,
        vocab_size,
    }))
}

/// On-device sparse top-K (`K <= 16`) draft distribution & inverse-CDF draw for one
/// sampled MTP lane, keeping `device_draft_ids` and `DeviceSparseRows` 100% lazy on GPU.
///
/// - Consumes precomputed batched `dflash2::topk16` candidates `(ids_16, vals_16)`
///   when available on Metal/CUDA (`vocab >= 16`), falling back to pure-MLX
///   `argpartition` (when `eff_k < vocab`) or full `arange(0..vocab)` (tiny vocab
///   `vocab <= 16`) cleanly without Metal.
/// - Emits `-1` in `sampled_id` whenever the logit row contains any `NaN` or yields
///   zero/non-finite probability mass, so `DsparkProposal::materialize_draft_ids_only`
///   rejects the degenerate cycle after the single verify sync.
/// - Simultaneously sanitizes `sparse_ids` and `sparse_probs` on invalid rows to
///   distinct in-range `[0..eff_k]` IDs and normalized `[1.0, 0.0, ...]` weights so
///   downstream `mlx_dflash2_sampled_rows(_batched)` and `put_along_axis` never
///   observe `-1`, duplicates, or `NaN` before the `-1` sentinel check fires.
fn sparse_sample_mtp_row(
    logits_1d: &MxArray,
    precomputed_topk16: Option<(&MxArray, &MxArray)>,
    no_nan: &MxArray,
    draft_cfg: SamplingConfig,
    prebuilt_u_arr: Option<&MxArray>,
    rng: &mut dyn rand::Rng,
    scalars: &SparseSampleScalars,
) -> Result<(MxArray, MxArray, MxArray)> {
    let vocab = logits_1d.shape_at(0)? as usize;
    if vocab == 0 {
        return Err(Error::from_reason(
            "NemoChonk MTP logits have empty vocabulary",
        ));
    }

    // Greedy draft override (e.g. `MLX_MTP_DRAFT_TEMPERATURE=0`) on a sampled target lane:
    // publish a 1-hot sparse distribution while keeping the RNG untouched and rejecting
    // non-finite / NaN rows via `-1` in `sampled_id`.
    if sampling::is_greedy_temperature(draft_cfg.temperature.unwrap_or(1.0)) {
        let raw_id = logits_1d
            .argmax(-1, Some(false))?
            .reshape(&[1])?
            .astype(DType::Int32)?;
        let chosen_finite = logits_1d
            .take(&raw_id, 0)?
            .isfinite()?
            .logical_and(no_nan)?;
        let sampled_id = chosen_finite
            .where_(&raw_id, &scalars.neg_one_i32)?
            .reshape(&[1])?;
        let safe_id = chosen_finite
            .where_(&raw_id, &scalars.zero_i32)?
            .reshape(&[1, 1])?;
        let probs = MxArray::ones(&[1, 1], Some(DType::Float32))?;
        return Ok((sampled_id, safe_id, probs));
    }

    let draft_top_k = draft_cfg.top_k.unwrap_or(0).max(0) as usize;
    let eff_k = if draft_top_k > 0 {
        draft_top_k.min(16).min(vocab)
    } else {
        16.min(vocab)
    };

    let (top_ids, top_vals) = if let Some((ids_16, vals_16)) = precomputed_topk16 {
        if eff_k == 16 {
            (ids_16.clone(), vals_16.clone())
        } else {
            // `dflash2::topk16` emits ascending order (index 15 is largest),
            // so the top `eff_k` entries occupy `(16 - eff_k)..16`.
            let start = (16 - eff_k) as i64;
            (
                ids_16.slice(&[start], &[16])?,
                vals_16.slice(&[start], &[16])?,
            )
        }
    } else if eff_k < vocab {
        let logits_f32 = if logits_1d.dtype()? == DType::Float32 {
            logits_1d.clone()
        } else {
            logits_1d.astype(DType::Float32)?
        };
        let neg_logits = logits_f32.negative()?;
        let sorted_idx = neg_logits.argpartition((eff_k - 1) as i32, Some(-1))?;
        let top_ids = sorted_idx
            .slice(&[0], &[eff_k as i64])?
            .astype(DType::Int32)?;
        let top_vals = logits_f32.take(&top_ids, 0)?;
        (top_ids, top_vals)
    } else {
        let top_ids = MxArray::arange(0.0, vocab as f64, None, Some(DType::Int32))?;
        (top_ids, logits_1d.clone())
    };

    let top_vals_f32 = if top_vals.dtype()? == DType::Float32 {
        top_vals
    } else {
        top_vals.astype(DType::Float32)?
    };
    let mut cfg_no_topk = draft_cfg;
    cfg_no_topk.top_k = None;
    let top_p = sampling::sampling_distribution(&top_vals_f32, Some(cfg_no_topk))?
        .astype(DType::Float32)?;

    let raw_sum = top_p.sum(None, Some(true))?;
    let elem_valid = top_p
        .greater_equal(&scalars.zero_f32)?
        .logical_and(&top_p.less(&scalars.inf_f32)?)?;
    let all_elems_valid = elem_valid
        .logical_not()?
        .astype(DType::Int32)?
        .sum(None, Some(true))?
        .equal(&scalars.zero_i32)?;
    let sum_valid = raw_sum
        .greater(&scalars.zero_f32)?
        .logical_and(&raw_sum.less(&scalars.inf_f32)?)?;
    let valid_top = sum_valid.logical_and(&all_elems_valid)?;
    let safe_sum = valid_top.where_(&raw_sum, &scalars.one_f32)?;
    let norm_p = top_p.div(&safe_sum)?;
    let norm_sum = norm_p.sum(None, Some(true))?;
    let norm_valid = norm_sum
        .greater(&scalars.zero_f32)?
        .logical_and(&norm_sum.less(&scalars.inf_f32)?)?;
    let ids_in_range = top_ids
        .greater_equal(&scalars.zero_i32)?
        .logical_and(&top_ids.less(&scalars.vocab_i32)?)?;
    let all_ids_valid = ids_in_range
        .logical_not()?
        .astype(DType::Int32)?
        .sum(None, Some(true))?
        .equal(&scalars.zero_i32)?;
    let valid_row = valid_top
        .logical_and(&norm_valid)?
        .logical_and(no_nan)?
        .logical_and(&all_ids_valid)?;

    use rand::RngExt;
    let u_arr_owned;
    let u_arr = match prebuilt_u_arr {
        Some(u) => u,
        None => {
            let u = rng.random::<f32>();
            u_arr_owned = MxArray::from_float32(&[u], &[1])?;
            &u_arr_owned
        }
    };
    let cdf = norm_p.cumsum(-1)?;
    let gt_i32 = cdf.greater(u_arr)?.astype(DType::Int32)?;
    let any_gt = gt_i32.sum(None, Some(false))?.greater(&scalars.zero_i32)?;
    let raw_slot = gt_i32.argmax(0, Some(false))?;
    let fallback_slot = norm_p.argmax(0, Some(false))?;
    let slot = any_gt.where_(&raw_slot, &fallback_slot)?.reshape(&[1])?;
    let chosen_raw = top_ids.take(&slot, 0)?.astype(DType::Int32)?;
    let chosen = valid_row
        .where_(&chosen_raw, &scalars.neg_one_i32)?
        .reshape(&[1])?;

    let fallback_ids = MxArray::arange(0.0, eff_k as f64, None, Some(DType::Int32))?;
    let mut fb_probs = vec![0.0f32; eff_k];
    if let Some(first) = fb_probs.first_mut() {
        *first = 1.0;
    }
    let fallback_probs = MxArray::from_float32(&fb_probs, &[eff_k as i64])?;
    let safe_ids = valid_row
        .where_(&top_ids, &fallback_ids)?
        .reshape(&[1, eff_k as i64])?;
    let safe_probs = valid_row
        .where_(&norm_p, &fallback_probs)?
        .reshape(&[1, eff_k as i64])?;

    Ok((chosen, safe_ids, safe_probs))
}

/// Zero-sync batched multi-lane MTP drafting for `B >= 1` lanes with heterogeneous
/// `max_drafts`, supporting all-greedy, all-sampled (via GPU top-16 `DeviceSparseRows`),
/// and mixed greedy + sampled waves.
///
/// For each depth step `d = 0..max_depth`:
/// 1. Collects the active lane subset (`d < lane.max_drafts`) and runs ONE batched
///    [`forward_mtp_trunk_batched`] across `[B_act, D]`.
/// 2. Evaluates the draft LM head ONCE across all `B_act` active lanes:
///    - All-greedy active subset: `mxfp4_lm_head_argmax` when `weights.draft_lm_head_mxfp4`
///      is present (reads 0.43 GB once, zero logits write), else `compute_lm_argmax`.
///    - Any sampled active lane with `draft_lm_head_mxfp4` and `vocab_size >= 16`:
///      fused `mxfp4_lm_head_topk16` (zero `[B, V]` logits write, zero separate `topk16`
///      re-scan, zero full-vocab `isnan` scan!) followed by single-SG
///      `nc_kernels::sparse_topk16_sample` batched across matching sampling configs.
///    - Fallback (`draft_lm_head_mxfp4 == None` or `vocab_size < 16`): full BF16
///      `compute_lm_logits` + `dflash2::topk16` / pure-MLX `sparse_sample_mtp_row`.
///
/// Returns one lazy [`DsparkProposal`] per input lane in matching order:
/// - `max_drafts == 0`: empty proposal (`device_draft_ids: None`, `device_draft_sparse: None`).
/// - Greedy lane (`max_drafts > 0`): `device_draft_ids: Some([L] Int32)`,
///   `device_draft_sparse: None`, `draft_dists: []`, `draft_sparse_dists: []`.
/// - Sampled lane (`max_drafts > 0`): `device_draft_ids: Some([L] Int32)`,
///   `device_draft_sparse: Some(DeviceSparseRows { ids: [L, K], probs: [L, K], vocab_size })`,
///   `draft_dists: []`, `draft_sparse_dists: []`.
///
/// Pure lazy GPU graph ops (zero `eval()` / CPU sync). Never mutates any lane's
/// committed [`NemoChonkMtpState`].
pub fn propose_mtp_batch_lazy(
    weights: &NemoChonkWeights,
    lanes: &mut [MtpBatchProposalLane<'_>],
) -> Result<Vec<DsparkProposal>> {
    let n_lanes = lanes.len();
    if n_lanes == 0 {
        return Ok(Vec::new());
    }

    let max_depth = lanes.iter().map(|l| l.max_drafts).max().unwrap_or(0);
    if max_depth == 0 {
        return Ok((0..n_lanes).map(|_| empty_dspark_proposal()).collect());
    }

    let mtp = weights.mtp.as_ref().ok_or_else(|| {
        Error::from_reason("propose_mtp_batch_lazy: model has no MTP weights loaded")
    })?;
    if weights.config.mtp.is_none() {
        return Err(Error::from_reason(
            "propose_mtp_batch_lazy: model config has no mtp section",
        ));
    }
    if mtp.layers.is_empty() {
        return Err(Error::from_reason(
            "propose_mtp_batch_lazy: model MTP has 0 layers",
        ));
    }

    let d_i64 = weights.config.dim as i64;
    let vocab_i64 = weights.lm_head_w.shape_at(0)?;
    let vocab_size = usize::try_from(vocab_i64)
        .map_err(|_| Error::from_reason("propose_mtp_batch_lazy: invalid vocab_size"))?;
    if vocab_size == 0 {
        return Err(Error::from_reason(
            "propose_mtp_batch_lazy: model has empty vocabulary",
        ));
    }

    let mut plans: Vec<MtpLanePlan> = Vec::with_capacity(n_lanes);
    let mut draft_states: Vec<Option<NemoChonkMtpState>> = Vec::with_capacity(n_lanes);
    let mut cur_embed_ids: Vec<Option<MxArray>> = vec![None; n_lanes];
    let mut cur_hiddens: Vec<Option<MxArray>> = Vec::with_capacity(n_lanes);
    let mut lane_draft_ids: Vec<Vec<MxArray>> = Vec::with_capacity(n_lanes);
    let mut lane_sparse_steps: Vec<Vec<(MxArray, MxArray)>> = Vec::with_capacity(n_lanes);
    let mut step0_anchors_i32: Vec<i32> = Vec::with_capacity(n_lanes);
    let mut init_cache_lens: Vec<Vec<(usize, usize)>> = Vec::with_capacity(n_lanes);

    // Validate every active lane upfront (before touching any RNG) and build O(1)
    // read-only overlay snapshots.
    for (i, lane) in lanes.iter().enumerate() {
        let greedy =
            sampling::is_greedy_temperature(lane.sampling_config.temperature.unwrap_or(1.0));
        let draft_cfg = mtp_draft_sampling_config(lane.sampling_config);
        let draft_greedy = sampling::is_greedy_temperature(draft_cfg.temperature.unwrap_or(1.0));
        let use_sparse = !greedy;
        plans.push(MtpLanePlan {
            greedy,
            draft_cfg,
            draft_greedy,
            use_sparse,
        });

        if lane.max_drafts == 0 {
            draft_states.push(None);
            cur_hiddens.push(None);
            lane_draft_ids.push(Vec::new());
            lane_sparse_steps.push(Vec::new());
            init_cache_lens.push(Vec::new());
            continue;
        }

        if lane.state.dsa_caches.len() != mtp.layers.len() {
            return Err(Error::from_reason(format!(
                "propose_mtp_batch_lazy: lane {i} state has {} caches, expected {}",
                lane.state.dsa_caches.len(),
                mtp.layers.len()
            )));
        }
        let anchor_i32 = i32::try_from(lane.anchor).map_err(|_| {
            Error::from_reason(format!(
                "propose_mtp_batch_lazy: lane {i} anchor {} overflows i32",
                lane.anchor
            ))
        })?;
        if (lane.anchor as usize) >= vocab_size {
            return Err(Error::from_reason(format!(
                "propose_mtp_batch_lazy: lane {i} anchor {} >= vocab_size {vocab_size}",
                lane.anchor
            )));
        }
        let h_norm = if lane.seed_hidden.ndim()? == 1 {
            if lane.seed_hidden.shape_at(0)? != d_i64 {
                return Err(Error::from_reason(format!(
                    "propose_mtp_batch_lazy: lane {i} seed_hidden shape {:?} does not match [{d_i64}]",
                    lane.seed_hidden.shape()?.as_ref()
                )));
            }
            lane.seed_hidden.reshape(&[1, d_i64])?
        } else if lane.seed_hidden.ndim()? == 2
            && lane.seed_hidden.shape_at(0)? == 1
            && lane.seed_hidden.shape_at(1)? == d_i64
        {
            lane.seed_hidden.clone()
        } else {
            return Err(Error::from_reason(format!(
                "propose_mtp_batch_lazy: lane {i} seed_hidden shape {:?} does not match [1, {d_i64}]",
                lane.seed_hidden.shape()?.as_ref()
            )));
        };

        let layer_lens: Vec<(usize, usize)> = lane
            .state
            .dsa_caches
            .iter()
            .map(|c| (c.base_len(), c.overlay_len()))
            .collect();
        init_cache_lens.push(layer_lens);
        step0_anchors_i32.push(anchor_i32);
        draft_states.push(Some(lane.state.clone_snapshot()));
        cur_hiddens.push(Some(h_norm));
        lane_draft_ids.push(Vec::with_capacity(lane.max_drafts));
        lane_sparse_steps.push(if use_sparse {
            Vec::with_capacity(lane.max_drafts)
        } else {
            Vec::new()
        });
    }

    // Pre-plan all `max_depth` steps and pack step-0 anchors, constant `block_tables_1`
    // + `q_seq_ids_1`, per-step `q_positions`, scalar `0`/`-1`, and all `max_depth` steps'
    // `uniforms` (+ mixed group gather indices) into ONE `PackedU32Builder` H2D upload.
    let mtp_cfg = weights.config.mtp.as_ref().ok_or_else(|| {
        Error::from_reason("propose_mtp_batch_lazy: model config has no mtp section")
    })?;
    let mtp_dsa_cfg = mtp_cfg.dsa.as_ref().or(weights.config.dsa.as_ref());
    let dsa_mode = if mtp_dsa_cfg.is_some() {
        DsaMode::Full
    } else {
        DsaMode::Off
    };
    let topk = mtp_dsa_cfg.map_or(usize::MAX, |d| d.topk);
    let is_hd256 = weights.config.head_dim == 256;
    let use_mxfp4_sparse = weights.draft_lm_head_mxfp4.is_some() && vocab_size >= 16;
    let n_mtp_layers = mtp.layers.len();

    struct SampleGroupPlan {
        temp: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        positions: Vec<usize>,
        uniforms_slot: PackedU32Slot,
        gather_idx_slot: Option<PackedU32Slot>,
    }

    struct StepPlan {
        active: Vec<usize>,
        all_greedy: bool,
        q_pos_slots: Vec<Vec<Option<PackedU32Slot>>>,
        mxfp4_groups: Vec<SampleGroupPlan>,
        fallback_u_slots: Vec<Option<PackedU32Slot>>,
    }

    let est_views = 4 + max_depth * (n_lanes * n_mtp_layers + n_lanes + 2);
    let est_words = est_views * 4 + step0_anchors_i32.len();
    let mut pack = PackedU32Builder::with_capacity(est_words, est_views);

    let step0_anchors_slot =
        pack.push_i32(&step0_anchors_i32, &[step0_anchors_i32.len() as i64])?;
    let (block_tables_1_slot, q_seq_ids_1_slot) = if is_hd256 {
        (
            Some(pack.push_i32(&[0i32], &[1, 1])?),
            Some(pack.push_i32(&[0i32], &[1])?),
        )
    } else {
        (None, None)
    };

    let mut need_pack_zero_i32 = false;
    let mut need_pack_neg_one_i32 = false;
    let mut step_plans: Vec<StepPlan> = Vec::with_capacity(max_depth);

    use rand::RngExt;
    for step in 0..max_depth {
        let active: Vec<usize> = (0..n_lanes)
            .filter(|&i| step < lanes[i].max_drafts)
            .collect();
        if active.is_empty() {
            break;
        }
        let b_act = active.len();
        let all_greedy = active.iter().all(|&i| plans[i].greedy);

        let q_pos_slots: Vec<Vec<Option<PackedU32Slot>>> = (0..n_mtp_layers)
            .map(|li| {
                let mut layer_slots: Vec<Option<PackedU32Slot>> = Vec::with_capacity(b_act);
                for &i in &active {
                    let (base_len, init_ov) = init_cache_lens[i][li];
                    let start_pos = base_len + init_ov + step;
                    let total_after = start_pos + 1;
                    let needs_qpos = is_hd256
                        && (base_len == 0
                            || (total_after > topk && !matches!(dsa_mode, DsaMode::Off)));
                    if needs_qpos {
                        layer_slots.push(Some(pack.push_i32(&[start_pos as i32], &[1])?));
                    } else {
                        layer_slots.push(None);
                    }
                }
                Ok(layer_slots)
            })
            .collect::<Result<_>>()?;

        let mut mxfp4_groups: Vec<SampleGroupPlan> = Vec::new();
        let mut fallback_u_slots: Vec<Option<PackedU32Slot>> = Vec::new();

        if !all_greedy && use_mxfp4_sparse {
            #[allow(clippy::type_complexity)]
            let mut raw_groups: Vec<(
                (u32, i32, u32, u32),
                f32,
                i32,
                f32,
                f32,
                Vec<usize>,
            )> = Vec::new();
            for (pos, &i) in active.iter().enumerate() {
                if plans[i].greedy {
                    need_pack_zero_i32 = true;
                    need_pack_neg_one_i32 = true;
                } else {
                    if step + 1 < lanes[i].max_drafts {
                        need_pack_zero_i32 = true;
                    }
                    let cfg = plans[i].draft_cfg;
                    let temp = cfg.temperature.unwrap_or(1.0) as f32;
                    let top_k = cfg.top_k.unwrap_or(0).max(0);
                    let top_p = cfg.top_p.unwrap_or(1.0) as f32;
                    let min_p = cfg.min_p.unwrap_or(0.0) as f32;
                    let key = (temp.to_bits(), top_k, top_p.to_bits(), min_p.to_bits());
                    if let Some(group) = raw_groups.iter_mut().find(|g| g.0 == key) {
                        group.5.push(pos);
                    } else {
                        raw_groups.push((key, temp, top_k, top_p, min_p, vec![pos]));
                    }
                }
            }
            for (_key, temp, top_k, top_p, min_p, positions) in raw_groups {
                let m = positions.len();
                let mut uniforms_vec = Vec::with_capacity(m);
                for &pos in &positions {
                    let i = active[pos];
                    if plans[i].draft_greedy {
                        uniforms_vec.push(0.0f32);
                    } else {
                        uniforms_vec.push(lanes[i].rng.random::<f32>());
                    }
                }
                let uniforms_slot = pack.push_f32(&uniforms_vec, &[m as i64])?;
                let gather_idx_slot = if m > 1 && m < b_act {
                    let idx_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
                    Some(pack.push_i32(&idx_i32, &[m as i64])?)
                } else {
                    None
                };
                mxfp4_groups.push(SampleGroupPlan {
                    temp,
                    top_k,
                    top_p,
                    min_p,
                    positions,
                    uniforms_slot,
                    gather_idx_slot,
                });
            }
        } else if !all_greedy {
            fallback_u_slots.reserve(b_act);
            for &i in &active {
                if plans[i].use_sparse && !plans[i].draft_greedy {
                    let u = lanes[i].rng.random::<f32>();
                    fallback_u_slots.push(Some(pack.push_f32(&[u], &[1])?));
                } else {
                    fallback_u_slots.push(None);
                }
            }
        }

        step_plans.push(StepPlan {
            active,
            all_greedy,
            q_pos_slots,
            mxfp4_groups,
            fallback_u_slots,
        });
    }

    let zero_i32_slot = if need_pack_zero_i32 {
        Some(pack.push_i32(&[0i32], &[])?)
    } else {
        None
    };
    let neg_one_i32_slot = if need_pack_neg_one_i32 {
        Some(pack.push_i32(&[-1i32], &[])?)
    } else {
        None
    };

    let packed_views = pack.finish()?;
    let block_tables_1 = block_tables_1_slot.map(|s| &packed_views[s.index()]);
    let q_seq_ids_1 = q_seq_ids_1_slot.map(|s| &packed_views[s.index()]);
    let packed_zero_i32 = zero_i32_slot.map(|s| &packed_views[s.index()]);
    let packed_neg_one_i32 = neg_one_i32_slot.map(|s| &packed_views[s.index()]);

    // Construct `SparseSampleScalars` lazily ONLY on the non-MXFP4 fallback path
    // (avoids 6 scalar MxArray allocations on every CUDA/Metal MXFP4 draft cycle).
    let mut sparse_scalars: Option<SparseSampleScalars> = None;

    // Fast-path carryover `(tok_ids_batch, hidden_hs)` when consecutive steps share
    // the exact same active lane set (avoids slicing + `Concatenate` between steps).
    let mut carryover_batch: Option<(MxArray, MxArray)> = None;

    // On CUDA with `1 <= B <= 8` and `head_dim == 256`, stage per-step `[B, 256]` K/V and
    // `[B, 128]` indexer K (+ optional `[B, 1]` FP8 scale) in lightweight `Vec<MxArray>`
    // (zero `concatenate` launches!) and dispatch ONE batched CUDA indexer + ONE batched
    // CUDA MQA kernel per draft step across all `B` lanes.
    let fp8_indexer = mtp_dsa_cfg.is_some_and(|d| d.fp8_indexer);
    let mut batched_overlay = if let Some(first_sp) = step_plans.first() {
        BatchedMtpOverlayState::try_new(
            weights,
            lanes,
            &first_sp.active,
            dsa_mode,
            fp8_indexer,
            topk,
        )?
    } else {
        None
    };

    for (step, sp) in step_plans.iter().enumerate() {
        let active = &sp.active;
        let b_act = active.len();
        let next_same_active = step_plans
            .get(step + 1)
            .is_some_and(|next_sp| next_sp.active == *active);

        // 1. Gather active lanes' device token IDs & hidden states into [B_act] / [B_act, D].
        let (tok_ids_batch, hidden_hs) = if let Some((carry_ids, carry_hs)) = carryover_batch.take()
        {
            (carry_ids, carry_hs)
        } else {
            let tok_ids = if step == 0 {
                packed_views[step0_anchors_slot.index()].clone()
            } else if b_act == 1 {
                cur_embed_ids[active[0]].take().ok_or_else(|| {
                    Error::from_reason("propose_mtp_batch_lazy: missing embed token")
                })?
            } else {
                let mut id_parts = Vec::with_capacity(b_act);
                for &i in active {
                    id_parts.push(cur_embed_ids[i].take().ok_or_else(|| {
                        Error::from_reason("propose_mtp_batch_lazy: missing embed token")
                    })?);
                }
                concat_axis0(&id_parts)?
            };
            let hs = if b_act == 1 {
                cur_hiddens[active[0]].take().ok_or_else(|| {
                    Error::from_reason("propose_mtp_batch_lazy: missing hidden state")
                })?
            } else {
                let mut h_parts = Vec::with_capacity(b_act);
                for &i in active {
                    h_parts.push(cur_hiddens[i].take().ok_or_else(|| {
                        Error::from_reason("propose_mtp_batch_lazy: missing hidden state")
                    })?);
                }
                concat_axis0(&h_parts)?
            };
            (tok_ids, hs)
        };
        let embs = weights.tok_embeddings.take(&tok_ids_batch, 0)?; // [B_act, D] BF16

        // 2. Run ONE batched MTP trunk pass across all B_act active lanes.
        let mut active_states: Vec<NemoChonkMtpState> = Vec::with_capacity(b_act);
        for &i in active {
            active_states.push(draft_states[i].take().ok_or_else(|| {
                Error::from_reason("propose_mtp_batch_lazy: missing draft MTP state")
            })?);
        }
        let keep_overlay = match batched_overlay.as_mut() {
            Some(ov) => ov.restrict_to_active(active)?,
            None => false,
        };
        if !keep_overlay && let Some(ov_dropped) = batched_overlay.take() {
            let mut state_refs: Vec<&mut NemoChonkMtpState> = active_states.iter_mut().collect();
            ov_dropped.flush_to_states(&mut state_refs)?;
        }
        let step_q_pos_refs: Vec<Vec<Option<&MxArray>>> = sp
            .q_pos_slots
            .iter()
            .map(|layer_slots| {
                layer_slots
                    .iter()
                    .map(|opt| opt.map(|slot| &packed_views[slot.index()]))
                    .collect()
            })
            .collect();
        let h_next_batch = {
            let mut state_refs: Vec<&mut NemoChonkMtpState> = active_states.iter_mut().collect();
            forward_mtp_trunk_batched_with_meta(
                weights,
                &embs,
                &hidden_hs,
                &mut state_refs,
                block_tables_1,
                q_seq_ids_1,
                Some(&step_q_pos_refs),
                Some(&mut batched_overlay),
            )?
        };
        for (&i, st) in active.iter().zip(active_states) {
            if step + 1 < lanes[i].max_drafts {
                draft_states[i] = Some(st);
            }
        }

        // 3. Batched draft LM head + greedy/sparse selection.
        if sp.all_greedy {
            let ids_batch = if let Some((ref w_q, ref w_s)) = weights.draft_lm_head_mxfp4 {
                nc_kernels::mxfp4_lm_head_argmax(&h_next_batch, w_q, w_s)?
            } else {
                compute_lm_argmax(weights, &h_next_batch)?
            };
            for (pos, &i) in active.iter().enumerate() {
                let pos_i64 = pos as i64;
                let next_id = if b_act == 1 {
                    ids_batch.reshape(&[1])?
                } else {
                    ids_batch.slice(&[pos_i64], &[pos_i64 + 1])?
                };
                lane_draft_ids[i].push(next_id.clone());
                if !next_same_active && step + 1 < lanes[i].max_drafts {
                    cur_embed_ids[i] = Some(next_id);
                    let h_i = if b_act == 1 {
                        h_next_batch.clone()
                    } else {
                        h_next_batch.slice(&[pos_i64, 0], &[pos_i64 + 1, d_i64])?
                    };
                    cur_hiddens[i] = Some(h_i);
                }
            }
            if next_same_active {
                carryover_batch = Some((ids_batch.reshape(&[b_act as i64])?, h_next_batch));
            }
        } else if let Some((ref w_q, ref w_s)) = weights.draft_lm_head_mxfp4
            && vocab_size >= 16
        {
            let vocab_i32 = i32::try_from(vocab_size).map_err(|_| {
                Error::from_reason("propose_mtp_batch_lazy: vocabulary exceeds Int32 range")
            })?;
            // Fused 2-stage MXFP4 LM-head top-16 + NaN check: zero [B_act, V] logits write!
            let (top16_ids, top16_vals, batch_no_nan) =
                nc_kernels::mxfp4_lm_head_topk16(&h_next_batch, w_q, w_s)?;

            let mut step_out: Vec<Option<(MxArray, Option<MxArray>, Option<(MxArray, MxArray)>)>> =
                vec![None; b_act];

            // Handle any greedy lanes in a mixed greedy+sampled wave.
            for (pos, &i) in active.iter().enumerate() {
                if !plans[i].greedy {
                    continue;
                }
                let zero_i32 = packed_zero_i32.ok_or_else(|| {
                    Error::from_reason("propose_mtp_batch_lazy: missing packed zero_i32")
                })?;
                let neg_one_i32 = packed_neg_one_i32.ok_or_else(|| {
                    Error::from_reason("propose_mtp_batch_lazy: missing packed neg_one_i32")
                })?;
                let pos_i64 = pos as i64;
                let raw_id = top16_ids
                    .slice(&[pos_i64, 15], &[pos_i64 + 1, 16])?
                    .reshape(&[1])?;
                let top_val = top16_vals
                    .slice(&[pos_i64, 15], &[pos_i64 + 1, 16])?
                    .reshape(&[1])?;
                let no_nan_i = if b_act == 1 {
                    batch_no_nan.reshape(&[1])?
                } else {
                    batch_no_nan.slice(&[pos_i64], &[pos_i64 + 1])?
                };
                let valid = top_val
                    .isfinite()?
                    .logical_and(&no_nan_i)?
                    .logical_and(&raw_id.greater_equal(zero_i32)?)?;
                let published_id = valid.where_(&raw_id, neg_one_i32)?;
                let safe_embed_id = if step + 1 < lanes[i].max_drafts {
                    Some(published_id.maximum(zero_i32)?)
                } else {
                    None
                };
                step_out[pos] = Some((published_id, safe_embed_id, None));
            }

            let mut homogeneous_safe_embed_batch: Option<MxArray> = None;

            for grp in &sp.mxfp4_groups {
                let positions = &grp.positions;
                let m = positions.len();
                let uniforms = &packed_views[grp.uniforms_slot.index()];
                let (g_ids, g_vals, g_no_nan) = if m == b_act {
                    (top16_ids.clone(), top16_vals.clone(), batch_no_nan.clone())
                } else if m == 1 {
                    let p0 = positions[0] as i64;
                    (
                        top16_ids.slice(&[p0, 0], &[p0 + 1, 16])?,
                        top16_vals.slice(&[p0, 0], &[p0 + 1, 16])?,
                        batch_no_nan.slice(&[p0], &[p0 + 1])?,
                    )
                } else {
                    let idx_arr = match grp.gather_idx_slot {
                        Some(slot) => &packed_views[slot.index()],
                        None => {
                            return Err(Error::from_reason(
                                "propose_mtp_batch_lazy: missing packed group gather indices",
                            ));
                        }
                    };
                    (
                        top16_ids.take(idx_arr, 0)?,
                        top16_vals.take(idx_arr, 0)?,
                        batch_no_nan.take(idx_arr, 0)?,
                    )
                };

                let (sampled_batch, sp_ids_batch, sp_probs_batch) =
                    nc_kernels::sparse_topk16_sample(
                        &g_ids, &g_vals, &g_no_nan, uniforms, grp.temp, grp.top_k, grp.top_p,
                        grp.min_p, vocab_i32,
                    )?;
                let eff_k = sp_ids_batch.shape_at(1)?;

                // Run `sampled_batch.maximum(&zero_i32)` ONCE per sample group (not per lane),
                // and SKIP completely on the final draft step when no lane in this group continues!
                let any_continues = positions
                    .iter()
                    .any(|&pos| step + 1 < lanes[active[pos]].max_drafts);
                let safe_embed_batch = if any_continues {
                    let zero_i32 = packed_zero_i32.ok_or_else(|| {
                        Error::from_reason("propose_mtp_batch_lazy: missing packed zero_i32")
                    })?;
                    Some(sampled_batch.maximum(zero_i32)?)
                } else {
                    None
                };

                let direct_carryover = next_same_active && m == b_act && sp.mxfp4_groups.len() == 1;
                if direct_carryover {
                    homogeneous_safe_embed_batch = safe_embed_batch
                        .as_ref()
                        .map(|b| b.reshape(&[b_act as i64]))
                        .transpose()?;
                }

                for (j, &pos) in positions.iter().enumerate() {
                    let j_i64 = j as i64;
                    let (sampled_id, sp_ids, sp_probs) = if m == 1 {
                        (
                            sampled_batch.reshape(&[1])?,
                            sp_ids_batch.clone(),
                            sp_probs_batch.clone(),
                        )
                    } else {
                        (
                            sampled_batch.slice(&[j_i64], &[j_i64 + 1])?,
                            sp_ids_batch.slice(&[j_i64, 0], &[j_i64 + 1, eff_k])?,
                            sp_probs_batch.slice(&[j_i64, 0], &[j_i64 + 1, eff_k])?,
                        )
                    };
                    let safe_embed_id = if !direct_carryover
                        && step + 1 < lanes[active[pos]].max_drafts
                        && let Some(ref sb) = safe_embed_batch
                    {
                        Some(if m == 1 {
                            sb.reshape(&[1])?
                        } else {
                            sb.slice(&[j_i64], &[j_i64 + 1])?
                        })
                    } else {
                        None
                    };
                    step_out[pos] = Some((sampled_id, safe_embed_id, Some((sp_ids, sp_probs))));
                }
            }

            for (pos, &i) in active.iter().enumerate() {
                let pos_i64 = pos as i64;
                let (published_id, next_embed_id, sparse_row) =
                    step_out[pos].take().ok_or_else(|| {
                        Error::from_reason("propose_mtp_batch_lazy: missing fused topk16 output")
                    })?;
                if let Some((sp_ids, sp_probs)) = sparse_row {
                    lane_sparse_steps[i].push((sp_ids, sp_probs));
                }
                lane_draft_ids[i].push(published_id);
                if homogeneous_safe_embed_batch.is_none() && step + 1 < lanes[i].max_drafts {
                    cur_embed_ids[i] = Some(next_embed_id.ok_or_else(|| {
                        Error::from_reason("propose_mtp_batch_lazy: missing next_embed_id")
                    })?);
                    let h_i = if b_act == 1 {
                        h_next_batch.clone()
                    } else {
                        h_next_batch.slice(&[pos_i64, 0], &[pos_i64 + 1, d_i64])?
                    };
                    cur_hiddens[i] = Some(h_i);
                }
            }
            if let Some(carry_ids) = homogeneous_safe_embed_batch {
                carryover_batch = Some((carry_ids, h_next_batch));
            }
        } else {
            let logits_batch = compute_lm_logits(weights, &h_next_batch)?;
            if sparse_scalars.is_none() {
                sparse_scalars = Some(SparseSampleScalars::new(vocab_size)?);
            }
            let scalars = sparse_scalars.as_ref().ok_or_else(|| {
                Error::from_reason("propose_mtp_batch_lazy: missing sparse sample scalars")
            })?;
            let any_need_topk16 = vocab_size >= 16
                && active
                    .iter()
                    .any(|&i| plans[i].use_sparse && !plans[i].draft_greedy);
            let topk_step = if any_need_topk16 {
                // `dflash2::topk16` handles [B_act, V] BF16/F16/F32 directly and emits
                // ascending (ids [B_act, 16] Int32, vals [B_act, 16] Float32).
                dflash2_kernels::topk16(&logits_batch)
            } else {
                None
            };
            let batch_no_nan = logits_batch
                .isnan()?
                .astype(DType::Int32)?
                .sum(Some(&[-1]), Some(false))?
                .equal(&scalars.zero_i32)?;

            for (pos, &i) in active.iter().enumerate() {
                let pos_i64 = pos as i64;
                let logits_row = if b_act == 1 {
                    logits_batch.reshape(&[vocab_i64])?
                } else {
                    logits_batch
                        .slice(&[pos_i64, 0], &[pos_i64 + 1, vocab_i64])?
                        .reshape(&[vocab_i64])?
                };
                let continues = step + 1 < lanes[i].max_drafts;

                let (published_id, next_embed_id) = if plans[i].greedy {
                    let id_k = logits_row
                        .argmax(-1, Some(false))?
                        .reshape(&[1])?
                        .astype(DType::Int32)?;
                    let next_id = continues.then(|| id_k.clone());
                    (id_k, next_id)
                } else {
                    let row_topk = if !plans[i].draft_greedy
                        && let Some((ref b_ids, ref b_vals)) = topk_step
                    {
                        Some((
                            b_ids
                                .slice(&[pos_i64, 0], &[pos_i64 + 1, 16])?
                                .reshape(&[16])?,
                            b_vals
                                .slice(&[pos_i64, 0], &[pos_i64 + 1, 16])?
                                .reshape(&[16])?,
                        ))
                    } else {
                        None
                    };
                    let no_nan_i = if b_act == 1 {
                        batch_no_nan.reshape(&[1])?
                    } else {
                        batch_no_nan.slice(&[pos_i64], &[pos_i64 + 1])?
                    };
                    let u_arr = sp
                        .fallback_u_slots
                        .get(pos)
                        .and_then(|opt| opt.map(|slot| &packed_views[slot.index()]));
                    let (sampled_id, sp_ids, sp_probs) = sparse_sample_mtp_row(
                        &logits_row,
                        row_topk.as_ref().map(|(ids, vals)| (ids, vals)),
                        &no_nan_i,
                        plans[i].draft_cfg,
                        u_arr,
                        lanes[i].rng,
                        scalars,
                    )?;
                    lane_sparse_steps[i].push((sp_ids, sp_probs));
                    // Clamp chaining embed index to >= 0 only if this lane continues to `step + 1`.
                    let safe_embed_id = if continues {
                        Some(sampled_id.maximum(&scalars.zero_i32)?)
                    } else {
                        None
                    };
                    (sampled_id, safe_embed_id)
                };

                lane_draft_ids[i].push(published_id);
                if continues {
                    cur_embed_ids[i] = next_embed_id;
                    let h_i = if b_act == 1 {
                        h_next_batch.clone()
                    } else {
                        h_next_batch.slice(&[pos_i64, 0], &[pos_i64 + 1, d_i64])?
                    };
                    cur_hiddens[i] = Some(h_i);
                }
            }
        }
    }

    let mut proposals = Vec::with_capacity(n_lanes);
    for (ids_steps, sparse_steps) in lane_draft_ids.into_iter().zip(lane_sparse_steps) {
        if ids_steps.is_empty() {
            proposals.push(empty_dspark_proposal());
            continue;
        }
        let device_ids = concat_axis0(&ids_steps)?;
        let device_sparse = build_device_sparse_rows(sparse_steps, vocab_size)?;
        proposals.push(DsparkProposal {
            draft_ids: Vec::new(),
            device_draft_ids: Some(device_ids),
            device_draft_sparse: device_sparse,
            draft_dists: Vec::new(),
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        });
    }

    Ok(proposals)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u32() as f64) / (u32::MAX as f64);
            lo + (hi - lo) * (u as f32)
        }
        fn vec_f32(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32_range(lo, hi)).collect()
        }
    }

    fn bf16_from_f32(vals: &[f32], shape: &[i64]) -> MxArray {
        MxArray::from_float32(vals, shape)
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("astype bf16")
    }

    fn eval_f32_vec(a: &MxArray) -> Vec<f32> {
        a.astype(DType::Float32)
            .expect("astype f32")
            .to_float32_vec()
            .expect("to_float32_vec")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    /// GPU parity test comparing the batched multi-lane CUDA flat+overlay indexer + MQA
    /// (`dsa_flat_overlay_indexer_topk_lanes_cuda` + `dsa_flat_overlay_mqa_lanes_cuda`)
    /// against the existing per-lane flat+overlay path (`dsa_indexer_topk_with_overlay` +
    /// `dsa_flat_overlay_mqa`) across:
    /// - `B = 2, 4`
    /// - mixed dense + sparse lanes (including a lane transitioning dense -> sparse as `ov_len` grows)
    ///   plus all-dense (`topk_indices = None`)
    /// - `ov_len = 1, 2, 3`
    /// - both BF16 (`is_fp8 = false`) and native FP8 E4M3FN+UE8M0 (`is_fp8 = true`) indexers
    #[test]
    fn batched_flat_overlay_dsa_lanes_cuda_parity() {
        let mut rng = Lcg::new(0xB2B2_5151);
        let h_q = 16usize;
        let h_idx = 4usize;
        let hd = 256usize;
        let idx_dim = 128usize;
        let topk = 64usize;
        let sm_scale = (hd as f32).sqrt().recip();
        let idx_scale = ((idx_dim * h_idx) as f32).sqrt().recip();

        let cuda_active =
            crate::accelerator::cuda_ops_available() && nc_kernels::cuda_kernels_available();

        let bt_1 = MxArray::zeros(&[1, 1], Some(DType::Int32)).expect("bt_1");
        let sid_1 = MxArray::zeros(&[1], Some(DType::Int32)).expect("sid_1");

        // Mixed dense + sparse configurations for B = 2 and B = 4:
        // - B = 2: lane 0 dense (32 + ov <= 64), lane 1 sparse (160 + ov > 64)
        // - B = 4: lane 0 dense (24), lane 1 sparse (140), lane 2 crosses 64 at ov_len=3 (62+3=65), lane 3 sparse (220)
        // - All-dense cases for B = 2 ([20, 48]) and B = 4 ([12, 28, 44, 60])
        let mixed_cases: &[&[i32]] = &[&[32, 160], &[24, 140, 62, 220]];
        let all_dense_cases: &[&[i32]] = &[&[20, 48], &[12, 28, 44, 60]];

        for &base_lens in mixed_cases {
            let b = base_lens.len();
            let b_i64 = b as i64;
            for &is_fp8 in &[false, true] {
                let mut k_bases = Vec::with_capacity(b);
                let mut v_bases = Vec::with_capacity(b);
                let mut ik_bases = Vec::with_capacity(b);
                let mut iks_bases = Vec::with_capacity(b);

                for &bl in base_lens {
                    let bl_u = bl as usize;
                    let bl_i64 = i64::from(bl);
                    k_bases.push(bf16_from_f32(
                        &rng.vec_f32(bl_u * hd, -0.7, 0.7),
                        &[bl_i64, hd as i64],
                    ));
                    v_bases.push(bf16_from_f32(
                        &rng.vec_f32(bl_u * hd, -0.7, 0.7),
                        &[bl_i64, hd as i64],
                    ));
                    let ik_bf16 = bf16_from_f32(
                        &rng.vec_f32(bl_u * idx_dim, -0.8, 0.8),
                        &[bl_i64, idx_dim as i64],
                    );
                    if is_fp8 {
                        let (kq, ks) = nc_kernels::fp8_quantize_128(&ik_bf16).expect("fp8 base");
                        ik_bases.push(kq);
                        iks_bases.push(ks);
                    } else {
                        ik_bases.push(ik_bf16);
                    }
                }

                let mut ov_k_all = Vec::with_capacity(3);
                let mut ov_v_all = Vec::with_capacity(3);
                let mut ov_ik_all = Vec::with_capacity(3);
                let mut ov_iks_all = Vec::with_capacity(3);
                for _ in 0..3 {
                    ov_k_all.push(bf16_from_f32(
                        &rng.vec_f32(b * hd, -0.7, 0.7),
                        &[b_i64, hd as i64],
                    ));
                    ov_v_all.push(bf16_from_f32(
                        &rng.vec_f32(b * hd, -0.7, 0.7),
                        &[b_i64, hd as i64],
                    ));
                    let ik_step = bf16_from_f32(
                        &rng.vec_f32(b * idx_dim, -0.8, 0.8),
                        &[b_i64, idx_dim as i64],
                    );
                    if is_fp8 {
                        let (kq, ks) = nc_kernels::fp8_quantize_128(&ik_step).expect("fp8 ov");
                        ov_ik_all.push(kq);
                        ov_iks_all.push(ks);
                    } else {
                        ov_ik_all.push(ik_step);
                    }
                }

                for ov_len in 1..=3usize {
                    let q = bf16_from_f32(
                        &rng.vec_f32(b * h_q * hd, -0.7, 0.7),
                        &[b_i64, h_q as i64, hd as i64],
                    );
                    let q_idx = bf16_from_f32(
                        &rng.vec_f32(b * h_idx * idx_dim, -0.8, 0.8),
                        &[b_i64, h_idx as i64, idx_dim as i64],
                    );
                    let weights =
                        bf16_from_f32(&rng.vec_f32(b * h_idx, 0.1, 1.5), &[b_i64, h_idx as i64]);

                    let k_base_refs: Vec<&MxArray> = k_bases.iter().collect();
                    let v_base_refs: Vec<&MxArray> = v_bases.iter().collect();
                    let ik_base_refs: Vec<&MxArray> = ik_bases.iter().collect();
                    let iks_base_refs: Option<Vec<&MxArray>> = if is_fp8 {
                        Some(iks_bases.iter().collect())
                    } else {
                        None
                    };
                    let ov_k_refs: Vec<&MxArray> = ov_k_all[..ov_len].iter().collect();
                    let ov_v_refs: Vec<&MxArray> = ov_v_all[..ov_len].iter().collect();
                    let ov_ik_refs: Vec<&MxArray> = ov_ik_all[..ov_len].iter().collect();
                    let ov_iks_refs: Option<Vec<&MxArray>> = if is_fp8 {
                        Some(ov_iks_all[..ov_len].iter().collect())
                    } else {
                        None
                    };

                    let tk_opt = nc_kernels::dsa_flat_overlay_indexer_topk_lanes_cuda(
                        &q_idx,
                        &weights,
                        &ik_base_refs,
                        iks_base_refs.as_deref(),
                        &ov_ik_refs,
                        ov_iks_refs.as_deref(),
                        base_lens,
                        topk as i32,
                        is_fp8,
                    )
                    .expect("indexer wrapper call");

                    if !cuda_active {
                        assert!(tk_opt.is_none(), "expected None off CUDA");
                        let mqa_opt = nc_kernels::dsa_flat_overlay_mqa_lanes_cuda(
                            &q,
                            &k_base_refs,
                            &v_base_refs,
                            &ov_k_refs,
                            &ov_v_refs,
                            None,
                            base_lens,
                            topk as i32,
                            sm_scale,
                        )
                        .expect("mqa wrapper call");
                        assert!(mqa_opt.is_none(), "expected None off CUDA");
                        continue;
                    }

                    let tk_batched = tk_opt.expect("CUDA indexer lanes returned None");
                    let out_batched = nc_kernels::dsa_flat_overlay_mqa_lanes_cuda(
                        &q,
                        &k_base_refs,
                        &v_base_refs,
                        &ov_k_refs,
                        &ov_v_refs,
                        Some(&tk_batched),
                        base_lens,
                        topk as i32,
                        sm_scale,
                    )
                    .expect("mqa wrapper call")
                    .expect("CUDA MQA lanes returned None");

                    let tk_batched_i32 = tk_batched.to_int32().expect("tk_batched i32");
                    let out_batched_f32 = eval_f32_vec(&out_batched);

                    for lane in 0..b {
                        let li = lane as i64;
                        let bl = base_lens[lane] as usize;
                        let bl_i64 = bl as i64;
                        let total_len = bl + ov_len;
                        let start_pos = total_len - 1;

                        let q_i = q
                            .slice(&[li, 0, 0], &[li + 1, h_q as i64, hd as i64])
                            .expect("q_i");
                        let k_ov_parts: Vec<MxArray> = (0..ov_len)
                            .map(|s| ov_k_all[s].slice_axis(0, li, li + 1).expect("k_ov"))
                            .collect();
                        let v_ov_parts: Vec<MxArray> = (0..ov_len)
                            .map(|s| ov_v_all[s].slice_axis(0, li, li + 1).expect("v_ov"))
                            .collect();
                        let k_ov_i = concat_axis0(&k_ov_parts).expect("cat k_ov");
                        let v_ov_i = concat_axis0(&v_ov_parts).expect("cat v_ov");

                        let ref_out = if total_len > topk {
                            let q_idx_i = q_idx
                                .slice(&[li, 0, 0], &[li + 1, h_idx as i64, idx_dim as i64])
                                .expect("q_idx_i");
                            let w_i = weights
                                .slice(&[li, 0], &[li + 1, h_idx as i64])
                                .expect("w_i");
                            let ik_ov_parts: Vec<MxArray> = (0..ov_len)
                                .map(|s| ov_ik_all[s].slice_axis(0, li, li + 1).expect("ik_ov"))
                                .collect();
                            let ik_ov_i = concat_axis0(&ik_ov_parts).expect("cat ik_ov");
                            let iks_ov_i = if is_fp8 {
                                let parts: Vec<MxArray> = (0..ov_len)
                                    .map(|s| {
                                        ov_iks_all[s].slice_axis(0, li, li + 1).expect("iks_ov")
                                    })
                                    .collect();
                                Some(concat_axis0(&parts).expect("cat iks_ov"))
                            } else {
                                None
                            };
                            let idx_base_view = ik_bases[lane]
                                .reshape(&[1, bl_i64, idx_dim as i64])
                                .expect("idx_base_view");
                            let idx_scales_view = if is_fp8 {
                                Some(
                                    iks_bases[lane]
                                        .reshape(&[1, bl_i64, 1])
                                        .expect("idx_scales_view"),
                                )
                            } else {
                                None
                            };
                            let qpos_i =
                                MxArray::from_int32(&[start_pos as i32], &[1]).expect("qpos_i");
                            let tk_ref_i = nc_kernels::dsa_indexer_topk_with_overlay(
                                &q_idx_i,
                                &w_i,
                                &idx_base_view,
                                idx_scales_view.as_ref(),
                                Some(&ik_ov_i),
                                iks_ov_i.as_ref(),
                                &bt_1,
                                &sid_1,
                                &qpos_i,
                                topk as u32,
                                idx_scale,
                                is_fp8,
                                Some(total_len as u32),
                            )
                            .expect("ref indexer");

                            let tk_ref_vec = tk_ref_i.to_int32().expect("tk_ref i32");
                            let tk_got_slice = &tk_batched_i32[lane * topk..(lane + 1) * topk];
                            let mut ref_sorted = tk_ref_vec.to_vec();
                            let mut got_sorted = tk_got_slice.to_vec();
                            ref_sorted.sort_unstable();
                            got_sorted.sort_unstable();
                            let overlap = got_sorted
                                .iter()
                                .filter(|&&x| x >= 0 && ref_sorted.binary_search(&x).is_ok())
                                .count();
                            assert!(
                                overlap >= topk - 2,
                                "indexer topk mismatch B={b} ov={ov_len} fp8={is_fp8} lane={lane}: overlap={overlap}/{topk}"
                            );

                            nc_kernels::dsa_flat_overlay_mqa(
                                &q_i,
                                &k_bases[lane],
                                &v_bases[lane],
                                Some(&k_ov_i),
                                Some(&v_ov_i),
                                Some(&tk_ref_i),
                                start_pos as u32,
                                sm_scale,
                            )
                            .expect("ref sparse mqa")
                        } else {
                            nc_kernels::dsa_flat_overlay_mqa(
                                &q_i,
                                &k_bases[lane],
                                &v_bases[lane],
                                Some(&k_ov_i),
                                Some(&v_ov_i),
                                None,
                                start_pos as u32,
                                sm_scale,
                            )
                            .expect("ref dense mqa")
                        };

                        let ref_f32 = eval_f32_vec(&ref_out);
                        let lane_elems = h_q * hd;
                        let got_f32 = &out_batched_f32[lane * lane_elems..(lane + 1) * lane_elems];
                        let diff = max_abs_diff(got_f32, &ref_f32);
                        let cos = cosine_sim(got_f32, &ref_f32);
                        assert!(
                            diff <= 2e-2 && cos > 0.999,
                            "batched flat+overlay MQA mismatch B={b} ov={ov_len} fp8={is_fp8} lane={lane} (total={total_len}): diff={diff} cos={cos}"
                        );
                    }
                }
            }
        }

        // All-dense parity (`topk_indices = None`) for B = 2, 4 and ov_len = 1, 2, 3.
        if cuda_active {
            for &base_lens in all_dense_cases {
                let b = base_lens.len();
                let b_i64 = b as i64;
                let mut k_bases = Vec::with_capacity(b);
                let mut v_bases = Vec::with_capacity(b);
                for &bl in base_lens {
                    let bl_u = bl as usize;
                    let bl_i64 = i64::from(bl);
                    k_bases.push(bf16_from_f32(
                        &rng.vec_f32(bl_u * hd, -0.7, 0.7),
                        &[bl_i64, hd as i64],
                    ));
                    v_bases.push(bf16_from_f32(
                        &rng.vec_f32(bl_u * hd, -0.7, 0.7),
                        &[bl_i64, hd as i64],
                    ));
                }
                let mut ov_k_all = Vec::with_capacity(3);
                let mut ov_v_all = Vec::with_capacity(3);
                for _ in 0..3 {
                    ov_k_all.push(bf16_from_f32(
                        &rng.vec_f32(b * hd, -0.7, 0.7),
                        &[b_i64, hd as i64],
                    ));
                    ov_v_all.push(bf16_from_f32(
                        &rng.vec_f32(b * hd, -0.7, 0.7),
                        &[b_i64, hd as i64],
                    ));
                }
                for ov_len in 1..=3usize {
                    let q = bf16_from_f32(
                        &rng.vec_f32(b * h_q * hd, -0.7, 0.7),
                        &[b_i64, h_q as i64, hd as i64],
                    );
                    let k_base_refs: Vec<&MxArray> = k_bases.iter().collect();
                    let v_base_refs: Vec<&MxArray> = v_bases.iter().collect();
                    let ov_k_refs: Vec<&MxArray> = ov_k_all[..ov_len].iter().collect();
                    let ov_v_refs: Vec<&MxArray> = ov_v_all[..ov_len].iter().collect();
                    let out_batched = nc_kernels::dsa_flat_overlay_mqa_lanes_cuda(
                        &q,
                        &k_base_refs,
                        &v_base_refs,
                        &ov_k_refs,
                        &ov_v_refs,
                        None,
                        base_lens,
                        topk as i32,
                        sm_scale,
                    )
                    .expect("dense mqa wrapper")
                    .expect("CUDA dense MQA lanes returned None");
                    let out_batched_f32 = eval_f32_vec(&out_batched);
                    for lane in 0..b {
                        let li = lane as i64;
                        let start_pos = base_lens[lane] as usize + ov_len - 1;
                        let q_i = q
                            .slice(&[li, 0, 0], &[li + 1, h_q as i64, hd as i64])
                            .expect("q_i");
                        let k_ov_i = concat_axis0(
                            &(0..ov_len)
                                .map(|s| ov_k_all[s].slice_axis(0, li, li + 1).expect("k_ov"))
                                .collect::<Vec<_>>(),
                        )
                        .expect("cat k_ov");
                        let v_ov_i = concat_axis0(
                            &(0..ov_len)
                                .map(|s| ov_v_all[s].slice_axis(0, li, li + 1).expect("v_ov"))
                                .collect::<Vec<_>>(),
                        )
                        .expect("cat v_ov");
                        let ref_out = nc_kernels::dsa_flat_overlay_mqa(
                            &q_i,
                            &k_bases[lane],
                            &v_bases[lane],
                            Some(&k_ov_i),
                            Some(&v_ov_i),
                            None,
                            start_pos as u32,
                            sm_scale,
                        )
                        .expect("ref dense mqa");
                        let ref_f32 = eval_f32_vec(&ref_out);
                        let lane_elems = h_q * hd;
                        let got_f32 = &out_batched_f32[lane * lane_elems..(lane + 1) * lane_elems];
                        let diff = max_abs_diff(got_f32, &ref_f32);
                        let cos = cosine_sim(got_f32, &ref_f32);
                        assert!(
                            diff <= 1.5e-2 && cos > 0.9995,
                            "all-dense batched flat+overlay MQA mismatch B={b} ov={ov_len} lane={lane}: diff={diff} cos={cos}"
                        );
                    }
                }
            }

            // 2-stage partitioned radix-11 long-context parity (`max_sparse_keys > 16384` and
            // `>= 2 * topk_long`) mixing 3 long sparse lanes with 1 dense lane (`512 + ov <= 2048`)
            // across both BF16 and native FP8 E4M3FN+UE8M0 indexers.
            let topk_long = 2048usize;
            let base_lens_long: &[i32] = &[24_576, 512, 20_480, 18_000];
            let b_long = base_lens_long.len();
            let b_long_i64 = b_long as i64;

            let mut k_bases_long = Vec::with_capacity(b_long);
            let mut v_bases_long = Vec::with_capacity(b_long);
            let mut ik_bf16_bases_long = Vec::with_capacity(b_long);
            for &bl in base_lens_long {
                let bl_u = bl as usize;
                let bl_i64 = i64::from(bl);
                k_bases_long.push(bf16_from_f32(
                    &rng.vec_f32(bl_u * hd, -0.7, 0.7),
                    &[bl_i64, hd as i64],
                ));
                v_bases_long.push(bf16_from_f32(
                    &rng.vec_f32(bl_u * hd, -0.7, 0.7),
                    &[bl_i64, hd as i64],
                ));
                ik_bf16_bases_long.push(bf16_from_f32(
                    &rng.vec_f32(bl_u * idx_dim, -0.8, 0.8),
                    &[bl_i64, idx_dim as i64],
                ));
            }
            let mut ov_k_long = Vec::with_capacity(2);
            let mut ov_v_long = Vec::with_capacity(2);
            let mut ov_ik_bf16_long = Vec::with_capacity(2);
            for _ in 0..2 {
                ov_k_long.push(bf16_from_f32(
                    &rng.vec_f32(b_long * hd, -0.7, 0.7),
                    &[b_long_i64, hd as i64],
                ));
                ov_v_long.push(bf16_from_f32(
                    &rng.vec_f32(b_long * hd, -0.7, 0.7),
                    &[b_long_i64, hd as i64],
                ));
                ov_ik_bf16_long.push(bf16_from_f32(
                    &rng.vec_f32(b_long * idx_dim, -0.8, 0.8),
                    &[b_long_i64, idx_dim as i64],
                ));
            }

            let k_base_long_refs: Vec<&MxArray> = k_bases_long.iter().collect();
            let v_base_long_refs: Vec<&MxArray> = v_bases_long.iter().collect();

            for &is_fp8 in &[false, true] {
                let mut ik_bases = Vec::with_capacity(b_long);
                let mut iks_bases = Vec::with_capacity(b_long);
                for ik_bf16 in &ik_bf16_bases_long {
                    if is_fp8 {
                        let (kq, ks) =
                            nc_kernels::fp8_quantize_128(ik_bf16).expect("fp8 base long");
                        ik_bases.push(kq);
                        iks_bases.push(ks);
                    } else {
                        ik_bases.push(ik_bf16.clone());
                    }
                }
                let mut ov_ik_all = Vec::with_capacity(2);
                let mut ov_iks_all = Vec::with_capacity(2);
                for ik_step in &ov_ik_bf16_long {
                    if is_fp8 {
                        let (kq, ks) = nc_kernels::fp8_quantize_128(ik_step).expect("fp8 ov long");
                        ov_ik_all.push(kq);
                        ov_iks_all.push(ks);
                    } else {
                        ov_ik_all.push(ik_step.clone());
                    }
                }

                let ik_base_refs: Vec<&MxArray> = ik_bases.iter().collect();
                let iks_base_refs: Option<Vec<&MxArray>> = if is_fp8 {
                    Some(iks_bases.iter().collect())
                } else {
                    None
                };

                for ov_len in [1usize, 2usize] {
                    let q = bf16_from_f32(
                        &rng.vec_f32(b_long * h_q * hd, -0.7, 0.7),
                        &[b_long_i64, h_q as i64, hd as i64],
                    );
                    let q_idx = bf16_from_f32(
                        &rng.vec_f32(b_long * h_idx * idx_dim, -0.8, 0.8),
                        &[b_long_i64, h_idx as i64, idx_dim as i64],
                    );
                    let weights = bf16_from_f32(
                        &rng.vec_f32(b_long * h_idx, 0.1, 1.5),
                        &[b_long_i64, h_idx as i64],
                    );

                    let ov_k_refs: Vec<&MxArray> = ov_k_long[..ov_len].iter().collect();
                    let ov_v_refs: Vec<&MxArray> = ov_v_long[..ov_len].iter().collect();
                    let ov_ik_refs: Vec<&MxArray> = ov_ik_all[..ov_len].iter().collect();
                    let ov_iks_refs: Option<Vec<&MxArray>> = if is_fp8 {
                        Some(ov_iks_all[..ov_len].iter().collect())
                    } else {
                        None
                    };

                    let tk_batched = nc_kernels::dsa_flat_overlay_indexer_topk_lanes_cuda(
                        &q_idx,
                        &weights,
                        &ik_base_refs,
                        iks_base_refs.as_deref(),
                        &ov_ik_refs,
                        ov_iks_refs.as_deref(),
                        base_lens_long,
                        topk_long as i32,
                        is_fp8,
                    )
                    .expect("2-stage long indexer wrapper call")
                    .expect("CUDA 2-stage indexer lanes returned None");

                    let out_batched = nc_kernels::dsa_flat_overlay_mqa_lanes_cuda(
                        &q,
                        &k_base_long_refs,
                        &v_base_long_refs,
                        &ov_k_refs,
                        &ov_v_refs,
                        Some(&tk_batched),
                        base_lens_long,
                        topk_long as i32,
                        sm_scale,
                    )
                    .expect("2-stage long mqa wrapper call")
                    .expect("CUDA 2-stage MQA lanes returned None");

                    let tk_batched_i32 = tk_batched.to_int32().expect("tk_batched long i32");
                    let out_batched_f32 = eval_f32_vec(&out_batched);

                    for lane in 0..b_long {
                        let li = lane as i64;
                        let bl = base_lens_long[lane] as usize;
                        let bl_i64 = bl as i64;
                        let total_len = bl + ov_len;
                        let start_pos = total_len - 1;

                        let q_i = q
                            .slice(&[li, 0, 0], &[li + 1, h_q as i64, hd as i64])
                            .expect("q_i long");
                        let k_ov_i = concat_axis0(
                            &(0..ov_len)
                                .map(|s| ov_k_long[s].slice_axis(0, li, li + 1).expect("k_ov long"))
                                .collect::<Vec<_>>(),
                        )
                        .expect("cat k_ov long");
                        let v_ov_i = concat_axis0(
                            &(0..ov_len)
                                .map(|s| ov_v_long[s].slice_axis(0, li, li + 1).expect("v_ov long"))
                                .collect::<Vec<_>>(),
                        )
                        .expect("cat v_ov long");

                        let tk_got_slice =
                            &tk_batched_i32[lane * topk_long..(lane + 1) * topk_long];
                        let ref_out = if total_len > topk_long {
                            let q_idx_i = q_idx
                                .slice(&[li, 0, 0], &[li + 1, h_idx as i64, idx_dim as i64])
                                .expect("q_idx_i long");
                            let w_i = weights
                                .slice(&[li, 0], &[li + 1, h_idx as i64])
                                .expect("w_i long");
                            let ik_ov_i = concat_axis0(
                                &(0..ov_len)
                                    .map(|s| {
                                        ov_ik_all[s].slice_axis(0, li, li + 1).expect("ik_ov long")
                                    })
                                    .collect::<Vec<_>>(),
                            )
                            .expect("cat ik_ov long");
                            let iks_ov_i = if is_fp8 {
                                Some(
                                    concat_axis0(
                                        &(0..ov_len)
                                            .map(|s| {
                                                ov_iks_all[s]
                                                    .slice_axis(0, li, li + 1)
                                                    .expect("iks_ov long")
                                            })
                                            .collect::<Vec<_>>(),
                                    )
                                    .expect("cat iks_ov long"),
                                )
                            } else {
                                None
                            };
                            let idx_base_view = ik_bases[lane]
                                .reshape(&[1, bl_i64, idx_dim as i64])
                                .expect("idx_base_view long");
                            let idx_scales_view = if is_fp8 {
                                Some(
                                    iks_bases[lane]
                                        .reshape(&[1, bl_i64, 1])
                                        .expect("idx_scales_view long"),
                                )
                            } else {
                                None
                            };
                            let qpos_i = MxArray::from_int32(&[start_pos as i32], &[1])
                                .expect("qpos_i long");
                            let tk_ref_i = nc_kernels::dsa_indexer_topk_with_overlay(
                                &q_idx_i,
                                &w_i,
                                &idx_base_view,
                                idx_scales_view.as_ref(),
                                Some(&ik_ov_i),
                                iks_ov_i.as_ref(),
                                &bt_1,
                                &sid_1,
                                &qpos_i,
                                topk_long as u32,
                                idx_scale,
                                is_fp8,
                                Some(total_len as u32),
                            )
                            .expect("ref long indexer");

                            let tk_ref_vec = tk_ref_i.to_int32().expect("tk_ref long i32");
                            let mut ref_sorted = tk_ref_vec.to_vec();
                            let mut got_sorted = tk_got_slice.to_vec();
                            ref_sorted.sort_unstable();
                            got_sorted.sort_unstable();
                            let overlap = got_sorted
                                .iter()
                                .filter(|&&x| x >= 0 && ref_sorted.binary_search(&x).is_ok())
                                .count();
                            assert!(
                                overlap >= topk_long - 2,
                                "2-stage long indexer topk mismatch ov={ov_len} fp8={is_fp8} lane={lane} (total={total_len}): overlap={overlap}/{topk_long}"
                            );

                            nc_kernels::dsa_flat_overlay_mqa(
                                &q_i,
                                &k_bases_long[lane],
                                &v_bases_long[lane],
                                Some(&k_ov_i),
                                Some(&v_ov_i),
                                Some(&tk_ref_i),
                                start_pos as u32,
                                sm_scale,
                            )
                            .expect("ref sparse long mqa")
                        } else {
                            for (i, &got_idx) in tk_got_slice.iter().enumerate() {
                                let expected_idx = if i < total_len { i as i32 } else { -1 };
                                assert_eq!(
                                    got_idx, expected_idx,
                                    "2-stage dense-lane topk index mismatch ov={ov_len} fp8={is_fp8} lane={lane} pos={i}"
                                );
                            }
                            nc_kernels::dsa_flat_overlay_mqa(
                                &q_i,
                                &k_bases_long[lane],
                                &v_bases_long[lane],
                                Some(&k_ov_i),
                                Some(&v_ov_i),
                                None,
                                start_pos as u32,
                                sm_scale,
                            )
                            .expect("ref dense long mqa")
                        };

                        let ref_f32 = eval_f32_vec(&ref_out);
                        let lane_elems = h_q * hd;
                        let got_f32 = &out_batched_f32[lane * lane_elems..(lane + 1) * lane_elems];
                        let diff = max_abs_diff(got_f32, &ref_f32);
                        let cos = cosine_sim(got_f32, &ref_f32);
                        assert!(
                            diff <= 2e-2 && cos > 0.999,
                            "2-stage long batched flat+overlay MQA mismatch ov={ov_len} fp8={is_fp8} lane={lane} (total={total_len}): diff={diff} cos={cos}"
                        );
                    }
                }
            }
        }
    }
}
