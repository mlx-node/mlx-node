//! Exact forward pass and multi-lane batched draft proposal for
//! `HY4DFlyDraftModel` (`AngelSlim/Hy4-flash-DFly2-B6`).
//!
//! ```text
//! [anchor, MASK*5] -> E(tokens) -> slot0 mtp_fusion (p >= 1)
//!   -> 3 × (GatedMLA over [target_kv[L_i], blk_kv] + LatentMoE E=128 k=3)
//!   -> model.norm -> H[N, 6, D]
//!   -> slot0 block_kv[0] = acorr_block_latent(cat(rms(H[:,0]), rms(E(anchor))), pos_0)
//!   -> for s in 1..=max_cap:
//!        z_s = cat(rms(H[:,s]), rms(E(prev_toks)))
//!        block_kv[s] = acorr_block_latent(z_s, pos_0 + s)
//!        H_corr = H[:,s] + SwiGLU(z_s) + AttentiveCorrection(z_s, target_kv[L41], block_kv[0..=s])
//!        logits = draft_head(H_corr) -> sample d_s -> prev_toks = d_s
//! ```
//!
//! All dense projections for `1 <= M <= 32` run through row-invariant Metal
//! kernels (`q8_dense_decode`, `bf16_lm_head`, `affine4_routed_decode`,
//! `router_mv`, `affine4_dense_decode`) so `N = 1` solo and `N = 4` batched
//! lanes produce identical draft tokens with a single GPU sync across all slots.

use napi::{Error, Result};

use super::config::Dfly2Config;
use super::weights::{
    Dfly2AttnWeights, Dfly2Experts, Dfly2LayerWeights, Dfly2MoeWeights, Dfly2Weights, Nvfp4Experts,
    SymQ8Experts,
};
use crate::array::{DType, MxArray};
use crate::cache_limit::{CacheLimitGuard, coordinator};
use crate::kernels::hy4::{self, LmHeadWeightMode, MoeWeightMode, Nvfp4PrefillMode};
use crate::kernels::linear;
use crate::models::hy_v4_flash::attention::grouped_mm_t_mgh_out_for;
use crate::models::hy_v4_flash::config::MoeConfig;
use crate::models::hy_v4_flash::cuda_forward::{
    cuda_fast_enabled, cuda_grouped_q8, cuda_linear_bf16,
};
use crate::models::hy_v4_flash::model::head_rows_for;
use crate::models::hy_v4_flash::moe::{RowKind, qlinear_for};
use crate::models::hy_v4_flash::mtp::build_draft_head;
use crate::models::hy_v4_flash::ops::{
    affine4_routed_decode, fast_rope_with_pos, rms_norm, rope_inv_freqs, rope_positions_f32, route,
    router_logits, router_topk_gpu, try_bf16_lm_head, try_mla_prep_q_kv, try_mtp_eh_norm_concat,
    try_partial_rope_tail_out, try_q8_dual_down_add, try_q8_grouped_k192_rope,
};
use crate::models::hy_v4_flash::sparse::{
    KeyRows, dfly2_mla_attention, gather_sink_attention_rows_split_q_for,
};
use crate::models::hy_v4_flash::stats;
use crate::models::hy_v4_flash::weights::Dense;
use crate::models::moe_common::{Weight, inv_freqs};
use crate::nn::Activations;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 DFly2 forward: {msg}"))
}

/// Target KV cache view for one indexed trunk layer paired with a DFly2 layer.
#[derive(Clone, Copy)]
pub enum TargetLayerKv<'a> {
    /// Cached target KV (`Whole` for flat sessions or `Split` for paged pool)
    /// and selected top-k indices (`[1, kmax]` or `[rows, kmax]` i32).
    Present {
        keys: KeyRows<'a>,
        topk: &'a MxArray,
    },
    /// No cached target history for this lane (e.g. `position == 0` or empty top-k).
    Empty,
}

/// Sampling mode for one lane of a DFly2 proposal batch.
pub enum Dfly2LaneSampling<'a> {
    Greedy,
    Stochastic {
        config: crate::sampling::SamplingConfig,
        rng: &'a mut dyn rand::Rng,
        /// When `Some(k)` with `1 <= k <= 64` (and `k < vocab`), extracts the
        /// top-k support on device and populates `Dfly2LaneProposal::device_draft_sparse`
        /// instead of materializing full `[vocab]` dense distributions or bouncing
        /// sparse rows through CPU.
        sparse_top_k: Option<usize>,
    },
}

/// Per-lane input to [`Dfly2DraftModel::propose_batch`].
pub struct Dfly2LaneInput<'a> {
    /// Anchor token id (placed at slot 0 of the draft block).
    pub anchor: u32,
    /// Target sequence KV cache length (`>= 1` gates slot-0 `mtp_fusion` and `> 0`
    /// gates L41 target KV context read).
    pub cache_len: usize,
    /// Effective 1-D RoPE position of `anchor` (`(cache_len as i64 + rope_delta) as u64`;
    /// draft block occupies `rope_pos..rope_pos + B`).
    pub rope_pos: u64,
    /// Previous trunk hidden state `h_prev` (`[1, D]` or `[D]` f32), required
    /// when `cache_len >= 1` for slot-0 `mtp_fusion`.
    pub h_prev: Option<&'a MxArray>,
    /// Target KV views, one per DFly2 layer (`len == cfg.num_hidden_layers`,
    /// ordered matching `cfg.target_kv_layers`, e.g. `[L33, L37, L41]`).
    pub target_kv: &'a [TargetLayerKv<'a>],
    /// Maximum drafts requested for this lane (`0..=cfg.num_drafts()`).
    pub max_drafts: usize,
    pub sampling: Dfly2LaneSampling<'a>,
}

/// Per-lane output of [`Dfly2DraftModel::propose_batch`].
pub struct Dfly2LaneProposal {
    /// Proposed draft token ids (`len == min(max_drafts, cfg.num_drafts())`).
    pub draft_ids: Vec<i32>,
    /// Per-draft dense probability rows (`[vocab]` f32) for dense stochastic lanes;
    /// empty for greedy and sparse top-k lanes.
    pub draft_dists: Vec<MxArray>,
    /// Per-draft host sparse top-k probability rows (`k <= 64`);
    /// empty for greedy, dense stochastic, and device-sparse lanes.
    pub(crate) draft_sparse_dists: Vec<crate::sampling::SparseDistribution>,
    /// On-device sparse top-k probability rows (`ids [cap, K]` i32, `probs [cap, K]` f32)
    /// for sparse stochastic lanes; `None` for greedy and dense stochastic lanes.
    pub(crate) device_draft_sparse: Option<crate::engine::backend::DeviceSparseRows>,
}

impl Dfly2LaneProposal {
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn draft_sparse_dists_for_test(&self) -> &[crate::sampling::SparseDistribution] {
        &self.draft_sparse_dists
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn device_draft_sparse_for_test(
        &self,
    ) -> Option<&crate::engine::backend::DeviceSparseRows> {
        self.device_draft_sparse.as_ref()
    }
}

/// Precomputed GPU-resident CUDA metadata for [`Dfly2DraftModel`].
struct Dfly2CudaCache {
    /// Precomputed GPU-resident RoPE inverse frequencies `[rope_dim / 2]` F32.
    inv_freq: MxArray,
    /// Per-layer GPU-resident BF16 router weights `[E, D]`.
    router_w_bf16: Vec<MxArray>,
    /// Pre-sliced `ac.block_gate_bias[:, s]` (`[H]` F32) for `s in 1..block_size` (index `s - 1`).
    acorr_gate_bias: Vec<MxArray>,
    /// Pre-sliced reversed `ac.block_rel_bias[:, s - k]` (`[H, s + 1]` F32)
    /// for `s in 1..block_size` (index `s - 1`).
    acorr_rel_bias: Vec<MxArray>,
}

impl Dfly2CudaCache {
    fn build(weights: &Dfly2Weights) -> Result<Option<Self>> {
        if !hy4::available() || crate::accelerator::host_has_metal() {
            return Ok(None);
        }
        let cfg = &weights.cfg;
        let inv = inv_freqs(cfg.qk_rope_head_dim, cfg.rope_theta, None);
        let mut inv_freq = MxArray::from_float32(&inv, &[inv.len() as i64])?;

        let mut router_w_bf16 = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            let rw = match &layer.mlp.gate {
                Dense::Array(a) if a.dtype()? == DType::BFloat16 => a.clone(),
                Dense::Array(a) => a.astype(DType::BFloat16)?,
                other => other.f32()?.astype(DType::BFloat16)?,
            };
            router_w_bf16.push(rw);
        }

        let ac = &weights.hidden_correction.attention;
        let h_i = cfg.num_attention_heads as i64;
        let mut acorr_gate_bias = Vec::with_capacity(cfg.block_size.saturating_sub(1));
        let mut acorr_rel_bias = Vec::with_capacity(cfg.block_size.saturating_sub(1));
        for s in 1..cfg.block_size {
            let s_i = s as i64;
            let gb = ac
                .block_gate_bias
                .slice(&[0, s_i], &[h_i, s_i + 1])?
                .reshape(&[h_i])?;
            let rev_idx_v: Vec<i32> = (0..=s as i32).rev().collect();
            let rev_idx = MxArray::from_int32(&rev_idx_v, &[s_i + 1])?;
            let rb = ac.block_rel_bias.take(&rev_idx, 1)?;
            acorr_gate_bias.push(gb);
            acorr_rel_bias.push(rb);
        }

        {
            let mut pending: Vec<&MxArray> =
                Vec::with_capacity(1 + router_w_bf16.len() + acorr_gate_bias.len() * 2);
            pending.push(&inv_freq);
            pending.extend(router_w_bf16.iter());
            pending.extend(acorr_gate_bias.iter());
            pending.extend(acorr_rel_bias.iter());
            MxArray::eval_arrays_with_context(&pending, "hy_v4_flash dfly2 cuda cache build")?;
        }
        inv_freq.promote_cuda_device()?;
        for rw in &mut router_w_bf16 {
            rw.promote_cuda_device()?;
        }
        for gb in &mut acorr_gate_bias {
            gb.promote_cuda_device()?;
        }
        for rb in &mut acorr_rel_bias {
            rb.promote_cuda_device()?;
        }

        Ok(Some(Self {
            inv_freq,
            router_w_bf16,
            acorr_gate_bias,
            acorr_rel_bias,
        }))
    }
}

/// Loaded DFly2-B6 draft model ready for single- or multi-lane proposals.
pub struct Dfly2DraftModel {
    weights: Dfly2Weights,
    inv_freqs: MxArray,
    moe_cfg: MoeConfig,
    draft_head: Option<Dense>,
    draft_head_bytes: u64,
    _draft_head_guard: Option<CacheLimitGuard>,
    cuda_cache: Option<Dfly2CudaCache>,
}

/// Row-invariant F32 linear projection for `1 <= M <= 32`:
/// - `SymQ8`/`Qmm`: dispatches `M = 6..=32` to 2-MMA hi+lo NAX (`BM=32, BN=64`,
///   bitwise row-invariant across `6..=32`) and `M = 1..=5` (and hilo fallback)
///   to scalar `mlx_hy4_q8_dense_decode` (bitwise row-invariant across `1..=5`).
/// - `Array(BFloat16)` (`k % 4 == 0`): dispatches to `mlx_hy4_bf16_lm_head`
///   (exact F32 accumulation directly from BF16, bitwise invariant across 1..=32).
/// - Fallback: `qlinear`.
fn dfly2_linear(x: &MxArray, w: &Dense) -> Result<MxArray> {
    let xf = if x.dtype()? == DType::Float32 {
        x.clone()
    } else {
        x.astype(DType::Float32)?
    };
    if xf.ndim()? == 2 {
        let m = xf.shape_at(0)?;
        if (1..=32).contains(&m)
            && let Some((qw, scales, biases)) = w.qmm_parts()
        {
            let biases_ptr = biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
            if (6..=32).contains(&m) && crate::models::hy_v4_flash::moe::prefill_q8_nax_enabled() {
                // SAFETY: all handles are live arrays owned by this call.
                let h = unsafe {
                    mlx_sys::mlx_hy4_q8_dense_prefill_hilo(
                        xf.as_raw_ptr(),
                        qw.as_raw_ptr(),
                        scales.as_raw_ptr(),
                        biases_ptr,
                        false,
                    )
                };
                if !h.is_null() {
                    return MxArray::from_handle(h, "hy_v4_flash dfly2 q8_dense_prefill_hilo");
                }
            }
            // SAFETY: all handles are live arrays owned by this call.
            let h = unsafe {
                mlx_sys::mlx_hy4_q8_dense_decode(
                    xf.as_raw_ptr(),
                    qw.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases_ptr,
                )
            };
            if !h.is_null() {
                return MxArray::from_handle(h, "hy_v4_flash dfly2 q8_dense_decode");
            }
        }
        if let Some(y) = try_bf16_lm_head(&xf, w)? {
            return Ok(y);
        }
    }
    qlinear_for(&xf, w, RowKind::Decode)
}

/// Fused `[rms(first) * first_norm ; rms(second) * second_norm]` into `[M, 2*D]`
/// f32 with clean MLX fallback when Metal is unavailable.
fn eh_norm_concat(
    first: &MxArray,
    second: &MxArray,
    first_norm: &MxArray,
    second_norm: &MxArray,
    eps: f32,
) -> Result<MxArray> {
    if let Some(cat) = try_mtp_eh_norm_concat(first, second, first_norm, second_norm, eps)? {
        return Ok(cat);
    }
    let a = rms_norm(first, first_norm, eps)?;
    let b = rms_norm(second, second_norm, eps)?;
    MxArray::concatenate(&a, &b, -1)
}

/// True when two `KeyRows` point to the exact same underlying buffer handle(s).
fn key_rows_same(a: KeyRows<'_>, b: KeyRows<'_>) -> bool {
    match (a, b) {
        (KeyRows::Whole(a0), KeyRows::Whole(b0)) => std::ptr::eq(a0.as_raw_ptr(), b0.as_raw_ptr()),
        (KeyRows::Split(a0, a1), KeyRows::Split(b0, b1)) => {
            std::ptr::eq(a0.as_raw_ptr(), b0.as_raw_ptr())
                && std::ptr::eq(a1.as_raw_ptr(), b1.as_raw_ptr())
        }
        _ => false,
    }
}

/// Precomputed L41 context-sharing classification across active lanes for
/// fused `AttentiveCorrection`.
enum SharedAcorrCtx<'a> {
    AllEmpty,
    Shared { keys: KeyRows<'a>, idx: MxArray },
    PerLane,
}

/// Computes absorbed + roped MLA queries `[M, H, kv_lora + rope]` f32 from
/// `q_raw [M, H, qk_nope + rope]`:
/// - `M = 6..=32`: 2-MMA hi+lo grouped NAX (`mlx_hy4_q8_grouped_prefill_hilo`)
///   + `try_partial_rope_tail_out` (bitwise row-invariant across `6..=32`).
/// - `M = 1..=5` (and hilo fallback when `qk_nope == 192`): fused
///   `try_q8_grouped_k192_rope` (bitwise row-invariant across `1..=5`).
/// - Fallback: `grouped_mm_t_mgh_out_for(..., RowKind::Decode)` + `fast_rope_with_pos`.
fn mla_q_absorb_rope(
    q_raw: &MxArray,
    k_b: &Dense,
    heads: i64,
    qk_nope: i64,
    qk: i64,
    pos_arr: &MxArray,
    inv_freqs: &MxArray,
) -> Result<MxArray> {
    let m = q_raw.shape_at(0)?;
    if (6..=32).contains(&m)
        && qk_nope >= 64
        && qk_nope % 64 == 0
        && crate::models::hy_v4_flash::moe::prefill_q8_grouped_nax_enabled()
        && let Some((qw, scales, biases)) = k_b.qmm_parts()
    {
        let q_nope = q_raw.slice(&[0, 0, 0], &[m, heads, qk_nope])?;
        let qnf = if q_nope.dtype()? == DType::Float32 {
            q_nope
        } else {
            q_nope.astype(DType::Float32)?
        };
        let biases_ptr = biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        // SAFETY: all handles are live arrays owned by this call.
        let h = unsafe {
            mlx_sys::mlx_hy4_q8_grouped_prefill_hilo(
                qnf.as_raw_ptr(),
                qw.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases_ptr,
                false,
            )
        };
        if !h.is_null() {
            let q_abs = MxArray::from_handle(h, "hy_v4_flash dfly2 q8_grouped_prefill_hilo")?;
            let q_pe_in = q_raw.slice(&[0, 0, qk_nope], &[m, heads, qk])?;
            let q_pe = match try_partial_rope_tail_out(&q_pe_in, pos_arr, inv_freqs, false)? {
                Some(r) => r,
                None => fast_rope_with_pos(&q_pe_in, inv_freqs, pos_arr)?,
            };
            return MxArray::concatenate(&q_abs, &q_pe, -1);
        }
    }
    if (1..=32).contains(&m)
        && qk_nope == 192
        && let Some(fused_q) = try_q8_grouped_k192_rope(q_raw, k_b, heads, pos_arr, inv_freqs)?
    {
        return Ok(fused_q);
    }
    let q_nope = q_raw.slice(&[0, 0, 0], &[m, heads, qk_nope])?;
    let q_pe = fast_rope_with_pos(
        &q_raw.slice(&[0, 0, qk_nope], &[m, heads, qk])?,
        inv_freqs,
        pos_arr,
    )?;
    let q_abs = grouped_mm_t_mgh_out_for(k_b, &q_nope, heads, false, RowKind::Decode)?;
    MxArray::concatenate(&q_abs, &q_pe, -1)
}

/// Asymmetric clamped SwiGLU (`silu(min(g, limit)) * clamp(u, -limit, limit)`)
/// matching `mlx_hy4_affine4_routed_decode` / `mlx_hy4_bf16_routed_decode`.
fn swiglu_clamped_fallback(g: &MxArray, u: &MxArray, limit: f32) -> Result<MxArray> {
    let lim = MxArray::from_float32(&[limit], &[1])?;
    let neg_lim = MxArray::from_float32(&[-limit], &[1])?;
    let gc = g.minimum(&lim)?;
    let uc = u.maximum(&neg_lim)?.minimum(&lim)?;
    Activations::silu(&gc)?.mul(&uc)
}

/// Slices the last row `[1, kmax]` if `topk` has shape `[rows > 1, kmax]`.
fn topk_last_row(topk: &MxArray) -> Result<MxArray> {
    let rows = topk.shape_at(0)?;
    if rows <= 1 {
        return Ok(topk.clone());
    }
    let cols = topk.shape_at(1)?;
    topk.slice(&[rows - 1, 0], &[rows, cols])
}

/// Fallback routed experts over `AffineExperts` via `mlx_gather_qmm` when
/// `affine4_routed_decode` is unavailable (non-Metal or `M > 32`).
fn affine4_routed_fallback(
    z: &MxArray,
    ids: &MxArray,
    weights: &MxArray,
    a: &crate::models::hy_v4_flash::moe::AffineExperts,
    limit: f32,
) -> Result<MxArray> {
    let m = z.shape_at(0)?;
    let lat = z.shape_at(1)?;
    let top = ids.shape_at(1)?;
    let x_in = z.reshape(&[m, 1, 1, lat])?;
    let gather_proj = |pi: usize, x: &MxArray| -> Result<MxArray> {
        let pr = &a.projs()[pi];
        let xq = x.astype(pr.s.dtype()?)?;
        // SAFETY: live array handles owned by this call.
        let h = unsafe {
            mlx_sys::mlx_gather_qmm(
                xq.as_raw_ptr(),
                pr.w.as_raw_ptr(),
                pr.s.as_raw_ptr(),
                pr.b.as_raw_ptr(),
                std::ptr::null_mut(),
                ids.as_raw_ptr(),
                true,
                a.group_size(),
                a.bits(),
                c"affine".as_ptr(),
                false,
            )
        };
        MxArray::from_handle(h, "hy_v4_flash dfly2 gather_qmm")?.astype(DType::Float32)
    };
    let g = gather_proj(0, &x_in)?;
    let u = gather_proj(1, &x_in)?;
    let act = swiglu_clamped_fallback(&g, &u, limit)?;
    let d = gather_proj(2, &act)?.reshape(&[m, top, lat])?;
    d.mul(&weights.reshape(&[m, top, 1])?)?
        .sum(Some(&[1]), Some(false))
}

/// Dequantizes NVFP4 g16 `(w, scales)` directly into Float32 for eager reference fallback.
fn dequantize_nvfp4_f32(w: &MxArray, scales: &MxArray) -> Result<MxArray> {
    // SAFETY: live array handles owned by this call; biases is null for NVFP4.
    let h = unsafe {
        mlx_sys::mlx_dequantize(
            w.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            16,
            4,
            DType::Float32 as i32,
            c"nvfp4".as_ptr(),
        )
    };
    MxArray::from_handle(h, "hy_v4_flash dfly2 nvfp4 dequant")
}

/// Eager FP32 fallback for routed `Nvfp4Experts` (used when `MLX_HY4_CUDA_FAST=0`
/// for A/B parity testing on the exact same loaded `Dfly2Weights`).
fn nvfp4_routed_fallback(
    z: &MxArray,
    ids: &MxArray,
    weights: &MxArray,
    nv: &Nvfp4Experts,
    limit: f32,
) -> Result<MxArray> {
    if !nv.scale.is_finite() || nv.scale <= 0.0 {
        return Err(bad(format!("invalid Nvfp4Experts scale {}", nv.scale)));
    }
    let m = z.shape_at(0)?;
    let lat = z.shape_at(1)?;
    let top = ids.shape_at(1)?;
    let ff = nv.gate_w.shape_at(1)?;
    let inv_scale = 1.0 / f64::from(nv.scale);
    let zf = if z.dtype()? == DType::Float32 {
        z.clone()
    } else {
        z.astype(DType::Float32)?
    };
    let zf = if nv.scale != 1.0 {
        zf.mul_scalar(inv_scale)?
    } else {
        zf
    };
    let scaled_weights = if nv.scale != 1.0 {
        weights.mul_scalar(inv_scale)?
    } else {
        weights.clone()
    };
    let z_row = zf.reshape(&[m, 1, lat])?;
    let mut acc: Option<MxArray> = None;
    for t in 0..top {
        let ids_t = ids.slice(&[0, t], &[m, t + 1])?.reshape(&[m])?;
        let w_t = scaled_weights.slice(&[0, t], &[m, t + 1])?; // [M, 1]
        let gw = dequantize_nvfp4_f32(&nv.gate_w.take(&ids_t, 0)?, &nv.gate_s.take(&ids_t, 0)?)?;
        let uw = dequantize_nvfp4_f32(&nv.up_w.take(&ids_t, 0)?, &nv.up_s.take(&ids_t, 0)?)?;
        let dw = dequantize_nvfp4_f32(&nv.down_w.take(&ids_t, 0)?, &nv.down_s.take(&ids_t, 0)?)?;
        let g = z_row
            .matmul(&gw.transpose(Some(&[0, 2, 1]))?)?
            .reshape(&[m, ff])?;
        let u = z_row
            .matmul(&uw.transpose(Some(&[0, 2, 1]))?)?
            .reshape(&[m, ff])?;
        let act = swiglu_clamped_fallback(&g, &u, limit)?.reshape(&[m, 1, ff])?;
        let out_t = act
            .matmul(&dw.transpose(Some(&[0, 2, 1]))?)?
            .reshape(&[m, lat])?
            .mul(&w_t)?;
        acc = Some(match acc {
            None => out_t,
            Some(prev) => prev.add(&out_t)?,
        });
    }
    acc.ok_or_else(|| bad("nvfp4_routed_fallback called with top_k == 0"))
}

/// Dequantizes SymQ8 g32 `(w, scales)` directly into Float32 for eager reference fallback
/// (derived bias `-128 * scale` matching `Dense::SymQ8`).
fn dequantize_symq8_f32(w: &MxArray, scales: &MxArray) -> Result<MxArray> {
    let s = scales.astype(DType::Float32)?;
    let b = s.mul_scalar(-128.0)?;
    // SAFETY: live array handles owned by this call.
    let h = unsafe {
        mlx_sys::mlx_dequantize(
            w.as_raw_ptr(),
            s.as_raw_ptr(),
            b.as_raw_ptr(),
            32,
            8,
            -1,
            c"affine".as_ptr(),
        )
    };
    MxArray::from_handle(h, "hy_v4_flash dfly2 symq8 dequant")
}

/// Eager FP32 fallback for routed `SymQ8Experts` (used when `MLX_HY4_CUDA_FAST=0`
/// for A/B parity testing on the exact same loaded `Dfly2Weights`).
fn symq8_routed_fallback(
    z: &MxArray,
    ids: &MxArray,
    weights: &MxArray,
    q8: &SymQ8Experts,
    limit: f32,
) -> Result<MxArray> {
    let m = z.shape_at(0)?;
    let lat = z.shape_at(1)?;
    let top = ids.shape_at(1)?;
    let ff = q8.gate_w.shape_at(1)?;
    let zf = if z.dtype()? == DType::Float32 {
        z.clone()
    } else {
        z.astype(DType::Float32)?
    };
    let z_row = zf.reshape(&[m, 1, lat])?;
    let mut acc: Option<MxArray> = None;
    for t in 0..top {
        let ids_t = ids.slice(&[0, t], &[m, t + 1])?.reshape(&[m])?;
        let w_t = weights.slice(&[0, t], &[m, t + 1])?; // [M, 1]
        let gw = dequantize_symq8_f32(&q8.gate_w.take(&ids_t, 0)?, &q8.gate_s.take(&ids_t, 0)?)?;
        let uw = dequantize_symq8_f32(&q8.up_w.take(&ids_t, 0)?, &q8.up_s.take(&ids_t, 0)?)?;
        let dw = dequantize_symq8_f32(&q8.down_w.take(&ids_t, 0)?, &q8.down_s.take(&ids_t, 0)?)?;
        let g = z_row
            .matmul(&gw.transpose(Some(&[0, 2, 1]))?)?
            .reshape(&[m, ff])?;
        let u = z_row
            .matmul(&uw.transpose(Some(&[0, 2, 1]))?)?
            .reshape(&[m, ff])?;
        let act = swiglu_clamped_fallback(&g, &u, limit)?.reshape(&[m, 1, ff])?;
        let out_t = act
            .matmul(&dw.transpose(Some(&[0, 2, 1]))?)?
            .reshape(&[m, lat])?
            .mul(&w_t)?;
        acc = Some(match acc {
            None => out_t,
            Some(prev) => prev.add(&out_t)?,
        });
    }
    acc.ok_or_else(|| bad("symq8_routed_fallback called with top_k == 0"))
}

#[inline]
fn ensure_bf16(x: &MxArray) -> Result<MxArray> {
    if x.dtype()? == DType::BFloat16 {
        Ok(x.clone())
    } else {
        x.astype(DType::BFloat16)
    }
}

fn cuda_rmsnorm_bf16(x_bf16: &MxArray, weight: &MxArray, eps: f32) -> Result<MxArray> {
    if weight.dtype()? == DType::Float32 {
        // SAFETY: live BF16 input and F32 weight handles; null signals contract miss.
        let h = unsafe {
            mlx_sys::mlx_rmsnorm_precise_f32_cuda(x_bf16.as_raw_ptr(), weight.as_raw_ptr(), eps)
        };
        if !h.is_null() {
            return MxArray::from_handle(h, "hy_v4_flash dfly2 cuda rmsnorm");
        }
    }
    rms_norm(&x_bf16.astype(DType::Float32)?, weight, eps)?.astype(DType::BFloat16)
}

fn cuda_fused_add_rmsnorm_bf16(
    x_bf16: &MxArray,
    res_bf16: &MxArray,
    weight: &MxArray,
    eps: f32,
) -> Result<(MxArray, MxArray)> {
    if weight.dtype()? == DType::Float32 {
        let mut h_ptr = std::ptr::null_mut();
        let mut n_ptr = std::ptr::null_mut();
        // SAFETY: live BF16 inputs and F32 weight; returns false on contract miss.
        let ok = unsafe {
            mlx_sys::mlx_fused_add_rmsnorm_precise_f32_cuda(
                x_bf16.as_raw_ptr(),
                res_bf16.as_raw_ptr(),
                weight.as_raw_ptr(),
                eps,
                &mut h_ptr,
                &mut n_ptr,
            )
        };
        if ok && !h_ptr.is_null() && !n_ptr.is_null() {
            return Ok((
                MxArray::from_handle(h_ptr, "hy_v4_flash dfly2 cuda add_rmsnorm_h")?,
                MxArray::from_handle(n_ptr, "hy_v4_flash dfly2 cuda add_rmsnorm_norm")?,
            ));
        }
    }
    let h = x_bf16.add(res_bf16)?;
    let n = cuda_rmsnorm_bf16(&h, weight, eps)?;
    Ok((h, n))
}

/// BF16-in / BF16-out dense linear for DFly2 CUDA (`M in 1..=32` uses `affine_bf16_matmul_few`
/// for `SymQ8`/`Q8`/`Qmm` directly in BF16×Q8 without INT8 activation quantization).
fn cuda_dfly2_linear(x: &MxArray, dense: &Dense) -> Result<MxArray> {
    let x_bf16 = ensure_bf16(x)?;
    let m = x_bf16.shape_at(0)? as usize;
    if m <= 32 {
        match dense {
            Dense::SymQ8 { w, scales } | Dense::Q8 { w, scales } => {
                if let Some(out) = linear::affine_bf16_matmul_few(&x_bf16, w, scales, None, 32, 8)?
                {
                    return Ok(out);
                }
            }
            Dense::Qmm { w, scales, biases } => {
                if let Some(out) =
                    linear::affine_bf16_matmul_few(&x_bf16, w, scales, Some(biases), 32, 8)?
                {
                    return Ok(out);
                }
            }
            _ => {}
        }
    }
    cuda_linear_bf16(&x_bf16, dense, None, Nvfp4PrefillMode::Auto)
}

/// Computes `routed_up(routed_lat) + shared_down(sh_act)` in BF16, using the paired
/// 1-launch `affine_bf16_matmul_few_pair_cuda` kernel whenever shapes & dtypes qualify.
fn cuda_dfly2_dual_down_add(
    routed_lat: &MxArray,
    routed_up: &Dense,
    sh_act: &MxArray,
    shared_down: &Dense,
) -> Result<MxArray> {
    let m = routed_lat.shape_at(0)? as usize;
    if m <= 32 {
        let paired = match (routed_up, shared_down) {
            (
                Dense::SymQ8 { w: w0, scales: s0 } | Dense::Q8 { w: w0, scales: s0 },
                Dense::SymQ8 { w: w1, scales: s1 } | Dense::Q8 { w: w1, scales: s1 },
            ) => linear::affine_bf16_matmul_few_pair_cuda(
                routed_lat, w0, s0, None, sh_act, w1, s1, None, 32, 8,
            )?,
            (
                Dense::Qmm {
                    w: w0,
                    scales: s0,
                    biases: b0,
                },
                Dense::Qmm {
                    w: w1,
                    scales: s1,
                    biases: b1,
                },
            ) => linear::affine_bf16_matmul_few_pair_cuda(
                routed_lat,
                w0,
                s0,
                Some(b0),
                sh_act,
                w1,
                s1,
                Some(b1),
                32,
                8,
            )?,
            _ => None,
        };
        if let Some((y_routed, y_shared)) = paired {
            return y_routed.add(&y_shared);
        }
    }
    let y_routed = cuda_dfly2_linear(routed_lat, routed_up)?;
    let y_shared = cuda_dfly2_linear(sh_act, shared_down)?;
    y_routed.add(&y_shared)
}

/// Zero-DRAM CUDA greedy argmax LM head returning `i32 [N]` when supported by `lm_head`.
fn cuda_dfly2_lm_head_greedy_argmax(h_bf16: &MxArray, head: &Dense) -> Result<Option<MxArray>> {
    match head {
        Dense::Nvfp4 { w, scales } => {
            Ok(
                hy4::lm_head_greedy_argmax(h_bf16, w, Some(scales), LmHeadWeightMode::Nvfp4)?
                    .map(|(ids, _)| ids),
            )
        }
        Dense::SymQ8 { w, scales } | Dense::Q8 { w, scales } => {
            Ok(
                hy4::lm_head_greedy_argmax(h_bf16, w, Some(scales), LmHeadWeightMode::SymQ8)?
                    .map(|(ids, _)| ids),
            )
        }
        Dense::Array(w) if w.dtype()? == DType::BFloat16 => {
            Ok(
                hy4::lm_head_greedy_argmax(h_bf16, w, None, LmHeadWeightMode::Bf16)?
                    .map(|(ids, _)| ids),
            )
        }
        _ => Ok(None),
    }
}

/// CUDA LM head returning `f32 [N, vocab]` logits (uses `affine_q4_g64_matmul_few` for `Qmm4`
/// and `hy4::lm_head_logits` for `Nvfp4`/`SymQ8`/`Bf16`).
fn cuda_dfly2_lm_head_f32(h_bf16: &MxArray, head: &Dense) -> Result<MxArray> {
    let m = h_bf16.shape_at(0)? as usize;
    match head {
        Dense::Nvfp4 { w, scales } => {
            if let Some(out) =
                hy4::lm_head_logits(h_bf16, w, Some(scales), LmHeadWeightMode::Nvfp4)?
            {
                return Ok(out);
            }
        }
        Dense::SymQ8 { w, scales } | Dense::Q8 { w, scales } => {
            if let Some(out) =
                hy4::lm_head_logits(h_bf16, w, Some(scales), LmHeadWeightMode::SymQ8)?
            {
                return Ok(out);
            }
        }
        Dense::Array(w) if w.dtype()? == DType::BFloat16 => {
            if let Some(out) = hy4::lm_head_logits(h_bf16, w, None, LmHeadWeightMode::Bf16)? {
                return Ok(out);
            }
        }
        Dense::Qmm4 { w, scales, biases } if m <= 8 => {
            if let Some(out) = linear::affine_q4_g64_matmul_few(h_bf16, w, scales, biases)? {
                return out.astype(DType::Float32);
            }
        }
        _ => {}
    }
    head_rows_for(&h_bf16.astype(DType::Float32)?, head, RowKind::Decode)
}

/// Builds a shared batched `[N, kmax]` i32 index table (padded with `-1` for shorter
/// or empty lanes) when all active lanes with target KV share the same underlying buffer(s).
fn build_batched_target_kv<'a>(
    lanes: &[Dfly2LaneInput<'a>],
    active: &[usize],
    layer_idx: usize,
    require_cache_len_pos: bool,
) -> Result<SharedAcorrCtx<'a>> {
    let n_lanes = active.len();
    let mut lane_entries: Vec<Option<(KeyRows<'a>, &'a MxArray, i64)>> =
        Vec::with_capacity(n_lanes);
    let mut first_keys: Option<KeyRows<'a>> = None;
    let mut all_same_keys = true;
    let mut max_kmax = 0i64;
    for &orig_idx in active {
        let lane = &lanes[orig_idx];
        match lane.target_kv[layer_idx] {
            TargetLayerKv::Present { keys, topk }
                if (!require_cache_len_pos || lane.cache_len > 0) =>
            {
                let kmax_j = topk.shape_at(1)?;
                if kmax_j > 0 {
                    if let Some(fk) = first_keys {
                        if !key_rows_same(fk, keys) {
                            all_same_keys = false;
                        }
                    } else {
                        first_keys = Some(keys);
                    }
                    max_kmax = max_kmax.max(kmax_j);
                    lane_entries.push(Some((keys, topk, kmax_j)));
                } else {
                    lane_entries.push(None);
                }
            }
            _ => lane_entries.push(None),
        }
    }
    match first_keys {
        None => Ok(SharedAcorrCtx::AllEmpty),
        Some(keys) if all_same_keys => {
            let mut idx_rows: Vec<MxArray> = Vec::with_capacity(n_lanes);
            for entry in lane_entries {
                match entry {
                    Some((_, topk, kmax_j)) => {
                        let row = topk_last_row(topk)?;
                        let row_i32 = if row.dtype()? == DType::Int32 {
                            row
                        } else {
                            row.astype(DType::Int32)?
                        };
                        if kmax_j < max_kmax {
                            let pad_len = (max_kmax - kmax_j) as usize;
                            let pad =
                                MxArray::from_int32(&vec![-1i32; pad_len], &[1, pad_len as i64])?;
                            idx_rows.push(MxArray::concatenate(&row_i32, &pad, 1)?);
                        } else {
                            idx_rows.push(row_i32);
                        }
                    }
                    None => {
                        idx_rows.push(MxArray::from_int32(
                            &vec![-1i32; max_kmax as usize],
                            &[1, max_kmax],
                        )?);
                    }
                }
            }
            let idx = if n_lanes == 1 {
                idx_rows.swap_remove(0)
            } else {
                MxArray::concatenate_many(idx_rows.iter().collect(), Some(0))?
            };
            Ok(SharedAcorrCtx::Shared { keys, idx })
        }
        Some(_) => Ok(SharedAcorrCtx::PerLane),
    }
}

/// Calls `hy4::dfly2_mla_attn` for optional `Whole` or `Split` target KV,
/// retrying once with contiguous copies if a synthetic test passes strided `Split` slices.
#[allow(clippy::too_many_arguments)]
fn call_dfly2_mla_attn_cuda(
    q: &MxArray,
    target: Option<(KeyRows<'_>, &MxArray)>,
    blk_kv: &MxArray,
    sink: &MxArray,
    n_lanes: i32,
    block_size: i32,
    causal_block: bool,
    scale: f32,
) -> Result<MxArray> {
    let out = match target {
        None => hy4::dfly2_mla_attn(
            q,
            None,
            None,
            None,
            blk_kv,
            sink,
            n_lanes,
            block_size,
            false,
            causal_block,
            scale,
        )?,
        Some((KeyRows::Whole(k0), idx)) => hy4::dfly2_mla_attn(
            q,
            Some(k0),
            None,
            Some(idx),
            blk_kv,
            sink,
            n_lanes,
            block_size,
            false,
            causal_block,
            scale,
        )?,
        Some((KeyRows::Split(k0, k1), idx)) => match hy4::dfly2_mla_attn(
            q,
            Some(k0),
            Some(k1),
            Some(idx),
            blk_kv,
            sink,
            n_lanes,
            block_size,
            true,
            causal_block,
            scale,
        )? {
            Some(r) => Some(r),
            None => {
                let c0 = k0.deep_copy()?;
                let c1 = k1.deep_copy()?;
                hy4::dfly2_mla_attn(
                    q,
                    Some(&c0),
                    Some(&c1),
                    Some(idx),
                    blk_kv,
                    sink,
                    n_lanes,
                    block_size,
                    true,
                    causal_block,
                    scale,
                )?
            }
        },
    };
    out.ok_or_else(|| bad("hy4::dfly2_mla_attn CUDA kernel declined input"))
}

/// Calls `hy4::dfly2_acorr_attend` for optional `Whole` or `Split` target KV,
/// retrying once with contiguous copies if a synthetic test passes strided `Split` slices.
#[allow(clippy::too_many_arguments)]
fn call_dfly2_acorr_attend_cuda(
    q: &MxArray,
    target: Option<(KeyRows<'_>, &MxArray)>,
    blk_kv: &MxArray,
    gate_lin: &MxArray,
    gate_bias: &MxArray,
    rel_bias: &MxArray,
    ctx_sink: &MxArray,
    blk_sink: &MxArray,
    n_lanes: i32,
    s_len: i32,
    scale: f32,
) -> Result<MxArray> {
    let out = match target {
        None => hy4::dfly2_acorr_attend(
            q, None, None, None, blk_kv, gate_lin, gate_bias, rel_bias, None, blk_sink, n_lanes,
            s_len, false, scale,
        )?,
        Some((KeyRows::Whole(k0), idx)) => hy4::dfly2_acorr_attend(
            q,
            Some(k0),
            None,
            Some(idx),
            blk_kv,
            gate_lin,
            gate_bias,
            rel_bias,
            Some(ctx_sink),
            blk_sink,
            n_lanes,
            s_len,
            false,
            scale,
        )?,
        Some((KeyRows::Split(k0, k1), idx)) => match hy4::dfly2_acorr_attend(
            q,
            Some(k0),
            Some(k1),
            Some(idx),
            blk_kv,
            gate_lin,
            gate_bias,
            rel_bias,
            Some(ctx_sink),
            blk_sink,
            n_lanes,
            s_len,
            true,
            scale,
        )? {
            Some(r) => Some(r),
            None => {
                let c0 = k0.deep_copy()?;
                let c1 = k1.deep_copy()?;
                hy4::dfly2_acorr_attend(
                    q,
                    Some(&c0),
                    Some(&c1),
                    Some(idx),
                    blk_kv,
                    gate_lin,
                    gate_bias,
                    rel_bias,
                    Some(ctx_sink),
                    blk_sink,
                    n_lanes,
                    s_len,
                    true,
                    scale,
                )?
            }
        },
    };
    out.ok_or_else(|| bad("hy4::dfly2_acorr_attend CUDA kernel declined input"))
}

#[cfg(feature = "test-hooks")]
fn bf16_routed_fallback(
    z: &MxArray,
    ids: &MxArray,
    weights: &MxArray,
    gate_up: &MxArray,
    down: &MxArray,
    limit: f32,
) -> Result<MxArray> {
    let m = z.shape_at(0)?;
    let lat = z.shape_at(1)?;
    let top = ids.shape_at(1)?;
    let ff = gate_up.shape_at(1)? / 2;
    let zf = z.astype(DType::Float32)?;
    let gu_f = gate_up.astype(DType::Float32)?;
    let dn_f = down.astype(DType::Float32)?;
    let flat_ids = ids.reshape(&[m * top])?;
    let gu_sel = gu_f.take(&flat_ids, 0)?.reshape(&[m, top, 2 * ff, lat])?;
    let dn_sel = dn_f.take(&flat_ids, 0)?.reshape(&[m, top, lat, ff])?;
    let x_exp = zf
        .reshape(&[m, 1, 1, lat])?
        .broadcast_to(&[m, top, 1, lat])?;
    let gu_out = x_exp
        .matmul(&gu_sel.transpose(Some(&[0, 1, 3, 2]))?)?
        .reshape(&[m, top, 2 * ff])?;
    let g = gu_out.slice(&[0, 0, 0], &[m, top, ff])?;
    let u = gu_out.slice(&[0, 0, ff], &[m, top, 2 * ff])?;
    let act = swiglu_clamped_fallback(&g, &u, limit)?.reshape(&[m, top, 1, ff])?;
    let out = act
        .matmul(&dn_sel.transpose(Some(&[0, 1, 3, 2]))?)?
        .reshape(&[m, top, lat])?;
    out.mul(&weights.reshape(&[m, top, 1])?)?
        .sum(Some(&[1]), Some(false))
}

mod forward_trace_vis {
    use super::MxArray;

    /// Internal per-slot debug outputs (used by tests to verify BF16 vs Mixed Quant
    /// and exact FP32 reference parity).
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub struct Dfly2ForwardTrace {
        /// Post-`model.norm` backbone hidden states `[N, B, D]` f32.
        pub backbone_hidden: MxArray,
        /// Per-slot corrected hidden states `[N, D]` f32 for `s = 1..=max_cap`.
        pub corrected_hidden: Vec<MxArray>,
        /// Per-slot logits `[N, vocab]` f32 for `s = 1..=max_cap`.
        pub slot_logits: Vec<MxArray>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use forward_trace_vis::Dfly2ForwardTrace;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use forward_trace_vis::Dfly2ForwardTrace;

impl Dfly2DraftModel {
    /// Builds a `Dfly2DraftModel` from loaded `weights` and an optional target
    /// `output_head` from which a shared Q4 `draft_head` is constructed via
    /// [`build_draft_head`].
    pub fn new(weights: Dfly2Weights, output_head: Option<&Dense>) -> Result<Self> {
        let inv = inv_freqs(weights.cfg.qk_rope_head_dim, weights.cfg.rope_theta, None);
        let inv_freqs = rope_inv_freqs(&inv)?;
        let moe_cfg = weights.cfg.moe_config();
        let draft_head = match output_head {
            Some(head) => build_draft_head(head)?,
            None => None,
        };
        let draft_head_bytes = draft_head.as_ref().map_or(0, |h| h.nbytes() as u64);
        let draft_head_guard =
            (draft_head_bytes > 0).then(|| coordinator().register(draft_head_bytes));
        let cuda_cache = Dfly2CudaCache::build(&weights)?;
        Ok(Self {
            weights,
            inv_freqs,
            moe_cfg,
            draft_head,
            draft_head_bytes,
            _draft_head_guard: draft_head_guard,
            cuda_cache,
        })
    }

    fn can_run_dfly2_cuda(&self, lanes: &[Dfly2LaneInput<'_>], active: &[usize]) -> bool {
        if self.cuda_cache.is_none() || !cuda_fast_enabled() || crate::accelerator::host_has_metal()
        {
            return false;
        }
        let cfg = &self.weights.cfg;
        let active_count = active.len();
        if !(1..=8).contains(&active_count)
            || !(2..=8).contains(&cfg.block_size)
            || active_count * cfg.block_size > 32
        {
            return false;
        }
        if cfg.num_attention_heads != 32
            || cfg.kv_lora_rank != 512
            || cfg.qk_rope_head_dim != 64
            || cfg.qk_nope_head_dim != 192
            || cfg.v_head_dim != 256
        {
            return false;
        }
        if cfg.hidden_size < 32
            || !cfg.hidden_size.is_multiple_of(32)
            || cfg.routed_expert_hidden_size < 64
            || !cfg.routed_expert_hidden_size.is_multiple_of(64)
            || cfg.moe_intermediate_size < 64
            || !cfg.moe_intermediate_size.is_multiple_of(64)
            || cfg.num_experts == 0
            || cfg.num_experts > 512
            || cfg.num_experts_per_tok == 0
            || cfg.num_experts_per_tok > 16
            || cfg.num_experts_per_tok > cfg.num_experts
        {
            return false;
        }
        if !self.weights.layers.iter().all(|l| {
            matches!(
                l.mlp.experts,
                Dfly2Experts::Nvfp4(_) | Dfly2Experts::SymQ8(_)
            )
        }) {
            return false;
        }
        for &orig_idx in active {
            let lane = &lanes[orig_idx];
            for tkv in lane.target_kv {
                if let TargetLayerKv::Present { keys, topk } = *tkv {
                    if topk.shape_at(0).ok() != Some(1) {
                        return false;
                    }
                    let kv_f16 = match keys {
                        KeyRows::Whole(k) => k.dtype().ok() == Some(DType::Float16),
                        KeyRows::Split(k0, k1) => {
                            k0.dtype().ok() == Some(DType::Float16)
                                && k1.dtype().ok() == Some(DType::Float16)
                        }
                    };
                    if !kv_f16 {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn cfg(&self) -> &Dfly2Config {
        &self.weights.cfg
    }

    pub fn config(&self) -> &Dfly2Config {
        &self.weights.cfg
    }

    /// Maximum draft tokens proposed per cycle (`block_size - 1`, i.e. 5 for B6).
    pub fn max_drafts(&self) -> usize {
        self.weights.cfg.num_drafts()
    }

    pub fn weights(&self) -> &Dfly2Weights {
        &self.weights
    }

    pub fn draft_head(&self) -> Option<&Dense> {
        self.draft_head.as_ref()
    }

    /// Total resident bytes including draft weights and optional quantized LM head.
    pub fn total_bytes(&self) -> u64 {
        self.weights.bytes.saturating_add(self.draft_head_bytes)
    }

    /// Proposes draft tokens for a single lane.
    pub fn propose_one(
        &self,
        token_embd: &Dense,
        target_output: &Dense,
        lane: &mut Dfly2LaneInput<'_>,
    ) -> Result<Dfly2LaneProposal> {
        let mut out = self.propose_batch(token_embd, target_output, std::slice::from_mut(lane))?;
        out.pop().ok_or_else(|| bad("empty proposal batch output"))
    }

    /// Proposes draft tokens for `N` lanes in one batched pass (1 GPU eval
    /// across all slots). Lanes with `max_drafts == 0` are skipped without
    /// entering the GPU batch.
    pub fn propose_batch(
        &self,
        token_embd: &Dense,
        target_output: &Dense,
        lanes: &mut [Dfly2LaneInput<'_>],
    ) -> Result<Vec<Dfly2LaneProposal>> {
        let (out, _) = self.propose_batch_inner(token_embd, target_output, lanes, false)?;
        Ok(out)
    }

    /// Test helper returning both proposals and per-slot hidden states & logits.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn propose_batch_traced(
        &self,
        token_embd: &Dense,
        target_output: &Dense,
        lanes: &mut [Dfly2LaneInput<'_>],
    ) -> Result<(Vec<Dfly2LaneProposal>, Option<Dfly2ForwardTrace>)> {
        self.propose_batch_inner(token_embd, target_output, lanes, true)
    }

    fn propose_batch_inner(
        &self,
        token_embd: &Dense,
        target_output: &Dense,
        lanes: &mut [Dfly2LaneInput<'_>],
        keep_trace: bool,
    ) -> Result<(Vec<Dfly2LaneProposal>, Option<Dfly2ForwardTrace>)> {
        let cfg = &self.weights.cfg;
        let max_possible = cfg.num_drafts();
        let mut results: Vec<Dfly2LaneProposal> = (0..lanes.len())
            .map(|_| Dfly2LaneProposal {
                draft_ids: Vec::new(),
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                device_draft_sparse: None,
            })
            .collect();

        let active_indices: Vec<usize> = lanes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| (l.max_drafts > 0).then_some(i))
            .collect();
        if active_indices.is_empty() {
            return Ok((results, None));
        }

        // Validate active lanes up front.
        for &idx in &active_indices {
            let l = &lanes[idx];
            if l.target_kv.len() != cfg.num_hidden_layers {
                return Err(bad(format!(
                    "lane {idx}: got {} target_kv layers, expected {}",
                    l.target_kv.len(),
                    cfg.num_hidden_layers
                )));
            }
            if l.cache_len >= 1 && l.h_prev.is_none() {
                return Err(bad(format!(
                    "lane {idx} at cache_len {} >= 1 requires h_prev for mtp_fusion",
                    l.cache_len
                )));
            }
        }

        // Chunk if active_lanes * block_size > 32 so every decode kernel stays
        // within its row-invariant M <= 32 fast path (for B=6, max 5 lanes per chunk;
        // 1..=4 lanes always execute in one chunk).
        let max_lanes_per_chunk = (32 / cfg.block_size).max(1);
        if active_indices.len() > max_lanes_per_chunk {
            if keep_trace {
                return Err(bad(
                    "trace mode only supports a single wave chunk (N * B <= 32)",
                ));
            }
            for chunk in active_indices.chunks(max_lanes_per_chunk) {
                let mut sub_results = self.run_active_chunk(
                    token_embd,
                    target_output,
                    lanes,
                    chunk,
                    max_possible,
                    false,
                )?;
                for (&orig_idx, prop) in chunk.iter().zip(sub_results.0.drain(..)) {
                    results[orig_idx] = prop;
                }
            }
            return Ok((results, None));
        }

        let (sub_props, trace) = self.run_active_chunk(
            token_embd,
            target_output,
            lanes,
            &active_indices,
            max_possible,
            keep_trace,
        )?;
        for (&orig_idx, prop) in active_indices.iter().zip(sub_props) {
            results[orig_idx] = prop;
        }
        Ok((results, trace))
    }

    fn run_active_chunk(
        &self,
        token_embd: &Dense,
        target_output: &Dense,
        lanes: &mut [Dfly2LaneInput<'_>],
        active: &[usize],
        max_possible: usize,
        keep_trace: bool,
    ) -> Result<(Vec<Dfly2LaneProposal>, Option<Dfly2ForwardTrace>)> {
        if self.can_run_dfly2_cuda(lanes, active) {
            return self.run_active_chunk_cuda(
                token_embd,
                target_output,
                lanes,
                active,
                max_possible,
                keep_trace,
            );
        }
        let cfg = &self.weights.cfg;
        let w = &self.weights;
        let n_lanes = active.len();
        let n_i = n_lanes as i64;
        let b_sz = cfg.block_size;
        let b_i = b_sz as i64;
        let m_i = n_i * b_i;
        let d_i = cfg.hidden_size as i64;
        let h_i = cfg.num_attention_heads as i64;
        let q_lora_i = cfg.q_lora_rank as i64;
        let kv_lora_i = cfg.kv_lora_rank as i64;
        let rd_i = cfg.qk_rope_head_dim as i64;
        let kv_row_i = cfg.kv_row() as i64;
        let qk_nope_i = cfg.qk_nope_head_dim as i64;
        let qk_i = cfg.head_dim_qk() as i64;
        let v_head_i = cfg.v_head_dim as i64;
        let hc_inter_i = cfg.hidden_correction_intermediate_size as i64;
        let eps = cfg.rms_norm_eps;
        let scale = cfg.attn_scale();

        let caps: Vec<usize> = active
            .iter()
            .map(|&idx| lanes[idx].max_drafts.min(max_possible))
            .collect();
        let max_cap = caps.iter().copied().max().unwrap_or(0);
        let anchors: Vec<u32> = active.iter().map(|&idx| lanes[idx].anchor).collect();
        let lane_positions: Vec<u64> = active.iter().map(|&idx| lanes[idx].rope_pos).collect();

        // 1. Build stacked [N * B] token ids & positions and embed in ONE call.
        let mut stacked_ids = Vec::with_capacity(n_lanes * b_sz);
        let mut stacked_pos = Vec::with_capacity(n_lanes * b_sz);
        for (&anchor, &pos) in anchors.iter().zip(&lane_positions) {
            stacked_ids.push(anchor);
            stacked_pos.push(pos);
            for off in 1..b_sz {
                stacked_ids.push(cfg.mask_token_id);
                stacked_pos.push(pos + off as u64);
            }
        }
        let stacked_ids_arr = MxArray::from_uint32(&stacked_ids, &[m_i])?;
        let stacked_pos_arr = rope_positions_f32(&stacked_pos)?;
        let emb_all = token_embd.rows(&stacked_ids_arr)?.astype(DType::Float32)?; // [N*B, D]
        let emb_3d = emb_all.reshape(&[n_i, b_i, d_i])?;
        let anchor_emb = emb_3d
            .slice(&[0, 0, 0], &[n_i, 1, d_i])?
            .reshape(&[n_i, d_i])?; // [N, D]

        // 2. Slot-0 mtp_fusion (only for lanes with cache_len >= 1; EMBED FIRST, HIDDEN SECOND).
        let fused_lanes: Vec<usize> = (0..n_lanes)
            .filter(|&j| lanes[active[j]].cache_len >= 1)
            .collect();
        let mut h_flat = if fused_lanes.is_empty() {
            emb_all
        } else {
            let fuse_k = fused_lanes.len();
            let e_sub = if fuse_k == n_lanes {
                anchor_emb.clone()
            } else {
                let parts: Vec<MxArray> = fused_lanes
                    .iter()
                    .map(|&j| anchor_emb.slice(&[j as i64, 0], &[j as i64 + 1, d_i]))
                    .collect::<Result<_>>()?;
                MxArray::concatenate_many(parts.iter().collect(), Some(0))?
            };
            let h_prev_parts: Vec<MxArray> = fused_lanes
                .iter()
                .map(|&j| {
                    let hp = lanes[active[j]]
                        .h_prev
                        .ok_or_else(|| bad("missing h_prev"))?;
                    hp.astype(DType::Float32)?.reshape(&[1, d_i])
                })
                .collect::<Result<_>>()?;
            let h_prev_sub = if fuse_k == 1 {
                h_prev_parts[0].clone()
            } else {
                MxArray::concatenate_many(h_prev_parts.iter().collect(), Some(0))?
            };
            // EMBED FIRST, HIDDEN SECOND!
            let eh_cat = eh_norm_concat(
                &e_sub,
                &h_prev_sub,
                &w.mtp_fusion.enorm,
                &w.mtp_fusion.hnorm,
                eps,
            )?; // [fuse_k, 2*D]
            let f = dfly2_linear(&eh_cat, &w.mtp_fusion.eh_proj)?; // [fuse_k, D]
            // Raw elementwise multiply by mtp_fusion.gate (NO sigmoid/tanh!).
            let delta = f.mul(&w.mtp_fusion.gate.reshape(&[1, d_i])?)?; // [fuse_k, D]

            let slot0_new = if fuse_k == n_lanes {
                anchor_emb.add(&delta)?.reshape(&[n_i, 1, d_i])?
            } else {
                let mut rows = Vec::with_capacity(n_lanes);
                let mut f_cursor = 0i64;
                for j in 0..n_lanes {
                    let base_row = anchor_emb.slice(&[j as i64, 0], &[j as i64 + 1, d_i])?;
                    if lanes[active[j]].cache_len >= 1 {
                        let d_row = delta.slice(&[f_cursor, 0], &[f_cursor + 1, d_i])?;
                        f_cursor += 1;
                        rows.push(base_row.add(&d_row)?);
                    } else {
                        rows.push(base_row);
                    }
                }
                MxArray::concatenate_many(rows.iter().collect(), Some(0))?
                    .reshape(&[n_i, 1, d_i])?
            };
            let rest = emb_3d.slice(&[0, 1, 0], &[n_i, b_i, d_i])?;
            MxArray::concatenate(&slot0_new, &rest, 1)?.reshape(&[m_i, d_i])?
        };

        // 3. Three draft layers (Gated MLA + LatentMoE).
        for (layer_idx, layer) in w.layers.iter().enumerate() {
            h_flat =
                self.forward_layer(layer, layer_idx, &h_flat, &stacked_pos_arr, lanes, active)?;
        }

        // 4. Final norm (`model.norm`).
        let h_normed = rms_norm(&h_flat, &w.model_norm, eps)?;
        if max_cap > 0 {
            MxArray::flush_graph_barrier_with_context(
                &[&h_normed],
                "hy_v4_flash dfly2 backbone async",
            )?;
        }
        let h_3d = h_normed.reshape(&[n_i, b_i, d_i])?;

        // 5. Sequential hidden_correction + AttentiveCorrection + draft_head.
        let hc = &w.hidden_correction;
        let ac = &hc.attention;
        let acorr_src = cfg.attentive_correction_source_layer;
        let lm_head = self.draft_head.as_ref().unwrap_or(target_output);

        let acorr_block_latent = |z: &MxArray, pos_arr: &MxArray| -> Result<MxArray> {
            let kv_raw = dfly2_linear(z, &ac.kv_in)?; // [N, kv_lora + rope]
            let c_b = rms_norm(
                &kv_raw.slice(&[0, 0], &[n_i, kv_lora_i])?,
                &ac.kv_a_layernorm,
                eps,
            )?;
            let k_pe_b = fast_rope_with_pos(
                &kv_raw.slice(&[0, kv_lora_i], &[n_i, kv_row_i])?,
                &self.inv_freqs,
                pos_arr,
            )?;
            MxArray::concatenate(&c_b, &k_pe_b, -1) // [N, kv_row] f32
        };

        // Slot 0 (NOT sampled, builds block_kv[0]). HIDDEN FIRST, EMBED SECOND!
        let h_0 = h_3d
            .slice(&[0, 0, 0], &[n_i, 1, d_i])?
            .reshape(&[n_i, d_i])?;
        let z_0 = eh_norm_concat(&h_0, &anchor_emb, &hc.hidden_norm, &hc.embed_norm, eps)?;
        let stacked_pos_2d = stacked_pos_arr.reshape(&[n_i, b_i])?;
        let pos_0 = stacked_pos_2d.slice(&[0, 0], &[n_i, 1])?.reshape(&[n_i])?;
        let mut block_kv_slots: Vec<MxArray> = Vec::with_capacity(max_cap + 1);
        block_kv_slots.push(acorr_block_latent(&z_0, &pos_0)?.reshape(&[n_i, 1, kv_row_i])?);

        // Detect shared L41 target KV across active lanes ONCE before the slot loop.
        let shared_acorr_ctx = if max_cap > 0 {
            let mut lane_entries: Vec<Option<(KeyRows<'_>, &MxArray, i64)>> =
                Vec::with_capacity(n_lanes);
            let mut first_keys: Option<KeyRows<'_>> = None;
            let mut all_same_keys = true;
            let mut max_kmax = 0i64;
            for &orig_idx in active {
                let lane = &lanes[orig_idx];
                match lane.target_kv[acorr_src] {
                    TargetLayerKv::Present { keys, topk } if lane.cache_len > 0 => {
                        let kmax_j = topk.shape_at(1)?;
                        if kmax_j > 0 {
                            if let Some(fk) = first_keys {
                                if !key_rows_same(fk, keys) {
                                    all_same_keys = false;
                                }
                            } else {
                                first_keys = Some(keys);
                            }
                            max_kmax = max_kmax.max(kmax_j);
                            lane_entries.push(Some((keys, topk, kmax_j)));
                        } else {
                            lane_entries.push(None);
                        }
                    }
                    _ => lane_entries.push(None),
                }
            }
            match first_keys {
                None => SharedAcorrCtx::AllEmpty,
                Some(keys) if all_same_keys => {
                    let mut idx_rows: Vec<MxArray> = Vec::with_capacity(n_lanes);
                    for entry in lane_entries {
                        match entry {
                            Some((_, topk, kmax_j)) => {
                                let row = topk_last_row(topk)?;
                                let row_i32 = if row.dtype()? == DType::Int32 {
                                    row
                                } else {
                                    row.astype(DType::Int32)?
                                };
                                if kmax_j < max_kmax {
                                    let pad_len = (max_kmax - kmax_j) as usize;
                                    let pad = MxArray::from_int32(
                                        &vec![-1i32; pad_len],
                                        &[1, pad_len as i64],
                                    )?;
                                    idx_rows.push(MxArray::concatenate(&row_i32, &pad, 1)?);
                                } else {
                                    idx_rows.push(row_i32);
                                }
                            }
                            None => {
                                idx_rows.push(MxArray::from_int32(
                                    &vec![-1i32; max_kmax as usize],
                                    &[1, max_kmax],
                                )?);
                            }
                        }
                    }
                    let idx = if n_lanes == 1 {
                        idx_rows.swap_remove(0)
                    } else {
                        MxArray::concatenate_many(idx_rows.iter().collect(), Some(0))?
                    };
                    SharedAcorrCtx::Shared { keys, idx }
                }
                Some(_) => SharedAcorrCtx::PerLane,
            }
        } else {
            SharedAcorrCtx::AllEmpty
        };

        let mut prev_toks: Option<MxArray> = None;
        let all_greedy = active
            .iter()
            .all(|&idx| matches!(lanes[idx].sampling, Dfly2LaneSampling::Greedy));

        let lm_vocab = lm_head.shape_at(0)?;
        let mut sparse_u_vals: Vec<f32> = Vec::new();
        if !all_greedy && max_cap > 0 {
            for s in 1..=max_cap {
                for (&orig_idx, &cap) in active.iter().zip(&caps) {
                    if s <= cap
                        && let Dfly2LaneSampling::Stochastic {
                            config,
                            rng,
                            sparse_top_k,
                        } = &mut lanes[orig_idx].sampling
                        && !crate::sampling::is_greedy_temperature(
                            config.temperature.unwrap_or(1.0),
                        )
                        && let Some(top_k) = *sparse_top_k
                        && (1..=64).contains(&top_k)
                        && (top_k as i64) < lm_vocab
                    {
                        sparse_u_vals.push(rand::RngExt::random::<f32>(&mut **rng));
                    }
                }
            }
        }
        let sparse_consts: Option<(MxArray, MxArray, MxArray)> = if sparse_u_vals.is_empty() {
            None
        } else {
            Some((
                MxArray::scalar_float(1e-30)?,
                MxArray::scalar_int(0)?,
                MxArray::from_float32(&sparse_u_vals, &[sparse_u_vals.len() as i64])?,
            ))
        };
        let mut sparse_u_idx: i64 = 0;
        let mut pad_tok_zero: Option<MxArray> = None;

        let mut lane_step_ids: Vec<Vec<MxArray>> =
            caps.iter().map(|&c| Vec::with_capacity(c)).collect();
        let mut lane_step_dists: Vec<Vec<MxArray>> = (0..n_lanes).map(|_| Vec::new()).collect();
        let mut lane_step_sparse: Vec<Vec<(MxArray, MxArray)>> =
            (0..n_lanes).map(|_| Vec::new()).collect();
        let mut vocab_size: usize = 0;
        let mut trace_h_corr: Vec<MxArray> = Vec::new();
        let mut trace_logits: Vec<MxArray> = Vec::new();

        let mut bsink_fallback: Option<MxArray> = None;

        for s in 1..=max_cap {
            let s_i = s as i64;
            let h_s = h_3d
                .slice(&[0, s_i, 0], &[n_i, s_i + 1, d_i])?
                .reshape(&[n_i, d_i])?;
            let e_prev = if s == 1 {
                anchor_emb.clone()
            } else {
                let prev = prev_toks
                    .as_ref()
                    .ok_or_else(|| bad("missing prev_toks for s > 1"))?;
                token_embd.rows(prev)?.astype(DType::Float32)?
            };
            // HIDDEN FIRST, EMBED SECOND!
            let z_s = eh_norm_concat(&h_s, &e_prev, &hc.hidden_norm, &hc.embed_norm, eps)?;
            let pos_s = stacked_pos_2d
                .slice(&[0, s_i], &[n_i, s_i + 1])?
                .reshape(&[n_i])?;

            // Fused 5-way projection on z_s: [q_in ; kv_in ; gate_proj ; up_proj ; block_gate].
            let (qr_ac, blk_kv_s, hc_g, hc_u, gate_lin) = if let Some(z_fused) = &hc.z_proj {
                let z_all = dfly2_linear(&z_s, z_fused)?;
                let g_off = q_lora_i + kv_row_i;
                let u_off = g_off + hc_inter_i;
                let bg_off = u_off + hc_inter_i;
                let hc_g = z_all.slice(&[0, g_off], &[n_i, u_off])?;
                let hc_u = z_all.slice(&[0, u_off], &[n_i, bg_off])?;
                let gate_lin = z_all.slice(&[0, bg_off], &[n_i, bg_off + h_i])?;
                let (qr_ac, blk_kv_s) = if let Some((qr, kv0, _)) = try_mla_prep_q_kv(
                    &z_all,
                    &ac.q_a_layernorm,
                    &ac.kv_a_layernorm,
                    &pos_s,
                    &self.inv_freqs,
                    q_lora_i,
                    kv_lora_i,
                    rd_i,
                    eps,
                    false,
                    false,
                )? {
                    (qr, kv0)
                } else {
                    let qr = rms_norm(
                        &z_all.slice(&[0, 0], &[n_i, q_lora_i])?,
                        &ac.q_a_layernorm,
                        eps,
                    )?;
                    let kv_raw = z_all.slice(&[0, q_lora_i], &[n_i, g_off])?;
                    let c_b = rms_norm(
                        &kv_raw.slice(&[0, 0], &[n_i, kv_lora_i])?,
                        &ac.kv_a_layernorm,
                        eps,
                    )?;
                    let k_pe_b = fast_rope_with_pos(
                        &kv_raw.slice(&[0, kv_lora_i], &[n_i, kv_row_i])?,
                        &self.inv_freqs,
                        &pos_s,
                    )?;
                    (qr, MxArray::concatenate(&c_b, &k_pe_b, -1)?)
                };
                (qr_ac, blk_kv_s, hc_g, hc_u, gate_lin)
            } else {
                let blk_kv_s = acorr_block_latent(&z_s, &pos_s)?;
                let hc_g = dfly2_linear(&z_s, &hc.gate_proj)?;
                let hc_u = dfly2_linear(&z_s, &hc.up_proj)?;
                let qr_ac = rms_norm(&dfly2_linear(&z_s, &ac.q_in)?, &ac.q_a_layernorm, eps)?;
                let gate_lin = dfly2_linear(&z_s, &ac.block_gate)?;
                (qr_ac, blk_kv_s, hc_g, hc_u, gate_lin)
            };

            block_kv_slots.push(blk_kv_s.reshape(&[n_i, 1, kv_row_i])?);
            let block_kv_cur = MxArray::concatenate_many(block_kv_slots.iter().collect(), Some(1))?; // [N, s+1, kv_row]

            // SwiGLU branch (NO clamp!).
            let delta_mlp =
                dfly2_linear(&Activations::swiglu_compiled(&hc_g, &hc_u)?, &hc.down_proj)?;

            // AttentiveCorrection query [N, H, kv_row] f32.
            let q_ac_raw = dfly2_linear(&qr_ac, &ac.q_b_proj)?.reshape(&[n_i, h_i, qk_i])?;
            let query = mla_q_absorb_rope(
                &q_ac_raw,
                &ac.k_b,
                h_i,
                qk_nope_i,
                qk_i,
                &pos_s,
                &self.inv_freqs,
            )?;

            // Fused L41 context read + causal block attention + tanh gate + merge into [N, H, 512] f32.
            let fused_read = if kv_lora_i == 512 && kv_row_i == 576 {
                match &shared_acorr_ctx {
                    SharedAcorrCtx::AllEmpty => {
                        // SAFETY: all handles are live arrays owned by this call.
                        let h = unsafe {
                            mlx_sys::mlx_hy4_dfly2_acorr_attend(
                                query.as_raw_ptr(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                block_kv_cur.as_raw_ptr(),
                                gate_lin.as_raw_ptr(),
                                ac.block_rel_bias.as_raw_ptr(),
                                ac.block_gate_bias.as_raw_ptr(),
                                ac.block_sink.as_raw_ptr(),
                                s as i32,
                                scale,
                            )
                        };
                        if !h.is_null() {
                            Some(MxArray::from_handle(
                                h,
                                "hy_v4_flash dfly2 acorr_attend_empty",
                            )?)
                        } else {
                            None
                        }
                    }
                    SharedAcorrCtx::Shared { keys, idx } => {
                        let (k0_ptr, k1_ptr) = match *keys {
                            KeyRows::Whole(k0) => (k0.as_raw_ptr(), std::ptr::null_mut()),
                            KeyRows::Split(k0, k1) => (k0.as_raw_ptr(), k1.as_raw_ptr()),
                        };
                        // SAFETY: all handles are live arrays owned by this call.
                        let h = unsafe {
                            mlx_sys::mlx_hy4_dfly2_acorr_attend(
                                query.as_raw_ptr(),
                                k0_ptr,
                                k1_ptr,
                                idx.as_raw_ptr(),
                                ac.learnable_sink_param.as_raw_ptr(),
                                block_kv_cur.as_raw_ptr(),
                                gate_lin.as_raw_ptr(),
                                ac.block_rel_bias.as_raw_ptr(),
                                ac.block_gate_bias.as_raw_ptr(),
                                ac.block_sink.as_raw_ptr(),
                                s as i32,
                                scale,
                            )
                        };
                        if !h.is_null() {
                            Some(MxArray::from_handle(h, "hy_v4_flash dfly2 acorr_attend")?)
                        } else {
                            None
                        }
                    }
                    SharedAcorrCtx::PerLane => None,
                }
            } else {
                None
            };

            let read = match fused_read {
                Some(r) => r,
                None => {
                    // Per-lane context read over target layer L41 (heterogeneous buffers or fallback).
                    let mut ctx_parts = Vec::with_capacity(n_lanes);
                    for (j, &orig_idx) in active.iter().enumerate() {
                        let lane = &lanes[orig_idx];
                        let o_ctx = match lane.target_kv[acorr_src] {
                            TargetLayerKv::Present { keys, topk }
                                if lane.cache_len > 0 && topk.shape_at(1)? > 0 =>
                            {
                                let q_j = if n_lanes == 1 {
                                    query.clone()
                                } else {
                                    query
                                        .slice(&[j as i64, 0, 0], &[j as i64 + 1, h_i, kv_row_i])?
                                };
                                let idx_1 = topk_last_row(topk)?;
                                gather_sink_attention_rows_split_q_for(
                                    &q_j,
                                    None,
                                    keys,
                                    &idx_1,
                                    kv_lora_i,
                                    &ac.learnable_sink_param,
                                    scale,
                                    RowKind::Decode,
                                )?
                            }
                            _ => MxArray::zeros(&[1, h_i, kv_lora_i], Some(DType::Float32))?,
                        };
                        ctx_parts.push(o_ctx);
                    }
                    let read_ctx = if n_lanes == 1 {
                        ctx_parts.swap_remove(0)
                    } else {
                        MxArray::concatenate_many(ctx_parts.iter().collect(), Some(0))?
                    };

                    let merged = if kv_lora_i == 512 && kv_row_i == 576 {
                        // SAFETY: all handles are live arrays owned by this call.
                        let h = unsafe {
                            mlx_sys::mlx_hy4_dfly2_acorr_block_merge(
                                read_ctx.as_raw_ptr(),
                                query.as_raw_ptr(),
                                block_kv_cur.as_raw_ptr(),
                                gate_lin.as_raw_ptr(),
                                ac.block_rel_bias.as_raw_ptr(),
                                ac.block_gate_bias.as_raw_ptr(),
                                ac.block_sink.as_raw_ptr(),
                                s as i32,
                                scale,
                            )
                        };
                        if !h.is_null() {
                            Some(MxArray::from_handle(
                                h,
                                "hy_v4_flash dfly2 acorr_block_merge",
                            )?)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    match merged {
                        Some(r) => r,
                        None => {
                            let bsink = match &bsink_fallback {
                                Some(b) => b,
                                None => bsink_fallback.insert(ac.block_sink.reshape(&[1, h_i, 1])?),
                            };
                            // Gated causal block read over block_kv[0..=s] in FP32.
                            let dots = query
                                .matmul(&block_kv_cur.transpose(Some(&[0, 2, 1]))?)?
                                .mul_scalar(f64::from(scale))?; // [N, H, s+1]
                            let rev_idx_v: Vec<i32> = (0..=s as i32).rev().collect(); // [s, s-1, ..., 0]
                            let rev_idx = MxArray::from_int32(&rev_idx_v, &[s_i + 1])?;
                            let rel_bias =
                                ac.block_rel_bias
                                    .take(&rev_idx, 1)?
                                    .reshape(&[1, h_i, s_i + 1])?;
                            let logits_blk = dots.add(&rel_bias)?;
                            let m_blk = logits_blk.max(Some(&[-1]), Some(true))?.maximum(bsink)?;
                            let exp_blk = logits_blk.sub(&m_blk)?.exp()?;
                            let exp_sink = bsink.sub(&m_blk)?.exp()?;
                            let den = exp_blk.sum(Some(&[-1]), Some(true))?.add(&exp_sink)?;
                            let probs = exp_blk.div(&den)?; // [N, H, s+1]
                            let v_blk =
                                block_kv_cur.slice(&[0, 0, 0], &[n_i, s_i + 1, kv_lora_i])?;
                            let raw_blk = probs.matmul(&v_blk)?; // [N, H, kv_lora]

                            // Gate indexed by absolute slot s: tanh(block_gate(z_s) + block_gate_bias[:, s]).
                            let gate_bias = ac
                                .block_gate_bias
                                .slice(&[0, s_i], &[h_i, s_i + 1])?
                                .reshape(&[1, h_i])?;
                            let gate = gate_lin.add(&gate_bias)?.tanh()?.reshape(&[n_i, h_i, 1])?;
                            let read_blk = gate.mul(&raw_blk)?;

                            // Combine in 512-d latent space -> v_b -> o_proj (NO linear_gate, NO post_proj_norm!).
                            read_ctx.add(&read_blk)?
                        }
                    }
                }
            };
            let attn_v = grouped_mm_t_mgh_out_for(&ac.v_b, &read, h_i, false, RowKind::Decode)?
                .reshape(&[n_i, h_i * v_head_i])?;
            let delta_attn = dfly2_linear(&attn_v, &ac.o_proj)?;

            let h_corr = h_s.add(&delta_mlp)?.add(&delta_attn)?;
            let logits = head_rows_for(&h_corr, lm_head, RowKind::Decode)?; // [N, vocab] f32

            if keep_trace {
                trace_h_corr.push(h_corr);
                trace_logits.push(logits.clone());
            }

            if all_greedy {
                let argmax_all = logits.argmax(-1, None)?.astype(DType::Int32)?; // [N]
                for (j, &cap) in caps.iter().enumerate() {
                    if s <= cap {
                        let id_1d = if n_lanes == 1 {
                            argmax_all.reshape(&[1])?
                        } else {
                            argmax_all.slice(&[j as i64], &[j as i64 + 1])?
                        };
                        lane_step_ids[j].push(id_1d);
                    }
                }
                if s < max_cap {
                    prev_toks = Some(argmax_all);
                }
            } else {
                let vocab = logits.shape_at(1)?;
                vocab_size = vocab as usize;
                let mut next_tok_parts: Vec<MxArray> = Vec::with_capacity(n_lanes);
                for (j, (&orig_idx, &cap)) in active.iter().zip(&caps).enumerate() {
                    if s > cap {
                        if s < max_cap {
                            let zero = match &pad_tok_zero {
                                Some(z) => z.clone(),
                                None => pad_tok_zero
                                    .insert(MxArray::from_int32(&[0], &[1])?)
                                    .clone(),
                            };
                            next_tok_parts.push(zero);
                        }
                        continue;
                    }
                    let row_logits = if n_lanes == 1 {
                        logits.reshape(&[-1])?
                    } else {
                        logits
                            .slice(&[j as i64, 0], &[j as i64 + 1, vocab])?
                            .reshape(&[-1])?
                    };
                    let (id_1d, dist, sparse) = match &mut lanes[orig_idx].sampling {
                        Dfly2LaneSampling::Greedy => (
                            row_logits
                                .argmax(-1, None)?
                                .astype(DType::Int32)?
                                .reshape(&[1])?,
                            None,
                            None,
                        ),
                        Dfly2LaneSampling::Stochastic {
                            config,
                            rng,
                            sparse_top_k,
                        } => {
                            let greedy = crate::sampling::is_greedy_temperature(
                                config.temperature.unwrap_or(1.0),
                            );
                            if greedy {
                                (
                                    row_logits
                                        .argmax(-1, None)?
                                        .astype(DType::Int32)?
                                        .reshape(&[1])?,
                                    None,
                                    None,
                                )
                            } else if let Some(top_k) = *sparse_top_k
                                && (1..=64).contains(&top_k)
                                && (top_k as i64) < vocab
                            {
                                let (eps_1e30, zero_i32, u_all) = sparse_consts
                                    .as_ref()
                                    .ok_or_else(|| bad("missing pre-drawn sparse uniforms"))?;
                                let k_width = top_k as i64;
                                let dist = crate::sampling::sampling_distribution(
                                    &row_logits,
                                    Some(*config),
                                )?
                                .astype(DType::Float32)?;
                                let neg_dist = dist.negative()?;
                                let sorted_idx =
                                    neg_dist.argpartition((top_k - 1) as i32, Some(-1))?;
                                let top_idx =
                                    sorted_idx.slice(&[0], &[k_width])?.astype(DType::Int32)?;
                                let top_p = dist.take(&top_idx, 0)?;
                                let p_sum = top_p.sum(None, Some(true))?.maximum(eps_1e30)?;
                                let norm_p = top_p.div(&p_sum)?;

                                let u_arr = u_all.slice(&[sparse_u_idx], &[sparse_u_idx + 1])?;
                                sparse_u_idx += 1;
                                let cdf = norm_p.cumsum(-1)?;
                                let gt_i32 = cdf.greater(&u_arr)?.astype(DType::Int32)?;
                                let any_gt = gt_i32.sum(None, Some(false))?.greater(zero_i32)?;
                                let raw_slot = gt_i32.argmax(0, Some(false))?;
                                let fallback_slot = norm_p.argmax(0, Some(false))?;
                                let slot =
                                    any_gt.where_(&raw_slot, &fallback_slot)?.reshape(&[1])?;
                                let chosen = top_idx.take(&slot, 0)?.astype(DType::Int32)?;
                                (
                                    chosen,
                                    None,
                                    Some((
                                        top_idx.reshape(&[1, k_width])?,
                                        norm_p.reshape(&[1, k_width])?,
                                    )),
                                )
                            } else {
                                let dist = crate::sampling::sampling_distribution(
                                    &row_logits,
                                    Some(*config),
                                )?
                                .astype(DType::Float32)?;
                                let id = crate::sampling::sample_dense_distribution_array(
                                    &dist, &mut **rng,
                                )?
                                .reshape(&[1])?;
                                (id, Some(dist), None)
                            }
                        }
                    };
                    if let Some(d) = dist {
                        lane_step_dists[j].push(d);
                    }
                    if let Some(sp) = sparse {
                        lane_step_sparse[j].push(sp);
                    }
                    if s < max_cap {
                        next_tok_parts.push(id_1d.clone());
                    }
                    lane_step_ids[j].push(id_1d);
                }
                if s < max_cap {
                    prev_toks = Some(if n_lanes == 1 {
                        next_tok_parts.swap_remove(0)
                    } else {
                        MxArray::concatenate_many(next_tok_parts.iter().collect(), Some(0))?
                    });
                }
            }
            if s == 2
                && max_cap >= 4
                && let Some(ref prev) = prev_toks
            {
                MxArray::flush_graph_barrier_with_context(
                    &[prev],
                    "hy_v4_flash dfly2 acorr async",
                )?;
            }
        }

        // Collapse per-lane sparse steps into GPU-resident DeviceSparseRows (`[cap, K]`)
        // and all draft ids across lanes into one flat `[total_drafts]` i32 array BEFORE
        // the single `stats::eval` so sparse distributions never bounce through CPU and
        // draft ids take one readback.
        let mut lane_device_sparse: Vec<Option<crate::engine::backend::DeviceSparseRows>> =
            Vec::with_capacity(n_lanes);
        for sparse_steps in lane_step_sparse {
            if sparse_steps.is_empty() {
                lane_device_sparse.push(None);
            } else if sparse_steps.len() == 1 {
                let (ids, probs) = sparse_steps
                    .into_iter()
                    .next()
                    .ok_or_else(|| bad("empty sparse step"))?;
                lane_device_sparse.push(Some(crate::engine::backend::DeviceSparseRows {
                    ids,
                    probs,
                    vocab_size,
                }));
            } else {
                let id_refs: Vec<&MxArray> = sparse_steps.iter().map(|(i, _)| i).collect();
                let prob_refs: Vec<&MxArray> = sparse_steps.iter().map(|(_, p)| p).collect();
                let ids = MxArray::concatenate_many(id_refs, Some(0))?;
                let probs = MxArray::concatenate_many(prob_refs, Some(0))?;
                lane_device_sparse.push(Some(crate::engine::backend::DeviceSparseRows {
                    ids,
                    probs,
                    vocab_size,
                }));
            }
        }
        let lane_id_counts: Vec<usize> = lane_step_ids.iter().map(Vec::len).collect();
        let flat_id_refs: Vec<&MxArray> = lane_step_ids.iter().flatten().collect();
        let all_ids_arr: Option<MxArray> = match flat_id_refs.len() {
            0 => None,
            1 => Some(flat_id_refs[0].clone()),
            _ => Some(MxArray::concatenate_many(flat_id_refs, Some(0))?),
        };

        // Single GPU sync across all slots & lanes.
        let mut eval_targets: Vec<&MxArray> = Vec::new();
        if let Some(ref all_ids) = all_ids_arr {
            eval_targets.push(all_ids);
        }
        for dists in &lane_step_dists {
            eval_targets.extend(dists.iter());
        }
        for sparse in lane_device_sparse.iter().flatten() {
            eval_targets.push(&sparse.ids);
            eval_targets.push(&sparse.probs);
        }
        if keep_trace {
            eval_targets.push(&h_3d);
            eval_targets.extend(trace_h_corr.iter());
            eval_targets.extend(trace_logits.iter());
        }
        if !eval_targets.is_empty() {
            stats::eval(&eval_targets, "hy_v4_flash dfly2 proposal")?;
        }

        let all_ids_host: Vec<i32> = match all_ids_arr {
            Some(arr) => {
                let raw = arr.to_int32()?;
                let slice = raw.as_ref();
                for &v in slice {
                    u32::try_from(v).map_err(|_| bad(format!("invalid draft token id {v}")))?;
                }
                slice.to_vec()
            }
            None => Vec::new(),
        };

        let mut out = Vec::with_capacity(n_lanes);
        let mut id_offset = 0usize;
        for ((count, dists), device_sparse) in lane_id_counts
            .into_iter()
            .zip(lane_step_dists)
            .zip(lane_device_sparse)
        {
            let draft_ids = all_ids_host[id_offset..id_offset + count].to_vec();
            id_offset += count;
            out.push(Dfly2LaneProposal {
                draft_ids,
                draft_dists: dists,
                draft_sparse_dists: Vec::new(),
                device_draft_sparse: device_sparse,
            });
        }

        let trace = keep_trace.then_some(Dfly2ForwardTrace {
            backbone_hidden: h_3d,
            corrected_hidden: trace_h_corr,
            slot_logits: trace_logits,
        });

        Ok((out, trace))
    }

    fn forward_layer(
        &self,
        layer: &Dfly2LayerWeights,
        layer_idx: usize,
        h_in: &MxArray,
        stacked_pos_arr: &MxArray,
        lanes: &[Dfly2LaneInput<'_>],
        active: &[usize],
    ) -> Result<MxArray> {
        let eps = self.weights.cfg.rms_norm_eps;
        let x_attn = rms_norm(h_in, &layer.input_layernorm, eps)?;
        let attn_out = self.forward_attn(
            &layer.self_attn,
            layer_idx,
            &x_attn,
            stacked_pos_arr,
            lanes,
            active,
        )?;
        let h_mid = h_in.add(&attn_out)?;

        let x_moe = rms_norm(&h_mid, &layer.post_attention_layernorm, eps)?;
        let moe_out = self.forward_moe(&layer.mlp, &x_moe)?;
        h_mid.add(&moe_out)
    }

    fn forward_attn(
        &self,
        attn: &Dfly2AttnWeights,
        layer_idx: usize,
        x: &MxArray,
        stacked_pos_arr: &MxArray,
        lanes: &[Dfly2LaneInput<'_>],
        active: &[usize],
    ) -> Result<MxArray> {
        let cfg = &self.weights.cfg;
        let m_i = x.shape_at(0)?;
        let n_lanes = active.len();
        let b_i = cfg.block_size as i64;
        let h_i = cfg.num_attention_heads as i64;
        let q_lora_i = cfg.q_lora_rank as i64;
        let qk_nope_i = cfg.qk_nope_head_dim as i64;
        let rd_i = cfg.qk_rope_head_dim as i64;
        let qk_i = cfg.head_dim_qk() as i64;
        let kv_lora_i = cfg.kv_lora_rank as i64;
        let kv_row_i = cfg.kv_row() as i64;
        let v_head_i = cfg.v_head_dim as i64;
        let eps = cfg.rms_norm_eps;
        let scale = cfg.attn_scale();

        let (fused_all, gate_lin) = match &attn.q_kv_gate {
            Some(fused) => {
                let all = dfly2_linear(x, fused)?;
                let total = all.shape_at(1)?;
                let gate = all.slice(&[0, q_lora_i + kv_row_i], &[m_i, total])?;
                (Some(all), Some(gate))
            }
            None => (None, None),
        };
        let (q_resid, blk_kv_all) = if let Some(all) = &fused_all
            && let Some((qr, kv0, _)) = try_mla_prep_q_kv(
                all,
                &attn.q_a_layernorm,
                &attn.kv_a_layernorm,
                stacked_pos_arr,
                &self.inv_freqs,
                q_lora_i,
                kv_lora_i,
                rd_i,
                eps,
                true,
                false,
            )? {
            (qr, kv0)
        } else {
            let (q_a_out, kv_raw) = match &fused_all {
                Some(all) => (
                    all.slice(&[0, 0], &[m_i, q_lora_i])?,
                    all.slice(&[0, q_lora_i], &[m_i, q_lora_i + kv_row_i])?,
                ),
                None => (
                    dfly2_linear(x, &attn.q_a_proj)?,
                    dfly2_linear(x, &attn.kv_a_proj_with_mqa)?,
                ),
            };
            let q_resid = rms_norm(&q_a_out, &attn.q_a_layernorm, eps)?;
            let c_d = rms_norm(
                &kv_raw.slice(&[0, 0], &[m_i, kv_lora_i])?,
                &attn.kv_a_layernorm,
                eps,
            )?;
            let k_pe_d = fast_rope_with_pos(
                &kv_raw.slice(&[0, kv_lora_i], &[m_i, kv_row_i])?,
                &self.inv_freqs,
                stacked_pos_arr,
            )?;
            let blk_kv_all = MxArray::concatenate(&c_d, &k_pe_d, -1)?.astype(DType::Float16)?;
            (q_resid, blk_kv_all)
        };

        let q_raw = dfly2_linear(&q_resid, &attn.q_b_proj)?.reshape(&[m_i, h_i, qk_i])?;
        let q_full = mla_q_absorb_rope(
            &q_raw,
            &attn.k_b,
            h_i,
            qk_nope_i,
            qk_i,
            stacked_pos_arr,
            &self.inv_freqs,
        )?;

        let mut o_parts = Vec::with_capacity(n_lanes);
        for (j, &orig_idx) in active.iter().enumerate() {
            let lo = (j as i64) * b_i;
            let hi = lo + b_i;
            let (q_b, blk_b) = if n_lanes == 1 {
                (q_full.clone(), blk_kv_all.clone())
            } else {
                (
                    q_full.slice(&[lo, 0, 0], &[hi, h_i, kv_row_i])?,
                    blk_kv_all.slice(&[lo, 0], &[hi, kv_row_i])?,
                )
            };
            let target_opt = match lanes[orig_idx].target_kv[layer_idx] {
                TargetLayerKv::Present { keys, topk } if topk.shape_at(1)? > 0 => {
                    Some((keys, topk))
                }
                _ => None,
            };
            let o_b = dfly2_mla_attention(
                &q_b,
                target_opt,
                &blk_b,
                kv_lora_i,
                &attn.learnable_sink_param,
                scale,
                cfg.causal_block,
            )?;
            o_parts.push(o_b);
        }
        let o_lat = if n_lanes == 1 {
            o_parts.swap_remove(0)
        } else {
            MxArray::concatenate_many(o_parts.iter().collect(), Some(0))?
        };

        let gate_lin = match gate_lin {
            Some(gl) => gl,
            None => dfly2_linear(x, &attn.linear_gate)?,
        };
        let gated = if (1..=32).contains(&m_i)
            && let Some((qw, scales, biases)) = attn.v_b.qmm_parts()
        {
            let of = if o_lat.dtype()? == DType::Float32 {
                o_lat.clone()
            } else {
                o_lat.astype(DType::Float32)?
            };
            let glf = if gate_lin.dtype()? == DType::Float32 {
                gate_lin.clone()
            } else {
                gate_lin.astype(DType::Float32)?
            };
            let biases_ptr = biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
            let mut h = std::ptr::null_mut();
            if (6..=32).contains(&m_i)
                && kv_lora_i >= 64
                && kv_lora_i % 64 == 0
                && crate::models::hy_v4_flash::moe::prefill_q8_grouped_nax_enabled()
            {
                // SAFETY: all handles are live arrays owned by this call.
                h = unsafe {
                    mlx_sys::mlx_hy4_q8_grouped_prefill_gated_hilo(
                        of.as_raw_ptr(),
                        qw.as_raw_ptr(),
                        scales.as_raw_ptr(),
                        biases_ptr,
                        glf.as_raw_ptr(),
                        false,
                    )
                };
            }
            if h.is_null() && kv_lora_i == 512 {
                // SAFETY: all handles are live arrays owned by this call.
                h = unsafe {
                    mlx_sys::mlx_hy4_q8_grouped_decode(
                        of.as_raw_ptr(),
                        qw.as_raw_ptr(),
                        scales.as_raw_ptr(),
                        biases_ptr,
                        glf.as_raw_ptr(),
                    )
                };
            }
            if !h.is_null() {
                MxArray::from_handle(h, "hy_v4_flash dfly2 q8_grouped_gated")?
            } else {
                let attn_v =
                    grouped_mm_t_mgh_out_for(&attn.v_b, &o_lat, h_i, false, RowKind::Decode)?
                        .reshape(&[m_i, h_i * v_head_i])?;
                Activations::sigmoid_mul_compiled(&gate_lin, &attn_v)?
            }
        } else {
            let attn_v = grouped_mm_t_mgh_out_for(&attn.v_b, &o_lat, h_i, false, RowKind::Decode)?
                .reshape(&[m_i, h_i * v_head_i])?;
            Activations::sigmoid_mul_compiled(&gate_lin, &attn_v)?
        };
        rms_norm(
            &dfly2_linear(&gated, &attn.o_proj)?,
            &attn.post_proj_norm,
            eps,
        )
    }

    fn forward_moe(&self, moe: &Dfly2MoeWeights, x: &MxArray) -> Result<MxArray> {
        let cfg = &self.weights.cfg;
        let eps = cfg.rms_norm_eps;
        let m_i = x.shape_at(0)?;
        let top_i = cfg.num_experts_per_tok as i64;

        let r_logits = router_logits(x, &moe.gate)?;
        let (topk_idx, topk_w) =
            match router_topk_gpu(&r_logits, Some(&moe.expert_bias), &self.moe_cfg)? {
                Some(pair) => pair,
                None => {
                    let scores = Activations::sigmoid(&r_logits)?;
                    let (ids_h, w_h) = route(&scores, Some(&moe.expert_bias_host), &self.moe_cfg)?;
                    (
                        MxArray::from_uint32(&ids_h, &[m_i, top_i])?,
                        MxArray::from_float32(&w_h, &[m_i, top_i])?,
                    )
                }
            };

        let (z, shared_gu) = match &moe.down_shared_gu {
            Some(fused) => {
                let lat_i = moe.routed_down.shape_at(0)?;
                let sff_i = moe.shared_gate.shape_at(0)?;
                let all = dfly2_linear(x, fused)?;
                let z = all.slice(&[0, 0], &[m_i, lat_i])?;
                let sgu = all.slice(&[0, lat_i], &[m_i, lat_i + 2 * sff_i])?;
                (z, Some(sgu))
            }
            None => (dfly2_linear(x, &moe.routed_down)?, None),
        };
        let routed_lat = match &moe.experts {
            Dfly2Experts::Affine4(a) => {
                let p = a.projs();
                if a.group_size() == 64
                    && a.bits() == 4
                    && m_i <= 32
                    && p[0].s.dtype()? == DType::BFloat16
                    && let Some(r) = affine4_routed_decode(
                        &z,
                        &topk_idx,
                        &topk_w,
                        &p[0].w,
                        &p[0].s,
                        &p[0].b,
                        &p[1].w,
                        &p[1].s,
                        &p[1].b,
                        &p[2].w,
                        &p[2].s,
                        &p[2].b,
                        cfg.swiglu_limit,
                    )?
                {
                    r
                } else {
                    affine4_routed_fallback(&z, &topk_idx, &topk_w, a, cfg.swiglu_limit)?
                }
            }
            Dfly2Experts::Nvfp4(nv) => {
                nvfp4_routed_fallback(&z, &topk_idx, &topk_w, nv, cfg.swiglu_limit)?
            }
            Dfly2Experts::SymQ8(q8) => {
                symq8_routed_fallback(&z, &topk_idx, &topk_w, q8, cfg.swiglu_limit)?
            }
            #[cfg(feature = "test-hooks")]
            Dfly2Experts::Bf16 { gate_up, down } => {
                if m_i <= 32
                    && let Some(r) = crate::models::hy_v4_flash::ops::try_bf16_routed_decode(
                        &z,
                        &topk_idx,
                        &topk_w,
                        gate_up,
                        None,
                        down,
                        cfg.swiglu_limit,
                    )?
                {
                    r
                } else {
                    bf16_routed_fallback(&z, &topk_idx, &topk_w, gate_up, down, cfg.swiglu_limit)?
                }
            }
        };

        let combined = if let Some(ref sgu) = shared_gu
            && let Some(f) = try_q8_dual_down_add(
                &routed_lat,
                sgu,
                &moe.routed_up,
                &moe.shared_down,
                0.0,
                true,
            )? {
            f
        } else {
            let routed_out = dfly2_linear(&routed_lat, &moe.routed_up)?;
            // Shared expert (unclamped SwiGLU).
            let shared_out = match shared_gu {
                Some(sgu) => {
                    let sff_i = sgu.shape_at(1)? / 2;
                    let sh_g = sgu.slice(&[0, 0], &[m_i, sff_i])?;
                    let sh_u = sgu.slice(&[0, sff_i], &[m_i, 2 * sff_i])?;
                    dfly2_linear(
                        &Activations::swiglu_compiled(&sh_g, &sh_u)?,
                        &moe.shared_down,
                    )?
                }
                None => {
                    let sh_g = dfly2_linear(x, &moe.shared_gate)?;
                    let sh_u = dfly2_linear(x, &moe.shared_up)?;
                    dfly2_linear(
                        &Activations::swiglu_compiled(&sh_g, &sh_u)?,
                        &moe.shared_down,
                    )?
                }
            };
            routed_out.add(&shared_out)?
        };

        rms_norm(&combined, &moe.combine_output_norm, eps)
    }

    /// Fully fused BF16 CUDA fast path for `1 <= N <= 8`, `N * B <= 32` (`D_v=512, D_qk=576`).
    /// Keeps all intermediate activations in BF16 with FP32 kernel accumulation and a single
    /// GPU sync across the entire 3-layer backbone + all sequential correction slots.
    #[allow(clippy::too_many_arguments)]
    fn run_active_chunk_cuda(
        &self,
        token_embd: &Dense,
        target_output: &Dense,
        lanes: &mut [Dfly2LaneInput<'_>],
        active: &[usize],
        max_possible: usize,
        keep_trace: bool,
    ) -> Result<(Vec<Dfly2LaneProposal>, Option<Dfly2ForwardTrace>)> {
        let cuda_cache = self
            .cuda_cache
            .as_ref()
            .ok_or_else(|| bad("missing Dfly2CudaCache"))?;
        let cfg = &self.weights.cfg;
        let w = &self.weights;
        let n_lanes = active.len();
        let n_i = n_lanes as i64;
        let b_sz = cfg.block_size;
        let b_i = b_sz as i64;
        let m_i = n_i * b_i;
        let d_i = cfg.hidden_size as i64;
        let h_i = cfg.num_attention_heads as i64;
        let q_lora_i = cfg.q_lora_rank as i64;
        let kv_row_i = cfg.kv_row() as i64;
        let qk_nope_i = cfg.qk_nope_head_dim as i64;
        let qk_i = cfg.head_dim_qk() as i64;
        let v_head_i = cfg.v_head_dim as i64;
        let hc_inter_i = cfg.hidden_correction_intermediate_size as i64;
        let q_lora_i32 = cfg.q_lora_rank as i32;
        let kv_lora_i32 = cfg.kv_lora_rank as i32;
        let rd_i32 = cfg.qk_rope_head_dim as i32;
        let eps = cfg.rms_norm_eps;
        let scale = cfg.attn_scale();

        let caps: Vec<usize> = active
            .iter()
            .map(|&idx| lanes[idx].max_drafts.min(max_possible))
            .collect();
        let max_cap = caps.iter().copied().max().unwrap_or(0);
        let anchors: Vec<u32> = active.iter().map(|&idx| lanes[idx].anchor).collect();
        let lane_positions: Vec<u64> = active.iter().map(|&idx| lanes[idx].rope_pos).collect();

        // 1. Stacked [N * B] token embeddings -> BF16 [N*B, D] and i64 RoPE positions.
        let mut stacked_ids = Vec::with_capacity(n_lanes * b_sz);
        let mut stacked_pos_i64_v = Vec::with_capacity(n_lanes * b_sz);
        for (&anchor, &pos) in anchors.iter().zip(&lane_positions) {
            stacked_ids.push(anchor);
            stacked_pos_i64_v.push(pos as i64);
            for off in 1..b_sz {
                stacked_ids.push(cfg.mask_token_id);
                stacked_pos_i64_v.push((pos + off as u64) as i64);
            }
        }
        let stacked_ids_arr = MxArray::from_uint32(&stacked_ids, &[m_i])?;
        let stacked_pos_i64 = MxArray::from_int64(&stacked_pos_i64_v, &[m_i])?;
        let emb_all = ensure_bf16(&token_embd.rows(&stacked_ids_arr)?)?; // [N*B, D] BF16
        let emb_3d = emb_all.reshape(&[n_i, b_i, d_i])?;
        let anchor_emb = emb_3d
            .slice(&[0, 0, 0], &[n_i, 1, d_i])?
            .reshape(&[n_i, d_i])?; // [N, D] BF16

        // 2. Slot-0 mtp_fusion (only for lanes with cache_len >= 1; EMBED FIRST, HIDDEN SECOND).
        let fused_lanes: Vec<usize> = (0..n_lanes)
            .filter(|&j| lanes[active[j]].cache_len >= 1)
            .collect();
        let mut h_flat = if fused_lanes.is_empty() {
            emb_all
        } else {
            let fuse_k = fused_lanes.len();
            let e_sub = if fuse_k == n_lanes {
                anchor_emb.clone()
            } else {
                let parts: Vec<MxArray> = fused_lanes
                    .iter()
                    .map(|&j| anchor_emb.slice(&[j as i64, 0], &[j as i64 + 1, d_i]))
                    .collect::<Result<_>>()?;
                MxArray::concatenate_many(parts.iter().collect(), Some(0))?
            };
            let h_prev_parts: Vec<MxArray> = fused_lanes
                .iter()
                .map(|&j| {
                    let hp = lanes[active[j]]
                        .h_prev
                        .ok_or_else(|| bad("missing h_prev"))?;
                    ensure_bf16(hp)?.reshape(&[1, d_i])
                })
                .collect::<Result<_>>()?;
            let h_prev_sub = if fuse_k == 1 {
                h_prev_parts[0].clone()
            } else {
                MxArray::concatenate_many(h_prev_parts.iter().collect(), Some(0))?
            };
            // EMBED FIRST, HIDDEN SECOND!
            let eh_cat = hy4::mtp_eh_norm_concat(
                &e_sub,
                &h_prev_sub,
                &w.mtp_fusion.enorm,
                &w.mtp_fusion.hnorm,
                eps,
            )?
            .ok_or_else(|| bad("hy4::mtp_eh_norm_concat CUDA kernel declined mtp_fusion"))?;
            let f = cuda_dfly2_linear(&eh_cat, &w.mtp_fusion.eh_proj)?; // [fuse_k, D] BF16
            // Raw elementwise multiply by F32 mtp_fusion.gate (NO sigmoid/tanh!).
            let delta = f
                .astype(DType::Float32)?
                .mul(&w.mtp_fusion.gate.reshape(&[1, d_i])?)?
                .astype(DType::BFloat16)?;

            let slot0_new = if fuse_k == n_lanes {
                anchor_emb.add(&delta)?.reshape(&[n_i, 1, d_i])?
            } else {
                let mut rows = Vec::with_capacity(n_lanes);
                let mut f_cursor = 0i64;
                for j in 0..n_lanes {
                    let base_row = anchor_emb.slice(&[j as i64, 0], &[j as i64 + 1, d_i])?;
                    if lanes[active[j]].cache_len >= 1 {
                        let d_row = delta.slice(&[f_cursor, 0], &[f_cursor + 1, d_i])?;
                        f_cursor += 1;
                        rows.push(base_row.add(&d_row)?);
                    } else {
                        rows.push(base_row);
                    }
                }
                MxArray::concatenate_many(rows.iter().collect(), Some(0))?
                    .reshape(&[n_i, 1, d_i])?
            };
            let rest = emb_3d.slice(&[0, 1, 0], &[n_i, b_i, d_i])?;
            MxArray::concatenate(&slot0_new, &rest, 1)?.reshape(&[m_i, d_i])?
        };

        // 3 & 4. Backbone layers (Gated MLA + NVFP4 LatentMoE) + fused final `model.norm`.
        let mut x_normed = cuda_rmsnorm_bf16(&h_flat, &w.layers[0].input_layernorm, eps)?;
        for (layer_idx, layer) in w.layers.iter().enumerate() {
            let next_norm_w = if layer_idx + 1 < w.layers.len() {
                &w.layers[layer_idx + 1].input_layernorm
            } else {
                &w.model_norm
            };
            let (h_next, next_normed) = self.forward_layer_cuda(
                cuda_cache,
                layer,
                layer_idx,
                &h_flat,
                &x_normed,
                next_norm_w,
                &stacked_pos_i64,
                lanes,
                active,
            )?;
            h_flat = h_next;
            x_normed = next_normed;
        }
        let h_3d = x_normed.reshape(&[n_i, b_i, d_i])?; // [N, B, D] BF16
        let trace_h_3d = keep_trace
            .then(|| h_3d.astype(DType::Float32))
            .transpose()?;

        // 5. Slot-0 `block_kv[0]` (NOT sampled). HIDDEN FIRST, EMBED SECOND!
        let hc = &w.hidden_correction;
        let ac = &hc.attention;
        let acorr_src = cfg.attentive_correction_source_layer;
        let lm_head = self.draft_head.as_ref().unwrap_or(target_output);

        let h_0 = h_3d
            .slice(&[0, 0, 0], &[n_i, 1, d_i])?
            .reshape(&[n_i, d_i])?;
        let z_0 = hy4::mtp_eh_norm_concat(&h_0, &anchor_emb, &hc.hidden_norm, &hc.embed_norm, eps)?
            .ok_or_else(|| bad("hy4::mtp_eh_norm_concat CUDA kernel declined slot-0 z_0"))?;
        let kv_in_0 = cuda_dfly2_linear(&z_0, &ac.kv_in)?;
        let pos_0_v: Vec<i64> = lane_positions.iter().map(|&p| p as i64).collect();
        let pos_0_i64 = MxArray::from_int64(&pos_0_v, &[n_i])?;
        let (_, blk_kv_0) = hy4::dfly2_mla_prep_q_kv(
            &kv_in_0,
            None,
            &ac.kv_a_layernorm,
            &cuda_cache.inv_freq,
            &pos_0_i64,
            0,
            kv_lora_i32,
            rd_i32,
            eps,
        )?
        .ok_or_else(|| bad("hy4::dfly2_mla_prep_q_kv CUDA kernel declined slot-0 kv_in"))?;
        let mut block_kv_slots: Vec<MxArray> = Vec::with_capacity(max_cap + 1);
        block_kv_slots.push(blk_kv_0.reshape(&[n_i, 1, kv_row_i])?);

        // Pre-classify L41 target KV across active lanes ONCE before the sequential slot loop.
        let shared_acorr_ctx = if max_cap > 0 {
            build_batched_target_kv(lanes, active, acorr_src, true)?
        } else {
            SharedAcorrCtx::AllEmpty
        };

        let mut prev_toks: Option<MxArray> = None;
        let all_greedy = active
            .iter()
            .all(|&idx| matches!(lanes[idx].sampling, Dfly2LaneSampling::Greedy));

        let lm_vocab = lm_head.shape_at(0)?;
        let mut sparse_u_vals: Vec<f32> = Vec::new();
        if !all_greedy && max_cap > 0 {
            for s in 1..=max_cap {
                for (&orig_idx, &cap) in active.iter().zip(&caps) {
                    if s <= cap
                        && let Dfly2LaneSampling::Stochastic {
                            config,
                            rng,
                            sparse_top_k,
                        } = &mut lanes[orig_idx].sampling
                        && !crate::sampling::is_greedy_temperature(
                            config.temperature.unwrap_or(1.0),
                        )
                        && let Some(top_k) = *sparse_top_k
                        && (1..=64).contains(&top_k)
                        && (top_k as i64) < lm_vocab
                    {
                        sparse_u_vals.push(rand::RngExt::random::<f32>(&mut **rng));
                    }
                }
            }
        }
        let sparse_consts: Option<(MxArray, MxArray, MxArray)> = if sparse_u_vals.is_empty() {
            None
        } else {
            Some((
                MxArray::scalar_float(1e-30)?,
                MxArray::scalar_int(0)?,
                MxArray::from_float32(&sparse_u_vals, &[sparse_u_vals.len() as i64])?,
            ))
        };
        let mut sparse_u_idx: i64 = 0;
        let mut pad_tok_zero: Option<MxArray> = None;

        let mut lane_step_ids: Vec<Vec<MxArray>> =
            caps.iter().map(|&c| Vec::with_capacity(c)).collect();
        let mut lane_step_dists: Vec<Vec<MxArray>> = (0..n_lanes).map(|_| Vec::new()).collect();
        let mut lane_step_sparse: Vec<Vec<(MxArray, MxArray)>> =
            (0..n_lanes).map(|_| Vec::new()).collect();
        let mut vocab_size: usize = 0;
        let mut trace_h_corr: Vec<MxArray> = Vec::new();
        let mut trace_logits: Vec<MxArray> = Vec::new();

        // 6. Sequential `hidden_correction` + `AttentiveCorrection` + draft LM head (`s = 1..=max_cap`).
        for s in 1..=max_cap {
            let s_i = s as i64;
            let h_s = h_3d
                .slice(&[0, s_i, 0], &[n_i, s_i + 1, d_i])?
                .reshape(&[n_i, d_i])?;
            let e_prev = if s == 1 {
                anchor_emb.clone()
            } else {
                let prev = prev_toks
                    .as_ref()
                    .ok_or_else(|| bad("missing prev_toks for s > 1"))?;
                ensure_bf16(&token_embd.rows(prev)?)?
            };
            // HIDDEN FIRST, EMBED SECOND!
            let z_s = hy4::mtp_eh_norm_concat(&h_s, &e_prev, &hc.hidden_norm, &hc.embed_norm, eps)?
                .ok_or_else(|| bad("hy4::mtp_eh_norm_concat CUDA kernel declined z_s"))?;
            let pos_s_v: Vec<i64> = lane_positions
                .iter()
                .map(|&p| (p + s as u64) as i64)
                .collect();
            let pos_s_i64 = MxArray::from_int64(&pos_s_v, &[n_i])?;

            // Fused 5-way projection on z_s: [q_in ; kv_in ; gate_proj ; up_proj ; block_gate].
            let (qr_ac, blk_kv_s, hc_g, hc_u, gate_lin) = if let Some(z_fused) = &hc.z_proj {
                let z_all = cuda_dfly2_linear(&z_s, z_fused)?;
                let g_off = q_lora_i + kv_row_i;
                let u_off = g_off + hc_inter_i;
                let bg_off = u_off + hc_inter_i;
                let hc_g = z_all.slice(&[0, g_off], &[n_i, u_off])?;
                let hc_u = z_all.slice(&[0, u_off], &[n_i, bg_off])?;
                let gate_lin = z_all.slice(&[0, bg_off], &[n_i, bg_off + h_i])?;
                let (qr_ac, blk_kv_s) = hy4::dfly2_mla_prep_q_kv(
                    &z_all,
                    Some(&ac.q_a_layernorm),
                    &ac.kv_a_layernorm,
                    &cuda_cache.inv_freq,
                    &pos_s_i64,
                    q_lora_i32,
                    kv_lora_i32,
                    rd_i32,
                    eps,
                )?
                .ok_or_else(|| bad("hy4::dfly2_mla_prep_q_kv CUDA kernel declined z_all"))?;
                (qr_ac, blk_kv_s, hc_g, hc_u, gate_lin)
            } else {
                let q_in_out = cuda_dfly2_linear(&z_s, &ac.q_in)?;
                let kv_in_out = cuda_dfly2_linear(&z_s, &ac.kv_in)?;
                let q_kv = MxArray::concatenate(&q_in_out, &kv_in_out, -1)?;
                let (qr_ac, blk_kv_s) = hy4::dfly2_mla_prep_q_kv(
                    &q_kv,
                    Some(&ac.q_a_layernorm),
                    &ac.kv_a_layernorm,
                    &cuda_cache.inv_freq,
                    &pos_s_i64,
                    q_lora_i32,
                    kv_lora_i32,
                    rd_i32,
                    eps,
                )?
                .ok_or_else(|| {
                    bad("hy4::dfly2_mla_prep_q_kv CUDA kernel declined unfused acorr")
                })?;
                let hc_g = cuda_dfly2_linear(&z_s, &hc.gate_proj)?;
                let hc_u = cuda_dfly2_linear(&z_s, &hc.up_proj)?;
                let gate_lin = cuda_dfly2_linear(&z_s, &ac.block_gate)?;
                (qr_ac, blk_kv_s, hc_g, hc_u, gate_lin)
            };

            block_kv_slots.push(blk_kv_s.reshape(&[n_i, 1, kv_row_i])?);
            let block_kv_cur = MxArray::concatenate_many(block_kv_slots.iter().collect(), Some(1))?; // [N, s+1, 576] f16

            // SwiGLU branch (unclamped!).
            let delta_mlp =
                cuda_dfly2_linear(&Activations::swiglu_compiled(&hc_g, &hc_u)?, &hc.down_proj)?;

            // AttentiveCorrection query [N, 32, 576] BF16.
            let q_ac_raw = cuda_dfly2_linear(&qr_ac, &ac.q_b_proj)?.reshape(&[n_i, h_i, qk_i])?;
            let q_ac_nope = q_ac_raw.slice(&[0, 0, 0], &[n_i, h_i, qk_nope_i])?;
            let q_ac_abs = cuda_grouped_q8(
                &q_ac_nope,
                &ac.k_b,
                None,
                cfg.num_attention_heads,
                cfg.qk_nope_head_dim,
                cfg.kv_lora_rank,
            )?;
            let query = hy4::rope_norm_q_pos(
                &q_ac_abs,
                &q_ac_raw,
                &cuda_cache.inv_freq,
                &pos_s_i64,
                cfg.qk_nope_head_dim as i32,
            )?
            .ok_or_else(|| bad("hy4::rope_norm_q_pos CUDA kernel declined acorr query"))?;

            // Kernel 3: fused L41 context + causal gated block attention -> [N, 32, 512] BF16.
            let gate_bias_s = &cuda_cache.acorr_gate_bias[s - 1];
            let rel_bias_s = &cuda_cache.acorr_rel_bias[s - 1];
            let s_len_i32 = (s + 1) as i32;
            let read = match &shared_acorr_ctx {
                SharedAcorrCtx::AllEmpty => call_dfly2_acorr_attend_cuda(
                    &query,
                    None,
                    &block_kv_cur,
                    &gate_lin,
                    gate_bias_s,
                    rel_bias_s,
                    &ac.learnable_sink_param,
                    &ac.block_sink,
                    n_lanes as i32,
                    s_len_i32,
                    scale,
                )?,
                SharedAcorrCtx::Shared { keys, idx } => call_dfly2_acorr_attend_cuda(
                    &query,
                    Some((*keys, idx)),
                    &block_kv_cur,
                    &gate_lin,
                    gate_bias_s,
                    rel_bias_s,
                    &ac.learnable_sink_param,
                    &ac.block_sink,
                    n_lanes as i32,
                    s_len_i32,
                    scale,
                )?,
                SharedAcorrCtx::PerLane => {
                    let mut parts = Vec::with_capacity(n_lanes);
                    for (j, &orig_idx) in active.iter().enumerate() {
                        let j_i = j as i64;
                        let q_j = query.slice(&[j_i, 0, 0], &[j_i + 1, h_i, kv_row_i])?;
                        let blk_j =
                            block_kv_cur.slice(&[j_i, 0, 0], &[j_i + 1, s_i + 1, kv_row_i])?;
                        let gl_j = gate_lin.slice(&[j_i, 0], &[j_i + 1, h_i])?;
                        let lane = &lanes[orig_idx];
                        let (target_opt, _idx_hold) = match lane.target_kv[acorr_src] {
                            TargetLayerKv::Present { keys, topk }
                                if lane.cache_len > 0 && topk.shape_at(1)? > 0 =>
                            {
                                let row = topk_last_row(topk)?;
                                let row_i32 = if row.dtype()? == DType::Int32 {
                                    row
                                } else {
                                    row.astype(DType::Int32)?
                                };
                                (Some(keys), Some(row_i32))
                            }
                            _ => (None, None),
                        };
                        let pair = target_opt.zip(_idx_hold.as_ref());
                        parts.push(call_dfly2_acorr_attend_cuda(
                            &q_j,
                            pair,
                            &blk_j,
                            &gl_j,
                            gate_bias_s,
                            rel_bias_s,
                            &ac.learnable_sink_param,
                            &ac.block_sink,
                            1,
                            s_len_i32,
                            scale,
                        )?);
                    }
                    MxArray::concatenate_many(parts.iter().collect(), Some(0))?
                }
            };

            let attn_v = cuda_grouped_q8(
                &read,
                &ac.v_b,
                None,
                cfg.num_attention_heads,
                cfg.kv_lora_rank,
                cfg.v_head_dim,
            )?
            .reshape(&[n_i, h_i * v_head_i])?;
            let delta_attn = cuda_dfly2_linear(&attn_v, &ac.o_proj)?;
            let h_corr = h_s.add(&delta_mlp)?.add(&delta_attn)?; // [N, D] BF16

            if all_greedy && !keep_trace {
                let argmax_all = match cuda_dfly2_lm_head_greedy_argmax(&h_corr, lm_head)? {
                    Some(ids) => ids,
                    None => {
                        let logits = cuda_dfly2_lm_head_f32(&h_corr, lm_head)?;
                        logits.argmax(-1, None)?.astype(DType::Int32)?
                    }
                };
                for (j, &cap) in caps.iter().enumerate() {
                    if s <= cap {
                        let id_1d = if n_lanes == 1 {
                            argmax_all.reshape(&[1])?
                        } else {
                            argmax_all.slice(&[j as i64], &[j as i64 + 1])?
                        };
                        lane_step_ids[j].push(id_1d);
                    }
                }
                if s < max_cap {
                    prev_toks = Some(argmax_all);
                }
            } else {
                let logits = cuda_dfly2_lm_head_f32(&h_corr, lm_head)?; // [N, vocab] F32
                if keep_trace {
                    trace_h_corr.push(h_corr.astype(DType::Float32)?);
                    trace_logits.push(logits.clone());
                }
                if all_greedy {
                    let argmax_all = logits.argmax(-1, None)?.astype(DType::Int32)?;
                    for (j, &cap) in caps.iter().enumerate() {
                        if s <= cap {
                            let id_1d = if n_lanes == 1 {
                                argmax_all.reshape(&[1])?
                            } else {
                                argmax_all.slice(&[j as i64], &[j as i64 + 1])?
                            };
                            lane_step_ids[j].push(id_1d);
                        }
                    }
                    if s < max_cap {
                        prev_toks = Some(argmax_all);
                    }
                } else {
                    let vocab = logits.shape_at(1)?;
                    vocab_size = vocab as usize;
                    let mut next_tok_parts: Vec<MxArray> = Vec::with_capacity(n_lanes);
                    for (j, (&orig_idx, &cap)) in active.iter().zip(&caps).enumerate() {
                        if s > cap {
                            if s < max_cap {
                                let zero = match &pad_tok_zero {
                                    Some(z) => z.clone(),
                                    None => pad_tok_zero
                                        .insert(MxArray::from_int32(&[0], &[1])?)
                                        .clone(),
                                };
                                next_tok_parts.push(zero);
                            }
                            continue;
                        }
                        let row_logits = if n_lanes == 1 {
                            logits.reshape(&[-1])?
                        } else {
                            logits
                                .slice(&[j as i64, 0], &[j as i64 + 1, vocab])?
                                .reshape(&[-1])?
                        };
                        let (id_1d, dist, sparse) = match &mut lanes[orig_idx].sampling {
                            Dfly2LaneSampling::Greedy => (
                                row_logits
                                    .argmax(-1, None)?
                                    .astype(DType::Int32)?
                                    .reshape(&[1])?,
                                None,
                                None,
                            ),
                            Dfly2LaneSampling::Stochastic {
                                config,
                                rng,
                                sparse_top_k,
                            } => {
                                let greedy = crate::sampling::is_greedy_temperature(
                                    config.temperature.unwrap_or(1.0),
                                );
                                if greedy {
                                    (
                                        row_logits
                                            .argmax(-1, None)?
                                            .astype(DType::Int32)?
                                            .reshape(&[1])?,
                                        None,
                                        None,
                                    )
                                } else if let Some(top_k) = *sparse_top_k
                                    && (1..=64).contains(&top_k)
                                    && (top_k as i64) < vocab
                                {
                                    let (eps_1e30, zero_i32, u_all) = sparse_consts
                                        .as_ref()
                                        .ok_or_else(|| bad("missing pre-drawn sparse uniforms"))?;
                                    let k_width = top_k as i64;
                                    let dist = crate::sampling::sampling_distribution(
                                        &row_logits,
                                        Some(*config),
                                    )?
                                    .astype(DType::Float32)?;
                                    let neg_dist = dist.negative()?;
                                    let sorted_idx =
                                        neg_dist.argpartition((top_k - 1) as i32, Some(-1))?;
                                    let top_idx =
                                        sorted_idx.slice(&[0], &[k_width])?.astype(DType::Int32)?;
                                    let top_p = dist.take(&top_idx, 0)?;
                                    let p_sum = top_p.sum(None, Some(true))?.maximum(eps_1e30)?;
                                    let norm_p = top_p.div(&p_sum)?;

                                    let u_arr =
                                        u_all.slice(&[sparse_u_idx], &[sparse_u_idx + 1])?;
                                    sparse_u_idx += 1;
                                    let cdf = norm_p.cumsum(-1)?;
                                    let gt_i32 = cdf.greater(&u_arr)?.astype(DType::Int32)?;
                                    let any_gt =
                                        gt_i32.sum(None, Some(false))?.greater(zero_i32)?;
                                    let raw_slot = gt_i32.argmax(0, Some(false))?;
                                    let fallback_slot = norm_p.argmax(0, Some(false))?;
                                    let slot =
                                        any_gt.where_(&raw_slot, &fallback_slot)?.reshape(&[1])?;
                                    let chosen = top_idx.take(&slot, 0)?.astype(DType::Int32)?;
                                    (
                                        chosen,
                                        None,
                                        Some((
                                            top_idx.reshape(&[1, k_width])?,
                                            norm_p.reshape(&[1, k_width])?,
                                        )),
                                    )
                                } else {
                                    let dist = crate::sampling::sampling_distribution(
                                        &row_logits,
                                        Some(*config),
                                    )?
                                    .astype(DType::Float32)?;
                                    let id = crate::sampling::sample_dense_distribution_array(
                                        &dist, &mut **rng,
                                    )?
                                    .reshape(&[1])?;
                                    (id, Some(dist), None)
                                }
                            }
                        };
                        if let Some(d) = dist {
                            lane_step_dists[j].push(d);
                        }
                        if let Some(sp) = sparse {
                            lane_step_sparse[j].push(sp);
                        }
                        if s < max_cap {
                            next_tok_parts.push(id_1d.clone());
                        }
                        lane_step_ids[j].push(id_1d);
                    }
                    if s < max_cap {
                        prev_toks = Some(if n_lanes == 1 {
                            next_tok_parts.swap_remove(0)
                        } else {
                            MxArray::concatenate_many(next_tok_parts.iter().collect(), Some(0))?
                        });
                    }
                }
            }
        }

        // Collapse per-lane sparse steps into GPU-resident DeviceSparseRows and all draft ids
        // into one flat `[total_drafts]` i32 array BEFORE the single GPU sync.
        let mut lane_device_sparse: Vec<Option<crate::engine::backend::DeviceSparseRows>> =
            Vec::with_capacity(n_lanes);
        for sparse_steps in lane_step_sparse {
            if sparse_steps.is_empty() {
                lane_device_sparse.push(None);
            } else if sparse_steps.len() == 1 {
                let (ids, probs) = sparse_steps
                    .into_iter()
                    .next()
                    .ok_or_else(|| bad("empty sparse step"))?;
                lane_device_sparse.push(Some(crate::engine::backend::DeviceSparseRows {
                    ids,
                    probs,
                    vocab_size,
                }));
            } else {
                let id_refs: Vec<&MxArray> = sparse_steps.iter().map(|(i, _)| i).collect();
                let prob_refs: Vec<&MxArray> = sparse_steps.iter().map(|(_, p)| p).collect();
                let ids = MxArray::concatenate_many(id_refs, Some(0))?;
                let probs = MxArray::concatenate_many(prob_refs, Some(0))?;
                lane_device_sparse.push(Some(crate::engine::backend::DeviceSparseRows {
                    ids,
                    probs,
                    vocab_size,
                }));
            }
        }
        let lane_id_counts: Vec<usize> = lane_step_ids.iter().map(Vec::len).collect();
        let flat_id_refs: Vec<&MxArray> = lane_step_ids.iter().flatten().collect();
        let all_ids_arr: Option<MxArray> = match flat_id_refs.len() {
            0 => None,
            1 => Some(flat_id_refs[0].clone()),
            _ => Some(MxArray::concatenate_many(flat_id_refs, Some(0))?),
        };

        // 7. Single GPU sync across the entire backbone + all sequential slots.
        let mut eval_targets: Vec<&MxArray> = Vec::new();
        if let Some(ref all_ids) = all_ids_arr {
            eval_targets.push(all_ids);
        }
        for dists in &lane_step_dists {
            eval_targets.extend(dists.iter());
        }
        for sparse in lane_device_sparse.iter().flatten() {
            eval_targets.push(&sparse.ids);
            eval_targets.push(&sparse.probs);
        }
        if let Some(ref th3d) = trace_h_3d {
            eval_targets.push(th3d);
            eval_targets.extend(trace_h_corr.iter());
            eval_targets.extend(trace_logits.iter());
        }
        if !eval_targets.is_empty() {
            stats::eval(&eval_targets, "hy_v4_flash dfly2 cuda proposal")?;
        }

        let all_ids_host: Vec<i32> = match all_ids_arr {
            Some(arr) => {
                let raw = arr.to_int32()?;
                let slice = raw.as_ref();
                for &v in slice {
                    u32::try_from(v).map_err(|_| bad(format!("invalid draft token id {v}")))?;
                }
                slice.to_vec()
            }
            None => Vec::new(),
        };

        let mut out = Vec::with_capacity(n_lanes);
        let mut id_offset = 0usize;
        for ((count, dists), device_sparse) in lane_id_counts
            .into_iter()
            .zip(lane_step_dists)
            .zip(lane_device_sparse)
        {
            let draft_ids = all_ids_host[id_offset..id_offset + count].to_vec();
            id_offset += count;
            out.push(Dfly2LaneProposal {
                draft_ids,
                draft_dists: dists,
                draft_sparse_dists: Vec::new(),
                device_draft_sparse: device_sparse,
            });
        }

        let trace = trace_h_3d.map(|backbone_hidden| Dfly2ForwardTrace {
            backbone_hidden,
            corrected_hidden: trace_h_corr,
            slot_logits: trace_logits,
        });

        Ok((out, trace))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_cuda(
        &self,
        cuda_cache: &Dfly2CudaCache,
        layer: &Dfly2LayerWeights,
        layer_idx: usize,
        h_in: &MxArray,
        x_attn: &MxArray,
        next_norm_w: &MxArray,
        stacked_pos_i64: &MxArray,
        lanes: &[Dfly2LaneInput<'_>],
        active: &[usize],
    ) -> Result<(MxArray, MxArray)> {
        let cfg = &self.weights.cfg;
        let attn = &layer.self_attn;
        let moe = &layer.mlp;
        let m_i = x_attn.shape_at(0)?;
        let n_lanes = active.len();
        let b_i = cfg.block_size as i64;
        let h_i = cfg.num_attention_heads as i64;
        let q_lora_i = cfg.q_lora_rank as i64;
        let kv_row_i = cfg.kv_row() as i64;
        let qk_nope_i = cfg.qk_nope_head_dim as i64;
        let qk_i = cfg.head_dim_qk() as i64;
        let v_head_i = cfg.v_head_dim as i64;
        let eps = cfg.rms_norm_eps;
        let scale = cfg.attn_scale();

        // Attention Q/KV/gate projection + Kernel 1 (fused q_a_norm + kv_a_norm + RoPE).
        let (q_resid, blk_kv_all, gate_lin) = if let Some(fused) = &attn.q_kv_gate {
            let all = cuda_dfly2_linear(x_attn, fused)?;
            let total = all.shape_at(1)?;
            let gate = all.slice(&[0, q_lora_i + kv_row_i], &[m_i, total])?;
            let (qr, blk_kv) = hy4::dfly2_mla_prep_q_kv(
                &all,
                Some(&attn.q_a_layernorm),
                &attn.kv_a_layernorm,
                &cuda_cache.inv_freq,
                stacked_pos_i64,
                cfg.q_lora_rank as i32,
                cfg.kv_lora_rank as i32,
                cfg.qk_rope_head_dim as i32,
                eps,
            )?
            .ok_or_else(|| bad("hy4::dfly2_mla_prep_q_kv CUDA kernel declined q_kv_gate"))?;
            (qr, blk_kv, gate)
        } else {
            let q_a_out = cuda_dfly2_linear(x_attn, &attn.q_a_proj)?;
            let kv_a_out = cuda_dfly2_linear(x_attn, &attn.kv_a_proj_with_mqa)?;
            let q_kv = MxArray::concatenate(&q_a_out, &kv_a_out, -1)?;
            let (qr, blk_kv) = hy4::dfly2_mla_prep_q_kv(
                &q_kv,
                Some(&attn.q_a_layernorm),
                &attn.kv_a_layernorm,
                &cuda_cache.inv_freq,
                stacked_pos_i64,
                cfg.q_lora_rank as i32,
                cfg.kv_lora_rank as i32,
                cfg.qk_rope_head_dim as i32,
                eps,
            )?
            .ok_or_else(|| bad("hy4::dfly2_mla_prep_q_kv CUDA kernel declined unfused q_kv"))?;
            let gate = cuda_dfly2_linear(x_attn, &attn.linear_gate)?;
            (qr, blk_kv, gate)
        };

        let q_raw = cuda_dfly2_linear(&q_resid, &attn.q_b_proj)?.reshape(&[m_i, h_i, qk_i])?;
        let q_nope = q_raw.slice(&[0, 0, 0], &[m_i, h_i, qk_nope_i])?;
        let q_abs = cuda_grouped_q8(
            &q_nope,
            &attn.k_b,
            None,
            cfg.num_attention_heads,
            cfg.qk_nope_head_dim,
            cfg.kv_lora_rank,
        )?;
        let q_full = hy4::rope_norm_q_pos(
            &q_abs,
            &q_raw,
            &cuda_cache.inv_freq,
            stacked_pos_i64,
            cfg.qk_nope_head_dim as i32,
        )?
        .ok_or_else(|| bad("hy4::rope_norm_q_pos CUDA kernel declined backbone query"))?;

        // Kernel 2: Batched N-lane dual-source Split-K BF16 TC MLA attention -> [M, 32, 512] BF16.
        let batched_kv = build_batched_target_kv(lanes, active, layer_idx, false)?;
        let o_lat = match &batched_kv {
            SharedAcorrCtx::AllEmpty => call_dfly2_mla_attn_cuda(
                &q_full,
                None,
                &blk_kv_all,
                &attn.learnable_sink_param,
                n_lanes as i32,
                cfg.block_size as i32,
                cfg.causal_block,
                scale,
            )?,
            SharedAcorrCtx::Shared { keys, idx } => call_dfly2_mla_attn_cuda(
                &q_full,
                Some((*keys, idx)),
                &blk_kv_all,
                &attn.learnable_sink_param,
                n_lanes as i32,
                cfg.block_size as i32,
                cfg.causal_block,
                scale,
            )?,
            SharedAcorrCtx::PerLane => {
                let mut o_parts = Vec::with_capacity(n_lanes);
                for (j, &orig_idx) in active.iter().enumerate() {
                    let lo = (j as i64) * b_i;
                    let hi = lo + b_i;
                    let q_j = q_full.slice(&[lo, 0, 0], &[hi, h_i, kv_row_i])?;
                    let blk_j = blk_kv_all.slice(&[lo, 0], &[hi, kv_row_i])?;
                    let (target_opt, _idx_hold) = match lanes[orig_idx].target_kv[layer_idx] {
                        TargetLayerKv::Present { keys, topk } if topk.shape_at(1)? > 0 => {
                            let row = topk_last_row(topk)?;
                            let row_i32 = if row.dtype()? == DType::Int32 {
                                row
                            } else {
                                row.astype(DType::Int32)?
                            };
                            (Some(keys), Some(row_i32))
                        }
                        _ => (None, None),
                    };
                    let pair = target_opt.zip(_idx_hold.as_ref());
                    o_parts.push(call_dfly2_mla_attn_cuda(
                        &q_j,
                        pair,
                        &blk_j,
                        &attn.learnable_sink_param,
                        1,
                        cfg.block_size as i32,
                        cfg.causal_block,
                        scale,
                    )?);
                }
                MxArray::concatenate_many(o_parts.iter().collect(), Some(0))?
            }
        };

        let gated = cuda_grouped_q8(
            &o_lat,
            &attn.v_b,
            Some(&gate_lin),
            cfg.num_attention_heads,
            cfg.kv_lora_rank,
            cfg.v_head_dim,
        )?
        .reshape(&[m_i, h_i * v_head_i])?;
        let o_out = cuda_dfly2_linear(&gated, &attn.o_proj)?;
        let attn_out = cuda_rmsnorm_bf16(&o_out, &attn.post_proj_norm, eps)?;
        let (h_mid, x_moe) =
            cuda_fused_add_rmsnorm_bf16(h_in, &attn_out, &layer.post_attention_layernorm, eps)?;

        // LatentMoE (zero CPU sync): GPU router -> fused down_shared_gu -> NVFP4/SymQ8 experts -> paired up/down.
        let (expert_scale, weight_mode, gate_w, gate_s, up_w, up_s, down_w, down_s) =
            match &moe.experts {
                Dfly2Experts::Nvfp4(nv) => {
                    if !nv.scale.is_finite() || nv.scale <= 0.0 {
                        return Err(bad(format!("invalid Nvfp4Experts scale {}", nv.scale)));
                    }
                    (
                        nv.scale,
                        MoeWeightMode::Nvfp4,
                        &nv.gate_w,
                        &nv.gate_s,
                        &nv.up_w,
                        &nv.up_s,
                        &nv.down_w,
                        &nv.down_s,
                    )
                }
                Dfly2Experts::SymQ8(q8) => (
                    1.0f32,
                    MoeWeightMode::SymQ8,
                    &q8.gate_w,
                    &q8.gate_s,
                    &q8.up_w,
                    &q8.up_s,
                    &q8.down_w,
                    &q8.down_s,
                ),
                _ => return Err(bad("forward_layer_cuda requires Nvfp4 or SymQ8 experts")),
            };
        // Divide `router_scaling_factor` by `expert_scale` to cancel the NVFP4 prescale baked into
        // `down_proj` weights inside the fused weighted combine with zero extra kernel launch.
        let (topk_ids, topk_weights) = hy4::moe_router_topk(
            &x_moe,
            &cuda_cache.router_w_bf16[layer_idx],
            Some(&moe.expert_bias),
            cfg.num_experts_per_tok as i32,
            cfg.router_scaling_factor / expert_scale,
            cfg.route_norm,
        )?
        .ok_or_else(|| bad("hy4::moe_router_topk CUDA kernel declined DFly2 input"))?;

        let (z, sh_g, sh_u) = if let Some(fused) = &moe.down_shared_gu {
            let lat_i = moe.routed_down.shape_at(0)?;
            let sff_i = moe.shared_gate.shape_at(0)?;
            let all = cuda_dfly2_linear(&x_moe, fused)?;
            let z = all.slice(&[0, 0], &[m_i, lat_i])?;
            let sh_g = all.slice(&[0, lat_i], &[m_i, lat_i + sff_i])?;
            let sh_u = all.slice(&[0, lat_i + sff_i], &[m_i, lat_i + 2 * sff_i])?;
            (z, sh_g, sh_u)
        } else {
            let z = cuda_dfly2_linear(&x_moe, &moe.routed_down)?;
            let sh_g = cuda_dfly2_linear(&x_moe, &moe.shared_gate)?;
            let sh_u = cuda_dfly2_linear(&x_moe, &moe.shared_up)?;
            (z, sh_g, sh_u)
        };

        // Cancel `expert_scale` on `gate` & `up` BEFORE clamped SwiGLU (`L=10.0`).
        // Exact power-of-2 BF16 scaling shifts only the exponent with zero mantissa rounding.
        let z_routed = if expert_scale != 1.0 {
            z.mul_scalar(1.0 / f64::from(expert_scale))?
        } else {
            z
        };
        let routed_lat = if m_i <= 16 {
            hy4::moe_routed_few(
                &z_routed,
                &topk_ids,
                &topk_weights,
                gate_w,
                gate_s,
                up_w,
                up_s,
                down_w,
                down_s,
                weight_mode,
                cfg.swiglu_limit,
            )?
            .ok_or_else(|| bad("hy4::moe_routed_few CUDA kernel declined DFly2 experts"))?
        } else {
            hy4::moe_routed_prefill(
                &z_routed,
                &topk_ids,
                &topk_weights,
                gate_w,
                gate_s,
                up_w,
                up_s,
                down_w,
                down_s,
                weight_mode,
                cfg.swiglu_limit,
            )?
            .ok_or_else(|| bad("hy4::moe_routed_prefill CUDA kernel declined DFly2 experts"))?
        };

        // Shared expert (unclamped SwiGLU) + paired routed_up + shared_down.
        let sh_act = Activations::swiglu_compiled(&sh_g, &sh_u)?;
        let combined =
            cuda_dfly2_dual_down_add(&routed_lat, &moe.routed_up, &sh_act, &moe.shared_down)?;
        let moe_out = cuda_rmsnorm_bf16(&combined, &moe.combine_output_norm, eps)?;
        cuda_fused_add_rmsnorm_bf16(&h_mid, &moe_out, next_norm_w, eps)
    }
}
