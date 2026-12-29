//! Low-peak-RAM streaming weight loader and fused weight representations for
//! Mistral 5 / NemoChonk (BF16, GPU-packed MXFP8, and zero-copy routed MXFP4).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::collections::{BTreeSet, HashMap};
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use mlx_sys as sys;
use napi::{Error, Result};
use sha2::{Digest, Sha256};

use crate::accelerator::{ActiveBackend, active_backend};
use crate::array::{DType, MxArray};
use crate::kernels::nemochonk as nc_kernels;
use crate::utils::safetensors::{SafeTensorDType, SafeTensorsFile, TensorInfo};

use super::config::{BlockSpec, FfnKind, MixerKind, MoeConfig, NemoChonkConfig};

/// Linear projection stored either as dense BF16 or GPU-packed MXFP8 (`group_size=32, bits=8`).
pub enum NemoChonkLinear {
    /// `[out_features, in_features]` BF16.
    Bf16(MxArray),
    /// MXFP8 quantized weight (`mode="mxfp8"`, `group_size=32`, `bits=8`):
    /// - `w_u32`: `[out_features, in_features / 4]` UInt32
    /// - `s_u8`: `[out_features, in_features / 32]` UInt8 (UE8M0 exponents)
    Mxfp8 { w_u32: MxArray, s_u8: MxArray },
    /// MXFP8 quantized weight with pre-swizzled 128×4 cuBLASLt UE8M0 scales
    /// (constructed on Blackwell+ CUDA for `N % 128 == 0, K % 128 == 0` weights;
    /// zero overhead on Metal/CPU).
    Mxfp8Swizzled {
        w_u32: MxArray,
        s_u8: MxArray,
        swizzled_scales: MxArray,
    },
}

impl NemoChonkLinear {
    /// Measured M5 Max crossover where zero-CB-budget AOT `mxfp8_linear` beats
    /// `mlx_quantized_matmul(mxfp8)` (MLX switches to Apple10 `fp_qmv_nax` at `M >= 6`).
    const MXFP8_AOT_MAX_M: usize = 5;

    #[inline]
    fn mxfp8_use_aot(x: &MxArray) -> Result<bool> {
        let ndim = x.ndim()?;
        if ndim < 2 || x.dtype()? != DType::BFloat16 {
            return Ok(false);
        }
        let k = x.shape_at(ndim - 1)? as usize;
        if k < 32 || !k.is_multiple_of(32) {
            return Ok(false);
        }
        let m = (x.size()? as usize) / k;
        Ok((1..=Self::MXFP8_AOT_MAX_M).contains(&m))
    }

    /// Build a lazy 128×4 cuBLASLt-swizzled UE8M0 scale array on Blackwell+ CUDA
    /// (`sm >= 10`) when `(N, K)` meets `mlx_mxfp8_prefill_cuda(mode=0)`'s cuBLASLt
    /// contract (`N >= 128, N % 128 == 0, K >= 128, K % 128 == 0`). Zero overhead on
    /// Metal/CPU or off-contract shapes.
    fn maybe_prepare_cuda_swizzled_scales(s_u8: &MxArray) -> Option<MxArray> {
        if active_backend() != ActiveBackend::CudaGpu {
            return None;
        }
        let sm_major = crate::accelerator::caps().cuda_sm.map_or(0, |(maj, _)| maj);
        if sm_major < 10 {
            return None;
        }
        if s_u8.ndim().ok() != Some(2) || s_u8.dtype().ok() != Some(DType::Uint8) {
            return None;
        }
        let n = s_u8.shape_at(0).ok()?;
        let k_groups = s_u8.shape_at(1).ok()?;
        let k = k_groups.checked_mul(32)?;
        if n < 128 || n % 128 != 0 || k < 128 || k % 128 != 0 {
            return None;
        }
        crate::kernels::hy4::nvfp4_swizzle_scales(s_u8)
            .ok()
            .flatten()
    }

    fn build_mxfp8(w_u32: MxArray, s_u8: MxArray) -> Result<Self> {
        if let Some(sw) = Self::maybe_prepare_cuda_swizzled_scales(&s_u8) {
            MxArray::eval_arrays(&[&w_u32, &s_u8, &sw])?;
            Ok(Self::Mxfp8Swizzled {
                w_u32,
                s_u8,
                swizzled_scales: sw,
            })
        } else {
            MxArray::eval_arrays(&[&w_u32, &s_u8])?;
            Ok(Self::Mxfp8 { w_u32, s_u8 })
        }
    }

    fn build_mxfp8_deferred(
        w_u32: MxArray,
        s_u8: MxArray,
        batch: &mut WeightEvalBatch,
    ) -> Result<Self> {
        if let Some(sw) = Self::maybe_prepare_cuda_swizzled_scales(&s_u8) {
            batch.push(&w_u32);
            batch.push(&s_u8);
            batch.push(&sw);
            Ok(Self::Mxfp8Swizzled {
                w_u32,
                s_u8,
                swizzled_scales: sw,
            })
        } else {
            batch.push(&w_u32);
            batch.push(&s_u8);
            Ok(Self::Mxfp8 { w_u32, s_u8 })
        }
    }

    #[inline]
    fn forward_mxfp8(
        x: &MxArray,
        w_u32: &MxArray,
        s_u8: &MxArray,
        swizzled_scales: Option<&MxArray>,
        clamp_scale: f32,
    ) -> Result<MxArray> {
        if active_backend() == ActiveBackend::CudaGpu {
            return nc_kernels::mxfp8_linear_with_swizzled_scales(
                x,
                w_u32,
                s_u8,
                swizzled_scales,
                clamp_scale,
            );
        }
        if Self::mxfp8_use_aot(x)? {
            return nc_kernels::mxfp8_linear(x, w_u32, s_u8, clamp_scale);
        }
        let mode = c"mxfp8";
        let raw = unsafe {
            sys::mlx_quantized_matmul(
                x.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                s_u8.as_raw_ptr(),
                std::ptr::null_mut(),
                true,
                32,
                8,
                mode.as_ptr(),
            )
        };
        let y = MxArray::from_handle(raw, "nemochonk::linear_mxfp8")?;
        if clamp_scale > 0.0 {
            nc_kernels::clamped_relu2(&y, clamp_scale, false)
        } else {
            Ok(y)
        }
    }

    /// Apply this linear projection to `x [..., in_features]` -> `[..., out_features]` BF16.
    #[inline]
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Self::Bf16(w) => nc_kernels::bf16_linear(x, w, 0.0),
            Self::Mxfp8 { w_u32, s_u8 } => Self::forward_mxfp8(x, w_u32, s_u8, None, 0.0),
            Self::Mxfp8Swizzled {
                w_u32,
                s_u8,
                swizzled_scales,
            } => Self::forward_mxfp8(x, w_u32, s_u8, Some(swizzled_scales), 0.0),
        }
    }

    /// Apply this linear projection followed by `ClampedReLU2(clamp_scale, round_bf16=false)`.
    /// For BF16 weights and small-`M` MXFP8 weights (`M <= 5` Metal, `M <= 8` CUDA), fuses
    /// the activation directly in the linear kernel epilogue (1 dispatch).
    #[inline]
    pub fn forward_clamped_relu2(&self, x: &MxArray, clamp_scale: f32) -> Result<MxArray> {
        match self {
            Self::Bf16(w) => nc_kernels::bf16_linear(x, w, clamp_scale),
            Self::Mxfp8 { w_u32, s_u8 } => Self::forward_mxfp8(x, w_u32, s_u8, None, clamp_scale),
            Self::Mxfp8Swizzled {
                w_u32,
                s_u8,
                swizzled_scales,
            } => Self::forward_mxfp8(x, w_u32, s_u8, Some(swizzled_scales), clamp_scale),
        }
    }

    /// Zero-copy row slice `[start..end, :]` along axis 0 (evaluated to a shared-buffer view).
    pub fn slice_rows(&self, start: i64, end: i64) -> Result<Self> {
        match self {
            Self::Bf16(w) => {
                let v = w.slice_axis(0, start, end)?;
                MxArray::eval_arrays(&[&v])?;
                Ok(Self::Bf16(v))
            }
            Self::Mxfp8 { w_u32, s_u8 } | Self::Mxfp8Swizzled { w_u32, s_u8, .. } => {
                let wu = w_u32.slice_axis(0, start, end)?;
                let su = s_u8.slice_axis(0, start, end)?;
                Self::build_mxfp8(wu, su)
            }
        }
    }

    fn slice_rows_deferred(
        &self,
        start: i64,
        end: i64,
        batch: &mut WeightEvalBatch,
    ) -> Result<Self> {
        match self {
            Self::Bf16(w) => {
                let v = w.slice_axis(0, start, end)?;
                batch.push(&v);
                Ok(Self::Bf16(v))
            }
            Self::Mxfp8 { w_u32, s_u8 } | Self::Mxfp8Swizzled { w_u32, s_u8, .. } => {
                let wu = w_u32.slice_axis(0, start, end)?;
                let su = s_u8.slice_axis(0, start, end)?;
                Self::build_mxfp8_deferred(wu, su, batch)
            }
        }
    }

    /// Pack a BF16 weight + optional F32 `qscale_weight` into `Mxfp8`, or keep `Bf16` when unscaled.
    pub fn from_bf16_and_optional_scale(w: MxArray, qscale: Option<MxArray>) -> Result<Self> {
        if let Some(qs) = qscale {
            let (w_u32, s_u8) = nc_kernels::mxfp8_pack_with_scale(&w, &qs)?;
            return Self::build_mxfp8(w_u32, s_u8);
        }
        Ok(Self::Bf16(w))
    }

    fn from_bf16_and_optional_scale_deferred(
        w: MxArray,
        qscale: Option<MxArray>,
        batch: &mut WeightEvalBatch,
    ) -> Result<Self> {
        if let Some(qs) = qscale {
            let (w_u32, s_u8) = nc_kernels::mxfp8_pack_with_scale(&w, &qs)?;
            return Self::build_mxfp8_deferred(w_u32, s_u8, batch);
        }
        Ok(Self::Bf16(w))
    }

    /// Concatenate multiple BF16 weights along axis 0, packing into `Mxfp8` if all have scales.
    pub fn from_concat_bf16_and_optional_scales(
        ws: Vec<MxArray>,
        qscales: Vec<Option<MxArray>>,
    ) -> Result<Self> {
        let w_refs: Vec<&MxArray> = ws.iter().collect();
        let w_cat = MxArray::concatenate_many(w_refs, Some(0))?;
        let all_scaled = qscales.iter().all(Option::is_some);
        if all_scaled {
            let qs_vec: Vec<MxArray> = qscales.into_iter().flatten().collect();
            let qs_refs: Vec<&MxArray> = qs_vec.iter().collect();
            let qs_cat = MxArray::concatenate_many(qs_refs, Some(0))?;
            let (w_u32, s_u8) = nc_kernels::mxfp8_pack_with_scale(&w_cat, &qs_cat)?;
            return Self::build_mxfp8(w_u32, s_u8);
        }
        MxArray::eval_arrays(&[&w_cat])?;
        Ok(Self::Bf16(w_cat))
    }

    fn from_concat_bf16_and_optional_scales_deferred(
        ws: Vec<MxArray>,
        qscales: Vec<Option<MxArray>>,
        batch: &mut WeightEvalBatch,
    ) -> Result<Self> {
        let w_refs: Vec<&MxArray> = ws.iter().collect();
        let w_cat = MxArray::concatenate_many(w_refs, Some(0))?;
        let all_scaled = qscales.iter().all(Option::is_some);
        if all_scaled {
            let qs_vec: Vec<MxArray> = qscales.into_iter().flatten().collect();
            let qs_refs: Vec<&MxArray> = qs_vec.iter().collect();
            let qs_cat = MxArray::concatenate_many(qs_refs, Some(0))?;
            let (w_u32, s_u8) = nc_kernels::mxfp8_pack_with_scale(&w_cat, &qs_cat)?;
            return Self::build_mxfp8_deferred(w_u32, s_u8, batch);
        }
        batch.push(&w_cat);
        Ok(Self::Bf16(w_cat))
    }

    /// Resident byte size of this projection on device.
    #[inline]
    pub fn nbytes(&self) -> usize {
        match self {
            Self::Bf16(w) => w.nbytes(),
            Self::Mxfp8 { w_u32, s_u8 } => w_u32.nbytes() + s_u8.nbytes(),
            Self::Mxfp8Swizzled {
                w_u32,
                s_u8,
                swizzled_scales,
            } => w_u32.nbytes() + s_u8.nbytes() + swizzled_scales.nbytes(),
        }
    }

    #[inline]
    pub fn is_mxfp8(&self) -> bool {
        matches!(self, Self::Mxfp8 { .. } | Self::Mxfp8Swizzled { .. })
    }
}

/// Wide-residual stream reader/writer parameters (`[S]` F32).
pub struct NemoChonkWideConnWeights {
    pub read_logit: MxArray,
    pub write_logit: MxArray,
    pub retention_logit: MxArray,
}

impl NemoChonkWideConnWeights {
    pub fn nbytes(&self) -> usize {
        self.read_logit.nbytes() + self.write_logit.nbytes() + self.retention_logit.nbytes()
    }
}

/// Fused weights for one Gated DeltaProduct (GDP) linear-attention mixer.
pub struct NemoChonkGdpWeights {
    /// Single fused `[wq, wk, wv, wo_gate, w_decay, w_beta]` along dim 0: `[C_all + C_db, D]` BF16.
    /// Used in a single dispatch for `M == 1` decode (zero-copy 16B-aligned output slices).
    pub wqkv_gate_db: MxArray,
    /// Zero-copy dim-0 view `[0..C_all, D]` BF16 of `wqkv_gate_db` (used for `M > 1`).
    pub wqkv_gate: MxArray,
    /// Zero-copy dim-0 view `[C_all..C_all + C_db, D]` BF16 of `wqkv_gate_db` (used for `M > 1`).
    pub w_decay_beta: MxArray,
    /// Output width of `wqkv_gate` (`C_conv + H * d_v`).
    pub c_all: i64,
    /// Output width of `w_decay_beta` (`H * (1 + n_H)`).
    pub c_db: i64,
    /// Concatenated `[q_conv1d, k_conv1d, v_conv1d]` along dim 0: `[C_conv, 4]` BF16.
    pub conv_w: MxArray,
    /// `[H]` F32.
    pub a_log: MxArray,
    /// `[H]` F32.
    pub dt_bias: MxArray,
    /// `[H * d_v]` (or `[d_v]` if shared) BF16.
    pub o_norm_w: MxArray,
    /// `[D, H * d_v]` BF16.
    pub wo: MxArray,
}

impl NemoChonkGdpWeights {
    /// Build from an already-concatenated `wqkv_gate_db [c_all + c_db, D]` BF16 tensor,
    /// materializing zero-copy dim-0 shared-buffer views for `wqkv_gate` and `w_decay_beta`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_fused(
        wqkv_gate_db: MxArray,
        c_all: i64,
        c_db: i64,
        conv_w: MxArray,
        a_log: MxArray,
        dt_bias: MxArray,
        o_norm_w: MxArray,
        wo: MxArray,
    ) -> Result<Self> {
        let total = wqkv_gate_db.shape_at(0)?;
        if total != c_all + c_db {
            return Err(Error::from_reason(format!(
                "NemoChonkGdpWeights::from_fused: weight rows {total} != c_all ({c_all}) + c_db ({c_db})"
            )));
        }
        let wqkv_gate = wqkv_gate_db.slice_axis(0, 0, c_all)?;
        let w_decay_beta = wqkv_gate_db.slice_axis(0, c_all, total)?;
        MxArray::eval_arrays(&[&wqkv_gate_db, &wqkv_gate, &w_decay_beta])?;
        Ok(Self {
            wqkv_gate_db,
            wqkv_gate,
            w_decay_beta,
            c_all,
            c_db,
            conv_w,
            a_log,
            dt_bias,
            o_norm_w,
            wo,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn from_fused_deferred(
        wqkv_gate_db: MxArray,
        c_all: i64,
        c_db: i64,
        conv_w: MxArray,
        a_log: MxArray,
        dt_bias: MxArray,
        o_norm_w: MxArray,
        wo: MxArray,
        batch: &mut WeightEvalBatch,
    ) -> Result<Self> {
        let total = wqkv_gate_db.shape_at(0)?;
        if total != c_all + c_db {
            return Err(Error::from_reason(format!(
                "NemoChonkGdpWeights::from_fused: weight rows {total} != c_all ({c_all}) + c_db ({c_db})"
            )));
        }
        let wqkv_gate = wqkv_gate_db.slice_axis(0, 0, c_all)?;
        let w_decay_beta = wqkv_gate_db.slice_axis(0, c_all, total)?;
        batch.push(&wqkv_gate_db);
        batch.push(&wqkv_gate);
        batch.push(&w_decay_beta);
        Ok(Self {
            wqkv_gate_db,
            wqkv_gate,
            w_decay_beta,
            c_all,
            c_db,
            conv_w,
            a_log,
            dt_bias,
            o_norm_w,
            wo,
        })
    }

    /// Fuse separate `wqkv_gate` and `w_decay_beta` tensors into `wqkv_gate_db` with
    /// zero-copy dim-0 views (convenience constructor for synthetic tests).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        wqkv_gate: MxArray,
        w_decay_beta: MxArray,
        conv_w: MxArray,
        a_log: MxArray,
        dt_bias: MxArray,
        o_norm_w: MxArray,
        wo: MxArray,
    ) -> Result<Self> {
        let c_all = wqkv_gate.shape_at(0)?;
        let c_db = w_decay_beta.shape_at(0)?;
        let wqkv_gate_db = MxArray::concatenate(&wqkv_gate, &w_decay_beta, 0)?;
        Self::from_fused(
            wqkv_gate_db,
            c_all,
            c_db,
            conv_w,
            a_log,
            dt_bias,
            o_norm_w,
            wo,
        )
    }

    /// Project `x_attn [M, D]` BF16 into contiguous `(qkv_gate [M, C_all], decay_beta [M, C_db])`:
    /// - `M == 1`: single fused `bf16_linear(x_attn, wqkv_gate_db)` + zero-copy 16B-aligned
    ///   output slices (eliminates 32 starved `N=96` dispatches & 32 `x_attn` reads/token).
    /// - `M > 1`: single fused `bf16_linear_split2(x_attn, wqkv_gate_db, c_all)` dispatch
    ///   emitting contiguous `(qkv_gate, decay_beta)` directly with zero weight copies.
    #[inline]
    pub fn project_qkv_gate_and_decay_beta(&self, x_attn: &MxArray) -> Result<(MxArray, MxArray)> {
        if x_attn.shape_at(0)? == 1 {
            let fused = nc_kernels::bf16_linear(x_attn, &self.wqkv_gate_db, 0.0)?;
            let qkv_gate = fused.slice(&[0, 0], &[1, self.c_all])?;
            let decay_beta = fused.slice(&[0, self.c_all], &[1, self.c_all + self.c_db])?;
            Ok((qkv_gate, decay_beta))
        } else {
            let split_n = usize::try_from(self.c_all).map_err(|_| {
                Error::from_reason(format!(
                    "NemoChonkGdpWeights: invalid negative c_all {}",
                    self.c_all
                ))
            })?;
            nc_kernels::bf16_linear_split2(x_attn, &self.wqkv_gate_db, split_n)
        }
    }

    pub fn nbytes(&self) -> usize {
        self.wqkv_gate_db.nbytes()
            + self.conv_w.nbytes()
            + self.a_log.nbytes()
            + self.dt_bias.nbytes()
            + self.o_norm_w.nbytes()
            + self.wo.nbytes()
    }
}

/// Weights for one DSA Lightning Indexer (`n_heads=4, head_dim=128`).
pub struct NemoChonkDsaIndexerWeights {
    /// `[D]` BF16.
    pub q_input_norm_w: MxArray,
    /// `[D]` BF16.
    pub q_input_norm_b: MxArray,
    /// `[H_idx * d_idx, D]` BF16 or MXFP8.
    pub wq_b: NemoChonkLinear,
    /// Concatenated `[wk, weights_proj]` along dim 0: `[d_idx + H_idx, D]` BF16.
    pub wk_wproj: MxArray,
    /// `[d_idx]` BF16.
    pub k_norm_w: MxArray,
    /// `[d_idx]` BF16.
    pub k_norm_b: MxArray,
}

impl NemoChonkDsaIndexerWeights {
    pub fn nbytes(&self) -> usize {
        self.q_input_norm_w.nbytes()
            + self.q_input_norm_b.nbytes()
            + self.wq_b.nbytes()
            + self.wk_wproj.nbytes()
            + self.k_norm_w.nbytes()
            + self.k_norm_b.nbytes()
    }
}

/// Fused weights for one DSA sparse MQA attention layer (`n_kv_heads = 1, head_dim = 256`).
pub struct NemoChonkDsaWeights {
    /// Concatenated `[wq, wk, wv]` along dim 0: `[(H_q + 2) * head_dim, D]` BF16 or MXFP8.
    pub wqkv: NemoChonkLinear,
    /// `[D, H_q * head_dim]` BF16 or MXFP8.
    pub wo: NemoChonkLinear,
    /// Optional Lightning Indexer (present when `has_indexer == true`).
    pub indexer: Option<NemoChonkDsaIndexerWeights>,
}

impl NemoChonkDsaWeights {
    pub fn nbytes(&self) -> usize {
        self.wqkv.nbytes() + self.wo.nbytes() + self.indexer.as_ref().map_or(0, |idx| idx.nbytes())
    }
}

/// Dense clamped squared-ReLU FFN weights (`-` sublayer).
pub struct NemoChonkDenseFfnWeights {
    pub ffn_conn: NemoChonkWideConnWeights,
    pub ffn_norm_w: MxArray,
    pub w1: NemoChonkLinear,
    pub w2: NemoChonkLinear,
}

impl NemoChonkDenseFfnWeights {
    pub fn nbytes(&self) -> usize {
        self.ffn_conn.nbytes() + self.ffn_norm_w.nbytes() + self.w1.nbytes() + self.w2.nbytes()
    }
}

/// Latent shortcut MXFP4 MoE + shared clamped squared-ReLU FFN weights (`E` sublayer or MTP).
pub struct NemoChonkMoeWeights {
    /// Wide-residual FFN connection (`Some` in trunk, `None` in single-stream MTP).
    pub ffn_conn: Option<NemoChonkWideConnWeights>,
    /// `[D]` BF16.
    pub ffn_norm_w: MxArray,
    /// `[S]` F32 wide-residual shortcut read logit (`Some` in trunk, `None` in MTP).
    pub shortcut_read_logit: Option<MxArray>,
    /// `[D]` BF16 shortcut pre-norm (`Some` when shortcut MoE is enabled).
    pub shortcut_pre_norm_w: Option<MxArray>,
    /// `[E, D]` BF16 (evaluated in FP32 via `lm_head_f32`).
    pub gate_w: MxArray,
    /// Optional `[E]` F32 load-balancing router biases.
    pub router_biases: Option<MxArray>,
    /// `[D_lat, D]` BF16.
    pub down_proj_w: MxArray,
    /// `[D_lat]` BF16.
    pub latent_norm_w: MxArray,
    /// `[D, D_lat]` BF16.
    pub up_proj_w: MxArray,
    /// Routed MXFP4 `w1` packed weights: `[E, I_exp, D_lat / 8]` UInt32.
    pub w1_q: MxArray,
    /// Routed MXFP4 `w1` UE8M0 scales: `[E, I_exp, D_lat / 32]` UInt8.
    pub w1_s: MxArray,
    /// Routed MXFP4 `w2` packed weights: `[E, D_lat, I_exp / 8]` UInt32.
    pub w2_q: MxArray,
    /// Routed MXFP4 `w2` UE8M0 scales: `[E, D_lat, I_exp / 32]` UInt8.
    pub w2_s: MxArray,
    /// Shared expert `w1`: `[I_shared, D]` BF16 or MXFP8.
    pub shared_w1: NemoChonkLinear,
    /// Shared expert `w2`: `[D, I_shared]` BF16 or MXFP8.
    pub shared_w2: NemoChonkLinear,
}

impl NemoChonkMoeWeights {
    pub fn nbytes(&self) -> usize {
        self.ffn_conn.as_ref().map_or(0, |c| c.nbytes())
            + self.ffn_norm_w.nbytes()
            + self.shortcut_read_logit.as_ref().map_or(0, |a| a.nbytes())
            + self.shortcut_pre_norm_w.as_ref().map_or(0, |a| a.nbytes())
            + self.gate_w.nbytes()
            + self.router_biases.as_ref().map_or(0, |a| a.nbytes())
            + self.down_proj_w.nbytes()
            + self.latent_norm_w.nbytes()
            + self.up_proj_w.nbytes()
            + self.w1_q.nbytes()
            + self.w1_s.nbytes()
            + self.w2_q.nbytes()
            + self.w2_s.nbytes()
            + self.shared_w1.nbytes()
            + self.shared_w2.nbytes()
    }
}

/// Mixer weights for one decoder block.
pub enum NemoChonkBlockMixer {
    Gdp(NemoChonkGdpWeights),
    Dsa(NemoChonkDsaWeights),
}

impl NemoChonkBlockMixer {
    pub fn nbytes(&self) -> usize {
        match self {
            Self::Gdp(g) => g.nbytes(),
            Self::Dsa(d) => d.nbytes(),
        }
    }
}

/// FFN weights for one decoder block.
pub enum NemoChonkBlockFfn {
    None,
    Dense(NemoChonkDenseFfnWeights),
    Moe(NemoChonkMoeWeights),
}

impl NemoChonkBlockFfn {
    pub fn nbytes(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Dense(d) => d.nbytes(),
            Self::Moe(m) => m.nbytes(),
        }
    }
}

/// All weights belonging to one NemoChonk decoder block.
pub struct NemoChonkBlockWeights {
    pub spec: BlockSpec,
    pub attn_conn: NemoChonkWideConnWeights,
    pub attention_norm_w: MxArray,
    pub mixer: NemoChonkBlockMixer,
    pub ffn: NemoChonkBlockFfn,
}

impl NemoChonkBlockWeights {
    pub fn nbytes(&self) -> usize {
        self.attn_conn.nbytes()
            + self.attention_norm_w.nbytes()
            + self.mixer.nbytes()
            + self.ffn.nbytes()
    }
}

/// FFN inside an MTP drafter layer.
pub enum NemoChonkMtpFfn {
    Moe(NemoChonkMoeWeights),
    Dense {
        ffn_norm_w: MxArray,
        w1: NemoChonkLinear,
        w2: NemoChonkLinear,
    },
}

impl NemoChonkMtpFfn {
    pub fn nbytes(&self) -> usize {
        match self {
            Self::Moe(m) => m.nbytes(),
            Self::Dense { ffn_norm_w, w1, w2 } => ffn_norm_w.nbytes() + w1.nbytes() + w2.nbytes(),
        }
    }
}

/// One single-stream decoder layer inside the built-in MTP drafter (`mtp_layers.0`).
pub struct NemoChonkMtpLayerWeights {
    pub attention_norm_w: MxArray,
    pub dsa: NemoChonkDsaWeights,
    /// Zero-copy `[q_dim..q_dim + 2 * head_dim]` view of `dsa.wqkv` (`[512, D]`)
    /// so `forward_mtp_kv_only` skips projecting `wq` (9x smaller matmul).
    pub wkv: NemoChonkLinear,
    /// Zero-copy `[0..idx_dim]` view of `dsa.indexer.wk_wproj` (`[128, D]`)
    /// so `forward_mtp_kv_only` skips projecting `weights_proj`.
    pub indexer_wk: Option<MxArray>,
    pub ffn: NemoChonkMtpFfn,
}

impl NemoChonkMtpLayerWeights {
    /// Construct an MTP layer deriving zero-copy `wkv` and `indexer_wk` views from `dsa`.
    pub fn new(
        attention_norm_w: MxArray,
        dsa: NemoChonkDsaWeights,
        ffn: NemoChonkMtpFfn,
        config: &NemoChonkConfig,
    ) -> Result<Self> {
        let q_dim = (config.n_heads * config.head_dim) as i64;
        let kv_dim = (2 * config.head_dim) as i64;
        let wkv = dsa.wqkv.slice_rows(q_dim, q_dim + kv_dim)?;
        let indexer_wk = if let Some(ref idx_w) = dsa.indexer {
            let idx_dim = config
                .mtp
                .as_ref()
                .and_then(|m| m.dsa.as_ref())
                .or(config.dsa.as_ref())
                .map_or(128, |d| d.head_dim) as i64;
            let wk = idx_w.wk_wproj.slice_axis(0, 0, idx_dim)?;
            MxArray::eval_arrays(&[&wk])?;
            Some(wk)
        } else {
            None
        };
        Ok(Self {
            attention_norm_w,
            dsa,
            wkv,
            indexer_wk,
            ffn,
        })
    }

    fn new_deferred(
        attention_norm_w: MxArray,
        dsa: NemoChonkDsaWeights,
        ffn: NemoChonkMtpFfn,
        config: &NemoChonkConfig,
        batch: &mut WeightEvalBatch,
    ) -> Result<Self> {
        let q_dim = (config.n_heads * config.head_dim) as i64;
        let kv_dim = (2 * config.head_dim) as i64;
        let wkv = dsa.wqkv.slice_rows_deferred(q_dim, q_dim + kv_dim, batch)?;
        let indexer_wk = if let Some(ref idx_w) = dsa.indexer {
            let idx_dim = config
                .mtp
                .as_ref()
                .and_then(|m| m.dsa.as_ref())
                .or(config.dsa.as_ref())
                .map_or(128, |d| d.head_dim) as i64;
            let wk = idx_w.wk_wproj.slice_axis(0, 0, idx_dim)?;
            batch.push(&wk);
            Some(wk)
        } else {
            None
        };
        Ok(Self {
            attention_norm_w,
            dsa,
            wkv,
            indexer_wk,
            ffn,
        })
    }

    pub fn nbytes(&self) -> usize {
        self.attention_norm_w.nbytes() + self.dsa.nbytes() + self.ffn.nbytes()
    }
}

/// Complete weights for the built-in Multi-Token Prediction (MTP) drafter.
pub struct NemoChonkMtpWeights {
    /// `[D]` BF16 (`mtp_norm_e.weight`, present under `"megatron"` norm strategy).
    pub norm_e_w: Option<MxArray>,
    /// `[D]` BF16 (`mtp_norm_h.weight`, present under `"megatron"` norm strategy).
    pub norm_h_w: Option<MxArray>,
    /// `[D, 2*D]` BF16 or MXFP8 (`mtp_linear.weight`).
    pub mtp_linear: NemoChonkLinear,
    /// `[D]` BF16 (`mtp_norm.weight`).
    pub norm_w: MxArray,
    /// Sequential MTP layers (typically 1 layer: `mtp_layers.0`).
    pub layers: Vec<NemoChonkMtpLayerWeights>,
}

impl NemoChonkMtpWeights {
    pub fn nbytes(&self) -> usize {
        self.norm_e_w.as_ref().map_or(0, |a| a.nbytes())
            + self.norm_h_w.as_ref().map_or(0, |a| a.nbytes())
            + self.mtp_linear.nbytes()
            + self.norm_w.nbytes()
            + self
                .layers
                .iter()
                .map(NemoChonkMtpLayerWeights::nbytes)
                .sum::<usize>()
    }
}

/// Weights for one Pixtral ViT transformer layer.
pub struct NemoChonkVisionLayerWeights {
    pub attention_norm_w: MxArray,
    /// Concatenated `[wq, wk, wv]` along dim 0: `[3 * D_v, D_v]` BF16.
    pub wqkv: MxArray,
    /// `[D_v, D_v]` BF16.
    pub wo: MxArray,
    pub ffn_norm_w: MxArray,
    /// Concatenated `[w1, w3]` along dim 0: `[2 * I_v, D_v]` BF16.
    pub w13: MxArray,
    /// `[D_v, I_v]` BF16.
    pub w2: MxArray,
}

impl NemoChonkVisionLayerWeights {
    pub fn nbytes(&self) -> usize {
        self.attention_norm_w.nbytes()
            + self.wqkv.nbytes()
            + self.wo.nbytes()
            + self.ffn_norm_w.nbytes()
            + self.w13.nbytes()
            + self.w2.nbytes()
    }
}

/// Complete weights for the Pixtral vision encoder, channel-major patch merger,
/// and vision-language adapter.
pub struct NemoChonkVisionWeights {
    /// Pre-transposed & flattened `patch_conv.weight`: `[D_v, patch_size * patch_size * C]` BF16
    /// (ordered `[O, kH, kW, C]` so non-overlapping patch matmul matches `F.conv2d`).
    pub patch_conv_w_flat: MxArray,
    /// `[D_v]` BF16 (`vision_encoder.ln_pre.weight`).
    pub ln_pre_w: MxArray,
    /// 30 Pixtral ViT layers.
    pub layers: Vec<NemoChonkVisionLayerWeights>,
    /// Optional `[D_v]` BF16 (`pre_mm_projector_norm.weight`).
    pub pre_mm_projector_norm_w: Option<MxArray>,
    /// `[D_v, D_v * merge^2]` BF16 (`patch_merger.merging_layer.weight`).
    pub patch_merger_w: MxArray,
    /// `[D_text, D_v]` BF16 (`vision_language_adapter.w_in.weight`).
    pub adapter_w_in: MxArray,
    pub adapter_w_in_b: Option<MxArray>,
    /// `[D_text, D_text]` BF16 (`vision_language_adapter.w_out.weight`).
    pub adapter_w_out: MxArray,
    pub adapter_w_out_b: Option<MxArray>,
}

impl NemoChonkVisionWeights {
    pub fn nbytes(&self) -> usize {
        self.patch_conv_w_flat.nbytes()
            + self.ln_pre_w.nbytes()
            + self
                .layers
                .iter()
                .map(NemoChonkVisionLayerWeights::nbytes)
                .sum::<usize>()
            + self
                .pre_mm_projector_norm_w
                .as_ref()
                .map_or(0, |a| a.nbytes())
            + self.patch_merger_w.nbytes()
            + self.adapter_w_in.nbytes()
            + self.adapter_w_in_b.as_ref().map_or(0, |a| a.nbytes())
            + self.adapter_w_out.nbytes()
            + self.adapter_w_out_b.as_ref().map_or(0, |a| a.nbytes())
    }
}

/// Complete loaded NemoChonk model weights.
pub struct NemoChonkWeights {
    pub config: NemoChonkConfig,
    /// `[vocab_size, dim]` BF16.
    pub tok_embeddings: MxArray,
    /// Ordered decoder blocks (`0..num_blocks`).
    pub blocks: Vec<NemoChonkBlockWeights>,
    /// `[num_residual_streams]` F32 (`wide_residual_readout.read_logit`).
    pub wide_readout_logit: MxArray,
    /// `[dim]` BF16 (`norm.weight`).
    pub norm_w: MxArray,
    /// `[vocab_size, dim]` BF16 (`output.weight` or tied `tok_embeddings`).
    pub lm_head_w: MxArray,
    /// Optional MXFP4 draft-only shadow of `lm_head_w`:
    /// `(w_q [vocab_size, dim / 2] U8, w_s [vocab_size, dim / 32] U8)` packed at load
    /// when MTP is loaded (~0.43 GB vs 0.83 GB MXFP8); used ONLY by MTP draft steps
    /// while target verify & AR decode keep full BF16 `lm_head_w`.
    pub draft_lm_head_mxfp4: Option<(MxArray, MxArray)>,
    /// Optional built-in MTP drafter weights.
    pub mtp: Option<NemoChonkMtpWeights>,
    /// Optional Pixtral vision encoder weights.
    pub vision: Option<NemoChonkVisionWeights>,
    /// Total resident weight bytes on device (trunk + embeddings + optional MTP/vision).
    pub resident_bytes: usize,
    /// Deterministic SHA-256 checkpoint fingerprint for `PrefixDisk` cache identity.
    pub checkpoint_fingerprint: [u8; 32],
    /// Whether MXFP8 trunk packing was active during load.
    pub trunk_mxfp8: bool,
}

/// Fine-grained options for [`NemoChonkWeights::load_from_dir`].
#[derive(Debug, Clone, Default)]
pub struct NemoChonkWeightLoadOptions {
    /// Whether to load built-in MTP weights if present (default `true`).
    pub load_mtp: bool,
    /// Whether to load Pixtral vision weights if present (default `true`).
    pub load_vision: bool,
}

impl NemoChonkWeightLoadOptions {
    pub fn all() -> Self {
        Self {
            load_mtp: true,
            load_vision: true,
        }
    }
}

// ============================================================================
// Streaming Sharded / Single-File SafeTensors Reader
// ============================================================================

struct TensorLocation {
    shard_idx: usize,
    info: TensorInfo,
    abs_offset: u64,
}

struct SafetensorsIndexReader {
    files: Vec<File>,
    #[cfg(windows)]
    shard_paths: Vec<PathBuf>,
    locations: HashMap<String, TensorLocation>,
    fingerprint: [u8; 32],
}

/// Reusable host scratch buffers for streaming routed MXFP4 experts one tensor
/// at a time (`max ~816 MiB` total scratch across the entire 63 GB load!).
#[derive(Default)]
struct RoutedExpertScratch {
    u32_buf: Vec<u32>,
    u8_buf: Vec<u8>,
    /// Per-worker shard `File` handles on Windows so concurrent `seek_read` calls
    /// never serialize on a single synchronous kernel file-object lock.
    #[cfg(windows)]
    worker_files: Vec<Vec<Option<File>>>,
}

/// Upload raw host bytes directly into a CUDA device-resident leaf `MxArray`
/// via the persistent 4-slot pinned staging ring. Uses `sync_after_copy = true`
/// (`cudaEventSynchronize` on the isolated copy stream) so every returned leaf
/// tensor is immediately visible to MLX's compute stream and any eager/fallback
/// consumer without risking a cross-stream H2D race. Returns `Ok(None)` off
/// CUDA, for scalar/tiny `<= 8 B` tensors, or on fallback.
#[inline]
fn try_upload_cuda_pooled_bytes(
    bytes: &[u8],
    shape: &[i64],
    dtype: DType,
) -> Result<Option<MxArray>> {
    if active_backend() != ActiveBackend::CudaGpu || bytes.len() <= 8 {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_array_from_host_bytes_cuda_pooled(
            bytes.as_ptr().cast(),
            bytes.len(),
            shape.as_ptr(),
            shape.len(),
            dtype as i32,
            true,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "nemochonk::upload_cuda_pooled",
    )?))
}

#[inline]
fn flush_cuda_upload_stream() -> Result<()> {
    if active_backend() != ActiveBackend::CudaGpu {
        return Ok(());
    }
    if !unsafe { sys::mlx_cuda_flush_upload_stream() } {
        return Err(Error::from_reason(
            "nemochonk::weights: CUDA pooled upload stream flush failed",
        ));
    }
    Ok(())
}

/// RAII guard that drains any pending async CUDA H2D uploads and frees the
/// pinned upload staging ring when weight loading finishes or exits on error.
struct CudaUploadStagingGuard;

impl Drop for CudaUploadStagingGuard {
    fn drop(&mut self) {
        unsafe { sys::mlx_cuda_release_upload_staging() };
    }
}

/// Deferred per-block GPU evaluation batch for weight packing, concatenation,
/// and swizzling so we execute ONE `MxArray::eval_arrays` per decoder block
/// instead of syncing every projection.
#[derive(Default)]
struct WeightEvalBatch {
    arrays: Vec<MxArray>,
}

impl WeightEvalBatch {
    #[inline]
    fn push(&mut self, arr: &MxArray) {
        self.arrays.push(arr.clone());
    }

    fn flush(&mut self) -> Result<()> {
        flush_cuda_upload_stream()?;
        if !self.arrays.is_empty() {
            let refs: Vec<&MxArray> = self.arrays.iter().collect();
            MxArray::eval_arrays(&refs)?;
            self.arrays.clear();
        }
        Ok(())
    }
}

fn read_exact_at_file(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut remaining = buf;
        let mut pos = offset;
        while !remaining.is_empty() {
            let n = file.seek_read(remaining, pos)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF while reading safetensors slice",
                ));
            }
            pos = pos.checked_add(n as u64).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "file offset overflow")
            })?;
            remaining = &mut remaining[n..];
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(buf)
    }
}

const FULL_HASH_SHARD_THRESHOLD: u64 = 16 * 1024 * 1024; // 16 MiB
const FINGERPRINT_CHUNK_BYTES: usize = 64 * 1024; // 64 KiB
const FINGERPRINT_INTERIOR_WINDOWS: u64 = 16;

fn hash_file_stream_range(
    file: &File,
    hasher: &mut Sha256,
    mut offset: u64,
    mut remaining: u64,
    buf: &mut [u8],
    path: &Path,
) -> Result<()> {
    while remaining > 0 {
        let take = (remaining as usize).min(buf.len());
        read_exact_at_file(file, &mut buf[..take], offset).map_err(|e| {
            Error::from_reason(format!("Failed to hash range of {}: {e}", path.display()))
        })?;
        hasher.update(&buf[..take]);
        offset = offset
            .checked_add(take as u64)
            .ok_or_else(|| Error::from_reason("SafeTensors fingerprint offset overflow"))?;
        remaining -= take as u64;
    }
    Ok(())
}

fn open_regular_file(path: &Path, label: &str) -> Result<(File, u64)> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NONBLOCK);
    }
    let file = opts.open(path).map_err(|e| {
        Error::from_reason(format!("Failed to open {label} {}: {e}", path.display()))
    })?;
    let meta = file.metadata().map_err(|e| {
        Error::from_reason(format!("Failed to stat {label} {}: {e}", path.display()))
    })?;
    if !meta.file_type().is_file() {
        return Err(Error::from_reason(format!(
            "Refusing to load non-regular {label} {}",
            path.display()
        )));
    }
    Ok((file, meta.len()))
}

fn validate_shard_relative_path(shard: &str, index_path: &Path) -> Result<()> {
    if shard.is_empty() || shard.contains('\0') {
        return Err(Error::from_reason(format!(
            "Safetensors index {} contains invalid empty or NUL shard path",
            index_path.display()
        )));
    }
    let rel = Path::new(shard);
    if rel.is_absolute() || shard.starts_with('/') || shard.starts_with('\\') {
        return Err(Error::from_reason(format!(
            "Safetensors index {} contains absolute shard path '{shard}'",
            index_path.display()
        )));
    }
    let mut has_normal = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::from_reason(format!(
                    "Safetensors index {} contains disallowed shard path '{shard}'",
                    index_path.display()
                )));
            }
        }
    }
    if !has_normal {
        return Err(Error::from_reason(format!(
            "Safetensors index {} contains invalid shard path '{shard}'",
            index_path.display()
        )));
    }
    Ok(())
}

fn hash_optional_tokenizer_file(
    model_dir: &Path,
    hasher: &mut Sha256,
    buf: &mut [u8],
) -> Result<()> {
    let tekken_path = model_dir.join("tekken.json");
    if tekken_path.is_file() {
        let (file, file_len) = open_regular_file(&tekken_path, "tokenizer file")?;
        let mut tok_hasher = Sha256::new();
        hash_file_stream_range(&file, &mut tok_hasher, 0, file_len, buf, &tekken_path)?;
        let tok_digest = tok_hasher.finalize();
        hasher.update(b"tekken.json\0");
        hasher.update(file_len.to_le_bytes());
        hasher.update(tok_digest);
        return Ok(());
    }
    let tok_json_path = model_dir.join("tokenizer.json");
    if tok_json_path.is_file() {
        let (file, file_len) = open_regular_file(&tok_json_path, "tokenizer file")?;
        let mut tok_hasher = Sha256::new();
        hash_file_stream_range(&file, &mut tok_hasher, 0, file_len, buf, &tok_json_path)?;
        let tok_digest = tok_hasher.finalize();
        hasher.update(b"tokenizer.json\0");
        hasher.update(file_len.to_le_bytes());
        hasher.update(tok_digest);
        return Ok(());
    }
    hasher.update(b"no-tokenizer\0");
    Ok(())
}

fn hash_shard_into_fingerprint(
    file: &File,
    path: &Path,
    file_len: u64,
    header_len: u64,
    data_offset: u64,
    hasher: &mut Sha256,
    buf: &mut [u8],
) -> Result<()> {
    let name_str = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("shard.safetensors");
    hasher.update((name_str.len() as u64).to_le_bytes());
    hasher.update(name_str.as_bytes());
    hasher.update(file_len.to_le_bytes());
    hasher.update(header_len.to_le_bytes());

    if data_offset > file_len {
        return Err(Error::from_reason(format!(
            "SafeTensors header offset {data_offset} exceeds file length {file_len} in {}",
            path.display()
        )));
    }
    // Always hash the complete SafeTensors JSON header `[8 .. data_offset]`.
    hash_file_stream_range(file, hasher, 8, header_len, buf, path)?;

    let payload_len = file_len - data_offset;
    let win_u64 = FINGERPRINT_CHUNK_BYTES as u64;
    let sampled_total = win_u64.saturating_mul(FINGERPRINT_INTERIOR_WINDOWS + 2);
    if file_len <= FULL_HASH_SHARD_THRESHOLD || payload_len <= sampled_total {
        hasher.update(b"payload-full\0");
        hash_file_stream_range(file, hasher, data_offset, payload_len, buf, path)?;
    } else {
        hasher.update(b"payload-sampled-18x64k\0");
        // Head 64 KiB of the tensor payload region.
        hasher.update(data_offset.to_le_bytes());
        hash_file_stream_range(file, hasher, data_offset, win_u64, buf, path)?;

        // 16 evenly-spaced 64 KiB payload windows spanning `[data_offset .. file_len]`.
        let max_off = file_len - win_u64;
        let span = max_off - data_offset;
        let denom = FINGERPRINT_INTERIOR_WINDOWS + 1;
        for idx in 0..FINGERPRINT_INTERIOR_WINDOWS {
            let win_off = data_offset + ((span as u128 * (idx + 1) as u128) / denom as u128) as u64;
            hasher.update(win_off.to_le_bytes());
            hash_file_stream_range(file, hasher, win_off, win_u64, buf, path)?;
        }

        // Tail 64 KiB of the tensor payload region.
        hasher.update(max_off.to_le_bytes());
        hash_file_stream_range(file, hasher, max_off, win_u64, buf, path)?;
    }
    Ok(())
}

impl SafetensorsIndexReader {
    fn open(model_dir: &Path, config_bytes: &[u8]) -> Result<Self> {
        let shard_paths = discover_safetensors_shards(model_dir)?;
        let mut hasher = Sha256::new();
        let mut hash_buf = vec![0u8; FINGERPRINT_CHUNK_BYTES];
        hasher.update(b"nemochonk-v2\0");
        hasher.update((config_bytes.len() as u64).to_le_bytes());
        hasher.update(config_bytes);
        hash_optional_tokenizer_file(model_dir, &mut hasher, &mut hash_buf)?;

        let mut files = Vec::with_capacity(shard_paths.len());
        let mut locations: HashMap<String, TensorLocation> = HashMap::new();

        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let (mut file, file_len) = open_regular_file(path, "safetensors shard")?;

            // Parse header metadata (resets seek to 0 internally).
            let st = SafeTensorsFile::load_from_file(&mut file)?;
            // Recover exact data_offset = 8 + header_len from the 8-byte header length prefix.
            let mut header_len_bytes = [0u8; 8];
            read_exact_at_file(&file, &mut header_len_bytes, 0).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to read header len of {}: {e}",
                    path.display()
                ))
            })?;
            let header_len = u64::from_le_bytes(header_len_bytes);
            let data_offset = 8u64
                .checked_add(header_len)
                .ok_or_else(|| Error::from_reason("SafeTensors header length overflow"))?;

            // Bind shard filename, size, complete header, and tensor payload bytes.
            hash_shard_into_fingerprint(
                &file,
                path,
                file_len,
                header_len,
                data_offset,
                &mut hasher,
                &mut hash_buf,
            )?;

            for (name, info) in st.tensors {
                let abs_offset = data_offset
                    .checked_add(info.data_offsets[0] as u64)
                    .ok_or_else(|| {
                        Error::from_reason(format!("SafeTensors offset overflow for {name}"))
                    })?;
                locations.insert(
                    name,
                    TensorLocation {
                        shard_idx,
                        info,
                        abs_offset,
                    },
                );
            }
            files.push(file);
        }

        let digest = hasher.finalize();
        let mut fingerprint = [0u8; 32];
        fingerprint.copy_from_slice(&digest);

        Ok(Self {
            files,
            #[cfg(windows)]
            shard_paths,
            locations,
            fingerprint,
        })
    }

    #[inline]
    fn has(&self, name: &str) -> bool {
        self.locations.contains_key(name)
    }

    fn get_loc(&self, name: &str) -> Result<&TensorLocation> {
        self.locations
            .get(name)
            .ok_or_else(|| Error::from_reason(format!("Missing NemoChonk tensor {name:?}")))
    }

    fn load_tensor(&self, name: &str) -> Result<MxArray> {
        let loc = self.get_loc(name)?;
        let byte_size = loc.info.byte_size();
        let shape: Vec<i64> = loc.info.shape.iter().map(|&d| d as i64).collect();
        let file = &self.files[loc.shard_idx];

        match loc.info.dtype {
            SafeTensorDType::BF16 => {
                let numel = loc.info.numel();
                let mut buf = vec![0u16; numel];
                read_u16_slice_at(file, &mut buf, loc.abs_offset, name)?;
                let raw_bytes = unsafe {
                    std::slice::from_raw_parts(
                        buf.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(buf.as_slice()),
                    )
                };
                if let Some(arr) = try_upload_cuda_pooled_bytes(raw_bytes, &shape, DType::BFloat16)?
                {
                    return Ok(arr);
                }
                MxArray::from_bfloat16(&buf, &shape)
            }
            SafeTensorDType::F16 => {
                let numel = loc.info.numel();
                let mut buf = vec![0u16; numel];
                read_u16_slice_at(file, &mut buf, loc.abs_offset, name)?;
                let raw_bytes = unsafe {
                    std::slice::from_raw_parts(
                        buf.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(buf.as_slice()),
                    )
                };
                if let Some(arr) = try_upload_cuda_pooled_bytes(raw_bytes, &shape, DType::Float16)?
                {
                    return Ok(arr);
                }
                MxArray::from_float16(&buf, &shape)
            }
            SafeTensorDType::F32 => {
                let numel = loc.info.numel();
                let mut buf = vec![0f32; numel];
                read_f32_slice_at(file, &mut buf, loc.abs_offset, name)?;
                let raw_bytes = unsafe {
                    std::slice::from_raw_parts(
                        buf.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(buf.as_slice()),
                    )
                };
                if let Some(arr) = try_upload_cuda_pooled_bytes(raw_bytes, &shape, DType::Float32)?
                {
                    return Ok(arr);
                }
                MxArray::from_float32(&buf, &shape)
            }
            SafeTensorDType::U8 | SafeTensorDType::F8_E4M3 => {
                let mut buf = vec![0u8; byte_size];
                read_exact_at_file(file, &mut buf, loc.abs_offset).map_err(|e| {
                    Error::from_reason(format!("Failed to read tensor {name}: {e}"))
                })?;
                if let Some(arr) = try_upload_cuda_pooled_bytes(&buf, &shape, DType::Uint8)? {
                    return Ok(arr);
                }
                MxArray::from_uint8(&buf, &shape)
            }
            SafeTensorDType::U32 => {
                let numel = loc.info.numel();
                let mut buf = vec![0u32; numel];
                read_u32_slice_at(file, &mut buf, loc.abs_offset, name)?;
                let raw_bytes = unsafe {
                    std::slice::from_raw_parts(
                        buf.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(buf.as_slice()),
                    )
                };
                if let Some(arr) = try_upload_cuda_pooled_bytes(raw_bytes, &shape, DType::Uint32)? {
                    return Ok(arr);
                }
                MxArray::from_uint32(&buf, &shape)
            }
            SafeTensorDType::I32 => {
                let numel = loc.info.numel();
                let mut buf = vec![0i32; numel];
                read_i32_slice_at(file, &mut buf, loc.abs_offset, name)?;
                let raw_bytes = unsafe {
                    std::slice::from_raw_parts(
                        buf.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(buf.as_slice()),
                    )
                };
                if let Some(arr) = try_upload_cuda_pooled_bytes(raw_bytes, &shape, DType::Int32)? {
                    return Ok(arr);
                }
                MxArray::from_int32(&buf, &shape)
            }
            SafeTensorDType::I8 => {
                let mut buf = vec![0u8; byte_size];
                read_exact_at_file(file, &mut buf, loc.abs_offset).map_err(|e| {
                    Error::from_reason(format!("Failed to read tensor {name}: {e}"))
                })?;
                if let Some(arr) = try_upload_cuda_pooled_bytes(&buf, &shape, DType::Int8)? {
                    return Ok(arr);
                }
                let i8_slice: &[i8] =
                    unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<i8>(), buf.len()) };
                MxArray::from_int8(i8_slice, &shape)
            }
            ref other => Err(Error::from_reason(format!(
                "Unsupported safetensors dtype {other:?} for NemoChonk tensor {name}"
            ))),
        }
    }

    fn load_bf16(&self, name: &str, batch: &mut WeightEvalBatch) -> Result<MxArray> {
        let arr = self.load_tensor(name)?;
        if arr.dtype()? == DType::BFloat16 {
            Ok(arr)
        } else {
            let cast = arr.astype(DType::BFloat16)?;
            batch.push(&cast);
            Ok(cast)
        }
    }

    fn load_f32(&self, name: &str, batch: &mut WeightEvalBatch) -> Result<MxArray> {
        let arr = self.load_tensor(name)?;
        if arr.dtype()? == DType::Float32 {
            Ok(arr)
        } else {
            let cast = arr.astype(DType::Float32)?;
            batch.push(&cast);
            Ok(cast)
        }
    }

    fn load_optional_f32(
        &self,
        name: &str,
        batch: &mut WeightEvalBatch,
    ) -> Result<Option<MxArray>> {
        if self.has(name) {
            Ok(Some(self.load_f32(name, batch)?))
        } else {
            Ok(None)
        }
    }

    fn load_linear(&self, base: &str, batch: &mut WeightEvalBatch) -> Result<NemoChonkLinear> {
        let w = self.load_bf16(&format!("{base}.weight"), batch)?;
        let qs = self.load_optional_f32(&format!("{base}.qscale_weight"), batch)?;
        NemoChonkLinear::from_bf16_and_optional_scale_deferred(w, qs, batch)
    }

    fn load_concat_linear(
        &self,
        bases: &[String],
        batch: &mut WeightEvalBatch,
    ) -> Result<NemoChonkLinear> {
        let mut ws = Vec::with_capacity(bases.len());
        let mut qscales = Vec::with_capacity(bases.len());
        for b in bases {
            ws.push(self.load_bf16(&format!("{b}.weight"), batch)?);
            qscales.push(self.load_optional_f32(&format!("{b}.qscale_weight"), batch)?);
        }
        NemoChonkLinear::from_concat_bf16_and_optional_scales_deferred(ws, qscales, batch)
    }

    fn load_concat_bf16(
        &self,
        names: &[String],
        axis: i32,
        batch: &mut WeightEvalBatch,
    ) -> Result<MxArray> {
        let mut tensors = Vec::with_capacity(names.len());
        for n in names {
            tensors.push(self.load_bf16(n, batch)?);
        }
        let refs: Vec<&MxArray> = tensors.iter().collect();
        let out = MxArray::concatenate_many(refs, Some(axis))?;
        batch.push(&out);
        Ok(out)
    }

    fn load_wide_conn(
        &self,
        prefix: &str,
        kind: &str,
        batch: &mut WeightEvalBatch,
    ) -> Result<NemoChonkWideConnWeights> {
        let read_logit = self.load_f32(
            &format!("{prefix}.{kind}_connection.reader.read_logit"),
            batch,
        )?;
        let write_logit = self.load_f32(
            &format!("{prefix}.{kind}_connection.writer.write_logit"),
            batch,
        )?;
        let retention_logit = self.load_f32(
            &format!("{prefix}.{kind}_connection.writer.discount.retention_logit"),
            batch,
        )?;
        Ok(NemoChonkWideConnWeights {
            read_logit,
            write_logit,
            retention_logit,
        })
    }

    /// Stream all `num_experts` MXFP4 weights (`w1.weight`, `w1.weight_scale`,
    /// `w2.weight`, `w2.weight_scale`) DIRECTLY from safetensors files into 4
    /// contiguous `MxArray`s via sequential `pread` with ZERO intermediate per-expert
    /// `MxArray`s and at most one reusable host buffer alive at a time.
    fn load_mxfp4_experts(
        &self,
        prefix: &str,
        moe: &MoeConfig,
        scratch: &mut RoutedExpertScratch,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        let e = moe.num_experts;
        let i_exp = moe.expert_hidden_dim;
        let d_lat = moe.expert_latent_dim;
        if !i_exp.is_multiple_of(32) || !d_lat.is_multiple_of(32) {
            return Err(Error::from_reason(format!(
                "MXFP4 routed experts require expert_hidden_dim ({i_exp}) and expert_latent_dim ({d_lat}) divisible by 32"
            )));
        }

        let w1_q = self.stream_experts_u32(
            prefix,
            e,
            "w1.weight",
            &[e as i64, i_exp as i64, (d_lat / 8) as i64],
            i_exp * (d_lat / 2),
            scratch,
        )?;
        let w1_s = self.stream_experts_u8(
            prefix,
            e,
            "w1.weight_scale",
            &[e as i64, i_exp as i64, (d_lat / 32) as i64],
            i_exp * (d_lat / 32),
            scratch,
        )?;
        let w2_q = self.stream_experts_u32(
            prefix,
            e,
            "w2.weight",
            &[e as i64, d_lat as i64, (i_exp / 8) as i64],
            d_lat * (i_exp / 2),
            scratch,
        )?;
        let w2_s = self.stream_experts_u8(
            prefix,
            e,
            "w2.weight_scale",
            &[e as i64, d_lat as i64, (i_exp / 32) as i64],
            d_lat * (i_exp / 32),
            scratch,
        )?;
        Ok((w1_q, w1_s, w2_q, w2_s))
    }

    fn stream_experts_u32(
        &self,
        prefix: &str,
        num_experts: usize,
        suffix: &str,
        shape: &[i64],
        expert_bytes: usize,
        scratch: &mut RoutedExpertScratch,
    ) -> Result<MxArray> {
        let expert_u32s = expert_bytes / 4;
        let total_u32s = num_experts
            .checked_mul(expert_u32s)
            .ok_or_else(|| Error::from_reason("MXFP4 expert u32 buffer overflow"))?;
        scratch.u32_buf.resize(total_u32s, 0u32);

        // Plan and sort reads by (shard_idx, abs_offset) for sequential SSD I/O,
        // then dispatch across up to 8 worker threads for high NVMe queue depth.
        let mut plan: Vec<(usize, usize, u64)> = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let name = format!("{prefix}.experts.{e}.{suffix}");
            let loc = self.get_loc(&name)?;
            if loc.info.byte_size() != expert_bytes {
                return Err(Error::from_reason(format!(
                    "MXFP4 tensor {name}: expected {expert_bytes} bytes, got {}",
                    loc.info.byte_size()
                )));
            }
            if !matches!(loc.info.dtype, SafeTensorDType::U8 | SafeTensorDType::U32) {
                return Err(Error::from_reason(format!(
                    "MXFP4 tensor {name}: expected U8 or U32, got {:?}",
                    loc.info.dtype
                )));
            }
            plan.push((e, loc.shard_idx, loc.abs_offset));
        }

        let buf = &mut scratch.u32_buf;
        let mut jobs: Vec<((usize, u64), usize, &mut [u32])> = plan
            .into_iter()
            .zip(buf[..total_u32s].chunks_exact_mut(expert_u32s))
            .map(|((e, shard_idx, offset), dst)| ((shard_idx, offset), e, dst))
            .collect();
        jobs.sort_unstable_by_key(|&(key, _, _)| key);

        let workers = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4)
            .min(jobs.len().max(1));
        if workers <= 1 || jobs.len() < 16 {
            let files = &self.files;
            for ((shard_idx, offset), e, dst) in jobs {
                read_u32_slice_at(
                    &files[shard_idx],
                    dst,
                    offset,
                    &format!("{prefix}.experts.{e}.{suffix}"),
                )?;
            }
        } else {
            let chunk_size = jobs.len().div_ceil(workers);
            #[cfg(windows)]
            {
                let num_shards = self.shard_paths.len();
                let worker_files = &mut scratch.worker_files;
                if worker_files.len() < workers {
                    worker_files.resize_with(workers, || (0..num_shards).map(|_| None).collect());
                }
                for wf in worker_files.iter_mut().take(workers) {
                    if wf.len() < num_shards {
                        wf.resize_with(num_shards, || None);
                    }
                }
                let shard_paths = &self.shard_paths;
                std::thread::scope(|scope| -> Result<()> {
                    let mut handles = Vec::with_capacity(workers);
                    for (chunk, my_files) in
                        jobs.chunks_mut(chunk_size).zip(worker_files.iter_mut())
                    {
                        handles.push(scope.spawn(move || -> Result<()> {
                            for &mut ((shard_idx, offset), e, ref mut dst) in chunk.iter_mut() {
                                let file: &File = match &mut my_files[shard_idx] {
                                    Some(f) => f,
                                    slot @ None => {
                                        let (opened, _) = open_regular_file(
                                            &shard_paths[shard_idx],
                                            "safetensors shard",
                                        )?;
                                        slot.insert(opened)
                                    }
                                };
                                read_u32_slice_at(
                                    file,
                                    dst,
                                    offset,
                                    &format!("{prefix}.experts.{e}.{suffix}"),
                                )?;
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        h.join().map_err(|_| {
                            Error::from_reason("MXFP4 expert reader thread panicked")
                        })??;
                    }
                    Ok(())
                })?;
            }
            #[cfg(not(windows))]
            {
                let files = &self.files;
                std::thread::scope(|scope| -> Result<()> {
                    let mut handles = Vec::with_capacity(workers);
                    for chunk in jobs.chunks_mut(chunk_size) {
                        handles.push(scope.spawn(move || -> Result<()> {
                            for &mut ((shard_idx, offset), e, ref mut dst) in chunk.iter_mut() {
                                read_u32_slice_at(
                                    &files[shard_idx],
                                    dst,
                                    offset,
                                    &format!("{prefix}.experts.{e}.{suffix}"),
                                )?;
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        h.join().map_err(|_| {
                            Error::from_reason("MXFP4 expert reader thread panicked")
                        })??;
                    }
                    Ok(())
                })?;
            }
        }

        let raw_bytes = unsafe {
            std::slice::from_raw_parts(
                scratch.u32_buf.as_ptr().cast::<u8>(),
                total_u32s * std::mem::size_of::<u32>(),
            )
        };
        if let Some(arr) = try_upload_cuda_pooled_bytes(raw_bytes, shape, DType::Uint32)? {
            return Ok(arr);
        }
        MxArray::from_uint32(&scratch.u32_buf[..total_u32s], shape)
    }

    fn stream_experts_u8(
        &self,
        prefix: &str,
        num_experts: usize,
        suffix: &str,
        shape: &[i64],
        expert_bytes: usize,
        scratch: &mut RoutedExpertScratch,
    ) -> Result<MxArray> {
        let total_bytes = num_experts
            .checked_mul(expert_bytes)
            .ok_or_else(|| Error::from_reason("MXFP4 expert scale buffer overflow"))?;
        scratch.u8_buf.resize(total_bytes, 0u8);

        let mut plan: Vec<(usize, usize, u64)> = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let name = format!("{prefix}.experts.{e}.{suffix}");
            let loc = self.get_loc(&name)?;
            if loc.info.byte_size() != expert_bytes {
                return Err(Error::from_reason(format!(
                    "MXFP4 scale tensor {name}: expected {expert_bytes} bytes, got {}",
                    loc.info.byte_size()
                )));
            }
            if !matches!(loc.info.dtype, SafeTensorDType::U8) {
                return Err(Error::from_reason(format!(
                    "MXFP4 scale tensor {name}: expected U8, got {:?}",
                    loc.info.dtype
                )));
            }
            plan.push((e, loc.shard_idx, loc.abs_offset));
        }

        let buf = &mut scratch.u8_buf;
        let mut jobs: Vec<((usize, u64), usize, &mut [u8])> = plan
            .into_iter()
            .zip(buf[..total_bytes].chunks_exact_mut(expert_bytes))
            .map(|((e, shard_idx, offset), dst)| ((shard_idx, offset), e, dst))
            .collect();
        jobs.sort_unstable_by_key(|&(key, _, _)| key);

        let workers = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4)
            .min(jobs.len().max(1));
        if workers <= 1 || jobs.len() < 16 {
            let files = &self.files;
            for ((shard_idx, offset), e, dst) in jobs {
                read_exact_at_file(&files[shard_idx], dst, offset).map_err(|err| {
                    Error::from_reason(format!(
                        "Failed to read {prefix}.experts.{e}.{suffix}: {err}"
                    ))
                })?;
            }
        } else {
            let chunk_size = jobs.len().div_ceil(workers);
            #[cfg(windows)]
            {
                let num_shards = self.shard_paths.len();
                let worker_files = &mut scratch.worker_files;
                if worker_files.len() < workers {
                    worker_files.resize_with(workers, || (0..num_shards).map(|_| None).collect());
                }
                for wf in worker_files.iter_mut().take(workers) {
                    if wf.len() < num_shards {
                        wf.resize_with(num_shards, || None);
                    }
                }
                let shard_paths = &self.shard_paths;
                std::thread::scope(|scope| -> Result<()> {
                    let mut handles = Vec::with_capacity(workers);
                    for (chunk, my_files) in
                        jobs.chunks_mut(chunk_size).zip(worker_files.iter_mut())
                    {
                        handles.push(scope.spawn(move || -> Result<()> {
                            for &mut ((shard_idx, offset), e, ref mut dst) in chunk.iter_mut() {
                                let file: &File = match &mut my_files[shard_idx] {
                                    Some(f) => f,
                                    slot @ None => {
                                        let (opened, _) = open_regular_file(
                                            &shard_paths[shard_idx],
                                            "safetensors shard",
                                        )?;
                                        slot.insert(opened)
                                    }
                                };
                                read_exact_at_file(file, dst, offset).map_err(|err| {
                                    Error::from_reason(format!(
                                        "Failed to read {prefix}.experts.{e}.{suffix}: {err}"
                                    ))
                                })?;
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        h.join().map_err(|_| {
                            Error::from_reason("MXFP4 scale reader thread panicked")
                        })??;
                    }
                    Ok(())
                })?;
            }
            #[cfg(not(windows))]
            {
                let files = &self.files;
                std::thread::scope(|scope| -> Result<()> {
                    let mut handles = Vec::with_capacity(workers);
                    for chunk in jobs.chunks_mut(chunk_size) {
                        handles.push(scope.spawn(move || -> Result<()> {
                            for &mut ((shard_idx, offset), e, ref mut dst) in chunk.iter_mut() {
                                read_exact_at_file(&files[shard_idx], dst, offset).map_err(
                                    |err| {
                                        Error::from_reason(format!(
                                            "Failed to read {prefix}.experts.{e}.{suffix}: {err}"
                                        ))
                                    },
                                )?;
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        h.join().map_err(|_| {
                            Error::from_reason("MXFP4 scale reader thread panicked")
                        })??;
                    }
                    Ok(())
                })?;
            }
        }

        if let Some(arr) =
            try_upload_cuda_pooled_bytes(&scratch.u8_buf[..total_bytes], shape, DType::Uint8)?
        {
            return Ok(arr);
        }
        MxArray::from_uint8(&scratch.u8_buf[..total_bytes], shape)
    }
}

const MAX_SAFETENSORS_INDEX_BYTES: u64 = 64 * 1024 * 1024;

fn discover_safetensors_shards(model_dir: &Path) -> Result<Vec<PathBuf>> {
    for index_name in [
        "consolidated.safetensors.index.json",
        "model.safetensors.index.json",
    ] {
        let index_path = model_dir.join(index_name);
        if std::fs::symlink_metadata(&index_path).is_ok() {
            let (file, file_len) = open_regular_file(&index_path, "safetensors index")?;
            if file_len > MAX_SAFETENSORS_INDEX_BYTES {
                return Err(Error::from_reason(format!(
                    "Safetensors index {} exceeds max size ({file_len} > {MAX_SAFETENSORS_INDEX_BYTES} bytes)",
                    index_path.display()
                )));
            }
            let mut bytes = Vec::with_capacity((file_len as usize).min(1024 * 1024));
            file.take(MAX_SAFETENSORS_INDEX_BYTES + 1)
                .read_to_end(&mut bytes)
                .map_err(|e| {
                    Error::from_reason(format!(
                        "Failed to read safetensors index {}: {e}",
                        index_path.display()
                    ))
                })?;
            if bytes.len() as u64 > MAX_SAFETENSORS_INDEX_BYTES {
                return Err(Error::from_reason(format!(
                    "Safetensors index {} exceeded max size during read (> {MAX_SAFETENSORS_INDEX_BYTES} bytes)",
                    index_path.display()
                )));
            }
            let val: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to parse safetensors index {}: {e}",
                    index_path.display()
                ))
            })?;
            let weight_map = val
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "Safetensors index {} missing weight_map object",
                        index_path.display()
                    ))
                })?;
            let mut unique = BTreeSet::new();
            for shard in weight_map.values() {
                let Some(s) = shard.as_str() else {
                    return Err(Error::from_reason(format!(
                        "Safetensors index {} contains non-string shard entry",
                        index_path.display()
                    )));
                };
                validate_shard_relative_path(s, &index_path)?;
                unique.insert(s.to_string());
            }
            if unique.is_empty() {
                return Err(Error::from_reason(format!(
                    "Safetensors index {} lists no shards",
                    index_path.display()
                )));
            }
            return Ok(unique.into_iter().map(|s| model_dir.join(s)).collect());
        }
    }

    for single_name in ["consolidated.safetensors", "model.safetensors"] {
        let p = model_dir.join(single_name);
        if std::fs::symlink_metadata(&p).is_ok() {
            return Ok(vec![p]);
        }
    }

    // Fallback: collect all `.safetensors` files in `model_dir` in sorted order.
    let mut found = Vec::new();
    let entries = std::fs::read_dir(model_dir).map_err(|e| {
        Error::from_reason(format!(
            "Failed to read model directory {}: {e}",
            model_dir.display()
        ))
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| Error::from_reason(format!("Dir entry error: {e}")))?;
        let p = entry.path();
        if p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext == "safetensors")
        {
            found.push(p);
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(Error::from_reason(format!(
            "No safetensors files found in {}",
            model_dir.display()
        )));
    }
    Ok(found)
}

#[inline]
fn read_u16_slice_at(file: &File, dst: &mut [u16], offset: u64, name: &str) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
        let byte_slice = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(dst),
            )
        };
        read_exact_at_file(file, byte_slice, offset)
            .map_err(|e| Error::from_reason(format!("Failed to read {name}: {e}")))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut raw = vec![0u8; dst.len() * 2];
        read_exact_at_file(file, &mut raw, offset)
            .map_err(|e| Error::from_reason(format!("Failed to read {name}: {e}")))?;
        for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(2)) {
            *out = u16::from_le_bytes([chunk[0], chunk[1]]);
        }
        Ok(())
    }
}

#[inline]
fn read_u32_slice_at(file: &File, dst: &mut [u32], offset: u64, name: &str) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
        let byte_slice = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(dst),
            )
        };
        read_exact_at_file(file, byte_slice, offset)
            .map_err(|e| Error::from_reason(format!("Failed to read {name}: {e}")))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut raw = vec![0u8; dst.len() * 4];
        read_exact_at_file(file, &mut raw, offset)
            .map_err(|e| Error::from_reason(format!("Failed to read {name}: {e}")))?;
        for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
            *out = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    }
}

#[inline]
fn read_f32_slice_at(file: &File, dst: &mut [f32], offset: u64, name: &str) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
        let byte_slice = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(dst),
            )
        };
        read_exact_at_file(file, byte_slice, offset)
            .map_err(|e| Error::from_reason(format!("Failed to read {name}: {e}")))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut raw = vec![0u8; dst.len() * 4];
        read_exact_at_file(file, &mut raw, offset)
            .map_err(|e| Error::from_reason(format!("Failed to read {name}: {e}")))?;
        for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
            *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    }
}

#[inline]
fn read_i32_slice_at(file: &File, dst: &mut [i32], offset: u64, name: &str) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
        let byte_slice = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(dst),
            )
        };
        read_exact_at_file(file, byte_slice, offset)
            .map_err(|e| Error::from_reason(format!("Failed to read {name}: {e}")))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut raw = vec![0u8; dst.len() * 4];
        read_exact_at_file(file, &mut raw, offset)
            .map_err(|e| Error::from_reason(format!("Failed to read {name}: {e}")))?;
        for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
            *out = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    }
}

// ============================================================================
// High-Level Streaming Weight Loader
// ============================================================================

impl NemoChonkWeights {
    /// Load all NemoChonk weights from `model_dir` using low-peak-RAM block-by-block
    /// streaming I/O, fused weight concatenation, GPU MXFP8 trunk packing, and
    /// zero-copy routed MXFP4 expert streaming.
    pub fn load_from_dir(
        model_dir: &Path,
        config: &NemoChonkConfig,
        opts: &NemoChonkWeightLoadOptions,
    ) -> Result<Self> {
        let config_bytes = std::fs::read(model_dir.join("params.json"))
            .or_else(|_| std::fs::read(model_dir.join("config.json")))
            .unwrap_or_default();
        let reader = SafetensorsIndexReader::open(model_dir, &config_bytes)?;
        let _upload_staging_guard = CudaUploadStagingGuard;

        let mut scratch = RoutedExpertScratch::default();
        let mut eval_batch = WeightEvalBatch::default();
        let mut any_mxfp8 = false;

        // 1. Embeddings
        let emb_name = if reader.has("tok_embeddings.weight") {
            "tok_embeddings.weight"
        } else {
            "mm_embeddings.tok_embeddings.weight"
        };
        let tok_embeddings = reader.load_bf16(emb_name, &mut eval_batch)?;
        eval_batch.flush()?;

        // 2. Decoder trunk blocks (streamed block-by-block, 1 batched GPU eval per block)
        let mut blocks = Vec::with_capacity(config.blocks.len());
        let cuda_trim_weights =
            !crate::accelerator::host_has_metal() && crate::accelerator::cuda_ops_available();
        const CUDA_WEIGHT_LOAD_TRIM_HIGH_WATER: u64 = 512u64 << 20;
        let maybe_trim_cuda_weight_cache = || {
            if cuda_trim_weights
                && crate::array::memory::cache_memory_bytes() > CUDA_WEIGHT_LOAD_TRIM_HIGH_WATER
            {
                let _ = crate::array::memory::trim_cache(0);
            }
        };

        for &spec in &config.blocks {
            let block = load_decoder_block(
                &reader,
                config,
                spec,
                &mut scratch,
                &mut eval_batch,
                &mut any_mxfp8,
            )?;
            eval_batch.flush()?;
            blocks.push(block);
            maybe_trim_cuda_weight_cache();
        }

        // 3. Final wide-residual readout, norm, and LM head
        let wide_readout_logit =
            reader.load_f32("wide_residual_readout.read_logit", &mut eval_batch)?;
        let norm_w = reader.load_bf16("norm.weight", &mut eval_batch)?;
        let lm_head_w = if reader.has("output.weight") {
            reader.load_bf16("output.weight", &mut eval_batch)?
        } else if config.tied_embeddings {
            tok_embeddings.clone()
        } else {
            return Err(Error::from_reason(
                "Missing output.weight and tied_embeddings is false",
            ));
        };
        eval_batch.flush()?;
        maybe_trim_cuda_weight_cache();

        // 4. Optional built-in MTP drafter (reuses `scratch` for its MXFP4 experts)
        let mtp = if opts.load_mtp && config.mtp.is_some() && reader.has("mtp_linear.weight") {
            let loaded = load_mtp_weights(
                &reader,
                config,
                &mut scratch,
                &mut eval_batch,
                &mut any_mxfp8,
            )?;
            eval_batch.flush()?;
            Some(loaded)
        } else {
            None
        };

        // 4b. Pack MXFP4 draft-only shadow `lm_head` when MTP is loaded (~0.43 GB vs 0.83 GB
        //     MXFP8; halves 3x draft LM head DRAM reads). Target verify and AR decode ALWAYS
        //     use full BF16 `lm_head_w`.
        let lm_head_k = usize::try_from(lm_head_w.shape_at(1)?).unwrap_or(0);
        let draft_lm_head_mxfp4 =
            if mtp.is_some() && lm_head_k >= 32 && lm_head_k.is_multiple_of(32) {
                let (w_q, w_s) = nc_kernels::quantize_mxfp4_lm_head(&lm_head_w)?;
                eval_batch.push(&w_q);
                eval_batch.push(&w_s);
                eval_batch.flush()?;
                Some((w_q, w_s))
            } else {
                None
            };

        // Drop host expert scratch BEFORE loading vision weights so peak RAM stays minimal.
        drop(scratch);
        maybe_trim_cuda_weight_cache();

        // 5. Optional Pixtral vision encoder
        let vision = if opts.load_vision
            && let Some(ref vc) = config.vision_encoder
            && reader.has("vision_encoder.patch_conv.weight")
        {
            let loaded = load_vision_weights(&reader, vc, &mut eval_batch)?;
            eval_batch.flush()?;
            Some(loaded)
        } else {
            None
        };

        // Ensure all remaining leaf H2D uploads are complete and release the pinned
        // upload staging ring before clearing MLX's allocator cache.
        eval_batch.flush()?;
        drop(_upload_staging_guard);

        // Release any MLX allocator cache left over from temporary BF16/qscale_weight buffers.
        crate::array::memory::clear_cache();

        let mut resident_bytes = tok_embeddings.nbytes()
            + wide_readout_logit.nbytes()
            + norm_w.nbytes()
            + blocks
                .iter()
                .map(NemoChonkBlockWeights::nbytes)
                .sum::<usize>()
            + mtp.as_ref().map_or(0, NemoChonkMtpWeights::nbytes)
            + vision.as_ref().map_or(0, NemoChonkVisionWeights::nbytes);
        if !config.tied_embeddings || reader.has("output.weight") {
            resident_bytes += lm_head_w.nbytes();
        }
        if let Some((ref w_q, ref w_s)) = draft_lm_head_mxfp4 {
            resident_bytes += w_q.nbytes() + w_s.nbytes();
        }

        Ok(Self {
            config: config.clone(),
            tok_embeddings,
            blocks,
            wide_readout_logit,
            norm_w,
            lm_head_w,
            draft_lm_head_mxfp4,
            mtp,
            vision,
            resident_bytes,
            checkpoint_fingerprint: reader.fingerprint,
            trunk_mxfp8: any_mxfp8,
        })
    }
}

fn load_decoder_block(
    reader: &SafetensorsIndexReader,
    config: &NemoChonkConfig,
    spec: BlockSpec,
    scratch: &mut RoutedExpertScratch,
    eval_batch: &mut WeightEvalBatch,
    any_mxfp8: &mut bool,
) -> Result<NemoChonkBlockWeights> {
    let mp = format!("layers.{}", spec.mixer_sublayer);
    let attn_conn = reader.load_wide_conn(&mp, "attention", eval_batch)?;
    let attention_norm_w = reader.load_bf16(&format!("{mp}.attention_norm.weight"), eval_batch)?;

    let mixer = match spec.mixer {
        MixerKind::Gdp => {
            NemoChonkBlockMixer::Gdp(load_gdp_weights(reader, &mp, config, eval_batch)?)
        }
        MixerKind::Dsa => {
            let dsa = load_dsa_weights(reader, &mp, spec.has_indexer(), eval_batch, any_mxfp8)?;
            NemoChonkBlockMixer::Dsa(dsa)
        }
    };

    let ffn = match spec.ffn {
        FfnKind::None => NemoChonkBlockFfn::None,
        FfnKind::Dense => {
            let fsub = spec.ffn_sublayer.unwrap_or(spec.mixer_sublayer);
            let fp = if reader.has(&format!("layers.{fsub}.ffn_norm.weight")) {
                format!("layers.{fsub}")
            } else {
                mp.clone()
            };
            let dense = load_dense_ffn_weights(reader, &fp, eval_batch, any_mxfp8)?;
            NemoChonkBlockFfn::Dense(dense)
        }
        FfnKind::Moe => {
            let moe_cfg = config.moe.as_ref().ok_or_else(|| {
                Error::from_reason("Missing moe config for MoE block during weight load")
            })?;
            // Under Megatron shortcut_moe_pos1, MoE weights live at `layers.{mixer_sublayer}`.
            // Fall back to `layers.{ffn_sublayer}` if present there instead.
            let moe_prefix = if reader.has(&format!("{mp}.gate.weight")) {
                mp.clone()
            } else if let Some(fsub) = spec.ffn_sublayer {
                format!("layers.{fsub}")
            } else {
                mp.clone()
            };
            let moe = load_moe_weights(
                reader,
                &moe_prefix,
                moe_cfg,
                true,
                moe_cfg.shortcut_moe_pos1,
                scratch,
                eval_batch,
                any_mxfp8,
            )?;
            NemoChonkBlockFfn::Moe(moe)
        }
    };

    Ok(NemoChonkBlockWeights {
        spec,
        attn_conn,
        attention_norm_w,
        mixer,
        ffn,
    })
}

fn load_gdp_weights(
    reader: &SafetensorsIndexReader,
    mp: &str,
    config: &NemoChonkConfig,
    eval_batch: &mut WeightEvalBatch,
) -> Result<NemoChonkGdpWeights> {
    let wqkv_gate_db = reader.load_concat_bf16(
        &[
            format!("{mp}.attention.wq.weight"),
            format!("{mp}.attention.wk.weight"),
            format!("{mp}.attention.wv.weight"),
            format!("{mp}.attention.wo_gate.weight"),
            format!("{mp}.attention.w_decay.weight"),
            format!("{mp}.attention.w_beta.weight"),
        ],
        0,
        eval_batch,
    )?;
    let conv_w = reader.load_concat_bf16(
        &[
            format!("{mp}.attention.q_conv1d.weight"),
            format!("{mp}.attention.k_conv1d.weight"),
            format!("{mp}.attention.v_conv1d.weight"),
        ],
        0,
        eval_batch,
    )?;
    let a_log = reader.load_f32(&format!("{mp}.attention.decay.A_log"), eval_batch)?;
    let dt_bias = reader.load_f32(&format!("{mp}.attention.decay.dt_bias"), eval_batch)?;
    let o_norm_w = reader.load_bf16(&format!("{mp}.attention.o_norm.weight"), eval_batch)?;
    let wo = reader.load_bf16(&format!("{mp}.attention.wo.weight"), eval_batch)?;

    NemoChonkGdpWeights::from_fused_deferred(
        wqkv_gate_db,
        config.gdp.qkv_gate_dim() as i64,
        config.gdp.decay_beta_dim() as i64,
        conv_w,
        a_log,
        dt_bias,
        o_norm_w,
        wo,
        eval_batch,
    )
}

fn load_dsa_weights(
    reader: &SafetensorsIndexReader,
    mp: &str,
    has_indexer: bool,
    eval_batch: &mut WeightEvalBatch,
    any_mxfp8: &mut bool,
) -> Result<NemoChonkDsaWeights> {
    let wqkv = reader.load_concat_linear(
        &[
            format!("{mp}.attention.wq"),
            format!("{mp}.attention.wk"),
            format!("{mp}.attention.wv"),
        ],
        eval_batch,
    )?;
    let wo = reader.load_linear(&format!("{mp}.attention.wo"), eval_batch)?;
    if wqkv.is_mxfp8() || wo.is_mxfp8() {
        *any_mxfp8 = true;
    }

    let indexer = if has_indexer && reader.has(&format!("{mp}.attention.indexer.wq_b.weight")) {
        let ip = format!("{mp}.attention.indexer");
        let q_input_norm_w = reader.load_bf16(&format!("{ip}.q_input_norm.weight"), eval_batch)?;
        let q_input_norm_b = reader.load_bf16(&format!("{ip}.q_input_norm.bias"), eval_batch)?;
        let wq_b = reader.load_linear(&format!("{ip}.wq_b"), eval_batch)?;
        if wq_b.is_mxfp8() {
            *any_mxfp8 = true;
        }
        let wk_wproj = reader.load_concat_bf16(
            &[
                format!("{ip}.wk.weight"),
                format!("{ip}.weights_proj.weight"),
            ],
            0,
            eval_batch,
        )?;
        let k_norm_w = reader.load_bf16(&format!("{ip}.k_norm.weight"), eval_batch)?;
        let k_norm_b = reader.load_bf16(&format!("{ip}.k_norm.bias"), eval_batch)?;
        Some(NemoChonkDsaIndexerWeights {
            q_input_norm_w,
            q_input_norm_b,
            wq_b,
            wk_wproj,
            k_norm_w,
            k_norm_b,
        })
    } else {
        None
    };

    Ok(NemoChonkDsaWeights { wqkv, wo, indexer })
}

fn load_dense_ffn_weights(
    reader: &SafetensorsIndexReader,
    fp: &str,
    eval_batch: &mut WeightEvalBatch,
    any_mxfp8: &mut bool,
) -> Result<NemoChonkDenseFfnWeights> {
    let ffn_conn = reader.load_wide_conn(fp, "ffn", eval_batch)?;
    let ffn_norm_w = reader.load_bf16(&format!("{fp}.ffn_norm.weight"), eval_batch)?;
    let w1_base = if reader.has(&format!("{fp}.ffn.ffn.w1.weight")) {
        format!("{fp}.ffn.ffn.w1")
    } else {
        format!("{fp}.feed_forward.w1")
    };
    let w2_base = if reader.has(&format!("{fp}.ffn.ffn.w2.weight")) {
        format!("{fp}.ffn.ffn.w2")
    } else {
        format!("{fp}.feed_forward.w2")
    };
    let w1 = reader.load_linear(&w1_base, eval_batch)?;
    let w2 = reader.load_linear(&w2_base, eval_batch)?;
    if w1.is_mxfp8() || w2.is_mxfp8() {
        *any_mxfp8 = true;
    }
    Ok(NemoChonkDenseFfnWeights {
        ffn_conn,
        ffn_norm_w,
        w1,
        w2,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_moe_weights(
    reader: &SafetensorsIndexReader,
    prefix: &str,
    moe_cfg: &MoeConfig,
    has_wide_conn: bool,
    has_shortcut: bool,
    scratch: &mut RoutedExpertScratch,
    eval_batch: &mut WeightEvalBatch,
    any_mxfp8: &mut bool,
) -> Result<NemoChonkMoeWeights> {
    let ffn_conn = if has_wide_conn {
        Some(reader.load_wide_conn(prefix, "ffn", eval_batch)?)
    } else {
        None
    };
    let ffn_norm_w = reader.load_bf16(&format!("{prefix}.ffn_norm.weight"), eval_batch)?;
    let shortcut_read_logit = if has_wide_conn && has_shortcut {
        Some(reader.load_f32(
            &format!("{prefix}.shortcut_moe_reader.read_logit"),
            eval_batch,
        )?)
    } else {
        None
    };
    let shortcut_pre_norm_w =
        if has_shortcut && reader.has(&format!("{prefix}.shortcut_moe_pre_norm.weight")) {
            Some(reader.load_bf16(
                &format!("{prefix}.shortcut_moe_pre_norm.weight"),
                eval_batch,
            )?)
        } else {
            None
        };

    let gate_w = reader.load_bf16(&format!("{prefix}.gate.weight"), eval_batch)?;
    let router_biases = reader.load_optional_f32(&format!("{prefix}.router_biases"), eval_batch)?;
    let down_proj_w = reader.load_bf16(
        &format!("{prefix}.routed_expert_down_proj.weight"),
        eval_batch,
    )?;
    let latent_norm_w =
        reader.load_bf16(&format!("{prefix}.routed_expert_norm.weight"), eval_batch)?;
    let up_proj_w = reader.load_bf16(
        &format!("{prefix}.routed_expert_up_proj.weight"),
        eval_batch,
    )?;

    let (w1_q, w1_s, w2_q, w2_s) = reader.load_mxfp4_experts(prefix, moe_cfg, scratch)?;

    let shared_w1 = reader.load_linear(&format!("{prefix}.shared_experts.w1"), eval_batch)?;
    let shared_w2 = reader.load_linear(&format!("{prefix}.shared_experts.w2"), eval_batch)?;
    if shared_w1.is_mxfp8() || shared_w2.is_mxfp8() {
        *any_mxfp8 = true;
    }

    Ok(NemoChonkMoeWeights {
        ffn_conn,
        ffn_norm_w,
        shortcut_read_logit,
        shortcut_pre_norm_w,
        gate_w,
        router_biases,
        down_proj_w,
        latent_norm_w,
        up_proj_w,
        w1_q,
        w1_s,
        w2_q,
        w2_s,
        shared_w1,
        shared_w2,
    })
}

fn load_mtp_weights(
    reader: &SafetensorsIndexReader,
    config: &NemoChonkConfig,
    scratch: &mut RoutedExpertScratch,
    eval_batch: &mut WeightEvalBatch,
    any_mxfp8: &mut bool,
) -> Result<NemoChonkMtpWeights> {
    let mtp_cfg = config
        .mtp
        .as_ref()
        .ok_or_else(|| Error::from_reason("Missing mtp config during MTP weight load"))?;

    let norm_e_w = if reader.has("mtp_norm_e.weight") {
        Some(reader.load_bf16("mtp_norm_e.weight", eval_batch)?)
    } else {
        None
    };
    let norm_h_w = if reader.has("mtp_norm_h.weight") {
        Some(reader.load_bf16("mtp_norm_h.weight", eval_batch)?)
    } else {
        None
    };
    let mtp_linear = reader.load_linear("mtp_linear", eval_batch)?;
    if mtp_linear.is_mxfp8() {
        *any_mxfp8 = true;
    }
    let norm_w = reader.load_bf16("mtp_norm.weight", eval_batch)?;

    let mut layers = Vec::with_capacity(mtp_cfg.n_layers);
    for li in 0..mtp_cfg.n_layers {
        let lp = format!("mtp_layers.{li}");
        let attention_norm_w =
            reader.load_bf16(&format!("{lp}.attention_norm.weight"), eval_batch)?;
        let dsa = load_dsa_weights(reader, &lp, mtp_cfg.dsa.is_some(), eval_batch, any_mxfp8)?;
        let ffn = if mtp_cfg.is_moe {
            let moe_cfg = config.moe.as_ref().ok_or_else(|| {
                Error::from_reason("MTP is_moe=true requires top-level moe config")
            })?;
            let moe = load_moe_weights(
                reader,
                &lp,
                moe_cfg,
                false,
                mtp_cfg.shortcut_moe,
                scratch,
                eval_batch,
                any_mxfp8,
            )?;
            NemoChonkMtpFfn::Moe(moe)
        } else {
            let ffn_norm_w = reader.load_bf16(&format!("{lp}.ffn_norm.weight"), eval_batch)?;
            let w1_base = if reader.has(&format!("{lp}.ffn.ffn.w1.weight")) {
                format!("{lp}.ffn.ffn.w1")
            } else {
                format!("{lp}.feed_forward.w1")
            };
            let w2_base = if reader.has(&format!("{lp}.ffn.ffn.w2.weight")) {
                format!("{lp}.ffn.ffn.w2")
            } else {
                format!("{lp}.feed_forward.w2")
            };
            let w1 = reader.load_linear(&w1_base, eval_batch)?;
            let w2 = reader.load_linear(&w2_base, eval_batch)?;
            NemoChonkMtpFfn::Dense { ffn_norm_w, w1, w2 }
        };
        layers.push(NemoChonkMtpLayerWeights::new_deferred(
            attention_norm_w,
            dsa,
            ffn,
            config,
            eval_batch,
        )?);
        eval_batch.flush()?;
    }

    Ok(NemoChonkMtpWeights {
        norm_e_w,
        norm_h_w,
        mtp_linear,
        norm_w,
        layers,
    })
}

fn load_vision_weights(
    reader: &SafetensorsIndexReader,
    vc: &super::config::VisionEncoderConfig,
    eval_batch: &mut WeightEvalBatch,
) -> Result<NemoChonkVisionWeights> {
    // Checkpoint layout: [out_c, in_c, kH, kW] -> transpose to [out_c, kH, kW, in_c]
    // and flatten to [out_c, kH * kW * in_c] for exact non-overlapping patch matmul.
    let patch_conv_raw = reader.load_bf16("vision_encoder.patch_conv.weight", eval_batch)?;
    let ps = patch_conv_raw.shape()?;
    if ps.len() != 4 {
        return Err(Error::from_reason(format!(
            "vision_encoder.patch_conv.weight expected 4D [O, C, kH, kW], got {:?}",
            ps.as_ref()
        )));
    }
    let out_c = ps[0];
    let in_c = ps[1];
    let kh = ps[2];
    let kw = ps[3];
    let patch_conv_w_flat = patch_conv_raw
        .transpose(Some(&[0, 2, 3, 1]))?
        .reshape(&[out_c, kh * kw * in_c])?;
    eval_batch.push(&patch_conv_w_flat);

    let ln_pre_w = reader.load_bf16("vision_encoder.ln_pre.weight", eval_batch)?;

    let mut layers = Vec::with_capacity(vc.num_hidden_layers);
    for li in 0..vc.num_hidden_layers {
        let lp = format!("vision_encoder.transformer.layers.{li}");
        let attention_norm_w =
            reader.load_bf16(&format!("{lp}.attention_norm.weight"), eval_batch)?;
        let wqkv = reader.load_concat_bf16(
            &[
                format!("{lp}.attention.wq.weight"),
                format!("{lp}.attention.wk.weight"),
                format!("{lp}.attention.wv.weight"),
            ],
            0,
            eval_batch,
        )?;
        let wo = reader.load_bf16(&format!("{lp}.attention.wo.weight"), eval_batch)?;
        let ffn_norm_w = reader.load_bf16(&format!("{lp}.ffn_norm.weight"), eval_batch)?;
        let w13 = reader.load_concat_bf16(
            &[
                format!("{lp}.feed_forward.w1.weight"),
                format!("{lp}.feed_forward.w3.weight"),
            ],
            0,
            eval_batch,
        )?;
        let w2 = reader.load_bf16(&format!("{lp}.feed_forward.w2.weight"), eval_batch)?;
        layers.push(NemoChonkVisionLayerWeights {
            attention_norm_w,
            wqkv,
            wo,
            ffn_norm_w,
            w13,
            w2,
        });
        // Flush every 6 ViT layers (~130 MB transient) to keep peak RAM tiny.
        if (li + 1) % 6 == 0 {
            eval_batch.flush()?;
        }
    }

    let pre_mm_projector_norm_w = if reader.has("pre_mm_projector_norm.weight") {
        Some(reader.load_bf16("pre_mm_projector_norm.weight", eval_batch)?)
    } else {
        None
    };
    let patch_merger_w = reader.load_bf16("patch_merger.merging_layer.weight", eval_batch)?;
    let adapter_w_in = reader.load_bf16("vision_language_adapter.w_in.weight", eval_batch)?;
    let adapter_w_in_b = if reader.has("vision_language_adapter.w_in.bias") {
        Some(reader.load_bf16("vision_language_adapter.w_in.bias", eval_batch)?)
    } else {
        None
    };
    let adapter_w_out = reader.load_bf16("vision_language_adapter.w_out.weight", eval_batch)?;
    let adapter_w_out_b = if reader.has("vision_language_adapter.w_out.bias") {
        Some(reader.load_bf16("vision_language_adapter.w_out.bias", eval_batch)?)
    } else {
        None
    };

    Ok(NemoChonkVisionWeights {
        patch_conv_w_flat,
        ln_pre_w,
        layers,
        pre_mm_projector_norm_w,
        patch_merger_w,
        adapter_w_in,
        adapter_w_in_b,
        adapter_w_out,
        adapter_w_out_b,
    })
}
