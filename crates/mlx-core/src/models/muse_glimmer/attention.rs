use crate::array::attention::{
    scaled_dot_product_attention, scaled_dot_product_attention_causal,
    scaled_dot_product_attention_windowed,
};
use crate::array::mask::create_causal_mask;
use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{
    LinearProj, PreparedInt8Prefill, mixed_projection_forward,
};
use crate::nn::{Activations, RoPE, rms_norm_scaled, rms_norm_unscaled};
use crate::transformer::paged_kv_cache_adapter::{
    PagedDecodeRouteHint, PagedKVCacheAdapter, PagedRaggedRow, SeqId,
};
use crate::transformer::paged_policy::{
    gather_kv_for_decode_with_route_and_fallback, write_kv_chunk,
};
use crate::transformer::{HybridLayerCache, PagedWindowSlot, WindowCarrier};
use napi::bindgen_prelude::*;

use super::config::{LayerKind, MuseGlimmerTextConfig};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mlx_paged_prefill_scope_arm(
        gate: *mut mlx_sys::mlx_array,
        q_staged: *mut mlx_sys::mlx_array,
        base_committed: i32,
        total_rows: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
    ) -> bool;

    fn mlx_paged_prefill_scope_disarm() -> i32;
}

/// RAII guard for the thread-local Metal paged prefill gate scope. Always
/// disarms on drop so an error or unwind never leaks thread-local state.
#[cfg(target_os = "macos")]
struct PrefillGateScopeGuard {
    armed: bool,
}

#[cfg(target_os = "macos")]
impl PrefillGateScopeGuard {
    fn arm(
        gate: Option<&MxArray>,
        base_committed: i32,
        total_rows: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
    ) -> Self {
        let Some(gate) = gate else {
            return Self { armed: false };
        };
        // SAFETY: `gate` handle remains live for the duration of the FFI call;
        // C++ retains a ref-counted copy in thread-local storage.
        let armed = unsafe {
            mlx_paged_prefill_scope_arm(
                gate.as_raw_ptr(),
                std::ptr::null_mut(),
                base_committed,
                total_rows,
                num_q_heads,
                num_kv_heads,
                head_size,
            )
        };
        Self { armed }
    }

    fn disarm(mut self) -> i32 {
        if !self.armed {
            return 0;
        }
        self.armed = false;
        // SAFETY: clears thread-local prefill scope and returns fused row count.
        unsafe { mlx_paged_prefill_scope_disarm() }
    }
}

#[cfg(target_os = "macos")]
impl Drop for PrefillGateScopeGuard {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            // SAFETY: clears thread-local prefill scope on early return or unwind.
            unsafe {
                let _ = mlx_paged_prefill_scope_disarm();
            }
        }
    }
}

/// RAII guard for the thread-local CUDA paged prefill gate scope. Always
/// disarms on drop so an error or unwind never leaks thread-local state.
#[cfg(not(target_os = "macos"))]
struct PrefillGateScopeGuard {
    armed: bool,
}

#[cfg(not(target_os = "macos"))]
impl PrefillGateScopeGuard {
    fn arm(
        gate: Option<&MxArray>,
        base_committed: i32,
        total_rows: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
    ) -> Self {
        let Some(gate) = gate else {
            return Self { armed: false };
        };
        // SAFETY: `gate` handle remains live for the duration of the FFI call;
        // C++ retains a ref-counted copy in thread-local storage.
        let armed = unsafe {
            mlx_sys::mlx_paged_prefill_gate_scope_arm_cuda(
                gate.as_raw_ptr(),
                base_committed,
                total_rows,
                num_q_heads,
                num_kv_heads,
                head_size,
            )
        };
        Self { armed }
    }

    fn disarm(mut self) -> i32 {
        if !self.armed {
            return 0;
        }
        self.armed = false;
        // SAFETY: clears thread-local prefill gate scope and returns fused row count.
        unsafe { mlx_sys::mlx_paged_prefill_gate_scope_disarm_cuda() }
    }
}

#[cfg(not(target_os = "macos"))]
impl Drop for PrefillGateScopeGuard {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            // SAFETY: clears thread-local prefill gate scope on early return or unwind.
            unsafe {
                let _ = mlx_sys::mlx_paged_prefill_gate_scope_disarm_cuda();
            }
        }
    }
}

fn cast_if_needed(arr: MxArray, target: Option<DType>) -> Result<MxArray> {
    match target {
        Some(dt) if arr.dtype()? != dt => arr.astype(dt),
        _ => Ok(arr),
    }
}

fn push_proj_resident(proj: &LinearProj, out: &mut Vec<MxArray>) {
    match proj {
        LinearProj::Standard(lin) => {
            out.push(lin.weight_ref().clone());
            if let Some(b) = lin.bias_ref() {
                out.push(b.clone());
            }
        }
        LinearProj::Quantized(ql) => {
            out.push(ql.get_weight().clone());
            out.push(ql.get_scales().clone());
            if let Some(b) = ql.get_biases() {
                out.push(b.clone());
            }
            if let Some(bias) = ql.get_bias() {
                out.push(bias.clone());
            }
            if let Some(os) = ql.outer_scale() {
                out.push(os.clone());
            }
        }
        LinearProj::SplashTiled64Q8(sq8) => {
            out.push(sq8.plane0().clone());
            out.push(sq8.meta().clone());
            if let Some(b) = sq8.bias() {
                out.push(b.clone());
            }
        }
    }
}

/// Muse-Glimmer's gated GQA attention. Q/K normalization is weightless in the
/// HF model; the official GGUF synthesizes scale tensors, which the converter
/// deliberately omits and represents through `qk_scale_factor` here.
pub struct MuseGlimmerAttention {
    q_proj: LinearProj,
    k_proj: LinearProj,
    v_proj: LinearProj,
    o_proj: LinearProj,
    gate_proj: LinearProj,
    /// Optional 4-way row-merged `[q; k; v; gate]` quantized projection with
    /// split offsets `[q_end, k_end, v_end]`. When present, `q/k/v/gate_proj`
    /// hold zero-copy row-slice views over it.
    qkv_gate_proj: Option<(LinearProj, [i64; 3])>,
    /// Optional 2-way row-merged `[q; gate]` fallback when 4-way merge fails
    /// (e.g. mixed-quant GGUFs where Q+gate and K+V use different quant modes).
    q_gate_proj: Option<(LinearProj, i64)>,
    /// Optional 2-way row-merged `[k; v]` fallback when 4-way merge fails.
    kv_proj: Option<(LinearProj, i64)>,
    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
    qk_scale_factor: f64,
    qk_norm_eps: f32,
    sliding_window: Option<i32>,
    rope: Option<RoPE>,
    rope_theta: Option<f32>,
    traditional_rope: bool,
    /// Precomputed BF16 `[head_dim]` filled with `qk_scale_factor` (`3.87`) for
    /// fused QK-Norm+RoPE (`qk_norm_rope_offsets_ext`) and NoPE `rms_norm_scaled`.
    q_norm_scale_w: MxArray,
    /// Precomputed BF16 `[head_dim]` filled with `1.0` for fused QK-Norm+RoPE.
    k_norm_unit_w: MxArray,
}

impl MuseGlimmerAttention {
    #[allow(clippy::too_many_arguments)]
    pub fn from_projections(
        config: &MuseGlimmerTextConfig,
        layer_index: usize,
        rope_traditional: bool,
        q_proj: LinearProj,
        k_proj: LinearProj,
        v_proj: LinearProj,
        o_proj: LinearProj,
        gate_proj: LinearProj,
    ) -> Result<Self> {
        let mut pending = Vec::new();
        let attn = Self::from_projections_merged(
            config,
            layer_index,
            rope_traditional,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            &mut pending,
        )?;
        if !pending.is_empty() {
            let refs: Vec<&MxArray> = pending.iter().collect();
            MxArray::eval_arrays(&refs)?;
        }
        Ok(attn)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_projections_merged(
        config: &MuseGlimmerTextConfig,
        layer_index: usize,
        rope_traditional: bool,
        q_proj: LinearProj,
        k_proj: LinearProj,
        v_proj: LinearProj,
        o_proj: LinearProj,
        gate_proj: LinearProj,
        pending_eval: &mut Vec<MxArray>,
    ) -> Result<Self> {
        let kind = config.layer_kinds[layer_index];
        let rope_theta = config.rope_theta_for(layer_index);
        let rope = rope_theta.map(|theta| {
            RoPE::new(
                config.head_dim as i32,
                Some(rope_traditional),
                Some(theta as f64),
                None,
            )
        });
        let head_dim = config.head_dim as i64;
        let q_norm_scale_w = MxArray::full(
            &[head_dim],
            Either::A(config.qk_scale_factor as f64),
            Some(DType::BFloat16),
        )?;
        let k_norm_unit_w = MxArray::ones(&[head_dim], Some(DType::BFloat16))?;
        pending_eval.push(q_norm_scale_w.clone());
        pending_eval.push(k_norm_unit_w.clone());
        let mut attn = Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            qkv_gate_proj: None,
            q_gate_proj: None,
            kv_proj: None,
            num_heads: config.num_attention_heads as i64,
            num_kv_heads: config.num_key_value_heads as i64,
            head_dim,
            qk_scale_factor: config.qk_scale_factor as f64,
            qk_norm_eps: config.rms_norm_eps,
            sliding_window: (kind == LayerKind::Sliding).then_some(
                i32::try_from(config.sliding_window).map_err(|_| {
                    Error::from_reason("Muse-Glimmer sliding window exceeds i32::MAX")
                })?,
            ),
            rope,
            rope_theta,
            traditional_rope: rope_traditional,
            q_norm_scale_w,
            k_norm_unit_w,
        };
        attn.try_merge_projections(pending_eval)?;
        Ok(attn)
    }

    /// Attempt a 4-way row-merge `[q; k; v; gate]` (or 2-way `[q; gate]` +
    /// `[k; v]` fallback for mixed-quant checkpoints), swapping the individual
    /// projections for zero-copy row-slice views so only the merged storage
    /// stays resident. Newly created lazy tensors are pushed to `pending_eval`.
    pub fn try_merge_projections(&mut self, pending_eval: &mut Vec<MxArray>) -> Result<()> {
        if self.qkv_gate_proj.is_some() {
            return Ok(());
        }
        let q_rows = self.q_proj.packed_out_features()?;
        let k_rows = self.k_proj.packed_out_features()?;
        let v_rows = self.v_proj.packed_out_features()?;
        let g_rows = self.gate_proj.packed_out_features()?;

        if let Some(merged) = LinearProj::concat_rows_slice(
            &[&self.q_proj, &self.k_proj, &self.v_proj, &self.gate_proj],
            pending_eval,
        )? {
            let q_end = q_rows;
            let k_end = q_end + k_rows;
            let v_end = k_end + v_rows;
            let g_end = v_end + g_rows;
            let q_key = self.q_proj.amax_key().map(str::to_owned);
            let k_key = self.k_proj.amax_key().map(str::to_owned);
            let v_key = self.v_proj.amax_key().map(str::to_owned);
            let g_key = self.gate_proj.amax_key().map(str::to_owned);
            self.q_proj = merged.slice_rows(0, q_end)?.with_amax_key(q_key);
            self.k_proj = merged.slice_rows(q_end, k_end)?.with_amax_key(k_key);
            self.v_proj = merged.slice_rows(k_end, v_end)?.with_amax_key(v_key);
            self.gate_proj = merged.slice_rows(v_end, g_end)?.with_amax_key(g_key);
            self.q_gate_proj = None;
            self.kv_proj = None;
            self.qkv_gate_proj = Some((merged, [q_end, k_end, v_end]));
            return Ok(());
        }

        if self.q_gate_proj.is_none()
            && let Some(merged) = self
                .q_proj
                .concat_rows_deferred(&self.gate_proj, pending_eval)?
        {
            let q_key = self.q_proj.amax_key().map(str::to_owned);
            let g_key = self.gate_proj.amax_key().map(str::to_owned);
            self.q_proj = merged.slice_rows(0, q_rows)?.with_amax_key(q_key);
            self.gate_proj = merged
                .slice_rows(q_rows, q_rows + g_rows)?
                .with_amax_key(g_key);
            self.q_gate_proj = Some((merged, q_rows));
        }

        if self.kv_proj.is_none()
            && let Some(merged) = self
                .k_proj
                .concat_rows_deferred(&self.v_proj, pending_eval)?
        {
            let k_key = self.k_proj.amax_key().map(str::to_owned);
            let v_key = self.v_proj.amax_key().map(str::to_owned);
            self.k_proj = merged.slice_rows(0, k_rows)?.with_amax_key(k_key);
            self.v_proj = merged
                .slice_rows(k_rows, k_rows + v_rows)?
                .with_amax_key(v_key);
            self.kv_proj = Some((merged, k_rows));
        }

        Ok(())
    }

    /// Project `(q, k, v, gate)` in one pass before attention so `x` dies before
    /// SDPA. Shares `PreparedInt8Prefill` on Metal prefill (`use_int8_prefill`)
    /// and uses `mixed_projection_forward` (`cuda_kquant_multi_ql` / Metal mixed
    /// dispatch) whenever projections are not fully merged into one tensor.
    fn project_qkv_gate(
        &self,
        x: &MxArray,
        use_int8_prefill: bool,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        if use_int8_prefill {
            let any_i8 = match &self.qkv_gate_proj {
                Some((merged, _)) => merged.supports_int8_prefill(),
                None => {
                    let qg = match &self.q_gate_proj {
                        Some((m, _)) => m.supports_int8_prefill(),
                        None => {
                            self.q_proj.supports_int8_prefill()
                                || self.gate_proj.supports_int8_prefill()
                        }
                    };
                    let kv = match &self.kv_proj {
                        Some((m, _)) => m.supports_int8_prefill(),
                        None => {
                            self.k_proj.supports_int8_prefill()
                                || self.v_proj.supports_int8_prefill()
                        }
                    };
                    qg || kv
                }
            };
            if any_i8 && let Some(pre) = PreparedInt8Prefill::try_new(x)? {
                if let Some((merged, [q_end, k_end, v_end])) = &self.qkv_gate_proj {
                    let combined = merged.forward_int8_prefill_or(x, Some(&pre))?;
                    let last = combined.ndim()? as i32 - 1;
                    let parts = combined.split_sections(&[*q_end, *k_end, *v_end], last)?;
                    return Ok((
                        parts[0].clone(),
                        parts[1].clone(),
                        parts[2].clone(),
                        parts[3].clone(),
                    ));
                }
                let (q, gate) = if let Some((merged, q_end)) = &self.q_gate_proj {
                    let qg = merged.forward_int8_prefill_or(x, Some(&pre))?;
                    let last = qg.ndim()? as i32 - 1;
                    let parts = qg.split_sections(&[*q_end], last)?;
                    (parts[0].clone(), parts[1].clone())
                } else {
                    (
                        self.q_proj.forward_int8_prefill_or(x, Some(&pre))?,
                        self.gate_proj.forward_int8_prefill_or(x, Some(&pre))?,
                    )
                };
                let (k, v) = if let Some((merged, k_end)) = &self.kv_proj {
                    let kv = merged.forward_int8_prefill_or(x, Some(&pre))?;
                    let last = kv.ndim()? as i32 - 1;
                    let parts = kv.split_sections(&[*k_end], last)?;
                    (parts[0].clone(), parts[1].clone())
                } else {
                    (
                        self.k_proj.forward_int8_prefill_or(x, Some(&pre))?,
                        self.v_proj.forward_int8_prefill_or(x, Some(&pre))?,
                    )
                };
                return Ok((q, k, v, gate));
            }
        }

        if let Some((merged, [q_end, k_end, v_end])) = &self.qkv_gate_proj {
            let combined = merged.forward(x)?;
            let last = combined.ndim()? as i32 - 1;
            let parts = combined.split_sections(&[*q_end, *k_end, *v_end], last)?;
            return Ok((
                parts[0].clone(),
                parts[1].clone(),
                parts[2].clone(),
                parts[3].clone(),
            ));
        }

        match (&self.q_gate_proj, &self.kv_proj) {
            (Some((qg_m, q_end)), Some((kv_m, k_end))) => {
                let (qg_out, kv_out) =
                    if let Some(pair) = mixed_projection_forward(x, &[qg_m, kv_m])? {
                        (pair[0].clone(), pair[1].clone())
                    } else {
                        (qg_m.forward(x)?, kv_m.forward(x)?)
                    };
                let last = qg_out.ndim()? as i32 - 1;
                let qg = qg_out.split_sections(&[*q_end], last)?;
                let kv = kv_out.split_sections(&[*k_end], last)?;
                Ok((qg[0].clone(), kv[0].clone(), kv[1].clone(), qg[1].clone()))
            }
            (Some((qg_m, q_end)), None) => {
                let (qg_out, k, v) = if let Some(outs) =
                    mixed_projection_forward(x, &[qg_m, &self.k_proj, &self.v_proj])?
                {
                    (outs[0].clone(), outs[1].clone(), outs[2].clone())
                } else {
                    (
                        qg_m.forward(x)?,
                        self.k_proj.forward(x)?,
                        self.v_proj.forward(x)?,
                    )
                };
                let last = qg_out.ndim()? as i32 - 1;
                let qg = qg_out.split_sections(&[*q_end], last)?;
                Ok((qg[0].clone(), k, v, qg[1].clone()))
            }
            (None, Some((kv_m, k_end))) => {
                let (q, kv_out, gate) = if let Some(outs) =
                    mixed_projection_forward(x, &[&self.q_proj, kv_m, &self.gate_proj])?
                {
                    (outs[0].clone(), outs[1].clone(), outs[2].clone())
                } else {
                    (
                        self.q_proj.forward(x)?,
                        kv_m.forward(x)?,
                        self.gate_proj.forward(x)?,
                    )
                };
                let last = kv_out.ndim()? as i32 - 1;
                let kv = kv_out.split_sections(&[*k_end], last)?;
                Ok((q, kv[0].clone(), kv[1].clone(), gate))
            }
            (None, None) => {
                if let Some(outs) = mixed_projection_forward(
                    x,
                    &[&self.q_proj, &self.k_proj, &self.v_proj, &self.gate_proj],
                )? {
                    return Ok((
                        outs[0].clone(),
                        outs[1].clone(),
                        outs[2].clone(),
                        outs[3].clone(),
                    ));
                }
                if let Some(outs) =
                    mixed_projection_forward(x, &[&self.q_proj, &self.k_proj, &self.v_proj])?
                {
                    let gate = self.gate_proj.forward(x)?;
                    return Ok((outs[0].clone(), outs[1].clone(), outs[2].clone(), gate));
                }
                Ok((
                    self.q_proj.forward(x)?,
                    self.k_proj.forward(x)?,
                    self.v_proj.forward(x)?,
                    self.gate_proj.forward(x)?,
                ))
            }
        }
    }

    fn qkv_gate_lane_tier_holds(&self, hidden: i64) -> Result<bool> {
        if let Some((merged, _)) = &self.qkv_gate_proj {
            return merged.lane_tier_holds(hidden);
        }
        let qg = match &self.q_gate_proj {
            Some((m, _)) => m.lane_tier_holds(hidden)?,
            None => self.q_proj.lane_tier_holds(hidden)? && self.gate_proj.lane_tier_holds(hidden)?,
        };
        let kv = match &self.kv_proj {
            Some((m, _)) => m.lane_tier_holds(hidden)?,
            None => self.k_proj.lane_tier_holds(hidden)? && self.v_proj.lane_tier_holds(hidden)?,
        };
        Ok(qg && kv)
    }

    /// Multi-lane `[lanes, 8, H]` projection via `forward_lanes` for uniform
    /// 2..=4-lane verify waves.
    fn project_qkv_gate_lanes(&self, x: &MxArray) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        if let Some((merged, [q_end, k_end, v_end])) = &self.qkv_gate_proj {
            let combined = merged.forward_lanes(x)?;
            let last = combined.ndim()? as i32 - 1;
            let parts = combined.split_sections(&[*q_end, *k_end, *v_end], last)?;
            return Ok((
                parts[0].clone(),
                parts[1].clone(),
                parts[2].clone(),
                parts[3].clone(),
            ));
        }
        let (q, gate) = if let Some((merged, q_end)) = &self.q_gate_proj {
            let qg = merged.forward_lanes(x)?;
            let last = qg.ndim()? as i32 - 1;
            let parts = qg.split_sections(&[*q_end], last)?;
            (parts[0].clone(), parts[1].clone())
        } else {
            (
                self.q_proj.forward_lanes(x)?,
                self.gate_proj.forward_lanes(x)?,
            )
        };
        let (k, v) = if let Some((merged, k_end)) = &self.kv_proj {
            let kv = merged.forward_lanes(x)?;
            let last = kv.ndim()? as i32 - 1;
            let parts = kv.split_sections(&[*k_end], last)?;
            (parts[0].clone(), parts[1].clone())
        } else {
            (
                self.k_proj.forward_lanes(x)?,
                self.v_proj.forward_lanes(x)?,
            )
        };
        Ok((q, k, v, gate))
    }

    /// Fused QK-Norm (`q * 3.87`, `k * 1.0`) + RoPE on sliding layers
    /// (`qk_norm_rope_offsets_ext`), returning `([B, HQ, T, D], [B, HK, T, D])`.
    /// Falls back cleanly to unfused ops on CPU or non-BF16 dtypes.
    fn apply_sliding_qk_norm_rope(
        &self,
        q_4d: &MxArray,
        k_4d: &MxArray,
        offsets: &MxArray,
        scalar_offset: Option<i32>,
    ) -> Result<(MxArray, MxArray)> {
        let theta = self
            .rope_theta
            .ok_or_else(|| Error::from_reason("sliding QK-norm+RoPE called on NoPE layer"))?;
        if let Some(pair) = crate::kernels::attention::qk_norm_rope_offsets_ext(
            q_4d,
            k_4d,
            &self.q_norm_scale_w,
            &self.k_norm_unit_w,
            offsets,
            self.qk_norm_eps,
            theta,
            1.0,
            self.head_dim as i32,
            self.traditional_rope,
        )? {
            return Ok(pair);
        }
        let q = rms_norm_unscaled(q_4d, self.qk_norm_eps)?
            .mul_scalar(self.qk_scale_factor)?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let k = rms_norm_unscaled(k_4d, self.qk_norm_eps)?.transpose(Some(&[0, 2, 1, 3]))?;
        let rope = self
            .rope
            .as_ref()
            .ok_or_else(|| Error::from_reason("sliding RoPE missing"))?;
        match scalar_offset {
            Some(off) => Ok((rope.forward(&q, Some(off))?, rope.forward(&k, Some(off))?)),
            None => Ok((
                rope.forward_with_offsets(&q, offsets)?,
                rope.forward_with_offsets(&k, offsets)?,
            )),
        }
    }

    /// QK-Norm on NoPE full-attention layers, keeping `[B, T, H, D]` layout:
    /// fuses `* qk_scale_factor` (`3.87`) into `rms_norm_scaled` when BF16.
    fn apply_nope_qk_norm(&self, q_4d: &MxArray, k_4d: &MxArray) -> Result<(MxArray, MxArray)> {
        let q = if q_4d.dtype()? == DType::BFloat16 {
            rms_norm_scaled(q_4d, &self.q_norm_scale_w, self.qk_norm_eps)?
        } else {
            rms_norm_unscaled(q_4d, self.qk_norm_eps)?.mul_scalar(self.qk_scale_factor)?
        };
        let k = rms_norm_unscaled(k_4d, self.qk_norm_eps)?;
        Ok((q, k))
    }

    pub fn forward(&self, x: &MxArray, cache: &mut HybridLayerCache) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer attention expects [B,T,H], got {:?}",
                shape.as_ref()
            )));
        }
        let (batch, seq_len) = (shape[0], shape[1]);
        let offset = cache.get_offset();
        let use_int8_prefill = batch * seq_len >= 65;

        let (q_raw, k_raw, v_raw, gate) = self.project_qkv_gate(x, use_int8_prefill)?;
        let q_4d = q_raw.reshape(&[batch, seq_len, self.num_heads, self.head_dim])?;
        let k_4d = k_raw.reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])?;
        let v = v_raw
            .reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))?;

        let (q, k) = if self.rope_theta.is_some() {
            let offsets = MxArray::from_int32(&vec![offset; batch as usize], &[batch])?;
            self.apply_sliding_qk_norm_rope(&q_4d, &k_4d, &offsets, Some(offset))?
        } else {
            let (qn, kn) = self.apply_nope_qk_norm(&q_4d, &k_4d)?;
            (
                qn.transpose(Some(&[0, 2, 1, 3]))?,
                kn.transpose(Some(&[0, 2, 1, 3]))?,
            )
        };
        let (k, v) = cache.update_and_fetch(&k, &v)?;

        let mask = if seq_len > 1 {
            let full = create_causal_mask(seq_len as i32, Some(offset), self.sliding_window)?;
            let kv_len = k.shape_at(2)?;
            let full_len = full.shape_at(1)?;
            Some(if kv_len < full_len {
                full.slice_axis(1, full_len - kv_len, full_len)?
            } else {
                full
            })
        } else {
            None
        };
        let attended = scaled_dot_product_attention(
            &q,
            &k,
            &v,
            1.0 / (self.head_dim as f64).sqrt(),
            mask.as_ref(),
        )?
        .transpose(Some(&[0, 2, 1, 3]))?
        .reshape(&[batch, seq_len, self.num_heads * self.head_dim])?;

        let gated = Activations::sigmoid_mul_compiled(&gate, &attended)?;
        if use_int8_prefill {
            self.o_proj
                .forward_mixer_output_int8_prefill(&gated, None, true)
        } else {
            self.o_proj.forward(&gated)
        }
    }

    /// One-token decode compute route under the active plan.
    ///
    /// Enables grouped-D128 striped decode (`ForceD128`) on **both** Full and
    /// Sliding layers and **both** BF16 and INT8 KV caches whenever
    /// `block_size == 16 && head_dim == 128` for single-row decode (`batch == 1`),
    /// honoring explicit `MLX_MUSE_GROUPED_STRIPES=0` (`ForceGeneric`).
    fn decode_route(
        &self,
        adapter: &PagedKVCacheAdapter,
        batch_size: usize,
    ) -> (PagedDecodeRouteHint, u32) {
        if batch_size != 1 {
            return (PagedDecodeRouteHint::Auto, 0);
        }
        let d128_eligible = adapter.block_size() == 16
            && self.head_dim == 128
            && matches!(
                adapter.layer_kv_pool().cache_dtype(),
                mlx_paged_attn::metal::MetalDtype::BFloat16
                    | mlx_paged_attn::metal::MetalDtype::Int8
            );
        match super::decode_tuning::current_plan().grouped_stripes {
            Some(0) => (PagedDecodeRouteHint::ForceGeneric, 0),
            Some(stripes) if d128_eligible => (PagedDecodeRouteHint::ForceD128, stripes),
            None if d128_eligible => (PagedDecodeRouteHint::ForceD128, 0),
            _ => (PagedDecodeRouteHint::Auto, 0),
        }
    }

    fn can_use_inplace_paged_prefill(
        &self,
        adapter: &PagedKVCacheAdapter,
        seq_len: i64,
        q_dtype: DType,
    ) -> bool {
        let gpu_ok =
            crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available();
        if !gpu_ok || q_dtype != DType::BFloat16 || seq_len <= 0 {
            return false;
        }
        let block_ok = matches!(adapter.block_size(), 16 | 32);
        let cache_dtype_ok = matches!(
            adapter.layer_kv_pool().cache_dtype(),
            mlx_paged_attn::metal::MetalDtype::BFloat16 | mlx_paged_attn::metal::MetalDtype::Int8
        );
        if !block_ok || !cache_dtype_ok {
            return false;
        }
        let max_rows = i64::from(mlx_paged_attn::prefill_plan::max_prefill_rows(
            crate::accelerator::cuda_ops_available(),
        ));
        if seq_len > max_rows {
            return false;
        }
        if crate::accelerator::host_has_metal() {
            let group = self.num_heads / self.num_kv_heads;
            matches!(group, 4 | 6 | 8 | 16) && matches!(self.head_dim, 128 | 256)
        } else {
            matches!(
                self.head_dim,
                32 | 64 | 80 | 96 | 112 | 120 | 128 | 192 | 256 | 512
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
        window: PagedWindowSlot,
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.as_ref().len() != 3 || shape[0] != 1 {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer paged attention expects [1,T,H], got {:?}",
                shape.as_ref()
            )));
        }
        let seq_len = shape[1];
        if !is_prefill && seq_len != 1 {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer paged decode expects seq_len == 1, got {seq_len}"
            )));
        }
        let x_dtype = x.dtype()?;
        let pool_io_dtype = adapter.paged_operand_dtype();

        // Project Q, K, V, Gate BEFORE SDPA so `x` dies before attention.
        let (q_raw, k_raw, v_raw, gate) = self.project_qkv_gate(x, is_prefill)?;
        let q_4d = q_raw.reshape(&[1, seq_len, self.num_heads, self.head_dim])?;
        let k_4d = k_raw.reshape(&[1, seq_len, self.num_kv_heads, self.head_dim])?;

        // Prepare Q, K, and direct [seq_len, kv_heads, head_dim] V (NO V double-transpose!).
        let v_cast = cast_if_needed(v_raw, pool_io_dtype)?;
        let v_paged = v_cast.reshape(&[seq_len, self.num_kv_heads, self.head_dim])?;

        // On NoPE full layers using GPU paged prefill/decode, Q and K stay in
        // [seq_len, H, D] with ZERO transposes!
        enum PreparedQk {
            Sliding {
                q_bhtd: MxArray,
                k_bhtd: MxArray,
                k_paged: MxArray,
            },
            NoPe {
                q_3d: MxArray,
                k_paged: MxArray,
            },
        }

        let pos_i32 = i32::try_from(first_logical_position)
            .map_err(|_| Error::from_reason("Muse-Glimmer paged position exceeds i32::MAX"))?;
        let seq_len_i32 = i32::try_from(seq_len)
            .map_err(|_| Error::from_reason("Muse-Glimmer paged seq_len exceeds i32::MAX"))?;

        let prepared_qk = if self.rope_theta.is_some() {
            let offsets = MxArray::from_int32(&[pos_i32], &[1])?;
            let (q_rot, k_rot) =
                self.apply_sliding_qk_norm_rope(&q_4d, &k_4d, &offsets, Some(pos_i32))?;
            let q_rot = cast_if_needed(q_rot, pool_io_dtype)?;
            let k_rot = cast_if_needed(k_rot, pool_io_dtype)?;
            let k_paged = if seq_len == 1 {
                k_rot.reshape(&[1, self.num_kv_heads, self.head_dim])?
            } else {
                k_rot
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[seq_len, self.num_kv_heads, self.head_dim])?
            };
            PreparedQk::Sliding {
                q_bhtd: q_rot,
                k_bhtd: k_rot,
                k_paged,
            }
        } else {
            let (q_bthd, k_bthd) = self.apply_nope_qk_norm(&q_4d, &k_4d)?;
            let q_bthd = cast_if_needed(q_bthd, pool_io_dtype)?;
            let k_bthd = cast_if_needed(k_bthd, pool_io_dtype)?;
            let q_3d = q_bthd.reshape(&[seq_len, self.num_heads, self.head_dim])?;
            let k_paged = k_bthd.reshape(&[seq_len, self.num_kv_heads, self.head_dim])?;
            PreparedQk::NoPe { q_3d, k_paged }
        };

        let k_paged_ref = match &prepared_qk {
            PreparedQk::Sliding { k_paged, .. } | PreparedQk::NoPe { k_paged, .. } => k_paged,
        };
        write_kv_chunk(
            adapter,
            paged_idx,
            k_paged_ref,
            &v_paged,
            first_logical_position,
            "muse_glimmer",
        )
        .map_err(Error::from_reason)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut gate_fused = false;

        let attended = if is_prefill {
            if !window.carrier().can_carry_a_window() {
                return Err(Error::from_reason(
                    "Muse-Glimmer paged prefill requires an admitted window slot",
                ));
            }
            let admitted_window = window
                .kernel_slot()
                .or_else(|| window.mask_window())
                .unwrap_or(0);
            let expected_window = self.sliding_window.unwrap_or(0);
            if window.is_windowed() != self.sliding_window.is_some()
                || admitted_window != expected_window
            {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer paged prefill window mismatch: admitted {admitted_window}, layer {expected_window}"
                )));
            }
            let q_dtype = match &prepared_qk {
                PreparedQk::Sliding { q_bhtd, .. } => q_bhtd.dtype()?,
                PreparedQk::NoPe { q_3d, .. } => q_3d.dtype()?,
            };

            if self.can_use_inplace_paged_prefill(adapter, seq_len, q_dtype) {
                let q_3d = match prepared_qk {
                    PreparedQk::NoPe { q_3d, .. } => q_3d,
                    PreparedQk::Sliding { q_bhtd, .. } => {
                        if seq_len == 1 {
                            q_bhtd.reshape(&[1, self.num_heads, self.head_dim])?
                        } else {
                            q_bhtd
                                .transpose(Some(&[0, 2, 1, 3]))?
                                .reshape(&[seq_len, self.num_heads, self.head_dim])?
                        }
                    }
                };
                let gate_for_scope = (gate.dtype()? == DType::BFloat16).then_some(&gate);
                let guard = PrefillGateScopeGuard::arm(
                    gate_for_scope,
                    pos_i32,
                    seq_len_i32,
                    self.num_heads as i32,
                    self.num_kv_heads as i32,
                    self.head_dim as i32,
                );
                let attn_3d = adapter
                    .paged_prefill_attention(
                        paged_idx,
                        &q_3d,
                        first_logical_position,
                        mlx_paged_attn::prefill_plan::Pass::Prefill,
                        scale as f32,
                    )
                    .map_err(Error::from_reason)?;
                let fused_rows = guard.disarm();
                gate_fused = gate_for_scope.is_some() && fused_rows == seq_len_i32;
                attn_3d
                    .astype(x_dtype)?
                    .reshape(&[1, seq_len, self.num_heads * self.head_dim])?
            } else {
                // Clean fallback for non-GPU / tiny-geometry tests (uses bounded
                // `gather_kv_for_windowed_prefill` + `scaled_dot_product_attention_windowed`,
                // never full `0..total_ctx` gather on SWA).
                let (q_bhtd, k_bhtd_direct) = match prepared_qk {
                    PreparedQk::Sliding { q_bhtd, k_bhtd, .. } => (q_bhtd, Some(k_bhtd)),
                    PreparedQk::NoPe { q_3d, k_paged } => (
                        q_3d.reshape(&[1, seq_len, self.num_heads, self.head_dim])?
                            .transpose(Some(&[0, 2, 1, 3]))?,
                        if cached_prefix_len == 0 {
                            Some(
                                k_paged
                                    .reshape(&[1, seq_len, self.num_kv_heads, self.head_dim])?
                                    .transpose(Some(&[0, 2, 1, 3]))?,
                            )
                        } else {
                            None
                        },
                    ),
                };
                let (keys, values) = if cached_prefix_len == 0 {
                    let k_bhtd = k_bhtd_direct.ok_or_else(|| {
                        Error::from_reason("Muse-Glimmer paged prefill fallback missing keys")
                    })?;
                    let v_bhtd = v_paged
                        .reshape(&[1, seq_len, self.num_kv_heads, self.head_dim])?
                        .transpose(Some(&[0, 2, 1, 3]))?;
                    (k_bhtd, v_bhtd)
                } else {
                    let total_context = cached_prefix_len.saturating_add(seq_len as u32);
                    let (keys, values, adapter_window, _key_start) = adapter
                        .gather_kv_for_windowed_prefill(paged_idx, total_context, seq_len as u32)
                        .map_err(Error::from_reason)?;
                    let expected = expected_window as u32;
                    if adapter_window.tokens() != expected {
                        return Err(Error::from_reason(format!(
                            "Muse-Glimmer paged prefill window mismatch: admitted {expected}, adapter {}",
                            adapter_window.tokens()
                        )));
                    }
                    (keys, values)
                };
                let attn_bhtd = match self.sliding_window {
                    Some(width) => scaled_dot_product_attention_windowed(
                        &q_bhtd, &keys, &values, scale, width, "causal", None,
                    )?,
                    None => scaled_dot_product_attention_causal(&q_bhtd, &keys, &values, scale)?,
                };
                attn_bhtd
                    .astype(x_dtype)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[1, seq_len, self.num_heads * self.head_dim])?
            }
        } else {
            if window.carrier() != WindowCarrier::KernelArgument {
                return Err(Error::from_reason(
                    "Muse-Glimmer paged decode requires an admitted kernel-window slot",
                ));
            }
            let query = match prepared_qk {
                PreparedQk::NoPe { q_3d, .. } => q_3d,
                PreparedQk::Sliding { q_bhtd, .. } => {
                    q_bhtd.reshape(&[1, self.num_heads, self.head_dim])?
                }
            };
            let (route, stripes) = self.decode_route(adapter, 1);
            gather_kv_for_decode_with_route_and_fallback(
                adapter,
                paged_idx,
                &query,
                scale as f32,
                1.0,
                route,
                stripes,
                "muse_glimmer",
            )
            .map_err(Error::from_reason)?
            .astype(x_dtype)?
            .reshape(&[1, 1, self.num_heads * self.head_dim])?
        };

        let gated = if gate_fused {
            attended
        } else {
            Activations::sigmoid_mul_compiled(&gate, &attended)?
        };
        if is_prefill {
            self.o_proj
                .forward_mixer_output_int8_prefill(&gated, None, true)
        } else {
            self.o_proj.forward(&gated)
        }
    }

    pub(crate) fn forward_paged_batched(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[(SeqId, u32)],
        window: PagedWindowSlot,
        preserve_singleton_projection_graphs: bool,
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        if rows.is_empty()
            || shape.as_ref().len() != 3
            || shape[0] != rows.len() as i64
            || shape[1] != 1
        {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer batched paged attention expects [N,1,H] for {} rows, got {:?}",
                rows.len(),
                shape.as_ref()
            )));
        }
        if window.carrier() != WindowCarrier::KernelArgument {
            return Err(Error::from_reason(
                "Muse-Glimmer batched decode requires an admitted kernel-window slot",
            ));
        }
        let x_dtype = x.dtype()?;
        let pool_io_dtype = adapter.paged_operand_dtype();
        let batch = rows.len() as i64;
        let offsets = rows
            .iter()
            .map(|&(seq_id, position)| {
                i32::try_from(position).map_err(|_| {
                    Error::from_reason(format!(
                        "Muse-Glimmer sequence {seq_id} position {position} exceeds i32::MAX"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let offsets = MxArray::from_int32(&offsets, &[batch])?;
        let seq_ids = rows.iter().map(|&(seq_id, _)| seq_id).collect::<Vec<_>>();

        // When `preserve_singleton_projection_graphs` (`row_exact`) is false,
        // run ONE batched/merged projection over all rows (zero N× weight reads).
        let (q, k, v, gate) = if preserve_singleton_projection_graphs {
            (
                super::row_exact::forward_rows_independently(x, |row| self.q_proj.forward(row))?,
                super::row_exact::forward_rows_independently(x, |row| self.k_proj.forward(row))?,
                super::row_exact::forward_rows_independently(x, |row| self.v_proj.forward(row))?,
                super::row_exact::forward_rows_independently(x, |row| self.gate_proj.forward(row))?,
            )
        } else {
            self.project_qkv_gate(x, false)?
        };

        let q_4d = q.reshape(&[batch, 1, self.num_heads, self.head_dim])?;
        let k_4d = k.reshape(&[batch, 1, self.num_kv_heads, self.head_dim])?;
        // V stays in [batch, kv_heads, head_dim] directly — NO double transpose!
        let v = cast_if_needed(v, pool_io_dtype)?.reshape(&[
            batch,
            self.num_kv_heads,
            self.head_dim,
        ])?;
        let (q, k) = if self.rope_theta.is_some() {
            let (qr, kr) = self.apply_sliding_qk_norm_rope(&q_4d, &k_4d, &offsets, None)?;
            (
                cast_if_needed(qr, pool_io_dtype)?.squeeze(Some(&[2]))?,
                cast_if_needed(kr, pool_io_dtype)?.squeeze(Some(&[2]))?,
            )
        } else {
            let (qn, kn) = self.apply_nope_qk_norm(&q_4d, &k_4d)?;
            (
                cast_if_needed(qn, pool_io_dtype)?.reshape(&[
                    batch,
                    self.num_heads,
                    self.head_dim,
                ])?,
                cast_if_needed(kn, pool_io_dtype)?.reshape(&[
                    batch,
                    self.num_kv_heads,
                    self.head_dim,
                ])?,
            )
        };

        adapter
            .update_keys_values_native_batched(paged_idx, &k, &v, rows)
            .map_err(Error::from_reason)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let (route, stripes) = self.decode_route(adapter, rows.len());
        let attended = adapter
            .gather_kv_for_decode_graph_batched_with_plan(
                paged_idx,
                &q,
                &seq_ids,
                scale as f32,
                1.0,
                route,
                stripes,
            )
            .map_err(Error::from_reason)?
            .astype(x_dtype)?
            .reshape(&[batch, 1, self.num_heads * self.head_dim])?;
        let output = Activations::sigmoid_mul_compiled(&gate, &attended)?;
        if preserve_singleton_projection_graphs {
            super::row_exact::forward_rows_independently(&output, |row| self.o_proj.forward(row))
        } else {
            self.o_proj.forward(&output)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_ragged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        if rows.is_empty()
            || shape.as_ref().len() != 3
            || shape[0] != rows.iter().map(|row| i64::from(row.query_len)).sum::<i64>()
            || shape[1] != 1
        {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer batched paged attention expects [N,1,H] for {} rows, got {:?}",
                rows.len(),
                shape.as_ref()
            )));
        }
        if window.carrier() != WindowCarrier::KernelArgument {
            return Err(Error::from_reason(
                "Muse-Glimmer batched decode requires an admitted kernel-window slot",
            ));
        }
        let x_dtype = x.dtype()?;
        let pool_io_dtype = adapter.paged_operand_dtype();
        let batch = shape[0];
        let hidden = shape[2];

        let uniform_8_lanes = !preserve_owner_projection_graphs
            && (2..=4).contains(&rows.len())
            && rows.iter().all(|r| r.query_len == 8);

        let (q, k, v, gate) = if preserve_owner_projection_graphs {
            (
                super::row_exact::forward_owner_spans(x, rows, |row| self.q_proj.forward(row))?,
                super::row_exact::forward_owner_spans(x, rows, |row| self.k_proj.forward(row))?,
                super::row_exact::forward_owner_spans(x, rows, |row| self.v_proj.forward(row))?,
                super::row_exact::forward_owner_spans(x, rows, |row| self.gate_proj.forward(row))?,
            )
        } else if uniform_8_lanes && self.qkv_gate_lane_tier_holds(hidden)? {
            let lanes = rows.len() as i64;
            let x_lanes = x.reshape(&[lanes, 8, hidden])?;
            let (ql, kl, vl, gl) = self.project_qkv_gate_lanes(&x_lanes)?;
            (
                ql.reshape(&[batch, 1, self.num_heads * self.head_dim])?,
                kl.reshape(&[batch, 1, self.num_kv_heads * self.head_dim])?,
                vl.reshape(&[batch, 1, self.num_kv_heads * self.head_dim])?,
                gl.reshape(&[batch, 1, self.num_heads * self.head_dim])?,
            )
        } else {
            self.project_qkv_gate(x, false)?
        };

        let q_4d = q.reshape(&[batch, 1, self.num_heads, self.head_dim])?;
        let k_4d = k.reshape(&[batch, 1, self.num_kv_heads, self.head_dim])?;
        // V stays in [batch, kv_heads, head_dim] directly — NO double transpose!
        let v = cast_if_needed(v, pool_io_dtype)?.reshape(&[
            batch,
            self.num_kv_heads,
            self.head_dim,
        ])?;
        let (q, k) = if self.rope_theta.is_some() {
            let (qr, kr) = self.apply_sliding_qk_norm_rope(&q_4d, &k_4d, offsets, None)?;
            (
                cast_if_needed(qr, pool_io_dtype)?.squeeze(Some(&[2]))?,
                cast_if_needed(kr, pool_io_dtype)?.squeeze(Some(&[2]))?,
            )
        } else {
            let (qn, kn) = self.apply_nope_qk_norm(&q_4d, &k_4d)?;
            (
                cast_if_needed(qn, pool_io_dtype)?.reshape(&[
                    batch,
                    self.num_heads,
                    self.head_dim,
                ])?,
                cast_if_needed(kn, pool_io_dtype)?.reshape(&[
                    batch,
                    self.num_kv_heads,
                    self.head_dim,
                ])?,
            )
        };

        adapter
            .update_keys_values_native_ragged(paged_idx, &k, &v, rows)
            .map_err(Error::from_reason)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attended = adapter
            .gather_kv_for_ragged_graph(paged_idx, &q, rows, scale as f32, 1.0)
            .map_err(Error::from_reason)?
            .astype(x_dtype)?
            .reshape(&[batch, 1, self.num_heads * self.head_dim])?;
        let output = Activations::sigmoid_mul_compiled(&gate, &attended)?;
        if preserve_owner_projection_graphs {
            super::row_exact::forward_owner_spans(&output, rows, |row| self.o_proj.forward(row))
        } else if uniform_8_lanes
            && self.o_proj.lane_tier_holds(self.num_heads * self.head_dim)?
        {
            let lanes = rows.len() as i64;
            let reshaped = output.reshape(&[lanes, 8, self.num_heads * self.head_dim])?;
            self.o_proj
                .forward_lanes(&reshaped)?
                .reshape(&[batch, 1, hidden])
        } else {
            self.o_proj.forward(&output)
        }
    }

    pub fn clear_cuda_dense_prefill(&self) {
        self.q_proj.clear_cuda_dense_prefill();
        self.k_proj.clear_cuda_dense_prefill();
        self.v_proj.clear_cuda_dense_prefill();
        self.gate_proj.clear_cuda_dense_prefill();
        self.o_proj.clear_cuda_dense_prefill();
        if let Some((merged, _)) = &self.qkv_gate_proj {
            merged.clear_cuda_dense_prefill();
        }
        if let Some((merged, _)) = &self.q_gate_proj {
            merged.clear_cuda_dense_prefill();
        }
        if let Some((merged, _)) = &self.kv_proj {
            merged.clear_cuda_dense_prefill();
        }
    }

    /// Promote settled CUDA pinned-host weights into GPU device memory and
    /// refresh any zero-copy row-slice views over merged projections.
    pub fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        let mut promoted = 0usize;
        if let Some((merged, [q_end, k_end, v_end])) = self.qkv_gate_proj.as_mut() {
            let p = merged.ensure_cuda_device()?;
            promoted += p;
            if p > 0 {
                let total = merged.packed_out_features()?;
                let q_key = self.q_proj.amax_key().map(str::to_owned);
                let k_key = self.k_proj.amax_key().map(str::to_owned);
                let v_key = self.v_proj.amax_key().map(str::to_owned);
                let g_key = self.gate_proj.amax_key().map(str::to_owned);
                self.q_proj = merged.slice_rows(0, *q_end)?.with_amax_key(q_key);
                self.k_proj = merged.slice_rows(*q_end, *k_end)?.with_amax_key(k_key);
                self.v_proj = merged.slice_rows(*k_end, *v_end)?.with_amax_key(v_key);
                self.gate_proj = merged.slice_rows(*v_end, total)?.with_amax_key(g_key);
            }
        } else {
            if let Some((merged, q_end)) = self.q_gate_proj.as_mut() {
                let p = merged.ensure_cuda_device()?;
                promoted += p;
                if p > 0 {
                    let total = merged.packed_out_features()?;
                    let q_key = self.q_proj.amax_key().map(str::to_owned);
                    let g_key = self.gate_proj.amax_key().map(str::to_owned);
                    self.q_proj = merged.slice_rows(0, *q_end)?.with_amax_key(q_key);
                    self.gate_proj = merged.slice_rows(*q_end, total)?.with_amax_key(g_key);
                }
            } else {
                promoted += self.q_proj.ensure_cuda_device()?;
                promoted += self.gate_proj.ensure_cuda_device()?;
            }
            if let Some((merged, k_end)) = self.kv_proj.as_mut() {
                let p = merged.ensure_cuda_device()?;
                promoted += p;
                if p > 0 {
                    let total = merged.packed_out_features()?;
                    let k_key = self.k_proj.amax_key().map(str::to_owned);
                    let v_key = self.v_proj.amax_key().map(str::to_owned);
                    self.k_proj = merged.slice_rows(0, *k_end)?.with_amax_key(k_key);
                    self.v_proj = merged.slice_rows(*k_end, total)?.with_amax_key(v_key);
                }
            } else {
                promoted += self.k_proj.ensure_cuda_device()?;
                promoted += self.v_proj.ensure_cuda_device()?;
            }
        }
        promoted += self.o_proj.ensure_cuda_device()?;
        promoted += self.q_norm_scale_w.promote_cuda_device()?;
        promoted += self.k_norm_unit_w.promote_cuda_device()?;
        Ok(promoted)
    }

    pub fn resident_weight_arrays(&self, out: &mut Vec<MxArray>) {
        if let Some((merged, _)) = &self.qkv_gate_proj {
            push_proj_resident(merged, out);
        } else {
            if let Some((merged, _)) = &self.q_gate_proj {
                push_proj_resident(merged, out);
            } else {
                push_proj_resident(&self.q_proj, out);
                push_proj_resident(&self.gate_proj, out);
            }
            if let Some((merged, _)) = &self.kv_proj {
                push_proj_resident(merged, out);
            } else {
                push_proj_resident(&self.k_proj, out);
                push_proj_resident(&self.v_proj, out);
            }
        }
        push_proj_resident(&self.o_proj, out);
        out.push(self.q_norm_scale_w.clone());
        out.push(self.k_norm_unit_w.clone());
    }
}
