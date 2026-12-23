use std::sync::OnceLock;

use crate::array::attention::{
    scaled_dot_product_attention, scaled_dot_product_attention_causal,
    scaled_dot_product_attention_windowed,
};
use crate::array::mask::create_causal_mask;
use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{LinearProj, PreparedInt8Prefill, mixed_projection_forward};
use crate::nn::{Activations, Linear, RoPE, rms_norm_scaled, rms_norm_unscaled};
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

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_DISABLE_MUSE_QKV_PREP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_MUSE_QKV_PREP_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Temporarily disable the fused Metal `muse_qkv_prep_d128` path on this thread
/// so parity tests can compare fused vs. unfused execution on identical weights.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn with_muse_qkv_prep_disabled<T>(f: impl FnOnce() -> T) -> T {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_DISABLE_MUSE_QKV_PREP.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_DISABLE_MUSE_QKV_PREP.with(|c| c.replace(true));
    let _guard = Guard(prev);
    f()
}

/// Read and reset the thread-local counter of fused `muse_qkv_prep_d128` launches.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn take_muse_qkv_prep_call_count() -> usize {
    TEST_MUSE_QKV_PREP_CALLS.with(|c| c.replace(0))
}

#[cfg(target_os = "macos")]
impl PrefillGateScopeGuard {
    fn arm(
        gate: Option<&MxArray>,
        q_staged: Option<&MxArray>,
        base_committed: i32,
        total_rows: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
    ) -> Self {
        let gate_ptr = gate.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let q_staged_ptr = q_staged.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        if gate_ptr.is_null() && q_staged_ptr.is_null() {
            return Self { armed: false };
        }
        // SAFETY: `gate` and `q_staged` handles remain live for the duration of
        // the FFI call; C++ retains ref-counted copies in thread-local storage.
        let armed = unsafe {
            mlx_paged_prefill_scope_arm(
                gate_ptr,
                q_staged_ptr,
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
        _q_staged: Option<&MxArray>,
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
    /// Pre-built zero-copy `[r, num_heads, head_dim]` BF16 broadcast shape carriers
    /// (`r = 1..=VERIFY_TREE_ROWS`) over `k_norm_unit_w`. Passed directly on single-launch
    /// Metal verify / verify-tree calls where `PrefillGateScopeGuard` supplies pre-staged
    /// `q_staged` (`use_pre_staged == true`), eliminating 3 dead MLX graph ops/layer
    /// (`slice + transpose + reshape`) = 156 nodes/cycle with zero extra memory.
    verify_q_shape_carriers: Vec<MxArray>,
    /// Cached `(hidden, holds)` for multi-lane `qkv_gate` lane-tier checks so
    /// verify waves skip per-layer `CString` + FFI capability probes.
    qkv_gate_lane_tier_cache: OnceLock<(i64, bool)>,
    /// Cached `(q_dim, holds)` for multi-lane `o_proj` lane-tier checks.
    o_proj_lane_tier_cache: OnceLock<(i64, bool)>,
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
        let num_heads = config.num_attention_heads as i64;
        let max_verify_rows = mlx_paged_attn::prefill_plan::VERIFY_TREE_ROWS as i64;
        let mut verify_q_shape_carriers = Vec::with_capacity(max_verify_rows as usize);
        for rows in 1..=max_verify_rows {
            verify_q_shape_carriers.push(k_norm_unit_w.broadcast_to(&[rows, num_heads, head_dim])?);
        }
        let mut attn = Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            qkv_gate_proj: None,
            q_gate_proj: None,
            kv_proj: None,
            num_heads,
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
            verify_q_shape_carriers,
            qkv_gate_lane_tier_cache: OnceLock::new(),
            o_proj_lane_tier_cache: OnceLock::new(),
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
            self.qkv_gate_lane_tier_cache = OnceLock::new();
            return Ok(());
        }

        // Also 4-way row-merge bias-free dense projections (e.g. BF16 checkpoints
        // and unit tests) so `muse_qkv_prep_d128` + pre-staged `q_staged` work
        // uniformly on both quantized and BF16 models.
        if let (
            LinearProj::Standard(ql),
            LinearProj::Standard(kl),
            LinearProj::Standard(vl),
            LinearProj::Standard(gl),
        ) = (&self.q_proj, &self.k_proj, &self.v_proj, &self.gate_proj)
            && ql.bias_ref().is_none()
            && kl.bias_ref().is_none()
            && vl.bias_ref().is_none()
            && gl.bias_ref().is_none()
        {
            let qw = ql.weight_ref();
            let kw = kl.weight_ref();
            let vw = vl.weight_ref();
            let gw = gl.weight_ref();
            let dt = qw.dtype()?;
            if kw.dtype()? == dt && vw.dtype()? == dt && gw.dtype()? == dt {
                let merged_w = MxArray::concatenate_many(vec![qw, kw, vw, gw], Some(0))?;
                pending_eval.push(merged_w.clone());
                let q_end = q_rows;
                let k_end = q_end + k_rows;
                let v_end = k_end + v_rows;
                let g_end = v_end + g_rows;
                self.q_proj = LinearProj::Standard(Linear::from_weights(
                    &merged_w.slice_axis(0, 0, q_end)?,
                    None,
                )?);
                self.k_proj = LinearProj::Standard(Linear::from_weights(
                    &merged_w.slice_axis(0, q_end, k_end)?,
                    None,
                )?);
                self.v_proj = LinearProj::Standard(Linear::from_weights(
                    &merged_w.slice_axis(0, k_end, v_end)?,
                    None,
                )?);
                self.gate_proj = LinearProj::Standard(Linear::from_weights(
                    &merged_w.slice_axis(0, v_end, g_end)?,
                    None,
                )?);
                self.q_gate_proj = None;
                self.kv_proj = None;
                self.qkv_gate_proj = Some((
                    LinearProj::Standard(Linear::from_weights(&merged_w, None)?),
                    [q_end, k_end, v_end],
                ));
                self.qkv_gate_lane_tier_cache = OnceLock::new();
                return Ok(());
            }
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
            self.qkv_gate_lane_tier_cache = OnceLock::new();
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
            self.qkv_gate_lane_tier_cache = OnceLock::new();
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

    /// Project only `(k, v)` for all rows of `x` (used on Layer `num_layers - 1`
    /// during paged prefill when Q/Gate/Attention/FFN are skipped for non-final
    /// rows). Uses a zero-copy `[k; v]` slice view when merged, avoiding ~90% of
    /// QKV+Gate weight reads and FLOPs.
    fn project_kv_only(&self, x: &MxArray, use_int8_prefill: bool) -> Result<(MxArray, MxArray)> {
        if let Some((kv_m, k_end)) = &self.kv_proj {
            let kv = if use_int8_prefill
                && kv_m.supports_int8_prefill()
                && let Some(pre) = PreparedInt8Prefill::try_new(x)?
            {
                kv_m.forward_int8_prefill_or(x, Some(&pre))?
            } else {
                kv_m.forward(x)?
            };
            let last = kv.ndim()? as i32 - 1;
            let parts = kv.split_sections(&[*k_end], last)?;
            return Ok((parts[0].clone(), parts[1].clone()));
        }

        if let Some((merged, [q_end, k_end, v_end])) = &self.qkv_gate_proj {
            let kv_slice = match merged {
                LinearProj::Standard(lin) if lin.bias_ref().is_none() => lin
                    .weight_ref()
                    .slice_axis(0, *q_end, *v_end)
                    .and_then(|w| Linear::from_weights(&w, None))
                    .map(LinearProj::Standard)
                    .ok(),
                _ => merged.slice_rows(*q_end, *v_end).ok(),
            };
            if let Some(kv_m) = kv_slice {
                let k_rows = *k_end - *q_end;
                let kv = if use_int8_prefill
                    && kv_m.supports_int8_prefill()
                    && let Some(pre) = PreparedInt8Prefill::try_new(x)?
                {
                    kv_m.forward_int8_prefill_or(x, Some(&pre))?
                } else {
                    kv_m.forward(x)?
                };
                let last = kv.ndim()? as i32 - 1;
                let parts = kv.split_sections(&[k_rows], last)?;
                return Ok((parts[0].clone(), parts[1].clone()));
            }
        }

        if use_int8_prefill
            && (self.k_proj.supports_int8_prefill() || self.v_proj.supports_int8_prefill())
            && let Some(pre) = PreparedInt8Prefill::try_new(x)?
        {
            return Ok((
                self.k_proj.forward_int8_prefill_or(x, Some(&pre))?,
                self.v_proj.forward_int8_prefill_or(x, Some(&pre))?,
            ));
        }

        if let Some(outs) = mixed_projection_forward(x, &[&self.k_proj, &self.v_proj])? {
            return Ok((outs[0].clone(), outs[1].clone()));
        }
        Ok((self.k_proj.forward(x)?, self.v_proj.forward(x)?))
    }

    /// Project only `(q, gate)` for a single trimmed row `[1, 1, H]` on the
    /// final layer's last prefill token.
    fn project_q_gate_only(&self, x_last: &MxArray) -> Result<(MxArray, MxArray)> {
        if let Some((qg_m, q_end)) = &self.q_gate_proj {
            let qg = qg_m.forward(x_last)?;
            let last = qg.ndim()? as i32 - 1;
            let parts = qg.split_sections(&[*q_end], last)?;
            return Ok((parts[0].clone(), parts[1].clone()));
        }
        if let Some(outs) = mixed_projection_forward(x_last, &[&self.q_proj, &self.gate_proj])? {
            return Ok((outs[0].clone(), outs[1].clone()));
        }
        Ok((
            self.q_proj.forward(x_last)?,
            self.gate_proj.forward(x_last)?,
        ))
    }

    fn qkv_gate_lane_tier_holds_uncached(&self, hidden: i64) -> Result<bool> {
        if let Some((merged, _)) = &self.qkv_gate_proj {
            return merged.lane_tier_holds(hidden);
        }
        let qg = match &self.q_gate_proj {
            Some((m, _)) => m.lane_tier_holds(hidden)?,
            None => {
                self.q_proj.lane_tier_holds(hidden)? && self.gate_proj.lane_tier_holds(hidden)?
            }
        };
        let kv = match &self.kv_proj {
            Some((m, _)) => m.lane_tier_holds(hidden)?,
            None => self.k_proj.lane_tier_holds(hidden)? && self.v_proj.lane_tier_holds(hidden)?,
        };
        Ok(qg && kv)
    }

    fn qkv_gate_lane_tier_holds(&self, hidden: i64) -> Result<bool> {
        if let Some(&(cached_k, cached_ok)) = self.qkv_gate_lane_tier_cache.get()
            && cached_k == hidden
        {
            return Ok(cached_ok);
        }
        let holds = self.qkv_gate_lane_tier_holds_uncached(hidden)?;
        let _ = self.qkv_gate_lane_tier_cache.set((hidden, holds));
        Ok(holds)
    }

    fn o_proj_lane_tier_holds(&self, q_dim: i64) -> Result<bool> {
        if let Some(&(cached_k, cached_ok)) = self.o_proj_lane_tier_cache.get()
            && cached_k == q_dim
        {
            return Ok(cached_ok);
        }
        let holds = self.o_proj.lane_tier_holds(q_dim)?;
        let _ = self.o_proj_lane_tier_cache.set((q_dim, holds));
        Ok(holds)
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
            (self.k_proj.forward_lanes(x)?, self.v_proj.forward_lanes(x)?)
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

    fn supports_inplace_paged_geometry(
        &self,
        adapter: &PagedKVCacheAdapter,
        q_dtype: DType,
    ) -> bool {
        let gpu_ok =
            crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available();
        if !gpu_ok || q_dtype != DType::BFloat16 {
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
        if crate::accelerator::host_has_metal() {
            self.num_kv_heads > 0
                && self.num_heads % self.num_kv_heads == 0
                && matches!(self.num_heads / self.num_kv_heads, 4 | 6 | 8 | 16)
                && matches!(self.head_dim, 128 | 256)
        } else {
            matches!(
                self.head_dim,
                32 | 64 | 80 | 96 | 112 | 120 | 128 | 192 | 256 | 512
            )
        }
    }

    fn can_use_inplace_paged_prefill(
        &self,
        adapter: &PagedKVCacheAdapter,
        seq_len: i64,
        q_dtype: DType,
    ) -> bool {
        if !self.supports_inplace_paged_geometry(adapter, q_dtype) || seq_len <= 0 {
            return false;
        }
        let max_rows = i64::from(mlx_paged_attn::prefill_plan::max_prefill_rows(
            crate::accelerator::cuda_ops_available(),
        ));
        seq_len <= max_rows
    }

    /// True when the single-dispatch Metal/CUDA `muse_qkv_prep_d128` kernel can
    /// read the 4-way row-merged `[q; k; v; gate]` output directly, write K/V
    /// into vLLM BF16 or INT8 paged pools, and emit pre-staged `q_staged`.
    fn can_try_muse_qkv_prep_d128(&self, adapter: &PagedKVCacheAdapter, num_tokens: i64) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if TEST_DISABLE_MUSE_QKV_PREP.with(std::cell::Cell::get) {
            return false;
        }
        let is_cuda = crate::accelerator::cuda_ops_available();
        let gpu_ok = (cfg!(target_os = "macos") && crate::accelerator::host_has_metal()) || is_cuda;
        let max_rows = i64::from(mlx_paged_attn::prefill_plan::max_prefill_rows(is_cuda));
        if !gpu_ok || self.head_dim != 128 || num_tokens <= 0 || num_tokens > max_rows {
            return false;
        }
        let Some((_, [q_end, k_end, v_end])) = &self.qkv_gate_proj else {
            return false;
        };
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        if *q_end != q_dim || *k_end != q_dim + kv_dim || *v_end != q_dim + 2 * kv_dim {
            return false;
        }
        if adapter.layer_kv_pool().config().head_size != 128 {
            return false;
        }
        let layout = adapter.layer_kv_pool().layout();
        if layout.keys_token_major || layout.values_token_major {
            return false;
        }
        matches!(
            adapter.layer_kv_pool().cache_dtype(),
            mlx_paged_attn::metal::MetalDtype::BFloat16 | mlx_paged_attn::metal::MetalDtype::Int8
        )
    }

    /// Lazy `[rows, H_q, head_dim]` view over `q_staged`:
    /// - CUDA `muse_qkv_prep_d128` already emits contiguous row-major `[rows, H_q, D]`
    ///   (`ndim == 3`), so callers pass `&q_staged` directly with zero slice/transpose/copy.
    /// - Metal `muse_qkv_prep_d128` emits `[H_kv, align32(rows), G, D]` (`ndim == 4`);
    ///   this view is never evaluated on the MPP pre-staged fast path (which consumes
    ///   `q_staged` directly via `PrefillGateScopeGuard`), while preserving exact post-norm
    ///   post-RoPE queries if a non-8-aligned piece straddles `int8_query_from`.
    fn lazy_q_3d_from_staged(&self, q_staged: &MxArray, rows: i64) -> Result<MxArray> {
        if q_staged.ndim()? == 3 {
            return Ok(q_staged.clone());
        }
        let group = self.num_heads / self.num_kv_heads;
        q_staged
            .slice(
                &[0, 0, 0, 0],
                &[self.num_kv_heads, rows, group, self.head_dim],
            )?
            .transpose(Some(&[1, 0, 2, 3]))?
            .reshape(&[rows, self.num_heads, self.head_dim])
    }

    /// True when the single-launch Metal pre-staged scope is guaranteed to hit
    /// `use_pre_staged == true` in `mlx_paged_prefill_attention_forward[_tree]`
    /// (so `q` is checked only for `[rows, H_q, D]` shape metadata and never read).
    fn can_use_pre_staged_q_carrier(
        guard_armed: bool,
        first_logical_position: u32,
        query_len: u32,
        is_tree: bool,
    ) -> bool {
        if !cfg!(target_os = "macos") || !guard_armed {
            return false;
        }
        if is_tree {
            // `paged_prefill_attention_tree` never splits across `tile_pieces`
            // and never falls back to portable prefill.
            return true;
        }
        mlx_paged_attn::prefill_plan::tile_pieces(
            first_logical_position,
            query_len,
            mlx_paged_attn::prefill_plan::int8_query_from(
                mlx_paged_attn::prefill_plan::APPLE10_GEN,
            ),
        )
        .len()
            == 1
    }

    /// Zero-node `[rows, H_q, D]` shape carrier when `1 <= rows <= VERIFY_TREE_ROWS`
    /// and `use_pre_staged == true` is guaranteed.
    fn verify_q_shape_carrier(&self, rows: i64) -> Option<&MxArray> {
        if rows >= 1 && (rows as usize) <= self.verify_q_shape_carriers.len() {
            self.verify_q_shape_carriers.get((rows - 1) as usize)
        } else {
            None
        }
    }

    fn rope_prep_params(&self) -> (u32, f32, f32, bool) {
        match self.rope_theta {
            Some(theta) => (self.head_dim as u32, theta, 1.0, self.traditional_rope),
            None => (0, 0.0, 1.0, false),
        }
    }

    fn can_use_inplace_paged_tree(
        &self,
        adapter: &PagedKVCacheAdapter,
        row: PagedRaggedRow,
        q_dtype: DType,
    ) -> bool {
        let gpu_ok = (cfg!(target_os = "macos") && crate::accelerator::host_has_metal())
            || crate::accelerator::cuda_ops_available();
        if !gpu_ok
            || !self.supports_inplace_paged_geometry(adapter, q_dtype)
            || !adapter.paged_prefill_attention_supported()
        {
            return false;
        }
        let Ok(expected_window) = u32::try_from(self.sliding_window.unwrap_or(0)) else {
            return false;
        };
        if adapter.sliding_window() != expected_window {
            return false;
        }
        row.query_len >= 1
            && row.query_len <= mlx_paged_attn::prefill_plan::VERIFY_TREE_ROWS
            && i32::try_from(row.first_logical_position).is_ok()
            && i32::try_from(row.query_len).is_ok()
    }

    /// True when a ragged wave has at least one multi-row verify lane (`query_len >= 2`)
    /// and every lane is eligible for in-place MPP `Pass::Verify` / `Pass::Prefill`
    /// attention (both Full INT8/BF16 and SWA BF16 when the SWA ABI is available).
    fn can_use_inplace_paged_verify(
        &self,
        adapter: &PagedKVCacheAdapter,
        rows: &[PagedRaggedRow],
        q_dtype: DType,
    ) -> bool {
        if !self.supports_inplace_paged_geometry(adapter, q_dtype) {
            return false;
        }
        if !adapter.paged_prefill_attention_supported() {
            return false;
        }
        let Ok(expected_window) = u32::try_from(self.sliding_window.unwrap_or(0)) else {
            return false;
        };
        if adapter.sliding_window() != expected_window {
            return false;
        }
        let max_rows = mlx_paged_attn::prefill_plan::max_prefill_rows(
            crate::accelerator::cuda_ops_available(),
        );
        let mut has_multi_row = false;
        for row in rows {
            if row.query_len == 0 || row.query_len > max_rows {
                return false;
            }
            if row.query_len >= 2 {
                has_multi_row = true;
            }
            if i32::try_from(row.first_logical_position).is_err()
                || i32::try_from(row.query_len).is_err()
            {
                return false;
            }
        }
        has_multi_row
    }

    #[cfg(not(feature = "test-hooks"))]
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
        self.forward_paged_inner(
            x,
            adapter,
            paged_idx,
            first_logical_position,
            cached_prefix_len,
            is_prefill,
            window,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_paged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
        window: PagedWindowSlot,
    ) -> Result<MxArray> {
        self.forward_paged_inner(
            x,
            adapter,
            paged_idx,
            first_logical_position,
            cached_prefix_len,
            is_prefill,
            window,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged_inner(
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
        let pos_i32 = i32::try_from(first_logical_position)
            .map_err(|_| Error::from_reason("Muse-Glimmer paged position exceeds i32::MAX"))?;
        let seq_len_i32 = i32::try_from(seq_len)
            .map_err(|_| Error::from_reason("Muse-Glimmer paged seq_len exceeds i32::MAX"))?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let q_dim = self.num_heads * self.head_dim;

        // Validate prefill window admission up front so we never mutate KV pages
        // before rejecting a window mismatch.
        let expected_window = self.sliding_window.unwrap_or(0);
        if is_prefill {
            if !window.carrier().can_carry_a_window() {
                return Err(Error::from_reason(
                    "Muse-Glimmer paged prefill requires an admitted window slot",
                ));
            }
            let admitted_window = window
                .kernel_slot()
                .or_else(|| window.mask_window())
                .unwrap_or(0);
            if window.is_windowed() != self.sliding_window.is_some()
                || admitted_window != expected_window
            {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer paged prefill window mismatch: admitted {admitted_window}, layer {expected_window}"
                )));
            }
        }

        // Round-2 Metal fast path for paged prefill: fused `muse_qkv_prep_d128`
        // consumes the 4-way row-merged `qkv_gate [T, 8704]` directly, writes K/V
        // into vLLM BF16 or INT8 pools, and hands pre-staged `q_staged` + strided
        // `gate_2d` directly into `paged_prefill_attention` (`muse_chunk_attention`
        // when `T >= 32, G == 16, D == 128`). On any refusal (e.g. older metallib
        // or non-BF16 output), reuse the already-computed `combined` projection on
        // the unfused path with zero wasted matmul.
        let mut preprojected_combined: Option<(MxArray, [i64; 3])> = None;
        if is_prefill
            && self.can_try_muse_qkv_prep_d128(adapter, seq_len)
            && self.can_use_inplace_paged_prefill(adapter, seq_len, DType::BFloat16)
            && adapter.paged_prefill_attention_supported()
            && pool_io_dtype.is_none_or(|d| d == DType::BFloat16)
            && pos_i32.checked_add(seq_len_i32).is_some()
            && let Some((merged, [q_end, k_end, v_end])) = &self.qkv_gate_proj
        {
            let combined = if merged.supports_int8_prefill()
                && let Some(pre) = PreparedInt8Prefill::try_new(x)?
            {
                merged.forward_int8_prefill_or(x, Some(&pre))?
            } else {
                merged.forward(x)?
            };
            let total_cols = *v_end + q_dim;
            if combined.dtype()? == DType::BFloat16
                && combined.ndim()? == 3
                && combined.shape_at(2)? == total_cols
                && let Some(seq_id) = adapter.active_seq_id()
                && let Ok((slot_mapping, _)) = adapter.build_single_write_slot_mapping(
                    seq_id,
                    first_logical_position,
                    seq_len as u32,
                    first_logical_position,
                )
            {
                let qkv_gate_2d = combined.reshape(&[seq_len, total_cols])?;
                let rope_offsets = if self.rope_theta.is_some() {
                    let pos_vec: Vec<i32> = (0..seq_len_i32).map(|i| pos_i32 + i).collect();
                    Some(MxArray::from_int32(&pos_vec, &[seq_len])?)
                } else {
                    None
                };
                let (rope_dims, rope_base, rope_scale, traditional_rope) = self.rope_prep_params();
                if let Ok(q_staged) = adapter.muse_qkv_prep_d128(
                    paged_idx,
                    &qkv_gate_2d,
                    rope_offsets.as_ref(),
                    &slot_mapping,
                    self.num_heads as u32,
                    self.qk_scale_factor as f32,
                    self.qk_norm_eps,
                    rope_dims,
                    rope_base,
                    rope_scale,
                    traditional_rope,
                ) {
                    #[cfg(any(test, feature = "test-hooks"))]
                    TEST_MUSE_QKV_PREP_CALLS.with(|c| c.set(c.get() + 1));

                    let gate_2d = qkv_gate_2d.slice(&[0, *v_end], &[seq_len, total_cols])?;
                    let q_is_3d = q_staged.ndim()? == 3;
                    let owned_q_3d;
                    let q_3d_ref = if q_is_3d {
                        &q_staged
                    } else {
                        owned_q_3d = self.lazy_q_3d_from_staged(&q_staged, seq_len)?;
                        &owned_q_3d
                    };
                    let guard = PrefillGateScopeGuard::arm(
                        Some(&gate_2d),
                        if q_is_3d { None } else { Some(&q_staged) },
                        pos_i32,
                        seq_len_i32,
                        self.num_heads as i32,
                        self.num_kv_heads as i32,
                        self.head_dim as i32,
                    );
                    let attn_3d = adapter
                        .paged_prefill_attention(
                            paged_idx,
                            q_3d_ref,
                            first_logical_position,
                            mlx_paged_attn::prefill_plan::Pass::Prefill,
                            scale as f32,
                        )
                        .map_err(Error::from_reason)?;
                    let fused_rows = guard.disarm();
                    let attended =
                        cast_if_needed(attn_3d, Some(x_dtype))?.reshape(&[1, seq_len, q_dim])?;
                    let gated = if fused_rows == seq_len_i32 {
                        attended
                    } else {
                        let gate_3d = gate_2d.expand_dims(0)?;
                        Activations::sigmoid_mul_compiled(&gate_3d, &attended)?
                    };
                    return self
                        .o_proj
                        .forward_mixer_output_int8_prefill(&gated, None, true);
                }
            }
            preprojected_combined = Some((combined, [*q_end, *k_end, *v_end]));
        }

        // Project Q, K, V, Gate BEFORE SDPA so `x` dies before attention.
        let (q_raw, k_raw, v_raw, gate) =
            if let Some((combined, [q_end, k_end, v_end])) = preprojected_combined {
                let last = combined.ndim()? as i32 - 1;
                let parts = combined.split_sections(&[q_end, k_end, v_end], last)?;
                (
                    parts[0].clone(),
                    parts[1].clone(),
                    parts[2].clone(),
                    parts[3].clone(),
                )
            } else {
                self.project_qkv_gate(x, is_prefill)?
            };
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

        let prepared_qk = if self.rope_theta.is_some() {
            let offsets = MxArray::from_int32(&[pos_i32], &[1])?;
            let (q_rot, k_rot) =
                self.apply_sliding_qk_norm_rope(&q_4d, &k_4d, &offsets, Some(pos_i32))?;
            let q_rot = cast_if_needed(q_rot, pool_io_dtype)?;
            let k_rot = cast_if_needed(k_rot, pool_io_dtype)?;
            let k_paged = if seq_len == 1 {
                k_rot.reshape(&[1, self.num_kv_heads, self.head_dim])?
            } else {
                k_rot.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
                    seq_len,
                    self.num_kv_heads,
                    self.head_dim,
                ])?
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

        let mut gate_fused = false;

        let attended = if is_prefill {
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
                            q_bhtd.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
                                seq_len,
                                self.num_heads,
                                self.head_dim,
                            ])?
                        }
                    }
                };
                let gate_for_scope = (gate.dtype()? == DType::BFloat16).then_some(&gate);
                let guard = PrefillGateScopeGuard::arm(
                    gate_for_scope,
                    None,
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
                cast_if_needed(attn_3d, Some(x_dtype))?.reshape(&[
                    1,
                    seq_len,
                    self.num_heads * self.head_dim,
                ])?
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

    /// KV-only paged prefill update for non-final chunks on Layer `num_layers - 1`
    /// (when not a DFlash2 tap layer): projects only K/V, applies K-norm (+ RoPE
    /// if sliding), and writes all `seq_len` rows into the paged KV cache while
    /// completely skipping Q/Gate projections, Attention, and O-proj.
    pub(crate) fn forward_paged_prefill_kv_only(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        first_logical_position: u32,
    ) -> Result<()> {
        let shape = x.shape()?;
        if shape.as_ref().len() != 3 || shape[0] != 1 {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer paged KV-only prefill expects [1,T,H], got {:?}",
                shape.as_ref()
            )));
        }
        let seq_len = shape[1];
        let pool_io_dtype = adapter.paged_operand_dtype();

        let (k_raw, v_raw) = self.project_kv_only(x, true)?;
        let k_4d = k_raw.reshape(&[1, seq_len, self.num_kv_heads, self.head_dim])?;
        let v_cast = cast_if_needed(v_raw, pool_io_dtype)?;
        let v_paged = v_cast.reshape(&[seq_len, self.num_kv_heads, self.head_dim])?;

        let k_paged = if self.rope_theta.is_some() {
            let pos_i32 = i32::try_from(first_logical_position)
                .map_err(|_| Error::from_reason("Muse-Glimmer paged position exceeds i32::MAX"))?;
            let k_bhtd =
                rms_norm_unscaled(&k_4d, self.qk_norm_eps)?.transpose(Some(&[0, 2, 1, 3]))?;
            let rope = self
                .rope
                .as_ref()
                .ok_or_else(|| Error::from_reason("sliding RoPE missing"))?;
            let k_rot = cast_if_needed(rope.forward(&k_bhtd, Some(pos_i32))?, pool_io_dtype)?;
            if seq_len == 1 {
                k_rot.reshape(&[1, self.num_kv_heads, self.head_dim])?
            } else {
                k_rot.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
                    seq_len,
                    self.num_kv_heads,
                    self.head_dim,
                ])?
            }
        } else {
            let k_bthd =
                cast_if_needed(rms_norm_unscaled(&k_4d, self.qk_norm_eps)?, pool_io_dtype)?;
            k_bthd.reshape(&[seq_len, self.num_kv_heads, self.head_dim])?
        };

        write_kv_chunk(
            adapter,
            paged_idx,
            &k_paged,
            &v_paged,
            first_logical_position,
            "muse_glimmer",
        )
        .map_err(Error::from_reason)
    }

    /// Last-row-trimmed paged prefill attention for the final chunk on Layer
    /// `num_layers - 1` (when not a DFlash2 tap layer and `seq_len > 1`): writes
    /// K/V for ALL `seq_len` rows into the paged KV cache, then computes Q, Gate,
    /// Attention (1 row at `committed = first_logical_position + seq_len - 1`),
    /// sigmoid gating, and O-proj for ONLY the last token (`[1, 1, H]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_prefill_last_only(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        window: PagedWindowSlot,
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.as_ref().len() != 3 || shape[0] != 1 || shape[1] <= 0 {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer paged last-only prefill expects [1,T,H] with T > 0, got {:?}",
                shape.as_ref()
            )));
        }
        let seq_len = shape[1];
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

        let x_dtype = x.dtype()?;
        let pool_io_dtype = adapter.paged_operand_dtype();

        // 1. Project & write K/V for ALL `seq_len` rows so KV cache stays complete.
        let (k_raw, v_raw) = self.project_kv_only(x, true)?;
        let k_4d = k_raw.reshape(&[1, seq_len, self.num_kv_heads, self.head_dim])?;
        let v_cast = cast_if_needed(v_raw, pool_io_dtype)?;
        let v_paged = v_cast.reshape(&[seq_len, self.num_kv_heads, self.head_dim])?;

        let (k_paged, k_bhtd_chunk) = if self.rope_theta.is_some() {
            let pos_i32 = i32::try_from(first_logical_position)
                .map_err(|_| Error::from_reason("Muse-Glimmer paged position exceeds i32::MAX"))?;
            let k_bhtd =
                rms_norm_unscaled(&k_4d, self.qk_norm_eps)?.transpose(Some(&[0, 2, 1, 3]))?;
            let rope = self
                .rope
                .as_ref()
                .ok_or_else(|| Error::from_reason("sliding RoPE missing"))?;
            let k_rot = cast_if_needed(rope.forward(&k_bhtd, Some(pos_i32))?, pool_io_dtype)?;
            let k_paged = if seq_len == 1 {
                k_rot.reshape(&[1, self.num_kv_heads, self.head_dim])?
            } else {
                k_rot.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
                    seq_len,
                    self.num_kv_heads,
                    self.head_dim,
                ])?
            };
            (k_paged, Some(k_rot))
        } else {
            let k_bthd =
                cast_if_needed(rms_norm_unscaled(&k_4d, self.qk_norm_eps)?, pool_io_dtype)?;
            let k_paged = k_bthd.reshape(&[seq_len, self.num_kv_heads, self.head_dim])?;
            (k_paged, None)
        };

        write_kv_chunk(
            adapter,
            paged_idx,
            &k_paged,
            &v_paged,
            first_logical_position,
            "muse_glimmer",
        )
        .map_err(Error::from_reason)?;

        // 2. Project Q and Gate for ONLY the final row (`[1, 1, H]`).
        let x_last = if seq_len == 1 {
            x.clone()
        } else {
            x.slice_axis(1, seq_len - 1, seq_len)?
        };
        let (q_raw_last, gate_last) = self.project_q_gate_only(&x_last)?;
        let q_4d_last = q_raw_last.reshape(&[1, 1, self.num_heads, self.head_dim])?;
        let seq_len_u32 = u32::try_from(seq_len)
            .map_err(|_| Error::from_reason("Muse-Glimmer paged seq_len exceeds u32::MAX"))?;
        let last_pos = first_logical_position
            .checked_add(seq_len_u32 - 1)
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged last position overflow"))?;
        let last_pos_i32 = i32::try_from(last_pos)
            .map_err(|_| Error::from_reason("Muse-Glimmer paged last position exceeds i32::MAX"))?;

        let q_normed = if q_4d_last.dtype()? == DType::BFloat16 {
            rms_norm_scaled(&q_4d_last, &self.q_norm_scale_w, self.qk_norm_eps)?
        } else {
            rms_norm_unscaled(&q_4d_last, self.qk_norm_eps)?.mul_scalar(self.qk_scale_factor)?
        };
        let q_3d_last = if self.rope_theta.is_some() {
            let rope = self
                .rope
                .as_ref()
                .ok_or_else(|| Error::from_reason("sliding RoPE missing"))?;
            let q_bhtd = q_normed.transpose(Some(&[0, 2, 1, 3]))?;
            let q_rot = cast_if_needed(rope.forward(&q_bhtd, Some(last_pos_i32))?, pool_io_dtype)?;
            q_rot.reshape(&[1, self.num_heads, self.head_dim])?
        } else {
            cast_if_needed(q_normed, pool_io_dtype)?.reshape(&[1, self.num_heads, self.head_dim])?
        };

        // 3. Attend ONLY the last 1 row against the complete `0 .. last_pos + 1` KV cache.
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let q_dtype = q_3d_last.dtype()?;
        let mut gate_fused = false;

        let attended = if self.can_use_inplace_paged_prefill(adapter, 1, q_dtype) {
            let gate_for_scope = (gate_last.dtype()? == DType::BFloat16).then_some(&gate_last);
            let guard = PrefillGateScopeGuard::arm(
                gate_for_scope,
                None,
                last_pos_i32,
                1,
                self.num_heads as i32,
                self.num_kv_heads as i32,
                self.head_dim as i32,
            );
            let attn_3d = adapter
                .paged_prefill_attention(
                    paged_idx,
                    &q_3d_last,
                    last_pos,
                    mlx_paged_attn::prefill_plan::Pass::Prefill,
                    scale as f32,
                )
                .map_err(Error::from_reason)?;
            let fused_rows = guard.disarm();
            gate_fused = gate_for_scope.is_some() && fused_rows == 1;
            cast_if_needed(attn_3d, Some(x_dtype))?.reshape(&[
                1,
                1,
                self.num_heads * self.head_dim,
            ])?
        } else {
            let q_bhtd = q_3d_last
                .reshape(&[1, 1, self.num_heads, self.head_dim])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let (keys, values) = if cached_prefix_len == 0 {
                let k_bhtd = match k_bhtd_chunk {
                    Some(k) => k,
                    None => k_paged
                        .reshape(&[1, seq_len, self.num_kv_heads, self.head_dim])?
                        .transpose(Some(&[0, 2, 1, 3]))?,
                };
                let v_bhtd = v_paged
                    .reshape(&[1, seq_len, self.num_kv_heads, self.head_dim])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                (k_bhtd, v_bhtd)
            } else {
                let total_context = cached_prefix_len.saturating_add(seq_len_u32);
                let (keys, values, adapter_window, _key_start) = adapter
                    .gather_kv_for_windowed_prefill(paged_idx, total_context, 1)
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
                .reshape(&[1, 1, self.num_heads * self.head_dim])?
        };

        let gated = if gate_fused {
            attended
        } else {
            Activations::sigmoid_mul_compiled(&gate_last, &attended)?
        };
        // Only 1 row: use fast GEMV `forward` rather than INT8 prefill path.
        self.o_proj.forward(&gated)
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

    #[allow(clippy::too_many_arguments, dead_code)]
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
        self.forward_paged_ragged_with_slot_mapping_inner(
            x,
            adapter,
            paged_idx,
            rows,
            offsets,
            window,
            preserve_owner_projection_graphs,
            None,
            None,
        )
    }

    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn forward_paged_ragged_with_slot_mapping(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
        slot_mapping: Option<(&MxArray, u32)>,
    ) -> Result<MxArray> {
        self.forward_paged_ragged_with_slot_mapping_inner(
            x,
            adapter,
            paged_idx,
            rows,
            offsets,
            window,
            preserve_owner_projection_graphs,
            slot_mapping,
            None,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_paged_ragged_with_slot_mapping(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
        slot_mapping: Option<(&MxArray, u32)>,
    ) -> Result<MxArray> {
        self.forward_paged_ragged_with_slot_mapping_inner(
            x,
            adapter,
            paged_idx,
            rows,
            offsets,
            window,
            preserve_owner_projection_graphs,
            slot_mapping,
            None,
        )
    }

    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_ragged_with_slot_mapping_tree(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
        slot_mapping: Option<(&MxArray, u32)>,
        tree_rows: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_paged_ragged_with_slot_mapping_inner(
            x,
            adapter,
            paged_idx,
            rows,
            offsets,
            window,
            preserve_owner_projection_graphs,
            slot_mapping,
            tree_rows,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_paged_ragged_with_slot_mapping_tree(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
        slot_mapping: Option<(&MxArray, u32)>,
        tree_rows: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_paged_ragged_with_slot_mapping_inner(
            x,
            adapter,
            paged_idx,
            rows,
            offsets,
            window,
            preserve_owner_projection_graphs,
            slot_mapping,
            tree_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged_ragged_with_slot_mapping_inner(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
        slot_mapping: Option<(&MxArray, u32)>,
        tree_rows: Option<&MxArray>,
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
        if tree_rows.is_some() {
            if rows.len() != 1 {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer paged tree attention requires 1 row span, got {}",
                    rows.len()
                )));
            }
            let qlen = rows[0].query_len;
            if qlen == 0 || qlen > mlx_paged_attn::prefill_plan::VERIFY_TREE_ROWS {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer paged tree attention rows {qlen} outside 1..={}",
                    mlx_paged_attn::prefill_plan::VERIFY_TREE_ROWS
                )));
            }
        }
        let x_dtype = x.dtype()?;
        let pool_io_dtype = adapter.paged_operand_dtype();
        let batch = shape[0];
        let hidden = shape[2];
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let scale = 1.0 / (self.head_dim as f64).sqrt();

        let uniform_8_lanes = !preserve_owner_projection_graphs
            && tree_rows.is_none()
            && (2..=4).contains(&rows.len())
            && rows.iter().all(|r| r.query_len == 8);

        let inplace_verify_bf16 = if tree_rows.is_some() {
            if !self.can_use_inplace_paged_tree(adapter, rows[0], DType::BFloat16) {
                return Err(Error::from_reason(
                    "Muse-Glimmer paged tree attention requires GPU in-place paged prefill geometry",
                ));
            }
            true
        } else {
            self.can_use_inplace_paged_verify(adapter, rows, DType::BFloat16)
        };

        // Round-2 Metal fast path for ragged verify & 1..=16-row solo verify trees:
        // fused `muse_qkv_prep_d128` consumes `[T_i, 8704]` zero-copy row slices,
        // writes K/V directly to vLLM BF16/INT8 pools, and feeds `q_staged` +
        // strided `gate_lane` directly into `paged_prefill_attention[_tree]`.
        let mut preprojected_combined: Option<(MxArray, [i64; 3])> = None;
        if !preserve_owner_projection_graphs
            && inplace_verify_bf16
            && self.can_try_muse_qkv_prep_d128(adapter, batch)
            && pool_io_dtype.is_none_or(|d| d == DType::BFloat16)
            && let Some((merged, [q_end, k_end, v_end])) = &self.qkv_gate_proj
        {
            let total_cols = *v_end + q_dim;
            let combined_2d = if uniform_8_lanes && self.qkv_gate_lane_tier_holds(hidden)? {
                let lanes = rows.len() as i64;
                let x_lanes = x.reshape(&[lanes, 8, hidden])?;
                let c = merged.forward_lanes(&x_lanes)?;
                let cols = c.shape_at(2)?;
                c.reshape(&[batch, cols])?
            } else {
                let c = merged.forward(x)?;
                let cols = c.shape_at(2)?;
                c.reshape(&[batch, cols])?
            };

            if combined_2d.dtype()? == DType::BFloat16 && combined_2d.shape_at(1)? == total_cols {
                let (rope_dims, rope_base, rope_scale, traditional_rope) = self.rope_prep_params();
                if rows.len() == 1 {
                    let row = rows[0];
                    let owned_slots = if let Some((slots, _)) = slot_mapping {
                        Some(slots.clone())
                    } else {
                        adapter
                            .build_single_write_slot_mapping(
                                row.seq_id,
                                row.first_logical_position,
                                row.query_len,
                                row.first_logical_position,
                            )
                            .ok()
                            .map(|(s, _)| s)
                    };
                    if let Some(slots_arr) = owned_slots {
                        let rope_offsets = self.rope_theta.map(|_| offsets);
                        if let Ok(q_staged) = adapter.muse_qkv_prep_d128(
                            paged_idx,
                            &combined_2d,
                            rope_offsets,
                            &slots_arr,
                            self.num_heads as u32,
                            self.qk_scale_factor as f32,
                            self.qk_norm_eps,
                            rope_dims,
                            rope_base,
                            rope_scale,
                            traditional_rope,
                        ) {
                            #[cfg(any(test, feature = "test-hooks"))]
                            TEST_MUSE_QKV_PREP_CALLS.with(|c| c.set(c.get() + 1));

                            adapter
                                .activate_request(row.seq_id)
                                .map_err(Error::from_reason)?;
                            let pos_i32 = row.first_logical_position as i32;
                            let qlen_i32 = row.query_len as i32;
                            let pass = if row.query_len <= mlx_paged_attn::prefill_plan::VERIFY_ROWS
                            {
                                mlx_paged_attn::prefill_plan::Pass::Verify
                            } else if row.query_len
                                <= mlx_paged_attn::prefill_plan::VERIFY_TREE_ROWS
                            {
                                mlx_paged_attn::prefill_plan::Pass::VerifyTree
                            } else {
                                mlx_paged_attn::prefill_plan::Pass::Prefill
                            };
                            let gate_2d = combined_2d.slice(&[0, *v_end], &[batch, total_cols])?;
                            let q_is_3d = q_staged.ndim()? == 3;
                            let guard = PrefillGateScopeGuard::arm(
                                Some(&gate_2d),
                                if q_is_3d { None } else { Some(&q_staged) },
                                pos_i32,
                                qlen_i32,
                                self.num_heads as i32,
                                self.num_kv_heads as i32,
                                self.head_dim as i32,
                            );
                            let owned_q_3d;
                            let q_3d_ref = if q_is_3d {
                                &q_staged
                            } else if Self::can_use_pre_staged_q_carrier(
                                guard.armed,
                                row.first_logical_position,
                                row.query_len,
                                tree_rows.is_some(),
                            ) && let Some(carrier) = self.verify_q_shape_carrier(batch)
                            {
                                carrier
                            } else {
                                owned_q_3d = self.lazy_q_3d_from_staged(&q_staged, batch)?;
                                &owned_q_3d
                            };
                            let attn_3d = if let Some(tree_rows_arr) = tree_rows {
                                // Always use `Pass::VerifyTree` (even when `rows <= 8`) so
                                // short-context and SWA trees get page-aware `splits = 1..8`
                                // instead of `Pass::Verify`'s fixed 32-split floor.
                                adapter.paged_prefill_attention_tree(
                                    paged_idx,
                                    q_3d_ref,
                                    row.first_logical_position,
                                    tree_rows_arr,
                                    mlx_paged_attn::prefill_plan::Pass::VerifyTree,
                                    scale as f32,
                                )
                            } else {
                                adapter.paged_prefill_attention(
                                    paged_idx,
                                    q_3d_ref,
                                    row.first_logical_position,
                                    pass,
                                    scale as f32,
                                )
                            }
                            .map_err(Error::from_reason)?;
                            let fused_rows = guard.disarm();
                            let attended = cast_if_needed(attn_3d, Some(x_dtype))?
                                .reshape(&[batch, 1, q_dim])?;
                            let output = if fused_rows == qlen_i32 {
                                attended
                            } else {
                                let gate_3d = gate_2d.expand_dims(1)?;
                                Activations::sigmoid_mul_compiled(&gate_3d, &attended)?
                            };
                            return self.o_proj.forward(&output);
                        }
                    }
                } else {
                    let owned_slots = if let Some((slots, _)) = slot_mapping {
                        Some(slots.clone())
                    } else {
                        adapter.build_ragged_slot_mapping(rows).ok().map(|(s, _)| s)
                    };
                    if let Some(slots_arr) = owned_slots {
                        if crate::accelerator::cuda_ops_available()
                            && !crate::accelerator::host_has_metal()
                        {
                            // CUDA single-launch wave prep: all lanes in a layer share the
                            // same `LayerKVPool`, and CUDA `muse_qkv_prep_d128` outputs
                            // contiguous row-major `[total_T, H_q, 128]` directly, so one
                            // dispatch preps the full concatenated wave and each lane takes
                            // a zero-copy row slice.
                            let full_offsets = self.rope_theta.map(|_| offsets);
                            if let Ok(q_all) = adapter.muse_qkv_prep_d128(
                                paged_idx,
                                &combined_2d,
                                full_offsets,
                                &slots_arr,
                                self.num_heads as u32,
                                self.qk_scale_factor as f32,
                                self.qk_norm_eps,
                                rope_dims,
                                rope_base,
                                rope_scale,
                                traditional_rope,
                            ) {
                                #[cfg(any(test, feature = "test-hooks"))]
                                TEST_MUSE_QKV_PREP_CALLS.with(|c| c.set(c.get() + 1));

                                let owned_q_all_3d;
                                let q_all_3d = if q_all.ndim()? == 3 {
                                    &q_all
                                } else {
                                    owned_q_all_3d = self.lazy_q_3d_from_staged(&q_all, batch)?;
                                    &owned_q_all_3d
                                };
                                let mut gated_lanes: Vec<MxArray> = Vec::with_capacity(rows.len());
                                let mut row_start = 0i64;
                                for row in rows {
                                    let qlen = i64::from(row.query_len);
                                    let row_end = row_start + qlen;
                                    let q_lane = q_all_3d.slice_axis(0, row_start, row_end)?;
                                    adapter
                                        .activate_request(row.seq_id)
                                        .map_err(Error::from_reason)?;
                                    let pos_i32 = row.first_logical_position as i32;
                                    let qlen_i32 = row.query_len as i32;
                                    let pass = if row.query_len
                                        <= mlx_paged_attn::prefill_plan::VERIFY_ROWS
                                    {
                                        mlx_paged_attn::prefill_plan::Pass::Verify
                                    } else {
                                        mlx_paged_attn::prefill_plan::Pass::Prefill
                                    };
                                    let gate_lane = combined_2d
                                        .slice(&[row_start, *v_end], &[row_end, total_cols])?;
                                    let guard = PrefillGateScopeGuard::arm(
                                        Some(&gate_lane),
                                        None,
                                        pos_i32,
                                        qlen_i32,
                                        self.num_heads as i32,
                                        self.num_kv_heads as i32,
                                        self.head_dim as i32,
                                    );
                                    let attn_3d = adapter
                                        .paged_prefill_attention(
                                            paged_idx,
                                            &q_lane,
                                            row.first_logical_position,
                                            pass,
                                            scale as f32,
                                        )
                                        .map_err(Error::from_reason)?;
                                    let fused_rows = guard.disarm();
                                    let lane_out = cast_if_needed(attn_3d, Some(x_dtype))?
                                        .reshape(&[qlen, 1, q_dim])?;
                                    if fused_rows == qlen_i32 {
                                        gated_lanes.push(lane_out);
                                    } else {
                                        let gate_3d = gate_lane.expand_dims(1)?;
                                        gated_lanes.push(Activations::sigmoid_mul_compiled(
                                            &gate_3d, &lane_out,
                                        )?);
                                    }
                                    row_start = row_end;
                                }
                                let refs: Vec<&MxArray> = gated_lanes.iter().collect();
                                let output = MxArray::concatenate_many(refs, Some(0))?;
                                return if uniform_8_lanes && self.o_proj_lane_tier_holds(q_dim)? {
                                    let lanes = rows.len() as i64;
                                    let reshaped = output.reshape(&[lanes, 8, q_dim])?;
                                    self.o_proj
                                        .forward_lanes(&reshaped)?
                                        .reshape(&[batch, 1, hidden])
                                } else {
                                    self.o_proj.forward(&output)
                                };
                            }
                        } else {
                            let row0 = rows[0];
                            let qlen0 = i64::from(row0.query_len);
                            let qkv_lane0 = combined_2d.slice_axis(0, 0, qlen0)?;
                            let slots_lane0 = slots_arr.slice_axis(0, 0, qlen0)?;
                            let offsets_lane0 = if self.rope_theta.is_some() {
                                Some(offsets.slice_axis(0, 0, qlen0)?)
                            } else {
                                None
                            };
                            if let Ok(q_staged0) = adapter.muse_qkv_prep_d128(
                                paged_idx,
                                &qkv_lane0,
                                offsets_lane0.as_ref(),
                                &slots_lane0,
                                self.num_heads as u32,
                                self.qk_scale_factor as f32,
                                self.qk_norm_eps,
                                rope_dims,
                                rope_base,
                                rope_scale,
                                traditional_rope,
                            ) {
                                #[cfg(any(test, feature = "test-hooks"))]
                                TEST_MUSE_QKV_PREP_CALLS.with(|c| c.set(c.get() + 1));

                                let mut gated_lanes: Vec<MxArray> = Vec::with_capacity(rows.len());
                                let mut row_start = 0i64;
                                let mut q_staged_opt = Some(q_staged0);
                                for (lane_idx, row) in rows.iter().enumerate() {
                                    let qlen = i64::from(row.query_len);
                                    let row_end = row_start + qlen;
                                    let q_staged = if lane_idx == 0 {
                                        q_staged_opt.take().ok_or_else(|| {
                                            Error::from_reason("missing lane 0 q_staged")
                                        })?
                                    } else {
                                        let qkv_lane =
                                            combined_2d.slice_axis(0, row_start, row_end)?;
                                        let slots_lane =
                                            slots_arr.slice_axis(0, row_start, row_end)?;
                                        let offsets_lane = if self.rope_theta.is_some() {
                                            Some(offsets.slice_axis(0, row_start, row_end)?)
                                        } else {
                                            None
                                        };
                                        let qs = adapter
                                            .muse_qkv_prep_d128(
                                                paged_idx,
                                                &qkv_lane,
                                                offsets_lane.as_ref(),
                                                &slots_lane,
                                                self.num_heads as u32,
                                                self.qk_scale_factor as f32,
                                                self.qk_norm_eps,
                                                rope_dims,
                                                rope_base,
                                                rope_scale,
                                                traditional_rope,
                                            )
                                            .map_err(Error::from_reason)?;
                                        #[cfg(any(test, feature = "test-hooks"))]
                                        TEST_MUSE_QKV_PREP_CALLS.with(|c| c.set(c.get() + 1));
                                        qs
                                    };
                                    adapter
                                        .activate_request(row.seq_id)
                                        .map_err(Error::from_reason)?;
                                    let pos_i32 = row.first_logical_position as i32;
                                    let qlen_i32 = row.query_len as i32;
                                    let pass = if row.query_len
                                        <= mlx_paged_attn::prefill_plan::VERIFY_ROWS
                                    {
                                        mlx_paged_attn::prefill_plan::Pass::Verify
                                    } else {
                                        mlx_paged_attn::prefill_plan::Pass::Prefill
                                    };
                                    let gate_lane = combined_2d
                                        .slice(&[row_start, *v_end], &[row_end, total_cols])?;
                                    let guard = PrefillGateScopeGuard::arm(
                                        Some(&gate_lane),
                                        Some(&q_staged),
                                        pos_i32,
                                        qlen_i32,
                                        self.num_heads as i32,
                                        self.num_kv_heads as i32,
                                        self.head_dim as i32,
                                    );
                                    let owned_q_lane;
                                    let q_lane_ref = if Self::can_use_pre_staged_q_carrier(
                                        guard.armed,
                                        row.first_logical_position,
                                        row.query_len,
                                        false,
                                    ) && let Some(carrier) =
                                        self.verify_q_shape_carrier(qlen)
                                    {
                                        carrier
                                    } else {
                                        owned_q_lane =
                                            self.lazy_q_3d_from_staged(&q_staged, qlen)?;
                                        &owned_q_lane
                                    };
                                    let attn_3d = adapter
                                        .paged_prefill_attention(
                                            paged_idx,
                                            q_lane_ref,
                                            row.first_logical_position,
                                            pass,
                                            scale as f32,
                                        )
                                        .map_err(Error::from_reason)?;
                                    let fused_rows = guard.disarm();
                                    let lane_out = cast_if_needed(attn_3d, Some(x_dtype))?
                                        .reshape(&[qlen, 1, q_dim])?;
                                    if fused_rows == qlen_i32 {
                                        gated_lanes.push(lane_out);
                                    } else {
                                        let gate_3d = gate_lane.expand_dims(1)?;
                                        gated_lanes.push(Activations::sigmoid_mul_compiled(
                                            &gate_3d, &lane_out,
                                        )?);
                                    }
                                    row_start = row_end;
                                }
                                let refs: Vec<&MxArray> = gated_lanes.iter().collect();
                                let output = MxArray::concatenate_many(refs, Some(0))?;
                                return if uniform_8_lanes && self.o_proj_lane_tier_holds(q_dim)? {
                                    let lanes = rows.len() as i64;
                                    let reshaped = output.reshape(&[lanes, 8, q_dim])?;
                                    self.o_proj
                                        .forward_lanes(&reshaped)?
                                        .reshape(&[batch, 1, hidden])
                                } else {
                                    self.o_proj.forward(&output)
                                };
                            }
                        }
                    }
                }
            }
            preprojected_combined = Some((combined_2d, [*q_end, *k_end, *v_end]));
        }

        let (q, k, v, gate) = if let Some((combined_2d, [q_end, k_end, v_end])) =
            preprojected_combined
        {
            let parts = combined_2d.split_sections(&[q_end, k_end, v_end], 1)?;
            (
                parts[0].expand_dims(1)?,
                parts[1].expand_dims(1)?,
                parts[2].expand_dims(1)?,
                parts[3].expand_dims(1)?,
            )
        } else if preserve_owner_projection_graphs {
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
                ql.reshape(&[batch, 1, q_dim])?,
                kl.reshape(&[batch, 1, kv_dim])?,
                vl.reshape(&[batch, 1, kv_dim])?,
                gl.reshape(&[batch, 1, q_dim])?,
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

        if let Some((slots, total_queries)) = slot_mapping {
            adapter
                .update_keys_values_native_with_slot_mapping(
                    paged_idx,
                    &k,
                    &v,
                    slots,
                    total_queries,
                )
                .map_err(Error::from_reason)?;
        } else {
            adapter
                .update_keys_values_native_ragged(paged_idx, &k, &v, rows)
                .map_err(Error::from_reason)?;
        }

        let q_dtype = q.dtype()?;
        let output = if let Some(tree_rows_arr) = tree_rows {
            let row = rows[0];
            if !self.can_use_inplace_paged_tree(adapter, row, q_dtype) {
                return Err(Error::from_reason(
                    "Muse-Glimmer paged tree attention requires Metal BF16 in-place geometry",
                ));
            }
            let gate_2d = if gate.dtype()? == DType::BFloat16 {
                Some(gate.reshape(&[batch, q_dim])?)
            } else {
                None
            };
            adapter
                .activate_request(row.seq_id)
                .map_err(Error::from_reason)?;
            let pos_i32 = row.first_logical_position as i32;
            let qlen_i32 = row.query_len as i32;
            let guard = PrefillGateScopeGuard::arm(
                gate_2d.as_ref(),
                None,
                pos_i32,
                qlen_i32,
                self.num_heads as i32,
                self.num_kv_heads as i32,
                self.head_dim as i32,
            );
            // Always use `Pass::VerifyTree` (even when `rows <= 8`) so short-context
            // and SWA trees get page-aware `splits = 1..8` instead of `Pass::Verify`'s
            // fixed 32-split floor.
            let attn_3d = adapter
                .paged_prefill_attention_tree(
                    paged_idx,
                    &q,
                    row.first_logical_position,
                    tree_rows_arr,
                    mlx_paged_attn::prefill_plan::Pass::VerifyTree,
                    scale as f32,
                )
                .map_err(Error::from_reason)?;
            let fused_rows = guard.disarm();
            let lane_gated = gate_2d.is_some() && fused_rows == qlen_i32;
            let attended = cast_if_needed(attn_3d, Some(x_dtype))?.reshape(&[batch, 1, q_dim])?;
            if lane_gated {
                attended
            } else {
                Activations::sigmoid_mul_compiled(&gate, &attended)?
            }
        } else if self.can_use_inplace_paged_verify(adapter, rows, q_dtype) {
            let gate_2d = if gate.dtype()? == DType::BFloat16 {
                Some(gate.reshape(&[batch, q_dim])?)
            } else {
                None
            };
            if rows.len() == 1 {
                let row = rows[0];
                adapter
                    .activate_request(row.seq_id)
                    .map_err(Error::from_reason)?;
                let pos_i32 = row.first_logical_position as i32;
                let qlen_i32 = row.query_len as i32;
                let pass = if row.query_len <= mlx_paged_attn::prefill_plan::VERIFY_ROWS {
                    mlx_paged_attn::prefill_plan::Pass::Verify
                } else {
                    mlx_paged_attn::prefill_plan::Pass::Prefill
                };
                let guard = PrefillGateScopeGuard::arm(
                    gate_2d.as_ref(),
                    None,
                    pos_i32,
                    qlen_i32,
                    self.num_heads as i32,
                    self.num_kv_heads as i32,
                    self.head_dim as i32,
                );
                let attn_3d = adapter
                    .paged_prefill_attention(
                        paged_idx,
                        &q,
                        row.first_logical_position,
                        pass,
                        scale as f32,
                    )
                    .map_err(Error::from_reason)?;
                let fused_rows = guard.disarm();
                let lane_gated = gate_2d.is_some() && fused_rows == qlen_i32;
                let attended =
                    cast_if_needed(attn_3d, Some(x_dtype))?.reshape(&[batch, 1, q_dim])?;
                if lane_gated {
                    attended
                } else {
                    Activations::sigmoid_mul_compiled(&gate, &attended)?
                }
            } else {
                let mut lane_outputs: Vec<(MxArray, i64, i64, bool)> =
                    Vec::with_capacity(rows.len());
                let mut all_gated = true;
                let mut any_gated = false;
                let mut row_start = 0i64;
                for row in rows {
                    let qlen = i64::from(row.query_len);
                    let row_end = row_start + qlen;
                    adapter
                        .activate_request(row.seq_id)
                        .map_err(Error::from_reason)?;
                    let q_lane = q.slice_axis(0, row_start, row_end)?;
                    let gate_lane = gate_2d
                        .as_ref()
                        .map(|g| g.slice_axis(0, row_start, row_end))
                        .transpose()?;
                    let pos_i32 = row.first_logical_position as i32;
                    let qlen_i32 = row.query_len as i32;
                    let pass = if row.query_len <= mlx_paged_attn::prefill_plan::VERIFY_ROWS {
                        mlx_paged_attn::prefill_plan::Pass::Verify
                    } else {
                        mlx_paged_attn::prefill_plan::Pass::Prefill
                    };
                    let guard = PrefillGateScopeGuard::arm(
                        gate_lane.as_ref(),
                        None,
                        pos_i32,
                        qlen_i32,
                        self.num_heads as i32,
                        self.num_kv_heads as i32,
                        self.head_dim as i32,
                    );
                    let attn_3d = adapter
                        .paged_prefill_attention(
                            paged_idx,
                            &q_lane,
                            row.first_logical_position,
                            pass,
                            scale as f32,
                        )
                        .map_err(Error::from_reason)?;
                    let fused_rows = guard.disarm();
                    let lane_gated = gate_lane.is_some() && fused_rows == qlen_i32;
                    let lane_out =
                        cast_if_needed(attn_3d, Some(x_dtype))?.reshape(&[qlen, 1, q_dim])?;
                    all_gated &= lane_gated;
                    any_gated |= lane_gated;
                    lane_outputs.push((lane_out, row_start, row_end, lane_gated));
                    row_start = row_end;
                }
                if all_gated {
                    let refs: Vec<&MxArray> = lane_outputs.iter().map(|(o, ..)| o).collect();
                    MxArray::concatenate_many(refs, Some(0))?
                } else if !any_gated {
                    let refs: Vec<&MxArray> = lane_outputs.iter().map(|(o, ..)| o).collect();
                    let attended = MxArray::concatenate_many(refs, Some(0))?;
                    Activations::sigmoid_mul_compiled(&gate, &attended)?
                } else {
                    let mut gated_lanes = Vec::with_capacity(lane_outputs.len());
                    for (lane_out, start, end, lane_gated) in lane_outputs {
                        if lane_gated {
                            gated_lanes.push(lane_out);
                        } else {
                            let gate_slice = gate.slice_axis(0, start, end)?;
                            gated_lanes
                                .push(Activations::sigmoid_mul_compiled(&gate_slice, &lane_out)?);
                        }
                    }
                    let refs: Vec<&MxArray> = gated_lanes.iter().collect();
                    MxArray::concatenate_many(refs, Some(0))?
                }
            }
        } else {
            let attended = adapter
                .gather_kv_for_ragged_graph(paged_idx, &q, rows, scale as f32, 1.0)
                .map_err(Error::from_reason)?;
            let attended = cast_if_needed(attended, Some(x_dtype))?.reshape(&[batch, 1, q_dim])?;
            Activations::sigmoid_mul_compiled(&gate, &attended)?
        };
        if preserve_owner_projection_graphs {
            super::row_exact::forward_owner_spans(&output, rows, |row| self.o_proj.forward(row))
        } else if uniform_8_lanes && self.o_proj_lane_tier_holds(q_dim)? {
            let lanes = rows.len() as i64;
            let reshaped = output.reshape(&[lanes, 8, q_dim])?;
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
                match merged {
                    LinearProj::Standard(lin) if lin.bias_ref().is_none() => {
                        let w = lin.weight_ref();
                        self.q_proj = LinearProj::Standard(Linear::from_weights(
                            &w.slice_axis(0, 0, *q_end)?,
                            None,
                        )?);
                        self.k_proj = LinearProj::Standard(Linear::from_weights(
                            &w.slice_axis(0, *q_end, *k_end)?,
                            None,
                        )?);
                        self.v_proj = LinearProj::Standard(Linear::from_weights(
                            &w.slice_axis(0, *k_end, *v_end)?,
                            None,
                        )?);
                        self.gate_proj = LinearProj::Standard(Linear::from_weights(
                            &w.slice_axis(0, *v_end, total)?,
                            None,
                        )?);
                    }
                    _ => {
                        self.q_proj = merged.slice_rows(0, *q_end)?.with_amax_key(q_key);
                        self.k_proj = merged.slice_rows(*q_end, *k_end)?.with_amax_key(k_key);
                        self.v_proj = merged.slice_rows(*k_end, *v_end)?.with_amax_key(v_key);
                        self.gate_proj = merged.slice_rows(*v_end, total)?.with_amax_key(g_key);
                    }
                }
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
        if promoted > 0 {
            self.qkv_gate_lane_tier_cache = OnceLock::new();
            self.o_proj_lane_tier_cache = OnceLock::new();
        }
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
