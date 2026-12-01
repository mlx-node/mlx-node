//! Qwen3.5 MoE grouped-GGUF (`mlx_splash_moe`) extensions on
//! [`crate::moe::switch::SwitchGLU`], plus compatibility re-exports of the
//! shared switch types.

use crate::array::MxArray;
use crate::models::quantized_linear::MLPVariant;
use napi::bindgen_prelude::*;

pub use crate::moe::switch::{SwitchGLU, SwitchProj};

impl SwitchGLU {
    /// The grouped GGUF path keeps routing, shared experts and all three
    /// projections on the GPU. Other formats/devices keep the generic path.
    pub(crate) fn supports_grouped(&self, shared: &MLPVariant, x: &MxArray) -> Result<bool> {
        if !unsafe { mlx_sys::mlx_splash_moe_available() }
            || x.dtype()? != crate::array::DType::BFloat16
        {
            return Ok(false);
        }
        let shape = x.shape()?;
        if shape.len() != 2 || shape[0] < 1 || shape[0] > 2048 || shape[1] % 256 != 0 {
            return Ok(false);
        }
        let compatible = self.grouped_compatible(shared)?;
        if compatible
            && shape[0] == 1
            && shape[1] % 512 == 0
            && std::env::var("MLX_MOE_T64_M1").is_ok_and(|v| v == "1")
        {
            let projections = [&self.gate_proj, &self.up_proj, &self.down_proj];
            let mut exact_m1 = true;
            for projection in projections {
                exact_m1 &= match projection {
                    SwitchProj::Quantized(q) => {
                        q.mode().ends_with("@t64") && q.get_weight().shape_at(1)? % 512 == 0
                    }
                    _ => false,
                };
            }
            if exact_m1 {
                return Ok(false);
            }
        }
        Ok(compatible)
    }

    fn grouped_compatible(&self, shared: &MLPVariant) -> Result<bool> {
        let (SwitchProj::Quantized(g), SwitchProj::Quantized(u), SwitchProj::Quantized(d)) =
            (&self.gate_proj, &self.up_proj, &self.down_proj)
        else {
            return Ok(false);
        };
        let MLPVariant::Quantized {
            gate_proj: sg,
            up_proj: su,
            down_proj: sd,
            ..
        } = shared
        else {
            return Ok(false);
        };
        let modes = [
            g.mode(),
            u.mode(),
            d.mode(),
            sg.mode(),
            su.mode(),
            sd.mode(),
        ];
        if modes.iter().any(|mode| grouped_format(mode).is_none()) {
            return Ok(false);
        }
        if [g, u, d].iter().any(|q| q.outer_scale().is_some()) {
            return Ok(false);
        }
        if [sg, su, sd]
            .iter()
            .any(|q| !q.grouped_moe_plain_projection())
        {
            return Ok(false);
        }
        let g_shape = g.get_weight().shape()?;
        if g_shape.len() != 3
            || g_shape[0] < 1
            || g_shape[0] > 256
            || g_shape[1] < 256
            || g_shape[1] % 256 != 0
        {
            return Ok(false);
        }
        let Some(g_format) = grouped_format(g.mode()) else {
            return Ok(false);
        };
        let hidden = g_shape[2] * 32 / i64::from(g_format & 255);
        let intermediate = g_shape[1];
        if hidden < 256 || hidden % 256 != 0 {
            return Ok(false);
        }
        for (j, q) in [g, u, d].into_iter().enumerate() {
            let Some(format) = grouped_format(q.mode()) else {
                return Ok(false);
            };
            let (n, k) = if j == 2 {
                (hidden, intermediate)
            } else {
                (intermediate, hidden)
            };
            if q.get_weight().shape()?.as_ref() != [g_shape[0], n, k * i64::from(format & 255) / 32]
            {
                return Ok(false);
            }
        }
        for (j, q) in [sg, su, sd].into_iter().enumerate() {
            let Some(format) = grouped_format(q.mode()) else {
                return Ok(false);
            };
            let (n, k) = if j == 2 {
                (hidden, intermediate)
            } else {
                (intermediate, hidden)
            };
            if q.get_weight().shape()?.as_ref() != [n, k * i64::from(format & 255) / 32] {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn tile_grouped_layout(&mut self, shared: &MLPVariant) -> Result<bool> {
        if !unsafe { mlx_sys::mlx_splash_moe_available() } || !self.grouped_compatible(shared)? {
            return Ok(false);
        }
        for projection in [&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj] {
            if let SwitchProj::Quantized(q) = projection {
                q.tile_grouped_layout()?;
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_grouped(
        &self,
        x: &MxArray,
        logits: &MxArray,
        shared_logits: &MxArray,
        shared: &MLPVariant,
        top_k: i32,
        normalize: bool,
        row_budget: Option<&MxArray>,
    ) -> Result<MxArray> {
        let (SwitchProj::Quantized(g), SwitchProj::Quantized(u), SwitchProj::Quantized(d)) =
            (&self.gate_proj, &self.up_proj, &self.down_proj)
        else {
            return Err(Error::from_reason(
                "grouped MoE needs quantized routed experts",
            ));
        };
        let MLPVariant::Quantized {
            gate_proj: sg,
            up_proj: su,
            down_proj: sd,
            ..
        } = shared
        else {
            return Err(Error::from_reason(
                "grouped MoE needs a quantized shared expert",
            ));
        };
        let mut arrays = vec![x.handle.0, logits.handle.0, shared_logits.handle.0];
        let mut formats = Vec::with_capacity(6);
        for q in [g, u, d] {
            formats.push(
                grouped_format(q.mode())
                    .ok_or_else(|| Error::from_reason("unsupported routed MoE format"))?,
            );
            arrays.extend([
                q.get_weight().handle.0,
                q.get_scales().handle.0,
                q.get_biases()
                    .ok_or_else(|| Error::from_reason("missing routed MoE super-scales"))?
                    .handle
                    .0,
            ]);
        }
        for q in [sg, su, sd] {
            formats.push(
                grouped_format(q.mode())
                    .ok_or_else(|| Error::from_reason("unsupported shared MoE format"))?,
            );
            arrays.extend([
                q.get_weight().handle.0,
                q.get_scales().handle.0,
                q.get_biases()
                    .ok_or_else(|| Error::from_reason("missing shared MoE super-scales"))?
                    .handle
                    .0,
            ]);
        }
        if let Some(budget) = row_budget {
            if budget.dtype()? != crate::array::DType::Int32 || budget.size()? != 1 {
                return Err(Error::from_reason(
                    "grouped MoE row budget must be one int32 value",
                ));
            }
            arrays.push(budget.handle.0);
        }
        let handle = unsafe {
            mlx_sys::mlx_splash_moe(
                arrays.as_ptr(),
                arrays.len(),
                formats.as_ptr(),
                top_k,
                normalize,
            )
        };
        MxArray::from_handle(handle, "grouped GGUF MoE")
    }

    /// Whether the CUDA grouped MoE engine (`mlx_qwen35_moe_cuda`) can handle
    /// this `SwitchGLU` directly (RowMajor K-Quant `q4k`/`q5k`/`q6k` or `nvfp4`,
    /// both decode `M = 1..16` and prefill `M >= 17`). Metal/macOS always returns
    /// `false` so `mlx_splash_moe` stays untouched.
    pub(crate) fn supports_grouped_cuda(
        &self,
        x: &MxArray,
        num_experts: i32,
        top_k: i32,
    ) -> Result<bool> {
        if !crate::accelerator::cuda_ops_available() || x.dtype()? != crate::array::DType::BFloat16
        {
            return Ok(false);
        }
        let shape = x.shape()?;
        if shape.len() != 2 {
            return Ok(false);
        }
        let m = shape[0];
        let hidden = shape[1];
        if !(1..=65535).contains(&m) || hidden < 256 || hidden % 256 != 0 {
            return Ok(false);
        }
        if !(1..=512).contains(&num_experts) || !(1..=16).contains(&top_k) || top_k > num_experts {
            return Ok(false);
        }
        let p = m.saturating_mul(i64::from(top_k));
        let max_tiles = (p + 63) / 64 + i64::from(num_experts);
        if p > 262_144 || max_tiles > 65535 {
            return Ok(false);
        }
        let (SwitchProj::Quantized(g), SwitchProj::Quantized(u), SwitchProj::Quantized(d)) =
            (&self.gate_proj, &self.up_proj, &self.down_proj)
        else {
            return Ok(false);
        };
        let (Some(g_fmt), Some(u_fmt), Some(d_fmt)) = (
            cuda_moe_format(g.mode()),
            cuda_moe_format(u.mode()),
            cuda_moe_format(d.mode()),
        ) else {
            return Ok(false);
        };
        if (g_fmt == CUDA_MOE_FMT_NVFP4) != (u_fmt == CUDA_MOE_FMT_NVFP4) {
            return Ok(false);
        }
        let g_shape = g.get_weight().shape()?;
        if g_shape.len() != 3 || g_shape[0] != i64::from(num_experts) {
            return Ok(false);
        }
        let intermediate = g_shape[1];
        if intermediate < 64 || intermediate % 64 != 0 {
            return Ok(false);
        }
        if d_fmt != CUDA_MOE_FMT_NVFP4 && (intermediate < 256 || intermediate % 256 != 0) {
            return Ok(false);
        }
        let e = i64::from(num_experts);
        Ok(cuda_moe_bank_matches(g, g_fmt, e, intermediate, hidden)?
            && cuda_moe_bank_matches(u, u_fmt, e, intermediate, hidden)?
            && cuda_moe_bank_matches(d, d_fmt, e, hidden, intermediate)?)
    }

    /// Execute the grouped CUDA Qwen3.5 MoE engine (`mlx_qwen35_moe_cuda`).
    /// Returns `Ok(None)` if the CUDA backend declines (e.g., SM < 8.0), letting
    /// the caller fall back to the generic path cleanly.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_grouped_cuda(
        &self,
        x: &MxArray,
        router_input: &MxArray,
        router_is_weight: bool,
        shared_out: &MxArray,
        shared_logits: &MxArray,
        top_k: i32,
        normalize: bool,
    ) -> Result<Option<MxArray>> {
        let (SwitchProj::Quantized(g), SwitchProj::Quantized(u), SwitchProj::Quantized(d)) =
            (&self.gate_proj, &self.up_proj, &self.down_proj)
        else {
            return Ok(None);
        };
        let (Some(g_fmt), Some(u_fmt), Some(d_fmt)) = (
            cuda_moe_format(g.mode()),
            cuda_moe_format(u.mode()),
            cuda_moe_format(d.mode()),
        ) else {
            return Ok(None);
        };

        let shared_out_bf16;
        let shared_out_ref = if shared_out.dtype()? == crate::array::DType::BFloat16 {
            shared_out
        } else {
            shared_out_bf16 = shared_out.astype(crate::array::DType::BFloat16)?;
            &shared_out_bf16
        };
        let router_f32;
        let router_ref = match router_input.dtype()? {
            crate::array::DType::BFloat16 | crate::array::DType::Float32 => router_input,
            _ => {
                router_f32 = router_input.astype(crate::array::DType::Float32)?;
                &router_f32
            }
        };
        let slogits_f32;
        let slogits_ref = match shared_logits.dtype()? {
            crate::array::DType::BFloat16 | crate::array::DType::Float32 => shared_logits,
            _ => {
                slogits_f32 = shared_logits.astype(crate::array::DType::Float32)?;
                &slogits_f32
            }
        };

        let prep_outer =
            |q: &crate::models::quantized_linear::QuantizedSwitchLinear| -> Result<Option<MxArray>> {
                match q.outer_scale() {
                    None => Ok(None),
                    Some(os) if os.dtype()? == crate::array::DType::Float32 => Ok(Some(os.clone())),
                    Some(os) => Ok(Some(os.astype(crate::array::DType::Float32)?)),
                }
            };
        let g_outer = prep_outer(g)?;
        let u_outer = prep_outer(u)?;
        let d_outer = prep_outer(d)?;

        let handle = unsafe {
            mlx_sys::mlx_qwen35_moe_cuda(
                x.handle.0,
                router_ref.handle.0,
                router_is_weight,
                shared_out_ref.handle.0,
                slogits_ref.handle.0,
                g.get_weight().handle.0,
                g.get_scales().handle.0,
                g.get_biases().map_or(std::ptr::null_mut(), |b| b.handle.0),
                g_outer
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |o| o.handle.0),
                u.get_weight().handle.0,
                u.get_scales().handle.0,
                u.get_biases().map_or(std::ptr::null_mut(), |b| b.handle.0),
                u_outer
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |o| o.handle.0),
                d.get_weight().handle.0,
                d.get_scales().handle.0,
                d.get_biases().map_or(std::ptr::null_mut(), |b| b.handle.0),
                d_outer
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |o| o.handle.0),
                g_fmt,
                u_fmt,
                d_fmt,
                top_k,
                normalize,
            )
        };
        if handle.is_null() {
            return Ok(None);
        }
        Ok(Some(MxArray::from_handle(handle, "qwen35_moe_cuda")?))
    }
}

const CUDA_MOE_FMT_Q4K: i32 = 0;
const CUDA_MOE_FMT_Q5K: i32 = 1;
const CUDA_MOE_FMT_Q6K: i32 = 2;
const CUDA_MOE_FMT_NVFP4: i32 = 32;

fn cuda_moe_format(mode: &str) -> Option<i32> {
    match mode {
        "q4k" => Some(CUDA_MOE_FMT_Q4K),
        "q5k" => Some(CUDA_MOE_FMT_Q5K),
        "q6k" => Some(CUDA_MOE_FMT_Q6K),
        "nvfp4" => Some(CUDA_MOE_FMT_NVFP4),
        _ => None,
    }
}

fn cuda_moe_bank_matches(
    q: &crate::models::quantized_linear::QuantizedSwitchLinear,
    fmt: i32,
    e: i64,
    n: i64,
    k: i64,
) -> Result<bool> {
    if !q.transpose() {
        return Ok(false);
    }
    let w = q.get_weight();
    let s = q.get_scales();
    if w.dtype()? != crate::array::DType::Uint32 {
        return Ok(false);
    }
    if fmt == CUDA_MOE_FMT_NVFP4 {
        if q.bits() != 4 || q.group_size() != 16 || q.get_biases().is_some() {
            return Ok(false);
        }
        if w.shape()?.as_ref() != [e, n, k / 8] {
            return Ok(false);
        }
        if s.dtype()? != crate::array::DType::Uint8 || s.shape()?.as_ref() != [e, n, k / 16] {
            return Ok(false);
        }
        if let Some(os) = q.outer_scale() {
            let sz = os.size()? as i64;
            if sz != 1 && sz != e {
                return Ok(false);
            }
        }
        return Ok(true);
    }

    if q.outer_scale().is_some() {
        return Ok(false);
    }
    let Some(b) = q.get_biases() else {
        return Ok(false);
    };
    let (w_cols, s_dtype, b_cols) = match fmt {
        CUDA_MOE_FMT_Q4K => (k / 8, crate::array::DType::Uint8, k / 128),
        CUDA_MOE_FMT_Q5K => ((5 * k) / 32, crate::array::DType::Uint8, k / 128),
        CUDA_MOE_FMT_Q6K => ((6 * k) / 32, crate::array::DType::Int8, k / 256),
        _ => return Ok(false),
    };
    Ok(w.shape()?.as_ref() == [e, n, w_cols]
        && s.dtype()? == s_dtype
        && s.shape()?.as_ref() == [e, n, k / 16]
        && b.dtype()? == crate::array::DType::Float16
        && b.shape()?.as_ref() == [e, n, b_cols])
}

fn grouped_format(mode: &str) -> Option<u32> {
    let (base, tiled) = crate::models::quant_dispatch::split_kquant_layout(mode);
    let bits = match base {
        "q4k" => 4,
        "q5k" => 5,
        "q6k" => 6,
        _ => return None,
    };
    Some(bits | if tiled { 256 } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::DType;
    use crate::models::quantized_linear::{
        NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE, QuantizedSwitchLinear,
    };
    use crate::moe::{RoutingMode, topk_from_logits};
    use crate::nn::Activations;

    fn build_nvfp4_switch_glu(num_experts: i64, hidden: i64, inter: i64) -> Result<SwitchGLU> {
        // E2M1 code 0x2 = 1.0 (packed 8 nibbles = 0x2222_2222).
        // E4M3FN 0x10 = 2^-5 = 0.03125 (gate/up), 0x18 = 2^-4 = 0.0625 (down).
        // Every expert gets a unique signed FP32 outer_scale on down_proj so any
        // wrong expert ID or corrupted softmax weight causes an obvious mismatch.
        let gu_w = MxArray::from_uint32(
            &vec![0x2222_2222u32; (num_experts * inter * (hidden / 8)) as usize],
            &[num_experts, inter, hidden / 8],
        )?;
        let gu_s = MxArray::from_uint8(
            &vec![0x10u8; (num_experts * inter * (hidden / 16)) as usize],
            &[num_experts, inter, hidden / 16],
        )?;
        let dn_w = MxArray::from_uint32(
            &vec![0x2222_2222u32; (num_experts * hidden * (inter / 8)) as usize],
            &[num_experts, hidden, inter / 8],
        )?;
        let dn_s = MxArray::from_uint8(
            &vec![0x18u8; (num_experts * hidden * (inter / 16)) as usize],
            &[num_experts, hidden, inter / 16],
        )?;
        // Keep outer scales strictly positive and monotonically increasing with
        // expert ID so every expert has a distinct output magnitude without
        // catastrophic signed cancellation amplifying eager BF16 rounding.
        let dn_outer_vals: Vec<f32> = (0..num_experts as usize)
            .map(|e| 0.2 + (e as f32 + 1.0) * 0.005)
            .collect();
        let dn_outer = MxArray::from_float32(&dn_outer_vals, &[num_experts])?;

        let gate_proj = QuantizedSwitchLinear::new(
            gu_w.clone(),
            gu_s.clone(),
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        );
        let up_proj = QuantizedSwitchLinear::new(
            gu_w,
            gu_s,
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        );
        let down_proj = QuantizedSwitchLinear::new(
            dn_w,
            dn_s,
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        )
        .with_outer_scale(dn_outer);

        Ok(SwitchGLU::new_quantized(gate_proj, up_proj, down_proj))
    }

    fn eager_qwen35_moe_ref(
        switch_glu: &SwitchGLU,
        x: &MxArray,
        router_logits: &MxArray,
        shared_out: &MxArray,
        shared_logits: &MxArray,
        num_experts: i32,
        top_k: i32,
        norm_topk: bool,
    ) -> Result<MxArray> {
        let m = x.shape_at(0)?;
        let (top_weights, top_indices) = topk_from_logits(
            router_logits,
            num_experts,
            top_k,
            RoutingMode::Qwen35 {
                renormalize_topk: norm_topk,
            },
        )?;
        let expert_out = switch_glu.forward(x, &top_indices)?;
        let weights_expanded = top_weights.reshape(&[m, i64::from(top_k), 1])?;
        let routed = expert_out
            .astype(DType::Float32)?
            .mul(&weights_expanded.astype(DType::Float32)?)?
            .sum(Some(&[1]), None)?;
        let sg = Activations::sigmoid(&shared_logits.astype(DType::Float32)?)?;
        let shared = shared_out.astype(DType::Float32)?.mul(&sg)?;
        routed.add(&shared)
    }

    fn assert_close_f32(label: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                g.is_finite() && w.is_finite(),
                "{label}: non-finite value at idx {i}: got={g}, want={w}"
            );
            let abs = (g - w).abs();
            let rel = abs / w.abs().max(1.0);
            if abs > max_abs {
                max_abs = abs;
                max_rel = rel;
                worst_idx = i;
            }
        }
        assert!(
            max_rel <= tol,
            "{label}: parity mismatch at idx {worst_idx}: got={}, want={}, max_abs={max_abs}, max_rel={max_rel} > tol={tol}",
            got[worst_idx],
            want[worst_idx],
        );
    }

    /// Regression test for the cross-warp shared-memory WAR race in
    /// `q35_moe_router_topk_cuda` (`s_wred[0]` previously aliased block-max
    /// broadcast with warp 0's partial-sum write before `__syncthreads()`).
    /// Places extreme and competing logits across warps 0..15 for E=256 and
    /// E=512, exercising both M=1 decode and M=64 prefill paths.
    #[test]
    fn cuda_qwen35_moe_cross_warp_router_parity() -> Result<()> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(());
        }

        let hidden = 256i64;
        let inter = 64i64;
        let top_k = 8i32;

        for &num_experts in &[256i32, 512i32] {
            let e = i64::from(num_experts);
            let n_warps = (num_experts / 32) as usize;
            let switch_glu = build_nvfp4_switch_glu(e, hidden, inter)?;

            for &m in &[1i64, 64i64] {
                // Use exact power-of-two-scaled row constants so NVFP4 activation
                // quantization stays clean on both Blackwell FP4 TC and BF16 TC.
                let mut x_vals = Vec::with_capacity((m * hidden) as usize);
                for row in 0..m as usize {
                    let v = match row % 4 {
                        0 => 0.75f32,
                        1 => 0.375f32,
                        2 => 0.5f32,
                        _ => 1.0f32,
                    };
                    x_vals.extend(std::iter::repeat_n(v, hidden as usize));
                }
                let x = MxArray::from_float32(&x_vals, &[m, hidden])?.astype(DType::BFloat16)?;

                let shared_out_vals: Vec<f32> = (0..(m * hidden) as usize)
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
                    .collect();
                let shared_out = MxArray::from_float32(&shared_out_vals, &[m, hidden])?
                    .astype(DType::BFloat16)?;
                let shared_logits_vals: Vec<f32> = (0..m as usize)
                    .map(|r| -1.0 + (r as f32 % 7.0) * 0.35)
                    .collect();
                let shared_logits = MxArray::from_float32(&shared_logits_vals, &[m, 1])?;

                assert!(
                    switch_glu.supports_grouped_cuda(&x, num_experts, top_k)?,
                    "SwitchGLU E={num_experts} M={m} must dispatch to mlx_qwen35_moe_cuda"
                );

                // Scenario 1 (high-warp dominance) & Scenario 2 (mixed-warp competition).
                for scenario in 0..2 {
                    let mut logits_vals = vec![-12.0f32; (m * e) as usize];
                    for row in 0..m as usize {
                        let base = row * e as usize;
                        if scenario == 0 {
                            // Warp 0 stays strongly negative (-12.0), while the top
                            // logits sit at +95.0..+92.2 in higher warps. If warp 0
                            // overwrote the block-max slot with its ~0 partial sum
                            // before slower warps read max_v, expf(95 - 0) overflows
                            // to +inf -> NaN.
                            for rank in 0..10usize {
                                let w_idx = (n_warps / 2) + ((row + rank) % (n_warps / 2));
                                let lane = (row * 5 + rank * 3) % 32;
                                let eid = w_idx * 32 + lane;
                                logits_vals[base + eid] = 95.0 - rank as f32 * 0.35;
                            }
                            // Mid-warp distractors to keep all warps busy.
                            for w_idx in 1..(n_warps / 2) {
                                let eid = w_idx * 32 + ((row + w_idx) % 32);
                                logits_vals[base + eid] = 80.0 - w_idx as f32 * 0.5;
                            }
                        } else {
                            // Competing large logits across warp 0 AND higher warps,
                            // testing exact cross-warp top-k sorting and softmax sum.
                            for rank in 0..12usize {
                                let w_idx = (row + rank * 3) % n_warps;
                                let lane = (row * 7 + rank * 11) % 32;
                                let eid = w_idx * 32 + lane;
                                logits_vals[base + eid] = 42.0 - rank as f32 * 0.25;
                            }
                        }
                    }
                    let router_logits = MxArray::from_float32(&logits_vals, &[m, e])?;

                    for &norm_topk in &[true, false] {
                        let expected = eager_qwen35_moe_ref(
                            &switch_glu,
                            &x,
                            &router_logits,
                            &shared_out,
                            &shared_logits,
                            num_experts,
                            top_k,
                            norm_topk,
                        )?
                        .to_float32()?;

                        let got = switch_glu
                            .forward_grouped_cuda(
                                &x,
                                &router_logits,
                                false,
                                &shared_out,
                                &shared_logits,
                                top_k,
                                norm_topk,
                            )?
                            .expect("mlx_qwen35_moe_cuda must not decline valid NVFP4 input")
                            .astype(DType::Float32)?
                            .to_float32()?;

                        assert_close_f32(
                            &format!(
                                "E={num_experts} M={m} scenario={scenario} norm_topk={norm_topk}"
                            ),
                            &got,
                            &expected,
                            2e-2,
                        );
                    }
                }

                // Also verify fused router_is_weight=true path (GEMV for M=1, GEMM for M=64)
                // with largest logits landing in the highest warp.
                let mut rw_vals = Vec::with_capacity((e * hidden) as usize);
                for eid in 0..e as usize {
                    let bg = -0.05 - (eid as f32) * 1e-5;
                    rw_vals.extend(std::iter::repeat_n(bg, hidden as usize));
                }
                for rank in 0..10usize {
                    let w_idx = n_warps - 1 - (rank % (n_warps / 2));
                    let eid = w_idx * 32 + ((rank * 3) % 32);
                    let row_scale = 0.45 - rank as f32 * 0.015;
                    for col in 0..hidden as usize {
                        rw_vals[eid * hidden as usize + col] = row_scale;
                    }
                }
                let router_w = MxArray::from_float32(&rw_vals, &[e, hidden])?;
                let router_logits_ref = x
                    .astype(DType::Float32)?
                    .matmul(&router_w.transpose(None)?)?;
                let expected_fused = eager_qwen35_moe_ref(
                    &switch_glu,
                    &x,
                    &router_logits_ref,
                    &shared_out,
                    &shared_logits,
                    num_experts,
                    top_k,
                    true,
                )?
                .to_float32()?;
                let got_fused = switch_glu
                    .forward_grouped_cuda(
                        &x,
                        &router_w,
                        true,
                        &shared_out,
                        &shared_logits,
                        top_k,
                        true,
                    )?
                    .expect("mlx_qwen35_moe_cuda fused router must succeed")
                    .astype(DType::Float32)?
                    .to_float32()?;
                assert_close_f32(
                    &format!("E={num_experts} M={m} fused_router_w"),
                    &got_fused,
                    &expected_fused,
                    2e-2,
                );
            }
        }
        Ok(())
    }

    /// Regression test for BF16 router parity across decode (M=1), few-row
    /// (M=4), and prefill (M=64) paths, covering both `router_is_weight=true`
    /// (BFloat16 `router_w`) and `router_is_weight=false` (BFloat16
    /// `router_logits`), with both `norm_topk=true` and `norm_topk=false`.
    ///
    /// Constructs near-cutoff competing experts where a lower expert ID has a
    /// strictly higher FP32 probability (or FP32 router logit) than a higher
    /// expert ID, while both round to the exact same BF16 value. Verifies that
    /// tie-breaking and BF16 rounding of logits, softmax probabilities, and
    /// top-k renormalization match eager `topk_from_logits` + `SwitchGLU`.
    #[test]
    fn cuda_qwen35_moe_bf16_router_near_cutoff_parity() -> Result<()> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(());
        }

        let hidden = 256i64;
        let inter = 64i64;
        let top_k = 8i32;

        // First verify directly that MLX eager BF16 `topk_from_logits` collapses
        // our near-cutoff probabilities to an exact BF16 tie and breaks ties in
        // favor of the larger expert ID (matching `q35r_pack_key`).
        {
            let e = 256i64;
            let e_lo = 10usize;
            let e_hi = 240usize;
            let mut logits = vec![-20.0f32; e as usize];
            for rank in 0..7usize {
                logits[20 + rank * 17] = if rank < 6 { 1.0 } else { 0.9921875 }; // exact BF16
            }
            // Distinct exact BF16 logits whose FP32 softmax probabilities are
            // ~0.059624 (e_lo) vs ~0.059508 (e_hi), both comfortably inside the
            // BF16 rounding bucket of 0.0595703125 (244 * 2^-12).
            logits[e_lo] = 0.251953125; // 0.25 + 2^-9, exact BF16
            logits[e_hi] = 0.25; // exact BF16

            let logits_f32 = MxArray::from_float32(&logits, &[1, e])?;
            let logits_bf16 = logits_f32.astype(DType::BFloat16)?;

            let (_w_f32, idx_f32) = topk_from_logits(
                &logits_f32,
                e as i32,
                top_k,
                RoutingMode::Qwen35 {
                    renormalize_topk: true,
                },
            )?;
            let ids_f32 = idx_f32.to_uint32()?;
            assert!(
                ids_f32.contains(&(e_lo as u32)) && !ids_f32.contains(&(e_hi as u32)),
                "FP32 routing should pick e_lo={e_lo} over e_hi={e_hi}, got {:?}",
                ids_f32.as_ref()
            );

            let (w_bf16, idx_bf16) = topk_from_logits(
                &logits_bf16,
                e as i32,
                top_k,
                RoutingMode::Qwen35 {
                    renormalize_topk: true,
                },
            )?;
            assert_eq!(w_bf16.dtype()?, DType::BFloat16);
            let ids_bf16 = idx_bf16.to_uint32()?;
            assert!(
                ids_bf16.contains(&(e_hi as u32)) && !ids_bf16.contains(&(e_lo as u32)),
                "BF16 routing should tie-break to e_hi={e_hi} over e_lo={e_lo}, got {:?}",
                ids_bf16.as_ref()
            );
        }

        for &num_experts in &[256i32, 512i32] {
            let e = i64::from(num_experts);
            let switch_glu = build_nvfp4_switch_glu(e, hidden, inter)?;

            for &m in &[1i64, 4i64, 64i64] {
                let x_vals = vec![1.0f32; (m * hidden) as usize];
                let x = MxArray::from_float32(&x_vals, &[m, hidden])?.astype(DType::BFloat16)?;

                let shared_out_vals: Vec<f32> = (0..(m * hidden) as usize)
                    .map(|i| ((i % 13) as f32 - 6.0) * 0.04)
                    .collect();
                let shared_out = MxArray::from_float32(&shared_out_vals, &[m, hidden])?
                    .astype(DType::BFloat16)?;
                let shared_logits_vals: Vec<f32> = (0..m as usize)
                    .map(|r| -0.75 + (r as f32 % 5.0) * 0.3)
                    .collect();
                let shared_logits =
                    MxArray::from_float32(&shared_logits_vals, &[m, 1])?.astype(DType::BFloat16)?;

                assert!(
                    switch_glu.supports_grouped_cuda(&x, num_experts, top_k)?,
                    "SwitchGLU E={num_experts} M={m} must dispatch to mlx_qwen35_moe_cuda"
                );

                // Case 1: router_is_weight = false with BFloat16 router_logits.
                // Every row has 7 dominant experts and a near-cutoff pair
                // (e_lo < e_hi) where e_lo has strictly higher FP32 prob (~0.2%)
                // than e_hi, yet both round to the same BF16 prob so eager BF16
                // routing selects e_hi (whose outer_scale is much larger).
                let mut logits_vals = vec![-20.0f32; (m * e) as usize];
                for row in 0..m as usize {
                    let base = row * e as usize;
                    let e_lo = 4 + (row % 24);
                    let e_hi = (e as usize) - 4 - (row % 24);
                    for rank in 0..7usize {
                        let dom = 40 + ((row * 7 + rank * 29) % ((e as usize) - 80));
                        logits_vals[base + dom] = if rank < 6 { 1.0 } else { 0.9921875 };
                    }
                    logits_vals[base + e_lo] = 0.251953125;
                    logits_vals[base + e_hi] = 0.25;
                }
                let router_logits_bf16 =
                    MxArray::from_float32(&logits_vals, &[m, e])?.astype(DType::BFloat16)?;

                for &norm_topk in &[true, false] {
                    let expected = eager_qwen35_moe_ref(
                        &switch_glu,
                        &x,
                        &router_logits_bf16,
                        &shared_out,
                        &shared_logits,
                        num_experts,
                        top_k,
                        norm_topk,
                    )?
                    .to_float32()?;

                    let got = switch_glu
                        .forward_grouped_cuda(
                            &x,
                            &router_logits_bf16,
                            false,
                            &shared_out,
                            &shared_logits,
                            top_k,
                            norm_topk,
                        )?
                        .expect("mlx_qwen35_moe_cuda BF16 logits must succeed")
                        .astype(DType::Float32)?
                        .to_float32()?;

                    assert_close_f32(
                        &format!("bf16_logits E={num_experts} M={m} norm_topk={norm_topk}"),
                        &got,
                        &expected,
                        2e-2,
                    );
                }

                // Case 2: router_is_weight = true with BFloat16 router_w.
                // Tests BOTH:
                //  (a) sub-ULP BF16 logit rounding in router GEMV/GEMM
                //      (e_lo dot = 0.5009765625 vs e_hi dot = 0.5 -> both 0.5 in BF16),
                //  (b) BF16 probability rounding before top-k
                //      (e_lo dot = 0.251953125 vs e_hi dot = 0.25 -> same BF16 prob).
                for variant in 0..2 {
                    let mut rw_vals = vec![0.0f32; (e * hidden) as usize];
                    for eid in 0..e as usize {
                        rw_vals[eid * hidden as usize] = -20.0;
                    }
                    let e_lo = 8usize;
                    let e_hi = (e as usize) - 8;
                    for rank in 0..7usize {
                        let dom = 48 + rank * 25;
                        rw_vals[dom * hidden as usize] = if rank < 6 { 1.0 } else { 0.9921875 };
                    }
                    if variant == 0 {
                        // Logit rounding before softmax:
                        // x is all 1.0, so row dot product is sum(rw[eid, :]).
                        // 4.0 + 3*2^-8 = 4.01171875 rounds to 4.0 in BF16 (ULP at
                        // 4.0 is 2^-5 = 0.03125), whereas without BF16 logit
                        // rounding exp(4.01171875)/exp(4.0) = 1.0118 crosses
                        // >1 full BF16 probability ULP and flips selection to e_lo.
                        for rank in 0..7usize {
                            let dom = 48 + rank * 25;
                            rw_vals[dom * hidden as usize] = 4.5;
                        }
                        rw_vals[e_lo * hidden as usize] = 4.0;
                        rw_vals[e_lo * hidden as usize + 1] = 0.01171875;
                        rw_vals[e_hi * hidden as usize] = 4.0;
                    } else {
                        // Softmax probability rounding before top-k:
                        // distinct BF16 logits whose FP32 probs share a BF16 bucket.
                        rw_vals[e_lo * hidden as usize] = 0.251953125;
                        rw_vals[e_hi * hidden as usize] = 0.25;
                    }
                    let router_w_bf16 =
                        MxArray::from_float32(&rw_vals, &[e, hidden])?.astype(DType::BFloat16)?;
                    // Reference matches `Linear::forward` on BF16 x and BF16 weight:
                    // produces BF16 router_logits.
                    let router_logits_ref = x.matmul(&router_w_bf16.transpose(None)?)?;
                    assert_eq!(router_logits_ref.dtype()?, DType::BFloat16);

                    for &norm_topk in &[true, false] {
                        let expected = eager_qwen35_moe_ref(
                            &switch_glu,
                            &x,
                            &router_logits_ref,
                            &shared_out,
                            &shared_logits,
                            num_experts,
                            top_k,
                            norm_topk,
                        )?
                        .to_float32()?;

                        let got = switch_glu
                            .forward_grouped_cuda(
                                &x,
                                &router_w_bf16,
                                true,
                                &shared_out,
                                &shared_logits,
                                top_k,
                                norm_topk,
                            )?
                            .expect("mlx_qwen35_moe_cuda BF16 router_w must succeed")
                            .astype(DType::Float32)?
                            .to_float32()?;

                        assert_close_f32(
                            &format!(
                                "bf16_router_w variant={variant} E={num_experts} M={m} norm_topk={norm_topk}"
                            ),
                            &got,
                            &expected,
                            2e-2,
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
