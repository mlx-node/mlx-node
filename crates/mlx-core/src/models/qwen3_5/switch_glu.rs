//! Compatibility re-exports of [`crate::moe::switch::{SwitchGLU, SwitchProj}`]
//! plus Qwen3.5 CUDA grouped MoE (`mlx_qwen35_moe_cuda`) extensions.
//!
//! Metal grouped-GGUF (`mlx_splash_moe` / `mlx_splash_moe_routed`) extensions
//! live on [`SwitchGLU`] in [`crate::moe::splash`].

use crate::array::MxArray;
use napi::bindgen_prelude::*;

pub use crate::moe::switch::{SwitchGLU, SwitchProj};

impl SwitchGLU {
    /// Whether the CUDA grouped MoE engine (`mlx_qwen35_moe_cuda`) can handle
    /// this `SwitchGLU` directly (RowMajor K-Quant `q4k`/`q5k`/`q6k` or `nvfp4`,
    /// both decode `M = 1..16` and prefill `M >= 17`). Metal/macOS always returns
    /// `false` so `mlx_splash_moe` stays untouched.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn supports_grouped_cuda(
        &self,
        x: &MxArray,
        num_experts: i32,
        top_k: i32,
    ) -> Result<bool> {
        self.supports_grouped_cuda_inner(x, num_experts, top_k)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn supports_grouped_cuda(&self, x: &MxArray, num_experts: i32, top_k: i32) -> Result<bool> {
        self.supports_grouped_cuda_inner(x, num_experts, top_k)
    }

    fn supports_grouped_cuda_inner(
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
    #[cfg(not(feature = "test-hooks"))]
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
        self.forward_grouped_cuda_inner(
            x,
            router_input,
            router_is_weight,
            shared_out,
            shared_logits,
            top_k,
            normalize,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_grouped_cuda(
        &self,
        x: &MxArray,
        router_input: &MxArray,
        router_is_weight: bool,
        shared_out: &MxArray,
        shared_logits: &MxArray,
        top_k: i32,
        normalize: bool,
    ) -> Result<Option<MxArray>> {
        self.forward_grouped_cuda_inner(
            x,
            router_input,
            router_is_weight,
            shared_out,
            shared_logits,
            top_k,
            normalize,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_grouped_cuda_inner(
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
