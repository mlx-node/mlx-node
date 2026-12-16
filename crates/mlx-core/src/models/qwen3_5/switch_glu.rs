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
    /// this `SwitchGLU` directly (RowMajor K-Quant `q4k`/`q5k`/`q6k`, `nvfp4`,
    /// `mxfp8` for all `M`, or dense BF16 for `M = 1..=16`). Metal/macOS always
    /// returns `false` so `mlx_splash_moe` stays untouched.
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
        if !crate::accelerator::cuda_ops_available()
            || crate::autograd::in_grad_tracing()
            || x.dtype()? != crate::array::DType::BFloat16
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
        let (Some(g_fmt), Some(u_fmt), Some(d_fmt)) = (
            cuda_moe_proj_format(&self.gate_proj)?,
            cuda_moe_proj_format(&self.up_proj)?,
            cuda_moe_proj_format(&self.down_proj)?,
        ) else {
            return Ok(false);
        };
        let gu_compat = (is_kquant_fmt(g_fmt) && is_kquant_fmt(u_fmt)) || (g_fmt == u_fmt);
        if !gu_compat {
            return Ok(false);
        }
        let any_bf16 =
            g_fmt == CUDA_MOE_FMT_BF16 || u_fmt == CUDA_MOE_FMT_BF16 || d_fmt == CUDA_MOE_FMT_BF16;
        if any_bf16 && m > CUDA_MOE_BF16_MAX_M {
            return Ok(false);
        }
        let e = i64::from(num_experts);
        let g_shape = self.gate_proj.weight_ref().shape()?;
        if g_shape.len() != 3 || g_shape[0] != e {
            return Ok(false);
        }
        let intermediate = g_shape[1];
        if intermediate < 64 || intermediate % 64 != 0 {
            return Ok(false);
        }
        if is_kquant_fmt(d_fmt) && (intermediate < 256 || intermediate % 256 != 0) {
            return Ok(false);
        }
        Ok(
            cuda_moe_proj_matches(&self.gate_proj, g_fmt, e, intermediate, hidden)?
                && cuda_moe_proj_matches(&self.up_proj, u_fmt, e, intermediate, hidden)?
                && cuda_moe_proj_matches(&self.down_proj, d_fmt, e, hidden, intermediate)?,
        )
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
        if crate::autograd::in_grad_tracing() {
            return Ok(None);
        }
        let (Some(g_fmt), Some(u_fmt), Some(d_fmt)) = (
            cuda_moe_proj_format(&self.gate_proj)?,
            cuda_moe_proj_format(&self.up_proj)?,
            cuda_moe_proj_format(&self.down_proj)?,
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

        let prep_outer = |outer: Option<&MxArray>| -> Result<Option<MxArray>> {
            match outer {
                None => Ok(None),
                Some(os) if os.dtype()? == crate::array::DType::Float32 => Ok(Some(os.clone())),
                Some(os) => Ok(Some(os.astype(crate::array::DType::Float32)?)),
            }
        };
        let g_outer = prep_outer(self.gate_proj.outer_scale())?;
        let u_outer = prep_outer(self.up_proj.outer_scale())?;
        let d_outer = prep_outer(self.down_proj.outer_scale())?;

        let (wg_ptr, sg_ptr, bg_ptr) = proj_raw_ptrs(&self.gate_proj);
        let (wu_ptr, su_ptr, bu_ptr) = proj_raw_ptrs(&self.up_proj);
        let (wd_ptr, sd_ptr, bd_ptr) = proj_raw_ptrs(&self.down_proj);

        let handle = unsafe {
            mlx_sys::mlx_qwen35_moe_cuda(
                x.handle.0,
                router_ref.handle.0,
                router_is_weight,
                shared_out_ref.handle.0,
                slogits_ref.handle.0,
                wg_ptr,
                sg_ptr,
                bg_ptr,
                g_outer
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |o| o.handle.0),
                wu_ptr,
                su_ptr,
                bu_ptr,
                u_outer
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |o| o.handle.0),
                wd_ptr,
                sd_ptr,
                bd_ptr,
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
const CUDA_MOE_FMT_MXFP8: i32 = 33;
const CUDA_MOE_FMT_BF16: i32 = 34;
const CUDA_MOE_BF16_MAX_M: i64 = 16;

fn is_kquant_fmt(fmt: i32) -> bool {
    matches!(fmt, CUDA_MOE_FMT_Q4K | CUDA_MOE_FMT_Q5K | CUDA_MOE_FMT_Q6K)
}

fn cuda_moe_format(mode: &str) -> Option<i32> {
    match mode {
        "q4k" => Some(CUDA_MOE_FMT_Q4K),
        "q5k" => Some(CUDA_MOE_FMT_Q5K),
        "q6k" => Some(CUDA_MOE_FMT_Q6K),
        "nvfp4" => Some(CUDA_MOE_FMT_NVFP4),
        "mxfp8" => Some(CUDA_MOE_FMT_MXFP8),
        _ => None,
    }
}

fn cuda_moe_proj_format(proj: &SwitchProj) -> Result<Option<i32>> {
    match proj {
        SwitchProj::Quantized(q) => Ok(cuda_moe_format(q.mode())),
        SwitchProj::Standard(l) => {
            Ok((l.weight_ref().dtype()? == crate::array::DType::BFloat16)
                .then_some(CUDA_MOE_FMT_BF16))
        }
    }
}

fn proj_raw_ptrs(
    proj: &SwitchProj,
) -> (
    *mut mlx_sys::mlx_array,
    *mut mlx_sys::mlx_array,
    *mut mlx_sys::mlx_array,
) {
    match proj {
        SwitchProj::Quantized(q) => (
            q.get_weight().handle.0,
            q.get_scales().handle.0,
            q.get_biases().map_or(std::ptr::null_mut(), |b| b.handle.0),
        ),
        SwitchProj::Standard(l) => (
            l.weight_ref().handle.0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ),
    }
}

fn cuda_moe_proj_matches(proj: &SwitchProj, fmt: i32, e: i64, n: i64, k: i64) -> Result<bool> {
    match proj {
        SwitchProj::Quantized(q) => cuda_moe_bank_matches(q, fmt, e, n, k),
        SwitchProj::Standard(l) => {
            if fmt != CUDA_MOE_FMT_BF16 {
                return Ok(false);
            }
            let w = l.weight_ref();
            if w.dtype()? != crate::array::DType::BFloat16 || w.shape()?.as_ref() != [e, n, k] {
                return Ok(false);
            }
            if let Some(os) = l.outer_scale() {
                let sz = os.size()? as i64;
                if sz != 1 && sz != e {
                    return Ok(false);
                }
            }
            Ok(true)
        }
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
    if fmt == CUDA_MOE_FMT_MXFP8 {
        if q.bits() != 8
            || q.group_size() != 32
            || q.get_biases().is_some()
            || q.outer_scale().is_some()
        {
            return Ok(false);
        }
        return Ok(w.shape()?.as_ref() == [e, n, k / 4]
            && s.dtype()? == crate::array::DType::Uint8
            && s.shape()?.as_ref() == [e, n, k / 32]);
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
