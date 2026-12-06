//! CUDA fast-path math helpers for `qwen4_exp`.

use crate::array::{DType, MxArray};
use napi::Result;

/// Fused CUDA MoE decode/verify primitive (`M in 1..=16`, `H=2560`, `D_FF=640`, `top_k <= 10`).
///
/// Accepts routed banks in `Q4_K`/`Q5_K` (gate/up) + `Q5_1`/`Q8_0Bias` (down) and optional
/// shared expert `Q8_0Bias` banks with pre-sigmoid BF16 `shared_gate`.
pub(in crate::models::qwen4_exp) fn cuda_moe_routed_shared_few(
    x: &MxArray,
    ids: &MxArray,
    scores: &MxArray,
    banks: &[std::sync::Arc<super::super::weights::Weight>; 3],
    shared: Option<(
        &[std::sync::Arc<super::super::weights::Weight>; 3],
        &MxArray,
    )>,
) -> Result<Option<MxArray>> {
    if !super::super::cuda_qwen4_fast_enabled() {
        return Ok(None);
    }
    let shape = x.shape()?;
    if x.dtype()? != DType::BFloat16
        || shape.len() != 3
        || shape[0] != 1
        || !(1..=16).contains(&shape[1])
        || shape[2] != 2560
    {
        return Ok(None);
    }
    let [gate, up, down] = banks;
    let mode_gu = match gate.mode.as_str() {
        "q4k" => 0,
        "q5k" => 1,
        _ => return Ok(None),
    };
    if gate.mode != up.mode
        || gate.bits != up.bits
        || down.mode != "affine"
        || !matches!(down.bits, 5 | 8)
        || banks.iter().any(|w| w.group != 32)
    {
        return Ok(None);
    }
    let (Some(gate_s), Some(gate_b), Some(up_s), Some(up_b), Some(down_s), Some(down_b)) = (
        &gate.scales,
        &gate.biases,
        &up.scales,
        &up.biases,
        &down.scales,
        &down.biases,
    ) else {
        return Ok(None);
    };
    let routed = crate::kernels::qwen4::Qwen4MoeRoutedWeights {
        gate_w: &gate.values,
        gate_s,
        gate_b,
        up_w: &up.values,
        up_s,
        up_b,
        down_w: &down.values,
        down_s,
        down_b,
        mode_gu,
        bits_dn: down.bits,
    };
    let ids = if matches!(ids.dtype()?, DType::Int32 | DType::Uint32) {
        ids.reshape(&[-1])?
    } else {
        ids.reshape(&[-1])?.astype(DType::Uint32)?
    };
    let scores_f32 = if scores.dtype()? == DType::Float32 {
        scores.clone()
    } else {
        scores.astype(DType::Float32)?
    };
    let shared_weights = match shared {
        Some(([sg, su, sd], sgate)) => {
            if [sg, su, sd]
                .iter()
                .any(|w| w.mode != "affine" || w.bits != 8 || w.group != 32)
                || sgate.dtype()? != DType::BFloat16
            {
                return Ok(None);
            }
            let (Some(ssg), Some(sbg), Some(ssu), Some(sbu), Some(ssd), Some(sbd)) = (
                &sg.scales, &sg.biases, &su.scales, &su.biases, &sd.scales, &sd.biases,
            ) else {
                return Ok(None);
            };
            Some(crate::kernels::qwen4::Qwen4MoeSharedWeights {
                gate_w: &sg.values,
                gate_s: ssg,
                gate_b: sbg,
                up_w: &su.values,
                up_s: ssu,
                up_b: sbu,
                down_w: &sd.values,
                down_s: ssd,
                down_b: sbd,
                shared_gate: sgate,
            })
        }
        None => None,
    };
    crate::kernels::qwen4::moe_routed_shared_few_cuda(
        x,
        &ids,
        &scores_f32,
        &routed,
        shared_weights.as_ref(),
    )
}

/// Fused CUDA MoE prefill primitive (`M >= 1`, routed + optional `sigmoid(shared_gate) * shared_out`).
pub(in crate::models::qwen4_exp) fn cuda_moe_prefill(
    x: &MxArray,
    ids: &MxArray,
    scores: &MxArray,
    banks: &[std::sync::Arc<super::super::weights::Weight>; 3],
    shared: Option<(&MxArray, &MxArray)>,
) -> Result<Option<MxArray>> {
    if !super::super::cuda_qwen4_fast_enabled() {
        return Ok(None);
    }
    let shape = x.shape()?;
    if x.dtype()? != DType::BFloat16 || shape.len() != 3 || shape[0] != 1 || shape[2] != 2560 {
        return Ok(None);
    }
    let [gate, up, down] = banks;
    let mode_gu = match gate.mode.as_str() {
        "q4k" => 0,
        "q5k" => 1,
        _ => return Ok(None),
    };
    if gate.mode != up.mode
        || gate.bits != up.bits
        || down.mode != "affine"
        || !matches!(down.bits, 5 | 8)
        || banks.iter().any(|w| w.group != 32)
    {
        return Ok(None);
    }
    let (Some(gate_s), Some(gate_b), Some(up_s), Some(up_b), Some(down_s), Some(down_b)) = (
        &gate.scales,
        &gate.biases,
        &up.scales,
        &up.biases,
        &down.scales,
        &down.biases,
    ) else {
        return Ok(None);
    };
    if let Some((so, sg)) = shared
        && (so.dtype()? != DType::BFloat16 || sg.dtype()? != DType::BFloat16)
    {
        return Ok(None);
    }
    let routed = crate::kernels::qwen4::Qwen4MoeRoutedWeights {
        gate_w: &gate.values,
        gate_s,
        gate_b,
        up_w: &up.values,
        up_s,
        up_b,
        down_w: &down.values,
        down_s,
        down_b,
        mode_gu,
        bits_dn: down.bits,
    };
    let ids = if matches!(ids.dtype()?, DType::Int32 | DType::Uint32) {
        ids.reshape(&[-1])?
    } else {
        ids.reshape(&[-1])?.astype(DType::Uint32)?
    };
    let scores_f32 = if scores.dtype()? == DType::Float32 {
        scores.clone()
    } else {
        scores.astype(DType::Float32)?
    };
    crate::kernels::qwen4::moe_prefill_cuda(x, &ids, &scores_f32, &routed, shared)
}

/// Parametric CUDA NVFP4 MoE primitive (`M >= 1`, `H % 128 == 0`, `I % 64 == 0`,
/// `E <= 512`, `top_k <= 16`) with optional `shared_out` and optional pre-sigmoid
/// `shared_logits` (when provided, fuses `sigmoid(shared_logits) * shared_out`
/// into the combine kernel).
#[allow(clippy::too_many_arguments)]
pub(in crate::models::qwen4_exp) fn cuda_moe_nvfp4(
    x: &MxArray,
    ids: &MxArray,
    scores: &MxArray,
    shared_out: Option<&MxArray>,
    shared_logits: Option<&MxArray>,
    bank: &super::super::weights::Nvfp4ExpertBank,
    top_k: usize,
) -> Result<Option<MxArray>> {
    if !super::super::cuda_qwen4_fast_enabled() {
        return Ok(None);
    }
    let shape = x.shape()?;
    if x.dtype()? != DType::BFloat16
        || shape.len() != 3
        || shape[0] != 1
        || !(1..=65535).contains(&shape[1])
        || shape[2] < 128
        || shape[2] % 128 != 0
        || !(1..=16).contains(&top_k)
    {
        return Ok(None);
    }
    if let Some(sh) = shared_out
        && sh.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    if let Some(gl) = shared_logits
        && !matches!(gl.dtype()?, DType::BFloat16 | DType::Float32)
    {
        return Ok(None);
    }
    let ids = if matches!(ids.dtype()?, DType::Int32 | DType::Uint32) {
        ids.reshape(&[-1])?
    } else {
        ids.reshape(&[-1])?.astype(DType::Uint32)?
    };
    let scores_f32 = if scores.dtype()? == DType::Float32 {
        scores.clone()
    } else {
        scores.astype(DType::Float32)?
    };
    crate::kernels::qwen4::moe_nvfp4_cuda(
        x,
        &ids,
        &scores_f32,
        shared_out,
        shared_logits,
        &bank.gate.weights,
        &bank.gate.scales,
        Some(&bank.gate.outer_scales),
        &bank.up.weights,
        &bank.up.scales,
        Some(&bank.up.outer_scales),
        &bank.down.weights,
        &bank.down.scales,
        Some(&bank.down.outer_scales),
        top_k as i32,
    )
}

/// Parametric grouped CUDA K-Quant (`Q4_K`/`Q5_K`/`Q6_K`) MoE primitive via
/// `qwen35_moe_kquant_cuda` (`M >= 1`, `H % 256 == 0`, `I % 64 == 0`,
/// `E <= 512`, `top_k <= 16`).
///
/// Accepts identity-ordered resident/direct routed expert banks `[gate, up, down]`,
/// precomputed `router_logits`, and un-gated `shared_out` + pre-sigmoid `shared_logits`
/// (`qwen35_moe_kquant_cuda` computes `sigmoid(shared_logits) * shared_out` in combine).
#[allow(clippy::too_many_arguments)]
pub(in crate::models::qwen4_exp) fn cuda_moe_kquant(
    x: &MxArray,
    router_logits: &MxArray,
    shared_out: &MxArray,
    shared_logits: &MxArray,
    banks: &[std::sync::Arc<super::super::weights::Weight>; 3],
    num_experts: usize,
    intermediate_size: usize,
    top_k: usize,
) -> Result<Option<MxArray>> {
    if !super::super::cuda_qwen4_fast_enabled() {
        return Ok(None);
    }
    let shape = x.shape()?;
    if x.dtype()? != DType::BFloat16
        || shape.len() != 3
        || shape[0] != 1
        || !(1..=65535).contains(&shape[1])
        || shape[2] < 256
        || shape[2] % 256 != 0
        || num_experts == 0
        || num_experts > 512
        || intermediate_size < 64
        || !intermediate_size.is_multiple_of(64)
        || !(1..=16).contains(&top_k)
        || top_k > num_experts
        || shared_out.dtype()? != DType::BFloat16
        || !matches!(shared_logits.dtype()?, DType::BFloat16 | DType::Float32)
    {
        return Ok(None);
    }
    let fmt_of = |w: &super::super::weights::Weight| -> Option<i32> {
        match (w.mode.as_str(), w.bits, w.group) {
            ("q4k", 4, 32) => Some(0),
            ("q5k", 5, 32) => Some(1),
            ("q6k", 6, 16) => Some(2),
            _ => None,
        }
    };
    let [gate, up, down] = banks;
    let (Some(g_fmt), Some(u_fmt), Some(d_fmt)) = (fmt_of(gate), fmt_of(up), fmt_of(down)) else {
        return Ok(None);
    };
    let (Some(gs), Some(gb), Some(us), Some(ub), Some(ds), Some(db)) = (
        &gate.scales,
        &gate.biases,
        &up.scales,
        &up.biases,
        &down.scales,
        &down.biases,
    ) else {
        return Ok(None);
    };
    let e = num_experts as i64;
    let i_dim = intermediate_size as i64;
    let h = shape[2];
    let m = shape[1];
    let to_3d = |arr: &MxArray, n: i64| -> Result<Option<MxArray>> {
        let s = arr.shape()?;
        match s.as_ref() {
            [a, b, _] if *a == e && *b == n => Ok(Some(arr.clone())),
            [rows, cols] if *rows == e * n => Ok(Some(arr.reshape(&[e, n, *cols])?)),
            _ => Ok(None),
        }
    };
    let (Some(wg), Some(sg), Some(bg), Some(wu), Some(su), Some(bu), Some(wd), Some(sd), Some(bd)) = (
        to_3d(&gate.values, i_dim)?,
        to_3d(gs, i_dim)?,
        to_3d(gb, i_dim)?,
        to_3d(&up.values, i_dim)?,
        to_3d(us, i_dim)?,
        to_3d(ub, i_dim)?,
        to_3d(&down.values, h)?,
        to_3d(ds, h)?,
        to_3d(db, h)?,
    ) else {
        return Ok(None);
    };
    let x_2d = x.reshape(&[m, h])?;
    // `mlx_qwen4_moe_kquant_cuda` runs exact FP32 softmax + lower-ID top-K
    // tie-breaking + FP32 renormalization directly from BF16 or FP32 logits,
    // matching `router_topk_cuda` without an extra `astype(Float32)` launch.
    let rlogits_2d = router_logits.reshape(&[m, e])?;
    let Some(out_2d) = crate::kernels::qwen4::qwen35_moe_kquant_cuda(
        &x_2d,
        &rlogits_2d,
        false,
        shared_out,
        shared_logits,
        &wg,
        &sg,
        &bg,
        &wu,
        &su,
        &bu,
        &wd,
        &sd,
        &bd,
        g_fmt,
        u_fmt,
        d_fmt,
        top_k as i32,
        true,
    )?
    else {
        return Ok(None);
    };
    out_2d.reshape(&shape).map(Some)
}

pub(super) fn rope_fast(
    x: &MxArray,
    position: usize,
    dims: usize,
    theta: f64,
) -> Result<Option<MxArray>> {
    if !super::super::cuda_qwen4_fast_enabled() {
        return Ok(None);
    }
    let shape = x.shape()?;
    // `mlx_fast_rope` computes `exp2f(-d * log2f(base))` in FP32, which drifts by
    // ~1 FP32 ULP at large `theta` and scales linearly with `position` (reaching
    // ~5.5e-5 at pos=1024 on F32). Keep `DType::Float32` on the exact f64
    // `cached_1d_cos_sin_chunk` path while BF16/FP16 inference uses `mlx_fast_rope`.
    if let Some(&width) = shape.last()
        && dims > 0
        && (dims as i64) <= width
        && matches!(x.dtype()?, DType::BFloat16 | DType::Float16)
        && (shape.len() == 2 || shape.len() == 3 || (shape.len() == 4 && shape[2] == 1))
    {
        // Fast single-kernel CUDA RoPE (replaces 14-op mrope + H2D angle upload
        // on 12x QSA indexer block appends and sparse query rotations).
        let x4 = if shape.len() == 2 {
            // [R, D] -> [1, R, 1, D] so every row receives the same `position`.
            x.reshape(&[1, shape[0], 1, width])?
        } else if shape.len() == 3 {
            x.reshape(&[shape[0], shape[1], 1, width])?
        } else {
            x.clone()
        };
        let out = MxArray::from_handle(
            unsafe {
                mlx_sys::mlx_fast_rope(
                    x4.as_raw_ptr(),
                    dims as i32,
                    false,
                    theta as f32,
                    1.0,
                    position as i32,
                )
            },
            "qwen4::math::rope_fast",
        )?;
        let out = if shape.len() == 4 {
            out
        } else {
            out.reshape(&shape)?
        };
        return Ok(Some(out));
    }
    Ok(None)
}

/// Fast single-kernel CUDA RoPE for a contiguous 1D window `[B, H, T, D]` starting at `first`.
/// Matches per-row `rope_fast` (`mlx_fast_rope`, FP32 rotation) bit-for-bit across `T >= 1`.
pub(super) fn rope_window_fast(
    x: &MxArray,
    first: usize,
    count: usize,
    dims: usize,
    theta: f64,
) -> Result<Option<MxArray>> {
    if !super::super::cuda_qwen4_fast_enabled() {
        return Ok(None);
    }
    let Ok(offset) = i32::try_from(first) else {
        return Ok(None);
    };
    let shape = x.shape()?;
    if shape.len() == 4
        && count >= 1
        && shape[2] == count as i64
        && dims > 0
        && (dims as i64) <= shape[3]
        && matches!(x.dtype()?, DType::BFloat16 | DType::Float16)
    {
        let out = MxArray::from_handle(
            unsafe {
                mlx_sys::mlx_fast_rope(
                    x.as_raw_ptr(),
                    dims as i32,
                    false,
                    theta as f32,
                    1.0,
                    offset,
                )
            },
            "qwen4::math::rope_window_fast",
        )?;
        return Ok(Some(out));
    }
    Ok(None)
}

fn router_topk(logits: &MxArray, top: usize) -> Result<Option<(MxArray, MxArray)>> {
    if super::super::cuda_qwen4_fast_enabled()
        && logits.ndim()? == 3
        && logits.shape_at(0)? == 1
        && logits.shape_at(2)? <= 512
        && (1..=16).contains(&top)
        && matches!(logits.dtype()?, DType::BFloat16 | DType::Float32)
    {
        return crate::kernels::qwen4::router_topk_cuda(logits, top);
    }
    Ok(None)
}

pub(super) fn singleton_routes(logits: &MxArray, top: usize) -> Result<Option<(MxArray, MxArray)>> {
    router_topk(logits, top)
}

pub(super) fn prefill_routes(logits: &MxArray, top: usize) -> Result<Option<(MxArray, MxArray)>> {
    router_topk(logits, top)
}
