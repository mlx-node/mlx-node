//! Metal expert, GDN, QSA, convolution, routing, and row-batched decode wrappers.

use crate::array::{DType, MxArray};
use napi::Result;

fn grouped_gu_supported(w: &super::super::weights::Weight) -> bool {
    w.scales.is_some()
        && w.biases.is_some()
        && matches!(
            (w.mode.as_str(), w.bits, w.group),
            ("q4k", 4, 32) | ("q5k", 5, 32) | ("q6k", 6, 16)
        )
}

fn grouped_down_supported(w: &super::super::weights::Weight) -> bool {
    !w.is_tiled64_q8()
        && w.scales.is_some()
        && w.biases.is_some()
        && matches!(
            (w.mode.as_str(), w.bits, w.group),
            ("affine", 5 | 8, 32) | ("q4k", 4, 32) | ("q5k", 5, 32) | ("q6k", 6, 16)
        )
}

fn grouped_shared_supported(w: &super::super::weights::Weight) -> bool {
    !w.is_tiled64_q8()
        && w.mode == "affine"
        && w.bits == 8
        && w.group == 32
        && w.scales.is_some()
        && w.biases.is_some()
}

/// Symmetric Q8_0 NAX dense GEMM (`qwen4_q8_sym_nax_m16`, no biases buffer) for
/// `M in 1..=16` on Metal 4 NAX hardware.
pub(in crate::models::qwen4_exp) fn dense_sym_nax(
    w: &super::super::weights::Weight,
    x: &MxArray,
) -> Result<Option<MxArray>> {
    if !w.q8_symmetric_128
        || w.mode != "affine"
        || w.bits != 8
        || w.group != 32
        || x.dtype()? != DType::BFloat16
        || !crate::engine::persistence::compiled_forward_backend_available()
    {
        return Ok(None);
    }
    let Some(scales) = &w.scales else {
        return Ok(None);
    };
    crate::kernels::qwen4::metal::dense_sym_nax(x, &w.values, scales)
}

/// Two opaque launches over the existing K-quant gate/up and down banks.
/// The caller owns slot leases; every current bank and mapping is a graph input.
pub(in crate::models::qwen4_exp) fn routed_experts(
    x: &MxArray,
    ids: &MxArray,
    scores: &MxArray,
    banks: &[std::sync::Arc<super::super::weights::Weight>; 3],
) -> Result<Option<MxArray>> {
    let shape = x.shape()?;
    if !crate::engine::persistence::compiled_forward_backend_available()
        || x.dtype()? != DType::BFloat16
        || shape.first() != Some(&1)
        || shape.len() != 3
        || !(1..=8).contains(&shape[1])
        || shape[2] < 256
        || shape[2] % 256 != 0
    {
        return Ok(None);
    }
    let [gate, up, down] = banks;
    if !grouped_gu_supported(gate)
        || gate.mode != up.mode
        || gate.bits != up.bits
        || gate.group != up.group
        || !grouped_down_supported(down)
    {
        return Ok(None);
    }
    let (
        Some(gate_scales),
        Some(gate_biases),
        Some(up_scales),
        Some(up_biases),
        Some(down_scales),
        Some(down_biases),
    ) = (
        &gate.scales,
        &gate.biases,
        &up.scales,
        &up.biases,
        &down.scales,
        &down.biases,
    )
    else {
        return Ok(None);
    };
    let indices = ids.reshape(&[-1])?;
    crate::kernels::qwen4::metal::routed_experts(
        x,
        &indices,
        scores,
        &gate.values,
        gate_scales,
        gate_biases,
        &up.values,
        up_scales,
        up_biases,
        &down.values,
        down_scales,
        down_biases,
    )
}

/// The shared Q8 branch joins the two routed kernels without changing either
/// branch's GEMV accumulation, activation rounding or final addition order.
pub(in crate::models::qwen4_exp) fn routed_shared_experts(
    x: &MxArray,
    ids: &MxArray,
    scores: &MxArray,
    banks: &[std::sync::Arc<super::super::weights::Weight>; 3],
    shared: &[std::sync::Arc<super::super::weights::Weight>; 3],
    shared_gate: &MxArray,
) -> Result<Option<MxArray>> {
    let shape = x.shape()?;
    let [1, 1, h] = &*shape else {
        return Ok(None);
    };
    if !crate::engine::persistence::compiled_forward_backend_available()
        || *h < 256
        || *h % 256 != 0
        || x.dtype()? != DType::BFloat16
        || *shared_gate.shape()? != [1, 1, 1]
        || shared_gate.dtype()? != DType::BFloat16
        || !grouped_gu_supported(&banks[0])
        || banks[0].mode != banks[1].mode
        || banks[0].bits != banks[1].bits
        || banks[0].group != banks[1].group
        || !grouped_down_supported(&banks[2])
        || shared.iter().any(|w| !grouped_shared_supported(w))
    {
        return Ok(None);
    }
    let ids = ids.reshape(&[-1])?;
    let [rg, ru, rd] = banks;
    let [sg, su, sd] = shared;
    let (
        Some(rg_s),
        Some(rg_b),
        Some(ru_s),
        Some(ru_b),
        Some(rd_s),
        Some(rd_b),
        Some(sg_s),
        Some(sg_b),
        Some(su_s),
        Some(su_b),
        Some(sd_s),
        Some(sd_b),
    ) = (
        &rg.scales, &rg.biases, &ru.scales, &ru.biases, &rd.scales, &rd.biases, &sg.scales,
        &sg.biases, &su.scales, &su.biases, &sd.scales, &sd.biases,
    )
    else {
        return Ok(None);
    };
    let inputs: [&MxArray; 22] = [
        x,
        &ids,
        scores,
        &rg.values,
        rg_s,
        rg_b,
        &ru.values,
        ru_s,
        ru_b,
        &rd.values,
        rd_s,
        rd_b,
        &sg.values,
        sg_s,
        sg_b,
        &su.values,
        su_s,
        su_b,
        &sd.values,
        sd_s,
        sd_b,
        shared_gate,
    ];
    crate::kernels::qwen4::metal::routed_shared_experts(&inputs)
}

/// Wide sorted assignments read the original token matrix. Every bank and row
/// map remains an explicit graph input, including mutable partial-residency banks.
pub(in crate::models::qwen4_exp) fn prefill_indirect(
    x: &MxArray,
    ids: &MxArray,
    token_rows: &MxArray,
    banks: &[std::sync::Arc<super::super::weights::Weight>; 3],
    experts: usize,
) -> Result<Option<MxArray>> {
    let [gate, up, down] = banks;
    if !crate::engine::persistence::compiled_forward_backend_available()
        || !matches!(gate.mode.as_str(), "q4k" | "q5k")
        || gate.mode != up.mode
        || gate.bits != up.bits
        || down.mode != "affine"
        || !matches!(down.bits, 5 | 8)
        || banks.iter().any(|w| w.group != 32)
    {
        return Ok(None);
    }
    let (
        Some(gate_scales),
        Some(gate_biases),
        Some(up_scales),
        Some(up_biases),
        Some(down_scales),
        Some(down_biases),
    ) = (
        &gate.scales,
        &gate.biases,
        &up.scales,
        &up.biases,
        &down.scales,
        &down.biases,
    )
    else {
        return Ok(None);
    };
    crate::kernels::qwen4::metal::prefill_indirect(
        x,
        ids,
        token_rows,
        &gate.values,
        gate_scales,
        gate_biases,
        &up.values,
        up_scales,
        up_biases,
        &down.values,
        down_scales,
        down_biases,
        experts,
    )
}

pub(in crate::models::qwen4_exp) fn expert_tiles(
    ids: &MxArray,
    experts: usize,
) -> Result<Option<MxArray>> {
    if !crate::engine::persistence::compiled_forward_backend_available() {
        return Ok(None);
    }
    crate::kernels::qwen4::metal::expert_tiles(ids, experts)
}

pub(super) fn sorted_combine(
    values: &MxArray,
    scores: &MxArray,
    inverse: &MxArray,
    top: usize,
) -> Result<Option<MxArray>> {
    if !crate::engine::persistence::compiled_forward_backend_available() {
        return Ok(None);
    }
    crate::kernels::qwen4::metal::sorted_combine(values, scores, inverse, top)
}

/// A complete singleton GGUF GDN graph. Histories are explicit inputs and fresh
/// outputs so compiled replay cannot retain a previous layer or cache owner.
#[allow(clippy::too_many_arguments)]
pub(in crate::models::qwen4_exp) fn complete_gdn(
    qkv: &MxArray,
    z: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv: &MxArray,
    history: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
    state: &MxArray,
    norm: &MxArray,
    eps: f64,
) -> Result<(MxArray, MxArray, MxArray)> {
    crate::kernels::qwen4::metal::complete_gdn(
        qkv, z, a, b, conv, history, scale, dt, state, norm, eps,
    )
}

pub(super) fn gated_delta_kernel(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    decay: &MxArray,
    beta: &MxArray,
    state: &MxArray,
) -> Result<Option<(MxArray, MxArray)>> {
    crate::kernels::qwen4::metal::gated_delta_kernel(q, k, v, decay, beta, state, None)
}

pub(super) fn window_conv(
    x: &MxArray,
    old: &MxArray,
    weight: &MxArray,
) -> Result<Option<(MxArray, MxArray)>> {
    crate::kernels::qwen4::metal::window_conv(x, old, weight)
}

pub(super) fn prefill_ple_conv(input: &MxArray, weight: &MxArray) -> Result<Option<MxArray>> {
    crate::kernels::qwen4::metal::prefill_ple_conv(input, weight)
}

pub(super) fn singleton_routes(logits: &MxArray, top: usize) -> Result<Option<(MxArray, MxArray)>> {
    if !matches!(
        (top, &*logits.shape()?),
        (10, [1, 1, 512]) | (8, [1, 1, 256])
    ) || !matches!(logits.dtype()?, DType::BFloat16 | DType::Float32)
        || !crate::engine::persistence::compiled_forward_backend_available()
    {
        return Ok(None);
    }
    crate::kernels::qwen4::metal::singleton_routes(logits).map(Some)
}

pub(super) fn prefill_routes(logits: &MxArray, top: usize) -> Result<Option<(MxArray, MxArray)>> {
    if logits.ndim()? != 3
        || logits.shape_at(0)? != 1
        || !(9..=4096).contains(&logits.shape_at(1)?)
        || !matches!((top, logits.shape_at(2)?), (10, 512) | (8, 256))
        || !matches!(logits.dtype()?, DType::BFloat16 | DType::Float32)
        || !crate::engine::persistence::compiled_forward_backend_available()
    {
        return Ok(None);
    }
    crate::kernels::qwen4::metal::prefill_routes(logits)
}

pub(in crate::models::qwen4_exp) fn route_sort(
    ids: &MxArray,
    experts: usize,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    if !(1..=65536).contains(&ids.size()?)
        || experts == 0
        || experts > 1024
        || ids.dtype()? != DType::Uint32
        || ids.ndim()? != 1
        || !crate::engine::persistence::compiled_forward_backend_available()
    {
        return Ok(None);
    }
    crate::kernels::qwen4::metal::route_sort(ids, experts).map(Some)
}

/// Which indexed QSA kernel runs a window. Both write the same bits; the
/// paired kernel reads each K/V row once for two heads of the kv group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::models::qwen4_exp) enum QsaKernel {
    /// The paired kernel when its pipeline holds the 1024-thread threadgroup
    /// on this GPU, the single-head kernel otherwise.
    ByCapability,
    #[cfg(test)]
    SingleHead,
    #[cfg(test)]
    PairedHeads,
}

impl QsaKernel {
    fn heads_per_group(self) -> i32 {
        match self {
            Self::ByCapability => 0,
            #[cfg(test)]
            Self::SingleHead => 1,
            #[cfg(test)]
            Self::PairedHeads => 2,
        }
    }
}

/// mlx-vlm's indexed QSA kernel. `selected` is `[b, t, topk]` sorted block ids
/// with -1 for unused picks; each row also attends its incomplete block up to
/// `query_ends` (`[b, t]`, exclusive).
#[allow(clippy::too_many_arguments)]
pub(in crate::models::qwen4_exp) fn qsa_attention(
    q: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    selected: &MxArray,
    query_ends: &MxArray,
    scale: f64,
    block_size: usize,
    kernel: QsaKernel,
) -> Result<MxArray> {
    qsa_dispatch(
        q, keys, values, selected, query_ends, scale, block_size, kernel,
    )
    .map(|(out, _)| out)
}

/// `qsa_attention` and how many heads of the kv group each K/V row read of the
/// kernel that ran serves (1 or 2).
#[allow(clippy::too_many_arguments)]
pub(in crate::models::qwen4_exp) fn qsa_dispatch(
    q: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    selected: &MxArray,
    query_ends: &MxArray,
    scale: f64,
    block_size: usize,
    kernel: QsaKernel,
) -> Result<(MxArray, i32)> {
    let (out, heads) = crate::kernels::qwen4::metal::qsa_attention(
        q,
        keys,
        values,
        selected,
        query_ends,
        scale as f32,
        block_size,
        kernel.heads_per_group(),
    )?;
    tracing::debug!(heads_per_kv_read = heads, "Qwen4 sparse attention kernel");
    Ok((out, heads))
}

/// `maxTotalThreadsPerThreadgroup` of `kernel`'s pipeline (`SingleHead` or
/// `PairedHeads`) for these arrays on this GPU; 0 when it cannot be built.
#[cfg(test)]
pub(in crate::models::qwen4_exp) fn qsa_pipeline_threads(
    q: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    selected: &MxArray,
    query_ends: &MxArray,
    block_size: usize,
    kernel: QsaKernel,
) -> i32 {
    crate::kernels::qwen4::metal::qsa_attention_pipeline_threads(
        q,
        keys,
        values,
        selected,
        query_ends,
        block_size,
        kernel.heads_per_group(),
    )
}

/// Makes this thread's next `count` QSA pipeline probes that miss the cache
/// fail as a Metal compile error would; returns the count armed before.
#[cfg(test)]
pub(in crate::models::qwen4_exp) fn qsa_fail_pipeline_probes(count: i32) -> i32 {
    unsafe { mlx_sys::mlx_test_qwen4_qsa_fail_probes(count) }
}

/// Row-batched twins of the single-row decode kernels. Up to four activation
/// rows share one weight stream, and row `j` of every output carries the bits
/// of the single-row kernel applied to row `j` alone.
pub(in crate::models::qwen4_exp) mod rows {
    use super::super::super::weights::Weight;
    use crate::array::{DType, MxArray};
    use napi::{Error, Result};
    use std::sync::Arc;

    pub(crate) const MAX_ROWS: i64 = 16;

    fn backend() -> bool {
        crate::engine::persistence::compiled_forward_backend_available()
    }

    fn affine_q8(w: &Weight) -> Option<(&MxArray, &MxArray)> {
        if w.mode != "affine" || w.bits != 8 || w.group != 32 {
            return None;
        }
        match (&w.scales, &w.biases) {
            (Some(scales), Some(biases)) => Some((scales, biases)),
            _ => None,
        }
    }

    fn row_count(x: &MxArray, width: Option<i64>) -> Result<Option<i64>> {
        let shape = x.shape()?;
        Ok(match &*shape {
            [1, rows, k]
                if (1..=MAX_ROWS).contains(rows) && width.is_none_or(|width| width == *k) =>
            {
                Some(*rows)
            }
            _ => None,
        })
    }

    /// `x` is `[1, R, K]`; the result is `[1, R, N]` for an admitted Q8 bank.
    pub(crate) fn dense_decode(w: &Weight, x: &MxArray) -> Result<Option<MxArray>> {
        let Some((scales, biases)) = affine_q8(w) else {
            return Ok(None);
        };
        if row_count(x, None)?.is_none() || !backend() {
            return Ok(None);
        }
        crate::kernels::qwen4::metal::dense_decode_rows(x, &w.values, scales, biases)
    }

    /// `x` is `[1, R, 10240]`; the result is the `[1, R, 320]` mixer activation.
    pub(crate) fn mixer_act(w: &Weight, x: &MxArray) -> Result<Option<MxArray>> {
        let Some((scales, biases)) = affine_q8(w) else {
            return Ok(None);
        };
        if row_count(x, Some(10240))?.is_none() || !backend() {
            return Ok(None);
        }
        crate::kernels::qwen4::metal::decode_mixer_act_rows(x, &w.values, scales, biases)
    }

    /// `x` is `[1, R, 320]`, `normed` is `[1, R, 10240]`; the result is `[1, R, 2560]`.
    pub(crate) fn hyper_up(w: &Weight, x: &MxArray, normed: &MxArray) -> Result<Option<MxArray>> {
        let Some((scales, biases)) = affine_q8(w) else {
            return Ok(None);
        };
        if row_count(x, Some(320))?.is_none() || !backend() {
            return Ok(None);
        }
        crate::kernels::qwen4::metal::hyper_up_rows(x, &w.values, scales, biases, normed)
    }

    /// `x` is `[1, R, H]` (`R <= 32`, `H % 256 == 0`), `ids` holds `top_k * R`
    /// routes, `scores` `top_k * R` weights and `shared_gate` is `[1, R, 1]`;
    /// the result is `[1, R, H]`.
    pub(crate) fn routed_shared_experts(
        x: &MxArray,
        ids: &MxArray,
        scores: &MxArray,
        banks: &[Arc<Weight>; 3],
        shared: &[Arc<Weight>; 3],
        shared_gate: &MxArray,
    ) -> Result<Option<MxArray>> {
        let shape = x.shape()?;
        let [1, rows, h] = &*shape else {
            return Ok(None);
        };
        if !backend()
            || !(1..=32).contains(rows)
            || *h < 256
            || *h % 256 != 0
            || x.dtype()? != DType::BFloat16
            || *shared_gate.shape()? != [1, *rows, 1]
            || shared_gate.dtype()? != DType::BFloat16
            || !super::grouped_gu_supported(&banks[0])
            || banks[0].mode != banks[1].mode
            || banks[0].bits != banks[1].bits
            || banks[0].group != banks[1].group
            || !super::grouped_down_supported(&banks[2])
            || shared.iter().any(|w| !super::grouped_shared_supported(w))
        {
            return Ok(None);
        }
        let ids = ids.reshape(&[-1])?;
        let [rg, ru, rd] = banks;
        let [sg, su, sd] = shared;
        let (
            Some(rg_s),
            Some(rg_b),
            Some(ru_s),
            Some(ru_b),
            Some(rd_s),
            Some(rd_b),
            Some(sg_s),
            Some(sg_b),
            Some(su_s),
            Some(su_b),
            Some(sd_s),
            Some(sd_b),
        ) = (
            &rg.scales, &rg.biases, &ru.scales, &ru.biases, &rd.scales, &rd.biases, &sg.scales,
            &sg.biases, &su.scales, &su.biases, &sd.scales, &sd.biases,
        )
        else {
            return Ok(None);
        };
        let inputs: [&MxArray; 22] = [
            x,
            &ids,
            scores,
            &rg.values,
            rg_s,
            rg_b,
            &ru.values,
            ru_s,
            ru_b,
            &rd.values,
            rd_s,
            rd_b,
            &sg.values,
            sg_s,
            sg_b,
            &su.values,
            su_s,
            su_b,
            &sd.values,
            sd_s,
            sd_b,
            shared_gate,
        ];
        crate::kernels::qwen4::metal::routed_shared_experts_rows(&inputs)
    }

    /// `logits` is `[1, R, E]` (`(E=512, top=10)` or `(E=256, top=8)`); returns
    /// (`[1, R, top]` ids, `[1, R, top]` scores) with the single-row kernel's
    /// probability rounding, ties and normalization.
    pub(crate) fn singleton_routes(
        logits: &MxArray,
        top: usize,
    ) -> Result<Option<(MxArray, MxArray)>> {
        let expected_e = match top {
            10 => 512,
            8 => 256,
            _ => return Ok(None),
        };
        if row_count(logits, Some(expected_e))?.is_none()
            || !matches!(logits.dtype()?, DType::BFloat16 | DType::Float32)
            || !backend()
        {
            return Ok(None);
        }
        crate::kernels::qwen4::metal::prefill_routes(logits)?
            .ok_or_else(|| Error::from_reason("Qwen4 row-batched routing kernel failed"))
            .map(Some)
    }

    /// Outputs of [`hc_prefill_prologue`]: optional injected residual stream,
    /// per-stream RMSNorm output, optional pre-quantized INT8 `(xq, x_sa)` for
    /// `hc_down`, and optional scaled BF16 `hc_inject` gate (`2 * sigmoid(w / 4)`).
    pub(crate) struct HcPrefillPrologue {
        pub stream: Option<MxArray>,
        pub normed: MxArray,
        pub quant: Option<crate::kernels::qwen4::metal::QuantizedPrefillInput>,
        pub inject_out: Option<MxArray>,
    }

    /// Single-dispatch bit-exact Metal AOT HC prefill prologue
    /// (`mlx_qwen4_hc_prefill_prologue`) fusing residual injection + per-stream
    /// RMSNorm + optional per-64 symmetric INT8 activation quantization +
    /// optional BF16 `hc_inject` projection & `2 * sigmoid(w * inv_hc)` scaling.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_prefill_prologue(
        x: &MxArray,
        branch_gate: Option<(&MxArray, &MxArray)>,
        norm_w: &MxArray,
        w_inject: Option<&MxArray>,
        eps: f64,
        inv_hc: f32,
        emit_quant: bool,
    ) -> Result<Option<HcPrefillPrologue>> {
        if !backend() || crate::accelerator::cuda_ops_available() {
            return Ok(None);
        }
        let shape = x.shape()?;
        let [1, rows, width] = &*shape else {
            return Ok(None);
        };
        let (branch_ptr, gate_ptr) = match branch_gate {
            Some((branch, gate)) => (branch.as_raw_ptr(), gate.as_raw_ptr()),
            None => (std::ptr::null_mut(), std::ptr::null_mut()),
        };
        let w_inj_ptr = w_inject.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);

        let mut out_stream: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_normed: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_xq: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_x_sa: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_inject: *mut mlx_sys::mlx_array = std::ptr::null_mut();

        let stream_out_ptr = if branch_gate.is_some() {
            &mut out_stream as *mut *mut mlx_sys::mlx_array
        } else {
            std::ptr::null_mut()
        };
        let (xq_out_ptr, x_sa_out_ptr) = if emit_quant {
            (
                &mut out_xq as *mut *mut mlx_sys::mlx_array,
                &mut out_x_sa as *mut *mut mlx_sys::mlx_array,
            )
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        let inject_out_ptr = if w_inject.is_some() {
            &mut out_inject as *mut *mut mlx_sys::mlx_array
        } else {
            std::ptr::null_mut()
        };

        let ok = unsafe {
            mlx_sys::mlx_qwen4_hc_prefill_prologue(
                x.as_raw_ptr(),
                branch_ptr,
                gate_ptr,
                norm_w.as_raw_ptr(),
                w_inj_ptr,
                eps,
                inv_hc,
                emit_quant,
                stream_out_ptr,
                &mut out_normed,
                xq_out_ptr,
                x_sa_out_ptr,
                inject_out_ptr,
            )
        };
        if !ok {
            return Ok(None);
        }

        // Wrap every returned handle immediately so no raw pointer leaks on error.
        let normed_res = MxArray::from_handle(out_normed, "Qwen4 HC prefill prologue normed");
        let stream_res = (!out_stream.is_null())
            .then(|| MxArray::from_handle(out_stream, "Qwen4 HC prefill prologue stream"))
            .transpose();
        let xq_res = (!out_xq.is_null())
            .then(|| MxArray::from_handle(out_xq, "Qwen4 HC prefill prologue xq"))
            .transpose();
        let x_sa_res = (!out_x_sa.is_null())
            .then(|| MxArray::from_handle(out_x_sa, "Qwen4 HC prefill prologue x_sa"))
            .transpose();
        let inject_res = (!out_inject.is_null())
            .then(|| MxArray::from_handle(out_inject, "Qwen4 HC prefill prologue inject"))
            .transpose();

        let normed = normed_res?;
        let stream = stream_res?;
        let quant = match (xq_res?, x_sa_res?) {
            (Some(xq), Some(x_sa)) => Some(crate::kernels::qwen4::metal::QuantizedPrefillInput {
                xq,
                x_sa,
                rows: *rows as usize,
                k: *width,
                orig_shape: shape.to_vec(),
            }),
            _ => None,
        };
        let inject_out = inject_res?;

        Ok(Some(HcPrefillPrologue {
            stream,
            normed,
            quant,
            inject_out,
        }))
    }
}

#[cfg(test)]
mod step5a_kquant_moe_tests {
    use super::super::super::weights::Weight;
    use super::*;
    use crate::kernels::qwen4::metal as km;
    use std::collections::HashMap;
    use std::sync::Arc;

    fn xorshift(seed: u64) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u32
        }
    }

    fn make_bank(
        experts: usize,
        n: usize,
        k: usize,
        mode: &str,
        next: &mut impl FnMut() -> u32,
    ) -> Arc<Weight> {
        let total_rows = experts * n;
        let (bits, group) = match mode {
            "q4k" => (4usize, 32i32),
            "q5k" => (5usize, 32i32),
            "q6k" => (6usize, 16i32),
            "affine" => (8usize, 32i32),
            other => panic!("unsupported test mode {other}"),
        };
        let w_cols = k * bits / 32;
        let words: Vec<u32> = (0..total_rows * w_cols).map(|_| next()).collect();
        let target_std = 1.0 / (k as f32).sqrt();
        let q_std = ((1u32 << bits) as f32) / 3.464;
        let q_mid = ((1u32 << bits) - 1) as f32 * 0.5;

        let (scales, biases) = match mode {
            "affine" => {
                let n_groups = total_rows * (k / 32);
                let mut s_vals = Vec::with_capacity(n_groups);
                let mut b_vals = Vec::with_capacity(n_groups);
                let base_s = target_std / q_std;
                for _ in 0..n_groups {
                    let s = base_s * (0.5 + (next() % 100) as f32 / 100.0);
                    let sf = half::f16::from_f32(s);
                    let bf = half::f16::from_f32(-sf.to_f32() * q_mid);
                    s_vals.push(sf.to_bits());
                    b_vals.push(bf.to_bits());
                }
                (
                    MxArray::from_float16(&s_vals, &[total_rows as i64, (k / 32) as i64]).unwrap(),
                    MxArray::from_float16(&b_vals, &[total_rows as i64, (k / 32) as i64]).unwrap(),
                )
            }
            "q4k" | "q5k" => {
                let base_d = target_std / (q_std * 8.0);
                let n_groups = total_rows * (k / 32);
                let mut sm_vals = Vec::with_capacity(n_groups * 2);
                for _ in 0..n_groups {
                    let sc = (next() % 15 + 1) as u8;
                    sm_vals.push(sc);
                    sm_vals.push(sc);
                }
                let n_super = total_rows * (k / 256);
                let mut dm_vals = Vec::with_capacity(n_super * 2);
                for _ in 0..n_super {
                    let d = base_d * (0.5 + (next() % 100) as f32 / 100.0);
                    let df = half::f16::from_f32(d);
                    let dmin = half::f16::from_f32(df.to_f32() * q_mid);
                    dm_vals.push(df.to_bits());
                    dm_vals.push(dmin.to_bits());
                }
                (
                    MxArray::from_uint8(&sm_vals, &[total_rows as i64, (k / 16) as i64]).unwrap(),
                    MxArray::from_float16(&dm_vals, &[total_rows as i64, (k / 128) as i64])
                        .unwrap(),
                )
            }
            "q6k" => {
                // Q6_K: signed int8 sub-scales (group=16) and float16 super-scale d (sb=256).
                // Exercise both negative and positive int8 sub-scales!
                let base_d = target_std / (q_std * 8.0);
                let n_groups = total_rows * (k / 16);
                let mut sc_vals = Vec::with_capacity(n_groups);
                for _ in 0..n_groups {
                    let raw = (next() % 31) as i8 - 15;
                    sc_vals.push(if raw == 0 { 1i8 } else { raw });
                }
                let n_super = total_rows * (k / 256);
                let mut d_vals = Vec::with_capacity(n_super);
                for _ in 0..n_super {
                    let d = base_d * (0.5 + (next() % 100) as f32 / 100.0);
                    d_vals.push(half::f16::from_f32(d).to_bits());
                }
                (
                    MxArray::from_int8(&sc_vals, &[total_rows as i64, (k / 16) as i64]).unwrap(),
                    MxArray::from_float16(&d_vals, &[total_rows as i64, (k / 256) as i64]).unwrap(),
                )
            }
            _ => unreachable!(),
        };

        Arc::new(Weight {
            values: MxArray::from_uint32(&words, &[total_rows as i64, w_cols as i64]).unwrap(),
            dense_bf16: None,
            scales: Some(scales),
            biases: Some(biases),
            group,
            bits: bits as i32,
            mode: mode.into(),
            q8_symmetric_128: false,
            qlinear: None,
        })
    }

    fn dequant_slice(w: &Weight, row_start: usize, row_count: usize) -> MxArray {
        let s = w.scales.as_ref().unwrap();
        let b = w.biases.as_ref().unwrap();
        let end = (row_start + row_count) as i64;
        let start = row_start as i64;
        let sub = Weight {
            values: w.values.slice_axis(0, start, end).unwrap(),
            dense_bf16: None,
            scales: Some(s.slice_axis(0, start, end).unwrap()),
            biases: Some(b.slice_axis(0, start, end).unwrap()),
            group: w.group,
            bits: w.bits,
            mode: w.mode.clone(),
            q8_symmetric_128: w.q8_symmetric_128,
            qlinear: None,
        };
        sub.dense().unwrap().astype(DType::Float32).unwrap()
    }

    /// Reference FP32 MoE computation using MLX `mlx_dequantize` + FP32 matmul +
    /// SwiGLU + weighted combine + sigmoid-gated shared expert.
    #[allow(clippy::too_many_arguments)]
    fn reference_moe(
        x: &MxArray,
        selected: &[u32],
        scores_f32: &[f32],
        shared_gate_f32: &[f32],
        banks: &[Arc<Weight>; 3],
        experts: usize,
        top_k: usize,
        h: usize,
        inter: usize,
        dense_cache: &mut HashMap<u32, (MxArray, MxArray, MxArray)>,
        shared_dense: &(MxArray, MxArray, MxArray),
    ) -> Vec<f32> {
        let rows = x.shape_at(1).unwrap() as usize;
        let x_f32 = x
            .reshape(&[rows as i64, h as i64])
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let x_host = x_f32.to_float32().unwrap();

        // Pre-dequantize only the active experts used in `selected`.
        for &e in selected {
            let eu = e as usize;
            if eu < experts && !dense_cache.contains_key(&e) {
                let g = dequant_slice(&banks[0], eu * inter, inter);
                let u = dequant_slice(&banks[1], eu * inter, inter);
                let d = dequant_slice(&banks[2], eu * h, h);
                dense_cache.insert(e, (g, u, d));
            }
        }

        // Compute shared expert output in one batch: [rows, h].
        let sg = x_f32
            .matmul(&shared_dense.0.transpose(None).unwrap())
            .unwrap();
        let su = x_f32
            .matmul(&shared_dense.1.transpose(None).unwrap())
            .unwrap();
        let s_hid = super::super::swiglu(&sg, &su).unwrap();
        let s_out = s_hid
            .matmul(&shared_dense.2.transpose(None).unwrap())
            .unwrap()
            .to_float32()
            .unwrap();

        let mut out = vec![0.0f32; rows * h];
        // Group token-slots by expert for fast batched reference matmuls.
        let mut by_expert: HashMap<u32, Vec<(usize, f32)>> = HashMap::new();
        for row in 0..rows {
            for slot in 0..top_k {
                let idx = row * top_k + slot;
                let e = selected[idx];
                if (e as usize) < experts {
                    by_expert.entry(e).or_default().push((row, scores_f32[idx]));
                }
            }
        }
        for (e, uses) in by_expert {
            let (gw, uw, dw) = &dense_cache[&e];
            let mut ex_in = Vec::with_capacity(uses.len() * h);
            for &(row, _) in &uses {
                ex_in.extend_from_slice(&x_host[row * h..(row + 1) * h]);
            }
            let xi = MxArray::from_float32(&ex_in, &[uses.len() as i64, h as i64]).unwrap();
            let g = xi.matmul(&gw.transpose(None).unwrap()).unwrap();
            let u = xi.matmul(&uw.transpose(None).unwrap()).unwrap();
            let hid = super::super::swiglu(&g, &u).unwrap();
            let proj = hid
                .matmul(&dw.transpose(None).unwrap())
                .unwrap()
                .to_float32()
                .unwrap();
            for (k_idx, &(row, w)) in uses.iter().enumerate() {
                let src = &proj[k_idx * h..(k_idx + 1) * h];
                let dst = &mut out[row * h..(row + 1) * h];
                for c in 0..h {
                    dst[c] += src[c] * w;
                }
            }
        }
        for row in 0..rows {
            let sig = 1.0f32 / (1.0f32 + (-shared_gate_f32[row]).exp());
            let dst = &mut out[row * h..(row + 1) * h];
            let srow = &s_out[row * h..(row + 1) * h];
            for c in 0..h {
                dst[c] += sig * srow[c];
            }
        }
        out
    }

    fn fmt_id(mode: &str) -> i32 {
        match mode {
            "q4k" => km::PREFILL_MOE_FMT_Q4K,
            "q5k" => km::PREFILL_MOE_FMT_Q5K,
            "q6k" => km::PREFILL_MOE_FMT_Q6K,
            "affine" => km::PREFILL_MOE_FMT_AFFINE_Q8_G32,
            other => panic!("unexpected mode {other}"),
        }
    }

    fn assert_close(got: &MxArray, want: &[f32], what: &str) {
        let got_f = got.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(got_f.len(), want.len(), "{what}: length mismatch");
        let max_mag = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let mut max_diff = 0.0f32;
        let mut worst = 0usize;
        for (i, (&g, &w)) in got_f.iter().zip(want.iter()).enumerate() {
            assert!(
                g.is_finite() && w.is_finite(),
                "{what}: non-finite at {i}: g={g} w={w}"
            );
            let d = (g - w).abs();
            if d > max_diff {
                max_diff = d;
                worst = i;
            }
        }
        // BF16 has 7-bit mantissa (~0.78% relative step) + intermediate BF16 SwiGLU rounding.
        let tol = (max_mag * 0.025).max(0.0625);
        assert!(
            max_diff <= tol,
            "{what}: max_abs_diff={max_diff:.5} > tol={tol:.5} (max_mag={max_mag:.4}, worst[{worst}]: got={} want={})",
            got_f[worst],
            want[worst]
        );
    }

    #[test]
    fn qwen4_35b_a3b_kquant_grouped_and_prefill_moe_parity() {
        if !crate::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        const H: usize = 2048;
        const I: usize = 512;
        const E: usize = 256;
        const TOP_K: usize = 8;

        let mut next = xorshift(0x35b0_a3b1_5a5a);
        // Active expert subset spread across all 256 experts (including boundaries 0, 1, 127, 255).
        let active_pool: [u32; 20] = [
            0, 1, 2, 7, 15, 31, 32, 63, 64, 95, 127, 128, 159, 191, 192, 223, 240, 253, 254, 255,
        ];

        // Shared Q8_0 bank (reused across all format combos).
        let shared = [
            make_bank(1, I, H, "affine", &mut next),
            make_bank(1, I, H, "affine", &mut next),
            make_bank(1, H, I, "affine", &mut next),
        ];
        let shared_dense = (
            dequant_slice(&shared[0], 0, I),
            dequant_slice(&shared[1], 0, I),
            dequant_slice(&shared[2], 0, H),
        );

        let format_pairs = [
            ("q4k", "q5k"),
            ("q4k", "q6k"),
            ("q5k", "q6k"),
            ("q6k", "q6k"),
            ("q4k", "q4k"),
        ];

        for (gu_mode, dn_mode) in format_pairs {
            let banks = [
                make_bank(E, I, H, gu_mode, &mut next),
                make_bank(E, I, H, gu_mode, &mut next),
                make_bank(E, H, I, dn_mode, &mut next),
            ];
            let mut dense_cache: HashMap<u32, (MxArray, MxArray, MxArray)> = HashMap::new();

            // 1. Qwen4GroupedMoe: M = 1 (single-row entry!), 3 (COL), 8 (NAX mixed), 16 (NAX full)
            for m in [1usize, 3, 8, 16] {
                let x_vals: Vec<f32> = (0..m * H)
                    .map(|_| ((next() % 201) as f32 - 100.0) * 0.01)
                    .collect();
                let x = MxArray::from_float32(&x_vals, &[1, m as i64, H as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let mut selected = vec![0u32; m * TOP_K];
                for row in 0..m {
                    // Slot 0: hot expert 0 (hits all M rows -> NAX tile when M>=5).
                    // Slot 1: expert 255 (hits min(M, 5) rows -> NAX tile when M>=5).
                    // Slot 2: expert 127 (hits min(M, 2) rows -> SIMD light tile when M>=5).
                    selected[row * TOP_K] = active_pool[0];
                    selected[row * TOP_K + 1] = if row < 5 {
                        active_pool[19]
                    } else {
                        active_pool[(row * 3 + 1) % active_pool.len()]
                    };
                    selected[row * TOP_K + 2] = if row < 2 {
                        active_pool[10]
                    } else {
                        active_pool[(row * 5 + 2) % active_pool.len()]
                    };
                    for slot in 3..TOP_K {
                        selected[row * TOP_K + slot] =
                            active_pool[(row * 7 + slot * 3) % active_pool.len()];
                    }
                }
                if m >= 3 {
                    // Missing-slot sentinel `id == E` (256)
                    selected[TOP_K + TOP_K - 1] = E as u32;
                }
                let ids = MxArray::from_uint32(&selected, &[(m * TOP_K) as i64]).unwrap();
                let raw_scores: Vec<f32> = (0..m * TOP_K)
                    .map(|_| (next() % 19 + 1) as f32 * 0.01)
                    .collect();
                let scores =
                    MxArray::from_float32(&raw_scores, &[1, m as i64, TOP_K as i64]).unwrap();
                let gates: Vec<f32> = (0..m)
                    .map(|r| {
                        if r == 0 {
                            -6.84375
                        } else {
                            ((next() % 128) as f32 - 64.0) * 0.05
                        }
                    })
                    .collect();
                let shared_gate = MxArray::from_float32(&gates, &[1, m as i64, 1])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

                let want = reference_moe(
                    &x,
                    &selected,
                    &raw_scores,
                    &gates,
                    &banks,
                    E,
                    TOP_K,
                    H,
                    I,
                    &mut dense_cache,
                    &shared_dense,
                );

                for score_dt in [DType::Float32, DType::BFloat16] {
                    let scores_arg = if score_dt == DType::Float32 {
                        scores.clone()
                    } else {
                        scores.astype(DType::BFloat16).unwrap()
                    };
                    let got = if m == 1 {
                        routed_shared_experts(
                            &x,
                            &ids,
                            &scores_arg,
                            &banks,
                            &shared,
                            &shared_gate,
                        )
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!(
                                "routed_shared_experts declined H={H}, I={I}, E={E}, top_k={TOP_K}, gu={gu_mode}, dn={dn_mode}"
                            )
                        })
                    } else {
                        rows::routed_shared_experts(
                            &x,
                            &ids,
                            &scores_arg,
                            &banks,
                            &shared,
                            &shared_gate,
                        )
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!(
                                "rows::routed_shared_experts declined M={m}, gu={gu_mode}, dn={dn_mode}"
                            )
                        })
                    };
                    assert_eq!(*got.shape().unwrap(), [1, m as i64, H as i64]);
                    assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                    assert_close(
                        &got,
                        &want,
                        &format!(
                            "Qwen4GroupedMoe gu={gu_mode} dn={dn_mode} scores={score_dt:?} M={m}"
                        ),
                    );
                }
            }

            // 2. Qwen4PrefillMoe: M = 40 (33..=63 range!) and M = 64
            for m in [40usize, 64] {
                let x_vals: Vec<f32> = (0..m * H)
                    .map(|_| ((next() % 201) as f32 - 100.0) * 0.01)
                    .collect();
                let x = MxArray::from_float32(&x_vals, &[1, m as i64, H as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let mut selected = vec![0u32; m * TOP_K];
                for row in 0..m {
                    // Mix heavy (>=32 hits), medium (9..16 hits), and cold (1..2 hits) experts!
                    selected[row * TOP_K] = active_pool[0];
                    selected[row * TOP_K + 1] = if row < 12 {
                        active_pool[19]
                    } else {
                        active_pool[1 + (row % 8)]
                    };
                    selected[row * TOP_K + 2] = if row < 2 {
                        active_pool[11]
                    } else {
                        active_pool[1 + ((row * 3) % 8)]
                    };
                    for slot in 3..TOP_K {
                        selected[row * TOP_K + slot] = active_pool[1 + ((row * 5 + slot * 3) % 10)];
                    }
                }
                let ids = MxArray::from_uint32(&selected, &[(m * TOP_K) as i64]).unwrap();
                let raw_scores: Vec<f32> = (0..m * TOP_K)
                    .map(|_| (next() % 19 + 1) as f32 * 0.01)
                    .collect();
                let scores =
                    MxArray::from_float32(&raw_scores, &[1, (m * TOP_K) as i64, 1]).unwrap();
                let gates: Vec<f32> = (0..m)
                    .map(|r| {
                        if r == 0 {
                            -6.84375
                        } else {
                            ((next() % 128) as f32 - 64.0) * 0.05
                        }
                    })
                    .collect();
                let shared_gate = MxArray::from_float32(&gates, &[1, m as i64, 1])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

                let want = reference_moe(
                    &x,
                    &selected,
                    &raw_scores,
                    &gates,
                    &banks,
                    E,
                    TOP_K,
                    H,
                    I,
                    &mut dense_cache,
                    &shared_dense,
                );

                let args = km::PrefillMoeFusedInputs {
                    x: &x,
                    route_indices: &ids,
                    route_weights: &scores,
                    slot_table: None,
                    routed_gate_w: &banks[0].values,
                    routed_gate_s: banks[0].scales.as_ref().unwrap(),
                    routed_gate_b: banks[0].biases.as_ref(),
                    routed_up_w: Some(&banks[1].values),
                    routed_up_s: banks[1].scales.as_ref(),
                    routed_up_b: banks[1].biases.as_ref(),
                    routed_down_w: &banks[2].values,
                    routed_down_s: banks[2].scales.as_ref().unwrap(),
                    routed_down_b: banks[2].biases.as_ref(),
                    shared: Some(km::PrefillMoeSharedInputs {
                        gate_w: &shared[0].values,
                        gate_s: shared[0].scales.as_ref().unwrap(),
                        gate_b: shared[0].biases.as_ref(),
                        up_w: Some(&shared[1].values),
                        up_s: shared[1].scales.as_ref(),
                        up_b: shared[1].biases.as_ref(),
                        down_w: &shared[2].values,
                        down_s: shared[2].scales.as_ref().unwrap(),
                        down_b: shared[2].biases.as_ref(),
                        shared_gate_logit: Some(&shared_gate),
                        gu_fmt: km::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                        dn_fmt: km::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                    }),
                    num_experts: E,
                    top_k: TOP_K,
                    routed_gu_fmt: fmt_id(gu_mode),
                    routed_dn_fmt: fmt_id(dn_mode),
                };
                let got = km::prefill_moe_fused(&args).unwrap().unwrap_or_else(|| {
                    panic!("prefill_moe_fused declined M={m}, gu={gu_mode}, dn={dn_mode}")
                });
                assert_eq!(*got.shape().unwrap(), [1, m as i64, H as i64]);
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_close(
                    &got,
                    &want,
                    &format!("Qwen4PrefillMoe gu={gu_mode} dn={dn_mode} M={m}"),
                );
            }
        }
    }

    fn tile_bank_3d(bank: &Weight, experts: usize, n: usize, k: usize) -> Arc<Weight> {
        let tiles = (experts * n / 64) as i64;
        let bits = bank.bits as i64;
        let b_per_sb = if bank.mode == "q6k" { 1i64 } else { 2i64 };
        let values = crate::models::quant_dispatch::kquant_tile_rows(&bank.values, bits)
            .unwrap()
            .reshape(&[tiles, (k / 32) as i64, 64 * bits])
            .unwrap();
        let scales =
            crate::models::quant_dispatch::kquant_tile_rows(bank.scales.as_ref().unwrap(), 16)
                .unwrap()
                .reshape(&[tiles, (k / 256) as i64, 64 * 16])
                .unwrap();
        let biases = crate::models::quant_dispatch::kquant_tile_rows(
            bank.biases.as_ref().unwrap(),
            b_per_sb,
        )
        .unwrap()
        .reshape(&[tiles, (k / 256) as i64, 64 * b_per_sb])
        .unwrap();
        Arc::new(Weight {
            values,
            dense_bf16: None,
            scales: Some(scales),
            biases: Some(biases),
            group: bank.group,
            bits: bank.bits,
            mode: bank.mode.clone(),
            q8_symmetric_128: false,
            qlinear: None,
        })
    }

    /// 3D `Tiled64` execution parity covering `("q6k", "q6k")`, `("q5k", "q6k")`,
    /// and `("q4k", "q5k")` at `H=2048, I=512, E=256, top_k=8` across:
    /// - `M ∈ {1, 2, 3, 4, 8, 12, 16}` via `Qwen4GroupedMoe` (exercising BOTH
    ///   `col_*_t64_run` at `M = 1, 2, 3` with `nax_min_rows = 4` AND
    ///   `nax_*_m16_unified` with `gu_t64 = true, dn_t64 = true` at `M = 4..=16`,
    ///   including 1/2/3/4+ rows per expert and missing-slot sentinel `E`)
    /// - `M ∈ {40, 64}` via `Qwen4PrefillMoe` (`prefill_moe_fused` with 3D `Tiled64`)
    #[test]
    fn qwen4_35b_a3b_kquant_tiled64_grouped_and_prefill_moe_parity() {
        if !crate::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        const H: usize = 2048;
        const I: usize = 512;
        const E: usize = 256;
        const TOP_K: usize = 8;

        let mut next = xorshift(0x711e_d640_35b1);
        let active_pool: [u32; 20] = [
            0, 1, 2, 7, 15, 31, 32, 63, 64, 95, 127, 128, 159, 191, 192, 223, 240, 253, 254, 255,
        ];

        let shared = [
            make_bank(1, I, H, "affine", &mut next),
            make_bank(1, I, H, "affine", &mut next),
            make_bank(1, H, I, "affine", &mut next),
        ];
        let shared_dense = (
            dequant_slice(&shared[0], 0, I),
            dequant_slice(&shared[1], 0, I),
            dequant_slice(&shared[2], 0, H),
        );

        for (gu_mode, dn_mode) in [("q6k", "q6k"), ("q5k", "q6k"), ("q4k", "q5k")] {
            let rm_banks = [
                make_bank(E, I, H, gu_mode, &mut next),
                make_bank(E, I, H, gu_mode, &mut next),
                make_bank(E, H, I, dn_mode, &mut next),
            ];
            let t64_banks = [
                tile_bank_3d(&rm_banks[0], E, I, H),
                tile_bank_3d(&rm_banks[1], E, I, H),
                tile_bank_3d(&rm_banks[2], E, H, I),
            ];
            let mut dense_cache: HashMap<u32, (MxArray, MxArray, MxArray)> = HashMap::new();

            // 1. Qwen4GroupedMoe across COL (M = 1, 2, 3) and NAX (M = 4, 8, 12, 16).
            for m in [1usize, 2, 3, 4, 8, 12, 16] {
                let x_vals: Vec<f32> = (0..m * H)
                    .map(|_| ((next() % 201) as f32 - 100.0) * 0.01)
                    .collect();
                let x = MxArray::from_float32(&x_vals, &[1, m as i64, H as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let mut selected = vec![0u32; m * TOP_K];
                for row in 0..m {
                    // Slot 0: hot expert 0 (all M rows -> 4..16 NAX tile when M >= 4).
                    // Slot 1: expert 255 (min(M, 3) rows -> SIMD n_rows=3 tile when M >= 4).
                    // Slot 2: expert 127 (min(M, 2) rows -> SIMD n_rows=2 tile).
                    // Slot 3: expert 64 on row 0 only (SIMD n_rows=1 tile).
                    selected[row * TOP_K] = active_pool[0];
                    selected[row * TOP_K + 1] = if row < 3 {
                        active_pool[19]
                    } else {
                        active_pool[3 + ((row * 3 + 1) % (active_pool.len() - 4))]
                    };
                    selected[row * TOP_K + 2] = if row < 2 {
                        active_pool[10]
                    } else {
                        active_pool[3 + ((row * 5 + 2) % (active_pool.len() - 4))]
                    };
                    selected[row * TOP_K + 3] = if row == 0 {
                        active_pool[8]
                    } else {
                        active_pool[3 + ((row * 7 + 3) % (active_pool.len() - 4))]
                    };
                    for slot in 4..TOP_K {
                        selected[row * TOP_K + slot] =
                            active_pool[3 + ((row * 7 + slot * 3) % (active_pool.len() - 4))];
                    }
                }
                if m >= 3 {
                    // Missing-slot sentinel `id == E` (256).
                    selected[TOP_K + TOP_K - 1] = E as u32;
                }
                let ids = MxArray::from_uint32(&selected, &[(m * TOP_K) as i64]).unwrap();
                let raw_scores: Vec<f32> = (0..m * TOP_K)
                    .map(|_| (next() % 19 + 1) as f32 * 0.01)
                    .collect();
                let scores =
                    MxArray::from_float32(&raw_scores, &[1, m as i64, TOP_K as i64]).unwrap();
                let gates: Vec<f32> = (0..m)
                    .map(|r| {
                        if r == 0 {
                            -6.84375
                        } else {
                            ((next() % 128) as f32 - 64.0) * 0.05
                        }
                    })
                    .collect();
                let shared_gate = MxArray::from_float32(&gates, &[1, m as i64, 1])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

                let want = reference_moe(
                    &x,
                    &selected,
                    &raw_scores,
                    &gates,
                    &rm_banks,
                    E,
                    TOP_K,
                    H,
                    I,
                    &mut dense_cache,
                    &shared_dense,
                );

                for score_dt in [DType::Float32, DType::BFloat16] {
                    let scores_arg = if score_dt == DType::Float32 {
                        scores.clone()
                    } else {
                        scores.astype(DType::BFloat16).unwrap()
                    };
                    let got = if m == 1 {
                        routed_shared_experts(
                            &x,
                            &ids,
                            &scores_arg,
                            &t64_banks,
                            &shared,
                            &shared_gate,
                        )
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!(
                                "Tiled64 routed_shared_experts declined M=1, gu={gu_mode}, dn={dn_mode}"
                            )
                        })
                    } else {
                        rows::routed_shared_experts(
                            &x,
                            &ids,
                            &scores_arg,
                            &t64_banks,
                            &shared,
                            &shared_gate,
                        )
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!(
                                "Tiled64 rows::routed_shared_experts declined M={m}, gu={gu_mode}, dn={dn_mode}"
                            )
                        })
                    };
                    assert_eq!(*got.shape().unwrap(), [1, m as i64, H as i64]);
                    assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                    assert_close(
                        &got,
                        &want,
                        &format!(
                            "Tiled64 Qwen4GroupedMoe gu={gu_mode} dn={dn_mode} scores={score_dt:?} M={m}"
                        ),
                    );
                }
            }

            // 2. Qwen4PrefillMoe with 3D Tiled64 routed banks: M = 40, 64.
            for m in [40usize, 64] {
                let x_vals: Vec<f32> = (0..m * H)
                    .map(|_| ((next() % 201) as f32 - 100.0) * 0.01)
                    .collect();
                let x = MxArray::from_float32(&x_vals, &[1, m as i64, H as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let mut selected = vec![0u32; m * TOP_K];
                for row in 0..m {
                    selected[row * TOP_K] = active_pool[0];
                    selected[row * TOP_K + 1] = if row < 12 {
                        active_pool[19]
                    } else {
                        active_pool[1 + (row % 8)]
                    };
                    selected[row * TOP_K + 2] = if row < 2 {
                        active_pool[11]
                    } else {
                        active_pool[1 + ((row * 3) % 8)]
                    };
                    for slot in 3..TOP_K {
                        selected[row * TOP_K + slot] = active_pool[1 + ((row * 5 + slot * 3) % 10)];
                    }
                }
                let ids = MxArray::from_uint32(&selected, &[(m * TOP_K) as i64]).unwrap();
                let raw_scores: Vec<f32> = (0..m * TOP_K)
                    .map(|_| (next() % 19 + 1) as f32 * 0.01)
                    .collect();
                let scores =
                    MxArray::from_float32(&raw_scores, &[1, (m * TOP_K) as i64, 1]).unwrap();
                let gates: Vec<f32> = (0..m)
                    .map(|r| {
                        if r == 0 {
                            -6.84375
                        } else {
                            ((next() % 128) as f32 - 64.0) * 0.05
                        }
                    })
                    .collect();
                let shared_gate = MxArray::from_float32(&gates, &[1, m as i64, 1])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

                let want = reference_moe(
                    &x,
                    &selected,
                    &raw_scores,
                    &gates,
                    &rm_banks,
                    E,
                    TOP_K,
                    H,
                    I,
                    &mut dense_cache,
                    &shared_dense,
                );

                let args = km::PrefillMoeFusedInputs {
                    x: &x,
                    route_indices: &ids,
                    route_weights: &scores,
                    slot_table: None,
                    routed_gate_w: &t64_banks[0].values,
                    routed_gate_s: t64_banks[0].scales.as_ref().unwrap(),
                    routed_gate_b: t64_banks[0].biases.as_ref(),
                    routed_up_w: Some(&t64_banks[1].values),
                    routed_up_s: t64_banks[1].scales.as_ref(),
                    routed_up_b: t64_banks[1].biases.as_ref(),
                    routed_down_w: &t64_banks[2].values,
                    routed_down_s: t64_banks[2].scales.as_ref().unwrap(),
                    routed_down_b: t64_banks[2].biases.as_ref(),
                    shared: Some(km::PrefillMoeSharedInputs {
                        gate_w: &shared[0].values,
                        gate_s: shared[0].scales.as_ref().unwrap(),
                        gate_b: shared[0].biases.as_ref(),
                        up_w: Some(&shared[1].values),
                        up_s: shared[1].scales.as_ref(),
                        up_b: shared[1].biases.as_ref(),
                        down_w: &shared[2].values,
                        down_s: shared[2].scales.as_ref().unwrap(),
                        down_b: shared[2].biases.as_ref(),
                        shared_gate_logit: Some(&shared_gate),
                        gu_fmt: km::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                        dn_fmt: km::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                    }),
                    num_experts: E,
                    top_k: TOP_K,
                    routed_gu_fmt: fmt_id(gu_mode),
                    routed_dn_fmt: fmt_id(dn_mode),
                };
                let got = km::prefill_moe_fused(&args).unwrap().unwrap_or_else(|| {
                    panic!("Tiled64 prefill_moe_fused declined M={m}, gu={gu_mode}, dn={dn_mode}")
                });
                assert_eq!(*got.shape().unwrap(), [1, m as i64, H as i64]);
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_close(
                    &got,
                    &want,
                    &format!("Tiled64 Qwen4PrefillMoe gu={gu_mode} dn={dn_mode} M={m}"),
                );
            }
        }
    }
}
