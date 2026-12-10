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
/// `M in 1..=32` on Metal 4 NAX hardware.
pub fn dense_sym_nax(w: &super::super::weights::Weight, x: &MxArray) -> Result<Option<MxArray>> {
    if !super::super::precision::Plan::current().allow_nax_accum()
        || !w.q8_symmetric_128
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
pub fn routed_experts(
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
pub fn routed_shared_experts(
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
pub fn prefill_indirect(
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

pub fn expert_tiles(ids: &MxArray, experts: usize) -> Result<Option<MxArray>> {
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
pub fn complete_gdn(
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

pub fn route_sort(ids: &MxArray, experts: usize) -> Result<Option<(MxArray, MxArray, MxArray)>> {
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
pub enum QsaKernel {
    /// The paired kernel when its pipeline holds the 1024-thread threadgroup
    /// on this GPU, the single-head kernel otherwise.
    ByCapability,
    #[cfg(any(test, feature = "test-hooks"))]
    SingleHead,
    #[cfg(any(test, feature = "test-hooks"))]
    PairedHeads,
}

impl QsaKernel {
    fn heads_per_group(self) -> i32 {
        match self {
            Self::ByCapability => 0,
            #[cfg(any(test, feature = "test-hooks"))]
            Self::SingleHead => 1,
            #[cfg(any(test, feature = "test-hooks"))]
            Self::PairedHeads => 2,
        }
    }
}

/// mlx-vlm's indexed QSA kernel. `selected` is `[b, t, topk]` sorted block ids
/// with -1 for unused picks; each row also attends its incomplete block up to
/// `query_ends` (`[b, t]`, exclusive).
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention(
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
pub fn qsa_dispatch(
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
#[cfg(any(test, feature = "test-hooks"))]
pub fn qsa_pipeline_threads(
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
#[cfg(any(test, feature = "test-hooks"))]
pub fn qsa_fail_pipeline_probes(count: i32) -> i32 {
    unsafe { mlx_sys::mlx_test_qwen4_qsa_fail_probes(count) }
}

/// Row-batched twins of the single-row decode kernels. Up to four activation
/// rows share one weight stream, and row `j` of every output carries the bits
/// of the single-row kernel applied to row `j` alone.
pub mod rows {
    use super::super::super::weights::Weight;
    use crate::array::{DType, MxArray};
    use napi::{Error, Result};
    use std::sync::Arc;

    pub const MAX_ROWS: i64 = 16;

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
    pub fn dense_decode(w: &Weight, x: &MxArray) -> Result<Option<MxArray>> {
        let Some((scales, biases)) = affine_q8(w) else {
            return Ok(None);
        };
        if row_count(x, None)?.is_none() || !backend() {
            return Ok(None);
        }
        crate::kernels::qwen4::metal::dense_decode_rows(x, &w.values, scales, biases)
    }

    /// `x` is `[1, R, 10240]`; the result is the `[1, R, 320]` mixer activation.
    pub fn mixer_act(w: &Weight, x: &MxArray) -> Result<Option<MxArray>> {
        let Some((scales, biases)) = affine_q8(w) else {
            return Ok(None);
        };
        if row_count(x, Some(10240))?.is_none() || !backend() {
            return Ok(None);
        }
        crate::kernels::qwen4::metal::decode_mixer_act_rows(x, &w.values, scales, biases)
    }

    /// `x` is `[1, R, 320]`, `normed` is `[1, R, 10240]`; the result is `[1, R, 2560]`.
    pub fn hyper_up(w: &Weight, x: &MxArray, normed: &MxArray) -> Result<Option<MxArray>> {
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
    pub fn routed_shared_experts(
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
    pub fn singleton_routes(logits: &MxArray, top: usize) -> Result<Option<(MxArray, MxArray)>> {
        let expected_e = match top {
            10 => 512,
            8 => 256,
            _ => return Ok(None),
        };
        let shape = logits.shape()?;
        let [1, rows, e] = &*shape else {
            return Ok(None);
        };
        if !(1..=32).contains(rows)
            || *e != expected_e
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
    pub struct HcPrefillPrologue {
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
    pub fn hc_prefill_prologue(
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
