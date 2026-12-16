//! Backend-neutral small-row dense & quantized linear kernel dispatch.

mod common;
mod cuda;
mod metal;

use napi::bindgen_prelude::*;

use crate::accelerator::{ActiveBackend, active_backend};
use crate::array::MxArray;

pub(crate) use common::intern_kquant_mode;

/// MXFP8 dense prefill mode selector (`MLX_MXFP8_PREFILL_MODE`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mxfp8PrefillMode {
    Auto = 0,
    Bf16Tc = 1,
    CublasMxfp8 = 2,
}

/// Dense MXFP8 small-M matmul (`M in 1..=32`, `K >= 32`, `K % 32 == 0`, BF16 -> BF16) on CUDA.
#[inline]
pub fn mxfp8_few(x: &MxArray, w: &MxArray, scales: &MxArray) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::mxfp8_few(x, w, scales),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Dense MXFP8 prefill matmul (`CublasQQMM` FP8×FP8 or exact BF16 TC MMA) on CUDA.
#[inline]
pub fn mxfp8_prefill(
    x: &MxArray,
    w: &MxArray,
    scales: &MxArray,
    swizzled_scales: Option<&MxArray>,
    mode: Mxfp8PrefillMode,
) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::mxfp8_prefill(x, w, scales, swizzled_scales, mode),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Small-row (`M in 1..=16`) BF16 GEMM (`X @ W^T`) fast path.
#[inline]
pub(crate) fn bf16_matmul_few(
    input: &MxArray,
    weight: &MxArray,
    out_features: i64,
) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::bf16_matmul_few(input, weight, out_features),
        ActiveBackend::MetalGpu => metal::bf16_matmul_few(input, weight, out_features, false),
        ActiveBackend::Cpu => Ok(None),
    }
}

/// Small-row (`M in 1..=16`) BF16-in -> FP32-out GEMM (`X @ W^T`) fast path on Metal.
#[inline]
#[allow(dead_code)]
pub(crate) fn bf16_matmul_few_f32(
    input: &MxArray,
    weight: &MxArray,
    out_features: i64,
) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::MetalGpu => metal::bf16_matmul_few(input, weight, out_features, true),
        ActiveBackend::CudaGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Paired small-row (`M in 1..=16`) shared-input BF16 GEMM (`(x @ W0^T, x @ W1^T)`):
/// on Metal with `out_f32 = true`, runs AOT `mlx_qwen4_gdn_ab_proj_f32` in 1 dispatch.
#[inline]
pub(crate) fn bf16_gemm_few_pair(
    x: &MxArray,
    w0: &MxArray,
    w1: &MxArray,
    out_f32: bool,
) -> Result<Option<(MxArray, MxArray)>> {
    match active_backend() {
        ActiveBackend::MetalGpu => metal::bf16_gemm_few_pair(x, w0, w1, out_f32),
        ActiveBackend::CudaGpu if !out_f32 => cuda::bf16_gemm_few_pair(x, w0, x, w1),
        ActiveBackend::CudaGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Paired small-row (`M in 1..=16`) BF16 GEMM (`(x0 @ W0^T, x1 @ W1^T)`) on CUDA in 1 launch.
#[inline]
pub(crate) fn bf16_gemm_few_pair_cuda(
    x0: &MxArray,
    w0: &MxArray,
    x1: &MxArray,
    w1: &MxArray,
) -> Result<Option<(MxArray, MxArray)>> {
    if !crate::accelerator::cuda_ops_available() {
        return Ok(None);
    }
    cuda::bf16_gemm_few_pair(x0, w0, x1, w1)
}

/// Small-row BF16-in / BF16-out affine quantized matmul (Metal `M in 2..=8`
/// `mlx_quantized_matmul_affine_bf16` with F32 sidecars, or CUDA `Q8` fast paths:
/// `group_size=32` `M in 1..=32` and `group_size=64` `M in 1..=8` with
/// F32/BF16/F16 sidecars, supporting `biases = None` for symmetric Q8).
#[inline]
pub(crate) fn affine_bf16_matmul_few(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
    group_size: i32,
    bits: i32,
) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::MetalGpu => match biases {
            Some(biases) => {
                metal::affine_bf16_matmul_few(x, weight, scales, biases, group_size, bits)
            }
            None => Ok(None),
        },
        ActiveBackend::CudaGpu if bits == 8 && group_size == 32 => {
            cuda::affine_q8_matmul_few(x, weight, scales, biases)
        }
        ActiveBackend::CudaGpu if bits == 8 && group_size == 64 => {
            cuda::affine_q8_g64_matmul_few(x, weight, scales, biases)
        }
        ActiveBackend::CudaGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Paired small-row (`M in 1..=16`) BF16-in / BF16-out Q8_0 (`bits=8, group_size=32`)
/// quantized matmul on CUDA (`(x0 @ W0^T, x1 @ W1^T)` in 1 kernel launch).
/// Supports symmetric (`b0 = None, b1 = None`) and affine (`b0 = Some, b1 = Some`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn affine_bf16_matmul_few_pair_cuda(
    x0: &MxArray,
    w0: &MxArray,
    s0: &MxArray,
    b0: Option<&MxArray>,
    x1: &MxArray,
    w1: &MxArray,
    s1: &MxArray,
    b1: Option<&MxArray>,
    group_size: i32,
    bits: i32,
) -> Result<Option<(MxArray, MxArray)>> {
    match active_backend() {
        ActiveBackend::CudaGpu if bits == 8 && group_size == 32 => {
            cuda::affine_q8_matmul_few_pair(x0, w0, s0, b0, x1, w1, s1, b1, group_size)
        }
        ActiveBackend::CudaGpu | ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Small-row (`M in 1..=16`) packed K-quant INT8-MMA matmul on CUDA.
#[inline]
pub(crate) fn kquant_matmul_few(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    mode: &str,
) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::kquant_matmul_few(x, weight, scales, biases, mode),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Zero-DRAM 2-stage RowMajor `Q6_K` greedy argmax LM head on CUDA (`M in 1..=16`,
/// `K % 256 == 0`). Returns `(argmax_ids: Int32 [M], max_vals: Float32 [M])` without
/// materializing `[M, V]` logits.
#[inline]
#[allow(dead_code)]
pub(crate) fn q6k_lm_head_greedy_argmax(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<(MxArray, MxArray)>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::q6k_lm_head_greedy_argmax(x, weight, scales, biases),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Large-row (`M >= 17`) in-register W4A8 INT8-MMA prefill matmul on CUDA for
/// `Tiled64` K-quants (eliminates 48+ GB BF16 RetainedDenseWeight cache).
#[inline]
pub(crate) fn kquant_matmul_prefill(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    mode: &str,
) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::kquant_matmul_prefill(x, weight, scales, biases, mode),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Multi-projection shared-input K-quant matmul on CUDA (quantizes `x` once,
/// runs 2..=4 projections in parallel on the same packed activation buffer).
/// Uses `KQuantFewMulti` for `M in 1..=16` and `KQuantPrefillMulti` for `M >= 17`.
#[inline]
pub(crate) fn kquant_matmul_multi(
    x: &MxArray,
    rows: i64,
    projections: &[(&MxArray, &MxArray, &MxArray, &str)],
) -> Result<Option<Vec<MxArray>>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::kquant_matmul_multi(x, rows, projections),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// High-bandwidth 8-warp split-K BF16 Tensor-Core matmul for row-major affine
/// 4-bit group_size=64 (BF16 scales/biases) on CUDA (`M in 1..=8`).
#[inline]
pub(crate) fn affine_q4_g64_matmul_few(
    x: &MxArray,
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::affine_q4_g64_matmul_few(x, weight, scales, biases),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// 1-pass affine or symmetric (`biases = None`) Q8_0 (`bits=8, group_size=32`)
/// -> BF16 dequantization on CUDA.
#[inline]
#[allow(dead_code)]
pub fn dequant_q8_bf16_cuda(
    w: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::dequant_q8_bf16_cuda(w, scales, biases),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Direct fused `Q8_0` (`bits=8, group_size=32, f16 scales` + optional `biases`)
/// Tensor-Core prefill GEMM on CUDA (eliminates BF16 dense weight cache allocation).
///
/// `gs_shift`: `0` = per-row INT8, `7` = GS=128 INT8, `8` = GS=256 INT8,
/// `-1` = auto-grouped (`8` if `K%256==0`, else `7` if `K%128==0`, else `0`),
/// `-2` = bit-exact BF16 MMA (zero X quantization).
#[inline]
#[allow(dead_code)]
pub(crate) fn q8_prefill_cuda(
    x: &MxArray,
    w: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
    gs_shift: i32,
    general_bias: bool,
) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::CudaGpu => {
            cuda::q8_prefill_cuda(x, w, scales, biases, gs_shift, general_bias)
        }
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use super::*;

    pub fn bf16_matmul_few(
        input: &MxArray,
        weight: &MxArray,
        out_features: i64,
    ) -> Result<Option<MxArray>> {
        super::bf16_matmul_few(input, weight, out_features)
    }

    pub fn bf16_gemm_few_pair_cuda(
        x0: &MxArray,
        w0: &MxArray,
        x1: &MxArray,
        w1: &MxArray,
    ) -> Result<Option<(MxArray, MxArray)>> {
        super::bf16_gemm_few_pair_cuda(x0, w0, x1, w1)
    }

    pub fn affine_bf16_matmul_few(
        x: &MxArray,
        weight: &MxArray,
        scales: &MxArray,
        biases: Option<&MxArray>,
        group_size: i32,
        bits: i32,
    ) -> Result<Option<MxArray>> {
        super::affine_bf16_matmul_few(x, weight, scales, biases, group_size, bits)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn affine_bf16_matmul_few_pair_cuda(
        x0: &MxArray,
        w0: &MxArray,
        s0: &MxArray,
        b0: Option<&MxArray>,
        x1: &MxArray,
        w1: &MxArray,
        s1: &MxArray,
        b1: Option<&MxArray>,
        group_size: i32,
        bits: i32,
    ) -> Result<Option<(MxArray, MxArray)>> {
        super::affine_bf16_matmul_few_pair_cuda(x0, w0, s0, b0, x1, w1, s1, b1, group_size, bits)
    }

    pub fn kquant_matmul_few(
        x: &MxArray,
        weight: &MxArray,
        scales: &MxArray,
        biases: &MxArray,
        mode: &str,
    ) -> Result<Option<MxArray>> {
        super::kquant_matmul_few(x, weight, scales, biases, mode)
    }

    pub fn q6k_lm_head_greedy_argmax(
        x: &MxArray,
        weight: &MxArray,
        scales: &MxArray,
        biases: &MxArray,
    ) -> Result<Option<(MxArray, MxArray)>> {
        super::q6k_lm_head_greedy_argmax(x, weight, scales, biases)
    }

    pub fn q8_prefill_cuda(
        x: &MxArray,
        w: &MxArray,
        scales: &MxArray,
        biases: Option<&MxArray>,
        gs_shift: i32,
        general_bias: bool,
    ) -> Result<Option<MxArray>> {
        super::q8_prefill_cuda(x, w, scales, biases, gs_shift, general_bias)
    }
}
