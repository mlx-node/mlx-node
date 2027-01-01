use std::collections::HashMap;
use std::ffi::CString;

use crate::array::MxArray;
use crate::nn::{Activations, Linear};
use crate::quant::prism_hadamard::HadamardTransform;
use crate::transformer::MLP;
use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::int8_gemm;

/// Execute independently quantized mixer projections in one Metal dispatch.
/// The native M=8 tile, split counts and projection boundaries stay unchanged;
/// unsupported shapes, formats, training and devices keep their original path.
/// Tiled64 Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL segments run their standalone
/// 8-row tile; a Q8_0 segment (MLX affine 8-bit group 32 with F32 sidecars)
/// runs the per-thread loop of its standalone `AffineMixedQmm` qmv_wide call.
/// Set MLX_MIXED_PROJECTION=0 before loading a model for an unfused comparison.
fn is_cuda_kquant_multi_eligible(q: &QuantizedLinear, rows: i64) -> bool {
    let (base, tiled) = crate::models::quant_dispatch::split_kquant_layout(&q.mode);
    let mode_ok = matches!(base, "q3k" | "q4k" | "q5k" | "q6k" | "iq4nl" | "iq4xs");
    mode_ok
        && q.bias.is_none()
        && !q.has_any_outer_scale()
        && q.hadamard.is_none()
        && q.input_amax.is_none()
        && q.biases.is_some()
        && (rows <= 16 || tiled)
}

pub(crate) fn cuda_kquant_multi_ql(
    x: &MxArray,
    projs: &[&QuantizedLinear],
) -> Result<Option<Vec<MxArray>>> {
    use crate::array::DType;
    if !crate::accelerator::cuda_ops_available()
        || !(2..=4).contains(&projs.len())
        || x.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    let ndim = x.ndim()?;
    if ndim < 2 {
        return Ok(None);
    }
    let k = x.shape_at(ndim - 1)?;
    let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
    if rows < 1 || k < 512 || k % 256 != 0 {
        return Ok(None);
    }
    if !projs.iter().all(|q| is_cuda_kquant_multi_eligible(q, rows)) {
        return Ok(None);
    }
    let mut specs = Vec::with_capacity(projs.len());
    for q in projs {
        let Some(biases) = q.biases.as_ref() else {
            return Ok(None);
        };
        specs.push((&q.weight, &q.scales, biases, q.mode.as_str()));
    }
    let out = crate::kernels::linear::kquant_matmul_multi(x, rows, &specs)?;
    if out.is_some() && rows == 1 {
        for q in projs {
            q.clear_cuda_dense_prefill();
        }
    }
    Ok(out)
}

fn cuda_mixed_projection_forward(
    x: &MxArray,
    projections: &[&LinearProj],
) -> Result<Option<Vec<MxArray>>> {
    use crate::array::DType;
    if !(2..=4).contains(&projections.len()) || x.dtype()? != DType::BFloat16 {
        return Ok(None);
    }
    let ndim = x.ndim()?;
    if ndim < 2 {
        return Ok(None);
    }
    let k = x.shape_at(ndim - 1)?;
    let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
    if rows < 1 || k < 512 || k % 256 != 0 {
        return Ok(None);
    }
    let mut kq_indices = Vec::with_capacity(projections.len());
    let mut kq_projs = Vec::with_capacity(projections.len());
    for (idx, proj) in projections.iter().enumerate() {
        if let LinearProj::Quantized(q) = proj
            && is_cuda_kquant_multi_eligible(q, rows)
        {
            kq_indices.push(idx);
            kq_projs.push(q);
        }
    }
    if kq_projs.len() < 2 {
        return Ok(None);
    }
    let Some(kq_outs) = cuda_kquant_multi_ql(x, &kq_projs)? else {
        return Ok(None);
    };
    let mut results: Vec<Option<MxArray>> = (0..projections.len()).map(|_| None).collect();
    for (idx, arr) in kq_indices.into_iter().zip(kq_outs) {
        results[idx] = Some(arr);
    }
    for (idx, slot) in results.iter_mut().enumerate() {
        if slot.is_none() {
            *slot = Some(projections[idx].forward(x)?);
        }
    }
    Ok(Some(results.into_iter().map(Option::unwrap).collect()))
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn mixed_projection_forward(
    x: &MxArray,
    projections: &[&LinearProj],
) -> Result<Option<Vec<MxArray>>> {
    mixed_projection_forward_impl(x, projections)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn mixed_projection_forward(
    x: &MxArray,
    projections: &[&LinearProj],
) -> Result<Option<Vec<MxArray>>> {
    mixed_projection_forward_impl(x, projections)
}

fn mixed_projection_forward_impl(
    x: &MxArray,
    projections: &[&LinearProj],
) -> Result<Option<Vec<MxArray>>> {
    if crate::accelerator::cuda_ops_available() {
        return cuda_mixed_projection_forward(x, projections);
    }
    use crate::array::DType;
    // `MixedProjectionFormat` (mlx-sys `metal/mixed_projection/abi.h`).
    const Q4K: u32 = 4;
    const Q5K: u32 = 5;
    const Q6K: u32 = 6;
    const A8G32: u32 = 8;
    const IQ4XS: u32 = 20;
    const IQ4NL: u32 = 21;
    if !(2..=3).contains(&projections.len()) || x.dtype()? != DType::BFloat16 {
        return Ok(None);
    }
    let shape = x.shape()?;
    if shape.len() < 2 || shape[..shape.len() - 1].iter().product::<i64>() != 8 {
        return Ok(None);
    }
    let mut inputs = vec![x.as_raw_ptr()];
    let mut formats = Vec::with_capacity(projections.len());
    for projection in projections {
        let LinearProj::Quantized(q) = projection else {
            return Ok(None);
        };
        // A Q/gate row reorder is physical and remains valid here. Additive
        // bias and input transforms require their standalone forward semantics.
        if q.bias.is_some()
            || q.has_any_outer_scale()
            || q.hadamard.is_some()
            || q.input_amax.is_some()
            || q.q4k_uniform
        {
            return Ok(None);
        }
        let format = match (q.mode.as_str(), q.bits, q.group_size) {
            ("q4k@t64", 4, 32) => Q4K,
            ("q5k@t64", 5, 32) => Q5K,
            ("q6k@t64", 6, 16) => Q6K,
            ("iq4xs@t64", 4, 32) => IQ4XS,
            ("iq4nl@t64", 4, 32) => IQ4NL,
            // `forward`'s route to `mlx_quantized_matmul_affine_bf16`.
            (DEFAULT_QUANT_MODE, 8, 32)
                if q.scales.dtype()? == DType::Float32
                    && q.biases.as_ref().map(|b| b.dtype()).transpose()?
                        == Some(DType::Float32)
                    && crate::engine::persistence::compiled_forward_backend_available() =>
            {
                A8G32
            }
            _ => return Ok(None),
        };
        let Some(biases) = &q.biases else {
            return Ok(None);
        };
        inputs.extend([
            q.weight.as_raw_ptr(),
            q.scales.as_raw_ptr(),
            biases.as_raw_ptr(),
        ]);
        formats.push(format);
    }
    let mut outputs = vec![std::ptr::null_mut(); projections.len()];
    let status = unsafe {
        sys::mlx_mixed_projection(
            inputs.as_ptr(),
            inputs.len(),
            formats.as_ptr(),
            projections.len() as u32,
            outputs.as_mut_ptr(),
        )
    };
    match status {
        0 => Ok(None),
        1 => outputs
            .into_iter()
            .map(|out| MxArray::from_handle(out, "mixed_projection"))
            .collect::<Result<Vec<_>>>()
            .map(Some),
        _ => Err(Error::from_reason(
            "mixed projection rejected malformed operands",
        )),
    }
}

/// Default quantization parameters for 4-bit models.
pub const DEFAULT_QUANT_BITS: i32 = 4;
pub const DEFAULT_QUANT_GROUP_SIZE: i32 = 64;
/// Router gates use higher precision (8-bit affine, group_size=64).
pub const GATE_QUANT_BITS: i32 = 8;
pub const GATE_QUANT_GROUP_SIZE: i32 = 64;
pub const DEFAULT_QUANT_MODE: &str = "affine";

/// MXFP8 quantization parameters (for FP8 source checkpoints).
pub const MXFP8_BITS: i32 = 8;
pub const MXFP8_GROUP_SIZE: i32 = 32;
pub const MXFP8_MODE: &str = "mxfp8";

/// MXFP4 quantization parameters (E2M1 format, fixed bits/group_size).
pub const MXFP4_BITS: i32 = 4;
pub const MXFP4_GROUP_SIZE: i32 = 32;
pub const MXFP4_MODE: &str = "mxfp4";

/// NVFP4 quantization parameters (E2M1 4-bit weights with E4M3 uint8 scales,
/// group_size 16).
pub const NVFP4_BITS: i32 = 4;
pub const NVFP4_GROUP_SIZE: i32 = 16;
pub const NVFP4_MODE: &str = "nvfp4";

pub use crate::quant::fp8_weight::{FP8_E4M3_BITS, FP8_E4M3_GROUP_SIZE, FP8_E4M3_MODE};

// `PerLayerMode` and `PerLayerQuant` are family-neutral types shared with
// `qwen3_5_moe` and `gemma4`; they live in `crate::models::quant_dispatch`
// so the three families don't cross-import from each other.
pub use crate::models::quant_dispatch::{KQuantLayout, PerLayerMode, PerLayerQuant};

#[cfg(not(feature = "test-hooks"))]
pub(crate) use test_exposed_types::{
    AttachedPlanes, MixerResidual, PreparedInt8Prefill, PreparedSg8, StoreEpilogue, WaveRows,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use test_exposed_types::{
    AttachedPlanes, MixerResidual, PreparedInt8Prefill, PreparedSg8, StoreEpilogue, WaveRows,
};

mod test_exposed_types {
    use crate::array::MxArray;
    use mlx_sys as sys;
    use napi::bindgen_prelude::Result;

    /// Native SG8 operand packing produced alongside one exact BF16 activation.
    /// It must travel with that producer's output; never reuse it for another x.
    pub struct PreparedSg8 {
        pub packed: MxArray,
        pub sums: MxArray,
    }

    /// Pre-quantized per-64 symmetric INT8 activation for Tiled64 NAX prefill
    /// (`kquant_prefill_int8_nax.metal`). Quantize once per shared input `x` and
    /// reuse across sibling projections (MLP gate+up, attention q+kv, GDN qkv+z).
    pub struct PreparedInt8Prefill {
        pub xq: MxArray,
        pub x_sa: MxArray,
        pub x_ysum: MxArray,
        pub orig_shape: Vec<i64>,
    }

    impl PreparedInt8Prefill {
        /// Quantize `x` (`bfloat16 [..., M, K]`, `M >= 65`, `K % 256 == 0`) on
        /// Metal NAX. Returns `Ok(None)` when off-contract or unsupported.
        pub fn try_new(x: &MxArray) -> Result<Option<Self>> {
            #[cfg(not(target_os = "macos"))]
            {
                let _ = x;
                Ok(None)
            }
            #[cfg(target_os = "macos")]
            {
                use crate::array::DType;
                use napi::bindgen_prelude::Error;
                // SAFETY: nullary Metal capability / default-device predicates.
                let metal_nax = unsafe {
                    sys::mlx_metal_is_available()
                        && sys::mlx_metal_is_nax_available()
                        && sys::mlx_default_device() == 1
                };
                if !metal_nax || x.dtype()? != DType::BFloat16 {
                    return Ok(None);
                }
                let shape = x.shape()?.to_vec();
                if shape.len() < 2 {
                    return Ok(None);
                }
                let k = *shape.last().unwrap_or(&0);
                if k <= 0 || k % 256 != 0 {
                    return Ok(None);
                }
                let m: i64 = shape[..shape.len() - 1].iter().product();
                if m < 65 {
                    return Ok(None);
                }
                let mut out_xq = std::ptr::null_mut();
                let mut out_sa = std::ptr::null_mut();
                let mut out_ysum = std::ptr::null_mut();
                // SAFETY: live array handle and writable output slots.
                let status = unsafe {
                    sys::mlx_kquant_quantize_prefill_int8(
                        x.as_raw_ptr(),
                        &mut out_xq,
                        &mut out_sa,
                        &mut out_ysum,
                    )
                };
                match status {
                    1 => Ok(Some(Self {
                        xq: MxArray::from_handle(out_xq, "kquant_quantize_prefill_int8:xq")?,
                        x_sa: MxArray::from_handle(out_sa, "kquant_quantize_prefill_int8:x_sa")?,
                        x_ysum: MxArray::from_handle(
                            out_ysum,
                            "kquant_quantize_prefill_int8:x_ysum",
                        )?,
                        orig_shape: shape,
                    })),
                    0 => Ok(None),
                    _ => Err(Error::from_reason(
                        "K-quant INT8 prefill quantization failed",
                    )),
                }
            }
        }
    }

    /// What the store of a Tiled64 K-quant GEMM applies to its operand `aux`,
    /// matching `mlx_kquant.h` `StoreEpilogue`:
    /// - `Residual` (1): 2D `aux` (output shape) -> `aux + y`
    /// - `Swiglu` (2): 2D `aux` (output shape) -> `sigmoid(aux) * aux * y`
    /// - `Bias` (3): 1D `[N]` BF16 `aux` -> `y + aux[n]` (M >= 65 p128)
    /// - `BiasGeluApprox` (4): 1D `[N]` BF16 `aux` -> `gelu_approx(y + aux[n])` (M >= 65 p128)
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum StoreEpilogue {
        Residual = 1,
        Swiglu = 2,
        Bias = 3,
        BiasGeluApprox = 4,
    }

    /// The residual a mixer output projection adds; the result then holds the
    /// whole hidden state.
    #[derive(Clone, Copy)]
    pub enum MixerResidual<'a> {
        /// Added in the projection's GEMM store where its shape takes the
        /// epilogue GEMM, else after it (the dense prefill).
        Store(&'a MxArray),
        /// Added in the store of the projection's planes `_r` kernel at a
        /// DFlash2 verify's rows, else after the projection.
        Verify(&'a MxArray),
    }

    /// The lanes of one DFlash2 verify wave, `[lanes, 8, K]` bf16, as the rows
    /// of one planes call: 2 lanes = 16 rows, 4 lanes = 32 rows, 3 lanes = 32
    /// rows with one zero block of 8 rows after the lanes. Each lane's rows are
    /// the bits of its own 8-row call.
    #[derive(Clone, Copy)]
    pub struct WaveRows {
        pub(super) lanes: i64,
        rows: i64,
    }

    impl WaveRows {
        /// `x` `[lanes, 8, K]` bf16 of 2-4 lanes; `None` otherwise.
        pub fn of(x: &MxArray) -> Result<Option<Self>> {
            if x.ndim()? != 3 || x.dtype()? != crate::array::DType::BFloat16 {
                return Ok(None);
            }
            let lanes = x.shape_at(0)?;
            let ok = x.shape_at(1)? == i64::from(crate::utils::gguf_planes::TILE_ROWS)
                && (2..=4).contains(&lanes);
            Ok(ok.then(|| Self::of_lanes(lanes)))
        }

        /// The call of `lanes` lanes (2-4).
        pub fn of_lanes(lanes: i64) -> Self {
            let tile = i64::from(crate::utils::gguf_planes::TILE_ROWS);
            Self {
                lanes,
                rows: if lanes == 3 { 4 * tile } else { lanes * tile },
            }
        }

        pub fn rows(&self) -> i64 {
            self.rows
        }

        /// `a` `[lanes, 8, C]` as the call's `[rows, C]` operand.
        pub fn stack(&self, a: &MxArray) -> Result<MxArray> {
            let c = a.shape_at(a.ndim()? - 1)?;
            let held = self.lanes * i64::from(crate::utils::gguf_planes::TILE_ROWS);
            let flat = a.reshape(&[held, c])?;
            if held == self.rows {
                return Ok(flat);
            }
            let pad = MxArray::zeros(&[self.rows - held, c], Some(a.dtype()?))?;
            let parts = [flat, pad];
            MxArray::concatenate_many(parts.iter().collect(), Some(0))
        }

        /// The call's `[rows, C]` output as `[lanes, 8, C]`, pad rows dropped.
        pub fn unstack(&self, y: &MxArray) -> Result<MxArray> {
            let tile = i64::from(crate::utils::gguf_planes::TILE_ROWS);
            let held = self.lanes * tile;
            let y = if held == self.rows {
                y.clone()
            } else {
                y.slice_axis(0, 0, held)?
            };
            y.reshape(&[self.lanes, tile, -1])
        }
    }

    /// One projection's planes and the planned tensor they were written for.
    pub struct AttachedPlanes {
        pub array: MxArray,
        pub tensor: crate::utils::gguf_planes::PlanesTensor,
    }

    impl AttachedPlanes {
        /// `x` `[rows, k]` bf16 times these planes at the plan's splits and walk:
        /// `epilogue` 0 plain, 1 plus `aux` `[rows, n]`, 2 swiglu of the gate
        /// `aux` and this up projection; a merged `_gate_up` tensor gives the
        /// swiglu of its two halves.
        pub(super) fn matmul(
            &self,
            x: &MxArray,
            aux: Option<&MxArray>,
            epilogue: u32,
        ) -> Result<MxArray> {
            use crate::utils::gguf_planes::Kernel;
            let t = &self.tensor;
            let spread = u32::from(t.walk);
            // SAFETY: live handles; the primitive checks the operands' shapes.
            let handle = unsafe {
                if t.kernel == Kernel::GateUp {
                    sys::mlx_gguf_planes_gate_up(
                        x.as_raw_ptr(),
                        self.array.as_raw_ptr(),
                        t.format,
                        t.rows / 2,
                        t.k,
                        t.splits,
                        spread,
                    )
                } else {
                    sys::mlx_gguf_planes_matmul(
                        x.as_raw_ptr(),
                        self.array.as_raw_ptr(),
                        aux.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                        t.format,
                        t.rows,
                        t.k,
                        epilogue,
                        t.splits,
                        spread,
                    )
                }
            };
            super::PLANES_CALLS.with(|calls| calls.set(calls.get() + 1));
            MxArray::from_handle(handle, "gguf planes matmul")
        }
    }
}

// `forward_lanes` routes taken on this thread: (lane tier calls, per-lane
// fallbacks).
#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    #[doc(hidden)]
    pub static LANE_ROUTES: std::cell::Cell<(u64, u64)> =
        const { std::cell::Cell::new((0, 0)) };
}

fn count_lane_route(tier: bool) {
    #[cfg(any(test, feature = "test-hooks"))]
    LANE_ROUTES.with(|c| {
        let (t, p) = c.get();
        c.set(if tier { (t + 1, p) } else { (t, p + 1) });
    });
    #[cfg(not(any(test, feature = "test-hooks")))]
    let _ = tier;
}

/// `[lanes, rows, K]` → `[lanes, rows, N]`, `forward` once per lane.
fn forward_per_lane(x: &MxArray, forward: impl Fn(&MxArray) -> Result<MxArray>) -> Result<MxArray> {
    let lanes = x.shape_at(0)?;
    if lanes == 1 {
        return forward(x);
    }
    count_lane_route(false);
    let outs = (0..lanes)
        .map(|i| forward(&x.slice_axis(0, i, i + 1)?))
        .collect::<Result<Vec<_>>>()?;
    MxArray::concatenate_many(outs.iter().collect(), Some(0))
}

// Planes GEMM calls on this thread; the DFlash2 lane trace counts them per
// verify.
thread_local! {
    static PLANES_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn planes_calls() -> u64 {
    PLANES_CALLS.with(std::cell::Cell::get)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn planes_calls() -> u64 {
    PLANES_CALLS.with(std::cell::Cell::get)
}

// Test switch: the verify forms leave the planes and run the plain quantized ops.
#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    #[doc(hidden)]
    pub static PLANES_ROUTE_OFF: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

fn planes_route_off() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        PLANES_ROUTE_OFF.with(std::cell::Cell::get)
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        false
    }
}

/// Apply tanh GELU approximation, preferring the AOT Metal kernel when available
/// and falling back cleanly to [`Activations::gelu`] on non-Metal / unsupported inputs.
#[inline]
fn apply_gelu_approx_metal_or_fallback(x: &MxArray) -> Result<MxArray> {
    if crate::accelerator::metal_ops_available() {
        // SAFETY: `x` is a live `MxArray` handle; null bias denotes no additive bias.
        let handle = unsafe {
            sys::mlx_qwen_image_bias_gelu_approx(x.as_raw_ptr().cast_const(), std::ptr::null())
        };
        if !handle.is_null() {
            return MxArray::from_handle(handle, "qwen_image_gelu_approx");
        }
    }
    Activations::gelu(x)
}

/// Whether INT8 activation quantization is enabled for Qwen-Image `SplashTiled64Q8`
/// prefill GEMMs (`MLX_QWEN_IMAGE_INT8_ACT`, default `true`).
///
/// Setting `MLX_QWEN_IMAGE_INT8_ACT=0` or `false` disables INT8 activations and forces
/// the exact BF16-activation NAX/SIMD path via `allow_int8_act = false`.
pub fn qwen_image_q8_int8_act_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("MLX_QWEN_IMAGE_INT8_ACT") {
        Ok(val) => {
            let trimmed = val.trim();
            !(trimmed == "0" || trimmed.eq_ignore_ascii_case("false"))
        }
        Err(_) => true,
    })
}

/// Whether Splash Tiled64 Q8 INT8 prefill (`rows > 64 && rows <= 65536`) is enabled and
/// supported on the active Metal 4 NAX device.
///
/// Honors `MLX_QWEN_IMAGE_INT8_ACT`, the active C++ precision plan, `MLX_QWEN4_INT8_ACT`,
/// and exact `bm64` pipeline readiness via `mlx_qwen4_tiled64_q8_prefill_int8_supported`.
pub fn splash_q8_int8_prefill_available() -> bool {
    splash_q8_int8_prefill_caps(false, false)
}

/// Exact Splash Tiled64 Q8 INT8 prefill capability query for optional fused LoRA
/// (`bm64_lora`, `bm64_lora_gelu`) and/or fused INT8 output (`bm64[_lora]_gelu_i8out`)
/// pipelines, honoring the active C++ precision plan and environment toggles.
pub(crate) fn splash_q8_int8_prefill_caps(need_lora: bool, need_i8out: bool) -> bool {
    // Ensure `MLX_QWEN4_PLAN` is synced to C++ even in Qwen-Image-only processes
    // that have never touched `qwen4_exp`.
    let _ = crate::models::qwen4_exp::precision::Plan::current();
    if !qwen_image_q8_int8_act_enabled()
        || crate::accelerator::cuda_ops_available()
        || !crate::accelerator::metal_ops_available()
        || !crate::accelerator::caps().metal_nax
    {
        return false;
    }
    // SAFETY: read-only capability query honoring the active C++ precision plan,
    // `MLX_QWEN4_INT8_ACT` env, and exact `bm64[_lora|_i8out]` pipeline availability.
    unsafe { sys::mlx_qwen4_tiled64_q8_prefill_int8_supported(need_lora, need_i8out) }
}

/// Quantize a BF16 activation `x` (`2 <= ndim <= 8`, `64 < rows <= 65536`, `K % 64 == 0`)
/// into Splash Tiled64 per-64 symmetric INT8 `(xq, x_sa, rows)` for any batch rank.
pub(crate) fn try_prepare_splash_q8_int8_rows(
    x: &MxArray,
) -> Result<Option<(MxArray, MxArray, i64)>> {
    use crate::array::DType;
    if !splash_q8_int8_prefill_available() || x.dtype()? != DType::BFloat16 {
        return Ok(None);
    }
    let ndim = x.ndim()?;
    if !(2..=8).contains(&ndim) {
        return Ok(None);
    }
    let k = x.shape_at(ndim - 1)?;
    if k < 64 || k % 64 != 0 {
        return Ok(None);
    }
    let rows = x.size()? as i64 / k;
    if rows <= 64 || rows > 65536 {
        return Ok(None);
    }
    let (mut xq_ptr, mut x_sa_ptr) = (std::ptr::null_mut(), std::ptr::null_mut());
    // SAFETY: `x` is a live `MxArray` handle and output slots are writable pointers.
    let ok =
        unsafe { sys::mlx_qwen4_tiled64_int8_quantize(x.as_raw_ptr(), &mut xq_ptr, &mut x_sa_ptr) };
    if !ok || xq_ptr.is_null() || x_sa_ptr.is_null() {
        if !xq_ptr.is_null() {
            unsafe { sys::mlx_array_delete(xq_ptr) };
        }
        if !x_sa_ptr.is_null() {
            unsafe { sys::mlx_array_delete(x_sa_ptr) };
        }
        return Ok(None);
    }
    let xq_res = MxArray::from_handle(xq_ptr, "splash_tiled64_q8_int8_xq");
    let x_sa_res = MxArray::from_handle(x_sa_ptr, "splash_tiled64_q8_int8_x_sa");
    Ok(Some((xq_res?, x_sa_res?, rows)))
}

/// Quantize a BF16 activation `x` ONCE into Splash Tiled64 per-64 symmetric INT8
/// `(xq, x_sa, rows, out_ndim)` so sibling `SplashTiled64Q8` projections (e.g. Q/K/V)
/// share a single quantization pass.
pub fn try_prepare_splash_q8_int8(x: &MxArray) -> Result<Option<(MxArray, MxArray, i32, i32)>> {
    let ndim = x.ndim()?;
    if ndim != 2 && !(ndim == 3 && x.shape_at(0)? == 1) {
        return Ok(None);
    }
    let Some((xq, x_sa, rows)) = try_prepare_splash_q8_int8_rows(x)? else {
        return Ok(None);
    };
    Ok(Some((xq, x_sa, rows as i32, ndim as i32)))
}

/// Metal 4 NAX Splash-layout Tiled64 symmetric `Q8_0` linear projection with optional
/// fused 1D `[out_features]` BF16 bias and tanh-GELU epilogues.
///
/// Repacks row-major GGUF `Q8_0` (`weight [N, K/4]` u32, `scales [N, K/32]` f16) into
/// `plane0 [N/64, K/32, 64, 32]` u8 + `meta [N/64, K/32, 64]` f16 once at load time,
/// replacing MLX affine `Q8_0` across every regime (`M = 1..=2` Splash column GEMV,
/// `M = 3..=64` NAX register-dequant tiles, `M > 64` INT8-act NAX prefill with shared
/// `(xq, x_sa)` across QKV).
pub struct SplashTiled64Q8Linear {
    plane0: MxArray,
    meta: MxArray,
    bias: Option<MxArray>,
    out_features: i64,
    in_features: i64,
}

impl SplashTiled64Q8Linear {
    /// Attempt to lazily repack row-major symmetric `Q8_0` `(weight, scales)` into
    /// Splash Tiled64 `(plane0, meta)` on Metal NAX, pushing both outputs onto
    /// `pending_eval` for one batched GPU evaluation instead of per-layer syncs.
    pub fn try_repack_from_q8_deferred(
        weight: &MxArray,
        scales: &MxArray,
        bias: Option<MxArray>,
        pending_eval: &mut Vec<MxArray>,
    ) -> Result<Option<Self>> {
        use crate::array::DType;
        let _ = crate::models::qwen4_exp::precision::Plan::current();
        if crate::accelerator::cuda_ops_available()
            || !unsafe {
                sys::mlx_metal_is_available()
                    && sys::mlx_metal_is_nax_available()
                    && sys::mlx_qwen4_tiled64_q8_bias_epilogue_supported()
            }
        {
            return Ok(None);
        }
        if weight.ndim()? != 2
            || weight.dtype()? != DType::Uint32
            || scales.ndim()? != 2
            || scales.dtype()? != DType::Float16
        {
            return Ok(None);
        }
        let out_features = weight.shape_at(0)?;
        let in_features = weight.shape_at(1)? * 4;
        if out_features < 64 || out_features % 64 != 0 || in_features < 64 || in_features % 64 != 0
        {
            return Ok(None);
        }
        if scales.shape_at(0)? != out_features || scales.shape_at(1)? != in_features / 32 {
            return Ok(None);
        }
        if let Some(ref b) = bias
            && (b.ndim()? != 1 || b.shape_at(0)? != out_features || b.dtype()? != DType::BFloat16)
        {
            return Ok(None);
        }
        let (mut p0, mut meta_ptr) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: live `MxArray` handles and writable output slots.
        let ok = unsafe {
            sys::mlx_qwen4_repack_q8_to_tiled64(
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                &mut p0,
                &mut meta_ptr,
            )
        };
        if !ok || p0.is_null() || meta_ptr.is_null() {
            if !p0.is_null() {
                unsafe { sys::mlx_array_delete(p0) };
            }
            if !meta_ptr.is_null() {
                unsafe { sys::mlx_array_delete(meta_ptr) };
            }
            return Ok(None);
        }
        let plane0 = MxArray::from_handle(p0, "splash_tiled64_q8_plane0")?;
        let meta = MxArray::from_handle(meta_ptr, "splash_tiled64_q8_meta")?;
        pending_eval.push(plane0.clone());
        pending_eval.push(meta.clone());
        Ok(Some(Self {
            plane0,
            meta,
            bias,
            out_features,
            in_features,
        }))
    }

    pub fn out_features(&self) -> i64 {
        self.out_features
    }

    pub fn in_features(&self) -> i64 {
        self.in_features
    }

    pub fn bias(&self) -> Option<&MxArray> {
        self.bias.as_ref()
    }

    pub fn plane0(&self) -> &MxArray {
        &self.plane0
    }

    pub fn meta(&self) -> &MxArray {
        &self.meta
    }

    /// Reconstruct the dense Float32 `[out_features, in_features]` weight matrix
    /// (inverse of `qwen4_repack_q8_to_tiled64`).
    pub fn dequantized_weight(&self) -> Result<MxArray> {
        use crate::array::DType;
        let n_tiles = self.plane0.shape_at(0)?;
        let groups = self.plane0.shape_at(1)?;
        let codes = self
            .plane0
            .reshape(&[n_tiles, groups, 64, 4, 2, 4])?
            .transpose(Some(&[0, 2, 1, 4, 3, 5]))?
            .reshape(&[self.out_features, groups, 32])?
            .view(DType::Int8)?
            .astype(DType::Float32)?;
        let scales = self
            .meta
            .transpose(Some(&[0, 2, 1]))?
            .reshape(&[self.out_features, groups, 1])?
            .astype(DType::Float32)?;
        codes
            .mul(&scales)?
            .reshape(&[self.out_features, self.in_features])
    }

    /// Reconstruct the row-major affine `Q8_0` `(weight [N, K/4] u32, scales [N, K/32] f16,
    /// biases [N, K/32] f16)` representation (exact inverse of `qwen4_repack_q8_to_tiled64`).
    ///
    /// Used only on the non-BF16 (`Float16` / `Float32`) fallback path so inputs keep exact
    /// packed `mlx_quantized_matmul` semantics without retaining duplicate weight storage.
    fn unpack_affine_q8(&self) -> Result<(MxArray, MxArray, MxArray)> {
        use crate::array::DType;
        let n_tiles = self.plane0.shape_at(0)?;
        let groups = self.plane0.shape_at(1)?;
        // Undo the `^ 0x80808080u` sign-bit flip from `qwen4_repack_q8_to_tiled64`:
        // for any `u8`, wrapping `+ 0x80` is bit-identical to `^ 0x80`, and the
        // elementwise op materializes a row-contiguous `[N, K]` `u8` buffer ready
        // for zero-copy `view(Uint32)` -> `[N, K/4]`.
        let sign_flip = MxArray::from_uint8(&[0x80], &[1])?;
        let weight = self
            .plane0
            .reshape(&[n_tiles, groups, 64, 4, 2, 4])?
            .transpose(Some(&[0, 2, 1, 4, 3, 5]))?
            .reshape(&[self.out_features, self.in_features])?
            .add(&sign_flip)?
            .view(DType::Uint32)?;
        let scales = self
            .meta
            .transpose(Some(&[0, 2, 1]))?
            .reshape(&[self.out_features, groups])?;
        let biases = scales.mul_scalar(-128.0)?.astype(DType::Float16)?;
        Ok((weight, scales, biases))
    }

    /// Forward pass: `x @ W^T + bias` (with 1D bias fused in the GEMM epilogue).
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_with_epilogue(x, false)
    }

    /// Forward pass with fused tanh-GELU epilogue: `gelu_approx(x @ W^T + bias)`.
    pub fn forward_with_gelu_approx(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_with_epilogue(x, true)
    }

    fn forward_with_epilogue(&self, x: &MxArray, gelu_approx: bool) -> Result<MxArray> {
        use crate::array::DType;
        const MAX_SPLASH_Q8_ROWS: i64 = 65_536;

        let _ = crate::models::qwen4_exp::precision::Plan::current();
        let orig_dtype = x.dtype()?;
        let x_shape = x.shape()?;
        let x_ndim = x_shape.len();
        if x_ndim == 0 || x_shape[x_ndim - 1] != self.in_features {
            return Err(Error::from_reason(format!(
                "SplashTiled64Q8Linear::forward_with_epilogue: expected trailing dim {}, got {:?}",
                self.in_features,
                x_shape.as_ref(),
            )));
        }

        let mut out_shape: Vec<i64> = x_shape.to_vec();
        out_shape[x_ndim - 1] = self.out_features;
        let total_rows: i64 = x_shape[..x_ndim - 1].iter().copied().product();
        if total_rows == 0 {
            return MxArray::zeros(&out_shape, Some(orig_dtype));
        }

        if orig_dtype != DType::BFloat16 {
            // Preserve exact packed affine `Q8_0` semantics for non-BF16 (`Float16` / `Float32`)
            // inputs, avoiding BF16 narrowing (which overflows finite FP16 values like 65504)
            // and dense FP32 NAX TF32 matmul truncation on small/medium batches.
            let (weight, scales, biases) = self.unpack_affine_q8()?;
            let handle = unsafe {
                sys::mlx_quantized_matmul(
                    x.as_raw_ptr(),
                    weight.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases.as_raw_ptr(),
                    true,
                    32,
                    8,
                    c"affine".as_ptr(),
                )
            };
            let mut y = MxArray::from_handle(handle, "splash_q8_affine_fallback")?;
            if let Some(ref b) = self.bias {
                y = y.add(b)?;
            }
            if y.dtype()? != orig_dtype {
                y = y.astype(orig_dtype)?;
            }
            if gelu_approx {
                y = apply_gelu_approx_metal_or_fallback(&y)?;
            }
            return Ok(y);
        }

        let (epilogue, aux_ptr, apply_gelu_after) = match &self.bias {
            Some(b) => (if gelu_approx { 5 } else { 4 }, b.as_raw_ptr(), false),
            None => (0, std::ptr::null_mut(), gelu_approx),
        };
        let allow_int8_act = qwen_image_q8_int8_act_enabled();

        let call_native = |input: &MxArray| -> Result<MxArray> {
            // SAFETY: live `MxArray` handles; `aux_ptr` is non-null iff `epilogue` is 4 or 5.
            let raw = unsafe {
                sys::mlx_qwen4_tiled64_q8_linear_ex(
                    input.as_raw_ptr(),
                    self.plane0.as_raw_ptr(),
                    self.meta.as_raw_ptr(),
                    aux_ptr,
                    epilogue,
                    allow_int8_act,
                )
            };
            if raw.is_null() {
                return Err(Error::from_reason(format!(
                    "SplashTiled64Q8Linear::forward_with_epilogue failed (x shape={:?}, dtype={orig_dtype:?}, out={}, in={}, epilogue={epilogue})",
                    input.shape()?.as_ref(),
                    self.out_features,
                    self.in_features,
                )));
            }
            MxArray::from_handle(raw, "splash_tiled64_q8_linear_ex")
        };

        let mut out = if total_rows > MAX_SPLASH_Q8_ROWS {
            // Splash Tiled64 Q8 kernels cap flattened rows at 65,536; split oversized
            // batches (e.g., direct multi-image transformer calls) into supported row
            // chunks so we never drop previously accepted shapes.
            let flat = x.reshape(&[total_rows, self.in_features])?;
            let num_chunks = ((total_rows + MAX_SPLASH_Q8_ROWS - 1) / MAX_SPLASH_Q8_ROWS) as usize;
            let mut chunks = Vec::with_capacity(num_chunks);
            let mut start = 0i64;
            while start < total_rows {
                let end = (start + MAX_SPLASH_Q8_ROWS).min(total_rows);
                let slice = flat.slice_axis(0, start, end)?;
                chunks.push(call_native(&slice)?);
                start = end;
            }
            let refs: Vec<&MxArray> = chunks.iter().collect();
            MxArray::concatenate_many(refs, Some(0))?.reshape(&out_shape)?
        } else if x_ndim == 1 {
            let x_2d = x.reshape(&[1, self.in_features])?;
            call_native(&x_2d)?.reshape(&out_shape)?
        } else {
            call_native(x)?
        };

        if apply_gelu_after {
            out = apply_gelu_approx_metal_or_fallback(&out)?;
        }
        Ok(out)
    }

    /// Forward pass consuming pre-quantized INT8 activation `(xq, x_sa)` from
    /// [`try_prepare_splash_q8_int8`], avoiding duplicate activation quantization
    /// across sibling QKV projections. Returns `Ok(None)` if unsupported/declined.
    pub fn forward_prequantized(
        &self,
        xq: &MxArray,
        x_sa: &MxArray,
        rows: i32,
        out_ndim: i32,
        gelu_approx: bool,
    ) -> Result<Option<MxArray>> {
        let _ = crate::models::qwen4_exp::precision::Plan::current();
        if !qwen_image_q8_int8_act_enabled() {
            return Ok(None);
        }
        let (epilogue, aux_ptr) = match &self.bias {
            Some(b) => (if gelu_approx { 5 } else { 4 }, b.as_raw_ptr()),
            None if !gelu_approx => (0, std::ptr::null_mut()),
            None => return Ok(None),
        };
        // SAFETY: live `MxArray` handles; `aux_ptr` is non-null iff `epilogue` is 4 or 5.
        let raw = unsafe {
            sys::mlx_qwen4_tiled64_q8_prefill_int8(
                xq.as_raw_ptr(),
                x_sa.as_raw_ptr(),
                self.plane0.as_raw_ptr(),
                self.meta.as_raw_ptr(),
                aux_ptr,
                rows,
                epilogue,
                out_ndim,
            )
        };
        if raw.is_null() {
            return Ok(None);
        }
        MxArray::from_handle(raw, "splash_tiled64_q8_prefill_int8").map(Some)
    }

    /// Forward pass consuming pre-quantized INT8 activation `(xq, x_sa)` with fused BF16
    /// LoRA Up (`+ optional 1D bias [+ tanh-GELU]`) in a single Metal 4 NAX `bm64` dispatch.
    ///
    /// Returns `Ok(None)` when off-contract (`rows < 64 || rows > 65536`, non-NAX, INT8 act
    /// disabled, unsupported dtype/shape/rank, or kernel unavailable) so callers fall back cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prequantized_with_lora(
        &self,
        xq: &MxArray,
        x_sa: &MxArray,
        rows: i64,
        out_shape: &[i64],
        lora_h: &MxArray,
        lora_up: &MxArray,
        gelu_approx: bool,
    ) -> Result<Option<MxArray>> {
        use crate::array::DType;
        let _ = crate::models::qwen4_exp::precision::Plan::current();
        if !qwen_image_q8_int8_act_enabled()
            || crate::accelerator::cuda_ops_available()
            || !crate::accelerator::metal_ops_available()
            || !crate::accelerator::caps().metal_nax
        {
            return Ok(None);
        }
        if !(64..=65_536).contains(&rows) || !(2..=8).contains(&out_shape.len()) {
            return Ok(None);
        }
        if *out_shape.last().unwrap_or(&0) != self.out_features {
            return Ok(None);
        }
        if lora_h.dtype()? != DType::BFloat16 || lora_up.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let Ok(orig_m) = i32::try_from(rows) else {
            return Ok(None);
        };
        let Ok(out_ndim) = i32::try_from(out_shape.len()) else {
            return Ok(None);
        };
        let mut out_shape_i32 = Vec::with_capacity(out_shape.len());
        for &dim in out_shape {
            let Ok(d) = i32::try_from(dim) else {
                return Ok(None);
            };
            out_shape_i32.push(d);
        }
        let (epilogue, bias_ptr) = match &self.bias {
            Some(b) => (if gelu_approx { 5 } else { 4 }, b.as_raw_ptr().cast_const()),
            None => (if gelu_approx { 5 } else { 0 }, std::ptr::null()),
        };
        // SAFETY: all non-null pointers are live `MxArray` handles and `out_shape_i32` has
        // length `out_ndim`. C++ validates all contracts and returns null on decline.
        let raw = unsafe {
            sys::mlx_qwen4_tiled64_q8_prefill_int8_lora(
                xq.as_raw_ptr().cast_const(),
                x_sa.as_raw_ptr().cast_const(),
                self.plane0.as_raw_ptr().cast_const(),
                self.meta.as_raw_ptr().cast_const(),
                bias_ptr,
                lora_h.as_raw_ptr().cast_const(),
                lora_up.as_raw_ptr().cast_const(),
                orig_m,
                out_ndim,
                out_shape_i32.as_ptr(),
                epilogue,
            )
        };
        if raw.is_null() {
            return Ok(None);
        }
        MxArray::from_handle(raw, "splash_tiled64_q8_prefill_int8_lora").map(Some)
    }

    /// Forward pass consuming pre-quantized INT8 activation `(xq, x_sa)` with fused optional
    /// BF16 LoRA Up + optional 1D bias + tanh-GELU + Splash Tiled64 INT8 `(xq, x_sa)` emission
    /// for a downstream `SplashTiled64Q8Linear` (e.g. `fc1 -> fc2`).
    ///
    /// When `emit_bf16 == false`, skips allocating/writing the BF16 intermediate tensor
    /// (`Ok(Some((None, xq, x_sa)))`). Returns `Ok(None)` when off-contract or declined.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prequantized_gelu_i8out(
        &self,
        xq: &MxArray,
        x_sa: &MxArray,
        rows: i64,
        out_shape: &[i64],
        lora: Option<(&MxArray, &MxArray)>,
        emit_bf16: bool,
    ) -> Result<Option<(Option<MxArray>, MxArray, MxArray)>> {
        use crate::array::DType;
        let _ = crate::models::qwen4_exp::precision::Plan::current();
        if !qwen_image_q8_int8_act_enabled()
            || crate::accelerator::cuda_ops_available()
            || !crate::accelerator::metal_ops_available()
            || !crate::accelerator::caps().metal_nax
        {
            return Ok(None);
        }
        if !(64..=65_536).contains(&rows) {
            return Ok(None);
        }
        let Ok(orig_m) = i32::try_from(rows) else {
            return Ok(None);
        };
        let mut out_shape_i32 = Vec::new();
        let (out_ndim, out_shape_ptr) = if emit_bf16 {
            if !(2..=8).contains(&out_shape.len())
                || *out_shape.last().unwrap_or(&0) != self.out_features
            {
                return Ok(None);
            }
            let Ok(ndim) = i32::try_from(out_shape.len()) else {
                return Ok(None);
            };
            out_shape_i32.reserve(out_shape.len());
            for &dim in out_shape {
                let Ok(d) = i32::try_from(dim) else {
                    return Ok(None);
                };
                out_shape_i32.push(d);
            }
            (ndim, out_shape_i32.as_ptr())
        } else {
            (0i32, std::ptr::null())
        };
        let (lora_h_ptr, lora_up_ptr) = match lora {
            Some((lh, lup)) => {
                if lh.dtype()? != DType::BFloat16 || lup.dtype()? != DType::BFloat16 {
                    return Ok(None);
                }
                (lh.as_raw_ptr().cast_const(), lup.as_raw_ptr().cast_const())
            }
            None => (std::ptr::null(), std::ptr::null()),
        };
        let bias_ptr = self
            .bias
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_raw_ptr().cast_const());
        let mut out_y = std::ptr::null_mut();
        let mut out_xq = std::ptr::null_mut();
        let mut out_x_sa = std::ptr::null_mut();
        // SAFETY: all non-null inputs are live `MxArray` handles; out slots are writable.
        let ok = unsafe {
            sys::mlx_qwen4_tiled64_q8_prefill_int8_gelu_i8out(
                xq.as_raw_ptr().cast_const(),
                x_sa.as_raw_ptr().cast_const(),
                self.plane0.as_raw_ptr().cast_const(),
                self.meta.as_raw_ptr().cast_const(),
                bias_ptr,
                lora_h_ptr,
                lora_up_ptr,
                orig_m,
                out_ndim,
                out_shape_ptr,
                emit_bf16,
                if emit_bf16 {
                    &mut out_y
                } else {
                    std::ptr::null_mut()
                },
                &mut out_xq,
                &mut out_x_sa,
            )
        };
        if !ok || (emit_bf16 && out_y.is_null()) || out_xq.is_null() || out_x_sa.is_null() {
            if !out_y.is_null() {
                unsafe { sys::mlx_array_delete(out_y) };
            }
            if !out_xq.is_null() {
                unsafe { sys::mlx_array_delete(out_xq) };
            }
            if !out_x_sa.is_null() {
                unsafe { sys::mlx_array_delete(out_x_sa) };
            }
            return Ok(None);
        }
        if !emit_bf16 && !out_y.is_null() {
            unsafe { sys::mlx_array_delete(out_y) };
        }
        let y_res = if emit_bf16 {
            Some(MxArray::from_handle(
                out_y,
                "splash_tiled64_q8_gelu_i8out:y",
            ))
        } else {
            None
        };
        let xq_res = MxArray::from_handle(out_xq, "splash_tiled64_q8_gelu_i8out:xq");
        let x_sa_res = MxArray::from_handle(out_x_sa, "splash_tiled64_q8_gelu_i8out:x_sa");
        let y = match y_res {
            Some(r) => Some(r?),
            None => None,
        };
        Ok(Some((y, xq_res?, x_sa_res?)))
    }

    /// Forward pass with fused SwiGLU epilogue: `silu(gate) * (x @ W^T)`.
    ///
    /// Dispatches `mlx_qwen4_tiled64_q8_linear_ex` with `epilogue = 2` (`QWEN4_TILED64_EP_SWIGLU`)
    /// on BF16 bias-free weights (chunking batches `> 65_536` rows), and falls back to
    /// `silu(gate) * self.forward(x)` for non-BF16 dtypes or biased projections.
    pub fn forward_swiglu(&self, x: &MxArray, gate: &MxArray) -> Result<MxArray> {
        use crate::array::DType;
        const MAX_SPLASH_Q8_ROWS: i64 = 65_536;

        let _ = crate::models::qwen4_exp::precision::Plan::current();
        let orig_dtype = x.dtype()?;
        let x_shape = x.shape()?;
        let x_ndim = x_shape.len();
        if x_ndim == 0 || x_shape[x_ndim - 1] != self.in_features {
            return Err(Error::from_reason(format!(
                "SplashTiled64Q8Linear::forward_swiglu: expected trailing dim {}, got {:?}",
                self.in_features,
                x_shape.as_ref(),
            )));
        }

        let mut out_shape: Vec<i64> = x_shape.to_vec();
        out_shape[x_ndim - 1] = self.out_features;
        let gate_shape = gate.shape()?;
        if gate_shape.as_ref() != out_shape.as_slice() {
            return Err(Error::from_reason(format!(
                "SplashTiled64Q8Linear::forward_swiglu: gate shape {:?} does not match expected {:?}",
                gate_shape.as_ref(),
                out_shape,
            )));
        }

        let total_rows: i64 = x_shape[..x_ndim - 1].iter().copied().product();
        if total_rows == 0 {
            return MxArray::zeros(&out_shape, Some(orig_dtype));
        }

        if orig_dtype != DType::BFloat16 || gate.dtype()? != DType::BFloat16 || self.bias.is_some()
        {
            let up = self.forward(x)?;
            return Activations::silu(gate)?.mul(&up);
        }

        let allow_int8_act = qwen_image_q8_int8_act_enabled();
        let call_native = |input: &MxArray, gate_in: &MxArray| -> Result<MxArray> {
            // SAFETY: live `MxArray` handles; `epilogue = 2` consumes `gate_in` as `[M, N]` BF16 aux.
            let raw = unsafe {
                sys::mlx_qwen4_tiled64_q8_linear_ex(
                    input.as_raw_ptr(),
                    self.plane0.as_raw_ptr(),
                    self.meta.as_raw_ptr(),
                    gate_in.as_raw_ptr(),
                    2,
                    allow_int8_act,
                )
            };
            if raw.is_null() {
                return Err(Error::from_reason(format!(
                    "SplashTiled64Q8Linear::forward_swiglu failed (x shape={:?}, dtype={orig_dtype:?}, out={}, in={})",
                    input.shape()?.as_ref(),
                    self.out_features,
                    self.in_features,
                )));
            }
            MxArray::from_handle(raw, "splash_tiled64_q8_linear_ex_swiglu")
        };

        if total_rows > MAX_SPLASH_Q8_ROWS {
            let flat_x = x.reshape(&[total_rows, self.in_features])?;
            let flat_gate = gate.reshape(&[total_rows, self.out_features])?;
            let num_chunks = ((total_rows + MAX_SPLASH_Q8_ROWS - 1) / MAX_SPLASH_Q8_ROWS) as usize;
            let mut chunks = Vec::with_capacity(num_chunks);
            let mut start = 0i64;
            while start < total_rows {
                let end = (start + MAX_SPLASH_Q8_ROWS).min(total_rows);
                let x_slice = flat_x.slice_axis(0, start, end)?;
                let g_slice = flat_gate.slice_axis(0, start, end)?;
                chunks.push(call_native(&x_slice, &g_slice)?);
                start = end;
            }
            let refs: Vec<&MxArray> = chunks.iter().collect();
            MxArray::concatenate_many(refs, Some(0))?.reshape(&out_shape)
        } else if x_ndim == 1 {
            let x_2d = x.reshape(&[1, self.in_features])?;
            let g_2d = gate.reshape(&[1, self.out_features])?;
            call_native(&x_2d, &g_2d)?.reshape(&out_shape)
        } else {
            call_native(x, gate)
        }
    }

    /// Forward pass consuming pre-quantized INT8 activation `(x_q, x_sa)` with fused SwiGLU
    /// epilogue `silu(gate) * (x @ W^T)`. Returns `Ok(None)` if unsupported or declined.
    pub fn forward_prequantized_swiglu(
        &self,
        x_q: &MxArray,
        x_sa: &MxArray,
        gate: &MxArray,
        orig_m: i32,
        out_shape: &[i32],
    ) -> Result<Option<MxArray>> {
        use crate::array::DType;
        let _ = crate::models::qwen4_exp::precision::Plan::current();
        if self.bias.is_some()
            || !qwen_image_q8_int8_act_enabled()
            || orig_m <= 0
            || out_shape.len() < 2
            || gate.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        if i64::from(*out_shape.last().unwrap_or(&0)) != self.out_features {
            return Ok(None);
        }
        let mut leading: i64 = 1;
        for &d in &out_shape[..out_shape.len() - 1] {
            if d <= 0 {
                return Ok(None);
            }
            let Some(next) = leading.checked_mul(i64::from(d)) else {
                return Ok(None);
            };
            leading = next;
        }
        if leading != i64::from(orig_m) {
            return Ok(None);
        }
        let ffi_out_ndim = if out_shape.len() == 3 && out_shape[0] == 1 {
            3
        } else {
            2
        };
        // SAFETY: live `MxArray` handles; `epilogue = 2` uses `gate` as `[orig_m, N]` BF16 aux.
        let raw = unsafe {
            sys::mlx_qwen4_tiled64_q8_prefill_int8(
                x_q.as_raw_ptr(),
                x_sa.as_raw_ptr(),
                self.plane0.as_raw_ptr(),
                self.meta.as_raw_ptr(),
                gate.as_raw_ptr(),
                orig_m,
                2,
                ffi_out_ndim,
            )
        };
        if raw.is_null() {
            return Ok(None);
        }
        let mut out = MxArray::from_handle(raw, "splash_tiled64_q8_prefill_int8_swiglu")?;
        if out_shape.len() != ffi_out_ndim as usize || (out_shape.len() == 3 && out_shape[0] != 1) {
            let target_shape: Vec<i64> = out_shape.iter().map(|&d| i64::from(d)).collect();
            out = out.reshape(&target_shape)?;
        }
        Ok(Some(out))
    }

    /// Forward pass consuming pre-quantized INT8 activation `(x_q, x_sa)` with fused SwiGLU
    /// (`silu(gate) * (x @ W^T)`) and direct Splash Tiled64 INT8 `(out_xq, out_x_sa)` emission
    /// (`emit_bf16 = false`), skipping the intermediate BF16 tensor for downstream `w2`.
    /// Returns `Ok(None)` when off-contract or declined.
    pub fn forward_prequantized_swiglu_i8out(
        &self,
        x_q: &MxArray,
        x_sa: &MxArray,
        gate: &MxArray,
        orig_m: i32,
        out_shape: &[i32],
    ) -> Result<Option<(MxArray, MxArray)>> {
        use crate::array::DType;
        let _ = crate::models::qwen4_exp::precision::Plan::current();
        if self.bias.is_some()
            || !qwen_image_q8_int8_act_enabled()
            || crate::accelerator::cuda_ops_available()
            || !crate::accelerator::metal_ops_available()
            || !crate::accelerator::caps().metal_nax
        {
            return Ok(None);
        }
        if !(64..=65_536).contains(&orig_m) || gate.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        if !out_shape.is_empty() {
            if out_shape.len() < 2
                || i64::from(*out_shape.last().unwrap_or(&0)) != self.out_features
            {
                return Ok(None);
            }
            let mut leading: i64 = 1;
            for &d in &out_shape[..out_shape.len() - 1] {
                if d <= 0 {
                    return Ok(None);
                }
                let Some(next) = leading.checked_mul(i64::from(d)) else {
                    return Ok(None);
                };
                leading = next;
            }
            if leading != i64::from(orig_m) {
                return Ok(None);
            }
        }
        let mut out_xq = std::ptr::null_mut();
        let mut out_x_sa = std::ptr::null_mut();
        let (out_ndim, out_shape_ptr) = if out_shape.is_empty() {
            (0i32, std::ptr::null())
        } else {
            (out_shape.len() as i32, out_shape.as_ptr())
        };
        // SAFETY: live `MxArray` handles; `emit_bf16 = false` with null `out_y` and writable i8 out slots.
        let ok = unsafe {
            sys::mlx_qwen4_tiled64_q8_prefill_int8_swiglu_i8out(
                x_q.as_raw_ptr().cast_const(),
                x_sa.as_raw_ptr().cast_const(),
                self.plane0.as_raw_ptr().cast_const(),
                self.meta.as_raw_ptr().cast_const(),
                gate.as_raw_ptr().cast_const(),
                orig_m,
                out_ndim,
                out_shape_ptr,
                false,
                std::ptr::null_mut(),
                &mut out_xq,
                &mut out_x_sa,
            )
        };
        if !ok || out_xq.is_null() || out_x_sa.is_null() {
            if !out_xq.is_null() {
                unsafe { sys::mlx_array_delete(out_xq) };
            }
            if !out_x_sa.is_null() {
                unsafe { sys::mlx_array_delete(out_x_sa) };
            }
            return Ok(None);
        }
        let xq_res = MxArray::from_handle(out_xq, "splash_tiled64_q8_swiglu_i8out:xq");
        let x_sa_res = MxArray::from_handle(out_x_sa, "splash_tiled64_q8_swiglu_i8out:x_sa");
        Ok(Some((xq_res?, x_sa_res?)))
    }
}

/// A linear projection that can be either standard, quantized, or Metal NAX Splash Tiled64 Q8.
///
/// Shared between attention, GatedDeltaNet, SparseMoeBlock, and Qwen-Image DiT.
pub enum LinearProj {
    Standard(Linear),
    Quantized(QuantizedLinear),
    SplashTiled64Q8(SplashTiled64Q8Linear),
}

impl LinearProj {
    /// Whether this projection uses Metal 4 NAX Splash Tiled64 Q8 weights.
    #[inline]
    pub fn is_splash_tiled64_q8(&self) -> bool {
        matches!(self, Self::SplashTiled64Q8(_))
    }

    /// Borrow the underlying [`SplashTiled64Q8Linear`] if this projection uses Splash Tiled64 Q8.
    #[inline]
    pub fn as_splash_tiled64_q8(&self) -> Option<&SplashTiled64Q8Linear> {
        match self {
            Self::SplashTiled64Q8(l) => Some(l),
            _ => None,
        }
    }

    /// Borrow the underlying [`QuantizedLinear`] if this projection is quantized.
    #[inline]
    pub fn as_quantized(&self) -> Option<&QuantizedLinear> {
        match self {
            Self::Quantized(l) => Some(l),
            _ => None,
        }
    }
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn supports_prepared_sg8(&self) -> bool {
        matches!(self, Self::Quantized(q) if q.supports_prepared_sg8())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn supports_prepared_sg8(&self) -> bool {
        matches!(self, Self::Quantized(q) if q.supports_prepared_sg8())
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn supports_int8_prefill(&self) -> bool {
        self.supports_int8_prefill_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn supports_int8_prefill(&self) -> bool {
        self.supports_int8_prefill_inner()
    }

    fn supports_int8_prefill_inner(&self) -> bool {
        matches!(self, Self::Quantized(q) if q.supports_int8_prefill())
    }

    /// Whether this projection runs the Apple10+ Metal 4 8-SG `matrix_nax`
    /// decode kernels (returns `false` on CUDA and non-Apple10 devices).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn supports_metal_matrix_nax(&self) -> bool {
        self.supports_metal_matrix_nax_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn supports_metal_matrix_nax(&self) -> bool {
        self.supports_metal_matrix_nax_inner()
    }

    fn supports_metal_matrix_nax_inner(&self) -> bool {
        matches!(self, Self::Quantized(q) if q.supports_metal_matrix_nax())
    }

    /// Fused single-dispatch dual-quant 8-SG `matrix_nax` projection computing
    /// `concat(a(x), b(x), axis=-1)` for `1 <= M <= 32` BF16 activations on
    /// Apple10+ Metal 4 for supported Tiled64 pairs (`(q5k, iq3s)`, `(q5k, q4k)`,
    /// `(q4k, iq3s)`, `(q6k, iq3s)`). Returns `Ok(None)` when off-contract or
    /// unsupported so callers fall back cleanly.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn dual_matrix_forward(
        x: &MxArray,
        a: &LinearProj,
        b: &LinearProj,
    ) -> Result<Option<MxArray>> {
        Self::dual_matrix_forward_inner(x, a, b)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn dual_matrix_forward(
        x: &MxArray,
        a: &LinearProj,
        b: &LinearProj,
    ) -> Result<Option<MxArray>> {
        Self::dual_matrix_forward_inner(x, a, b)
    }

    fn dual_matrix_forward_inner(
        x: &MxArray,
        a: &LinearProj,
        b: &LinearProj,
    ) -> Result<Option<MxArray>> {
        match (a, b) {
            (Self::Quantized(qa), Self::Quantized(qb)) => {
                QuantizedLinear::dual_matrix_forward(x, qa, qb)
            }
            _ => Ok(None),
        }
    }

    /// Forward using pre-quantized INT8 activation when supported, else `self.forward(x)`.
    pub(crate) fn forward_int8_prefill_or(
        &self,
        x: &MxArray,
        pre: Option<&PreparedInt8Prefill>,
    ) -> Result<MxArray> {
        if let (Self::Quantized(q), Some(pre)) = (self, pre)
            && let Some(y) = q.forward_int8_prefill(pre)?
        {
            return Ok(y);
        }
        self.forward(x)
    }

    /// Mixer output projection that quantizes `x` to INT8 when `int8_act` is
    /// enabled and fuses `MixerResidual::Store` into the INT8 GEMM store.
    pub(crate) fn forward_mixer_output_int8_prefill(
        &self,
        x: &MxArray,
        residual: Option<MixerResidual<'_>>,
        int8_act: bool,
    ) -> Result<MxArray> {
        if int8_act
            && let Self::Quantized(q) = self
            && q.supports_int8_prefill()
            && let Some(pre) = PreparedInt8Prefill::try_new(x)?
        {
            match residual {
                None => {
                    if let Some(y) = q.forward_int8_prefill(&pre)? {
                        return Ok(y);
                    }
                }
                Some(MixerResidual::Store(res)) => {
                    if let Some(hidden) =
                        q.try_store_epilogue_int8_prefill(&pre, res, StoreEpilogue::Residual)?
                    {
                        return Ok(hidden);
                    }
                    if let Some(delta) = q.forward_int8_prefill(&pre)? {
                        return res.add(&delta);
                    }
                }
                Some(MixerResidual::Verify(res)) => {
                    if let Some(delta) = q.forward_int8_prefill(&pre)? {
                        return res.add(&delta);
                    }
                }
            }
        }
        self.forward_mixer_output(x, None, residual)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_prepared_sg8(
        &self,
        x: &MxArray,
        prepared: Option<&PreparedSg8>,
    ) -> Result<MxArray> {
        self.forward_prepared_sg8_inner(x, prepared)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_prepared_sg8(
        &self,
        x: &MxArray,
        prepared: Option<&PreparedSg8>,
    ) -> Result<MxArray> {
        self.forward_prepared_sg8_inner(x, prepared)
    }

    fn forward_prepared_sg8_inner(
        &self,
        x: &MxArray,
        prepared: Option<&PreparedSg8>,
    ) -> Result<MxArray> {
        if let (Self::Quantized(q), Some(prepared)) = (self, prepared)
            && q.supports_prepared_sg8()
            && let Some(biases) = q.biases.as_ref()
        {
            let mut output = std::ptr::null_mut();
            let status = unsafe {
                mlx_sys::mlx_kquant_sg8_prepared(
                    x.as_raw_ptr(),
                    q.weight.as_raw_ptr(),
                    q.scales.as_raw_ptr(),
                    biases.as_raw_ptr(),
                    prepared.packed.as_raw_ptr(),
                    prepared.sums.as_raw_ptr(),
                    &mut output,
                )
            };
            match status {
                1 => return MxArray::from_handle(output, "prepared_sg8"),
                0 => {}
                _ => return Err(Error::from_reason("Prepared SG8 construction failed")),
            }
        }
        self.forward(x)
    }

    /// A target mixer output. With a residual this always returns complete
    /// hidden state. The caller must normalize this result without adding the
    /// residual again.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_mixer_output(
        &self,
        x: &MxArray,
        prepared: Option<&PreparedSg8>,
        residual: Option<MixerResidual<'_>>,
    ) -> Result<MxArray> {
        self.forward_mixer_output_inner(x, prepared, residual)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_mixer_output(
        &self,
        x: &MxArray,
        prepared: Option<&PreparedSg8>,
        residual: Option<MixerResidual<'_>>,
    ) -> Result<MxArray> {
        self.forward_mixer_output_inner(x, prepared, residual)
    }

    fn forward_mixer_output_inner(
        &self,
        x: &MxArray,
        prepared: Option<&PreparedSg8>,
        residual: Option<MixerResidual<'_>>,
    ) -> Result<MxArray> {
        let residual = match residual {
            None => return self.forward_prepared_sg8(x, prepared),
            Some(MixerResidual::Store(residual)) => {
                // Prepared operands select their own kernel.
                if !(prepared.is_some() && self.supports_prepared_sg8())
                    && let Self::Quantized(q) = self
                    && let Some(hidden) =
                        q.try_store_epilogue(x, residual, StoreEpilogue::Residual)?
                {
                    return Ok(hidden);
                }
                residual
            }
            Some(MixerResidual::Verify(residual)) => {
                // Prepared operands select their own kernel.
                if !(prepared.is_some() && self.supports_prepared_sg8())
                    && let Self::Quantized(q) = self
                    && let Some(hidden) = q.forward_verify_residual(x, residual)?
                {
                    return Ok(hidden);
                }
                residual
            }
        };
        let delta = self.forward_prepared_sg8(x, prepared)?;
        residual.add(&delta)
    }

    /// Whether a DFlash2 verify's `rows` rows reach this projection's planes
    /// `_r` kernel ([`MixerResidual::Verify`]).
    pub(crate) fn verify_residual_route(&self, rows: i64) -> bool {
        matches!(self, LinearProj::Quantized(q)
            if q.verify_planes(rows, crate::utils::gguf_planes::Kernel::Residual).is_some())
    }

    /// Whether a verify wave of `lanes` lanes reaches this projection's
    /// planes `_r` kernel ([`Self::forward_verify_lanes_mixer`]); one lane
    /// as [`Self::verify_residual_route`].
    pub(crate) fn verify_lanes_residual_route(&self, lanes: i64) -> bool {
        let tile = i64::from(crate::utils::gguf_planes::TILE_ROWS);
        match lanes {
            1 => self.verify_residual_route(tile),
            2..=4 => matches!(self, LinearProj::Quantized(q)
                if q.verify_planes(WaveRows::of_lanes(lanes).rows(),
                    crate::utils::gguf_planes::Kernel::Residual).is_some()),
            _ => false,
        }
    }

    /// A verify wave's mixer output with its residual, `x` `[lanes, 8, K]`
    /// and `residual` `[lanes, 8, N]`: one planes `_r` call over the lanes,
    /// else `residual + forward_lanes(x)`; one lane as
    /// [`MixerResidual::Verify`]. Always the whole hidden state.
    pub(crate) fn forward_verify_lanes_mixer(
        &self,
        x: &MxArray,
        residual: &MxArray,
    ) -> Result<MxArray> {
        if x.shape_at(0)? == 1 {
            return self.forward_mixer_output(x, None, Some(MixerResidual::Verify(residual)));
        }
        if let LinearProj::Quantized(q) = self
            && let Some(hidden) = q.forward_verify_lanes_residual(x, residual)?
        {
            return Ok(hidden);
        }
        residual.add(&self.forward_lanes(x)?)
    }

    /// Whether `rows` rows of `k` inputs take the store-epilogue GEMM.
    pub(crate) fn store_epilogue_route(&self, rows: i64, k: i64) -> Result<bool> {
        match self {
            LinearProj::Quantized(q) => q.store_epilogue_route(rows, k),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => Ok(false),
        }
    }

    /// Route a standard BF16 LM-head projection through Metal's 2-MMA hi+lo NAX
    /// kernel (`mlx_hy4_bf16_lm_head`) when `6 <= M <= 32`, `K % 32 == 0`, and
    /// `V >= 256`, computing Float32 logits in one batched dispatch. Callers
    /// that must match `Linear::forward` BF16 rounding cast BF16 inputs' outputs
    /// back to BFloat16; `forward_logits_keep_f32` keeps Float32 directly.
    #[cfg(target_os = "macos")]
    fn try_bf16_lm_head_nax(lin: &Linear, x: &MxArray) -> Result<Option<MxArray>> {
        use crate::array::DType;
        if lin.get_bias().is_some()
            || !unsafe { sys::mlx_metal_is_available() && sys::mlx_metal_is_nax_available() }
        {
            return Ok(None);
        }
        let w = lin.get_weight();
        if w.ndim()? != 2 || w.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let x_shape = x.shape()?;
        if x_shape.len() < 2 {
            return Ok(None);
        }
        let Some(&k) = x_shape.last() else {
            return Ok(None);
        };
        let v = w.shape_at(0)?;
        if w.shape_at(1)? != k || k <= 0 || k % 32 != 0 || v < 256 {
            return Ok(None);
        }
        let mut m = 1i64;
        for &dim in &x_shape[..x_shape.len() - 1] {
            let Some(next) = m.checked_mul(dim) else {
                return Ok(None);
            };
            m = next;
        }
        if !(6..=32).contains(&m) || m.saturating_mul(k) < 8 || v.saturating_mul(k) < 8 {
            return Ok(None);
        }
        let x2d = if x_shape.len() == 2 {
            x.clone()
        } else {
            x.reshape(&[m, k])?
        };
        let xf = if x2d.dtype()? == DType::Float32 {
            x2d
        } else {
            x2d.astype(DType::Float32)?
        };
        let ptr = unsafe { sys::mlx_hy4_bf16_lm_head(xf.as_raw_ptr(), w.as_raw_ptr()) };
        if ptr.is_null() {
            return Ok(None);
        }
        let out = MxArray::from_handle(ptr, "hy4_bf16_lm_head_nax")?;
        if x_shape.len() == 2 {
            Ok(Some(out))
        } else {
            let mut out_shape = x_shape.to_vec();
            if let Some(last) = out_shape.last_mut() {
                *last = v;
            }
            out.reshape(&out_shape).map(Some)
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn try_bf16_lm_head_nax(_lin: &Linear, _x: &MxArray) -> Result<Option<MxArray>> {
        Ok(None)
    }

    pub fn forward_logits(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Self::Quantized(q) => {
                if let Some(logits) = q.try_head_f32(x)? {
                    return Ok(logits);
                }
                if crate::accelerator::cuda_ops_available()
                    && q.is_q4k_uniform()
                    && let Some(logits) = q.try_q4k_head_f32(x)?
                {
                    return Ok(logits);
                }
                if let Some(logits) = q.try_cuda_nvfp4_lm_head_f32(x)? {
                    return Ok(logits);
                }
                q.forward(x)
            }
            Self::Standard(lin) => {
                if let Some(logits) = Self::try_bf16_lm_head_nax(lin, x)? {
                    if x.dtype()? == crate::array::DType::BFloat16 {
                        return logits.astype(crate::array::DType::BFloat16);
                    }
                    return Ok(logits);
                }
                lin.forward(x)
            }
            Self::SplashTiled64Q8(sq8) => sq8.forward(x),
        }
    }

    /// Logits projection that avoids casting an FP32 affine quantized_matmul
    /// output down to BF16 when the caller immediately consumes FP32 logits
    /// (e.g., for softcap / argmax). On Metal NAX, standard BF16 LM heads with
    /// `6 <= M <= 32`, `K % 32 == 0`, and `V >= 256` also route directly to
    /// Float32 via `mlx_hy4_bf16_lm_head`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_logits_keep_f32(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_logits_keep_f32_inner(x)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_logits_keep_f32(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_logits_keep_f32_inner(x)
    }

    fn forward_logits_keep_f32_inner(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Self::Quantized(q) => {
                if let Some(logits) = q.try_head_f32(x)? {
                    return Ok(logits);
                }
                if let Some(logits) = q.try_q4k_head_f32(x)? {
                    return Ok(logits);
                }
                if let Some(logits) = q.try_cuda_nvfp4_lm_head_f32(x)? {
                    return Ok(logits);
                }
                q.forward_keep_f32(x)
            }
            Self::Standard(lin) => {
                if let Some(logits) = Self::try_bf16_lm_head_nax(lin, x)? {
                    return Ok(logits);
                }
                lin.forward(x)
            }
            Self::SplashTiled64Q8(sq8) => sq8.forward(x),
        }
    }

    /// Fused 2-stage `q4k@t64` (general or uniform `q4ku`, `1 <= M <= 32`) GPU
    /// argmax with optional exact softcap (`softcap > 0.0`) returning `[M]`
    /// Int32 token IDs directly without materializing `[M, N]` logits in DRAM.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_q4k_head_argmax(&self, x: &MxArray, softcap: f32) -> Result<Option<MxArray>> {
        self.try_q4k_head_argmax_inner(x, softcap)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_q4k_head_argmax(&self, x: &MxArray, softcap: f32) -> Result<Option<MxArray>> {
        self.try_q4k_head_argmax_inner(x, softcap)
    }

    fn try_q4k_head_argmax_inner(&self, x: &MxArray, softcap: f32) -> Result<Option<MxArray>> {
        match self {
            Self::Quantized(q) => q.try_q4k_head_argmax(x, softcap),
            Self::Standard(_) | Self::SplashTiled64Q8(_) => Ok(None),
        }
    }

    /// Fused 2-stage `q4k@t64` (general or uniform `q4ku`, `1 <= M <= 32`)
    /// zero-DRAM softcap + optional suppressed-token mask + full-vocab
    /// `Dflash2RowsMass` + top-K (`1 <= top_k <= 64`) descending by value,
    /// returning `(top_ids [M, top_k] i32, top_vals [M, top_k] f32,
    /// masses [M, 3] u32)`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_q4k_head_topk64(
        &self,
        x: &MxArray,
        valid_vocab: usize,
        top_k: usize,
        softcap: f32,
        suppressed_token: Option<u32>,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        self.try_q4k_head_topk64_inner(x, valid_vocab, top_k, softcap, suppressed_token)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_q4k_head_topk64(
        &self,
        x: &MxArray,
        valid_vocab: usize,
        top_k: usize,
        softcap: f32,
        suppressed_token: Option<u32>,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        self.try_q4k_head_topk64_inner(x, valid_vocab, top_k, softcap, suppressed_token)
    }

    fn try_q4k_head_topk64_inner(
        &self,
        x: &MxArray,
        valid_vocab: usize,
        top_k: usize,
        softcap: f32,
        suppressed_token: Option<u32>,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        match self {
            Self::Quantized(q) => {
                q.try_q4k_head_topk64(x, valid_vocab, top_k, softcap, suppressed_token)
            }
            Self::Standard(_) | Self::SplashTiled64Q8(_) => Ok(None),
        }
    }

    /// Batched multi-lane LM-head logits projection for `[lanes, rows, K]`:
    /// quantized heads take the 16/32-row lane tier (`forward_lanes`), while
    /// standard BF16 heads take one batched Metal `mlx_hy4_bf16_lm_head` NAX
    /// dispatch when eligible, casting back to BFloat16 for BF16 inputs to
    /// preserve exact BF16 tie-breaking parity with `Linear::forward`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_logits_lanes(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_logits_lanes_inner(x)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_logits_lanes(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_logits_lanes_inner(x)
    }

    fn forward_logits_lanes_inner(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Self::Quantized(q) => q.forward_lanes(x),
            Self::Standard(lin) => {
                if let Some(logits) = Self::try_bf16_lm_head_nax(lin, x)? {
                    if x.dtype()? == crate::array::DType::BFloat16 {
                        return logits.astype(crate::array::DType::BFloat16);
                    }
                    return Ok(logits);
                }
                forward_per_lane(x, |lane| lin.forward(lane))
            }
            Self::SplashTiled64Q8(sq8) => forward_per_lane(x, |lane| sq8.forward(lane)),
        }
    }

    /// Compact exact symmetric GGUF Q8_0 (`bits=8, group_size=32`, native Float16 `scales`,
    /// `biases == -128 * scales`) by dropping `biases` completely and keeping native Float16
    /// `scales` (4x smaller sidecar DRAM & resident RAM!). Falls back to
    /// [`QuantizedLinear::promote_affine_sidecars_to_f32`] for any non-symmetric affine projection.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_compact_symmetric_q8_or_promote_f32(
        &mut self,
        compute_dtype: crate::array::DType,
    ) -> Result<bool> {
        self.try_compact_symmetric_q8_or_promote_f32_inner(compute_dtype)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_compact_symmetric_q8_or_promote_f32(
        &mut self,
        compute_dtype: crate::array::DType,
    ) -> Result<bool> {
        self.try_compact_symmetric_q8_or_promote_f32_inner(compute_dtype)
    }

    fn try_compact_symmetric_q8_or_promote_f32_inner(
        &mut self,
        compute_dtype: crate::array::DType,
    ) -> Result<bool> {
        if let Self::Quantized(q) = self {
            if q.try_compact_symmetric_q8_f16()? {
                return Ok(true);
            }
            q.promote_affine_sidecars_to_f32(compute_dtype)?;
        }
        Ok(false)
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            LinearProj::Standard(l) => l.forward(x),
            LinearProj::Quantized(l) => l.forward(x),
            LinearProj::SplashTiled64Q8(l) => l.forward(x),
        }
    }

    /// Expected output dtype of [`Self::forward`] for `activation_dtype`
    /// without materializing or dequantizing weights.
    pub(crate) fn expected_output_dtype(
        &self,
        activation_dtype: crate::array::DType,
    ) -> Option<crate::array::DType> {
        match self {
            LinearProj::Standard(l) => l.expected_output_dtype(activation_dtype),
            LinearProj::Quantized(ql) => ql.expected_output_dtype(activation_dtype),
            LinearProj::SplashTiled64Q8(_) => Some(activation_dtype),
        }
    }

    /// Forward pass with fused tanh-GELU epilogue: `gelu_approx(self.forward(x))`.
    ///
    /// On Metal 4 NAX, fuses 1D bias + tanh-GELU directly into the GEMM store for both
    /// `SplashTiled64Q8` and supported `Quantized` Tiled64 K-quant layers (`M >= 65`).
    pub fn forward_with_gelu_approx(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            LinearProj::Standard(l) => {
                let out = l.forward(x)?;
                apply_gelu_approx_metal_or_fallback(&out)
            }
            LinearProj::Quantized(l) => l.forward_with_gelu_approx(x),
            LinearProj::SplashTiled64Q8(l) => l.forward_with_gelu_approx(x),
        }
    }

    pub(crate) fn clear_cuda_dense_prefill(&self) {
        if let LinearProj::Quantized(projection) = self {
            projection.clear_cuda_dense_prefill();
        }
    }

    /// `x` `[lanes, rows, K]`: each lane's rows get the bits `forward` gives
    /// them alone. A plain Tiled64 K-quant takes one 16/32-row tier call for
    /// 2-4 lanes of 8 rows; every other projection runs once per lane.
    pub fn forward_lanes(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            LinearProj::Quantized(q) => q.forward_lanes(x),
            _ => forward_per_lane(x, |lane| self.forward(lane)),
        }
    }

    /// Whether [`Self::forward_lanes`] of `k`-wide bf16 lanes takes the lane
    /// tier on this device.
    pub fn lane_tier_holds(&self, k: i64) -> Result<bool> {
        match self {
            LinearProj::Quantized(q) => q.lane_tier_holds(k),
            _ => Ok(false),
        }
    }

    pub fn set_weight(&mut self, w: &MxArray, name: &str) -> Result<()> {
        match self {
            LinearProj::Standard(l) => l.set_weight(w),
            LinearProj::Quantized(_) | LinearProj::SplashTiled64Q8(_) => Err(Error::from_reason(
                format!("Cannot set weight on quantized {}", name),
            )),
        }
    }

    pub fn set_bias(&mut self, b: Option<&MxArray>, name: &str) -> Result<()> {
        match self {
            LinearProj::Standard(l) => l.set_bias(b),
            LinearProj::Quantized(_) | LinearProj::SplashTiled64Q8(_) => Err(Error::from_reason(
                format!("Cannot set bias on quantized {}", name),
            )),
        }
    }

    pub fn set_quantized(&mut self, ql: QuantizedLinear) {
        *self = LinearProj::Quantized(ql);
    }

    pub fn get_weight(&self) -> MxArray {
        match self {
            LinearProj::Standard(l) => l.get_weight(),
            LinearProj::Quantized(ql) => ql.get_weight().clone(),
            LinearProj::SplashTiled64Q8(sq8) => sq8.plane0.clone(),
        }
    }

    pub(crate) fn as_quantized_mut(&mut self) -> Option<&mut QuantizedLinear> {
        match self {
            LinearProj::Quantized(ql) => Some(ql),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
        }
    }

    pub(crate) fn collect_cuda_device_arrays<'a>(&'a mut self, out: &mut Vec<&'a mut MxArray>) {
        match self {
            LinearProj::Standard(l) => l.collect_cuda_device_arrays(out),
            LinearProj::Quantized(ql) => ql.collect_cuda_device_arrays(out),
            LinearProj::SplashTiled64Q8(_) => {}
        }
    }

    pub(crate) fn refresh_after_cuda_promote(&mut self) -> Result<()> {
        match self {
            LinearProj::Standard(l) => l.refresh_after_cuda_promote(),
            LinearProj::Quantized(ql) => {
                ql.refresh_after_cuda_promote();
                Ok(())
            }
            LinearProj::SplashTiled64Q8(_) => Ok(()),
        }
    }

    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        match self {
            LinearProj::Standard(l) => l.ensure_cuda_device(),
            LinearProj::Quantized(ql) => ql.ensure_cuda_device(),
            LinearProj::SplashTiled64Q8(_) => Ok(0),
        }
    }

    /// Dense `[out, in]` weight regardless of backend. Callers that treat the
    /// projection as a weight matrix (the CLEF joint head's output-embedding
    /// gather) must use this over `get_weight`, which returns packed storage
    /// for a quantized projection.
    pub fn dequantized_weight(&self) -> Result<MxArray> {
        match self {
            LinearProj::Standard(l) => Ok(l.get_weight()),
            LinearProj::Quantized(ql) => ql.dequantized_weight(),
            LinearProj::SplashTiled64Q8(sq8) => sq8.dequantized_weight(),
        }
    }

    /// Dense `[row_ids.len(), in]` rows of the dequantized weight WITHOUT
    /// materializing the whole `[out, in]` table — see
    /// [`QuantizedLinear::take_dequantized_rows`]. The CLEF joint head reads
    /// only option-token embedding rows of lm_head, so on a packed checkpoint
    /// this is the difference between gathering a few hundred rows and a
    /// ~2 GiB per-request dequantize.
    pub fn take_dequantized_rows(&self, row_ids: &[u32]) -> Result<MxArray> {
        match self {
            LinearProj::Standard(l) => l
                .get_weight()
                .take(&MxArray::from_uint32(row_ids, &[row_ids.len() as i64])?, 0),
            LinearProj::Quantized(ql) => ql.take_dequantized_rows(row_ids),
            LinearProj::SplashTiled64Q8(sq8) => sq8
                .dequantized_weight()?
                .take(&MxArray::from_uint32(row_ids, &[row_ids.len() as i64])?, 0),
        }
    }

    /// Whether this projection holds a quantized backend.
    ///
    /// Used by the dense/bf16-only `save_model_sync` MTP path to refuse
    /// emitting a quantized projection's stale dense `weight` as if it were
    /// a valid bf16 tensor (see `Qwen3_5MTPModule::has_quantized_weights`).
    pub fn is_quantized(&self) -> bool {
        matches!(
            self,
            LinearProj::Quantized(_) | LinearProj::SplashTiled64Q8(_)
        )
    }

    /// Whether any tensor backing this projection is already settled in CUDA
    /// host-backed memory (`device < 0`), without evaluating lazy arrays.
    pub(crate) fn has_settled_cuda_host_storage(&self) -> bool {
        match self {
            LinearProj::Standard(l) => {
                l.get_weight().is_settled_cuda_host()
                    || l.get_bias().is_some_and(|b| b.is_settled_cuda_host())
            }
            LinearProj::Quantized(ql) => ql.has_settled_cuda_host_storage(),
            LinearProj::SplashTiled64Q8(_) => false,
        }
    }

    /// Row-merge two quantized projections into one `[N1 + N2, K]` packed
    /// linear (see [`QuantizedLinear::concat_rows`]). `Ok(None)` when either
    /// side is dense or the packed formats are incompatible — the caller then
    /// keeps the two separate matmuls.
    pub fn concat_rows(&self, other: &LinearProj) -> Result<Option<LinearProj>> {
        match (self, other) {
            (LinearProj::Quantized(a), LinearProj::Quantized(b)) => {
                Ok(a.concat_rows(b)?.map(LinearProj::Quantized))
            }
            _ => Ok(None),
        }
    }

    /// Deferred variant of [`Self::concat_rows`] that pushes newly created
    /// lazy arrays onto `pending_eval` instead of evaluating them immediately.
    pub fn concat_rows_deferred(
        &self,
        other: &LinearProj,
        pending_eval: &mut Vec<MxArray>,
    ) -> Result<Option<LinearProj>> {
        match (self, other) {
            (LinearProj::Quantized(a), LinearProj::Quantized(b)) => Ok(a
                .concat_rows_deferred(b, pending_eval)?
                .map(LinearProj::Quantized)),
            _ => Ok(None),
        }
    }

    /// Deferred N-way row-merge of two or more quantized projections in a
    /// single axis-0 `concatenate_many` per field (e.g. Q+K+V without an
    /// intermediate Q+K buffer), pushing the resulting arrays onto
    /// `pending_eval` for one batched GPU evaluation.
    pub fn concat_rows_slice(
        layers: &[&LinearProj],
        pending_eval: &mut Vec<MxArray>,
    ) -> Result<Option<LinearProj>> {
        if layers.len() < 2 {
            return Ok(None);
        }
        let mut qls = Vec::with_capacity(layers.len());
        for layer in layers {
            match layer {
                LinearProj::Quantized(ql) => qls.push(ql),
                LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => return Ok(None),
            }
        }
        Ok(QuantizedLinear::concat_rows_slice(&qls, pending_eval)?.map(LinearProj::Quantized))
    }

    /// Row-slice view of a quantized projection — see
    /// [`QuantizedLinear::slice_rows`]. `Err` on a dense projection (dense
    /// callers have their own slicing) or a non-plain quantized projection.
    pub fn slice_rows(&self, start: i64, end: i64) -> Result<LinearProj> {
        match self {
            LinearProj::Quantized(ql) => Ok(LinearProj::Quantized(ql.slice_rows(start, end)?)),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => Err(Error::from_reason(
                "LinearProj::slice_rows requires a quantized projection",
            )),
        }
    }

    /// The calibration-tap config key of the underlying projection, if any.
    /// Used by merge finalization to re-attach a source projection's key onto
    /// its post-merge slice view (slice views are built with `amax_key: None`).
    pub(crate) fn amax_key(&self) -> Option<&str> {
        match self {
            LinearProj::Quantized(ql) => ql.amax_key(),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
        }
    }

    /// Re-attach a calibration-tap config key — see
    /// [`QuantizedLinear::with_amax_key`]. No-op on a dense projection.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn with_amax_key(self, amax_key: Option<String>) -> Self {
        match self {
            LinearProj::Quantized(ql) => LinearProj::Quantized(ql.with_amax_key(amax_key)),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => self,
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn with_amax_key(self, amax_key: Option<String>) -> Self {
        match self {
            LinearProj::Quantized(ql) => LinearProj::Quantized(ql.with_amax_key(amax_key)),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => self,
        }
    }

    /// Packed weight row count (output features) of the underlying linear.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn packed_out_features(&self) -> Result<i64> {
        match self {
            LinearProj::Standard(l) => Ok(l.get_weight().shape()?[0]),
            LinearProj::Quantized(ql) => Ok(ql.get_weight().shape()?[0]),
            LinearProj::SplashTiled64Q8(sq8) => Ok(sq8.out_features),
        }
    }

    /// Packed weight row count (output features) of the underlying linear.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn packed_out_features(&self) -> Result<i64> {
        match self {
            LinearProj::Standard(l) => Ok(l.get_weight().shape()?[0]),
            LinearProj::Quantized(ql) => Ok(ql.get_weight().shape()?[0]),
            LinearProj::SplashTiled64Q8(sq8) => Ok(sq8.out_features),
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_q_gate_block_layout(&self) -> bool {
        matches!(self, LinearProj::Quantized(ql) if ql.has_q_gate_block_layout())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_q_gate_block_layout(&self) -> bool {
        matches!(self, LinearProj::Quantized(ql) if ql.has_q_gate_block_layout())
    }

    /// Zero-pad the rows to whole 64-row tiles and tile — see
    /// [`QuantizedLinear::tile_kquant_layout_padded`]. `Ok(false)` on a dense
    /// projection or when the quantized one is not eligible.
    pub(crate) fn tile_kquant_layout_padded(&mut self) -> Result<bool> {
        match self {
            LinearProj::Quantized(ql) => ql.tile_kquant_layout_padded(),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => Ok(false),
        }
    }

    /// The per-tensor FP8 activation scale threaded onto the quantized backend
    /// at load time (`None` for a dense projection). Test-only read-back seam
    /// used to prove the loaders thread `PerLayerQuant::input_amax` onto the
    /// built `QuantizedLinear`.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn input_amax(&self) -> Option<f32> {
        match self {
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
            LinearProj::Quantized(ql) => ql.input_amax(),
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_hadamard(&self) -> bool {
        matches!(self, LinearProj::Quantized(ql) if ql.has_hadamard())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_hadamard(&self) -> bool {
        matches!(self, LinearProj::Quantized(ql) if ql.has_hadamard())
    }

    /// See [`QuantizedLinear::attach_planes`]; a dense projection takes none.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn attach_planes(
        &mut self,
        array: MxArray,
        tensor: crate::utils::gguf_planes::PlanesTensor,
    ) -> Result<()> {
        self.attach_planes_inner(array, tensor)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn attach_planes(
        &mut self,
        array: MxArray,
        tensor: crate::utils::gguf_planes::PlanesTensor,
    ) -> Result<()> {
        self.attach_planes_inner(array, tensor)
    }

    fn attach_planes_inner(
        &mut self,
        array: MxArray,
        tensor: crate::utils::gguf_planes::PlanesTensor,
    ) -> Result<()> {
        match self {
            LinearProj::Quantized(ql) => ql.attach_planes(array, tensor),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => {
                Err(Error::from_reason(format!(
                    "planes {} cannot attach to a non-QuantizedLinear projection",
                    tensor.key
                )))
            }
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn planes(&self) -> Option<&AttachedPlanes> {
        match self {
            LinearProj::Quantized(ql) => ql.planes(),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn planes(&self) -> Option<&AttachedPlanes> {
        match self {
            LinearProj::Quantized(ql) => ql.planes(),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn detach_planes(&mut self) -> Option<Box<AttachedPlanes>> {
        match self {
            LinearProj::Quantized(ql) => ql.detach_planes(),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn detach_planes(&mut self) -> Option<Box<AttachedPlanes>> {
        match self {
            LinearProj::Quantized(ql) => ql.detach_planes(),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
        }
    }
}

/// An MLP that can be either standard or quantized.
///
/// Shared between decoder_layer and sparse_moe.
#[allow(clippy::large_enum_variant)]
pub enum MLPVariant {
    Standard(MLP),
    Quantized {
        gate_proj: QuantizedLinear,
        up_proj: QuantizedLinear,
        down_proj: QuantizedLinear,
        /// Row-merged gate|up projection (`[gate_N + up_N, K]` packed) and
        /// its `gate_N` split point, installed by `finalize_gate_up` when the
        /// two packed formats are mergeable. `gate_proj`/`up_proj` then hold
        /// zero-copy row-slice views so getters stay correct and the merged
        /// buffer is the only resident copy. `None` falls back to the two
        /// original matmuls. Boxed to keep the enum small.
        gate_up: Option<Box<(QuantizedLinear, i64)>>,
    },
}

impl MLPVariant {
    /// Fused Apple10+ 8-SG `matrix_nax` `UpWithGate` decode/small-batch SwiGLU
    /// path for uniform `q4ku@t64` (`M >= 1`), non-uniform `q4k@t64`
    /// (`M = 1..=32`), and `iq3s@t64` (`M = 1..=32`): applies
    /// `up_proj.try_store_epilogue(x, gate, Swiglu)` with an already-computed
    /// `gate`, eliminating the `[M, I]` `up` intermediate and separate SwiGLU
    /// dispatch while preserving 0-ULP BF16 parity.
    fn matrix_nax_swiglu_with_gate(
        x: &MxArray,
        gate: &MxArray,
        up_proj: &QuantizedLinear,
    ) -> Result<Option<MxArray>> {
        if !up_proj.supports_matrix_nax_swiglu()
            || x.dtype()? != crate::array::DType::BFloat16
            || gate.dtype()? != crate::array::DType::BFloat16
        {
            return Ok(None);
        }
        let ndim = x.ndim()?;
        if ndim == 0 {
            return Ok(None);
        }
        let k = x.shape_at(ndim - 1)?;
        if k <= 0 {
            return Ok(None);
        }
        let rows = x.size()? as i64 / k;
        if rows < 1
            || (!up_proj.q4k_uniform && rows > 32)
            || !up_proj.swiglu_store_epilogue_route(rows, k)?
        {
            return Ok(None);
        }
        up_proj.try_store_epilogue(x, gate, StoreEpilogue::Swiglu)
    }

    /// Fused Apple10+ 8-SG `matrix_nax` `UpWithGate` decode/small-batch SwiGLU
    /// path for unmerged `(gate_proj, up_proj)`: computes `gate = gate_proj(x)`
    /// followed by `up_proj.try_store_epilogue(x, &gate, Swiglu)`.
    fn matrix_nax_swiglu_store(
        x: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
    ) -> Result<Option<MxArray>> {
        if !up_proj.supports_matrix_nax_swiglu() || x.dtype()? != crate::array::DType::BFloat16 {
            return Ok(None);
        }
        let ndim = x.ndim()?;
        if ndim == 0 {
            return Ok(None);
        }
        let k = x.shape_at(ndim - 1)?;
        if k <= 0 {
            return Ok(None);
        }
        let rows = x.size()? as i64 / k;
        if rows < 1
            || (!up_proj.q4k_uniform && rows > 32)
            || !up_proj.swiglu_store_epilogue_route(rows, k)?
        {
            return Ok(None);
        }
        let gate = gate_proj.forward(x)?;
        if gate.dtype()? != crate::array::DType::BFloat16 {
            return Ok(None);
        }
        up_proj.try_store_epilogue(x, &gate, StoreEpilogue::Swiglu)
    }

    /// CUDA fused `gate_up` K-quant (`q4k@t64` / `q4ku@t64`) SwiGLU matmul:
    /// computes `silu(gate) * up` directly into `[..., split]` BF16,
    /// eliminating the `[..., 2 * split]` stacked intermediate buffer and
    /// separate `swiglu_from_stacked` launch. Returns `Ok(None)` on non-CUDA or
    /// off-contract shapes/modes for clean fallback to `gate_up.forward` +
    /// `Activations::swiglu_from_stacked`.
    fn cuda_kquant_swiglu_stacked(
        x: &MxArray,
        merged: &QuantizedLinear,
        split: i64,
    ) -> Result<Option<MxArray>> {
        use crate::array::DType;
        if !crate::accelerator::cuda_ops_available() || x.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let (base, tiled) = crate::models::quant_dispatch::split_kquant_layout(&merged.mode);
        if !matches!(base, "q4k" | "q4ku")
            || !tiled
            || merged.bias.is_some()
            || merged.has_any_outer_scale()
            || merged.hadamard.is_some()
            || merged.input_amax.is_some()
            || merged.fp8_dequant_weight.is_some()
            || merged.s_w.is_some()
            || merged.decode_sidecars.is_some()
            || merged.output_layout != QuantizedOutputLayout::Native
        {
            return Ok(None);
        }
        let Some(biases) = merged.biases.as_ref() else {
            return Ok(None);
        };
        if split <= 0 || merged.weight.shape_at(0)? != split.saturating_mul(2) {
            return Ok(None);
        }
        let ndim = x.ndim()?;
        if ndim < 2 {
            return Ok(None);
        }
        let mode_owned;
        let mode_ptr = match intern_quant_mode(merged.mode.as_str()) {
            Some(cstr) => cstr.as_ptr(),
            None => {
                mode_owned = CString::new(merged.mode.as_str())
                    .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
                mode_owned.as_ptr()
            }
        };
        let mut out: *mut sys::mlx_array = std::ptr::null_mut();
        // SAFETY: all input array handles are live, `mode_ptr` is NUL-terminated,
        // and `out` is a writable output handle slot.
        let ok = unsafe {
            sys::mlx_kquant_matmul_swiglu_stacked_cuda(
                x.as_raw_ptr(),
                merged.weight.as_raw_ptr(),
                merged.scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                mode_ptr,
                &mut out,
            )
        };
        if !ok || out.is_null() {
            if !out.is_null() {
                unsafe { sys::mlx_array_delete(out) };
            }
            return Ok(None);
        }
        let mut result = MxArray::from_handle(out, "kquant_matmul_swiglu_stacked_cuda")?;
        if result.ndim()? != ndim {
            let x_shape = x.shape()?;
            result = result.reshape(&with_last(x_shape.as_ref(), split))?;
        }
        let k = x.shape_at(ndim - 1)?;
        if k > 0 && x.size()? as i64 / k == 1 && !crate::accelerator::caps().is_unified_memory {
            merged.clear_cuda_dense_prefill();
        }
        Ok(Some(result))
    }

    fn quantized_activated(
        x: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
        gate_up: &Option<Box<(QuantizedLinear, i64)>>,
    ) -> Result<MxArray> {
        if let Some(pair) = gate_up {
            let (merged, split) = &**pair;
            if let Some(activated) = Self::cuda_kquant_swiglu_stacked(x, merged, *split)? {
                return Ok(activated);
            }
            if let Some(activated) = merged.try_cuda_nvfp4_swiglu_stacked(x, *split)? {
                return Ok(activated);
            }
            if let Some(activated) = merged.try_metal_kquant_swiglu_stacked(x, *split)? {
                return Ok(activated);
            }
            let combined = merged.forward(x)?;
            let last = combined.ndim()? - 1;
            if combined.shape_at(last)? == *split * 2 {
                return Activations::swiglu_from_stacked(&combined);
            }
            let gu = combined.split_sections(&[*split], last as i32)?;
            return Activations::swiglu_compiled(&gu[0], &gu[1]);
        }
        if let Some(pair) = cuda_kquant_multi_ql(x, &[gate_proj, up_proj])? {
            return Activations::swiglu_compiled(&pair[0], &pair[1]);
        }
        let gate = gate_proj.forward(x)?;
        if let Some(activated) = Self::matrix_nax_swiglu_with_gate(x, &gate, up_proj)? {
            return Ok(activated);
        }
        let up = up_proj.forward(x)?;
        Activations::swiglu_compiled(&gate, &up)
    }

    /// `gate`, then `up` with the SwiGLU in its GEMM store, where every
    /// projection that gives the gate's bits takes the epilogue GEMM: the
    /// merged GEMM and its gate rows run the same kernel only there. `None`
    /// leaves the separate ops.
    fn swiglu_store(
        x: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
        gate_up: &Option<Box<(QuantizedLinear, i64)>>,
    ) -> Result<Option<MxArray>> {
        if gate_up.is_none()
            && let Some(activated) = Self::matrix_nax_swiglu_store(x, gate_proj, up_proj)?
        {
            return Ok(Some(activated));
        }
        let ndim = x.ndim()?;
        if ndim == 0 {
            return Ok(None);
        }
        let k = x.shape_at(ndim - 1)?;
        if k <= 0 {
            return Ok(None);
        }
        let rows = x.size()? as i64 / k;
        if !up_proj.store_epilogue_route(rows, k)? {
            return Ok(None);
        }
        if let Some(pair) = gate_up
            && !(pair.0.store_epilogue_route(rows, k)?
                && gate_proj.store_epilogue_route(rows, k)?)
        {
            return Ok(None);
        }
        let gate = gate_proj.forward(x)?;
        up_proj.try_store_epilogue(x, &gate, StoreEpilogue::Swiglu)
    }

    /// CUDA Sym8 fused MLP path: runs merged `gate_up`, then fuses
    /// `SwiGLU + Hadamard-1024 + INT8 quantization` into a single kernel
    /// (`swiglu_hadamard_quant_int8`) feeding `down_proj.forward_prequantized_sym8`,
    /// eliminating the `[B, T, inter]` BF16 intermediate buffer.
    fn forward_sym8_cuda(
        x: &MxArray,
        down_proj: &QuantizedLinear,
        gate_up: &Option<Box<(QuantizedLinear, i64)>>,
    ) -> Result<Option<MxArray>> {
        use crate::array::DType;
        if !crate::accelerator::cuda_sym8_available() || !down_proj.is_sym8() {
            return Ok(None);
        }
        let Some(pair) = gate_up.as_deref() else {
            return Ok(None);
        };
        let (merged, split) = pair;
        let inter = down_proj.weight.shape_at(1)?;
        if *split != inter || merged.weight.shape_at(0)? != 2 * inter {
            return Ok(None);
        }
        if down_proj
            .hadamard()
            .is_some_and(|h| h.gdn_permutation.is_some())
        {
            return Ok(None);
        }
        let out_dtype = x.dtype()?;
        if out_dtype != DType::BFloat16 {
            return Ok(None);
        }
        let shape = x.shape()?;
        if shape.is_empty() {
            return Ok(None);
        }
        let prefix_shape = &shape[..shape.len() - 1];
        let m: i64 = prefix_shape.iter().product();
        if m == 0 {
            return Ok(None);
        }
        let gate_up_out = merged.forward(x)?;
        if gate_up_out.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let gate_up_2d = gate_up_out.reshape(&[m, 2 * inter])?;
        let (act_i8, s_act) =
            crate::kernels::sym8::swiglu_hadamard_quant_int8(&gate_up_2d, down_proj.sym8_signs())?;
        down_proj
            .forward_prequantized_sym8(&act_i8, &s_act, prefix_shape, out_dtype)
            .map(Some)
    }

    /// Whether this MLP can consume pre-quantized `(x_i8, s_x)` from a fused
    /// `Add + RMSNorm + Hadamard-1024 + INT8 quant` kernel on CUDA.
    ///
    /// Returns `Some(signs)` when `gate_up` is merged `Sym8` and `down_proj` is
    /// `Sym8` with matching intermediate width and no GDN permutation; `signs`
    /// is `merged.sym8_signs()`. Returns `None` otherwise.
    pub(crate) fn can_fuse_norm_sym8_cuda(&self) -> Option<Option<&MxArray>> {
        if !crate::accelerator::cuda_sym8_available() {
            return None;
        }
        let Self::Quantized {
            down_proj, gate_up, ..
        } = self
        else {
            return None;
        };
        if !down_proj.is_sym8()
            || down_proj
                .hadamard()
                .is_some_and(|h| h.gdn_permutation.is_some())
        {
            return None;
        }
        let (merged, split) = gate_up.as_deref()?;
        if !merged.is_sym8()
            || merged
                .hadamard()
                .is_some_and(|h| h.gdn_permutation.is_some())
        {
            return None;
        }
        let inter = down_proj.weight.shape_at(1).ok()?;
        if *split != inter || merged.weight.shape_at(0).ok()? != 2 * inter {
            return None;
        }
        Some(merged.sym8_signs())
    }

    /// CUDA Sym8 MLP forward from pre-quantized `(x_i8, s_x)` produced by
    /// `sym8::add_rmsnorm_hadamard_quant`, skipping `gate_up`'s separate
    /// Hadamard+INT8 quantization and retaining the fused SwiGLU+HadQuant path
    /// into `down_proj`.
    pub(crate) fn forward_prequantized_sym8_cuda(
        &self,
        x_i8: &MxArray,
        s_x: &MxArray,
        prefix_shape: &[i64],
        out_dtype: crate::array::DType,
    ) -> Result<MxArray> {
        let Self::Quantized {
            down_proj, gate_up, ..
        } = self
        else {
            return Err(Error::from_reason(
                "MLPVariant::forward_prequantized_sym8_cuda requires Quantized Sym8 MLP",
            ));
        };
        let Some((merged, _)) = gate_up.as_deref() else {
            return Err(Error::from_reason(
                "MLPVariant::forward_prequantized_sym8_cuda requires merged gate_up",
            ));
        };
        let inter = down_proj.weight.shape_at(1)?;
        let m: i64 = prefix_shape.iter().product();
        if m == 0 {
            let n = down_proj.weight.shape_at(0)?;
            let mut out_shape = Vec::with_capacity(prefix_shape.len() + 1);
            out_shape.extend_from_slice(prefix_shape);
            out_shape.push(n);
            return MxArray::zeros(&out_shape, Some(out_dtype));
        }
        let gate_up_out = merged.forward_prequantized_sym8(x_i8, s_x, prefix_shape, out_dtype)?;
        let gate_up_2d = gate_up_out.reshape(&[m, 2 * inter])?;
        let (act_i8, s_act) =
            crate::kernels::sym8::swiglu_hadamard_quant_int8(&gate_up_2d, down_proj.sym8_signs())?;
        down_proj.forward_prequantized_sym8(&act_i8, &s_act, prefix_shape, out_dtype)
    }

    /// Whether `down_proj` on `rows` rows takes the store-epilogue GEMM
    /// (`StoreEpilogue::Residual`), allowing callers to choose
    /// [`Self::forward_store_residual_with_int8`] (returning `Hidden`) instead
    /// of [`Self::forward_with_int8`] (returning `Pending { h, delta }`).
    pub(crate) fn down_proj_store_route(&self, rows: i64) -> Result<bool> {
        match self {
            MLPVariant::Quantized {
                gate_proj,
                down_proj,
                ..
            } => {
                let k = gate_proj.get_weight().shape_at(0)?;
                down_proj.store_epilogue_route(rows, k)
            }
            MLPVariant::Standard(_) => Ok(false),
        }
    }

    /// `residual + forward(x)`, with the SwiGLU and the residual add in the
    /// K-quant GEMM stores where the shapes take the epilogue GEMM (the dense
    /// prefill); the separate ops elsewhere. Same bits either way.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_store_residual(
        &self,
        x: &MxArray,
        residual: &MxArray,
    ) -> Result<MxArray> {
        self.forward_store_residual_inner(x, residual)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_store_residual(&self, x: &MxArray, residual: &MxArray) -> Result<MxArray> {
        self.forward_store_residual_inner(x, residual)
    }

    fn forward_store_residual_inner(&self, x: &MxArray, residual: &MxArray) -> Result<MxArray> {
        let MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        } = self
        else {
            return residual.add(&self.forward(x)?);
        };
        if let Some(out) = Self::forward_sym8_cuda(x, down_proj, gate_up)? {
            return residual.add(&out);
        }
        let activated = match Self::swiglu_store(x, gate_proj, up_proj, gate_up)? {
            Some(activated) => activated,
            None => Self::quantized_activated(x, gate_proj, up_proj, gate_up)?,
        };
        match down_proj.try_store_epilogue(&activated, residual, StoreEpilogue::Residual)? {
            Some(hidden) => Ok(hidden),
            None => residual.add(&down_proj.forward(&activated)?),
        }
    }

    /// Quantized SwiGLU activation sharing a single `PreparedInt8Prefill`
    /// across `gate_proj` and `up_proj`. When `down_wants_i8` is `true` and
    /// `up_proj` supports `swiglu_i8out` (`q4k@t64`, or `iq3s@t64` on Metal)
    /// with `N % 256 == 0`, emits a pre-quantized `PreparedInt8Prefill`
    /// directly (`Ok(Some(Ok(pre_act)))`) via `swiglu_i8out`, eliminating the
    /// `[M, N]` BF16 intermediate and the downstream quantizer dispatch;
    /// otherwise returns BF16 (`Ok(Some(Err(bf16)))`) or `Ok(None)` when INT8
    /// prefill does not apply.
    #[allow(clippy::type_complexity)]
    fn int8_prefill_activated_or_i8out(
        x: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
        gate_up: &Option<Box<(QuantizedLinear, i64)>>,
        down_wants_i8: bool,
    ) -> Result<Option<std::result::Result<PreparedInt8Prefill, MxArray>>> {
        let any_i8 = gate_proj.supports_int8_prefill()
            || up_proj.supports_int8_prefill()
            || gate_up
                .as_deref()
                .is_some_and(|(m, _)| m.supports_int8_prefill());
        if !any_i8 {
            return Ok(None);
        }
        let Some(pre) = PreparedInt8Prefill::try_new(x)? else {
            return Ok(None);
        };
        if gate_proj.supports_int8_prefill() && up_proj.supports_int8_prefill() {
            let gate = match gate_proj.forward_int8_prefill(&pre)? {
                Some(g) => g,
                None => gate_proj.forward(x)?,
            };
            if down_wants_i8
                && up_proj.supports_int8_swiglu_i8out()
                && up_proj
                    .weight
                    .shape_at(0)
                    .is_ok_and(|n| n > 0 && n % 256 == 0)
                && let Some(pre_act) = up_proj.try_swiglu_i8out_int8_prefill(&pre, &gate)?
            {
                return Ok(Some(Ok(pre_act)));
            }
            if let Some(activated) =
                up_proj.try_store_epilogue_int8_prefill(&pre, &gate, StoreEpilogue::Swiglu)?
            {
                return Ok(Some(Err(activated)));
            }
            let up = match up_proj.forward_int8_prefill(&pre)? {
                Some(u) => u,
                None => up_proj.forward(x)?,
            };
            return Activations::swiglu_compiled(&gate, &up).map(|a| Some(Err(a)));
        }
        if let Some((merged, split)) = gate_up.as_deref()
            && let Some(combined) = merged.forward_int8_prefill(&pre)?
        {
            let last = combined.ndim()? - 1;
            if combined.shape_at(last)? == *split * 2 {
                return Activations::swiglu_from_stacked(&combined).map(|a| Some(Err(a)));
            }
            let gu = combined.split_sections(&[*split], last as i32)?;
            return Activations::swiglu_compiled(&gu[0], &gu[1]).map(|a| Some(Err(a)));
        }
        let gate = match gate_proj.forward_int8_prefill(&pre)? {
            Some(g) => g,
            None => gate_proj.forward(x)?,
        };
        if down_wants_i8
            && up_proj.supports_int8_swiglu_i8out()
            && up_proj
                .weight
                .shape_at(0)
                .is_ok_and(|n| n > 0 && n % 256 == 0)
            && let Some(pre_act) = up_proj.try_swiglu_i8out_int8_prefill(&pre, &gate)?
        {
            return Ok(Some(Ok(pre_act)));
        }
        if let Some(activated) =
            up_proj.try_store_epilogue_int8_prefill(&pre, &gate, StoreEpilogue::Swiglu)?
        {
            return Ok(Some(Err(activated)));
        }
        if let Some(activated) = up_proj.try_store_epilogue(x, &gate, StoreEpilogue::Swiglu)? {
            return Ok(Some(Err(activated)));
        }
        let up = match up_proj.forward_int8_prefill(&pre)? {
            Some(u) => u,
            None => up_proj.forward(x)?,
        };
        Activations::swiglu_compiled(&gate, &up).map(|a| Some(Err(a)))
    }

    /// `forward_store_residual` opting into per-64 INT8-activation NAX prefill
    /// when `int8_act` is `true` (`Activations::Auto`), sharing one activation
    /// quantization across `gate_proj` + `up_proj` and fusing `SwiGLU -> INT8`
    /// directly into `down_proj` with fused `RESIDUAL` store epilogue.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_store_residual_with_int8(
        &self,
        x: &MxArray,
        residual: &MxArray,
        int8_act: bool,
    ) -> Result<MxArray> {
        self.forward_store_residual_with_int8_inner(x, residual, int8_act)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_store_residual_with_int8(
        &self,
        x: &MxArray,
        residual: &MxArray,
        int8_act: bool,
    ) -> Result<MxArray> {
        self.forward_store_residual_with_int8_inner(x, residual, int8_act)
    }

    fn forward_store_residual_with_int8_inner(
        &self,
        x: &MxArray,
        residual: &MxArray,
        int8_act: bool,
    ) -> Result<MxArray> {
        if !int8_act {
            return self.forward_store_residual(x, residual);
        }
        let MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        } = self
        else {
            return residual.add(&self.forward(x)?);
        };
        if let Some(out) = Self::forward_sym8_cuda(x, down_proj, gate_up)? {
            return residual.add(&out);
        }
        let down_wants_i8 = down_proj.supports_int8_prefill();
        let activated = match Self::int8_prefill_activated_or_i8out(
            x,
            gate_proj,
            up_proj,
            gate_up,
            down_wants_i8,
        )? {
            Some(Ok(pre_act)) => {
                if let Some(hidden) = down_proj.try_store_epilogue_int8_prefill(
                    &pre_act,
                    residual,
                    StoreEpilogue::Residual,
                )? {
                    return Ok(hidden);
                }
                if let Some(delta) = down_proj.forward_int8_prefill(&pre_act)? {
                    return residual.add(&delta);
                }
                // `down_proj` unexpectedly declined pre-quantized INT8; fall back cleanly.
                match Self::swiglu_store(x, gate_proj, up_proj, gate_up)? {
                    Some(a) => a,
                    None => Self::quantized_activated(x, gate_proj, up_proj, gate_up)?,
                }
            }
            Some(Err(activated)) => activated,
            None => match Self::swiglu_store(x, gate_proj, up_proj, gate_up)? {
                Some(activated) => activated,
                None => Self::quantized_activated(x, gate_proj, up_proj, gate_up)?,
            },
        };
        if down_wants_i8 && let Some(pre_act) = PreparedInt8Prefill::try_new(&activated)? {
            if let Some(hidden) = down_proj.try_store_epilogue_int8_prefill(
                &pre_act,
                residual,
                StoreEpilogue::Residual,
            )? {
                return Ok(hidden);
            }
            if let Some(delta) = down_proj.forward_int8_prefill(&pre_act)? {
                return residual.add(&delta);
            }
        }
        match down_proj.try_store_epilogue(&activated, residual, StoreEpilogue::Residual)? {
            Some(hidden) => Ok(hidden),
            None => residual.add(&down_proj.forward(&activated)?),
        }
    }

    /// `forward` opting into per-64 INT8-activation NAX prefill when `int8_act`
    /// is `true` (`Activations::Auto`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_with_int8(&self, x: &MxArray, int8_act: bool) -> Result<MxArray> {
        self.forward_with_int8_inner(x, int8_act)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_with_int8(&self, x: &MxArray, int8_act: bool) -> Result<MxArray> {
        self.forward_with_int8_inner(x, int8_act)
    }

    fn forward_with_int8_inner(&self, x: &MxArray, int8_act: bool) -> Result<MxArray> {
        if !int8_act {
            return self.forward(x);
        }
        let MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        } = self
        else {
            return self.forward(x);
        };
        if let Some(out) = Self::forward_sym8_cuda(x, down_proj, gate_up)? {
            return Ok(out);
        }
        let down_wants_i8 = down_proj.supports_int8_prefill();
        let activated = match Self::int8_prefill_activated_or_i8out(
            x,
            gate_proj,
            up_proj,
            gate_up,
            down_wants_i8,
        )? {
            Some(Ok(pre_act)) => {
                if let Some(out) = down_proj.forward_int8_prefill(&pre_act)? {
                    return Ok(out);
                }
                Self::quantized_activated(x, gate_proj, up_proj, gate_up)?
            }
            Some(Err(activated)) => activated,
            None => Self::quantized_activated(x, gate_proj, up_proj, gate_up)?,
        };
        if down_wants_i8
            && let Some(pre_act) = PreparedInt8Prefill::try_new(&activated)?
            && let Some(out) = down_proj.forward_int8_prefill(&pre_act)?
        {
            return Ok(out);
        }
        down_proj.forward(&activated)
    }

    /// The SwiGLU activation of a DFlash2 verify's rows on the planes: a
    /// merged gate|up in one pass (`_gate_up`) or as one `_a` split as
    /// [`Self::quantized_activated`] splits it, an unmerged pair as `_a`
    /// then `_g`. `None` when the planes do not take these rows.
    fn planes_activated(
        x: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
        gate_up: &Option<Box<(QuantizedLinear, i64)>>,
    ) -> Result<Option<MxArray>> {
        let Some((x2, lead)) = verify_rows(x)? else {
            return Ok(None);
        };
        Self::planes_activated_rows(&x2, gate_proj, up_proj, gate_up.as_deref())?
            .map(|a| a.reshape(&with_last(&lead, -1)))
            .transpose()
    }

    /// [`Self::planes_activated`] of the 2-D planes operand `x2` `[rows,
    /// K]` (8 rows of one lane or a [`WaveRows`] call); returns `[rows, N]`.
    #[cfg(not(feature = "test-hooks"))]
    fn planes_activated_rows(
        x2: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
        gate_up: Option<&(QuantizedLinear, i64)>,
    ) -> Result<Option<MxArray>> {
        Self::planes_activated_rows_inner(x2, gate_proj, up_proj, gate_up)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn planes_activated_rows(
        x2: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
        gate_up: Option<&(QuantizedLinear, i64)>,
    ) -> Result<Option<MxArray>> {
        Self::planes_activated_rows_inner(x2, gate_proj, up_proj, gate_up)
    }

    fn planes_activated_rows_inner(
        x2: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
        gate_up: Option<&(QuantizedLinear, i64)>,
    ) -> Result<Option<MxArray>> {
        use crate::utils::gguf_planes::Kernel;
        let rows = x2.shape_at(0)?;
        if let Some((merged, split)) = gate_up {
            if let Some(p) = merged.verify_planes_at(x2, Kernel::GateUp)? {
                return p.matmul(x2, None, 0).map(Some);
            }
            if let Some(p) = merged.verify_planes_at(x2, Kernel::Plain)? {
                let combined = p.matmul(x2, None, 0)?;
                let gu = combined.split_sections(&[*split], 1)?;
                return Activations::swiglu_compiled(&gu[0], &gu[1]).map(Some);
            }
            return Ok(None);
        }
        match (
            gate_proj.verify_planes(rows, Kernel::Plain),
            up_proj.verify_planes(rows, Kernel::Gate),
        ) {
            (Some(g), Some(u)) if g.tensor.k == u.tensor.k && g.tensor.rows == u.tensor.rows => {
                if !gate_proj.verify_operand(x2)? {
                    return Ok(None);
                }
                let gate = g.matmul(x2, None, 0)?;
                u.matmul(x2, Some(&gate), 2).map(Some)
            }
            _ => Ok(None),
        }
    }

    /// The SwiGLU activation of a verify wave's lanes `x` `[lanes, 8, K]`
    /// as [`Self::forward_lanes`] computes it, `[lanes, 8, N]`.
    fn lanes_activated(
        x: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
        gate_up: &Option<Box<(QuantizedLinear, i64)>>,
    ) -> Result<MxArray> {
        if let Some(pair) = gate_up {
            let (merged, split) = &**pair;
            let lanes = x.shape_at(0)?;
            let rows = x.shape_at(1)?;
            if merged.wave_exact(lanes, rows, x)?
                && let Some(activated) =
                    merged.try_metal_kquant_swiglu_stacked_with_lanes(x, *split, true)?
            {
                count_lane_route(true);
                return Ok(activated);
            }
            let combined = merged.forward_lanes(x)?;
            let last = combined.ndim()? - 1;
            if combined.shape_at(last)? == *split * 2 {
                return Activations::swiglu_from_stacked(&combined);
            }
            let gu = combined.split_sections(&[*split], last as i32)?;
            return Activations::swiglu_compiled(&gu[0], &gu[1]);
        }
        let gate = gate_proj.forward_lanes(x)?;
        let up = up_proj.forward_lanes(x)?;
        Activations::swiglu_compiled(&gate, &up)
    }

    /// `residual + forward_lanes(x)` for a DFlash2 verify wave, `x` and
    /// `residual` `[lanes, 8, H]`: each projection with planes runs one
    /// planes call over the lanes' [`WaveRows`] (the down projection adds
    /// `residual` in its `_r` store); every other projection runs as in
    /// [`Self::forward_lanes`], with its bits. One lane runs
    /// [`Self::forward_verify`].
    pub(crate) fn forward_verify_lanes(&self, x: &MxArray, residual: &MxArray) -> Result<MxArray> {
        if x.shape_at(0)? == 1 {
            return self.forward_verify(x, residual);
        }
        let MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        } = self
        else {
            return residual.add(&self.forward_lanes(x)?);
        };
        if let Some(wave) = WaveRows::of(x)? {
            let x2 = wave.stack(x)?;
            if let Some(a2) =
                Self::planes_activated_rows(&x2, gate_proj, up_proj, gate_up.as_deref())?
            {
                if let Some(hidden) =
                    down_proj.verify_lanes_residual_stacked(&wave, &a2, residual)?
                {
                    return Ok(hidden);
                }
                return residual.add(&down_proj.forward_lanes(&wave.unstack(&a2)?)?);
            }
        }
        let activated = Self::lanes_activated(x, gate_proj, up_proj, gate_up)?;
        match down_proj.forward_verify_lanes_residual(&activated, residual)? {
            Some(hidden) => Ok(hidden),
            None => residual.add(&down_proj.forward_lanes(&activated)?),
        }
    }

    /// Whether every projection of [`Self::forward_verify_lanes`] on
    /// `hidden`-wide lanes runs once over the lanes on this device: on its
    /// attached planes, or on the lane tier.
    pub fn wave_ready(&self, hidden: i64) -> Result<bool> {
        let MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        } = self
        else {
            return Ok(false);
        };
        let ready = |q: &QuantizedLinear, k: i64| -> Result<bool> {
            Ok(q.planes().is_some() || q.lane_tier_holds(k)?)
        };
        let (gate_up_ready, intermediate) = match gate_up {
            Some(pair) => (ready(&pair.0, hidden)?, pair.1),
            None => (
                ready(gate_proj, hidden)? && ready(up_proj, hidden)?,
                gate_proj.get_weight().shape_at(0)?,
            ),
        };
        Ok(gate_up_ready && ready(down_proj, intermediate)?)
    }

    /// `residual + forward(x)` for a DFlash2 verify: the projections with
    /// planes run their planes kernels (the down projection adds `residual`
    /// in its `_r` store); every other projection runs as in
    /// [`Self::forward`], with its bits.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_verify(&self, x: &MxArray, residual: &MxArray) -> Result<MxArray> {
        self.forward_verify_inner(x, residual)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_verify(&self, x: &MxArray, residual: &MxArray) -> Result<MxArray> {
        self.forward_verify_inner(x, residual)
    }

    fn forward_verify_inner(&self, x: &MxArray, residual: &MxArray) -> Result<MxArray> {
        let MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        } = self
        else {
            return residual.add(&self.forward(x)?);
        };
        let activated = match Self::planes_activated(x, gate_proj, up_proj, gate_up)? {
            Some(activated) => activated,
            None => Self::quantized_activated(x, gate_proj, up_proj, gate_up)?,
        };
        match down_proj.forward_verify_residual(&activated, residual)? {
            Some(hidden) => Ok(hidden),
            None => residual.add(&down_proj.forward(&activated)?),
        }
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            MLPVariant::Standard(mlp) => mlp.forward(x),
            MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            } => {
                if let Some(out) = Self::forward_sym8_cuda(x, down_proj, gate_up)? {
                    return Ok(out);
                }
                let activated = Self::quantized_activated(x, gate_proj, up_proj, gate_up)?;
                down_proj.forward(&activated)
            }
        }
    }

    pub(crate) fn clear_cuda_dense_prefill(&self) {
        match self {
            MLPVariant::Standard(_) => {}
            MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            } => {
                gate_proj.clear_cuda_dense_prefill();
                up_proj.clear_cuda_dense_prefill();
                down_proj.clear_cuda_dense_prefill();
                if let Some(pair) = gate_up {
                    pair.0.clear_cuda_dense_prefill();
                }
            }
        }
    }

    /// `x` `[lanes, rows, K]`: each lane's rows get the bits `forward` gives
    /// them alone. Every projection goes through `forward_lanes`; SwiGLU is
    /// row-wise and runs stacked.
    pub fn forward_lanes(&self, x: &MxArray) -> Result<MxArray> {
        let lanes = x.shape_at(0)?;
        if lanes == 1 {
            return self.forward(x);
        }
        match self {
            MLPVariant::Standard(_) => forward_per_lane(x, |lane| self.forward(lane)),
            MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            } => {
                let activated = if let Some(pair) = gate_up {
                    let (merged, split) = &**pair;
                    let rows = x.shape_at(1)?;
                    if merged.wave_exact(lanes, rows, x)?
                        && let Some(activated) =
                            merged.try_metal_kquant_swiglu_stacked_with_lanes(x, *split, true)?
                    {
                        count_lane_route(true);
                        activated
                    } else {
                        let combined = merged.forward_lanes(x)?;
                        let last = combined.ndim()? - 1;
                        if combined.shape_at(last)? == *split * 2 {
                            Activations::swiglu_from_stacked(&combined)?
                        } else {
                            let gu = combined.split_sections(&[*split], last as i32)?;
                            Activations::swiglu_compiled(&gu[0], &gu[1])?
                        }
                    }
                } else {
                    let gate = gate_proj.forward_lanes(x)?;
                    let rows = x.shape_at(1)?;
                    if up_proj.supports_matrix_nax_swiglu()
                        && up_proj.wave_exact(lanes, rows, x)?
                        && let Some(activated) =
                            Self::matrix_nax_swiglu_with_gate(x, &gate, up_proj)?
                    {
                        count_lane_route(true);
                        activated
                    } else {
                        let up = up_proj.forward_lanes(x)?;
                        Activations::swiglu_compiled(&gate, &up)?
                    }
                };
                down_proj.forward_lanes(&activated)
            }
        }
    }

    /// Whether every projection of [`Self::forward_lanes`] on `hidden`-wide
    /// bf16 lanes takes the lane tier on this device.
    pub fn lane_tier_holds(&self, hidden: i64) -> Result<bool> {
        let MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        } = self
        else {
            return Ok(false);
        };
        let (gate_up_hold, intermediate) = match gate_up {
            Some(pair) => (pair.0.lane_tier_holds(hidden)?, pair.1),
            None => (
                gate_proj.lane_tier_holds(hidden)? && up_proj.lane_tier_holds(hidden)?,
                gate_proj.get_weight().shape_at(0)?,
            ),
        };
        Ok(gate_up_hold && down_proj.lane_tier_holds(intermediate)?)
    }
    pub fn get_gate_proj_weight(&self) -> MxArray {
        match self {
            MLPVariant::Standard(mlp) => mlp.get_gate_proj_weight(),
            MLPVariant::Quantized { gate_proj, .. } => gate_proj.get_weight().clone(),
        }
    }

    pub fn get_up_proj_weight(&self) -> MxArray {
        match self {
            MLPVariant::Standard(mlp) => mlp.get_up_proj_weight(),
            MLPVariant::Quantized { up_proj, .. } => up_proj.get_weight().clone(),
        }
    }

    pub fn get_down_proj_weight(&self) -> MxArray {
        match self {
            MLPVariant::Standard(mlp) => mlp.get_down_proj_weight(),
            MLPVariant::Quantized { down_proj, .. } => down_proj.get_weight().clone(),
        }
    }

    /// Whether this MLP holds a quantized backend.
    ///
    /// Used by the dense/bf16-only `save_model_sync` MTP path to refuse
    /// emitting a quantized MLP's stale dense weights (see
    /// `Qwen3_5MTPModule::has_quantized_weights`).
    pub fn is_quantized(&self) -> bool {
        matches!(self, MLPVariant::Quantized { .. })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn has_hadamard(&self) -> Option<(bool, bool, bool)> {
        match self {
            MLPVariant::Standard(_) => None,
            MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                ..
            } => Some((
                gate_proj.has_hadamard(),
                up_proj.has_hadamard(),
                down_proj.has_hadamard(),
            )),
        }
    }

    pub fn set_gate_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        match self {
            MLPVariant::Standard(mlp) => mlp.set_gate_proj_weight(w),
            MLPVariant::Quantized { .. } => {
                Err(Error::from_reason("Cannot set weight on quantized MLP"))
            }
        }
    }

    pub fn set_up_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        match self {
            MLPVariant::Standard(mlp) => mlp.set_up_proj_weight(w),
            MLPVariant::Quantized { .. } => {
                Err(Error::from_reason("Cannot set weight on quantized MLP"))
            }
        }
    }

    /// E39: finalize stacked gate+up weight. For the quantized variant this
    /// attempts a packed row-merge (`concat_rows`): on success `gate_up`
    /// holds the single `[gate_N + up_N, K]` projection and `gate_proj` /
    /// `up_proj` are swapped for zero-copy row-slice views of it, so the
    /// originals' storage is released and per-projection getters still work.
    /// Any incompatibility (mixed modes/bits/group sizes, asymmetric sidecars,
    /// special output layouts or transforms) leaves the pair unmerged —
    /// `forward` then takes the two-matmul path exactly as before.
    pub fn finalize_gate_up(&mut self) -> Result<()> {
        match self {
            MLPVariant::Standard(mlp) => mlp.finalize_gate_up(),
            MLPVariant::Quantized {
                gate_proj,
                up_proj,
                gate_up,
                ..
            } => {
                if gate_up.is_some() {
                    return Ok(());
                }
                if let Some(merged) = gate_proj.concat_rows(up_proj)? {
                    let gate_rows = gate_proj.weight.shape()?[0];
                    let up_rows = up_proj.weight.shape()?[0];
                    // Slice views are built keyless; re-attach each source's
                    // calibration key so a view forward still records under
                    // the right bucket.
                    let gate_key = gate_proj.amax_key().map(str::to_owned);
                    let up_key = up_proj.amax_key().map(str::to_owned);
                    *gate_proj = merged.slice_rows(0, gate_rows)?.with_amax_key(gate_key);
                    *up_proj = merged
                        .slice_rows(gate_rows, gate_rows + up_rows)?
                        .with_amax_key(up_key);
                    *gate_up = Some(Box::new((merged, gate_rows)));
                }
                Ok(())
            }
        }
    }

    /// Attach the planes of a planned gate|up, gate, up or down tensor: a
    /// merged gate|up to the row-merged projection, a gate or up only to an
    /// unmerged pair (merged slice views carry none).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn attach_planes(
        &mut self,
        array: MxArray,
        tensor: crate::utils::gguf_planes::PlanesTensor,
    ) -> Result<()> {
        self.attach_planes_inner(array, tensor)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn attach_planes(
        &mut self,
        array: MxArray,
        tensor: crate::utils::gguf_planes::PlanesTensor,
    ) -> Result<()> {
        self.attach_planes_inner(array, tensor)
    }

    fn attach_planes_inner(
        &mut self,
        array: MxArray,
        tensor: crate::utils::gguf_planes::PlanesTensor,
    ) -> Result<()> {
        use crate::utils::gguf_planes::Role;
        let MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        } = self
        else {
            return Err(Error::from_reason(format!(
                "planes {} cannot attach to a dense MLP",
                tensor.key
            )));
        };
        match (tensor.role, gate_up.as_mut()) {
            (Role::GateUp, Some(pair)) => pair.0.attach_planes(array, tensor),
            (Role::Gate, None) => gate_proj.attach_planes(array, tensor),
            (Role::Up, None) => up_proj.attach_planes(array, tensor),
            (Role::Down, _) => down_proj.attach_planes(array, tensor),
            (role, merged) => Err(Error::from_reason(format!(
                "planes {} of role {role:?} do not fit this MLP (gate|up merged: {})",
                tensor.key,
                merged.is_some()
            ))),
        }
    }

    /// Every projection of this MLP that holds planes.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn planes(&self) -> Vec<&AttachedPlanes> {
        self.planes_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn planes(&self) -> Vec<&AttachedPlanes> {
        self.planes_inner()
    }

    fn planes_inner(&self) -> Vec<&AttachedPlanes> {
        match self {
            MLPVariant::Standard(_) => Vec::new(),
            MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            } => [
                gate_up.as_ref().and_then(|pair| pair.0.planes()),
                gate_proj.planes(),
                up_proj.planes(),
                down_proj.planes(),
            ]
            .into_iter()
            .flatten()
            .collect(),
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn detach_planes(&mut self) -> Vec<AttachedPlanes> {
        self.detach_planes_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn detach_planes(&mut self) -> Vec<AttachedPlanes> {
        self.detach_planes_inner()
    }

    fn detach_planes_inner(&mut self) -> Vec<AttachedPlanes> {
        match self {
            MLPVariant::Standard(_) => Vec::new(),
            MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            } => [
                gate_up.as_mut().and_then(|pair| pair.0.detach_planes()),
                gate_proj.detach_planes(),
                up_proj.detach_planes(),
                down_proj.detach_planes(),
            ]
            .into_iter()
            .flatten()
            .map(|planes| *planes)
            .collect(),
        }
    }

    pub fn set_down_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        match self {
            MLPVariant::Standard(mlp) => mlp.set_down_proj_weight(w),
            MLPVariant::Quantized { .. } => {
                Err(Error::from_reason("Cannot set weight on quantized MLP"))
            }
        }
    }
}

/// Check if a model checkpoint is quantized by looking for `.scales` keys.
pub fn is_quantized_checkpoint(params: &HashMap<String, MxArray>) -> bool {
    params.keys().any(|k| k.ends_with(".scales"))
}

/// Check if a checkpoint uses MXFP8 quantization (Uint8 scales = E8M0 format).
pub fn is_mxfp8_checkpoint(params: &HashMap<String, MxArray>) -> bool {
    params
        .iter()
        .any(|(k, v)| k.ends_with(".scales") && matches!(v.dtype(), Ok(crate::array::DType::Uint8)))
}

/// Try to build an MXFP8 QuantizedLinear from weight/scales keys in a params map.
/// MXFP8 has no biases (only weight + scales).
pub fn try_build_mxfp8_quantized_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
) -> Option<QuantizedLinear> {
    let weight = params.get(&format!("{}.weight", key_prefix))?;
    let scales = params.get(&format!("{}.scales", key_prefix))?;
    Some(QuantizedLinear::new(
        weight.clone(),
        scales.clone(),
        None,
        None,
        MXFP8_GROUP_SIZE,
        MXFP8_BITS,
        MXFP8_MODE.to_string(),
    ))
}

/// Try to build an MXFP4 QuantizedLinear from weight/scales keys in a params map.
/// MXFP4 has no biases (only weight + uint8 E2M1 scales), fixed at 4 bits / group_size 32.
pub fn try_build_mxfp4_quantized_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
) -> Option<QuantizedLinear> {
    let weight = params.get(&format!("{}.weight", key_prefix))?;
    let scales = params.get(&format!("{}.scales", key_prefix))?;
    Some(QuantizedLinear::new(
        weight.clone(),
        scales.clone(),
        None,
        None,
        MXFP4_GROUP_SIZE,
        MXFP4_BITS,
        MXFP4_MODE.to_string(),
    ))
}

/// Divisor converting upstream MLX NVFP4 `.global_scale` (`amax = max|W|`) into
/// the multiplicative outer scale (`amax / (6.0 * 448.0)` = `amax / 2688.0`).
pub const MLX_NVFP4_GLOBAL_SCALE_DIVISOR: f64 = 6.0 * 448.0;

/// Controls whether NVFP4 builders automatically resolve outer-scale sidecars
/// (`.scale`, `.weight_scale_2`, `.global_scale / 2688.0`, `1.0 / .weight_global_scale`).
///
/// `ExternalCaller` skips auto-resolution for families like Nemotron-H whose own
/// converter stores raw `weight_scale_2` (`amax / 2688.0`) under `.global_scale`
/// and applies it externally (avoiding 2688x mis-scaling and double scaling).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvfp4OuterScalePolicy {
    Standard,
    ExternalCaller,
}

#[derive(Clone, Copy)]
enum Nvfp4ScaleSidecarKind {
    Direct,
    UpstreamMlxAmax,
    CompressedTensorsInverse,
}

fn find_nvfp4_outer_scale_sidecar<'a>(
    params: &'a HashMap<String, MxArray>,
    prefix: &str,
) -> Result<Option<(&'static str, Nvfp4ScaleSidecarKind, &'a MxArray)>> {
    const CANDIDATES: [(&str, Nvfp4ScaleSidecarKind); 4] = [
        (".scale", Nvfp4ScaleSidecarKind::Direct),
        (".weight_scale_2", Nvfp4ScaleSidecarKind::Direct),
        (".global_scale", Nvfp4ScaleSidecarKind::UpstreamMlxAmax),
        (
            ".weight_global_scale",
            Nvfp4ScaleSidecarKind::CompressedTensorsInverse,
        ),
    ];
    let mut found: Vec<(&'static str, Nvfp4ScaleSidecarKind, &'a MxArray)> = Vec::new();
    for (suffix, kind) in CANDIDATES {
        if let Some(arr) = params.get(&format!("{prefix}{suffix}")) {
            found.push((suffix, kind, arr));
        }
    }
    if found.len() > 1 {
        let names: Vec<&str> = found.iter().map(|(s, _, _)| *s).collect();
        return Err(Error::from_reason(format!(
            "Conflicting NVFP4 outer scale sidecars on '{prefix}': found {}",
            names.join(", ")
        )));
    }
    Ok(found.pop())
}

fn transform_outer_scale_values(
    scale: &MxArray,
    kind: Nvfp4ScaleSidecarKind,
    context: &str,
) -> Result<(Vec<i64>, Vec<f32>)> {
    let f32_scale = if scale.dtype()? == crate::array::DType::Float32 {
        scale.clone()
    } else {
        scale.astype(crate::array::DType::Float32)?
    };
    let shape = f32_scale.shape()?.to_vec();
    let raw_vals = f32_scale.to_float32()?;
    let mut out = Vec::with_capacity(raw_vals.len());
    for &v in raw_vals.iter() {
        if !v.is_finite() {
            return Err(Error::from_reason(format!(
                "Non-finite outer scale value on '{context}'"
            )));
        }
        let converted = match kind {
            Nvfp4ScaleSidecarKind::Direct => v,
            Nvfp4ScaleSidecarKind::UpstreamMlxAmax => {
                (f64::from(v) / MLX_NVFP4_GLOBAL_SCALE_DIVISOR) as f32
            }
            Nvfp4ScaleSidecarKind::CompressedTensorsInverse => {
                if v <= 0.0 {
                    return Err(Error::from_reason(format!(
                        "Invalid compressed-tensors weight_global_scale ({v}) on '{context}': must be > 0"
                    )));
                }
                (1.0_f64 / f64::from(v)) as f32
            }
        };
        if !converted.is_finite() {
            return Err(Error::from_reason(format!(
                "Non-finite converted outer scale value on '{context}'"
            )));
        }
        out.push(converted);
    }
    Ok((shape, out))
}

/// Validate and normalize a 2-D scalar outer scale tensor into `([1] F32, host f32)`.
pub fn normalize_scalar_outer_scale_with_value(
    scale: &MxArray,
    context: &str,
) -> Result<(MxArray, f32)> {
    let (shape, vals) =
        transform_outer_scale_values(scale, Nvfp4ScaleSidecarKind::Direct, context)?;
    if vals.len() != 1 {
        return Err(Error::from_reason(format!(
            "Expected scalar 2-D outer scale on '{context}', got shape {shape:?}"
        )));
    }
    Ok((MxArray::from_float32(&[vals[0]], &[1])?, vals[0]))
}

/// Validate and normalize a 2-D scalar outer scale tensor into `[1]` F32.
pub fn normalize_scalar_outer_scale(scale: &MxArray, context: &str) -> Result<MxArray> {
    Ok(normalize_scalar_outer_scale_with_value(scale, context)?.0)
}

/// Validate and normalize a 3-D per-expert outer scale tensor into `[num_experts]` F32.
/// Accepts `[E]`, `[E, 1]`, `[1, E]`, `[E, 1, 1]`, or scalar (`[]` / `[1]` / `[1, 1]`).
pub fn normalize_expert_outer_scale(
    scale: &MxArray,
    num_experts: i64,
    context: &str,
) -> Result<MxArray> {
    let (shape, vals) =
        transform_outer_scale_values(scale, Nvfp4ScaleSidecarKind::Direct, context)?;
    normalize_expert_outer_scale_from_vals(&shape, &vals, num_experts, context)
}

fn normalize_expert_outer_scale_from_vals(
    shape: &[i64],
    vals: &[f32],
    num_experts: i64,
    context: &str,
) -> Result<MxArray> {
    if num_experts <= 0 {
        return Err(Error::from_reason(format!(
            "Invalid num_experts {num_experts} while normalizing outer scale on '{context}'"
        )));
    }
    match shape {
        [] | [1] | [1, 1] | [1, 1, 1] if vals.len() == 1 => {
            let expanded = vec![vals[0]; num_experts as usize];
            MxArray::from_float32(&expanded, &[num_experts])
        }
        [e] | [e, 1] | [1, e] | [e, 1, 1] if *e == num_experts && vals.len() == *e as usize => {
            MxArray::from_float32(vals, &[num_experts])
        }
        other => Err(Error::from_reason(format!(
            "Unsupported 3-D outer scale shape {other:?} on '{context}' (expected [{num_experts}], [{num_experts}, 1], [1, {num_experts}], [{num_experts}, 1, 1], or scalar)"
        ))),
    }
}

fn resolve_nvfp4_outer_scale_2d_with_value(
    params: &HashMap<String, MxArray>,
    prefix: &str,
) -> Result<Option<(MxArray, f32)>> {
    let Some((suffix, kind, arr)) = find_nvfp4_outer_scale_sidecar(params, prefix)? else {
        return Ok(None);
    };
    let context = format!("{prefix}{suffix}");
    let (shape, vals) = transform_outer_scale_values(arr, kind, &context)?;
    if vals.len() != 1 {
        return Err(Error::from_reason(format!(
            "Expected scalar 2-D NVFP4 outer scale on '{context}', got shape {shape:?}"
        )));
    }
    Ok(Some((MxArray::from_float32(&[vals[0]], &[1])?, vals[0])))
}

/// Resolve an optional 2-D NVFP4 outer scale (`.scale`, `.weight_scale_2`,
/// `.global_scale / 2688.0`, or `1.0 / .weight_global_scale`) into normalized `[1]` F32.
pub fn resolve_nvfp4_outer_scale_2d(
    params: &HashMap<String, MxArray>,
    prefix: &str,
) -> Result<Option<MxArray>> {
    Ok(resolve_nvfp4_outer_scale_2d_with_value(params, prefix)?.map(|(arr, _)| arr))
}

/// Resolve an optional 3-D NVFP4 per-expert outer scale (`.scale`, `.weight_scale_2`,
/// `.global_scale / 2688.0`, or `1.0 / .weight_global_scale`) into normalized `[E]` F32.
pub fn resolve_nvfp4_outer_scale_3d(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    num_experts: i64,
) -> Result<Option<MxArray>> {
    let Some((suffix, kind, arr)) = find_nvfp4_outer_scale_sidecar(params, prefix)? else {
        return Ok(None);
    };
    let context = format!("{prefix}{suffix}");
    let (shape, vals) = transform_outer_scale_values(arr, kind, &context)?;
    Ok(Some(normalize_expert_outer_scale_from_vals(
        &shape,
        &vals,
        num_experts,
        &context,
    )?))
}

/// Resolve an optional direct `{prefix}.scale` sidecar for non-NVFP4 3-D expert stacks
/// (Affine, MXFP4, MXFP8, K-quants, Dense) into normalized `[E]` F32.
pub fn resolve_optional_outer_scale_3d(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    num_experts: i64,
) -> Result<Option<MxArray>> {
    let key = format!("{prefix}.scale");
    let Some(arr) = params.get(&key) else {
        return Ok(None);
    };
    Ok(Some(normalize_expert_outer_scale(arr, num_experts, &key)?))
}

/// Try to build an NVFP4 QuantizedLinear with an explicit outer-scale resolution policy.
pub fn try_build_nvfp4_quantized_linear_with_policy(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    policy: Nvfp4OuterScalePolicy,
) -> Result<Option<QuantizedLinear>> {
    let Some(weight) = params.get(&format!("{}.weight", key_prefix)) else {
        return Ok(None);
    };
    let Some(scales) = params.get(&format!("{}.scales", key_prefix)) else {
        return Ok(None);
    };
    let mut ql = QuantizedLinear::new(
        weight.clone(),
        scales.clone(),
        None,
        None,
        NVFP4_GROUP_SIZE,
        NVFP4_BITS,
        NVFP4_MODE.to_string(),
    );
    if policy == Nvfp4OuterScalePolicy::Standard
        && let Some((outer, outer_val)) =
            resolve_nvfp4_outer_scale_2d_with_value(params, key_prefix)?
    {
        ql = ql.with_outer_scale_with_value(outer, outer_val);
    }
    Ok(Some(ql))
}

/// Try to build an NVFP4 QuantizedLinear from weight/scales keys in a params map.
/// NVFP4 has no biases (only weight + uint8 E4M3 scales), fixed at 4 bits / group_size 16.
pub fn try_build_nvfp4_quantized_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
) -> Option<QuantizedLinear> {
    try_build_nvfp4_quantized_linear_with_policy(
        params,
        key_prefix,
        Nvfp4OuterScalePolicy::Standard,
    )
    .ok()
    .flatten()
}

/// Build the plain per-output E4M3 correctness fallback.
///
/// Checkpoint storage is strict: Uint8 `[N,K]` E4M3 bytes + floating `[N,1]`
/// dequant scales, with no affine `.biases`. The weight is reconstructed to
/// BF16 once here and `QuantizedLinear::forward` uses an ordinary A16 matmul.
/// This preserves the DGX artifact's weight format without claiming native
/// W8A8 execution.
pub fn try_build_fp8_e4m3_quantized_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
) -> Result<Option<QuantizedLinear>> {
    let weight_key = format!("{key_prefix}.weight");
    let scales_key = format!("{key_prefix}.scales");
    let weight = params.get(&weight_key);
    let scales = params.get(&scales_key);
    let (weight, scales) = match (weight, scales) {
        (None, None) => return Ok(None),
        (Some(_), None) => {
            return Err(Error::from_reason(format!(
                "plain FP8 layer '{key_prefix}': .weight present but mandatory .scales missing"
            )));
        }
        (None, Some(_)) => {
            return Err(Error::from_reason(format!(
                "plain FP8 layer '{key_prefix}': .scales present but .weight missing"
            )));
        }
        (Some(weight), Some(scales)) => (weight, scales),
    };
    if params.contains_key(&format!("{key_prefix}.biases")) {
        return Err(Error::from_reason(format!(
            "plain FP8 layer '{key_prefix}': unexpected .biases sidecar"
        )));
    }
    let dequant_weight =
        crate::quant::fp8_weight::validate_and_dequantize(weight, scales, 2, key_prefix)?;
    Ok(Some(QuantizedLinear::new_fp8_e4m3(
        weight.clone(),
        scales.clone(),
        dequant_weight,
        None,
    )))
}

/// Try to build a QuantizedLinear from weight/scales/biases keys in a params map.
pub fn try_build_quantized_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    group_size: i32,
    bits: i32,
) -> Option<QuantizedLinear> {
    let weight = params.get(&format!("{}.weight", key_prefix))?;
    let scales = params.get(&format!("{}.scales", key_prefix))?;
    let biases = params.get(&format!("{}.biases", key_prefix)).cloned();
    let mut linear = QuantizedLinear::new(
        weight.clone(),
        scales.clone(),
        biases,
        None,
        group_size,
        bits,
        DEFAULT_QUANT_MODE.to_string(),
    );
    if let Some(scales) = params.get(&format!("{key_prefix}.decode_q4_0_scales")) {
        linear.decode_sidecars = Some(Box::new((scales.clone(), None)));
    } else if let (Some(scales), Some(biases)) = (
        params.get(&format!("{key_prefix}.decode_scales")),
        params.get(&format!("{key_prefix}.decode_biases")),
    ) {
        linear.decode_sidecars = Some(Box::new((scales.clone(), Some(biases.clone()))));
    }
    if let Ok(directory) = std::env::var("MLX_GEMMA4_CAPTURE_QMV_INPUTS") {
        linear.capture_input = Some(Box::new((
            std::path::Path::new(&directory).join(format!("{key_prefix}.safetensors")),
            std::sync::OnceLock::new(),
        )));
    }
    Some(linear)
}

/// sym8 quantization parameters (per-output-channel symmetric int8 weights
/// with f32 `[N]` scales; `group_size` is null in the checkpoint and
/// meaningless at runtime — `SYM8_GROUP_SIZE` is a placeholder for the
/// struct field only).
pub const SYM8_BITS: i32 = 8;
pub const SYM8_GROUP_SIZE: i32 = -1;
pub const SYM8_MODE: &str = "sym8";

/// Try to build a sym8 `QuantizedLinear` from `{prefix}.weight` (int8 `[N,K]`)
/// + `{prefix}.scales` (f32 `[N]`) in a params map.
///
/// Returns `Ok(None)` ONLY when `{prefix}.scales` is absent — that is the
/// "this layer is not quantized" signal shared with the other `try_build_*`
/// helpers (a sym8-default checkpoint legitimately carries bf16 layers with
/// no sidecar, e.g. a forced-affine tensor that also failed the K%64 gate).
///
/// Everything else is FAIL-LOUD `Err` (convert should have prevented all of
/// these — assert anyway, a silent fallback would emit garbage):
///   * `.scales` present but `.weight` missing (corrupt checkpoint),
///   * a `.biases` sidecar (sym8 has none by construction),
///   * weight not 2-D int8, scales not 1-D f32, or `scales.len() != N`,
///   * `K % 16 != 0` (kernel contract),
///   * GPU gen < 17 (the int8 kernels need M5+; the convert-side
///     `sym8_eligible` deliberately omits this runtime-only gate).
///
/// The checkpoint-native `[N,K]` tensor is the only resident weight.
pub fn try_build_sym8_quantized_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
) -> Result<Option<QuantizedLinear>> {
    let Some(scales) = params.get(&format!("{}.scales", key_prefix)) else {
        return Ok(None);
    };
    let Some(weight) = params.get(&format!("{}.weight", key_prefix)) else {
        return Err(Error::from_reason(format!(
            "sym8 layer '{}': .scales present but .weight missing (corrupt checkpoint)",
            key_prefix
        )));
    };
    if params.contains_key(&format!("{}.biases", key_prefix)) {
        return Err(Error::from_reason(format!(
            "sym8 layer '{}': unexpected .biases sidecar (sym8 is symmetric — convert never emits one)",
            key_prefix
        )));
    }

    let gpu_gen = unsafe { sys::mlx_gpu_architecture_gen() };
    if gpu_gen < 17 && !crate::accelerator::cuda_sym8_available() {
        return Err(Error::from_reason(format!(
            "sym8 layer '{}': sym8 checkpoints require an M5+ GPU (gen >= 17) or CUDA SM >= 8.0, got gen {}. \
             Re-convert the model with an affine quant mode for this host.",
            key_prefix, gpu_gen
        )));
    }

    let w_dtype = weight.dtype()?;
    if w_dtype != crate::array::DType::Int8 {
        return Err(Error::from_reason(format!(
            "sym8 layer '{}': expected int8 .weight, got {:?}",
            key_prefix, w_dtype
        )));
    }
    let w_shape = weight.shape()?;
    if w_shape.len() != 2 {
        return Err(Error::from_reason(format!(
            "sym8 layer '{}': expected 2-D [N,K] .weight, got {:?}",
            key_prefix,
            &w_shape[..]
        )));
    }
    let (n, k) = (w_shape[0], w_shape[1]);
    if k % 16 != 0 {
        return Err(Error::from_reason(format!(
            "sym8 layer '{}': K={} violates the kernel's K % 16 == 0 contract \
             (convert's sym8_eligible gate should have forced this layer to affine)",
            key_prefix, k
        )));
    }
    let s_dtype = scales.dtype()?;
    if s_dtype != crate::array::DType::Float32 {
        return Err(Error::from_reason(format!(
            "sym8 layer '{}': expected f32 .scales, got {:?}",
            key_prefix, s_dtype
        )));
    }
    let s_shape = scales.shape()?;
    if s_shape.len() != 1 || s_shape[0] != n {
        return Err(Error::from_reason(format!(
            "sym8 layer '{}': expected 1-D [N={}] .scales, got {:?}",
            key_prefix,
            n,
            &s_shape[..]
        )));
    }

    Ok(Some(QuantizedLinear::new_sym8(
        weight.clone(),
        scales.clone(),
        None,
    )))
}

/// Try to build a ggml K-quant `QuantizedLinear` from `{prefix}.weight` (uint32
/// packed), `{prefix}.scales` (int8 for Q6_K / uint8 for Q4_K/Q5_K), and the
/// MANDATORY `{prefix}.biases` (float16 ggml `d` super-block scale).
///
/// Fail-loud template shared with sym8: `Ok(None)` ONLY when `.scales` is
/// absent (an unquantized bf16 tensor in a mixed-precision UD GGUF); every
/// malformed/partial group is `Err`. Validation is delegated to
/// [`resolve_kquant_group`](crate::models::quant_dispatch::resolve_kquant_group)
/// so the dense, expert, and gemma4 K-quant builders cannot drift. `forward`
/// threads the resolved mode string into `mlx_quantized_matmul`, which does the
/// two-level scale decode from `scales`/`biases`.
///
/// `layout` is the checkpoint's declared byte order for the tensor
/// (`PerLayerQuant::layout`): under the `t64` marker the arrays are used as
/// they are and the projection's mode carries the
/// [`KQUANT_TILED_SUFFIX`](crate::models::quant_dispatch::KQUANT_TILED_SUFFIX)
/// tag from the start; `resolve_kquant_group` has validated the shape.
pub fn try_build_kquant_quantized_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    mode: PerLayerMode,
    layout: KQuantLayout,
    family: &str,
) -> Result<Option<QuantizedLinear>> {
    let Some(group) = crate::models::quant_dispatch::resolve_kquant_group(
        params, key_prefix, mode, layout, 2, family,
    )?
    else {
        return Ok(None);
    };
    let mode_string = group.mode_string();
    Ok(Some(QuantizedLinear::new(
        group.weight,
        group.scales,
        Some(group.biases),
        None,
        group.group_size,
        group.bits,
        mode_string,
    )))
}

/// [`try_build_kquant_quantized_linear`] followed by the Tiled64 repack
/// ([`QuantizedLinear::tile_kquant_layout`]) when
/// [`kquant_tiled_enabled`](crate::models::quant_dispatch::kquant_tiled_enabled)
/// (a Metal host) and the checkpoint stored the tensor row-major. When the
/// projection did tile here,
/// its `key_prefix` is pushed onto `tiled`: the repack evaluates the tiled
/// copies, so the loader's row-major `{key_prefix}.weight/.scales/.biases` in
/// `params` are now dead weight it should drop with
/// [`release_tiled_kquant_sources`] once the layer is installed — otherwise
/// both layouts stay resident until the loader's map goes away and the load
/// peak is twice the model (37 GB for an 18 GB Qwen3.8-27B). Projections that
/// stay row-major are not recorded: those lazily mmapped originals still need
/// the loader's final materialization pass.
///
/// A tensor the checkpoint already stores tiled (`layout == Tiled64`, the
/// `"layout": "t64"` config marker) is built tiled directly — no permute and
/// no second copy. Its mmapped arrays are materialized here and the prefix is
/// recorded in `tiled` all the same, so the loader releases the map entries
/// once the layer is installed: the row merges that follow (`concat_rows` for
/// q|k|v, gate|up, qkvz|ba) evaluate a merged copy and drop the per-projection
/// arrays, and an original left in the map would keep that copy's source
/// resident until the loader returns (measured: 21.6 GB peak instead of
/// 17.0 GB on Qwen3.8-27B). Eager per-projection evaluation is the same work
/// the loader's final chunked pass would do, three small arrays at a time.
pub fn try_build_kquant_quantized_linear_tiled(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    mode: PerLayerMode,
    layout: KQuantLayout,
    family: &str,
    tiled: &mut Vec<String>,
) -> Result<Option<QuantizedLinear>> {
    try_build_kquant_quantized_linear_tiled_with_host_policy(
        params, key_prefix, mode, layout, family, tiled, false,
    )
}

/// Like [`try_build_kquant_quantized_linear_tiled`], but when
/// `preserve_host_backed` is `true` on a CUDA host and the built projection
/// already holds settled CUDA host-backed storage (`device < 0`), skips the
/// load-time Tiled64 repack so overflow weights stay host-backed instead of
/// being materialized onto the GPU.
pub(crate) fn try_build_kquant_quantized_linear_tiled_with_host_policy(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    mode: PerLayerMode,
    layout: KQuantLayout,
    family: &str,
    tiled: &mut Vec<String>,
    preserve_host_backed: bool,
) -> Result<Option<QuantizedLinear>> {
    try_build_kquant_quantized_linear_tiled_with_options(
        params,
        key_prefix,
        mode,
        layout,
        family,
        tiled,
        preserve_host_backed,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_build_kquant_quantized_linear_tiled_with_options(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    mode: PerLayerMode,
    layout: KQuantLayout,
    family: &str,
    tiled: &mut Vec<String>,
    preserve_host_backed: bool,
    compact_q4k_uniform: bool,
) -> Result<Option<QuantizedLinear>> {
    let Some(mut ql) = try_build_kquant_quantized_linear(params, key_prefix, mode, layout, family)?
    else {
        return Ok(None);
    };
    match layout {
        KQuantLayout::Tiled64 => {
            ql.eval_packed_arrays("kquant t64 load")?;
            if compact_q4k_uniform {
                let _ = ql.try_compact_q4k_uniform()?;
            }
            tiled.push(key_prefix.to_string());
        }
        KQuantLayout::RowMajor => {
            if crate::models::quant_dispatch::kquant_mode_tiled_enabled(mode)
                && !(preserve_host_backed
                    && crate::accelerator::host_has_cuda()
                    && ql.has_settled_cuda_host_storage())
                && ql.tile_kquant_layout_with_compact(compact_q4k_uniform)?
            {
                tiled.push(key_prefix.to_string());
            }
        }
    }
    Ok(Some(ql))
}

/// [`try_build_quantized_linear`] followed by the Tiled64 repack into the
/// affine K-quant contract ([`QuantizedLinear::tile_kquant_layout`]:
/// `a4g64@t64` / `a8g64@t64`) on a Metal host
/// ([`kquant_tiled_enabled`](crate::models::quant_dispatch::kquant_tiled_enabled)),
/// the way every affine 2-D projection loads. The repack declines, leaving
/// MLX's row-major affine route, for a (bits, group) the kernels do not
/// carry, f16 companions (GGUF imports) or a shape that is not whole tiles
/// and super-blocks. The affine contract carries no calibration state, so a
/// site with a calibrated activation amax (`PerLayerQuant::input_amax`)
/// keeps MLX's route: its loader builds the plain projection instead of
/// calling this. When the projection did tile, `key_prefix` is pushed onto
/// `tiled` for [`release_tiled_kquant_sources`], as the K-quant twin does.
pub fn try_build_affine_quantized_linear_tiled(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    group_size: i32,
    bits: i32,
    tiled: &mut Vec<String>,
) -> Result<Option<QuantizedLinear>> {
    let Some(mut ql) = try_build_quantized_linear(params, key_prefix, group_size, bits) else {
        return Ok(None);
    };
    if crate::models::quant_dispatch::kquant_tiled_enabled() && ql.tile_kquant_layout()? {
        tiled.push(key_prefix.to_string());
    }
    Ok(Some(ql))
}

/// Row-major copies of a K-quant group's packed arrays as stored under
/// `prefix` in `params`, undoing the Tiled64 permutation when `layout` says
/// the checkpoint stored them tiled (the identity otherwise). For the readers
/// that consume packed bytes row-wise — dequantize for the MTPLX draft head,
/// row gathers — which the `_t64` kernels do not serve.
///
/// `Ok(None)` when `{prefix}.weight` is absent. Returns
/// `(weight, scales, Option<biases>)`; the arrays are lazy views the caller
/// evaluates as part of its own graph.
pub fn row_major_kquant_arrays(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    mode: PerLayerMode,
    layout: KQuantLayout,
) -> Result<Option<(MxArray, MxArray, Option<MxArray>)>> {
    use crate::models::quant_dispatch::{kquant_mode_params_for_scales, kquant_untile_rows};
    let Some(weight) = params.get(&format!("{prefix}.weight")) else {
        return Ok(None);
    };
    let Some(scales) = params.get(&format!("{prefix}.scales")) else {
        return Err(Error::from_reason(format!(
            "row_major_kquant_arrays: '{prefix}.scales' missing"
        )));
    };
    let biases = params.get(&format!("{prefix}.biases"));
    if layout == KQuantLayout::RowMajor {
        return Ok(Some((weight.clone(), scales.clone(), biases.cloned())));
    }
    // The `.scales` dtype picks the legacy expanded IQ3_S contract when the
    // artifact predates the packed form.
    let Some(kq) = kquant_mode_params_for_scales(mode, scales.dtype()?) else {
        return Err(Error::from_reason(format!(
            "row_major_kquant_arrays: '{prefix}' declares the Tiled64 layout but mode {mode:?} \
             is not a K-quant mode"
        )));
    };
    let Some(biases) = biases else {
        return Err(Error::from_reason(format!(
            "row_major_kquant_arrays: '{prefix}.biases' missing on a Tiled64 K-quant group"
        )));
    };
    Ok(Some((
        kquant_untile_rows(weight, i64::from(kq.bits))?,
        kquant_untile_rows(scales, i64::from(kq.scale_entries_per_super_block()))?,
        Some(kquant_untile_rows(
            biases,
            i64::from(kq.bias_entries_per_super_block),
        )?),
    )))
}

/// Drop the `.weight`/`.scales`/`.biases` of every prefix in `tiled` from the
/// loader's `params` without immediately calling `free_released_sources()`.
/// Returns `true` if any prefix was removed. Callers building layers in chunks
/// use this per layer and invoke `free_released_sources()` once per chunk to
/// avoid per-layer `cudaMemPoolTrimTo(0)` WDDM trims.
pub(crate) fn release_tiled_kquant_sources_deferred(
    params: &mut HashMap<String, MxArray>,
    tiled: &mut Vec<String>,
) -> bool {
    let released = !tiled.is_empty();
    for prefix in tiled.drain(..) {
        for suffix in ["weight", "scales", "biases"] {
            params.remove(&format!("{prefix}.{suffix}"));
        }
    }
    released
}

/// Drop the `.weight`/`.scales`/`.biases` of every prefix in `tiled` from the
/// loader's `params` (see [`try_build_kquant_quantized_linear_tiled`]); the
/// installed projections own the evaluated Tiled64 arrays (a permuted copy,
/// or the checkpoint's own `t64` arrays materialized). Call it only after the layer's dense-fallback
/// lookups are done, so a packed group whose peer is dense still fails loud
/// through `params.get` instead of silently skipping. Clears `tiled`.
pub fn release_tiled_kquant_sources(
    params: &mut HashMap<String, MxArray>,
    tiled: &mut Vec<String>,
) {
    if release_tiled_kquant_sources_deferred(params, tiled) {
        crate::array::memory::free_released_sources();
    }
}

/// Linear layer backed by a serialized quantized weight format.
///
/// Affine, MX/NVFP, and native GGUF K/IQ modes use packed weights and MLX
/// quantized_matmul; sym8 uses dedicated int8 kernels. Plain `fp8_e4m3` is the
/// intentionally non-native exception: it retains raw Uint8 checkpoint
/// storage, reconstructs BF16 once at load, and uses ordinary A16 matmul.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum QuantizedOutputLayout {
    #[default]
    Native,
    QGateBlock,
}

fn q_gate_block_permutation(num_heads: i32, head_dim: i32, output_rows: i64) -> Result<Vec<i32>> {
    if num_heads <= 0 || head_dim <= 0 {
        return Err(Error::from_reason(format!(
            "q/gate block layout requires positive num_heads/head_dim, got {num_heads}/{head_dim}"
        )));
    }
    let h = i64::from(num_heads);
    let d = i64::from(head_dim);
    let expected_rows = h
        .checked_mul(d)
        .and_then(|value| value.checked_mul(2))
        .ok_or_else(|| Error::from_reason("q/gate block row count overflow"))?;
    if output_rows != expected_rows {
        return Err(Error::from_reason(format!(
            "q/gate block layout expected {expected_rows} output rows for H={num_heads}, D={head_dim}, got {output_rows}"
        )));
    }
    if expected_rows > i64::from(i32::MAX) {
        return Err(Error::from_reason(format!(
            "q/gate block layout has too many output rows for int32 indices: {expected_rows}"
        )));
    }

    let mut permutation = Vec::with_capacity(expected_rows as usize);
    for part in 0..2i64 {
        for head in 0..h {
            for dim in 0..d {
                permutation.push((head * 2 * d + part * d + dim) as i32);
            }
        }
    }
    Ok(permutation)
}

/// The normal load path stores the pre-transposed `[K,N]` graph so decode
/// forwards can pass it directly to matmul, mirroring `nn::Linear::weight_t`.
/// `Source` is a compatibility fallback for the infallible public constructor:
/// if building the transpose graph fails, construction still succeeds and the
/// same error remains deferred until `forward()` as it was before the cache.
enum PlainFp8Weight {
    Transposed(MxArray),
    Source(MxArray),
}

impl PlainFp8Weight {
    fn as_array(&self) -> &MxArray {
        match self {
            Self::Transposed(weight) | Self::Source(weight) => weight,
        }
    }

    fn to_source_shape(&self) -> Result<MxArray> {
        match self {
            Self::Transposed(weight_t) => weight_t.transpose(Some(&[1, 0])),
            Self::Source(weight) => Ok(weight.clone()),
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn nbytes(&self) -> u64 {
        self.as_array().nbytes() as u64
    }
}

/// Per-segment FP32 outer scales for row-merged CUDA NVFP4 projections
/// (`num_segs in 1..=16`, strictly increasing `ends` ending at `out_features`).
#[derive(Clone)]
struct Nvfp4SegScales {
    /// Device-resident `Float32 [num_segs]` multiplicative outer scales.
    scales: MxArray,
    /// Device-resident `Int32 [num_segs]` strictly increasing segment row ends.
    ends: MxArray,
    /// Host metadata `(scale_f32, row_end)` for zero-sync `slice_rows` recovery
    /// and nested `concat_rows_slice` flattening.
    meta: std::sync::Arc<[(f32, i64)]>,
}

impl Nvfp4SegScales {
    fn from_meta(meta: Vec<(f32, i64)>) -> Result<Self> {
        if meta.is_empty() || meta.len() > 16 {
            return Err(Error::from_reason(format!(
                "Nvfp4SegScales requires 1..=16 segments, got {}",
                meta.len()
            )));
        }
        let mut scales_vec = Vec::with_capacity(meta.len());
        let mut ends_vec = Vec::with_capacity(meta.len());
        for &(s, end) in &meta {
            scales_vec.push(s);
            let end_i32 = i32::try_from(end).map_err(|_| {
                Error::from_reason(format!("Nvfp4SegScales segment end {end} exceeds i32"))
            })?;
            ends_vec.push(end_i32);
        }
        let mut scales = MxArray::from_float32(&scales_vec, &[meta.len() as i64])?;
        let mut ends = MxArray::from_int32(&ends_vec, &[meta.len() as i64])?;
        if crate::accelerator::cuda_ops_available() {
            let _ = scales.promote_cuda_device();
            let _ = ends.promote_cuda_device();
        }
        Ok(Self {
            scales,
            ends,
            meta: std::sync::Arc::from(meta),
        })
    }
}

/// Multiplicative outer scale for a quantized linear projection:
/// either a scalar `[1]` F32 value or per-segment FP32 outer scales for
/// row-merged CUDA NVFP4 projections. Boxed behind `Option<Box<OuterScale>>`
/// on [`QuantizedLinear`] so scalar and segmented modes are mutually exclusive
/// at the type level with zero inline size overhead.
#[derive(Clone)]
enum OuterScale {
    Scalar { array: MxArray, value: Option<f32> },
    Nvfp4Seg(Nvfp4SegScales),
}

impl OuterScale {
    /// Return the scalar F32 value without triggering a GPU sync when cached.
    fn scalar_value(&self) -> Result<Option<f32>> {
        match self {
            Self::Scalar { array, value } => {
                if let Some(v) = *value {
                    return Ok(Some(v));
                }
                let os_f32 = if array.dtype()? == crate::array::DType::Float32 {
                    array.clone()
                } else {
                    array.astype(crate::array::DType::Float32)?
                };
                Ok(Some(os_f32.to_float32()?[0]))
            }
            Self::Nvfp4Seg(_) => Ok(None),
        }
    }
}

/// CUDA-only lazily cached NVFP4 pre-swizzled 128x4 scales and BF16 `outer_scale` /
/// `bias` views, stored inside [`CudaLinearCache`].
struct Nvfp4CudaCache {
    swizzled_scales: std::sync::OnceLock<Option<MxArray>>,
    outer_scale_bf16: std::sync::OnceLock<Option<MxArray>>,
    bias_bf16: std::sync::OnceLock<Option<MxArray>>,
    /// Device-resident `Float32 [2]` `[s, s]` outer scale pair for fused
    /// `hy4::nvfp4_matmul_swiglu_stacked` when `gate` and `up` share one scalar `outer_scale`.
    swiglu_outer_scales_2: std::sync::OnceLock<Option<MxArray>>,
}

impl Nvfp4CudaCache {
    fn new() -> Self {
        Self {
            swizzled_scales: std::sync::OnceLock::new(),
            outer_scale_bf16: std::sync::OnceLock::new(),
            bias_bf16: std::sync::OnceLock::new(),
            swiglu_outer_scales_2: std::sync::OnceLock::new(),
        }
    }
}

/// CUDA-only per-projection transient caches, boxed behind a single `Option` on
/// `QuantizedLinear` (8-byte niche-optimized inline footprint, zero heap
/// allocation off CUDA).
struct CudaLinearCache {
    // Transient dense weights for K-quant prefill and DFlash2 verify batches.
    // Single-row AR decode or turn cleanup releases retained weights for
    // packed QMV.
    dense_prefill: std::sync::Mutex<Option<crate::accelerator::RetainedDenseWeight>>,
    // Lazily populated NVFP4 pre-swizzled 128x4 scales and BF16 `outer_scale`/
    // `bias` cache (`Some` iff `mode == NVFP4_MODE`).
    nvfp4: Option<Nvfp4CudaCache>,
}

pub struct QuantizedLinear {
    weight: MxArray, // Packed uint32 quantized weights [out, in_packed]
    scales: MxArray, // Quantization scales
    decode_sidecars: Option<Box<(MxArray, Option<MxArray>)>>,
    capture_input: Option<Box<(std::path::PathBuf, std::sync::OnceLock<()>)>>,
    biases: Option<MxArray>, // Affine biases or native K/IQ floating sidecars
    bias: Option<MxArray>,   // Linear bias (additive)
    outer_scale: Option<Box<OuterScale>>, // Optional scalar [1] or per-segment F32 outer scale (e.g. NVFP4)
    group_size: i32,
    bits: i32,
    mode: String, // affine, MX/NVFP, native GGUF K/IQ, fp8_e4m3, or sym8
    // Reconstructed BF16 weight for the plain E4M3 correctness fallback.
    // Normally the cached `[K,N]` transpose; `Some` iff mode == fp8_e4m3.
    fp8_dequant_weight: Option<PlainFp8Weight>,
    // sym8 scale: `Some` iff mode == "sym8". Decode/prefill consume the
    // checkpoint-native `self.weight` [N,K] directly.
    s_w: Option<MxArray>,
    // Per-tensor static FP8 (E4M3) activation scale (modelopt MaxCalibrator
    // amax), threaded from the layer's `config.json` quantization override via
    // `PerLayerQuant::input_amax`. `Some` only on calibrated mxfp8 attention/GDN
    // projections; `None` everywhere else. Carried here for a later task to
    // fake-quant activations to E4M3 for W8A8 numeric parity — forward does NOT
    // yet read it, so behaviour is unchanged while `None`.
    input_amax: Option<f32>,
    // The projection's normalized per-layer config key
    // (`normalize_per_layer_key(prefix)`), threaded at load so the
    // activation-amax calibration tap can bucket recorded `max|activation|` by
    // projection. `Some` on every projection built by the two `try_build_ql`
    // loaders (dense + MoE); `None` on test-fabricated / non-loader instances.
    // Read ONLY by the calibration tap in `forward` (gated by
    // `mode == MXFP8_MODE` + collector-enabled), so it never affects normal
    // inference.
    // The second tuple element is populated only by `concat_rows` when both
    // merged projections were calibration sites: the merge shares one input
    // activation, so `forward` records the same `max|x|` under both keys —
    // exactly what the two unmerged projections would have recorded. Boxed so
    // `MLPVariant::Quantized` stays under clippy's enum-size threshold.
    amax_keys: Option<Box<(String, Option<String>)>>,
    output_layout: QuantizedOutputLayout,
    hadamard: Option<HadamardTransform>,
    // CUDA-only transient dense prefill weights and lazily populated NVFP4
    // caches. `None` (zero allocation, 8-byte niche-optimized inline footprint
    // across all OSes) on Metal/CPU.
    cuda_cache: Option<Box<CudaLinearCache>>,
    // Splash weight planes of the same rows (`attach_planes`). Every change of
    // the packed arrays drops them: stale planes would compute another layer.
    planes: Option<Box<AttachedPlanes>>,
    // Exact symmetric Q8_0 (`mode == "affine", bits == 8, group_size == 32`, native Float16
    // `scales`, `biases` dropped because `biases == -128 * scales` was verified bit-exact at load).
    symmetric_q8: bool,
    // Lossless uniform-subblock compacted Q4_K (`mode == "q4k@t64"`): all 8 sub-blocks of
    // every 256-elem super-block share identical `(sc, m)`, so `biases` holds pre-baked
    // `[N, K/128]` Float32 `float2(d*sc, -dmin*m)` (8 B/256) and `scales` is replaced by a
    // 1-byte `[1]` Uint8 sentinel (saving 12 B/256 = 8.1% weight DRAM).
    q4k_uniform: bool,
    // When `true`, skip the trailing cast back to the activation dtype on mixed-dtype
    // affine `quantized_matmul` (preserving MLX's promoted dtype, e.g. FP32).
    preserve_promoted_dtype: bool,
    // True when this affine Q8_0 (bits=8, group_size=32) projection comes from
    // a checkpoint declaring `symmetric_zero_point == 128` (every group bias is
    // exact `-128 * scale`), enabling the faster `general_bias = false` path in
    // CUDA `q8_prefill_cuda` and Metal NAX BF16-I/O prefill.
    q8_symmetric_128: bool,
    // Pre-promotion native Float16 scales retained for symmetric Q8_0
    // (`q8_symmetric_128`) on Metal when `scales`/`biases` are promoted to
    // Float32 for M=1..=8 decode/verify (`mixed_projection_forward` /
    // `affine_bf16_matmul_few`), so NAX prefill (`M >= 9 && M <= 16384`) runs
    // `mlx_inkling2_q8_sym_matmul_bf16` directly on BF16 I/O with exact Float16
    // scales and zero `AsType(BF16->F32->BF16)` casts.
    q8_scales_f16: Option<MxArray>,
    // Cached result of `lane_tier_holds(k)`: packed `(k << 1) | holds` for
    // `0 <= k <= (i64::MAX >> 1)`, or `LANE_TIER_UNCACHED` (`i64::MIN`).
    // Invalidated whenever any field affecting lane-tier eligibility changes.
    lane_tier_cache: std::sync::atomic::AtomicI64,
}

const LANE_TIER_UNCACHED: i64 = i64::MIN;

/// `x` as the 2-D `[rows, k]` operand of a planes call when it holds one
/// DFlash2 verify's bf16 rows, with its leading shape.
fn verify_rows(x: &MxArray) -> Result<Option<(MxArray, Vec<i64>)>> {
    let ndim = x.ndim()?;
    if ndim < 2 || x.dtype()? != crate::array::DType::BFloat16 {
        return Ok(None);
    }
    let shape = x.shape()?.to_vec();
    let k = shape[ndim as usize - 1];
    if k <= 0 {
        return Ok(None);
    }
    let rows = x.size()? as i64 / k;
    if rows != i64::from(crate::utils::gguf_planes::TILE_ROWS) {
        return Ok(None);
    }
    Ok(Some((x.reshape(&[rows, k])?, shape)))
}

/// `lead` with its last dimension replaced by `last`.
fn with_last(lead: &[i64], last: i64) -> Vec<i64> {
    let mut shape = lead.to_vec();
    if let Some(end) = shape.last_mut() {
        *end = last;
    }
    shape
}

/// The planes format of a Tiled64 K-quant base mode.
fn planes_format_of_mode(base: &str) -> Option<u32> {
    use crate::utils::gguf_planes::{
        FMT_IQ3S, FMT_IQ4NL, FMT_IQ4XS, FMT_Q3K, FMT_Q4K, FMT_Q5K, FMT_Q6K,
    };
    Some(match base {
        "q4k" => FMT_Q4K,
        "iq4xs" => FMT_IQ4XS,
        "iq4nl" => FMT_IQ4NL,
        "q5k" => FMT_Q5K,
        "q6k" => FMT_Q6K,
        "q3k" => FMT_Q3K,
        "iq3s" => FMT_IQ3S,
        _ => return None,
    })
}

/// Routing observability for the sym8 forward (unit-test scope only):
/// counts how many sym8 forwards took the QMV (decode) vs GEMM (prefill)
/// kernel, so tests can assert the M-dispatch without relying on the two
/// kernels producing different bits.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub static SYM8_QMV_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub static SYM8_GEMM_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub static METAL_SYM_Q8_PREFILL_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// `MLX_SYM8_DEBUG=1` prints one line per sym8 forward with the chosen kernel
/// and the (M, K, N) shape — e2e dispatch evidence. Read once per process.
fn sym8_debug_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| match std::env::var("MLX_SYM8_DEBUG") {
        Ok(v) => !v.is_empty() && v != "0" && v != "false",
        Err(_) => false,
    })
}

pub(crate) fn mixed_affine_qmv_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("MLX_GEMMA4_MIXED_QMV").as_deref() {
        Ok("1") => true,
        Ok(_) => false,
        // Portable SIMD arithmetic; no architecture-specific instructions.
        // Dtype, pack, and shape guards below retain the general QMM fallback.
        #[cfg(target_os = "macos")]
        Err(_) => unsafe { sys::mlx_metal_is_available() },
        #[cfg(not(target_os = "macos"))]
        Err(_) => false,
    })
}

/// Parses `MLX_HY4_NVFP4_PREFILL_MODE` (`"auto"` -> `Auto`, `"bf16"` -> `Bf16Tc`,
/// `"fp4"` -> `CublasFp4`) for CUDA `QuantizedLinear` NVFP4 prefill dispatch.
fn parse_cuda_nvfp4_prefill_mode() -> crate::kernels::hy4::Nvfp4PrefillMode {
    use crate::kernels::hy4::Nvfp4PrefillMode;
    match std::env::var("MLX_HY4_NVFP4_PREFILL_MODE") {
        Ok(raw) => {
            let v = raw.trim();
            if v.eq_ignore_ascii_case("bf16")
                || v.eq_ignore_ascii_case("bf16tc")
                || v.eq_ignore_ascii_case("bf16_tc")
            {
                Nvfp4PrefillMode::Bf16Tc
            } else if v.eq_ignore_ascii_case("fp4")
                || v.eq_ignore_ascii_case("cublas")
                || v.eq_ignore_ascii_case("cublasfp4")
                || v.eq_ignore_ascii_case("cublas_fp4")
            {
                Nvfp4PrefillMode::CublasFp4
            } else {
                Nvfp4PrefillMode::Auto
            }
        }
        Err(_) => Nvfp4PrefillMode::Auto,
    }
}

/// Cached `MLX_HY4_NVFP4_PREFILL_MODE` lookup (read once per process in non-test
/// builds so hot-path forwards avoid `std::env::var` overhead).
pub(crate) fn cuda_nvfp4_prefill_mode() -> crate::kernels::hy4::Nvfp4PrefillMode {
    #[cfg(not(test))]
    {
        static MODE: std::sync::OnceLock<crate::kernels::hy4::Nvfp4PrefillMode> =
            std::sync::OnceLock::new();
        *MODE.get_or_init(parse_cuda_nvfp4_prefill_mode)
    }
    #[cfg(test)]
    {
        parse_cuda_nvfp4_prefill_mode()
    }
}

/// Parses `MLX_HY4_NVFP4_FP4_ACT` (`"0"` disables Blackwell FP4 activation
/// quantization, matching `hy4_nvfp4_fp4_act_enabled()` in `nvfp4.cpp`).
fn parse_cuda_nvfp4_fp4_act_env_enabled() -> bool {
    std::env::var("MLX_HY4_NVFP4_FP4_ACT").as_deref() != Ok("0")
}

/// Cached `MLX_HY4_NVFP4_FP4_ACT` lookup (read once per process in non-test
/// builds, matching `nvfp4.cpp`'s process-static flag).
pub(crate) fn cuda_nvfp4_fp4_act_env_enabled() -> bool {
    #[cfg(not(test))]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(parse_cuda_nvfp4_fp4_act_env_enabled)
    }
    #[cfg(test)]
    {
        parse_cuda_nvfp4_fp4_act_env_enabled()
    }
}

/// Parses `MLX_MXFP8_PREFILL_MODE` (`"auto"` -> `Auto`, `"bf16"` -> `Bf16Tc`,
/// `"cublas"` -> `CublasMxfp8`) for CUDA `QuantizedLinear` MXFP8 prefill dispatch.
/// Cached once per process so hot-path forwards avoid `std::env::var` overhead.
fn cuda_mxfp8_prefill_mode() -> crate::kernels::linear::Mxfp8PrefillMode {
    use crate::kernels::linear::Mxfp8PrefillMode;
    static MODE: std::sync::OnceLock<Mxfp8PrefillMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("MLX_MXFP8_PREFILL_MODE") {
        Ok(raw) => {
            let v = raw.trim();
            if v.eq_ignore_ascii_case("bf16")
                || v.eq_ignore_ascii_case("bf16tc")
                || v.eq_ignore_ascii_case("bf16_tc")
            {
                Mxfp8PrefillMode::Bf16Tc
            } else if v.eq_ignore_ascii_case("cublas")
                || v.eq_ignore_ascii_case("cublasmxfp8")
                || v.eq_ignore_ascii_case("cublas_mxfp8")
                || v.eq_ignore_ascii_case("mxfp8")
                || v.eq_ignore_ascii_case("fp8")
            {
                Mxfp8PrefillMode::CublasMxfp8
            } else {
                Mxfp8PrefillMode::Auto
            }
        }
        Err(_) => Mxfp8PrefillMode::Auto,
    })
}

/// Parses `MLX_MXFP8_CUBLAS_MIN_M` (default `128`, clamped to `>= 33`), matching
/// `mxfp8_cublas_min_m()` in `mlx_mxfp8_dense_cuda.cpp`.
fn cuda_mxfp8_cublas_min_m() -> i64 {
    static MIN_M: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *MIN_M.get_or_init(|| {
        std::env::var("MLX_MXFP8_CUBLAS_MIN_M")
            .ok()
            .and_then(|raw| raw.trim().parse::<i64>().ok())
            .unwrap_or(128)
            .max(33)
    })
}

impl QuantizedLinear {
    pub fn new(
        weight: MxArray,
        scales: MxArray,
        biases: Option<MxArray>,
        bias: Option<MxArray>,
        group_size: i32,
        bits: i32,
        mode: String,
    ) -> Self {
        let cuda_cache = Self::new_cuda_cache_slot(&mode);
        Self {
            weight,
            scales,
            decode_sidecars: None,
            capture_input: None,
            biases,
            bias,
            outer_scale: None,
            group_size,
            bits,
            mode,
            fp8_dequant_weight: None,
            s_w: None,
            input_amax: None,
            amax_keys: None,
            output_layout: QuantizedOutputLayout::Native,
            hadamard: None,
            cuda_cache,
            planes: None,
            symmetric_q8: false,
            q4k_uniform: false,
            preserve_promoted_dtype: false,
            q8_symmetric_128: false,
            q8_scales_f16: None,
            lane_tier_cache: std::sync::atomic::AtomicI64::new(LANE_TIER_UNCACHED),
        }
    }

    #[inline]
    fn invalidate_lane_tier_cache(&self) {
        self.lane_tier_cache
            .store(LANE_TIER_UNCACHED, std::sync::atomic::Ordering::Relaxed);
    }

    /// Attach a scalar `[1]` F32 multiplicative outer scale applied to the
    /// matmul output BEFORE any additive linear bias.
    pub fn with_outer_scale(mut self, outer_scale: MxArray) -> Self {
        self.planes = None;
        self.q8_scales_f16 = None;
        self.outer_scale = Some(Box::new(OuterScale::Scalar {
            array: outer_scale,
            value: None,
        }));
        self.reset_nvfp4_cuda_cache();
        self.invalidate_lane_tier_cache();
        self
    }

    /// Attach a scalar `[1]` F32 multiplicative outer scale along with its
    /// already-validated host `f32` value so downstream row merges
    /// (`concat_rows_slice`) never trigger `.to_float32()` GPU syncs.
    pub fn with_outer_scale_with_value(mut self, outer_scale: MxArray, value: f32) -> Self {
        self.planes = None;
        self.q8_scales_f16 = None;
        self.outer_scale = Some(Box::new(OuterScale::Scalar {
            array: outer_scale,
            value: Some(value),
        }));
        self.reset_nvfp4_cuda_cache();
        self.invalidate_lane_tier_cache();
        self
    }

    /// Optional scalar `[1]` F32 multiplicative outer scale.
    pub fn outer_scale(&self) -> Option<&MxArray> {
        match self.outer_scale.as_deref() {
            Some(OuterScale::Scalar { array: os, .. }) => Some(os),
            _ => None,
        }
    }

    /// Whether this projection is a plain NVFP4 (`mode == "nvfp4"`, `bits == 4`,
    /// `group_size == 16`, `biases == None`) linear layer.
    #[inline]
    pub fn is_nvfp4(&self) -> bool {
        self.mode == NVFP4_MODE
            && self.bits == NVFP4_BITS
            && self.group_size == NVFP4_GROUP_SIZE
            && self.biases.is_none()
    }

    /// Whether this row-merged CUDA NVFP4 projection carries per-segment outer scales.
    #[inline]
    pub fn has_nvfp4_seg_scales(&self) -> bool {
        matches!(self.outer_scale.as_deref(), Some(OuterScale::Nvfp4Seg(_)))
    }

    /// Device arrays `(seg_scales: f32 [S], seg_ends: i32 [S])` when carrying
    /// per-segment NVFP4 outer scales.
    #[inline]
    pub fn nvfp4_seg_scales_arrays(&self) -> Option<(&MxArray, &MxArray)> {
        match self.outer_scale.as_deref() {
            Some(OuterScale::Nvfp4Seg(seg)) => Some((&seg.scales, &seg.ends)),
            _ => None,
        }
    }

    #[inline]
    fn has_any_outer_scale(&self) -> bool {
        self.outer_scale.is_some()
    }

    /// Preserve MLX's promoted output dtype on mixed-dtype affine `quantized_matmul`
    /// instead of casting back to the input activation dtype.
    pub fn with_preserve_promoted_dtype(mut self, preserve: bool) -> Self {
        self.preserve_promoted_dtype = preserve;
        self
    }

    /// Whether this projection holds compacted symmetric Q8_0 weights (`bits=8, group_size=32`,
    /// native Float16 `scales`, `biases: None`, `w = scales * (q_u8 - 128)`).
    pub fn is_symmetric_q8(&self) -> bool {
        self.symmetric_q8
    }

    /// Verify exact symmetric Q8_0 (`mode == "affine"`, `bits == 8`, `group_size == 32`,
    /// `bias.is_none()`, Float16 `scales` & `biases` with `max(|biases + 128 * scales|) == 0`).
    /// When verified, drops `biases` completely (saving 75% sidecar DRAM/RAM vs F32 promotion)
    /// and keeps native Float16 `scales`.
    pub fn try_compact_symmetric_q8_f16(&mut self) -> Result<bool> {
        if self.symmetric_q8 {
            return Ok(true);
        }
        if self.mode != DEFAULT_QUANT_MODE
            || self.bits != 8
            || self.group_size != 32
            || self.bias.is_some()
            || self.has_any_outer_scale()
            || self.decode_sidecars.is_some()
            || !matches!(
                self.output_layout,
                QuantizedOutputLayout::Native | QuantizedOutputLayout::QGateBlock
            )
            || self.hadamard.is_some()
            || self.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || self.scales.dtype()? != crate::array::DType::Float16
            || self.weight.dtype()? != crate::array::DType::Uint32
        {
            return Ok(false);
        }
        let Some(ref biases) = self.biases else {
            return Ok(false);
        };
        if biases.dtype()? != crate::array::DType::Float16 {
            return Ok(false);
        }
        let expected_neg = self
            .scales
            .astype(crate::array::DType::Float32)?
            .mul_scalar(128.0)?;
        let diff = biases
            .astype(crate::array::DType::Float32)?
            .add(&expected_neg)?
            .abs()?
            .max(None, None)?;
        let max_err = diff.item_at_float32(0)?;
        if max_err != 0.0 {
            return Ok(false);
        }
        self.planes = None;
        self.biases = None;
        self.q8_scales_f16 = None;
        self.symmetric_q8 = true;
        self.invalidate_lane_tier_cache();
        Ok(true)
    }

    /// Compact a projection already declared exact symmetric Q8_0
    /// (`self.q8_symmetric_128 == true`, `mode == "affine"`, `bits == 8`,
    /// `group_size == 32`, native Float16 `scales`, `bias.is_none()`) by
    /// dropping `biases` completely with ZERO GPU evaluation and ZERO
    /// materialization of any lazy `.biases` graph node.
    pub fn compact_declared_symmetric_q8_f16(&mut self) -> Result<bool> {
        if self.symmetric_q8 {
            return Ok(true);
        }
        if !self.q8_symmetric_128
            || self.mode != DEFAULT_QUANT_MODE
            || self.bits != 8
            || self.group_size != 32
            || self.bias.is_some()
            || self.outer_scale.is_some()
            || self.decode_sidecars.is_some()
            || self.hadamard.is_some()
            || self.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || !matches!(
                self.output_layout,
                QuantizedOutputLayout::Native | QuantizedOutputLayout::QGateBlock
            )
            || self.scales.dtype()? != crate::array::DType::Float16
            || self.weight.dtype()? != crate::array::DType::Uint32
        {
            return Ok(false);
        }
        self.planes = None;
        self.biases = None;
        self.q8_scales_f16 = None;
        self.symmetric_q8 = true;
        self.invalidate_lane_tier_cache();
        Ok(true)
    }

    /// Verify exact symmetric Q8_0 (`mode == "affine"`, `bits == 8`, `group_size == 32`,
    /// Float16 `scales` & `biases` with `max(|biases + 128 * scales|) == 0`) and set
    /// `q8_symmetric_128 = true` WITHOUT dropping `biases`, keeping row-coupled
    /// transforms (`finalize_packed_q_gate_block`, `concat_rows`) compatible while
    /// enabling `general_bias = false` in CUDA `q8_prefill_cuda`.
    pub fn detect_q8_symmetric_128_f16(&mut self) -> Result<bool> {
        if self.q8_symmetric_128 || self.symmetric_q8 {
            return Ok(true);
        }
        if self.mode != DEFAULT_QUANT_MODE
            || self.bits != 8
            || self.group_size != 32
            || self.has_any_outer_scale()
            || self.decode_sidecars.is_some()
            || self.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || self.scales.dtype()? != crate::array::DType::Float16
            || self.weight.dtype()? != crate::array::DType::Uint32
            || self.scales.size()? == 0
        {
            return Ok(false);
        }
        let Some(ref biases) = self.biases else {
            return Ok(false);
        };
        if biases.dtype()? != crate::array::DType::Float16 {
            return Ok(false);
        }
        let expected_neg = self
            .scales
            .astype(crate::array::DType::Float32)?
            .mul_scalar(128.0)?;
        let diff = biases
            .astype(crate::array::DType::Float32)?
            .add(&expected_neg)?
            .abs()?
            .max(None, None)?;
        let max_err = diff.item_at_float32(0)?;
        if max_err != 0.0 {
            return Ok(false);
        }
        self.q8_symmetric_128 = true;
        Ok(true)
    }

    /// Repack a K-quant projection's `.weight`/`.scales`/`.biases` into the
    /// 64-row interleaved `Tiled64` layout (`mlx_kquant.h`) and tag `mode`
    /// with [`KQUANT_TILED_SUFFIX`](crate::models::quant_dispatch::KQUANT_TILED_SUFFIX),
    /// so `forward` reaches the `_t64` Metal kernels: a 64-column
    /// threadgroup then reads one contiguous run per 32-input step instead of
    /// 64 rows K/2 bytes apart (1.18-1.40x on the Qwen3.8 M = 8 verify
    /// shapes). The arrays keep their 2-D shape; the bytes are permuted in
    /// place and the row-major originals are released.
    ///
    /// `Ok(true)` when tiled (or already tiled). `Ok(false)` leaves the
    /// projection untouched: not a K-quant mode, a 3-D / expert weight,
    /// `N % 64 != 0`, `K % 256 != 0`, an MLX affine linear narrower than
    /// [`kquant_affine_tiled_shape`](crate::models::quant_dispatch::kquant_affine_tiled_shape),
    /// or a projection with a transform or non-native output layout (tile
    /// AFTER `finalize_packed_q_gate_block` is not required — that permutes
    /// whole tiles when `head_dim % 64 == 0`, see there).
    ///
    /// Row operations stay valid on a tiled projection only in whole tiles:
    /// [`concat_rows`](Self::concat_rows) (both sides tiled, both `N % 64`)
    /// and [`slice_rows`](Self::slice_rows) at 64-aligned bounds.
    pub fn tile_kquant_layout(&mut self) -> Result<bool> {
        self.tile_kquant_layout_impl(false, true, true)
    }

    pub(crate) fn tile_kquant_layout_with_compact(
        &mut self,
        compact_q4k_uniform: bool,
    ) -> Result<bool> {
        self.tile_kquant_layout_impl(false, true, compact_q4k_uniform)
    }

    /// [`tile_kquant_layout`](Self::tile_kquant_layout) without the affine
    /// shape rule: every tileable shape tiles. For a caller that gates the
    /// layout on its own measurements (the DFlash2 draft).
    pub fn tile_kquant_layout_any_shape(&mut self) -> Result<bool> {
        self.tile_kquant_layout_impl(false, false, true)
    }

    /// [`tile_kquant_layout`](Self::tile_kquant_layout) for a projection whose
    /// row count is not a whole number of tiles: the rows are first zero-padded
    /// to the next multiple of 64 (`.weight`, `.scales`, `.biases` and any
    /// linear `bias` all get zero rows), then tiled. A zero sub-scale with a
    /// zero super-scale decodes to exactly 0 in every K-quant mode — q4k/q5k
    /// `d*sc*q - dmin*m`, q6k/q3k `d*sc*(q-32)`, iq4xs/iq4nl `d*sc*grid[q]`
    /// (`KQScales` in `mlx_kquant.cpp` / `kquant.h`) — as does the affine
    /// contracts' zero scale and bias (`0*q + 0`), so the padded rows yield
    /// exactly-zero output columns and the real columns are untouched.
    ///
    /// The caller owns the consequence: `forward` returns the PADDED width and
    /// [`packed_out_features`](LinearProj::packed_out_features) reports it, so
    /// the consumer must slice its logical width off the output (the GDN
    /// `in_proj_ba`, N = 2 * num_v_heads = 96 on Qwen3.8, pads to 128 so it
    /// keeps merging with the tiled `in_proj_qkvz`). Same `Ok(false)` cases
    /// as the unpadded form except `N % 64 != 0`.
    pub fn tile_kquant_layout_padded(&mut self) -> Result<bool> {
        // The padded form exists to merge with an already-tiled neighbour
        // (the GDN `in_proj_ba`), which passed the shape rule itself.
        self.tile_kquant_layout_impl(true, false, true)
    }

    fn tile_kquant_layout_impl(
        &mut self,
        pad_rows: bool,
        affine_shape_rule: bool,
        compact_q4k_uniform: bool,
    ) -> Result<bool> {
        self.planes = None;
        use crate::models::quant_dispatch::{
            KQUANT_TILE_ROWS, KQUANT_TILED_SUFFIX, kquant_affine_mode_params,
            kquant_affine_tiled_shape, kquant_mode_params_for_scales, kquant_tile_rows,
            kquant_tileable, parse_mode_str, split_kquant_layout,
        };
        let (base, already) = split_kquant_layout(&self.mode);
        if already {
            return Ok(true);
        }
        let kq = if base == DEFAULT_QUANT_MODE {
            // An MLX affine linear reads through the affine K-quant contract
            // (`a<bits>g<group>`) when the kernels carry its (bits, group)
            // and its companions are the bfloat16 the contract stores.
            let Some(kq) = kquant_affine_mode_params(self.bits, self.group_size) else {
                return Ok(false);
            };
            let biases_dtype = self.biases.as_ref().map(|b| b.dtype()).transpose()?;
            if self.scales.dtype()? != kq.scales_dtype || biases_dtype != Some(kq.biases_dtype) {
                return Ok(false);
            }
            // The affine contract carries no calibration state: a linear with
            // an activation amax (static FP8 fake-quant) or amax keys keeps
            // MLX's affine route, where those are honoured.
            if self.input_amax.is_some() || self.amax_keys.is_some() {
                return Ok(false);
            }
            // Below the measured break-even width MLX's own route is as fast
            // or faster; the linear stays row-major.
            if affine_shape_rule && self.weight.ndim()? == 2 {
                let shape = self.weight.shape()?;
                if !kquant_affine_tiled_shape(shape[0], shape[1] * 32 / i64::from(self.bits)) {
                    return Ok(false);
                }
            }
            kq
        } else {
            let Some(mode) = parse_mode_str(Some(base)) else {
                return Ok(false);
            };
            // `None` for every non-K-quant mode. The `.scales` dtype picks
            // the legacy expanded IQ3_S contract (`iq3s8`) for an artifact
            // that predates the packed form; its `bits` must agree with the
            // projection's.
            let Some(kq) = kquant_mode_params_for_scales(mode, self.scales.dtype()?) else {
                return Ok(false);
            };
            if kq.bits != self.bits {
                return Err(Error::from_reason(format!(
                    "tile_kquant_layout: {base} projection carries bits={} but the {} contract \
                     its .scales dtype selects has bits={} — config/tensor disagreement",
                    self.bits, kq.mode_str, kq.bits
                )));
            }
            kq
        };
        if self.output_layout != QuantizedOutputLayout::Native
            || self.has_any_outer_scale()
            || self.hadamard.is_some()
            || self.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || self.decode_sidecars.is_some()
        {
            return Ok(false);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(false);
        };
        let shape = self.weight.shape()?;
        if shape.len() != 2 || self.scales.ndim()? != 2 || biases.ndim()? != 2 {
            return Ok(false);
        }
        let n = shape[0];
        let k = shape[1] * 32 / i64::from(self.bits);
        let padded_n = (n + KQUANT_TILE_ROWS - 1) / KQUANT_TILE_ROWS * KQUANT_TILE_ROWS;
        if !kquant_tileable(padded_n, k) || (padded_n != n && !pad_rows) {
            return Ok(false);
        }
        // Codes interleave per 32-value unit (`bits` words); the companions
        // per super-block: `scale_entries_per_super_block` entries of
        // `.scales` (q2k/q4k/q5k: (sc, m) pairs; the grid formats their
        // companion bytes; the rest one byte; IQ4_NL: one group; the affine
        // kinds one bfloat16 per group), `bias_entries_per_super_block`
        // entries of `.biases` ((d, dmin) pairs, d alone, or the affine
        // kinds' bfloat16 per group).
        let scale_entries = i64::from(kq.scale_entries_per_super_block());
        let per_super = i64::from(kq.bias_entries_per_super_block);
        // Zero rows appended to a row-major `[n, cols]` array (`padded_n - n`
        // of them); the identity when the row count is already whole tiles.
        let pad = |a: &MxArray| -> Result<MxArray> {
            if padded_n == n {
                return Ok(a.clone());
            }
            let cols = a.shape()?[1];
            let zeros = MxArray::zeros(&[padded_n - n, cols], Some(a.dtype()?))?;
            MxArray::concatenate(a, &zeros, 0)
        };
        let weight = kquant_tile_rows(&pad(&self.weight)?, i64::from(self.bits))?;
        let scales = kquant_tile_rows(&pad(&self.scales)?, scale_entries)?;
        let biases = kquant_tile_rows(&pad(biases)?, per_super)?;
        let bias = match (&self.bias, padded_n == n) {
            (Some(b), false) => Some(MxArray::concatenate(
                b,
                &MxArray::zeros(&[padded_n - n], Some(b.dtype()?))?,
                0,
            )?),
            (b, _) => b.clone(),
        };
        let mut pending = vec![&weight, &scales, &biases];
        pending.extend(bias.as_ref());
        MxArray::eval_arrays_with_context(&pending, "tile_kquant_layout")?;
        self.weight = weight;
        self.scales = scales;
        self.biases = Some(biases);
        self.bias = bias;
        self.q8_scales_f16 = None;
        self.mode = format!("{}{KQUANT_TILED_SUFFIX}", kq.mode_str);
        self.clear_cuda_dense_prefill();
        self.reset_nvfp4_cuda_cache();
        self.invalidate_lane_tier_cache();
        if compact_q4k_uniform && self.mode == "q4k@t64" {
            let _ = self.try_compact_q4k_uniform()?;
        }
        Ok(true)
    }

    /// Whether this `q4k@t64` projection was compacted into the lossless uniform
    /// sub-block form (`biases` is `[N, K/128]` Float32 `(d*sc, -dmin*m)` and
    /// `scales` is a 1-byte Uint8 sentinel).
    pub fn is_q4k_uniform(&self) -> bool {
        self.q4k_uniform
    }

    fn q4k_uniform_backend_supported() -> bool {
        if std::env::var_os("MLX_KQUANT_Q4K_UNIFORM")
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        {
            return false;
        }
        if crate::accelerator::cuda_ops_available() {
            crate::kernels::inkling2::sm80_available()
        } else {
            #[cfg(target_os = "macos")]
            {
                // SAFETY: nullary Metal Apple10+ capability query.
                unsafe { sys::mlx_kquant_q4k_matrix_nax_supported() }
            }
            #[cfg(not(target_os = "macos"))]
            {
                false
            }
        }
    }

    fn q4k_uniform_candidate_dims(&self) -> Result<Option<(i64, i64)>> {
        if self.q4k_uniform
            || self.mode != "q4k@t64"
            || self.bits != 4
            || self.group_size != 32
            || self.output_layout != QuantizedOutputLayout::Native
            || self.has_any_outer_scale()
            || self.hadamard.is_some()
            || self.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || self.decode_sidecars.is_some()
            || self.planes.is_some()
            || self.has_settled_cuda_host_storage()
        {
            return Ok(None);
        }
        use crate::array::DType;
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        if self.weight.dtype()? != DType::Uint32
            || self.scales.dtype()? != DType::Uint8
            || biases.dtype()? != DType::Float16
        {
            return Ok(None);
        }
        let w_shape = self.weight.shape()?;
        let s_shape = self.scales.shape()?;
        let b_shape = biases.shape()?;
        if w_shape.len() != 2 || s_shape.len() != 2 || b_shape.len() != 2 {
            return Ok(None);
        }
        let n = w_shape[0];
        let k = w_shape[1] * 8;
        if n <= 0 || n % 64 != 0 || k <= 0 || k % 256 != 0 {
            return Ok(None);
        }
        if s_shape[0] != n || s_shape[1] != k / 16 || b_shape[0] != n || b_shape[1] != k / 128 {
            return Ok(None);
        }
        Ok(Some((n, k)))
    }

    /// Batched lossless load-time compaction for `q4k@t64` projections whose 8
    /// sub-blocks per 256-element super-block carry identical `(sc, m)` pairs.
    ///
    /// Executes in **2 GPU evaluations total** across the whole batch (instead
    /// of `2 * linears.len()` serial GPU syncs):
    /// 1. Phase 1: builds lazy `max_diff` `[1]` u8 scalars for every candidate
    ///    linear and evaluates ALL of them in ONE `MxArray::eval_arrays_with_context`.
    /// 2. Phase 2: reuses ONE shared `[1.0f32, -1.0f32]` sign array and ONE
    ///    shared `[1]` u8 sentinel, builds lazy `uniform_biases` for every
    ///    confirmed-uniform linear, evaluates ALL of them in ONE
    ///    `MxArray::eval_arrays_with_context(..., "q4k_uniform_compact")`, and
    ///    swaps them in place.
    ///
    /// Returns the number of projections compacted.
    pub fn try_compact_q4k_uniform_batch(linears: &mut [&mut QuantizedLinear]) -> Result<usize> {
        if linears.is_empty() || !Self::q4k_uniform_backend_supported() {
            return Ok(0);
        }
        use crate::array::DType;

        // Phase 1: build lazy scalar `max_diff` across all candidate linears.
        let mut phase1: Vec<(usize, i64, i64, MxArray)> = Vec::with_capacity(linears.len());
        for (idx, ql) in linears.iter().enumerate() {
            let Some((n, k)) = ql.q4k_uniform_candidate_dims()? else {
                continue;
            };
            // In Tiled64 layout, `scales` is `[N/64, K/256, 64, 16]` u8 where
            // each 16-byte super-block holds 8 `(sc, m)` pairs `[8, 2]`.
            let total_sb = n * (k / 256);
            let s3 = ql.scales.reshape(&[total_sb, 8, 2])?;
            let s_min = s3.min(Some(&[1]), Some(false))?;
            let s_max = s3.max(Some(&[1]), Some(false))?;
            let max_diff = s_max.sub(&s_min)?.max(None, Some(false))?;
            phase1.push((idx, n, k, max_diff));
        }
        if phase1.is_empty() {
            return Ok(0);
        }
        {
            let diff_refs: Vec<&MxArray> = phase1.iter().map(|(_, _, _, d)| d).collect();
            MxArray::eval_arrays_with_context(&diff_refs, "q4k_uniform_check")?;
        }
        let mut confirmed: Vec<(usize, i64, i64)> = Vec::with_capacity(phase1.len());
        for (idx, n, k, max_diff) in phase1 {
            if max_diff.to_uint8()?.first().copied().unwrap_or(1) == 0 {
                confirmed.push((idx, n, k));
            }
        }
        if confirmed.is_empty() {
            return Ok(0);
        }

        // Phase 2: pre-bake `[float(d) * float(sc0), -(float(dmin) * float(m0))]`
        // for every confirmed-uniform linear in ONE batched GPU evaluation,
        // reusing ONE shared sign array and ONE shared 1-byte sentinel.
        let sign = MxArray::from_float32(&[1.0f32, -1.0f32], &[1, 2])?;
        let sentinel = MxArray::zeros(&[1], Some(DType::Uint8))?;
        let mut phase2: Vec<(usize, MxArray)> = Vec::with_capacity(confirmed.len());
        for &(idx, n, k) in &confirmed {
            let ql = &*linears[idx];
            let Some(biases) = ql.biases.as_ref() else {
                continue;
            };
            let total_sb = n * (k / 256);
            let s0 = ql
                .scales
                .reshape(&[total_sb, 8, 2])?
                .slice_axis(1, 0, 1)?
                .squeeze(Some(&[1]))?;
            let uniform_biases = biases
                .reshape(&[total_sb, 2])?
                .astype(DType::Float32)?
                .mul(&s0.astype(DType::Float32)?)?
                .mul(&sign)?
                .reshape(&[n, k / 128])?;
            phase2.push((idx, uniform_biases));
        }
        if phase2.is_empty() {
            return Ok(0);
        }
        {
            let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(phase2.len() + 1);
            for (_, ub) in &phase2 {
                eval_refs.push(ub);
            }
            eval_refs.push(&sentinel);
            MxArray::eval_arrays_with_context(&eval_refs, "q4k_uniform_compact")?;
        }
        let count = phase2.len();
        for (idx, uniform_biases) in phase2 {
            let ql = &mut *linears[idx];
            ql.scales = sentinel.clone();
            ql.biases = Some(uniform_biases);
            ql.q4k_uniform = true;
            ql.planes = None;
            ql.invalidate_lane_tier_cache();
        }
        Ok(count)
    }

    /// Lossless load-time compaction for `q4k@t64` projections whose 8
    /// sub-blocks per 256-element super-block carry identical `(sc, m)` pairs.
    ///
    /// Pre-bakes `float2(float(d) * float(sc), -(float(dmin) * float(m)))` into
    /// `self.biases` (`[N, K/128]` Float32 = 8 B/256) and replaces `self.scales`
    /// (`16 B/256`) with a 1-byte `[1]` Uint8 sentinel (saving 12 B/256 = 8.1%
    /// weight DRAM). Gated on Apple10+ Metal 4 NAX or CUDA SM >= 80 support and
    /// disabled when `MLX_KQUANT_Q4K_UNIFORM=0`. Returns `Ok(true)` if compacted.
    pub fn try_compact_q4k_uniform(&mut self) -> Result<bool> {
        Ok(Self::try_compact_q4k_uniform_batch(&mut [self])? > 0)
    }

    /// Whether the packed arrays are in the Tiled64 layout.
    pub fn is_kquant_tiled(&self) -> bool {
        crate::models::quant_dispatch::split_kquant_layout(&self.mode).1
    }

    /// Materialize the packed `.weight`/`.scales`/`.biases` (and linear bias)
    /// now — for a projection built straight from lazily mmapped checkpoint
    /// arrays whose map entries the loader is about to release.
    pub fn eval_packed_arrays(&self, context: &str) -> Result<()> {
        let mut pending = vec![&self.weight, &self.scales];
        pending.extend(self.biases.as_ref());
        pending.extend(self.bias.as_ref());
        match self.outer_scale.as_deref() {
            Some(OuterScale::Scalar { array: os, .. }) => pending.push(os),
            Some(OuterScale::Nvfp4Seg(seg)) => {
                pending.push(&seg.scales);
                pending.push(&seg.ends);
            }
            None => {}
        }
        pending.extend(self.q8_scales_f16.as_ref());
        MxArray::eval_arrays_with_context(&pending, context)
    }

    /// Whether any backing tensor of this projection is already settled in
    /// CUDA host-backed memory (`device < 0`), without evaluating lazy arrays.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_settled_cuda_host_storage(&self) -> bool {
        self.has_settled_cuda_host_storage_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_settled_cuda_host_storage(&self) -> bool {
        self.has_settled_cuda_host_storage_inner()
    }

    fn has_settled_cuda_host_storage_inner(&self) -> bool {
        self.weight.is_settled_cuda_host()
            || self.scales.is_settled_cuda_host()
            || self
                .biases
                .as_ref()
                .is_some_and(MxArray::is_settled_cuda_host)
            || self.s_w.as_ref().is_some_and(MxArray::is_settled_cuda_host)
            || self
                .bias
                .as_ref()
                .is_some_and(MxArray::is_settled_cuda_host)
            || self.outer_scale.as_deref().is_some_and(|os| match os {
                OuterScale::Scalar { array: arr, .. } => arr.is_settled_cuda_host(),
                OuterScale::Nvfp4Seg(seg) => {
                    seg.scales.is_settled_cuda_host() || seg.ends.is_settled_cuda_host()
                }
            })
            || self
                .q8_scales_f16
                .as_ref()
                .is_some_and(MxArray::is_settled_cuda_host)
    }

    /// Cast affine-mode `scales`/`biases`/`bias` f16→`target` once at load.
    /// Only f16 operands move: f32 GGUF-adjacent sidecars are already at the
    /// promote path's dtype and bf16 companions (the `a<bits>g64` contract)
    /// are left alone.
    fn promote_affine_sidecars(
        &mut self,
        target: crate::array::DType,
        preserve_host_backed: bool,
    ) -> Result<()> {
        if self.mode != DEFAULT_QUANT_MODE {
            return Ok(());
        }
        self.planes = None;
        let host_backed = preserve_host_backed && self.has_settled_cuda_host_storage();
        let cast_sidecar = |arr: &MxArray| -> Result<MxArray> {
            if host_backed || (preserve_host_backed && arr.is_settled_cuda_host()) {
                let out = arr.astype_cpu(target)?;
                out.eval();
                Ok(out)
            } else {
                arr.astype(target)
            }
        };
        if self.scales.dtype()? == crate::array::DType::Float16 {
            if target == crate::array::DType::Float32
                && self.q8_symmetric_128
                && self.bits == 8
                && self.group_size == 32
                && self.bias.is_none()
                && self.outer_scale.is_none()
                && crate::accelerator::host_has_metal()
            {
                self.q8_scales_f16 = Some(self.scales.clone());
            } else {
                self.q8_scales_f16 = None;
            }
            self.scales = cast_sidecar(&self.scales)?;
        } else if target != crate::array::DType::Float32 {
            self.q8_scales_f16 = None;
        }
        if let Some(b) = &self.biases
            && b.dtype()? == crate::array::DType::Float16
        {
            self.biases = Some(cast_sidecar(b)?);
        }
        if let Some(b) = &self.bias
            && b.dtype()? == crate::array::DType::Float16
        {
            self.bias = Some(cast_sidecar(b)?);
        }
        self.invalidate_lane_tier_cache();
        Ok(())
    }

    /// Cast affine-mode `scales`/`biases`/`bias` f16→f32 once at load. With
    /// bf16/f32 activations `quantized_matmul` promotes the whole call to f32
    /// anyway (`promote_types(bf16, f16)`), so the kernel receives f32
    /// sidecars either way — pre-casting is bit-identical while removing two
    /// per-forward `AsType` dispatches (three when a linear bias is present).
    /// Skipped under f16 compute: native f16 sidecars already match the
    /// activation and hoisting would flip the call to the f32 promote path.
    pub fn promote_affine_sidecars_to_f32(
        &mut self,
        compute_dtype: crate::array::DType,
    ) -> Result<()> {
        self.promote_affine_sidecars_to_f32_with_host_policy(compute_dtype, false)
    }

    pub(crate) fn promote_affine_sidecars_to_f32_with_host_policy(
        &mut self,
        compute_dtype: crate::array::DType,
        preserve_host_backed: bool,
    ) -> Result<()> {
        if compute_dtype == crate::array::DType::Float16 {
            return Ok(());
        }
        self.promote_affine_sidecars(crate::array::DType::Float32, preserve_host_backed)
    }

    /// Cast affine-mode `scales`/`biases`/`bias` f16→bf16 once at load, for
    /// the CLEF decision path whose residual stream is pinned to bf16
    /// (`Qwen35Inner::decide_clef`). With bf16 sidecars an affine
    /// `quantized_matmul` stays in the bf16 kernel tier (`promote_types(bf16,
    /// bf16)`); measured on gen 17 this runs the bf16 nax kernels at ~0.36ms
    /// per projection QMM where the f32-promote path pays ~0.62ms at
    /// tf32-rate. Unlike the f32 hoist this changes the dequant arithmetic —
    /// scale/bias are read in bf16 — so it is scoped to the clef loader,
    /// which validated the drift against its bf16 ground truth.
    pub fn promote_affine_sidecars_to_bf16(&mut self) -> Result<()> {
        self.promote_affine_sidecars_to_bf16_with_host_policy(false)
    }

    pub(crate) fn promote_affine_sidecars_to_bf16_with_host_policy(
        &mut self,
        preserve_host_backed: bool,
    ) -> Result<()> {
        self.promote_affine_sidecars(crate::array::DType::BFloat16, preserve_host_backed)
    }

    /// Row-concatenate two quantized projections into one `[N1+N2, K]`
    /// projection that shares a single quantized-matmul dispatch. Packed
    /// weights, scales, and biases are all row-indexed, so the merge is
    /// value-identical to running the two projections and concatenating their
    /// outputs.
    ///
    /// Returns `Ok(None)` when the pair cannot share a dispatch: different
    /// mode/bits/group_size/K, a one-sided `biases`/`bias` presence, or any
    /// per-projection feature that a merged matrix cannot express (hadamard
    /// input transform, FP8 fallback storage, sym8 scale, unequal
    /// `input_amax`, non-native output layout).
    ///
    /// Calibration taps (`amax_keys`) do NOT block the merge: the merged
    /// projection keeps up to two keys and records the shared input under
    /// each, which reproduces the unmerged recordings exactly.
    pub fn concat_rows(&self, other: &QuantizedLinear) -> Result<Option<QuantizedLinear>> {
        let mut pending_eval = Vec::new();
        let merged = self.concat_rows_deferred(other, &mut pending_eval)?;
        if !pending_eval.is_empty() {
            let refs: Vec<&MxArray> = pending_eval.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "quantized_linear_concat_rows")?;
        }
        Ok(merged)
    }

    /// Deferred variant of [`Self::concat_rows`] that builds the concatenated
    /// `weight`, `scales`, `biases`, and `bias` arrays without triggering
    /// per-tensor `.eval()` syncs, pushing all new arrays onto `pending_eval`
    /// so the caller can materialize many layers in one batched eval.
    pub fn concat_rows_deferred(
        &self,
        other: &QuantizedLinear,
        pending_eval: &mut Vec<MxArray>,
    ) -> Result<Option<QuantizedLinear>> {
        Self::concat_rows_slice(&[self, other], pending_eval)
    }

    /// Row-concatenate two or more compatible quantized projections along
    /// axis 0 in a single `concatenate_many` per field (avoiding intermediate
    /// buffers for 3-way Q+K+V merges), pushing all newly constructed arrays
    /// onto `pending_eval` without evaluating them immediately.
    pub fn concat_rows_slice(
        layers: &[&QuantizedLinear],
        pending_eval: &mut Vec<MxArray>,
    ) -> Result<Option<QuantizedLinear>> {
        if layers.len() < 2 {
            return Ok(None);
        }
        let first = layers[0];

        // Collect deduplicated calibration keys; refuse if any source is
        // already merged or if more than two distinct keys would be needed.
        let mut unique_keys: Vec<String> = Vec::new();
        for l in layers {
            if let Some(k) = &l.amax_keys {
                if k.1.is_some() {
                    return Ok(None);
                }
                if !unique_keys.contains(&k.0) {
                    if unique_keys.len() >= 2 {
                        return Ok(None);
                    }
                    unique_keys.push(k.0.clone());
                }
            }
        }
        let mut keys_iter = unique_keys.into_iter();
        let amax_keys = keys_iter.next().map(|k0| Box::new((k0, keys_iter.next())));

        let concat_axis0 = |parts: Vec<&MxArray>| -> Result<MxArray> {
            if parts.len() == 2 {
                MxArray::concatenate(parts[0], parts[1], 0)
            } else {
                MxArray::concatenate_many(parts, Some(0))
            }
        };

        // CUDA Sym8 row-merge branch (gate+up -> gate_up, k+v -> kv_proj, q+k+v -> qkv_proj).
        // Gated on `cuda_sym8_available()` so macOS Metal and pre-Ampere CUDA behavior is untouched.
        if crate::accelerator::cuda_sym8_available()
            && let Some(s_ws) = layers
                .iter()
                .map(|l| l.s_w.as_ref())
                .collect::<Option<Vec<&MxArray>>>()
        {
            let first_w_shape = first.weight.shape()?;
            if first_w_shape.len() != 2 {
                return Ok(None);
            }
            let k_cols = first_w_shape[1];
            let first_bias_dtype = first.bias.as_ref().map(MxArray::dtype).transpose()?;

            for (l, &s_w) in layers.iter().zip(s_ws.iter()) {
                if l.preserve_promoted_dtype != first.preserve_promoted_dtype
                    || l.mode != SYM8_MODE
                    || l.bits != first.bits
                    || l.group_size != first.group_size
                    || l.output_layout != QuantizedOutputLayout::Native
                    || l.input_amax.is_some()
                    || l.fp8_dequant_weight.is_some()
                    || l.biases.is_some()
                    || l.decode_sidecars.is_some()
                    || l.outer_scale.is_some()
                    || l.capture_input.is_some()
                    || !first.sym8_hadamard_compatible_with(l)?
                {
                    return Ok(None);
                }
                let w_shape = l.weight.shape()?;
                let s_shape = s_w.shape()?;
                if w_shape.len() != 2
                    || w_shape[1] != k_cols
                    || s_shape.len() != 1
                    || s_shape[0] != w_shape[0]
                    || l.weight.dtype()? != crate::array::DType::Int8
                    || s_w.dtype()? != crate::array::DType::Float32
                {
                    return Ok(None);
                }
                match (&l.bias, first_bias_dtype) {
                    (Some(b), Some(expected_dtype)) => {
                        if b.dtype()? != expected_dtype || b.shape()?.as_ref() != [w_shape[0]] {
                            return Ok(None);
                        }
                    }
                    (None, None) => {}
                    _ => return Ok(None),
                }
            }

            let weight = concat_axis0(layers.iter().map(|l| &l.weight).collect())?;
            let s_w = concat_axis0(s_ws)?;
            let bias = if let Some(parts) = layers
                .iter()
                .map(|l| l.bias.as_ref())
                .collect::<Option<Vec<&MxArray>>>()
            {
                Some(concat_axis0(parts)?)
            } else {
                None
            };
            pending_eval.push(weight.clone());
            pending_eval.push(s_w.clone());
            if let Some(ref b) = bias {
                pending_eval.push(b.clone());
            }
            return Ok(Some(QuantizedLinear {
                weight,
                scales: s_w.clone(),
                decode_sidecars: None,
                capture_input: None,
                biases: None,
                bias,
                outer_scale: None,
                group_size: first.group_size,
                bits: first.bits,
                mode: first.mode.clone(),
                fp8_dequant_weight: None,
                s_w: Some(s_w),
                input_amax: None,
                amax_keys,
                output_layout: QuantizedOutputLayout::Native,
                hadamard: first.hadamard.clone(),
                cuda_cache: Self::new_cuda_cache_slot(&first.mode),
                planes: None,
                symmetric_q8: false,
                q4k_uniform: false,
                preserve_promoted_dtype: first.preserve_promoted_dtype,
                q8_symmetric_128: false,
                q8_scales_f16: None,
                lane_tier_cache: std::sync::atomic::AtomicI64::new(LANE_TIER_UNCACHED),
            }));
        }

        let first_w_shape = first.weight.shape()?;
        if first_w_shape.len() != 2 {
            return Ok(None);
        }
        let k_cols = first_w_shape[1];
        let first_w_dtype = first.weight.dtype()?;
        let first_s_dtype = first.scales.dtype()?;
        let first_biases_dtype = first.biases.as_ref().map(MxArray::dtype).transpose()?;
        let first_bias_dtype = first.bias.as_ref().map(MxArray::dtype).transpose()?;
        let all_nvfp4 = first.is_nvfp4();
        let any_outer_scale = layers.iter().any(|l| l.has_any_outer_scale());
        if any_outer_scale && !all_nvfp4 {
            return Ok(None);
        }

        for l in layers {
            if l.symmetric_q8 != first.symmetric_q8
                || l.q4k_uniform != first.q4k_uniform
                || l.preserve_promoted_dtype != first.preserve_promoted_dtype
                || l.mode != first.mode
                || l.bits != first.bits
                || l.group_size != first.group_size
                || l.output_layout != QuantizedOutputLayout::Native
                || l.input_amax != first.input_amax
                || l.fp8_dequant_weight.is_some()
                || l.s_w.is_some()
                || l.hadamard.is_some()
                || l.decode_sidecars.is_some()
                || l.capture_input.is_some()
            {
                return Ok(None);
            }
            let w_shape = l.weight.shape()?;
            if w_shape.len() != 2 || w_shape[1] != k_cols {
                return Ok(None);
            }
            // Sidecar dtypes must match exactly: a merged matmul sees one scales/
            // biases dtype, and a silent concatenate-promotion would change the
            // dequant arithmetic on half the rows.
            if l.weight.dtype()? != first_w_dtype
                || l.scales.dtype()? != first_s_dtype
                || match (&l.biases, first_biases_dtype) {
                    (Some(b), Some(expected)) => b.dtype()? != expected,
                    (None, None) => false,
                    _ => true,
                }
                || match (&l.bias, first_bias_dtype) {
                    (Some(b), Some(expected)) => b.dtype()? != expected,
                    (None, None) => false,
                    _ => true,
                }
            {
                return Ok(None);
            }
        }

        // Resolve NVFP4 scalar vs segmented outer scale before allocating concatenated
        // weights so non-CUDA backends cleanly decline distinct-scale merges with zero
        // wasted work.
        let merged_outer_scale: Option<Box<OuterScale>> = if any_outer_scale {
            let mut coalesced: Vec<(f32, i64)> = Vec::with_capacity(layers.len());
            let mut running_rows = 0i64;
            let mut push_seg = |scale: f32, rows: i64| {
                running_rows += rows;
                if let Some(last) = coalesced.last_mut()
                    && last.0.to_bits() == scale.to_bits()
                {
                    last.1 = running_rows;
                } else {
                    coalesced.push((scale, running_rows));
                }
            };
            for l in layers {
                let l_rows = l.weight.shape_at(0)?;
                match l.outer_scale.as_deref() {
                    Some(OuterScale::Nvfp4Seg(seg)) => {
                        let mut prev_end = 0i64;
                        for &(s, end) in seg.meta.iter() {
                            let span = end - prev_end;
                            if span > 0 {
                                push_seg(s, span);
                            }
                            prev_end = end;
                        }
                    }
                    Some(os @ OuterScale::Scalar { .. }) => {
                        let Some(val) = os.scalar_value()? else {
                            return Ok(None);
                        };
                        if !val.is_finite() || val <= 0.0 {
                            return Ok(None);
                        }
                        push_seg(val, l_rows);
                    }
                    None => push_seg(1.0f32, l_rows),
                }
            }
            if coalesced.len() == 1 {
                let s = coalesced[0].0;
                let scalar = if let Some(OuterScale::Scalar { array: os, .. }) =
                    first.outer_scale.as_deref()
                    && os.dtype()? == crate::array::DType::Float32
                {
                    os.clone()
                } else {
                    let mut arr = MxArray::from_float32(&[s], &[1])?;
                    if crate::accelerator::cuda_ops_available() {
                        let _ = arr.promote_cuda_device();
                    }
                    arr
                };
                Some(Box::new(OuterScale::Scalar {
                    array: scalar,
                    value: Some(s),
                }))
            } else {
                // Non-CUDA backends (e.g. Metal `mlx::core::quantized_matmul`) only
                // support a single scalar `outer_scale`. On CUDA, `hy4::nvfp4_few_scaled`
                // and `hy4::nvfp4_prefill_scaled` support up to 16 segments in FP32 epilogue.
                if !crate::accelerator::cuda_ops_available() || coalesced.len() > 16 {
                    return Ok(None);
                }
                Some(Box::new(OuterScale::Nvfp4Seg(Nvfp4SegScales::from_meta(
                    coalesced,
                )?)))
            }
        } else {
            None
        };

        let weight = concat_axis0(layers.iter().map(|l| &l.weight).collect())?;
        let scales = if first.q4k_uniform {
            first.scales.clone()
        } else {
            concat_axis0(layers.iter().map(|l| &l.scales).collect())?
        };
        let biases = if let Some(parts) = layers
            .iter()
            .map(|l| l.biases.as_ref())
            .collect::<Option<Vec<&MxArray>>>()
        {
            Some(concat_axis0(parts)?)
        } else {
            None
        };
        let bias = if let Some(parts) = layers
            .iter()
            .map(|l| l.bias.as_ref())
            .collect::<Option<Vec<&MxArray>>>()
        {
            Some(concat_axis0(parts)?)
        } else {
            None
        };
        let q8_symmetric_128 = layers.iter().all(|l| l.q8_symmetric_128);
        let q8_scales_f16 = if q8_symmetric_128
            && let Some(parts) = layers
                .iter()
                .map(|l| l.q8_scales_f16.as_ref())
                .collect::<Option<Vec<&MxArray>>>()
        {
            let combined = concat_axis0(parts)?;
            pending_eval.push(combined.clone());
            Some(combined)
        } else {
            None
        };

        pending_eval.push(weight.clone());
        pending_eval.push(scales.clone());
        if let Some(ref b) = biases {
            pending_eval.push(b.clone());
        }
        if let Some(ref b) = bias {
            pending_eval.push(b.clone());
        }

        Ok(Some(QuantizedLinear {
            weight,
            scales,
            decode_sidecars: None,
            capture_input: None,
            biases,
            bias,
            outer_scale: merged_outer_scale,
            group_size: first.group_size,
            bits: first.bits,
            mode: first.mode.clone(),
            fp8_dequant_weight: None,
            s_w: None,
            input_amax: first.input_amax,
            amax_keys,
            output_layout: QuantizedOutputLayout::Native,
            hadamard: None,
            cuda_cache: Self::new_cuda_cache_slot(&first.mode),
            planes: None,
            symmetric_q8: first.symmetric_q8,
            q4k_uniform: first.q4k_uniform,
            preserve_promoted_dtype: first.preserve_promoted_dtype,
            q8_symmetric_128,
            q8_scales_f16,
            lane_tier_cache: std::sync::atomic::AtomicI64::new(LANE_TIER_UNCACHED),
        }))
    }

    /// A `[start, end)` row-slice view of this projection's packed weights.
    /// The view shares storage (no copy) and forwards normally — an axis-0
    /// slice of a row-contiguous packed weight is itself row-contiguous.
    /// Intended for keeping per-projection accessors cheap after a
    /// [`concat_rows`](Self::concat_rows) merge replaces the originals.
    ///
    /// Returns `Err` on out-of-range rows or on projections carrying features
    /// a view cannot represent (hadamard, fp8 storage, sym8, non-native output
    /// layout).
    ///
    /// The view always gets `amax_key: None` — slice rows do not know which
    /// source's calibration key applies to them, so callers replacing a
    /// calibration site with a view must re-attach the source's key via
    /// [`with_amax_key`](Self::with_amax_key).
    pub fn slice_rows(&self, start: i64, end: i64) -> Result<QuantizedLinear> {
        if crate::accelerator::cuda_sym8_available()
            && let Some(s_w) = &self.s_w
        {
            if self.mode != SYM8_MODE
                || self.fp8_dequant_weight.is_some()
                || self.decode_sidecars.is_some()
                || self.output_layout != QuantizedOutputLayout::Native
            {
                return Err(Error::from_reason(
                    "QuantizedLinear::slice_rows requires a plain projection",
                ));
            }
            let rows = self.weight.shape()?;
            if rows.len() != 2 || start < 0 || end > rows[0] || start >= end {
                return Err(Error::from_reason(format!(
                    "QuantizedLinear::slice_rows out of range: [{start},{end}) of {:?}",
                    rows.to_vec()
                )));
            }
            let sliced_s_w = s_w.slice_axis(0, start, end)?;
            return Ok(QuantizedLinear {
                weight: self.weight.slice_axis(0, start, end)?,
                scales: sliced_s_w.clone(),
                decode_sidecars: None,
                capture_input: None,
                biases: None,
                bias: self
                    .bias
                    .as_ref()
                    .map(|b| b.slice_axis(0, start, end))
                    .transpose()?,
                outer_scale: self.outer_scale.clone(),
                group_size: self.group_size,
                bits: self.bits,
                mode: self.mode.clone(),
                fp8_dequant_weight: None,
                s_w: Some(sliced_s_w),
                input_amax: None,
                amax_keys: None,
                output_layout: QuantizedOutputLayout::Native,
                hadamard: self.hadamard.clone(),
                cuda_cache: Self::new_cuda_cache_slot(&self.mode),
                planes: None,
                symmetric_q8: false,
                q4k_uniform: false,
                preserve_promoted_dtype: self.preserve_promoted_dtype,
                q8_symmetric_128: false,
                q8_scales_f16: None,
                lane_tier_cache: std::sync::atomic::AtomicI64::new(LANE_TIER_UNCACHED),
            });
        }
        if self.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || self.hadamard.is_some()
            || self.decode_sidecars.is_some()
            || self.output_layout != QuantizedOutputLayout::Native
        {
            return Err(Error::from_reason(
                "QuantizedLinear::slice_rows requires a plain projection",
            ));
        }
        let rows = self.weight.shape()?;
        if rows.len() != 2 || start < 0 || end > rows[0] || start >= end {
            return Err(Error::from_reason(format!(
                "QuantizedLinear::slice_rows out of range: [{start},{end}) of {:?}",
                rows.to_vec()
            )));
        }
        // Tiled64 interleaves 64 rows per unit, so only whole tiles are a
        // contiguous (and still tiled) row range.
        if self.is_kquant_tiled() {
            let tile = crate::models::quant_dispatch::KQUANT_TILE_ROWS;
            if start % tile != 0 || end % tile != 0 {
                return Err(Error::from_reason(format!(
                    "QuantizedLinear::slice_rows on a {} projection needs {tile}-aligned bounds, got [{start},{end})",
                    self.mode
                )));
            }
        }
        let sliced_outer_scale: Option<Box<OuterScale>> =
            if let Some(OuterScale::Nvfp4Seg(seg)) = self.outer_scale.as_deref() {
                let mut clipped: Vec<(f32, i64)> = Vec::new();
                let mut prev_end = 0i64;
                for &(s, seg_end) in seg.meta.iter() {
                    let seg_start = prev_end;
                    prev_end = seg_end;
                    if seg_end <= start || seg_start >= end {
                        continue;
                    }
                    let local_end = seg_end.min(end) - start;
                    if let Some(last) = clipped.last_mut()
                        && last.0.to_bits() == s.to_bits()
                    {
                        last.1 = local_end;
                    } else {
                        clipped.push((s, local_end));
                    }
                }
                if clipped.len() == 1 {
                    let s = clipped[0].0;
                    let mut scalar = MxArray::from_float32(&[s], &[1])?;
                    if crate::accelerator::cuda_ops_available() {
                        let _ = scalar.promote_cuda_device();
                    }
                    Some(Box::new(OuterScale::Scalar {
                        array: scalar,
                        value: Some(s),
                    }))
                } else if clipped.len() >= 2 {
                    Some(Box::new(OuterScale::Nvfp4Seg(Nvfp4SegScales::from_meta(
                        clipped,
                    )?)))
                } else {
                    None
                }
            } else {
                self.outer_scale.clone()
            };
        Ok(QuantizedLinear {
            weight: self.weight.slice_axis(0, start, end)?,
            scales: if self.q4k_uniform {
                self.scales.clone()
            } else {
                self.scales.slice_axis(0, start, end)?
            },
            decode_sidecars: None,
            capture_input: None,
            biases: self
                .biases
                .as_ref()
                .map(|b| b.slice_axis(0, start, end))
                .transpose()?,
            bias: self
                .bias
                .as_ref()
                .map(|b| b.slice_axis(0, start, end))
                .transpose()?,
            outer_scale: sliced_outer_scale,
            group_size: self.group_size,
            bits: self.bits,
            mode: self.mode.clone(),
            fp8_dequant_weight: None,
            s_w: None,
            input_amax: self.input_amax,
            amax_keys: None,
            output_layout: QuantizedOutputLayout::Native,
            hadamard: None,
            cuda_cache: Self::new_cuda_cache_slot(&self.mode),
            planes: None,
            symmetric_q8: self.symmetric_q8,
            q4k_uniform: self.q4k_uniform,
            preserve_promoted_dtype: self.preserve_promoted_dtype,
            q8_symmetric_128: self.q8_symmetric_128,
            q8_scales_f16: self
                .q8_scales_f16
                .as_ref()
                .map(|s| s.slice_axis(0, start, end))
                .transpose()?,
            lane_tier_cache: std::sync::atomic::AtomicI64::new(LANE_TIER_UNCACHED),
        })
    }

    /// Construct a plain E4M3 storage-backed linear with a load-time BF16
    /// reconstruction. The raw Uint8 tensor remains available through
    /// `get_weight()` so storage identity is never confused with MXFP8.
    pub fn new_fp8_e4m3(
        weight: MxArray,
        scales: MxArray,
        dequant_weight: MxArray,
        bias: Option<MxArray>,
    ) -> Self {
        // Keep this constructor infallible for API compatibility. Validated
        // checkpoint weights are 2-D, so the load path takes `Transposed`.
        // For an invalid direct-constructor input, preserve the old behavior:
        // retain the source and let `forward()` surface the transpose error.
        let fp8_dequant_weight = if matches!(dequant_weight.ndim(), Ok(2)) {
            match dequant_weight.transpose(Some(&[1, 0])) {
                Ok(weight_t) => PlainFp8Weight::Transposed(weight_t),
                Err(_) => PlainFp8Weight::Source(dequant_weight),
            }
        } else {
            PlainFp8Weight::Source(dequant_weight)
        };
        Self {
            weight,
            scales,
            decode_sidecars: None,
            capture_input: None,
            biases: None,
            bias,
            outer_scale: None,
            group_size: FP8_E4M3_GROUP_SIZE,
            bits: FP8_E4M3_BITS,
            mode: FP8_E4M3_MODE.to_string(),
            fp8_dequant_weight: Some(fp8_dequant_weight),
            s_w: None,
            input_amax: None,
            amax_keys: None,
            output_layout: QuantizedOutputLayout::Native,
            hadamard: None,
            cuda_cache: Self::new_cuda_cache_slot(FP8_E4M3_MODE),
            planes: None,
            symmetric_q8: false,
            q4k_uniform: false,
            preserve_promoted_dtype: false,
            q8_symmetric_128: false,
            q8_scales_f16: None,
            lane_tier_cache: std::sync::atomic::AtomicI64::new(LANE_TIER_UNCACHED),
        }
    }

    /// Mark an affine Q8_0 (`bits=8, group_size=32`) projection as having
    /// symmetric zero-point 128 (`bias == -128 * scale` on every group),
    /// enabling the `general_bias = false` path in CUDA `q8_prefill_cuda` and
    /// Metal NAX BF16-I/O prefill. Non-Q8_0 or non-affine projections ignore
    /// `true` and stay `false`.
    pub fn with_q8_symmetric_128(mut self, symmetric: bool) -> Self {
        self.q8_symmetric_128 =
            symmetric && self.mode == DEFAULT_QUANT_MODE && self.bits == 8 && self.group_size == 32;
        if !self.q8_symmetric_128 {
            self.q8_scales_f16 = None;
        }
        self
    }

    /// Whether this projection carries the affine Q8_0 symmetric zero-point 128
    /// invariant.
    pub fn is_q8_symmetric_128(&self) -> bool {
        self.q8_symmetric_128
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn has_q8_scales_f16(&self) -> bool {
        self.q8_scales_f16.is_some()
    }

    /// Attach a per-tensor FP8 activation scale (`PerLayerQuant::input_amax`).
    ///
    /// Consuming builder used at the load-time dispatch site to thread the
    /// calibrated amax onto a freshly built projection. `None` is the no-op /
    /// default (bf16 activations, current behaviour). A later task reads this
    /// field in `forward` to fake-quant activations to E4M3.
    pub fn with_input_amax(mut self, input_amax: Option<f32>) -> Self {
        self.input_amax = input_amax;
        self.invalidate_lane_tier_cache();
        self
    }

    /// The calibrated per-tensor FP8 activation scale, if any.
    pub fn input_amax(&self) -> Option<f32> {
        self.input_amax
    }

    /// The projection's calibration-tap config key, if this is an
    /// activation-FP8 calibration site.
    pub(crate) fn amax_key(&self) -> Option<&str> {
        self.amax_keys.as_ref().map(|k| k.0.as_str())
    }

    /// Attach the projection's normalized config key for the calibration tap.
    ///
    /// Consuming builder used at the load-time dispatch site (next to
    /// [`with_input_amax`](Self::with_input_amax)) so the activation-amax
    /// collector can bucket recorded `max|activation|` by projection. `None` is
    /// the default (no calibration bucket — test-fabricated instances).
    pub fn with_amax_key(mut self, amax_key: Option<String>) -> Self {
        self.amax_keys = amax_key.map(|k| Box::new((k, None)));
        self
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn with_hadamard(self, transform: Option<HadamardTransform>) -> Result<Self> {
        self.with_hadamard_inner(transform)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn with_hadamard(self, transform: Option<HadamardTransform>) -> Result<Self> {
        self.with_hadamard_inner(transform)
    }

    fn with_hadamard_inner(mut self, transform: Option<HadamardTransform>) -> Result<Self> {
        if transform.is_some()
            && (self.mode != DEFAULT_QUANT_MODE
                || self.bits != 2
                || self.group_size != 128
                || self.input_amax.is_some())
        {
            return Err(Error::from_reason(format!(
                "prism_hadamard rotations require an affine 2-bit group-size-128 projection without input_amax; '{}' resolved to mode={} bits={} group_size={}",
                self.amax_key().unwrap_or("<unnamed>"),
                self.mode,
                self.bits,
                self.group_size
            )));
        }
        if transform.is_some() && crate::quant::prism_hadamard::hoist_metadata_enabled() {
            self.scales = self.scales.astype(crate::array::DType::Float32)?;
            self.scales.eval();
            self.biases = self
                .biases
                .as_ref()
                .map(|b| b.astype(crate::array::DType::Float32))
                .transpose()?;
            if let Some(biases) = &self.biases {
                biases.eval();
            }
        }
        self.hadamard = transform;
        self.planes = None;
        self.invalidate_lane_tier_cache();
        Ok(self)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_hadamard(&self) -> bool {
        self.hadamard.is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_hadamard(&self) -> bool {
        self.hadamard.is_some()
    }

    pub fn is_sym8(&self) -> bool {
        self.s_w.is_some()
    }

    pub(crate) fn hadamard(&self) -> Option<&HadamardTransform> {
        self.hadamard.as_ref()
    }

    pub fn sym8_signs(&self) -> Option<&MxArray> {
        self.hadamard.as_ref().map(HadamardTransform::signs)
    }

    pub(crate) fn sym8_hadamard_compatible_with(&self, other: &Self) -> Result<bool> {
        match (&self.hadamard, &other.hadamard) {
            (None, None) => Ok(true),
            (Some(a), Some(b)) => {
                if a.gdn_permutation.is_some() || b.gdn_permutation.is_some() {
                    return Ok(false);
                }
                a.is_compatible_with(b)
            }
            _ => Ok(false),
        }
    }

    /// Attach the CLEF sym8 input rotation (QuaRot-style): `forward` runs
    /// `x' = transform.apply(x)` before the W8A8 kernels, whose int8 weight
    /// was quantized from the same rotation of the dense weight
    /// (`qwen3_5::persistence::apply_clef_residency`), so `x' W'^T == x W^T`
    /// up to the int8 rounding — now of an outlier-spread activation.
    /// sym8-only, one transform per projection, sign width must equal K,
    /// `block_size == 1024`, and `K % 1024 == 0`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn with_sym8_hadamard(self, transform: HadamardTransform) -> Result<Self> {
        self.with_sym8_hadamard_inner(transform)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn with_sym8_hadamard(self, transform: HadamardTransform) -> Result<Self> {
        self.with_sym8_hadamard_inner(transform)
    }

    fn with_sym8_hadamard_inner(mut self, transform: HadamardTransform) -> Result<Self> {
        if self.mode != SYM8_MODE || self.s_w.is_none() {
            return Err(Error::from_reason(format!(
                "sym8 hadamard rotation requires a sym8 projection; '{}' is mode={}",
                self.amax_key().unwrap_or("<unnamed>"),
                self.mode
            )));
        }
        if self.hadamard.is_some() {
            return Err(Error::from_reason(
                "sym8 hadamard rotation: projection already carries a transform",
            ));
        }
        let k = self.weight.shape_at(1)?;
        let width = transform.signs.shape_at(0)?;
        if width != k || transform.gdn_permutation.is_some() {
            return Err(Error::from_reason(format!(
                "sym8 hadamard rotation: sign width {width} must equal K={k} with no GDN permutation"
            )));
        }
        const SYM8_HADAMARD_BLOCK_SIZE: i32 = 1024;
        if transform.block_size() != SYM8_HADAMARD_BLOCK_SIZE
            || k % i64::from(SYM8_HADAMARD_BLOCK_SIZE) != 0
        {
            return Err(Error::from_reason(format!(
                "sym8 hadamard rotation: requires block_size={SYM8_HADAMARD_BLOCK_SIZE} and K % {SYM8_HADAMARD_BLOCK_SIZE} == 0, got block_size={} K={k}",
                transform.block_size()
            )));
        }
        self.hadamard = Some(transform);
        self.planes = None;
        self.invalidate_lane_tier_cache();
        Ok(self)
    }

    /// Construct a sym8 linear from pre-validated operands (see
    /// [`try_build_sym8_quantized_linear`] for the load-time validation).
    ///
    /// `weight` is the STORED int8 `[N,K]` checkpoint tensor (kept so
    /// `get_weight()` returns the source-layout tensor like every other
    /// mode — it shares the underlying buffer with the params map entry);
    /// `s_w` is the f32 `[N]` scale (doubling as the `scales` field).
    pub fn new_sym8(weight: MxArray, s_w: MxArray, bias: Option<MxArray>) -> Self {
        Self {
            weight,
            scales: s_w.clone(),
            decode_sidecars: None,
            capture_input: None,
            biases: None,
            bias,
            outer_scale: None,
            group_size: SYM8_GROUP_SIZE,
            bits: SYM8_BITS,
            mode: SYM8_MODE.to_string(),
            fp8_dequant_weight: None,
            s_w: Some(s_w),
            input_amax: None,
            amax_keys: None,
            output_layout: QuantizedOutputLayout::Native,
            hadamard: None,
            cuda_cache: Self::new_cuda_cache_slot(SYM8_MODE),
            planes: None,
            symmetric_q8: false,
            q4k_uniform: false,
            preserve_promoted_dtype: false,
            q8_symmetric_128: false,
            q8_scales_f16: None,
            lane_tier_cache: std::sync::atomic::AtomicI64::new(LANE_TIER_UNCACHED),
        }
    }

    /// Reorder a packed q/gate projection's output rows from checkpoint order
    /// `[Q_h0,G_h0,Q_h1,G_h1,...]` to `[Q_all_heads,G_all_heads]`.
    ///
    /// All row-coupled operands are materialized together before replacing the
    /// stored arrays. Affine and every native GGUF K/IQ mode are row-coupled:
    /// permuting axis 0 of weight/scales/quantization-bias sidecars preserves
    /// the packed code stream and never dequantizes it. Once this returns
    /// `true`, the original-order arrays are no longer retained by the
    /// projection. Other modes or incompatible direct-constructor inputs stay
    /// untouched and return `false` so attention keeps its native per-head
    /// split.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn finalize_packed_q_gate_block(
        &mut self,
        num_heads: i32,
        head_dim: i32,
    ) -> Result<bool> {
        self.finalize_packed_q_gate_block_inner(num_heads, head_dim)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn finalize_packed_q_gate_block(&mut self, num_heads: i32, head_dim: i32) -> Result<bool> {
        self.finalize_packed_q_gate_block_inner(num_heads, head_dim)
    }

    fn finalize_packed_q_gate_block_inner(
        &mut self,
        num_heads: i32,
        head_dim: i32,
    ) -> Result<bool> {
        if self.output_layout == QuantizedOutputLayout::QGateBlock {
            return Ok(true);
        }
        if self.decode_sidecars.is_some() {
            return Ok(false);
        }
        // CUDA Sym8 row-reorder branch (gated on `cuda_sym8_available()` so
        // macOS Metal and pre-Ampere CUDA behavior is untouched). Permuting
        // axis 0 of weight/s_w commutes with the axis-1 input Hadamard transform.
        if crate::accelerator::cuda_sym8_available()
            && self.mode == SYM8_MODE
            && let Some(s_w) = self.s_w.as_ref()
        {
            let weight_shape = self.weight.shape()?.to_vec();
            let s_w_shape = s_w.shape()?.to_vec();
            let expected_rows = i64::from(num_heads)
                .checked_mul(i64::from(head_dim))
                .and_then(|value| value.checked_mul(2))
                .ok_or_else(|| Error::from_reason("q/gate block row count overflow"))?;
            let additive_bias_compatible = match self.bias.as_ref() {
                Some(bias) => bias.shape()?.to_vec() == [expected_rows],
                None => true,
            };
            if weight_shape.len() != 2
                || s_w_shape.len() != 1
                || weight_shape[0] != expected_rows
                || s_w_shape[0] != expected_rows
                || !additive_bias_compatible
            {
                return Ok(false);
            }

            let permutation = q_gate_block_permutation(num_heads, head_dim, expected_rows)?;
            let indices = MxArray::from_int32(&permutation, &[expected_rows])?;
            let weight = self.weight.take(&indices, 0)?;
            let new_s_w = s_w.take(&indices, 0)?;
            let bias = self
                .bias
                .as_ref()
                .map(|bias| bias.take(&indices, 0))
                .transpose()?;

            let mut arrays = vec![&weight, &new_s_w];
            if let Some(bias) = bias.as_ref() {
                arrays.push(bias);
            }
            MxArray::eval_arrays(&arrays)?;

            self.weight = weight;
            self.scales = new_s_w.clone();
            self.s_w = Some(new_s_w);
            self.bias = bias;
            self.output_layout = QuantizedOutputLayout::QGateBlock;
            self.planes = None;
            self.invalidate_lane_tier_cache();
            return Ok(true);
        }
        // MXFP8 row-reorder branch (`weight` is `[N, K/4]` Uint32 and `scales`
        // is `[N, K/32]` Uint8 with no `biases`; rows along axis 0 are
        // strictly independent). Reset cached CUDA prefill/swizzled scales so
        // cuBLASLt re-swizzles from the permuted scales.
        if self.mode == MXFP8_MODE && self.biases.is_none() {
            let weight_shape = self.weight.shape()?.to_vec();
            let scales_shape = self.scales.shape()?.to_vec();
            let expected_rows = i64::from(num_heads)
                .checked_mul(i64::from(head_dim))
                .and_then(|value| value.checked_mul(2))
                .ok_or_else(|| Error::from_reason("q/gate block row count overflow"))?;
            let additive_bias_compatible = match self.bias.as_ref() {
                Some(bias) => bias.shape()?.to_vec() == [expected_rows],
                None => true,
            };
            if weight_shape.len() != 2
                || scales_shape.len() != 2
                || weight_shape[0] != expected_rows
                || scales_shape[0] != expected_rows
                || !additive_bias_compatible
            {
                return Ok(false);
            }

            let permutation = q_gate_block_permutation(num_heads, head_dim, expected_rows)?;
            let indices = MxArray::from_int32(&permutation, &[expected_rows])?;
            let weight = self.weight.take(&indices, 0)?;
            let scales = self.scales.take(&indices, 0)?;
            let bias = self
                .bias
                .as_ref()
                .map(|bias| bias.take(&indices, 0))
                .transpose()?;

            let mut arrays = vec![&weight, &scales];
            if let Some(bias) = bias.as_ref() {
                arrays.push(bias);
            }
            MxArray::eval_arrays(&arrays)?;

            self.weight = weight;
            self.scales = scales;
            self.bias = bias;
            self.output_layout = QuantizedOutputLayout::QGateBlock;
            self.clear_cuda_dense_prefill();
            self.reset_nvfp4_cuda_cache();
            self.planes = None;
            self.invalidate_lane_tier_cache();
            return Ok(true);
        }
        let (base_mode, tiled) = crate::models::quant_dispatch::split_kquant_layout(&self.mode);
        let mode = crate::models::quant_dispatch::parse_mode_str(Some(base_mode));
        // Affine (row-major or as the tiled `a4g64`/`a8g64` contract) and
        // every K-quant mode are row-coupled.
        let row_permutable = base_mode == DEFAULT_QUANT_MODE
            || crate::models::quant_dispatch::is_kquant_affine_mode_str(base_mode)
            || mode.is_some_and(crate::models::quant_dispatch::is_kquant_mode);
        if !row_permutable {
            return Ok(false);
        }
        // On a Tiled64 projection the 2-D rows are tile-major, so a row
        // permutation is only a tile permutation when it moves whole
        // 64-aligned blocks: the q/gate reorder moves `head_dim`-row blocks.
        if tiled && i64::from(head_dim) % crate::models::quant_dispatch::KQUANT_TILE_ROWS != 0 {
            return Ok(false);
        }

        let weight_shape = self.weight.shape()?.to_vec();
        let scales_shape = self.scales.shape()?.to_vec();
        let symmetric_q8_no_biases = self.biases.is_none() && self.symmetric_q8;
        if self.biases.is_none() && !symmetric_q8_no_biases {
            return Ok(false);
        }
        let quant_biases_shape = self
            .biases
            .as_ref()
            .map(|b| b.shape().map(|s| s.to_vec()))
            .transpose()?;
        let expected_rows = i64::from(num_heads)
            .checked_mul(i64::from(head_dim))
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| Error::from_reason("q/gate block row count overflow"))?;
        let additive_bias_compatible = match self.bias.as_ref() {
            Some(bias) => bias.shape()?.to_vec() == [expected_rows],
            None => true,
        };
        let quant_biases_compatible = match quant_biases_shape.as_ref() {
            Some(shape) => shape.len() == 2 && shape[0] == expected_rows,
            None => symmetric_q8_no_biases,
        };
        if weight_shape.len() != 2
            || (!self.q4k_uniform && (scales_shape.len() != 2 || scales_shape[0] != expected_rows))
            || weight_shape[0] != expected_rows
            || !quant_biases_compatible
            || !additive_bias_compatible
        {
            return Ok(false);
        }

        let permutation = q_gate_block_permutation(num_heads, head_dim, expected_rows)?;
        let indices = MxArray::from_int32(&permutation, &[expected_rows])?;
        let weight = self.weight.take(&indices, 0)?;
        let scales = if self.q4k_uniform {
            self.scales.clone()
        } else {
            self.scales.take(&indices, 0)?
        };
        let quant_biases = self
            .biases
            .as_ref()
            .map(|qb| qb.take(&indices, 0))
            .transpose()?;
        let bias = self
            .bias
            .as_ref()
            .map(|bias| bias.take(&indices, 0))
            .transpose()?;
        let q8_scales_f16 = self
            .q8_scales_f16
            .as_ref()
            .map(|s| s.take(&indices, 0))
            .transpose()?;

        let mut arrays = vec![&weight, &scales];
        if let Some(qb) = quant_biases.as_ref() {
            arrays.push(qb);
        }
        if let Some(bias) = bias.as_ref() {
            arrays.push(bias);
        }
        if let Some(s16) = q8_scales_f16.as_ref() {
            arrays.push(s16);
        }
        MxArray::eval_arrays(&arrays)?;

        self.weight = weight;
        self.scales = scales;
        self.biases = quant_biases;
        self.bias = bias;
        self.q8_scales_f16 = q8_scales_f16;
        self.output_layout = QuantizedOutputLayout::QGateBlock;
        self.clear_cuda_dense_prefill();
        self.planes = None;
        self.invalidate_lane_tier_cache();
        Ok(true)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_q_gate_block_layout(&self) -> bool {
        self.output_layout == QuantizedOutputLayout::QGateBlock
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_q_gate_block_layout(&self) -> bool {
        self.output_layout == QuantizedOutputLayout::QGateBlock
    }

    /// CUDA Sym8 forward from pre-quantized `(x_i8, s_x)`: runs
    /// `imma_gemm_bf16`, reshapes to `[...prefix_shape, N]`, adds optional
    /// additive `bias`, and casts back to `out_dtype` if non-BF16.
    pub fn forward_prequantized_sym8(
        &self,
        x_i8: &MxArray,
        s_x: &MxArray,
        prefix_shape: &[i64],
        out_dtype: crate::array::DType,
    ) -> Result<MxArray> {
        let Some(s_w) = self.s_w.as_ref() else {
            return Err(Error::from_reason(
                "sym8 QuantizedLinear missing per-channel scales — \
                 constructed without new_sym8?",
            ));
        };
        let n = self.weight.shape_at(0)?;
        let mut out_shape = Vec::with_capacity(prefix_shape.len() + 1);
        out_shape.extend_from_slice(prefix_shape);
        out_shape.push(n);
        let m: i64 = prefix_shape.iter().product();
        if m == 0 {
            return MxArray::zeros(&out_shape, Some(out_dtype));
        }
        let y2d = crate::kernels::sym8::imma_gemm_bf16(x_i8, &self.weight, s_x, s_w)?;
        let mut result = y2d.reshape(&out_shape)?;
        if let Some(ref b) = self.bias {
            result = result.add(b)?;
        }
        if result.dtype()? != out_dtype {
            result = result.astype(out_dtype)?;
        }
        Ok(result)
    }

    /// CUDA Sym8 forward: fuses optional Hadamard-1024 rotation with per-token
    /// INT8 quantization (`hadamard_quant_int8`) and runs IMMA INT8 GEMM to
    /// BF16 (`imma_gemm_bf16`).
    fn forward_sym8_cuda(&self, x: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.is_empty() {
            return Err(Error::from_reason("sym8 forward: scalar input"));
        }
        let out_dtype = x.dtype()?;
        let k = shape[shape.len() - 1];
        let prefix_shape = &shape[..shape.len() - 1];
        let m: i64 = prefix_shape.iter().product();
        if m == 0 {
            let n = self.weight.shape_at(0)?;
            let mut out_shape = Vec::with_capacity(prefix_shape.len() + 1);
            out_shape.extend_from_slice(prefix_shape);
            out_shape.push(n);
            return MxArray::zeros(&out_shape, Some(out_dtype));
        }
        let x_2d = x.reshape(&[m, k])?;
        let (x_i8, s_x) = crate::kernels::sym8::hadamard_quant_int8(&x_2d, self.sym8_signs())?;
        self.forward_prequantized_sym8(&x_i8, &s_x, prefix_shape, out_dtype)
    }

    /// sym8 forward: int8-weight GEMM/QMV + rescale.
    ///
    /// Dispatch rule: `M <= 2` → W8A16 decode (the dedicated
    /// W8A16 decode matvec — bf16 activations read directly, NO act quant,
    /// activation-exact; the W8A8 act-quant passes were pure in-stream
    /// overhead at decode M and the prefill tile wastes 127/128 rows at M=1),
    /// `M >= 3` → W8A8 prefill. Routing consumes only `self.weight` `[N,K]`.
    /// Fail-loud on kernel error (there is no affine pack fallback).
    fn forward_sym8(&self, x: &MxArray) -> Result<MxArray> {
        let Some(s_w) = self.s_w.as_ref() else {
            return Err(Error::from_reason(
                "sym8 QuantizedLinear missing per-channel scales — \
                 constructed without new_sym8?",
            ));
        };
        let shape = x.shape()?;
        if shape.is_empty() {
            return Err(Error::from_reason("sym8 forward: scalar input"));
        }
        let k = shape[shape.len() - 1];
        let m: i64 = shape[..shape.len() - 1].iter().product();
        let x2d = x.reshape(&[m, k])?;
        let y2d = if m <= 2 {
            #[cfg(any(test, feature = "test-hooks"))]
            SYM8_QMV_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            int8_gemm::int8_w8a16_qmv_nk(&x2d, &self.weight, s_w)?
        } else {
            #[cfg(any(test, feature = "test-hooks"))]
            SYM8_GEMM_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            int8_gemm::int8_w8a8_matmul_nk(&x2d, &self.weight, s_w)?
        };
        let n = y2d.shape_at(1)?;
        if sym8_debug_enabled() {
            eprintln!(
                "[sym8] {} layout=nk M={m} K={k} N={n}",
                if m <= 2 { "qmv" } else { "gemm" }
            );
        }
        let mut out_shape: Vec<i64> = shape[..shape.len() - 1].to_vec();
        out_shape.push(n);
        let mut result = y2d.reshape(&out_shape)?;
        if let Some(ref b) = self.bias {
            result = result.add(b)?;
        }
        Ok(result)
    }

    /// String-mode mirror of
    /// [`crate::models::quant_dispatch::admits_static_fp8_activation`] (the
    /// parser-side gate on `input_amax`); the two must agree or a config that
    /// parses cleanly would silently skip the fake-quant.
    ///
    /// Gates the fake-quant ONLY — the calibration tap in `forward` is
    /// deliberately narrower.
    fn admits_static_fp8_activation(&self) -> bool {
        (self.mode == MXFP8_MODE || self.mode == DEFAULT_QUANT_MODE)
            && self.bits == 8
            && self.group_size == 32
    }

    /// No transform, linear bias, activation quantizer or output permutation:
    /// the projection is the bare packed GEMM the store epilogue extends.
    fn store_epilogue_plain(&self) -> bool {
        self.biases.is_some()
            && self.bias.is_none()
            && self.outer_scale.is_none()
            && self.hadamard.is_none()
            && self.input_amax.is_none()
            && self.fp8_dequant_weight.is_none()
            && self.s_w.is_none()
            && self.decode_sidecars.is_none()
            && self.output_layout == QuantizedOutputLayout::Native
    }

    /// Whether this projection is a plain uniform `q4ku@t64` weight eligible
    /// for the fused Apple10+ `UpWithGate` SwiGLU store epilogue.
    pub(crate) fn supports_q4k_uniform_swiglu(&self) -> bool {
        self.q4k_uniform && self.mode == "q4k@t64" && self.store_epilogue_plain()
    }

    /// Whether this projection is a plain `q4ku@t64`, non-uniform `q4k@t64`,
    /// or `iq3s@t64` weight eligible for the fused Apple10+ 8-SG `matrix_nax`
    /// `UpWithGate` SwiGLU store epilogue.
    pub(crate) fn supports_matrix_nax_swiglu(&self) -> bool {
        matches!(self.mode.as_str(), "q4k@t64" | "iq3s@t64") && self.store_epilogue_plain()
    }

    /// Whether `rows` bfloat16 rows of `k` inputs take the SwiGLU store
    /// epilogue: uniform `q4ku@t64` (`rows >= 1`), non-uniform `q4k@t64`
    /// (`rows = 1..=32`), and `iq3s@t64` (`rows = 1..=32`) take
    /// `kquant_matrix_nax` `UpWithGate` on Apple10+, while larger batches and
    /// other K-quant modes follow [`Self::store_epilogue_route`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn swiglu_store_epilogue_route(&self, rows: i64, k: i64) -> Result<bool> {
        self.swiglu_store_epilogue_route_inner(rows, k)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn swiglu_store_epilogue_route(&self, rows: i64, k: i64) -> Result<bool> {
        self.swiglu_store_epilogue_route_inner(rows, k)
    }

    fn swiglu_store_epilogue_route_inner(&self, rows: i64, k: i64) -> Result<bool> {
        if self.q4k_uniform {
            if !self.supports_q4k_uniform_swiglu() || rows < 1 || k <= 0 || k % 256 != 0 {
                return Ok(false);
            }
            let shape = self.weight.shape()?;
            let n = shape.first().copied().unwrap_or(0);
            if shape.len() != 2 || n <= 0 || n % 64 != 0 {
                return Ok(false);
            }
            #[cfg(target_os = "macos")]
            {
                return Ok(unsafe { sys::mlx_kquant_q4k_matrix_nax_supported() });
            }
            #[cfg(not(target_os = "macos"))]
            {
                return Ok(false);
            }
        }
        #[cfg(target_os = "macos")]
        if self.supports_matrix_nax_swiglu() && (1..=32).contains(&rows) && k > 0 && k % 256 == 0 {
            let shape = self.weight.shape()?;
            let n = shape.first().copied().unwrap_or(0);
            if shape.len() == 2
                && n > 0
                && n % 64 == 0
                && !(self.mode == "q4k@t64" && rows == 8 && n == 2048 && k == 4096)
            {
                let mode_ptr = match self.mode.as_str() {
                    "q4k@t64" => c"q4k@t64".as_ptr(),
                    "iq3s@t64" => c"iq3s@t64".as_ptr(),
                    _ => unreachable!(),
                };
                // SAFETY: static NUL-terminated mode string, read-only capability query.
                if unsafe { sys::mlx_kquant_matrix_swiglu_supported(mode_ptr) } {
                    return Ok(true);
                }
            }
        }
        self.store_epilogue_route_inner(rows, k)
    }

    /// Whether `rows` bfloat16 rows of `k` inputs take the store-epilogue
    /// GEMM: [`forward`](Self::forward) would run the Tiled64 tensor-op GEMM
    /// of a mode that has the epilogue kernels.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn store_epilogue_route(&self, rows: i64, k: i64) -> Result<bool> {
        self.store_epilogue_route_inner(rows, k)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn store_epilogue_route(&self, rows: i64, k: i64) -> Result<bool> {
        self.store_epilogue_route_inner(rows, k)
    }

    fn store_epilogue_route_inner(&self, rows: i64, k: i64) -> Result<bool> {
        if self.q4k_uniform || !self.store_epilogue_plain() {
            return Ok(false);
        }
        let shape = self.weight.shape()?;
        let (Ok(m), Ok(n), Ok(k)) = (
            i32::try_from(rows),
            i32::try_from(shape.first().copied().unwrap_or(0)),
            i32::try_from(k),
        ) else {
            return Ok(false);
        };
        let mode = CString::new(self.mode.as_str())
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
        // SAFETY: a NUL-terminated mode and plain integers.
        Ok(shape.len() == 2
            && unsafe { sys::mlx_kquant_store_epilogue_route(mode.as_ptr(), m, n, k) })
    }

    /// `forward(x)` with `epilogue` applied to `aux` in the GEMM store, or
    /// `None` when the operands do not take the epilogue GEMM.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_store_epilogue(
        &self,
        x: &MxArray,
        aux: &MxArray,
        epilogue: StoreEpilogue,
    ) -> Result<Option<MxArray>> {
        self.try_store_epilogue_inner(x, aux, epilogue)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_store_epilogue(
        &self,
        x: &MxArray,
        aux: &MxArray,
        epilogue: StoreEpilogue,
    ) -> Result<Option<MxArray>> {
        self.try_store_epilogue_inner(x, aux, epilogue)
    }

    fn try_store_epilogue_inner(
        &self,
        x: &MxArray,
        aux: &MxArray,
        epilogue: StoreEpilogue,
    ) -> Result<Option<MxArray>> {
        if (self.q4k_uniform && epilogue != StoreEpilogue::Swiglu) || !self.store_epilogue_plain() {
            return Ok(None);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        let mode = CString::new(self.mode.as_str())
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
        let mut output = std::ptr::null_mut();
        // SAFETY: live array handles, a NUL-terminated mode and an out slot.
        let status = unsafe {
            sys::mlx_kquant_matmul_epilogue(
                x.handle.0,
                self.weight.handle.0,
                self.scales.handle.0,
                biases.handle.0,
                aux.handle.0,
                mode.as_ptr(),
                epilogue as i32,
                &mut output,
            )
        };
        match status {
            1 => Ok(Some(MxArray::from_handle(
                output,
                "kquant_matmul_epilogue",
            )?)),
            0 => Ok(None),
            _ => Err(Error::from_reason(
                "K-quant store epilogue construction failed",
            )),
        }
    }

    /// Whether this projection can execute the Tiled64 INT8-activation NAX
    /// prefill GEMM (`kquant_prefill_int8_nax.metal`): Tiled64 mode in
    /// `{q4k, q5k, iq4xs, iq4nl}` (plus `iq3s@t64` on Metal) with no
    /// `outer_scale`, Hadamard transform, or static FP8 activation quantizer.
    /// A physical `QGateBlock` row reorder remains valid.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn supports_int8_prefill(&self) -> bool {
        self.supports_int8_prefill_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn supports_int8_prefill(&self) -> bool {
        self.supports_int8_prefill_inner()
    }

    fn supports_int8_prefill_inner(&self) -> bool {
        let mode_ok = matches!(
            self.mode.as_str(),
            "q4k@t64" | "q5k@t64" | "iq4xs@t64" | "iq4nl@t64"
        ) || (self.mode == "iq3s@t64" && crate::accelerator::metal_ops_available());
        mode_ok
            && self.biases.is_some()
            && self.outer_scale.is_none()
            && self.hadamard.is_none()
            && self.input_amax.is_none()
            && self.fp8_dequant_weight.is_none()
            && self.s_w.is_none()
            && self.decode_sidecars.is_none()
    }

    /// Whether this projection supports fused `SwiGLU -> INT8` emission
    /// (`q4k@t64`, or `iq3s@t64` on Metal) during INT8 prefill.
    pub(crate) fn supports_int8_swiglu_i8out(&self) -> bool {
        let mode_ok = self.mode == "q4k@t64"
            || (self.mode == "iq3s@t64" && crate::accelerator::metal_ops_available());
        mode_ok && self.supports_int8_prefill() && self.store_epilogue_plain()
    }

    /// Execute `x @ w.T` using pre-quantized INT8 activations `pre`, returning
    /// `Ok(None)` when off-contract or unsupported so the caller falls back to
    /// exact BF16.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_int8_prefill(
        &self,
        pre: &PreparedInt8Prefill,
    ) -> Result<Option<MxArray>> {
        self.forward_int8_prefill_inner(pre)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_int8_prefill(&self, pre: &PreparedInt8Prefill) -> Result<Option<MxArray>> {
        self.forward_int8_prefill_inner(pre)
    }

    fn forward_int8_prefill_inner(&self, pre: &PreparedInt8Prefill) -> Result<Option<MxArray>> {
        if !self.supports_int8_prefill() {
            return Ok(None);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        let mode = CString::new(self.mode.as_str())
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
        let mut output = std::ptr::null_mut();
        // SAFETY: live array handles, valid shape slice, NUL-terminated mode.
        let status = unsafe {
            sys::mlx_kquant_matmul_int8(
                pre.xq.handle.0,
                pre.x_sa.handle.0,
                pre.x_ysum.handle.0,
                self.weight.handle.0,
                self.scales.handle.0,
                biases.handle.0,
                std::ptr::null_mut(),
                pre.orig_shape.as_ptr(),
                pre.orig_shape.len(),
                mode.as_ptr(),
                0,
                &mut output,
            )
        };
        match status {
            1 => {
                let mut result = MxArray::from_handle(output, "kquant_matmul_int8")?;
                if let Some(ref b) = self.bias {
                    result = result.add(b)?;
                }
                Ok(Some(result))
            }
            0 => Ok(None),
            _ => Err(Error::from_reason(
                "K-quant INT8 prefill matmul construction failed",
            )),
        }
    }

    /// Execute `x @ w.T` using pre-quantized INT8 activations `pre` with a
    /// fused store epilogue (`Residual` or `Swiglu`), returning `Ok(None)` when
    /// unsupported.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_store_epilogue_int8_prefill(
        &self,
        pre: &PreparedInt8Prefill,
        aux: &MxArray,
        epilogue: StoreEpilogue,
    ) -> Result<Option<MxArray>> {
        self.try_store_epilogue_int8_prefill_inner(pre, aux, epilogue)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_store_epilogue_int8_prefill(
        &self,
        pre: &PreparedInt8Prefill,
        aux: &MxArray,
        epilogue: StoreEpilogue,
    ) -> Result<Option<MxArray>> {
        self.try_store_epilogue_int8_prefill_inner(pre, aux, epilogue)
    }

    fn try_store_epilogue_int8_prefill_inner(
        &self,
        pre: &PreparedInt8Prefill,
        aux: &MxArray,
        epilogue: StoreEpilogue,
    ) -> Result<Option<MxArray>> {
        if !matches!(epilogue, StoreEpilogue::Residual | StoreEpilogue::Swiglu)
            || !self.supports_int8_prefill()
            || !self.store_epilogue_plain()
        {
            return Ok(None);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        let mode = CString::new(self.mode.as_str())
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
        let mut output = std::ptr::null_mut();
        // SAFETY: live array handles, valid shape slice, NUL-terminated mode.
        let status = unsafe {
            sys::mlx_kquant_matmul_int8(
                pre.xq.handle.0,
                pre.x_sa.handle.0,
                pre.x_ysum.handle.0,
                self.weight.handle.0,
                self.scales.handle.0,
                biases.handle.0,
                aux.handle.0,
                pre.orig_shape.as_ptr(),
                pre.orig_shape.len(),
                mode.as_ptr(),
                epilogue as i32,
                &mut output,
            )
        };
        match status {
            1 => Ok(Some(MxArray::from_handle(
                output,
                "kquant_matmul_int8_epilogue",
            )?)),
            0 => Ok(None),
            _ => Err(Error::from_reason(
                "K-quant INT8 prefill epilogue matmul construction failed",
            )),
        }
    }

    /// Execute fused `SwiGLU -> INT8` (`silu(gate) * (x @ w.T)`) directly into
    /// a `PreparedInt8Prefill` `(xq, x_sa, x_ysum)` for downstream `down_proj`
    /// on `q4k@t64` (general or uniform `q4ku`) or `iq3s@t64` (Metal),
    /// eliminating the `[M, N]` BF16 intermediate tensor in DRAM.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_swiglu_i8out_int8_prefill(
        &self,
        pre: &PreparedInt8Prefill,
        gate: &MxArray,
    ) -> Result<Option<PreparedInt8Prefill>> {
        self.try_swiglu_i8out_int8_prefill_inner(pre, gate)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_swiglu_i8out_int8_prefill(
        &self,
        pre: &PreparedInt8Prefill,
        gate: &MxArray,
    ) -> Result<Option<PreparedInt8Prefill>> {
        self.try_swiglu_i8out_int8_prefill_inner(pre, gate)
    }

    fn try_swiglu_i8out_int8_prefill_inner(
        &self,
        pre: &PreparedInt8Prefill,
        gate: &MxArray,
    ) -> Result<Option<PreparedInt8Prefill>> {
        if !self.supports_int8_swiglu_i8out() {
            return Ok(None);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        let n = self.weight.shape_at(0)?;
        let mode = CString::new(self.mode.as_str())
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
        let mut out_xq = std::ptr::null_mut();
        let mut out_sa = std::ptr::null_mut();
        let mut out_ysum = std::ptr::null_mut();
        // SAFETY: live array handles, valid shape slice, NUL-terminated mode,
        // writable output slots.
        let status = unsafe {
            sys::mlx_kquant_matmul_int8_swiglu_i8out(
                pre.xq.handle.0,
                pre.x_sa.handle.0,
                pre.x_ysum.handle.0,
                self.weight.handle.0,
                self.scales.handle.0,
                biases.handle.0,
                gate.handle.0,
                pre.orig_shape.as_ptr(),
                pre.orig_shape.len(),
                mode.as_ptr(),
                &mut out_xq,
                &mut out_sa,
                &mut out_ysum,
            )
        };
        match status {
            1 => {
                let mut out_shape = pre.orig_shape.clone();
                if let Some(last) = out_shape.last_mut() {
                    *last = n;
                }
                Ok(Some(PreparedInt8Prefill {
                    xq: MxArray::from_handle(out_xq, "kquant_matmul_int8_swiglu_i8out:xq")?,
                    x_sa: MxArray::from_handle(out_sa, "kquant_matmul_int8_swiglu_i8out:x_sa")?,
                    x_ysum: MxArray::from_handle(
                        out_ysum,
                        "kquant_matmul_int8_swiglu_i8out:x_ysum",
                    )?,
                    orig_shape: out_shape,
                }))
            }
            0 => Ok(None),
            _ => Err(Error::from_reason(
                "K-quant INT8 prefill SwiGLU-i8out construction failed",
            )),
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    fn supports_prepared_sg8(&self) -> bool {
        self.supports_prepared_sg8_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn supports_prepared_sg8(&self) -> bool {
        self.supports_prepared_sg8_inner()
    }

    fn supports_prepared_sg8_inner(&self) -> bool {
        self.mode == "q4k@t64"
            && !self.q4k_uniform
            && self.bits == 4
            && self.group_size == 32
            && self.biases.is_some()
            && self.bias.is_none()
            && self.outer_scale.is_none()
            && self.hadamard.is_none()
            && self.input_amax.is_none()
            && self.output_layout == QuantizedOutputLayout::Native
            && self.weight.shape().is_ok_and(|s| s.as_ref() == [2048, 512])
            && std::env::var_os("MLX_KQUANT_REGISTER_OUTPUT").is_none_or(|v| v == "1")
    }

    /// Direct FP32-output logits for `q4k@t64` (general `M = 3..32` or uniform
    /// `q4ku` `M = 1..32`) via Apple10+ MatmulLaneQuads / uniform column
    /// kernels, avoiding BF16 rounding and extra `astype` copies on `lm_head`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_q4k_head_f32(&self, x: &MxArray) -> Result<Option<MxArray>> {
        self.try_q4k_head_f32_inner(x)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_q4k_head_f32(&self, x: &MxArray) -> Result<Option<MxArray>> {
        self.try_q4k_head_f32_inner(x)
    }

    fn try_q4k_head_f32_inner(&self, x: &MxArray) -> Result<Option<MxArray>> {
        if self.mode != "q4k@t64"
            || self.bits != 4
            || self.group_size != 32
            || self.bias.is_some()
            || self.outer_scale.is_some()
            || self.hadamard.is_some()
            || self.input_amax.is_some()
            || self.output_layout != QuantizedOutputLayout::Native
        {
            return Ok(None);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        let mut out = std::ptr::null_mut();
        // SAFETY: live array handles and writable output slot.
        let status = unsafe {
            mlx_sys::mlx_kquant_matmul_q4k_f32(
                x.as_raw_ptr(),
                self.weight.as_raw_ptr(),
                self.scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                &mut out,
            )
        };
        match status {
            1 => MxArray::from_handle(out, "q4k_head_f32").map(Some),
            0 => Ok(None),
            _ => Err(Error::from_reason("Q4K head FP32 construction failed")),
        }
    }

    /// Fused 2-stage `q4k@t64` (general or uniform `q4ku`, `1 <= M <= 32`) GPU
    /// argmax with optional exact softcap (`softcap > 0.0`) returning `[M]`
    /// Int32 token IDs directly without materializing `[M, N]` logits in DRAM.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_q4k_head_argmax(&self, x: &MxArray, softcap: f32) -> Result<Option<MxArray>> {
        self.try_q4k_head_argmax_inner(x, softcap)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_q4k_head_argmax(&self, x: &MxArray, softcap: f32) -> Result<Option<MxArray>> {
        self.try_q4k_head_argmax_inner(x, softcap)
    }

    fn try_q4k_head_argmax_inner(&self, x: &MxArray, softcap: f32) -> Result<Option<MxArray>> {
        if !softcap.is_finite()
            || softcap < 0.0
            || self.mode != "q4k@t64"
            || self.bits != 4
            || self.group_size != 32
            || self.bias.is_some()
            || self.outer_scale.is_some()
            || self.hadamard.is_some()
            || self.input_amax.is_some()
            || self.output_layout != QuantizedOutputLayout::Native
        {
            return Ok(None);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        let mut out = std::ptr::null_mut();
        // SAFETY: live array handles and writable output slot.
        let status = unsafe {
            mlx_sys::mlx_kquant_matmul_q4k_argmax(
                x.as_raw_ptr(),
                self.weight.as_raw_ptr(),
                self.scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                softcap,
                &mut out,
            )
        };
        match status {
            1 => MxArray::from_handle(out, "q4k_head_argmax").map(Some),
            0 => Ok(None),
            _ => Err(Error::from_reason("Q4K head argmax construction failed")),
        }
    }

    /// Fused 2-stage `q4k@t64` (general or uniform `q4ku`, `1 <= M <= 32`)
    /// zero-DRAM softcap + optional suppressed-token mask + full-vocab
    /// `Dflash2RowsMass` + top-K (`1 <= top_k <= 64`) descending by value,
    /// returning `(top_ids [M, top_k] i32, top_vals [M, top_k] f32,
    /// masses [M, 3] u32)`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_q4k_head_topk64(
        &self,
        x: &MxArray,
        valid_vocab: usize,
        top_k: usize,
        softcap: f32,
        suppressed_token: Option<u32>,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        self.try_q4k_head_topk64_with_flags_inner(
            x,
            valid_vocab,
            top_k,
            softcap,
            suppressed_token,
            0,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_q4k_head_topk64(
        &self,
        x: &MxArray,
        valid_vocab: usize,
        top_k: usize,
        softcap: f32,
        suppressed_token: Option<u32>,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        self.try_q4k_head_topk64_with_flags_inner(
            x,
            valid_vocab,
            top_k,
            softcap,
            suppressed_token,
            0,
        )
    }

    /// Fused 2-stage `q4k@t64` (general or uniform `q4ku`, `1 <= M <= 32`)
    /// zero-DRAM softcap + optional suppressed-token mask + top-K
    /// (`1 <= top_k <= 64`) emitting `(top_ids [M, top_k] i32,
    /// top_vals [M, top_k] f32, masses [M, 3] u32)` directly in ascending
    /// `(val ASC, id DESC)` order (max / smallest-id tie at `top_k - 1`) while
    /// skipping full-vocab online-softmax mass computation (writing
    /// deterministic zeros to `masses`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_q4k_head_topk64_ascending_no_mass(
        &self,
        x: &MxArray,
        valid_vocab: usize,
        top_k: usize,
        softcap: f32,
        suppressed_token: Option<u32>,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        self.try_q4k_head_topk64_with_flags_inner(
            x,
            valid_vocab,
            top_k,
            softcap,
            suppressed_token,
            mlx_sys::MLX_KQUANT_TOPK64_FLAG_SKIP_MASS | mlx_sys::MLX_KQUANT_TOPK64_FLAG_ASCENDING,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_q4k_head_topk64_ascending_no_mass(
        &self,
        x: &MxArray,
        valid_vocab: usize,
        top_k: usize,
        softcap: f32,
        suppressed_token: Option<u32>,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        self.try_q4k_head_topk64_with_flags_inner(
            x,
            valid_vocab,
            top_k,
            softcap,
            suppressed_token,
            mlx_sys::MLX_KQUANT_TOPK64_FLAG_SKIP_MASS | mlx_sys::MLX_KQUANT_TOPK64_FLAG_ASCENDING,
        )
    }

    fn try_q4k_head_topk64_with_flags_inner(
        &self,
        x: &MxArray,
        valid_vocab: usize,
        top_k: usize,
        softcap: f32,
        suppressed_token: Option<u32>,
        flags: u32,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        if !softcap.is_finite()
            || softcap < 0.0
            || !(1..=64).contains(&top_k)
            || self.mode != "q4k@t64"
            || self.bits != 4
            || self.group_size != 32
            || self.bias.is_some()
            || self.outer_scale.is_some()
            || self.hadamard.is_some()
            || self.input_amax.is_some()
            || self.output_layout != QuantizedOutputLayout::Native
        {
            return Ok(None);
        }
        let Ok(valid_vocab_i32) = i32::try_from(valid_vocab) else {
            return Ok(None);
        };
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        let mut out_ids = std::ptr::null_mut();
        let mut out_vals = std::ptr::null_mut();
        let mut out_masses = std::ptr::null_mut();
        // SAFETY: live array handles and writable output slots.
        let status = unsafe {
            mlx_sys::mlx_kquant_matmul_q4k_topk64(
                x.as_raw_ptr(),
                self.weight.as_raw_ptr(),
                self.scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                valid_vocab_i32,
                top_k as i32,
                softcap,
                suppressed_token.unwrap_or(u32::MAX),
                flags,
                &mut out_ids,
                &mut out_vals,
                &mut out_masses,
            )
        };
        match status {
            1 => {
                let ids = MxArray::from_handle(out_ids, "q4k_head_topk64_ids");
                let vals = MxArray::from_handle(out_vals, "q4k_head_topk64_vals");
                let masses = MxArray::from_handle(out_masses, "q4k_head_topk64_masses");
                Ok(Some((ids?, vals?, masses?)))
            }
            0 => Ok(None),
            _ => Err(Error::from_reason("Q4K head topk64 construction failed")),
        }
    }

    /// Whether this projection runs the Apple10+ Metal 4 8-SG `matrix_nax`
    /// decode kernels (returns `false` on CUDA and non-Apple10 devices).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn supports_metal_matrix_nax(&self) -> bool {
        self.supports_metal_matrix_nax_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn supports_metal_matrix_nax(&self) -> bool {
        self.supports_metal_matrix_nax_inner()
    }

    #[cfg(target_os = "macos")]
    fn supports_metal_matrix_nax_inner(&self) -> bool {
        if crate::accelerator::cuda_ops_available()
            || !crate::accelerator::metal_ops_available()
            || !crate::accelerator::caps().metal_nax
            || self.bias.is_some()
            || self.has_any_outer_scale()
            || self.hadamard.is_some()
            || self.input_amax.is_some()
            || self.capture_input.is_some()
            || self.decode_sidecars.is_some()
            || self.output_layout != QuantizedOutputLayout::Native
            || (self.planes.is_some() && !planes_route_off())
            || self.biases.is_none()
        {
            return false;
        }
        let mode_ok = matches!(
            (self.mode.as_str(), self.bits, self.group_size),
            ("q4k@t64", 4, 32) | ("q5k@t64", 5, 32) | ("q6k@t64", 6, 16) | ("iq3s@t64", 3, 32)
        );
        // SAFETY: read-only capability query on the active Metal GPU.
        mode_ok && unsafe { sys::mlx_kquant_q4k_matrix_nax_supported() }
    }

    #[cfg(not(target_os = "macos"))]
    fn supports_metal_matrix_nax_inner(&self) -> bool {
        false
    }

    /// Fused single-dispatch dual-quant 8-SG `matrix_nax` projection computing
    /// `concat(a(x), b(x), axis=-1)` for `1 <= M <= 32` BF16 activations on
    /// Apple10+ Metal 4 for supported Tiled64 pairs (`(q5k, iq3s)`, `(q5k, q4k)`,
    /// `(q4k, iq3s)`, `(q6k, iq3s)`). Returns `Ok(None)` when off-contract or
    /// unsupported so callers fall back cleanly.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn dual_matrix_forward(
        x: &MxArray,
        a: &QuantizedLinear,
        b: &QuantizedLinear,
    ) -> Result<Option<MxArray>> {
        Self::dual_matrix_forward_inner(x, a, b)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn dual_matrix_forward(
        x: &MxArray,
        a: &QuantizedLinear,
        b: &QuantizedLinear,
    ) -> Result<Option<MxArray>> {
        Self::dual_matrix_forward_inner(x, a, b)
    }

    #[cfg(target_os = "macos")]
    fn dual_matrix_forward_inner(
        x: &MxArray,
        a: &QuantizedLinear,
        b: &QuantizedLinear,
    ) -> Result<Option<MxArray>> {
        use crate::array::DType;
        if crate::accelerator::cuda_ops_available()
            || !crate::accelerator::metal_ops_available()
            || !crate::accelerator::caps().metal_nax
            || x.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let ndim = x.ndim()?;
        if ndim < 1 {
            return Ok(None);
        }
        let k = x.shape_at(ndim - 1)?;
        if k <= 0 || k % 256 != 0 {
            return Ok(None);
        }
        let rows = x.size()? as i64 / k;
        if !(1..=32).contains(&rows) {
            return Ok(None);
        }
        let side_plain = |q: &QuantizedLinear| -> bool {
            q.bias.is_none()
                && !q.has_any_outer_scale()
                && q.hadamard.is_none()
                && q.input_amax.is_none()
                && q.capture_input.is_none()
                && q.decode_sidecars.is_none()
                && !q.q4k_uniform
                && q.output_layout == QuantizedOutputLayout::Native
                && (q.planes.is_none() || planes_route_off())
        };
        if !side_plain(a) || !side_plain(b) {
            return Ok(None);
        }
        let (mode_a, mode_b) = match (
            (a.mode.as_str(), a.bits, a.group_size),
            (b.mode.as_str(), b.bits, b.group_size),
        ) {
            (("q5k@t64", 5, 32), ("iq3s@t64", 3, 32)) => (c"q5k@t64", c"iq3s@t64"),
            (("q5k@t64", 5, 32), ("q4k@t64", 4, 32)) => (c"q5k@t64", c"q4k@t64"),
            (("q4k@t64", 4, 32), ("iq3s@t64", 3, 32)) => (c"q4k@t64", c"iq3s@t64"),
            (("q6k@t64", 6, 16), ("iq3s@t64", 3, 32)) => (c"q6k@t64", c"iq3s@t64"),
            _ => return Ok(None),
        };
        let (Some(biases_a), Some(biases_b)) = (a.biases.as_ref(), b.biases.as_ref()) else {
            return Ok(None);
        };
        // SAFETY: `x` and both projections' packed tensors are live `MxArray`
        // handles, and `mode_a` / `mode_b` are NUL-terminated static C strings.
        let handle = unsafe {
            sys::mlx_kquant_dual_matrix_matmul(
                x.as_raw_ptr(),
                a.weight.as_raw_ptr(),
                a.scales.as_raw_ptr(),
                biases_a.as_raw_ptr(),
                mode_a.as_ptr(),
                b.weight.as_raw_ptr(),
                b.scales.as_raw_ptr(),
                biases_b.as_raw_ptr(),
                mode_b.as_ptr(),
            )
        };
        if handle.is_null() {
            return Ok(None);
        }
        MxArray::from_handle(handle, "kquant_dual_matrix_matmul").map(Some)
    }

    #[cfg(not(target_os = "macos"))]
    fn dual_matrix_forward_inner(
        _x: &MxArray,
        _a: &QuantizedLinear,
        _b: &QuantizedLinear,
    ) -> Result<Option<MxArray>> {
        Ok(None)
    }

    fn try_head_f32(&self, x: &MxArray) -> Result<Option<MxArray>> {
        if self.mode != "q6k@t64"
            || self.bits != 6
            || self.group_size != 16
            || self.bias.is_some()
            || self.outer_scale.is_some()
            || self.hadamard.is_some()
            || self.input_amax.is_some()
            || self.output_layout != QuantizedOutputLayout::Native
            || !std::env::var("MLX_DFLASH2_HEAD_FP32").is_ok_and(|v| v == "1")
        {
            return Ok(None);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        let mut out = std::ptr::null_mut();
        let status = unsafe {
            mlx_sys::mlx_kquant_head_f32(
                x.as_raw_ptr(),
                self.weight.as_raw_ptr(),
                self.scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                &mut out,
            )
        };
        match status {
            1 => MxArray::from_handle(out, "q6k_head_f32").map(Some),
            0 => Ok(None),
            _ => Err(Error::from_reason("Q6 head FP32 construction failed")),
        }
    }

    #[cfg(target_os = "macos")]
    fn try_mixed_affine_qmv(&self, x: &MxArray) -> Result<Option<MxArray>> {
        use crate::array::DType;
        // BF16 activation/output and FP16 sidecars stay in their stored types;
        // unpacking and accumulation happen in FP32 registers inside the QMV.
        if !mixed_affine_qmv_enabled()
            || self.bias.is_some()
            || self.outer_scale.is_some()
            || self.mode != DEFAULT_QUANT_MODE
            || self.bits != 4
            || self.group_size != 32
            || x.dtype()? != DType::BFloat16
            || self.weight.ndim()? != 2
            || !unsafe { sys::mlx_metal_is_available() }
        {
            return Ok(None);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        let (scales, biases) = self
            .decode_sidecars
            .as_deref()
            .map(|(s, b)| (s, b.as_ref()))
            .unwrap_or((&self.scales, Some(biases)));
        let shape = x.shape()?;
        let Some(&k) = shape.last() else {
            return Ok(None);
        };
        if k == 0
            || k % 32 != 0
            || shape[..shape.len() - 1].iter().product::<i64>() != 1
            || self.weight.shape_at(0)? % 8 != 0
            || !matches!(scales.dtype()?, DType::Float16 | DType::Float32)
            || biases.is_some_and(|b| b.dtype().ok() != scales.dtype().ok())
        {
            return Ok(None);
        }
        let raw = unsafe {
            sys::mlx_affine_qmv_bf16(
                x.handle.0,
                self.weight.handle.0,
                scales.handle.0,
                biases.map_or(std::ptr::null_mut(), |b| b.handle.0),
            )
        };
        Ok(Some(MxArray::from_handle(raw, "mixed affine qmv")?))
    }

    /// Metal BF16-I/O matmul for exact symmetric Q8_0 (`mode == "affine"`,
    /// `bits == 8`, `group_size == 32`, `biases == -128 * scales`): runs
    /// `mlx_inkling2_q8_sym_matmul_bf16` directly on BF16 input with native
    /// FP16 scales in exact FP32 accumulation (NAX `1..=16384` on Apple10+,
    /// non-NAX SIMD `1..=32` on M1–M4).
    ///
    /// - Compacted `self.symmetric_q8` (`biases == None`, native Float16 scales,
    ///   e.g. Qwen3.5 Metal GGUF, DFlash2 Q8_0 draft & Inkling-2-Mini): enabled
    ///   for `1 <= M <= max_rows` on BOTH `forward` (`round_affine_to_act = true`)
    ///   and `forward_keep_f32` / `forward_logits_keep_f32` (`round_affine_to_act
    ///   = false`, emitting FP32 directly via `output_f32 = true`) without
    ///   synthesizing temporary `scales * -128.0` biases or casting sidecars.
    /// - Promoted `self.q8_symmetric_128` (`biases == Some(F32)` with retained
    ///   `q8_scales_f16`): stays at `9 <= M <= max_rows` for `round_affine_to_act
    ///   = true` so `M = 1..=8` decode/verify and promoted-F32 `forward_keep_f32`
    ///   stay untouched.
    /// - On non-NAX Macs (`!is_nax`) with `rows > 32`, falls through to the exact
    ///   FP32-sidecar MLX fallback rather than `mlx_qwen_image_21_q8_gemm_simd`
    ///   because `q8_simd_dequant_store16` truncates dequantized Q8_0 weights to
    ///   7-bit-mantissa `bfloat` before MMA (~1.5% relative error vs FP32 parity).
    #[cfg(target_os = "macos")]
    fn try_metal_sym_q8_bf16_prefill(
        &self,
        x: &MxArray,
        round_affine_to_act: bool,
    ) -> Result<Option<MxArray>> {
        use crate::array::DType;
        if crate::accelerator::cuda_ops_available()
            || self.mode != DEFAULT_QUANT_MODE
            || self.bits != 8
            || self.group_size != 32
            || !(self.q8_symmetric_128 || self.symmetric_q8)
            || (!round_affine_to_act && !self.symmetric_q8)
            || self.outer_scale.is_some()
            || self.hadamard.is_some()
            || self.decode_sidecars.is_some()
            || x.dtype()? != DType::BFloat16
            || self.weight.ndim()? != 2
            || self.weight.dtype()? != DType::Uint32
        {
            return Ok(None);
        }
        let scales_f16 = if self.scales.dtype()? == DType::Float16 {
            &self.scales
        } else if let Some(s16) = self.q8_scales_f16.as_ref() {
            s16
        } else {
            return Ok(None);
        };
        if scales_f16.ndim()? != 2 || scales_f16.dtype()? != DType::Float16 {
            return Ok(None);
        }
        let shape = x.shape()?;
        if shape.len() < 2 {
            return Ok(None);
        }
        let k = shape[shape.len() - 1];
        if k <= 0 || k % 32 != 0 {
            return Ok(None);
        }
        if !unsafe { sys::mlx_metal_is_available() && sys::mlx_default_device() == 1 } {
            return Ok(None);
        }
        let rows = x.size()? as i64 / k;
        let is_nax = unsafe { sys::mlx_metal_is_nax_available() };
        let max_rows = if is_nax { 16384 } else { 32 };
        let min_rows = if self.symmetric_q8 { 1 } else { 9 };
        if !(min_rows..=max_rows).contains(&rows) {
            return Ok(None);
        }
        let x_2d = if shape.len() == 2 {
            x.clone()
        } else {
            x.reshape(&[rows, k])?
        };
        let output_f32 = !round_affine_to_act || self.bias.is_some();
        let raw = unsafe {
            sys::mlx_inkling2_q8_sym_matmul_bf16(
                x_2d.handle.0,
                self.weight.handle.0,
                scales_f16.handle.0,
                output_f32,
            )
        };
        if raw.is_null() {
            return Ok(None);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        METAL_SYM_Q8_PREFILL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let out_2d = MxArray::from_handle(raw, "metal_sym_q8_bf16_prefill")?;
        let mut out = if shape.len() == 2 {
            out_2d
        } else {
            let out_n = self.weight.shape_at(0)?;
            out_2d.reshape(&with_last(&shape, out_n))?
        };
        if let Some(ref b) = self.bias {
            let b_f32;
            let bias = if b.dtype()? == DType::Float32 {
                b
            } else {
                b_f32 = b.astype(DType::Float32)?;
                &b_f32
            };
            out = out.add(bias)?;
            if round_affine_to_act {
                out = out.astype(DType::BFloat16)?;
            }
        }
        Ok(Some(out))
    }

    /// Try Metal 4 NAX K-quant `p128_bf16` GEMM with fused 1D `[N]` BF16 bias
    /// (`StoreEpilogue::Bias = 3`) or 1D bias + tanh-GELU (`StoreEpilogue::BiasGeluApprox = 4`).
    ///
    /// Returns `Ok(Some(out))` when fused (the caller MUST NOT add `self.bias` a second time),
    /// or `Ok(None)` when off-contract (`M < 65`, non-NAX, unsupported mode/dtype/shape) so
    /// the caller falls back cleanly to `mlx_quantized_matmul` + separate bias/GELU.
    fn try_metal_kquant_bias_epilogue(
        &self,
        x: &MxArray,
        gelu_approx: bool,
    ) -> Result<Option<MxArray>> {
        use crate::array::DType;
        if crate::accelerator::cuda_ops_available()
            || !unsafe { sys::mlx_metal_is_available() && sys::mlx_metal_is_nax_available() }
            || self.outer_scale.is_some()
            || self.hadamard.is_some()
            || self.input_amax.is_some()
            || self.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || self.decode_sidecars.is_some()
            || self.output_layout != QuantizedOutputLayout::Native
            || !matches!(
                self.mode.as_str(),
                "q6k@t64" | "q5k@t64" | "q4k@t64" | "iq4xs@t64" | "iq4nl@t64"
            )
        {
            return Ok(None);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(None);
        };
        let Some(bias) = self.bias.as_ref() else {
            return Ok(None);
        };
        if x.dtype()? != DType::BFloat16 || bias.ndim()? != 1 || bias.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let ndim = x.ndim()?;
        if ndim < 1 {
            return Ok(None);
        }
        let k = x.shape_at(ndim - 1)?;
        if k <= 0 {
            return Ok(None);
        }
        let rows = x.size()? as i64 / k;
        if rows < 65 {
            return Ok(None);
        }
        let mode_owned;
        let mode_ptr = match intern_quant_mode(self.mode.as_str()) {
            Some(cstr) => cstr.as_ptr(),
            None => {
                mode_owned = CString::new(self.mode.as_str())
                    .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
                mode_owned.as_ptr()
            }
        };
        let epilogue = if gelu_approx {
            StoreEpilogue::BiasGeluApprox as i32
        } else {
            StoreEpilogue::Bias as i32
        };
        let mut output = std::ptr::null_mut();
        // SAFETY: live `MxArray` handles, NUL-terminated mode string, and writable out slot.
        let status = unsafe {
            sys::mlx_kquant_matmul_epilogue(
                x.handle.0,
                self.weight.handle.0,
                self.scales.handle.0,
                biases.handle.0,
                bias.handle.0,
                mode_ptr,
                epilogue,
                &mut output,
            )
        };
        match status {
            1 => Ok(Some(MxArray::from_handle(
                output,
                "kquant_matmul_bias_epilogue",
            )?)),
            0 => Ok(None),
            _ => Err(Error::from_reason(
                "K-quant 1D bias store epilogue construction failed",
            )),
        }
    }

    /// Map Tiled64 K-quant modes supported by Metal 4 NAX `p128` fused LoRA / `gelu_i8out`
    /// kernels to `kquant::Mode` integer IDs (`Q6K = 0`, `Q5K = 2`).
    #[inline]
    fn kquant_p128_lora_mode_id(&self) -> Option<i32> {
        match self.mode.as_str() {
            "q6k@t64" => Some(0), // kquant::Mode::Q6K
            "q5k@t64" => Some(2), // kquant::Mode::Q5K
            _ => None,
        }
    }

    /// Shared eligibility guard for Metal 4 NAX `p128` fused LoRA and `gelu_i8out` dispatches.
    #[inline]
    fn check_metal_kquant_p128_lora_guards(&self) -> Option<(&MxArray, i32)> {
        if crate::accelerator::cuda_ops_available()
            || !crate::accelerator::metal_ops_available()
            || !crate::accelerator::caps().metal_nax
            || self.capture_input.is_some()
            || self.outer_scale.is_some()
            || self.hadamard.is_some()
            || self.input_amax.is_some()
            || self.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || self.decode_sidecars.is_some()
            || self.output_layout != QuantizedOutputLayout::Native
        {
            return None;
        }
        let mode_id = self.kquant_p128_lora_mode_id()?;
        let biases = self.biases.as_ref()?;
        Some((biases, mode_id))
    }

    /// Try Metal 4 NAX `p128_bf16` K-quant (`q6k@t64` / `q5k@t64`) fused GEMM + BF16 LoRA Up
    /// (+ optional 1D `[N]` BF16 bias [+ tanh-GELU]) in a single dispatch.
    ///
    /// Returns `Ok(Some(out))` when fused (bias and LoRA are already applied), or `Ok(None)`
    /// when off-contract (`M < 18`, non-NAX, unsupported mode/dtype/shape) for clean fallback.
    pub fn try_metal_kquant_lora_epilogue(
        &self,
        x: &MxArray,
        lora_h: &MxArray,
        lora_up: &MxArray,
        gelu_approx: bool,
    ) -> Result<Option<MxArray>> {
        use crate::array::DType;
        let Some((biases, mode_id)) = self.check_metal_kquant_p128_lora_guards() else {
            return Ok(None);
        };
        if x.dtype()? != DType::BFloat16
            || lora_h.dtype()? != DType::BFloat16
            || lora_up.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let bias_ptr = match self.bias.as_ref() {
            Some(b) => {
                if b.ndim()? != 1 || b.dtype()? != DType::BFloat16 {
                    return Ok(None);
                }
                b.as_raw_ptr().cast_const()
            }
            None => std::ptr::null(),
        };
        let ndim = x.ndim()?;
        if ndim < 2 {
            return Ok(None);
        }
        let k = x.shape_at(ndim - 1)?;
        if k <= 0 {
            return Ok(None);
        }
        let rows = x.size()? as i64 / k;
        if rows < 18 {
            return Ok(None);
        }
        let epilogue = if gelu_approx {
            StoreEpilogue::BiasGeluApprox as i32
        } else if self.bias.is_some() {
            StoreEpilogue::Bias as i32
        } else {
            0
        };
        let mut output = std::ptr::null_mut();
        // SAFETY: all non-null pointers are live `MxArray` handles; `output` is a writable out slot.
        let status = unsafe {
            sys::mlx_kquant_matmul_lora_epilogue(
                x.as_raw_ptr().cast_const(),
                self.weight.as_raw_ptr().cast_const(),
                self.scales.as_raw_ptr().cast_const(),
                biases.as_raw_ptr().cast_const(),
                bias_ptr,
                lora_h.as_raw_ptr().cast_const(),
                lora_up.as_raw_ptr().cast_const(),
                mode_id,
                epilogue,
                &mut output,
            )
        };
        match status {
            1 => {
                if output.is_null() {
                    return Err(Error::from_reason(
                        "K-quant fused LoRA epilogue returned success with null output",
                    ));
                }
                Ok(Some(MxArray::from_handle(
                    output,
                    "kquant_matmul_lora_epilogue",
                )?))
            }
            0 => {
                if !output.is_null() {
                    unsafe { sys::mlx_array_delete(output) };
                }
                Ok(None)
            }
            _ => {
                if !output.is_null() {
                    unsafe { sys::mlx_array_delete(output) };
                }
                Err(Error::from_reason(
                    "K-quant fused LoRA epilogue construction failed",
                ))
            }
        }
    }

    /// Try Metal 4 NAX `p128_bf16` K-quant (`q6k@t64` / `q5k@t64`) fused GEMM + optional BF16
    /// LoRA Up + optional 1D bias + tanh-GELU + Splash Tiled64 INT8 `(xq, x_sa)` emission.
    ///
    /// When `emit_bf16 == false`, skips allocating/writing the BF16 intermediate (`Ok(Some((None, xq, x_sa)))`).
    /// Returns `Ok(None)` when off-contract or declined for clean fallback.
    pub fn try_metal_kquant_gelu_i8out(
        &self,
        x: &MxArray,
        lora: Option<(&MxArray, &MxArray)>,
        emit_bf16: bool,
    ) -> Result<Option<(Option<MxArray>, MxArray, MxArray)>> {
        use crate::array::DType;
        if !splash_q8_int8_prefill_available() {
            return Ok(None);
        }
        let Some((biases, mode_id)) = self.check_metal_kquant_p128_lora_guards() else {
            return Ok(None);
        };
        if x.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let bias_ptr = match self.bias.as_ref() {
            Some(b) => {
                if b.ndim()? != 1 || b.dtype()? != DType::BFloat16 {
                    return Ok(None);
                }
                b.as_raw_ptr().cast_const()
            }
            None => std::ptr::null(),
        };
        let (lora_h_ptr, lora_up_ptr) = match lora {
            Some((lh, lup)) => {
                if lh.dtype()? != DType::BFloat16 || lup.dtype()? != DType::BFloat16 {
                    return Ok(None);
                }
                (lh.as_raw_ptr().cast_const(), lup.as_raw_ptr().cast_const())
            }
            None => (std::ptr::null(), std::ptr::null()),
        };
        let ndim = x.ndim()?;
        if ndim < 2 {
            return Ok(None);
        }
        let k = x.shape_at(ndim - 1)?;
        if k <= 0 {
            return Ok(None);
        }
        let rows = x.size()? as i64 / k;
        if rows < 18 {
            return Ok(None);
        }
        let mut out_y = std::ptr::null_mut();
        let mut out_xq = std::ptr::null_mut();
        let mut out_x_sa = std::ptr::null_mut();
        // SAFETY: all non-null inputs are live `MxArray` handles; out slots are writable.
        let status = unsafe {
            sys::mlx_kquant_matmul_gelu_i8out(
                x.as_raw_ptr().cast_const(),
                self.weight.as_raw_ptr().cast_const(),
                self.scales.as_raw_ptr().cast_const(),
                biases.as_raw_ptr().cast_const(),
                bias_ptr,
                lora_h_ptr,
                lora_up_ptr,
                mode_id,
                emit_bf16,
                if emit_bf16 {
                    &mut out_y
                } else {
                    std::ptr::null_mut()
                },
                &mut out_xq,
                &mut out_x_sa,
            )
        };
        match status {
            1 => {
                if (emit_bf16 && out_y.is_null()) || out_xq.is_null() || out_x_sa.is_null() {
                    if !out_y.is_null() {
                        unsafe { sys::mlx_array_delete(out_y) };
                    }
                    if !out_xq.is_null() {
                        unsafe { sys::mlx_array_delete(out_xq) };
                    }
                    if !out_x_sa.is_null() {
                        unsafe { sys::mlx_array_delete(out_x_sa) };
                    }
                    return Err(Error::from_reason(
                        "K-quant fused GELU+INT8 emission returned success with null output",
                    ));
                }
                if !emit_bf16 && !out_y.is_null() {
                    unsafe { sys::mlx_array_delete(out_y) };
                }
                let y_res = if emit_bf16 {
                    Some(MxArray::from_handle(out_y, "kquant_matmul_gelu_i8out:y"))
                } else {
                    None
                };
                let xq_res = MxArray::from_handle(out_xq, "kquant_matmul_gelu_i8out:xq");
                let x_sa_res = MxArray::from_handle(out_x_sa, "kquant_matmul_gelu_i8out:x_sa");
                let y = match y_res {
                    Some(r) => Some(r?),
                    None => None,
                };
                Ok(Some((y, xq_res?, x_sa_res?)))
            }
            0 => {
                if !out_y.is_null() {
                    unsafe { sys::mlx_array_delete(out_y) };
                }
                if !out_xq.is_null() {
                    unsafe { sys::mlx_array_delete(out_xq) };
                }
                if !out_x_sa.is_null() {
                    unsafe { sys::mlx_array_delete(out_x_sa) };
                }
                Ok(None)
            }
            _ => {
                if !out_y.is_null() {
                    unsafe { sys::mlx_array_delete(out_y) };
                }
                if !out_xq.is_null() {
                    unsafe { sys::mlx_array_delete(out_xq) };
                }
                if !out_x_sa.is_null() {
                    unsafe { sys::mlx_array_delete(out_x_sa) };
                }
                Err(Error::from_reason(
                    "K-quant fused GELU+INT8 emission construction failed",
                ))
            }
        }
    }

    /// Forward pass using quantized_matmul (sym8 routes to the int8 W8A8
    /// kernels instead — `mlx_quantized_matmul` has no sym8 pack).
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_with_rounding(x, !self.preserve_promoted_dtype)
    }

    /// Expected output dtype of [`Self::forward`] for `activation_dtype`
    /// without materializing or dequantizing weights.
    pub(crate) fn expected_output_dtype(
        &self,
        activation_dtype: crate::array::DType,
    ) -> Option<crate::array::DType> {
        use crate::array::DType;
        if !self.preserve_promoted_dtype {
            return Some(activation_dtype);
        }
        let mut out = match self.scales.dtype().ok()? {
            dt @ (DType::Float16 | DType::BFloat16 | DType::Float32) => {
                activation_dtype.promote_float(dt)?
            }
            _ => activation_dtype,
        };
        if self.outer_scale.is_some() {
            out = DType::Float32;
        }
        if let Some(ref b) = self.bias {
            out = out.promote_float(b.dtype().ok()?)?;
        }
        Some(out)
    }

    /// Forward pass with fused 1D bias + tanh-GELU epilogue (`gelu_approx(self.forward(x))`).
    ///
    /// On Metal 4 NAX with `M >= 65` and a 1D BF16 linear `bias` on a supported Tiled64 K-quant
    /// mode (`q6k@t64`, `q5k@t64`, `q4k@t64`, `iq4xs@t64`, `iq4nl@t64`), executes a single fused
    /// `p128_bias_gelu_bf16` dispatch; otherwise computes `self.forward(x)` followed by tanh-GELU.
    pub fn forward_with_gelu_approx(&self, x: &MxArray) -> Result<MxArray> {
        if self.capture_input.is_none()
            && let Some(out) = self.try_metal_kquant_bias_epilogue(x, true)?
        {
            return Ok(out);
        }
        let out = self.forward(x)?;
        apply_gelu_approx_metal_or_fallback(&out)
    }

    /// Like [`Self::forward`], but skips the trailing FP32->BF16 cast when an
    /// affine `quantized_matmul` already produced FP32 (for `lm_head` callers
    /// that consume FP32 logits directly).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_keep_f32(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_with_rounding(x, false)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_keep_f32(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_with_rounding(x, false)
    }

    fn forward_with_rounding(&self, x: &MxArray, round_affine_to_act: bool) -> Result<MxArray> {
        // Optional research capture uses actual post-normalization activations
        // from a real session, once per projection. Never enabled in benchmarks.
        if let Some(capture) = &self.capture_input {
            let (path, captured) = &**capture;
            if captured.get().is_none() {
                let shape = x.shape()?;
                if !shape.is_empty() && shape[..shape.len() - 1].iter().product::<i64>() == 1 {
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| Error::from_reason(e.to_string()))?;
                    }
                    crate::utils::safetensors::save_safetensors(
                        path,
                        &mut HashMap::from([("x".to_string(), x.clone())]),
                        None,
                    )?;
                    let _ = captured.set(());
                }
            }
        }
        // CUDA Sym8 fast path: fused Hadamard-1024 + INT8 quant + IMMA GEMM
        // runs BEFORE the Metal NAX `self.hadamard.apply` path so macOS Metal
        // behavior stays 100% untouched.
        if crate::accelerator::cuda_sym8_available() && self.mode == SYM8_MODE && self.s_w.is_some()
        {
            return self.forward_sym8_cuda(x);
        }
        let transformed = self
            .hadamard
            .as_ref()
            .map(|t| t.apply(x, false))
            .transpose()?;
        let x = transformed.as_ref().unwrap_or(x);
        // Hoisted FP32 scale/bias metadata requires FP32 projection inputs,
        // but a normal Prism load feeds the transform the 16-bit residual
        // stream (the packed embedding keeps FP16 scales). Promote the
        // transformed activation instead of rejecting the dtype; the
        // transform itself keeps its residual-dtype output contract so
        // same-input projections still share one cached result.
        // Not for sym8: its `scales` is the f32 `s_w` by construction and
        // the int8 kernels take the rotated bf16 activation directly
        // (`mlx_w8a8_linear_nk` would only cast an f32 x back to bf16).
        let xp_owned;
        let x = if self.hadamard.is_some()
            && self.mode != SYM8_MODE
            && self.scales.dtype()? == crate::array::DType::Float32
            && x.dtype()? != crate::array::DType::Float32
        {
            xp_owned = x.astype(crate::array::DType::Float32)?;
            &xp_owned
        } else {
            x
        };
        // Whether THIS thread is the calibrating model thread (thread-local, so
        // a concurrently-running inference model on another thread never trips
        // this). Read once and reused for both the tap and the fake-quant
        // suppression below.
        let calibrating =
            crate::calibration::activation_amax::ActivationAmaxCollector::is_calibrating();

        // Activation-amax calibration tap (modelopt MaxCalibrator): record the
        // raw bf16 `max|x|` BEFORE any fake-quant (which is suppressed while
        // calibrating, below, so a re-calibration stays at raw-bf16 parity).
        //
        // The tap PRODUCES an `input_amax`; the fake-quant below CONSUMES one,
        // so this `mode == MXFP8_MODE` gate is deliberately NARROWER than
        // `admits_static_fp8_activation()` and must stay that way. It is the
        // only nvidia-recipe test there is: the qwen3_5 loaders attach an
        // `amax_key` to every attn/GDN site whatever its quant mode, and
        // `--q-recipe unsloth --q-bits 6 --q-group-size 32` packs those sites
        // as affine 8/32. Widening the tap would make `mlx calibrate` rewrite
        // such a checkpoint's config.json with `input_amax` — switching on FP8
        // activation fake-quant for a model that was never a W8A8_FP8 source.
        if calibrating
            && self.mode == MXFP8_MODE
            && let Some(keys) = &self.amax_keys
        {
            // A `concat_rows` merge of two calibration sites carries both keys
            // and records the shared input under each — the same `max|x|` the
            // unmerged pair would have recorded.
            crate::calibration::activation_amax::ActivationAmaxCollector::record(&keys.0, x)?;
            if let Some(peer) = &keys.1 {
                crate::calibration::activation_amax::ActivationAmaxCollector::record(peer, x)?;
            }
        }

        // Calibrated per-tensor FP8 (E4M3) activation fake-quant, matching
        // NVIDIA modelopt's static W8A8 attention/GDN math. SUPPRESSED while
        // this thread is calibrating: the calibration pass must measure the raw
        // bf16 activation regardless of any existing `input_amax` (an upstream
        // fake-quant would perturb downstream activations, breaking raw-bf16
        // MaxCalibrator parity on a re-calibration).
        //
        // Otherwise the gate requires BOTH a positive `input_amax` AND
        // `admits_static_fp8_activation()`, so a stale or hand-edited config
        // cannot fake-quant a projection that was never calibrated — the
        // invariant is enforced here rather than trusted from the loaders.
        // Apple GPUs have no fp8 matmul hardware: numeric parity, not speed.
        let xq_owned;
        let x = if calibrating {
            x
        } else {
            match self.input_amax {
                Some(amax) if amax > 0.0 && self.admits_static_fp8_activation() => {
                    xq_owned = crate::quant::fp8_activation::fp8_fake_quant(x, amax)?;
                    &xq_owned
                }
                _ => x,
            }
        };

        if self.mode == SYM8_MODE {
            return self.forward_sym8(x);
        }

        if self.mode == FP8_E4M3_MODE {
            let weight = self.fp8_dequant_weight.as_ref().ok_or_else(|| {
                Error::from_reason(
                    "plain FP8 QuantizedLinear missing load-time BF16 reconstruction",
                )
            })?;
            let fallback_weight_t;
            let weight_t = match weight {
                PlainFp8Weight::Transposed(weight_t) => weight_t,
                PlainFp8Weight::Source(weight) => {
                    fallback_weight_t = weight.transpose(Some(&[1, 0]))?;
                    &fallback_weight_t
                }
            };
            let input_dtype = x.dtype()?;
            let promote_f16 =
                self.outer_scale.is_some() && input_dtype == crate::array::DType::Float16;
            let x_f32_owned;
            let x_in = if promote_f16 {
                x_f32_owned = x.astype(crate::array::DType::Float32)?;
                &x_f32_owned
            } else {
                x
            };
            let mut result = x_in.matmul(weight_t)?;
            if let Some(outer) = self.outer_scale() {
                let outer_f32 = if outer.dtype()? == crate::array::DType::Float32 {
                    outer.clone()
                } else {
                    outer.astype(crate::array::DType::Float32)?
                };
                let res_f32 = if result.dtype()? == crate::array::DType::Float32 {
                    result
                } else {
                    result.astype(crate::array::DType::Float32)?
                };
                result = res_f32.mul(&outer_f32)?;
            }
            if let Some(ref b) = self.bias {
                result = result.add(b)?;
            }
            if self.outer_scale.is_some() && round_affine_to_act && result.dtype()? != input_dtype {
                result = result.astype(input_dtype)?;
            }
            return Ok(result);
        }

        // Affine QMM promotes mixed activation/sidecar dtypes (for example,
        // BF16 activations with GGUF FP16 scales/biases) to FP32. Keep that
        // arithmetic, including the additive linear bias below, then restore
        // the model activation dtype at the projection boundary. Other modes
        // already define their output dtype from `x` and stay untouched.
        let activation_dtype = if self.mode == DEFAULT_QUANT_MODE {
            Some(x.dtype()?)
        } else {
            None
        };

        #[cfg(target_os = "macos")]
        if round_affine_to_act && let Some(output) = self.try_mixed_affine_qmv(x)? {
            return Ok(output);
        }

        // CUDA affine / symmetric (`biases == None, symmetric_q8 == true`) Q8_0
        // (bits=8, group_size=32) fast path with BF16 `x` and F32 / BF16 / F16
        // sidecars: small-row (M in 1..=16) stays packed in `mlx_affine_q8_few_cuda`;
        // M >= 17 with F16 sidecars uses the direct Q8_0 Tensor-Core prefill kernel
        // (`q8_prefill_cuda`, zero retained dense BF16 weight cache — exact BF16 MMA
        // below M=128 and auto-grouped INT8 TC at M >= 128), falling back cleanly to
        // `dequant_q8_bf16_cuda` + cuBLAS when declined (e.g. odd N) or for non-F16
        // sidecars.
        if round_affine_to_act
            && crate::accelerator::cuda_ops_available()
            && activation_dtype == Some(crate::array::DType::BFloat16)
            && self.bits == 8
            && self.group_size == 32
            && self.outer_scale.is_none()
            && (self.biases.is_some() || self.symmetric_q8)
        {
            let scale_dtype = self.scales.dtype()?;
            let biases_dtype_ok = match &self.biases {
                Some(b) => b.dtype()? == scale_dtype,
                None => true,
            };
            if biases_dtype_ok
                && matches!(
                    scale_dtype,
                    crate::array::DType::Float32
                        | crate::array::DType::BFloat16
                        | crate::array::DType::Float16
                )
            {
                let apply_bf16_bias = |mut out: MxArray| -> Result<MxArray> {
                    if let Some(ref b) = self.bias {
                        out = out.add(b)?;
                        if out.dtype()? != crate::array::DType::BFloat16 {
                            out = out.astype(crate::array::DType::BFloat16)?;
                        }
                    }
                    Ok(out)
                };
                let k = x.shape_at(x.ndim()?.saturating_sub(1))?;
                let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
                if (1..=32).contains(&rows)
                    && k >= 32
                    && k % 32 == 0
                    && let Some(out) = crate::kernels::linear::affine_bf16_matmul_few(
                        x,
                        &self.weight,
                        &self.scales,
                        if self.q8_symmetric_128 || self.symmetric_q8 {
                            None
                        } else {
                            self.biases.as_ref()
                        },
                        32,
                        8,
                    )?
                {
                    if rows == 1 && !crate::accelerator::caps().is_unified_memory {
                        self.clear_cuda_dense_prefill();
                    }
                    return apply_bf16_bias(out);
                }
                if rows >= 17 {
                    if scale_dtype == crate::array::DType::Float16
                        && let Some(out) = crate::kernels::linear::q8_prefill_cuda(
                            x,
                            &self.weight,
                            &self.scales,
                            self.biases.as_ref(),
                            if rows < 128 { -2 } else { -1 },
                            !(self.q8_symmetric_128 || self.symmetric_q8),
                        )?
                    {
                        return apply_bf16_bias(out);
                    }
                    let mut dense = self
                        .cuda_dense_prefill_slot()
                        .map(|slot| {
                            slot.lock().map_err(|_| {
                                Error::from_reason("CUDA dense prefill cache is poisoned")
                            })
                        })
                        .transpose()?;
                    if let Some(weight) = dense.as_deref().and_then(Option::as_ref) {
                        let result = x.matmul(&weight.array().transpose(Some(&[1, 0]))?)?;
                        return apply_bf16_bias(result);
                    }
                    let weight = if let Some(fast) = crate::kernels::linear::dequant_q8_bf16_cuda(
                        &self.weight,
                        &self.scales,
                        self.biases.as_ref(),
                    )? {
                        fast
                    } else {
                        self.dequantize_current_weight()?
                            .astype(crate::array::DType::BFloat16)?
                    };
                    let weight_bytes = weight.size()?.saturating_mul(2);
                    let result = x.matmul(&weight.transpose(Some(&[1, 0]))?)?;
                    if let Some(slot) = dense.as_deref_mut()
                        && let Some(retained) = crate::accelerator::try_retain_dense_prefill_weight(
                            weight,
                            weight_bytes,
                        )
                    {
                        *slot = Some(retained);
                    }
                    return apply_bf16_bias(result);
                }
                if !crate::accelerator::caps().is_unified_memory {
                    self.clear_cuda_dense_prefill();
                }
            }
        }

        // BF16 rows against F32 sidecars (Qwen3.5 GGUF affine): one primitive
        // with the promoted path's F32 math and a single BF16 rounding, instead
        // of casting x up and the result back. Small row counts only, so M=1
        // decode and prefill graphs keep their standalone casts.
        if round_affine_to_act
            && !crate::accelerator::cuda_ops_available()
            && activation_dtype == Some(crate::array::DType::BFloat16)
            && self.bias.is_none()
            && self.outer_scale.is_none()
            && self.scales.dtype()? == crate::array::DType::Float32
            && let Some(biases) = &self.biases
            && biases.dtype()? == crate::array::DType::Float32
        {
            let k = x.shape_at(x.ndim()?.saturating_sub(1))?;
            let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
            let out_features = self.weight.shape_at(0)?;
            if (2..=8).contains(&rows)
                && out_features <= 65536
                && let Some(out) = crate::kernels::linear::affine_bf16_matmul_few(
                    x,
                    &self.weight,
                    &self.scales,
                    Some(biases),
                    self.group_size,
                    self.bits,
                )?
            {
                return Ok(out);
            }
        }

        // Metal symmetric Q8_0 matmul (`M = 1..=16384` NAX, `M = 1..=32` non-NAX):
        // BF16 input with native Float16 scales, emitting BF16 (`forward`) or
        // Float32 directly (`forward_keep_f32` / `forward_logits_keep_f32`),
        // avoiding `AsType(BF16->F32->BF16)` and sidecar promotion/synthesis.
        #[cfg(target_os = "macos")]
        if let Some(output) = self.try_metal_sym_q8_bf16_prefill(x, round_affine_to_act)? {
            return Ok(output);
        }

        // Supported small-row batches stay packed through CUDA INT8 MMA (checked
        // BEFORE taking the dense-prefill lock so decode has zero mutex overhead).
        // Other K-quant batches share one dense weight through cuBLAS when the
        // device memory budget admits retention, or dequantize ephemerally on
        // tighter discrete GPUs.
        if crate::accelerator::cuda_ops_available()
            && self.outer_scale.is_none()
            && matches!(
                crate::models::quant_dispatch::split_kquant_layout(&self.mode).0,
                "q2k" | "q3k" | "q4k" | "q5k" | "q6k" | "iq4nl" | "iq4xs"
            )
        {
            let apply_bf16_bias = |mut out: MxArray| -> Result<MxArray> {
                if let Some(ref b) = self.bias {
                    out = out.add(b)?;
                    if out.dtype()? != crate::array::DType::BFloat16 {
                        out = out.astype(crate::array::DType::BFloat16)?;
                    }
                }
                Ok(out)
            };
            let k = x.shape_at(x.ndim()?.saturating_sub(1))?;
            let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
            let (base_mode, is_tiled) =
                crate::models::quant_dispatch::split_kquant_layout(&self.mode);
            let kquant_few_max_rows = if base_mode == "q4k" && is_tiled {
                32
            } else {
                16
            };
            if (1..=kquant_few_max_rows).contains(&rows)
                && k >= 256
                && k % 256 == 0
                && matches!(base_mode, "q3k" | "q4k" | "q5k" | "q6k" | "iq4nl" | "iq4xs")
                && x.dtype()? == crate::array::DType::BFloat16
                && let Some(biases) = self.biases.as_ref()
                && let Some(out) = crate::kernels::linear::kquant_matmul_few(
                    x,
                    &self.weight,
                    &self.scales,
                    biases,
                    &self.mode,
                )?
            {
                if rows == 1 {
                    self.clear_cuda_dense_prefill();
                }
                return apply_bf16_bias(out);
            }
            if rows >= 17
                && k >= 512
                && matches!(base_mode, "q3k" | "q4k" | "q5k" | "q6k" | "iq4nl" | "iq4xs")
                && x.dtype()? == crate::array::DType::BFloat16
                && let Some(biases) = self.biases.as_ref()
                && let Some(out) = crate::kernels::linear::kquant_matmul_prefill(
                    x,
                    &self.weight,
                    &self.scales,
                    biases,
                    &self.mode,
                )?
            {
                return apply_bf16_bias(out);
            }
            if rows >= 2 {
                let mut dense = self
                    .cuda_dense_prefill_slot()
                    .map(|slot| {
                        slot.lock()
                            .map_err(|_| Error::from_reason("CUDA dense prefill cache is poisoned"))
                    })
                    .transpose()?;
                let output_dtype = x.dtype()?;
                let weight_owned;
                let weight = if let Some(cached) = dense.as_deref().and_then(Option::as_ref) {
                    cached.array()
                } else {
                    weight_owned = self.dequantize_current_weight()?;
                    let weight_bytes = weight_owned.size()?.saturating_mul(2);
                    if let Some(slot) = dense.as_deref_mut()
                        && let Some(retained) = crate::accelerator::try_retain_dense_prefill_weight(
                            weight_owned.clone(),
                            weight_bytes,
                        )
                    {
                        *slot = Some(retained);
                    }
                    &weight_owned
                };
                let mut result = x.matmul(&weight.transpose(Some(&[1, 0]))?)?;
                if let Some(ref bias) = self.bias {
                    result = result.add(bias)?;
                }
                if result.dtype()? != output_dtype {
                    result = result.astype(output_dtype)?;
                }
                return Ok(result);
            }
            self.clear_cuda_dense_prefill();
        }

        // High-bandwidth 8-warp split-K BF16 MMA kernel for row-major affine
        // Q4/g64 draft & decode weights (replaces slow non-split-K qmm_sm80 at
        // M=8 and weight-rereading qmv_kernel at M=1..7).
        if round_affine_to_act
            && crate::accelerator::cuda_ops_available()
            && self.mode == DEFAULT_QUANT_MODE
            && self.bits == 4
            && self.group_size == 64
            && self.bias.is_none()
            && self.outer_scale.is_none()
            && x.dtype()? == crate::array::DType::BFloat16
            && self.scales.dtype()? == crate::array::DType::BFloat16
            && let Some(biases) = self.biases.as_ref()
            && biases.dtype()? == crate::array::DType::BFloat16
        {
            let k = x.shape_at(x.ndim()?.saturating_sub(1))?;
            let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
            if (1..=32).contains(&rows)
                && k >= 1024
                && k % 256 == 0
                && let Some(out) = crate::kernels::linear::affine_q4_g64_matmul_few(
                    x,
                    &self.weight,
                    &self.scales,
                    biases,
                )?
            {
                return Ok(out);
            }
        }

        // Native CUDA NVFP4 (`bits=4, group_size=16`, `biases=None`, BF16 activations):
        // - When `round_affine_to_act` is `true`:
        //   - M in 1..=32: packed warp / TC MMA kernel (`hy4::nvfp4_few_scaled`) with
        //     fused FP32 scalar `outer_scale` or segmented `nvfp4_seg_scales` epilogue.
        //   - M > 32: Blackwell FP4xFP4 Tensor-Core GEMM (`hy4::nvfp4_prefill_scaled`
        //     with pre-swizzled 128x4 scales) or exact BF16 TC fallback inside C++,
        //     honoring cached `MLX_HY4_NVFP4_PREFILL_MODE`, with fused FP32 outer scales.
        // - When `round_affine_to_act` is `false` (`forward_keep_f32`):
        //   never dispatch the BF16 dense kernels; instead use `hy4::lm_head_logits_scaled`
        //   (exact BF16 activations -> Float32 logits with fused FP32 scalar `outer_scale`,
        //   supporting arbitrary M >= 1 without CuTe NVRTC headers) so logits stay Float32.
        if crate::accelerator::cuda_ops_available()
            && self.is_nvfp4()
            && self.hadamard.is_none()
            && self.input_amax.is_none()
            && x.dtype()? == crate::array::DType::BFloat16
            && self.weight.ndim()? == 2
        {
            let ndim = x.ndim()?;
            if ndim >= 2 {
                let k = x.shape_at(ndim - 1)?;
                let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
                if rows >= 1 && k >= 64 && k % 64 == 0 {
                    let outer_f32_owned;
                    let outer_ref = match self.outer_scale() {
                        Some(os) if os.dtype()? == crate::array::DType::Float32 => Some(os),
                        Some(os) => {
                            outer_f32_owned = os.astype(crate::array::DType::Float32)?;
                            Some(&outer_f32_owned)
                        }
                        None => None,
                    };
                    let seg_ref = self.nvfp4_seg_scales_arrays();
                    if !round_affine_to_act {
                        // Keep exact FP32 logits across all M >= 1 (including M > 32),
                        // bounded by CUDA gridDim.y (65535 * 32 rows).
                        if seg_ref.is_none() && rows <= 65535 * 32 {
                            let vocab = self.weight.shape_at(0)?;
                            let x2 = if ndim == 2 {
                                x.clone()
                            } else {
                                x.reshape(&[rows, k])?
                            };
                            if let Some(logits_2d) = crate::kernels::hy4::lm_head_logits_scaled(
                                &x2,
                                &self.weight,
                                Some(&self.scales),
                                outer_ref,
                                0.0,
                                crate::kernels::hy4::LmHeadWeightMode::Nvfp4,
                            )? {
                                let mut result = if ndim == 2 {
                                    logits_2d
                                } else {
                                    let mut out_shape = x.shape()?.to_vec();
                                    out_shape[ndim as usize - 1] = vocab;
                                    logits_2d.reshape(&out_shape)?
                                };
                                if let Some(ref b) = self.bias {
                                    result = result.add(b)?;
                                }
                                return Ok(result);
                            }
                        }
                    } else {
                        let prefill_mode = cuda_nvfp4_prefill_mode();
                        let use_explicit_cublas = prefill_mode
                            == crate::kernels::hy4::Nvfp4PrefillMode::CublasFp4
                            && rows >= 17;
                        let raw = if rows <= 32 && !use_explicit_cublas {
                            crate::kernels::hy4::nvfp4_few_scaled(
                                x,
                                &self.weight,
                                &self.scales,
                                outer_ref,
                                seg_ref,
                                prefill_mode,
                            )?
                        } else {
                            // Pass `swizzled = None` so `Hy4Nvfp4PrefillCuda` swizzles
                            // `self.scales` on the fly (~1.5 ms across 52 layers per
                            // 4096-row chunk) instead of pinning ~676 MiB of persistent
                            // 128×4 `scales_sw` VRAM that decode/verify never reads.
                            crate::kernels::hy4::nvfp4_prefill_scaled(
                                x,
                                &self.weight,
                                &self.scales,
                                None,
                                outer_ref,
                                seg_ref,
                                prefill_mode,
                            )?
                        };
                        if let Some(mut result) = raw {
                            // `outer_scale` / `nvfp4_seg_scales` is already applied in FP32
                            // inside the kernel epilogue before BF16 conversion.
                            if let Some(bias_bf16) = self.nvfp4_bias_bf16()? {
                                result = result.add(&bias_bf16)?;
                            }
                            return Ok(result);
                        }
                    }
                }
            }
        }

        // Native CUDA MXFP8 (`bits=8, group_size=32`, BF16 activations):
        // - M in 1..=32: packed warp / TC MMA kernel (`linear::mxfp8_few`), unless
        //   `MLX_MXFP8_PREFILL_MODE=cublas` explicitly requests Blackwell `CublasQQMM`
        //   at small M (`M >= 2`, `K >= 128 && K % 128 == 0`, `N >= 16 && N % 16 == 0`).
        // - M >= 33: Blackwell MXFP8×MXFP8 `CublasQQMM` (`linear::mxfp8_prefill` with
        //   lazily cached pre-swizzled 128×4 scales) or exact BF16 TC MMA fallback
        //   inside C++, honoring `MLX_MXFP8_PREFILL_MODE`.
        if crate::accelerator::cuda_ops_available()
            && self.mode == MXFP8_MODE
            && self.bits == MXFP8_BITS
            && self.group_size == MXFP8_GROUP_SIZE
            && self.hadamard.is_none()
            && self.input_amax.is_none()
            && x.dtype()? == crate::array::DType::BFloat16
            && self.weight.ndim()? == 2
        {
            let ndim = x.ndim()?;
            if ndim >= 2 {
                let k = x.shape_at(ndim - 1)?;
                let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
                let n = self.weight.shape_at(0)?;
                if rows >= 1
                    && n >= 1
                    && k >= 32
                    && k % 32 == 0
                    && self.weight.dtype()? == crate::array::DType::Uint32
                    && self.scales.dtype()? == crate::array::DType::Uint8
                    && self.scales.ndim()? == 2
                    && self.weight.shape_at(1)? == k / 4
                    && self.scales.shape_at(0)? == n
                    && self.scales.shape_at(1)? == k / 32
                {
                    let prefill_mode = cuda_mxfp8_prefill_mode();
                    let force_cublas_small = prefill_mode
                        == crate::kernels::linear::Mxfp8PrefillMode::CublasMxfp8
                        && rows >= 2
                        && k >= 128
                        && k % 128 == 0
                        && n >= 16
                        && n % 16 == 0;
                    let raw = if (1..=32).contains(&rows) && !force_cublas_small {
                        crate::kernels::linear::mxfp8_few(x, &self.weight, &self.scales)?
                    } else {
                        let swizzled =
                            self.mxfp8_swizzled_scales_for_prefill(rows, n, k, prefill_mode);
                        crate::kernels::linear::mxfp8_prefill(
                            x,
                            &self.weight,
                            &self.scales,
                            swizzled,
                            prefill_mode,
                        )?
                    };
                    if let Some(mut result) = raw {
                        if round_affine_to_act {
                            if let Some(outer_bf16) = self.nvfp4_outer_scale_bf16()? {
                                result = result.mul(&outer_bf16)?;
                            }
                            if let Some(bias_bf16) = self.nvfp4_bias_bf16()? {
                                result = result.add(&bias_bf16)?;
                            }
                        } else {
                            if let Some(outer) = self.outer_scale() {
                                let outer_f32 = if outer.dtype()? == crate::array::DType::Float32 {
                                    outer.clone()
                                } else {
                                    outer.astype(crate::array::DType::Float32)?
                                };
                                result = result
                                    .astype(crate::array::DType::Float32)?
                                    .mul(&outer_f32)?;
                            }
                            if let Some(ref b) = self.bias {
                                result = result.add(b)?;
                            }
                        }
                        return Ok(result);
                    }
                }
            }
        }

        // Metal 4 NAX `p128_bf16` K-quant GEMM with fused 1D `[N]` BF16 bias epilogue
        // (`M >= 65` on `q6k@t64`, `q5k@t64`, `q4k@t64`, `iq4xs@t64`, `iq4nl@t64`).
        // The kernel already adds `self.bias`, so return directly without adding it again.
        if let Some(out) = self.try_metal_kquant_bias_epilogue(x, false)? {
            return Ok(out);
        }

        let mode_owned;
        let mode_ptr = match intern_quant_mode(self.mode.as_str()) {
            Some(cstr) => cstr.as_ptr(),
            None => {
                mode_owned = CString::new(self.mode.as_str())
                    .map_err(|e| Error::from_reason(format!("Invalid mode string: {}", e)))?;
                mode_owned.as_ptr()
            }
        };

        // Promote Float16 scales to Float32 before synthesizing `-128.0 * scales`
        // so large scales (> 511.75) never overflow Float16 to `-inf` (mirrors
        // `dequantize_current_weight_inner` and `Embedding::as_linear`).
        let (syn_scales, syn_biases) = if self.biases.is_none() && self.symmetric_q8 {
            let s_f32 = if self.scales.dtype()? == crate::array::DType::Float32 {
                self.scales.clone()
            } else {
                self.scales.astype(crate::array::DType::Float32)?
            };
            let b_f32 = s_f32.mul_scalar(-128.0)?;
            (Some(s_f32), Some(b_f32))
        } else {
            (None, None)
        };
        let scales_ptr = syn_scales.as_ref().unwrap_or(&self.scales).handle.0;
        let biases_ptr = self
            .biases
            .as_ref()
            .or(syn_biases.as_ref())
            .map_or(std::ptr::null_mut(), |b| b.handle.0);

        // Float16 overflow guard: when an outer scale (e.g. NVFP4 global_scale / 2688.0)
        // is applied post-matmul, the raw unscaled product can reach ~2688 * |y| and overflow
        // Float16 (max 65504 -> overflows at |y| > 24.37). Promote Float16 x to Float32 before
        // matmul, apply outer_scale in Float32 BEFORE additive bias, then restore output dtype.
        let input_dtype = x.dtype()?;
        let has_outer = self.has_any_outer_scale();
        let promote_f16_for_outer_scale = has_outer && input_dtype == crate::array::DType::Float16;
        let x_f32_owned;
        let x_qmm = if promote_f16_for_outer_scale {
            x_f32_owned = x.astype(crate::array::DType::Float32)?;
            &x_f32_owned
        } else {
            x
        };

        let handle = unsafe {
            sys::mlx_quantized_matmul(
                x_qmm.handle.0,
                self.weight.handle.0,
                scales_ptr,
                biases_ptr,
                true, // transpose
                self.group_size,
                self.bits,
                mode_ptr,
            )
        };
        let mut result = MxArray::from_handle(handle, "quantized_matmul")?;

        // Apply multiplicative outer scale in FP32 BEFORE additive linear bias.
        match self.outer_scale.as_deref() {
            Some(OuterScale::Scalar { array: outer, .. }) => {
                let outer_f32 = if outer.dtype()? == crate::array::DType::Float32 {
                    outer.clone()
                } else {
                    outer.astype(crate::array::DType::Float32)?
                };
                let res_f32 = if result.dtype()? == crate::array::DType::Float32 {
                    result
                } else {
                    result.astype(crate::array::DType::Float32)?
                };
                result = res_f32.mul(&outer_f32)?;
            }
            Some(OuterScale::Nvfp4Seg(seg)) => {
                let res_f32 = if result.dtype()? == crate::array::DType::Float32 {
                    result
                } else {
                    result.astype(crate::array::DType::Float32)?
                };
                let last_axis = res_f32.ndim()?.saturating_sub(1) as usize;
                let mut parts = Vec::with_capacity(seg.meta.len());
                let mut prev_end = 0i64;
                for &(scale, end) in seg.meta.iter() {
                    let slice = res_f32.slice_axis(last_axis, prev_end, end)?;
                    parts.push(slice.mul_scalar(f64::from(scale))?);
                    prev_end = end;
                }
                result = MxArray::concatenate_many(parts.iter().collect(), Some(last_axis as i32))?;
            }
            None => {}
        }

        // Add linear bias if present
        if let Some(ref b) = self.bias {
            result = result.add(b)?;
        }

        let target_out_dtype = if has_outer {
            Some(input_dtype)
        } else {
            activation_dtype
        };
        if round_affine_to_act
            && let Some(dtype) = target_out_dtype
            && result.dtype()? != dtype
        {
            result = result.astype(dtype)?;
        }

        Ok(result)
    }

    /// Whether `forward_lanes` of `[lanes, rows, K]` takes the lane tier:
    /// 2-4 bf16 lanes of 8 rows on a plain Tiled64 K-quant whose 8-row
    /// `forward` is the 8-row tensor-op tier on this device. The offsets are
    /// known at eval only: rows the 8-row tier refuses there (a byte offset
    /// not divisible by 8) run one 8-row call per lane inside the primitive.
    pub fn wave_exact(&self, lanes: i64, rows: i64, x: &MxArray) -> Result<bool> {
        if rows != 8 || !(2..=4).contains(&lanes) || x.dtype()? != crate::array::DType::BFloat16 {
            return Ok(false);
        }
        self.lane_tier_holds(x.shape_at(2)?)
    }

    /// Whether this projection of `k`-wide bf16 rows takes the lane tier for
    /// 2-4 lanes of 8 rows on this device (the projection half of
    /// [`Self::wave_exact`]).
    pub fn lane_tier_holds(&self, k: i64) -> Result<bool> {
        let cacheable = (0..=(i64::MAX >> 1)).contains(&k);
        if cacheable {
            let cached = self
                .lane_tier_cache
                .load(std::sync::atomic::Ordering::Relaxed);
            if cached != LANE_TIER_UNCACHED && (cached >> 1) == k {
                return Ok((cached & 1) != 0);
            }
        }
        let holds = self.compute_lane_tier_holds(k)?;
        if cacheable {
            self.lane_tier_cache.store(
                (k << 1) | i64::from(holds),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        Ok(holds)
    }

    fn compute_lane_tier_holds(&self, k: i64) -> Result<bool> {
        if self.bias.is_some()
            || self.has_any_outer_scale()
            || self.biases.is_none()
            || self.hadamard.is_some()
            || self.input_amax.is_some()
            || self.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || self.decode_sidecars.is_some()
            || self.weight.ndim()? != 2
        {
            return Ok(false);
        }
        let Some(base) = self
            .mode
            .strip_suffix(crate::models::quant_dispatch::KQUANT_TILED_SUFFIX)
        else {
            return Ok(false);
        };
        if crate::utils::gguf_kquant::KQuantFormat::from_mlx_mode(base).is_none() {
            return Ok(false);
        }
        let (Ok(n), Ok(k)) = (i32::try_from(self.weight.shape_at(0)?), i32::try_from(k)) else {
            return Ok(false);
        };
        let mode_owned;
        let mode_ptr = match intern_quant_mode(self.mode.as_str()) {
            Some(cstr) => cstr.as_ptr(),
            None => {
                mode_owned = CString::new(self.mode.as_str())
                    .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
                mode_owned.as_ptr()
            }
        };
        Ok(unsafe { sys::mlx_kquant_lane_tier_available(mode_ptr, self.bits, n, k) })
    }

    /// `x` `[lanes, rows, K]` → `[lanes, rows, N]`; each lane's rows carry
    /// the bits `forward` gives that lane alone. The lane is the 8-row block
    /// of the `[lanes * rows, K]` stack: when `x` is not row-contiguous the
    /// stack is a copy, and a lane's `forward` on its own strided view may
    /// take another route.
    pub fn forward_lanes(&self, x: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        let &[lanes, rows, k] = shape.as_ref() else {
            return Err(Error::from_reason(format!(
                "forward_lanes takes [lanes, rows, K], got {:?}",
                shape.as_ref()
            )));
        };
        if lanes == 1 {
            return self.forward(x);
        }
        if !self.wave_exact(lanes, rows, x)? {
            return forward_per_lane(x, |lane| self.forward(lane));
        }
        count_lane_route(true);
        let stacked = x.reshape(&[lanes * rows, k])?;
        let mode_owned;
        let mode_ptr = match intern_quant_mode(self.mode.as_str()) {
            Some(cstr) => cstr.as_ptr(),
            None => {
                mode_owned = CString::new(self.mode.as_str())
                    .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
                mode_owned.as_ptr()
            }
        };
        let biases = self
            .biases
            .as_ref()
            .ok_or_else(|| Error::from_reason("lane tier needs the K-quant sidecars"))?;
        let handle = unsafe {
            sys::mlx_quantized_matmul_lane_tier(
                stacked.handle.0,
                self.weight.handle.0,
                self.scales.handle.0,
                biases.handle.0,
                self.group_size,
                self.bits,
                mode_ptr,
            )
        };
        MxArray::from_handle(handle, "quantized_matmul_lane_tier")?.reshape(&[lanes, rows, -1])
    }

    pub fn set_weight(&mut self, weight: MxArray) {
        self.weight = weight;
        self.decode_sidecars = None;
        self.clear_cuda_dense_prefill();
        self.reset_nvfp4_cuda_cache();
        self.planes = None;
        if self.mode == FP8_E4M3_MODE {
            // This infallible legacy mutator cannot validate/rebuild the plain
            // FP8 pair. Invalidate the reconstruction so forward fails loud
            // instead of using a stale BF16 weight.
            self.fp8_dequant_weight = None;
        }
        self.invalidate_lane_tier_cache();
    }

    pub fn set_scales(&mut self, scales: MxArray) {
        self.scales = scales;
        self.decode_sidecars = None;
        self.clear_cuda_dense_prefill();
        self.reset_nvfp4_cuda_cache();
        self.planes = None;
        self.q4k_uniform = false;
        self.symmetric_q8 = false;
        self.q8_symmetric_128 = false;
        self.q8_scales_f16 = None;
        if self.mode == FP8_E4M3_MODE {
            self.fp8_dequant_weight = None;
        }
        self.invalidate_lane_tier_cache();
    }

    pub fn set_bias(&mut self, bias: Option<MxArray>) {
        self.bias = bias;
        if self.bias.is_some() {
            self.q8_scales_f16 = None;
        }
        self.reset_nvfp4_cuda_cache();
        self.planes = None;
        self.invalidate_lane_tier_cache();
    }

    /// Install `array`, the planes `tensor` plans for these rows. Only a
    /// plain Tiled64 K-quant projection of the tensor's format and `[rows,
    /// k]` shape, with no linear bias, takes them, and only an array of the
    /// planned bytes.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn attach_planes(
        &mut self,
        array: MxArray,
        tensor: crate::utils::gguf_planes::PlanesTensor,
    ) -> Result<()> {
        self.attach_planes_inner(array, tensor)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn attach_planes(
        &mut self,
        array: MxArray,
        tensor: crate::utils::gguf_planes::PlanesTensor,
    ) -> Result<()> {
        self.attach_planes_inner(array, tensor)
    }

    fn attach_planes_inner(
        &mut self,
        array: MxArray,
        tensor: crate::utils::gguf_planes::PlanesTensor,
    ) -> Result<()> {
        let refuse = |why: &str| -> Result<()> {
            Err(Error::from_reason(format!(
                "planes {} cannot attach to this projection: {why}",
                tensor.key
            )))
        };
        let (base, tiled) = crate::models::quant_dispatch::split_kquant_layout(&self.mode);
        if !tiled {
            return refuse("not Tiled64");
        }
        if planes_format_of_mode(base) != Some(tensor.format) {
            return refuse(&format!(
                "mode {base} is not planes format {}",
                tensor.format
            ));
        }
        if self.bias.is_some()
            || self.outer_scale.is_some()
            || self.biases.is_none()
            || self.hadamard.is_some()
            || self.s_w.is_some()
            || self.fp8_dequant_weight.is_some()
            || self.decode_sidecars.is_some()
            || self.q4k_uniform
            || self.output_layout != QuantizedOutputLayout::Native
        {
            return refuse("not a plain K-quant projection");
        }
        let shape = self.weight.shape()?.to_vec();
        let code_bits: i64 = match self.weight.dtype()? {
            crate::array::DType::Uint32 => 32,
            crate::array::DType::Uint8 => 8,
            other => return refuse(&format!("packed weight dtype {other:?}")),
        };
        let bits = i64::from(self.bits);
        let rows_cols = match shape.as_slice() {
            [rows, cols] if bits > 0 && (cols * code_bits) % bits == 0 => {
                Some((*rows, cols * code_bits / bits))
            }
            _ => None,
        };
        if rows_cols != Some((i64::from(tensor.rows), i64::from(tensor.k))) {
            return refuse(&format!(
                "packed shape {:?} is not [{}, {}]",
                shape, tensor.rows, tensor.k
            ));
        }
        if array.dtype()? != crate::array::DType::Uint8
            || array.shape()?.to_vec() != [tensor.bytes as i64]
        {
            return refuse(&format!("the array is not {} planes bytes", tensor.bytes));
        }
        self.planes = Some(Box::new(AttachedPlanes { array, tensor }));
        Ok(())
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn planes(&self) -> Option<&AttachedPlanes> {
        self.planes.as_deref()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn planes(&self) -> Option<&AttachedPlanes> {
        self.planes.as_deref()
    }

    /// Drop the planes; their bytes return once nothing else holds them.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn detach_planes(&mut self) -> Option<Box<AttachedPlanes>> {
        self.planes.take()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn detach_planes(&mut self) -> Option<Box<AttachedPlanes>> {
        self.planes.take()
    }

    /// The planes a DFlash2 verify's `rows` rows run on through `kernel`: 8
    /// rows of one lane, or the 16 / 32 rows of a [`WaveRows`] call.
    fn verify_planes(
        &self,
        rows: i64,
        kernel: crate::utils::gguf_planes::Kernel,
    ) -> Option<&AttachedPlanes> {
        let tile = i64::from(crate::utils::gguf_planes::TILE_ROWS);
        self.planes.as_deref().filter(|p| {
            p.tensor.kernel == kernel
                && (rows == tile || rows == 2 * tile || rows == 4 * tile)
                && !planes_route_off()
        })
    }

    /// [`Self::verify_planes`] for the 2-D operand `x`.
    fn verify_planes_at(
        &self,
        x: &MxArray,
        kernel: crate::utils::gguf_planes::Kernel,
    ) -> Result<Option<&AttachedPlanes>> {
        if !self.verify_operand(x)? {
            return Ok(None);
        }
        Ok(self.verify_planes(x.shape_at(0)?, kernel))
    }

    /// Whether the 2-D `x` has the planes' inputs.
    fn verify_operand(&self, x: &MxArray) -> Result<bool> {
        Ok(match self.planes.as_deref() {
            Some(p) => x.ndim()? == 2 && x.shape_at(1)? == i64::from(p.tensor.k),
            None => false,
        })
    }

    /// `residual + forward(x)` through the planes `_r` kernel when `x` holds
    /// one DFlash2 verify's bf16 rows and the planes take them; `None`
    /// otherwise.
    pub(crate) fn forward_verify_residual(
        &self,
        x: &MxArray,
        residual: &MxArray,
    ) -> Result<Option<MxArray>> {
        let Some((x2, _)) = verify_rows(x)? else {
            return Ok(None);
        };
        let Some(p) = self.verify_planes_at(&x2, crate::utils::gguf_planes::Kernel::Residual)?
        else {
            return Ok(None);
        };
        let rows = x2.shape_at(0)?;
        let n = i64::from(p.tensor.rows);
        if residual.dtype()? != crate::array::DType::BFloat16 || residual.size()? as i64 != rows * n
        {
            return Ok(None);
        }
        let shape = residual.shape()?.to_vec();
        if shape.last() != Some(&n) {
            return Ok(None);
        }
        let r2 = residual.reshape(&[rows, n])?;
        let hidden = p.matmul(&x2, Some(&r2), 1)?;
        hidden.reshape(&shape).map(Some)
    }

    /// [`Self::forward_verify_residual`] of a verify wave's lanes `x`
    /// `[lanes, 8, K]` and `residual` `[lanes, 8, N]`: one `_r` call over the
    /// [`WaveRows`]; `None` when the planes do not take them.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_verify_lanes_residual(
        &self,
        x: &MxArray,
        residual: &MxArray,
    ) -> Result<Option<MxArray>> {
        self.forward_verify_lanes_residual_inner(x, residual)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_verify_lanes_residual(
        &self,
        x: &MxArray,
        residual: &MxArray,
    ) -> Result<Option<MxArray>> {
        self.forward_verify_lanes_residual_inner(x, residual)
    }

    fn forward_verify_lanes_residual_inner(
        &self,
        x: &MxArray,
        residual: &MxArray,
    ) -> Result<Option<MxArray>> {
        let Some(wave) = WaveRows::of(x)? else {
            return Ok(None);
        };
        let x2 = wave.stack(x)?;
        self.verify_lanes_residual_stacked(&wave, &x2, residual)
    }

    /// The `_r` call of [`Self::forward_verify_lanes_residual`] on the
    /// stacked operand `x2` `[rows, K]`; returns `[lanes, 8, N]`.
    fn verify_lanes_residual_stacked(
        &self,
        wave: &WaveRows,
        x2: &MxArray,
        residual: &MxArray,
    ) -> Result<Option<MxArray>> {
        let Some(p) = self.verify_planes_at(x2, crate::utils::gguf_planes::Kernel::Residual)?
        else {
            return Ok(None);
        };
        let n = i64::from(p.tensor.rows);
        if residual.dtype()? != crate::array::DType::BFloat16
            || residual.ndim()? != 3
            || residual.shape_at(0)? != wave.lanes
            || residual.shape_at(1)? != i64::from(crate::utils::gguf_planes::TILE_ROWS)
            || residual.shape_at(2)? != n
        {
            return Ok(None);
        }
        let hidden = p.matmul(x2, Some(&wave.stack(residual)?), 1)?;
        wave.unstack(&hidden).map(Some)
    }

    pub fn get_weight(&self) -> &MxArray {
        &self.weight
    }

    pub fn get_scales(&self) -> &MxArray {
        &self.scales
    }

    fn new_nvfp4_cuda_cache_inner(mode: &str) -> Option<Nvfp4CudaCache> {
        (mode == NVFP4_MODE || mode == MXFP8_MODE).then(Nvfp4CudaCache::new)
    }

    fn new_cuda_cache_slot(mode: &str) -> Option<Box<CudaLinearCache>> {
        crate::accelerator::host_has_cuda().then(|| {
            Box::new(CudaLinearCache {
                dense_prefill: std::sync::Mutex::new(None),
                nvfp4: Self::new_nvfp4_cuda_cache_inner(mode),
            })
        })
    }

    fn reset_nvfp4_cuda_cache(&mut self) {
        if let Some(cache) = self.cuda_cache.as_deref_mut() {
            cache.nvfp4 = Self::new_nvfp4_cuda_cache_inner(&self.mode);
        }
    }

    fn nvfp4_cuda_cache(&self) -> Option<&Nvfp4CudaCache> {
        self.cuda_cache
            .as_deref()
            .and_then(|cache| cache.nvfp4.as_ref())
    }

    fn mxfp8_swizzled_scales_for_prefill(
        &self,
        rows: i64,
        n: i64,
        k: i64,
        mode: crate::kernels::linear::Mxfp8PrefillMode,
    ) -> Option<&MxArray> {
        use crate::kernels::linear::Mxfp8PrefillMode;
        let sm_major = crate::accelerator::caps().cuda_sm.map_or(0, |(maj, _)| maj);
        let needs_swizzle = sm_major >= 10
            && k >= 128
            && k % 128 == 0
            && self.scales.ndim().ok() == Some(2)
            && self.scales.dtype().ok() == Some(crate::array::DType::Uint8)
            && !self.scales.is_settled_cuda_host()
            && match mode {
                Mxfp8PrefillMode::Auto => {
                    rows >= cuda_mxfp8_cublas_min_m() && n >= 128 && n % 128 == 0
                }
                Mxfp8PrefillMode::CublasMxfp8 => rows >= 2 && n >= 16 && n % 16 == 0,
                Mxfp8PrefillMode::Bf16Tc => false,
            };
        if !needs_swizzle {
            return None;
        }
        let cache = self.nvfp4_cuda_cache()?;
        cache
            .swizzled_scales
            .get_or_init(|| {
                let mut sw = crate::kernels::hy4::nvfp4_swizzle_scales(&self.scales)
                    .ok()
                    .flatten()?;
                sw.eval();
                let _ = sw.promote_cuda_device();
                Some(sw)
            })
            .as_ref()
    }

    /// Build a lazy 128x4 cuBLASLt-swizzled scale array for an MXFP8 weight on
    /// Blackwell+ CUDA (`sm >= 10`) when the swizzle cache slot is still empty.
    /// Callers can batch-evaluate many returned arrays in a single
    /// `MxArray::eval_arrays_with_context` call and then populate the cache via
    /// [`Self::set_mxfp8_swizzled_scale`].
    pub(crate) fn prepare_mxfp8_swizzled_scale_lazy(&self) -> Option<MxArray> {
        use crate::kernels::linear::Mxfp8PrefillMode;
        if self.mode != MXFP8_MODE
            || self.bits != MXFP8_BITS
            || self.group_size != MXFP8_GROUP_SIZE
            || !crate::accelerator::cuda_ops_available()
        {
            return None;
        }
        let mode = cuda_mxfp8_prefill_mode();
        if mode == Mxfp8PrefillMode::Bf16Tc {
            return None;
        }
        let sm_major = crate::accelerator::caps().cuda_sm.map_or(0, |(maj, _)| maj);
        if sm_major < 10 {
            return None;
        }
        if self.scales.ndim().ok() != Some(2)
            || self.scales.dtype().ok() != Some(crate::array::DType::Uint8)
            || self.scales.is_settled_cuda_host()
        {
            return None;
        }
        let n = self.scales.shape_at(0).ok()?;
        let k_groups = self.scales.shape_at(1).ok()?;
        let k = k_groups.checked_mul(32)?;
        let eligible = match mode {
            Mxfp8PrefillMode::Auto => n >= 128 && n % 128 == 0 && k >= 128 && k % 128 == 0,
            Mxfp8PrefillMode::CublasMxfp8 => n >= 16 && n % 16 == 0 && k >= 128 && k % 128 == 0,
            Mxfp8PrefillMode::Bf16Tc => false,
        };
        if !eligible {
            return None;
        }
        let cache = self.nvfp4_cuda_cache()?;
        if cache.swizzled_scales.get().is_some() {
            return None;
        }
        crate::kernels::hy4::nvfp4_swizzle_scales(&self.scales)
            .ok()
            .flatten()
    }

    /// Populate the cached pre-swizzled MXFP8 scale array (typically after
    /// batched evaluation of arrays from [`Self::prepare_mxfp8_swizzled_scale_lazy`]).
    pub(crate) fn set_mxfp8_swizzled_scale(&self, mut sw: MxArray) {
        if let Some(cache) = self.nvfp4_cuda_cache() {
            let _ = sw.promote_cuda_device();
            let _ = cache.swizzled_scales.set(Some(sw));
        }
    }

    /// Build a lazy `Float32 [2]` `[s, s]` outer scale pair for fused
    /// `hy4::nvfp4_matmul_swiglu_stacked` on a merged `gate_up` projection
    /// with a shared `OuterScale::Scalar` when its cache slot is still empty.
    /// Callers can batch-evaluate many returned arrays in a single
    /// `MxArray::eval_arrays` call and store them via
    /// [`Self::set_nvfp4_swiglu_outer_scales_2`].
    pub(crate) fn prepare_nvfp4_swiglu_outer_scales_2_lazy(&self) -> Result<Option<MxArray>> {
        if !self.is_nvfp4() || !crate::accelerator::cuda_ops_available() {
            return Ok(None);
        }
        let Some(outer) = self.outer_scale() else {
            return Ok(None);
        };
        if outer.is_settled_cuda_host() {
            return Ok(None);
        }
        let Some(cache) = self.nvfp4_cuda_cache() else {
            return Ok(None);
        };
        if cache.swiglu_outer_scales_2.get().is_some() {
            return Ok(None);
        }
        let f32_scalar = if outer.dtype()? == crate::array::DType::Float32 {
            outer.reshape(&[1])?
        } else {
            outer.astype(crate::array::DType::Float32)?.reshape(&[1])?
        };
        Ok(Some(MxArray::concatenate(&f32_scalar, &f32_scalar, 0)?))
    }

    /// Populate the cached `[2]` F32 SwiGLU outer-scale pair (typically after
    /// batched evaluation of arrays from
    /// [`Self::prepare_nvfp4_swiglu_outer_scales_2_lazy`]).
    pub(crate) fn set_nvfp4_swiglu_outer_scales_2(&self, mut pair: MxArray) {
        if let Some(cache) = self.nvfp4_cuda_cache() {
            let _ = pair.promote_cuda_device();
            let _ = cache.swiglu_outer_scales_2.set(Some(pair));
        }
    }

    /// CUDA single-pass NVFP4 LM head (`Hy4LmHeadCuda`) returning FP32 logits
    /// with the same leading shape as `x` (`[..., V]`) for small-M (`1 <= rows <= 32`)
    /// BF16 inputs and plain (bias-free, non-segmented) NVFP4 weights.
    pub(crate) fn try_cuda_nvfp4_lm_head_f32(&self, x: &MxArray) -> Result<Option<MxArray>> {
        use crate::array::DType;
        if !crate::accelerator::cuda_ops_available()
            || !self.is_nvfp4()
            || self.bias.is_some()
            || self.hadamard.is_some()
            || self.input_amax.is_some()
            || self.has_nvfp4_seg_scales()
            || self.output_layout != QuantizedOutputLayout::Native
            || x.dtype()? != DType::BFloat16
            || self.weight.ndim()? != 2
        {
            return Ok(None);
        }
        let ndim = x.ndim()?;
        if ndim < 2 {
            return Ok(None);
        }
        let k = x.shape_at(ndim - 1)?;
        let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
        if !(1..=32).contains(&rows) || k < 64 || k % 64 != 0 {
            return Ok(None);
        }
        let vocab = self.weight.shape_at(0)?;
        let outer_f32_owned;
        let outer_ref = match self.outer_scale() {
            Some(os) if os.dtype()? == DType::Float32 => Some(os),
            Some(os) => {
                outer_f32_owned = os.astype(DType::Float32)?;
                Some(&outer_f32_owned)
            }
            None => None,
        };
        let x2 = if ndim == 2 {
            x.clone()
        } else {
            x.reshape(&[rows, k])?
        };
        let Some(logits_2d) = crate::kernels::hy4::lm_head_logits_scaled(
            &x2,
            &self.weight,
            Some(&self.scales),
            outer_ref,
            0.0,
            crate::kernels::hy4::LmHeadWeightMode::Nvfp4,
        )?
        else {
            return Ok(None);
        };
        if ndim == 2 {
            Ok(Some(logits_2d))
        } else {
            let mut out_shape = x.shape()?.to_vec();
            out_shape[ndim as usize - 1] = vocab;
            Ok(Some(logits_2d.reshape(&out_shape)?))
        }
    }

    fn nvfp4_swiglu_outer_scales_2(&self) -> Result<Option<MxArray>> {
        let Some(outer) = self.outer_scale() else {
            return Ok(None);
        };
        let build_pair = || -> Result<MxArray> {
            let f32_scalar = if outer.dtype()? == crate::array::DType::Float32 {
                outer.reshape(&[1])?
            } else {
                outer.astype(crate::array::DType::Float32)?.reshape(&[1])?
            };
            let mut pair = MxArray::concatenate(&f32_scalar, &f32_scalar, 0)?;
            pair.eval();
            let _ = pair.promote_cuda_device();
            Ok(pair)
        };
        if !outer.is_settled_cuda_host()
            && let Some(cache) = self.nvfp4_cuda_cache()
            && let Some(cached) = cache
                .swiglu_outer_scales_2
                .get_or_init(|| build_pair().ok())
                .as_ref()
        {
            return Ok(Some(cached.clone()));
        }
        Ok(Some(build_pair()?))
    }

    /// Apple10+ Metal 4 NAX fused single-dispatch stacked `gate|up` SwiGLU
    /// (`silu(gate) * up`) directly into `[..., split]` BF16 for merged
    /// `[2 * split, K]` Tiled64 `q4k@t64` (general or uniform `q4ku`),
    /// `iq3s@t64`, and `a4g64@t64` projections (`1 <= M <= 32`, or any `M >= 1`
    /// for uniform `q4ku`, `split % 64 == 0`, `K % 256 == 0`). Eliminates the
    /// `[..., 2 * split]` intermediate buffer and separate `FusedSwigluStacked`
    /// dispatch while preserving 0-ULP BF16 parity.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_metal_kquant_swiglu_stacked(
        &self,
        x: &MxArray,
        split: i64,
    ) -> Result<Option<MxArray>> {
        self.try_metal_kquant_swiglu_stacked_inner(x, split, false)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_metal_kquant_swiglu_stacked(
        &self,
        x: &MxArray,
        split: i64,
    ) -> Result<Option<MxArray>> {
        self.try_metal_kquant_swiglu_stacked_inner(x, split, false)
    }

    pub(crate) fn try_metal_kquant_swiglu_stacked_with_lanes(
        &self,
        x: &MxArray,
        split: i64,
        lane_tiers: bool,
    ) -> Result<Option<MxArray>> {
        self.try_metal_kquant_swiglu_stacked_inner(x, split, lane_tiers)
    }

    fn try_metal_kquant_swiglu_stacked_inner(
        &self,
        x: &MxArray,
        split: i64,
        lane_tiers: bool,
    ) -> Result<Option<MxArray>> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (x, split, lane_tiers);
            Ok(None)
        }
        #[cfg(target_os = "macos")]
        {
            use crate::array::DType;
            let (expected_bits, expected_group_size) = match self.mode.as_str() {
                "q4k@t64" => (4, 32),
                "iq3s@t64" => (3, 32),
                "a4g64@t64" => (4, 64),
                _ => return Ok(None),
            };
            if !crate::accelerator::metal_ops_available()
                || !self.store_epilogue_plain()
                || self.capture_input.is_some()
                || self.bits != expected_bits
                || self.group_size != expected_group_size
                || x.dtype()? != DType::BFloat16
            {
                return Ok(None);
            }
            if split <= 0
                || split % 64 != 0
                || self.weight.ndim()? != 2
                || self.weight.shape_at(0)? != split.saturating_mul(2)
            {
                return Ok(None);
            }
            let ndim = x.ndim()?;
            if ndim == 0 {
                return Ok(None);
            }
            let k = x.shape_at(ndim - 1)?;
            if k <= 0 || k % 256 != 0 {
                return Ok(None);
            }
            let rows = x.size()? as i64 / k;
            if rows < 1 || (!self.q4k_uniform && rows > 32) {
                return Ok(None);
            }
            let Some(biases) = self.biases.as_ref() else {
                return Ok(None);
            };
            let mode_ptr = match self.mode.as_str() {
                "q4k@t64" => c"q4k@t64".as_ptr(),
                "iq3s@t64" => c"iq3s@t64".as_ptr(),
                "a4g64@t64" => c"a4g64@t64".as_ptr(),
                _ => unreachable!(),
            };
            let mut output = std::ptr::null_mut();
            // SAFETY: live array handles, static NUL-terminated mode string, and out slot.
            let status = unsafe {
                sys::mlx_kquant_matmul_swiglu_stacked(
                    x.handle.0,
                    self.weight.handle.0,
                    self.scales.handle.0,
                    biases.handle.0,
                    mode_ptr,
                    lane_tiers,
                    &mut output,
                )
            };
            match status {
                1 => Ok(Some(MxArray::from_handle(
                    output,
                    "kquant_matmul_swiglu_stacked",
                )?)),
                0 => Ok(None),
                _ => Err(Error::from_reason(
                    "K-quant stacked gate|up SwiGLU construction failed",
                )),
            }
        }
    }

    /// CUDA fused NVFP4 stacked `gate_up` SwiGLU (`silu(gate) * up`) directly into
    /// `[..., gate_rows]` BF16, avoiding the `[..., 2 * gate_rows]` stacked intermediate
    /// buffer and separate `swiglu_from_stacked` launch. Uses either pre-cached `[2]`
    /// F32 outer scales (shared scalar) or `OuterScale::Nvfp4Seg` scales (2 distinct scales)
    /// with zero per-step host-to-device transfers.
    pub fn try_cuda_nvfp4_swiglu_stacked(
        &self,
        x: &MxArray,
        gate_rows: i64,
    ) -> Result<Option<MxArray>> {
        use crate::array::DType;
        if !crate::accelerator::cuda_ops_available()
            || !self.is_nvfp4()
            || self.bias.is_some()
            || self.hadamard.is_some()
            || self.input_amax.is_some()
            || self.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || self.decode_sidecars.is_some()
            || self.output_layout != QuantizedOutputLayout::Native
            || x.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        if gate_rows <= 0
            || self.weight.ndim()? != 2
            || self.weight.shape_at(0)? != gate_rows.saturating_mul(2)
        {
            return Ok(None);
        }
        let ndim = x.ndim()?;
        if ndim < 2 {
            return Ok(None);
        }
        let k = x.shape_at(ndim - 1)?;
        if k < 64 || k % 64 != 0 {
            return Ok(None);
        }
        let outer_scales_2: Option<MxArray> = match self.outer_scale.as_deref() {
            Some(OuterScale::Nvfp4Seg(seg)) => {
                if seg.meta.len() == 2
                    && seg.meta[0].1 == gate_rows
                    && seg.meta[1].1 == gate_rows.saturating_mul(2)
                {
                    Some(seg.scales.clone())
                } else {
                    return Ok(None);
                }
            }
            Some(OuterScale::Scalar { .. }) => match self.nvfp4_swiglu_outer_scales_2()? {
                Some(arr) => Some(arr),
                None => return Ok(None),
            },
            None => None,
        };
        crate::kernels::hy4::nvfp4_matmul_swiglu_stacked(
            x,
            &self.weight,
            &self.scales,
            outer_scales_2.as_ref(),
            cuda_nvfp4_prefill_mode(),
        )
    }

    fn nvfp4_outer_scale_bf16(&self) -> Result<Option<MxArray>> {
        let Some(outer) = self.outer_scale() else {
            return Ok(None);
        };
        if outer.dtype()? == crate::array::DType::BFloat16 {
            return Ok(Some(outer.clone()));
        }
        if !outer.is_settled_cuda_host()
            && let Some(cache) = self.nvfp4_cuda_cache()
            && let Some(cached) = cache
                .outer_scale_bf16
                .get_or_init(|| {
                    let mut cast = outer.astype(crate::array::DType::BFloat16).ok()?;
                    cast.eval();
                    let _ = cast.promote_cuda_device();
                    Some(cast)
                })
                .as_ref()
        {
            return Ok(Some(cached.clone()));
        }
        Ok(Some(outer.astype(crate::array::DType::BFloat16)?))
    }

    fn nvfp4_bias_bf16(&self) -> Result<Option<MxArray>> {
        let Some(ref bias) = self.bias else {
            return Ok(None);
        };
        if bias.dtype()? == crate::array::DType::BFloat16 {
            return Ok(Some(bias.clone()));
        }
        if !bias.is_settled_cuda_host()
            && let Some(cache) = self.nvfp4_cuda_cache()
            && let Some(cached) = cache
                .bias_bf16
                .get_or_init(|| {
                    let mut cast = bias.astype(crate::array::DType::BFloat16).ok()?;
                    cast.eval();
                    let _ = cast.promote_cuda_device();
                    Some(cast)
                })
                .as_ref()
        {
            return Ok(Some(cached.clone()));
        }
        Ok(Some(bias.astype(crate::array::DType::BFloat16)?))
    }

    fn cuda_dense_prefill_slot(
        &self,
    ) -> Option<&std::sync::Mutex<Option<crate::accelerator::RetainedDenseWeight>>> {
        self.cuda_cache.as_deref().map(|cache| &cache.dense_prefill)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn clear_cuda_dense_prefill(&self) {
        self.clear_cuda_dense_prefill_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn clear_cuda_dense_prefill(&self) {
        self.clear_cuda_dense_prefill_inner();
    }

    fn clear_cuda_dense_prefill_inner(&self) {
        if let Some(slot) = self.cuda_dense_prefill_slot()
            && let Ok(mut dense) = slot.lock()
        {
            dense.take();
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn cuda_dense_prefill_resident(&self) -> bool {
        self.cuda_dense_prefill_slot()
            .and_then(|slot| slot.lock().ok())
            .map(|dense| dense.is_some())
            .unwrap_or(false)
    }

    /// Dense `[out, in]` reconstruction of the packed weight for consumers
    /// that read the projection as a weight matrix (for example the CLEF
    /// joint head gathering output embeddings). Plain `fp8_e4m3` reuses the
    /// load-time BF16 reconstruction; every other mode goes through
    /// `mlx_dequantize`. `sym8` has no `mlx_dequantize` pack and is rejected —
    /// its int8 `[N,K]` weight plus `s_w` scales are a different contract.
    pub fn dequantized_weight(&self) -> Result<MxArray> {
        if self.output_layout != QuantizedOutputLayout::Native {
            return Err(Error::from_reason(
                "dequantized_weight on a q/gate-permuted projection returns storage \
                 rows, not logical output rows; remap the permutation first",
            ));
        }
        self.dequantize_current_weight()
    }

    fn apply_outer_scale_f32(&self, w: MxArray) -> Result<MxArray> {
        match self.outer_scale.as_deref() {
            Some(OuterScale::Scalar { array: outer, .. }) => {
                let outer_f32 = if outer.dtype()? == crate::array::DType::Float32 {
                    outer.clone()
                } else {
                    outer.astype(crate::array::DType::Float32)?
                };
                let w_f32 = if w.dtype()? == crate::array::DType::Float32 {
                    w
                } else {
                    w.astype(crate::array::DType::Float32)?
                };
                w_f32.mul(&outer_f32)
            }
            Some(OuterScale::Nvfp4Seg(seg)) => {
                let w_f32 = if w.dtype()? == crate::array::DType::Float32 {
                    w
                } else {
                    w.astype(crate::array::DType::Float32)?
                };
                let mut parts = Vec::with_capacity(seg.meta.len());
                let mut prev_end = 0i64;
                for &(scale, end) in seg.meta.iter() {
                    parts.push(
                        w_f32
                            .slice_axis(0, prev_end, end)?
                            .mul_scalar(f64::from(scale))?,
                    );
                    prev_end = end;
                }
                MxArray::concatenate_many(parts.iter().collect(), Some(0))
            }
            None => Ok(w),
        }
    }

    /// Dequantize the arrays in their current forward order. Unlike the public
    /// storage-layout API above, this is valid after q/gate finalization.
    #[cfg(not(feature = "test-hooks"))]
    fn dequantize_current_weight(&self) -> Result<MxArray> {
        self.dequantize_current_weight_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn dequantize_current_weight(&self) -> Result<MxArray> {
        self.dequantize_current_weight_inner()
    }

    /// Dequantize row-major uniform-subblock Q4_K (`weight_rm [R, K/8]` u32,
    /// `uniform_biases_rm [R, K/128]` f32 holding `(s, m)` per 256-elem
    /// super-block) via native affine `group_size=128, bits=4` dequantize and
    /// cast to BFloat16 (matching `kquant::dequantize` default dtype).
    fn dequantize_q4k_uniform_row_major(
        weight_rm: &MxArray,
        uniform_biases_rm: &MxArray,
    ) -> Result<MxArray> {
        use crate::array::DType;
        let rows = weight_rm.shape_at(0)?;
        let nsb = uniform_biases_rm.shape_at(1)? / 2;
        let ub3 = uniform_biases_rm.reshape(&[rows, nsb, 2])?;
        let s = ub3.slice_axis(2, 0, 1)?;
        let m = ub3.slice_axis(2, 1, 2)?;
        let s_128 = MxArray::concatenate(&s, &s, 2)?.reshape(&[rows, nsb * 2])?;
        let m_128 = MxArray::concatenate(&m, &m, 2)?.reshape(&[rows, nsb * 2])?;
        let handle = unsafe {
            sys::mlx_dequantize(
                weight_rm.handle.0,
                s_128.handle.0,
                m_128.handle.0,
                128,
                4,
                -1,
                c"affine".as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(Error::from_reason(
                "mlx_dequantize failed for uniform q4k@t64 QuantizedLinear",
            ));
        }
        MxArray::from_handle(handle, "q4k_uniform_dequantize")?.astype(DType::BFloat16)
    }

    fn dequantize_current_weight_inner(&self) -> Result<MxArray> {
        if self.mode == FP8_E4M3_MODE {
            let weight = self.fp8_dequant_weight.as_ref().ok_or_else(|| {
                Error::from_reason(
                    "plain FP8 QuantizedLinear missing load-time BF16 reconstruction",
                )
            })?;
            return self.apply_outer_scale_f32(weight.to_source_shape()?);
        }
        if self.mode == SYM8_MODE {
            return Err(Error::from_reason(
                "sym8 QuantizedLinear has no mlx_dequantize reconstruction",
            ));
        }
        if self.q4k_uniform {
            use crate::models::quant_dispatch as qd;
            let biases = self.biases.as_ref().ok_or_else(|| {
                Error::from_reason("uniform q4k@t64 QuantizedLinear missing biases")
            })?;
            let weight_rm = qd::kquant_untile_rows(&self.weight, 4)?;
            let ub_rm = qd::kquant_untile_rows(biases, 2)?;
            let w = Self::dequantize_q4k_uniform_row_major(&weight_rm, &ub_rm)?;
            return self.apply_outer_scale_f32(w);
        }
        // `mlx_dequantize` reads row-major bytes only; a Tiled64 group must be
        // untiled back to the checkpoint layout first. The affine `a<bits>g64`
        // contract stores MLX affine bytes, so it dequantizes as `affine`
        // after the untile, not under its kernel contract name.
        let (base_mode, tiled) = crate::models::quant_dispatch::split_kquant_layout(&self.mode);
        let mut weight = self.weight.clone();
        let (mut scales, mut biases) = if self.biases.is_none() && self.symmetric_q8 {
            let s_f32 = self.scales.astype(crate::array::DType::Float32)?;
            let b_f32 = s_f32.mul_scalar(-128.0)?;
            (s_f32, Some(b_f32))
        } else {
            (self.scales.clone(), self.biases.clone())
        };
        let mut dequant_mode = base_mode.to_string();
        if tiled {
            use crate::models::quant_dispatch as qd;
            let kq = if qd::is_kquant_affine_mode_str(base_mode) {
                qd::kquant_affine_mode_params(self.bits, self.group_size)
            } else {
                qd::parse_mode_str(Some(base_mode))
                    .and_then(|m| qd::kquant_mode_params_for_scales(m, self.scales.dtype().ok()?))
            };
            let Some(kq) = kq else {
                return Err(Error::from_reason(format!(
                    "QuantizedLinear mode '{}' has no Tiled64 dequantize contract",
                    self.mode
                )));
            };
            weight = qd::kquant_untile_rows(&weight, i64::from(kq.bits))?;
            scales =
                qd::kquant_untile_rows(&scales, i64::from(kq.scale_entries_per_super_block()))?;
            biases = biases
                .as_ref()
                .map(|b| qd::kquant_untile_rows(b, i64::from(kq.bias_entries_per_super_block)))
                .transpose()?;
            if qd::is_kquant_affine_mode_str(base_mode) {
                dequant_mode = DEFAULT_QUANT_MODE.to_string();
            }
        }
        let biases_ptr = biases.as_ref().map_or(std::ptr::null_mut(), |b| b.handle.0);
        let mode_c = CString::new(dequant_mode.as_str())
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {}", e)))?;
        let handle = unsafe {
            sys::mlx_dequantize(
                weight.handle.0,
                scales.handle.0,
                biases_ptr,
                self.group_size,
                self.bits,
                -1,
                mode_c.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(Error::from_reason(format!(
                "mlx_dequantize failed for {} QuantizedLinear",
                self.mode
            )));
        }
        let w = MxArray::from_handle(handle, "quantized_linear_dequantize")?;
        self.apply_outer_scale_f32(w)
    }

    /// Dense `[row_ids.len(), K]` rows of the dequantized weight, gathered on
    /// the PACKED tensors so the full `[N, K]` table is never built. Every
    /// `mlx_dequantize`-served mode decodes row-locally, so gather-then-
    /// dequantize is bit-identical to `dequantized_weight().take(ids)` — the
    /// same contract `Embedding::forward` already relies on for packed
    /// embedding lookups. The CLEF joint head reads only option-token rows of
    /// lm_head; on a packed checkpoint this drops a ~2 GiB transient to a few
    /// hundred rows.
    ///
    /// Row-major packed modes (`affine`, mxfp*, every K/IQ mode) gather
    /// `.weight`/`.scales`/`.biases` rows directly. A `@t64` projection
    /// interleaves each 64-row tile across the tile's columns, so a single
    /// logical row is not contiguous there: the containing TILES are
    /// gathered whole, [`kquant_untile_rows`] restores the row-major order
    /// for just those tiles, and the in-tile offsets pick the requested rows
    /// (each operand untiles under its own unit — `bits` words of codes per
    /// 32-value unit, `scale_entries_per_super_block`/`bias_entries_per_
    /// super_block` companions per 256-value super-block).
    ///
    /// `sym8` has no `mlx_dequantize` contract: its int8 `[N,K]` weight is
    /// gathered row-wise and scaled by `s_w` (f32 — the exact decode; the
    /// caller casts to its compute dtype, and this fixes the hard error
    /// `dequantized_weight` raises on sym8). `fp8_e4m3` gathers the resident
    /// load-time BF16 reconstruction.
    pub fn take_dequantized_rows(&self, row_ids: &[u32]) -> Result<MxArray> {
        if self.output_layout != QuantizedOutputLayout::Native {
            return Err(Error::from_reason(
                "take_dequantized_rows on a q/gate-permuted projection returns storage \
                 rows, not logical output rows; remap the permutation first",
            ));
        }
        let ids = MxArray::from_uint32(row_ids, &[row_ids.len() as i64])?;
        if let Some(w) = &self.fp8_dequant_weight {
            return self.apply_outer_scale_f32(w.to_source_shape()?.take(&ids, 0)?);
        }
        if self.mode == FP8_E4M3_MODE {
            return Err(Error::from_reason(
                "plain FP8 QuantizedLinear missing load-time BF16 reconstruction",
            ));
        }
        if self.mode == SYM8_MODE {
            let s_w = self.s_w.as_ref().ok_or_else(|| {
                Error::from_reason("sym8 QuantizedLinear missing per-channel scales")
            })?;
            let w = self
                .weight
                .take(&ids, 0)?
                .astype(crate::array::DType::Float32)?;
            let s = s_w.take(&ids, 0)?.expand_dims(-1)?;
            return self.apply_outer_scale_f32(w.mul(&s)?);
        }
        let (base_mode, tiled) = crate::models::quant_dispatch::split_kquant_layout(&self.mode);
        use crate::models::quant_dispatch as qd;
        let (weight, scales, biases, dequant_mode) = if tiled {
            // One logical row's bytes interleave across all 64 rows of its
            // tile, so gather whole tiles, untile them back to row-major,
            // then select the in-tile offsets.
            let tile = qd::KQUANT_TILE_ROWS as u32;
            let mut tiles: Vec<u32> = row_ids.iter().map(|r| r / tile).collect();
            tiles.sort_unstable();
            tiles.dedup();
            let row_sel: Vec<u32> = row_ids
                .iter()
                .map(|r| {
                    // `r / tile` is always present: `tiles` is the dedup of
                    // every requested tile id.
                    tiles.partition_point(|&t| t < r / tile) as u32 * tile + r % tile
                })
                .collect();
            let mut gather = Vec::with_capacity(tiles.len() * tile as usize);
            for &t in &tiles {
                gather.extend(t * tile..t * tile + tile);
            }
            let gather_idx = MxArray::from_uint32(&gather, &[gather.len() as i64])?;
            let sel_idx = MxArray::from_uint32(&row_sel, &[row_sel.len() as i64])?;
            let untile_take = |a: &MxArray, unit: i64| -> Result<MxArray> {
                qd::kquant_untile_rows(&a.take(&gather_idx, 0)?, unit)?.take(&sel_idx, 0)
            };
            if self.q4k_uniform {
                let biases = self.biases.as_ref().ok_or_else(|| {
                    Error::from_reason("uniform q4k@t64 QuantizedLinear missing biases")
                })?;
                let weight_rm = untile_take(&self.weight, 4)?;
                let ub_rm = untile_take(biases, 2)?;
                let w = Self::dequantize_q4k_uniform_row_major(&weight_rm, &ub_rm)?;
                return self.apply_outer_scale_f32(w);
            }
            let kq = if qd::is_kquant_affine_mode_str(base_mode) {
                qd::kquant_affine_mode_params(self.bits, self.group_size)
            } else {
                qd::parse_mode_str(Some(base_mode))
                    .and_then(|m| qd::kquant_mode_params_for_scales(m, self.scales.dtype().ok()?))
            };
            let Some(kq) = kq else {
                return Err(Error::from_reason(format!(
                    "QuantizedLinear mode '{}' has no Tiled64 dequantize contract",
                    self.mode
                )));
            };
            let weight = untile_take(&self.weight, i64::from(kq.bits))?;
            let scales = untile_take(&self.scales, i64::from(kq.scale_entries_per_super_block()))?;
            let biases = self
                .biases
                .as_ref()
                .map(|b| untile_take(b, i64::from(kq.bias_entries_per_super_block)))
                .transpose()?;
            let mode = if qd::is_kquant_affine_mode_str(base_mode) {
                // The affine contract stores MLX affine bytes; after the
                // untile they dequantize as `affine`, not under the kernel
                // contract name (mirrors `dequantized_weight`).
                DEFAULT_QUANT_MODE.to_string()
            } else {
                base_mode.to_string()
            };
            (weight, scales, biases, mode)
        } else {
            let weight = self.weight.take(&ids, 0)?;
            let (scales, biases) = if self.biases.is_none() && self.symmetric_q8 {
                let s_f32 = self
                    .scales
                    .take(&ids, 0)?
                    .astype(crate::array::DType::Float32)?;
                let b_f32 = s_f32.mul_scalar(-128.0)?;
                (s_f32, Some(b_f32))
            } else {
                let scales = self.scales.take(&ids, 0)?;
                let biases = self.biases.as_ref().map(|b| b.take(&ids, 0)).transpose()?;
                (scales, biases)
            };
            (weight, scales, biases, base_mode.to_string())
        };
        let biases_ptr = biases.as_ref().map_or(std::ptr::null_mut(), |b| b.handle.0);
        let mode_c = CString::new(dequant_mode.as_str())
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {}", e)))?;
        let handle = unsafe {
            sys::mlx_dequantize(
                weight.handle.0,
                scales.handle.0,
                biases_ptr,
                self.group_size,
                self.bits,
                -1,
                mode_c.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(Error::from_reason(format!(
                "mlx_dequantize failed for {} QuantizedLinear rows",
                self.mode
            )));
        }
        let mut w = MxArray::from_handle(handle, "quantized_linear_rows_dequantize")?;
        match self.outer_scale.as_deref() {
            Some(OuterScale::Scalar { array: outer, .. }) => {
                let outer_f32 = if outer.dtype()? == crate::array::DType::Float32 {
                    outer.clone()
                } else {
                    outer.astype(crate::array::DType::Float32)?
                };
                let w_f32 = if w.dtype()? == crate::array::DType::Float32 {
                    w
                } else {
                    w.astype(crate::array::DType::Float32)?
                };
                w = w_f32.mul(&outer_f32)?;
            }
            Some(OuterScale::Nvfp4Seg(seg)) => {
                let row_scales: Vec<f32> = row_ids
                    .iter()
                    .map(|&r| {
                        let r64 = i64::from(r);
                        seg.meta
                            .iter()
                            .find(|&&(_, end)| r64 < end)
                            .map_or(1.0f32, |&(s, _)| s)
                    })
                    .collect();
                let s_arr = MxArray::from_float32(&row_scales, &[row_scales.len() as i64, 1])?;
                let w_f32 = if w.dtype()? == crate::array::DType::Float32 {
                    w
                } else {
                    w.astype(crate::array::DType::Float32)?
                };
                w = w_f32.mul(&s_arr)?;
            }
            None => {}
        }
        Ok(w)
    }

    /// Model-owned BF16 reconstruction retained by the plain-E4M3 fallback.
    /// The raw Uint8 weight and scales stay exposed through the ordinary
    /// checkpoint accessors and are accounted separately by the loader.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reconstructed_fp8_weight(&self) -> Option<&MxArray> {
        self.fp8_dequant_weight
            .as_ref()
            .map(PlainFp8Weight::as_array)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reconstructed_fp8_weight(&self) -> Option<&MxArray> {
        self.fp8_dequant_weight
            .as_ref()
            .map(PlainFp8Weight::as_array)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn reconstructed_fp8_weight_bytes(&self) -> u64 {
        self.fp8_dequant_weight
            .as_ref()
            .map_or(0, PlainFp8Weight::nbytes)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn has_pretransposed_fp8_weight(&self) -> bool {
        matches!(self.fp8_dequant_weight, Some(PlainFp8Weight::Transposed(_)))
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn get_bias(&self) -> Option<&MxArray> {
        self.bias.as_ref()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn get_bias(&self) -> Option<&MxArray> {
        self.bias.as_ref()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_mode_for_test(&mut self, mode: String) {
        self.mode = mode;
        self.invalidate_lane_tier_cache();
    }

    pub fn get_biases(&self) -> Option<&MxArray> {
        self.biases.as_ref()
    }

    /// Quantization mode discriminator string (affine, MX/NVFP, native GGUF
    /// K/IQ, `fp8_e4m3`, or `sym8`).
    pub fn mode(&self) -> &str {
        &self.mode
    }

    pub fn bits(&self) -> i32 {
        self.bits
    }

    pub fn group_size(&self) -> i32 {
        self.group_size
    }

    pub(crate) fn grouped_moe_plain_projection(&self) -> bool {
        self.bias.is_none()
            && !self.has_any_outer_scale()
            && self.hadamard.is_none()
            && self.input_amax.is_none()
            && self.output_layout == QuantizedOutputLayout::Native
    }

    /// Collect mutable refs to packed weights & sidecars for batched CUDA device promotion.
    pub(crate) fn collect_cuda_device_arrays<'a>(&'a mut self, out: &mut Vec<&'a mut MxArray>) {
        out.push(&mut self.weight);
        out.push(&mut self.scales);
        if let Some(ref mut b) = self.biases {
            out.push(b);
        }
        if let Some(ref mut bias) = self.bias {
            out.push(bias);
        }
        match self.outer_scale.as_deref_mut() {
            Some(OuterScale::Scalar { array: os, .. }) => out.push(os),
            Some(OuterScale::Nvfp4Seg(seg)) => {
                out.push(&mut seg.scales);
                out.push(&mut seg.ends);
            }
            None => {}
        }
        if let Some(ref mut s_w) = self.s_w {
            out.push(s_w);
        }
        if let Some(ref mut q8_f16) = self.q8_scales_f16 {
            out.push(q8_f16);
        }
        if let Some(ref mut ds) = self.decode_sidecars {
            out.push(&mut ds.0);
            if let Some(ref mut b) = ds.1 {
                out.push(b);
            }
        }
        if let Some(ref mut fp8) = self.fp8_dequant_weight {
            match fp8 {
                PlainFp8Weight::Transposed(w) | PlainFp8Weight::Source(w) => out.push(w),
            }
        }
    }

    pub(crate) fn refresh_after_cuda_promote(&mut self) {
        self.clear_cuda_dense_prefill();
        self.reset_nvfp4_cuda_cache();
    }

    /// Promote settled CUDA pinned-host packed weights & sidecars into GPU device memory.
    /// Returns total promoted bytes (`0` on non-CUDA builds or when already resident).
    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        let mut promoted = 0usize;
        promoted += self.weight.promote_cuda_device()?;
        promoted += self.scales.promote_cuda_device()?;
        if let Some(ref mut b) = self.biases {
            promoted += b.promote_cuda_device()?;
        }
        if let Some(ref mut bias) = self.bias {
            promoted += bias.promote_cuda_device()?;
        }
        match self.outer_scale.as_deref_mut() {
            Some(OuterScale::Scalar { array: os, .. }) => {
                promoted += os.promote_cuda_device()?;
            }
            Some(OuterScale::Nvfp4Seg(seg)) => {
                promoted += seg.scales.promote_cuda_device()?;
                promoted += seg.ends.promote_cuda_device()?;
            }
            None => {}
        }
        if let Some(ref mut s_w) = self.s_w {
            promoted += s_w.promote_cuda_device()?;
        }
        if let Some(ref mut q8_f16) = self.q8_scales_f16 {
            promoted += q8_f16.promote_cuda_device()?;
        }
        if let Some(ref mut ds) = self.decode_sidecars {
            promoted += ds.0.promote_cuda_device()?;
            if let Some(ref mut b) = ds.1 {
                promoted += b.promote_cuda_device()?;
            }
        }
        if let Some(ref mut fp8) = self.fp8_dequant_weight {
            match fp8 {
                PlainFp8Weight::Transposed(w) | PlainFp8Weight::Source(w) => {
                    promoted += w.promote_cuda_device()?;
                }
            }
        }
        if promoted > 0 {
            self.clear_cuda_dense_prefill();
            self.reset_nvfp4_cuda_cache();
        }
        Ok(promoted)
    }

    /// Test-scope accessor for the sym8 operands
    /// `(w_nk [N,K] checkpoint, s_w [N])`.
    /// Used by the routing/parity unit tests to call the reference kernels with
    /// the exact operands forward consumes.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn sym8_operands(&self) -> Option<(&MxArray, &MxArray)> {
        self.s_w.as_ref().map(|s_w| (&self.weight, s_w))
    }
}

/// Expert-indexed linear backed by a serialized quantized weight format.
///
/// Pre-interned C strings for common quantization mode names so hot-path
/// `QuantizedLinear::forward` and `QuantizedSwitchLinear::forward` avoid
/// per-call `CString::new` heap allocations.
#[inline]
fn intern_quant_mode(mode: &str) -> Option<&'static std::ffi::CStr> {
    match mode {
        "affine" => Some(c"affine"),
        "nvfp4" => Some(c"nvfp4"),
        "mxfp4" => Some(c"mxfp4"),
        "mxfp8" => Some(c"mxfp8"),
        "a4g64@t64" => Some(c"a4g64@t64"),
        "a8g64@t64" => Some(c"a8g64@t64"),
        "q2k@t64" => Some(c"q2k@t64"),
        "iq3s@t64" => Some(c"iq3s@t64"),
        "iq3s8@t64" => Some(c"iq3s8@t64"),
        "iq2xxs@t64" => Some(c"iq2xxs@t64"),
        "iq2xs@t64" => Some(c"iq2xs@t64"),
        "iq2s@t64" => Some(c"iq2s@t64"),
        "iq3xxs@t64" => Some(c"iq3xxs@t64"),
        "iq1s@t64" => Some(c"iq1s@t64"),
        "iq1m@t64" => Some(c"iq1m@t64"),
        _ => crate::kernels::linear::intern_kquant_mode(mode),
    }
}

/// Affine/MX/NVFP modes use fused gather_qmm. Plain `fp8_e4m3` retains raw
/// Uint8 checkpoint storage, reconstructs a BF16 expert stack once at load,
/// and runs ordinary A16 gather_mm; it does not claim native W8A8.
pub struct QuantizedSwitchLinear {
    weight: MxArray, // Packed uint32 [num_experts, out, in_packed] (or [num_experts, in, out_packed] when transpose=false)
    scales: MxArray, // Quantization scales [num_experts, out, groups] (or [num_experts, in, groups] when transpose=false)
    biases: Option<MxArray>, // Quantization biases (for affine mode)
    /// Optional per-expert F32 outer scale `[num_experts]` (e.g., NVFP4
    /// `ffn_gate_up_exps.scale` / `ffn_down_exps.scale` in Inkling-2-Mini).
    outer_scale: Option<MxArray>,
    group_size: i32,
    bits: i32,
    mode: String,
    /// Whether packed weights are transposed (`[E, out, in_packed]`, default
    /// `true`) or stored in `[E, in, out_packed]` layout (`false`, used by
    /// PrivacyFilter).
    transpose: bool,
    // Pre-transposed BF16 `[E,K,N]` reconstruction for fp8_e4m3 fallback.
    fp8_dequant_weight_t: Option<MxArray>,
    // Exact symmetric Q8_0 (`mode == "affine", bits == 8, group_size == 32`, native Float16
    // `scales`, `biases == None`, `w = scales * (q_u8 - 128)`).
    symmetric_q8: bool,
    // When `true`, skip the trailing cast back to the activation dtype on mixed-dtype
    // affine `gather_qmm` (preserving MLX's promoted dtype, e.g. FP32).
    preserve_promoted_dtype: bool,
}

impl QuantizedSwitchLinear {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn mode(&self) -> &str {
        &self.mode
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn mode(&self) -> &str {
        &self.mode
    }

    /// Losslessly interleave expert slabs for the grouped GGUF kernels.
    /// Every expert begins at a whole 64-row tile. Only the packed arrays
    /// change ownership; no second resident copy or dequantization is kept.
    pub(crate) fn tile_grouped_layout(&mut self) -> Result<bool> {
        use crate::models::quant_dispatch::{kquant_tile_rows, split_kquant_layout};
        if !self.transpose
            || self.outer_scale.is_some()
            || !unsafe { sys::mlx_splash_moe_available() }
        {
            return Ok(false);
        }
        let (base, tiled) = split_kquant_layout(&self.mode);
        if tiled {
            return Ok(true);
        }
        if !matches!(base, "q4k" | "q5k" | "q6k") {
            return Ok(false);
        }
        let shape = self.weight.shape()?;
        if shape.len() != 3
            || shape[0] < 1
            || shape[0] > 256
            || shape[1] % 256 != 0
            || (shape[2] * 32 / i64::from(self.bits)) % 256 != 0
        {
            return Ok(false);
        }
        let Some(biases) = self.biases.as_ref() else {
            return Ok(false);
        };
        let tile = |a: &MxArray, unit: i64| -> Result<MxArray> {
            let shape = a.shape()?;
            if shape.len() != 3 {
                return Err(Error::from_reason(
                    "expert tiling requires rank-three packed arrays",
                ));
            }
            kquant_tile_rows(&a.reshape(&[-1, shape[2]])?, unit)?.reshape(&shape)
        };
        let weight = tile(&self.weight, i64::from(self.bits))?;
        let scales = tile(&self.scales, 16)?;
        let biases = tile(biases, if base == "q6k" { 1 } else { 2 })?;
        MxArray::eval_arrays_with_context(
            &[&weight, &scales, &biases],
            "tile grouped GGUF experts",
        )?;
        self.mode = format!("{base}@t64");
        self.weight = weight;
        self.scales = scales;
        self.biases = Some(biases);
        Ok(true)
    }

    pub fn new(
        weight: MxArray,
        scales: MxArray,
        biases: Option<MxArray>,
        group_size: i32,
        bits: i32,
        mode: String,
    ) -> Self {
        Self {
            weight,
            scales,
            biases,
            outer_scale: None,
            group_size,
            bits,
            mode,
            transpose: true,
            fp8_dequant_weight_t: None,
            symmetric_q8: false,
            preserve_promoted_dtype: false,
        }
    }

    pub fn new_fp8_e4m3(weight: MxArray, scales: MxArray, dequant_weight_t: MxArray) -> Self {
        Self {
            weight,
            scales,
            biases: None,
            outer_scale: None,
            group_size: FP8_E4M3_GROUP_SIZE,
            bits: FP8_E4M3_BITS,
            mode: FP8_E4M3_MODE.to_string(),
            transpose: true,
            fp8_dequant_weight_t: Some(dequant_weight_t),
            symmetric_q8: false,
            preserve_promoted_dtype: false,
        }
    }

    /// Configure whether packed weights are transposed (`[E, out, in_packed]`,
    /// default `true`) or stored in `[E, in, out_packed]` layout (`false`,
    /// e.g. PrivacyFilter).
    pub fn with_transpose(mut self, transpose: bool) -> Self {
        self.transpose = transpose;
        self
    }

    /// Preserve MLX's promoted output dtype on mixed-dtype affine `gather_qmm`
    /// instead of casting back to the input activation dtype.
    pub fn with_preserve_promoted_dtype(mut self, preserve: bool) -> Self {
        self.preserve_promoted_dtype = preserve;
        self
    }

    /// Whether `mlx_gather_qmm` treats weights as transposed (`[E, out, in_packed]`).
    pub fn transpose(&self) -> bool {
        self.transpose
    }

    /// Whether this expert projection holds compacted symmetric Q8_0 weights
    /// (`bits=8, group_size=32`, native Float16 `scales`, `biases: None`, `w = scales * (q_u8 - 128)`).
    pub fn is_symmetric_q8(&self) -> bool {
        self.symmetric_q8
    }

    /// Verify exact symmetric Q8_0 (`mode == "affine"`, `bits == 8`, `group_size == 32`,
    /// Float16 `scales` & `biases` with `max(|biases + 128 * scales|) == 0`).
    /// When verified, drops `biases` completely (saving ~255 MiB on Inkling-2-Mini L20..23
    /// and halving sidecar DRAM bandwidth) and keeps native Float16 `scales`.
    pub fn try_compact_symmetric_q8_f16(&mut self) -> Result<bool> {
        if self.symmetric_q8 {
            return Ok(true);
        }
        if !self.transpose
            || self.mode != DEFAULT_QUANT_MODE
            || self.bits != 8
            || self.group_size != 32
            || self.outer_scale.is_some()
            || self.fp8_dequant_weight_t.is_some()
            || self.scales.dtype()? != crate::array::DType::Float16
            || self.weight.dtype()? != crate::array::DType::Uint32
        {
            return Ok(false);
        }
        let Some(ref biases) = self.biases else {
            return Ok(false);
        };
        if biases.dtype()? != crate::array::DType::Float16 {
            return Ok(false);
        }
        let expected_neg = self
            .scales
            .astype(crate::array::DType::Float32)?
            .mul_scalar(128.0)?;
        let diff = biases
            .astype(crate::array::DType::Float32)?
            .add(&expected_neg)?
            .abs()?
            .max(None, None)?;
        let max_err = diff.item_at_float32(0)?;
        if max_err != 0.0 {
            return Ok(false);
        }
        self.biases = None;
        self.symmetric_q8 = true;
        Ok(true)
    }

    /// Attach a per-expert F32 outer scale `[num_experts]` multiplied into the
    /// output of [`Self::forward`].
    pub fn with_outer_scale(mut self, outer_scale: MxArray) -> Self {
        self.outer_scale = Some(outer_scale);
        self
    }

    /// Optional per-expert F32 outer scale `[num_experts]`.
    pub fn outer_scale(&self) -> Option<&MxArray> {
        self.outer_scale.as_ref()
    }

    /// Ensure optional per-expert `outer_scale` is stored as `Float32` once at load.
    pub(crate) fn promote_outer_scale_to_f32(&mut self) -> Result<()> {
        if let Some(ref mut os) = self.outer_scale
            && os.dtype()? != crate::array::DType::Float32
        {
            *os = os.astype(crate::array::DType::Float32)?;
        }
        Ok(())
    }

    /// Forward pass using gather_qmm, applying the optional per-expert
    /// `outer_scale` if attached.
    pub fn forward(&self, x: &MxArray, indices: &MxArray, sorted: bool) -> Result<MxArray> {
        // Float16 overflow guard: promote Float16 activations to Float32 before
        // unscaled gather_qmm when outer_scale is present, then scale in Float32
        // and restore Float16 output dtype.
        let input_dtype = x.dtype()?;
        let promote_f16_for_outer_scale =
            self.outer_scale.is_some() && input_dtype == crate::array::DType::Float16;
        let x_f32_owned;
        let x_in = if promote_f16_for_outer_scale {
            x_f32_owned = x.astype(crate::array::DType::Float32)?;
            &x_f32_owned
        } else {
            x
        };
        let mut result = self.forward_without_outer_scale(x_in, indices, sorted)?;
        if let Some(outer) = self.outer_scale.as_ref() {
            let out_dtype = if promote_f16_for_outer_scale
                && !self.preserve_promoted_dtype
                && self.mode != FP8_E4M3_MODE
            {
                input_dtype
            } else {
                result.dtype()?
            };
            let outer_f32 = if outer.dtype()? == crate::array::DType::Float32 {
                outer.clone()
            } else {
                outer.astype(crate::array::DType::Float32)?
            };
            let res_f32 = if result.dtype()? == crate::array::DType::Float32 {
                result
            } else {
                result.astype(crate::array::DType::Float32)?
            };
            let scaled = if outer_f32.size()? == 1 {
                let s = outer_f32.reshape(&[1])?;
                res_f32.mul(&s)?
            } else {
                let outer_1d = if outer_f32.ndim()? == 1 {
                    outer_f32
                } else {
                    outer_f32.reshape(&[-1])?
                };
                let gathered = outer_1d.take(indices, 0)?;
                let mut broadcast_shape = indices.shape()?.to_vec();
                let result_ndim = res_f32.ndim()? as usize;
                if result_ndim < broadcast_shape.len() {
                    return Err(Error::from_reason(format!(
                        "QuantizedSwitchLinear outer_scale broadcast mismatch: result ndim {result_ndim} < indices ndim {}",
                        broadcast_shape.len()
                    )));
                }
                broadcast_shape.resize(result_ndim, 1);
                let scale = gathered.reshape(&broadcast_shape)?;
                res_f32.mul(&scale)?
            };
            result = if scaled.dtype()? != out_dtype {
                scaled.astype(out_dtype)?
            } else {
                scaled
            };
        }
        Ok(result)
    }

    /// Forward pass using gather_qmm WITHOUT applying `outer_scale`.
    /// Callers that fold `down_proj.outer_scale()` directly into routing
    /// weights `gamma` use this to avoid an extra multiply pass.
    pub fn forward_without_outer_scale(
        &self,
        x: &MxArray,
        indices: &MxArray,
        sorted: bool,
    ) -> Result<MxArray> {
        let (base, tiled) = crate::models::quant_dispatch::split_kquant_layout(&self.mode);
        if tiled {
            if matches!(base, "q4k" | "q5k" | "q6k")
                && std::env::var("MLX_MOE_T64_M1").is_ok_and(|v| v == "1")
                && let Some(biases) = self.biases.as_ref()
            {
                let mut output = std::ptr::null_mut();
                let status = unsafe {
                    sys::mlx_tiled_gather_qmv_m1(
                        x.as_raw_ptr(),
                        self.weight.as_raw_ptr(),
                        self.scales.as_raw_ptr(),
                        biases.as_raw_ptr(),
                        indices.as_raw_ptr(),
                        self.bits,
                        &mut output,
                    )
                };
                match status {
                    1 => return MxArray::from_handle(output, "tiled_gather_m1"),
                    0 => {}
                    _ => return Err(Error::from_reason("T64 M1 gather construction failed")),
                }
            }
            // The generic gather operator deliberately accepts row-major
            // stacks only. Reconstruct that exact byte order lazily for an
            // unsupported activation/device or gradient trace; inference
            // grouped kernels consume the sole resident tiled arrays directly.
            let untile = |a: &MxArray, unit: i64| -> Result<MxArray> {
                let shape = a.shape()?;
                crate::models::quant_dispatch::kquant_untile_rows(
                    &a.reshape(&[-1, shape[2]])?,
                    unit,
                )?
                .reshape(&shape)
            };
            let mut row_major = self.clone();
            row_major.weight = untile(&self.weight, i64::from(self.bits))?;
            row_major.scales = untile(&self.scales, 16)?;
            row_major.biases = self
                .biases
                .as_ref()
                .map(|b| untile(b, if base == "q6k" { 1 } else { 2 }))
                .transpose()?;
            row_major.mode = base.to_owned();
            return row_major.forward_without_outer_scale(x, indices, sorted);
        }
        if self.mode == FP8_E4M3_MODE {
            let weight_t = self.fp8_dequant_weight_t.as_ref().ok_or_else(|| {
                Error::from_reason(
                    "plain FP8 QuantizedSwitchLinear missing load-time BF16 reconstruction",
                )
            })?;
            return x.gather_mm(weight_t, indices, sorted);
        }

        // Affine gather-QMM promotes mixed activation/sidecar dtypes to FP32.
        // Preserve its arithmetic, then restore the routed activation dtype at
        // this expert projection boundary. MX/NV/K-quant modes already return
        // `x`'s dtype and remain byte-for-byte unchanged.
        let activation_dtype = if self.mode == DEFAULT_QUANT_MODE {
            Some(x.dtype()?)
        } else {
            None
        };

        let mode_owned;
        let mode_ptr = match intern_quant_mode(self.mode.as_str()) {
            Some(cstr) => cstr.as_ptr(),
            None => {
                mode_owned = CString::new(self.mode.as_str())
                    .map_err(|e| Error::from_reason(format!("Invalid mode string: {}", e)))?;
                mode_owned.as_ptr()
            }
        };

        let (scales_syn, biases_syn);
        let (scales_ptr, biases_ptr) = if self.biases.is_none() && self.symmetric_q8 {
            // Reconstruct BF16 scales + biases lazily for fallback `gather_qmm` (e.g. T > 32 prefill)
            // so MLX hits native BF16 `gather_qmm_t_nax` with zero F16->F32 mixed promotion.
            let target_dt = match activation_dtype {
                Some(dt)
                    if dt == crate::array::DType::Float16
                        || dt == crate::array::DType::BFloat16 =>
                {
                    dt
                }
                _ => crate::array::DType::Float32,
            };
            scales_syn = if self.scales.dtype()? == target_dt {
                self.scales.clone()
            } else {
                self.scales.astype(target_dt)?
            };
            biases_syn = scales_syn.mul_scalar(-128.0)?;
            (scales_syn.handle.0, biases_syn.handle.0)
        } else {
            (
                self.scales.handle.0,
                self.biases
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |b| b.handle.0),
            )
        };

        let handle = unsafe {
            sys::mlx_gather_qmm(
                x.handle.0,
                self.weight.handle.0,
                scales_ptr,
                biases_ptr,
                std::ptr::null_mut(),
                indices.handle.0,
                self.transpose,
                self.group_size,
                self.bits,
                mode_ptr,
                sorted,
            )
        };
        let mut result = MxArray::from_handle(handle, "gather_qmm")?;
        if !self.preserve_promoted_dtype
            && let Some(dtype) = activation_dtype
            && result.dtype()? != dtype
        {
            result = result.astype(dtype)?;
        }
        Ok(result)
    }

    fn promote_affine_sidecars(&mut self, target: crate::array::DType) -> Result<()> {
        if self.mode != DEFAULT_QUANT_MODE {
            return Ok(());
        }
        if self.scales.dtype()? == crate::array::DType::Float16 {
            self.scales = self.scales.astype(target)?;
        }
        if let Some(b) = &self.biases
            && b.dtype()? == crate::array::DType::Float16
        {
            self.biases = Some(b.astype(target)?);
        }
        Ok(())
    }

    /// Cast affine-mode `scales`/`biases` f16→bf16 once at load so BF16
    /// `gather_qmm` runs native BF16 kernels with zero per-step F16→F32 casts.
    pub fn promote_affine_sidecars_to_bf16(&mut self) -> Result<()> {
        self.promote_affine_sidecars(crate::array::DType::BFloat16)
    }

    /// Cast affine-mode `scales`/`biases` f16→f32 once at load.
    pub fn promote_affine_sidecars_to_f32(
        &mut self,
        compute_dtype: crate::array::DType,
    ) -> Result<()> {
        if compute_dtype == crate::array::DType::Float16 {
            return Ok(());
        }
        self.promote_affine_sidecars(crate::array::DType::Float32)
    }

    pub fn set_weight(&mut self, weight: MxArray) {
        self.weight = weight;
        if self.mode == FP8_E4M3_MODE {
            self.fp8_dequant_weight_t = None;
        }
    }

    pub fn set_scales(&mut self, scales: MxArray) {
        self.scales = scales;
        if self.mode == FP8_E4M3_MODE {
            self.fp8_dequant_weight_t = None;
        }
    }

    pub fn get_weight(&self) -> &MxArray {
        &self.weight
    }

    pub fn get_scales(&self) -> &MxArray {
        &self.scales
    }

    /// Model-owned pre-transposed BF16 reconstruction retained by the plain
    /// E4M3 expert fallback. Serialized Uint8 storage remains in `weight`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reconstructed_fp8_weight(&self) -> Option<&MxArray> {
        self.fp8_dequant_weight_t.as_ref()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reconstructed_fp8_weight(&self) -> Option<&MxArray> {
        self.fp8_dequant_weight_t.as_ref()
    }

    pub fn get_biases(&self) -> Option<&MxArray> {
        self.biases.as_ref()
    }

    pub(crate) fn bits(&self) -> i32 {
        self.bits
    }

    pub(crate) fn group_size(&self) -> i32 {
        self.group_size
    }

    /// Promote settled CUDA pinned-host expert weights & sidecars into GPU device memory.
    /// Returns total promoted bytes (`0` on non-CUDA builds or when already resident).
    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        let mut promoted = 0usize;
        promoted += self.weight.promote_cuda_device()?;
        promoted += self.scales.promote_cuda_device()?;
        if let Some(ref mut b) = self.biases {
            promoted += b.promote_cuda_device()?;
        }
        if let Some(ref mut os) = self.outer_scale {
            promoted += os.promote_cuda_device()?;
        }
        if let Some(ref mut fp8) = self.fp8_dequant_weight_t {
            promoted += fp8.promote_cuda_device()?;
        }
        Ok(promoted)
    }
}

impl Clone for QuantizedSwitchLinear {
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            scales: self.scales.clone(),
            biases: self.biases.clone(),
            outer_scale: self.outer_scale.clone(),
            group_size: self.group_size,
            bits: self.bits,
            mode: self.mode.clone(),
            transpose: self.transpose,
            fp8_dequant_weight_t: self.fp8_dequant_weight_t.clone(),
            symmetric_q8: self.symmetric_q8,
            preserve_promoted_dtype: self.preserve_promoted_dtype,
        }
    }
}

/// Try to build an affine QuantizedSwitchLinear from weight/scales/biases keys.
pub fn try_build_quantized_switch_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    group_size: i32,
    bits: i32,
) -> Option<QuantizedSwitchLinear> {
    let weight = params.get(&format!("{}.weight", key_prefix))?;
    let scales = params.get(&format!("{}.scales", key_prefix))?;
    let biases = params.get(&format!("{}.biases", key_prefix)).cloned();
    Some(QuantizedSwitchLinear::new(
        weight.clone(),
        scales.clone(),
        biases,
        group_size,
        bits,
        DEFAULT_QUANT_MODE.to_string(),
    ))
}

/// Try to build an MXFP8 QuantizedSwitchLinear from weight/scales keys.
pub fn try_build_mxfp8_quantized_switch_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
) -> Option<QuantizedSwitchLinear> {
    let weight = params.get(&format!("{}.weight", key_prefix))?;
    let scales = params.get(&format!("{}.scales", key_prefix))?;
    Some(QuantizedSwitchLinear::new(
        weight.clone(),
        scales.clone(),
        None,
        MXFP8_GROUP_SIZE,
        MXFP8_BITS,
        MXFP8_MODE.to_string(),
    ))
}

/// Try to build an MXFP4 QuantizedSwitchLinear from weight/scales keys.
/// MXFP4 has no biases (only weight + uint8 E2M1 scales), fixed at 4 bits / group_size 32.
pub fn try_build_mxfp4_quantized_switch_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
) -> Option<QuantizedSwitchLinear> {
    let weight = params.get(&format!("{}.weight", key_prefix))?;
    let scales = params.get(&format!("{}.scales", key_prefix))?;
    Some(QuantizedSwitchLinear::new(
        weight.clone(),
        scales.clone(),
        None,
        MXFP4_GROUP_SIZE,
        MXFP4_BITS,
        MXFP4_MODE.to_string(),
    ))
}

/// Try to build an NVFP4 QuantizedSwitchLinear with an explicit outer-scale policy.
/// Under `Standard`, resolves optional `.scale`, `.weight_scale_2`,
/// `.global_scale / 2688.0`, or `1.0 / .weight_global_scale` into normalized `[E]` F32.
/// Under `ExternalCaller` (e.g. Nemotron-H), skips auto-resolution so the caller
/// can apply its own scale contract without 2688x mis-scaling or double-scaling.
pub fn try_build_nvfp4_quantized_switch_linear_with_policy(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    policy: Nvfp4OuterScalePolicy,
) -> Result<Option<QuantizedSwitchLinear>> {
    let Some(weight) = params.get(&format!("{}.weight", key_prefix)) else {
        return Ok(None);
    };
    let Some(scales) = params.get(&format!("{}.scales", key_prefix)) else {
        return Ok(None);
    };
    let mut qsl = QuantizedSwitchLinear::new(
        weight.clone(),
        scales.clone(),
        None,
        NVFP4_GROUP_SIZE,
        NVFP4_BITS,
        NVFP4_MODE.to_string(),
    );
    if policy == Nvfp4OuterScalePolicy::Standard {
        let num_experts = weight.shape_at(0)?;
        if let Some(outer) = resolve_nvfp4_outer_scale_3d(params, key_prefix, num_experts)? {
            qsl = qsl.with_outer_scale(outer);
        }
    }
    Ok(Some(qsl))
}

/// Try to build an NVFP4 QuantizedSwitchLinear from weight/scales keys,
/// attaching optional per-expert F32 outer scale when present.
/// NVFP4 has no biases (only weight + uint8 E4M3 scales), fixed at 4 bits / group_size 16.
pub fn try_build_nvfp4_quantized_switch_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
) -> Option<QuantizedSwitchLinear> {
    try_build_nvfp4_quantized_switch_linear_with_policy(
        params,
        key_prefix,
        Nvfp4OuterScalePolicy::Standard,
    )
    .ok()
    .flatten()
}

/// Build a plain E4M3 expert stack and reconstruct it to BF16 once at load.
/// Storage is Uint8 `[E,N,K]` + floating `[E,N,1]`; runtime uses ordinary
/// A16 `gather_mm`, not native W8A8.
pub fn try_build_fp8_e4m3_quantized_switch_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
) -> Result<Option<QuantizedSwitchLinear>> {
    let weight = params.get(&format!("{key_prefix}.weight"));
    let scales = params.get(&format!("{key_prefix}.scales"));
    let (weight, scales) = match (weight, scales) {
        (None, None) => return Ok(None),
        (Some(_), None) => {
            return Err(Error::from_reason(format!(
                "plain FP8 expert layer '{key_prefix}': .weight present but mandatory .scales missing"
            )));
        }
        (None, Some(_)) => {
            return Err(Error::from_reason(format!(
                "plain FP8 expert layer '{key_prefix}': .scales present but .weight missing"
            )));
        }
        (Some(weight), Some(scales)) => (weight, scales),
    };
    if params.contains_key(&format!("{key_prefix}.biases")) {
        return Err(Error::from_reason(format!(
            "plain FP8 expert layer '{key_prefix}': unexpected .biases sidecar"
        )));
    }
    let dequant = crate::quant::fp8_weight::validate_and_dequantize(weight, scales, 3, key_prefix)?;
    let dequant_weight_t = dequant.transpose(Some(&[0, 2, 1]))?;
    Ok(Some(QuantizedSwitchLinear::new_fp8_e4m3(
        weight.clone(),
        scales.clone(),
        dequant_weight_t,
    )))
}

/// Try to build a ggml K-quant expert `QuantizedSwitchLinear` from the stacked
/// `{prefix}.weight` (uint32 `[E,out,in_packed]`), `{prefix}.scales` (int8 for
/// Q6_K / uint8 for Q4_K/Q5_K), and MANDATORY `{prefix}.biases` (float16 ggml
/// `d`). The three stacked companions are assembled by the MoE expert stacker
/// in `persistence.rs` using the SAME `.weight`/`.scales`/`.biases` suffixes as
/// every other quantized mode, so no stacker change is needed.
///
/// Fail-loud contract mirrors [`try_build_kquant_quantized_linear`]: `Ok(None)`
/// only when `.scales` is absent; every partial/malformed group is `Err`.
/// `forward` threads the resolved mode string into `mlx_gather_qmm`.
///
/// `layout` must be `RowMajor`: experts are gathered row-wise and the Tiled64
/// marker on a 3-D stack is rejected by `resolve_kquant_group`.
pub fn try_build_kquant_quantized_switch_linear(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    mode: PerLayerMode,
    layout: KQuantLayout,
    family: &str,
) -> Result<Option<QuantizedSwitchLinear>> {
    let Some(group) = crate::models::quant_dispatch::resolve_kquant_group(
        params, key_prefix, mode, layout, 3, family,
    )?
    else {
        return Ok(None);
    };
    Ok(Some(QuantizedSwitchLinear::new(
        group.weight,
        group.scales,
        Some(group.biases),
        group.group_size,
        group.bits,
        group.mode_str.to_string(),
    )))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use super::*;

    pub fn cuda_kquant_multi_ql(
        x: &MxArray,
        projs: &[&QuantizedLinear],
    ) -> Result<Option<Vec<MxArray>>> {
        super::cuda_kquant_multi_ql(x, projs)
    }

    pub fn planes_calls() -> u64 {
        super::planes_calls()
    }

    pub fn try_build_kquant_quantized_linear_tiled_with_host_policy(
        params: &HashMap<String, MxArray>,
        key_prefix: &str,
        mode: PerLayerMode,
        layout: KQuantLayout,
        family: &str,
        tiled: &mut Vec<String>,
        preserve_host_backed: bool,
    ) -> Result<Option<QuantizedLinear>> {
        super::try_build_kquant_quantized_linear_tiled_with_host_policy(
            params,
            key_prefix,
            mode,
            layout,
            family,
            tiled,
            preserve_host_backed,
        )
    }

    pub fn q_gate_block_permutation(
        num_heads: i32,
        head_dim: i32,
        output_rows: i64,
    ) -> Result<Vec<i32>> {
        super::q_gate_block_permutation(num_heads, head_dim, output_rows)
    }
}

#[cfg(test)]
mod nvfp4_fused_wiring_tests {
    use super::*;
    use crate::array::DType;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = ((self.0 >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            bits * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_f32() * scale).collect()
        }
    }

    fn quantize_nvfp4_ql(
        rng: &mut Lcg,
        n: usize,
        k: usize,
        outer_scale: Option<f32>,
    ) -> QuantizedLinear {
        let w_f32 = MxArray::from_float32(
            &rng.vec(n * k, 1.0 / (k as f32).sqrt()),
            &[n as i64, k as i64],
        )
        .unwrap();
        let mut q = std::ptr::null_mut();
        let mut s = std::ptr::null_mut();
        let mut b = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                w_f32.as_raw_ptr(),
                NVFP4_GROUP_SIZE,
                NVFP4_BITS,
                c"nvfp4".as_ptr(),
                &mut q,
                &mut s,
                &mut b,
            )
        };
        assert!(ok, "mlx_quantize(nvfp4) failed");
        let w_q = MxArray::from_handle(q, "test_nvfp4_w").unwrap();
        let s_q = MxArray::from_handle(s, "test_nvfp4_s").unwrap();
        let mut ql = QuantizedLinear::new(
            w_q,
            s_q,
            None,
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        );
        if let Some(os) = outer_scale {
            ql = ql.with_outer_scale(MxArray::from_float32(&[os], &[1]).unwrap());
        }
        ql.eval_packed_arrays("test_nvfp4_ql").unwrap();
        let _ = ql.ensure_cuda_device();
        ql
    }

    fn to_f32_vec(a: &MxArray) -> Vec<f32> {
        let f = if a.dtype().unwrap() == DType::Float32 {
            a.clone()
        } else {
            a.astype(DType::Float32).unwrap()
        };
        MxArray::eval_arrays_with_context(&[&f], "test_to_f32_vec").unwrap();
        f.to_float32().unwrap().to_vec()
    }

    fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&g, &w) in got.iter().zip(want.iter()) {
            let d = f64::from(g) - f64::from(w);
            num += d * d;
            den += f64::from(w) * f64::from(w);
        }
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    }

    #[test]
    fn nvfp4_concat_shared_and_segmented_scales_and_slice_recovery() {
        let mut rng = Lcg(1337);
        let k = 256usize;

        // 1. Shared equal outer_scale (4-way q|k|v|gate): coalesces to scalar outer_scale on all backends.
        let shared = 0.375f32;
        let q = quantize_nvfp4_ql(&mut rng, 128, k, Some(shared));
        let k_p = quantize_nvfp4_ql(&mut rng, 64, k, Some(shared));
        let v_p = quantize_nvfp4_ql(&mut rng, 64, k, Some(shared));
        let g_p = quantize_nvfp4_ql(&mut rng, 128, k, Some(shared));
        let mut pending = Vec::new();
        let mut merged_shared =
            QuantizedLinear::concat_rows_slice(&[&q, &k_p, &v_p, &g_p], &mut pending)
                .unwrap()
                .expect("shared NVFP4 outer_scale merge must succeed");
        MxArray::eval_arrays_with_context(&pending.iter().collect::<Vec<_>>(), "test_shared_merge")
            .unwrap();
        let _ = merged_shared.ensure_cuda_device();
        assert!(merged_shared.outer_scale().is_some());
        assert!(!merged_shared.has_nvfp4_seg_scales());
        let sliced_v = merged_shared.slice_rows(192, 256).unwrap();
        assert!(!sliced_v.has_nvfp4_seg_scales());
        assert_eq!(
            to_f32_vec(sliced_v.outer_scale().unwrap())[0].to_bits(),
            shared.to_bits()
        );

        for &m in &[1usize, 8, 32, 64] {
            let x = MxArray::from_float32(&rng.vec(m * k, 1.0), &[m as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let got = to_f32_vec(&merged_shared.forward(&x).unwrap());
            let ref_cat = MxArray::concatenate_many(
                vec![
                    &q.forward(&x).unwrap(),
                    &k_p.forward(&x).unwrap(),
                    &v_p.forward(&x).unwrap(),
                    &g_p.forward(&x).unwrap(),
                ],
                Some(-1),
            )
            .unwrap();
            let want = to_f32_vec(&ref_cat);
            let tol = if m > 32 { 1.2e-1 } else { 1.5e-2 };
            let err = rel_l2(&got, &want);
            assert!(err < tol, "shared 4-way M={m}: rel_l2={err:.4e}");
        }

        // 2. Distinct per-segment outer_scales: 2-way gate_up, 3-way qkv, 4-way qkv_gate, 10-way context_kv.
        // Non-CUDA backends must decline distinct scales cleanly; CUDA must fuse them.
        let p0 = quantize_nvfp4_ql(&mut rng, 128, k, Some(0.25));
        let p1 = quantize_nvfp4_ql(&mut rng, 64, k, Some(0.75));
        let p2 = quantize_nvfp4_ql(&mut rng, 64, k, Some(1.5));
        let p3 = quantize_nvfp4_ql(&mut rng, 128, k, Some(0.5));
        let mut pending = Vec::new();
        let merged_4 =
            QuantizedLinear::concat_rows_slice(&[&p0, &p1, &p2, &p3], &mut pending).unwrap();
        if !crate::accelerator::cuda_ops_available() {
            assert!(merged_4.is_none());
            return;
        }
        let mut merged_4 = merged_4.expect("CUDA distinct 4-way NVFP4 merge must succeed");
        MxArray::eval_arrays_with_context(&pending.iter().collect::<Vec<_>>(), "test_seg4_merge")
            .unwrap();
        let _ = merged_4.ensure_cuda_device();
        assert!(merged_4.outer_scale().is_none());
        assert!(merged_4.has_nvfp4_seg_scales());

        // Single-segment slice_rows recovers exact scalar outer_scale; multi-segment shifts ends.
        let s_p0 = merged_4.slice_rows(0, 128).unwrap();
        let s_p1 = merged_4.slice_rows(128, 192).unwrap();
        let s_p2 = merged_4.slice_rows(192, 256).unwrap();
        let s_p3 = merged_4.slice_rows(256, 384).unwrap();
        for (slice, expected) in [(s_p0, 0.25f32), (s_p1, 0.75), (s_p2, 1.5), (s_p3, 0.5)] {
            assert!(!slice.has_nvfp4_seg_scales());
            assert_eq!(
                to_f32_vec(slice.outer_scale().unwrap())[0].to_bits(),
                expected.to_bits()
            );
        }
        let s_kv = merged_4.slice_rows(128, 256).unwrap();
        assert!(s_kv.outer_scale().is_none());
        assert!(s_kv.has_nvfp4_seg_scales());
        let (kv_s, kv_e) = s_kv.nvfp4_seg_scales_arrays().unwrap();
        assert_eq!(to_f32_vec(kv_s), vec![0.75f32, 1.5f32]);
        assert_eq!(kv_e.to_int32().unwrap().as_ref(), &[64i32, 128i32]);

        for &m in &[1usize, 8, 32, 64] {
            let x = MxArray::from_float32(&rng.vec(m * k, 1.0), &[m as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let got = to_f32_vec(&merged_4.forward(&x).unwrap());
            let want = to_f32_vec(
                &MxArray::concatenate_many(
                    vec![
                        &p0.forward(&x).unwrap(),
                        &p1.forward(&x).unwrap(),
                        &p2.forward(&x).unwrap(),
                        &p3.forward(&x).unwrap(),
                    ],
                    Some(-1),
                )
                .unwrap(),
            );
            let tol = if m > 32 { 1.2e-1 } else { 1.5e-2 };
            let err = rel_l2(&got, &want);
            assert!(err < tol, "distinct 4-way M={m}: rel_l2={err:.4e}");
        }

        // 3-way qkv merge
        let mut pending = Vec::new();
        let mut merged_3 = QuantizedLinear::concat_rows_slice(&[&p0, &p1, &p2], &mut pending)
            .unwrap()
            .expect("CUDA distinct 3-way qkv merge must succeed");
        MxArray::eval_arrays_with_context(&pending.iter().collect::<Vec<_>>(), "test_seg3_merge")
            .unwrap();
        let _ = merged_3.ensure_cuda_device();
        let x8 = MxArray::from_float32(&rng.vec(8 * k, 1.0), &[1, 8, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let got_3 = to_f32_vec(&merged_3.forward(&x8).unwrap());
        let want_3 = to_f32_vec(
            &MxArray::concatenate_many(
                vec![
                    &p0.forward(&x8).unwrap(),
                    &p1.forward(&x8).unwrap(),
                    &p2.forward(&x8).unwrap(),
                ],
                Some(-1),
            )
            .unwrap(),
        );
        assert!(
            rel_l2(&got_3, &want_3) < 1.5e-2,
            "distinct 3-way qkv mismatch"
        );

        // 10-way context_kv merge
        let kv_layers: Vec<QuantizedLinear> = (0..10)
            .map(|i| quantize_nvfp4_ql(&mut rng, 64, k, Some(0.1 * (i as f32 + 1.0))))
            .collect();
        let kv_refs: Vec<&QuantizedLinear> = kv_layers.iter().collect();
        let mut pending = Vec::new();
        let mut merged_10 = QuantizedLinear::concat_rows_slice(&kv_refs, &mut pending)
            .unwrap()
            .expect("CUDA 10-way context_kv merge must succeed");
        MxArray::eval_arrays_with_context(&pending.iter().collect::<Vec<_>>(), "test_seg10_merge")
            .unwrap();
        let _ = merged_10.ensure_cuda_device();
        let (s10, e10) = merged_10.nvfp4_seg_scales_arrays().unwrap();
        assert_eq!(s10.shape_at(0).unwrap(), 10);
        assert_eq!(e10.shape_at(0).unwrap(), 10);
        let got_10 = to_f32_vec(&merged_10.forward(&x8).unwrap());
        let outs_10: Vec<MxArray> = kv_layers.iter().map(|l| l.forward(&x8).unwrap()).collect();
        let want_10 =
            to_f32_vec(&MxArray::concatenate_many(outs_10.iter().collect(), Some(-1)).unwrap());
        assert!(
            rel_l2(&got_10, &want_10) < 1.5e-2,
            "10-way context_kv mismatch"
        );
    }

    #[test]
    fn nvfp4_mlp_variant_fused_swiglu_matches_unfused() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        let mut rng = Lcg(2026);
        let (n, k) = (128usize, 256usize);
        for &(s_gate, s_up) in &[
            (None, None),
            (Some(0.625f32), Some(0.625f32)),
            (Some(0.4f32), Some(1.3f32)),
        ] {
            let gate = quantize_nvfp4_ql(&mut rng, n, k, s_gate);
            let up = quantize_nvfp4_ql(&mut rng, n, k, s_up);
            let down = quantize_nvfp4_ql(&mut rng, k, n, Some(0.8));
            let mut pending = Vec::new();
            let mut merged = QuantizedLinear::concat_rows_slice(&[&gate, &up], &mut pending)
                .unwrap()
                .expect("NVFP4 gate_up merge must succeed");
            MxArray::eval_arrays_with_context(&pending.iter().collect::<Vec<_>>(), "test_gu_merge")
                .unwrap();
            let _ = merged.ensure_cuda_device();
            let gate_view = merged.slice_rows(0, n as i64).unwrap();
            let up_view = merged.slice_rows(n as i64, (2 * n) as i64).unwrap();
            let mlp = MLPVariant::Quantized {
                gate_proj: gate_view,
                up_proj: up_view,
                down_proj: down,
                gate_up: Some(Box::new((merged, n as i64))),
            };

            let g_deq_t = gate
                .dequantized_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap();
            let u_deq_t = up
                .dequantized_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap();
            for &m in &[1usize, 8, 16, 24, 32, 64] {
                let x = MxArray::from_float32(&rng.vec(m * k, 1.0), &[1, m as i64, k as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let activated = match &mlp {
                    MLPVariant::Quantized {
                        gate_proj,
                        up_proj,
                        gate_up,
                        ..
                    } => MLPVariant::quantized_activated(&x, gate_proj, up_proj, gate_up).unwrap(),
                    _ => unreachable!(),
                };
                let x_f32 = x.astype(DType::Float32).unwrap();
                let g_ref = x_f32.matmul(&g_deq_t).unwrap();
                let u_ref = x_f32.matmul(&u_deq_t).unwrap();
                let want = Activations::swiglu_compiled(&g_ref, &u_ref).unwrap();
                let err = rel_l2(&to_f32_vec(&activated), &to_f32_vec(&want));
                // M <= 16 runs exact W4A16 (GEMV / BF16-TC); M >= 17 runs Blackwell W4A4 FP4-act.
                let tol = if m <= 16 { 2.0e-2 } else { 0.20 };
                assert!(
                    err < tol,
                    "MLPVariant NVFP4 SwiGLU M={m} scales=({s_gate:?},{s_up:?}): rel_l2={err:.4e} (tol={tol})"
                );
            }
            // Exact E2M1 activations verify zero scale/lane/Split-K error (< 5e-3) across
            // both M <= 16 and M = 24, 32 (`cand_d1_bk512`).
            const E2M1_EXACT: [f32; 15] = [
                -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            ];
            for &m in &[8usize, 24, 32] {
                let x_ex_vals: Vec<f32> = (0..m * k)
                    .map(|i| E2M1_EXACT[(i * 7 + 1) % E2M1_EXACT.len()])
                    .collect();
                let x_ex = MxArray::from_float32(&x_ex_vals, &[1, m as i64, k as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let activated_ex = match &mlp {
                    MLPVariant::Quantized {
                        gate_proj,
                        up_proj,
                        gate_up,
                        ..
                    } => {
                        MLPVariant::quantized_activated(&x_ex, gate_proj, up_proj, gate_up).unwrap()
                    }
                    _ => unreachable!(),
                };
                let x_ex_f32 = x_ex.astype(DType::Float32).unwrap();
                let want_ex = Activations::swiglu_compiled(
                    &x_ex_f32.matmul(&g_deq_t).unwrap(),
                    &x_ex_f32.matmul(&u_deq_t).unwrap(),
                )
                .unwrap();
                let err_ex = rel_l2(&to_f32_vec(&activated_ex), &to_f32_vec(&want_ex));
                assert!(
                    err_ex < 5e-3,
                    "MLPVariant NVFP4 SwiGLU exact-E2M1 M={m} scales=({s_gate:?},{s_up:?}): rel_l2={err_ex:.4e}"
                );
            }
        }
    }

    #[test]
    fn nvfp4_forward_keep_f32_preserves_float32_at_m32_and_m33() {
        let mut rng = Lcg(9001);
        let (n, k) = (128usize, 256usize);
        let ql = quantize_nvfp4_ql(&mut rng, n, k, Some(0.375));
        let w_deq_t = ql
            .dequantized_weight()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .transpose(Some(&[1, 0]))
            .unwrap();
        let layer = LinearProj::Quantized(ql);

        for &m in &[32usize, 33] {
            let x = MxArray::from_float32(&rng.vec(m * k, 1.0), &[1, m as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let want = to_f32_vec(&x.astype(DType::Float32).unwrap().matmul(&w_deq_t).unwrap());

            let y_direct = match &layer {
                LinearProj::Quantized(q) => q.forward_keep_f32(&x).unwrap(),
                _ => unreachable!(),
            };
            assert_eq!(
                y_direct.dtype().unwrap(),
                DType::Float32,
                "QuantizedLinear::forward_keep_f32 must preserve Float32 at M={m}"
            );
            let err_direct = rel_l2(&to_f32_vec(&y_direct), &want);
            assert!(
                err_direct < 2.0e-2,
                "QuantizedLinear::forward_keep_f32 M={m}: rel_l2={err_direct:.4e}"
            );

            let y_logits = layer.forward_logits_keep_f32(&x).unwrap();
            assert_eq!(
                y_logits.dtype().unwrap(),
                DType::Float32,
                "LinearProj::forward_logits_keep_f32 must preserve Float32 at M={m}"
            );
            let err_logits = rel_l2(&to_f32_vec(&y_logits), &want);
            assert!(
                err_logits < 2.0e-2,
                "LinearProj::forward_logits_keep_f32 M={m}: rel_l2={err_logits:.4e}"
            );
        }
    }
}
