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
        && q.outer_scale.is_none()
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

pub(crate) fn mixed_projection_forward(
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
            || q.outer_scale.is_some()
            || q.hadamard.is_some()
            || q.input_amax.is_some()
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

/// Native SG8 operand packing produced alongside one exact BF16 activation.
/// It must travel with that producer's output; never reuse it for another x.
pub(crate) struct PreparedSg8 {
    pub packed: MxArray,
    pub sums: MxArray,
}

/// Pre-quantized per-64 symmetric INT8 activation for Tiled64 NAX prefill
/// (`kquant_prefill_int8_nax.metal`). Quantize once per shared input `x` and
/// reuse across sibling projections (MLP gate+up, attention q+kv, GDN qkv+z).
pub(crate) struct PreparedInt8Prefill {
    pub xq: MxArray,
    pub x_sa: MxArray,
    pub x_ysum: MxArray,
    pub orig_shape: Vec<i64>,
}

impl PreparedInt8Prefill {
    /// Quantize `x` (`bfloat16 [..., M, K]`, `M >= 65`, `K % 256 == 0`) on
    /// Metal NAX. Returns `Ok(None)` when off-contract or unsupported.
    pub(crate) fn try_new(x: &MxArray) -> Result<Option<Self>> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = x;
            Ok(None)
        }
        #[cfg(target_os = "macos")]
        {
            use crate::array::DType;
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
                    x.handle.0,
                    &mut out_xq,
                    &mut out_sa,
                    &mut out_ysum,
                )
            };
            match status {
                1 => Ok(Some(Self {
                    xq: MxArray::from_handle(out_xq, "kquant_quantize_prefill_int8:xq")?,
                    x_sa: MxArray::from_handle(out_sa, "kquant_quantize_prefill_int8:x_sa")?,
                    x_ysum: MxArray::from_handle(out_ysum, "kquant_quantize_prefill_int8:x_ysum")?,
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

// `forward_lanes` routes taken on this thread: (lane tier calls, per-lane
// fallbacks).
#[cfg(test)]
thread_local! {
    pub(crate) static LANE_ROUTES: std::cell::Cell<(u64, u64)> =
        const { std::cell::Cell::new((0, 0)) };
}

fn count_lane_route(tier: bool) {
    #[cfg(test)]
    LANE_ROUTES.with(|c| {
        let (t, p) = c.get();
        c.set(if tier { (t + 1, p) } else { (t, p + 1) });
    });
    #[cfg(not(test))]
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

/// What the store of a Tiled64 K-quant GEMM applies to its operand `aux`
/// (shaped as the output), as `mlx_kquant.h` `StoreEpilogue`: `aux + y`, or
/// `sigmoid(aux) * aux * y` with the gate as `aux`. Both give the bits of
/// the separate ops they replace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StoreEpilogue {
    Residual = 1,
    Swiglu = 2,
}

/// The residual a mixer output projection adds; the result then holds the
/// whole hidden state.
#[derive(Clone, Copy)]
pub(crate) enum MixerResidual<'a> {
    /// Added in the projection's GEMM store where its shape takes the
    /// epilogue GEMM, else after it (the dense prefill).
    Store(&'a MxArray),
    /// Added in the store of the projection's planes `_r` kernel at a
    /// DFlash2 verify's rows, else after the projection.
    Verify(&'a MxArray),
}

// Planes GEMM calls on this thread; the DFlash2 lane trace counts them per
// verify.
thread_local! {
    static PLANES_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(crate) fn planes_calls() -> u64 {
    PLANES_CALLS.with(std::cell::Cell::get)
}

// Test switch: the verify forms leave the planes and run the plain quantized ops.
#[cfg(test)]
thread_local! {
    pub(crate) static PLANES_ROUTE_OFF: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

fn planes_route_off() -> bool {
    #[cfg(test)]
    {
        PLANES_ROUTE_OFF.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The lanes of one DFlash2 verify wave, `[lanes, 8, K]` bf16, as the rows
/// of one planes call: 2 lanes = 16 rows, 4 lanes = 32 rows, 3 lanes = 32
/// rows with one zero block of 8 rows after the lanes. Each lane's rows are
/// the bits of its own 8-row call.
#[derive(Clone, Copy)]
pub(crate) struct WaveRows {
    lanes: i64,
    rows: i64,
}

impl WaveRows {
    /// `x` `[lanes, 8, K]` bf16 of 2-4 lanes; `None` otherwise.
    pub(crate) fn of(x: &MxArray) -> Result<Option<Self>> {
        if x.ndim()? != 3 || x.dtype()? != crate::array::DType::BFloat16 {
            return Ok(None);
        }
        let lanes = x.shape_at(0)?;
        let ok = x.shape_at(1)? == i64::from(crate::utils::gguf_planes::TILE_ROWS)
            && (2..=4).contains(&lanes);
        Ok(ok.then(|| Self::of_lanes(lanes)))
    }

    /// The call of `lanes` lanes (2-4).
    pub(crate) fn of_lanes(lanes: i64) -> Self {
        let tile = i64::from(crate::utils::gguf_planes::TILE_ROWS);
        Self {
            lanes,
            rows: if lanes == 3 { 4 * tile } else { lanes * tile },
        }
    }

    pub(crate) fn rows(&self) -> i64 {
        self.rows
    }

    /// `a` `[lanes, 8, C]` as the call's `[rows, C]` operand.
    pub(crate) fn stack(&self, a: &MxArray) -> Result<MxArray> {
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
    pub(crate) fn unstack(&self, y: &MxArray) -> Result<MxArray> {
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

/// A linear projection that can be either standard or quantized.
///
/// Shared between attention, GatedDeltaNet, and SparseMoeBlock.
pub enum LinearProj {
    Standard(Linear),
    Quantized(QuantizedLinear),
}

impl LinearProj {
    pub(crate) fn supports_prepared_sg8(&self) -> bool {
        matches!(self, Self::Quantized(q) if q.supports_prepared_sg8())
    }

    pub(crate) fn supports_int8_prefill(&self) -> bool {
        matches!(self, Self::Quantized(q) if q.supports_int8_prefill())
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

    pub(crate) fn forward_prepared_sg8(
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
    pub(crate) fn forward_mixer_output(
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
            LinearProj::Standard(_) => Ok(false),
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

    pub(crate) fn forward_logits(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Self::Quantized(q) => {
                if let Some(logits) = q.try_head_f32(x)? {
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
        }
    }

    /// Logits projection that avoids casting an FP32 affine quantized_matmul
    /// output down to BF16 when the caller immediately consumes FP32 logits
    /// (e.g., for softcap / argmax). On Metal NAX, standard BF16 LM heads with
    /// `6 <= M <= 32`, `K % 32 == 0`, and `V >= 256` also route directly to
    /// Float32 via `mlx_hy4_bf16_lm_head`.
    pub(crate) fn forward_logits_keep_f32(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Self::Quantized(q) => {
                if let Some(logits) = q.try_head_f32(x)? {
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
        }
    }

    /// Batched multi-lane LM-head logits projection for `[lanes, rows, K]`:
    /// quantized heads take the 16/32-row lane tier (`forward_lanes`), while
    /// standard BF16 heads take one batched Metal `mlx_hy4_bf16_lm_head` NAX
    /// dispatch when eligible, casting back to BFloat16 for BF16 inputs to
    /// preserve exact BF16 tie-breaking parity with `Linear::forward`.
    pub(crate) fn forward_logits_lanes(&self, x: &MxArray) -> Result<MxArray> {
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
        }
    }

    /// Compact exact symmetric GGUF Q8_0 (`bits=8, group_size=32`, native Float16 `scales`,
    /// `biases == -128 * scales`) by dropping `biases` completely and keeping native Float16
    /// `scales` (4x smaller sidecar DRAM & resident RAM!). Falls back to
    /// [`QuantizedLinear::promote_affine_sidecars_to_f32`] for any non-symmetric affine projection.
    pub(crate) fn try_compact_symmetric_q8_or_promote_f32(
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
            LinearProj::Quantized(_) => Err(Error::from_reason(format!(
                "Cannot set weight on quantized {}",
                name
            ))),
        }
    }

    pub fn set_bias(&mut self, b: Option<&MxArray>, name: &str) -> Result<()> {
        match self {
            LinearProj::Standard(l) => l.set_bias(b),
            LinearProj::Quantized(_) => Err(Error::from_reason(format!(
                "Cannot set bias on quantized {}",
                name
            ))),
        }
    }

    pub fn set_quantized(&mut self, ql: QuantizedLinear) {
        *self = LinearProj::Quantized(ql);
    }

    pub fn get_weight(&self) -> MxArray {
        match self {
            LinearProj::Standard(l) => l.get_weight(),
            LinearProj::Quantized(ql) => ql.get_weight().clone(),
        }
    }

    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        match self {
            LinearProj::Standard(l) => l.ensure_cuda_device(),
            LinearProj::Quantized(ql) => ql.ensure_cuda_device(),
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
        }
    }

    /// Whether this projection holds a quantized backend.
    ///
    /// Used by the dense/bf16-only `save_model_sync` MTP path to refuse
    /// emitting a quantized projection's stale dense `weight` as if it were
    /// a valid bf16 tensor (see `Qwen3_5MTPModule::has_quantized_weights`).
    pub fn is_quantized(&self) -> bool {
        matches!(self, LinearProj::Quantized(_))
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

    /// Row-slice view of a quantized projection — see
    /// [`QuantizedLinear::slice_rows`]. `Err` on a dense projection (dense
    /// callers have their own slicing) or a non-plain quantized projection.
    pub fn slice_rows(&self, start: i64, end: i64) -> Result<LinearProj> {
        match self {
            LinearProj::Quantized(ql) => Ok(LinearProj::Quantized(ql.slice_rows(start, end)?)),
            LinearProj::Standard(_) => Err(Error::from_reason(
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
            LinearProj::Standard(_) => None,
        }
    }

    /// Re-attach a calibration-tap config key — see
    /// [`QuantizedLinear::with_amax_key`]. No-op on a dense projection.
    pub(crate) fn with_amax_key(self, amax_key: Option<String>) -> Self {
        match self {
            LinearProj::Quantized(ql) => LinearProj::Quantized(ql.with_amax_key(amax_key)),
            LinearProj::Standard(_) => self,
        }
    }

    /// Packed weight row count (output features) of the underlying linear.
    pub(crate) fn packed_out_features(&self) -> Result<i64> {
        match self {
            LinearProj::Standard(l) => Ok(l.get_weight().shape()?[0]),
            LinearProj::Quantized(ql) => Ok(ql.get_weight().shape()?[0]),
        }
    }

    pub(crate) fn has_q_gate_block_layout(&self) -> bool {
        matches!(self, LinearProj::Quantized(ql) if ql.has_q_gate_block_layout())
    }

    /// Zero-pad the rows to whole 64-row tiles and tile — see
    /// [`QuantizedLinear::tile_kquant_layout_padded`]. `Ok(false)` on a dense
    /// projection or when the quantized one is not eligible.
    pub(crate) fn tile_kquant_layout_padded(&mut self) -> Result<bool> {
        match self {
            LinearProj::Quantized(ql) => ql.tile_kquant_layout_padded(),
            LinearProj::Standard(_) => Ok(false),
        }
    }

    /// The per-tensor FP8 activation scale threaded onto the quantized backend
    /// at load time (`None` for a dense projection). Test-only read-back seam
    /// used to prove the loaders thread `PerLayerQuant::input_amax` onto the
    /// built `QuantizedLinear`.
    #[cfg(test)]
    pub(crate) fn input_amax(&self) -> Option<f32> {
        match self {
            LinearProj::Standard(_) => None,
            LinearProj::Quantized(ql) => ql.input_amax(),
        }
    }

    pub(crate) fn has_hadamard(&self) -> bool {
        matches!(self, LinearProj::Quantized(ql) if ql.has_hadamard())
    }

    pub(crate) fn as_quantized(&self) -> Option<&QuantizedLinear> {
        match self {
            LinearProj::Quantized(ql) => Some(ql),
            LinearProj::Standard(_) => None,
        }
    }

    /// See [`QuantizedLinear::attach_planes`]; a dense projection takes none.
    pub(crate) fn attach_planes(
        &mut self,
        array: MxArray,
        tensor: crate::utils::gguf_planes::PlanesTensor,
    ) -> Result<()> {
        match self {
            LinearProj::Quantized(ql) => ql.attach_planes(array, tensor),
            LinearProj::Standard(_) => Err(Error::from_reason(format!(
                "planes {} cannot attach to a dense projection",
                tensor.key
            ))),
        }
    }

    pub(crate) fn planes(&self) -> Option<&AttachedPlanes> {
        match self {
            LinearProj::Quantized(ql) => ql.planes(),
            LinearProj::Standard(_) => None,
        }
    }

    pub(crate) fn detach_planes(&mut self) -> Option<Box<AttachedPlanes>> {
        match self {
            LinearProj::Quantized(ql) => ql.detach_planes(),
            LinearProj::Standard(_) => None,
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
    fn quantized_activated(
        x: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
        gate_up: &Option<Box<(QuantizedLinear, i64)>>,
    ) -> Result<MxArray> {
        if let Some(pair) = gate_up {
            let (merged, split) = &**pair;
            let combined = merged.forward(x)?;
            let last = combined.ndim()? as usize - 1;
            let gu = combined.split_sections(&[*split], last as i32)?;
            return Activations::swiglu_compiled(&gu[0], &gu[1]);
        }
        if let Some(pair) = cuda_kquant_multi_ql(x, &[gate_proj, up_proj])? {
            return Activations::swiglu_compiled(&pair[0], &pair[1]);
        }
        let gate = gate_proj.forward(x)?;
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
    pub(crate) fn forward_store_residual(
        &self,
        x: &MxArray,
        residual: &MxArray,
    ) -> Result<MxArray> {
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
    /// across `gate_proj` and `up_proj` (with fused `SWIGLU` store epilogue on
    /// `up_proj` when eligible). Returns `Ok(None)` when INT8 prefill does not
    /// apply to either projection.
    fn int8_prefill_activated(
        x: &MxArray,
        gate_proj: &QuantizedLinear,
        up_proj: &QuantizedLinear,
        gate_up: &Option<Box<(QuantizedLinear, i64)>>,
    ) -> Result<Option<MxArray>> {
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
            if let Some(activated) =
                up_proj.try_store_epilogue_int8_prefill(&pre, &gate, StoreEpilogue::Swiglu)?
            {
                return Ok(Some(activated));
            }
            let up = match up_proj.forward_int8_prefill(&pre)? {
                Some(u) => u,
                None => up_proj.forward(x)?,
            };
            return Activations::swiglu_compiled(&gate, &up).map(Some);
        }
        if let Some((merged, split)) = gate_up.as_deref()
            && let Some(combined) = merged.forward_int8_prefill(&pre)?
        {
            let last = combined.ndim()? as usize - 1;
            let gu = combined.split_sections(&[*split], last as i32)?;
            return Activations::swiglu_compiled(&gu[0], &gu[1]).map(Some);
        }
        let gate = match gate_proj.forward_int8_prefill(&pre)? {
            Some(g) => g,
            None => gate_proj.forward(x)?,
        };
        if let Some(activated) =
            up_proj.try_store_epilogue_int8_prefill(&pre, &gate, StoreEpilogue::Swiglu)?
        {
            return Ok(Some(activated));
        }
        if let Some(activated) = up_proj.try_store_epilogue(x, &gate, StoreEpilogue::Swiglu)? {
            return Ok(Some(activated));
        }
        let up = match up_proj.forward_int8_prefill(&pre)? {
            Some(u) => u,
            None => up_proj.forward(x)?,
        };
        Activations::swiglu_compiled(&gate, &up).map(Some)
    }

    /// `forward_store_residual` opting into per-32 INT8-activation NAX prefill
    /// when `int8_act` is `true` (`Activations::Auto`), sharing one activation
    /// quantization across `gate_proj` + `up_proj` and quantizing `activated`
    /// once for `down_proj` with fused `RESIDUAL` store epilogue.
    pub(crate) fn forward_store_residual_with_int8(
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
        let activated = match Self::int8_prefill_activated(x, gate_proj, up_proj, gate_up)? {
            Some(activated) => activated,
            None => match Self::swiglu_store(x, gate_proj, up_proj, gate_up)? {
                Some(activated) => activated,
                None => Self::quantized_activated(x, gate_proj, up_proj, gate_up)?,
            },
        };
        if down_proj.supports_int8_prefill()
            && let Some(pre_act) = PreparedInt8Prefill::try_new(&activated)?
        {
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

    /// `forward` opting into per-32 INT8-activation NAX prefill when `int8_act`
    /// is `true` (`Activations::Auto`).
    pub(crate) fn forward_with_int8(&self, x: &MxArray, int8_act: bool) -> Result<MxArray> {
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
        let activated = match Self::int8_prefill_activated(x, gate_proj, up_proj, gate_up)? {
            Some(activated) => activated,
            None => Self::quantized_activated(x, gate_proj, up_proj, gate_up)?,
        };
        if down_proj.supports_int8_prefill()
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
    fn planes_activated_rows(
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
            let combined = merged.forward_lanes(x)?;
            let last = combined.ndim()? as i32 - 1;
            let gu = combined.split_sections(&[*split], last)?;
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
    pub(crate) fn forward_verify(&self, x: &MxArray, residual: &MxArray) -> Result<MxArray> {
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
                    let combined = merged.forward_lanes(x)?;
                    let last = combined.ndim()? as i32 - 1;
                    let gu = combined.split_sections(&[*split], last)?;
                    Activations::swiglu_compiled(&gu[0], &gu[1])?
                } else {
                    let gate = gate_proj.forward_lanes(x)?;
                    let up = up_proj.forward_lanes(x)?;
                    Activations::swiglu_compiled(&gate, &up)?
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

    #[cfg(test)]
    pub(crate) fn has_hadamard(&self) -> Option<(bool, bool, bool)> {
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
    pub(crate) fn attach_planes(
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
    pub(crate) fn planes(&self) -> Vec<&AttachedPlanes> {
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

    pub(crate) fn detach_planes(&mut self) -> Vec<AttachedPlanes> {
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

/// Validate and normalize a 2-D scalar outer scale tensor into `[1]` F32.
pub fn normalize_scalar_outer_scale(scale: &MxArray, context: &str) -> Result<MxArray> {
    let (shape, vals) =
        transform_outer_scale_values(scale, Nvfp4ScaleSidecarKind::Direct, context)?;
    if vals.len() != 1 {
        return Err(Error::from_reason(format!(
            "Expected scalar 2-D outer scale on '{context}', got shape {shape:?}"
        )));
    }
    MxArray::from_float32(&[vals[0]], &[1])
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

/// Resolve an optional 2-D NVFP4 outer scale (`.scale`, `.weight_scale_2`,
/// `.global_scale / 2688.0`, or `1.0 / .weight_global_scale`) into normalized `[1]` F32.
pub fn resolve_nvfp4_outer_scale_2d(
    params: &HashMap<String, MxArray>,
    prefix: &str,
) -> Result<Option<MxArray>> {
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
    Ok(Some(MxArray::from_float32(&[vals[0]], &[1])?))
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
        && let Some(outer) = resolve_nvfp4_outer_scale_2d(params, key_prefix)?
    {
        ql = ql.with_outer_scale(outer);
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
    let Some(mut ql) = try_build_kquant_quantized_linear(params, key_prefix, mode, layout, family)?
    else {
        return Ok(None);
    };
    match layout {
        KQuantLayout::Tiled64 => {
            ql.eval_packed_arrays("kquant t64 load")?;
            tiled.push(key_prefix.to_string());
        }
        KQuantLayout::RowMajor => {
            if crate::models::quant_dispatch::kquant_mode_tiled_enabled(mode)
                && !(preserve_host_backed
                    && crate::accelerator::host_has_cuda()
                    && ql.has_settled_cuda_host_storage())
                && ql.tile_kquant_layout()?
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
/// loader's `params` (see [`try_build_kquant_quantized_linear_tiled`]); the
/// installed projections own the evaluated Tiled64 arrays (a permuted copy,
/// or the checkpoint's own `t64` arrays materialized). Call it only after the layer's dense-fallback
/// lookups are done, so a packed group whose peer is dense still fails loud
/// through `params.get` instead of silently skipping. Clears `tiled`.
pub fn release_tiled_kquant_sources(
    params: &mut HashMap<String, MxArray>,
    tiled: &mut Vec<String>,
) {
    let released = !tiled.is_empty();
    for prefix in tiled.drain(..) {
        for suffix in ["weight", "scales", "biases"] {
            params.remove(&format!("{prefix}.{suffix}"));
        }
    }
    if released {
        crate::array::memory::free_released_sources();
    }
}

#[cfg(test)]
mod release_sources_tests {
    use super::*;
    use crate::array::memory::{FreeReleasedSources, TEST_CLEAR_CACHE_CALLS};

    fn release_one(params: &mut HashMap<String, MxArray>, prefix: &str) -> u32 {
        for suffix in ["weight", "scales", "biases"] {
            params.insert(
                format!("{prefix}.{suffix}"),
                MxArray::from_float32(&[1.0], &[1]).unwrap(),
            );
        }
        let before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
        release_tiled_kquant_sources(params, &mut vec![prefix.to_string()]);
        assert!(params.is_empty(), "{prefix}: sources not released");
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get) - before
    }

    #[test]
    fn released_sources_leave_the_cache_only_under_the_guard() {
        let mut params = HashMap::new();
        assert_eq!(
            release_one(&mut params, "dir"),
            0,
            "lazy-map release cleared the cache"
        );
        {
            let _free = FreeReleasedSources::enable(true);
            assert_eq!(
                release_one(&mut params, "preload"),
                1,
                "preload release kept the cache"
            );
            let before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
            release_tiled_kquant_sources(&mut params, &mut Vec::new());
            assert_eq!(TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get), before);
            {
                let _off = FreeReleasedSources::enable(false);
                assert_eq!(release_one(&mut params, "nested-off"), 0);
            }
            assert_eq!(
                release_one(&mut params, "restored"),
                1,
                "inner guard did not restore"
            );
        }
        assert_eq!(
            release_one(&mut params, "after"),
            0,
            "guard leaked past its scope"
        );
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

    #[cfg(test)]
    fn nbytes(&self) -> u64 {
        self.as_array().nbytes() as u64
    }
}

/// CUDA-only lazily cached NVFP4 pre-swizzled 128x4 scales and BF16 `outer_scale` /
/// `bias` views, boxed behind an `Option` on `QuantizedLinear` (8-byte inline
/// footprint, zero heap allocation off CUDA or for non-NVFP4 modes).
struct Nvfp4CudaCache {
    swizzled_scales: std::sync::OnceLock<Option<MxArray>>,
    outer_scale_bf16: std::sync::OnceLock<Option<MxArray>>,
    bias_bf16: std::sync::OnceLock<Option<MxArray>>,
}

impl Nvfp4CudaCache {
    fn new() -> Self {
        Self {
            swizzled_scales: std::sync::OnceLock::new(),
            outer_scale_bf16: std::sync::OnceLock::new(),
            bias_bf16: std::sync::OnceLock::new(),
        }
    }
}

pub struct QuantizedLinear {
    weight: MxArray, // Packed uint32 quantized weights [out, in_packed]
    scales: MxArray, // Quantization scales
    decode_sidecars: Option<Box<(MxArray, Option<MxArray>)>>,
    capture_input: Option<Box<(std::path::PathBuf, std::sync::OnceLock<()>)>>,
    biases: Option<MxArray>, // Affine biases or native K/IQ floating sidecars
    bias: Option<MxArray>,   // Linear bias (additive)
    outer_scale: Option<MxArray>, // Optional scalar [1] F32 multiplicative outer scale (e.g. NVFP4)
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
    // CUDA-only transient dense weights for K-quant prefill and DFlash2 verify
    // batches. `None` (zero allocation, 8-byte niche-optimized inline footprint
    // across all OSes) on Metal/CPU; single-row AR decode or turn cleanup
    // releases retained weights for packed QMV.
    cuda_dense_prefill:
        Option<Box<std::sync::Mutex<Option<crate::accelerator::RetainedDenseWeight>>>>,
    // Splash weight planes of the same rows (`attach_planes`). Every change of
    // the packed arrays drops them: stale planes would compute another layer.
    planes: Option<Box<AttachedPlanes>>,
    // Exact symmetric Q8_0 (`mode == "affine", bits == 8, group_size == 32`, native Float16
    // `scales`, `biases` dropped because `biases == -128 * scales` was verified bit-exact at load).
    symmetric_q8: bool,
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
    // `affine_bf16_matmul_few`), so NAX prefill (`M >= 9 && M <= 2048`) runs
    // `mlx_inkling2_q8_sym_matmul_bf16` directly on BF16 I/O with exact Float16
    // scales and zero `AsType(BF16->F32->BF16)` casts.
    q8_scales_f16: Option<MxArray>,
    // CUDA-only lazily populated NVFP4 pre-swizzled 128x4 scales and BF16
    // `outer_scale`/`bias` cache (`None` off CUDA or for non-NVFP4 modes).
    nvfp4_cuda_cache: Option<Box<Nvfp4CudaCache>>,
}

/// One projection's planes and the planned tensor they were written for.
pub(crate) struct AttachedPlanes {
    pub array: MxArray,
    pub tensor: crate::utils::gguf_planes::PlanesTensor,
}

impl AttachedPlanes {
    /// `x` `[rows, k]` bf16 times these planes at the plan's splits and walk:
    /// `epilogue` 0 plain, 1 plus `aux` `[rows, n]`, 2 swiglu of the gate
    /// `aux` and this up projection; a merged `_gate_up` tensor gives the
    /// swiglu of its two halves.
    fn matmul(&self, x: &MxArray, aux: Option<&MxArray>, epilogue: u32) -> Result<MxArray> {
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
        PLANES_CALLS.with(|calls| calls.set(calls.get() + 1));
        MxArray::from_handle(handle, "gguf planes matmul")
    }
}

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
#[cfg(test)]
pub(crate) static SYM8_QMV_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
#[cfg(test)]
pub(crate) static SYM8_GEMM_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
#[cfg(test)]
pub(crate) static METAL_SYM_Q8_PREFILL_CALLS: std::sync::atomic::AtomicU64 =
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
fn cuda_nvfp4_prefill_mode() -> crate::kernels::hy4::Nvfp4PrefillMode {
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
        let nvfp4_cuda_cache = Self::new_nvfp4_cuda_cache_slot(&mode);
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
            cuda_dense_prefill: Self::new_cuda_dense_prefill_slot(),
            planes: None,
            symmetric_q8: false,
            preserve_promoted_dtype: false,
            q8_symmetric_128: false,
            q8_scales_f16: None,
            nvfp4_cuda_cache,
        }
    }

    /// Attach a scalar `[1]` F32 multiplicative outer scale applied to the
    /// matmul output BEFORE any additive linear bias.
    pub fn with_outer_scale(mut self, outer_scale: MxArray) -> Self {
        self.planes = None;
        self.q8_scales_f16 = None;
        self.outer_scale = Some(outer_scale);
        self.nvfp4_cuda_cache = Self::new_nvfp4_cuda_cache_slot(&self.mode);
        self
    }

    /// Optional scalar `[1]` F32 multiplicative outer scale.
    pub fn outer_scale(&self) -> Option<&MxArray> {
        self.outer_scale.as_ref()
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
            || self.outer_scale.is_some()
            || self.decode_sidecars.is_some()
            || self.output_layout != QuantizedOutputLayout::Native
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
            || self.outer_scale.is_some()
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
        self.tile_kquant_layout_impl(false, true)
    }

    /// [`tile_kquant_layout`](Self::tile_kquant_layout) without the affine
    /// shape rule: every tileable shape tiles. For a caller that gates the
    /// layout on its own measurements (the DFlash2 draft).
    pub fn tile_kquant_layout_any_shape(&mut self) -> Result<bool> {
        self.tile_kquant_layout_impl(false, false)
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
        self.tile_kquant_layout_impl(true, false)
    }

    fn tile_kquant_layout_impl(&mut self, pad_rows: bool, affine_shape_rule: bool) -> Result<bool> {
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
            || self.outer_scale.is_some()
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
        self.nvfp4_cuda_cache = None;
        Ok(true)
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
        pending.extend(self.outer_scale.as_ref());
        pending.extend(self.q8_scales_f16.as_ref());
        MxArray::eval_arrays_with_context(&pending, context)
    }

    /// Whether any backing tensor of this projection is already settled in
    /// CUDA host-backed memory (`device < 0`), without evaluating lazy arrays.
    pub(crate) fn has_settled_cuda_host_storage(&self) -> bool {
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
            || self
                .outer_scale
                .as_ref()
                .is_some_and(MxArray::is_settled_cuda_host)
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
        // CUDA Sym8 row-merge branch (gate+up -> gate_up, k+v -> kv_proj).
        // Gated on `cuda_sym8_available()` so macOS Metal and pre-Ampere CUDA behavior is untouched.
        if crate::accelerator::cuda_sym8_available()
            && let (Some(s_w1), Some(s_w2)) = (&self.s_w, &other.s_w)
        {
            if self.preserve_promoted_dtype != other.preserve_promoted_dtype
                || self.mode != SYM8_MODE
                || other.mode != SYM8_MODE
                || self.bits != other.bits
                || self.group_size != other.group_size
                || self.output_layout != QuantizedOutputLayout::Native
                || other.output_layout != QuantizedOutputLayout::Native
                || self.input_amax.is_some()
                || other.input_amax.is_some()
                || self.fp8_dequant_weight.is_some()
                || other.fp8_dequant_weight.is_some()
                || self.biases.is_some()
                || other.biases.is_some()
                || self.decode_sidecars.is_some()
                || other.decode_sidecars.is_some()
                || self.outer_scale.is_some()
                || other.outer_scale.is_some()
                || self.capture_input.is_some()
                || other.capture_input.is_some()
                || self.amax_keys.as_ref().is_some_and(|k| k.1.is_some())
                || other.amax_keys.as_ref().is_some_and(|k| k.1.is_some())
                || !self.sym8_hadamard_compatible_with(other)?
            {
                return Ok(None);
            }
            let (w1, w2) = (self.weight.shape()?, other.weight.shape()?);
            let (s1, s2) = (s_w1.shape()?, s_w2.shape()?);
            if w1.len() != 2
                || w2.len() != 2
                || w1[1] != w2[1]
                || s1.len() != 1
                || s2.len() != 1
                || s1[0] != w1[0]
                || s2[0] != w2[0]
            {
                return Ok(None);
            }
            if self.weight.dtype()? != crate::array::DType::Int8
                || other.weight.dtype()? != crate::array::DType::Int8
                || s_w1.dtype()? != crate::array::DType::Float32
                || s_w2.dtype()? != crate::array::DType::Float32
                || match (&self.bias, &other.bias) {
                    (Some(a), Some(b)) => {
                        a.dtype()? != b.dtype()?
                            || a.shape()?.as_ref() != [w1[0]]
                            || b.shape()?.as_ref() != [w2[0]]
                    }
                    (None, None) => false,
                    _ => true,
                }
            {
                return Ok(None);
            }
            let weight = MxArray::concatenate(&self.weight, &other.weight, 0)?;
            let s_w = MxArray::concatenate(s_w1, s_w2, 0)?;
            let bias = match (&self.bias, &other.bias) {
                (Some(a), Some(b)) => Some(MxArray::concatenate(a, b, 0)?),
                (None, None) => None,
                _ => return Ok(None),
            };
            let mut to_eval = vec![&weight, &s_w];
            if let Some(b) = bias.as_ref() {
                to_eval.push(b);
            }
            MxArray::eval_arrays(&to_eval)?;
            let a_key = self.amax_keys.as_ref().map(|k| k.0.clone());
            let b_key = other.amax_keys.as_ref().map(|k| k.0.clone());
            let amax_keys = match (a_key, b_key) {
                (Some(a), Some(b)) if a != b => Some(Box::new((a, Some(b)))),
                (a, b) => a.or(b).map(|k| Box::new((k, None))),
            };
            return Ok(Some(QuantizedLinear {
                weight,
                scales: s_w.clone(),
                decode_sidecars: None,
                capture_input: None,
                biases: None,
                bias,
                outer_scale: None,
                group_size: self.group_size,
                bits: self.bits,
                mode: self.mode.clone(),
                fp8_dequant_weight: None,
                s_w: Some(s_w),
                input_amax: None,
                amax_keys,
                output_layout: QuantizedOutputLayout::Native,
                hadamard: self.hadamard.clone(),
                cuda_dense_prefill: Self::new_cuda_dense_prefill_slot(),
                planes: None,
                symmetric_q8: false,
                preserve_promoted_dtype: self.preserve_promoted_dtype,
                q8_symmetric_128: false,
                q8_scales_f16: None,
                nvfp4_cuda_cache: None,
            }));
        }
        if self.symmetric_q8 != other.symmetric_q8
            || self.preserve_promoted_dtype != other.preserve_promoted_dtype
            || self.mode != other.mode
            || self.bits != other.bits
            || self.group_size != other.group_size
            || self.output_layout != QuantizedOutputLayout::Native
            || other.output_layout != QuantizedOutputLayout::Native
            || self.input_amax != other.input_amax
            || self.outer_scale.is_some()
            || other.outer_scale.is_some()
            || self.fp8_dequant_weight.is_some()
            || other.fp8_dequant_weight.is_some()
            || self.s_w.is_some()
            || other.s_w.is_some()
            || self.hadamard.is_some()
            || other.hadamard.is_some()
            || self.decode_sidecars.is_some()
            || other.decode_sidecars.is_some()
            || self.capture_input.is_some()
            || other.capture_input.is_some()
            // An already-merged projection carries a peer key a second merge
            // cannot represent; refuse rather than silently drop it.
            || self.amax_keys.as_ref().is_some_and(|k| k.1.is_some())
            || other.amax_keys.as_ref().is_some_and(|k| k.1.is_some())
        {
            return Ok(None);
        }
        let (w1, w2) = (self.weight.shape()?, other.weight.shape()?);
        if w1.len() != 2 || w2.len() != 2 || w1[1] != w2[1] {
            return Ok(None);
        }
        // Sidecar dtypes must match exactly: a merged matmul sees one scales/
        // biases dtype, and a silent concatenate-promotion would change the
        // dequant arithmetic on half the rows.
        if self.weight.dtype()? != other.weight.dtype()?
            || self.scales.dtype()? != other.scales.dtype()?
            || match (&self.biases, &other.biases) {
                (Some(a), Some(b)) => a.dtype()? != b.dtype()?,
                (None, None) => false,
                _ => true,
            }
            || match (&self.bias, &other.bias) {
                (Some(a), Some(b)) => a.dtype()? != b.dtype()?,
                (None, None) => false,
                _ => true,
            }
        {
            return Ok(None);
        }
        let weight = MxArray::concatenate(&self.weight, &other.weight, 0)?;
        let scales = MxArray::concatenate(&self.scales, &other.scales, 0)?;
        let biases = match (&self.biases, &other.biases) {
            (Some(a), Some(b)) => Some(MxArray::concatenate(a, b, 0)?),
            (None, None) => None,
            _ => return Ok(None),
        };
        let bias = match (&self.bias, &other.bias) {
            (Some(a), Some(b)) => Some(MxArray::concatenate(a, b, 0)?),
            (None, None) => None,
            _ => return Ok(None),
        };
        let q8_symmetric_128 = self.q8_symmetric_128 && other.q8_symmetric_128;
        let q8_scales_f16 = if q8_symmetric_128 {
            match (&self.q8_scales_f16, &other.q8_scales_f16) {
                (Some(a), Some(b)) => {
                    let combined = MxArray::concatenate(a, b, 0)?;
                    combined.eval();
                    Some(combined)
                }
                _ => None,
            }
        } else {
            None
        };
        weight.eval();
        scales.eval();
        if let Some(b) = &biases {
            b.eval();
        }
        if let Some(b) = &bias {
            b.eval();
        }
        // Carry both sources' calibration keys (deduplicated) so a merged
        // mxfp8 site still records under each per-layer config key.
        let a_key = self.amax_keys.as_ref().map(|k| k.0.clone());
        let b_key = other.amax_keys.as_ref().map(|k| k.0.clone());
        let amax_keys = match (a_key, b_key) {
            (Some(a), Some(b)) if a != b => Some(Box::new((a, Some(b)))),
            (a, b) => a.or(b).map(|k| Box::new((k, None))),
        };
        Ok(Some(QuantizedLinear {
            weight,
            scales,
            decode_sidecars: None,
            capture_input: None,
            biases,
            bias,
            outer_scale: None,
            group_size: self.group_size,
            bits: self.bits,
            mode: self.mode.clone(),
            fp8_dequant_weight: None,
            s_w: None,
            input_amax: self.input_amax,
            amax_keys,
            output_layout: QuantizedOutputLayout::Native,
            hadamard: None,
            cuda_dense_prefill: Self::new_cuda_dense_prefill_slot(),
            planes: None,
            symmetric_q8: self.symmetric_q8,
            preserve_promoted_dtype: self.preserve_promoted_dtype,
            q8_symmetric_128,
            q8_scales_f16,
            nvfp4_cuda_cache: Self::new_nvfp4_cuda_cache_slot(&self.mode),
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
                cuda_dense_prefill: Self::new_cuda_dense_prefill_slot(),
                planes: None,
                symmetric_q8: false,
                preserve_promoted_dtype: self.preserve_promoted_dtype,
                q8_symmetric_128: false,
                q8_scales_f16: None,
                nvfp4_cuda_cache: None,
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
        Ok(QuantizedLinear {
            weight: self.weight.slice_axis(0, start, end)?,
            scales: self.scales.slice_axis(0, start, end)?,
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
            outer_scale: self.outer_scale.clone(),
            group_size: self.group_size,
            bits: self.bits,
            mode: self.mode.clone(),
            fp8_dequant_weight: None,
            s_w: None,
            input_amax: self.input_amax,
            amax_keys: None,
            output_layout: QuantizedOutputLayout::Native,
            hadamard: None,
            cuda_dense_prefill: Self::new_cuda_dense_prefill_slot(),
            planes: None,
            symmetric_q8: self.symmetric_q8,
            preserve_promoted_dtype: self.preserve_promoted_dtype,
            q8_symmetric_128: self.q8_symmetric_128,
            q8_scales_f16: self
                .q8_scales_f16
                .as_ref()
                .map(|s| s.slice_axis(0, start, end))
                .transpose()?,
            nvfp4_cuda_cache: Self::new_nvfp4_cuda_cache_slot(&self.mode),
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
            cuda_dense_prefill: Self::new_cuda_dense_prefill_slot(),
            planes: None,
            symmetric_q8: false,
            preserve_promoted_dtype: false,
            q8_symmetric_128: false,
            q8_scales_f16: None,
            nvfp4_cuda_cache: None,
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

    #[cfg(test)]
    pub(crate) fn has_q8_scales_f16(&self) -> bool {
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

    pub(crate) fn with_hadamard(mut self, transform: Option<HadamardTransform>) -> Result<Self> {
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
        Ok(self)
    }

    pub(crate) fn has_hadamard(&self) -> bool {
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
    pub(crate) fn with_sym8_hadamard(mut self, transform: HadamardTransform) -> Result<Self> {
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
            cuda_dense_prefill: Self::new_cuda_dense_prefill_slot(),
            planes: None,
            symmetric_q8: false,
            preserve_promoted_dtype: false,
            q8_symmetric_128: false,
            q8_scales_f16: None,
            nvfp4_cuda_cache: None,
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
    pub(crate) fn finalize_packed_q_gate_block(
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
        let Some(quant_biases) = self.biases.as_ref() else {
            return Ok(false);
        };
        let quant_biases_shape = quant_biases.shape()?.to_vec();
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
            || quant_biases_shape.len() != 2
            || weight_shape[0] != expected_rows
            || scales_shape[0] != expected_rows
            || quant_biases_shape[0] != expected_rows
            || !additive_bias_compatible
        {
            return Ok(false);
        }

        let permutation = q_gate_block_permutation(num_heads, head_dim, expected_rows)?;
        let indices = MxArray::from_int32(&permutation, &[expected_rows])?;
        let weight = self.weight.take(&indices, 0)?;
        let scales = self.scales.take(&indices, 0)?;
        let quant_biases = quant_biases.take(&indices, 0)?;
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

        let mut arrays = vec![&weight, &scales, &quant_biases];
        if let Some(bias) = bias.as_ref() {
            arrays.push(bias);
        }
        if let Some(s16) = q8_scales_f16.as_ref() {
            arrays.push(s16);
        }
        MxArray::eval_arrays(&arrays)?;

        self.weight = weight;
        self.scales = scales;
        self.biases = Some(quant_biases);
        self.bias = bias;
        self.q8_scales_f16 = q8_scales_f16;
        self.output_layout = QuantizedOutputLayout::QGateBlock;
        self.planes = None;
        Ok(true)
    }

    pub(crate) fn has_q_gate_block_layout(&self) -> bool {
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
            #[cfg(test)]
            SYM8_QMV_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            int8_gemm::int8_w8a16_qmv_nk(&x2d, &self.weight, s_w)?
        } else {
            #[cfg(test)]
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

    /// Whether `rows` bfloat16 rows of `k` inputs take the store-epilogue
    /// GEMM: [`forward`](Self::forward) would run the Tiled64 tensor-op GEMM
    /// of a mode that has the epilogue kernels.
    pub(crate) fn store_epilogue_route(&self, rows: i64, k: i64) -> Result<bool> {
        if !self.store_epilogue_plain() {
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
    pub(crate) fn try_store_epilogue(
        &self,
        x: &MxArray,
        aux: &MxArray,
        epilogue: StoreEpilogue,
    ) -> Result<Option<MxArray>> {
        if !self.store_epilogue_plain() {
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
    /// `{q4k, q5k, iq4xs, iq4nl}` with no `outer_scale`, Hadamard transform, or
    /// static FP8 activation quantizer. A physical `QGateBlock` row reorder
    /// remains valid.
    pub(crate) fn supports_int8_prefill(&self) -> bool {
        matches!(
            self.mode.as_str(),
            "q4k@t64" | "q5k@t64" | "iq4xs@t64" | "iq4nl@t64"
        ) && self.biases.is_some()
            && self.outer_scale.is_none()
            && self.hadamard.is_none()
            && self.input_amax.is_none()
            && self.fp8_dequant_weight.is_none()
            && self.s_w.is_none()
            && self.decode_sidecars.is_none()
    }

    /// Execute `x @ w.T` using pre-quantized INT8 activations `pre`, returning
    /// `Ok(None)` when off-contract or unsupported so the caller falls back to
    /// exact BF16.
    pub(crate) fn forward_int8_prefill(
        &self,
        pre: &PreparedInt8Prefill,
    ) -> Result<Option<MxArray>> {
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
    pub(crate) fn try_store_epilogue_int8_prefill(
        &self,
        pre: &PreparedInt8Prefill,
        aux: &MxArray,
        epilogue: StoreEpilogue,
    ) -> Result<Option<MxArray>> {
        if !self.supports_int8_prefill() || !self.store_epilogue_plain() {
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

    fn supports_prepared_sg8(&self) -> bool {
        self.mode == "q4k@t64"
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

    /// Metal NAX BF16-I/O prefill for exact symmetric Q8_0 (`mode == "affine"`,
    /// `bits == 8`, `group_size == 32`, `biases == -128 * scales`): runs
    /// `mlx_inkling2_q8_sym_matmul_bf16` (`inkling2_q8_sym_matmul_nax_bf16`,
    /// M-major `matmul2d(32, 32, 32)` on BF16 input × exact BF16 int8 codes with
    /// native FP16 scales in FP32 accumulation) directly on BF16 input/output
    /// for `9 <= M <= 2048`. Eliminates `AsType(BF16->F32->BF16)` and the
    /// non-NAX `split_k=2` fallback on narrow projections like `in_proj_ba`
    /// (`N=96`) while leaving `M=1` decode and `M=2..=8` verify
    /// (`mixed_projection_forward` / `affine_bf16_matmul_few`) untouched.
    #[cfg(target_os = "macos")]
    fn try_metal_sym_q8_bf16_prefill(&self, x: &MxArray) -> Result<Option<MxArray>> {
        use crate::array::DType;
        if crate::accelerator::cuda_ops_available()
            || self.mode != DEFAULT_QUANT_MODE
            || self.bits != 8
            || self.group_size != 32
            || !(self.q8_symmetric_128 || self.symmetric_q8)
            || self.bias.is_some()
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
        let rows = x.size()? as i64 / k;
        if !(9..=2048).contains(&rows) {
            return Ok(None);
        }
        if !unsafe { sys::mlx_metal_is_available() && sys::mlx_metal_is_nax_available() } {
            return Ok(None);
        }
        let x_2d = if shape.len() == 2 {
            x.clone()
        } else {
            x.reshape(&[rows, k])?
        };
        let raw = unsafe {
            sys::mlx_inkling2_q8_sym_matmul_bf16(
                x_2d.handle.0,
                self.weight.handle.0,
                scales_f16.handle.0,
                false,
            )
        };
        if raw.is_null() {
            return Ok(None);
        }
        #[cfg(test)]
        METAL_SYM_Q8_PREFILL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let out_2d = MxArray::from_handle(raw, "metal_sym_q8_bf16_prefill")?;
        if shape.len() == 2 {
            Ok(Some(out_2d))
        } else {
            let out_n = self.weight.shape_at(0)?;
            Ok(Some(out_2d.reshape(&with_last(&shape, out_n))?))
        }
    }

    /// Forward pass using quantized_matmul (sym8 routes to the int8 W8A8
    /// kernels instead — `mlx_quantized_matmul` has no sym8 pack).
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_with_rounding(x, !self.preserve_promoted_dtype)
    }

    /// Like [`Self::forward`], but skips the trailing FP32->BF16 cast when an
    /// affine `quantized_matmul` already produced FP32 (for `lm_head` callers
    /// that consume FP32 logits directly).
    pub(crate) fn forward_keep_f32(&self, x: &MxArray) -> Result<MxArray> {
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
            if let Some(ref outer) = self.outer_scale {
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
                if (1..=16).contains(&rows)
                    && k >= 32
                    && k % 32 == 0
                    && let Some(out) = crate::kernels::linear::affine_bf16_matmul_few(
                        x,
                        &self.weight,
                        &self.scales,
                        self.biases.as_ref(),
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

        // Metal NAX symmetric Q8_0 prefill (`9 <= M <= 2048`): BF16 input/output
        // with native Float16 scales, avoiding `AsType(BF16->F32->BF16)` and the
        // non-NAX `split_k=2` fallback on narrow projections (`in_proj_ba`, N=96).
        #[cfg(target_os = "macos")]
        if round_affine_to_act && let Some(output) = self.try_metal_sym_q8_bf16_prefill(x)? {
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
            let k = x.shape_at(x.ndim()?.saturating_sub(1))?;
            let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
            if (1..=16).contains(&rows)
                && k >= 512
                && matches!(
                    crate::models::quant_dispatch::split_kquant_layout(&self.mode).0,
                    "q3k" | "q4k" | "q5k" | "q6k" | "iq4nl" | "iq4xs"
                )
                && self.bias.is_none()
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
                return Ok(out);
            }
            if rows >= 17
                && k >= 512
                && matches!(
                    crate::models::quant_dispatch::split_kquant_layout(&self.mode).0,
                    "q3k" | "q4k" | "q5k" | "q6k" | "iq4nl" | "iq4xs"
                )
                && self.bias.is_none()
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
                return Ok(out);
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
            if (1..=8).contains(&rows)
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

        // Native CUDA NVFP4 (`bits=4, group_size=16`, BF16 activations):
        // - M in 1..=16: packed warp kernel (`hy4::nvfp4_few`)
        // - M >= 17: Blackwell FP4xFP4 Tensor-Core GEMM (`hy4::nvfp4_prefill`
        //   with lazily cached pre-swizzled 128x4 scales) or exact BF16 TC
        //   fallback inside C++, honoring `MLX_HY4_NVFP4_PREFILL_MODE`.
        // Replaces MLX's `qmm_sm80` / `qmm_naive` fallback and avoids the 3-pass
        // FP32 cast when `outer_scale` is present on BF16 outputs.
        if crate::accelerator::cuda_ops_available()
            && self.mode == NVFP4_MODE
            && self.bits == NVFP4_BITS
            && self.group_size == NVFP4_GROUP_SIZE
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
                    let raw = if rows <= 16 {
                        crate::kernels::hy4::nvfp4_few(x, &self.weight, &self.scales)?
                    } else {
                        let prefill_mode = cuda_nvfp4_prefill_mode();
                        let n = self.weight.shape_at(0)?;
                        let swizzled =
                            self.nvfp4_swizzled_scales_for_prefill(rows, n, k, prefill_mode);
                        crate::kernels::hy4::nvfp4_prefill(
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
                            if let Some(ref outer) = self.outer_scale {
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

        let mode_owned;
        let mode_ptr = match intern_quant_mode(self.mode.as_str()) {
            Some(cstr) => cstr.as_ptr(),
            None => {
                mode_owned = CString::new(self.mode.as_str())
                    .map_err(|e| Error::from_reason(format!("Invalid mode string: {}", e)))?;
                mode_owned.as_ptr()
            }
        };

        let syn_biases = if self.biases.is_none() && self.symmetric_q8 {
            Some(
                self.scales
                    .mul_scalar(-128.0)?
                    .astype(self.scales.dtype()?)?,
            )
        } else {
            None
        };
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
        let promote_f16_for_outer_scale =
            self.outer_scale.is_some() && input_dtype == crate::array::DType::Float16;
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
                self.scales.handle.0,
                biases_ptr,
                true, // transpose
                self.group_size,
                self.bits,
                mode_ptr,
            )
        };
        let mut result = MxArray::from_handle(handle, "quantized_matmul")?;

        // Apply multiplicative outer scale in FP32 BEFORE additive linear bias.
        if let Some(ref outer) = self.outer_scale {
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

        // Add linear bias if present
        if let Some(ref b) = self.bias {
            result = result.add(b)?;
        }

        let target_out_dtype = if self.outer_scale.is_some() {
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
        if self.bias.is_some()
            || self.outer_scale.is_some()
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
        let mode = CString::new(self.mode.as_str())
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
        Ok(unsafe { sys::mlx_kquant_lane_tier_available(mode.as_ptr(), self.bits, n, k) })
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
        let mode = CString::new(self.mode.as_str())
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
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
                mode.as_ptr(),
            )
        };
        MxArray::from_handle(handle, "quantized_matmul_lane_tier")?.reshape(&[lanes, rows, -1])
    }

    pub fn set_weight(&mut self, weight: MxArray) {
        self.weight = weight;
        self.decode_sidecars = None;
        self.clear_cuda_dense_prefill();
        self.nvfp4_cuda_cache = Self::new_nvfp4_cuda_cache_slot(&self.mode);
        self.planes = None;
        if self.mode == FP8_E4M3_MODE {
            // This infallible legacy mutator cannot validate/rebuild the plain
            // FP8 pair. Invalidate the reconstruction so forward fails loud
            // instead of using a stale BF16 weight.
            self.fp8_dequant_weight = None;
        }
    }

    pub fn set_scales(&mut self, scales: MxArray) {
        self.scales = scales;
        self.decode_sidecars = None;
        self.clear_cuda_dense_prefill();
        self.nvfp4_cuda_cache = Self::new_nvfp4_cuda_cache_slot(&self.mode);
        self.planes = None;
        self.q8_symmetric_128 = false;
        self.q8_scales_f16 = None;
        if self.mode == FP8_E4M3_MODE {
            self.fp8_dequant_weight = None;
        }
    }

    pub fn set_bias(&mut self, bias: Option<MxArray>) {
        self.bias = bias;
        if self.bias.is_some() {
            self.q8_scales_f16 = None;
        }
        self.nvfp4_cuda_cache = Self::new_nvfp4_cuda_cache_slot(&self.mode);
        self.planes = None;
    }

    /// Install `array`, the planes `tensor` plans for these rows. Only a
    /// plain Tiled64 K-quant projection of the tensor's format and `[rows,
    /// k]` shape, with no linear bias, takes them, and only an array of the
    /// planned bytes.
    pub(crate) fn attach_planes(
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

    pub(crate) fn planes(&self) -> Option<&AttachedPlanes> {
        self.planes.as_deref()
    }

    /// Drop the planes; their bytes return once nothing else holds them.
    pub(crate) fn detach_planes(&mut self) -> Option<Box<AttachedPlanes>> {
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
    pub(crate) fn forward_verify_lanes_residual(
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

    fn new_cuda_dense_prefill_slot()
    -> Option<Box<std::sync::Mutex<Option<crate::accelerator::RetainedDenseWeight>>>> {
        crate::accelerator::host_has_cuda().then(|| Box::new(std::sync::Mutex::new(None)))
    }

    fn new_nvfp4_cuda_cache_slot(mode: &str) -> Option<Box<Nvfp4CudaCache>> {
        (mode == NVFP4_MODE && crate::accelerator::host_has_cuda())
            .then(|| Box::new(Nvfp4CudaCache::new()))
    }

    fn nvfp4_swizzled_scales_for_prefill(
        &self,
        rows: i64,
        n: i64,
        k: i64,
        mode: crate::kernels::hy4::Nvfp4PrefillMode,
    ) -> Option<&MxArray> {
        use crate::kernels::hy4::Nvfp4PrefillMode;
        let sm_major = crate::accelerator::caps().cuda_sm.map_or(0, |(maj, _)| maj);
        let needs_swizzle = sm_major >= 10
            && k >= 64
            && k % 64 == 0
            && self.scales.ndim().ok() == Some(2)
            && self.scales.dtype().ok() == Some(crate::array::DType::Uint8)
            && !self.scales.is_settled_cuda_host()
            && match mode {
                Nvfp4PrefillMode::Auto => rows >= 64 && n >= 128 && n % 128 == 0,
                Nvfp4PrefillMode::CublasFp4 => rows >= 2 && n >= 16 && n % 16 == 0,
                Nvfp4PrefillMode::Bf16Tc => false,
            };
        if !needs_swizzle {
            return None;
        }
        let cache = self.nvfp4_cuda_cache.as_deref()?;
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

    fn nvfp4_outer_scale_bf16(&self) -> Result<Option<MxArray>> {
        let Some(ref outer) = self.outer_scale else {
            return Ok(None);
        };
        if outer.dtype()? == crate::array::DType::BFloat16 {
            return Ok(Some(outer.clone()));
        }
        if !outer.is_settled_cuda_host()
            && let Some(cache) = self.nvfp4_cuda_cache.as_deref()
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
            && let Some(cache) = self.nvfp4_cuda_cache.as_deref()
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
        self.cuda_dense_prefill.as_deref()
    }

    pub(crate) fn clear_cuda_dense_prefill(&self) {
        if let Some(slot) = self.cuda_dense_prefill.as_deref()
            && let Ok(mut dense) = slot.lock()
        {
            dense.take();
        }
    }

    #[cfg(test)]
    fn cuda_dense_prefill_resident(&self) -> bool {
        self.cuda_dense_prefill
            .as_deref()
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
        let Some(ref outer) = self.outer_scale else {
            return Ok(w);
        };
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

    /// Dequantize the arrays in their current forward order. Unlike the public
    /// storage-layout API above, this is valid after q/gate finalization.
    fn dequantize_current_weight(&self) -> Result<MxArray> {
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
            let untile_take = |a: &MxArray, unit: i64| -> Result<MxArray> {
                qd::kquant_untile_rows(&a.take(&gather_idx, 0)?, unit)?.take(&sel_idx, 0)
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
            let scales = self.scales.take(&ids, 0)?;
            let biases = self.biases.as_ref().map(|b| b.take(&ids, 0)).transpose()?;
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
        if let Some(ref outer) = self.outer_scale {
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
        Ok(w)
    }

    /// Model-owned BF16 reconstruction retained by the plain-E4M3 fallback.
    /// The raw Uint8 weight and scales stay exposed through the ordinary
    /// checkpoint accessors and are accounted separately by the loader.
    pub(crate) fn reconstructed_fp8_weight(&self) -> Option<&MxArray> {
        self.fp8_dequant_weight
            .as_ref()
            .map(PlainFp8Weight::as_array)
    }

    #[cfg(test)]
    pub(crate) fn reconstructed_fp8_weight_bytes(&self) -> u64 {
        self.fp8_dequant_weight
            .as_ref()
            .map_or(0, PlainFp8Weight::nbytes)
    }

    #[cfg(test)]
    fn has_pretransposed_fp8_weight(&self) -> bool {
        matches!(self.fp8_dequant_weight, Some(PlainFp8Weight::Transposed(_)))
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
            && self.outer_scale.is_none()
            && self.hadamard.is_none()
            && self.input_amax.is_none()
            && self.output_layout == QuantizedOutputLayout::Native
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
        if let Some(ref mut os) = self.outer_scale {
            promoted += os.promote_cuda_device()?;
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
            self.nvfp4_cuda_cache = Self::new_nvfp4_cuda_cache_slot(&self.mode);
        }
        Ok(promoted)
    }

    /// Test-scope accessor for the sym8 operands
    /// `(w_nk [N,K] checkpoint, s_w [N])`.
    /// Used by the routing/parity unit tests to call the reference kernels with
    /// the exact operands forward consumes.
    #[cfg(test)]
    pub(crate) fn sym8_operands(&self) -> Option<(&MxArray, &MxArray)> {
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
    pub(crate) fn mode(&self) -> &str {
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
    pub(crate) fn reconstructed_fp8_weight(&self) -> Option<&MxArray> {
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

#[cfg(test)]
mod plain_fp8_weight_tests {
    use super::*;
    use crate::array::DType;

    fn params(prefix: &str) -> HashMap<String, MxArray> {
        let source = MxArray::from_float32(
            &[
                0.0, 0.5, -1.0, 2.0, -0.25, 1.5, 0.75, -2.5, 1.0, -0.5, 0.25, 3.0,
            ],
            &[3, 4],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let (weight, scales) =
            crate::quant::fp8_weight::quantize_per_output_channel(&source, prefix).unwrap();
        HashMap::from([
            (format!("{prefix}.weight"), weight),
            (format!("{prefix}.scales"), scales),
        ])
    }

    #[test]
    fn plain_fp8_builder_reconstructs_bf16_and_forward_is_a16_matmul() {
        let p = params("proj");
        let ql = try_build_fp8_e4m3_quantized_linear(&p, "proj")
            .unwrap()
            .unwrap();
        assert_eq!(ql.mode(), FP8_E4M3_MODE);
        assert_eq!(ql.get_weight().dtype().unwrap(), DType::Uint8);
        assert_eq!(
            ql.get_weight().as_raw_ptr(),
            p.get("proj.weight").unwrap().as_raw_ptr(),
            "get_weight must keep exposing the raw Uint8 checkpoint array"
        );
        assert_eq!(ql.get_scales().shape().unwrap().to_vec(), vec![3, 1]);
        assert!(
            ql.has_pretransposed_fp8_weight(),
            "valid plain-FP8 linears must cache the [K,N] graph at load"
        );
        assert_eq!(
            ql.reconstructed_fp8_weight().unwrap().nbytes(),
            3 * 4 * std::mem::size_of::<u16>(),
            "loader-visible residency must expose the retained BF16 reconstruction"
        );
        assert_eq!(
            ql.reconstructed_fp8_weight_bytes(),
            3 * 4 * std::mem::size_of::<u16>() as u64,
            "the resident-byte delta must count the reconstructed BF16 weight"
        );

        let x = MxArray::from_float32(&[1.0, -0.5, 0.25, 2.0], &[1, 4])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let got = ql.forward(&x).unwrap();
        let dequant = crate::quant::fp8_weight::validate_and_dequantize(
            p.get("proj.weight").unwrap(),
            p.get("proj.scales").unwrap(),
            2,
            "proj",
        )
        .unwrap();
        let want = x
            .matmul(&dequant.transpose(Some(&[1, 0])).unwrap())
            .unwrap();
        got.eval();
        want.eval();
        assert_eq!(
            got.to_uint16_native().unwrap(),
            want.to_uint16_native().unwrap()
        );
    }

    #[test]
    fn plain_fp8_builder_fails_loud_on_incomplete_or_malformed_storage() {
        let mut missing_scales = params("proj");
        missing_scales.remove("proj.scales");
        assert!(try_build_fp8_e4m3_quantized_linear(&missing_scales, "proj").is_err());

        let mut wrong_weight_dtype = params("proj");
        let bad = wrong_weight_dtype["proj.weight"]
            .from_fp8(DType::BFloat16)
            .unwrap();
        wrong_weight_dtype.insert("proj.weight".into(), bad);
        assert!(try_build_fp8_e4m3_quantized_linear(&wrong_weight_dtype, "proj").is_err());

        let mut wrong_scale_shape = params("proj");
        wrong_scale_shape.insert(
            "proj.scales".into(),
            MxArray::from_float32(&[1.0, 1.0, 1.0], &[3]).unwrap(),
        );
        assert!(try_build_fp8_e4m3_quantized_linear(&wrong_scale_shape, "proj").is_err());
    }

    #[test]
    fn plain_fp8_direct_constructor_defers_malformed_source() {
        let ql = QuantizedLinear::new_fp8_e4m3(
            MxArray::from_uint8(&[0], &[1]).unwrap(),
            MxArray::from_float32(&[1.0], &[1]).unwrap(),
            MxArray::from_float32(&[1.0], &[1]).unwrap(),
            None,
        );
        assert!(
            !ql.has_pretransposed_fp8_weight(),
            "an invalid direct-constructor source must remain on the deferred-error fallback"
        );
    }
}

#[cfg(test)]
mod cuda_prefill_tests {
    use super::*;

    fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
        a.eval();
        b.eval();
        let av = a.to_float32().unwrap();
        let bv = b.to_float32().unwrap();
        av.iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn iq4xs_verify_matches_naive_and_decode_releases_dense_weight() {
        if crate::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return;
        }
        let packed = (0..64)
            .map(|i| 0x0123_4567u32.wrapping_mul(i + 1) ^ 0x5a5a_5a5a)
            .collect::<Vec<_>>();
        let weight = MxArray::from_uint32(&packed, &[2, 32]).unwrap();
        let scales = MxArray::from_int8(&[1i8; 16], &[2, 8]).unwrap();
        let bias_values = vec![half::f16::from_f32(0.01).to_bits(); 2];
        let biases = MxArray::from_float16(&bias_values, &[2, 1]).unwrap();
        let linear = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            4,
            "iq4xs".to_string(),
        );
        let x = MxArray::random_normal(&[1, 8, 256], 0.0, 0.1, Some(crate::array::DType::BFloat16))
            .unwrap();
        let mode = CString::new("iq4xs").unwrap();
        let reference = MxArray::from_handle(
            unsafe {
                sys::mlx_quantized_matmul(
                    x.handle.0,
                    weight.handle.0,
                    scales.handle.0,
                    biases.handle.0,
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                )
            },
            "iq4xs verify reference",
        )
        .unwrap();
        let got = linear.forward(&x).unwrap();
        assert!(linear.cuda_dense_prefill_resident());
        let diff = max_abs_diff(&got, &reference);
        assert!(diff < 0.05, "dense IQ4_XS verify: max abs diff {diff}");

        let decode = linear.forward(&x.slice_axis(1, 0, 1).unwrap()).unwrap();
        decode.eval();
        assert!(!linear.cuda_dense_prefill_resident());
    }

    #[test]
    fn q4k_few_matches_naive_at_multiple_units_and_blocks() {
        if crate::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return;
        }
        let (n, k) = (32i64, 2048i64);
        let packed = (0..n * k / 8)
            .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
            .collect::<Vec<_>>();
        let weight = MxArray::from_uint32(&packed, &[n, k / 8]).unwrap();
        let scale_values = (0..n * k / 16)
            .map(|i| (i % 63 + 1) as u8)
            .collect::<Vec<_>>();
        let scales = MxArray::from_uint8(&scale_values, &[n, k / 16]).unwrap();
        let bias_values = (0..n * k / 128)
            .map(|i| half::f16::from_f32(if i % 2 == 0 { 0.01 } else { 0.001 }).to_bits())
            .collect::<Vec<_>>();
        let biases = MxArray::from_float16(&bias_values, &[n, k / 128]).unwrap();
        let linear = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            4,
            "q4k".to_string(),
        );
        for rows in [2i64, 8] {
            let x = MxArray::random_normal(
                &[1, rows, k],
                0.0,
                0.5,
                Some(crate::array::DType::BFloat16),
            )
            .unwrap();
            let got = linear.forward(&x).unwrap();
            assert!(!linear.cuda_dense_prefill_resident());
            let reference = MxArray::from_handle(
                unsafe {
                    sys::mlx_quantized_matmul(
                        x.handle.0,
                        weight.handle.0,
                        scales.handle.0,
                        biases.handle.0,
                        true,
                        32,
                        4,
                        c"q4k".as_ptr(),
                    )
                },
                "q4k few reference",
            )
            .unwrap();
            got.eval();
            reference.eval();
            let actual = got.to_float32().unwrap();
            let expected = reference.to_float32().unwrap();
            let mut error = 0.0f64;
            let mut norm = 0.0f64;
            let mut max = 0.0f32;
            for (&a, &e) in actual.iter().zip(expected.iter()) {
                error += f64::from(a - e).powi(2);
                norm += f64::from(e).powi(2);
                max = max.max((a - e).abs());
            }
            let nmse = error / norm.max(f64::MIN_POSITIVE);
            assert!(
                nmse < 5e-4,
                "Q4_K few-row M={rows}: NMSE={nmse}, max abs diff={max}"
            );
        }
    }

    #[test]
    fn kquant_few_other_modes_match_naive() {
        if crate::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return;
        }
        let (n, k) = (64i64, 2048i64);
        for (mode, bits, scale_cols, bias_cols, signed_scales) in [
            ("q4k", 4, k / 16, k / 128, false),
            ("q5k", 5, k / 16, k / 128, false),
            ("q6k", 6, k / 16, k / 256, true),
            ("iq4xs", 4, k / 32, k / 256, true),
            ("iq4nl", 4, k / 32, k / 32, true),
            ("q3k", 3, k / 16, k / 256, true),
        ] {
            let weight_cols = k * bits / 32;
            let group_size = if matches!(mode, "q3k" | "q6k") {
                16
            } else {
                32
            };
            let packed = (0..n * weight_cols)
                .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
                .collect::<Vec<_>>();
            let weight = MxArray::from_uint32(&packed, &[n, weight_cols]).unwrap();
            let scales = if signed_scales {
                let values = (0..n * scale_cols)
                    .map(|i| (i % 31) as i8 - 15)
                    .collect::<Vec<_>>();
                MxArray::from_int8(&values, &[n, scale_cols]).unwrap()
            } else {
                let values = (0..n * scale_cols)
                    .map(|i| (i % 63 + 1) as u8)
                    .collect::<Vec<_>>();
                MxArray::from_uint8(&values, &[n, scale_cols]).unwrap()
            };
            let bias_values = (0..n * bias_cols)
                .map(|i| half::f16::from_f32(if i % 2 == 0 { 0.01 } else { 0.001 }).to_bits())
                .collect::<Vec<_>>();
            let biases = MxArray::from_float16(&bias_values, &[n, bias_cols]).unwrap();
            let linear = QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(biases.clone()),
                None,
                group_size,
                bits as i32,
                mode.to_string(),
            );
            let mut tiled_linear = QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(biases.clone()),
                None,
                group_size,
                bits as i32,
                mode.to_string(),
            );
            assert!(tiled_linear.tile_kquant_layout().unwrap());
            for rows in [8i64] {
                let x = MxArray::random_normal(
                    &[1, rows, k],
                    0.0,
                    0.5,
                    Some(crate::array::DType::BFloat16),
                )
                .unwrap();
                let mode_c = CString::new(mode).unwrap();
                let reference = MxArray::from_handle(
                    unsafe {
                        sys::mlx_quantized_matmul(
                            x.handle.0,
                            weight.handle.0,
                            scales.handle.0,
                            biases.handle.0,
                            true,
                            group_size,
                            bits as i32,
                            mode_c.as_ptr(),
                        )
                    },
                    "kquant few reference",
                )
                .unwrap();
                reference.eval();
                let expected = reference.to_float32().unwrap();
                for (layout, candidate) in [("row-major", &linear), ("tiled64", &tiled_linear)] {
                    let got = candidate.forward(&x).unwrap();
                    assert!(!candidate.cuda_dense_prefill_resident());
                    got.eval();
                    let actual = got.to_float32().unwrap();
                    let mut error = 0.0f64;
                    let mut norm = 0.0f64;
                    let mut max = 0.0f32;
                    for (&a, &e) in actual.iter().zip(expected.iter()) {
                        error += f64::from(a - e).powi(2);
                        norm += f64::from(e).powi(2);
                        max = max.max((a - e).abs());
                    }
                    let nmse = error / norm.max(f64::MIN_POSITIVE);
                    assert!(
                        nmse < 5e-4,
                        "{mode} {layout} rows={rows}: NMSE={nmse}, max abs diff={max}"
                    );
                }
            }
        }
    }

    #[test]
    fn affine_q8_few_matches_naive() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        for (n, k) in [(48i64, 5120i64), (1024, 5120)] {
            let packed = (0..n * (k / 4))
                .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
                .collect::<Vec<_>>();
            let weight = MxArray::from_uint32(&packed, &[n, k / 4]).unwrap();
            let scale_vals = (0..n * (k / 32))
                .map(|i| ((i % 19) as f32 - 9.0) * 0.002 + 0.005)
                .collect::<Vec<_>>();
            let bias_vals = (0..n * (k / 32))
                .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
                .collect::<Vec<_>>();
            let scales = MxArray::from_float32(&scale_vals, &[n, k / 32]).unwrap();
            let biases = MxArray::from_float32(&bias_vals, &[n, k / 32]).unwrap();
            let linear = QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(biases.clone()),
                None,
                32,
                8,
                "affine".to_string(),
            );
            for rows in [2i64, 8, 32] {
                let x = MxArray::random_normal(
                    &[1, rows, k],
                    0.0,
                    0.25,
                    Some(crate::array::DType::BFloat16),
                )
                .unwrap();
                let got = linear.forward(&x).unwrap();
                let x_f32 = x.astype(crate::array::DType::Float32).unwrap();
                let reference = MxArray::from_handle(
                    unsafe {
                        sys::mlx_quantized_matmul(
                            x_f32.handle.0,
                            weight.handle.0,
                            scales.handle.0,
                            biases.handle.0,
                            true,
                            32,
                            8,
                            c"affine".as_ptr(),
                        )
                    },
                    "affine q8 reference",
                )
                .unwrap()
                .astype(crate::array::DType::BFloat16)
                .unwrap();
                got.eval();
                reference.eval();
                let actual = got.to_float32().unwrap();
                let expected = reference.to_float32().unwrap();
                let mut error = 0.0f64;
                let mut norm = 0.0f64;
                let mut max = 0.0f32;
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    error += f64::from(a - e).powi(2);
                    norm += f64::from(e).powi(2);
                    max = max.max((a - e).abs());
                }
                let nmse = error / norm.max(f64::MIN_POSITIVE);
                assert!(
                    nmse < 1e-4,
                    "affine Q8_0 N={n} K={k} M={rows}: NMSE={nmse}, max abs diff {max}"
                );
            }
            assert!(linear.cuda_dense_prefill_resident());
            linear.clear_cuda_dense_prefill();
            assert!(!linear.cuda_dense_prefill_resident());
        }
    }

    #[test]
    fn affine_q8_f16_direct_prefill_matches_dequant_matmul() {
        use crate::array::DType;

        let next_f32 = |state: &mut u64| -> f32 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            u * 2.0 - 1.0
        };

        let mut rng = 0x51A8_F160_0001u64;
        let run_case = |n: i64, k: i64, row_counts: &[i64], general_bias: bool, rng: &mut u64| {
            let packed = (0..n * (k / 4))
                .map(|_| {
                    *rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (*rng >> 32) as u32
                })
                .collect::<Vec<_>>();
            let weight = MxArray::from_uint32(&packed, &[n, k / 4]).unwrap();
            let scale_vals = (0..n * (k / 32))
                .map(|_| 0.004 + next_f32(rng).abs() * 0.016)
                .collect::<Vec<_>>();
            let scales = MxArray::from_float32(&scale_vals, &[n, k / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let sym_biases = scales.mul_scalar(-128.0).unwrap();
            let biases = if general_bias {
                let offsets = (0..n * (k / 32))
                    .map(|_| next_f32(rng) * 0.02)
                    .collect::<Vec<_>>();
                let off_arr = MxArray::from_float32(&offsets, &[n, k / 32])
                    .unwrap()
                    .astype(DType::Float16)
                    .unwrap();
                sym_biases.add(&off_arr).unwrap()
            } else {
                sym_biases
            };
            assert_eq!(scales.dtype().unwrap(), DType::Float16);
            assert_eq!(biases.dtype().unwrap(), DType::Float16);

            let linear = QuantizedLinear::new(
                weight,
                scales,
                Some(biases),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            )
            .with_q8_symmetric_128(!general_bias);
            assert_eq!(linear.is_q8_symmetric_128(), !general_bias);
            let ref_w_t = linear
                .dequantize_current_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap();

            for &rows in row_counts {
                let x_vals = (0..(rows * k) as usize)
                    .map(|_| next_f32(rng) * 0.5)
                    .collect::<Vec<_>>();
                let x = MxArray::from_float32(&x_vals, &[1, rows, k])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let got = linear.forward(&x).unwrap();
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_eq!(got.shape().unwrap().as_ref(), [1, rows, n]);
                let reference = x.astype(DType::Float32).unwrap().matmul(&ref_w_t).unwrap();
                got.eval();
                reference.eval();
                let actual = got.to_float32().unwrap();
                let expected = reference.to_float32().unwrap();
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    let d = f64::from(a - e);
                    err_sq += d * d;
                    ref_sq += f64::from(e) * f64::from(e);
                }
                let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
                let limit = if rows >= 128 { 1.2e-2 } else { 3.5e-3 };
                assert!(
                    nrmse <= limit,
                    "affine Q8_0 F16 N={n} K={k} M={rows} general_bias={general_bias}: nrmse={nrmse:.3e} > {limit:.1e}"
                );
            }
            linear
        };

        // Even N: exercises decode (1, 8), exact BF16 MMA prefill (32, gs_shift=-2),
        // and INT8 TC prefill (256, gs_shift=-1) with zero dense BF16 cache retained.
        // `general_bias = false` runs with `with_q8_symmetric_128(true)`.
        let sym_linear = run_case(96, 512, &[1, 8, 32, 256], false, &mut rng);
        let gen_linear = run_case(96, 512, &[1, 8, 32, 256], true, &mut rng);
        if crate::accelerator::cuda_ops_available() {
            for (general_bias, linear) in [(false, &sym_linear), (true, &gen_linear)] {
                assert!(
                    !linear.cuda_dense_prefill_resident(),
                    "direct Q8_0 F16 prefill must retain zero dense BF16 weight cache (general_bias={general_bias})"
                );
            }
        }

        // `q8_symmetric_128` propagation across `concat_rows`, `slice_rows`,
        // `finalize_packed_q_gate_block`, and non-Q8_0 rejection.
        let sym_pair = sym_linear
            .concat_rows(&sym_linear)
            .unwrap()
            .expect("symmetric Q8_0 pair must merge");
        assert!(sym_pair.is_q8_symmetric_128());
        let mixed_pair = sym_linear
            .concat_rows(&gen_linear)
            .unwrap()
            .expect("symmetric + general Q8_0 pair must merge");
        assert!(!mixed_pair.is_q8_symmetric_128());
        let mixed_rev = gen_linear
            .concat_rows(&sym_linear)
            .unwrap()
            .expect("general + symmetric Q8_0 pair must merge");
        assert!(!mixed_rev.is_q8_symmetric_128());

        // Forward parity of merged symmetric and mixed pairs at M=32 and M=256.
        for (label, merged) in [("sym+sym", &sym_pair), ("sym+gen", &mixed_pair)] {
            let ref_w_t = merged
                .dequantize_current_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap();
            for rows in [32i64, 256] {
                let x_vals = (0..(rows * 512) as usize)
                    .map(|_| next_f32(&mut rng) * 0.5)
                    .collect::<Vec<_>>();
                let x = MxArray::from_float32(&x_vals, &[1, rows, 512])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let got = merged.forward(&x).unwrap();
                let reference = x.astype(DType::Float32).unwrap().matmul(&ref_w_t).unwrap();
                got.eval();
                reference.eval();
                let actual = got.to_float32().unwrap();
                let expected = reference.to_float32().unwrap();
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    let d = f64::from(a - e);
                    err_sq += d * d;
                    ref_sq += f64::from(e) * f64::from(e);
                }
                let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
                let limit = if rows >= 128 { 1.2e-2 } else { 3.5e-3 };
                assert!(
                    nrmse <= limit,
                    "{label} M={rows}: nrmse={nrmse:.3e} > {limit:.1e}"
                );
            }
        }

        assert!(sym_linear.slice_rows(0, 48).unwrap().is_q8_symmetric_128());
        assert!(!gen_linear.slice_rows(0, 48).unwrap().is_q8_symmetric_128());
        assert!(sym_pair.slice_rows(0, 96).unwrap().is_q8_symmetric_128());
        assert!(!mixed_pair.slice_rows(0, 96).unwrap().is_q8_symmetric_128());

        // `finalize_packed_q_gate_block` mutates in place and preserves `q8_symmetric_128`.
        let mut q_gate = sym_linear.slice_rows(0, 64).unwrap();
        assert!(q_gate.finalize_packed_q_gate_block(2, 16).unwrap());
        assert!(q_gate.is_q8_symmetric_128());

        // Non-Q8_0 (bits != 8 or group_size != 32 or mode != "affine") stays false.
        let dummy_w = MxArray::zeros(&[32, 32], Some(DType::Uint32)).unwrap();
        let dummy_s = MxArray::ones(&[32, 2], Some(DType::Float16)).unwrap();
        let dummy_b = MxArray::zeros(&[32, 2], Some(DType::Float16)).unwrap();
        let non_q8_gs = QuantizedLinear::new(
            dummy_w.clone(),
            dummy_s.clone(),
            Some(dummy_b.clone()),
            None,
            64,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        )
        .with_q8_symmetric_128(true);
        assert!(!non_q8_gs.is_q8_symmetric_128());
        let non_q8_bits = QuantizedLinear::new(
            dummy_w.clone(),
            dummy_s.clone(),
            Some(dummy_b),
            None,
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        )
        .with_q8_symmetric_128(true);
        assert!(!non_q8_bits.is_q8_symmetric_128());
        let non_affine =
            QuantizedLinear::new(dummy_w, dummy_s, None, None, 32, 8, MXFP8_MODE.to_string())
                .with_q8_symmetric_128(true);
        assert!(!non_affine.is_q8_symmetric_128());

        // Odd N: `q8_prefill_cuda` declines cleanly and falls through to the
        // F16-sidecar `dequant_q8_bf16_cuda` + cuBLAS fallback.
        let odd_linear = run_case(33, 256, &[1, 8, 32], true, &mut rng);
        odd_linear.clear_cuda_dense_prefill();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_sym_q8_bf16_prefill_routes_in_proj_ba_and_preserves_invariants() {
        use crate::array::DType;
        use std::sync::atomic::Ordering;

        if !unsafe { sys::mlx_metal_is_available() && sys::mlx_metal_is_nax_available() } {
            eprintln!(
                "SKIP metal_sym_q8_bf16_prefill_routes_in_proj_ba_and_preserves_invariants: no NAX Metal"
            );
            return;
        }

        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let next_f32 = |state: &mut u64| -> f32 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            u * 2.0 - 1.0
        };
        let make_q8 = |n: i64, k: i64, sym128: bool, rng: &mut u64| -> QuantizedLinear {
            let packed = (0..n * (k / 4))
                .map(|_| {
                    *rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (*rng >> 32) as u32
                })
                .collect::<Vec<_>>();
            let weight = MxArray::from_uint32(&packed, &[n, k / 4]).unwrap();
            let scale_vals = (0..n * (k / 32))
                .map(|_| 0.004 + next_f32(rng).abs() * 0.016)
                .collect::<Vec<_>>();
            let scales = MxArray::from_float32(&scale_vals, &[n, k / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let biases = if sym128 {
                scales.mul_scalar(-128.0).unwrap()
            } else {
                let off = (0..n * (k / 32))
                    .map(|_| next_f32(rng) * 0.02)
                    .collect::<Vec<_>>();
                scales
                    .mul_scalar(-128.0)
                    .unwrap()
                    .add(
                        &MxArray::from_float32(&off, &[n, k / 32])
                            .unwrap()
                            .astype(DType::Float16)
                            .unwrap(),
                    )
                    .unwrap()
            };
            let mut ql = QuantizedLinear::new(
                weight,
                scales,
                Some(biases),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            )
            .with_q8_symmetric_128(sym128);
            ql.promote_affine_sidecars_to_f32(DType::BFloat16).unwrap();
            ql
        };

        // Representative `in_proj_ba` (narrow N, up to M=2048) and `attn_k/v` shapes.
        for (label, n, k, row_counts) in [
            ("in_proj_ba", 96i64, 1024i64, &[1i64, 8, 9, 96, 2048][..]),
            ("attn_kv", 256i64, 1024i64, &[8i64, 64, 256][..]),
        ] {
            let ql = make_q8(n, k, true, &mut rng);
            assert_eq!(ql.get_scales().dtype().unwrap(), DType::Float32);
            assert_eq!(ql.get_biases().unwrap().dtype().unwrap(), DType::Float32);
            assert!(ql.is_q8_symmetric_128());
            assert!(ql.has_q8_scales_f16());

            let ref_w_t = ql
                .dequantize_current_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap();

            for &m in row_counts {
                let x = MxArray::random_normal(&[1, m, k], 0.0, 0.25, Some(DType::Float32))
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
                let got = ql.forward(&x).unwrap();
                let after = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_eq!(got.shape().unwrap().as_ref(), [1, m, n]);
                if (9..=2048).contains(&m) {
                    assert!(
                        after > before,
                        "{label} M={m} must route through Metal BF16-I/O symmetric Q8_0 prefill"
                    );
                } else {
                    assert_eq!(
                        after, before,
                        "{label} M={m} must keep decode/verify route untouched"
                    );
                }

                // Compare against exact FP32 dequant + matmul on the first 64 rows (or all rows).
                let check_m = m.min(64);
                let x_chk = x.slice_axis(1, 0, check_m).unwrap();
                let got_chk = got.slice_axis(1, 0, check_m).unwrap();
                let want = x_chk
                    .astype(DType::Float32)
                    .unwrap()
                    .matmul(&ref_w_t)
                    .unwrap();
                got_chk.eval();
                want.eval();
                let a = got_chk
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let e = want.to_float32().unwrap();
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for (&av, &ev) in a.iter().zip(e.iter()) {
                    let d = f64::from(av - ev);
                    err_sq += d * d;
                    ref_sq += f64::from(ev) * f64::from(ev);
                }
                let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
                assert!(nrmse <= 3.5e-3, "{label} M={m}: nrmse={nrmse:.3e} > 3.5e-3");
            }
        }

        // Invariants:
        // 1. General (non-symmetric) Q8_0 never retains `q8_scales_f16` or takes the fast path.
        let general = make_q8(96, 256, false, &mut rng);
        assert!(!general.is_q8_symmetric_128());
        assert!(!general.has_q8_scales_f16());
        let x32 = MxArray::random_normal(&[1, 32, 256], 0.0, 0.25, Some(DType::BFloat16)).unwrap();
        let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
        let _ = general.forward(&x32).unwrap();
        assert_eq!(
            METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed),
            before,
            "general affine Q8_0 must not take symmetric Q8_0 fast path"
        );

        // 2. `outer_scale`, additive `bias`, and `forward_keep_f32` must NOT bypass their paths.
        let sym = make_q8(96, 256, true, &mut rng);
        assert!(sym.has_q8_scales_f16());

        let with_outer = make_q8(96, 256, true, &mut rng)
            .with_outer_scale(MxArray::from_float32(&[2.0], &[1]).unwrap());
        assert!(!with_outer.has_q8_scales_f16());
        let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
        let y_outer = with_outer.forward(&x32).unwrap();
        assert_eq!(
            METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed),
            before,
            "outer_scale projection must not bypass outer_scale via Q8_0 fast path"
        );
        assert_eq!(y_outer.dtype().unwrap(), DType::BFloat16);

        let mut with_bias = make_q8(96, 256, true, &mut rng);
        with_bias.set_bias(Some(MxArray::ones(&[96], Some(DType::Float32)).unwrap()));
        assert!(!with_bias.has_q8_scales_f16());
        let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
        let _ = with_bias.forward(&x32).unwrap();
        assert_eq!(
            METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed),
            before,
            "additive bias projection must not bypass bias via Q8_0 fast path"
        );

        let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
        let y_f32 = sym.forward_keep_f32(&x32).unwrap();
        assert_eq!(
            METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed),
            before,
            "forward_keep_f32 must not round to BF16 via Q8_0 fast path"
        );
        assert_eq!(y_f32.dtype().unwrap(), DType::Float32);

        // 3. `concat_rows`, `slice_rows`, `finalize_packed_q_gate_block`, and `set_scales`
        //    propagate / invalidate `q8_scales_f16` consistently.
        let sym2 = make_q8(96, 256, true, &mut rng);
        let merged = sym.concat_rows(&sym2).unwrap().expect("sym + sym merges");
        assert!(merged.is_q8_symmetric_128() && merged.has_q8_scales_f16());
        let sliced = merged.slice_rows(0, 96).unwrap();
        assert!(sliced.is_q8_symmetric_128() && sliced.has_q8_scales_f16());
        let mixed = sym
            .concat_rows(&general)
            .unwrap()
            .expect("sym + gen merges");
        assert!(!mixed.is_q8_symmetric_128() && !mixed.has_q8_scales_f16());

        let mut qg = make_q8(64, 256, true, &mut rng);
        assert!(qg.finalize_packed_q_gate_block(2, 16).unwrap());
        assert!(qg.is_q8_symmetric_128() && qg.has_q8_scales_f16());
        let qg_ref = qg
            .dequantize_current_weight()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .transpose(Some(&[1, 0]))
            .unwrap();
        let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
        let y_qg = qg.forward(&x32).unwrap();
        assert!(METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed) > before);
        let want_qg = x32.astype(DType::Float32).unwrap().matmul(&qg_ref).unwrap();
        y_qg.eval();
        want_qg.eval();
        let a = y_qg.astype(DType::Float32).unwrap().to_float32().unwrap();
        let e = want_qg.to_float32().unwrap();
        let max_diff = a
            .iter()
            .zip(e.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "QGateBlock q8_scales_f16 permutation mismatch: {max_diff}"
        );

        let mut cleared = make_q8(96, 256, true, &mut rng);
        cleared.set_scales(cleared.get_scales().clone());
        assert!(!cleared.is_q8_symmetric_128() && !cleared.has_q8_scales_f16());
    }

    #[test]
    fn bf16_gemm_few_matches_matmul() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        for (n, k) in [(1024i64, 1024i64), (1027, 2048)] {
            let w = MxArray::random_normal(&[n, k], 0.0, 0.05, Some(crate::array::DType::BFloat16))
                .unwrap();
            let wt = w.transpose(Some(&[1, 0])).unwrap();
            for rows in [1i64, 3, 6, 8] {
                let x = MxArray::random_normal(
                    &[1, rows, k],
                    0.0,
                    0.25,
                    Some(crate::array::DType::BFloat16),
                )
                .unwrap();
                let got = MxArray::from_handle(
                    unsafe { sys::mlx_bf16_gemm_few_cuda(x.as_raw_ptr(), w.as_raw_ptr()) },
                    "bf16_gemm_few",
                )
                .unwrap();
                let reference = x.matmul(&wt).unwrap();
                got.eval();
                reference.eval();
                let actual = got.to_float32().unwrap();
                let expected = reference.to_float32().unwrap();
                let mut error = 0.0f64;
                let mut norm = 0.0f64;
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    error += f64::from(a - e).powi(2);
                    norm += f64::from(e).powi(2);
                }
                let nmse = error / norm.max(f64::MIN_POSITIVE);
                assert!(
                    nmse < 1e-5,
                    "bf16_gemm_few N={n} K={k} M={rows}: NMSE={nmse}"
                );
            }
        }
    }

    #[test]
    fn sdpa_tc_few_cuda_matches_causal() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        let scale = 1.0f32 / 256.0f32.sqrt();
        for (q_len, k_len, cap) in [(8i64, 6219i64, 6400i64), (4, 16, 256), (2, 100, 100)] {
            let q = MxArray::random_normal(
                &[1, 24, q_len, 256],
                0.0,
                0.2,
                Some(crate::array::DType::BFloat16),
            )
            .unwrap();
            let k_buf = MxArray::random_normal(
                &[1, 4, cap, 256],
                0.0,
                0.2,
                Some(crate::array::DType::BFloat16),
            )
            .unwrap();
            let v_buf = MxArray::random_normal(
                &[1, 4, cap, 256],
                0.0,
                0.2,
                Some(crate::array::DType::BFloat16),
            )
            .unwrap();
            // Exercise sliced (non-row-contiguous) KV cache view when cap > k_len.
            let k = k_buf.slice_axis(2, 0, k_len).unwrap();
            let v = v_buf.slice_axis(2, 0, k_len).unwrap();
            let got = MxArray::from_handle(
                unsafe {
                    sys::mlx_sdpa_tc_few_cuda(q.as_raw_ptr(), k.as_raw_ptr(), v.as_raw_ptr(), scale)
                },
                "sdpa_tc_few_cuda",
            )
            .unwrap();
            let reference = crate::array::attention::scaled_dot_product_attention_causal(
                &q,
                &k,
                &v,
                f64::from(scale),
            )
            .unwrap();
            got.eval();
            reference.eval();
            let actual = got.to_float32().unwrap();
            let expected = reference.to_float32().unwrap();
            let mut error = 0.0f64;
            let mut norm = 0.0f64;
            let mut max = 0.0f32;
            for (&a, &e) in actual.iter().zip(expected.iter()) {
                error += f64::from(a - e).powi(2);
                norm += f64::from(e).powi(2);
                max = max.max((a - e).abs());
            }
            let nmse = error / norm.max(f64::MIN_POSITIVE);
            assert!(
                nmse < 1e-4 && max < 0.02,
                "sdpa_tc_few Q={q_len} K={k_len}: NMSE={nmse} max={max}"
            );
        }
    }

    #[test]
    fn gdn_replay_cuda_matches_fused_step() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        let dtype = crate::array::DType::BFloat16;
        let f32_dt = crate::array::DType::Float32;
        for (hk, tiled) in [(48i64, 0i32), (16, 1)] {
            let q = MxArray::random_normal(&[1, 8, hk, 128], 0.0, 0.2, Some(dtype)).unwrap();
            let k = MxArray::random_normal(&[1, 8, hk, 128], 0.0, 0.2, Some(dtype)).unwrap();
            let v = MxArray::random_normal(&[1, 8, 48, 128], 0.0, 0.2, Some(dtype)).unwrap();
            let g = MxArray::full(&[1, 8, 48], Either::A(0.9), Some(f32_dt)).unwrap();
            let beta = MxArray::full(&[1, 8, 48], Either::A(0.3), Some(dtype)).unwrap();
            let state = MxArray::random_normal(&[1, 48, 128, 128], 0.0, 0.1, Some(f32_dt)).unwrap();
            let z = MxArray::random_normal(&[1, 5, 48 * 128], 0.0, 0.2, Some(dtype)).unwrap();
            let w = MxArray::ones(&[128], Some(dtype)).unwrap();
            let mut replay_state = std::ptr::null_mut();
            let ok = unsafe {
                sys::mlx_gdn_replay_cuda(
                    k.as_raw_ptr(),
                    v.as_raw_ptr(),
                    g.as_raw_ptr(),
                    beta.as_raw_ptr(),
                    state.as_raw_ptr(),
                    5,
                    tiled,
                    &mut replay_state,
                )
            };
            assert!(ok && !replay_state.is_null());
            let got = MxArray::from_handle(replay_state, "gdn_replay_cuda").unwrap();
            let mut step_out = std::ptr::null_mut();
            let mut step_state = std::ptr::null_mut();
            let ok2 = unsafe {
                sys::mlx_gdn_fused_step_cuda(
                    q.slice_axis(1, 0, 5).unwrap().as_raw_ptr(),
                    k.slice_axis(1, 0, 5).unwrap().as_raw_ptr(),
                    v.slice_axis(1, 0, 5).unwrap().as_raw_ptr(),
                    g.slice_axis(1, 0, 5).unwrap().as_raw_ptr(),
                    beta.slice_axis(1, 0, 5).unwrap().as_raw_ptr(),
                    state.as_raw_ptr(),
                    z.as_raw_ptr(),
                    w.as_raw_ptr(),
                    1e-6,
                    tiled,
                    std::ptr::null_mut(),
                    &mut step_out,
                    &mut step_state,
                )
            };
            assert!(ok2 && !step_state.is_null());
            let _out = MxArray::from_handle(step_out, "gdn_step_out").unwrap();
            let expected = MxArray::from_handle(step_state, "gdn_step_state").unwrap();
            got.eval();
            expected.eval();
            assert_eq!(
                got.to_float32().unwrap().as_ref(),
                expected.to_float32().unwrap().as_ref(),
                "gdn_replay_cuda must be bit-identical to gdn_fused_step_cuda (hk={hk}, tiled={tiled})"
            );
        }
    }

    #[test]
    fn gdn_prepare_cuda_matches_conv_prep() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        let bf16 = crate::array::DType::BFloat16;
        let f32_dt = crate::array::DType::Float32;
        let t = 8i64;
        let qkv = MxArray::random_normal(&[1, t, 10240], 0.0, 0.3, Some(bf16)).unwrap();
        let a = MxArray::random_normal(&[1, t, 48], 0.0, 0.5, Some(bf16)).unwrap();
        let b = MxArray::random_normal(&[1, t, 48], 0.0, 0.5, Some(bf16)).unwrap();
        let conv = MxArray::random_normal(&[10240, 4], 0.0, 0.2, Some(f32_dt)).unwrap();
        let history = MxArray::random_normal(&[3, 10240], 0.0, 0.3, Some(bf16)).unwrap();
        let scale = MxArray::full(&[48], Either::A(-0.5), Some(f32_dt)).unwrap();
        let dt = MxArray::full(&[48], Either::A(0.1), Some(f32_dt)).unwrap();
        let mut outs = [std::ptr::null_mut(); 6];
        let ok = unsafe {
            sys::mlx_gdn_prepare_cuda(
                qkv.as_raw_ptr(),
                a.as_raw_ptr(),
                b.as_raw_ptr(),
                conv.as_raw_ptr(),
                history.as_raw_ptr(),
                scale.as_raw_ptr(),
                dt.as_raw_ptr(),
                true,
                true,
                outs.as_mut_ptr(),
            )
        };
        assert!(ok);
        let pq = MxArray::from_handle(outs[0], "q").unwrap();
        let pk = MxArray::from_handle(outs[1], "k").unwrap();
        let pv = MxArray::from_handle(outs[2], "v").unwrap();
        let pdecay = MxArray::from_handle(outs[3], "decay").unwrap();
        let pbeta = MxArray::from_handle(outs[4], "beta").unwrap();
        let phist = MxArray::from_handle(outs[5], "hist").unwrap();
        MxArray::eval_arrays(&[&pq, &pk, &pv, &pdecay, &pbeta, &phist]).unwrap();

        // Reference via standard ops:
        let win = MxArray::concatenate(&history.reshape(&[1, 3, 10240]).unwrap(), &qkv, 1).unwrap();
        let ref_hist = win
            .slice_axis(1, t, t + 3)
            .unwrap()
            .squeeze(Some(&[0]))
            .unwrap();
        ref_hist.eval();
        assert_eq!(
            phist.to_uint16_native().unwrap(),
            ref_hist.to_uint16_native().unwrap(),
            "next_history must be bit-identical"
        );
        // Reference gates:
        let ax = a.astype(f32_dt).unwrap().add(&dt).unwrap();
        let sp = ax
            .maximum(&MxArray::scalar_float(0.0).unwrap())
            .unwrap()
            .add(
                &ax.abs()
                    .unwrap()
                    .negative()
                    .unwrap()
                    .exp()
                    .unwrap()
                    .add_scalar(1.0)
                    .unwrap()
                    .log()
                    .unwrap(),
            )
            .unwrap();
        let ref_decay = sp.mul(&scale).unwrap().exp().unwrap();
        let ref_beta = Activations::sigmoid(&b.astype(f32_dt).unwrap())
            .unwrap()
            .astype(bf16)
            .unwrap();
        MxArray::eval_arrays(&[&ref_decay, &ref_beta]).unwrap();
        let max_d = pdecay
            .to_float32()
            .unwrap()
            .iter()
            .zip(ref_decay.to_float32().unwrap().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let max_b = pbeta
            .to_float32()
            .unwrap()
            .iter()
            .zip(ref_beta.to_float32().unwrap().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-5, "decay mismatch: {max_d}");
        assert!(max_b < 1e-2, "beta mismatch: {max_b}");

        // Reference 4-tap depthwise conv + SiLU + norm_qk:
        let win_f32 = win.astype(f32_dt).unwrap();
        let mut conv_acc = MxArray::zeros(&[1, t, 10240], Some(f32_dt)).unwrap();
        for tap in 0..4i64 {
            let x_tap = win_f32.slice_axis(1, tap, tap + t).unwrap();
            let w_tap = conv
                .slice_axis(1, tap, tap + 1)
                .unwrap()
                .reshape(&[1, 1, 10240])
                .unwrap();
            conv_acc = conv_acc.add(&x_tap.mul(&w_tap).unwrap()).unwrap();
        }
        let conv_out = conv_acc.astype(bf16).unwrap();
        let silu = conv_out
            .mul(&Activations::sigmoid(&conv_out).unwrap())
            .unwrap();
        let parts = silu.split_sections(&[2048, 4096], 2).unwrap();
        let ref_v = parts[2].reshape(&[1, t, 48, 128]).unwrap();
        let k_raw = parts[1].reshape(&[1, t, 16, 128]).unwrap();
        let q_raw = parts[0].reshape(&[1, t, 16, 128]).unwrap();
        let w_k = MxArray::full(&[128], Either::A(128.0f64.powf(-0.5)), Some(bf16)).unwrap();
        let w_q = MxArray::full(&[128], Either::A(128.0f64.powf(-1.0)), Some(bf16)).unwrap();
        let ref_k = MxArray::from_handle(
            unsafe { sys::mlx_fast_rms_norm(k_raw.as_raw_ptr(), w_k.as_raw_ptr(), 1e-6) },
            "rms_k",
        )
        .unwrap();
        let ref_q = MxArray::from_handle(
            unsafe { sys::mlx_fast_rms_norm(q_raw.as_raw_ptr(), w_q.as_raw_ptr(), 1e-6) },
            "rms_q",
        )
        .unwrap();
        MxArray::eval_arrays(&[&ref_q, &ref_k, &ref_v]).unwrap();
        for (name, got_a, ref_a) in [("q", &pq, &ref_q), ("k", &pk, &ref_k), ("v", &pv, &ref_v)] {
            let a_v = got_a.to_float32().unwrap();
            let e_v = ref_a.to_float32().unwrap();
            let mut err = 0.0f64;
            let mut norm = 0.0f64;
            for (&x, &y) in a_v.iter().zip(e_v.iter()) {
                err += f64::from(x - y).powi(2);
                norm += f64::from(y).powi(2);
            }
            let nmse = err / norm.max(f64::MIN_POSITIVE);
            assert!(nmse < 1e-4, "gdn_prepare_cuda {name} NMSE={nmse}");
        }
    }

    #[test]
    fn kv_store_rows_cuda_in_place_matches_slice_update() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        let bf16 = crate::array::DType::BFloat16;
        let k_buf = MxArray::zeros(&[1, 4, 128, 256], Some(bf16)).unwrap();
        let v_buf = MxArray::zeros(&[1, 4, 128, 256], Some(bf16)).unwrap();
        let mut k_ref = k_buf.deep_copy().unwrap();
        let mut v_ref = v_buf.deep_copy().unwrap();
        let k_new = MxArray::random_normal(&[1, 4, 8, 256], 0.0, 0.3, Some(bf16)).unwrap();
        let v_new = MxArray::random_normal(&[1, 4, 8, 256], 0.0, 0.3, Some(bf16)).unwrap();
        MxArray::eval_arrays(&[&k_buf, &v_buf, &k_ref, &v_ref, &k_new, &v_new]).unwrap();

        let dst = [k_buf.as_raw_ptr(), v_buf.as_raw_ptr()];
        let src = [k_new.as_raw_ptr(), v_new.as_raw_ptr()];
        let offsets = [37i32, 37i32];
        let mut out = [std::ptr::null_mut(); 2];
        let ok = unsafe {
            sys::mlx_kv_store_rows(
                2,
                dst.as_ptr(),
                src.as_ptr(),
                offsets.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        assert!(ok && !out[0].is_null() && !out[1].is_null());
        let k_got = MxArray::from_handle(out[0], "k_got").unwrap();
        let v_got = MxArray::from_handle(out[1], "v_got").unwrap();
        k_ref.slice_assign_axis_inplace(2, 37, 45, &k_new).unwrap();
        v_ref.slice_assign_axis_inplace(2, 37, 45, &v_new).unwrap();
        MxArray::eval_arrays(&[&k_got, &v_got, &k_ref, &v_ref]).unwrap();
        assert_eq!(
            k_got.to_uint16_native().unwrap(),
            k_ref.to_uint16_native().unwrap()
        );
        assert_eq!(
            v_got.to_uint16_native().unwrap(),
            v_ref.to_uint16_native().unwrap()
        );
        assert!(unsafe { sys::mlx_array_aliases(k_got.as_raw_ptr(), k_buf.as_raw_ptr()) });
        assert!(unsafe { sys::mlx_array_aliases(v_got.as_raw_ptr(), v_buf.as_raw_ptr()) });
    }

    #[test]
    fn sdpa_tc_few_d128_masked_cuda_matches_sdpa() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        let bf16 = crate::array::DType::BFloat16;
        let scale = 1.0f32 / 128.0f32.sqrt();
        let q = MxArray::random_normal(&[1, 32, 8, 128], 0.0, 0.2, Some(bf16)).unwrap();
        let k = MxArray::random_normal(&[1, 8, 2056, 128], 0.0, 0.2, Some(bf16)).unwrap();
        let v = MxArray::random_normal(&[1, 8, 2056, 128], 0.0, 0.2, Some(bf16)).unwrap();
        // Unmasked non-causal
        let got_unmasked = MxArray::from_handle(
            unsafe {
                sys::mlx_sdpa_tc_few_masked_cuda(
                    q.as_raw_ptr(),
                    k.as_raw_ptr(),
                    v.as_raw_ptr(),
                    std::ptr::null_mut(),
                    scale,
                    false,
                )
            },
            "sdpa_d128_unmasked",
        )
        .unwrap();
        let ref_unmasked = crate::array::attention::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            f64::from(scale),
            None,
        )
        .unwrap();
        MxArray::eval_arrays(&[&got_unmasked, &ref_unmasked]).unwrap();
        // Masked ring window [1, 1, 8, 2056] bool
        let mut vis = vec![0u8; 8 * 2056];
        for r in 0..8 {
            for c in 0..2056 {
                vis[r * 2056 + c] = u8::from(c >= r && c < 2048 + r);
            }
        }
        let mask = MxArray::from_uint8(&vis, &[1, 1, 8, 2056])
            .unwrap()
            .not_equal(&MxArray::from_uint8(&[0], &[1]).unwrap())
            .unwrap();
        let got_masked = MxArray::from_handle(
            unsafe {
                sys::mlx_sdpa_tc_few_masked_cuda(
                    q.as_raw_ptr(),
                    k.as_raw_ptr(),
                    v.as_raw_ptr(),
                    mask.as_raw_ptr(),
                    scale,
                    false,
                )
            },
            "sdpa_d128_masked",
        )
        .unwrap();
        let ref_masked = crate::array::attention::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            f64::from(scale),
            Some(&mask),
        )
        .unwrap();
        MxArray::eval_arrays(&[&got_masked, &ref_masked]).unwrap();
        for (label, got, expected) in [
            ("unmasked", &got_unmasked, &ref_unmasked),
            ("masked", &got_masked, &ref_masked),
        ] {
            let a = got.to_float32().unwrap();
            let e = expected.to_float32().unwrap();
            let mut err = 0.0f64;
            let mut norm = 0.0f64;
            for (&x, &y) in a.iter().zip(e.iter()) {
                err += f64::from(x - y).powi(2);
                norm += f64::from(y).powi(2);
            }
            let nmse = err / norm.max(f64::MIN_POSITIVE);
            assert!(nmse < 1e-4, "sdpa_d128 {label}: NMSE={nmse}");
        }
    }

    #[test]
    fn q4k_verify_matches_naive_and_decode_releases_dense_weight() {
        if crate::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return;
        }
        let packed = (0..64)
            .map(|i| 0x0123_4567u32.wrapping_mul(i + 1) ^ 0x5a5a_5a5a)
            .collect::<Vec<_>>();
        let weight = MxArray::from_uint32(&packed, &[2, 32]).unwrap();
        let scales = MxArray::from_uint8(&[1u8; 32], &[2, 16]).unwrap();
        let bias_values = vec![half::f16::from_f32(0.01).to_bits(); 4];
        let biases = MxArray::from_float16(&bias_values, &[2, 2]).unwrap();
        let linear = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            4,
            "q4k".to_string(),
        );
        let x = MxArray::random_normal(&[1, 8, 256], 0.0, 0.1, Some(crate::array::DType::BFloat16))
            .unwrap();
        let mode = CString::new("q4k").unwrap();
        let reference = MxArray::from_handle(
            unsafe {
                sys::mlx_quantized_matmul(
                    x.handle.0,
                    weight.handle.0,
                    scales.handle.0,
                    biases.handle.0,
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                )
            },
            "q4k verify reference",
        )
        .unwrap();
        let got = linear.forward(&x).unwrap();
        assert!(linear.cuda_dense_prefill_resident());
        let diff = max_abs_diff(&got, &reference);
        assert!(diff < 0.05, "dense Q4_K verify: max abs diff {diff}");

        let decode = linear.forward(&x.slice_axis(1, 0, 1).unwrap()).unwrap();
        decode.eval();
        assert!(!linear.cuda_dense_prefill_resident());
    }

    #[test]
    fn q5k_large_prefill_matches_naive_and_decode_releases_dense_weight() {
        if crate::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return;
        }
        let packed = (0..80)
            .map(|i| 0x0123_4567u32.wrapping_mul(i + 1) ^ 0x5a5a_5a5a)
            .collect::<Vec<_>>();
        let weight = MxArray::from_uint32(&packed, &[2, 40]).unwrap();
        let scales = MxArray::from_uint8(&[1u8; 32], &[2, 16]).unwrap();
        let bias_values = vec![half::f16::from_f32(0.01).to_bits(); 4];
        let biases = MxArray::from_float16(&bias_values, &[2, 2]).unwrap();
        let mut linear = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            5,
            "q5k".to_string(),
        );
        linear.finalize_packed_q_gate_block(1, 1).unwrap();
        let x =
            MxArray::random_normal(&[1, 16, 256], 0.0, 0.1, Some(crate::array::DType::BFloat16))
                .unwrap();
        let mode = CString::new("q5k").unwrap();
        let reference = MxArray::from_handle(
            unsafe {
                sys::mlx_quantized_matmul(
                    x.handle.0,
                    weight.handle.0,
                    scales.handle.0,
                    biases.handle.0,
                    true,
                    32,
                    5,
                    mode.as_ptr(),
                )
            },
            "q5k naive reference",
        )
        .unwrap();
        let got = linear.forward(&x).unwrap();
        assert!(linear.cuda_dense_prefill_resident());
        let diff = max_abs_diff(&got, &reference);
        assert!(
            diff < 0.05,
            "dense prefill vs naive Q5_K: max abs diff {diff}"
        );

        let verify_input = x.slice_axis(1, 0, 8).unwrap();
        let verify_reference = MxArray::from_handle(
            unsafe {
                sys::mlx_quantized_matmul(
                    verify_input.handle.0,
                    weight.handle.0,
                    scales.handle.0,
                    biases.handle.0,
                    true,
                    32,
                    5,
                    mode.as_ptr(),
                )
            },
            "q5k verify reference",
        )
        .unwrap();
        let verify = linear.forward(&verify_input).unwrap();
        assert!(linear.cuda_dense_prefill_resident());
        let verify_diff = max_abs_diff(&verify, &verify_reference);
        assert!(
            verify_diff < 0.05,
            "dense 8-row verify vs naive Q5_K: max abs diff {verify_diff}"
        );

        let decode = linear.forward(&x.slice_axis(1, 0, 1).unwrap()).unwrap();
        decode.eval();
        assert!(!linear.cuda_dense_prefill_resident());
    }
}

#[cfg(test)]
mod affine_dtype_tests {
    use super::*;
    use crate::array::DType;

    #[test]
    fn affine_q4_forward_restores_bfloat16_after_additive_bias() {
        let input =
            MxArray::from_bfloat16(&[half::bf16::from_f32(0.5).to_bits(); 32], &[1, 32]).unwrap();
        let weight = MxArray::from_uint32(&[0x7654_3210; 4], &[1, 4]).unwrap();
        let scales =
            MxArray::from_float16(&[half::f16::from_f32(0.03125).to_bits()], &[1, 1]).unwrap();
        let biases =
            MxArray::from_float16(&[half::f16::from_f32(-0.25).to_bits()], &[1, 1]).unwrap();
        let additive_bias = MxArray::from_float32(&[0.00390625], &[1]).unwrap();

        let raw_handle = unsafe {
            sys::mlx_quantized_matmul(
                input.as_raw_ptr(),
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                true,
                32,
                4,
                c"affine".as_ptr(),
            )
        };
        let raw = MxArray::from_handle(raw_handle, "test_raw_affine_qmm").unwrap();
        assert_eq!(raw.dtype().unwrap(), DType::Float32);
        let expected = raw
            .add(&additive_bias)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let linear = QuantizedLinear::new(
            weight,
            scales,
            Some(biases),
            Some(additive_bias),
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let actual = linear.forward(&input).unwrap();
        assert_eq!(actual.dtype().unwrap(), DType::BFloat16);
        actual.eval();
        expected.eval();
        assert_eq!(
            actual.to_uint16_native().unwrap(),
            expected.to_uint16_native().unwrap(),
            "the additive bias must be applied before the projection-boundary cast"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mixed_affine_qmv_matches_promoted_qmm_with_unrounded_sidecars() {
        if !unsafe { sys::mlx_metal_is_available() } {
            return;
        }
        // FP16 scales deliberately include values BF16 cannot represent.
        // Performance measurements use the recorded agent session, separately.
        for k in [32, 256, 512, 1024, 2048] {
            let n = 24;
            let x: Vec<u16> = (0..k)
                .map(|i| half::bf16::from_f32(((i * 17 % 101) as f32 - 50.0) / 32.0).to_bits())
                .collect();
            let x = MxArray::from_bfloat16(&x, &[1, 1, k]).unwrap();
            let w: Vec<u32> = (0..n * k / 8)
                .map(|i| (i as u32).wrapping_mul(0x9e3779b9))
                .collect();
            let w = MxArray::from_uint32(&w, &[n, k / 8]).unwrap();
            let scales: Vec<u16> = (0..n * k / 32)
                .map(|i| half::f16::from_f32(((i * 7 % 23) as f32 - 11.0) * 0.001003).to_bits())
                .collect();
            let scales = MxArray::from_float16(&scales, &[n, k / 32]).unwrap();
            let biases = scales.mul_scalar(-8.0).unwrap();
            for dtype in [DType::Float16, DType::Float32] {
                let s = scales.astype(dtype).unwrap();
                let b = biases.astype(dtype).unwrap();
                let raw = unsafe {
                    sys::mlx_quantized_matmul(
                        x.handle.0,
                        w.handle.0,
                        s.handle.0,
                        b.handle.0,
                        true,
                        32,
                        4,
                        c"affine".as_ptr(),
                    )
                };
                let expected = MxArray::from_handle(raw, "qmm reference")
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let expected_vals = expected.to_float32().unwrap();

                let linear = QuantizedLinear::new(
                    w.clone(),
                    s.clone(),
                    Some(b.clone()),
                    None,
                    32,
                    4,
                    DEFAULT_QUANT_MODE.to_string(),
                );
                let forward_got = linear.forward(&x).unwrap();
                assert_eq!(forward_got.dtype().unwrap(), DType::BFloat16);
                assert_eq!(
                    forward_got.to_float32().unwrap().as_ref(),
                    expected_vals.as_ref()
                );

                for symmetric in [false, true] {
                    let handle = unsafe {
                        sys::mlx_affine_qmv_bf16(
                            x.handle.0,
                            w.handle.0,
                            s.handle.0,
                            if symmetric {
                                std::ptr::null_mut()
                            } else {
                                b.handle.0
                            },
                        )
                    };
                    let got = MxArray::from_handle(handle, "mixed qmv test").unwrap();
                    assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                    assert_eq!(got.shape().unwrap().to_vec(), vec![1, 1, n]);
                    let got_vals = got.to_float32().unwrap();
                    for (index, (&a, &b)) in got_vals.iter().zip(expected_vals.iter()).enumerate() {
                        assert_eq!(a, b, "K={k} dtype={dtype:?} row={index}");
                    }
                }
            }
        }
    }

    #[test]
    fn affine_q4_forward_preserves_bfloat16_activation_dtype() {
        let input =
            MxArray::from_bfloat16(&[half::bf16::from_f32(0.5).to_bits(); 32], &[1, 32]).unwrap();
        let weight = MxArray::from_uint32(&[0x8888_8888; 4], &[1, 4]).unwrap();
        let scales =
            MxArray::from_float16(&[half::f16::from_f32(0.25).to_bits()], &[1, 1]).unwrap();
        let biases =
            MxArray::from_float16(&[half::f16::from_f32(-2.0).to_bits()], &[1, 1]).unwrap();
        let linear = QuantizedLinear::new(
            weight,
            scales,
            Some(biases),
            None,
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );

        let output = linear.forward(&input).unwrap();
        assert_eq!(output.dtype().unwrap(), DType::BFloat16);
    }
}

#[cfg(test)]
mod q_gate_block_tests {
    use super::*;

    #[test]
    fn q_gate_block_permutation_is_bijective_for_multiple_heads() {
        let permutation = q_gate_block_permutation(3, 2, 12).unwrap();
        assert_eq!(permutation, vec![0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11]);
        let mut sorted = permutation.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..12).collect::<Vec<_>>());

        assert!(q_gate_block_permutation(0, 2, 0).is_err());
        assert!(q_gate_block_permutation(3, 0, 0).is_err());
        assert!(q_gate_block_permutation(3, 2, 11).is_err());
    }

    #[test]
    fn affine_q_gate_block_replaces_every_row_coupled_operand() {
        let h = 3;
        let d = 2;
        let rows = 12i64;
        let permutation = q_gate_block_permutation(h, d, rows).unwrap();
        let weight_values = (0..rows)
            .flat_map(|row| [row as u32 * 10, row as u32 * 10 + 1])
            .collect::<Vec<_>>();
        let scales_values = (0..rows).map(|row| row as f32 + 0.25).collect::<Vec<_>>();
        let quant_bias_values = (0..rows).map(|row| row as f32 + 100.0).collect::<Vec<_>>();
        let bias_values = (0..rows).map(|row| row as f32 + 200.0).collect::<Vec<_>>();

        let weight = MxArray::from_uint32(&weight_values, &[rows, 2]).unwrap();
        let scales = MxArray::from_float32(&scales_values, &[rows, 1]).unwrap();
        let quant_biases = MxArray::from_float32(&quant_bias_values, &[rows, 1]).unwrap();
        let bias = MxArray::from_float32(&bias_values, &[rows]).unwrap();
        let original_ptrs = [
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            quant_biases.as_raw_ptr(),
            bias.as_raw_ptr(),
        ];
        let mut linear = QuantizedLinear::new(
            weight,
            scales,
            Some(quant_biases),
            Some(bias),
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );

        assert!(linear.finalize_packed_q_gate_block(h, d).unwrap());
        assert!(linear.has_q_gate_block_layout());
        assert_ne!(linear.weight.as_raw_ptr(), original_ptrs[0]);
        assert_ne!(linear.scales.as_raw_ptr(), original_ptrs[1]);
        assert_ne!(
            linear.biases.as_ref().unwrap().as_raw_ptr(),
            original_ptrs[2]
        );
        assert_ne!(linear.bias.as_ref().unwrap().as_raw_ptr(), original_ptrs[3]);

        let expected_weight = permutation
            .iter()
            .flat_map(|&row| [row as u32 * 10, row as u32 * 10 + 1])
            .collect::<Vec<_>>();
        let expected_scales = permutation
            .iter()
            .map(|&row| row as f32 + 0.25)
            .collect::<Vec<_>>();
        let expected_quant_biases = permutation
            .iter()
            .map(|&row| row as f32 + 100.0)
            .collect::<Vec<_>>();
        let expected_bias = permutation
            .iter()
            .map(|&row| row as f32 + 200.0)
            .collect::<Vec<_>>();
        assert_eq!(linear.weight.to_uint32().unwrap().to_vec(), expected_weight);
        assert_eq!(
            linear.scales.to_float32().unwrap().to_vec(),
            expected_scales
        );
        assert_eq!(
            linear
                .biases
                .as_ref()
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec(),
            expected_quant_biases
        );
        assert_eq!(
            linear.bias.as_ref().unwrap().to_float32().unwrap().to_vec(),
            expected_bias
        );

        assert!(
            linear.finalize_packed_q_gate_block(h, d).unwrap(),
            "the finalized layout must be idempotent"
        );
    }

    #[test]
    fn q4k_q_gate_block_reorders_different_companion_widths_without_dequantizing() {
        let h = 3;
        let d = 2;
        let rows = 12i64;
        let permutation = q_gate_block_permutation(h, d, rows).unwrap();
        let weight_values = (0..rows)
            .flat_map(|row| [row as u32 * 100, row as u32 * 100 + 1])
            .collect::<Vec<_>>();
        let scales_values = (0..rows)
            .flat_map(|row| {
                [
                    row as u8 * 4,
                    row as u8 * 4 + 1,
                    row as u8 * 4 + 2,
                    row as u8 * 4 + 3,
                ]
            })
            .collect::<Vec<_>>();
        let quant_bias_values = (0..rows)
            .flat_map(|row| [0x3000u16 + row as u16, 0x3400u16 + row as u16])
            .collect::<Vec<_>>();

        let mut linear = QuantizedLinear::new(
            MxArray::from_uint32(&weight_values, &[rows, 2]).unwrap(),
            MxArray::from_uint8(&scales_values, &[rows, 4]).unwrap(),
            Some(MxArray::from_float16(&quant_bias_values, &[rows, 2]).unwrap()),
            None,
            32,
            4,
            "q4k".to_string(),
        );

        assert!(linear.finalize_packed_q_gate_block(h, d).unwrap());
        assert!(linear.has_q_gate_block_layout());
        assert_eq!(linear.weight.dtype().unwrap(), crate::array::DType::Uint32);
        assert_eq!(linear.scales.dtype().unwrap(), crate::array::DType::Uint8);
        assert_eq!(
            linear.biases.as_ref().unwrap().dtype().unwrap(),
            crate::array::DType::Float16
        );

        let expected_weight = permutation
            .iter()
            .flat_map(|&row| [row as u32 * 100, row as u32 * 100 + 1])
            .collect::<Vec<_>>();
        let expected_scales = permutation
            .iter()
            .flat_map(|&row| {
                [
                    row as u8 * 4,
                    row as u8 * 4 + 1,
                    row as u8 * 4 + 2,
                    row as u8 * 4 + 3,
                ]
            })
            .collect::<Vec<_>>();
        let expected_biases = permutation
            .iter()
            .flat_map(|&row| [0x3000u16 + row as u16, 0x3400u16 + row as u16])
            .collect::<Vec<_>>();
        assert_eq!(linear.weight.to_uint32().unwrap().to_vec(), expected_weight);
        assert_eq!(linear.scales.to_uint8().unwrap().to_vec(), expected_scales);
        assert_eq!(
            linear
                .biases
                .as_ref()
                .unwrap()
                .to_uint16_native()
                .unwrap()
                .to_vec(),
            expected_biases
        );
    }

    #[test]
    fn q_gate_block_is_noop_for_non_affine_or_incompatible_operands() {
        let weight = MxArray::from_uint32(&[0; 24], &[12, 2]).unwrap();
        let scales = MxArray::from_float32(&[1.0; 12], &[12, 1]).unwrap();
        let biases = MxArray::from_float32(&[0.0; 12], &[12, 1]).unwrap();

        let mut non_affine = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            4,
            MXFP4_MODE.to_string(),
        );
        let original = non_affine.weight.as_raw_ptr();
        assert!(!non_affine.finalize_packed_q_gate_block(3, 2).unwrap());
        assert!(!non_affine.has_q_gate_block_layout());
        assert_eq!(non_affine.weight.as_raw_ptr(), original);

        let mut incompatible = QuantizedLinear::new(
            weight,
            MxArray::from_float32(&[1.0; 11], &[11, 1]).unwrap(),
            Some(biases),
            None,
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let original = incompatible.weight.as_raw_ptr();
        assert!(!incompatible.finalize_packed_q_gate_block(3, 2).unwrap());
        assert!(!incompatible.has_q_gate_block_layout());
        assert_eq!(incompatible.weight.as_raw_ptr(), original);
    }
}

#[cfg(test)]
mod sym8_tests {
    use super::*;
    use crate::array::DType;
    use std::sync::atomic::Ordering;

    fn gpu_gen() -> i32 {
        unsafe { sys::mlx_gpu_architecture_gen() }
    }

    /// Deterministic pseudo-random integer in `[lo, hi]` (LCG — failures
    /// reproduce exactly). Mirrors the helper in `int8_gemm::tests`.
    fn next_int(state: &mut u64, lo: i32, hi: i32) -> i32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let span = (hi - lo + 1) as u64;
        lo + ((*state >> 33) % span) as i32
    }

    /// Fabricate a synthetic sym8 checkpoint layer: int8 `[N,K]` weight with
    /// integer values in [-127,127] plus positive f32 `[N]` scales, inserted
    /// under `{prefix}.weight` / `{prefix}.scales`.
    fn synth_sym8_params(prefix: &str, n: i64, k: i64, seed: u64) -> HashMap<String, MxArray> {
        let mut state = seed;
        let q: Vec<f32> = (0..n * k)
            .map(|_| next_int(&mut state, -127, 127) as f32)
            .collect();
        let w_i8 = MxArray::from_float32(&q, &[n, k])
            .unwrap()
            .astype(DType::Int8)
            .unwrap();
        let scales: Vec<f32> = (0..n)
            .map(|_| 0.001 + (next_int(&mut state, 1, 1000) as f32) * 1e-5)
            .collect();
        let s_w = MxArray::from_float32(&scales, &[n]).unwrap();
        let mut params = HashMap::new();
        params.insert(format!("{prefix}.weight"), w_i8);
        params.insert(format!("{prefix}.scales"), s_w);
        params
    }

    /// Random bf16 activations `[shape]` in roughly [-2, 2].
    fn synth_x_bf16(shape: &[i64], seed: u64) -> MxArray {
        let mut state = seed;
        let len: i64 = shape.iter().product();
        let v: Vec<f32> = (0..len)
            .map(|_| next_int(&mut state, -2000, 2000) as f32 / 1000.0)
            .collect();
        MxArray::from_float32(&v, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    /// bf16 outputs compared bit-for-bit via the native u16 payload
    /// (no f32 round-trip — see project memory).
    fn assert_bf16_bit_identical(a: &MxArray, b: &MxArray, ctx: &str) {
        a.eval();
        b.eval();
        let av = a.to_uint16_native().unwrap();
        let bv = b.to_uint16_native().unwrap();
        assert_eq!(av.len(), bv.len(), "{ctx}: length mismatch");
        let bad = av.iter().zip(bv.iter()).filter(|(x, y)| x != y).count();
        assert_eq!(bad, 0, "{ctx}: {bad}/{} bf16 words differ", av.len());
    }

    /// GATE (a): M=1 routes the QMV kernel, M=512 routes the GEMM kernel, and
    /// each output is bit-for-bit identical to calling the matching
    /// `int8_gemm` reference op directly with the layer's own operands.
    #[test]
    fn sym8_forward_routes_qmv_at_m1_gemm_at_m512_bit_exact() {
        if gpu_gen() < 17 {
            eprintln!(
                "[sym8] SKIP: gpu gen {} < 17 (int8 kernels need M5+)",
                gpu_gen()
            );
            return;
        }
        let (n, k) = (48i64, 64i64); // K % 16 == 0
        let params = synth_sym8_params("test_layer", n, k, 0x5197_0001);
        let ql = try_build_sym8_quantized_linear(&params, "test_layer")
            .expect("builder must succeed on a well-formed sym8 layer")
            .expect("scales present => Some");
        assert_eq!(ql.mode(), SYM8_MODE);
        let (w_nk, s_w) = ql.sym8_operands().expect("sym8 operands present");
        assert_eq!(
            w_nk.as_raw_ptr(),
            params.get("test_layer.weight").unwrap().as_raw_ptr(),
            "builder must retain the checkpoint-native [N,K] allocation",
        );

        // --- M=1 → QMV ---
        let x1 = synth_x_bf16(&[1, k], 0xaaaa_0001);
        let qmv_before = SYM8_QMV_CALLS.load(Ordering::Relaxed);
        let gemm_before = SYM8_GEMM_CALLS.load(Ordering::Relaxed);
        let y1 = ql.forward(&x1).unwrap();
        assert_eq!(
            SYM8_QMV_CALLS.load(Ordering::Relaxed),
            qmv_before + 1,
            "M=1 must route the QMV kernel"
        );
        assert_eq!(
            SYM8_GEMM_CALLS.load(Ordering::Relaxed),
            gemm_before,
            "M=1 must NOT route the GEMM kernel"
        );
        let y1_ref = int8_gemm::int8_w8a16_qmv_nk(&x1, w_nk, s_w).unwrap();
        assert_bf16_bit_identical(&y1, &y1_ref, "M=1 qmv parity");

        // --- M=2 still QMV (decode-dispatch upper bound) ---
        let x2 = synth_x_bf16(&[2, k], 0xaaaa_0002);
        let qmv_before = SYM8_QMV_CALLS.load(Ordering::Relaxed);
        ql.forward(&x2).unwrap().eval();
        assert_eq!(SYM8_QMV_CALLS.load(Ordering::Relaxed), qmv_before + 1);

        // --- M=3 first GEMM M ---
        let x3 = synth_x_bf16(&[3, k], 0xaaaa_0003);
        let gemm_before = SYM8_GEMM_CALLS.load(Ordering::Relaxed);
        ql.forward(&x3).unwrap().eval();
        assert_eq!(SYM8_GEMM_CALLS.load(Ordering::Relaxed), gemm_before + 1);

        // --- M=512 (prefill, 3-D input [B, S, K]) → GEMM ---
        let x512 = synth_x_bf16(&[4, 128, k], 0xaaaa_0512);
        let qmv_before = SYM8_QMV_CALLS.load(Ordering::Relaxed);
        let gemm_before = SYM8_GEMM_CALLS.load(Ordering::Relaxed);
        let y512 = ql.forward(&x512).unwrap();
        assert_eq!(
            SYM8_GEMM_CALLS.load(Ordering::Relaxed),
            gemm_before + 1,
            "M=512 must route the GEMM kernel"
        );
        assert_eq!(
            SYM8_QMV_CALLS.load(Ordering::Relaxed),
            qmv_before,
            "M=512 must NOT route the QMV kernel"
        );
        assert_eq!(y512.shape().unwrap().to_vec(), vec![4, 128, n]);
        let x512_2d = x512.reshape(&[512, k]).unwrap();
        let y512_ref = int8_gemm::int8_w8a8_matmul_nk(&x512_2d, w_nk, s_w)
            .unwrap()
            .reshape(&[4, 128, n])
            .unwrap();
        assert_bf16_bit_identical(&y512, &y512_ref, "M=512 gemm parity");
    }

    /// Additive linear bias is applied after the int8 kernel.
    #[test]
    fn sym8_forward_applies_linear_bias() {
        if gpu_gen() < 17 {
            eprintln!("[sym8] SKIP: gpu gen {} < 17", gpu_gen());
            return;
        }
        let (n, k) = (32i64, 64i64);
        let params = synth_sym8_params("biased", n, k, 0x5197_0002);
        let weight = params.get("biased.weight").unwrap().clone();
        let scales = params.get("biased.scales").unwrap().clone();
        let bias = synth_x_bf16(&[n], 0xbbbb_0001);
        let ql = QuantizedLinear::new_sym8(weight.clone(), scales.clone(), Some(bias.clone()));
        let x = synth_x_bf16(&[1, k], 0xbbbb_0002);
        let y = ql.forward(&x).unwrap();
        let y_ref = int8_gemm::int8_w8a16_qmv_nk(&x, &weight, &scales)
            .unwrap()
            .add(&bias)
            .unwrap();
        assert_bf16_bit_identical(&y, &y_ref, "bias add parity");
    }

    /// Load-time fail-loud contract: every malformed sym8 layer is an `Err`
    /// (never a silent `None` fallback), while a genuinely-absent sidecar is
    /// `Ok(None)`.
    #[test]
    fn sym8_builder_fail_loud_contract() {
        if gpu_gen() < 17 && !crate::accelerator::cuda_sym8_available() {
            eprintln!(
                "[sym8] SKIP: gpu gen {} < 17 and CUDA SM >= 8.0 unavailable (builder gen-gate untestable)",
                gpu_gen()
            );
            return;
        }
        let (n, k) = (16i64, 32i64);

        // Missing .scales → Ok(None) (bf16-fallback layer in a sym8 checkpoint).
        let mut p = synth_sym8_params("l", n, k, 1);
        p.remove("l.scales");
        assert!(matches!(try_build_sym8_quantized_linear(&p, "l"), Ok(None)));

        // .scales present but .weight missing → Err.
        let mut p = synth_sym8_params("l", n, k, 2);
        p.remove("l.weight");
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());

        // Unexpected .biases sidecar → Err.
        let mut p = synth_sym8_params("l", n, k, 3);
        let zeros = vec![0.0f32; n as usize];
        p.insert(
            "l.biases".into(),
            MxArray::from_float32(&zeros, &[n]).unwrap(),
        );
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());

        // Non-int8 weight dtype → Err.
        let mut p = synth_sym8_params("l", n, k, 4);
        let w_f = p.get("l.weight").unwrap().astype(DType::Float32).unwrap();
        p.insert("l.weight".into(), w_f);
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());

        // K % 16 != 0 → Err.
        let p = synth_sym8_params("l", n, 24, 5);
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());

        // Non-f32 scales dtype → Err.
        let mut p = synth_sym8_params("l", n, k, 6);
        let s_b = p.get("l.scales").unwrap().astype(DType::BFloat16).unwrap();
        p.insert("l.scales".into(), s_b);
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());

        // Scales length != N → Err.
        let mut p = synth_sym8_params("l", n, k, 7);
        let short_scales = vec![0.001f32; (n - 1) as usize];
        p.insert(
            "l.scales".into(),
            MxArray::from_float32(&short_scales, &[n - 1]).unwrap(),
        );
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());
    }
}

#[cfg(test)]
mod fp8_activation_tests {
    use super::*;
    use crate::array::DType;
    use crate::quant::fp8_activation::fp8_fake_quant;

    /// Deterministic LCG float in `[-2, 2]` (failures reproduce exactly).
    fn next_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*state >> 40) & 0xFFFF) as f32 / 65535.0; // [0, 1]
        u * 4.0 - 2.0
    }

    /// MXFP8-quantize a 2D bf16 weight, returning `(packed_weight, uint8 scales)`
    /// (mxfp8 has no biases) — mirrors the embedding-test helper.
    fn quantize_mxfp8(weight: &MxArray) -> (MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                c"mxfp8".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize mxfp8 failed");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
        )
    }

    /// A fresh mxfp8 `QuantizedLinear` over shared (cloned) packed operands, so
    /// the same weights back every instance in one test (`with_input_amax`
    /// consumes `self`, so each variant needs its own struct).
    fn make_mxfp8_linear(w_q: &MxArray, scales: &MxArray) -> QuantizedLinear {
        QuantizedLinear::new(
            w_q.clone(),
            scales.clone(),
            None,
            None,
            MXFP8_GROUP_SIZE,
            MXFP8_BITS,
            MXFP8_MODE.to_string(),
        )
    }

    /// MXFP4-quantize a 2D bf16 weight, returning `(packed_weight, uint8 E2M1
    /// scales)` (mxfp4 has no biases) — mirrors [`quantize_mxfp8`] with the
    /// mxfp4 mode / group_size / bits. Used to build a NON-mxfp8 projection for
    /// the negative gate test.
    fn quantize_mxfp4(weight: &MxArray) -> (MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                MXFP4_GROUP_SIZE,
                MXFP4_BITS,
                c"mxfp4".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize mxfp4 failed");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
        )
    }

    /// A fresh mxfp4 `QuantizedLinear` over shared (cloned) packed operands
    /// (`with_input_amax` consumes `self`, so each variant needs its own
    /// struct).
    fn make_mxfp4_linear(w_q: &MxArray, scales: &MxArray) -> QuantizedLinear {
        QuantizedLinear::new(
            w_q.clone(),
            scales.clone(),
            None,
            None,
            MXFP4_GROUP_SIZE,
            MXFP4_BITS,
            MXFP4_MODE.to_string(),
        )
    }

    /// Assert two bf16 outputs are byte-for-byte identical via their native u16
    /// payload (no f32 round-trip — see project memory: an f32 cast can hide a
    /// 1-ULP bf16 divergence).
    fn assert_bf16_bit_identical(a: &MxArray, b: &MxArray, ctx: &str) {
        a.eval();
        b.eval();
        let av = a.to_uint16_native().unwrap();
        let bv = b.to_uint16_native().unwrap();
        assert_eq!(av.len(), bv.len(), "{ctx}: length mismatch");
        let bad = av.iter().zip(bv.iter()).filter(|(x, y)| x != y).count();
        assert_eq!(bad, 0, "{ctx}: {bad}/{} bf16 words differ", av.len());
    }

    fn to_f32(a: &MxArray) -> Vec<f32> {
        a.astype(DType::Float32)
            .expect("astype f32")
            .to_float32()
            .expect("to_float32")
            .to_vec()
    }

    /// Max absolute elementwise difference between two same-shape arrays.
    fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
        let av = to_f32(a);
        let bv = to_f32(b);
        assert_eq!(av.len(), bv.len(), "shape mismatch in max_abs_diff");
        av.iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// The mxfp8 forward fake-quantizes its activation input to per-tensor E4M3
    /// when `input_amax` is set: the output matches a "fake-quant x then the
    /// same matmul" reference, and differs from the `input_amax == None`
    /// (bf16-activation) baseline. Proves Task 4's forward routing.
    #[test]
    fn forward_applies_fp8_fake_quant_when_amax_present() {
        let (n, k) = (32i64, 64i64); // k % MXFP8_GROUP_SIZE == 0
        let mut state = 0x0F80_1234u64;

        // Random bf16 weight [N, K], mxfp8-quantized.
        let wv: Vec<f32> = (0..n * k).map(|_| next_f32(&mut state)).collect();
        let w_bf16 = MxArray::from_float32(&wv, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (w_q, scales) = quantize_mxfp8(&w_bf16);

        // Random bf16 activations [M, K] spanning [-2, 2] so amax=2.0 pushes
        // magnitudes to the top of the E4M3 grid (meaningful quant error).
        let m = 4i64;
        let xv: Vec<f32> = (0..m * k).map(|_| next_f32(&mut state)).collect();
        let x = MxArray::from_float32(&xv, &[m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // Baseline: input_amax = None (bf16 activations, current behaviour).
        let base = make_mxfp8_linear(&w_q, &scales).forward(&x).unwrap();

        // amax path: forward should fake-quant x internally.
        let got = make_mxfp8_linear(&w_q, &scales)
            .with_input_amax(Some(2.0))
            .forward(&x)
            .unwrap();

        // Reference: fake-quant x explicitly, then the plain (None) matmul.
        let xq = fp8_fake_quant(&x, 2.0).unwrap();
        let want = make_mxfp8_linear(&w_q, &scales).forward(&xq).unwrap();

        let d_got_want = max_abs_diff(&got, &want);
        assert!(
            d_got_want <= 1e-3,
            "amax forward must equal fake-quant-then-matmul reference; max|Δ|={d_got_want}"
        );

        let d_got_base = max_abs_diff(&got, &base);
        assert!(
            d_got_base > 1e-3,
            "amax path must change the output vs the None baseline; max|Δ|={d_got_base}"
        );
    }

    /// Invariant guard: a projection outside the static-FP8 weight shapes that
    /// erroneously carries a positive `input_amax` must NOT fake-quant — its
    /// forward is byte-identical to `input_amax == None`.
    ///
    /// RED without the `&& admits_static_fp8_activation()` guard.
    #[test]
    fn forward_ignores_input_amax_on_non_mxfp8() {
        let (n, k) = (32i64, 64i64); // k % MXFP4_GROUP_SIZE == 0
        let mut state = 0x4F40_9AB1u64;

        // Random bf16 weight [N, K], mxfp4-quantized (a NON-mxfp8 projection —
        // stands in for the mxfp4 FFN / affine / lm_head paths).
        let wv: Vec<f32> = (0..n * k).map(|_| next_f32(&mut state)).collect();
        let w_bf16 = MxArray::from_float32(&wv, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (w_q, scales) = quantize_mxfp4(&w_bf16);

        // Random bf16 activations [M, K] spanning [-2, 2] so an amax=2.0
        // fake-quant WOULD visibly perturb them if it were (wrongly) applied.
        let m = 4i64;
        let xv: Vec<f32> = (0..m * k).map(|_| next_f32(&mut state)).collect();
        let x = MxArray::from_float32(&xv, &[m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // Baseline: input_amax = None (bf16 activations).
        let base = make_mxfp4_linear(&w_q, &scales).forward(&x).unwrap();

        // Erroneous amax on a non-mxfp8 mode: the mode guard must ignore it, so
        // forward stays byte-identical to the None baseline.
        let got = make_mxfp4_linear(&w_q, &scales)
            .with_input_amax(Some(2.0))
            .forward(&x)
            .unwrap();

        assert_bf16_bit_identical(
            &got,
            &base,
            "non-mxfp8 projection with erroneous input_amax must NOT fake-quant",
        );
    }

    /// The calibration tap records the raw `max|x|` for an mxfp8 projection when
    /// the CURRENT thread is armed, bucketed by `amax_key`. A NON-mxfp8
    /// projection records nothing (mode gate), and a disarmed thread records
    /// nothing (arm gate). Proves Task 5's forward tap.
    #[test]
    fn forward_tap_records_max_abs_for_mxfp8() {
        use crate::calibration::activation_amax::{ActivationAmaxCollector, CALIB_TEST_LOCK};

        // Serialize against every other test that records into the shared
        // running-max map (this file's tap tests + the calibration module tests).
        let _g = CALIB_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ActivationAmaxCollector::disarm_current_thread();
        let _ = ActivationAmaxCollector::take();

        let (n, k) = (32i64, 64i64); // k % MXFP8_GROUP_SIZE == 0
        let mut state = 0x7A9_0055u64;

        let wv: Vec<f32> = (0..n * k).map(|_| next_f32(&mut state)).collect();
        let w_bf16 = MxArray::from_float32(&wv, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (w_q, scales) = quantize_mxfp8(&w_bf16);

        let m = 4i64;
        let xv: Vec<f32> = (0..m * k).map(|_| next_f32(&mut state)).collect();
        let x = MxArray::from_float32(&xv, &[m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        // Expected max|x| computed from the bf16-rounded values (read back via
        // to_f32), independent of the tap's abs->max->item path.
        let expected = to_f32(&x).iter().map(|v| v.abs()).fold(0.0f32, f32::max);

        // --- mxfp8 + armed thread => records max|x| under amax_key ---
        let key = "layers.0.self_attn.q_proj";
        let lin = make_mxfp8_linear(&w_q, &scales).with_amax_key(Some(key.to_string()));
        ActivationAmaxCollector::arm_current_thread();
        let _ = lin.forward(&x).unwrap();
        ActivationAmaxCollector::disarm_current_thread();
        let recorded = ActivationAmaxCollector::take();
        let got = recorded
            .get(key)
            .copied()
            .expect("mxfp8 tap must record under its amax_key");
        assert!(
            (got - expected).abs() <= 1e-4,
            "tapped max|x| {got} vs expected {expected}"
        );
        assert_eq!(recorded.len(), 1, "only the tapped key; got {recorded:?}");

        // --- NON-mxfp8 (mxfp4) armed => records nothing (mode gate) ---
        // --- mxfp8 but thread disarmed => records nothing (arm gate) ---
        let _ = ActivationAmaxCollector::take();
        let (w_q4, scales4) = quantize_mxfp4(&w_bf16);
        let lin4 = make_mxfp4_linear(&w_q4, &scales4)
            .with_amax_key(Some("layers.0.mlp.gate_proj".to_string()));
        ActivationAmaxCollector::arm_current_thread();
        let _ = lin4.forward(&x).unwrap(); // mxfp4 while armed -> skip (mode gate)
        ActivationAmaxCollector::disarm_current_thread();
        let lin8 = make_mxfp8_linear(&w_q, &scales)
            .with_amax_key(Some("layers.0.self_attn.v_proj".to_string()));
        let _ = lin8.forward(&x).unwrap(); // mxfp8 while disarmed -> skip (arm gate)
        let empty = ActivationAmaxCollector::take();
        assert!(
            empty.is_empty(),
            "non-mxfp8 (mode gate) and disarmed-thread (arm gate) must record nothing; got {empty:?}"
        );

        ActivationAmaxCollector::disarm_current_thread();
    }

    /// Affine-quantize a 2D bf16 weight at 8 bits / group 32, returning
    /// `(packed_weight, scales, biases)`.
    fn quantize_affine_8_32(weight: &MxArray) -> (MxArray, MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                32,
                8,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize affine 8/32 failed");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
            MxArray::from_handle(out_b, "b").expect("b"),
        )
    }

    /// A fresh affine 8/32 `QuantizedLinear` per call, since the `with_*`
    /// builders consume `self`.
    fn make_affine_8_32_linear(
        w_q: &MxArray,
        scales: &MxArray,
        biases: &MxArray,
    ) -> QuantizedLinear {
        QuantizedLinear::new(
            w_q.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        )
    }

    /// The calibration tap must stay NARROWER than the fake-quant gate: an
    /// affine 8/32 projection CONSUMES an amax (it fake-quants) but must never
    /// PRODUCE one through the tap, or `mlx calibrate` would start rewriting
    /// config.json for unsloth-recipe qwen3_5 checkpoints.
    ///
    /// MUTATION CAUGHT: the tap using `admits_static_fp8_activation()` instead
    /// of `self.mode == MXFP8_MODE`.
    #[test]
    fn forward_tap_ignores_affine_8_32_site() {
        use crate::calibration::activation_amax::{ActivationAmaxCollector, CALIB_TEST_LOCK};

        let _g = CALIB_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ActivationAmaxCollector::disarm_current_thread();
        let _ = ActivationAmaxCollector::take();

        let (n, k) = (32i64, 64i64); // k % 32 == 0
        let mut state = 0xA1FF_1E32u64;

        let wv: Vec<f32> = (0..n * k).map(|_| next_f32(&mut state)).collect();
        let w_bf16 = MxArray::from_float32(&wv, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (w_q, scales, biases) = quantize_affine_8_32(&w_bf16);

        let m = 4i64;
        let xv: Vec<f32> = (0..m * k).map(|_| next_f32(&mut state)).collect();
        let x = MxArray::from_float32(&xv, &[m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // An `is_activation_fp8_site` key, as the qwen3_5 loader threads onto
        // an attn projection whatever its quant mode.
        let lin = make_affine_8_32_linear(&w_q, &scales, &biases)
            .with_amax_key(Some("layers.0.self_attn.q_proj".to_string()));
        ActivationAmaxCollector::arm_current_thread();
        let _ = lin.forward(&x).unwrap();
        ActivationAmaxCollector::disarm_current_thread();
        let recorded = ActivationAmaxCollector::take();
        assert!(
            recorded.is_empty(),
            "an affine 8/32 site must not be tapped; got {recorded:?}"
        );

        // Anti-vacuity: this fixture DOES satisfy the wider fake-quant gate, so
        // the empty map above is the tap's mxfp8 test doing the work.
        let base = make_affine_8_32_linear(&w_q, &scales, &biases)
            .forward(&x)
            .unwrap();
        let quantized = make_affine_8_32_linear(&w_q, &scales, &biases)
            .with_input_amax(Some(2.0))
            .forward(&x)
            .unwrap();
        let d = max_abs_diff(&quantized, &base);
        assert!(
            d > 1e-3,
            "affine 8/32 must still CONSUME input_amax (fake-quant); max|Δ|={d}"
        );

        ActivationAmaxCollector::disarm_current_thread();
    }

    /// Task 3 (fake-quant suppression while calibrating). An mxfp8 projection
    /// WITH `input_amax = Some(2.0)`:
    ///   * armed => forward SUPPRESSES the fake-quant, so its output is
    ///     bit-identical to the RAW (`input_amax = None`) baseline AND it
    ///     records `max|x|` under its `amax_key` (raw-bf16 measurement);
    ///   * NOT armed => forward fake-quants (differs from the raw baseline).
    ///
    /// This proves a re-calibration on an already-calibrated model measures raw
    /// bf16 (modelopt parity), and that the calibrated fake-quant is unchanged
    /// for normal inference.
    #[test]
    fn forward_suppresses_fake_quant_while_calibrating() {
        use crate::calibration::activation_amax::{ActivationAmaxCollector, CALIB_TEST_LOCK};

        let _g = CALIB_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ActivationAmaxCollector::disarm_current_thread();
        let _ = ActivationAmaxCollector::take();

        let (n, k) = (32i64, 64i64); // k % MXFP8_GROUP_SIZE == 0
        let mut state = 0x5011_C0DEu64;

        let wv: Vec<f32> = (0..n * k).map(|_| next_f32(&mut state)).collect();
        let w_bf16 = MxArray::from_float32(&wv, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (w_q, scales) = quantize_mxfp8(&w_bf16);

        let m = 4i64;
        let xv: Vec<f32> = (0..m * k).map(|_| next_f32(&mut state)).collect();
        let x = MxArray::from_float32(&xv, &[m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let expected = to_f32(&x).iter().map(|v| v.abs()).fold(0.0f32, f32::max);

        // Raw baseline: input_amax = None (no fake-quant).
        let base = make_mxfp8_linear(&w_q, &scales).forward(&x).unwrap();

        // input_amax = Some(2.0) but the thread is ARMED -> fake-quant is
        // suppressed, so the output must equal the raw baseline, and the raw
        // max|x| is recorded under amax_key.
        let key = "layers.0.self_attn.o_proj";
        let lin = make_mxfp8_linear(&w_q, &scales)
            .with_input_amax(Some(2.0))
            .with_amax_key(Some(key.to_string()));
        ActivationAmaxCollector::arm_current_thread();
        let got_armed = lin.forward(&x).unwrap();
        ActivationAmaxCollector::disarm_current_thread();
        let recorded = ActivationAmaxCollector::take();

        assert_bf16_bit_identical(
            &got_armed,
            &base,
            "armed forward must suppress fake-quant -> raw bf16 baseline",
        );
        let rec = recorded
            .get(key)
            .copied()
            .expect("armed mxfp8 forward must record raw max|x|");
        assert!(
            (rec - expected).abs() <= 1e-4,
            "recorded raw max|x| {rec} vs expected {expected}"
        );

        // Same input_amax = Some(2.0) but NOT armed -> forward fake-quants, so
        // it must diverge from the raw baseline (proves the suppression above is
        // the arm flag, not a broken amax path).
        let got_unarmed = make_mxfp8_linear(&w_q, &scales)
            .with_input_amax(Some(2.0))
            .forward(&x)
            .unwrap();
        let d = max_abs_diff(&got_unarmed, &base);
        assert!(
            d > 1e-3,
            "unarmed forward with input_amax must fake-quant (differ from baseline); max|Δ|={d}"
        );

        ActivationAmaxCollector::disarm_current_thread();
    }
}

#[cfg(test)]
mod kquant_builder_tests {
    use super::*;
    use crate::array::DType;

    /// A minimal well-typed K-quant group under `{prefix}.*`: uint32 packed
    /// `.weight`, int8 (Q6_K) / uint8 (Q4_K/Q5_K) `.scales`, float16 `.biases`.
    fn kquant_params(prefix: &str, mode: PerLayerMode) -> HashMap<String, MxArray> {
        let scales = match mode {
            PerLayerMode::Q6K => MxArray::from_float32(&[1.0, -1.0, 2.0, -2.0], &[2, 2])
                .unwrap()
                .astype(DType::Int8)
                .unwrap(),
            _ => MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
                .unwrap()
                .astype(DType::Uint8)
                .unwrap(),
        };
        let biases = MxArray::from_float16(
            &[
                half::f16::from_f32(0.5).to_bits(),
                half::f16::from_f32(0.25).to_bits(),
            ],
            &[2, 1],
        )
        .unwrap();
        let weight = MxArray::from_uint32(&[0u32; 2 * 4], &[2, 4]).unwrap();
        HashMap::from([
            (format!("{prefix}.weight"), weight),
            (format!("{prefix}.scales"), scales),
            (format!("{prefix}.biases"), biases),
        ])
    }

    /// The builder installs the mode's fixed (mode string, bits, group_size)
    /// onto the QuantizedLinear — the FFI reads these to drive the two-level
    /// K-quant decode.
    #[test]
    fn kquant_builder_installs_mode_bits_group() {
        for (mode, want_mode, want_bits, want_gs) in [
            (PerLayerMode::Q6K, "q6k", 6, 16),
            (PerLayerMode::Q4K, "q4k", 4, 32),
            (PerLayerMode::Q5K, "q5k", 5, 32),
        ] {
            let p = kquant_params("proj", mode);
            let ql =
                try_build_kquant_quantized_linear(&p, "proj", mode, KQuantLayout::RowMajor, "test")
                    .expect("well-formed K-quant group builds")
                    .expect("scales present => Some");
            assert_eq!(ql.mode(), want_mode);
            assert_eq!(ql.bits, want_bits);
            assert_eq!(ql.group_size, want_gs);
            assert!(
                ql.get_biases().is_some(),
                "K-quant carries mandatory .biases"
            );
        }
    }

    /// Fail-loud contract: absent `.scales` => Ok(None) (a bf16 fallback tensor);
    /// a missing `.weight` or the mandatory `.biases` => Err.
    #[test]
    fn kquant_builder_fail_loud_contract() {
        let mut p = kquant_params("l", PerLayerMode::Q6K);
        p.remove("l.scales");
        assert!(matches!(
            try_build_kquant_quantized_linear(
                &p,
                "l",
                PerLayerMode::Q6K,
                KQuantLayout::RowMajor,
                "test"
            ),
            Ok(None)
        ));

        let mut p = kquant_params("l", PerLayerMode::Q4K);
        p.remove("l.weight");
        assert!(
            try_build_kquant_quantized_linear(
                &p,
                "l",
                PerLayerMode::Q4K,
                KQuantLayout::RowMajor,
                "test"
            )
            .is_err()
        );

        let mut p = kquant_params("l", PerLayerMode::Q4K);
        p.remove("l.biases");
        assert!(
            try_build_kquant_quantized_linear(
                &p,
                "l",
                PerLayerMode::Q4K,
                KQuantLayout::RowMajor,
                "test"
            )
            .is_err()
        );
    }
}

/// `tile_kquant_layout`: the Tiled64 repack keeps `forward` value-identical
/// (bit-identical where the row-major route is the same kernel), tags the
/// mode, refuses ineligible shapes, and keeps the whole-tile row operations
/// (`concat_rows`, `slice_rows`, the q/gate block reorder) correct.
#[cfg(test)]
mod kquant_tiled_tests {
    use super::*;
    use crate::array::DType;
    use crate::models::quant_dispatch::{KQUANT_TILED_SUFFIX, kquant_untile_rows};

    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    /// A random q4k `[n, k]` projection (uint8 (sc, m) scales, f16 (d, dmin)).
    fn q4k(n: i64, k: i64, seed: u32) -> QuantizedLinear {
        let mut st = seed;
        let words: Vec<u32> = (0..n * k / 8).map(|_| lcg(&mut st)).collect();
        let scales: Vec<u8> = (0..n * k / 16)
            .map(|_| (lcg(&mut st) % 48 + 1) as u8)
            .collect();
        let half_scales = [0x2800u16, 0x2c00, 0x3000, 0x3200];
        let biases: Vec<u16> = (0..n * k / 128)
            .map(|_| half_scales[(lcg(&mut st) as usize) % half_scales.len()])
            .collect();
        QuantizedLinear::new(
            MxArray::from_uint32(&words, &[n, k / 8]).unwrap(),
            MxArray::from_uint8(&scales, &[n, k / 16]).unwrap(),
            Some(MxArray::from_float16(&biases, &[n, k / 128]).unwrap()),
            None,
            32,
            4,
            "q4k".to_string(),
        )
    }

    fn x(m: i64, k: i64, seed: u32) -> MxArray {
        let mut st = seed;
        let bits: Vec<u16> = (0..m * k)
            .map(|_| {
                let v = ((lcg(&mut st) >> 16) as i32 - 32_768) as f32 / 32_768.0;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        MxArray::from_bfloat16(&bits, &[1, m, k]).unwrap()
    }

    fn bits_of(a: &MxArray) -> Vec<u32> {
        a.eval();
        a.astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    fn close(a: &MxArray, b: &MxArray, rel: f32, what: &str) {
        let (a, b) = (bits_of(a), bits_of(b));
        assert_eq!(a.len(), b.len(), "{what}: lengths");
        let peak = b.iter().fold(0f32, |m, &v| m.max(f32::from_bits(v).abs()));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(&p, &q)| (f32::from_bits(p) - f32::from_bits(q)).abs())
            .fold(0f32, f32::max);
        assert!(worst / peak <= rel, "{what}: off by {worst} of peak {peak}");
    }

    fn gpu() -> bool {
        // SAFETY: nullary predicates that catch internally.
        unsafe { mlx_sys::mlx_metal_is_available() || mlx_sys::mlx_cuda_is_available() }
    }

    #[test]
    #[ignore = "isolated environment test for Rust/C++ register-output default agreement"]
    fn prepared_sg8_default_and_optout_predicate() {
        struct Restore(Option<std::ffi::OsString>);
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe {
                    match &self.0 {
                        Some(v) => std::env::set_var("MLX_KQUANT_REGISTER_OUTPUT", v),
                        None => std::env::remove_var("MLX_KQUANT_REGISTER_OUTPUT"),
                    }
                }
            }
        }
        let _restore = Restore(std::env::var_os("MLX_KQUANT_REGISTER_OUTPUT"));
        // Only the host eligibility predicate is examined here; projection
        // bytes are never evaluated, so no GPU tiling is required.
        let mut exact = q4k(2048, 4096, 0x51a8);
        exact.mode = "q4k@t64".to_string();
        let mut wrong_k = q4k(2048, 2048, 0x51a9);
        wrong_k.mode = "q4k@t64".to_string();
        let mut wrong_n = q4k(1024, 4096, 0x51aa);
        wrong_n.mode = "q4k@t64".to_string();
        for value in [None, Some("1"), Some("0"), Some("invalid")] {
            unsafe {
                match value {
                    Some(v) => std::env::set_var("MLX_KQUANT_REGISTER_OUTPUT", v),
                    None => std::env::remove_var("MLX_KQUANT_REGISTER_OUTPUT"),
                }
            }
            assert_eq!(
                exact.supports_prepared_sg8(),
                value.is_none_or(|v| v == "1")
            );
            assert!(!wrong_k.supports_prepared_sg8());
            assert!(!wrong_n.supports_prepared_sg8());
        }
    }

    /// Metal GPU architecture generation (see `sym8_tests::gpu_gen`).
    fn gpu_gen() -> i32 {
        unsafe { sys::mlx_gpu_architecture_gen() }
    }

    /// Whether the row-major and Tiled64 forwards were verified to dispatch
    /// bit-identical kernels at this M. The pairing is gen-dependent below
    /// the GEMM limit — row-major picks `qmv_wide` only on gen-15+ (qmv
    /// below) and `qmv_sg8` / `qmm_m8_nax` on gen-17+, while the tiled side
    /// always runs `qmv_t64` / `qmv_wide_t64` / its own M = 8 NAX tier — so
    /// gen-17+ (the generation class these asserts were calibrated on) takes
    /// the exact arm; M = 1 and M = 8 differ there too. The CPU reference
    /// is bit-identical on every device.
    fn same_kernel_for_m(m: i64) -> bool {
        !gpu() || (gpu_gen() >= 17 && matches!(m, 3 | 16 | 64))
    }

    /// Tiling and un-tiling round-trip every K-quant mode's three arrays
    /// bit for bit. `.scales` moves in `super_ratio * scale_bytes_per_group`
    /// units and `.biases` in `bias_entries_per_super_block` units; the two
    /// differ for most modes, so a shared unit silently misplaces every
    /// super-block's `d` (or fails on widths the wrong unit does not divide).
    #[test]
    fn tile_and_untile_round_trip_every_kquant_mode() {
        use crate::models::quant_dispatch::{
            KQUANT_MODES, KQuantLayout, kquant_mode_params, mode_to_str,
        };
        let (n, k) = (128i64, 512i64);
        for mode in KQUANT_MODES {
            let kq = kquant_mode_params(mode).unwrap();
            let mut st = 0x5eed_0000u32 ^ (mode as u32);
            let weight_cols = k * i64::from(kq.bits) / 32;
            let scale_cols = k / i64::from(kq.group_size) * i64::from(kq.scale_bytes_per_group);
            let bias_cols = k / 256 * i64::from(kq.bias_entries_per_super_block);
            let words: Vec<u32> = (0..n * weight_cols).map(|_| lcg(&mut st)).collect();
            let scales: Vec<u8> = (0..n * scale_cols).map(|_| lcg(&mut st) as u8).collect();
            let biases: Vec<u16> = (0..n * bias_cols)
                .map(|_| 0x2800 + (lcg(&mut st) % 0x0c00) as u16)
                .collect();
            let row_major = QuantizedLinear::new(
                MxArray::from_uint32(&words, &[n, weight_cols]).unwrap(),
                MxArray::from_uint8(&scales, &[n, scale_cols]).unwrap(),
                Some(MxArray::from_float16(&biases, &[n, bias_cols]).unwrap()),
                None,
                kq.group_size,
                kq.bits,
                mode_to_str(mode).to_string(),
            );
            let mut tiled = QuantizedLinear::new(
                row_major.get_weight().clone(),
                row_major.get_scales().clone(),
                row_major.get_biases().cloned(),
                None,
                kq.group_size,
                kq.bits,
                mode_to_str(mode).to_string(),
            );
            assert!(tiled.tile_kquant_layout().unwrap(), "{mode:?} tiles");
            let params = HashMap::from([
                ("p.weight".to_string(), tiled.get_weight().clone()),
                ("p.scales".to_string(), tiled.get_scales().clone()),
                ("p.biases".to_string(), tiled.get_biases().unwrap().clone()),
            ]);
            let (w, s, b) = row_major_kquant_arrays(&params, "p", mode, KQuantLayout::Tiled64)
                .unwrap()
                .unwrap();
            assert_eq!(
                bits_of(&w),
                bits_of(row_major.get_weight()),
                "{mode:?} weight"
            );
            assert_eq!(
                bits_of(&s),
                bits_of(row_major.get_scales()),
                "{mode:?} scales"
            );
            assert_eq!(
                bits_of(b.as_ref().unwrap()),
                bits_of(row_major.get_biases().unwrap()),
                "{mode:?} biases"
            );
        }
    }

    /// `row_major_kquant_arrays` (the un-tile step the MTPLX draft-head
    /// dequantize takes) restores a Tiled64 group's bytes exactly, and is the
    /// identity on a row-major one; `try_build_kquant_quantized_linear_tiled`
    /// builds a `t64` group tiled without recording it for release.
    #[test]
    fn row_major_arrays_untile_a_t64_group_and_the_builder_honours_the_marker() {
        let (n, k) = (128i64, 512i64);
        let row_major = q4k(n, k, 5);
        let mut tiled = q4k(n, k, 5);
        assert!(tiled.tile_kquant_layout().unwrap());
        let as_params = |ql: &QuantizedLinear| -> HashMap<String, MxArray> {
            HashMap::from([
                ("p.weight".to_string(), ql.get_weight().clone()),
                ("p.scales".to_string(), ql.get_scales().clone()),
                ("p.biases".to_string(), ql.get_biases().unwrap().clone()),
            ])
        };
        let tiled_params = as_params(&tiled);
        let (w, s, b) =
            row_major_kquant_arrays(&tiled_params, "p", PerLayerMode::Q4K, KQuantLayout::Tiled64)
                .unwrap()
                .unwrap();
        assert_eq!(bits_of(&w), bits_of(row_major.get_weight()));
        assert_eq!(bits_of(&s), bits_of(row_major.get_scales()));
        assert_eq!(
            bits_of(b.as_ref().unwrap()),
            bits_of(row_major.get_biases().unwrap())
        );
        // Identity on a row-major group.
        let rm_params = as_params(&row_major);
        let (w, _, _) =
            row_major_kquant_arrays(&rm_params, "p", PerLayerMode::Q4K, KQuantLayout::RowMajor)
                .unwrap()
                .unwrap();
        assert_eq!(bits_of(&w), bits_of(row_major.get_weight()));
        // Absent weight → None.
        assert!(
            row_major_kquant_arrays(
                &HashMap::new(),
                "p",
                PerLayerMode::Q4K,
                KQuantLayout::Tiled64
            )
            .unwrap()
            .is_none()
        );

        // Builder under the marker: tiled mode without a permute, the arrays
        // are the map's own (materialized), and the prefix is recorded so the
        // loader releases the map entries like a load-time tile.
        let mut recorded = Vec::new();
        let built = try_build_kquant_quantized_linear_tiled(
            &tiled_params,
            "p",
            PerLayerMode::Q4K,
            KQuantLayout::Tiled64,
            "test",
            &mut recorded,
        )
        .unwrap()
        .unwrap();
        assert_eq!(recorded, vec!["p".to_string()]);
        assert_eq!(built.mode(), format!("q4k{KQUANT_TILED_SUFFIX}"));
        assert_eq!(bits_of(built.get_weight()), bits_of(tiled.get_weight()));
        // Same forward as the load-time-tiled projection, bit for bit.
        for m in [1i64, 8, 64] {
            let input = x(m, k, 77);
            assert_eq!(
                bits_of(&built.forward(&input).unwrap()),
                bits_of(&tiled.forward(&input).unwrap()),
                "M={m}"
            );
        }
        // The same bytes misdeclared row-major would decode garbage: on a
        // row-major build the mode is bare and the forward differs.
        let misdeclared = try_build_kquant_quantized_linear(
            &tiled_params,
            "p",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
        )
        .unwrap()
        .unwrap();
        assert_eq!(misdeclared.mode(), "q4k");
        let input = x(8, k, 78);
        assert_ne!(
            bits_of(&misdeclared.forward(&input).unwrap()),
            bits_of(&tiled.forward(&input).unwrap())
        );
    }

    #[test]
    fn kquant_tiled_builder_honours_preserve_host_backed_policy() {
        let (n, k) = (128i64, 512i64);
        let row_major = q4k(n, k, 9);
        let expect_tiled =
            crate::models::quant_dispatch::kquant_mode_tiled_enabled(PerLayerMode::Q4K);
        let host_params = HashMap::from([
            ("p.weight".to_string(), row_major.get_weight().clone()),
            ("p.scales".to_string(), row_major.get_scales().clone()),
            (
                "p.biases".to_string(),
                row_major.get_biases().unwrap().clone(),
            ),
        ]);

        // Default (`preserve_host_backed = false`): tiles row-major Q4K on Metal & CUDA
        // even when the source arrays start in settled CUDA host memory.
        let mut recorded_default = Vec::new();
        let built_default = try_build_kquant_quantized_linear_tiled_with_host_policy(
            &host_params,
            "p",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
            &mut recorded_default,
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(built_default.is_kquant_tiled(), expect_tiled);
        assert_eq!(recorded_default.len(), usize::from(expect_tiled));

        // `preserve_host_backed = true`: skips tiling on CUDA when the backing storage
        // is already settled on host, keeping it row-major and host-backed.
        let mut recorded_host = Vec::new();
        let built_host = try_build_kquant_quantized_linear_tiled_with_host_policy(
            &host_params,
            "p",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
            &mut recorded_host,
            true,
        )
        .unwrap()
        .unwrap();
        let skip_for_cuda_host =
            crate::accelerator::host_has_cuda() && row_major.has_settled_cuda_host_storage();
        if skip_for_cuda_host {
            assert!(!built_host.is_kquant_tiled());
            assert!(recorded_host.is_empty());
            assert!(built_host.has_settled_cuda_host_storage());
        } else {
            assert_eq!(built_host.is_kquant_tiled(), expect_tiled);
            assert_eq!(recorded_host.len(), usize::from(expect_tiled));
        }

        // `preserve_host_backed = true` on device-resident weights still tiles on CUDA.
        let mut dev_w = row_major.get_weight().clone();
        let mut dev_s = row_major.get_scales().clone();
        let mut dev_b = row_major.get_biases().unwrap().clone();
        dev_w.promote_cuda_device().unwrap();
        dev_s.promote_cuda_device().unwrap();
        dev_b.promote_cuda_device().unwrap();
        let dev_params = HashMap::from([
            ("p.weight".to_string(), dev_w),
            ("p.scales".to_string(), dev_s),
            ("p.biases".to_string(), dev_b),
        ]);
        let mut recorded_dev = Vec::new();
        let built_dev = try_build_kquant_quantized_linear_tiled_with_host_policy(
            &dev_params,
            "p",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
            &mut recorded_dev,
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(built_dev.is_kquant_tiled(), expect_tiled);
        assert_eq!(recorded_dev.len(), usize::from(expect_tiled));
    }

    #[test]
    fn tile_tags_mode_and_keeps_forward_values() {
        let (n, k) = (256i64, 1024i64);
        let row_major = q4k(n, k, 11);
        let mut tiled = q4k(n, k, 11);
        assert!(tiled.tile_kquant_layout().unwrap());
        assert!(tiled.is_kquant_tiled());
        assert_eq!(tiled.mode(), format!("q4k{KQUANT_TILED_SUFFIX}"));
        assert!(tiled.tile_kquant_layout().unwrap(), "idempotent");
        assert_eq!(
            tiled.get_weight().shape().unwrap().to_vec(),
            row_major.get_weight().shape().unwrap().to_vec(),
            "the 2-D shape is kept"
        );
        // The bytes moved and untile restores them.
        assert_ne!(bits_of(tiled.get_weight()), bits_of(row_major.get_weight()));
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_weight(), 4).unwrap()),
            bits_of(row_major.get_weight())
        );
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_biases().unwrap(), 2).unwrap()),
            bits_of(row_major.get_biases().unwrap())
        );
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_scales(), 16).unwrap()),
            bits_of(row_major.get_scales())
        );
        for m in [1i64, 3, 8, 16, 64] {
            let a = x(m, k, 100 + m as u32);
            let ours = tiled.forward(&a).unwrap();
            let reference = row_major.forward(&a).unwrap();
            // The GPU M=3 (qmv_wide) and M>=16 (qmm) routes are the same
            // kernel in both layouts on gen-17+ where the pairing was
            // calibrated; M=1 and M=8 change kernels on the GPU, and the
            // CPU reference is always bit-identical.
            let same_kernel = same_kernel_for_m(m);
            if same_kernel {
                assert_eq!(
                    bits_of(&ours),
                    bits_of(&reference),
                    "M={m}: not bit-identical"
                );
            } else {
                close(&ours, &reference, 3e-2, &format!("M={m}"));
            }
        }
    }

    #[test]
    fn tile_refuses_ineligible_projections() {
        // N % 64 != 0.
        let mut ql = q4k(96, 512, 1);
        assert!(!ql.tile_kquant_layout().unwrap());
        assert_eq!(ql.mode(), "q4k");
        // (K % 256 != 0 exists only for IQ4_NL's 32-value blocks; the C++
        // validator case is in tests/kquant_tiled.rs.)
        // Not a K-quant mode.
        let mut affine = QuantizedLinear::new(
            MxArray::from_uint32(&[0u32; 128 * 64], &[128, 64]).unwrap(),
            MxArray::from_float16(&[0x3c00u16; 128 * 8], &[128, 8]).unwrap(),
            Some(MxArray::from_float16(&[0u16; 128 * 8], &[128, 8]).unwrap()),
            None,
            64,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(!affine.tile_kquant_layout().unwrap());
        assert_eq!(affine.mode(), DEFAULT_QUANT_MODE);
    }

    /// An MLX affine linear with the bf16 companions MLX's `quantize` emits
    /// tiles into the `a<bits>g<group>@t64` K-quant contract (the DFlash2
    /// draft's load path, any tileable shape), keeping its bytes and shapes
    /// and matching the row-major affine forward; the generic arm leaves a
    /// shape under the affine shape rule row-major, and one the kernels do
    /// not carry (group 128) or with f16 companions stays affine.
    #[test]
    fn affine_bf16_tiles_into_the_kquant_contract() {
        let (n, k) = (128i64, 512i64);
        let affine = |group: i32, seed: u32| {
            let mut st = seed;
            let words: Vec<u32> = (0..n * k / 8).map(|_| lcg(&mut st)).collect();
            let groups = n * k / i64::from(group);
            let scales: Vec<u16> = (0..groups)
                .map(|_| half::bf16::from_f32(0.005 + (lcg(&mut st) % 100) as f32 * 1e-4).to_bits())
                .collect();
            let biases: Vec<u16> = (0..groups)
                .map(|_| half::bf16::from_f32(-((lcg(&mut st) % 100) as f32) * 1e-3).to_bits())
                .collect();
            QuantizedLinear::new(
                MxArray::from_uint32(&words, &[n, k / 8]).unwrap(),
                MxArray::from_bfloat16(&scales, &[n, k / i64::from(group)]).unwrap(),
                Some(MxArray::from_bfloat16(&biases, &[n, k / i64::from(group)]).unwrap()),
                None,
                group,
                4,
                DEFAULT_QUANT_MODE.to_string(),
            )
        };
        let row_major = affine(64, 11);
        let mut tiled = affine(64, 11);
        assert!(
            !tiled.tile_kquant_layout().unwrap(),
            "[128, 512] is under the affine shape rule: the generic arm leaves it row-major"
        );
        assert_eq!(tiled.mode(), DEFAULT_QUANT_MODE);
        assert!(tiled.tile_kquant_layout_any_shape().unwrap());
        assert_eq!(tiled.mode(), "a4g64@t64");
        assert!(tiled.is_kquant_tiled());
        assert_eq!(tiled.get_scales().dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            tiled.get_scales().shape().unwrap().to_vec(),
            row_major.get_scales().shape().unwrap().to_vec()
        );
        // The permutation is exact: untiling restores every array.
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_weight(), 4).unwrap()),
            bits_of(row_major.get_weight())
        );
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_scales(), 4).unwrap()),
            bits_of(row_major.get_scales())
        );
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_biases().unwrap(), 4).unwrap()),
            bits_of(row_major.get_biases().unwrap())
        );
        for m in [1i64, 3, 8, 64] {
            let a = x(m, k, 20 + m as u32);
            close(
                &tiled.forward(&a).unwrap(),
                &row_major.forward(&a).unwrap(),
                3e-2,
                &format!("a4g64@t64 vs affine M={m}"),
            );
        }
        let mut wide = affine(128, 12);
        assert!(!wide.tile_kquant_layout_any_shape().unwrap());
        assert_eq!(wide.mode(), DEFAULT_QUANT_MODE);
    }

    #[test]
    fn tiled_row_operations_stay_whole_tile() {
        let k = 512i64;
        let (mut a, mut b) = (q4k(128, k, 3), q4k(192, k, 4));
        let (a_rm, b_rm) = (q4k(128, k, 3), q4k(192, k, 4));
        assert!(a.tile_kquant_layout().unwrap());
        // Mixed layouts never merge.
        assert!(
            a.concat_rows(&b).unwrap().is_none(),
            "tiled + row-major must not merge"
        );
        assert!(b.tile_kquant_layout().unwrap());
        let merged = a
            .concat_rows(&b)
            .unwrap()
            .expect("two tiled projections merge");
        assert!(merged.is_kquant_tiled());
        let merged_rm = a_rm.concat_rows(&b_rm).unwrap().unwrap();
        let xa = x(3, k, 5);
        // M=3 pairs qmv_wide with qmv_wide_t64 on gen-17+ where the
        // pairing was calibrated; older GPUs can run qmv against the tiled
        // wide kernel, which only agrees within tolerance.
        if same_kernel_for_m(3) {
            assert_eq!(
                bits_of(&merged.forward(&xa).unwrap()),
                bits_of(&merged_rm.forward(&xa).unwrap()),
                "merged tiled forward differs"
            );
        } else {
            close(
                &merged.forward(&xa).unwrap(),
                &merged_rm.forward(&xa).unwrap(),
                3e-2,
                "merged tiled forward",
            );
        }
        // 64-aligned slices are valid tiled views, unaligned ones are refused.
        let view = merged.slice_rows(128, 320).unwrap();
        assert!(view.is_kquant_tiled());
        // Same route pairing as the merged assert above.
        if same_kernel_for_m(3) {
            assert_eq!(
                bits_of(&view.forward(&xa).unwrap()),
                bits_of(&b_rm.forward(&xa).unwrap()),
                "tiled slice view differs from its source"
            );
        } else {
            close(
                &view.forward(&xa).unwrap(),
                &b_rm.forward(&xa).unwrap(),
                3e-2,
                "tiled slice view",
            );
        }
        assert!(merged.slice_rows(32, 128).is_err());
        assert!(merged.slice_rows(0, 100).is_err());
    }

    #[test]
    fn tiled_q_gate_block_permutes_whole_tiles() {
        // H=2 heads x D=64 -> 256 rows: the block reorder moves 64-row blocks.
        let (heads, dim, k) = (2, 64, 512i64);
        let n = i64::from(2 * heads * dim);
        let mut tiled = q4k(n, k, 7);
        let mut row_major = q4k(n, k, 7);
        assert!(tiled.tile_kquant_layout().unwrap());
        assert!(tiled.finalize_packed_q_gate_block(heads, dim).unwrap());
        assert!(row_major.finalize_packed_q_gate_block(heads, dim).unwrap());
        let xa = x(3, k, 8);
        // Same M=3 route pairing as `tiled_row_operations_stay_whole_tile`.
        if same_kernel_for_m(3) {
            assert_eq!(
                bits_of(&tiled.forward(&xa).unwrap()),
                bits_of(&row_major.forward(&xa).unwrap()),
                "q/gate block reorder on a tiled projection differs"
            );
        } else {
            close(
                &tiled.forward(&xa).unwrap(),
                &row_major.forward(&xa).unwrap(),
                3e-2,
                "q/gate block reorder on a tiled projection",
            );
        }
        // D % 64 != 0 cannot be expressed as a tile permutation: left native.
        let mut odd = q4k(i64::from(2 * 4 * 32), k, 9);
        assert!(odd.tile_kquant_layout().unwrap());
        assert!(!odd.finalize_packed_q_gate_block(4, 32).unwrap());
        assert!(!odd.has_q_gate_block_layout());
    }

    /// A gated-attention `q_proj` tiled into the affine contract (Qwen3.5's
    /// `[2 * H * 128, hidden]` at 4/64) merges its q/gate block like the
    /// row-major `affine` projection does, and computes the same block order.
    #[test]
    fn tiled_affine_q_gate_block_merges() {
        let (heads, dim, k) = (2, 128, 512i64);
        let n = i64::from(2 * heads * dim);
        let affine = |seed: u32| {
            let mut st = seed;
            let words: Vec<u32> = (0..n * k / 8).map(|_| lcg(&mut st)).collect();
            let groups = n * k / 64;
            let scales: Vec<u16> = (0..groups)
                .map(|_| half::bf16::from_f32(0.005 + (lcg(&mut st) % 100) as f32 * 1e-4).to_bits())
                .collect();
            let biases: Vec<u16> = (0..groups)
                .map(|_| half::bf16::from_f32(-((lcg(&mut st) % 100) as f32) * 1e-3).to_bits())
                .collect();
            QuantizedLinear::new(
                MxArray::from_uint32(&words, &[n, k / 8]).unwrap(),
                MxArray::from_bfloat16(&scales, &[n, k / 64]).unwrap(),
                Some(MxArray::from_bfloat16(&biases, &[n, k / 64]).unwrap()),
                None,
                64,
                4,
                DEFAULT_QUANT_MODE.to_string(),
            )
        };
        let mut row_major = affine(13);
        let mut tiled = affine(13);
        assert!(tiled.tile_kquant_layout_any_shape().unwrap());
        assert_eq!(tiled.mode(), "a4g64@t64");
        assert!(row_major.finalize_packed_q_gate_block(heads, dim).unwrap());
        assert!(
            tiled.finalize_packed_q_gate_block(heads, dim).unwrap(),
            "the tiled affine contract is row-coupled too"
        );
        assert!(tiled.has_q_gate_block_layout() && tiled.is_kquant_tiled());
        for m in [1i64, 3, 8, 64] {
            let a = x(m, k, 30 + m as u32);
            close(
                &tiled.forward(&a).unwrap(),
                &row_major.forward(&a).unwrap(),
                3e-2,
                &format!("a4g64@t64 q/gate block vs affine M={m}"),
            );
        }
        // Odd head_dim: the block reorder is not a tile permutation.
        let mut odd = affine(14);
        assert!(odd.tile_kquant_layout_any_shape().unwrap());
        assert!(!odd.finalize_packed_q_gate_block(8, 32).unwrap());
    }

    /// The GDN `in_proj_ba` case: a 96-row projection cannot tile as is, but
    /// zero-padded to 128 rows it tiles, merges with a tiled 1024-row peer,
    /// and the merged forward reproduces the all-row-major merge on the real
    /// columns while the 32 padding columns are exactly zero — for the M = 1
    /// decode, M = 8 verify and a prefill M.
    #[test]
    fn padded_rows_tile_merge_and_stay_invisible() {
        let (n_qkvz, n_ba, k) = (1024i64, 96i64, 1024i64);
        let (qkvz_rm, ba_rm) = (q4k(n_qkvz, k, 21), q4k(n_ba, k, 22));
        let merged_rm = qkvz_rm.concat_rows(&ba_rm).unwrap().unwrap();

        let (mut qkvz, mut ba) = (q4k(n_qkvz, k, 21), q4k(n_ba, k, 22));
        assert!(qkvz.tile_kquant_layout().unwrap());
        assert!(
            !ba.tile_kquant_layout().unwrap(),
            "96 rows are not whole tiles"
        );
        assert!(ba.tile_kquant_layout_padded().unwrap());
        assert!(ba.is_kquant_tiled());
        assert!(ba.tile_kquant_layout_padded().unwrap(), "idempotent");
        let padded_n = 128i64;
        assert_eq!(ba.get_weight().shape().unwrap().to_vec(), [padded_n, k / 8]);
        assert_eq!(
            ba.get_scales().shape().unwrap().to_vec(),
            [padded_n, k / 16]
        );
        assert_eq!(
            ba.get_biases().unwrap().shape().unwrap().to_vec(),
            [padded_n, k / 128]
        );
        // The appended rows are zero bytes once untiled.
        let untiled = kquant_untile_rows(ba.get_weight(), 4).unwrap();
        let tail = bits_of(&untiled.slice_axis(0, n_ba, padded_n).unwrap());
        assert!(tail.iter().all(|&b| b == 0), "padding codes must be zero");
        assert_eq!(
            bits_of(&untiled.slice_axis(0, 0, n_ba).unwrap()),
            bits_of(ba_rm.get_weight()),
            "the real rows must be untouched"
        );

        let merged = qkvz
            .concat_rows(&ba)
            .unwrap()
            .expect("tiled qkvz + padded tiled ba merge");
        assert!(merged.is_kquant_tiled());
        assert_eq!(
            merged.get_weight().shape().unwrap()[0],
            n_qkvz + padded_n,
            "merged N is the padded width"
        );
        for m in [1i64, 8, 64] {
            let a = x(m, k, 200 + m as u32);
            let out = merged.forward(&a).unwrap();
            assert_eq!(
                out.shape().unwrap().to_vec(),
                [1, m, n_qkvz + padded_n],
                "M={m}: forward returns the padded width"
            );
            let real = out.slice_axis(2, 0, n_qkvz + n_ba).unwrap();
            let pad = out.slice_axis(2, n_qkvz + n_ba, n_qkvz + padded_n).unwrap();
            assert!(
                bits_of(&pad).iter().all(|&b| f32::from_bits(b) == 0.0),
                "M={m}: padding columns must decode to exactly zero"
            );
            let reference = merged_rm.forward(&a).unwrap();
            // Same rule as `tile_tags_mode_and_keeps_forward_values`: the
            // prefill route (and the CPU reference) is the same kernel in
            // both layouts; the GPU M=1 / M=8 routes change kernels.
            if same_kernel_for_m(m) {
                assert_eq!(
                    bits_of(&real),
                    bits_of(&reference),
                    "M={m}: padded+tiled merge differs from the row-major merge"
                );
            } else {
                close(&real, &reference, 3e-2, &format!("M={m}"));
            }
            // The standalone padded ba agrees with its row-major self on the
            // same terms, and its own padding is zero too.
            let ba_out = ba.forward(&a).unwrap();
            let ba_pad = ba_out.slice_axis(2, n_ba, padded_n).unwrap();
            assert!(
                bits_of(&ba_pad).iter().all(|&b| f32::from_bits(b) == 0.0),
                "M={m}: standalone padding columns must be zero"
            );
            let ba_real = ba_out.slice_axis(2, 0, n_ba).unwrap();
            let ba_ref = ba_rm.forward(&a).unwrap();
            if same_kernel_for_m(m) {
                assert_eq!(bits_of(&ba_real), bits_of(&ba_ref), "M={m}: padded ba");
            } else {
                close(&ba_real, &ba_ref, 3e-2, &format!("M={m}: padded ba"));
            }
        }
        // The padded ba is a whole-tile slice view of the merge.
        let view = merged.slice_rows(n_qkvz, n_qkvz + padded_n).unwrap();
        assert!(view.is_kquant_tiled());
        let a = x(3, k, 300);
        assert_eq!(
            bits_of(&view.forward(&a).unwrap()),
            bits_of(&ba.forward(&a).unwrap()),
            "slice view of the padded rows differs from the padded ba"
        );
    }
}

#[cfg(test)]
mod plain_fp8_expert_tests {
    use super::*;
    use crate::array::DType;

    #[test]
    fn plain_fp8_expert_builder_uses_bf16_gather_mm_fallback() {
        let values = (0..24).map(|i| (i as f32 - 12.0) / 8.0).collect::<Vec<_>>();
        let source = MxArray::from_float32(&values, &[2, 3, 4])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (weight, scales) =
            crate::quant::fp8_weight::quantize_per_output_channel(&source, "experts").unwrap();
        let params = HashMap::from([
            ("experts.weight".into(), weight.clone()),
            ("experts.scales".into(), scales.clone()),
        ]);
        let qsl = try_build_fp8_e4m3_quantized_switch_linear(&params, "experts")
            .unwrap()
            .unwrap();
        assert_eq!(qsl.get_weight().dtype().unwrap(), DType::Uint8);
        assert_eq!(qsl.get_scales().shape().unwrap().to_vec(), vec![2, 3, 1]);
        assert_eq!(
            qsl.reconstructed_fp8_weight().unwrap().nbytes(),
            2 * 3 * 4 * std::mem::size_of::<u16>(),
            "loader-visible residency must expose the retained BF16 expert reconstruction"
        );

        let x = MxArray::from_float32(
            &[1.0, -0.5, 0.25, 2.0, -1.0, 0.75, 0.5, 1.25],
            &[2, 1, 1, 4],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let indices = MxArray::from_int32(&[0, 1], &[2, 1]).unwrap();
        let got = qsl.forward(&x, &indices, false).unwrap();
        let dequant =
            crate::quant::fp8_weight::validate_and_dequantize(&weight, &scales, 3, "experts")
                .unwrap();
        let want = x
            .gather_mm(
                &dequant.transpose(Some(&[0, 2, 1])).unwrap(),
                &indices,
                false,
            )
            .unwrap();
        got.eval();
        want.eval();
        assert_eq!(
            got.to_uint16_native().unwrap(),
            want.to_uint16_native().unwrap()
        );
    }

    #[test]
    fn plain_fp8_expert_builder_rejects_malformed_storage() {
        let weight = MxArray::from_uint8(&[0; 24], &[2, 3, 4]).unwrap();
        let scales = MxArray::from_float32(&[1.0, 1.0, 1.0], &[3, 1]).unwrap();
        let params = HashMap::from([
            ("experts.weight".into(), weight),
            ("experts.scales".into(), scales),
        ]);
        assert!(try_build_fp8_e4m3_quantized_switch_linear(&params, "experts").is_err());

        let wrong_weight_dtype = MxArray::from_float32(&[0.0; 24], &[2, 3, 4]).unwrap();
        let valid_scales = MxArray::from_float32(&[1.0; 6], &[2, 3, 1]).unwrap();
        let params = HashMap::from([
            ("experts.weight".into(), wrong_weight_dtype),
            ("experts.scales".into(), valid_scales.clone()),
        ]);
        assert!(try_build_fp8_e4m3_quantized_switch_linear(&params, "experts").is_err());

        let wrong_scale_dtype = MxArray::from_uint8(&[1; 6], &[2, 3, 1]).unwrap();
        let params = HashMap::from([
            (
                "experts.weight".into(),
                MxArray::from_uint8(&[0; 24], &[2, 3, 4]).unwrap(),
            ),
            ("experts.scales".into(), wrong_scale_dtype),
        ]);
        assert!(try_build_fp8_e4m3_quantized_switch_linear(&params, "experts").is_err());

        let params = HashMap::from([(
            "experts.weight".into(),
            MxArray::from_uint8(&[0; 24], &[2, 3, 4]).unwrap(),
        )]);
        assert!(try_build_fp8_e4m3_quantized_switch_linear(&params, "experts").is_err());
    }
}

#[cfg(test)]
mod switch_affine_dtype_tests {
    use super::*;
    use crate::array::DType;

    #[test]
    fn affine_q4_gather_qmm_restores_bfloat16_activation_dtype() {
        let input =
            MxArray::from_bfloat16(&[half::bf16::from_f32(0.5).to_bits(); 32], &[1, 1, 1, 32])
                .unwrap();
        let indices = MxArray::from_int32(&[0], &[1, 1]).unwrap();
        let weight = MxArray::from_uint32(&[0x7654_3210; 4], &[1, 1, 4]).unwrap();
        let scales =
            MxArray::from_float16(&[half::f16::from_f32(0.03125).to_bits()], &[1, 1, 1]).unwrap();
        let biases =
            MxArray::from_float16(&[half::f16::from_f32(-0.25).to_bits()], &[1, 1, 1]).unwrap();

        let linear = QuantizedSwitchLinear::new(
            weight,
            scales,
            Some(biases),
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let actual = linear.forward(&input, &indices, false).unwrap();
        assert_eq!(actual.dtype().unwrap(), DType::BFloat16);
    }

    #[test]
    fn quantized_switch_linear_with_transpose_false_matches_untransposed_gather_qmm() {
        // PrivacyFilter layout: weight [E=2, in=4, out_packed=4] (bits=4, gs=32 -> out=32),
        // scales/biases [E=2, in=4, out/32=1].
        let input =
            MxArray::from_bfloat16(&[half::bf16::from_f32(0.5).to_bits(); 2 * 4], &[2, 1, 1, 4])
                .unwrap();
        let indices = MxArray::from_uint32(&[0, 1], &[2, 1]).unwrap();
        let weight = MxArray::from_uint32(&[0x7654_3210; 2 * 4 * 4], &[2, 4, 4]).unwrap();
        let scales =
            MxArray::from_float16(&[half::f16::from_f32(0.03125).to_bits(); 2 * 4], &[2, 4, 1])
                .unwrap();
        let biases =
            MxArray::from_float16(&[half::f16::from_f32(-0.25).to_bits(); 2 * 4], &[2, 4, 1])
                .unwrap();

        let raw_handle = unsafe {
            sys::mlx_gather_qmm(
                input.handle.0,
                weight.handle.0,
                scales.handle.0,
                biases.handle.0,
                std::ptr::null_mut(),
                indices.handle.0,
                false,
                32,
                4,
                c"affine".as_ptr(),
                false,
            )
        };
        let expected = MxArray::from_handle(raw_handle, "raw_untransposed_gather_qmm")
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let qsl = QuantizedSwitchLinear::new(
            weight,
            scales,
            Some(biases),
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        )
        .with_transpose(false);
        assert!(!qsl.transpose());
        let actual = qsl.forward(&input, &indices, false).unwrap();
        assert_eq!(actual.dtype().unwrap(), DType::BFloat16);
        assert_eq!(actual.shape().unwrap().to_vec(), vec![2, 1, 1, 32]);
        actual.eval();
        expected.eval();
        assert_eq!(
            actual.to_uint16_native().unwrap(),
            expected.to_uint16_native().unwrap(),
            "with_transpose(false) must match untransposed mlx_gather_qmm"
        );
    }
}

#[cfg(test)]
mod gate_up_merge_tests {
    use super::*;
    use crate::array::DType;

    /// Affine-quantize a `[N, K]` bf16 weight with `mlx_quantize`, returning the
    /// packed `(weight, scales, biases)` triple `QuantizedLinear::new` expects.
    fn quantize_affine(
        weight: &MxArray,
        group_size: i32,
        bits: i32,
    ) -> (MxArray, MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize affine failed");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
            MxArray::from_handle(out_b, "b").expect("b"),
        )
    }

    fn bf16_weight(seed: u64, n: i64, k: i64) -> MxArray {
        // Deterministic pseudo-random-ish pattern, no RNG dependency.
        let len = (n * k) as usize;
        let vals: Vec<u16> = (0..len)
            .map(|i| {
                let h = (i as u64).wrapping_mul(0x9E37_79B9).wrapping_add(seed);
                half::bf16::from_f32(((h % 1024) as f32 - 512.0) / 128.0).to_bits()
            })
            .collect();
        MxArray::from_bfloat16(&vals, &[n, k]).unwrap()
    }

    fn make_affine_linear(weight: &MxArray, group_size: i32, bits: i32) -> QuantizedLinear {
        let (w, s, b) = quantize_affine(weight, group_size, bits);
        QuantizedLinear::new(
            w,
            s,
            Some(b),
            None,
            group_size,
            bits,
            DEFAULT_QUANT_MODE.to_string(),
        )
    }

    fn assert_bit_identical(a: &MxArray, b: &MxArray, ctx: &str) {
        a.eval();
        b.eval();
        assert_eq!(
            a.to_uint16_native().unwrap(),
            b.to_uint16_native().unwrap(),
            "{ctx}: outputs differ"
        );
    }

    #[test]
    fn concat_rows_matches_separate_forwards_bit_identical() {
        let (n1, n2, k) = (48i64, 32i64, 128i64);
        let gate = make_affine_linear(&bf16_weight(7, n1, k), 32, 4);
        let up = make_affine_linear(&bf16_weight(11, n2, k), 32, 4);

        let merged = gate
            .concat_rows(&up)
            .unwrap()
            .expect("same-format projections must merge");

        // Different M tile widths exercise qmv / qmv_wide / qmm dispatch.
        for m in [1i64, 2, 4, 6, 8, 16] {
            let x = bf16_weight(3 + m as u64, m, k);
            let combined = merged.forward(&x).unwrap();
            let last = combined.ndim().unwrap() as usize - 1;
            let got_gate = combined.slice_axis(last, 0, n1).unwrap();
            let got_up = combined.slice_axis(last, n1, n1 + n2).unwrap();
            assert_bit_identical(&got_gate, &gate.forward(&x).unwrap(), "gate half");
            assert_bit_identical(&got_up, &up.forward(&x).unwrap(), "up half");
        }
    }

    #[test]
    fn concat_rows_rejects_incompatible_pairs() {
        let w = bf16_weight(5, 32, 128);
        let gate = make_affine_linear(&w, 32, 4);
        let other_group = make_affine_linear(&w, 64, 4);
        let other_bits = make_affine_linear(&w, 32, 8);
        let mxfp4 = {
            let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
            let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
            let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
            assert!(unsafe {
                sys::mlx_quantize(
                    w.as_raw_ptr(),
                    32,
                    4,
                    c"mxfp4".as_ptr(),
                    &mut out_q,
                    &mut out_s,
                    &mut out_b,
                )
            });
            QuantizedLinear::new(
                MxArray::from_handle(out_q, "q").unwrap(),
                MxArray::from_handle(out_s, "s").unwrap(),
                None,
                None,
                32,
                4,
                MXFP4_MODE.to_string(),
            )
        };
        assert!(gate.concat_rows(&other_group).unwrap().is_none());
        assert!(gate.concat_rows(&other_bits).unwrap().is_none());
        assert!(gate.concat_rows(&mxfp4).unwrap().is_none());

        // Mismatched K (input width) cannot share a matmul.
        let narrow = make_affine_linear(&bf16_weight(9, 32, 64), 32, 4);
        assert!(gate.concat_rows(&narrow).unwrap().is_none());
    }

    /// Two keyed mxfp8 calibration sites merge (loaders attach `amax_key` to
    /// every attn/GDN site regardless of recipe): the merged projection
    /// records the shared input's `max|x|` under BOTH keys, and each key's
    /// slice view keeps recording under its own key when the merged path is
    /// not taken.
    #[test]
    fn concat_rows_preserves_calibration_keys() {
        use crate::calibration::activation_amax::{ActivationAmaxCollector, CALIB_TEST_LOCK};

        let _g = CALIB_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ActivationAmaxCollector::disarm_current_thread();
        let _ = ActivationAmaxCollector::take();

        let (n, k) = (32i64, 64i64); // k % MXFP8_GROUP_SIZE == 0
        let w_bf16 = bf16_weight(29, 2 * n, k);
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        assert!(unsafe {
            sys::mlx_quantize(
                w_bf16.as_raw_ptr(),
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                c"mxfp8".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        });
        let w_q = MxArray::from_handle(out_q, "q").unwrap();
        let scales = MxArray::from_handle(out_s, "s").unwrap();
        let make = |w: &MxArray, s: &MxArray, key: &str| {
            QuantizedLinear::new(
                w.clone(),
                s.clone(),
                None,
                None,
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                MXFP8_MODE.to_string(),
            )
            .with_amax_key(Some(key.to_string()))
        };
        let key_a = "layers.0.self_attn.k_proj";
        let key_b = "layers.0.self_attn.v_proj";
        let a = make(
            &w_q.slice_axis(0, 0, n).unwrap(),
            &scales.slice_axis(0, 0, n).unwrap(),
            key_a,
        );
        let b = make(
            &w_q.slice_axis(0, n, 2 * n).unwrap(),
            &scales.slice_axis(0, n, 2 * n).unwrap(),
            key_b,
        );
        let merged = a
            .concat_rows(&b)
            .unwrap()
            .expect("two keyed mxfp8 sites must merge");

        let x = bf16_weight(31, 4, k);
        let expected = {
            let xv = x.astype(DType::Float32).unwrap();
            xv.eval();
            xv.to_float32()
                .unwrap()
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max)
        };

        // Merged forward records under both source keys.
        ActivationAmaxCollector::arm_current_thread();
        let _ = merged.forward(&x).unwrap();
        ActivationAmaxCollector::disarm_current_thread();
        let recorded = ActivationAmaxCollector::take();
        for key in [key_a, key_b] {
            let got = recorded
                .get(key)
                .copied()
                .unwrap_or_else(|| panic!("merged projection must record under {key}"));
            assert!(
                (got - expected).abs() <= 1e-4,
                "{key}: recorded {got} vs expected {expected}"
            );
        }

        // A keyless slice view re-keyed to its source still records on its
        // own (the env-killed-merge fallback path).
        let view = merged
            .slice_rows(0, n)
            .unwrap()
            .with_amax_key(Some(key_a.to_string()));
        ActivationAmaxCollector::arm_current_thread();
        let _ = view.forward(&x).unwrap();
        ActivationAmaxCollector::disarm_current_thread();
        let recorded = ActivationAmaxCollector::take();
        assert!(recorded.contains_key(key_a));
        assert!(!recorded.contains_key(key_b));
    }

    #[test]
    fn quantized_mlp_finalize_gate_up_is_bit_identical_and_keeps_getters() {
        let (i, k) = (64i64, 128i64);
        let gate = make_affine_linear(&bf16_weight(13, i, k), 32, 4);
        let up = make_affine_linear(&bf16_weight(17, i, k), 32, 4);
        // down: [K_out=K_hidden, K_in=I] — reuse the affine helper.
        let down = make_affine_linear(&bf16_weight(19, k, i), 32, 4);

        let gate_w = gate.get_weight().clone();
        let up_w = up.get_weight().clone();
        let mut mlp = MLPVariant::Quantized {
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
            gate_up: None,
        };

        for m in [1i64, 6, 8] {
            let x = bf16_weight(23 + m as u64, m, k);
            let want = mlp.forward(&x).unwrap();
            // Re-finalize must be a no-op once merged (idempotent).
            mlp.finalize_gate_up().unwrap();
            mlp.finalize_gate_up().unwrap();
            let got = mlp.forward(&x).unwrap();
            assert_bit_identical(&got, &want, "merged vs unmerged MLP");
        }

        // Getters still expose per-projection packed rows (views).
        assert_eq!(
            mlp.get_gate_proj_weight().shape().unwrap().to_vec(),
            gate_w.shape().unwrap().to_vec()
        );
        assert_eq!(
            mlp.get_gate_proj_weight().to_uint32().unwrap().to_vec(),
            gate_w.to_uint32().unwrap().to_vec(),
            "gate rows must be the leading slice of the merged weight"
        );
        assert_eq!(
            mlp.get_up_proj_weight().to_uint32().unwrap().to_vec(),
            up_w.to_uint32().unwrap().to_vec(),
        );
    }
}

#[cfg(test)]
mod affine_qmv_wide_lock_tests {
    use super::*;
    use crate::array::DType;

    fn quantize(weight: &MxArray, group_size: i32, bits: i32) -> (MxArray, MxArray, MxArray) {
        let mut q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut q,
                &mut s,
                &mut b,
            )
        };
        assert!(ok, "mlx_quantize affine failed");
        (
            MxArray::from_handle(q, "q").unwrap(),
            MxArray::from_handle(s, "s").unwrap(),
            MxArray::from_handle(b, "b").unwrap(),
        )
    }

    /// Deterministic values without an RNG; `fine` leaves bits that BF16
    /// cannot hold, so the F32 variant is a genuine F32 input.
    fn pattern(seed: u64, len: usize, fine: bool) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let h = (i as u64 ^ seed)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left(17)
                    .wrapping_add(seed);
                let coarse = ((h % 2048) as f32 - 1024.0) / 256.0;
                if fine {
                    coarse + ((h >> 20) % 1000) as f32 * 1.0e-6
                } else {
                    coarse
                }
            })
            .collect()
    }

    fn fnv(hash: &mut u64, bytes: impl IntoIterator<Item = u8>) {
        for byte in bytes {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    fn qmm(x: &MxArray, w: &MxArray, s: &MxArray, b: &MxArray, gs: i32, bits: i32) -> MxArray {
        let handle = unsafe {
            sys::mlx_quantized_matmul(
                x.handle.0,
                w.handle.0,
                s.handle.0,
                b.handle.0,
                true,
                gs,
                bits,
                c"affine".as_ptr(),
            )
        };
        let y = MxArray::from_handle(handle, "qmm").unwrap();
        y.eval();
        y
    }

    /// Output bits of the affine `qmv_wide` kernels (M = 2..8, both tile caps)
    /// recorded on an M5 (GPU gen 17) before the kernel gained a separate
    /// scale type. Variants: BF16 x with BF16 sidecars, F32 x with F32
    /// sidecars, and BF16 x with F32 sidecars (promoted to the F32 kernel).
    /// Singleton `[1, ...]` batch views keep every case on `_batch_0` `qmv_wide`
    /// across NAX (`#4682`), non-NAX `g17p`, and `MLX_ENABLE_TF32=0`.
    #[test]
    fn affine_qmv_wide_outputs_hash_locked() {
        if !unsafe { sys::mlx_metal_is_available() } {
            eprintln!("SKIP affine_qmv_wide_outputs_hash_locked: no Metal");
            return;
        }
        let arch = unsafe { sys::mlx_gpu_architecture_gen() };
        if arch != 17 {
            eprintln!(
                "SKIP affine_qmv_wide_outputs_hash_locked: hashes recorded on GPU gen 17, this is {arch}"
            );
            return;
        }
        const EXPECTED: &[(&str, u64)] = &[
            ("gs32_b4_n40_k768_bf16", 0xE959_49D8_9222_7145),
            ("gs32_b4_n40_k768_f32", 0xFE8D_BABC_6F5B_8694),
            ("gs32_b4_n40_k768_bf16x_f32s", 0xF5F3_A62C_0411_87AE),
            ("gs32_b4_n2048_k256_bf16", 0xC223_B96B_B6A3_B1B3),
            ("gs32_b4_n2048_k256_f32", 0x778A_0F43_DA22_BE73),
            ("gs32_b4_n2048_k256_bf16x_f32s", 0xE69D_EF7C_3E8D_1976),
            ("gs32_b8_n40_k768_bf16", 0x3112_1A8E_72EF_DECE),
            ("gs32_b8_n40_k768_f32", 0xC8F3_AB62_6C10_B00D),
            ("gs32_b8_n40_k768_bf16x_f32s", 0x2F08_A8D9_4DCD_E1C9),
            ("gs32_b8_n2048_k256_bf16", 0x1D05_D26E_BC61_1E68),
            ("gs32_b8_n2048_k256_f32", 0xBC58_F0AA_5264_5C74),
            ("gs32_b8_n2048_k256_bf16x_f32s", 0x7C7B_A989_7953_C2FC),
            ("gs64_b4_n40_k768_bf16", 0x4AEC_574E_57B0_B5E8),
            ("gs64_b4_n40_k768_f32", 0x3622_6BBE_2B41_2E20),
            ("gs64_b4_n40_k768_bf16x_f32s", 0x990D_3728_44D1_5BFE),
            ("gs64_b4_n2048_k256_bf16", 0x1C8A_762F_8862_241B),
            ("gs64_b4_n2048_k256_f32", 0x476C_6C5D_C588_994E),
            ("gs64_b4_n2048_k256_bf16x_f32s", 0xBD06_D6D6_979F_8AC8),
            ("gs64_b8_n40_k768_bf16", 0x1A8B_4D7E_5314_2D71),
            ("gs64_b8_n40_k768_f32", 0x1F6E_E45D_4D22_C7E4),
            ("gs64_b8_n40_k768_bf16x_f32s", 0xC5EF_6FB7_CE18_8BBF),
            ("gs64_b8_n2048_k256_bf16", 0x3A53_A1D8_DF2A_1051),
            ("gs64_b8_n2048_k256_f32", 0xC90C_E0A3_BA3E_906D),
            ("gs64_b8_n2048_k256_bf16x_f32s", 0x2AE8_B026_94F3_C2AA),
        ];
        let mut got = Vec::new();
        for (gs, bits) in [(32, 4), (32, 8), (64, 4), (64, 8)] {
            for (n, k) in [(40i64, 768i64), (2048, 256)] {
                let wf = pattern(n as u64 * 31 + k as u64, (n * k) as usize, true);
                let w32 = MxArray::from_float32(&wf, &[n, k]).unwrap();
                let w16 = w32.astype(DType::BFloat16).unwrap();
                let (q16, s16, b16) = quantize(&w16, gs, bits);
                let (q32, s32, b32) = quantize(&w32, gs, bits);
                let (s16p, b16p) = (
                    s16.astype(DType::Float32).unwrap(),
                    b16.astype(DType::Float32).unwrap(),
                );
                // Upstream `#4682` routes non-batched `M = 8, N = 2048` (`M*N >= 16384`)
                // on NAX to `qmm_nax`. A zero-copy `[1, ...]` view clears `non_batched`
                // while keeping `B = 1` (`_batch_0`), holding all 24 cases on `qmv_wide`
                // across both NAX (`g17s`/`g17d`/`g17g`) and non-NAX (`g17p`) gen-17 GPUs.
                let (q16, s16, b16) = (
                    q16.expand_dims(0).unwrap(),
                    s16.expand_dims(0).unwrap(),
                    b16.expand_dims(0).unwrap(),
                );
                let (q32, s32, b32) = (
                    q32.expand_dims(0).unwrap(),
                    s32.expand_dims(0).unwrap(),
                    b32.expand_dims(0).unwrap(),
                );
                let (s16p, b16p) = (s16p.expand_dims(0).unwrap(), b16p.expand_dims(0).unwrap());
                for variant in ["bf16", "f32", "bf16x_f32s"] {
                    let mut hash = 0xCBF2_9CE4_8422_2325u64;
                    for m in 2i64..=8 {
                        let xf = pattern(m as u64 * 7 + bits as u64, (m * k) as usize, true);
                        let x32 = MxArray::from_float32(&xf, &[1, m, k]).unwrap();
                        let x16 = x32.astype(DType::BFloat16).unwrap();
                        let y = match variant {
                            "bf16" => qmm(&x16, &q16, &s16, &b16, gs, bits),
                            "f32" => qmm(&x32, &q32, &s32, &b32, gs, bits),
                            _ => qmm(&x16, &q16, &s16p, &b16p, gs, bits),
                        };
                        if y.dtype().unwrap() == DType::Float32 {
                            let v = y.to_float32().unwrap();
                            fnv(&mut hash, v.iter().flat_map(|f| f.to_bits().to_le_bytes()));
                        } else {
                            let v = y.to_uint16_native().unwrap();
                            fnv(&mut hash, v.iter().flat_map(|h| h.to_le_bytes()));
                        }
                    }
                    got.push((format!("gs{gs}_b{bits}_n{n}_k{k}_{variant}"), hash));
                }
            }
        }
        for (label, hash) in &got {
            eprintln!("        (\"{label}\", 0x{hash:016X}),");
        }
        let expected: Vec<(String, u64)> =
            EXPECTED.iter().map(|(l, h)| (l.to_string(), *h)).collect();
        assert_eq!(got, expected, "affine qmv_wide output bits moved");
    }

    fn bf16_bits(y: &MxArray) -> Vec<u16> {
        y.eval();
        assert_eq!(y.dtype().unwrap(), DType::BFloat16);
        y.to_uint16_native().unwrap()
    }

    /// The promoted path the mixed primitive replaces: F32 x, F32 kernels,
    /// then one cast to BF16. Set `pin_qmv_wide` for native `qmv_wide` rows
    /// (`gen >= 15`, `M = 2..=8`, `gs = 32`, `bits = 8`) so a zero-copy
    /// `[1, N, ...]` weight view clears `non_batched` and holds MLX's reference
    /// on `_batch_0` `affine_qmv_wide` across both NAX (`#4682` `qmm_splitk_nax`)
    /// and pre-NAX (`#4787` `affine_qmv_mma`) GPUs.
    fn promoted(
        x: &MxArray,
        w: &MxArray,
        s: &MxArray,
        b: &MxArray,
        gs: i32,
        bits: i32,
        pin_qmv_wide: bool,
    ) -> Vec<u16> {
        let x32 = x.astype(DType::Float32).unwrap();
        let y = if pin_qmv_wide {
            let w3 = w.expand_dims(0).unwrap();
            let s3 = s.expand_dims(0).unwrap();
            let b3 = b.expand_dims(0).unwrap();
            qmm(&x32, &w3, &s3, &b3, gs, bits)
        } else {
            qmm(&x32, w, s, b, gs, bits)
        };
        bf16_bits(&y.astype(DType::BFloat16).unwrap())
    }

    fn mixed_ffi(
        x: &MxArray,
        w: &MxArray,
        s: &MxArray,
        b: &MxArray,
        gs: i32,
        bits: i32,
    ) -> Option<MxArray> {
        let handle = unsafe {
            sys::mlx_quantized_matmul_affine_bf16(
                x.handle.0, w.handle.0, s.handle.0, b.handle.0, gs, bits,
            )
        };
        (!handle.is_null()).then(|| MxArray::from_handle(handle, "mixed").unwrap())
    }

    /// GGUF-style sidecars: FP16 storage (more mantissa than BF16, so a BF16
    /// rounding of a scale is visible), promoted to F32 at load.
    fn gguf_linear(n: i64, k: i64, gs: i32, bits: i32) -> QuantizedLinear {
        let w = MxArray::random_normal(&[n, k], 0.0, 0.05, Some(DType::Float32)).unwrap();
        let (q, s, b) = quantize(&w, gs, bits);
        let mut linear = QuantizedLinear::new(
            q,
            s.astype(DType::Float16).unwrap(),
            Some(b.astype(DType::Float16).unwrap()),
            None,
            gs,
            bits,
            DEFAULT_QUANT_MODE.to_string(),
        );
        linear
            .promote_affine_sidecars_to_f32(DType::BFloat16)
            .unwrap();
        assert_eq!(linear.get_scales().dtype().unwrap(), DType::Float32);
        linear
    }

    /// BF16 x with F32 affine sidecars: `QuantizedLinear::forward` (the
    /// mixed primitive for 2..=8 rows) and the mixed FFI at every row count
    /// (native qmv_wide or the in-primitive promoted fallback) must equal the
    /// promoted F32 path bit for bit.
    #[test]
    fn affine_q8_bf16_mixed_matches_promoted_path_bitwise() {
        if !unsafe { sys::mlx_metal_is_available() } {
            eprintln!("SKIP affine_q8_bf16_mixed_matches_promoted_path_bitwise: no Metal");
            return;
        }
        let gpu_gen = unsafe { sys::mlx_test_kquant_gpu_gen() };
        let mut cases = 0;
        for (n, k) in [
            (96i64, 512i64),
            (256, 512),
            (2048, 512),
            (17, 512),
            (96, 128),
        ] {
            let linear = gguf_linear(n, k, 32, 8);
            let (w, s) = (linear.get_weight(), linear.get_scales());
            let b = linear.get_biases().unwrap();
            let rounded = s
                .astype(DType::BFloat16)
                .unwrap()
                .astype(DType::Float32)
                .unwrap();
            assert_ne!(
                rounded.to_float32().unwrap().to_vec(),
                s.to_float32().unwrap().to_vec(),
                "scales must carry more precision than BF16"
            );
            for seed in 0..2u64 {
                for amp in [1.0e-3f64, 30.0] {
                    for m in [1i64, 2, 4, 5, 7, 8, 9, 64] {
                        let x = MxArray::random_normal(&[1, m, k], 0.0, amp, Some(DType::Float32))
                            .unwrap()
                            .mul_scalar(1.0 + seed as f64 * 0.37)
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap();
                        let native = gpu_gen >= 15 && k != 64 && k != 128 && (2..=8).contains(&m);
                        let want = promoted(&x, w, s, b, 32, 8, native);
                        let ctx = format!("N={n} K={k} M={m} seed={seed} amp={amp}");
                        assert_eq!(
                            bf16_bits(&linear.forward(&x).unwrap()),
                            want,
                            "forward {ctx}"
                        );
                        let check_nv =
                            gpu_gen >= 15 && n == 2048 && seed == 0 && (m == 5 || m == 7);
                        if check_nv {
                            unsafe { sys::mlx_test_kquant_counting(true) };
                        }
                        let direct = mixed_ffi(&x, w, s, b, 32, 8).expect("mixed FFI accepts");
                        let direct_bits = bf16_bits(&direct);
                        if check_nv {
                            let fam =
                                std::ffi::CString::new(format!("affine_mixed_qmv_wide_nv{m}"))
                                    .unwrap();
                            let count = unsafe { sys::mlx_test_kquant_family_count(fam.as_ptr()) };
                            unsafe { sys::mlx_test_kquant_counting(false) };
                            assert_eq!(
                                count, 1,
                                "{ctx}: must dispatch affine_mixed_qmv_wide_nv{m} (got {count})"
                            );
                        }
                        assert_eq!(direct_bits, want, "mixed FFI {ctx}");
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 5 * 2 * 2 * 8);
    }

    /// Operands the native kernel does not cover (4-bit / group 64, a
    /// transposed x, batched rows) take the in-primitive promoted fallback,
    /// which must also equal the promoted path bit for bit.
    #[test]
    fn affine_mixed_fallback_matches_promoted_path_bitwise() {
        if !unsafe { sys::mlx_metal_is_available() } {
            eprintln!("SKIP affine_mixed_fallback_matches_promoted_path_bitwise: no Metal");
            return;
        }
        let mut cases = 0;
        for (gs, bits) in [(64, 8), (32, 4), (64, 4)] {
            let linear = gguf_linear(96, 768, gs, bits);
            let (w, s) = (linear.get_weight(), linear.get_scales());
            let b = linear.get_biases().unwrap();
            for m in [1i64, 2, 5, 8, 12] {
                let x = MxArray::random_normal(&[m, 768], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
                let want = promoted(&x, w, s, b, gs, bits, false);
                let got = mixed_ffi(&x, w, s, b, gs, bits).expect("mixed FFI accepts");
                assert_eq!(bf16_bits(&got), want, "gs={gs} bits={bits} M={m}");
                cases += 1;
            }
        }
        let linear = gguf_linear(96, 768, 32, 8);
        let (w, s) = (linear.get_weight(), linear.get_scales());
        let b = linear.get_biases().unwrap();
        let wide = MxArray::random_normal(&[768, 6], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        let transposed = wide.transpose(Some(&[1, 0])).unwrap();
        let batched =
            MxArray::random_normal(&[3, 4, 768], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        for x in [&transposed, &batched] {
            let want = promoted(x, w, s, b, 32, 8, false);
            assert_eq!(bf16_bits(&mixed_ffi(x, w, s, b, 32, 8).unwrap()), want);
            cases += 1;
        }
        assert_eq!(cases, 17);
    }

    #[test]
    fn affine_mixed_ffi_rejects_other_operands() {
        if !unsafe { sys::mlx_metal_is_available() } {
            eprintln!("SKIP affine_mixed_ffi_rejects_other_operands: no Metal");
            return;
        }
        let linear = gguf_linear(96, 256, 32, 8);
        let (w, s) = (linear.get_weight(), linear.get_scales());
        let b = linear.get_biases().unwrap();
        let x = MxArray::random_normal(&[4, 256], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        assert!(mixed_ffi(&x, w, s, b, 32, 8).is_some());
        let x16 = x.astype(DType::Float16).unwrap();
        assert!(mixed_ffi(&x16, w, s, b, 32, 8).is_none(), "f16 x");
        let x32 = x.astype(DType::Float32).unwrap();
        assert!(mixed_ffi(&x32, w, s, b, 32, 8).is_none(), "f32 x");
        let s16 = s.astype(DType::BFloat16).unwrap();
        let b16 = b.astype(DType::BFloat16).unwrap();
        assert!(
            mixed_ffi(&x, w, &s16, &b16, 32, 8).is_none(),
            "bf16 sidecars"
        );
        assert!(mixed_ffi(&x, w, s, &b16, 32, 8).is_none(), "mixed sidecars");
        assert!(
            mixed_ffi(&x, w, s, b, 64, 8).is_none(),
            "group size vs sidecar shape"
        );
        assert!(
            mixed_ffi(&x, w, s, b, 32, 4).is_none(),
            "bits vs packed width"
        );
        let narrow = MxArray::random_normal(&[4, 128], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        assert!(mixed_ffi(&narrow, w, s, b, 32, 8).is_none(), "K mismatch");
    }
}

/// Packed-row gather tests for [`QuantizedLinear::take_dequantized_rows`]:
/// every clef-loadable backend must produce rows bit-identical to
/// `dequantized_weight().take(ids)`.
#[cfg(test)]
mod clef_row_gather_tests {
    use super::*;
    use crate::array::DType;

    fn quantize_affine(
        weight: &MxArray,
        group_size: i32,
        bits: i32,
    ) -> (MxArray, MxArray, MxArray) {
        let mut q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut q,
                &mut s,
                &mut b,
            )
        };
        assert!(ok, "mlx_quantize affine failed");
        (
            MxArray::from_handle(q, "q").unwrap(),
            MxArray::from_handle(s, "s").unwrap(),
            MxArray::from_handle(b, "b").unwrap(),
        )
    }

    fn ids_array(row_ids: &[u32]) -> MxArray {
        MxArray::from_uint32(row_ids, &[row_ids.len() as i64]).unwrap()
    }

    /// Bit-exact row parity: dequantized dtypes (f16/bf16/f32) widen to f32
    /// losslessly, so f32-vector equality is bitwise equality.
    fn assert_rows_bit_identical(got: &MxArray, want: &MxArray, ctx: &str) {
        got.eval();
        want.eval();
        let g = got
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let w = want
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        assert_eq!(g, w, "{ctx}: gathered rows must equal dequantize-then-take");
    }

    /// A fabricated row-major Q6_K projection (`K` a whole 256-value
    /// super-block, `N` whole 64-row tiles): uint32 `[N, K*6/32]` codes,
    /// int8 `[N, 16]` sub-scales, f16 `[N, 1]` super-scales.
    fn synth_q6k(n: i64, k: i64, seed: u64) -> QuantizedLinear {
        let mut state = seed;
        let mut next_u32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let words = k * 6 / 32;
        let w: Vec<u32> = (0..n * words).map(|_| next_u32()).collect();
        let weight = MxArray::from_uint32(&w, &[n, words]).unwrap();
        let sv: Vec<f32> = (0..n * 16)
            .map(|_| (next_u32() % 255) as f32 - 127.0)
            .collect();
        let scales = MxArray::from_float32(&sv, &[n, 16])
            .unwrap()
            .astype(DType::Int8)
            .unwrap();
        let bv: Vec<f32> = (0..n)
            .map(|_| (next_u32() % 100) as f32 * 1e-4 + 1e-3)
            .collect();
        let biases = MxArray::from_float32(&bv, &[n, 1])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        QuantizedLinear::new(weight, scales, Some(biases), None, 16, 6, "q6k".to_string())
    }

    /// A fabricated row-major Q4_K projection — the `has_min` contract the
    /// untile math must respect: uint32 `[N, K*4/32]` codes, uint8 `[N, 16]`
    /// packed (sc, m) sub-pairs, f16 `[N, 2]` `(d, dmin)` per super-block.
    fn synth_q4k(n: i64, k: i64, seed: u64) -> QuantizedLinear {
        let mut state = seed;
        let mut next_u32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let words = k * 4 / 32;
        let w: Vec<u32> = (0..n * words).map(|_| next_u32()).collect();
        let weight = MxArray::from_uint32(&w, &[n, words]).unwrap();
        let sv: Vec<i64> = (0..n * 16).map(|_| (next_u32() % 255) as i64).collect();
        let scales = MxArray::from_int64(&sv, &[n, 16])
            .unwrap()
            .astype(DType::Uint8)
            .unwrap();
        let bv: Vec<f32> = (0..n * 2)
            .map(|_| (next_u32() % 100) as f32 * 1e-4 + 1e-3)
            .collect();
        let biases = MxArray::from_float32(&bv, &[n, 2])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        QuantizedLinear::new(weight, scales, Some(biases), None, 32, 4, "q4k".to_string())
    }

    /// GGUF affine (Q8_0-style f16 sidecars, group 32): the packed gather
    /// must equal dequantize-then-take.
    #[test]
    fn affine_g32_gathered_rows_match_full_dequantize() {
        let (n, k) = (192i64, 256i64);
        let w = MxArray::random_normal(&[n, k], 0.0, 0.5, Some(DType::Float32)).unwrap();
        let (q, s, b) = quantize_affine(&w, 32, 8);
        let ql = QuantizedLinear::new(
            q,
            s.astype(DType::Float16).unwrap(),
            Some(b.astype(DType::Float16).unwrap()),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let ids: Vec<u32> = vec![0, 1, 63, 64, 65, 127, 191, 5, 5];
        let want = ql
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        let got = ql.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "affine g32 b8");
    }

    /// Row-major K-quant: same contract (the Q4_K_M clef lm_head arrives as
    /// `q6k` on hosts without Metal tiling).
    #[test]
    fn q6k_row_major_gathered_rows_match_full_dequantize() {
        let ql = synth_q6k(192, 256, 0xC1EF_0001);
        let ids: Vec<u32> = vec![0, 63, 64, 127, 128, 191, 7];
        let want = ql
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        let got = ql.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "q6k row-major");
    }

    /// Tiled64 K-quant: gather whole tiles, untile, then pick in-tile rows —
    /// must equal the row-major twin's dequantize-then-take, and must itself
    /// untile correctly (its own full dequant agrees too).
    #[test]
    fn q6k_t64_gathered_rows_match_full_dequantize() {
        let row_major = synth_q6k(192, 256, 0xC1EF_0001);
        let mut tiled = synth_q6k(192, 256, 0xC1EF_0001);
        assert!(
            tiled.tile_kquant_layout_any_shape().unwrap(),
            "q6k 192x256 must tile"
        );
        assert_eq!(tiled.mode(), "q6k@t64");
        let ids: Vec<u32> = vec![0, 63, 64, 127, 128, 191, 7, 100, 42];
        let want = row_major
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        // The tiled projection's own full-dequant reference agrees, so the
        // fast path is checked against BOTH references.
        let tiled_full = tiled
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        assert_rows_bit_identical(&tiled_full, &want, "q6k@t64 full dequant");
        let got = tiled.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "q6k@t64 gathered rows");
    }

    /// The has_min sibling: Q4_K carries dual `(d, dmin)` bias entries per
    /// super-block, so its Tiled64 untile unit differs from q6k's — gather,
    /// untile, and select must stay bit-exact under it.
    #[test]
    fn q4k_t64_gathered_rows_match_full_dequantize() {
        let row_major = synth_q4k(192, 256, 0xC1EF_0002);
        let mut tiled = synth_q4k(192, 256, 0xC1EF_0002);
        assert!(
            tiled.tile_kquant_layout_any_shape().unwrap(),
            "q4k 192x256 must tile"
        );
        assert_eq!(tiled.mode(), "q4k@t64");
        let ids: Vec<u32> = vec![0, 63, 64, 127, 128, 191, 7, 100, 42];
        let want = row_major
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        let got = tiled.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "q4k@t64 gathered rows");
    }

    /// The affine K-quant contract (`a8g64@t64`): after the tile gather +
    /// untile the bytes dequantize as plain `affine`.
    #[test]
    fn affine_a8g64_t64_gathered_rows_match_full_dequantize() {
        let (n, k) = (192i64, 256i64);
        let w = MxArray::random_normal(&[n, k], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
        let (q, s, b) = quantize_affine(&w, 64, 8);
        let s = s.astype(DType::BFloat16).unwrap();
        let b = b.astype(DType::BFloat16).unwrap();
        let row_major = QuantizedLinear::new(
            q.clone(),
            s.clone(),
            Some(b.clone()),
            None,
            64,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let mut tiled =
            QuantizedLinear::new(q, s, Some(b), None, 64, 8, DEFAULT_QUANT_MODE.to_string());
        assert!(
            tiled.tile_kquant_layout_any_shape().unwrap(),
            "affine 8/64 192x256 must tile"
        );
        assert_eq!(tiled.mode(), "a8g64@t64");
        let ids: Vec<u32> = vec![0, 63, 64, 127, 191, 9];
        let want = row_major
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        let got = tiled.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "a8g64@t64 gathered rows");
    }

    /// sym8 has no `mlx_dequantize` contract (`dequantized_weight` errors);
    /// the gather path decodes rows as int8 * f32 per-row scale.
    #[test]
    fn sym8_gathered_rows_scale_int8() {
        let (n, k) = (96i64, 64i64);
        let mut state = 0x5197_0001u64;
        let mut next_int = |lo: i32, hi: i32| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((state >> 33) % ((hi - lo + 1) as u64)) as i32
        };
        let q: Vec<f32> = (0..n * k).map(|_| next_int(-127, 127) as f32).collect();
        let weight = MxArray::from_float32(&q, &[n, k])
            .unwrap()
            .astype(DType::Int8)
            .unwrap();
        let sv: Vec<f32> = (0..n)
            .map(|_| 0.001 + (next_int(1, 1000) as f32) * 1e-5)
            .collect();
        let s_w = MxArray::from_float32(&sv, &[n]).unwrap();
        let ql = QuantizedLinear::new_sym8(weight.clone(), s_w.clone(), None);
        assert!(ql.dequantized_weight().is_err(), "sym8 has no dequant pack");
        let ids: Vec<u32> = vec![0, 3, 95, 3];
        let got = ql.take_dequantized_rows(&ids).unwrap();
        let want = weight
            .take(&ids_array(&ids), 0)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .mul(
                &s_w.take(&ids_array(&ids), 0)
                    .unwrap()
                    .expand_dims(-1)
                    .unwrap(),
            )
            .unwrap();
        assert_rows_bit_identical(&got, &want, "sym8 int8*scale rows");
    }

    /// Plain E4M3 keeps a resident BF16 reconstruction; the gather reads it
    /// directly (same table `dequantized_weight` returns).
    #[test]
    fn fp8_e4m3_gathered_rows_use_resident_reconstruction() {
        let recon = MxArray::random_normal(&[64, 32], 0.0, 0.1, Some(DType::BFloat16)).unwrap();
        let w = MxArray::zeros(&[64, 32], Some(DType::Uint8)).unwrap();
        let s = MxArray::full(&[64, 1], napi::Either::A(1.0f64), Some(DType::Float32)).unwrap();
        let ql = QuantizedLinear::new_fp8_e4m3(w, s, recon.clone(), None);
        let ids: Vec<u32> = vec![5, 0, 63];
        let want = recon.take(&ids_array(&ids), 0).unwrap();
        let got = ql.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "fp8_e4m3 resident rows");
    }

    #[test]
    fn quantized_switch_linear_outer_scale_applies_per_expert_and_preserves_dtype() -> Result<()> {
        use crate::array::DType;
        // 3 experts, N=4, K=64 (NVFP4: weight [3, 4, 8] uint32, scales [3, 4, 4] uint8).
        // Pack all codes = 2 (E2M1 value 1.0) and all scales = 0x38 (E4M3 value 1.0).
        let weight_words = vec![0x2222_2222u32; 3 * 4 * 8];
        let scale_bytes = vec![0x38u8; 3 * 4 * 4];
        let outer_vals = vec![2.0f32, 0.5f32, -3.0f32];
        let weight = MxArray::from_uint32(&weight_words, &[3, 4, 8])?;
        let scales = MxArray::from_uint8(&scale_bytes, &[3, 4, 4])?;
        let outer = MxArray::from_float32(&outer_vals, &[3])?;

        let mut params = HashMap::new();
        params.insert("moe.down_proj.weight".to_string(), weight);
        params.insert("moe.down_proj.scales".to_string(), scales);
        params.insert("moe.down_proj.scale".to_string(), outer);

        let qsl = try_build_nvfp4_quantized_switch_linear(&params, "moe.down_proj")
            .expect("should build NVFP4 QuantizedSwitchLinear with .scale");
        assert!(qsl.outer_scale().is_some());

        // x: [T=2, 1, 1, K=64] BF16 ones -> raw dot per expert = 64.0
        let x = MxArray::from_float32(&vec![1.0f32; 2 * 64], &[2, 1, 1, 64])?
            .astype(DType::BFloat16)?;
        // indices: [T=2, top_k=2] -> [[0, 2], [1, 0]]
        let indices = MxArray::from_uint32(&[0, 2, 1, 0], &[2, 2])?;

        let raw = qsl.forward_without_outer_scale(&x, &indices, false)?;
        let scaled = qsl.forward(&x, &indices, false)?;
        assert_eq!(raw.dtype()?, DType::BFloat16);
        assert_eq!(scaled.dtype()?, DType::BFloat16);
        assert_eq!(scaled.shape()?.to_vec(), vec![2, 2, 1, 4]);

        let raw_vals = raw.to_float32()?;
        let scaled_vals = scaled.to_float32()?;
        for &v in raw_vals.iter() {
            assert!((v - 64.0).abs() < 1e-2, "raw expected 64.0, got {v}");
        }
        let expected_experts = [2.0f32, -3.0, 0.5, 2.0];
        for (slot, &mult) in expected_experts.iter().enumerate() {
            for j in 0..4 {
                let got = scaled_vals[slot * 4 + j];
                let want = 64.0 * mult;
                assert!(
                    (got - want).abs() < 1e-1,
                    "slot {slot} col {j}: got {got}, want {want}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn nvfp4_2d_outer_scale_directions_bias_dequant_slice_concat_and_f16_overflow() -> Result<()> {
        use crate::array::DType;
        // 2D NVFP4: N=8, K=64 -> weight [8, 8] uint32 (code 2 = E2M1 1.0), scales [8, 4] uint8 (0x38 = E4M3 1.0).
        // Unscaled W is all 1.0, so x = ones([1, 64]) -> raw matmul = 64.0.
        let w = MxArray::from_uint32(&vec![0x2222_2222u32; 8 * 8], &[8, 8])?;
        let s = MxArray::from_uint8(&[0x38u8; 8 * 4], &[8, 4])?;
        let bias = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[8])?;

        // 1. Upstream MLX `.global_scale` (= amax): multiplies by amax / 2688.0.
        let amax = 5376.0f32; // amax / 2688.0 = 2.0
        let mut params_gs = HashMap::new();
        params_gs.insert("proj.weight".to_string(), w.clone());
        params_gs.insert("proj.scales".to_string(), s.clone());
        params_gs.insert(
            "proj.global_scale".to_string(),
            MxArray::from_float32(&[amax], &[1])?,
        );
        let mut ql_gs = try_build_nvfp4_quantized_linear_with_policy(
            &params_gs,
            "proj",
            Nvfp4OuterScalePolicy::Standard,
        )?
        .expect("build 2D NVFP4 with global_scale");
        ql_gs.set_bias(Some(bias.clone()));
        assert_eq!(ql_gs.outer_scale().unwrap().to_float32()?[0], 2.0f32);

        let x_f32 = MxArray::ones(&[1, 64], Some(DType::Float32))?;
        let y_gs = ql_gs.forward(&x_f32)?.to_float32()?;
        // Expected: (64.0 * 2.0) + bias_j = 128.0 + (j + 1) (proves bias is NOT scaled!)
        for j in 0..8 {
            let want = 128.0 + (j + 1) as f32;
            assert!(
                (y_gs[j] - want).abs() < 1e-3,
                "2D global_scale col {j}: got {}, want {want}",
                y_gs[j]
            );
        }

        // dequantized_weight & take_dequantized_rows apply outer_scale (1.0 * 2.0 = 2.0)
        let dq = ql_gs.dequantized_weight()?.to_float32()?;
        assert!(dq.iter().all(|&v| (v - 2.0).abs() < 1e-4));
        let dq_rows = ql_gs.take_dequantized_rows(&[0, 7])?.to_float32()?;
        assert_eq!(dq_rows.len(), 2 * 64);
        assert!(dq_rows.iter().all(|&v| (v - 2.0).abs() < 1e-4));

        // concat_rows must refuse when either side has outer_scale; slice_rows must preserve it.
        assert!(ql_gs.concat_rows(&ql_gs)?.is_none());
        let sliced = ql_gs.slice_rows(2, 6)?;
        assert_eq!(sliced.outer_scale().unwrap().to_float32()?[0], 2.0f32);
        let y_sl = sliced.forward(&x_f32)?.to_float32()?;
        for j in 0..4 {
            let want = 128.0 + (j + 3) as f32;
            assert!((y_sl[j] - want).abs() < 1e-3);
        }

        // 2. ModelOpt `.weight_scale_2` & GGUF `.scale` multiply DIRECTLY (NO / 2688.0).
        for sidecar in [".weight_scale_2", ".scale"] {
            let mut p = HashMap::new();
            p.insert("proj.weight".to_string(), w.clone());
            p.insert("proj.scales".to_string(), s.clone());
            p.insert(
                format!("proj{sidecar}"),
                MxArray::from_float32(&[0.5f32], &[1])?,
            );
            let ql = try_build_nvfp4_quantized_linear_with_policy(
                &p,
                "proj",
                Nvfp4OuterScalePolicy::Standard,
            )?
            .unwrap();
            let y = ql.forward(&x_f32)?.to_float32()?;
            assert!(
                y.iter().all(|&v| (v - 32.0).abs() < 1e-3),
                "{sidecar}: got {:?}",
                y.as_ref()
            );
        }

        // 3. compressed-tensors `.weight_global_scale` (= 2688 / amax): divides (1.0 / val).
        let mut p_ct = HashMap::new();
        p_ct.insert("proj.weight".to_string(), w.clone());
        p_ct.insert("proj.scales".to_string(), s.clone());
        p_ct.insert(
            "proj.weight_global_scale".to_string(),
            MxArray::from_float32(&[4.0f32], &[1])?,
        );
        let ql_ct = try_build_nvfp4_quantized_linear_with_policy(
            &p_ct,
            "proj",
            Nvfp4OuterScalePolicy::Standard,
        )?
        .unwrap();
        let y_ct = ql_ct.forward(&x_f32)?.to_float32()?;
        assert!(y_ct.iter().all(|&v| (v - 16.0).abs() < 1e-3));

        // 4. Nemotron-H ExternalCaller policy must NOT touch `.global_scale`!
        let ql_ext = try_build_nvfp4_quantized_linear_with_policy(
            &params_gs,
            "proj",
            Nvfp4OuterScalePolicy::ExternalCaller,
        )?
        .unwrap();
        assert!(ql_ext.outer_scale().is_none());
        let y_ext = ql_ext.forward(&x_f32)?.to_float32()?;
        assert!(y_ext.iter().all(|&v| (v - 64.0).abs() < 1e-3));

        // 5. Float16 activation overflow guard: raw unscaled matmul > 65504 (F16 max),
        //    true scaled output = 50.0 (> 24.37 threshold!).
        //    Use E2M1 code 7 (6.0) + E4M3 scale 0x7E (448.0) -> each weight = 2688.0.
        //    With K=64 and x = 50 / 64 in F16, raw dot = 50 * 2688 = 134400 (overflows F16 to Inf!).
        //    With global_scale = 1.0 (outer_scale = 1 / 2688.0), true y = 50.0 (fits F16!).
        let w_max = MxArray::from_uint32(&vec![0x7777_7777u32; 8 * 8], &[8, 8])?;
        let s_max = MxArray::from_uint8(&[0x7Eu8; 8 * 4], &[8, 4])?;
        let mut p_ovf = HashMap::new();
        p_ovf.insert("ovf.weight".to_string(), w_max);
        p_ovf.insert("ovf.scales".to_string(), s_max);
        p_ovf.insert(
            "ovf.global_scale".to_string(),
            MxArray::from_float32(&[1.0f32], &[1])?,
        );
        let ql_ovf = try_build_nvfp4_quantized_linear_with_policy(
            &p_ovf,
            "ovf",
            Nvfp4OuterScalePolicy::Standard,
        )?
        .unwrap();
        let x_f16 =
            MxArray::from_float32(&vec![50.0f32 / 64.0; 64], &[1, 64])?.astype(DType::Float16)?;
        let y_f16 = ql_ovf.forward(&x_f16)?;
        assert_eq!(y_f16.dtype()?, DType::Float16);
        let y_f16_vals = y_f16.astype(DType::Float32)?.to_float32()?;
        for &v in y_f16_vals.iter() {
            assert!(
                v.is_finite() && (v - 50.0).abs() < 0.25,
                "2D F16 overflow guard failed: got {v}"
            );
        }

        Ok(())
    }

    #[test]
    fn nvfp4_3d_outer_scale_edge_cases_and_f16_overflow() -> Result<()> {
        use crate::array::DType;
        // 3D NVFP4: E=2, N=4, K=64, max E2M1 (6.0) * max E4M3 (448.0) = 2688.0 per weight.
        let w_max = MxArray::from_uint32(&vec![0x7777_7777u32; 2 * 4 * 8], &[2, 4, 8])?;
        let s_max = MxArray::from_uint8(&[0x7Eu8; 2 * 4 * 4], &[2, 4, 4])?;

        // Upstream MLX `.global_scale` [E, 1] + F16 overflow test (true output = 50.0 and 0.0)
        let mut p = HashMap::new();
        p.insert("e.weight".to_string(), w_max.clone());
        p.insert("e.scales".to_string(), s_max.clone());
        p.insert(
            "e.global_scale".to_string(),
            MxArray::from_float32(&[1.0f32, 0.0], &[2, 1])?,
        );
        let qsl = try_build_nvfp4_quantized_switch_linear_with_policy(
            &p,
            "e",
            Nvfp4OuterScalePolicy::Standard,
        )?
        .unwrap();
        assert_eq!(qsl.outer_scale().unwrap().shape()?.as_ref(), &[2]);
        let x_f16 = MxArray::from_float32(&vec![50.0f32 / 64.0; 64], &[1, 1, 1, 64])?
            .astype(DType::Float16)?;
        let idx = MxArray::from_uint32(&[0, 1], &[1, 2])?;
        let y = qsl.forward(&x_f16, &idx, false)?;
        assert_eq!(y.dtype()?, DType::Float16);
        let vals = y.astype(DType::Float32)?.to_float32()?;
        // Expert 0: 50.0 (no Inf!); Expert 1: scale 0.0 -> 0.0 (no NaN!)
        for &v in &vals[0..4] {
            assert!(v.is_finite() && (v - 50.0).abs() < 0.25, "e0 got {v}");
        }
        for &v in &vals[4..8] {
            assert!(v.is_finite() && v == 0.0, "e1 (zero scale) got {v}");
        }

        // Shape normalizations: [1, E], [E, 1, 1], scalar [1] and []
        for (raw_shape, raw_vals, want) in [
            (vec![1, 2], vec![2.0f32, 3.0], vec![2.0f32, 3.0]),
            (vec![2, 1, 1], vec![4.0f32, 5.0], vec![4.0f32, 5.0]),
            (vec![1], vec![7.0f32], vec![7.0f32, 7.0]),
            (vec![], vec![9.0f32], vec![9.0f32, 9.0]),
        ] {
            let norm = normalize_expert_outer_scale(
                &MxArray::from_float32(&raw_vals, &raw_shape)?,
                2,
                "test",
            )?;
            assert_eq!(norm.shape()?.as_ref(), &[2]);
            assert_eq!(norm.to_float32()?.as_ref(), want.as_slice());
        }

        // NaN / Inf rejection
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut p_bad = HashMap::new();
            p_bad.insert("e.weight".to_string(), w_max.clone());
            p_bad.insert("e.scales".to_string(), s_max.clone());
            p_bad.insert(
                "e.scale".to_string(),
                MxArray::from_float32(&[1.0, bad], &[2])?,
            );
            assert!(
                try_build_nvfp4_quantized_switch_linear_with_policy(
                    &p_bad,
                    "e",
                    Nvfp4OuterScalePolicy::Standard,
                )
                .is_err(),
                "must reject non-finite scale {bad}"
            );
        }

        // Conflicting sidecars rejection
        let mut p_conf = HashMap::new();
        p_conf.insert("e.weight".to_string(), w_max.clone());
        p_conf.insert("e.scales".to_string(), s_max.clone());
        p_conf.insert(
            "e.scale".to_string(),
            MxArray::from_float32(&[1.0, 1.0], &[2])?,
        );
        p_conf.insert(
            "e.global_scale".to_string(),
            MxArray::from_float32(&[2688.0, 2688.0], &[2])?,
        );
        let err = try_build_nvfp4_quantized_switch_linear_with_policy(
            &p_conf,
            "e",
            Nvfp4OuterScalePolicy::Standard,
        )
        .err()
        .expect("conflicting sidecars must error");
        assert!(err.reason.contains("Conflicting"), "{}", err.reason);

        // ExternalCaller skips auto-resolution on 3D too
        let qsl_ext = try_build_nvfp4_quantized_switch_linear_with_policy(
            &p,
            "e",
            Nvfp4OuterScalePolicy::ExternalCaller,
        )?
        .unwrap();
        assert!(qsl_ext.outer_scale().is_none());

        Ok(())
    }

    #[test]
    fn int8_prefill_nax_accuracy_epilogues_and_non_finite_propagation() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            use crate::array::DType;
            use crate::models::quant_dispatch::{PerLayerMode, kquant_mode_params, mode_to_str};

            if !unsafe {
                sys::mlx_metal_is_available()
                    && sys::mlx_metal_is_nax_available()
                    && sys::mlx_default_device() == 1
            } {
                return Ok(());
            }

            fn lcg(st: &mut u32) -> u32 {
                *st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *st
            }
            fn rand_sym(st: &mut u32) -> f32 {
                // Uniform in [-1.5, 1.5]
                let u = ((lcg(st) >> 8) as f32) / ((1u32 << 24) as f32);
                (u - 0.5) * 3.0
            }
            fn build_tiled_mode(mode: PerLayerMode, n: i64, k: i64, seed: u32) -> QuantizedLinear {
                let kq = kquant_mode_params(mode).unwrap();
                let mut st = seed;
                let weight_cols = k * i64::from(kq.bits) / 32;
                let scale_cols = k / i64::from(kq.group_size) * i64::from(kq.scale_bytes_per_group);
                let super_block = i64::from(kq.group_size) * i64::from(kq.super_ratio);
                let bias_cols = k / super_block * i64::from(kq.bias_entries_per_super_block);
                let words: Vec<u32> = (0..n * weight_cols).map(|_| lcg(&mut st)).collect();
                let scales_arr = if matches!(mode, PerLayerMode::Q4K | PerLayerMode::Q5K) {
                    // Unsigned (sc, m) pairs in 1..32 so weights have balanced range.
                    let scales: Vec<u8> = (0..n * scale_cols)
                        .map(|_| 1 + (lcg(&mut st) % 31) as u8)
                        .collect();
                    MxArray::from_uint8(&scales, &[n, scale_cols]).unwrap()
                } else {
                    // Signed int8 scales in [-24, 24] \ {0}.
                    let scales: Vec<i8> = (0..n * scale_cols)
                        .map(|_| {
                            let v = ((lcg(&mut st) % 48) as i32) - 24;
                            if v == 0 { 1 } else { v as i8 }
                        })
                        .collect();
                    MxArray::from_int8(&scales, &[n, scale_cols]).unwrap()
                };
                // Small positive float16 super-scales (~0.015..0.06) to avoid bf16 overflow.
                let biases: Vec<u16> = (0..n * bias_cols)
                    .map(|_| 0x2200 + (lcg(&mut st) % 0x0600) as u16)
                    .collect();
                let mut ql = QuantizedLinear::new(
                    MxArray::from_uint32(&words, &[n, weight_cols]).unwrap(),
                    scales_arr,
                    Some(MxArray::from_float16(&biases, &[n, bias_cols]).unwrap()),
                    None,
                    kq.group_size,
                    kq.bits,
                    mode_to_str(mode).to_string(),
                );
                assert!(ql.tile_kquant_layout().unwrap(), "{mode:?} must tile");
                ql
            }

            // Q6_K stays on fast P0 BF16 p128 and must NOT claim INT8 prefill support.
            let q6k_ql = build_tiled_mode(PerLayerMode::Q6K, 128, 512, 0x6600);
            assert!(
                !q6k_ql.supports_int8_prefill(),
                "Q6K must stay on BF16 p128 and not support INT8 prefill"
            );

            let modes = [
                PerLayerMode::Q4K,
                PerLayerMode::Q5K,
                PerLayerMode::IQ4XS,
                PerLayerMode::IQ4NL,
            ];
            let n = 128i64;
            let mut st = 0x18A5_5EEDu32;

            // Exercise both odd num_sb (K=256 -> num_sb=1, U_pad=16) and even num_sb (K=512),
            // plus partial tail row counts M = 65, 97, 130.
            for &(k, m) in &[(256i64, 65i64), (512, 65), (512, 97), (512, 130)] {
                let mut x_vals: Vec<f32> = (0..m * k).map(|_| rand_sym(&mut st)).collect();
                // Make row 0 all zeros to exercise the amax <= 2^-100 zero-group branch.
                for v in &mut x_vals[0..k as usize] {
                    *v = 0.0;
                }
                let x = MxArray::from_float32(&x_vals, &[1, m, k])?.astype(DType::BFloat16)?;
                let aux_vals: Vec<f32> = (0..m * n).map(|_| rand_sym(&mut st)).collect();
                let aux = MxArray::from_float32(&aux_vals, &[1, m, n])?.astype(DType::BFloat16)?;

                let pre = PreparedInt8Prefill::try_new(&x)?
                    .expect("PreparedInt8Prefill::try_new must succeed on Metal NAX");

                for (mi, &mode) in modes.iter().enumerate() {
                    let ql =
                        build_tiled_mode(mode, n, k, 0xCAFE_0000u32 + mi as u32 * 97 + k as u32);
                    assert!(
                        ql.supports_int8_prefill(),
                        "{mode:?} must support INT8 prefill"
                    );

                    let cases: [(&str, MxArray, MxArray); 3] = [
                        (
                            "none",
                            ql.forward(&x)?,
                            ql.forward_int8_prefill(&pre)?
                                .expect("forward_int8_prefill must succeed"),
                        ),
                        (
                            "residual",
                            ql.try_store_epilogue(&x, &aux, StoreEpilogue::Residual)?
                                .expect("bf16 residual epilogue"),
                            ql.try_store_epilogue_int8_prefill(
                                &pre,
                                &aux,
                                StoreEpilogue::Residual,
                            )?
                            .expect("int8 residual epilogue"),
                        ),
                        (
                            "swiglu",
                            ql.try_store_epilogue(&x, &aux, StoreEpilogue::Swiglu)?
                                .expect("bf16 swiglu epilogue"),
                            ql.try_store_epilogue_int8_prefill(&pre, &aux, StoreEpilogue::Swiglu)?
                                .expect("int8 swiglu epilogue"),
                        ),
                    ];

                    for (ep_name, ref_arr, got_arr) in cases {
                        assert_eq!(got_arr.shape()?.as_ref(), &[1, m, n]);
                        assert_eq!(got_arr.dtype()?, DType::BFloat16);
                        let r = ref_arr.astype(DType::Float32)?.to_float32()?;
                        let g = got_arr.astype(DType::Float32)?.to_float32()?;
                        let mut dot = 0.0f64;
                        let mut rn2 = 0.0f64;
                        let mut gn2 = 0.0f64;
                        let mut diff2 = 0.0f64;
                        for (idx, (&rv, &gv)) in r.iter().zip(g.iter()).enumerate() {
                            assert!(
                                gv.is_finite(),
                                "{mode:?} K={k} M={m} ep={ep_name} idx={idx}: non-finite {gv}"
                            );
                            let rf = f64::from(rv);
                            let gf = f64::from(gv);
                            dot += rf * gf;
                            rn2 += rf * rf;
                            gn2 += gf * gf;
                            let d = gf - rf;
                            diff2 += d * d;
                        }
                        let cos = dot / (rn2.sqrt() * gn2.sqrt()).max(1e-12);
                        let rel_rmse = (diff2 / rn2.max(1e-12)).sqrt();
                        assert!(
                            cos > 0.999,
                            "{mode:?} K={k} M={m} ep={ep_name}: cosine {cos:.6} <= 0.999"
                        );
                        assert!(
                            rel_rmse < 0.02,
                            "{mode:?} K={k} M={m} ep={ep_name}: rel_rmse {rel_rmse:.6} >= 0.02"
                        );
                    }
                }
            }

            // Non-finite propagation: NaN, +Inf, -Inf must poison every column of their row
            // without corrupting neighboring rows (test both K=256 odd num_sb and K=512).
            for &k in &[256i64, 512] {
                let m = 65i64;
                let mut x_nf: Vec<f32> = (0..m * k).map(|_| rand_sym(&mut st)).collect();
                x_nf[3 * k as usize + 17] = f32::NAN;
                x_nf[31 * k as usize + 127] = f32::INFINITY;
                x_nf[64 * k as usize + (k as usize - 1)] = f32::NEG_INFINITY;
                let x_nf_arr = MxArray::from_float32(&x_nf, &[1, m, k])?.astype(DType::BFloat16)?;
                let aux_nf = MxArray::from_float32(&vec![0.5f32; (m * n) as usize], &[1, m, n])?
                    .astype(DType::BFloat16)?;
                let pre_nf = PreparedInt8Prefill::try_new(&x_nf_arr)?
                    .expect("PreparedInt8Prefill on non-finite input");

                for (mi, &mode) in modes.iter().enumerate() {
                    let ql =
                        build_tiled_mode(mode, n, k, 0xBEEF_0000u32 + mi as u32 * 31 + k as u32);
                    for (ep_name, got) in [
                        ("none", ql.forward_int8_prefill(&pre_nf)?.unwrap()),
                        (
                            "residual",
                            ql.try_store_epilogue_int8_prefill(
                                &pre_nf,
                                &aux_nf,
                                StoreEpilogue::Residual,
                            )?
                            .unwrap(),
                        ),
                        (
                            "swiglu",
                            ql.try_store_epilogue_int8_prefill(
                                &pre_nf,
                                &aux_nf,
                                StoreEpilogue::Swiglu,
                            )?
                            .unwrap(),
                        ),
                    ] {
                        let vals = got.astype(DType::Float32)?.to_float32()?;
                        for &bad_row in &[3usize, 31, 64] {
                            for col in 0..n as usize {
                                assert!(
                                    vals[bad_row * n as usize + col].is_nan(),
                                    "{mode:?} K={k} ep={ep_name}: row {bad_row} col {col} expected NaN, got {}",
                                    vals[bad_row * n as usize + col]
                                );
                            }
                        }
                        for &good_row in &[0usize, 2, 4, 32, 63] {
                            for col in 0..n as usize {
                                assert!(
                                    vals[good_row * n as usize + col].is_finite(),
                                    "{mode:?} K={k} ep={ep_name}: clean row {good_row} col {col} got non-finite {}",
                                    vals[good_row * n as usize + col]
                                );
                            }
                        }
                    }
                }
            }

            Ok(())
        }
    }

    #[test]
    fn int8_prefill_nax_q4k_q5k_affine_cancellation_and_large_finite_activations() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            use crate::array::DType;
            use crate::models::quant_dispatch::{PerLayerMode, kquant_mode_params, mode_to_str};

            if !unsafe {
                sys::mlx_metal_is_available()
                    && sys::mlx_metal_is_nax_available()
                    && sys::mlx_default_device() == 1
            } {
                return Ok(());
            }

            // Build a Tiled64 Q4_K or Q5_K weight `[N=64, K=5120]` where:
            //   - cols 0..32:  d = dmin = 1.0, sc = mn = 1, all codes q = 1 -> w = 0 exact
            //   - cols 32..48: d = dmin = half(1.0009765625) (non-bf16 11-bit half), sc = mn = 3,
            //                  all codes q = 1 -> w = 0 exact (verifies exact FP32 m-term, not bf16)
            //   - cols 48..56: d = dmin = 2^-14 (0x0400), sc = mn = 1, all codes q = 1 -> w = 0 exact
            //                  (verifies cancellation on 1e36 activations without overflow!)
            //   - cols 56..64: d = dmin = 2^-14 (0x0400), sc = mn = 1, all codes q = 0 -> w = -2^-14
            //                  (verifies finite nonzero output on 1e36 activations without overflow!)
            fn build_special_q45k(mode: PerLayerMode, k: i64) -> QuantizedLinear {
                let kq = kquant_mode_params(mode).unwrap();
                let n = 64i64;
                let weight_cols = k * i64::from(kq.bits) / 32;
                let scale_cols = k / i64::from(kq.group_size) * i64::from(kq.scale_bytes_per_group);
                let super_block = i64::from(kq.group_size) * i64::from(kq.super_ratio);
                let bias_cols = k / super_block * i64::from(kq.bias_entries_per_super_block);
                let units = (k / 32) as usize;
                let bits = kq.bits as usize;

                // One unit of 32 packed codes all equal to 1:
                let mut unit_ones = vec![0u32; bits];
                if bits == 4 {
                    unit_ones.fill(0x1111_1111u32);
                } else {
                    for j in 0..32usize {
                        let bit = j * bits;
                        unit_ones[bit / 32] |= 1u32 << (bit % 32);
                    }
                }

                let mut words = vec![0u32; (n * weight_cols) as usize];
                let mut scales = vec![1u8; (n * scale_cols) as usize];
                let mut biases = vec![0u16; (n * bias_cols) as usize];
                for row in 0..n as usize {
                    let (q_one, sc_val, d_bits) = if row < 32 {
                        (true, 1u8, 0x3c00u16) // 1.0f16
                    } else if row < 48 {
                        (true, 3u8, 0x3c01u16) // 1.0009765625f16 (non-bf16!)
                    } else if row < 56 {
                        (true, 1u8, 0x0400u16) // 2^-14 f16, q=1 -> w=0
                    } else {
                        (false, 1u8, 0x0400u16) // 2^-14 f16, q=0 -> w=-2^-14
                    };
                    if q_one {
                        for u in 0..units {
                            let base = row * weight_cols as usize + u * bits;
                            words[base..base + bits].copy_from_slice(&unit_ones);
                        }
                    }
                    let sbase = row * scale_cols as usize;
                    scales[sbase..sbase + scale_cols as usize].fill(sc_val);
                    let bbase = row * bias_cols as usize;
                    biases[bbase..bbase + bias_cols as usize].fill(d_bits);
                }
                let mut ql = QuantizedLinear::new(
                    MxArray::from_uint32(&words, &[n, weight_cols]).unwrap(),
                    MxArray::from_uint8(&scales, &[n, scale_cols]).unwrap(),
                    Some(MxArray::from_float16(&biases, &[n, bias_cols]).unwrap()),
                    None,
                    kq.group_size,
                    kq.bits,
                    mode_to_str(mode).to_string(),
                );
                assert!(ql.tile_kquant_layout().unwrap(), "{mode:?} must tile");
                assert!(ql.supports_int8_prefill(), "{mode:?} must support INT8");
                ql
            }

            let m = 65i64;
            let k = 5120i64;
            let n = 64i64;
            let mut x_vals = vec![0.0f32; (m * k) as usize];
            for row in 0..m as usize {
                for col in 0..k as usize {
                    x_vals[row * k as usize + col] = if row < 32 {
                        // Exact Codex repro: 31 copies of 127/64 + 1 copy of 126/64 per 32-group
                        // (sum = 63.484375, which BF16 rounded to 63.5 -> drifted to ~-2.5 at K=5120).
                        if col % 32 == 31 {
                            126.0 / 64.0
                        } else {
                            127.0 / 64.0
                        }
                    } else if row < 48 {
                        // 24-bit repeating amax/127 scale (1.0 / 127.0): 31x 1.0 + 1x 0.5
                        if col % 32 == 31 { 0.5 } else { 1.0 }
                    } else {
                        // Large finite activations (~1e36): must NOT overflow m-term to Inf/NaN!
                        1e36f32
                    };
                }
            }
            let x = MxArray::from_float32(&x_vals, &[1, m, k])?.astype(DType::BFloat16)?;
            let pre = PreparedInt8Prefill::try_new(&x)?
                .expect("PreparedInt8Prefill::try_new must succeed on Metal NAX");

            for mode in [PerLayerMode::Q4K, PerLayerMode::Q5K] {
                let ql = build_special_q45k(mode, k);
                let out = ql
                    .forward_int8_prefill(&pre)?
                    .expect("forward_int8_prefill must succeed");
                let got = out.astype(DType::Float32)?.to_float32()?;

                // 1) Exact affine cancellation across K=5120 (cols 0..48, rows 0..48):
                //    - rows 0..32 (power-of-2 scale 1/64): exact 0.0 cancellation (<= 1e-4)
                //    - rows 32..48 (repeating 1/127 scale, sum ≈ 5040): within 4 FP32 ULPs (<= 5e-3,
                //      i.e. < 1e-6 relative, vs the old BF16 x_ysum drift of ~2.5).
                for row in 0..48usize {
                    let tol = if row < 32 { 1e-4 } else { 5e-3 };
                    for col in 0..48usize {
                        let v = got[row * n as usize + col];
                        assert!(
                            v.is_finite() && v.abs() <= tol,
                            "{mode:?} cancel row={row} col={col}: expected ~0.0 (tol={tol}), got {v}"
                        );
                    }
                }
                // 2) Large finite 1e36 activations (rows 48..65):
                //    - cols 48..56 have w = 0 (d=dmin=2^-14, q=1) -> exact 0.0 without overflow
                //    - cols 56..64 have w = -2^-14 (q=0) -> finite -5120 * 1e36 * 2^-14 ≈ -3.125e35
                let expected_big = (-5120.0f64 * 1e36f64 * (2.0f64).powi(-14)) as f32;
                for row in 48..m as usize {
                    for col in 48..56usize {
                        let v = got[row * n as usize + col];
                        assert!(
                            v.is_finite() && v.abs() <= 1e29,
                            "{mode:?} large-1e36-cancel row={row} col={col}: expected ~0.0, got {v}"
                        );
                    }
                    for col in 56..n as usize {
                        let v = got[row * n as usize + col];
                        assert!(
                            v.is_finite(),
                            "{mode:?} large-1e36 row={row} col={col}: got non-finite {v}"
                        );
                        let rel = ((v - expected_big) / expected_big).abs();
                        assert!(
                            rel < 0.02,
                            "{mode:?} large-1e36 row={row} col={col}: got {v}, expected {expected_big} (rel={rel})"
                        );
                    }
                }
            }
            Ok(())
        }
    }

    #[test]
    fn standard_bf16_lm_head_nax_matches_standard_linear_and_is_row_invariant() -> Result<()> {
        use crate::array::DType;
        let metal_nax =
            unsafe { sys::mlx_metal_is_available() && sys::mlx_metal_is_nax_available() };
        let (v, k) = (256i64, 256i64);
        unsafe { sys::mlx_seed(0xBF16_1001) };
        let w = MxArray::random_normal(&[v, k], 0.0, 0.05, Some(DType::BFloat16))?;
        w.eval();
        let lin = Linear::from_weights(&w, None)?;
        let proj = LinearProj::Standard(lin);

        let x32 = MxArray::random_normal(&[4, 8, k], 0.0, 0.5, Some(DType::BFloat16))?;
        x32.eval();
        let x8 = x32.slice_axis(0, 0, 1)?;
        let x16 = x32.slice_axis(0, 0, 2)?;
        let x1 = x8.slice_axis(1, 0, 1)?;

        // M=1 falls back to standard BF16 forward.
        let y1 = proj.forward_logits(&x1)?;
        assert_eq!(y1.dtype()?, DType::BFloat16);

        // Reference: standard BF16 Linear::forward and FP32 matmul of BF16 input against BF16 weight.
        let std_bf16_32 = proj.forward(&x32)?;
        assert_eq!(std_bf16_32.dtype()?, DType::BFloat16);
        let ref32 = x32
            .reshape(&[32, k])?
            .astype(DType::Float32)?
            .matmul(&w.astype(DType::Float32)?.transpose(None)?)?;
        let ref32_vals = ref32.to_float32()?;

        for (lanes, x) in [(1i64, &x8), (2, &x16), (4, &x32)] {
            let got_logits = proj.forward_logits(x)?;
            let got_keep = proj.forward_logits_keep_f32(x)?;
            let got_lanes = proj.forward_logits_lanes(x)?;
            let expected_shape = [lanes, 8, v];
            assert_eq!(got_logits.shape()?.as_ref(), &expected_shape);
            assert_eq!(got_keep.shape()?.as_ref(), &expected_shape);
            assert_eq!(got_lanes.shape()?.as_ref(), &expected_shape);
            assert_eq!(got_logits.dtype()?, DType::BFloat16);
            assert_eq!(got_lanes.dtype()?, DType::BFloat16);
            if metal_nax {
                assert_eq!(got_keep.dtype()?, DType::Float32);
            } else {
                assert_eq!(got_keep.dtype()?, DType::BFloat16);
            }
            let got_bf16 = got_logits.to_uint16_native()?;
            let lanes_bf16 = got_lanes.to_uint16_native()?;
            assert_eq!(
                got_bf16, lanes_bf16,
                "lanes={lanes}: forward_logits vs forward_logits_lanes BF16 bits"
            );
            let got_vals = got_logits.astype(DType::Float32)?.to_float32()?;
            let keep_vals = got_keep.astype(DType::Float32)?.to_float32()?;
            assert_eq!(got_vals.len(), (lanes * 8 * v) as usize);
            let mut max_abs_bf16 = 0.0f32;
            let mut max_abs_f32 = 0.0f32;
            for (idx, (&g, &f)) in got_vals.iter().zip(keep_vals.iter()).enumerate() {
                max_abs_bf16 = max_abs_bf16.max((g - ref32_vals[idx]).abs());
                max_abs_f32 = max_abs_f32.max((f - ref32_vals[idx]).abs());
            }
            assert!(
                max_abs_bf16 < 2e-2,
                "lanes={lanes}: BF16 max abs error vs f32 reference {max_abs_bf16} too large"
            );
            assert!(
                max_abs_f32 < 5e-3,
                "lanes={lanes}: keep_f32 max abs error vs f32 reference {max_abs_f32} too large"
            );
        }

        // Lane 0 rows must be bit-identical across M=8, M=16, and M=32 for both BF16 and F32!
        if metal_nax {
            let b8 = proj.forward_logits(&x8)?.to_uint16_native()?;
            let b16 = proj
                .forward_logits_lanes(&x16)?
                .slice_axis(0, 0, 1)?
                .to_uint16_native()?;
            let b32 = proj
                .forward_logits_lanes(&x32)?
                .slice_axis(0, 0, 1)?
                .to_uint16_native()?;
            assert_eq!(b8, b16, "M=8 vs M=16 lane-0 BF16 bit invariance");
            assert_eq!(b8, b32, "M=8 vs M=32 lane-0 BF16 bit invariance");

            let f8: Vec<u32> = proj
                .forward_logits_keep_f32(&x8)?
                .to_float32()?
                .iter()
                .map(|f| f.to_bits())
                .collect();
            let f16: Vec<u32> = proj
                .forward_logits_keep_f32(&x16)?
                .slice_axis(0, 0, 1)?
                .to_float32()?
                .iter()
                .map(|f| f.to_bits())
                .collect();
            let f32_l0: Vec<u32> = proj
                .forward_logits_keep_f32(&x32)?
                .slice_axis(0, 0, 1)?
                .to_float32()?
                .iter()
                .map(|f| f.to_bits())
                .collect();
            assert_eq!(f8, f16, "M=8 vs M=16 lane-0 F32 bit invariance");
            assert_eq!(f8, f32_l0, "M=8 vs M=32 lane-0 F32 bit invariance");
        }
        Ok(())
    }
}

#[cfg(test)]
mod cuda_phase3c_tests {
    use super::*;
    use crate::array::DType;

    #[test]
    fn detect_q8_symmetric_128_f16_keeps_biases_and_rejects_asymmetric() -> Result<()> {
        let (n, k) = (64i64, 512i64);
        let groups = (n * (k / 32)) as usize;
        let weight =
            MxArray::from_uint32(&vec![0x8182_8384u32; (n * (k / 4)) as usize], &[n, k / 4])?;
        let scale_f32: Vec<f32> = (0..groups)
            .map(|i| ((i % 17) as f32 + 1.0) * 0.0025)
            .collect();
        let scales_u16: Vec<u16> = scale_f32
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        let sym_biases_u16: Vec<u16> = scales_u16
            .iter()
            .map(|&bits| {
                let s = half::f16::from_bits(bits).to_f32();
                half::f16::from_f32(-128.0 * s).to_bits()
            })
            .collect();
        let asym_biases_u16: Vec<u16> = sym_biases_u16
            .iter()
            .enumerate()
            .map(|(i, &bits)| {
                if i == 0 {
                    half::f16::from_f32(half::f16::from_bits(bits).to_f32() + 0.5).to_bits()
                } else {
                    bits
                }
            })
            .collect();

        let scales = MxArray::from_float16(&scales_u16, &[n, k / 32])?;
        let sym_biases = MxArray::from_float16(&sym_biases_u16, &[n, k / 32])?;
        let asym_biases = MxArray::from_float16(&asym_biases_u16, &[n, k / 32])?;

        let mut sym = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(sym_biases),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(!sym.is_q8_symmetric_128());
        assert!(sym.detect_q8_symmetric_128_f16()?);
        assert!(sym.is_q8_symmetric_128());
        assert!(sym.get_biases().is_some(), "biases must remain intact");

        // Survives concat_rows and finalize_packed_q_gate_block.
        let merged = sym
            .concat_rows(&sym)?
            .expect("symmetric Q8_0 rows must concatenate");
        assert!(merged.is_q8_symmetric_128());
        let mut qg = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            sym.get_biases().cloned(),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(qg.detect_q8_symmetric_128_f16()?);
        assert!(qg.finalize_packed_q_gate_block(2, 16)?);
        assert!(qg.is_q8_symmetric_128());

        let mut asym = QuantizedLinear::new(
            weight,
            scales,
            Some(asym_biases),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(!asym.detect_q8_symmetric_128_f16()?);
        assert!(!asym.is_q8_symmetric_128());
        Ok(())
    }

    #[test]
    fn cuda_q8_f16_prefill_and_few_apply_additive_bias_at_k512() -> Result<()> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(());
        }
        // Matches shared_expert.down_proj K=512 (smaller N=256 for fast test).
        let (n, k) = (256i64, 512i64);
        let packed: Vec<u32> = (0..(n * (k / 4)) as usize)
            .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
            .collect();
        let scales_u16: Vec<u16> = (0..(n * (k / 32)) as usize)
            .map(|i| half::f16::from_f32(((i % 13) as f32 + 1.0) * 0.002).to_bits())
            .collect();
        let biases_u16: Vec<u16> = scales_u16
            .iter()
            .map(|&bits| {
                half::f16::from_f32(-128.0 * half::f16::from_bits(bits).to_f32()).to_bits()
            })
            .collect();
        let bias_vals: Vec<f32> = (0..n as usize).map(|i| (i as f32 - 128.0) * 0.05).collect();
        let bias = MxArray::from_float32(&bias_vals, &[n])?;

        let mut ql = QuantizedLinear::new(
            MxArray::from_uint32(&packed, &[n, k / 4])?,
            MxArray::from_float16(&scales_u16, &[n, k / 32])?,
            Some(MxArray::from_float16(&biases_u16, &[n, k / 32])?),
            Some(bias.clone()),
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(ql.detect_q8_symmetric_128_f16()?);
        let ref_w_t = ql
            .dequantize_current_weight()?
            .astype(DType::Float32)?
            .transpose(Some(&[1, 0]))?;

        for m in [8i64, 32, 128] {
            let x = MxArray::random_normal(&[1, m, k], 0.0, 0.25, Some(DType::BFloat16))?;
            let got = ql.forward(&x)?;
            assert_eq!(got.dtype()?, DType::BFloat16);
            assert!(
                !ql.cuda_dense_prefill_resident(),
                "Q8_0 F16 K=512 M={m} must use direct CUDA kernel, not dense BF16 cache"
            );
            let want = x.astype(DType::Float32)?.matmul(&ref_w_t)?.add(&bias)?;
            let a = got.astype(DType::Float32)?.to_float32()?;
            let e = want.to_float32()?;
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (&av, &ev) in a.iter().zip(e.iter()) {
                let d = f64::from(av - ev);
                err_sq += d * d;
                ref_sq += f64::from(ev) * f64::from(ev);
            }
            let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
            let lim = if m >= 128 { 1.5e-2 } else { 6e-3 };
            assert!(
                nrmse <= lim,
                "Q8_0+bias K=512 M={m}: nrmse={nrmse:.3e} > {lim:.3e}"
            );
        }
        Ok(())
    }

    #[test]
    fn cuda_nvfp4_dense_few_and_prefill_outer_scale_bias_and_cache_invalidation() -> Result<()> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(());
        }
        // Test both 128-aligned N (hits Blackwell FP4 TC qqmm_impl at M>=64) and
        // non-128-aligned N=96 (hits exact BF16 TC fallback inside Hy4Nvfp4PrefillCuda).
        let k = 128i64;
        for n in [128i64, 96i64] {
            // E2M1 code 2 = 1.0; E4M3 0x38 = 1.0 -> all weights = 1.0.
            let w =
                MxArray::from_uint32(&vec![0x2222_2222u32; (n * (k / 8)) as usize], &[n, k / 8])?;
            let s1 = MxArray::from_uint8(&vec![0x38u8; (n * (k / 16)) as usize], &[n, k / 16])?;
            let bias_vals: Vec<f32> = (0..n as usize).map(|j| (j as f32 + 1.0) * 0.25).collect();
            let bias = MxArray::from_float32(&bias_vals, &[n])?;

            let mut ql = QuantizedLinear::new(
                w,
                s1,
                None,
                Some(bias),
                NVFP4_GROUP_SIZE,
                NVFP4_BITS,
                NVFP4_MODE.to_string(),
            )
            .with_outer_scale(MxArray::from_float32(&[0.5f32], &[1])?);

            // Use x = 0.75 so amax/6.0 = 0.125 (exact power of 2 in E4M3FN) and
            // 0.75 / 0.125 = 6.0 (exact in E2M1), keeping Blackwell FP4xFP4 qqmm exact.
            for m in [1i64, 8, 32, 64] {
                let x = MxArray::from_float32(&vec![0.75f32; (m * k) as usize], &[1, m, k])?
                    .astype(DType::BFloat16)?;
                let y = ql.forward(&x)?;
                assert_eq!(y.dtype()?, DType::BFloat16);
                let vals = y.astype(DType::Float32)?.to_float32()?;
                // Raw dot = 128 * 0.75 = 96.0; scaled by outer_scale 0.5 -> 48.0; + bias_j (unscaled!).
                for row in 0..m as usize {
                    for j in 0..n as usize {
                        let want = 48.0 + (j as f32 + 1.0) * 0.25;
                        let got = vals[row * n as usize + j];
                        assert!(
                            (got - want).abs() < 0.5,
                            "NVFP4 N={n} M={m} row={row} col={j}: got {got}, want {want}"
                        );
                    }
                }
            }

            // `forward_keep_f32` preserves Float32 when `outer_scale` is present.
            let x64 = MxArray::from_float32(&vec![0.75f32; (64 * k) as usize], &[1, 64, k])?
                .astype(DType::BFloat16)?;
            let y_f32 = ql.forward_keep_f32(&x64)?;
            assert_eq!(y_f32.dtype()?, DType::Float32);

            // `set_scales` must invalidate cached pre-swizzled scales: E4M3 0x40 = 2.0.
            let s2 = MxArray::from_uint8(&vec![0x40u8; (n * (k / 16)) as usize], &[n, k / 16])?;
            ql.set_scales(s2);
            let y2 = ql.forward(&x64)?.astype(DType::Float32)?.to_float32()?;
            // Raw dot = 256 * 0.75 = 192.0; * 0.5 -> 96.0; + bias_j.
            for j in 0..n as usize {
                let want = 96.0 + (j as f32 + 1.0) * 0.25;
                assert!(
                    (y2[j] - want).abs() < 0.5,
                    "NVFP4 post-set_scales N={n} col={j}: got {}, want {want}",
                    y2[j]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_kquant_k512_prefill_and_few_use_packed_kernels_and_persistent_workspace() -> Result<()>
    {
        use crate::models::quant_dispatch::kquant_mode_tiled_enabled;
        if crate::accelerator::host_has_cuda() {
            for mode in [
                PerLayerMode::Q3K,
                PerLayerMode::Q4K,
                PerLayerMode::Q5K,
                PerLayerMode::Q6K,
                PerLayerMode::IQ4NL,
                PerLayerMode::IQ4XS,
            ] {
                assert!(
                    kquant_mode_tiled_enabled(mode),
                    "{mode:?} must tile on CUDA"
                );
            }
            assert!(!kquant_mode_tiled_enabled(PerLayerMode::Q2K));
        }
        if !crate::accelerator::cuda_ops_available() {
            return Ok(());
        }
        let (n, k) = (128i64, 512i64);
        let packed: Vec<u32> = (0..(n * (k / 8)) as usize)
            .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
            .collect();
        let scales_u8: Vec<u8> = (0..(n * (k / 16)) as usize)
            .map(|i| (i % 47 + 1) as u8)
            .collect();
        let biases_u16: Vec<u16> = (0..(n * (k / 128)) as usize)
            .map(|i| half::f16::from_f32(if i % 2 == 0 { 0.01 } else { 0.001 }).to_bits())
            .collect();
        let weight = MxArray::from_uint32(&packed, &[n, k / 8])?;
        let scales = MxArray::from_uint8(&scales_u8, &[n, k / 16])?;
        let biases = MxArray::from_float16(&biases_u16, &[n, k / 128])?;

        let mut tiled = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            4,
            "q4k".to_string(),
        );
        assert!(tiled.tile_kquant_layout()?);

        // Run M=8 (few), M=64 (prefill #1), and M=128 (prefill #2, growing persistent workspace).
        for m in [8i64, 64, 128] {
            let x = MxArray::random_normal(&[1, m, k], 0.0, 0.5, Some(DType::BFloat16))?;
            let got = tiled.forward(&x)?;
            assert!(
                !tiled.cuda_dense_prefill_resident(),
                "Q4K@t64 K=512 M={m} must use packed CUDA kernel, not dense BF16 cache"
            );
            let reference = MxArray::from_handle(
                unsafe {
                    sys::mlx_quantized_matmul(
                        x.handle.0,
                        weight.handle.0,
                        scales.handle.0,
                        biases.handle.0,
                        true,
                        32,
                        4,
                        c"q4k".as_ptr(),
                    )
                },
                "q4k k512 reference",
            )?;
            let actual = got.astype(DType::Float32)?.to_float32()?;
            let expected = reference.astype(DType::Float32)?.to_float32()?;
            let mut err = 0.0f64;
            let mut norm = 0.0f64;
            for (&a, &e) in actual.iter().zip(expected.iter()) {
                err += f64::from(a - e).powi(2);
                norm += f64::from(e).powi(2);
            }
            let nmse = err / norm.max(f64::MIN_POSITIVE);
            assert!(nmse < 5e-4, "Q4K@t64 K=512 M={m}: NMSE={nmse}");
        }
        Ok(())
    }

    #[test]
    fn cuda_kquant_prefill_workspace_releases_on_idle_and_reuses() -> Result<()> {
        use crate::array::memory::{clear_cache, get_active_memory, get_cache_memory, synchronize};

        if !crate::accelerator::cuda_ops_available() {
            return Ok(());
        }

        synchronize();
        clear_cache();
        let baseline_active = get_active_memory();

        let make_tiled_q4k =
            |n: i64, k: i64, seed: u32| -> Result<(QuantizedLinear, MxArray, MxArray, MxArray)> {
                let packed: Vec<u32> = (0..(n * (k / 8)) as usize)
                    .map(|i| seed.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
                    .collect();
                let scales_u8: Vec<u8> = (0..(n * (k / 16)) as usize)
                    .map(|i| ((i + seed as usize) % 47 + 1) as u8)
                    .collect();
                let biases_u16: Vec<u16> = (0..(n * (k / 128)) as usize)
                    .map(|i| half::f16::from_f32(if i % 2 == 0 { 0.01 } else { 0.001 }).to_bits())
                    .collect();
                let weight = MxArray::from_uint32(&packed, &[n, k / 8])?;
                let scales = MxArray::from_uint8(&scales_u8, &[n, k / 16])?;
                let biases = MxArray::from_float16(&biases_u16, &[n, k / 128])?;
                let mut ql = QuantizedLinear::new(
                    weight.clone(),
                    scales.clone(),
                    Some(biases.clone()),
                    None,
                    32,
                    4,
                    "q4k".to_string(),
                );
                assert!(ql.tile_kquant_layout()?);
                Ok((ql, weight, scales, biases))
            };

        let check_nmse = |label: &str,
                          got: &MxArray,
                          x: &MxArray,
                          w: &MxArray,
                          s: &MxArray,
                          b: &MxArray|
         -> Result<()> {
            let reference = MxArray::from_handle(
                unsafe {
                    sys::mlx_quantized_matmul(
                        x.handle.0,
                        w.handle.0,
                        s.handle.0,
                        b.handle.0,
                        true,
                        32,
                        4,
                        c"q4k".as_ptr(),
                    )
                },
                "q4k workspace test reference",
            )?;
            let actual = got.astype(DType::Float32)?.to_float32()?;
            let expected = reference.astype(DType::Float32)?.to_float32()?;
            let mut err = 0.0f64;
            let mut norm = 0.0f64;
            for (&a, &e) in actual.iter().zip(expected.iter()) {
                err += f64::from(a - e).powi(2);
                norm += f64::from(e).powi(2);
            }
            let nmse = err / norm.max(f64::MIN_POSITIVE);
            assert!(nmse < 5e-4, "{label}: NMSE={nmse}");
            Ok(())
        };

        // Run two full cycles (allocate -> reuse & grow -> idle release -> reallocate -> release).
        for cycle in 0..2 {
            {
                let k = 512i64;
                let (ql1, w1, s1, b1) = make_tiled_q4k(128, k, 0x0123_4567 + cycle)?;
                let (ql2, w2, s2, b2) = make_tiled_q4k(256, k, 0x0765_4321 + cycle)?;

                // Batched single-op KQuantPrefill reuse in one CUDA Graph (M=64) + growth (M=256).
                for m in [64i64, 256] {
                    // Use deterministic host BF16 input (avoids touching MLX's global RNG KeySequence).
                    let x_bits: Vec<u16> = (0..(m * k) as usize)
                        .map(|i| {
                            let v = ((((i as u32)
                                .wrapping_mul(1664525)
                                .wrapping_add(1013904223 ^ cycle))
                                >> 16) as f32
                                / 32768.0
                                - 1.0)
                                * 0.5;
                            half::bf16::from_f32(v).to_bits()
                        })
                        .collect();
                    let x = MxArray::from_bfloat16(&x_bits, &[1, m, k])?;
                    let y1 = ql1.forward(&x)?;
                    let y2 = ql2.forward(&x)?;
                    MxArray::eval_arrays(&[&y1, &y2])?;
                    check_nmse(
                        &format!("cycle={cycle} single1 M={m}"),
                        &y1,
                        &x,
                        &w1,
                        &s1,
                        &b1,
                    )?;
                    check_nmse(
                        &format!("cycle={cycle} single2 M={m}"),
                        &y2,
                        &x,
                        &w2,
                        &s2,
                        &b2,
                    )?;

                    // Multi-projection KQuantPrefillMulti sharing the same workspace.
                    let multi = cuda_kquant_multi_ql(&x, &[&ql1, &ql2])?
                        .expect("tiled Q4K prefill must dispatch to KQuantPrefillMulti");
                    assert_eq!(multi.len(), 2);
                    MxArray::eval_arrays(&[&multi[0], &multi[1]])?;
                    check_nmse(
                        &format!("cycle={cycle} multi0 M={m}"),
                        &multi[0],
                        &x,
                        &w1,
                        &s1,
                        &b1,
                    )?;
                    check_nmse(
                        &format!("cycle={cycle} multi1 M={m}"),
                        &multi[1],
                        &x,
                        &w2,
                        &s2,
                        &b2,
                    )?;
                }
            }

            synchronize();
            clear_cache();
            let active_after = get_active_memory();
            assert_eq!(
                active_after, baseline_active,
                "cycle={cycle}: KQuantPrefillWorkspace must release all active GPU memory on idle (before={baseline_active}, after={active_after})"
            );
            assert_eq!(
                get_cache_memory(),
                0.0,
                "cycle={cycle}: clear_cache() must release recycled KQuant workspace memory"
            );
        }

        Ok(())
    }
}

#[cfg(test)]
#[path = "quantized_linear_lane_tier_tests.rs"]
mod lane_tier_tests;

#[cfg(test)]
#[path = "quantized_linear_gguf_planes_tests.rs"]
mod gguf_planes_tests;

#[cfg(test)]
#[path = "gemma4/recorded_qmv.rs"]
mod recorded_qmv_tests;
