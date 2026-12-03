//! Linear projection dispatchers for `Weight` and `Store` (CUDA Q8_0/BF16,
//! Metal dense/mixer_act/hyper_up, and generic fallback).

use super::{MAX_READ_BYTES, Store, Weight, err};
use crate::array::{DType, MxArray};
use crate::kernels::qwen4::metal::QuantizedPrefillInput;
use crate::models::quantized_linear::QuantizedLinear;
use napi::Result;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CudaQ8PrefillMode {
    /// Per-row INT8 activation quant (`gs_shift = 0`, peak ~113 TOPS).
    Row,
    /// Grouped INT8 activation quant (`gs_shift = -1` -> auto GS=256 / GS=128).
    Grouped,
    /// Bit-exact BF16 MMA (`gs_shift = -2`, zero X quantization).
    Bf16,
    /// Legacy cuBLAS dense BF16 cache fallback.
    Cublas,
}

fn cuda_q8_prefill_mode() -> CudaQ8PrefillMode {
    static MODE: std::sync::OnceLock<CudaQ8PrefillMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("MLX_QWEN4_Q8_PREFILL_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("row") => CudaQ8PrefillMode::Row,
            Some("grp" | "group" | "grouped") => CudaQ8PrefillMode::Grouped,
            Some("bf16") => CudaQ8PrefillMode::Bf16,
            Some("cublas" | "off" | "0") => CudaQ8PrefillMode::Cublas,
            _ => CudaQ8PrefillMode::Grouped,
        }
    })
}

/// Whether AOT `qwen4_q8_nax_m16` outperforms register-promoted
/// `dense_decode_rows` for an `(N, rows)` affine Q8_0 projection:
/// skip `N < 1024` (e.g. `gate_inp` `N=512`) and `N <= 1024 && rows <= 8`
/// (e.g. `attn_kv` `N=1024` at `R <= 8`).
#[inline]
fn dense_nax_worthwhile(n: i64, rows: i64) -> bool {
    (5..=16).contains(&rows) && (n > 1024 || (n == 1024 && rows > 8))
}

impl Weight {
    pub(in crate::models::qwen4_exp) fn with_cached_qlinear(mut self) -> Self {
        if crate::accelerator::host_has_cuda()
            && !self.is_tiled64_q8()
            && let Some(scales) = &self.scales
        {
            self.qlinear = Some(Arc::new(
                QuantizedLinear::new(
                    self.values.clone(),
                    scales.clone(),
                    self.biases.clone(),
                    None,
                    self.group,
                    self.bits,
                    self.mode.clone(),
                )
                .with_q8_symmetric_128(self.q8_symmetric_128),
            ));
        } else {
            self.qlinear = None;
        }
        self
    }

    /// Row-exact `Tiled64Q8` projection for `[1, R, K]` vector windows.
    ///
    /// Chunks `x` into `<= 2`-row calls of `tiled64_q8_linear` (`col_m1` /
    /// `col_m2`), which share identical K-split partitioning and per-row FP32
    /// reduction order so every output row matches single-row `M = 1`
    /// `Weight::linear` bit-for-bit.
    pub(in crate::models::qwen4_exp) fn tiled64_col_exact_rows(
        &self,
        x: &MxArray,
    ) -> Result<MxArray> {
        let rows = x.shape_at(1)?;
        if !crate::accelerator::cuda_ops_available()
            && x.dtype()? == DType::BFloat16
            && let Some(t64) = self.tiled64_q8()?
        {
            const COL_STEP: i64 = 2;
            if rows <= COL_STEP
                && let Some(out) = crate::kernels::qwen4::metal::tiled64_q8_linear(
                    x,
                    t64.plane0,
                    t64.meta,
                    None,
                    crate::kernels::qwen4::metal::TILED64_EP_NONE,
                )?
            {
                return Ok(out);
            }
            let mut parts = Vec::with_capacity(((rows + COL_STEP - 1) / COL_STEP) as usize);
            let mut ok = true;
            for start in (0..rows).step_by(COL_STEP as usize) {
                let slice = x.slice_axis(1, start, (start + COL_STEP).min(rows))?;
                match crate::kernels::qwen4::metal::tiled64_q8_linear(
                    &slice,
                    t64.plane0,
                    t64.meta,
                    None,
                    crate::kernels::qwen4::metal::TILED64_EP_NONE,
                )? {
                    Some(out) => parts.push(out),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && !parts.is_empty() {
                return if parts.len() == 1 {
                    Ok(parts.remove(0))
                } else {
                    MxArray::concatenate_many(parts.iter().collect(), Some(1))
                };
            }
        }
        let mut parts = (0..rows)
            .map(|j| self.linear(&x.slice_axis(1, j, j + 1)?))
            .collect::<Result<Vec<_>>>()?;
        if parts.len() == 1 {
            Ok(parts.remove(0))
        } else {
            MxArray::concatenate_many(parts.iter().collect(), Some(1))
        }
    }

    /// Row-exact `Tiled64Q8` `hyper_up` projection for `[1, R, K]` verify
    /// windows (`R <= 4`): chunks into `<= 2`-row calls of `tiled64_q8_linear`
    /// (`col_m1_hcmix` / `col_m2_hcmix`) so every output row matches single-row
    /// `M = 1` `Weight::hyper_up` bit-for-bit.
    pub(in crate::models::qwen4_exp) fn tiled64_col_exact_hyper_up(
        &self,
        x: &MxArray,
        normed: &MxArray,
    ) -> Result<Option<MxArray>> {
        if crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || x.dtype()? != DType::BFloat16
            || normed.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let Some(t64) = self.tiled64_q8()? else {
            return Ok(None);
        };
        if t64.n < 256 || !t64.n.is_multiple_of(256) {
            return Ok(None);
        }
        let rows = x.shape_at(1)?;
        const COL_STEP: i64 = 2;
        if rows <= COL_STEP {
            return crate::kernels::qwen4::metal::tiled64_q8_linear(
                x,
                t64.plane0,
                t64.meta,
                Some(normed),
                crate::kernels::qwen4::metal::TILED64_EP_HCMIX,
            );
        }
        let mut parts = Vec::with_capacity(((rows + COL_STEP - 1) / COL_STEP) as usize);
        for start in (0..rows).step_by(COL_STEP as usize) {
            let end = (start + COL_STEP).min(rows);
            let x_slice = x.slice_axis(1, start, end)?;
            let n_slice = normed.slice_axis(1, start, end)?;
            match crate::kernels::qwen4::metal::tiled64_q8_linear(
                &x_slice,
                t64.plane0,
                t64.meta,
                Some(&n_slice),
                crate::kernels::qwen4::metal::TILED64_EP_HCMIX,
            )? {
                Some(out) => parts.push(out),
                None => return Ok(None),
            }
        }
        if parts.len() == 1 {
            Ok(Some(parts.remove(0)))
        } else {
            Ok(Some(MxArray::concatenate_many(
                parts.iter().collect(),
                Some(1),
            )?))
        }
    }

    pub(in crate::models::qwen4_exp) fn bf16_matrix(&self) -> Result<Option<&MxArray>> {
        if self.scales.is_some() {
            return Ok(None);
        }
        if let Some(dense) = &self.dense_bf16
            && dense.ndim()? == 2
            && dense.dtype()? == DType::BFloat16
        {
            return Ok(Some(dense));
        }
        if self.values.ndim()? == 2 && self.values.dtype()? == DType::BFloat16 {
            return Ok(Some(&self.values));
        }
        Ok(None)
    }

    pub(in crate::models::qwen4_exp) fn bf16_dense(&self) -> Result<Option<&MxArray>> {
        if self.scales.is_some() {
            return Ok(None);
        }
        if let Some(dense) = &self.dense_bf16
            && matches!(dense.ndim()?, 1 | 2)
            && dense.dtype()? == DType::BFloat16
        {
            return Ok(Some(dense));
        }
        if matches!(self.values.ndim()?, 1 | 2) && self.values.dtype()? == DType::BFloat16 {
            return Ok(Some(&self.values));
        }
        Ok(None)
    }

    pub(in crate::models::qwen4_exp) fn linear_int8_quantized(
        &self,
        q: &QuantizedPrefillInput,
        aux: Option<&MxArray>,
        epilogue: i32,
    ) -> Result<Option<MxArray>> {
        if !crate::accelerator::cuda_ops_available()
            && let Some(t64) = self.tiled64_q8()?
        {
            if t64.n < 64
                || !t64.n.is_multiple_of(64)
                || q.k < 64
                || q.k % 64 != 0
                || t64.k != q.k as usize
            {
                return Ok(None);
            }
            let out_ndim = if q.orig_shape.len() == 3 && q.orig_shape[0] == 1 {
                3
            } else {
                2
            };
            let Some(out) = crate::kernels::qwen4::metal::tiled64_q8_prefill_int8(
                &q.xq, &q.x_sa, t64.plane0, t64.meta, aux, q.rows, epilogue, out_ndim,
            )?
            else {
                return Ok(None);
            };
            if q.orig_shape.len() == 2 || (q.orig_shape.len() == 3 && q.orig_shape[0] == 1) {
                return Ok(Some(out));
            }
            let out_n = if epilogue == crate::kernels::qwen4::metal::TILED64_EP_HCMIX {
                (t64.n / 4) as i64
            } else {
                t64.n as i64
            };
            let mut out_shape = q.orig_shape.clone();
            if let Some(last) = out_shape.last_mut() {
                *last = out_n;
            }
            return Ok(Some(out.reshape(&out_shape)?));
        }
        if !self.q8_symmetric_128
            || self.mode != "affine"
            || self.bits != 8
            || self.group != 32
            || self.values.dtype()? != DType::Uint32
        {
            return Ok(None);
        }
        let Some(scales) = &self.scales else {
            return Ok(None);
        };
        if scales.dtype()? != DType::Float16 {
            return Ok(None);
        }
        let n = self.values.shape_at(0)?;
        if n < 64 || n % 64 != 0 || q.k < 64 || q.k % 64 != 0 {
            return Ok(None);
        }
        let out_ndim = if q.orig_shape.len() == 3 && q.orig_shape[0] == 1 {
            3
        } else {
            2
        };
        let Some(out) = crate::kernels::qwen4::metal::q8_prefill_int8_quantized(
            &q.xq,
            &q.x_sa,
            &self.values,
            scales,
            aux,
            q.rows,
            epilogue,
            out_ndim,
        )?
        else {
            return Ok(None);
        };
        if q.orig_shape.len() == 2 || (q.orig_shape.len() == 3 && q.orig_shape[0] == 1) {
            Ok(Some(out))
        } else {
            let mut out_shape = q.orig_shape.clone();
            if let Some(last) = out_shape.last_mut() {
                *last = n;
            }
            Ok(Some(out.reshape(&out_shape)?))
        }
    }

    pub(in crate::models::qwen4_exp) fn mixer_act(&self, x: &MxArray) -> Result<Option<MxArray>> {
        if !crate::accelerator::cuda_ops_available()
            && crate::engine::persistence::compiled_forward_backend_available()
            && x.dtype()? == DType::BFloat16
            && let Some(t64) = self.tiled64_q8()?
        {
            return crate::kernels::qwen4::metal::tiled64_q8_linear(
                x,
                t64.plane0,
                t64.meta,
                None,
                crate::kernels::qwen4::metal::TILED64_EP_SILU_DIV4,
            );
        }
        let rows = x.shape_at(1)?;
        if self.mode != "affine"
            || self.bits != 8
            || self.group != 32
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return Ok(None);
        }
        let (Some(scales), Some(biases)) = (&self.scales, &self.biases) else {
            return Ok(None);
        };
        if rows == 1 {
            return crate::kernels::qwen4::metal::decode_mixer_act(x, &self.values, scales, biases);
        }
        if (2..=16).contains(&rows)
            && !crate::accelerator::cuda_ops_available()
            && let Some(out) = crate::kernels::qwen4::metal::decode_mixer_act_rows(
                x,
                &self.values,
                scales,
                biases,
            )?
        {
            return Ok(Some(out));
        }
        if rows > 64
            && rows <= 65536
            && !crate::accelerator::cuda_ops_available()
            && self.q8_symmetric_128
            && x.dtype()? == DType::BFloat16
            && scales.dtype()? == DType::Float16
            && self.values.dtype()? == DType::Uint32
            && crate::kernels::qwen4::metal::prefill_int8_available()
            && let Some(out) =
                crate::kernels::qwen4::metal::q8_prefill_int8(x, &self.values, scales, None, 1)?
        {
            return Ok(Some(out));
        }
        crate::kernels::qwen4::metal::prefill_mixer_act(x, &self.values, scales, biases)
    }

    pub(in crate::models::qwen4_exp) fn hyper_up(
        &self,
        x: &MxArray,
        normed: &MxArray,
    ) -> Result<Option<MxArray>> {
        if !crate::accelerator::cuda_ops_available()
            && crate::engine::persistence::compiled_forward_backend_available()
            && x.dtype()? == DType::BFloat16
            && normed.dtype()? == DType::BFloat16
            && let Some(t64) = self.tiled64_q8()?
            && t64.n >= 256
            && t64.n.is_multiple_of(256)
        {
            return crate::kernels::qwen4::metal::tiled64_q8_linear(
                x,
                t64.plane0,
                t64.meta,
                Some(normed),
                crate::kernels::qwen4::metal::TILED64_EP_HCMIX,
            );
        }
        if self.mode != "affine" || self.bits != 8 || self.group != 32 {
            return Ok(None);
        }
        let (Some(scales), Some(biases)) = (&self.scales, &self.biases) else {
            return Ok(None);
        };
        crate::kernels::qwen4::metal::hyper_up(x, &self.values, scales, biases, normed)
    }

    pub fn linear(&self, x: &MxArray) -> Result<MxArray> {
        let on_cuda = crate::accelerator::cuda_ops_available();
        self.linear_inner(x, on_cuda)
    }

    /// True when `self` is an unquantized 2-D matrix whose BF16 compute
    /// operand (`dense_bf16` if cached, else `values`) satisfies CUDA
    /// `bf16_matmul_few`'s row-exact contract (`K >= 1024 && K % 8 == 0`).
    fn cuda_bf16_few_eligible(&self, x_dtype: DType, width: i64) -> Result<bool> {
        if self.scales.is_some() || x_dtype != DType::BFloat16 || width < 1024 || width % 8 != 0 {
            return Ok(false);
        }
        let values = self.dense_bf16.as_ref().unwrap_or(&self.values);
        Ok(values.ndim()? == 2 && values.dtype()? == DType::BFloat16)
    }

    fn linear_inner(&self, x: &MxArray, on_cuda: bool) -> Result<MxArray> {
        // --- Splash Tiled64 Q8_0 unified dispatcher (Metal) ---
        if let Some(t64) = self.tiled64_q8()? {
            if !on_cuda
                && x.dtype()? == DType::BFloat16
                && let Some(out) = crate::kernels::qwen4::metal::tiled64_q8_linear(
                    x,
                    t64.plane0,
                    t64.meta,
                    None,
                    crate::kernels::qwen4::metal::TILED64_EP_NONE,
                )?
            {
                return Ok(out);
            }
            let dense = self.dense_pending()?;
            let weight = dense.transpose(None)?.astype(x.dtype()?)?;
            let shape = x.shape()?;
            let (&width, outer_shape) = shape
                .split_last()
                .filter(|(width, _)| **width > 0)
                .ok_or_else(|| err("Qwen4 projection input requires a positive final dimension"))?;
            if crate::accelerator::host_has_metal()
                && x.dtype()? == DType::Float32
                && x.size()? / width as u64 > 1
            {
                let rows = x.reshape(&[-1, width])?;
                let mut outputs = Vec::new();
                for row in 0..rows.shape()?[0] {
                    outputs.push(rows.slice_axis(0, row, row + 1)?.matmul(&weight)?);
                }
                let mut out_shape = outer_shape.to_vec();
                out_shape.push(t64.n as i64);
                return MxArray::concatenate_many(outputs.iter().collect(), Some(0))?
                    .reshape(&out_shape);
            }
            return x.matmul(&weight);
        }
        // --- CUDA Q8_0 decode/verify (SYM=true) & prefill dispatchers ---
        if on_cuda
            && super::super::cuda_qwen4_fast_enabled()
            && self.mode == "affine"
            && self.bits == 8
            && self.group == 32
            && let Some(scales) = &self.scales
            && x.dtype()? == DType::BFloat16
        {
            let k = x.shape_at(x.ndim()?.saturating_sub(1))?;
            let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
            // For exact symmetric Q8_0 (`b == -128 * s`), pass `biases = None`
            // directly to `affine_bf16_matmul_few` so `mlx_affine_q8_few_cuda`
            // takes its `SYM=true` fast path (skipping 39.7 MB bias reads on
            // `output.weight` and ~5.5% sidecar DRAM across all 48 layers)
            // while keeping `self.biases` intact for Metal/CPU/dequant paths.
            if self.q8_symmetric_128
                && (1..=16).contains(&rows)
                && k >= 32
                && k % 32 == 0
                && let Some(out) = crate::kernels::linear::affine_bf16_matmul_few(
                    x,
                    &self.values,
                    scales,
                    None,
                    32,
                    8,
                )?
            {
                return Ok(out);
            }
            if scales.dtype()? == DType::Float16
                && (self.q8_symmetric_128
                    || self
                        .biases
                        .as_ref()
                        .is_some_and(|b| b.dtype().ok() == Some(DType::Float16)))
            {
                let mode = cuda_q8_prefill_mode();
                if mode != CudaQ8PrefillMode::Cublas && rows >= 17 {
                    // Below the GB10 roofline ridge (M < 128), Q8_0 GEMM is
                    // memory-bandwidth bound at 1 B/weight: exact BF16 MMA
                    // avoids the `quantize_x` launch AND keeps bit-exact BF16
                    // accuracy while still allocating zero BF16 weight cache.
                    let gs_shift = if rows < 128 {
                        -2
                    } else {
                        match mode {
                            CudaQ8PrefillMode::Row => 0,
                            CudaQ8PrefillMode::Grouped => -1,
                            CudaQ8PrefillMode::Bf16 => -2,
                            CudaQ8PrefillMode::Cublas => unreachable!(),
                        }
                    };
                    if let Some(out) = crate::kernels::linear::q8_prefill_cuda(
                        x,
                        &self.values,
                        scales,
                        if self.q8_symmetric_128 {
                            None
                        } else {
                            self.biases.as_ref()
                        },
                        gs_shift,
                        !self.q8_symmetric_128,
                    )? {
                        return Ok(out);
                    }
                }
            }
        }
        // --- Metal dense Q8 decode / prefill dispatchers ---
        if !on_cuda
            && self.mode == "affine"
            && self.bits == 8
            && self.group == 32
            && let (Some(scales), Some(biases)) = (&self.scales, &self.biases)
        {
            if let Some(compact) =
                crate::kernels::qwen4::metal::dense_decode(x, &self.values, scales, biases)?
            {
                return Ok(compact);
            }
            let shape = x.shape()?;
            let k = shape.last().copied().unwrap_or(0);
            let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
            let n = self.values.shape_at(0)?;
            let use_nax = dense_nax_worthwhile(n, rows);
            if ((2..=4).contains(&rows) || ((5..=16).contains(&rows) && !use_nax))
                && x.dtype()? == DType::BFloat16
            {
                let flat = x.reshape(&[1, rows, k])?;
                if let Some(compact) = crate::kernels::qwen4::metal::dense_decode_rows(
                    &flat,
                    &self.values,
                    scales,
                    biases,
                )? {
                    let mut out_shape = shape.to_vec();
                    if let Some(last) = out_shape.last_mut() {
                        *last = n;
                    }
                    return compact.reshape(&out_shape);
                }
            }
            if use_nax
                && x.dtype()? == DType::BFloat16
                && let Some(compact) =
                    crate::kernels::qwen4::metal::dense_nax(x, &self.values, scales, biases)?
            {
                return Ok(compact);
            }
            if rows > 64
                && rows <= 65536
                && self.q8_symmetric_128
                && k >= 64
                && k % 64 == 0
                && n >= 64
                && n % 64 == 0
                && x.dtype()? == DType::BFloat16
                && scales.dtype()? == DType::Float16
                && self.values.dtype()? == DType::Uint32
                && crate::kernels::qwen4::metal::prefill_int8_available()
            {
                let flat_in;
                let x_in = if shape.len() == 2 || (shape.len() == 3 && shape[0] == 1) {
                    x
                } else {
                    flat_in = x.reshape(&[rows, k])?;
                    &flat_in
                };
                if let Some(compact) = crate::kernels::qwen4::metal::q8_prefill_int8(
                    x_in,
                    &self.values,
                    scales,
                    None,
                    0,
                )? {
                    if shape.len() == 2 || (shape.len() == 3 && shape[0] == 1) {
                        return Ok(compact);
                    }
                    let mut out_shape = shape.to_vec();
                    if let Some(last) = out_shape.last_mut() {
                        *last = n;
                    }
                    return compact.reshape(&out_shape);
                }
            }
            if let Some(compact) =
                crate::kernels::qwen4::metal::dense_prefill(x, &self.values, scales, biases)?
            {
                return Ok(compact);
            }
            // Non-NAX or non-64-aligned small-batch fallback: tile through
            // `dense_decode_rows` so `QuantizedLinear` FP32 sidecar promotion
            // (159 MB on `output.weight`) is avoided for small batches.
            if (2..=64).contains(&rows) && x.dtype()? == DType::BFloat16 {
                let flat = x.reshape(&[1, rows, k])?;
                let step = super::super::math::rows::MAX_ROWS;
                let mut parts = Vec::with_capacity(((rows + step - 1) / step) as usize);
                let mut ok = true;
                for start in (0..rows).step_by(step as usize) {
                    let slice = flat.slice_axis(1, start, (start + step).min(rows))?;
                    match crate::kernels::qwen4::metal::dense_decode_rows(
                        &slice,
                        &self.values,
                        scales,
                        biases,
                    )? {
                        Some(out) => parts.push(out),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && !parts.is_empty() {
                    let mut out_shape = shape.to_vec();
                    if let Some(last) = out_shape.last_mut() {
                        *last = self.values.shape_at(0)?;
                    }
                    let combined = if parts.len() == 1 {
                        parts.remove(0)
                    } else {
                        MxArray::concatenate_many(parts.iter().collect(), Some(1))?
                    };
                    return combined.reshape(&out_shape);
                }
            }
        }
        // --- Common quantized / dense fallback ---
        let y = if let Some(qlinear) = &self.qlinear {
            qlinear.forward(x)?
        } else if let Some(scales) = &self.scales {
            QuantizedLinear::new(
                self.values.clone(),
                scales.clone(),
                self.biases.clone(),
                None,
                self.group,
                self.bits,
                self.mode.clone(),
            )
            .with_q8_symmetric_128(self.q8_symmetric_128)
            .forward(x)?
        } else {
            let values = if x.dtype()? == DType::BFloat16
                && let Some(dense) = &self.dense_bf16
            {
                dense
            } else {
                &self.values
            };
            if values.ndim()? == 2
                && x.dtype()? == DType::BFloat16
                && values.dtype()? == DType::BFloat16
                && let Some(out) =
                    crate::kernels::linear::bf16_matmul_few(x, values, values.shape_at(0)?)?
            {
                return Ok(out);
            }
            let weight = values.transpose(None)?.astype(x.dtype()?)?;
            let shape = x.shape()?;
            let (&width, outer_shape) = shape
                .split_last()
                .filter(|(width, _)| **width > 0)
                .ok_or_else(|| err("Qwen4 projection input requires a positive final dimension"))?;
            if crate::accelerator::host_has_metal()
                && x.dtype()? == DType::Float32
                && x.size()? / width as u64 > 1
            {
                // MLX enables TF32 GEMMs by default on NAX hardware. Preserve
                // the F32 source's GEMV arithmetic without changing global
                // process settings or lowering the fixture's accuracy gate.
                let rows = x.reshape(&[-1, width])?;
                let mut outputs = Vec::new();
                for row in 0..rows.shape()?[0] {
                    outputs.push(rows.slice_axis(0, row, row + 1)?.matmul(&weight)?);
                }
                let mut shape = outer_shape.to_vec();
                shape.push(self.values.shape_at(0)?);
                MxArray::concatenate_many(outputs.iter().collect(), Some(0))?.reshape(&shape)?
            } else {
                x.matmul(&weight)?
            }
        };
        Ok(y)
    }
}

impl Store {
    pub fn linear(&mut self, name: &str, x: &MxArray) -> Result<MxArray> {
        self.linear_impl(name, x, false)
    }

    /// Batch independent vectors while retaining the singleton projection's
    /// accumulation: an ordinary prompt GEMM can round differently and change
    /// the subsequent greedy token stream. An admitted Q8 bank runs four
    /// vectors per call of the row-exact decode kernel, every row with the
    /// bits of its single-row projection.
    pub fn linear_ple_window(&mut self, name: &str, x: &MxArray) -> Result<MxArray> {
        self.linear_vector_window(name, x)
    }

    pub fn linear_vector_window(&mut self, name: &str, x: &MxArray) -> Result<MxArray> {
        self.linear_impl(name, x, true)
    }

    fn linear_impl(&mut self, name: &str, x: &MxArray, vectors: bool) -> Result<MxArray> {
        let d = self.descriptor(name)?;
        let rows = d.rows()?;
        let shape = x.shape()?.to_vec();
        let (&width, outer_shape) = shape
            .split_last()
            .ok_or_else(|| err("Qwen4 projection input has no final dimension"))?;
        if width != d.width()? as i64 {
            return Err(err(format!("Projection shape mismatch: {name}")));
        }
        let count = x.size()? as i64 / width;
        #[cfg(test)]
        let dense_row_calls = std::cell::Cell::new(0u64);
        let project = |w: &Weight| -> Result<MxArray> {
            if !vectors || count == 1 {
                return w.linear(x);
            }
            let mut out_shape = outer_shape.to_vec();
            out_shape.push(w.values.shape_at(0)?);
            let window = x.reshape(&[1, count, width])?;
            let step = super::super::math::rows::MAX_ROWS;
            if !crate::accelerator::cuda_ops_available()
                && w.is_tiled64_q8()
                && x.dtype()? == DType::BFloat16
            {
                let mut parts = Vec::with_capacity(((count + step - 1) / step) as usize);
                for start in (0..count).step_by(step as usize) {
                    let rows = window.slice_axis(1, start, (start + step).min(count))?;
                    parts.push(w.tiled64_col_exact_rows(&rows)?);
                    #[cfg(test)]
                    dense_row_calls.set(dense_row_calls.get() + 1);
                }
                return MxArray::concatenate_many(parts.iter().collect(), Some(1))?
                    .reshape(&out_shape);
            }
            let mut parts = Vec::with_capacity(((count + step - 1) / step) as usize);
            for start in (0..count).step_by(step as usize) {
                let rows = window.slice_axis(1, start, (start + step).min(count))?;
                match super::super::math::rows::dense_decode(w, &rows)? {
                    Some(out) => parts.push(out),
                    None if parts.is_empty() => break,
                    None => return Err(err("Qwen4 row kernel refused part of a vector window")),
                }
                #[cfg(test)]
                dense_row_calls.set(dense_row_calls.get() + 1);
            }
            if !parts.is_empty() {
                return MxArray::concatenate_many(parts.iter().collect(), Some(1))?
                    .reshape(&out_shape);
            }
            if crate::accelerator::cuda_ops_available()
                && x.dtype()? == DType::BFloat16
                && ((w.mode == "affine"
                    && w.bits == 8
                    && w.group == 32
                    && w.scales.is_some()
                    && (w.biases.is_some() || w.q8_symmetric_128)
                    && width >= 32
                    && width % 32 == 0)
                    || w.cuda_bf16_few_eligible(x.dtype()?, width)?)
            {
                // Chunk in steps of 16 rows so CUDA stays on `mlx_affine_q8_few_cuda` /
                // `mlx_bf16_gemm_few_cuda` (16x fewer weight reads than M=1 while
                // matching singleton row rounding bit-for-bit).
                const CUDA_FEW_STEP: i64 = 16;
                let mut cuda_parts =
                    Vec::with_capacity(((count + CUDA_FEW_STEP - 1) / CUDA_FEW_STEP) as usize);
                for start in (0..count).step_by(CUDA_FEW_STEP as usize) {
                    let rows = window.slice_axis(1, start, (start + CUDA_FEW_STEP).min(count))?;
                    cuda_parts.push(w.linear(&rows)?);
                }
                return MxArray::concatenate_many(cuda_parts.iter().collect(), Some(1))?
                    .reshape(&out_shape);
            }
            let input = x.reshape(&[count, 1, width])?;
            let output = if w.scales.is_some() && !crate::accelerator::cuda_ops_available() {
                // One shared bank, with every RHS id zero. Gather dispatches
                // M=1 GEMV for each vector, not a wide prompt GEMM.
                w.gather_rows(
                    &input,
                    &MxArray::zeros(&[count], Some(DType::Uint32))?,
                    1,
                    false,
                )?
            } else {
                let parts = (0..count)
                    .map(|i| w.linear(&input.slice_axis(0, i, i + 1)?))
                    .collect::<Result<Vec<_>>>()?;
                MxArray::concatenate_many(parts.iter().collect(), Some(0))?
            };
            output.reshape(&out_shape)
        };
        // Staging chunks bound SSD reads. A resident matrix can use a single
        // projection, particularly the large vocabulary head, without copying
        // weights or launching one kernel for every former read chunk.
        let output = if let Some(bank) = self.banks.get(name) {
            project(bank)
        } else {
            let chunk = (MAX_READ_BYTES as usize / (d.width()? * 4)).clamp(1, 4096);
            let mut outputs = Vec::new();
            for start in (0..rows).step_by(chunk) {
                let weight = self.read(name, start, (rows - start).min(chunk))?;
                outputs.push(project(&weight)?);
            }
            if outputs.len() == 1 {
                Ok(outputs.remove(0))
            } else {
                MxArray::concatenate_many(outputs.iter().collect(), Some(-1))
            }
        };
        #[cfg(test)]
        if vectors {
            self.vector_windows.push((count, dense_row_calls.get()));
        }
        output
    }

    /// `x` is `[1, R, K]`, `R <= 4`. Row `j` of the result carries the bits of
    /// `linear` applied to row `j` alone: an admitted Q8 bank streams once
    /// through the row-batched kernel, every other weight runs its single-row
    /// projection per row.
    pub(in crate::models::qwen4_exp) fn linear_rows(
        &mut self,
        name: &str,
        x: &MxArray,
    ) -> Result<MxArray> {
        let count = x.shape_at(1)?;
        if count == 1 {
            return self.linear(name, x);
        }
        let d = self.descriptor(name)?;
        let rows = d.rows()?;
        let width = d.width()?;
        if x.shape()?.last().copied() != Some(width as i64) {
            return Err(err(format!("Projection shape mismatch: {name}")));
        }
        let chunk = (MAX_READ_BYTES as usize / (width * 4)).clamp(1, 4096);
        #[cfg(test)]
        let single_rows = std::cell::Cell::new(0u64);
        let project = |w: &Weight| -> Result<MxArray> {
            if !crate::accelerator::cuda_ops_available()
                && crate::engine::persistence::compiled_forward_backend_available()
                && x.dtype()? == DType::BFloat16
                && let Some(t64) = w.tiled64_q8()?
            {
                if count <= 4 {
                    return w.tiled64_col_exact_rows(x);
                }
                if let Some(out) = crate::kernels::qwen4::metal::tiled64_q8_linear(
                    x,
                    t64.plane0,
                    t64.meta,
                    None,
                    crate::kernels::qwen4::metal::TILED64_EP_NONE,
                )? {
                    return Ok(out);
                }
            }
            if dense_nax_worthwhile(w.values.shape_at(0)?, count)
                && !crate::accelerator::cuda_ops_available()
                && crate::engine::persistence::compiled_forward_backend_available()
                && w.mode == "affine"
                && w.bits == 8
                && w.group == 32
                && let (Some(scales), Some(biases)) = (&w.scales, &w.biases)
                && let Some(out) =
                    crate::kernels::qwen4::metal::dense_nax(x, &w.values, scales, biases)?
            {
                return Ok(out);
            }
            if let Some(out) = super::super::math::rows::dense_decode(w, x)? {
                return Ok(out);
            }
            // For multi-lane verify (`count >= 5`), or Metal AOT `small_dense_bf16`
            // (`count = 2..=16`, `K % 64 == 0`, BF16), batch unquantized small
            // projections (`hc_inject`, `ssm_alpha/beta`, `shared_gate`,
            // `indexer_wq/wk`) in one kernel/matmul instead of `count` serial slices;
            // keep non-64-aligned Metal fixtures (`tiny_inner`) and CUDA `count <= 4`
            // (`1L SPEC`, where cuBLAS GEMM for M=2..4 uses a different FP32
            // reduction order than M=1 GEMV on dense BF16 when `width < 1024`,
            // whereas `w.scales.is_some()` and dense BF16 with
            // `width >= 1024 && width % 8 == 0` use row-exact `*_few_cuda`) row-exact.
            if w.scales.is_none()
                && (count >= 5
                    || (!crate::accelerator::cuda_ops_available()
                        && crate::engine::persistence::compiled_forward_backend_available()
                        && (2..=16).contains(&count)
                        && width >= 64
                        && width % 64 == 0
                        && x.dtype()? == DType::BFloat16
                        && w.bf16_matrix()?.is_some()))
            {
                return w.linear(x);
            }
            if crate::accelerator::cuda_ops_available()
                && (2..=16).contains(&count)
                && (w.scales.is_some() || w.cuda_bf16_few_eligible(x.dtype()?, width as i64)?)
            {
                return w.linear(x);
            }
            #[cfg(test)]
            single_rows.set(single_rows.get() + count as u64);
            let parts = (0..count)
                .map(|j| w.linear(&x.slice_axis(1, j, j + 1)?))
                .collect::<Result<Vec<_>>>()?;
            MxArray::concatenate_many(parts.iter().collect(), Some(1))
        };
        let output = if let Some(bank) = self.banks.get(name) {
            project(bank)?
        } else {
            let mut outputs = Vec::new();
            for start in (0..rows).step_by(chunk) {
                let weight = self.read(name, start, (rows - start).min(chunk))?;
                outputs.push(project(&weight)?);
            }
            if outputs.len() == 1 {
                outputs.remove(0)
            } else {
                MxArray::concatenate_many(outputs.iter().collect(), Some(-1))?
            }
        };
        #[cfg(test)]
        {
            self.single_row_projections += single_rows.get();
        }
        Ok(output)
    }

    /// `linear_pair` for a `[1, R, K]` window: the paired bank prepared by
    /// single-row decoding streams once, otherwise each projection runs
    /// through `linear_rows`.
    pub(in crate::models::qwen4_exp) fn linear_pair_rows(
        &mut self,
        x: &MxArray,
        first: &str,
        second: &str,
    ) -> Result<(MxArray, MxArray)> {
        let count = x.shape_at(1)?;
        if count == 1 {
            return self.linear_pair(x, first, second);
        }
        let key = (first.to_owned(), second.to_owned());
        if let Some(bank) = self.paired_banks.get(&key) {
            let output = if !crate::accelerator::cuda_ops_available()
                && crate::engine::persistence::compiled_forward_backend_available()
                && x.dtype()? == DType::BFloat16
                && let Some(t64) = bank.tiled64_q8()?
            {
                if count <= 4 {
                    Some(bank.tiled64_col_exact_rows(x)?)
                } else {
                    crate::kernels::qwen4::metal::tiled64_q8_linear(
                        x,
                        t64.plane0,
                        t64.meta,
                        None,
                        crate::kernels::qwen4::metal::TILED64_EP_NONE,
                    )?
                }
            } else if dense_nax_worthwhile(bank.values.shape_at(0)?, count)
                && !crate::accelerator::cuda_ops_available()
                && crate::engine::persistence::compiled_forward_backend_available()
                && bank.mode == "affine"
                && bank.bits == 8
                && bank.group == 32
                && let (Some(scales), Some(biases)) = (&bank.scales, &bank.biases)
                && let Some(output) =
                    crate::kernels::qwen4::metal::dense_nax(x, &bank.values, scales, biases)?
            {
                Some(output)
            } else if let Some(output) = super::super::math::rows::dense_decode(bank, x)? {
                Some(output)
            } else if (bank.scales.is_none()
                && (count >= 5
                    || (!crate::accelerator::cuda_ops_available()
                        && crate::engine::persistence::compiled_forward_backend_available()
                        && (2..=16).contains(&count)
                        && x.shape()?
                            .last()
                            .copied()
                            .is_some_and(|k| k >= 64 && k % 64 == 0)
                        && x.dtype()? == DType::BFloat16
                        && bank.bf16_matrix()?.is_some())))
                || (crate::accelerator::cuda_ops_available()
                    && (2..=16).contains(&count)
                    && (bank.scales.is_some()
                        || bank.cuda_bf16_few_eligible(
                            x.dtype()?,
                            x.shape_at(x.ndim()?.saturating_sub(1))?,
                        )?))
            {
                Some(bank.linear(x)?)
            } else {
                None
            };
            if let Some(output) = output {
                let n = self.descriptor(first)?.rows()? as i64;
                let axis = output.ndim()? as usize - 1;
                return Ok((
                    output.slice_axis(axis, 0, n)?,
                    output.slice_axis(axis, n, output.shape()?[axis])?,
                ));
            }
        } else if crate::accelerator::cuda_ops_available() && (2..=16).contains(&count) && {
            let x_dtype = x.dtype()?;
            let width = x.shape_at(x.ndim()?.saturating_sub(1))?;
            let eligible = |w: &Weight| -> Result<bool> {
                Ok(w.scales.is_some() || w.cuda_bf16_few_eligible(x_dtype, width)?)
            };
            match (self.banks.get(first), self.banks.get(second)) {
                (Some(a), Some(b)) => eligible(a)? && eligible(b)?,
                _ => false,
            }
        } {
            return self.linear_pair(x, first, second);
        }
        Ok((self.linear_rows(first, x)?, self.linear_rows(second, x)?))
    }

    /// Resident 2-D BF16 dense weight matrix for `name`, if available.
    pub(in crate::models::qwen4_exp) fn bf16_weight_if_resident(
        &self,
        name: &str,
    ) -> Result<Option<&MxArray>> {
        let Some(bank) = self.banks.get(name) else {
            return Ok(None);
        };
        bank.bf16_matrix()
    }

    /// Resident 1-D or 2-D BF16 dense weight tensor for `name` (e.g. GGUF
    /// `ffn_gate_inp_shexp.weight` `[K]`), if available.
    pub(in crate::models::qwen4_exp) fn bf16_dense_if_resident(
        &self,
        name: &str,
    ) -> Result<Option<&MxArray>> {
        let Some(bank) = self.banks.get(name) else {
            return Ok(None);
        };
        bank.bf16_dense()
    }

    /// Resident symmetric Q8_0 `(values_u32, scales_f16)` bank for `name`, if eligible.
    pub(in crate::models::qwen4_exp) fn q8_symmetric_bank(
        &self,
        name: &str,
    ) -> Result<Option<(&MxArray, &MxArray)>> {
        let Some(bank) = self.banks.get(name) else {
            return Ok(None);
        };
        if !bank.q8_symmetric_128
            || bank.mode != "affine"
            || bank.bits != 8
            || bank.group != 32
            || bank.values.dtype()? != DType::Uint32
        {
            return Ok(None);
        }
        let Some(scales) = &bank.scales else {
            return Ok(None);
        };
        if scales.dtype()? != DType::Float16 {
            return Ok(None);
        }
        Ok(Some((&bank.values, scales)))
    }

    /// Fused Metal `gdn_ab_proj_f32` for paired small dense BF16->F32 projections
    /// (`ssm_alpha` + `ssm_beta`) when `M in 1..=16`.
    pub(in crate::models::qwen4_exp) fn linear_pair_f32_few(
        &self,
        x: &MxArray,
        first: &str,
        second: &str,
    ) -> Result<Option<(MxArray, MxArray)>> {
        if crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || x.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let (Some(w0), Some(w1)) = (
            self.bf16_weight_if_resident(first)?,
            self.bf16_weight_if_resident(second)?,
        ) else {
            return Ok(None);
        };
        crate::kernels::linear::bf16_gemm_few_pair(x, w0, w1, true)
    }

    /// Linear projection that reuses a pre-quantized `QuantizedPrefillInput`
    /// when `name` is a resident symmetric Q8_0 bank; otherwise falls back to
    /// `self.linear(name, x)`.
    pub(in crate::models::qwen4_exp) fn linear_with_quantized(
        &mut self,
        name: &str,
        x: &MxArray,
        q: Option<&QuantizedPrefillInput>,
    ) -> Result<MxArray> {
        if let Some(q) = q
            && let Some(bank) = self.banks.get(name)
            && let Some(out) = bank.linear_int8_quantized(q, None, 0)?
        {
            return Ok(out);
        }
        self.linear(name, x)
    }

    /// Pre-quantized INT8-act Q8_0 GEMM with fused epilogue (`1 = silu(y/4)`,
    /// `2 = swiglu(aux, y)`). Returns `Ok(None)` when ineligible so callers
    /// can run their regular projection + activation.
    pub(in crate::models::qwen4_exp) fn linear_with_quantized_epilogue(
        &self,
        name: &str,
        q: Option<&QuantizedPrefillInput>,
        aux: Option<&MxArray>,
        epilogue: i32,
    ) -> Result<Option<MxArray>> {
        let Some(q) = q else {
            return Ok(None);
        };
        let Some(bank) = self.banks.get(name) else {
            return Ok(None);
        };
        bank.linear_int8_quantized(q, aux, epilogue)
    }

    /// Project two sibling matrices sharing one `QuantizedPrefillInput` when
    /// eligible on Metal 4 NAX prefill; otherwise falls back to `linear`.
    pub(in crate::models::qwen4_exp) fn linear_pair_quantized(
        &mut self,
        x: &MxArray,
        first: &str,
        second: &str,
    ) -> Result<(MxArray, MxArray)> {
        let q = QuantizedPrefillInput::try_new(x)?;
        if q.is_some() {
            let a = self.linear_with_quantized(first, x, q.as_ref())?;
            let b = self.linear_with_quantized(second, x, q.as_ref())?;
            return Ok((a, b));
        }
        Ok((self.linear(first, x)?, self.linear(second, x)?))
    }
}

#[cfg(test)]
mod stage2b1_tiled64_tests {
    use super::*;
    use crate::utils::gguf::GgufTensorType;

    fn make_q8_sym_weight(seed: u64, n: usize, k: usize) -> Weight {
        let mut s = seed;
        let mut next_u32 = || -> u32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 32) as u32
        };
        let words: Vec<u32> = (0..(n * (k / 4))).map(|_| next_u32()).collect();
        let sc_f32: Vec<f32> = (0..(n * (k / 32)))
            .map(|_| 0.002 + ((next_u32() & 0xff) as f32) * (0.006 / 255.0))
            .collect();
        let values = MxArray::from_uint32(&words, &[n as i64, (k / 4) as i64]).unwrap();
        let scales = MxArray::from_float32(&sc_f32, &[n as i64, (k / 32) as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let biases = scales
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        Weight {
            values,
            dense_bf16: None,
            scales: Some(scales),
            biases: Some(biases),
            group: 32,
            bits: 8,
            mode: "affine".into(),
            q8_symmetric_128: true,
            qlinear: None,
        }
    }

    fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
        let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(af.len(), bf.len());
        af.iter()
            .zip(bf.iter())
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                (x - y).abs()
            })
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn tiled64_repack_concat_slice_and_all_m_regimes_parity() {
        if !super::super::residency::tiled64_enabled() {
            return;
        }
        let rm_a = make_q8_sym_weight(0xA11C_0001, 128, 256);
        let rm_b = make_q8_sym_weight(0x0B0B_0002, 64, 256);
        let rm_bytes = rm_a.bytes().unwrap();
        assert_eq!(rm_bytes, (128 * 256 * 36 / 32) as u64);

        let t64_a = rm_a.clone().try_into_tiled64().unwrap();
        let t64_b = rm_b.clone().try_into_tiled64().unwrap();
        assert!(t64_a.is_tiled64_q8());
        assert!(t64_a.biases.is_none());
        assert_eq!(t64_a.bytes().unwrap(), (128 * 256 * 34 / 32) as u64);
        assert!(t64_a.bytes().unwrap() < rm_bytes);

        // 1. Untiling dense() parity (within 1 BF16 ULP of affine dequantize,
        //    and 0-ULP exact across concatenate/slice round-trips).
        let t64_a_dense = t64_a.dense().unwrap();
        let t64_b_dense = t64_b.dense().unwrap();
        assert!(
            max_abs_diff(&t64_a_dense, &rm_a.dense().unwrap()) <= 0.01,
            "Tiled64 dense() must match affine dequantize within 1 BF16 ULP"
        );

        // 2. Paired-bank concatenate_rows + aligned & unaligned slice_rows.
        let joined_t64 =
            Weight::concatenate_rows(&[Arc::new(t64_a.clone()), Arc::new(t64_b.clone())]).unwrap();
        let joined_rm =
            Weight::concatenate_rows(&[Arc::new(rm_a.clone()), Arc::new(rm_b.clone())]).unwrap();
        assert!(joined_t64.is_tiled64_q8());
        assert_eq!(
            joined_t64.bytes().unwrap(),
            t64_a.bytes().unwrap() + t64_b.bytes().unwrap()
        );

        let slice_a = joined_t64.slice_rows(0, 128).unwrap();
        let slice_b = joined_t64.slice_rows(128, 64).unwrap();
        assert!(slice_a.is_tiled64_q8() && slice_b.is_tiled64_q8());
        assert_eq!(max_abs_diff(&slice_a.dense().unwrap(), &t64_a_dense), 0.0);
        assert_eq!(max_abs_diff(&slice_b.dense().unwrap(), &t64_b_dense), 0.0);

        let unaligned = joined_t64.slice_rows(7, 1).unwrap();
        let want_row7 = joined_t64.dense().unwrap().slice_axis(0, 7, 8).unwrap();
        assert_eq!(max_abs_diff(&unaligned.dense().unwrap(), &want_row7), 0.0);

        // 3. Unified linear dispatch across M = 1, 2, 4, 16, 65 (col, mat, prefill_int8).
        for m in [1i64, 2, 4, 16, 65] {
            let x_vals: Vec<f32> = (0..(m * 256) as usize)
                .map(|idx| (((idx * 37 + 11) % 97) as f32 - 48.0) * 0.015)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, m, 256])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let got = joined_t64.linear(&x).unwrap();
            let want = joined_rm.linear(&x).unwrap();
            let diff = max_abs_diff(&got, &want);
            let tol = if m > 64 { 0.08 } else { 0.04 };
            assert!(
                diff <= tol,
                "Tiled64 linear M={m} max_abs_diff={diff} > {tol}"
            );

            if m == 65
                && let Some(q) = QuantizedPrefillInput::try_new(&x).unwrap()
            {
                let got_q = joined_t64
                    .linear_int8_quantized(&q, None, 0)
                    .unwrap()
                    .unwrap();
                let diff_q = max_abs_diff(&got_q, &want);
                assert!(diff_q <= 0.08, "Tiled64 prefill_int8 M=65 diff={diff_q}");
            }
        }

        // 4. `tiled64_col_exact_rows` matches stacked M=1 bit-for-bit.
        let x5_vals: Vec<f32> = (0..(5 * 256))
            .map(|idx| (((idx * 19 + 5) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let x5 = MxArray::from_float32(&x5_vals, &[1, 5, 256])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let exact = joined_t64.tiled64_col_exact_rows(&x5).unwrap();
        let singles: Vec<MxArray> = (0..5i64)
            .map(|r| {
                joined_t64
                    .linear(&x5.slice_axis(1, r, r + 1).unwrap())
                    .unwrap()
            })
            .collect();
        let stacked = MxArray::concatenate_many(singles.iter().collect(), Some(1)).unwrap();
        assert_eq!(
            max_abs_diff(&exact, &stacked),
            0.0,
            "tiled64_col_exact_rows must be 0-ULP"
        );

        // 5. Repack candidate exclusions: lm_head & shared experts stay row-major,
        //    real Qwen4 dense & PLE projections opt in.
        let q8_desc = |n: usize, k: usize| {
            super::super::Tensor::gguf_descriptor(vec![n, k], GgufTensorType::Q8_0)
        };
        assert!(super::super::residency::is_tiled64_repack_candidate(
            "blk.0.attn_q.weight",
            &q8_desc(2560, 2560),
        ));
        assert!(super::super::residency::is_tiled64_repack_candidate(
            "blk.1.ple_key.weight",
            &q8_desc(10240, 2560),
        ));
        assert!(!super::super::residency::is_tiled64_repack_candidate(
            "output.weight",
            &q8_desc(248320, 2560),
        ));
        assert!(!super::super::residency::is_tiled64_repack_candidate(
            "blk.0.ffn_gate_shexp.weight",
            &q8_desc(640, 2560),
        ));
        assert!(!super::super::residency::is_tiled64_repack_candidate(
            "blk.0.ffn_up_shexp.weight",
            &q8_desc(640, 2560),
        ));
        assert!(!super::super::residency::is_tiled64_repack_candidate(
            "blk.0.ffn_down_shexp.weight",
            &q8_desc(2560, 640),
        ));
    }
}
