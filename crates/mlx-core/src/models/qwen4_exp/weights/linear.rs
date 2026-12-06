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

/// Whether AOT `qwen4_q8_sym_nax_m16` (4-SG, 128 cols/TG, zero biases read,
/// zero K-loop threadgroup barriers) outperforms `dense_decode_rows` for a
/// symmetric Q8_0 projection such as `output.weight` (`M = 3..=16`, covering
/// `M = 4` for `B = 1` verify).
#[inline]
fn dense_sym_nax_worthwhile(n: i64, rows: i64) -> bool {
    (3..=16).contains(&rows) && n > 1024
}

impl Weight {
    pub(in crate::models::qwen4_exp) fn with_cached_qlinear(mut self) -> Self {
        let cache_on_metal = crate::accelerator::host_has_metal() && self.mode != "affine";
        if (crate::accelerator::host_has_cuda() || cache_on_metal)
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
    /// `bf16_matmul_few`'s row-exact contract (`K >= 256 && K % 16 == 0`).
    fn cuda_bf16_few_eligible(&self, x_dtype: DType, width: i64) -> Result<bool> {
        if self.scales.is_some() || x_dtype != DType::BFloat16 || width < 256 || width % 16 != 0 {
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
            && let Some(scales) = &self.scales
        {
            let shape = x.shape()?;
            let k = shape.last().copied().unwrap_or(0);
            let rows = if k > 0 { x.size()? as i64 / k } else { 0 };
            let n = self.values.shape_at(0)?;
            if self.q8_symmetric_128
                && dense_sym_nax_worthwhile(n, rows)
                && let Some(compact) = super::super::math::dense_sym_nax(self, x)?
            {
                return Ok(compact);
            }
            if let Some(biases) = &self.biases {
                if let Some(compact) =
                    crate::kernels::qwen4::metal::dense_decode(x, &self.values, scales, biases)?
                {
                    return Ok(compact);
                }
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
            if !crate::accelerator::cuda_ops_available()
                && crate::accelerator::active_backend()
                    == crate::accelerator::ActiveBackend::MetalGpu
                && crate::engine::persistence::compiled_forward_backend_available()
                && w.scales.is_none()
                && x.dtype()? == DType::BFloat16
                && width >= 64
                && width % 64 == 0
                && let Some(w_bf16) = w.bf16_matrix()?
            {
                // `small_dense_bf16` accumulates each output element independently
                // in FP32 and rounds to BF16 (0-ULP bit-exact with `M=1` GEMV),
                // cutting 32 serial `M=1` BF16 matmuls down to 2 dispatches (1 when
                // `count <= 16`).
                const METAL_BF16_STEP: i64 = 16;
                if count <= METAL_BF16_STEP {
                    if let Some(out) =
                        crate::kernels::qwen4::metal::small_dense_bf16(&window, w_bf16, false)?
                    {
                        #[cfg(test)]
                        dense_row_calls.set(dense_row_calls.get() + 1);
                        return out.reshape(&out_shape);
                    }
                } else {
                    let mut bf16_parts = Vec::with_capacity(
                        ((count + METAL_BF16_STEP - 1) / METAL_BF16_STEP) as usize,
                    );
                    for start in (0..count).step_by(METAL_BF16_STEP as usize) {
                        let rows =
                            window.slice_axis(1, start, (start + METAL_BF16_STEP).min(count))?;
                        match crate::kernels::qwen4::metal::small_dense_bf16(&rows, w_bf16, false)?
                        {
                            Some(out) => bf16_parts.push(out),
                            None if bf16_parts.is_empty() => break,
                            None => {
                                return Err(err(
                                    "Qwen4 Metal BF16 row kernel refused part of a vector window",
                                ));
                            }
                        }
                        #[cfg(test)]
                        dense_row_calls.set(dense_row_calls.get() + 1);
                    }
                    if !bf16_parts.is_empty() {
                        return MxArray::concatenate_many(bf16_parts.iter().collect(), Some(1))?
                            .reshape(&out_shape);
                    }
                }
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
                if count <= 2 {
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
            if w.q8_symmetric_128
                && dense_sym_nax_worthwhile(w.values.shape_at(0)?, count)
                && !crate::accelerator::cuda_ops_available()
                && let Some(out) = super::super::math::dense_sym_nax(w, x)?
            {
                return Ok(out);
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
            if !crate::accelerator::cuda_ops_available()
                && w.mode == "q6k@t64"
                && (2..=16).contains(&count)
                && x.dtype()? == DType::BFloat16
            {
                return w.linear(x);
            }
            // For multi-lane verify (`count >= 5`), or Metal AOT `small_dense_bf16`
            // (`count = 2..=16`, `K % 64 == 0`, BF16), batch unquantized small
            // projections (`hc_inject`, `ssm_alpha/beta`, `shared_gate`,
            // `indexer_wq/wk`) in one kernel/matmul instead of `count` serial slices;
            // keep non-64-aligned Metal fixtures (`tiny_inner`) and CUDA `count <= 4`
            // (`1L SPEC`, where cuBLAS GEMM for M=2..4 uses a different FP32
            // reduction order than M=1 GEMV on dense BF16 when
            // `width < 256 || width % 16 != 0`, whereas `w.scales.is_some()`
            // and dense BF16 with `width >= 256 && width % 16 == 0` use
            // row-exact `*_few_cuda`) row-exact.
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
                if count <= 2 {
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
            } else if bank.q8_symmetric_128
                && dense_sym_nax_worthwhile(bank.values.shape_at(0)?, count)
                && !crate::accelerator::cuda_ops_available()
                && let Some(output) = super::super::math::dense_sym_nax(bank, x)?
            {
                Some(output)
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
                && (!(first.ends_with(".indexer.q_proj.weight")
                    && second.ends_with(".indexer.k_proj.weight"))
                    || count <= 16)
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
        } else if (crate::accelerator::cuda_ops_available() && (2..=16).contains(&count) && {
            let x_dtype = x.dtype()?;
            let width = x.shape_at(x.ndim()?.saturating_sub(1))?;
            let eligible = |w: &Weight| -> Result<bool> {
                Ok(w.scales.is_some() || w.cuda_bf16_few_eligible(x_dtype, width)?)
            };
            match (self.banks.get(first), self.banks.get(second)) {
                (Some(a), Some(b)) => eligible(a)? && eligible(b)?,
                _ => false,
            }
        }) || (!crate::accelerator::cuda_ops_available()
            && first.ends_with(".indexer.q_proj.weight")
            && second.ends_with(".indexer.k_proj.weight")
            && (2..=16).contains(&count)
            && x.dtype()? == DType::BFloat16)
        {
            return self.linear_pair(x, first, second);
        }
        Ok((self.linear_rows(first, x)?, self.linear_rows(second, x)?))
    }

    /// 3-way fused Splash Tiled64 Q8_0 projection for QSA `attn_q` + `attn_k` +
    /// `attn_v` (`[N_q + N_k + N_v, H]`), returning `Ok(None)` when ineligible
    /// (e.g. CUDA or non-Tiled64 weights).
    pub(in crate::models::qwen4_exp) fn try_tiled64_triple(
        &mut self,
        x: &MxArray,
        first: &str,
        second: &str,
        third: &str,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        let count = x.shape_at(1)?;
        if !crate::accelerator::cuda_ops_available()
            && crate::engine::persistence::compiled_forward_backend_available()
            && x.dtype()? == DType::BFloat16
            && let Some(bank) = self.ensure_tiled64_triple_bank(first, second, third)?
        {
            let output = if count == 1 {
                Some(bank.linear(x)?)
            } else if count <= 2 {
                Some(bank.tiled64_col_exact_rows(x)?)
            } else if let Some(t64) = bank.tiled64_q8()? {
                crate::kernels::qwen4::metal::tiled64_q8_linear(
                    x,
                    t64.plane0,
                    t64.meta,
                    None,
                    crate::kernels::qwen4::metal::TILED64_EP_NONE,
                )?
            } else {
                None
            };
            if let Some(output) = output {
                let n0 = self.descriptor(first)?.rows()? as i64;
                let n1 = self.descriptor(second)?.rows()? as i64;
                let axis = output.ndim()? as usize - 1;
                let total = output.shape()?[axis];
                return Ok(Some((
                    output.slice_axis(axis, 0, n0)?,
                    output.slice_axis(axis, n0, n0 + n1)?,
                    output.slice_axis(axis, n0 + n1, total)?,
                )));
            }
        }
        Ok(None)
    }

    /// 3-way fused Splash Tiled64 Q8_0 projection for QSA `attn_q` + `attn_k` +
    /// `attn_v` (`[N_q + N_k + N_v, H]`), falling back cleanly to
    /// `linear_rows(first)` + `linear_pair_rows(second, third)` when ineligible.
    pub(in crate::models::qwen4_exp) fn linear_triple_rows(
        &mut self,
        x: &MxArray,
        first: &str,
        second: &str,
        third: &str,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        if let Some(out) = self.try_tiled64_triple(x, first, second, third)? {
            return Ok(out);
        }
        let q = self.linear_rows(first, x)?;
        let (k, v) = self.linear_pair_rows(x, second, third)?;
        Ok((q, k, v))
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

    /// Resident Tiled64 Q6_K `(values_u32, scales_i8, biases_f16)` bank for
    /// `name`, if eligible for fused `mlx_qwen4_lm_head_q6k_argmax`.
    pub(in crate::models::qwen4_exp) fn q6k_t64_bank(
        &self,
        name: &str,
    ) -> Result<Option<(&MxArray, &MxArray, &MxArray)>> {
        let Some(bank) = self.banks.get(name) else {
            return Ok(None);
        };
        if bank.mode != "q6k@t64"
            || bank.bits != 6
            || bank.group != 16
            || bank.values.dtype()? != DType::Uint32
        {
            return Ok(None);
        }
        let (Some(scales), Some(biases)) = (&bank.scales, &bank.biases) else {
            return Ok(None);
        };
        if scales.dtype()? != DType::Int8 || biases.dtype()? != DType::Float16 {
            return Ok(None);
        }
        Ok(Some((&bank.values, scales, biases)))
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
        assert!(!super::super::residency::is_tiled64_repack_candidate(
            "blk.0.ssm_beta_alpha.weight",
            &q8_desc(64, 2048),
        ));
        let q6k_desc = |n: usize, k: usize| {
            super::super::Tensor::gguf_descriptor(vec![n, k], GgufTensorType::Q6K)
        };
        assert_eq!(
            super::super::residency::is_q6k_t64_repack_candidate(
                "output.weight",
                &q6k_desc(248320, 2048),
            ),
            super::super::residency::tiled64_enabled()
        );
        assert!(!super::super::residency::is_q6k_t64_repack_candidate(
            "blk.0.attn_q.weight",
            &q6k_desc(2048, 2048),
        ));
    }

    #[test]
    fn q6k_t64_lm_head_argmax_and_slice_parity() {
        if !cfg!(target_os = "macos")
            || crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        use crate::models::quant_dispatch::kquant_tile_rows;
        use crate::utils::gguf_kquant::{KQuantFormat, KQuantScales, repack_kquant};

        let make_q6k_t64_bank = |v: usize, k: usize, blocks: &[u8]| -> Weight {
            let repacked = repack_kquant(KQuantFormat::Q6K, blocks, v, k).unwrap();
            let w_rm =
                MxArray::from_uint32(&repacked.weight, &[v as i64, (k / 32 * 6) as i64]).unwrap();
            let s_rm = match repacked.scales {
                KQuantScales::Signed(vals) => {
                    MxArray::from_int8(&vals, &[v as i64, (k / 16) as i64]).unwrap()
                }
                _ => panic!("expected signed i8 scales for Q6K"),
            };
            let b_rm =
                MxArray::from_float16(&repacked.biases, &[v as i64, (k / 256) as i64]).unwrap();
            Weight {
                values: kquant_tile_rows(&w_rm, 6).unwrap(),
                dense_bf16: None,
                scales: Some(kquant_tile_rows(&s_rm, 16).unwrap()),
                biases: Some(kquant_tile_rows(&b_rm, 1).unwrap()),
                group: 16,
                bits: 6,
                mode: "q6k@t64".into(),
                q8_symmetric_128: false,
                qlinear: None,
            }
            .with_cached_qlinear()
        };

        // Build deterministic Q6_K raw GGUF bytes (210 B per 256 values) with finite small f16 d.
        let build_q6k_blocks = |v: usize, k: usize, seed: u64| -> Vec<u8> {
            let n_sb = (v * k) / 256;
            let mut out = vec![0u8; n_sb * 210];
            let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
            for sb in 0..n_sb {
                let dst = &mut out[sb * 210..(sb + 1) * 210];
                for byte in &mut dst[..208] {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    *byte = (st >> 24) as u8;
                }
                // Constrain int8 sub-scales (bytes 192..208) to [-8, 8] to keep dots well-conditioned.
                for byte in &mut dst[192..208] {
                    let s = ((*byte as i32) % 17) - 8;
                    *byte = (s as i8) as u8;
                }
                // Finite small positive float16 d in [1/128, 1/32] (~0x2400..0x2C00).
                let d_bits: u16 = 0x2400u16 + ((sb as u16 * 13) & 0x03FFu16);
                dst[208] = (d_bits & 0xFF) as u8;
                dst[209] = (d_bits >> 8) as u8;
            }
            out
        };

        // 1. Parity across M = 1, 3 (SIMD) and M = 8, 16 (NAX on Apple10+ / SIMD fallback)
        //    for both K = 256 (1 SB) and K = 512 (2 SBs), V = 256 (4 tiles), round_bf16 = true/false.
        for (v, k) in [(256usize, 256usize), (256usize, 512usize)] {
            let blocks = build_q6k_blocks(v, k, (v as u64) * 31 + k as u64);
            let bank = make_q6k_t64_bank(v, k, &blocks);
            assert!(
                bank.qlinear().is_some(),
                "Metal must cache qlinear for q6k@t64 bank"
            );

            // Verify aligned & unaligned slice_rows + dense() parity against row-major Q6K.
            let repacked = repack_kquant(KQuantFormat::Q6K, &blocks, v, k).unwrap();
            let s_rm = match repacked.scales {
                KQuantScales::Signed(vals) => {
                    MxArray::from_int8(&vals, &[v as i64, (k / 16) as i64]).unwrap()
                }
                _ => unreachable!(),
            };
            let rm_bank = Weight {
                values: MxArray::from_uint32(&repacked.weight, &[v as i64, (k / 32 * 6) as i64])
                    .unwrap(),
                dense_bf16: None,
                scales: Some(s_rm),
                biases: Some(
                    MxArray::from_float16(&repacked.biases, &[v as i64, (k / 256) as i64]).unwrap(),
                ),
                group: 16,
                bits: 6,
                mode: "q6k".into(),
                q8_symmetric_128: false,
                qlinear: None,
            };
            let rm_dense = rm_bank.dense().unwrap();
            let row13 = bank.slice_rows(13, 1).unwrap().dense().unwrap();
            let want13 = rm_dense.slice_axis(0, 13, 14).unwrap();
            assert_eq!(
                &*row13.to_float32().unwrap(),
                &*want13.to_float32().unwrap(),
                "q6k@t64 unaligned slice_rows must match row-major dense bit-for-bit"
            );
            let aligned_tile = bank.slice_rows(64, 64).unwrap();
            assert_eq!(aligned_tile.mode, "q6k@t64");
            let tile_row = aligned_tile.slice_rows(5, 1).unwrap().dense().unwrap();
            let want69 = rm_dense.slice_axis(0, 69, 70).unwrap();
            assert_eq!(
                &*tile_row.to_float32().unwrap(),
                &*want69.to_float32().unwrap(),
                "q6k@t64 aligned tile slice must preserve rows"
            );

            let (w_u32, scales_i8, biases_f16) = (
                &bank.values,
                bank.scales.as_ref().unwrap(),
                bank.biases.as_ref().unwrap(),
            );

            for &m in &[1usize, 3, 8, 16] {
                let x_vals: Vec<f32> = (0..(m * k))
                    .map(|idx| (((idx * 29 + m * 7) % 101) as f32 - 50.0) * 0.03)
                    .collect();
                let x = MxArray::from_float32(&x_vals, &[1, m as i64, k as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let x_f32 = x.astype(DType::Float32).unwrap();
                let ref_logits_f32 = rm_bank
                    .linear(&x_f32)
                    .unwrap()
                    .reshape(&[m as i64, v as i64])
                    .unwrap();
                let ref_logits_bf16 = bank
                    .linear(&x)
                    .unwrap()
                    .reshape(&[m as i64, v as i64])
                    .unwrap();

                let ref_f32_vals = ref_logits_f32.to_float32().unwrap();
                let ref_bf16_vals = ref_logits_bf16
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();

                for round_bf16 in [false, true] {
                    let got = super::super::super::decoder::lm_head_q6k_argmax(
                        &x, w_u32, scales_i8, biases_f16, round_bf16,
                    )
                    .unwrap()
                    .expect("Metal q6k@t64 lm_head argmax must be available");
                    let (want, ref_vals) = if round_bf16 {
                        (
                            ref_logits_bf16.argmax(-1, Some(false)).unwrap(),
                            &ref_bf16_vals,
                        )
                    } else {
                        (
                            ref_logits_f32.argmax(-1, Some(false)).unwrap(),
                            &ref_f32_vals,
                        )
                    };
                    let got_ids = got.to_int32().unwrap();
                    let want_ids = want.to_int32().unwrap();
                    for r in 0..m {
                        let g = got_ids[r] as usize;
                        let w = want_ids[r] as usize;
                        if g != w {
                            let gap = (ref_vals[r * v + w] - ref_vals[r * v + g]).abs();
                            assert!(
                                gap <= 2e-3,
                                "q6k@t64 argmax mismatch: V={v} K={k} M={m} r={r} round_bf16={round_bf16} got={g} want={w} gap={gap}"
                            );
                        }
                    }
                }
            }

            // Well-separated per-row targets: must match exact argmax IDs on BOTH SIMD and NAX!
            let rm_dense_f32 = rm_dense
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            for &m in &[1usize, 3, 8, 16] {
                let mut x_vals = vec![0.0f32; m * k];
                let mut expected_ids = Vec::with_capacity(m);
                for r in 0..m {
                    let target = (r * 19 + 7) % v;
                    expected_ids.push(target as i32);
                    for j in 0..k {
                        x_vals[r * k + j] = rm_dense_f32[target * k + j];
                    }
                }
                let x = MxArray::from_float32(&x_vals, &[1, m as i64, k as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                for round_bf16 in [false, true] {
                    let got = super::super::super::decoder::lm_head_q6k_argmax(
                        &x, w_u32, scales_i8, biases_f16, round_bf16,
                    )
                    .unwrap()
                    .unwrap()
                    .to_int32()
                    .unwrap();
                    assert_eq!(
                        &*got, &expected_ids,
                        "exact-target q6k@t64 argmax mismatch: V={v} K={k} M={m} round_bf16={round_bf16}"
                    );
                }
            }
        }

        // 2. Lowest-index tie-breaking across same half-tile (row 3 vs 29),
        //    across SG 0 vs SG 1 (row 3 vs 42), and across tiles (row 3 vs 70).
        {
            let (v, k) = (128usize, 256usize);
            let mut blocks = vec![0u8; v * 210];
            // Make a single positive unit block (all codes = 63, all scales = +1, d = 1.0f16 = 0x3C00).
            let mut pos_block = [0u8; 210];
            pos_block[..128].fill(0xFF);
            pos_block[128..192].fill(0xFF);
            pos_block[192..208].fill(1u8);
            pos_block[208] = 0x00;
            pos_block[209] = 0x3C;
            for &row in &[3usize, 29, 42, 70] {
                blocks[row * 210..(row + 1) * 210].copy_from_slice(&pos_block);
            }
            let bank = make_q6k_t64_bank(v, k, &blocks);
            for &m in &[1usize, 8] {
                let x = MxArray::ones(&[1, m as i64, k as i64], Some(DType::BFloat16)).unwrap();
                for round_bf16 in [false, true] {
                    let ids = super::super::super::decoder::lm_head_q6k_argmax(
                        &x,
                        &bank.values,
                        bank.scales.as_ref().unwrap(),
                        bank.biases.as_ref().unwrap(),
                        round_bf16,
                    )
                    .unwrap()
                    .unwrap()
                    .to_int32()
                    .unwrap();
                    assert_eq!(
                        &*ids,
                        &vec![3i32; m],
                        "tie-break must pick lowest index 3 (M={m}, round_bf16={round_bf16})"
                    );
                }
            }
        }
    }

    #[test]
    fn occupancy_c4_hc_down_and_col16_tiled64_parity() {
        if !cfg!(target_os = "macos")
            || crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || !super::super::residency::tiled64_enabled()
        {
            return;
        }
        let max_abs_diff = |a: &MxArray, b: &MxArray| -> f32 {
            let av = a.astype(DType::Float32).unwrap().to_float32().unwrap();
            let bv = b.astype(DType::Float32).unwrap().to_float32().unwrap();
            assert_eq!(av.len(), bv.len());
            av.iter()
                .zip(bv.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let make_rm_q8 = |n: i64, k: i64, seed: u32| -> Weight {
            let w_vals: Vec<u32> = (0..(n * (k / 4)) as usize)
                .map(|idx| {
                    let mut x = (idx as u32).wrapping_mul(0x9E37_79B1).wrapping_add(seed);
                    x ^= x >> 16;
                    x.wrapping_mul(0x045D_9F3B)
                })
                .collect();
            let s_vals: Vec<f32> = (0..(n * (k / 32)) as usize)
                .map(|idx| 0.005 + (((idx as u32).wrapping_add(seed) % 13) as f32) * 0.002)
                .collect();
            let w = MxArray::from_uint32(&w_vals, &[n, k / 4]).unwrap();
            let s = MxArray::from_float32(&s_vals, &[n, k / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let b = s.mul_scalar(-128.0).unwrap();
            Weight {
                values: w,
                dense_bf16: None,
                scales: Some(s),
                biases: Some(b),
                group: 32,
                bits: 8,
                mode: "affine".into(),
                q8_symmetric_128: true,
                qlinear: None,
            }
        };

        // 1. `qwen4_hc_down_inject_tiled64_c4` (`N_down = 256` -> 256/8 + 4 = 36 < 40 -> 68 TGs,
        //    and `N_inj = 0` -> 64 TGs) across M = 1, 2, 3, 4, 5!
        let (n_down, k_hc, n_inj) = (256i64, 512i64, 4i64);
        let rm_down = make_rm_q8(n_down, k_hc, 77);
        let t64_down = rm_down.clone().try_into_tiled64().unwrap();
        let t64 = t64_down.tiled64_q8().unwrap().unwrap();
        let down_f32_t = rm_down
            .dense()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .transpose(None)
            .unwrap();
        let inj_vals: Vec<f32> = (0..(n_inj * k_hc) as usize)
            .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.02)
            .collect();
        let w_inj = MxArray::from_float32(&inj_vals, &[n_inj, k_hc])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let inj_f32_t = w_inj
            .astype(DType::Float32)
            .unwrap()
            .transpose(None)
            .unwrap();

        for &m in &[1i64, 2, 3, 4, 5] {
            let x_vals: Vec<f32> = (0..(m * k_hc) as usize)
                .map(|i| (((i * 19 + 3) % 71) as f32 - 35.0) * 0.025)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, m, k_hc])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let x_f32 = x.astype(DType::Float32).unwrap();

            // Reference: exact BF16-rounded `silu(bfloat(x @ W^T) * 0.25)` and `2 * sigmoid(bfloat(x @ W_inj^T) * 0.25)`,
            // plus direct comparison against `tiled64_q8_linear(..., TILED64_EP_SILU_DIV4)`.
            let ref_down_lin = x_f32
                .matmul(&down_f32_t)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
                .mul_scalar(0.25)
                .unwrap();
            let ref_down = crate::nn::Activations::silu(&ref_down_lin).unwrap();
            let ref_t64_down = crate::kernels::qwen4::metal::tiled64_q8_linear(
                &x,
                t64.plane0,
                t64.meta,
                None,
                crate::kernels::qwen4::metal::TILED64_EP_SILU_DIV4,
            )
            .unwrap()
            .unwrap();
            let ref_inj_lin = x_f32
                .matmul(&inj_f32_t)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
                .mul_scalar(0.25)
                .unwrap();
            let ref_inj = crate::nn::Activations::sigmoid(&ref_inj_lin)
                .unwrap()
                .mul_scalar(2.0)
                .unwrap();

            // With inject (`N_inj = 4`, 68 TGs)
            let (got_down, got_inj) = crate::kernels::qwen4::metal::hc_down_inject_fused(
                &x,
                t64.plane0,
                t64.meta,
                None,
                true,
                Some(&w_inj),
                0.25,
            )
            .unwrap()
            .expect("tiled64 c4 hc_down_inject_fused must dispatch");
            assert!(
                max_abs_diff(&got_down, &ref_down) <= 0.0625,
                "c4 hc_down mismatch vs ref at M={m}: {}",
                max_abs_diff(&got_down, &ref_down)
            );
            assert!(
                max_abs_diff(&got_down, &ref_t64_down) <= 0.0625,
                "c4 hc_down mismatch vs tiled64_q8_linear at M={m}: {}",
                max_abs_diff(&got_down, &ref_t64_down)
            );
            assert!(
                max_abs_diff(&got_inj.unwrap(), &ref_inj) <= 0.03,
                "c4 hc_inject mismatch at M={m}"
            );

            // Without inject (`N_inj = 0`, 64 TGs)
            let (got_down_only, got_none) = crate::kernels::qwen4::metal::hc_down_inject_fused(
                &x, t64.plane0, t64.meta, None, true, None, 0.25,
            )
            .unwrap()
            .expect("tiled64 c4 hc_down-only must dispatch");
            assert!(got_none.is_none());
            assert_eq!(
                max_abs_diff(&got_down, &got_down_only),
                0.0,
                "c4 hc_down must be identical with/without inject"
            );
        }

        // 2. `col_m1_16_*` (`N = 2048, K = 256`, splits == 1 -> 128 TGs) vs `col_m2_*` (32 cols/TG)
        //    must be 0-ULP bit-exact identical on row 0 across all epilogues!
        let (n16, k16) = (2048i64, 256i64);
        let t64_w = make_rm_q8(n16, k16, 123).try_into_tiled64().unwrap();
        let t64_p = t64_w.tiled64_q8().unwrap().unwrap();
        let x2_vals: Vec<f32> = (0..(2 * k16) as usize)
            .map(|i| (((i * 23 + 11) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let x2 = MxArray::from_float32(&x2_vals, &[1, 2, k16])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let x1 = x2.slice_axis(1, 0, 1).unwrap();
        let aux2_vals: Vec<f32> = (0..(2 * n16) as usize)
            .map(|i| (((i * 17 + 5) % 61) as f32 - 30.0) * 0.03)
            .collect();
        let aux2 = MxArray::from_float32(&aux2_vals, &[1, 2, n16])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let aux1 = aux2.slice_axis(1, 0, 1).unwrap();

        for (ep, use_aux) in [
            (crate::kernels::qwen4::metal::TILED64_EP_NONE, false),
            (crate::kernels::qwen4::metal::TILED64_EP_SILU_DIV4, false),
            (crate::kernels::qwen4::metal::TILED64_EP_SWIGLU, true),
            (crate::kernels::qwen4::metal::TILED64_EP_HCMIX, true),
        ] {
            let y1 = crate::kernels::qwen4::metal::tiled64_q8_linear(
                &x1,
                t64_p.plane0,
                t64_p.meta,
                use_aux.then_some(&aux1),
                ep,
            )
            .unwrap()
            .unwrap();
            let y2 = crate::kernels::qwen4::metal::tiled64_q8_linear(
                &x2,
                t64_p.plane0,
                t64_p.meta,
                use_aux.then_some(&aux2),
                ep,
            )
            .unwrap()
            .unwrap();
            let y2_row0 = y2.slice_axis(1, 0, 1).unwrap();
            assert_eq!(
                max_abs_diff(&y1, &y2_row0),
                0.0,
                "col_m1_16 ep={ep} must be 0-ULP bit-exact with col_m2"
            );
        }
    }

    #[test]
    fn ssm_beta_alpha_bf16_paired_qkv_indexer_and_draft_rope_parity() {
        if !cfg!(target_os = "macos")
            || crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        use crate::utils::gguf::GgufTensorType;
        use std::path::Path;

        let max_abs_diff = |a: &MxArray, b: &MxArray| -> f32 {
            let av = a.astype(DType::Float32).unwrap().to_float32().unwrap();
            let bv = b.astype(DType::Float32).unwrap().to_float32().unwrap();
            assert_eq!(av.len(), bv.len());
            av.iter()
                .zip(bv.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        // 1. `ssm_beta_alpha` BF16 `small_dense_bf16(..., out_f32=true)`: beta first, alpha second.
        let (hv, k_ba) = (32i64, 256i64);
        let w_ba = MxArray::from_float32(
            &(0..(2 * hv * k_ba) as usize)
                .map(|i| (((i * 11 + 3) % 73) as f32 - 36.0) * 0.02)
                .collect::<Vec<_>>(),
            &[2 * hv, k_ba],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let w_b_ref = w_ba
            .slice_axis(0, 0, hv)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .transpose(None)
            .unwrap();
        let w_a_ref = w_ba
            .slice_axis(0, hv, 2 * hv)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .transpose(None)
            .unwrap();
        for &rows in &[1i64, 4, 16] {
            let x = MxArray::from_float32(
                &(0..(rows * k_ba) as usize)
                    .map(|i| (((i * 19 + 7) % 67) as f32 - 33.0) * 0.03)
                    .collect::<Vec<_>>(),
                &[1, rows, k_ba],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let ba = crate::kernels::qwen4::metal::small_dense_bf16(&x, &w_ba, true)
                .unwrap()
                .expect("small_dense_bf16 out_f32=true must dispatch");
            assert_eq!(ba.dtype().unwrap(), DType::Float32);
            let got_b = ba.slice_axis(2, 0, hv).unwrap();
            let got_a = ba.slice_axis(2, hv, 2 * hv).unwrap();
            let x_f32 = x.astype(DType::Float32).unwrap();
            let want_b = x_f32.matmul(&w_b_ref).unwrap();
            let want_a = x_f32.matmul(&w_a_ref).unwrap();
            assert!(
                max_abs_diff(&got_b, &want_b) <= 1e-3,
                "beta slice mismatch rows={rows}"
            );
            assert!(
                max_abs_diff(&got_a, &want_a) <= 1e-3,
                "alpha slice mismatch rows={rows}"
            );
        }

        // 2. Paired 3-way Tiled64 `attn_qkv` + paired BF16 `indexer.{q,k}_proj` + generalized `wide_shared`.
        let mut store = Store::open_metadata(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp"),
            None,
        )
        .unwrap();
        let make_t64 = |n: i64, k: i64, seed: u32| -> Arc<Weight> {
            let w_vals: Vec<u32> = (0..(n * (k / 4)) as usize)
                .map(|idx| (idx as u32).wrapping_mul(0x9E37_79B1).wrapping_add(seed))
                .collect();
            let s_vals: Vec<f32> = (0..(n * (k / 32)) as usize)
                .map(|idx| 0.004 + (((idx as u32).wrapping_add(seed) % 11) as f32) * 0.002)
                .collect();
            let s = MxArray::from_float32(&s_vals, &[n, k / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let b = s.mul_scalar(-128.0).unwrap();
            Arc::new(
                Weight {
                    values: MxArray::from_uint32(&w_vals, &[n, k / 4]).unwrap(),
                    dense_bf16: None,
                    scales: Some(s),
                    biases: Some(b),
                    group: 32,
                    bits: 8,
                    mode: "affine".into(),
                    q8_symmetric_128: true,
                    qlinear: None,
                }
                .try_into_tiled64()
                .unwrap(),
            )
        };
        let k_dim = 256i64;
        let q_bank = make_t64(256, k_dim, 11);
        let k_bank = make_t64(64, k_dim, 29);
        let v_bank = make_t64(64, k_dim, 47);
        for (name, n, bank) in [
            ("blk.0.attn_q.weight", 256usize, &q_bank),
            ("blk.0.attn_k.weight", 64usize, &k_bank),
            ("blk.0.attn_v.weight", 64usize, &v_bank),
        ] {
            store.tensors.insert(
                name.into(),
                super::super::Tensor::gguf_descriptor(
                    vec![n, k_dim as usize],
                    GgufTensorType::Q8_0,
                ),
            );
            store.banks.insert(name.into(), bank.clone());
        }
        for &rows in &[1i64, 2, 3, 8] {
            let x = MxArray::from_float32(
                &(0..(rows * k_dim) as usize)
                    .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.02)
                    .collect::<Vec<_>>(),
                &[1, rows, k_dim],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let (gq, gk, gv) = store
                .linear_triple_rows(
                    &x,
                    "blk.0.attn_q.weight",
                    "blk.0.attn_k.weight",
                    "blk.0.attn_v.weight",
                )
                .unwrap();
            let (wq, wk, wv) = if rows <= 2 {
                (
                    q_bank.tiled64_col_exact_rows(&x).unwrap(),
                    k_bank.tiled64_col_exact_rows(&x).unwrap(),
                    v_bank.tiled64_col_exact_rows(&x).unwrap(),
                )
            } else {
                (
                    q_bank.linear(&x).unwrap(),
                    k_bank.linear(&x).unwrap(),
                    v_bank.linear(&x).unwrap(),
                )
            };
            let tol = if rows <= 2 { 0.0 } else { 0.05 };
            assert!(
                max_abs_diff(&gq, &wq) <= tol,
                "triple Q mismatch rows={rows}"
            );
            assert!(
                max_abs_diff(&gk, &wk) <= tol,
                "triple K mismatch rows={rows}"
            );
            assert!(
                max_abs_diff(&gv, &wv) <= tol,
                "triple V mismatch rows={rows}"
            );
        }
        assert!(
            store.paired_banks.contains_key(&(
                "blk.0.attn_q.weight".to_owned(),
                "blk.0.attn_k.weight+blk.0.attn_v.weight".to_owned(),
            )),
            "3-way Tiled64 QKV bank must be cached in paired_banks"
        );

        // Paired dense BF16 `indexer.q_proj` + `indexer.k_proj`
        let make_bf16 = |n: i64, k: i64, seed: usize| -> Arc<Weight> {
            let vals = MxArray::from_float32(
                &(0..(n * k) as usize)
                    .map(|i| (((i * 13 + seed) % 79) as f32 - 39.0) * 0.02)
                    .collect::<Vec<_>>(),
                &[n, k],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            Arc::new(Weight {
                values: vals,
                dense_bf16: None,
                scales: None,
                biases: None,
                group: 0,
                bits: 0,
                mode: String::new(),
                q8_symmetric_128: false,
                qlinear: None,
            })
        };
        let iq_bank = make_bf16(512, k_dim, 5);
        let ik_bank = make_bf16(128, k_dim, 37);
        for (name, n, bank) in [
            ("blk.0.indexer.q_proj.weight", 512usize, &iq_bank),
            ("blk.0.indexer.k_proj.weight", 128usize, &ik_bank),
        ] {
            store.tensors.insert(
                name.into(),
                super::super::Tensor::gguf_descriptor(
                    vec![n, k_dim as usize],
                    GgufTensorType::BF16,
                ),
            );
            store.banks.insert(name.into(), bank.clone());
        }
        for &rows in &[1i64, 4, 16] {
            let x = MxArray::from_float32(
                &(0..(rows * k_dim) as usize)
                    .map(|i| (((i * 23 + 1) % 83) as f32 - 41.0) * 0.025)
                    .collect::<Vec<_>>(),
                &[1, rows, k_dim],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let (giq, gik) = store
                .linear_pair_rows(
                    &x,
                    "blk.0.indexer.q_proj.weight",
                    "blk.0.indexer.k_proj.weight",
                )
                .unwrap();
            let wiq = iq_bank.linear(&x).unwrap();
            let wik = ik_bank.linear(&x).unwrap();
            assert!(
                max_abs_diff(&giq, &wiq) <= 0.02,
                "indexer Q mismatch rows={rows}"
            );
            assert!(
                max_abs_diff(&gik, &wik) <= 0.02,
                "indexer K mismatch rows={rows}"
            );
        }
        assert!(
            store.paired_banks.contains_key(&(
                "blk.0.indexer.q_proj.weight".to_owned(),
                "blk.0.indexer.k_proj.weight".to_owned(),
            )),
            "paired indexer Q+K BF16 bank must be cached"
        );

        // Generalized `wide_shared` (`H = 2048, I = 512`, `rows = 512`)
        {
            let (n_sh, k_sh) = (512i64, 2048i64);
            let make_affine_q8 = |seed: u32| -> Arc<Weight> {
                let s = MxArray::from_float32(
                    &(0..(n_sh * k_sh / 32) as usize)
                        .map(|i| (((i as u32 + seed) % 19) as f32 + 1.0) / 4096.0)
                        .collect::<Vec<_>>(),
                    &[n_sh, k_sh / 32],
                )
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
                Arc::new(Weight {
                    values: MxArray::from_uint32(
                        &(0..(n_sh * k_sh / 4) as usize)
                            .map(|i| (i as u32).wrapping_mul(2654435761).wrapping_add(seed))
                            .collect::<Vec<_>>(),
                        &[n_sh, k_sh / 4],
                    )
                    .unwrap(),
                    dense_bf16: None,
                    biases: Some(s.mul_scalar(-128.0).unwrap()),
                    scales: Some(s),
                    group: 32,
                    bits: 8,
                    mode: "affine".into(),
                    q8_symmetric_128: true,
                    qlinear: None,
                })
            };
            let g_sh = make_affine_q8(17);
            let u_sh = make_affine_q8(91);
            for (name, bank) in [
                ("blk.0.ffn_gate_shexp.weight", &g_sh),
                ("blk.0.ffn_up_shexp.weight", &u_sh),
            ] {
                store.tensors.insert(
                    name.into(),
                    super::super::Tensor::gguf_descriptor(
                        vec![n_sh as usize, k_sh as usize],
                        GgufTensorType::Q8_0,
                    ),
                );
                store.banks.insert(name.into(), bank.clone());
            }
            let x512 = MxArray::from_float32(
                &(0..(512 * k_sh) as usize)
                    .map(|i| (((i * 17) % 251) as f32 - 125.0) / 128.0)
                    .collect::<Vec<_>>(),
                &[1, 512, k_sh],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let (got_g, got_u) = store
                .linear_pair(
                    &x512,
                    "blk.0.ffn_gate_shexp.weight",
                    "blk.0.ffn_up_shexp.weight",
                )
                .unwrap();
            let want_g = g_sh.linear(&x512).unwrap();
            let want_u = u_sh.linear(&x512).unwrap();
            assert_eq!(
                max_abs_diff(&got_g, &want_g),
                0.0,
                "wide_shared 2048/512 gate mismatch"
            );
            assert_eq!(
                max_abs_diff(&got_u, &want_u),
                0.0,
                "wide_shared 2048/512 up mismatch"
            );
            if super::super::super::tf32_enabled()
                && unsafe { mlx_sys::mlx_metal_is_nax_available() }
            {
                assert!(
                    store.paired_banks.contains_key(&(
                        "blk.0.ffn_gate_shexp.weight".to_owned(),
                        "blk.0.ffn_up_shexp.weight".to_owned(),
                    )),
                    "generalized wide_shared must pair H=2048, I=512 on NAX"
                );
            }
        }

        // 3. Vectorized `extend_draft_history` RoPE parity against per-block `math::rope` loop.
        let (num_blocks, id, dims, theta) = (12usize, 128i64, 64usize, 1_000_000.0f64);
        let (position, tail, ratio) = (50usize, 2usize, 4usize);
        let means = MxArray::from_float32(
            &(0..(num_blocks as i64 * id) as usize)
                .map(|i| (((i * 31 + 7) % 113) as f32 - 56.0) * 0.02)
                .collect::<Vec<_>>(),
            &[num_blocks as i64, id],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let ref_keys: Vec<MxArray> = (0..num_blocks)
            .map(|block| {
                super::super::super::math::rope(
                    &means.slice_axis(0, block as i64, block as i64 + 1).unwrap(),
                    position - tail + block * ratio,
                    dims,
                    theta,
                    None,
                )
                .unwrap()
            })
            .collect();
        let ref_cat = MxArray::concatenate_many(ref_keys.iter().collect(), Some(0)).unwrap();
        let mut rotary = super::super::super::math::RotaryWindowCache::default();
        let positions: Vec<[i64; 3]> = (0..num_blocks)
            .map(|block| [(position - tail + block * ratio) as i64; 3])
            .collect();
        let vec_keys = rotary
            .apply(
                &means.reshape(&[1, 1, num_blocks as i64, id]).unwrap(),
                positions,
                dims,
                theta,
                [0; 3],
                true,
                None,
            )
            .unwrap()
            .reshape(&[num_blocks as i64, id])
            .unwrap();
        assert_eq!(
            max_abs_diff(&vec_keys, &ref_cat),
            0.0,
            "vectorized draft history RoPE must be 0-ULP bit-exact with per-block loop"
        );
    }

    #[test]
    fn linear_ple_window_bf16_small_dense_zero_ulp_parity() {
        if !cfg!(target_os = "macos")
            || crate::accelerator::cuda_ops_available()
            || crate::accelerator::active_backend() != crate::accelerator::ActiveBackend::MetalGpu
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        use crate::utils::gguf::GgufTensorType;
        use std::path::Path;

        let mut store = Store::open_metadata(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp"),
            None,
        )
        .unwrap();

        for (name, out_dim, in_dim) in [
            ("blk.1.ple_key.weight", 512usize, 128usize),
            ("blk.1.ple_value.weight", 2048usize, 256usize),
        ] {
            let w_vals: Vec<f32> = (0..(out_dim * in_dim))
                .map(|i| (((i * 17 + 11) % 97) as f32 - 48.0) * 0.015)
                .collect();
            let w_arr = MxArray::from_float32(&w_vals, &[out_dim as i64, in_dim as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let bank = Arc::new(Weight {
                values: w_arr,
                dense_bf16: None,
                scales: None,
                biases: None,
                group: 0,
                bits: 0,
                mode: String::new(),
                q8_symmetric_128: false,
                qlinear: None,
            });
            store.tensors.insert(
                name.into(),
                super::super::Tensor::gguf_descriptor(vec![out_dim, in_dim], GgufTensorType::BF16),
            );
            store.banks.insert(name.into(), bank.clone());

            for &(count, expected_dispatches) in
                &[(1i64, 0u64), (4, 1), (8, 1), (16, 1), (17, 2), (32, 2)]
            {
                let x_vals: Vec<f32> = (0..(count as usize * in_dim))
                    .map(|i| (((i * 29 + 5) % 83) as f32 - 41.0) * 0.02)
                    .collect();
                let x = MxArray::from_float32(&x_vals, &[1, count, in_dim as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

                store.vector_windows.clear();
                let got = store.linear_ple_window(name, &x).unwrap();
                assert_eq!(
                    store.vector_windows,
                    vec![(count, expected_dispatches)],
                    "{name} count={count}: unexpected Metal BF16 small_dense_bf16 dispatch count"
                );

                // Reference: serial M=1 `Weight::linear` per row.
                let ref_parts: Vec<MxArray> = (0..count)
                    .map(|r| {
                        let row = x.slice_axis(1, r, r + 1).unwrap();
                        bank.linear(&row).unwrap()
                    })
                    .collect();
                let want = if ref_parts.len() == 1 {
                    ref_parts.into_iter().next().unwrap()
                } else {
                    MxArray::concatenate_many(ref_parts.iter().collect(), Some(1)).unwrap()
                };

                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_eq!(got.shape().unwrap().as_ref(), &[1, count, out_dim as i64]);
                assert_eq!(
                    got.to_uint16_native().unwrap(),
                    want.to_uint16_native().unwrap(),
                    "{name} count={count}: linear_ple_window BF16 must be 0-ULP bit-exact with M=1 w.linear"
                );
            }
        }
    }
}
