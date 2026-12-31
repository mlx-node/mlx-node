//! Shared binary array codec (`Sink`, `Span`, `Writer`, `Reader`) and
//! `HybridDraft` segment sidecar framing for prefix-disk families (`qwen4_exp`,
//! `hy_v4_flash`).
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use mlx_paged_attn::{ColdCacheFingerprint, ColdCacheKey, ColdGroup, ColdSidecarLayout};
use napi::Result;

use crate::array::{DType, MxArray};

pub(crate) const DTYPE_BF16: u8 = 1;
pub const DTYPE_F16: u8 = 2;
pub const DTYPE_F32: u8 = 3;
pub(crate) const DTYPE_I8: u8 = 4;

fn dtype_code(dtype: DType, allow_bf16: bool) -> Option<u8> {
    match dtype {
        DType::BFloat16 if allow_bf16 => Some(DTYPE_BF16),
        DType::Float16 => Some(DTYPE_F16),
        DType::Float32 => Some(DTYPE_F32),
        DType::Int8 => Some(DTYPE_I8),
        _ => None,
    }
}

fn element_bytes(code: u8, allow_bf16: bool) -> Option<usize> {
    match code {
        DTYPE_BF16 if allow_bf16 => Some(2),
        DTYPE_F16 => Some(2),
        DTYPE_F32 => Some(4),
        DTYPE_I8 => Some(1),
        _ => None,
    }
}

/// Where an encoding goes: a growing buffer, or one fixed span that takes
/// nothing past its end.
pub trait Sink {
    fn put(&mut self, bytes: &[u8]);
    fn reserve(&mut self, _bytes: usize) {}

    /// Attempts to write `len` bytes directly into contiguous destination
    /// memory via `fill`.
    ///
    /// - `Ok(true)`: all `len` bytes were committed to the sink (or a fixed
    ///   [`Span`] recorded overflow without needing a copy).
    /// - `Ok(false)`: this sink cannot provide a contiguous buffer (or `fill`
    ///   returned `Ok(false)`), leaving the sink unchanged so the caller may
    ///   fall back to [`Self::put`].
    /// - `Err(e)`: `fill` failed; the sink remains unchanged.
    ///
    /// # Safety
    ///
    /// Implementations guarantee that `dst` passed to `fill` is valid for
    /// exclusive writes of `len` contiguous bytes (possibly uninitialized for
    /// [`Vec<u8>`], initialized for [`Span`]).
    ///
    /// The caller MUST guarantee that:
    /// - Whenever `fill` returns `Ok(true)`, it writes initialized bytes to
    ///   every byte in `dst..dst.add(len)`.
    /// - `fill` NEVER writes uninitialized bytes into `dst` (even when
    ///   returning `Ok(false)` or `Err(_)`).
    unsafe fn try_put_direct<F>(&mut self, _len: usize, _fill: F) -> Result<bool>
    where
        F: FnOnce(*mut u8, usize) -> Result<bool>,
    {
        Ok(false)
    }
}

impl Sink for Vec<u8> {
    fn put(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }

    fn reserve(&mut self, bytes: usize) {
        self.reserve_exact(bytes);
    }

    unsafe fn try_put_direct<F>(&mut self, len: usize, fill: F) -> Result<bool>
    where
        F: FnOnce(*mut u8, usize) -> Result<bool>,
    {
        let start = self.len();
        let Some(end) = start.checked_add(len) else {
            return Ok(false);
        };
        if self.try_reserve_exact(len).is_err() {
            return Ok(false);
        }
        let dst = self.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        match fill(dst, len) {
            Ok(true) => {
                // SAFETY: By `Sink::try_put_direct`'s safety contract, returning
                // `Ok(true)` guarantees `fill` wrote initialized bytes to every
                // byte in `dst..dst.add(len)`, and `try_reserve_exact(len)`
                // guaranteed `self.capacity() >= end`.
                unsafe {
                    self.set_len(end);
                }
                Ok(true)
            }
            Ok(false) => Ok(false),
            Err(e) => Err(e),
        }
    }
}

/// A fixed span; `over` once something did not fit.
pub(crate) struct Span<'a> {
    into: &'a mut [u8],
    at: usize,
    over: bool,
}

impl<'a> Span<'a> {
    pub(crate) fn new(into: &'a mut [u8]) -> Self {
        Self {
            into,
            at: 0,
            over: false,
        }
    }

    /// Zeroes trailing unused bytes and returns `true` if everything fit.
    pub(crate) fn finish_zeroed(self) -> bool {
        if self.over {
            return false;
        }
        self.into[self.at..].fill(0);
        true
    }
}

impl Sink for Span<'_> {
    fn put(&mut self, bytes: &[u8]) {
        let end = self.at.saturating_add(bytes.len());
        match self.into.get_mut(self.at..end) {
            Some(target) if !self.over => {
                target.copy_from_slice(bytes);
                self.at = end;
            }
            _ => self.over = true,
        }
    }

    unsafe fn try_put_direct<F>(&mut self, len: usize, fill: F) -> Result<bool>
    where
        F: FnOnce(*mut u8, usize) -> Result<bool>,
    {
        if self.over {
            return Ok(true);
        }
        let Some(end) = self.at.checked_add(len) else {
            self.over = true;
            return Ok(true);
        };
        if end > self.into.len() {
            self.over = true;
            return Ok(true);
        }
        let dst = self.into[self.at..end].as_mut_ptr();
        match fill(dst, len) {
            Ok(true) => {
                self.at = end;
                Ok(true)
            }
            Ok(false) => Ok(false),
            Err(e) => Err(e),
        }
    }
}

/// Non-empty array payload slice planned for a batched CUDA D2H transfer.
pub(crate) struct ArrayBatchSpec<'a> {
    pub(crate) array: &'a MxArray,
    pub(crate) offset: usize,
    pub(crate) nbytes: usize,
}

/// Batched CUDA D2H copy of `items` = `(src_array, host_dst, nbytes)` into
/// caller-provided disjoint host buffers in ONE `mlx_cuda_kv_copy_d2h_batch`
/// call (retrying once after materializing contiguous copies if any input is a
/// non-row-contiguous view).
///
/// # Safety
/// Every entry MUST satisfy `nbytes > 0`, `src_array.nbytes() == nbytes`, and
/// `host_dst` pointing to a disjoint writable buffer of at least `nbytes` bytes
/// valid for the duration of this call.
pub(crate) unsafe fn copy_arrays_d2h_batch_cuda(
    items: &[(&MxArray, *mut std::ffi::c_void, usize)],
) -> Result<bool> {
    if !cfg!(target_endian = "little") || !crate::accelerator::cuda_ops_available() {
        return Ok(false);
    }
    if items.is_empty() {
        return Ok(true);
    }

    let pending: Vec<&MxArray> = items
        .iter()
        .map(|&(arr, _, _)| arr)
        .filter(|arr| !arr.is_available())
        .collect();
    if !pending.is_empty() {
        MxArray::eval_arrays(&pending)?;
    }

    let count = items.len();
    let mut srcs: Vec<*const mlx_sys::mlx_array> = Vec::with_capacity(count);
    let mut host_dsts: Vec<*mut std::ffi::c_void> = Vec::with_capacity(count);
    let mut nbytes: Vec<usize> = Vec::with_capacity(count);
    for &(arr, dst, len) in items {
        srcs.push(arr.as_raw_ptr() as *const mlx_sys::mlx_array);
        host_dsts.push(dst);
        nbytes.push(len);
    }
    let src_offsets = vec![0usize; count];

    // SAFETY: Every `srcs[i]` is a live available `MxArray`, and the caller guarantees
    // every `host_dsts[i]` is a disjoint writable region of `nbytes[i]` bytes.
    let ok = unsafe {
        mlx_sys::mlx_cuda_kv_copy_d2h_batch(
            srcs.as_ptr(),
            src_offsets.as_ptr(),
            host_dsts.as_ptr(),
            nbytes.as_ptr(),
            count,
        )
    };
    if ok {
        return Ok(true);
    }

    // Retry once after materializing contiguous copies (handles transposed /
    // strided / broadcast views without falling back to N per-array D2H syncs).
    let mut owned_copies: Vec<MxArray> = Vec::with_capacity(count);
    for &(arr, _, _) in items {
        owned_copies.push(arr.copy()?);
    }
    let copy_refs: Vec<&MxArray> = owned_copies.iter().collect();
    MxArray::eval_arrays(&copy_refs)?;
    for (src_slot, copied) in srcs.iter_mut().zip(&owned_copies) {
        *src_slot = copied.as_raw_ptr() as *const mlx_sys::mlx_array;
    }

    // SAFETY: `owned_copies` keeps every newly evaluated contiguous array live
    // through completion of this synchronized D2H batch copy.
    let ok_retry = unsafe {
        mlx_sys::mlx_cuda_kv_copy_d2h_batch(
            srcs.as_ptr(),
            src_offsets.as_ptr(),
            host_dsts.as_ptr(),
            nbytes.as_ptr(),
            count,
        )
    };
    Ok(ok_retry)
}

pub struct Writer<S>(pub S);

impl<S: Sink> Writer<S> {
    pub(crate) fn put(&mut self, bytes: &[u8]) {
        self.0.put(bytes);
    }

    pub(crate) fn u8(&mut self, value: u8) {
        self.0.put(&[value]);
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.0.put(&value.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.0.put(&value.to_le_bytes());
    }

    /// `values` little-endian, a chunk at a time.
    #[cfg(not(target_endian = "little"))]
    pub(crate) fn values<const N: usize, T: Copy>(
        &mut self,
        values: &[T],
        bytes: impl Fn(T) -> [u8; N],
    ) {
        let mut chunk = [0u8; 4096];
        for part in values.chunks(4096 / N) {
            for (at, &value) in part.iter().enumerate() {
                chunk[at * N..(at + 1) * N].copy_from_slice(&bytes(value));
            }
            self.0.put(&chunk[..part.len() * N]);
        }
    }

    /// Writes the array count and per-array descriptors identically to
    /// [`Self::arrays`]. Returns `Ok(None)` if any array has an unsupported
    /// dtype code; otherwise returns `(codes, saturating_data_bytes, exact_batch)`
    /// where `exact_batch` carries the exact total payload byte length and
    /// non-empty payload descriptors for batched CUDA D2H extraction.
    pub(crate) fn write_array_headers<'a>(
        &mut self,
        arrays: &[Option<&'a MxArray>],
        allow_bf16: bool,
    ) -> Result<Option<(Vec<u8>, usize, Option<(usize, Vec<ArrayBatchSpec<'a>>)>)>> {
        self.u32(arrays.len() as u32);
        let mut data = 0usize;
        let mut exact_total = Some(0usize);
        let mut codes = Vec::with_capacity(arrays.len());
        let mut specs: Vec<ArrayBatchSpec<'a>> = Vec::with_capacity(arrays.len());
        for &array in arrays {
            let Some(array) = array else {
                self.u8(0);
                codes.push(0);
                continue;
            };
            let Some(code) = dtype_code(array.dtype()?, allow_bf16) else {
                return Ok(None);
            };
            self.u8(1);
            self.u8(code);
            let ndim = array.ndim()?;
            self.u8(ndim as u8);
            let mut count = 1usize;
            let mut exact_count = Some(1usize);
            for axis in 0..ndim {
                let dim = array.shape_at(axis)?;
                self.u64(dim as u64);
                let dim_u = usize::try_from(dim).ok();
                count = count.saturating_mul(dim_u.unwrap_or(0));
                exact_count = exact_count
                    .zip(dim_u)
                    .and_then(|(acc, d)| acc.checked_mul(d));
            }
            let elem_bytes = element_bytes(code, allow_bf16).unwrap_or(0);
            data = data.saturating_add(count.saturating_mul(elem_bytes));
            if let (Some(total), Some(exact_c)) = (exact_total, exact_count)
                && let Some(exact_bytes) = exact_c.checked_mul(elem_bytes)
                && array.nbytes() == exact_bytes
                && let Some(next_total) = total.checked_add(exact_bytes)
            {
                if exact_bytes > 0 {
                    specs.push(ArrayBatchSpec {
                        array,
                        offset: total,
                        nbytes: exact_bytes,
                    });
                }
                exact_total = Some(next_total);
            } else {
                exact_total = None;
            }
            codes.push(code);
        }
        let exact_batch = exact_total.map(|total| (total, specs));
        Ok(Some((codes, data, exact_batch)))
    }

    fn write_arrays_scalar(&mut self, arrays: &[Option<&MxArray>], codes: &[u8]) -> Result<()> {
        // Evaluate all unmaterialized arrays in one batched GPU/MLX pass
        // rather than triggering one synchronous eval barrier per array.
        let pending: Vec<&MxArray> = arrays
            .iter()
            .filter_map(|opt| opt.filter(|arr| !arr.is_available()))
            .collect();
        if !pending.is_empty() {
            MxArray::eval_arrays_with_context(&pending, "binary_codec::arrays")?;
        }
        for (array, &code) in arrays.iter().zip(codes) {
            let Some(array) = array else {
                continue;
            };
            #[cfg(target_endian = "little")]
            match code {
                DTYPE_F32 => {
                    let values = array.to_float32()?;
                    let slice: &[f32] = &values;
                    // SAFETY: `f32` has no padding bytes and on little-endian
                    // targets its memory layout is identical to `f32::to_le_bytes`.
                    let raw = unsafe {
                        std::slice::from_raw_parts(
                            slice.as_ptr().cast::<u8>(),
                            std::mem::size_of_val(slice),
                        )
                    };
                    self.0.put(raw);
                }
                DTYPE_I8 => {
                    let values = array.to_int8()?;
                    let slice: &[i8] = &values;
                    // SAFETY: `i8` has the same 1-byte layout as `u8`.
                    let raw = unsafe {
                        std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len())
                    };
                    self.0.put(raw);
                }
                _ => {
                    let values = array.to_uint16_native()?;
                    let slice: &[u16] = &values;
                    // SAFETY: `u16` has no padding bytes and on little-endian
                    // targets its memory layout is identical to `u16::to_le_bytes`.
                    let raw = unsafe {
                        std::slice::from_raw_parts(
                            slice.as_ptr().cast::<u8>(),
                            std::mem::size_of_val(slice),
                        )
                    };
                    self.0.put(raw);
                }
            }
            #[cfg(not(target_endian = "little"))]
            match code {
                DTYPE_F32 => self.values(&array.to_float32()?, f32::to_le_bytes),
                DTYPE_I8 => self.values(&array.to_int8()?, i8::to_le_bytes),
                _ => self.values(&array.to_uint16_native()?, u16::to_le_bytes),
            }
        }
        Ok(())
    }

    /// Every array's descriptor (absent ones kept as absent), then their
    /// bytes in order. False when a dtype has no code.
    pub fn arrays(&mut self, arrays: &[Option<&MxArray>], allow_bf16: bool) -> Result<bool> {
        let Some((codes, data, exact_batch)) = self.write_array_headers(arrays, allow_bf16)? else {
            return Ok(false);
        };
        if cfg!(target_endian = "little")
            && crate::accelerator::cuda_ops_available()
            && let Some((total_bytes, specs)) = exact_batch
            && !specs.is_empty()
        {
            // SAFETY: `write_array_headers` builds `specs` by tiling
            // `0..total_bytes` contiguously with zero gaps and exact
            // `spec.nbytes == spec.array.nbytes()`. `copy_arrays_d2h_batch_cuda`
            // only returns `Ok(true)` after synchronously writing initialized
            // bytes to every planned byte and never writes uninitialized bytes
            // into `dst_base`.
            let copied = unsafe {
                self.0.try_put_direct(total_bytes, |dst_base, dst_len| {
                    debug_assert_eq!(dst_len, total_bytes);
                    let batch: Vec<(&MxArray, *mut std::ffi::c_void, usize)> = specs
                        .iter()
                        .map(|spec| {
                            // SAFETY: every `[spec.offset..spec.offset + spec.nbytes)` is disjoint
                            // and within `[0..total_bytes)`.
                            let ptr = dst_base.add(spec.offset).cast::<std::ffi::c_void>();
                            (spec.array, ptr, spec.nbytes)
                        })
                        .collect();
                    // SAFETY: `dst_base` is valid for exclusive writes of `total_bytes` bytes
                    // and every entry in `batch` points to a disjoint subrange matching
                    // `array.nbytes()`.
                    copy_arrays_d2h_batch_cuda(&batch)
                })
            }?;
            if copied {
                return Ok(true);
            }
        }
        self.0.reserve(data);
        self.write_arrays_scalar(arrays, &codes)?;
        Ok(true)
    }

    pub fn into_inner(self) -> S {
        self.0
    }
}

/// Parsed descriptor + raw little-endian payload slice for one serialized array
/// before MLX allocation.
pub struct RawArray<'a> {
    pub(crate) code: u8,
    pub(crate) shape: Vec<i64>,
    pub(crate) bytes: &'a [u8],
}

impl RawArray<'_> {
    /// Materializes this validated raw array payload into an [`MxArray`].
    ///
    /// Because [`Reader::raw_arrays`] already validates the dtype code, non-negative
    /// dimensions, and exact byte length, any error returned here is an MLX runtime
    /// allocation/materialization failure rather than payload corruption.
    pub(crate) fn to_mx_array(&self) -> Result<MxArray> {
        let host_oom = || napi::Error::from_reason("binary_codec: host decode allocation failed");
        match self.code {
            DTYPE_F32 => {
                let chunks = self.bytes.as_chunks::<4>().0;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(chunks.len())
                    .map_err(|_| host_oom())?;
                values.extend(chunks.iter().map(|b| f32::from_le_bytes(*b)));
                MxArray::from_float32(&values, &self.shape)
            }
            DTYPE_I8 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(self.bytes.len())
                    .map_err(|_| host_oom())?;
                values.extend(self.bytes.iter().map(|&b| b as i8));
                MxArray::from_int8(&values, &self.shape)
            }
            DTYPE_BF16 => {
                let chunks = self.bytes.as_chunks::<2>().0;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(chunks.len())
                    .map_err(|_| host_oom())?;
                values.extend(chunks.iter().map(|b| u16::from_le_bytes(*b)));
                MxArray::from_bfloat16(&values, &self.shape)
            }
            _ => {
                let chunks = self.bytes.as_chunks::<2>().0;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(chunks.len())
                    .map_err(|_| host_oom())?;
                values.extend(chunks.iter().map(|b| u16::from_le_bytes(*b)));
                MxArray::from_float16(&values, &self.shape)
            }
        }
    }
}

pub struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    pub fn at_end(&self) -> bool {
        self.at == self.bytes.len()
    }

    pub(crate) fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(len)?;
        let out = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(out)
    }

    pub(crate) fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    pub(crate) fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
    }

    pub(crate) fn u64(&mut self) -> Option<u64> {
        self.take(8)
            .and_then(|b| b.try_into().ok())
            .map(u64::from_le_bytes)
    }

    pub(crate) fn usize(&mut self) -> Option<usize> {
        self.u64().and_then(|v| usize::try_from(v).ok())
    }

    /// Parses `arrays` array descriptors and slices their raw little-endian bytes
    /// purely on the host (zero MLX calls). Returns `None` on framing, dtype,
    /// overflow, or truncation errors.
    pub fn raw_arrays(
        &mut self,
        arrays: usize,
        allow_bf16: bool,
    ) -> Option<Vec<Option<RawArray<'a>>>> {
        if self.u32()? as usize != arrays {
            return None;
        }
        let mut shapes = Vec::with_capacity(arrays);
        for _ in 0..arrays {
            match self.u8()? {
                0 => {
                    shapes.push(None);
                    continue;
                }
                1 => {}
                _ => return None,
            }
            let code = self.u8()?;
            let size = element_bytes(code, allow_bf16)?;
            let ndim = self.u8()? as usize;
            let mut shape = Vec::with_capacity(ndim);
            let mut count = 1usize;
            for _ in 0..ndim {
                let dim = self.u64()?;
                count = count.checked_mul(usize::try_from(dim).ok()?)?;
                shape.push(i64::try_from(dim).ok()?);
            }
            shapes.push(Some((code, shape, count.checked_mul(size)?)));
        }
        let mut out = Vec::with_capacity(arrays);
        for shape in shapes {
            let Some((code, shape, len)) = shape else {
                out.push(None);
                continue;
            };
            let raw = self.take(len)?;
            out.push(Some(RawArray {
                code,
                shape,
                bytes: raw,
            }));
        }
        Some(out)
    }

    /// `arrays` arrays as [`Writer::arrays`] wrote them.
    pub fn arrays(&mut self, arrays: usize, allow_bf16: bool) -> Option<Vec<Option<MxArray>>> {
        self.raw_arrays(arrays, allow_bf16)?
            .into_iter()
            .map(|raw| raw.map(|a| a.to_mx_array()).transpose().ok())
            .collect()
    }
}

/// The key of draft segment `k` (draft rows `[k * stride, (k + 1) * stride)`):
/// the `HybridDraft` chain of the blocks below `(k + 1) * stride`, then one
/// link over the token after it, which the segment's last row was computed
/// with.
pub(crate) fn draft_segment_key(
    fingerprint: ColdCacheFingerprint,
    draft_chain: &[ColdCacheKey],
    tokens: &[u32],
    block_rows: usize,
    stride: usize,
    k: usize,
) -> Option<ColdCacheKey> {
    let end = (k + 1).checked_mul(stride)?;
    if block_rows == 0 || end == 0 || !end.is_multiple_of(block_rows) {
        return None;
    }
    let blocks = end / block_rows;
    let parent = *draft_chain.get(blocks - 1)?;
    let next = *tokens.get(end)?;
    Some(ColdCacheKey::chain(
        ColdGroup::HybridDraft,
        fingerprint,
        Some(parent),
        &[next],
        &[stride as u64],
        0,
        blocks,
    ))
}

/// The sidecar layout of a segment object: one U8 tensor of `bytes`, at
/// `boundary`, with `format`, `count` (segment index plus one) and `stride`.
pub fn segment_sidecar_layout(
    group: ColdGroup,
    boundary: usize,
    format: u32,
    count: usize,
    stride: usize,
    bytes: usize,
) -> Option<ColdSidecarLayout> {
    Some(ColdSidecarLayout {
        group,
        boundary_tokens: u32::try_from(boundary).ok()?,
        num_layers: 1,
        tensors_per_layer: 1,
        dtype: "u8".to_string(),
        dims: vec![
            format,
            u32::try_from(count).ok()?.max(1),
            u32::try_from(stride).ok()?,
        ],
        bytes_per_tensor: bytes,
    })
}

pub(crate) fn segment_sidecar_fits(
    found: &ColdSidecarLayout,
    group: ColdGroup,
    boundary: usize,
    format: u32,
    count: usize,
    stride: usize,
) -> bool {
    segment_sidecar_layout(
        group,
        boundary,
        format,
        count,
        stride,
        found.bytes_per_tensor,
    )
    .as_ref()
        == Some(found)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::DType;

    fn encode_scalar_vec(arrays: &[Option<&MxArray>], allow_bf16: bool) -> Result<Option<Vec<u8>>> {
        let mut w = Writer(Vec::new());
        let Some((codes, data, _)) = w.write_array_headers(arrays, allow_bf16)? else {
            return Ok(None);
        };
        w.0.reserve(data);
        w.write_arrays_scalar(arrays, &codes)?;
        Ok(Some(w.into_inner()))
    }

    #[test]
    fn writer_arrays_batched_matches_scalar_across_mixed_dtypes_and_views() {
        // Build mixed-dtype arrays: contiguous device-copied f16, bf16, f32, i8,
        // plus non-contiguous transposed/sliced views, empty array, and None slots.
        let f16_bits: Vec<u16> = (0..12).map(|i| 0x3C00u16.wrapping_add(i * 17)).collect();
        let f16 = MxArray::from_float16(&f16_bits, &[3, 4])
            .unwrap()
            .copy()
            .unwrap();

        let bf16_bits: Vec<u16> = (0..8).map(|i| 0x3F80u16.wrapping_add(i * 23)).collect();
        let bf16 = MxArray::from_bfloat16(&bf16_bits, &[2, 4])
            .unwrap()
            .copy()
            .unwrap();

        let f32_vals: Vec<f32> = (0..6).map(|i| (i as f32) * 1.25 - 2.5).collect();
        let f32_arr = MxArray::from_float32(&f32_vals, &[2, 3])
            .unwrap()
            .copy()
            .unwrap();

        let i8_vals: Vec<i8> = vec![-128, -42, -1, 0, 1, 42, 127, 7];
        let i8_arr = MxArray::from_int8(&i8_vals, &[2, 4])
            .unwrap()
            .copy()
            .unwrap();

        // Non-row-contiguous transposed f16 view (kept lazy before first write).
        let transposed_f16 = f16.transpose(None).unwrap();
        // Non-row-contiguous strided column slice of f32.
        let sliced_f32 = f32_arr.slice(&[0, 1], &[2, 3]).unwrap();
        // Empty [0, 4] f16 array.
        let empty_f16 = MxArray::from_float16(&[], &[0, 4]).unwrap();

        let slots: [Option<&MxArray>; 9] = [
            Some(&f16),
            None,
            Some(&bf16),
            Some(&f32_arr),
            Some(&i8_arr),
            Some(&empty_f16),
            Some(&transposed_f16),
            None,
            Some(&sliced_f32),
        ];

        // 1. Vec<u8> sink: Writer::arrays must match scalar byte-for-byte.
        let mut vec_writer = Writer(Vec::new());
        assert!(vec_writer.arrays(&slots, true).unwrap());
        let batched_bytes = vec_writer.into_inner();
        let scalar_bytes = encode_scalar_vec(&slots, true).unwrap().unwrap();
        assert_eq!(batched_bytes, scalar_bytes);

        // 2. Round-trip decode via Reader::arrays matches every element and shape.
        let mut reader = Reader::new(&batched_bytes);
        let decoded = reader.arrays(slots.len(), true).unwrap();
        assert!(reader.at_end());
        assert!(decoded[1].is_none());
        assert!(decoded[7].is_none());
        assert_eq!(
            decoded[0].as_ref().unwrap().to_uint16_native().unwrap(),
            f16_bits
        );
        assert_eq!(
            decoded[2].as_ref().unwrap().to_uint16_native().unwrap(),
            bf16_bits
        );
        assert_eq!(
            decoded[3].as_ref().unwrap().to_float32_vec().unwrap(),
            f32_vals
        );
        assert_eq!(decoded[4].as_ref().unwrap().to_int8().unwrap(), i8_vals);
        assert_eq!(
            decoded[5].as_ref().unwrap().shape().unwrap().as_ref(),
            &[0i64, 4][..]
        );
        assert_eq!(
            decoded[6].as_ref().unwrap().to_uint16_native().unwrap(),
            transposed_f16.to_uint16_native().unwrap()
        );
        assert_eq!(
            decoded[8].as_ref().unwrap().to_float32_vec().unwrap(),
            sliced_f32.to_float32_vec().unwrap()
        );

        // 3. Span<'_> sink: exact byte-for-byte match + trailing zero fill.
        let mut span_buf = vec![0xAAu8; scalar_bytes.len() + 16];
        let mut span_writer = Writer(Span::new(&mut span_buf));
        assert!(span_writer.arrays(&slots, true).unwrap());
        assert!(span_writer.into_inner().finish_zeroed());
        assert_eq!(&span_buf[..scalar_bytes.len()], scalar_bytes.as_slice());
        assert!(span_buf[scalar_bytes.len()..].iter().all(|&b| b == 0));

        // 4. Span<'_> overflow: returns Ok(true) from arrays() and false from finish_zeroed().
        let mut small_buf = vec![0xBBu8; scalar_bytes.len() - 1];
        let mut small_writer = Writer(Span::new(&mut small_buf));
        assert!(small_writer.arrays(&slots, true).unwrap());
        assert!(!small_writer.into_inner().finish_zeroed());

        // 5. allow_bf16 = false rejects BFloat16 cleanly.
        let mut reject_writer = Writer(Vec::new());
        assert!(!reject_writer.arrays(&[Some(&bf16)], false).unwrap());
    }

    #[test]
    fn writer_arrays_roundtrips_contiguous_sliced_transposed_and_lazy_tensors() {
        // Contiguous f32, i8, bf16, f16 + non-zero-offset contiguous slice +
        // non-contiguous transposed bf16 + unevaluated lazy bf16/f32 tensors.
        let f32_arr = MxArray::from_float32(&[1.25, -2.5, 3.75, 0.0, 4.5, -6.25], &[2, 3])
            .expect("f32 array");
        let i8_arr = MxArray::from_int8(&[-128, -1, 0, 1, 42, 127], &[2, 3]).expect("i8 array");
        let bf16_base = MxArray::from_float32(
            &(0..24).map(|i| (i as f32 - 11.5) * 0.5).collect::<Vec<_>>(),
            &[4, 6],
        )
        .expect("bf16 base")
        .astype(DType::BFloat16)
        .expect("bf16 cast");
        let bf16_contig = bf16_base.clone();
        bf16_contig.eval();

        // Contiguous slice with non-zero offset (rows 1..3 of [4, 6]).
        let bf16_slice = bf16_contig.slice(&[1, 0], &[3, 6]).expect("bf16 slice");
        bf16_slice.eval();

        // Non-contiguous transposed bf16 (exercises CPU flatten fallback).
        let bf16_transposed = bf16_contig
            .transpose(Some(&[1, 0]))
            .expect("bf16 transpose");
        bf16_transposed.eval();

        // Float16 contiguous + non-contiguous transposed.
        let f16_contig = MxArray::from_float32(&[0.5, -1.5, 2.0, -3.25, 4.0, 5.5], &[2, 3])
            .expect("f16 base")
            .astype(DType::Float16)
            .expect("f16 cast");
        f16_contig.eval();
        let f16_transposed = f16_contig.transpose(Some(&[1, 0])).expect("f16 transpose");
        f16_transposed.eval();

        // Lazy unevaluated tensors (exercises batched eval_arrays_with_context).
        let ones_f32 = MxArray::from_float32(&[1.0; 6], &[2, 3]).expect("ones");
        let lazy_f32 = f32_arr.add(&ones_f32).expect("lazy f32");
        let lazy_bf16 = lazy_f32.astype(DType::BFloat16).expect("lazy bf16");

        let inputs: Vec<Option<&MxArray>> = vec![
            Some(&f32_arr),
            None,
            Some(&i8_arr),
            Some(&bf16_contig),
            Some(&bf16_slice),
            Some(&bf16_transposed),
            Some(&f16_contig),
            Some(&f16_transposed),
            Some(&lazy_f32),
            Some(&lazy_bf16),
        ];

        let mut writer = Writer(Vec::<u8>::new());
        assert!(writer.arrays(&inputs, true).expect("write arrays"));
        let bytes = writer.into_inner();

        let mut reader = Reader::new(&bytes);
        let decoded = reader.arrays(inputs.len(), true).expect("decode arrays");
        assert!(reader.at_end());
        assert_eq!(decoded.len(), inputs.len());
        assert!(decoded[1].is_none());

        for (idx, (orig, dec)) in inputs.iter().zip(decoded.iter()).enumerate() {
            let (Some(orig), Some(dec)) = (orig, dec) else {
                assert_eq!(
                    orig.is_some(),
                    dec.is_some(),
                    "slot {idx} presence mismatch"
                );
                continue;
            };
            assert_eq!(
                orig.dtype().unwrap(),
                dec.dtype().unwrap(),
                "slot {idx} dtype"
            );
            assert_eq!(
                orig.shape().unwrap().as_ref(),
                dec.shape().unwrap().as_ref(),
                "slot {idx} shape"
            );
            match orig.dtype().unwrap() {
                DType::Float32 => assert_eq!(
                    orig.to_float32().unwrap().as_ref(),
                    dec.to_float32().unwrap().as_ref(),
                    "slot {idx} f32 values"
                ),
                DType::Int8 => assert_eq!(
                    orig.to_int8().unwrap(),
                    dec.to_int8().unwrap(),
                    "slot {idx} i8 values"
                ),
                DType::BFloat16 | DType::Float16 => assert_eq!(
                    orig.to_uint16_native().unwrap(),
                    dec.to_uint16_native().unwrap(),
                    "slot {idx} u16 raw bits"
                ),
                other => panic!("unexpected dtype {other:?}"),
            }
        }
    }
}
