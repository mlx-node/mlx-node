//! Shared binary array codec (`Sink`, `Span`, `Writer`, `Reader`) and
//! `HybridDraft` segment sidecar framing for prefix-disk families (`qwen4_exp`,
//! `hy_v4_flash`).
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use mlx_paged_attn::{ColdCacheFingerprint, ColdCacheKey, ColdGroup, ColdSidecarLayout};
use napi::Result;

use crate::array::{DType, MxArray};

pub(crate) const DTYPE_BF16: u8 = 1;
pub(crate) const DTYPE_F16: u8 = 2;
pub(crate) const DTYPE_F32: u8 = 3;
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
pub(crate) trait Sink {
    fn put(&mut self, bytes: &[u8]);
    fn reserve(&mut self, _bytes: usize) {}
}

impl Sink for Vec<u8> {
    fn put(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }

    fn reserve(&mut self, bytes: usize) {
        self.reserve_exact(bytes);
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
}

pub(crate) struct Writer<S>(pub(crate) S);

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

    /// Every array's descriptor (absent ones kept as absent), then their
    /// bytes in order. False when a dtype has no code.
    pub(crate) fn arrays(&mut self, arrays: &[Option<&MxArray>], allow_bf16: bool) -> Result<bool> {
        self.u32(arrays.len() as u32);
        let mut data = 0usize;
        let mut codes = Vec::with_capacity(arrays.len());
        for array in arrays {
            let Some(array) = array else {
                self.u8(0);
                codes.push(0);
                continue;
            };
            let Some(code) = dtype_code(array.dtype()?, allow_bf16) else {
                return Ok(false);
            };
            self.u8(1);
            self.u8(code);
            let ndim = array.ndim()?;
            self.u8(ndim as u8);
            let mut count = 1usize;
            for axis in 0..ndim {
                let dim = array.shape_at(axis)?;
                self.u64(dim as u64);
                count = count.saturating_mul(usize::try_from(dim).unwrap_or(0));
            }
            data = data
                .saturating_add(count.saturating_mul(element_bytes(code, allow_bf16).unwrap_or(0)));
            codes.push(code);
        }
        self.0.reserve(data);
        for (array, code) in arrays.iter().zip(codes) {
            let Some(array) = array else {
                continue;
            };
            match code {
                DTYPE_F32 => self.values(&array.to_float32()?, f32::to_le_bytes),
                DTYPE_I8 => self.values(&array.to_int8()?, i8::to_le_bytes),
                _ => self.values(&array.to_uint16_native()?, u16::to_le_bytes),
            }
        }
        Ok(true)
    }

    pub(crate) fn into_inner(self) -> S {
        self.0
    }
}

/// Parsed descriptor + raw little-endian payload slice for one serialized array
/// before MLX allocation.
pub(crate) struct RawArray<'a> {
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
        match self.code {
            DTYPE_F32 => {
                let values: Vec<f32> = self
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                MxArray::from_float32(&values, &self.shape)
            }
            DTYPE_I8 => {
                let values: Vec<i8> = self.bytes.iter().map(|&b| b as i8).collect();
                MxArray::from_int8(&values, &self.shape)
            }
            DTYPE_BF16 => {
                let values: Vec<u16> = self
                    .bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b))
                    .collect();
                MxArray::from_bfloat16(&values, &self.shape)
            }
            _ => {
                let values: Vec<u16> = self
                    .bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b))
                    .collect();
                MxArray::from_float16(&values, &self.shape)
            }
        }
    }
}

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    pub(crate) fn at_end(&self) -> bool {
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
    pub(crate) fn raw_arrays(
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
    pub(crate) fn arrays(
        &mut self,
        arrays: usize,
        allow_bf16: bool,
    ) -> Option<Vec<Option<MxArray>>> {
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
pub(crate) fn segment_sidecar_layout(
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

    #[test]
    fn dtype_i8_roundtrip_and_truncation_rejection() {
        let codes_in: Vec<i8> = (-127..=127i8).cycle().take(128).collect();
        let scales_in: Vec<u16> = vec![0x3f80, 0x4000, 0x7fc0, 0x0000];
        let f32_in: Vec<f32> = vec![1.5, -2.25, 0.0, 3.75];

        let codes = MxArray::from_int8(&codes_in, &[1, 4, 32]).unwrap();
        let scales = MxArray::from_bfloat16(&scales_in, &[1, 4, 1]).unwrap();
        let f32_arr = MxArray::from_float32(&f32_in, &[4]).unwrap();

        let mut writer = Writer(Vec::new());
        assert!(
            writer
                .arrays(&[Some(&codes), Some(&scales), None, Some(&f32_arr)], true)
                .unwrap()
        );
        let bytes = writer.into_inner();

        let mut reader = Reader::new(&bytes);
        let decoded = reader.arrays(4, true).unwrap();
        assert!(reader.at_end());
        assert_eq!(decoded.len(), 4);

        let d_codes = decoded[0].as_ref().unwrap();
        assert_eq!(d_codes.dtype().unwrap(), DType::Int8);
        assert_eq!(d_codes.shape().unwrap().as_ref(), &[1, 4, 32]);
        assert_eq!(d_codes.to_int8().unwrap(), codes_in);

        let d_scales = decoded[1].as_ref().unwrap();
        assert_eq!(d_scales.dtype().unwrap(), DType::BFloat16);
        assert_eq!(d_scales.to_uint16_native().unwrap(), scales_in);

        assert!(decoded[2].is_none());

        let d_f32 = decoded[3].as_ref().unwrap();
        assert_eq!(d_f32.dtype().unwrap(), DType::Float32);
        assert_eq!(d_f32.to_float32_vec().unwrap(), f32_in);

        // Truncated payload must be rejected cleanly.
        let mut truncated = Reader::new(&bytes[..bytes.len() - 1]);
        assert!(truncated.raw_arrays(4, true).is_none());
    }
}
