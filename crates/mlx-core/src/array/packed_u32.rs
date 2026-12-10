//! Single-buffer packed H2D upload for `i32` / `u32` metadata tensors.
//!
//! Packs multiple small 4-byte integer arrays (e.g., wave routing tables,
//! tree masks, conv taps, slot arrays) into ONE `uint32` backing allocation
//! via `mlx_array_pack_u32_views`, aligning every sub-view to 4 words
//! (16 bytes) so CUDA `ensure_row_contiguous_aligned<4|16>` passes with zero
//! copies and zero graph nodes.

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::{DType, MxArray};

/// Alignment between consecutive packed sub-views in 32-bit words (16 bytes).
const VIEW_ALIGN_WORDS: usize = 4;

/// Index of a queued sub-view inside [`PackedU32Builder::finish`]'s output vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedU32Slot(usize);

impl PackedU32Slot {
    #[inline]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Builder that packs multiple `i32` / `u32` metadata slices into one
/// evaluated MLX backing buffer and carves zero-copy 16-byte-aligned views.
#[derive(Default)]
pub struct PackedU32Builder {
    words: Vec<u32>,
    word_offsets: Vec<usize>,
    shapes_flat: Vec<i64>,
    ndims: Vec<usize>,
    dtypes: Vec<i32>,
}

impl PackedU32Builder {
    #[cfg(any(test, feature = "test-hooks"))]
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn with_capacity(words: usize, views: usize) -> Self {
        Self {
            words: Vec::with_capacity(words),
            word_offsets: Vec::with_capacity(views),
            shapes_flat: Vec::with_capacity(views * 2),
            ndims: Vec::with_capacity(views),
            dtypes: Vec::with_capacity(views),
        }
    }

    fn validate_shape(len: usize, shape: &[i64]) -> Result<()> {
        let mut expected = 1usize;
        for &dim in shape {
            if dim < 0 {
                return Err(Error::from_reason(format!(
                    "PackedU32Builder: negative shape dimension {dim}"
                )));
            }
            let udim = usize::try_from(dim).map_err(|_| {
                Error::from_reason(format!(
                    "PackedU32Builder: shape dimension {dim} overflows usize"
                ))
            })?;
            expected = expected.checked_mul(udim).ok_or_else(|| {
                Error::from_reason("PackedU32Builder: shape element count overflow")
            })?;
        }
        if expected != len {
            return Err(Error::from_reason(format!(
                "PackedU32Builder: data length {len} does not match shape {shape:?} (expected {expected})"
            )));
        }
        Ok(())
    }

    fn align_next(&mut self) -> usize {
        let rem = self.words.len() % VIEW_ALIGN_WORDS;
        if rem != 0 {
            self.words
                .resize(self.words.len() + (VIEW_ALIGN_WORDS - rem), 0);
        }
        self.words.len()
    }

    /// Queue an `Int32` tensor with `shape` (aligned to 16 bytes in the packed buffer).
    pub fn push_i32(&mut self, data: &[i32], shape: &[i64]) -> Result<PackedU32Slot> {
        Self::validate_shape(data.len(), shape)?;
        let offset = self.align_next();
        self.words.extend(data.iter().map(|&v| v as u32));
        let slot = PackedU32Slot(self.word_offsets.len());
        self.word_offsets.push(offset);
        self.shapes_flat.extend_from_slice(shape);
        self.ndims.push(shape.len());
        self.dtypes.push(DType::Int32.code());
        Ok(slot)
    }

    /// Queue a `Uint32` tensor with `shape` (aligned to 16 bytes in the packed buffer).
    pub fn push_u32(&mut self, data: &[u32], shape: &[i64]) -> Result<PackedU32Slot> {
        Self::validate_shape(data.len(), shape)?;
        let offset = self.align_next();
        self.words.extend_from_slice(data);
        let slot = PackedU32Slot(self.word_offsets.len());
        self.word_offsets.push(offset);
        self.shapes_flat.extend_from_slice(shape);
        self.ndims.push(shape.len());
        self.dtypes.push(DType::Uint32.code());
        Ok(slot)
    }

    /// Upload the packed buffer ONCE and return all queued sub-views in push order.
    pub fn finish(self) -> Result<Vec<MxArray>> {
        let num_views = self.word_offsets.len();
        if num_views == 0 {
            return Ok(Vec::new());
        }
        let mut out_ptrs: Vec<*mut sys::mlx_array> = vec![std::ptr::null_mut(); num_views];
        let data_ptr = if self.words.is_empty() {
            std::ptr::null()
        } else {
            self.words.as_ptr()
        };
        let shapes_ptr = if self.shapes_flat.is_empty() {
            std::ptr::null()
        } else {
            self.shapes_flat.as_ptr()
        };
        // SAFETY: All slices are valid for their reported lengths and out_ptrs
        // has capacity `num_views`. C++ zeroes `out_ptrs` on any failure.
        let ok = unsafe {
            sys::mlx_array_pack_u32_views(
                data_ptr,
                self.words.len(),
                self.word_offsets.as_ptr(),
                shapes_ptr,
                self.ndims.as_ptr(),
                self.dtypes.as_ptr(),
                num_views,
                out_ptrs.as_mut_ptr(),
            )
        };
        if !ok {
            return Err(Error::from_reason(
                "mlx_array_pack_u32_views failed to pack metadata views",
            ));
        }
        let mut views = Vec::with_capacity(num_views);
        for (idx, ptr) in out_ptrs.iter().copied().enumerate() {
            match MxArray::from_handle(ptr, "pack_u32_views") {
                Ok(arr) => views.push(arr),
                Err(err) => {
                    for &rem in &out_ptrs[idx + 1..] {
                        if !rem.is_null() {
                            // SAFETY: Each remaining non-null pointer is an owned
                            // `mlx_array*` allocated by `mlx_array_pack_u32_views`.
                            unsafe { sys::mlx_array_delete(rem) };
                        }
                    }
                    return Err(err);
                }
            }
        }
        Ok(views)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_u32_views_mixed_types_shapes_alignment_and_gpu_ops() {
        let mut builder = PackedU32Builder::new();
        let a_data = vec![-1i32, 0, 1]; // 3 words -> next view padded to word 4 (16 bytes)
        let b_data = vec![0xFFFF_FFF0u32, 0x0000_0005, 0x8000_0001, 42, 7]; // 5 words -> padded to 12
        let c_data = vec![10i32, 20, 30, 40, 50, 60]; // [2, 3]
        let d_data = vec![99u32]; // scalar [ ]

        let s_a = builder.push_i32(&a_data, &[3]).unwrap();
        let s_b = builder.push_u32(&b_data, &[5]).unwrap();
        let s_c = builder.push_i32(&c_data, &[2, 3]).unwrap();
        let s_d = builder.push_u32(&d_data, &[]).unwrap();

        // Verify 4-word (16-byte) alignment offsets before finalizing.
        assert_eq!(builder.word_offsets, vec![0, 4, 12, 20]);
        for &off in &builder.word_offsets {
            assert_eq!(off % VIEW_ALIGN_WORDS, 0);
        }

        let views = builder.finish().unwrap();
        assert_eq!(views.len(), 4);

        let va = &views[s_a.index()];
        let vb = &views[s_b.index()];
        let vc = &views[s_c.index()];
        let vd = &views[s_d.index()];

        assert_eq!(va.dtype().unwrap(), DType::Int32);
        assert_eq!(vb.dtype().unwrap(), DType::Uint32);
        assert_eq!(vc.dtype().unwrap(), DType::Int32);
        assert_eq!(vd.dtype().unwrap(), DType::Uint32);

        assert_eq!(va.shape().unwrap().as_ref(), &[3]);
        assert_eq!(vb.shape().unwrap().as_ref(), &[5]);
        assert_eq!(vc.shape().unwrap().as_ref(), &[2, 3]);
        assert_eq!(vd.shape().unwrap().as_ref(), &[] as &[i64]);

        assert_eq!(va.to_int32().unwrap().as_ref(), a_data.as_slice());
        assert_eq!(vb.to_uint32().unwrap().as_ref(), b_data.as_slice());
        assert_eq!(vc.to_int32().unwrap().as_ref(), c_data.as_slice());
        assert_eq!(vd.to_uint32().unwrap().as_ref(), d_data.as_slice());

        // Verify GPU ops consume packed sub-views bit-exactly.
        let table = MxArray::from_int32(&[100, 200, 300, 400], &[4]).unwrap();
        let idx = MxArray::from_int32(&[0, 1, 2], &[3]).unwrap();
        let sum_a = va.add(&idx).unwrap();
        assert_eq!(sum_a.to_int32().unwrap().as_ref(), &[-1, 1, 3]);
        let row0 = vc.slice_axis(0, 1, 2).unwrap();
        assert_eq!(row0.to_int32().unwrap().as_ref(), &[40, 50, 60]);
        let gathered = table.take(&idx, 0).unwrap();
        assert_eq!(gathered.to_int32().unwrap().as_ref(), &[100, 200, 300]);
    }

    #[test]
    fn pack_u32_views_empty_and_zero_len_views() {
        let empty = PackedU32Builder::new().finish().unwrap();
        assert!(empty.is_empty());

        let mut b = PackedU32Builder::new();
        let z = b.push_i32(&[], &[0, 4]).unwrap();
        let x = b.push_i32(&[7, -3], &[2]).unwrap();
        let views = b.finish().unwrap();
        assert_eq!(views[z.index()].shape().unwrap().as_ref(), &[0, 4]);
        assert_eq!(views[z.index()].to_int32().unwrap().len(), 0);
        assert_eq!(views[x.index()].to_int32().unwrap().as_ref(), &[7, -3]);
    }

    #[test]
    fn pack_u32_views_rejects_bad_bounds_and_dtypes() {
        // Builder catches shape mismatch.
        let mut b = PackedU32Builder::new();
        assert!(b.push_i32(&[1, 2, 3], &[2, 2]).is_err());
        assert!(b.push_i32(&[1, 2], &[-1, 2]).is_err());

        // Direct FFI bounds & dtype validation zeroes out_views and returns false.
        let data = [1u32, 2, 3, 4];
        let offsets = [0usize, 3usize];
        let shapes = [2i64, 2i64]; // second view: offset 3 + len 2 = 5 > 4
        let ndims = [1usize, 1usize];
        let dtypes = [DType::Int32.code(), DType::Uint32.code()];
        let mut out = [std::ptr::dangling_mut::<sys::mlx_array>(); 2];
        let ok = unsafe {
            sys::mlx_array_pack_u32_views(
                data.as_ptr(),
                data.len(),
                offsets.as_ptr(),
                shapes.as_ptr(),
                ndims.as_ptr(),
                dtypes.as_ptr(),
                2,
                out.as_mut_ptr(),
            )
        };
        assert!(!ok);
        assert!(out[0].is_null());
        assert!(out[1].is_null());

        // Unsupported dtype (Float32) must also fail cleanly.
        let bad_dtypes = [DType::Float32.code()];
        let ok_dt = unsafe {
            sys::mlx_array_pack_u32_views(
                data.as_ptr(),
                data.len(),
                offsets.as_ptr(),
                shapes.as_ptr(),
                ndims.as_ptr(),
                bad_dtypes.as_ptr(),
                1,
                out.as_mut_ptr(),
            )
        };
        assert!(!ok_dt);
        assert!(out[0].is_null());
    }
}
