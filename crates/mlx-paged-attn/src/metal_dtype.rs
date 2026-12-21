//! Non-macOS definition of `MetalDtype`.
//!
//! On macOS this enum lives in `metal/state.rs` (inside the Metal-gated
//! `metal` module). It is a pure-data enum with no Apple/Metal dependency,
//! but it leaks into the cross-platform `LayerKVPool` / `profile` APIs and
//! into mlx-core's per-model paged-cache bring-up (`MetalDtype::BFloat16`).
//! This file provides a byte-identical copy for non-macOS builds so that
//! cross-platform code compiles, re-exported as `metal::MetalDtype` from
//! `lib.rs`. It is compiled ONLY on non-macOS hosts; macOS keeps the
//! original definition in `metal/state.rs` unchanged.

/// Data types supported by Metal / CUDA paged-KV kernels
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalDtype {
    Float32,
    Float16,
    BFloat16,
    /// Splash `kv::Format::Int8`: symmetric int8 with one f32 scale per
    /// token, head and side (`splash_store_kv_row`).
    Int8,
    /// Native CUDA NVFP4 KV cache: packed 4-bit E2M1 nibbles (`uint8`, 2 elems/byte)
    /// with one UE4M3 scale byte per 16 elements (`uint8`, `head_size / 16` bytes/row).
    Nvfp4,
    /// Native CUDA FP8 E4M3 index-plane storage (`uint8`, 1 byte/element, signed E4M3).
    Fp8E4M3,
    /// Native CUDA per-128 power-of-two FP8 E4M3FN KV / index-plane storage
    /// (`uint8`, 1 byte/element) with one UE8M0 scale byte per 128 elements
    /// (`uint8`, `head_size / 128` bytes/row).
    Fp8E4M3Ue8m0,
}

impl MetalDtype {
    /// Get the Metal kernel type string
    pub fn type_string(&self) -> &'static str {
        match self {
            MetalDtype::Float32 => "float",
            MetalDtype::Float16 => "half",
            MetalDtype::BFloat16 => "bfloat16_t",
            MetalDtype::Int8 => "char",
            MetalDtype::Nvfp4 | MetalDtype::Fp8E4M3 | MetalDtype::Fp8E4M3Ue8m0 => "uchar",
        }
    }

    /// Get storage element size in bytes.
    ///
    /// Note: for [`MetalDtype::Nvfp4`], storage planes pack two 4-bit E2M1
    /// values per `uint8` byte (`1` byte per packed element); use
    /// [`Self::row_data_bytes`] for per-row byte sizing.
    pub fn size(&self) -> usize {
        match self {
            MetalDtype::Float32 => 4,
            MetalDtype::Float16 | MetalDtype::BFloat16 => 2,
            MetalDtype::Int8
            | MetalDtype::Nvfp4
            | MetalDtype::Fp8E4M3
            | MetalDtype::Fp8E4M3Ue8m0 => 1,
        }
    }

    /// Dtype of the rows written into and read out of a cache of this
    /// dtype. Splash io is always bf16 for int8, nvfp4, and fp8 caches.
    pub fn io_dtype(&self) -> MetalDtype {
        match self {
            MetalDtype::Int8
            | MetalDtype::Nvfp4
            | MetalDtype::Fp8E4M3
            | MetalDtype::Fp8E4M3Ue8m0 => MetalDtype::BFloat16,
            other => *other,
        }
    }

    /// Fixed scale bytes per token, head and side for dtypes whose scale size
    /// is independent of `head_size` (an f32 per row for int8, 0 otherwise).
    ///
    /// For geometry-dependent scale formats like [`MetalDtype::Nvfp4`] and
    /// [`MetalDtype::Fp8E4M3Ue8m0`], use [`Self::row_scale_bytes`] and
    /// [`Self::has_scales`].
    pub fn scale_bytes(&self) -> usize {
        match self {
            MetalDtype::Int8 => 4,
            _ => 0,
        }
    }

    /// Data-plane bytes for one `(token, head)` row of `head_size` logical
    /// elements on one side (K or V).
    pub fn row_data_bytes(self, head_size: u32) -> Result<u64, String> {
        match self {
            MetalDtype::Nvfp4 => {
                if head_size == 0 || !head_size.is_multiple_of(16) {
                    return Err(format!(
                        "MetalDtype::Nvfp4 requires head_size > 0 and divisible by 16; got {head_size}"
                    ));
                }
                Ok(u64::from(head_size / 2))
            }
            MetalDtype::Fp8E4M3Ue8m0 => {
                if head_size == 0 || !head_size.is_multiple_of(128) {
                    return Err(format!(
                        "MetalDtype::Fp8E4M3Ue8m0 requires head_size > 0 and divisible by 128; got {head_size}"
                    ));
                }
                Ok(u64::from(head_size))
            }
            MetalDtype::Fp8E4M3 | MetalDtype::Int8 => Ok(u64::from(head_size)),
            MetalDtype::Float16 | MetalDtype::BFloat16 => Ok(u64::from(head_size) * 2),
            MetalDtype::Float32 => Ok(u64::from(head_size) * 4),
        }
    }

    /// Scale-plane bytes for one `(token, head)` row of `head_size` logical
    /// elements on one side (K or V).
    pub fn row_scale_bytes(self, head_size: u32) -> Result<u64, String> {
        match self {
            MetalDtype::Int8 => Ok(4),
            MetalDtype::Nvfp4 => {
                if head_size == 0 || !head_size.is_multiple_of(16) {
                    return Err(format!(
                        "MetalDtype::Nvfp4 requires head_size > 0 and divisible by 16; got {head_size}"
                    ));
                }
                Ok(u64::from(head_size / 16))
            }
            MetalDtype::Fp8E4M3Ue8m0 => {
                if head_size == 0 || !head_size.is_multiple_of(128) {
                    return Err(format!(
                        "MetalDtype::Fp8E4M3Ue8m0 requires head_size > 0 and divisible by 128; got {head_size}"
                    ));
                }
                Ok(u64::from(head_size / 128))
            }
            MetalDtype::Float32
            | MetalDtype::Float16
            | MetalDtype::BFloat16
            | MetalDtype::Fp8E4M3 => Ok(0),
        }
    }

    /// Whether a KV cache of this dtype allocates dedicated K/V scale planes.
    pub fn has_scales(self) -> bool {
        matches!(self, Self::Int8 | Self::Nvfp4 | Self::Fp8E4M3Ue8m0)
    }
}
