//! GPU plane backing for SSD-tiered 4-token KV blocks (macOS Metal
//! `StorageModeShared` and CUDA device-resident external KV planes).
//!
//! Each transformer layer owns per-layer KV, optional scale, and 8-row index
//! planes sized for `hot_slots` 4-token KV slots and `num_idx_pages` 8-row
//! index pages in one of the supported [`SsdKvFormat`] layouts:
//!
//! - [`SsdKvFormat::Int8`] (Metal `StorageModeShared`):
//!   - `key`:      `[hot_slots, 2, 4, 256]` Int8  (`hot_slots * 2,048` B)
//!   - `value`:    `[hot_slots, 2, 4, 256]` Int8  (`hot_slots * 2,048` B)
//!   - `k_scales`: `[hot_slots, 2, 4]`      F32   (`hot_slots * 32` B)
//!   - `v_scales`: `[hot_slots, 2, 4]`      F32   (`hot_slots * 32` B)
//!   - `index`:    `[num_idx_pages, 8, 128]` BF16 (`num_idx_pages * 2,048` B)
//!     or FP8 E4M3FN `Uint8` (`num_idx_pages * 1,024` B)
//!   - Disk NVMe record (`SSD_KV_DISK_RECORD_BYTES = 4,096` B): `K[0..2048) | V[2048..4096)`
//!     with 16 F32 scales (`64` B) in resident host-RAM sidecar (`scales_sidecar`) so disk I/O
//!     stays exact 4 KiB-aligned (`4` blocks = exact 16 KiB `SWAP_IO_ALIGN`).
//!   - Legacy packed 4,160-byte host record (`SSD_KV_RECORD_BYTES = 4,160`):
//!     `K[0..2048) | V[2048..4096) | KS[4096..4128) | VS[4128..4160)`
//! - [`SsdKvFormat::Nvfp4`] (CUDA SM>=12):
//!   - `key`:      `[hot_slots, 2, 4, 128]` U8    (`hot_slots * 1,024` B)
//!   - `value`:    `[hot_slots, 2, 4, 128]` U8    (`hot_slots * 1,024` B)
//!   - `k_scales`: `[hot_slots, 2, 4, 16]`  U8    (`hot_slots * 128` B)
//!   - `v_scales`: `[hot_slots, 2, 4, 16]`  U8    (`hot_slots * 128` B)
//!   - `index`:    `[num_idx_pages, 8, 128]` FP8  (`num_idx_pages * 1,024` B)
//!   - Packed 2,304-byte host/SSD record: `K[0..1024) | V[1024..2048) | KS[2048..2176) | VS[2176..2304)`
//! - [`SsdKvFormat::Bf16`] (CUDA SM>=8):
//!   - `key`:      `[hot_slots, 2, 4, 256]` BF16  (`hot_slots * 4,096` B)
//!   - `value`:    `[hot_slots, 2, 4, 256]` BF16  (`hot_slots * 4,096` B)
//!   - (no scale planes)
//!   - `index`:    `[num_idx_pages, 8, 128]` BF16 (`num_idx_pages * 2,048` B)
//!   - Packed 8,192-byte host/SSD record: `K[0..4096) | V[4096..8192)`

use crate::metal::MetalDtype;

pub const SSD_KV_NUM_HEADS: usize = 2;
pub const SSD_KV_PAGE_TOKENS: usize = 4;
pub const SSD_KV_HEAD_DIM: usize = 256;
pub const SSD_KV_K_SLOT_BYTES: usize = SSD_KV_NUM_HEADS * SSD_KV_PAGE_TOKENS * SSD_KV_HEAD_DIM;
pub const SSD_KV_V_SLOT_BYTES: usize = SSD_KV_K_SLOT_BYTES;
pub const SSD_KV_SCALE_SLOT_BYTES: usize = SSD_KV_NUM_HEADS * SSD_KV_PAGE_TOKENS * 4;
/// Exact 4 KiB NVMe-aligned disk record size (`2,048` B Int8 K + `2,048` B Int8 V).
/// Four records equal exact 16 KiB (`SWAP_IO_ALIGN`).
pub const SSD_KV_DISK_RECORD_BYTES: usize = SSD_KV_K_SLOT_BYTES + SSD_KV_V_SLOT_BYTES;
/// Alias for [`SSD_KV_DISK_RECORD_BYTES`] (raw K+V Int8 payload per 4-token slot).
pub const SSD_KV_SLOT_KV_BYTES: usize = SSD_KV_DISK_RECORD_BYTES;
/// Number of F32 scale values per 4-token KV slot (`2 heads * 4 tokens * 2 (K+V) = 16`).
pub const SSD_KV_SCALE_COUNT_PER_SLOT: usize = SSD_KV_NUM_HEADS * SSD_KV_PAGE_TOKENS * 2;
/// GPU hot-slot byte footprint (`K + V + K_scales + V_scales` = `4,160` B) and
/// legacy packed 4-token record size for `LayerKVPool::read_page_layer_split_4tok`.
pub const SSD_KV_RECORD_BYTES: usize =
    SSD_KV_K_SLOT_BYTES + SSD_KV_V_SLOT_BYTES + 2 * SSD_KV_SCALE_SLOT_BYTES;
pub const SSD_KV_INDEX_ROWS_PER_PAGE: usize = 8;
pub const SSD_KV_INDEX_DIM: usize = 128;
/// Byte size of one 8-row BF16 index page (`2,048` B = `256` B/block).
pub const SSD_KV_INDEX_PAGE_BYTES: usize = SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_INDEX_DIM * 2;
/// Explicit alias for one 8-row BF16 index page (`2,048` B).
pub const SSD_KV_INDEX_PAGE_BYTES_BF16: usize = SSD_KV_INDEX_PAGE_BYTES;
/// Byte size of one 8-row FP8 E4M3FN index page (`1,024` B = `128` B/block).
pub const SSD_KV_INDEX_PAGE_BYTES_FP8: usize = SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_INDEX_DIM;

/// On-GPU / on-SSD storage format for 4-token SSD-tiered KV slots and 8-row
/// index pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsdKvFormat {
    /// Metal: K `[2, 4, 256]` i8 + V `[2, 4, 256]` i8 + KS `[2, 4]` f32 + VS `[2, 4]` f32 = 4,160 B;
    /// index BF16 `[8, 128]` = 2,048 B.
    Int8,
    /// CUDA SM>=12: K `[2, 4, 128]` u8 + V `[2, 4, 128]` u8 + KS `[2, 4, 16]` u8 + VS `[2, 4, 16]` u8 = 2,304 B;
    /// index FP8 `[8, 128]` u8 = 1,024 B.
    Nvfp4,
    /// CUDA SM>=8: K `[2, 4, 256]` bf16 + V `[2, 4, 256]` bf16 = 8,192 B (no scales);
    /// index BF16 `[8, 128]` = 2,048 B.
    Bf16,
}

impl SsdKvFormat {
    /// Packed host/SSD record size in bytes for one 4-token KV slot.
    pub const fn record_bytes(self) -> usize {
        self.k_slot_bytes() + self.v_slot_bytes() + 2 * self.scale_slot_bytes()
    }

    /// Key plane bytes for one 4-token slot (`[2, 4, row_bytes]`).
    pub const fn k_slot_bytes(self) -> usize {
        SSD_KV_NUM_HEADS * SSD_KV_PAGE_TOKENS * self.kv_row_bytes()
    }

    /// Value plane bytes for one 4-token slot (`[2, 4, row_bytes]`).
    pub const fn v_slot_bytes(self) -> usize {
        self.k_slot_bytes()
    }

    /// Scale plane bytes per side (K or V) for one 4-token slot (`0` when scaleless).
    pub const fn scale_slot_bytes(self) -> usize {
        SSD_KV_NUM_HEADS * SSD_KV_PAGE_TOKENS * self.scale_row_bytes()
    }

    /// Whether this format carries separate K/V scale planes.
    pub const fn has_scales(self) -> bool {
        self.scale_slot_bytes() > 0
    }

    /// Byte size of one `[8, 128]` index page.
    pub const fn index_page_bytes(self) -> usize {
        match self {
            Self::Int8 | Self::Bf16 => SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_INDEX_DIM * 2,
            Self::Nvfp4 => SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_INDEX_DIM,
        }
    }

    /// Whether this format stores its index plane as 1-byte FP8 E4M3 elements.
    pub const fn index_is_fp8(self) -> bool {
        matches!(self, Self::Nvfp4)
    }

    /// Matching `MetalDtype` for the K/V data planes.
    pub const fn metal_dtype(self) -> MetalDtype {
        match self {
            Self::Int8 => MetalDtype::Int8,
            Self::Nvfp4 => MetalDtype::Nvfp4,
            Self::Bf16 => MetalDtype::BFloat16,
        }
    }

    /// Matching `MetalDtype` for the index plane.
    pub const fn index_metal_dtype(self) -> MetalDtype {
        match self {
            Self::Int8 | Self::Bf16 => MetalDtype::BFloat16,
            Self::Nvfp4 => MetalDtype::Fp8E4M3,
        }
    }

    /// Byte size of one `(head, token)` K or V row.
    pub const fn kv_row_bytes(self) -> usize {
        match self {
            Self::Int8 => SSD_KV_HEAD_DIM,
            Self::Nvfp4 => SSD_KV_HEAD_DIM / 2,
            Self::Bf16 => SSD_KV_HEAD_DIM * 2,
        }
    }

    /// Byte size of one `(head, token)` K or V scale row (`0` when scaleless).
    pub const fn scale_row_bytes(self) -> usize {
        match self {
            Self::Int8 => 4,
            Self::Nvfp4 => SSD_KV_HEAD_DIM / 16,
            Self::Bf16 => 0,
        }
    }

    /// Byte offset of V inside a packed 4-token record.
    pub const fn v_record_offset(self) -> usize {
        self.k_slot_bytes()
    }

    /// Byte offset of K scales inside a packed 4-token record.
    pub const fn k_scale_record_offset(self) -> usize {
        self.k_slot_bytes() + self.v_slot_bytes()
    }

    /// Byte offset of V scales inside a packed 4-token record.
    pub const fn v_scale_record_offset(self) -> usize {
        self.k_slot_bytes() + self.v_slot_bytes() + self.scale_slot_bytes()
    }
}

const _: () = {
    assert!(SSD_KV_K_SLOT_BYTES == 2048);
    assert!(SSD_KV_V_SLOT_BYTES == 2048);
    assert!(SSD_KV_SCALE_SLOT_BYTES == 32);
    assert!(SSD_KV_DISK_RECORD_BYTES == 4096);
    assert!(SSD_KV_SLOT_KV_BYTES == 4096);
    assert!(SSD_KV_SCALE_COUNT_PER_SLOT == 16);
    assert!(SSD_KV_RECORD_BYTES == 4160);
    assert!(SSD_KV_INDEX_PAGE_BYTES == 2048);
    assert!(SSD_KV_INDEX_PAGE_BYTES_BF16 == 2048);
    assert!(SSD_KV_INDEX_PAGE_BYTES_FP8 == 1024);

    assert!(SsdKvFormat::Int8.k_slot_bytes() == 2048);
    assert!(SsdKvFormat::Int8.v_slot_bytes() == 2048);
    assert!(SsdKvFormat::Int8.scale_slot_bytes() == 32);
    assert!(SsdKvFormat::Int8.record_bytes() == 4160);
    assert!(SsdKvFormat::Int8.has_scales());
    assert!(SsdKvFormat::Int8.index_page_bytes() == 2048);
    assert!(!SsdKvFormat::Int8.index_is_fp8());

    assert!(SsdKvFormat::Nvfp4.k_slot_bytes() == 1024);
    assert!(SsdKvFormat::Nvfp4.v_slot_bytes() == 1024);
    assert!(SsdKvFormat::Nvfp4.scale_slot_bytes() == 128);
    assert!(SsdKvFormat::Nvfp4.record_bytes() == 2304);
    assert!(SsdKvFormat::Nvfp4.has_scales());
    assert!(SsdKvFormat::Nvfp4.index_page_bytes() == 1024);
    assert!(SsdKvFormat::Nvfp4.index_is_fp8());

    assert!(SsdKvFormat::Bf16.k_slot_bytes() == 4096);
    assert!(SsdKvFormat::Bf16.v_slot_bytes() == 4096);
    assert!(SsdKvFormat::Bf16.scale_slot_bytes() == 0);
    assert!(SsdKvFormat::Bf16.record_bytes() == 8192);
    assert!(!SsdKvFormat::Bf16.has_scales());
    assert!(SsdKvFormat::Bf16.index_page_bytes() == 2048);
    assert!(!SsdKvFormat::Bf16.index_is_fp8());
};

/// Exact IEEE-754 round-to-nearest-even `f32 -> bf16` (`u16` bits).
///
/// Preserves `±0.0`, `±Inf`, subnormals, and quietens NaN payloads so a NaN
/// with low-only payload bits never truncates to `±Inf`.
#[inline]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = bits & 0x7F80_0000;
    let mant = bits & 0x007F_FFFF;
    if exp == 0x7F80_0000 {
        if mant != 0 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Exact lossless `bf16` (`u16` bits) `-> f32` widening.
#[inline]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Exact round-to-nearest-even FP8 E4M3FN encoder matching Metal
/// `qwen4_fp8_e4m3_encode` (`qwen4_sparse_qsa.metal` / `mlx_kv_store_metal.cpp`):
/// - NaN (positive or negative) -> `0x00` (never emits `0x7F`/`0xFF`)
/// - Finite clamp to `[-448.0, 448.0]` (`+Inf -> 0x7E`, `-Inf -> 0xFE`)
/// - Exact round-to-nearest-even across normals and subnormals
/// - Zero magnitude (including `-0.0` and negative underflow) -> `0x00`
#[inline]
pub fn f32_to_fp8_e4m3_rne(v: f32) -> u8 {
    const FP8_MAX: u32 = 543u32 << 21; // 448.0f (0x43E0_0000)
    const DENORM_MASK: u32 = 141u32 << 23; // 2^14   (0x4680_0000)
    let mut f_bits = v.to_bits();
    let sign = f_bits & 0x8000_0000;
    f_bits ^= sign;
    if f_bits > 0x7F80_0000 {
        return 0x00;
    }
    let bits: u8 = if f_bits >= FP8_MAX {
        0x7E
    } else if f_bits < (121u32 << 23) {
        let added = f32::from_bits(f_bits) + f32::from_bits(DENORM_MASK);
        (added.to_bits().wrapping_sub(DENORM_MASK)) as u8
    } else {
        let mant_odd = ((f_bits >> 20) & 1) as u8;
        f_bits = f_bits.wrapping_add(((7u32.wrapping_sub(127)) << 23).wrapping_add(0x7_FFFF));
        f_bits = f_bits.wrapping_add(u32::from(mant_odd));
        (f_bits >> 20) as u8
    };
    if bits == 0 {
        0x00
    } else {
        bits | ((sign >> 24) as u8)
    }
}

const fn compute_fp8_e4m3_to_bf16_lut() -> [u16; 256] {
    let mut lut = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let sign = ((b as u16) & 0x80) << 8;
        let exp = (b >> 3) & 0x0F;
        let mant = b & 0x07;
        lut[i] = if exp == 0 && mant == 0 {
            sign
        } else if exp == 0 {
            // Subnormal: mant * 2^-9, normalize into BF16 normal.
            let mut m = mant as u16;
            let mut e: u16 = 121; // 127 - 6
            while (m & 0x08) == 0 {
                m <<= 1;
                e -= 1;
            }
            let bf16_mant = (m & 0x07) << 4;
            sign | (e << 7) | bf16_mant
        } else if exp == 0x0F && mant == 0x07 {
            // E4M3FN NaN -> canonical BF16 qNaN.
            sign | 0x7FC0
        } else {
            let bf16_exp = (exp as u16) + 120; // 127 - 7
            let bf16_mant = (mant as u16) << 4;
            sign | (bf16_exp << 7) | bf16_mant
        };
        i += 1;
    }
    lut
}

/// Exact 256-entry FP8 E4M3FN -> BF16 bits lookup table.
pub const FP8_E4M3_TO_BF16_BITS: [u16; 256] = compute_fp8_e4m3_to_bf16_lut();

/// Exact FP8 E4M3FN byte -> BF16 `u16` bits decode via 256-entry LUT.
#[inline]
pub const fn fp8_e4m3_to_bf16_bits(bits: u8) -> u16 {
    FP8_E4M3_TO_BF16_BITS[bits as usize]
}

/// Exact FP8 E4M3FN byte -> `f32` decode via 256-entry LUT.
#[inline]
pub const fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    bf16_to_f32(FP8_E4M3_TO_BF16_BITS[bits as usize])
}

/// Quantize one 8-row BF16 index page (`2,048` B = 1,024 little-endian BF16 values)
/// into one 8-row FP8 E4M3FN index page (`1,024` B) using exact RNE matching Metal.
pub fn quantize_bf16_index_page_to_fp8(
    bf16_src: &[u8; SSD_KV_INDEX_PAGE_BYTES_BF16],
    fp8_dst: &mut [u8; SSD_KV_INDEX_PAGE_BYTES_FP8],
) {
    for (i, dst) in fp8_dst.iter_mut().enumerate() {
        let bits = u16::from_le_bytes([bf16_src[2 * i], bf16_src[2 * i + 1]]);
        *dst = f32_to_fp8_e4m3_rne(bf16_to_f32(bits));
    }
}

/// Dequantize a slice of FP8 E4M3FN index bytes into BF16 `u16` bits.
pub fn dequantize_fp8_index_bytes_to_bf16_bits(fp8_src: &[u8], bf16_dst: &mut [u16]) {
    debug_assert_eq!(fp8_src.len(), bf16_dst.len());
    for (&b, dst) in fp8_src.iter().zip(bf16_dst.iter_mut()) {
        *dst = FP8_E4M3_TO_BF16_BITS[b as usize];
    }
}

/// Byte size of one 8-row index page for `index_dtype`, or `Err` if unsupported.
pub fn index_page_bytes_for_dtype(index_dtype: MetalDtype) -> Result<usize, String> {
    match index_dtype {
        MetalDtype::BFloat16 => Ok(SSD_KV_INDEX_PAGE_BYTES_BF16),
        MetalDtype::Fp8E4M3 => Ok(SSD_KV_INDEX_PAGE_BYTES_FP8),
        other => Err(format!(
            "SsdKvPlanes: unsupported index_dtype {other:?}; expected BFloat16 or Fp8E4M3"
        )),
    }
}

/// Returns `true` when this host supports [`SsdKvPlanes`] (macOS with a
/// unified-memory Metal device and MLX Metal buffer extraction available, or
/// non-macOS with CUDA available).
pub fn is_supported() -> bool {
    #[cfg(target_os = "macos")]
    {
        static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            metal::Device::system_default().is_some_and(|d| d.has_unified_memory())
                && crate::metal::is_metal_extraction_supported()
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        // SAFETY: `mlx_cuda_is_available` catches C++ exceptions internally.
        unsafe { mlx_sys::mlx_cuda_is_available() }
    }
}

/// Returns `true` when this host supports [`SsdKvPlanes`] in `format`.
pub fn is_supported_for(format: SsdKvFormat) -> bool {
    if !is_supported() {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        matches!(format, SsdKvFormat::Int8)
    }
    #[cfg(not(target_os = "macos"))]
    {
        matches!(format, SsdKvFormat::Nvfp4 | SsdKvFormat::Bf16)
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static FAIL_EXIT_LAYER_PREFILL_AT_LAYER: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// RAII guard restoring the thread-local fault-injection layer index for
/// [`SsdKvPlanes::exit_layer_prefill`] on drop.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub struct ExitLayerPrefillFailGuard(Option<usize>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for ExitLayerPrefillFailGuard {
    fn drop(&mut self) {
        FAIL_EXIT_LAYER_PREFILL_AT_LAYER.with(|cell| cell.set(self.0));
    }
}

/// Inject a deterministic allocation failure at `fail_layer` inside
/// [`SsdKvPlanes::exit_layer_prefill`] on the current thread until the
/// returned guard is dropped.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn scoped_fail_exit_layer_prefill_at_layer(
    fail_layer: Option<usize>,
) -> ExitLayerPrefillFailGuard {
    let prev = FAIL_EXIT_LAYER_PREFILL_AT_LAYER.with(|cell| cell.replace(fail_layer));
    ExitLayerPrefillFailGuard(prev)
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{
        SSD_KV_DISK_RECORD_BYTES, SSD_KV_HEAD_DIM, SSD_KV_INDEX_DIM, SSD_KV_INDEX_PAGE_BYTES,
        SSD_KV_INDEX_ROWS_PER_PAGE, SSD_KV_K_SLOT_BYTES, SSD_KV_NUM_HEADS, SSD_KV_PAGE_TOKENS,
        SSD_KV_RECORD_BYTES, SSD_KV_SCALE_COUNT_PER_SLOT, SSD_KV_SCALE_SLOT_BYTES,
        SSD_KV_V_SLOT_BYTES, SsdKvFormat, f32_to_bf16_rne, index_page_bytes_for_dtype,
    };
    use crate::live_pool_bytes::TrackedMetalBuffer;
    use crate::metal::MetalDtype;
    use metal::{BufferRef, Device, MTLResourceOptions};
    use std::sync::Arc;

    const RECORD_K_OFFSET: usize = 0;
    const RECORD_V_OFFSET: usize = SSD_KV_K_SLOT_BYTES;
    const RECORD_K_SCALE_OFFSET: usize = RECORD_V_OFFSET + SSD_KV_V_SLOT_BYTES;
    const RECORD_V_SCALE_OFFSET: usize = RECORD_K_SCALE_OFFSET + SSD_KV_SCALE_SLOT_BYTES;

    const _: () = assert!(RECORD_V_SCALE_OFFSET + SSD_KV_SCALE_SLOT_BYTES == SSD_KV_RECORD_BYTES);
    const _: () = assert!(RECORD_V_OFFSET + SSD_KV_V_SLOT_BYTES == SSD_KV_DISK_RECORD_BYTES);

    /// `BridgeDType` integer codes from `crates/mlx-sys/src/common/mlx_common.h`.
    const BRIDGE_DTYPE_FLOAT32: i32 = 0;
    const BRIDGE_DTYPE_INT32: i32 = 1;
    const BRIDGE_DTYPE_BFLOAT16: i32 = 3;
    const BRIDGE_DTYPE_UINT8: i32 = 5;
    const BRIDGE_DTYPE_INT8: i32 = 6;

    struct SsdLayerKvBuffers {
        key: TrackedMetalBuffer,
        value: TrackedMetalBuffer,
        k_scales: TrackedMetalBuffer,
        v_scales: TrackedMetalBuffer,
    }

    impl SsdLayerKvBuffers {
        fn buffers(&self) -> [&BufferRef; 4] {
            [&*self.key, &*self.value, &*self.k_scales, &*self.v_scales]
        }
    }

    struct SsdLayerBuffers {
        kv: Option<SsdLayerKvBuffers>,
        index: TrackedMetalBuffer,
    }

    struct PrefillWindowBuffers {
        slots: Vec<SsdLayerKvBuffers>,
        window_slots: u32,
    }

    /// Unified-memory `StorageModeShared` GPU plane backing for SSD-tiered 4-token
    /// KV blocks and 8-row BF16 or FP8 E4M3FN index pages across all transformer layers.
    pub struct SsdKvPlanes {
        // Declared before `layers` and `prefill_window` so residency ends before
        // the buffers' Rust retains are released on Drop.
        residency: Option<Arc<crate::residency::PoolResidency>>,
        layers: Vec<SsdLayerBuffers>,
        prefill_window: Option<PrefillWindowBuffers>,
        hot_slots: u32,
        num_idx_pages: u32,
        index_dtype: MetalDtype,
        index_page_bytes: usize,
    }

    // SAFETY: `metal::Buffer` and `PoolResidency` are thread-safe (`Send + Sync`);
    // callers synchronize GPU work and ensure concurrent CPU writers touch
    // strictly disjoint `(layer, slot)` / `(layer, page_idx)` regions.
    unsafe impl Send for SsdKvPlanes {}
    unsafe impl Sync for SsdKvPlanes {}

    fn alloc_zeroed_shared(
        device: &Device,
        layer: usize,
        name: &str,
        len_u64: u64,
        len_usize: usize,
    ) -> Result<TrackedMetalBuffer, String> {
        alloc_zeroed_shared_with_counter(device, layer, name, len_u64, len_usize, None)
    }

    fn alloc_zeroed_shared_with_counter(
        device: &Device,
        layer: usize,
        name: &str,
        len_u64: u64,
        len_usize: usize,
        extra_counter: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
    ) -> Result<TrackedMetalBuffer, String> {
        let buf = device
            .try_new_buffer(len_u64, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                format!(
                    "SsdKvPlanes::new: layer {layer}: Metal failed to allocate {name} buffer \
                     ({len_u64} bytes)"
                )
            })?;
        let tracked = TrackedMetalBuffer::new_with_extra_counter(buf, extra_counter);
        if tracked.length() < len_u64 {
            return Err(format!(
                "SsdKvPlanes::new: layer {layer}: {name} buffer length {} < requested {len_u64}",
                tracked.length()
            ));
        }
        let ptr = tracked.contents().cast::<u8>();
        if ptr.is_null() {
            return Err(format!(
                "SsdKvPlanes::new: layer {layer}: {name} buffer returned null contents pointer"
            ));
        }
        // SAFETY: `tracked` wraps a freshly allocated `StorageModeShared`
        // buffer exclusively owned here; `ptr` is non-null and
        // `tracked.length() >= len_u64 == len_usize`.
        unsafe {
            std::ptr::write_bytes(ptr, 0, len_usize);
        }
        Ok(tracked)
    }

    fn checked_slot_ptr(
        buffer: &BufferRef,
        index: u32,
        slot_bytes: usize,
        context: &str,
    ) -> Result<*mut u8, String> {
        let offset = (index as usize)
            .checked_mul(slot_bytes)
            .ok_or_else(|| format!("{context}: index {index} byte offset overflows usize"))?;
        let end = offset
            .checked_add(slot_bytes)
            .ok_or_else(|| format!("{context}: index {index} byte range overflows usize"))?;
        let allocated = usize::try_from(buffer.length()).map_err(|_| {
            format!(
                "{context}: buffer length {} overflows usize",
                buffer.length()
            )
        })?;
        if end > allocated {
            return Err(format!(
                "{context}: index {index} range {offset}..{end} exceeds buffer length {allocated}"
            ));
        }
        let base = buffer.contents().cast::<u8>();
        if base.is_null() {
            return Err(format!(
                "{context}: Metal buffer returned null contents pointer"
            ));
        }
        // SAFETY: `offset + slot_bytes <= allocated` within a valid Metal buffer allocation.
        Ok(unsafe { base.add(offset) })
    }

    fn wrap_metal_buffer_view(
        buffer: &TrackedMetalBuffer,
        dims: &[i64],
        dtype_code: i32,
        context: &str,
    ) -> Result<*mut mlx_sys::mlx_array, String> {
        buffer.wrap_mlx_array_view(dims, dtype_code, context)
    }

    fn kv_plane_byte_sizes(slots: u32, context: &str) -> Result<(u64, usize, u64, usize), String> {
        let kv_bytes_u64 = u64::from(slots)
            .checked_mul(SSD_KV_K_SLOT_BYTES as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: KV buffer size overflows u64 (slots={slots} x {SSD_KV_K_SLOT_BYTES})"
                )
            })?;
        let kv_bytes = usize::try_from(kv_bytes_u64)
            .map_err(|_| format!("{context}: KV buffer size {kv_bytes_u64} overflows usize"))?;
        let scale_bytes_u64 = u64::from(slots)
            .checked_mul(SSD_KV_SCALE_SLOT_BYTES as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: scale buffer size overflows u64 \
                     (slots={slots} x {SSD_KV_SCALE_SLOT_BYTES})"
                )
            })?;
        let scale_bytes = usize::try_from(scale_bytes_u64).map_err(|_| {
            format!("{context}: scale buffer size {scale_bytes_u64} overflows usize")
        })?;
        Ok((kv_bytes_u64, kv_bytes, scale_bytes_u64, scale_bytes))
    }

    fn alloc_kv_buffers(
        device: &Device,
        layer: usize,
        kv_bytes_u64: u64,
        kv_bytes: usize,
        scale_bytes_u64: u64,
        scale_bytes: usize,
    ) -> Result<SsdLayerKvBuffers, String> {
        let key = alloc_zeroed_shared(device, layer, "key", kv_bytes_u64, kv_bytes)?;
        let value = alloc_zeroed_shared(device, layer, "value", kv_bytes_u64, kv_bytes)?;
        let k_scales =
            alloc_zeroed_shared(device, layer, "k_scales", scale_bytes_u64, scale_bytes)?;
        let v_scales =
            alloc_zeroed_shared(device, layer, "v_scales", scale_bytes_u64, scale_bytes)?;
        Ok(SsdLayerKvBuffers {
            key,
            value,
            k_scales,
            v_scales,
        })
    }

    impl SsdKvPlanes {
        /// Allocate zero-initialized `StorageModeShared` KV, scale, and BF16 index
        /// buffers for every layer and wire them into `PoolResidency` on a
        /// best-effort basis using the host's default format ([`SsdKvFormat::Int8`]).
        pub fn new(num_layers: usize, hot_slots: u32, num_idx_pages: u32) -> Result<Self, String> {
            Self::new_with_format(num_layers, hot_slots, num_idx_pages, SsdKvFormat::Int8)
        }

        /// Allocate zero-initialized `StorageModeShared` KV, scale, and index
        /// buffers for every layer in `format` and wire them into
        /// `PoolResidency` on a best-effort basis.
        pub fn new_with_format(
            num_layers: usize,
            hot_slots: u32,
            num_idx_pages: u32,
            format: SsdKvFormat,
        ) -> Result<Self, String> {
            Self::new_with_format_and_index_dtype(
                num_layers,
                hot_slots,
                num_idx_pages,
                format,
                format.index_metal_dtype(),
            )
        }

        /// Allocate zero-initialized `StorageModeShared` KV, scale, and index
        /// buffers (`MetalDtype::BFloat16` = `2,048 B/page` or
        /// `MetalDtype::Fp8E4M3` = `1,024 B/page`) for every layer and wire them
        /// into `PoolResidency` on a best-effort basis.
        pub fn new_with_index_dtype(
            num_layers: usize,
            hot_slots: u32,
            num_idx_pages: u32,
            index_dtype: MetalDtype,
        ) -> Result<Self, String> {
            Self::new_with_format_and_index_dtype(
                num_layers,
                hot_slots,
                num_idx_pages,
                SsdKvFormat::Int8,
                index_dtype,
            )
        }

        /// Allocate zero-initialized `StorageModeShared` KV, scale, and index
        /// buffers for every layer in `format` with explicit `index_dtype` and
        /// wire them into `PoolResidency` on a best-effort basis.
        pub fn new_with_format_and_index_dtype(
            num_layers: usize,
            hot_slots: u32,
            num_idx_pages: u32,
            format: SsdKvFormat,
            index_dtype: MetalDtype,
        ) -> Result<Self, String> {
            if format != SsdKvFormat::Int8 {
                return Err(format!(
                    "SsdKvPlanes::new_with_format: format {format:?} is not supported on macOS \
                     Metal (only SsdKvFormat::Int8 is supported)"
                ));
            }
            if num_layers == 0 {
                return Err("SsdKvPlanes::new: num_layers must be > 0".to_string());
            }
            if hot_slots == 0 {
                return Err("SsdKvPlanes::new: hot_slots must be > 0".to_string());
            }
            if num_idx_pages == 0 {
                return Err("SsdKvPlanes::new: num_idx_pages must be > 0".to_string());
            }
            let index_page_bytes = index_page_bytes_for_dtype(index_dtype)?;

            let (kv_bytes_u64, kv_bytes, scale_bytes_u64, scale_bytes) =
                kv_plane_byte_sizes(hot_slots, "SsdKvPlanes::new")?;

            let index_bytes_u64 = u64::from(num_idx_pages)
                .checked_mul(index_page_bytes as u64)
                .ok_or_else(|| {
                    format!(
                        "SsdKvPlanes::new: index buffer size overflows u64 \
                         (num_idx_pages={num_idx_pages} x {index_page_bytes})"
                    )
                })?;
            let index_bytes = usize::try_from(index_bytes_u64).map_err(|_| {
                format!("SsdKvPlanes::new: index buffer size {index_bytes_u64} overflows usize")
            })?;

            let per_layer_bytes = kv_bytes_u64
                .checked_mul(2)
                .and_then(|v| v.checked_add(scale_bytes_u64.checked_mul(2)?))
                .and_then(|v| v.checked_add(index_bytes_u64))
                .ok_or_else(|| "SsdKvPlanes::new: per-layer byte size overflows u64".to_string())?;
            let _total_bytes = per_layer_bytes
                .checked_mul(num_layers as u64)
                .ok_or_else(|| {
                    format!(
                        "SsdKvPlanes::new: total byte size overflows u64 \
                         ({per_layer_bytes} bytes x {num_layers} layers)"
                    )
                })?;

            let device = Device::system_default()
                .ok_or_else(|| "SsdKvPlanes::new: no Metal device found".to_string())?;
            if !device.has_unified_memory() {
                return Err(
                    "SsdKvPlanes::new: Metal device does not have unified memory".to_string(),
                );
            }

            let mut layers = Vec::new();
            layers.try_reserve_exact(num_layers).map_err(|_| {
                format!("SsdKvPlanes::new: failed to reserve layer table for {num_layers} layers")
            })?;

            for layer in 0..num_layers {
                let kv = alloc_kv_buffers(
                    &device,
                    layer,
                    kv_bytes_u64,
                    kv_bytes,
                    scale_bytes_u64,
                    scale_bytes,
                )?;
                let index =
                    alloc_zeroed_shared(&device, layer, "index", index_bytes_u64, index_bytes)?;
                layers.push(SsdLayerBuffers {
                    kv: Some(kv),
                    index,
                });
            }

            let clock = Arc::clone(crate::residency::clock());
            let residency = match crate::residency::PoolResidency::new(&device, clock) {
                Ok(residency) => {
                    let mut buffers: Vec<&BufferRef> = Vec::with_capacity(num_layers * 5);
                    for layer in &layers {
                        if let Some(ref kv) = layer.kv {
                            buffers.extend(kv.buffers());
                        }
                        buffers.push(&*layer.index);
                    }
                    residency.add_all(&buffers);
                    let resident: Arc<dyn crate::residency::Resident> =
                        Arc::<crate::residency::PoolResidency>::clone(&residency);
                    crate::residency::register(Arc::downgrade(&resident));
                    Some(residency)
                }
                Err(error) => {
                    tracing::warn!("SsdKvPlanes stays unwired: {error}");
                    None
                }
            };

            Ok(Self {
                residency,
                layers,
                prefill_window: None,
                hot_slots,
                num_idx_pages,
                index_dtype,
                index_page_bytes,
            })
        }

        fn layer(&self, layer: usize, context: &str) -> Result<&SsdLayerBuffers, String> {
            self.layers.get(layer).ok_or_else(|| {
                format!(
                    "{context}: layer {layer} out of range (num_layers = {})",
                    self.layers.len()
                )
            })
        }

        fn kv_buffers_and_slots(
            &self,
            layer: usize,
            context: &str,
        ) -> Result<(&SsdLayerKvBuffers, u32), String> {
            let layer_bufs = self.layer(layer, context)?;
            if let Some(ref win) = self.prefill_window {
                let idx = layer % win.slots.len();
                return Ok((&win.slots[idx], win.window_slots));
            }
            let kv = layer_bufs
                .kv
                .as_ref()
                .ok_or_else(|| format!("{context}: layer {layer} KV buffers are not allocated"))?;
            Ok((kv, self.hot_slots))
        }

        /// Enter zero-extra-RAM layer-grouped prefill mode by releasing all
        /// per-layer KV+scale buffers FIRST (keeping index buffers intact) and
        /// allocating `width` shared window KV+scale buffers of `window_slots`
        /// slots each (`width * window_slots <= num_layers * hot_slots`).
        ///
        /// Callers MUST ensure no GPU command buffer or external MLX view still
        /// references the per-layer KV buffers before calling this method.
        pub fn enter_layer_prefill(
            &mut self,
            width: usize,
            window_slots: u32,
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::enter_layer_prefill";
            if self.prefill_window.is_some() {
                return Err(format!("{CTX}: already in layer prefill mode"));
            }
            let num_layers = self.layers.len();
            if width == 0 || width > num_layers {
                return Err(format!("{CTX}: width {width} must be in 1..={num_layers}"));
            }
            if window_slots == 0 {
                return Err(format!("{CTX}: window_slots must be > 0"));
            }
            let requested_slots = (width as u64)
                .checked_mul(u64::from(window_slots))
                .ok_or_else(|| format!("{CTX}: width * window_slots overflows u64"))?;
            let max_total_slots = (num_layers as u64)
                .checked_mul(u64::from(self.hot_slots))
                .ok_or_else(|| format!("{CTX}: num_layers * hot_slots overflows u64"))?;
            if requested_slots > max_total_slots {
                return Err(format!(
                    "{CTX}: width * window_slots ({requested_slots}) exceeds \
                     num_layers * hot_slots ({max_total_slots})"
                ));
            }

            let (kv_bytes_u64, kv_bytes, scale_bytes_u64, scale_bytes) =
                kv_plane_byte_sizes(window_slots, CTX)?;
            let device =
                Device::system_default().ok_or_else(|| format!("{CTX}: no Metal device found"))?;
            if !device.has_unified_memory() {
                return Err(format!("{CTX}: Metal device does not have unified memory"));
            }

            // 1. Remove per-layer KV buffers from `PoolResidency` BEFORE dropping
            //    them so `MTLResidencySet` releases its retains immediately.
            if let Some(ref residency) = self.residency {
                let old_bufs: Vec<&BufferRef> = self
                    .layers
                    .iter()
                    .filter_map(|l| l.kv.as_ref())
                    .flat_map(SsdLayerKvBuffers::buffers)
                    .collect();
                if !old_bufs.is_empty() {
                    residency.swap(&old_bufs, &[]);
                }
            }
            for layer in &mut self.layers {
                layer.kv = None;
            }

            // 2. Allocate `width` window KV+scale buffers of `window_slots` each.
            let mut slots = Vec::new();
            let alloc_res = (|| -> Result<(), String> {
                slots.try_reserve_exact(width).map_err(|_| {
                    format!("{CTX}: failed to reserve prefill window table for width {width}")
                })?;
                for slot_idx in 0..width {
                    slots.push(alloc_kv_buffers(
                        &device,
                        slot_idx,
                        kv_bytes_u64,
                        kv_bytes,
                        scale_bytes_u64,
                        scale_bytes,
                    )?);
                }
                Ok(())
            })();

            if let Err(err) = alloc_res {
                drop(slots);
                // Best-effort restore of normal per-layer buffers on allocation failure.
                let _ = self.exit_layer_prefill();
                return Err(err);
            }

            if let Some(ref residency) = self.residency {
                let new_bufs: Vec<&BufferRef> =
                    slots.iter().flat_map(SsdLayerKvBuffers::buffers).collect();
                residency.add_all(&new_bufs);
            }

            self.prefill_window = Some(PrefillWindowBuffers {
                slots,
                window_slots,
            });
            Ok(())
        }

        /// Exit layer-grouped prefill mode by dropping the shared prefill window
        /// buffers FIRST and reallocating all `num_layers` per-layer KV+scale
        /// buffers of `hot_slots` each (preserving all index buffers).
        ///
        /// Allocation is atomic with respect to `self.layers`: all missing
        /// per-layer buffers are allocated into a local `Vec` before any are
        /// installed into `self.layers` or registered with `PoolResidency`.
        /// On mid-loop allocation failure, partial allocations are dropped
        /// cleanly and `live_kv_pool_bytes()` stays exact.
        ///
        /// Idempotent when already in normal per-layer mode. Callers MUST ensure
        /// no GPU command buffer or external MLX view still references the
        /// prefill window buffers before calling this method.
        pub fn exit_layer_prefill(&mut self) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::exit_layer_prefill";
            if self.has_all_normal_kv_planes() {
                return Ok(());
            }

            let (kv_bytes_u64, kv_bytes, scale_bytes_u64, scale_bytes) =
                kv_plane_byte_sizes(self.hot_slots, CTX)?;
            let device =
                Device::system_default().ok_or_else(|| format!("{CTX}: no Metal device found"))?;
            if !device.has_unified_memory() {
                return Err(format!("{CTX}: Metal device does not have unified memory"));
            }

            // 1. Remove prefill window buffers from `PoolResidency` and drop FIRST.
            if let Some(ref win) = self.prefill_window
                && let Some(ref residency) = self.residency
            {
                let old_bufs: Vec<&BufferRef> = win
                    .slots
                    .iter()
                    .flat_map(SsdLayerKvBuffers::buffers)
                    .collect();
                if !old_bufs.is_empty() {
                    residency.swap(&old_bufs, &[]);
                }
            }
            self.prefill_window = None;

            // 2. Allocate ALL missing per-layer KV+scale buffers into a local
            //    Vec FIRST so any allocation error drops partial buffers cleanly
            //    without leaving `self.layers` half-installed.
            let missing_count = self.layers.iter().filter(|l| l.kv.is_none()).count();
            let mut newly_allocated: Vec<(usize, SsdLayerKvBuffers)> =
                Vec::with_capacity(missing_count);
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if layer.kv.is_none() {
                    #[cfg(any(test, feature = "test-hooks"))]
                    if super::FAIL_EXIT_LAYER_PREFILL_AT_LAYER
                        .with(|cell| cell.get() == Some(layer_idx))
                    {
                        return Err(format!(
                            "{CTX}: injected Metal allocation failure at layer {layer_idx}"
                        ));
                    }
                    let kv = alloc_kv_buffers(
                        &device,
                        layer_idx,
                        kv_bytes_u64,
                        kv_bytes,
                        scale_bytes_u64,
                        scale_bytes,
                    )?;
                    newly_allocated.push((layer_idx, kv));
                }
            }

            // 3. Install all newly allocated buffers and register with `PoolResidency`.
            let mut installed_layers: Vec<usize> = Vec::with_capacity(newly_allocated.len());
            for (layer_idx, kv) in newly_allocated {
                self.layers[layer_idx].kv = Some(kv);
                installed_layers.push(layer_idx);
            }
            if let Some(ref residency) = self.residency
                && !installed_layers.is_empty()
            {
                let new_bufs: Vec<&BufferRef> = installed_layers
                    .iter()
                    .filter_map(|&idx| self.layers[idx].kv.as_ref())
                    .flat_map(SsdLayerKvBuffers::buffers)
                    .collect();
                residency.add_all(&new_bufs);
            }
            Ok(())
        }

        /// Whether this plane set is in normal mode with per-layer KV+scale
        /// buffers allocated for every layer.
        pub fn has_all_normal_kv_planes(&self) -> bool {
            self.prefill_window.is_none() && self.layers.iter().all(|l| l.kv.is_some())
        }

        /// Whether this plane set is currently in layer-grouped prefill mode.
        pub fn is_in_layer_prefill(&self) -> bool {
            self.prefill_window.is_some()
        }

        /// Active prefill window width when in layer-grouped prefill mode.
        pub fn prefill_window_width(&self) -> Option<usize> {
            self.prefill_window.as_ref().map(|w| w.slots.len())
        }

        /// Active KV slot capacity per routed layer (`window_slots` during layer
        /// prefill, `hot_slots` in normal mode).
        pub fn active_kv_slots(&self) -> u32 {
            self.prefill_window
                .as_ref()
                .map_or(self.hot_slots, |w| w.window_slots)
        }

        /// On-GPU storage format of this plane set.
        pub fn format(&self) -> SsdKvFormat {
            SsdKvFormat::Int8
        }

        /// Number of transformer layers backed by this plane set.
        pub fn num_layers(&self) -> usize {
            self.layers.len()
        }

        /// Number of 4-token hot KV slots per layer.
        pub fn hot_slots(&self) -> u32 {
            self.hot_slots
        }

        /// Number of 8-row index pages per layer.
        pub fn num_idx_pages(&self) -> u32 {
            self.num_idx_pages
        }

        /// Resident index plane storage dtype (`BFloat16` or `Fp8E4M3`).
        pub fn index_dtype(&self) -> MetalDtype {
            self.index_dtype
        }

        /// Byte size of one 8-row index page (`2,048` for BF16, `1,024` for FP8 E4M3FN).
        pub fn index_page_bytes(&self) -> usize {
            self.index_page_bytes
        }

        /// Exact sum of `MTLBuffer::length()` across all planes and layers.
        pub fn allocated_bytes(&self) -> u64 {
            let mut total = 0u64;
            for layer in &self.layers {
                total = total.saturating_add(layer.index.length());
                if let Some(ref kv) = layer.kv {
                    for buf in kv.buffers() {
                        total = total.saturating_add(buf.length());
                    }
                }
            }
            if let Some(ref win) = self.prefill_window {
                for kv in &win.slots {
                    for buf in kv.buffers() {
                        total = total.saturating_add(buf.length());
                    }
                }
            }
            total
        }

        /// Alias for [`Self::allocated_bytes`].
        pub fn total_bytes(&self) -> u64 {
            self.allocated_bytes()
        }

        /// Wrap layer `layer`'s K buffer as a zero-copy MLX array view of shape
        /// `[active_slots, 2, 4, 256]` and dtype `Int8`. Caller owns the returned
        /// handle and must free it with `mlx_sys::mlx_array_delete`.
        pub fn key_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let (kv, slots) = self.kv_buffers_and_slots(layer, "SsdKvPlanes::key_array_raw")?;
            let dims = [
                i64::from(slots),
                SSD_KV_NUM_HEADS as i64,
                SSD_KV_PAGE_TOKENS as i64,
                SSD_KV_HEAD_DIM as i64,
            ];
            wrap_metal_buffer_view(
                &kv.key,
                &dims,
                BRIDGE_DTYPE_INT8,
                "SsdKvPlanes::key_array_raw",
            )
        }

        /// Wrap layer `layer`'s V buffer as a zero-copy MLX array view of shape
        /// `[active_slots, 2, 4, 256]` and dtype `Int8`. Caller owns the returned
        /// handle and must free it with `mlx_sys::mlx_array_delete`.
        pub fn value_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let (kv, slots) = self.kv_buffers_and_slots(layer, "SsdKvPlanes::value_array_raw")?;
            let dims = [
                i64::from(slots),
                SSD_KV_NUM_HEADS as i64,
                SSD_KV_PAGE_TOKENS as i64,
                SSD_KV_HEAD_DIM as i64,
            ];
            wrap_metal_buffer_view(
                &kv.value,
                &dims,
                BRIDGE_DTYPE_INT8,
                "SsdKvPlanes::value_array_raw",
            )
        }

        /// Wrap layer `layer`'s `(k_scales, v_scales)` buffers as zero-copy MLX
        /// array views of shape `[active_slots, 2, 4]` and dtype `Float32`. Caller
        /// owns both returned handles and must free them with
        /// `mlx_sys::mlx_array_delete`.
        pub fn scale_arrays_raw(
            &self,
            layer: usize,
        ) -> Result<(*mut mlx_sys::mlx_array, *mut mlx_sys::mlx_array), String> {
            self.opt_scale_arrays_raw(layer)?
                .ok_or_else(|| "SsdKvPlanes::scale_arrays_raw: no scale planes".to_string())
        }

        /// Format-aware optional variant of [`Self::scale_arrays_raw`], returning
        /// `Ok(None)` for scaleless formats such as [`SsdKvFormat::Bf16`].
        pub fn opt_scale_arrays_raw(
            &self,
            layer: usize,
        ) -> Result<Option<(*mut mlx_sys::mlx_array, *mut mlx_sys::mlx_array)>, String> {
            let (kv, slots) = self.kv_buffers_and_slots(layer, "SsdKvPlanes::scale_arrays_raw")?;
            let dims = [
                i64::from(slots),
                SSD_KV_NUM_HEADS as i64,
                SSD_KV_PAGE_TOKENS as i64,
            ];
            let k_arr = wrap_metal_buffer_view(
                &kv.k_scales,
                &dims,
                BRIDGE_DTYPE_FLOAT32,
                "SsdKvPlanes::scale_arrays_raw(k)",
            )?;
            match wrap_metal_buffer_view(
                &kv.v_scales,
                &dims,
                BRIDGE_DTYPE_FLOAT32,
                "SsdKvPlanes::scale_arrays_raw(v)",
            ) {
                Ok(v_arr) => Ok(Some((k_arr, v_arr))),
                Err(err) => {
                    // SAFETY: `k_arr` is uniquely owned here and will not be returned.
                    unsafe {
                        mlx_sys::mlx_array_delete(k_arr);
                    }
                    Err(err)
                }
            }
        }

        /// Wrap layer `layer`'s index buffer as a zero-copy MLX array view of
        /// shape `[num_idx_pages, 8, 128]` and dtype `BFloat16` (or `Uint8`
        /// when `index_dtype == MetalDtype::Fp8E4M3`). Caller owns the returned
        /// handle and must free it with `mlx_sys::mlx_array_delete`.
        pub fn index_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let layer_bufs = self.layer(layer, "SsdKvPlanes::index_array_raw")?;
            let dims = [
                i64::from(self.num_idx_pages),
                SSD_KV_INDEX_ROWS_PER_PAGE as i64,
                SSD_KV_INDEX_DIM as i64,
            ];
            let dtype_code = match self.index_dtype {
                MetalDtype::BFloat16 => BRIDGE_DTYPE_BFLOAT16,
                MetalDtype::Fp8E4M3 => BRIDGE_DTYPE_UINT8,
                other => {
                    return Err(format!(
                        "SsdKvPlanes::index_array_raw: unsupported index_dtype {other:?}"
                    ));
                }
            };
            wrap_metal_buffer_view(
                &layer_bufs.index,
                &dims,
                dtype_code,
                "SsdKvPlanes::index_array_raw",
            )
        }

        /// Read one exact 4,096-byte 4-token KV disk payload (`K | V`) and its
        /// 16 exact F32 scales (`[0..8]` K scales, `[8..16]` V scales) from
        /// `(layer, slot)`.
        ///
        /// # Safety
        ///
        /// Same GPU completion and disjoint-slot CPU synchronization preconditions
        /// as [`Self::read_kv_slot`].
        pub unsafe fn read_kv_slot_to_disk(
            &self,
            layer: usize,
            slot: u32,
            kv_dst: &mut [u8; SSD_KV_DISK_RECORD_BYTES],
            scales_dst: &mut [f32; SSD_KV_SCALE_COUNT_PER_SLOT],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::read_kv_slot_to_disk";
            let (kv, slots) = self.kv_buffers_and_slots(layer, CTX)?;
            if slot >= slots {
                return Err(format!("{CTX}: slot {slot} >= active slots {slots}"));
            }
            let k_src = checked_slot_ptr(&kv.key, slot, SSD_KV_K_SLOT_BYTES, CTX)?;
            let v_src = checked_slot_ptr(&kv.value, slot, SSD_KV_V_SLOT_BYTES, CTX)?;
            let ks_src = checked_slot_ptr(&kv.k_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
            let vs_src = checked_slot_ptr(&kv.v_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;

            let kv_ptr = kv_dst.as_mut_ptr();
            let scales_ptr = scales_dst.as_mut_ptr().cast::<u8>();
            // SAFETY: All four source ranges were bounds-checked against their
            // retained `StorageModeShared` buffers above; `kv_dst` (4,096 B) and
            // `scales_dst` (16 * 4 = 64 B) are exclusively borrowed and disjoint
            // from Metal memory, and caller guarantees GPU completion and no
            // concurrent writer to `(layer, slot)`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    k_src,
                    kv_ptr.add(RECORD_K_OFFSET),
                    SSD_KV_K_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    v_src,
                    kv_ptr.add(RECORD_V_OFFSET),
                    SSD_KV_V_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(ks_src, scales_ptr, SSD_KV_SCALE_SLOT_BYTES);
                std::ptr::copy_nonoverlapping(
                    vs_src,
                    scales_ptr.add(SSD_KV_SCALE_SLOT_BYTES),
                    SSD_KV_SCALE_SLOT_BYTES,
                );
            }
            Ok(())
        }

        /// Write one exact 4,096-byte 4-token KV disk payload (`K | V`) and its
        /// 16 exact F32 scales (`[0..8]` K scales, `[8..16]` V scales) into
        /// `(layer, slot)`.
        ///
        /// # Safety
        ///
        /// Same GPU completion and exclusive-slot CPU synchronization preconditions
        /// as [`Self::write_kv_slot`].
        pub unsafe fn write_kv_slot_from_disk(
            &self,
            layer: usize,
            slot: u32,
            kv_src: &[u8; SSD_KV_DISK_RECORD_BYTES],
            scales_src: &[f32; SSD_KV_SCALE_COUNT_PER_SLOT],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::write_kv_slot_from_disk";
            let (kv, slots) = self.kv_buffers_and_slots(layer, CTX)?;
            if slot >= slots {
                return Err(format!("{CTX}: slot {slot} >= active slots {slots}"));
            }
            let k_dst = checked_slot_ptr(&kv.key, slot, SSD_KV_K_SLOT_BYTES, CTX)?;
            let v_dst = checked_slot_ptr(&kv.value, slot, SSD_KV_V_SLOT_BYTES, CTX)?;
            let ks_dst = checked_slot_ptr(&kv.k_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
            let vs_dst = checked_slot_ptr(&kv.v_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;

            let kv_ptr = kv_src.as_ptr();
            let scales_ptr = scales_src.as_ptr().cast::<u8>();
            // SAFETY: All four destination ranges were bounds-checked against
            // their retained `StorageModeShared` buffers above; `kv_src` (4,096 B)
            // and `scales_src` (64 B) are valid and disjoint from Metal memory,
            // and caller guarantees GPU completion and strictly disjoint slots.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    kv_ptr.add(RECORD_K_OFFSET),
                    k_dst,
                    SSD_KV_K_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    kv_ptr.add(RECORD_V_OFFSET),
                    v_dst,
                    SSD_KV_V_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(scales_ptr, ks_dst, SSD_KV_SCALE_SLOT_BYTES);
                std::ptr::copy_nonoverlapping(
                    scales_ptr.add(SSD_KV_SCALE_SLOT_BYTES),
                    vs_dst,
                    SSD_KV_SCALE_SLOT_BYTES,
                );
            }
            Ok(())
        }

        /// Read only the 16 F32 scales (`[0..8]` K, `[8..16]` V) of `(layer, slot)`.
        ///
        /// # Safety
        ///
        /// Same GPU completion and disjoint-slot CPU preconditions as [`Self::read_kv_slot`].
        pub unsafe fn read_kv_slot_scales(
            &self,
            layer: usize,
            slot: u32,
            scales_dst: &mut [f32; SSD_KV_SCALE_COUNT_PER_SLOT],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::read_kv_slot_scales";
            let (kv, slots) = self.kv_buffers_and_slots(layer, CTX)?;
            if slot >= slots {
                return Err(format!("{CTX}: slot {slot} >= active slots {slots}"));
            }
            let ks_src = checked_slot_ptr(&kv.k_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
            let vs_src = checked_slot_ptr(&kv.v_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
            let scales_ptr = scales_dst.as_mut_ptr().cast::<u8>();
            // SAFETY: Both source ranges were bounds-checked; `scales_dst` is 64 B
            // and exclusively borrowed; caller upholds GPU completion and no writer.
            unsafe {
                std::ptr::copy_nonoverlapping(ks_src, scales_ptr, SSD_KV_SCALE_SLOT_BYTES);
                std::ptr::copy_nonoverlapping(
                    vs_src,
                    scales_ptr.add(SSD_KV_SCALE_SLOT_BYTES),
                    SSD_KV_SCALE_SLOT_BYTES,
                );
            }
            Ok(())
        }

        /// Read the 16 scales of `(layer, slot)` rounded to BF16 (`u16` bits).
        ///
        /// # Safety
        ///
        /// Same GPU completion and disjoint-slot CPU preconditions as [`Self::read_kv_slot`].
        pub unsafe fn read_kv_slot_scales_bf16(
            &self,
            layer: usize,
            slot: u32,
            scales_dst: &mut [u16; SSD_KV_SCALE_COUNT_PER_SLOT],
        ) -> Result<(), String> {
            let mut f32_scales = [0.0f32; SSD_KV_SCALE_COUNT_PER_SLOT];
            // SAFETY: Caller upholds the exact preconditions of `read_kv_slot_scales`.
            unsafe {
                self.read_kv_slot_scales(layer, slot, &mut f32_scales)?;
            }
            for (dst, &val) in scales_dst.iter_mut().zip(f32_scales.iter()) {
                *dst = f32_to_bf16_rne(val);
            }
            Ok(())
        }

        /// Read one packed 4,160-byte 4-token KV record (`K | V | K_scales | V_scales`)
        /// from `(layer, slot)` into `dst`.
        ///
        /// # Safety
        ///
        /// `SsdKvPlanes` is `Sync` and accesses `StorageModeShared` Metal buffers
        /// through raw pointers without interior locking. The caller MUST guarantee:
        ///
        /// 1. All GPU command buffers reading or writing `layer` have completed
        ///    execution (unified-memory `StorageModeShared` buffers are only
        ///    coherent across command-buffer completion boundaries).
        /// 2. No other CPU thread concurrently writes the same `(layer, slot)`
        ///    while this read executes. Concurrent reads/writes to strictly
        ///    disjoint `(layer, slot)` pairs are sound.
        pub unsafe fn read_kv_slot(
            &self,
            layer: usize,
            slot: u32,
            dst: &mut [u8; SSD_KV_RECORD_BYTES],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::read_kv_slot";
            let (kv, slots) = self.kv_buffers_and_slots(layer, CTX)?;
            if slot >= slots {
                return Err(format!("{CTX}: slot {slot} >= active slots {slots}"));
            }
            let k_src = checked_slot_ptr(&kv.key, slot, SSD_KV_K_SLOT_BYTES, CTX)?;
            let v_src = checked_slot_ptr(&kv.value, slot, SSD_KV_V_SLOT_BYTES, CTX)?;
            let ks_src = checked_slot_ptr(&kv.k_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
            let vs_src = checked_slot_ptr(&kv.v_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;

            let dst_ptr = dst.as_mut_ptr();
            // SAFETY: All four source ranges were bounds-checked against their
            // retained `StorageModeShared` buffers above; `dst` is an exclusive
            // 4,160-byte stack/heap buffer disjoint from Metal memory, and the
            // caller guarantees GPU completion and no concurrent writer to this slot.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    k_src,
                    dst_ptr.add(RECORD_K_OFFSET),
                    SSD_KV_K_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    v_src,
                    dst_ptr.add(RECORD_V_OFFSET),
                    SSD_KV_V_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    ks_src,
                    dst_ptr.add(RECORD_K_SCALE_OFFSET),
                    SSD_KV_SCALE_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    vs_src,
                    dst_ptr.add(RECORD_V_SCALE_OFFSET),
                    SSD_KV_SCALE_SLOT_BYTES,
                );
            }
            Ok(())
        }

        /// Write one packed 4,160-byte 4-token KV record (`K | V | K_scales | V_scales`)
        /// from `src` into `(layer, slot)`.
        ///
        /// # Safety
        ///
        /// `SsdKvPlanes` is `Sync` and accesses `StorageModeShared` Metal buffers
        /// through raw pointers without interior locking. The caller MUST guarantee:
        ///
        /// 1. All GPU command buffers reading or writing `layer` have completed
        ///    execution, and no new GPU work reading or writing `layer` is
        ///    submitted until after this call returns.
        /// 2. No other CPU thread concurrently reads or writes the same
        ///    `(layer, slot)`. Concurrent writes to strictly disjoint
        ///    `(layer, slot)` pairs are sound.
        pub unsafe fn write_kv_slot(
            &self,
            layer: usize,
            slot: u32,
            src: &[u8; SSD_KV_RECORD_BYTES],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::write_kv_slot";
            let (kv, slots) = self.kv_buffers_and_slots(layer, CTX)?;
            if slot >= slots {
                return Err(format!("{CTX}: slot {slot} >= active slots {slots}"));
            }
            let k_dst = checked_slot_ptr(&kv.key, slot, SSD_KV_K_SLOT_BYTES, CTX)?;
            let v_dst = checked_slot_ptr(&kv.value, slot, SSD_KV_V_SLOT_BYTES, CTX)?;
            let ks_dst = checked_slot_ptr(&kv.k_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
            let vs_dst = checked_slot_ptr(&kv.v_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;

            let src_ptr = src.as_ptr();
            // SAFETY: All four destination ranges were bounds-checked against
            // their retained `StorageModeShared` buffers above; `src` is a valid
            // 4,160-byte slice disjoint from Metal memory, and the caller
            // guarantees GPU synchronization and strictly disjoint slots across
            // concurrent workers.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(RECORD_K_OFFSET),
                    k_dst,
                    SSD_KV_K_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(RECORD_V_OFFSET),
                    v_dst,
                    SSD_KV_V_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(RECORD_K_SCALE_OFFSET),
                    ks_dst,
                    SSD_KV_SCALE_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(RECORD_V_SCALE_OFFSET),
                    vs_dst,
                    SSD_KV_SCALE_SLOT_BYTES,
                );
            }
            Ok(())
        }

        /// Write one raw index page (`self.index_page_bytes()` bytes: `2,048` B
        /// for BF16 or `1,024` B for FP8 E4M3FN) from `src` into `(layer, page_idx)`.
        ///
        /// # Safety
        ///
        /// Same GPU completion and exclusive-page CPU synchronization preconditions
        /// as [`Self::write_index_page`].
        pub unsafe fn write_index_page_bytes(
            &self,
            layer: usize,
            page_idx: u32,
            src: &[u8],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::write_index_page_bytes";
            let layer_bufs = self.layer(layer, CTX)?;
            if page_idx >= self.num_idx_pages {
                return Err(format!(
                    "{CTX}: page_idx {page_idx} >= num_idx_pages {}",
                    self.num_idx_pages
                ));
            }
            if src.len() != self.index_page_bytes {
                return Err(format!(
                    "{CTX}: src len {} != index_page_bytes {} (dtype={:?})",
                    src.len(),
                    self.index_page_bytes,
                    self.index_dtype
                ));
            }
            let idx_dst =
                checked_slot_ptr(&layer_bufs.index, page_idx, self.index_page_bytes, CTX)?;
            // SAFETY: Destination range was bounds-checked against the retained
            // `StorageModeShared` buffer; `src` is disjoint and `index_page_bytes`
            // long; caller guarantees GPU sync and disjoint `(layer, page_idx)`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), idx_dst, self.index_page_bytes);
            }
            Ok(())
        }

        /// Read one raw index page (`self.index_page_bytes()` bytes: `2,048` B
        /// for BF16 or `1,024` B for FP8 E4M3FN) from `(layer, page_idx)` into `dst`.
        ///
        /// # Safety
        ///
        /// Same GPU completion and disjoint-page CPU synchronization preconditions
        /// as [`Self::read_index_page`].
        pub unsafe fn read_index_page_bytes(
            &self,
            layer: usize,
            page_idx: u32,
            dst: &mut [u8],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::read_index_page_bytes";
            let layer_bufs = self.layer(layer, CTX)?;
            if page_idx >= self.num_idx_pages {
                return Err(format!(
                    "{CTX}: page_idx {page_idx} >= num_idx_pages {}",
                    self.num_idx_pages
                ));
            }
            if dst.len() != self.index_page_bytes {
                return Err(format!(
                    "{CTX}: dst len {} != index_page_bytes {} (dtype={:?})",
                    dst.len(),
                    self.index_page_bytes,
                    self.index_dtype
                ));
            }
            let idx_src =
                checked_slot_ptr(&layer_bufs.index, page_idx, self.index_page_bytes, CTX)?;
            // SAFETY: Source range was bounds-checked against the retained
            // `StorageModeShared` buffer; `dst` is exclusively borrowed and
            // `index_page_bytes` long; caller guarantees GPU sync and no concurrent writer.
            unsafe {
                std::ptr::copy_nonoverlapping(idx_src, dst.as_mut_ptr(), self.index_page_bytes);
            }
            Ok(())
        }

        /// Write one 2,048-byte BF16 `[8, 128]` index page from `src` into
        /// `(layer, page_idx)`.
        ///
        /// # Safety
        ///
        /// `SsdKvPlanes` is `Sync` and accesses `StorageModeShared` Metal buffers
        /// through raw pointers without interior locking. The caller MUST guarantee:
        ///
        /// 1. All GPU command buffers reading or writing `layer` have completed
        ///    execution, and no new GPU work reading or writing `layer` is
        ///    submitted until after this call returns.
        /// 2. No other CPU thread concurrently reads or writes the same
        ///    `(layer, page_idx)`.
        pub unsafe fn write_index_page(
            &self,
            layer: usize,
            page_idx: u32,
            src: &[u8; SSD_KV_INDEX_PAGE_BYTES],
        ) -> Result<(), String> {
            if self.index_dtype != MetalDtype::BFloat16 {
                return Err(format!(
                    "SsdKvPlanes::write_index_page: requires BFloat16 index plane (got {:?}); use write_index_page_bytes",
                    self.index_dtype
                ));
            }
            // SAFETY: Caller upholds GPU sync and exclusive `(layer, page_idx)`.
            unsafe { self.write_index_page_bytes(layer, page_idx, src) }
        }

        /// Read one 2,048-byte BF16 `[8, 128]` index page from `(layer, page_idx)`
        /// into `dst`.
        ///
        /// # Safety
        ///
        /// `SsdKvPlanes` is `Sync` and accesses `StorageModeShared` Metal buffers
        /// through raw pointers without interior locking. The caller MUST guarantee:
        ///
        /// 1. All GPU command buffers reading or writing `layer` have completed
        ///    execution.
        /// 2. No other CPU thread concurrently writes the same `(layer, page_idx)`.
        pub unsafe fn read_index_page(
            &self,
            layer: usize,
            page_idx: u32,
            dst: &mut [u8; SSD_KV_INDEX_PAGE_BYTES],
        ) -> Result<(), String> {
            if self.index_dtype != MetalDtype::BFloat16 {
                return Err(format!(
                    "SsdKvPlanes::read_index_page: requires BFloat16 index plane (got {:?}); use read_index_page_bytes",
                    self.index_dtype
                ));
            }
            // SAFETY: Caller upholds GPU sync and no concurrent writer to `(layer, page_idx)`.
            unsafe { self.read_index_page_bytes(layer, page_idx, dst) }
        }

        /// Format-aware slice read of one 4-token KV record from `(layer, slot)`
        /// into `dst` (must have length `self.format().record_bytes()`).
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::read_kv_slot`].
        pub unsafe fn read_kv_slot_slice(
            &self,
            layer: usize,
            slot: u32,
            dst: &mut [u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `read_kv_slots_batch`.
            unsafe { self.read_kv_slots_batch(layer, &[slot], dst) }
        }

        /// Format-aware slice write of one 4-token KV record from `src` (must
        /// have length `self.format().record_bytes()`) into `(layer, slot)`.
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::write_kv_slot`].
        pub unsafe fn write_kv_slot_slice(
            &self,
            layer: usize,
            slot: u32,
            src: &[u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_kv_slots_batch`.
            unsafe { self.write_kv_slots_batch(layer, &[slot], src) }
        }

        /// Batched format-aware read of `slots.len()` 4-token KV records from
        /// `layer` into `dst` (must have length `slots.len() * format.record_bytes()`).
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::read_kv_slot`] for every slot in `slots`.
        pub unsafe fn read_kv_slots_batch(
            &self,
            layer: usize,
            slots: &[u32],
            dst: &mut [u8],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::read_kv_slots_batch";
            let (kv, active_slots) = self.kv_buffers_and_slots(layer, CTX)?;
            let expected = slots
                .len()
                .checked_mul(SSD_KV_RECORD_BYTES)
                .ok_or_else(|| format!("{CTX}: dst length overflows usize"))?;
            if dst.len() != expected {
                return Err(format!(
                    "{CTX}: dst length {} != expected {} ({} slots x {SSD_KV_RECORD_BYTES})",
                    dst.len(),
                    expected,
                    slots.len()
                ));
            }
            for &slot in slots {
                if slot >= active_slots {
                    return Err(format!("{CTX}: slot {slot} >= active slots {active_slots}"));
                }
            }
            for (i, &slot) in slots.iter().enumerate() {
                let k_src = checked_slot_ptr(&kv.key, slot, SSD_KV_K_SLOT_BYTES, CTX)?;
                let v_src = checked_slot_ptr(&kv.value, slot, SSD_KV_V_SLOT_BYTES, CTX)?;
                let ks_src = checked_slot_ptr(&kv.k_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
                let vs_src = checked_slot_ptr(&kv.v_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
                let dst_ptr =
                    dst[i * SSD_KV_RECORD_BYTES..(i + 1) * SSD_KV_RECORD_BYTES].as_mut_ptr();
                // SAFETY: Every source range was bounds-checked above; `dst` slice
                // is exclusively borrowed and disjoint from Metal memory.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        k_src,
                        dst_ptr.add(RECORD_K_OFFSET),
                        SSD_KV_K_SLOT_BYTES,
                    );
                    std::ptr::copy_nonoverlapping(
                        v_src,
                        dst_ptr.add(RECORD_V_OFFSET),
                        SSD_KV_V_SLOT_BYTES,
                    );
                    std::ptr::copy_nonoverlapping(
                        ks_src,
                        dst_ptr.add(RECORD_K_SCALE_OFFSET),
                        SSD_KV_SCALE_SLOT_BYTES,
                    );
                    std::ptr::copy_nonoverlapping(
                        vs_src,
                        dst_ptr.add(RECORD_V_SCALE_OFFSET),
                        SSD_KV_SCALE_SLOT_BYTES,
                    );
                }
            }
            Ok(())
        }

        /// Batched format-aware read of `slots.len()` 4-token KV records from
        /// `layer` into `dst` without synchronizing a GPU compute stream
        /// (identical to [`Self::read_kv_slots_batch`] on macOS unified memory).
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::read_kv_slots_batch`]: caller must have
        /// already synchronized all GPU streams that read/write `layer`'s slots.
        pub unsafe fn read_kv_slots_batch_no_compute_sync(
            &self,
            layer: usize,
            slots: &[u32],
            dst: &mut [u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `read_kv_slots_batch`.
            unsafe { self.read_kv_slots_batch(layer, slots, dst) }
        }

        /// Batched format-aware write of `slots.len()` 4-token KV records from
        /// `src` (must have length `slots.len() * format.record_bytes()`) into `layer`.
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::write_kv_slot`] for every slot in `slots`.
        pub unsafe fn write_kv_slots_batch(
            &self,
            layer: usize,
            slots: &[u32],
            src: &[u8],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::write_kv_slots_batch";
            let (kv, active_slots) = self.kv_buffers_and_slots(layer, CTX)?;
            let expected = slots
                .len()
                .checked_mul(SSD_KV_RECORD_BYTES)
                .ok_or_else(|| format!("{CTX}: src length overflows usize"))?;
            if src.len() != expected {
                return Err(format!(
                    "{CTX}: src length {} != expected {} ({} slots x {SSD_KV_RECORD_BYTES})",
                    src.len(),
                    expected,
                    slots.len()
                ));
            }
            for &slot in slots {
                if slot >= active_slots {
                    return Err(format!("{CTX}: slot {slot} >= active slots {active_slots}"));
                }
            }
            for (i, &slot) in slots.iter().enumerate() {
                let k_dst = checked_slot_ptr(&kv.key, slot, SSD_KV_K_SLOT_BYTES, CTX)?;
                let v_dst = checked_slot_ptr(&kv.value, slot, SSD_KV_V_SLOT_BYTES, CTX)?;
                let ks_dst = checked_slot_ptr(&kv.k_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
                let vs_dst = checked_slot_ptr(&kv.v_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
                let src_ptr = src[i * SSD_KV_RECORD_BYTES..(i + 1) * SSD_KV_RECORD_BYTES].as_ptr();
                // SAFETY: Every destination range was bounds-checked above; `src`
                // slice is valid and disjoint from Metal memory.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_ptr.add(RECORD_K_OFFSET),
                        k_dst,
                        SSD_KV_K_SLOT_BYTES,
                    );
                    std::ptr::copy_nonoverlapping(
                        src_ptr.add(RECORD_V_OFFSET),
                        v_dst,
                        SSD_KV_V_SLOT_BYTES,
                    );
                    std::ptr::copy_nonoverlapping(
                        src_ptr.add(RECORD_K_SCALE_OFFSET),
                        ks_dst,
                        SSD_KV_SCALE_SLOT_BYTES,
                    );
                    std::ptr::copy_nonoverlapping(
                        src_ptr.add(RECORD_V_SCALE_OFFSET),
                        vs_dst,
                        SSD_KV_SCALE_SLOT_BYTES,
                    );
                }
            }
            Ok(())
        }

        /// Batched format-aware write of `slots.len()` 4-token KV records from
        /// `src` into `layer` without synchronizing a GPU compute stream
        /// (identical to [`Self::write_kv_slots_batch`] on macOS unified memory).
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::write_kv_slots_batch`]: caller must have
        /// already synchronized all GPU streams that read/write `layer`'s slots.
        pub unsafe fn write_kv_slots_batch_no_compute_sync(
            &self,
            layer: usize,
            slots: &[u32],
            src: &[u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_kv_slots_batch`.
            unsafe { self.write_kv_slots_batch(layer, slots, src) }
        }

        /// Format-aware slice write of one index page from `src` (must have
        /// length `self.format().index_page_bytes()`) into `(layer, page_idx)`.
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::write_index_page`].
        pub unsafe fn write_index_page_slice(
            &self,
            layer: usize,
            page_idx: u32,
            src: &[u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_index_pages_batch`.
            unsafe { self.write_index_pages_batch(layer, &[page_idx], src) }
        }

        /// Format-aware slice read of one index page from `(layer, page_idx)`
        /// into `dst` (must have length `self.format().index_page_bytes()`).
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::read_index_page`].
        pub unsafe fn read_index_page_slice(
            &self,
            layer: usize,
            page_idx: u32,
            dst: &mut [u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `read_index_pages_batch`.
            unsafe { self.read_index_pages_batch(layer, &[page_idx], dst) }
        }

        /// Batched format-aware write of `pages.len()` index pages from `src`
        /// (must have length `pages.len() * format.index_page_bytes()`) into `layer`.
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::write_index_page`] for every page in `pages`.
        pub unsafe fn write_index_pages_batch(
            &self,
            layer: usize,
            pages: &[u32],
            src: &[u8],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::write_index_pages_batch";
            let layer_bufs = self.layer(layer, CTX)?;
            let page_bytes = self.index_page_bytes;
            let expected = pages
                .len()
                .checked_mul(page_bytes)
                .ok_or_else(|| format!("{CTX}: src length overflows usize"))?;
            if src.len() != expected {
                return Err(format!(
                    "{CTX}: src length {} != expected {} ({} pages x {page_bytes})",
                    src.len(),
                    expected,
                    pages.len()
                ));
            }
            for &page_idx in pages {
                if page_idx >= self.num_idx_pages {
                    return Err(format!(
                        "{CTX}: page_idx {page_idx} >= num_idx_pages {}",
                        self.num_idx_pages
                    ));
                }
            }
            for (i, &page_idx) in pages.iter().enumerate() {
                let idx_dst = checked_slot_ptr(&layer_bufs.index, page_idx, page_bytes, CTX)?;
                let src_ptr = src[i * page_bytes..(i + 1) * page_bytes].as_ptr();
                // SAFETY: Destination range was bounds-checked above; `src` slice
                // is disjoint from Metal memory.
                unsafe {
                    std::ptr::copy_nonoverlapping(src_ptr, idx_dst, page_bytes);
                }
            }
            Ok(())
        }

        /// Batched format-aware read of `pages.len()` index pages from `layer`
        /// into `dst` (must have length `pages.len() * self.index_page_bytes()`).
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::read_index_page`] for every page in `pages`.
        pub unsafe fn read_index_pages_batch(
            &self,
            layer: usize,
            pages: &[u32],
            dst: &mut [u8],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::read_index_pages_batch";
            let layer_bufs = self.layer(layer, CTX)?;
            let page_bytes = self.index_page_bytes;
            let expected = pages
                .len()
                .checked_mul(page_bytes)
                .ok_or_else(|| format!("{CTX}: dst length overflows usize"))?;
            if dst.len() != expected {
                return Err(format!(
                    "{CTX}: dst length {} != expected {} ({} pages x {page_bytes})",
                    dst.len(),
                    expected,
                    pages.len()
                ));
            }
            for &page_idx in pages {
                if page_idx >= self.num_idx_pages {
                    return Err(format!(
                        "{CTX}: page_idx {page_idx} >= num_idx_pages {}",
                        self.num_idx_pages
                    ));
                }
            }
            for (i, &page_idx) in pages.iter().enumerate() {
                let idx_src = checked_slot_ptr(&layer_bufs.index, page_idx, page_bytes, CTX)?;
                let dst_ptr = dst[i * page_bytes..(i + 1) * page_bytes].as_mut_ptr();
                // SAFETY: Source range was bounds-checked above; `dst` slice is
                // exclusively borrowed and disjoint from Metal memory.
                unsafe {
                    std::ptr::copy_nonoverlapping(idx_src, dst_ptr, page_bytes);
                }
            }
            Ok(())
        }

        /// Zero every K, V, scale, and index buffer across all layers.
        ///
        /// # Safety
        ///
        /// `SsdKvPlanes` is `Sync` and accesses `StorageModeShared` Metal buffers
        /// through raw pointers without interior locking. The caller MUST guarantee:
        ///
        /// 1. All GPU command buffers reading or writing any layer have completed
        ///    execution.
        /// 2. No other CPU thread concurrently reads or writes any byte of any
        ///    plane while this call executes.
        pub unsafe fn zero_all(&self) -> Result<(), String> {
            let zero_buf = |buf: &BufferRef| {
                let ptr = buf.contents().cast::<u8>();
                if ptr.is_null() {
                    return;
                }
                if let Ok(len) = usize::try_from(buf.length()) {
                    // SAFETY: Caller has synced GPU work and excluded concurrent
                    // accesses; `ptr` is non-null for `len == buf.length()` bytes.
                    unsafe {
                        std::ptr::write_bytes(ptr, 0, len);
                    }
                }
            };
            for layer in &self.layers {
                if let Some(ref kv) = layer.kv {
                    for buf in kv.buffers() {
                        zero_buf(buf);
                    }
                }
                zero_buf(&layer.index);
            }
            if let Some(ref win) = self.prefill_window {
                for kv in &win.slots {
                    for buf in kv.buffers() {
                        zero_buf(buf);
                    }
                }
            }
            Ok(())
        }
    }

    /// Reusable `StorageModeShared` 2D `i32` Metal buffer `[rows, cols]` for
    /// O(delta) CPU patching of multi-lane KV/index block tables without copying
    /// the full table to MLX on every decode step.
    pub struct SsdSharedInt32Table {
        buffer: TrackedMetalBuffer,
        ptr: *mut i32,
        rows: usize,
        cols: usize,
    }

    // SAFETY: `TrackedMetalBuffer` wraps a thread-safe `metal::Buffer` whose
    // `StorageModeShared` `contents()` address (`ptr`) is immutable and valid
    // for the entire lifetime of `buffer`; callers synchronize GPU command
    // buffers and exclusive/disjoint CPU accesses before patching entries.
    unsafe impl Send for SsdSharedInt32Table {}
    unsafe impl Sync for SsdSharedInt32Table {}

    impl SsdSharedInt32Table {
        /// Allocate a `StorageModeShared` `[rows, cols]` Int32 buffer filled with `fill`.
        pub fn new(rows: usize, cols: usize, fill: i32) -> Result<Self, String> {
            Self::new_with_counter(rows, cols, fill, None)
        }

        /// Allocate a `StorageModeShared` `[rows, cols]` Int32 buffer filled with `fill`
        /// and mirror its exact Metal buffer lifetime into `live_bytes` (staying charged
        /// across table replacement, pool reset, and pool drop until the final MLX view
        /// releases the underlying `MTLBuffer`).
        pub fn new_with_counter(
            rows: usize,
            cols: usize,
            fill: i32,
            live_bytes: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
        ) -> Result<Self, String> {
            if rows == 0 || cols == 0 {
                return Err(format!(
                    "SsdSharedInt32Table::new: rows ({rows}) and cols ({cols}) must be > 0"
                ));
            }
            let elems = rows
                .checked_mul(cols)
                .ok_or_else(|| "SsdSharedInt32Table::new: element count overflow".to_string())?;
            let bytes = elems
                .checked_mul(std::mem::size_of::<i32>())
                .ok_or_else(|| "SsdSharedInt32Table::new: byte size overflow".to_string())?;
            let bytes_u64 = u64::try_from(bytes)
                .map_err(|_| "SsdSharedInt32Table::new: byte size overflows u64".to_string())?;
            let device = Device::system_default()
                .ok_or_else(|| "SsdSharedInt32Table::new: no Metal device found".to_string())?;
            if !device.has_unified_memory() {
                return Err(
                    "SsdSharedInt32Table::new: Metal device does not have unified memory"
                        .to_string(),
                );
            }
            let buffer = alloc_zeroed_shared_with_counter(
                &device,
                0,
                "kv_block_table",
                bytes_u64,
                bytes,
                live_bytes,
            )?;
            let raw_ptr = buffer.contents();
            if raw_ptr.is_null() {
                return Err("SsdSharedInt32Table: null Metal buffer contents pointer".to_string());
            }
            let ptr = raw_ptr.cast::<i32>();
            if !ptr.is_aligned() {
                return Err(
                    "SsdSharedInt32Table: unaligned Metal buffer contents pointer".to_string(),
                );
            }
            let table = Self {
                buffer,
                ptr,
                rows,
                cols,
            };
            if fill != 0 {
                // SAFETY: Freshly allocated exclusive buffer with no GPU work referencing it.
                unsafe {
                    table.fill_all(fill);
                }
            }
            Ok(table)
        }

        pub fn rows(&self) -> usize {
            self.rows
        }

        pub fn cols(&self) -> usize {
            self.cols
        }

        pub fn allocated_bytes(&self) -> u64 {
            self.buffer.length()
        }

        /// Returns `true` iff no live MLX `MxArray` views (or unevaluated MLX
        /// graph nodes) still retain this table's backing Metal buffer.
        pub fn is_uniquely_owned(&mut self) -> bool {
            self.buffer.is_uniquely_owned()
        }

        /// O(1) single-entry CPU patch at `(row, col)`.
        ///
        /// # Safety
        ///
        /// Caller MUST guarantee no in-flight GPU command buffer or concurrent CPU
        /// thread is reading or writing `(row, col)`.
        pub unsafe fn set(&self, row: usize, col: usize, val: i32) -> Result<(), String> {
            if row >= self.rows || col >= self.cols {
                return Err(format!(
                    "SsdSharedInt32Table::set: ({row}, {col}) out of bounds ({}, {})",
                    self.rows, self.cols
                ));
            }
            // SAFETY: Bounds checked above; `self.ptr` is non-null, aligned for `i32`,
            // and points into `self.buffer` for `self.rows * self.cols` elements.
            unsafe {
                self.ptr.add(row * self.cols + col).write(val);
            }
            Ok(())
        }

        /// Read one entry at `(row, col)`.
        ///
        /// # Safety
        ///
        /// Caller MUST guarantee no concurrent GPU or CPU writer to `(row, col)`.
        pub unsafe fn get(&self, row: usize, col: usize) -> Result<i32, String> {
            if row >= self.rows || col >= self.cols {
                return Err(format!(
                    "SsdSharedInt32Table::get: ({row}, {col}) out of bounds ({}, {})",
                    self.rows, self.cols
                ));
            }
            // SAFETY: Bounds checked above; `self.ptr` is non-null, aligned for `i32`,
            // and points into `self.buffer` for `self.rows * self.cols` elements.
            Ok(unsafe { self.ptr.add(row * self.cols + col).read() })
        }

        /// Copy `vals` into `row` starting at column `col_offset`.
        ///
        /// # Safety
        ///
        /// Caller MUST guarantee GPU quiescence and no concurrent CPU access to `row`.
        pub unsafe fn write_row(
            &self,
            row: usize,
            col_offset: usize,
            vals: &[i32],
        ) -> Result<(), String> {
            let end = col_offset.checked_add(vals.len()).ok_or_else(|| {
                "SsdSharedInt32Table::write_row: col_offset + len overflow".to_string()
            })?;
            if row >= self.rows || end > self.cols {
                return Err(format!(
                    "SsdSharedInt32Table::write_row: row {row} range {col_offset}..{end} out of bounds ({}, {})",
                    self.rows, self.cols
                ));
            }
            if vals.is_empty() {
                return Ok(());
            }
            // SAFETY: Bounds checked above; `self.ptr` is valid for `self.rows * self.cols`
            // elements and `vals` is disjoint from Metal memory.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    vals.as_ptr(),
                    self.ptr.add(row * self.cols + col_offset),
                    vals.len(),
                );
            }
            Ok(())
        }

        /// Fill `row` columns `col_start..col_end` with `val`.
        ///
        /// # Safety
        ///
        /// Caller MUST guarantee GPU quiescence and no concurrent CPU access to `row`.
        pub unsafe fn fill_row_range(
            &self,
            row: usize,
            col_start: usize,
            col_end: usize,
            val: i32,
        ) -> Result<(), String> {
            if row >= self.rows || col_start > col_end || col_end > self.cols {
                return Err(format!(
                    "SsdSharedInt32Table::fill_row_range: row {row} range {col_start}..{col_end} out of bounds ({}, {})",
                    self.rows, self.cols
                ));
            }
            if col_start == col_end {
                return Ok(());
            }
            // SAFETY: Bounds checked above; `self.ptr` is valid for `self.rows * self.cols`
            // elements and exclusive access is guaranteed by caller.
            unsafe {
                let slice = std::slice::from_raw_parts_mut(
                    self.ptr.add(row * self.cols + col_start),
                    col_end - col_start,
                );
                slice.fill(val);
            }
            Ok(())
        }

        /// Fill every entry in the table with `val`.
        ///
        /// # Safety
        ///
        /// Caller MUST guarantee GPU quiescence and exclusive CPU access.
        pub unsafe fn fill_all(&self, val: i32) {
            let len = self.rows * self.cols;
            // SAFETY: `self.ptr` is non-null, aligned for `i32`, and valid for `len`
            // elements matching the allocated count; caller holds exclusive access.
            unsafe {
                std::slice::from_raw_parts_mut(self.ptr, len).fill(val);
            }
        }

        /// Wrap the first `active_rows` rows (`[active_rows, cols]`) as a zero-copy
        /// Int32 MLX array view. Caller owns the returned handle and must free it
        /// with `mlx_sys::mlx_array_delete`.
        pub fn array_raw(&self, active_rows: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            if active_rows == 0 || active_rows > self.rows {
                return Err(format!(
                    "SsdSharedInt32Table::array_raw: active_rows {active_rows} must be in 1..={}",
                    self.rows
                ));
            }
            let dims = [active_rows as i64, self.cols as i64];
            wrap_metal_buffer_view(
                &self.buffer,
                &dims,
                BRIDGE_DTYPE_INT32,
                "SsdSharedInt32Table::array_raw",
            )
        }
    }

    #[cfg(test)]
    impl SsdKvPlanes {
        pub(super) fn layer_buffer_ptrs(&self, layer: usize) -> [*mut std::ffi::c_void; 5] {
            let (kv, _) = self
                .kv_buffers_and_slots(layer, "SsdKvPlanes::layer_buffer_ptrs")
                .expect("layer KV buffers allocated");
            let l = &self.layers[layer];
            [
                kv.key.as_ptr().cast(),
                kv.value.as_ptr().cast(),
                kv.k_scales.as_ptr().cast(),
                kv.v_scales.as_ptr().cast(),
                l.index.as_ptr().cast(),
            ]
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::{
        SSD_KV_DISK_RECORD_BYTES, SSD_KV_HEAD_DIM, SSD_KV_INDEX_DIM, SSD_KV_INDEX_PAGE_BYTES,
        SSD_KV_INDEX_ROWS_PER_PAGE, SSD_KV_NUM_HEADS, SSD_KV_PAGE_TOKENS, SSD_KV_RECORD_BYTES,
        SSD_KV_SCALE_COUNT_PER_SLOT, SsdKvFormat,
    };
    use crate::metal::MetalDtype;

    const METAL_ONLY_MSG: &str = "this SsdKvPlanes / SsdSharedInt32Table method is only supported on macOS unified-memory Metal";

    /// `BridgeDType` integer codes from `crates/mlx-sys/src/common/mlx_common.h`.
    const BRIDGE_DTYPE_INT32: i32 = 1;
    const BRIDGE_DTYPE_BFLOAT16: i32 = 3;
    const BRIDGE_DTYPE_UINT32: i32 = 4;
    const BRIDGE_DTYPE_UINT8: i32 = 5;

    /// Read-only `.bss` zero chunk for `zero_all` H2D transfers (zero heap / VRAM alloc).
    static ZERO_HOST_CHUNK: [u8; 256 * 1024] = [0u8; 256 * 1024];

    #[cfg(any(test, feature = "test-hooks"))]
    static INJECT_ZERO_ALL_FAILURE: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    #[cfg(any(test, feature = "test-hooks"))]
    pub(super) fn inject_zero_all_failure_once() {
        INJECT_ZERO_ALL_FAILURE.store(true, std::sync::atomic::Ordering::Release);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn take_injected_zero_all_failure() -> bool {
        INJECT_ZERO_ALL_FAILURE.swap(false, std::sync::atomic::Ordering::AcqRel)
    }

    fn ensure_cuda_available(context: &str) -> Result<(), String> {
        // SAFETY: `mlx_cuda_is_available` catches C++ exceptions internally.
        if !unsafe { mlx_sys::mlx_cuda_is_available() } {
            return Err(format!("{context}: CUDA is unavailable"));
        }
        Ok(())
    }

    /// Flush all queued async KV plane allocations/memsets/frees on
    /// `cuda_alloc_stream` in one barrier (`count == 0` path of
    /// `mlx_cuda_kv_copy_d2d_batch`).
    fn sync_cuda_kv_allocs(context: &str) -> Result<(), String> {
        // SAFETY: `count == 0` dereferences none of the pointer arguments and
        // synchronizes `cuda_alloc_stream` iff async KV plane work is pending.
        let ok = unsafe {
            mlx_sys::mlx_cuda_kv_copy_d2d_batch(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
            )
        };
        if !ok {
            return Err(format!("{context}: CUDA KV allocation sync failed"));
        }
        Ok(())
    }

    /// Owning external CUDA device KV plane allocated via
    /// `mlx_array_alloc_cuda_kv_plane` (tracked automatically by
    /// `mlx_cuda_kv_legacy_live_bytes()` through `live_kv_pool_bytes()`).
    struct CudaSsdPlane {
        ptr: *mut mlx_sys::mlx_array,
        nbytes: u64,
    }

    // SAFETY: `ptr` owns a CUDA device array whose device address is immutable
    // for its lifetime; `mlx_array_clone_handle` / `mlx_array_delete` use atomic
    // refcounts, and H2D/D2H transfers are serialized via `SsdKvPlanes::io_lock`
    // and C++ `cuda_alloc_stream().mu`.
    unsafe impl Send for CudaSsdPlane {}
    unsafe impl Sync for CudaSsdPlane {}

    impl CudaSsdPlane {
        fn alloc_zero(
            shape: &[i64],
            dtype_code: i32,
            expected_nbytes: u64,
            layer: usize,
            name: &str,
            context: &str,
        ) -> Result<Self, String> {
            // SAFETY: `shape` is a valid non-empty slice for the duration of the
            // call; `mlx_array_alloc_cuda_kv_plane` returns null on failure
            // without unwinding across FFI.
            let ptr = unsafe {
                mlx_sys::mlx_array_alloc_cuda_kv_plane(shape.as_ptr(), shape.len(), dtype_code)
            };
            if ptr.is_null() {
                return Err(format!(
                    "{context}: layer {layer}: CUDA failed to allocate {name} plane \
                     ({expected_nbytes} bytes, shape {shape:?})"
                ));
            }
            // SAFETY: `ptr` is a valid owning `mlx_array*` just returned above.
            let actual_nbytes = unsafe { mlx_sys::mlx_array_nbytes(ptr) } as u64;
            if actual_nbytes != expected_nbytes {
                // SAFETY: `ptr` is uniquely owned here; free before returning Err.
                unsafe { mlx_sys::mlx_array_delete(ptr) };
                return Err(format!(
                    "{context}: layer {layer}: CUDA allocated {actual_nbytes} bytes for {name} \
                     plane, expected {expected_nbytes}"
                ));
            }
            Ok(Self {
                ptr,
                nbytes: actual_nbytes,
            })
        }

        fn as_ptr(&self) -> *mut mlx_sys::mlx_array {
            self.ptr
        }

        fn length(&self) -> u64 {
            self.nbytes
        }

        fn clone_raw(&self, context: &str) -> Result<*mut mlx_sys::mlx_array, String> {
            // SAFETY: `self.ptr` is a valid non-null `mlx_array*` owned by `self`.
            // `mlx_array_clone_handle` returns a new owning handle sharing the
            // same `ArrayDesc` / `allocator::Data` refcount with zero GPU copy.
            let cloned = unsafe { mlx_sys::mlx_array_clone_handle(self.ptr) };
            if cloned.is_null() {
                return Err(format!("{context}: mlx_array_clone_handle returned null"));
            }
            Ok(cloned)
        }
    }

    impl Drop for CudaSsdPlane {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` is uniquely owned by this `CudaSsdPlane`.
                unsafe { mlx_sys::mlx_array_delete(self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    struct CudaSsdLayerKvBuffers {
        key: CudaSsdPlane,
        value: CudaSsdPlane,
        scales: Option<(CudaSsdPlane, CudaSsdPlane)>,
    }

    impl CudaSsdLayerKvBuffers {
        fn planes(&self) -> impl Iterator<Item = &CudaSsdPlane> {
            let (ks, vs) = match &self.scales {
                Some((k, v)) => (Some(k), Some(v)),
                None => (None, None),
            };
            [Some(&self.key), Some(&self.value), ks, vs]
                .into_iter()
                .flatten()
        }

        fn length(&self) -> u64 {
            self.planes()
                .fold(0u64, |acc, p| acc.saturating_add(p.length()))
        }
    }

    struct CudaSsdLayerBuffers {
        kv: Option<CudaSsdLayerKvBuffers>,
        index: CudaSsdPlane,
        /// Persistent `[1, max_bt_blocks]` Int32 block table device plane.
        bt: CudaSsdPlane,
        /// Persistent `[max_bt_blocks.div_ceil(32)]` Uint32 residency bitmap plane.
        res_bits: CudaSsdPlane,
    }

    struct CudaPrefillWindowBuffers {
        slots: Vec<CudaSsdLayerKvBuffers>,
        window_slots: u32,
    }

    struct ScalePlaneSpec {
        shape: [i64; 4],
        dtype: i32,
        bytes: u64,
    }

    struct KvPlaneSpecs {
        kv_shape: [i64; 4],
        kv_dtype: i32,
        kv_bytes: u64,
        scale: Option<ScalePlaneSpec>,
    }

    fn kv_plane_specs(
        format: SsdKvFormat,
        slots: u32,
        context: &str,
    ) -> Result<KvPlaneSpecs, String> {
        let slots_i64 = i64::from(slots);
        let h = SSD_KV_NUM_HEADS as i64;
        let t = SSD_KV_PAGE_TOKENS as i64;
        let kv_bytes = u64::from(slots)
            .checked_mul(format.k_slot_bytes() as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: KV plane size overflows u64 \
                     (slots={slots} x {})",
                    format.k_slot_bytes()
                )
            })?;
        usize::try_from(kv_bytes)
            .map_err(|_| format!("{context}: KV plane size {kv_bytes} overflows usize"))?;

        match format {
            SsdKvFormat::Nvfp4 => {
                let scale_bytes = u64::from(slots)
                    .checked_mul(format.scale_slot_bytes() as u64)
                    .ok_or_else(|| {
                        format!(
                            "{context}: scale plane size overflows u64 \
                             (slots={slots} x {})",
                            format.scale_slot_bytes()
                        )
                    })?;
                usize::try_from(scale_bytes).map_err(|_| {
                    format!("{context}: scale plane size {scale_bytes} overflows usize")
                })?;
                Ok(KvPlaneSpecs {
                    kv_shape: [slots_i64, h, t, (SSD_KV_HEAD_DIM / 2) as i64],
                    kv_dtype: BRIDGE_DTYPE_UINT8,
                    kv_bytes,
                    scale: Some(ScalePlaneSpec {
                        shape: [slots_i64, h, t, (SSD_KV_HEAD_DIM / 16) as i64],
                        dtype: BRIDGE_DTYPE_UINT8,
                        bytes: scale_bytes,
                    }),
                })
            }
            SsdKvFormat::Bf16 => Ok(KvPlaneSpecs {
                kv_shape: [slots_i64, h, t, SSD_KV_HEAD_DIM as i64],
                kv_dtype: BRIDGE_DTYPE_BFLOAT16,
                kv_bytes,
                scale: None,
            }),
            SsdKvFormat::Int8 => Err(format!(
                "{context}: SsdKvFormat::Int8 is not supported on CUDA \
                 (use SsdKvFormat::Nvfp4 or SsdKvFormat::Bf16)"
            )),
        }
    }

    fn index_plane_spec(
        format: SsdKvFormat,
        num_idx_pages: u32,
        context: &str,
    ) -> Result<([i64; 3], i32, u64), String> {
        let idx_bytes = u64::from(num_idx_pages)
            .checked_mul(format.index_page_bytes() as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: index plane size overflows u64 \
                     (num_idx_pages={num_idx_pages} x {})",
                    format.index_page_bytes()
                )
            })?;
        usize::try_from(idx_bytes)
            .map_err(|_| format!("{context}: index plane size {idx_bytes} overflows usize"))?;
        let shape = [
            i64::from(num_idx_pages),
            SSD_KV_INDEX_ROWS_PER_PAGE as i64,
            SSD_KV_INDEX_DIM as i64,
        ];
        match format {
            SsdKvFormat::Nvfp4 => Ok((shape, BRIDGE_DTYPE_UINT8, idx_bytes)),
            SsdKvFormat::Bf16 => Ok((shape, BRIDGE_DTYPE_BFLOAT16, idx_bytes)),
            SsdKvFormat::Int8 => Err(format!(
                "{context}: SsdKvFormat::Int8 is not supported on CUDA \
                 (use SsdKvFormat::Nvfp4 or SsdKvFormat::Bf16)"
            )),
        }
    }

    fn alloc_kv_buffers(
        format: SsdKvFormat,
        slots: u32,
        layer: usize,
        context: &str,
    ) -> Result<CudaSsdLayerKvBuffers, String> {
        let specs = kv_plane_specs(format, slots, context)?;
        let key = CudaSsdPlane::alloc_zero(
            &specs.kv_shape,
            specs.kv_dtype,
            specs.kv_bytes,
            layer,
            "key",
            context,
        )?;
        let value = CudaSsdPlane::alloc_zero(
            &specs.kv_shape,
            specs.kv_dtype,
            specs.kv_bytes,
            layer,
            "value",
            context,
        )?;
        let scales = match specs.scale {
            Some(sc) => {
                let k_scales = CudaSsdPlane::alloc_zero(
                    &sc.shape, sc.dtype, sc.bytes, layer, "k_scales", context,
                )?;
                let v_scales = CudaSsdPlane::alloc_zero(
                    &sc.shape, sc.dtype, sc.bytes, layer, "v_scales", context,
                )?;
                Some((k_scales, v_scales))
            }
            None => None,
        };
        Ok(CudaSsdLayerKvBuffers { key, value, scales })
    }

    fn checked_slot_offset(
        plane: &CudaSsdPlane,
        index: u32,
        slot_bytes: usize,
        context: &str,
    ) -> Result<usize, String> {
        let offset = (index as usize)
            .checked_mul(slot_bytes)
            .ok_or_else(|| format!("{context}: index {index} byte offset overflows usize"))?;
        let end = offset
            .checked_add(slot_bytes)
            .ok_or_else(|| format!("{context}: index {index} byte range overflows usize"))?;
        let allocated = usize::try_from(plane.length())
            .map_err(|_| format!("{context}: plane length {} overflows usize", plane.length()))?;
        if end > allocated {
            return Err(format!(
                "{context}: index {index} range {offset}..{end} exceeds plane length {allocated}"
            ));
        }
        Ok(offset)
    }

    /// CUDA device-resident GPU plane backing for SSD-tiered 4-token KV blocks
    /// and 8-row index pages across all transformer layers.
    pub struct SsdKvPlanes {
        layers: Vec<CudaSsdLayerBuffers>,
        prefill_window: Option<CudaPrefillWindowBuffers>,
        format: SsdKvFormat,
        hot_slots: u32,
        num_idx_pages: u32,
        /// Serializes CUDA batched D2H/H2D transfers across worker threads so
        /// concurrent `ReadPool` threads never race on MLX's default GPU
        /// `CommandEncoder::synchronize()`.
        io_lock: std::sync::Mutex<()>,
    }

    // SAFETY: All owned `CudaSsdPlane` handles are `Send + Sync` and batched
    // CUDA transfers serialize through `io_lock`. Callers ensure GPU work using
    // these planes is synchronized and concurrent CPU writers touch disjoint
    // `(layer, slot)` / `(layer, page_idx)` regions.
    unsafe impl Send for SsdKvPlanes {}
    unsafe impl Sync for SsdKvPlanes {}

    impl SsdKvPlanes {
        /// Allocate zero-initialized CUDA KV and index planes for every layer
        /// using the default CUDA format ([`SsdKvFormat::Bf16`]).
        pub fn new(num_layers: usize, hot_slots: u32, num_idx_pages: u32) -> Result<Self, String> {
            Self::new_with_format(num_layers, hot_slots, num_idx_pages, SsdKvFormat::Bf16)
        }

        /// Allocate zero-initialized CUDA KV and index planes matching
        /// `index_dtype` (`BFloat16` -> [`SsdKvFormat::Bf16`], `Fp8E4M3` ->
        /// [`SsdKvFormat::Nvfp4`]).
        pub fn new_with_index_dtype(
            num_layers: usize,
            hot_slots: u32,
            num_idx_pages: u32,
            index_dtype: MetalDtype,
        ) -> Result<Self, String> {
            let format = match index_dtype {
                MetalDtype::BFloat16 => SsdKvFormat::Bf16,
                MetalDtype::Fp8E4M3 => SsdKvFormat::Nvfp4,
                other => {
                    return Err(format!(
                        "SsdKvPlanes::new_with_index_dtype: unsupported index_dtype {other:?} on CUDA"
                    ));
                }
            };
            Self::new_with_format(num_layers, hot_slots, num_idx_pages, format)
        }

        /// Allocate zero-initialized CUDA KV, optional scale, and index planes
        /// in `format` after validating that `index_dtype` matches `format`.
        pub fn new_with_format_and_index_dtype(
            num_layers: usize,
            hot_slots: u32,
            num_idx_pages: u32,
            format: SsdKvFormat,
            index_dtype: MetalDtype,
        ) -> Result<Self, String> {
            if index_dtype != format.index_metal_dtype() {
                return Err(format!(
                    "SsdKvPlanes::new_with_format_and_index_dtype: index_dtype {index_dtype:?} \
                     does not match CUDA format {format:?} (expected {:?})",
                    format.index_metal_dtype()
                ));
            }
            Self::new_with_format(num_layers, hot_slots, num_idx_pages, format)
        }

        /// Allocate zero-initialized CUDA KV, optional scale, and index planes
        /// for every layer in `format` (`Nvfp4` or `Bf16`), batching all async
        /// allocations into a single `cuda_alloc_stream` flush.
        pub fn new_with_format(
            num_layers: usize,
            hot_slots: u32,
            num_idx_pages: u32,
            format: SsdKvFormat,
        ) -> Result<Self, String> {
            const CTX: &str = "SsdKvPlanes::new_with_format";
            if num_layers == 0 {
                return Err(format!("{CTX}: num_layers must be > 0"));
            }
            if hot_slots == 0 {
                return Err(format!("{CTX}: hot_slots must be > 0"));
            }
            if num_idx_pages == 0 {
                return Err(format!("{CTX}: num_idx_pages must be > 0"));
            }

            let specs = kv_plane_specs(format, hot_slots, CTX)?;
            let kv_bytes = specs.kv_bytes;
            let scale_bytes = specs.scale.map_or(0, |sc| sc.bytes);
            let (idx_shape, idx_dtype, idx_bytes) = index_plane_spec(format, num_idx_pages, CTX)?;
            let max_bt_blocks = num_idx_pages
                .checked_mul(SSD_KV_INDEX_ROWS_PER_PAGE as u32)
                .ok_or_else(|| format!("{CTX}: num_idx_pages {num_idx_pages} * 8 overflows u32"))?;
            let max_res_words = max_bt_blocks.div_ceil(32);
            let bt_bytes = u64::from(max_bt_blocks)
                .checked_mul(4)
                .ok_or_else(|| format!("{CTX}: bt plane size overflows u64"))?;
            let res_bytes = u64::from(max_res_words)
                .checked_mul(4)
                .ok_or_else(|| format!("{CTX}: res_bits plane size overflows u64"))?;
            let bt_shape = [1i64, i64::from(max_bt_blocks)];
            let res_shape = [i64::from(max_res_words)];

            let per_layer_bytes = kv_bytes
                .checked_mul(2)
                .and_then(|v| v.checked_add(scale_bytes.checked_mul(2)?))
                .and_then(|v| v.checked_add(idx_bytes))
                .and_then(|v| v.checked_add(bt_bytes))
                .and_then(|v| v.checked_add(res_bytes))
                .ok_or_else(|| format!("{CTX}: per-layer byte size overflows u64"))?;
            let _total_bytes = per_layer_bytes
                .checked_mul(num_layers as u64)
                .ok_or_else(|| {
                    format!(
                        "{CTX}: total byte size overflows u64 \
                         ({per_layer_bytes} bytes x {num_layers} layers)"
                    )
                })?;

            ensure_cuda_available(CTX)?;

            let mut layers = Vec::new();
            layers.try_reserve_exact(num_layers).map_err(|_| {
                format!("{CTX}: failed to reserve layer table for {num_layers} layers")
            })?;

            for layer in 0..num_layers {
                let kv = alloc_kv_buffers(format, hot_slots, layer, CTX)?;
                let index = CudaSsdPlane::alloc_zero(
                    &idx_shape, idx_dtype, idx_bytes, layer, "index", CTX,
                )?;
                let bt = CudaSsdPlane::alloc_zero(
                    &bt_shape,
                    BRIDGE_DTYPE_INT32,
                    bt_bytes,
                    layer,
                    "bt",
                    CTX,
                )?;
                let res_bits = CudaSsdPlane::alloc_zero(
                    &res_shape,
                    BRIDGE_DTYPE_UINT32,
                    res_bytes,
                    layer,
                    "res_bits",
                    CTX,
                )?;
                layers.push(CudaSsdLayerBuffers {
                    kv: Some(kv),
                    index,
                    bt,
                    res_bits,
                });
            }

            // Flush all queued async `cudaMallocAsync` + `cudaMemsetAsync` in one barrier.
            sync_cuda_kv_allocs(CTX)?;

            Ok(Self {
                layers,
                prefill_window: None,
                format,
                hot_slots,
                num_idx_pages,
                io_lock: std::sync::Mutex::new(()),
            })
        }

        fn layer(&self, layer: usize, context: &str) -> Result<&CudaSsdLayerBuffers, String> {
            self.layers.get(layer).ok_or_else(|| {
                format!(
                    "{context}: layer {layer} out of range (num_layers = {})",
                    self.layers.len()
                )
            })
        }

        fn kv_buffers_and_slots(
            &self,
            layer: usize,
            context: &str,
        ) -> Result<(&CudaSsdLayerKvBuffers, u32), String> {
            let layer_bufs = self.layer(layer, context)?;
            if let Some(ref win) = self.prefill_window {
                let idx = layer % win.slots.len();
                return Ok((&win.slots[idx], win.window_slots));
            }
            let kv = layer_bufs
                .kv
                .as_ref()
                .ok_or_else(|| format!("{context}: layer {layer} KV buffers are not allocated"))?;
            Ok((kv, self.hot_slots))
        }

        /// Enter zero-extra-VRAM layer-grouped prefill mode by releasing all
        /// per-layer KV+scale planes FIRST (preserving index planes), flushing
        /// the async frees, and allocating `width` shared window KV+scale
        /// buffers of `window_slots` slots each
        /// (`width * window_slots <= num_layers * hot_slots`).
        pub fn enter_layer_prefill(
            &mut self,
            width: usize,
            window_slots: u32,
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::enter_layer_prefill";
            if self.prefill_window.is_some() {
                return Err(format!("{CTX}: already in layer prefill mode"));
            }
            let num_layers = self.layers.len();
            if width == 0 || width > num_layers {
                return Err(format!("{CTX}: width {width} must be in 1..={num_layers}"));
            }
            if window_slots == 0 {
                return Err(format!("{CTX}: window_slots must be > 0"));
            }
            let requested_slots = (width as u64)
                .checked_mul(u64::from(window_slots))
                .ok_or_else(|| format!("{CTX}: width * window_slots overflows u64"))?;
            let max_total_slots = (num_layers as u64)
                .checked_mul(u64::from(self.hot_slots))
                .ok_or_else(|| format!("{CTX}: num_layers * hot_slots overflows u64"))?;
            if requested_slots > max_total_slots {
                return Err(format!(
                    "{CTX}: width * window_slots ({requested_slots}) exceeds \
                     num_layers * hot_slots ({max_total_slots})"
                ));
            }

            let _ = kv_plane_specs(self.format, window_slots, CTX)?;
            ensure_cuda_available(CTX)?;

            // 1. Release per-layer KV+scale planes FIRST and drain queued async
            //    frees so the CUDA mempool can reuse their VRAM immediately.
            for layer in &mut self.layers {
                layer.kv = None;
            }
            sync_cuda_kv_allocs(CTX)?;

            // 2. Allocate `width` window KV+scale buffers of `window_slots` each.
            let mut slots = Vec::new();
            let alloc_res = (|| -> Result<(), String> {
                slots.try_reserve_exact(width).map_err(|_| {
                    format!("{CTX}: failed to reserve prefill window table for width {width}")
                })?;
                for slot_idx in 0..width {
                    slots.push(alloc_kv_buffers(self.format, window_slots, slot_idx, CTX)?);
                }
                sync_cuda_kv_allocs(CTX)?;
                Ok(())
            })();

            if let Err(err) = alloc_res {
                drop(slots);
                // Best-effort restore of normal per-layer buffers on allocation failure.
                let _ = self.exit_layer_prefill();
                return Err(err);
            }

            self.prefill_window = Some(CudaPrefillWindowBuffers {
                slots,
                window_slots,
            });
            Ok(())
        }

        /// Exit layer-grouped prefill mode by dropping the shared prefill window
        /// buffers FIRST and atomically reallocating all missing per-layer
        /// KV+scale buffers of `hot_slots` each (preserving all index planes).
        ///
        /// Idempotent when already in normal per-layer mode.
        pub fn exit_layer_prefill(&mut self) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::exit_layer_prefill";
            if self.has_all_normal_kv_planes() {
                return Ok(());
            }

            let _ = kv_plane_specs(self.format, self.hot_slots, CTX)?;
            ensure_cuda_available(CTX)?;

            // 1. Drop prefill window buffers FIRST and flush async frees.
            self.prefill_window = None;
            sync_cuda_kv_allocs(CTX)?;

            // 2. Allocate ALL missing per-layer KV+scale planes into a local Vec
            //    FIRST so any allocation failure drops partial buffers cleanly
            //    without leaving `self.layers` half-installed.
            let missing_count = self.layers.iter().filter(|l| l.kv.is_none()).count();
            let mut newly_allocated: Vec<(usize, CudaSsdLayerKvBuffers)> =
                Vec::with_capacity(missing_count);
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if layer.kv.is_none() {
                    #[cfg(any(test, feature = "test-hooks"))]
                    if super::FAIL_EXIT_LAYER_PREFILL_AT_LAYER
                        .with(|cell| cell.get() == Some(layer_idx))
                    {
                        return Err(format!(
                            "{CTX}: injected CUDA allocation failure at layer {layer_idx}"
                        ));
                    }
                    let kv = alloc_kv_buffers(self.format, self.hot_slots, layer_idx, CTX)?;
                    newly_allocated.push((layer_idx, kv));
                }
            }

            // Flush all queued async zero-inits before exposing the new planes.
            sync_cuda_kv_allocs(CTX)?;

            // 3. Install all newly allocated planes atomically.
            for (layer_idx, kv) in newly_allocated {
                self.layers[layer_idx].kv = Some(kv);
            }
            Ok(())
        }

        pub fn has_all_normal_kv_planes(&self) -> bool {
            self.prefill_window.is_none() && self.layers.iter().all(|l| l.kv.is_some())
        }

        pub fn is_in_layer_prefill(&self) -> bool {
            self.prefill_window.is_some()
        }

        pub fn prefill_window_width(&self) -> Option<usize> {
            self.prefill_window.as_ref().map(|w| w.slots.len())
        }

        pub fn active_kv_slots(&self) -> u32 {
            self.prefill_window
                .as_ref()
                .map_or(self.hot_slots, |w| w.window_slots)
        }

        /// On-GPU storage format of this plane set.
        pub fn format(&self) -> SsdKvFormat {
            self.format
        }

        pub fn num_layers(&self) -> usize {
            self.layers.len()
        }

        pub fn hot_slots(&self) -> u32 {
            self.hot_slots
        }

        pub fn num_idx_pages(&self) -> u32 {
            self.num_idx_pages
        }

        pub fn max_bt_blocks(&self) -> u32 {
            self.num_idx_pages
                .saturating_mul(SSD_KV_INDEX_ROWS_PER_PAGE as u32)
        }

        pub fn index_dtype(&self) -> MetalDtype {
            self.format.index_metal_dtype()
        }

        pub fn index_page_bytes(&self) -> usize {
            self.format.index_page_bytes()
        }

        pub fn allocated_bytes(&self) -> u64 {
            let mut total = 0u64;
            for layer in &self.layers {
                total = total
                    .saturating_add(layer.index.length())
                    .saturating_add(layer.bt.length())
                    .saturating_add(layer.res_bits.length());
                if let Some(ref kv) = layer.kv {
                    total = total.saturating_add(kv.length());
                }
            }
            if let Some(ref win) = self.prefill_window {
                for kv in &win.slots {
                    total = total.saturating_add(kv.length());
                }
            }
            total
        }

        pub fn total_bytes(&self) -> u64 {
            self.allocated_bytes()
        }

        /// Return a zero-copy cloned MLX array handle referencing layer
        /// `layer`'s active K plane. Caller owns the returned handle and must
        /// free it with `mlx_sys::mlx_array_delete`.
        pub fn key_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let (kv, _) = self.kv_buffers_and_slots(layer, "SsdKvPlanes::key_array_raw")?;
            kv.key.clone_raw("SsdKvPlanes::key_array_raw")
        }

        /// Return a zero-copy cloned MLX array handle referencing layer
        /// `layer`'s active V plane. Caller owns the returned handle and must
        /// free it with `mlx_sys::mlx_array_delete`.
        pub fn value_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let (kv, _) = self.kv_buffers_and_slots(layer, "SsdKvPlanes::value_array_raw")?;
            kv.value.clone_raw("SsdKvPlanes::value_array_raw")
        }

        /// Return zero-copy cloned MLX array handles referencing layer `layer`'s
        /// active `(k_scales, v_scales)` planes. Returns `Err` for scaleless
        /// formats (use [`Self::opt_scale_arrays_raw`] when scales are optional).
        pub fn scale_arrays_raw(
            &self,
            layer: usize,
        ) -> Result<(*mut mlx_sys::mlx_array, *mut mlx_sys::mlx_array), String> {
            self.opt_scale_arrays_raw(layer)?.ok_or_else(|| {
                format!(
                    "SsdKvPlanes::scale_arrays_raw: format {:?} has no scale planes",
                    self.format
                )
            })
        }

        /// Format-aware optional variant of [`Self::scale_arrays_raw`],
        /// returning `Ok(None)` for scaleless formats such as
        /// [`SsdKvFormat::Bf16`].
        pub fn opt_scale_arrays_raw(
            &self,
            layer: usize,
        ) -> Result<Option<(*mut mlx_sys::mlx_array, *mut mlx_sys::mlx_array)>, String> {
            let (kv, _) = self.kv_buffers_and_slots(layer, "SsdKvPlanes::opt_scale_arrays_raw")?;
            let Some((ref ks, ref vs)) = kv.scales else {
                return Ok(None);
            };
            let k_arr = ks.clone_raw("SsdKvPlanes::opt_scale_arrays_raw(k)")?;
            match vs.clone_raw("SsdKvPlanes::opt_scale_arrays_raw(v)") {
                Ok(v_arr) => Ok(Some((k_arr, v_arr))),
                Err(err) => {
                    // SAFETY: `k_arr` is uniquely owned here and will not be returned.
                    unsafe { mlx_sys::mlx_array_delete(k_arr) };
                    Err(err)
                }
            }
        }

        /// Return a zero-copy cloned MLX array handle referencing layer
        /// `layer`'s index plane. Caller owns the returned handle and must free
        /// it with `mlx_sys::mlx_array_delete`.
        pub fn index_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let layer_bufs = self.layer(layer, "SsdKvPlanes::index_array_raw")?;
            layer_bufs.index.clone_raw("SsdKvPlanes::index_array_raw")
        }

        /// Return a zero-copy cloned MLX array handle referencing layer
        /// `layer`'s persistent `[1, max_bt_blocks]` Int32 block table plane.
        /// Caller owns the returned handle and must free it with
        /// `mlx_sys::mlx_array_delete`.
        pub fn bt_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let layer_bufs = self.layer(layer, "SsdKvPlanes::bt_array_raw")?;
            layer_bufs.bt.clone_raw("SsdKvPlanes::bt_array_raw")
        }

        /// Return a zero-copy cloned MLX array handle referencing layer
        /// `layer`'s persistent `[max_bt_blocks.div_ceil(32)]` Uint32 residency
        /// bitmap plane. Caller owns the returned handle and must free it with
        /// `mlx_sys::mlx_array_delete`.
        pub fn res_bits_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let layer_bufs = self.layer(layer, "SsdKvPlanes::res_bits_array_raw")?;
            layer_bufs
                .res_bits
                .clone_raw("SsdKvPlanes::res_bits_array_raw")
        }

        /// # Safety
        ///
        /// See the macOS implementation.
        pub unsafe fn read_kv_slot_to_disk(
            &self,
            _layer: usize,
            _slot: u32,
            _kv_dst: &mut [u8; SSD_KV_DISK_RECORD_BYTES],
            _scales_dst: &mut [f32; SSD_KV_SCALE_COUNT_PER_SLOT],
        ) -> Result<(), String> {
            Err(METAL_ONLY_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation.
        pub unsafe fn write_kv_slot_from_disk(
            &self,
            _layer: usize,
            _slot: u32,
            _kv_src: &[u8; SSD_KV_DISK_RECORD_BYTES],
            _scales_src: &[f32; SSD_KV_SCALE_COUNT_PER_SLOT],
        ) -> Result<(), String> {
            Err(METAL_ONLY_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation.
        pub unsafe fn read_kv_slot_scales(
            &self,
            _layer: usize,
            _slot: u32,
            _scales_dst: &mut [f32; SSD_KV_SCALE_COUNT_PER_SLOT],
        ) -> Result<(), String> {
            Err(METAL_ONLY_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation.
        pub unsafe fn read_kv_slot_scales_bf16(
            &self,
            _layer: usize,
            _slot: u32,
            _scales_dst: &mut [u16; SSD_KV_SCALE_COUNT_PER_SLOT],
        ) -> Result<(), String> {
            Err(METAL_ONLY_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// for `layer` and no concurrent CPU writes to `(layer, slot)`.
        pub unsafe fn read_kv_slot(
            &self,
            layer: usize,
            slot: u32,
            dst: &mut [u8; SSD_KV_RECORD_BYTES],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `read_kv_slot_slice`.
            unsafe { self.read_kv_slot_slice(layer, slot, dst) }
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// for `layer` and exclusive CPU access to `(layer, slot)`.
        pub unsafe fn write_kv_slot(
            &self,
            layer: usize,
            slot: u32,
            src: &[u8; SSD_KV_RECORD_BYTES],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_kv_slot_slice`.
            unsafe { self.write_kv_slot_slice(layer, slot, src) }
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// for `layer` and exclusive CPU access to `(layer, page_idx)`.
        pub unsafe fn write_index_page_bytes(
            &self,
            layer: usize,
            page_idx: u32,
            src: &[u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_index_page_slice`.
            unsafe { self.write_index_page_slice(layer, page_idx, src) }
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// for `layer` and no concurrent CPU writes to `(layer, page_idx)`.
        pub unsafe fn read_index_page_bytes(
            &self,
            layer: usize,
            page_idx: u32,
            dst: &mut [u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `read_index_page_slice`.
            unsafe { self.read_index_page_slice(layer, page_idx, dst) }
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// for `layer` and exclusive CPU access to `(layer, page_idx)`.
        pub unsafe fn write_index_page(
            &self,
            layer: usize,
            page_idx: u32,
            src: &[u8; SSD_KV_INDEX_PAGE_BYTES],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_index_page_slice`.
            unsafe { self.write_index_page_slice(layer, page_idx, src) }
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// for `layer` and no concurrent CPU writes to `(layer, page_idx)`.
        pub unsafe fn read_index_page(
            &self,
            layer: usize,
            page_idx: u32,
            dst: &mut [u8; SSD_KV_INDEX_PAGE_BYTES],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `read_index_page_slice`.
            unsafe { self.read_index_page_slice(layer, page_idx, dst) }
        }

        /// Format-aware slice read of one 4-token KV record from `(layer, slot)`
        /// into `dst` (must have length `self.format().record_bytes()`).
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::read_kv_slot`].
        pub unsafe fn read_kv_slot_slice(
            &self,
            layer: usize,
            slot: u32,
            dst: &mut [u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `read_kv_slots_batch`.
            unsafe { self.read_kv_slots_batch(layer, &[slot], dst) }
        }

        /// Format-aware slice write of one 4-token KV record from `src` (must
        /// have length `self.format().record_bytes()`) into `(layer, slot)`.
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::write_kv_slot`].
        pub unsafe fn write_kv_slot_slice(
            &self,
            layer: usize,
            slot: u32,
            src: &[u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_kv_slots_batch`.
            unsafe { self.write_kv_slots_batch(layer, &[slot], src) }
        }

        /// Batched format-aware D2H read of `slots.len()` 4-token KV records
        /// from `layer` into `dst` via a single `mlx_cuda_kv_copy_d2h_batch`.
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::read_kv_slot`] for every slot in `slots`.
        pub unsafe fn read_kv_slots_batch(
            &self,
            layer: usize,
            slots: &[u32],
            dst: &mut [u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `read_kv_slots_batch_impl`.
            unsafe { self.read_kv_slots_batch_impl(layer, slots, dst, true) }
        }

        /// Batched format-aware D2H read of `slots.len()` 4-token KV records
        /// from `layer` into `dst` on `cuda_alloc_stream()` WITHOUT synchronizing
        /// MLX's default GPU compute stream.
        ///
        /// # Safety
        ///
        /// Caller MUST have already synchronized all GPU streams that wrote
        /// `layer`'s target slots before calling this method, and those slots
        /// must be disjoint from any work concurrently executing on MLX's
        /// default GPU compute stream.
        pub unsafe fn read_kv_slots_batch_no_compute_sync(
            &self,
            layer: usize,
            slots: &[u32],
            dst: &mut [u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `read_kv_slots_batch_impl`.
            unsafe { self.read_kv_slots_batch_impl(layer, slots, dst, false) }
        }

        unsafe fn read_kv_slots_batch_impl(
            &self,
            layer: usize,
            slots: &[u32],
            dst: &mut [u8],
            sync_compute_stream: bool,
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::read_kv_slots_batch";
            let (kv, active_slots) = self.kv_buffers_and_slots(layer, CTX)?;
            let rec_bytes = self.format.record_bytes();
            let expected = slots
                .len()
                .checked_mul(rec_bytes)
                .ok_or_else(|| format!("{CTX}: dst length overflows usize"))?;
            if dst.len() != expected {
                return Err(format!(
                    "{CTX}: dst length {} != expected {} ({} slots x {rec_bytes} for {:?})",
                    dst.len(),
                    expected,
                    slots.len(),
                    self.format
                ));
            }
            if slots.is_empty() {
                return Ok(());
            }

            let k_bytes = self.format.k_slot_bytes();
            let v_bytes = self.format.v_slot_bytes();
            let scale_bytes = self.format.scale_slot_bytes();
            let v_off = self.format.v_record_offset();
            let ks_off = self.format.k_scale_record_offset();
            let vs_off = self.format.v_scale_record_offset();

            let sub_planes = if kv.scales.is_some() { 4usize } else { 2usize };
            let cap = slots.len().saturating_mul(sub_planes);
            let mut srcs: Vec<*const mlx_sys::mlx_array> = Vec::with_capacity(cap);
            let mut src_offsets: Vec<usize> = Vec::with_capacity(cap);
            let mut host_dsts: Vec<*mut std::ffi::c_void> = Vec::with_capacity(cap);
            let mut nbytes: Vec<usize> = Vec::with_capacity(cap);

            let dst_base = dst.as_mut_ptr();
            for (i, &slot) in slots.iter().enumerate() {
                if slot >= active_slots {
                    return Err(format!("{CTX}: slot {slot} >= active slots {active_slots}"));
                }
                let k_off = checked_slot_offset(&kv.key, slot, k_bytes, CTX)?;
                let v_plane_off = checked_slot_offset(&kv.value, slot, v_bytes, CTX)?;
                // SAFETY: `i * rec_bytes + rec_bytes <= dst.len()` validated above.
                let rec_ptr = unsafe { dst_base.add(i * rec_bytes) };

                srcs.push(kv.key.as_ptr() as *const mlx_sys::mlx_array);
                src_offsets.push(k_off);
                host_dsts.push(rec_ptr as *mut std::ffi::c_void);
                nbytes.push(k_bytes);

                srcs.push(kv.value.as_ptr() as *const mlx_sys::mlx_array);
                src_offsets.push(v_plane_off);
                // SAFETY: `v_off + v_bytes <= rec_bytes`.
                host_dsts.push(unsafe { rec_ptr.add(v_off) } as *mut std::ffi::c_void);
                nbytes.push(v_bytes);

                if let Some((ref ks, ref vs)) = kv.scales {
                    let ks_plane_off = checked_slot_offset(ks, slot, scale_bytes, CTX)?;
                    let vs_plane_off = checked_slot_offset(vs, slot, scale_bytes, CTX)?;

                    srcs.push(ks.as_ptr() as *const mlx_sys::mlx_array);
                    src_offsets.push(ks_plane_off);
                    // SAFETY: `ks_off + scale_bytes <= rec_bytes`.
                    host_dsts.push(unsafe { rec_ptr.add(ks_off) } as *mut std::ffi::c_void);
                    nbytes.push(scale_bytes);

                    srcs.push(vs.as_ptr() as *const mlx_sys::mlx_array);
                    src_offsets.push(vs_plane_off);
                    // SAFETY: `vs_off + scale_bytes <= rec_bytes`.
                    host_dsts.push(unsafe { rec_ptr.add(vs_off) } as *mut std::ffi::c_void);
                    nbytes.push(scale_bytes);
                }
            }

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: Every source plane is owned by `&self` for the
                // duration of this synchronized call, every `(slot, sub_plane)`
                // offset was bounds-checked above, and `dst` is exclusively
                // borrowed with disjoint sub-ranges for every descriptor.
                unsafe {
                    if sync_compute_stream {
                        mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                            srcs.as_ptr(),
                            src_offsets.as_ptr(),
                            host_dsts.as_ptr(),
                            nbytes.as_ptr(),
                            srcs.len(),
                        )
                    } else {
                        mlx_sys::mlx_cuda_kv_copy_d2h_batch_no_compute_sync(
                            srcs.as_ptr(),
                            src_offsets.as_ptr(),
                            host_dsts.as_ptr(),
                            nbytes.as_ptr(),
                            srcs.len(),
                        )
                    }
                }
            };
            if !ok {
                return Err(format!(
                    "{CTX}: {} failed",
                    if sync_compute_stream {
                        "mlx_cuda_kv_copy_d2h_batch"
                    } else {
                        "mlx_cuda_kv_copy_d2h_batch_no_compute_sync"
                    }
                ));
            }
            Ok(())
        }

        /// Batched format-aware H2D write of `slots.len()` 4-token KV records
        /// from `src` into `layer` via a single `mlx_cuda_kv_copy_h2d_batch`.
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::write_kv_slot`] for every slot in `slots`.
        pub unsafe fn write_kv_slots_batch(
            &self,
            layer: usize,
            slots: &[u32],
            src: &[u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_kv_slots_batch_impl`.
            unsafe { self.write_kv_slots_batch_impl(layer, slots, src, true) }
        }

        /// Batched format-aware H2D write of `slots.len()` 4-token KV records
        /// from `src` into `layer` on `cuda_alloc_stream()` WITHOUT synchronizing
        /// MLX's default GPU compute stream.
        ///
        /// # Safety
        ///
        /// Caller MUST have already synchronized all GPU streams that read/write
        /// `layer`'s target slots before calling this method, and those slots
        /// must be disjoint from any work concurrently executing on MLX's
        /// default GPU compute stream.
        pub unsafe fn write_kv_slots_batch_no_compute_sync(
            &self,
            layer: usize,
            slots: &[u32],
            src: &[u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_kv_slots_batch_impl`.
            unsafe { self.write_kv_slots_batch_impl(layer, slots, src, false) }
        }

        unsafe fn write_kv_slots_batch_impl(
            &self,
            layer: usize,
            slots: &[u32],
            src: &[u8],
            sync_compute_stream: bool,
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::write_kv_slots_batch";
            let (kv, active_slots) = self.kv_buffers_and_slots(layer, CTX)?;
            let rec_bytes = self.format.record_bytes();
            let expected = slots
                .len()
                .checked_mul(rec_bytes)
                .ok_or_else(|| format!("{CTX}: src length overflows usize"))?;
            if src.len() != expected {
                return Err(format!(
                    "{CTX}: src length {} != expected {} ({} slots x {rec_bytes} for {:?})",
                    src.len(),
                    expected,
                    slots.len(),
                    self.format
                ));
            }
            if slots.is_empty() {
                return Ok(());
            }

            let k_bytes = self.format.k_slot_bytes();
            let v_bytes = self.format.v_slot_bytes();
            let scale_bytes = self.format.scale_slot_bytes();
            let v_off = self.format.v_record_offset();
            let ks_off = self.format.k_scale_record_offset();
            let vs_off = self.format.v_scale_record_offset();

            let sub_planes = if kv.scales.is_some() { 4usize } else { 2usize };
            let cap = slots.len().saturating_mul(sub_planes);
            let mut dsts: Vec<*mut mlx_sys::mlx_array> = Vec::with_capacity(cap);
            let mut dst_offsets: Vec<usize> = Vec::with_capacity(cap);
            let mut host_srcs: Vec<*const std::ffi::c_void> = Vec::with_capacity(cap);
            let mut nbytes: Vec<usize> = Vec::with_capacity(cap);

            let src_base = src.as_ptr();
            for (i, &slot) in slots.iter().enumerate() {
                if slot >= active_slots {
                    return Err(format!("{CTX}: slot {slot} >= active slots {active_slots}"));
                }
                let k_off = checked_slot_offset(&kv.key, slot, k_bytes, CTX)?;
                let v_plane_off = checked_slot_offset(&kv.value, slot, v_bytes, CTX)?;
                // SAFETY: `i * rec_bytes + rec_bytes <= src.len()` validated above.
                let rec_ptr = unsafe { src_base.add(i * rec_bytes) };

                dsts.push(kv.key.as_ptr());
                dst_offsets.push(k_off);
                host_srcs.push(rec_ptr as *const std::ffi::c_void);
                nbytes.push(k_bytes);

                dsts.push(kv.value.as_ptr());
                dst_offsets.push(v_plane_off);
                // SAFETY: `v_off + v_bytes <= rec_bytes`.
                host_srcs.push(unsafe { rec_ptr.add(v_off) } as *const std::ffi::c_void);
                nbytes.push(v_bytes);

                if let Some((ref ks, ref vs)) = kv.scales {
                    let ks_plane_off = checked_slot_offset(ks, slot, scale_bytes, CTX)?;
                    let vs_plane_off = checked_slot_offset(vs, slot, scale_bytes, CTX)?;

                    dsts.push(ks.as_ptr());
                    dst_offsets.push(ks_plane_off);
                    // SAFETY: `ks_off + scale_bytes <= rec_bytes`.
                    host_srcs.push(unsafe { rec_ptr.add(ks_off) } as *const std::ffi::c_void);
                    nbytes.push(scale_bytes);

                    dsts.push(vs.as_ptr());
                    dst_offsets.push(vs_plane_off);
                    // SAFETY: `vs_off + scale_bytes <= rec_bytes`.
                    host_srcs.push(unsafe { rec_ptr.add(vs_off) } as *const std::ffi::c_void);
                    nbytes.push(scale_bytes);
                }
            }

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: Every destination plane is owned by `&self` for the
                // duration of this synchronized call, every `(slot, sub_plane)`
                // offset was bounds-checked above, and `src` remains valid
                // until the H2D batch completes on `cuda_alloc_stream()`.
                unsafe {
                    if sync_compute_stream {
                        mlx_sys::mlx_cuda_kv_copy_h2d_batch(
                            dsts.as_ptr(),
                            dst_offsets.as_ptr(),
                            host_srcs.as_ptr(),
                            nbytes.as_ptr(),
                            dsts.len(),
                        )
                    } else {
                        mlx_sys::mlx_cuda_kv_copy_h2d_batch_no_compute_sync(
                            dsts.as_ptr(),
                            dst_offsets.as_ptr(),
                            host_srcs.as_ptr(),
                            nbytes.as_ptr(),
                            dsts.len(),
                        )
                    }
                }
            };
            if !ok {
                return Err(format!(
                    "{CTX}: {} failed",
                    if sync_compute_stream {
                        "mlx_cuda_kv_copy_h2d_batch"
                    } else {
                        "mlx_cuda_kv_copy_h2d_batch_no_compute_sync"
                    }
                ));
            }
            Ok(())
        }

        /// Coalesced H2D upload of KV slots (`slots`/`kv_src`, may be empty for
        /// meta-only delta patches) together with sorted, non-overlapping
        /// patches into `layer`'s persistent `bt` (`bt_runs`) and `res_bits`
        /// (`res_runs`) device planes in ONE `mlx_cuda_kv_copy_h2d_batch[_no_compute_sync]` call.
        ///
        /// # Safety
        ///
        /// When `sync_compute_stream == false`, caller MUST have already
        /// synchronized all GPU streams that read/write `layer`'s target KV
        /// slots, `bt`, and `res_bits` planes, and those planes must be
        /// disjoint from any work concurrently executing on MLX's default GPU
        /// compute stream.
        pub unsafe fn write_kv_slots_and_patch_meta(
            &self,
            layer: usize,
            slots: &[u32],
            kv_src: &[u8],
            bt_runs: &[(u32, &[i32])],
            res_runs: &[(u32, &[u32])],
            sync_compute_stream: bool,
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::write_kv_slots_and_patch_meta";
            let layer_bufs = self.layer(layer, CTX)?;

            let rec_bytes = self.format.record_bytes();
            let expected_kv = slots
                .len()
                .checked_mul(rec_bytes)
                .ok_or_else(|| format!("{CTX}: kv_src length overflows usize"))?;
            if kv_src.len() != expected_kv {
                return Err(format!(
                    "{CTX}: kv_src length {} != expected {} ({} slots x {rec_bytes} for {:?})",
                    kv_src.len(),
                    expected_kv,
                    slots.len(),
                    self.format
                ));
            }

            let kv_sub_planes = if self.format.has_scales() {
                4usize
            } else {
                2usize
            };
            let cap = slots
                .len()
                .saturating_mul(kv_sub_planes)
                .saturating_add(bt_runs.len())
                .saturating_add(res_runs.len());
            if cap == 0 {
                return Ok(());
            }

            let mut dsts: Vec<*mut mlx_sys::mlx_array> = Vec::with_capacity(cap);
            let mut dst_offsets: Vec<usize> = Vec::with_capacity(cap);
            let mut host_srcs: Vec<*const std::ffi::c_void> = Vec::with_capacity(cap);
            let mut nbytes: Vec<usize> = Vec::with_capacity(cap);

            if !slots.is_empty() {
                let (kv, active_slots) = self.kv_buffers_and_slots(layer, CTX)?;
                let k_bytes = self.format.k_slot_bytes();
                let v_bytes = self.format.v_slot_bytes();
                let scale_bytes = self.format.scale_slot_bytes();
                let v_off = self.format.v_record_offset();
                let ks_off = self.format.k_scale_record_offset();
                let vs_off = self.format.v_scale_record_offset();

                let src_base = kv_src.as_ptr();
                for (i, &slot) in slots.iter().enumerate() {
                    if slot >= active_slots {
                        return Err(format!("{CTX}: slot {slot} >= active slots {active_slots}"));
                    }
                    let k_off = checked_slot_offset(&kv.key, slot, k_bytes, CTX)?;
                    let v_plane_off = checked_slot_offset(&kv.value, slot, v_bytes, CTX)?;
                    // SAFETY: `i * rec_bytes + rec_bytes <= kv_src.len()` validated above.
                    let rec_ptr = unsafe { src_base.add(i * rec_bytes) };

                    dsts.push(kv.key.as_ptr());
                    dst_offsets.push(k_off);
                    host_srcs.push(rec_ptr as *const std::ffi::c_void);
                    nbytes.push(k_bytes);

                    dsts.push(kv.value.as_ptr());
                    dst_offsets.push(v_plane_off);
                    // SAFETY: `v_off + v_bytes <= rec_bytes`.
                    host_srcs.push(unsafe { rec_ptr.add(v_off) } as *const std::ffi::c_void);
                    nbytes.push(v_bytes);

                    if let Some((ref ks, ref vs)) = kv.scales {
                        let ks_plane_off = checked_slot_offset(ks, slot, scale_bytes, CTX)?;
                        let vs_plane_off = checked_slot_offset(vs, slot, scale_bytes, CTX)?;

                        dsts.push(ks.as_ptr());
                        dst_offsets.push(ks_plane_off);
                        // SAFETY: `ks_off + scale_bytes <= rec_bytes`.
                        host_srcs.push(unsafe { rec_ptr.add(ks_off) } as *const std::ffi::c_void);
                        nbytes.push(scale_bytes);

                        dsts.push(vs.as_ptr());
                        dst_offsets.push(vs_plane_off);
                        // SAFETY: `vs_off + scale_bytes <= rec_bytes`.
                        host_srcs.push(unsafe { rec_ptr.add(vs_off) } as *const std::ffi::c_void);
                        nbytes.push(scale_bytes);
                    }
                }
            }

            let bt_allocated = usize::try_from(layer_bufs.bt.length()).map_err(|_| {
                format!(
                    "{CTX}: bt plane length {} overflows usize",
                    layer_bufs.bt.length()
                )
            })?;
            let mut prev_bt_end = 0usize;
            for &(start_block, vals) in bt_runs {
                if vals.is_empty() {
                    continue;
                }
                let off = (start_block as usize)
                    .checked_mul(4)
                    .ok_or_else(|| format!("{CTX}: bt start_block {start_block} overflows"))?;
                let len = std::mem::size_of_val(vals);
                let end = off
                    .checked_add(len)
                    .ok_or_else(|| format!("{CTX}: bt run range overflows"))?;
                if off < prev_bt_end {
                    return Err(format!(
                        "{CTX}: bt_runs must be sorted and non-overlapping (off={off} < prev_end={prev_bt_end})"
                    ));
                }
                if end > bt_allocated {
                    return Err(format!(
                        "{CTX}: bt run {off}..{end} exceeds bt plane length {bt_allocated}"
                    ));
                }
                prev_bt_end = end;
                dsts.push(layer_bufs.bt.as_ptr());
                dst_offsets.push(off);
                host_srcs.push(vals.as_ptr().cast::<std::ffi::c_void>());
                nbytes.push(len);
            }

            let res_allocated = usize::try_from(layer_bufs.res_bits.length()).map_err(|_| {
                format!(
                    "{CTX}: res_bits plane length {} overflows usize",
                    layer_bufs.res_bits.length()
                )
            })?;
            let mut prev_res_end = 0usize;
            for &(start_word, vals) in res_runs {
                if vals.is_empty() {
                    continue;
                }
                let off = (start_word as usize)
                    .checked_mul(4)
                    .ok_or_else(|| format!("{CTX}: res start_word {start_word} overflows"))?;
                let len = std::mem::size_of_val(vals);
                let end = off
                    .checked_add(len)
                    .ok_or_else(|| format!("{CTX}: res run range overflows"))?;
                if off < prev_res_end {
                    return Err(format!(
                        "{CTX}: res_runs must be sorted and non-overlapping (off={off} < prev_end={prev_res_end})"
                    ));
                }
                if end > res_allocated {
                    return Err(format!(
                        "{CTX}: res run {off}..{end} exceeds res_bits plane length {res_allocated}"
                    ));
                }
                prev_res_end = end;
                dsts.push(layer_bufs.res_bits.as_ptr());
                dst_offsets.push(off);
                host_srcs.push(vals.as_ptr().cast::<std::ffi::c_void>());
                nbytes.push(len);
            }

            if dsts.is_empty() {
                return Ok(());
            }

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: Every destination plane is owned by `&self` for the
                // duration of this synchronized call, all byte ranges were
                // bounds- and overlap-checked above, and `kv_src`/`bt_runs`/`res_runs`
                // remain valid until the H2D batch completes on `cuda_alloc_stream()`.
                unsafe {
                    if sync_compute_stream {
                        mlx_sys::mlx_cuda_kv_copy_h2d_batch(
                            dsts.as_ptr(),
                            dst_offsets.as_ptr(),
                            host_srcs.as_ptr(),
                            nbytes.as_ptr(),
                            dsts.len(),
                        )
                    } else {
                        mlx_sys::mlx_cuda_kv_copy_h2d_batch_no_compute_sync(
                            dsts.as_ptr(),
                            dst_offsets.as_ptr(),
                            host_srcs.as_ptr(),
                            nbytes.as_ptr(),
                            dsts.len(),
                        )
                    }
                }
            };
            if !ok {
                return Err(format!(
                    "{CTX}: {} failed",
                    if sync_compute_stream {
                        "mlx_cuda_kv_copy_h2d_batch"
                    } else {
                        "mlx_cuda_kv_copy_h2d_batch_no_compute_sync"
                    }
                ));
            }
            Ok(())
        }

        /// Format-aware slice write of one index page from `src` (must have
        /// length `self.format().index_page_bytes()`) into `(layer, page_idx)`.
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::write_index_page`].
        pub unsafe fn write_index_page_slice(
            &self,
            layer: usize,
            page_idx: u32,
            src: &[u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_index_pages_batch`.
            unsafe { self.write_index_pages_batch(layer, &[page_idx], src) }
        }

        /// Format-aware slice read of one index page from `(layer, page_idx)`
        /// into `dst` (must have length `self.format().index_page_bytes()`).
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::read_index_page`].
        pub unsafe fn read_index_page_slice(
            &self,
            layer: usize,
            page_idx: u32,
            dst: &mut [u8],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `read_index_pages_batch`.
            unsafe { self.read_index_pages_batch(layer, &[page_idx], dst) }
        }

        /// Batched format-aware H2D write of `pages.len()` index pages from
        /// `src` into `layer` via a single `mlx_cuda_kv_copy_h2d_batch`.
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::write_index_page`] for every page in `pages`.
        pub unsafe fn write_index_pages_batch(
            &self,
            layer: usize,
            pages: &[u32],
            src: &[u8],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::write_index_pages_batch";
            let layer_bufs = self.layer(layer, CTX)?;
            let page_bytes = self.format.index_page_bytes();
            let expected = pages
                .len()
                .checked_mul(page_bytes)
                .ok_or_else(|| format!("{CTX}: src length overflows usize"))?;
            if src.len() != expected {
                return Err(format!(
                    "{CTX}: src length {} != expected {} ({} pages x {page_bytes} for {:?})",
                    src.len(),
                    expected,
                    pages.len(),
                    self.format
                ));
            }
            if pages.is_empty() {
                return Ok(());
            }

            let mut dsts: Vec<*mut mlx_sys::mlx_array> = Vec::with_capacity(pages.len());
            let mut dst_offsets: Vec<usize> = Vec::with_capacity(pages.len());
            let mut host_srcs: Vec<*const std::ffi::c_void> = Vec::with_capacity(pages.len());
            let mut nbytes: Vec<usize> = Vec::with_capacity(pages.len());

            let src_base = src.as_ptr();
            for (i, &page_idx) in pages.iter().enumerate() {
                if page_idx >= self.num_idx_pages {
                    return Err(format!(
                        "{CTX}: page_idx {page_idx} >= num_idx_pages {}",
                        self.num_idx_pages
                    ));
                }
                let off = checked_slot_offset(&layer_bufs.index, page_idx, page_bytes, CTX)?;
                dsts.push(layer_bufs.index.as_ptr());
                dst_offsets.push(off);
                // SAFETY: `i * page_bytes + page_bytes <= src.len()` validated above.
                host_srcs.push(unsafe { src_base.add(i * page_bytes) } as *const std::ffi::c_void);
                nbytes.push(page_bytes);
            }

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: Destination index plane is owned by `&self`, offsets
                // were bounds-checked, and `src` stays valid through completion.
                unsafe {
                    mlx_sys::mlx_cuda_kv_copy_h2d_batch(
                        dsts.as_ptr(),
                        dst_offsets.as_ptr(),
                        host_srcs.as_ptr(),
                        nbytes.as_ptr(),
                        dsts.len(),
                    )
                }
            };
            if !ok {
                return Err(format!("{CTX}: mlx_cuda_kv_copy_h2d_batch failed"));
            }
            Ok(())
        }

        /// Batched format-aware D2H read of `pages.len()` index pages from
        /// `layer` into `dst` via a single `mlx_cuda_kv_copy_d2h_batch`.
        ///
        /// # Safety
        ///
        /// Same preconditions as [`Self::read_index_page`] for every page in `pages`.
        pub unsafe fn read_index_pages_batch(
            &self,
            layer: usize,
            pages: &[u32],
            dst: &mut [u8],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::read_index_pages_batch";
            let layer_bufs = self.layer(layer, CTX)?;
            let page_bytes = self.format.index_page_bytes();
            let expected = pages
                .len()
                .checked_mul(page_bytes)
                .ok_or_else(|| format!("{CTX}: dst length overflows usize"))?;
            if dst.len() != expected {
                return Err(format!(
                    "{CTX}: dst length {} != expected {} ({} pages x {page_bytes} for {:?})",
                    dst.len(),
                    expected,
                    pages.len(),
                    self.format
                ));
            }
            if pages.is_empty() {
                return Ok(());
            }

            let mut srcs: Vec<*const mlx_sys::mlx_array> = Vec::with_capacity(pages.len());
            let mut src_offsets: Vec<usize> = Vec::with_capacity(pages.len());
            let mut host_dsts: Vec<*mut std::ffi::c_void> = Vec::with_capacity(pages.len());
            let mut nbytes: Vec<usize> = Vec::with_capacity(pages.len());

            let dst_base = dst.as_mut_ptr();
            for (i, &page_idx) in pages.iter().enumerate() {
                if page_idx >= self.num_idx_pages {
                    return Err(format!(
                        "{CTX}: page_idx {page_idx} >= num_idx_pages {}",
                        self.num_idx_pages
                    ));
                }
                let off = checked_slot_offset(&layer_bufs.index, page_idx, page_bytes, CTX)?;
                srcs.push(layer_bufs.index.as_ptr() as *const mlx_sys::mlx_array);
                src_offsets.push(off);
                // SAFETY: `i * page_bytes + page_bytes <= dst.len()` validated above.
                host_dsts.push(unsafe { dst_base.add(i * page_bytes) } as *mut std::ffi::c_void);
                nbytes.push(page_bytes);
            }

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: Source index plane is owned by `&self`, offsets were
                // bounds-checked, and `dst` is exclusively borrowed with
                // disjoint per-page windows.
                unsafe {
                    mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                        srcs.as_ptr(),
                        src_offsets.as_ptr(),
                        host_dsts.as_ptr(),
                        nbytes.as_ptr(),
                        srcs.len(),
                    )
                }
            };
            if !ok {
                return Err(format!("{CTX}: mlx_cuda_kv_copy_d2h_batch failed"));
            }
            Ok(())
        }

        /// Zero every allocated K, V, scale, and index plane across all layers
        /// and any active prefill window via a single batched H2D transfer from
        /// a static zero buffer (zero extra VRAM allocation).
        ///
        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// across all layers and no concurrent CPU access to any plane byte.
        pub unsafe fn zero_all(&self) -> Result<(), String> {
            #[cfg(any(test, feature = "test-hooks"))]
            if take_injected_zero_all_failure() {
                return Err("SsdKvPlanes::zero_all: injected CUDA H2D clear failure".to_string());
            }
            let chunk_cap = ZERO_HOST_CHUNK.len();
            let zero_ptr = ZERO_HOST_CHUNK.as_ptr() as *const std::ffi::c_void;

            let mut dsts: Vec<*mut mlx_sys::mlx_array> = Vec::new();
            let mut dst_offsets: Vec<usize> = Vec::new();
            let mut host_srcs: Vec<*const std::ffi::c_void> = Vec::new();
            let mut nbytes: Vec<usize> = Vec::new();

            let mut enqueue_plane = |plane: &CudaSsdPlane| {
                let Ok(total_len) = usize::try_from(plane.length()) else {
                    return;
                };
                let mut offset = 0usize;
                while offset < total_len {
                    let len = (total_len - offset).min(chunk_cap);
                    dsts.push(plane.as_ptr());
                    dst_offsets.push(offset);
                    host_srcs.push(zero_ptr);
                    nbytes.push(len);
                    offset += len;
                }
            };

            for layer in &self.layers {
                if let Some(ref kv) = layer.kv {
                    for plane in kv.planes() {
                        enqueue_plane(plane);
                    }
                }
                enqueue_plane(&layer.index);
                enqueue_plane(&layer.bt);
                enqueue_plane(&layer.res_bits);
            }
            if let Some(ref win) = self.prefill_window {
                for kv in &win.slots {
                    for plane in kv.planes() {
                        enqueue_plane(plane);
                    }
                }
            }

            if dsts.is_empty() {
                return Ok(());
            }
            let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
            // SAFETY: Every destination plane is owned by `&self`, all
            // `(plane, offset..offset+len)` slices are strictly disjoint and
            // in-bounds, and `ZERO_HOST_CHUNK` is a `'static` read-only slice
            // of length `>= len`.
            let ok = unsafe {
                mlx_sys::mlx_cuda_kv_copy_h2d_batch(
                    dsts.as_ptr(),
                    dst_offsets.as_ptr(),
                    host_srcs.as_ptr(),
                    nbytes.as_ptr(),
                    dsts.len(),
                )
            };
            if !ok {
                return Err("SsdKvPlanes::zero_all: mlx_cuda_kv_copy_h2d_batch failed".to_string());
            }
            Ok(())
        }
    }

    /// Cross-platform stub for `SsdSharedInt32Table` on non-macOS hosts.
    pub struct SsdSharedInt32Table {
        _private: (),
    }

    impl SsdSharedInt32Table {
        pub fn new(_rows: usize, _cols: usize, _fill: i32) -> Result<Self, String> {
            Err(METAL_ONLY_MSG.to_string())
        }

        pub fn new_with_counter(
            _rows: usize,
            _cols: usize,
            _fill: i32,
            _live_bytes: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
        ) -> Result<Self, String> {
            Err(METAL_ONLY_MSG.to_string())
        }

        pub fn rows(&self) -> usize {
            0
        }

        pub fn cols(&self) -> usize {
            0
        }

        pub fn allocated_bytes(&self) -> u64 {
            0
        }

        pub fn is_uniquely_owned(&mut self) -> bool {
            true
        }

        /// # Safety
        ///
        /// See the macOS implementation.
        pub unsafe fn set(&self, _row: usize, _col: usize, _val: i32) -> Result<(), String> {
            Err(METAL_ONLY_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation.
        pub unsafe fn get(&self, _row: usize, _col: usize) -> Result<i32, String> {
            Err(METAL_ONLY_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation.
        pub unsafe fn write_row(
            &self,
            _row: usize,
            _col_offset: usize,
            _vals: &[i32],
        ) -> Result<(), String> {
            Err(METAL_ONLY_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation.
        pub unsafe fn fill_row_range(
            &self,
            _row: usize,
            _col_start: usize,
            _col_end: usize,
            _val: i32,
        ) -> Result<(), String> {
            Err(METAL_ONLY_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation.
        pub unsafe fn fill_all(&self, _val: i32) {}

        pub fn array_raw(&self, _active_rows: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            Err(METAL_ONLY_MSG.to_string())
        }
    }
}

pub use imp::{SsdKvPlanes, SsdSharedInt32Table};

impl SsdKvPlanes {
    /// Returns `true` when this host supports [`SsdKvPlanes`] (macOS with a
    /// unified-memory Metal device and MLX Metal buffer extraction available,
    /// or non-macOS with CUDA available).
    pub fn is_supported() -> bool {
        is_supported()
    }

    /// Returns `true` when this host supports [`SsdKvPlanes`] in `format`.
    pub fn is_supported_for(format: SsdKvFormat) -> bool {
        is_supported_for(format)
    }

    /// Test hook: force the next CUDA [`SsdKvPlanes::zero_all`] call to fail so
    /// callers can verify error propagation and pool invalidation.
    #[cfg(all(not(target_os = "macos"), any(test, feature = "test-hooks")))]
    pub fn inject_zero_all_failure_once_for_test() {
        imp::inject_zero_all_failure_once();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssd_kv_format_constants_and_dtypes() {
        assert_eq!(SsdKvFormat::Int8.record_bytes(), 4160);
        assert_eq!(SsdKvFormat::Int8.k_slot_bytes(), 2048);
        assert_eq!(SsdKvFormat::Int8.v_slot_bytes(), 2048);
        assert_eq!(SsdKvFormat::Int8.scale_slot_bytes(), 32);
        assert!(SsdKvFormat::Int8.has_scales());
        assert_eq!(SsdKvFormat::Int8.index_page_bytes(), 2048);
        assert!(!SsdKvFormat::Int8.index_is_fp8());
        assert_eq!(SsdKvFormat::Int8.metal_dtype(), MetalDtype::Int8);
        assert_eq!(SsdKvFormat::Int8.index_metal_dtype(), MetalDtype::BFloat16);

        assert_eq!(SsdKvFormat::Nvfp4.record_bytes(), 2304);
        assert_eq!(SsdKvFormat::Nvfp4.k_slot_bytes(), 1024);
        assert_eq!(SsdKvFormat::Nvfp4.v_slot_bytes(), 1024);
        assert_eq!(SsdKvFormat::Nvfp4.scale_slot_bytes(), 128);
        assert!(SsdKvFormat::Nvfp4.has_scales());
        assert_eq!(SsdKvFormat::Nvfp4.index_page_bytes(), 1024);
        assert!(SsdKvFormat::Nvfp4.index_is_fp8());
        assert_eq!(SsdKvFormat::Nvfp4.metal_dtype(), MetalDtype::Nvfp4);
        assert_eq!(SsdKvFormat::Nvfp4.index_metal_dtype(), MetalDtype::Fp8E4M3);

        assert_eq!(SsdKvFormat::Bf16.record_bytes(), 8192);
        assert_eq!(SsdKvFormat::Bf16.k_slot_bytes(), 4096);
        assert_eq!(SsdKvFormat::Bf16.v_slot_bytes(), 4096);
        assert_eq!(SsdKvFormat::Bf16.scale_slot_bytes(), 0);
        assert!(!SsdKvFormat::Bf16.has_scales());
        assert_eq!(SsdKvFormat::Bf16.index_page_bytes(), 2048);
        assert!(!SsdKvFormat::Bf16.index_is_fp8());
        assert_eq!(SsdKvFormat::Bf16.metal_dtype(), MetalDtype::BFloat16);
        assert_eq!(SsdKvFormat::Bf16.index_metal_dtype(), MetalDtype::BFloat16);
    }

    #[test]
    fn ssd_kv_planes_is_supported_matches_top_level() {
        assert_eq!(SsdKvPlanes::is_supported(), is_supported());
        for fmt in [SsdKvFormat::Int8, SsdKvFormat::Nvfp4, SsdKvFormat::Bf16] {
            assert_eq!(SsdKvPlanes::is_supported_for(fmt), is_supported_for(fmt));
        }
        #[cfg(not(target_os = "macos"))]
        {
            // SAFETY: `mlx_cuda_is_available` catches C++ exceptions internally.
            let cuda_avail = unsafe { mlx_sys::mlx_cuda_is_available() };
            assert_eq!(is_supported(), cuda_avail);
            assert_eq!(is_supported_for(SsdKvFormat::Nvfp4), cuda_avail);
            assert_eq!(is_supported_for(SsdKvFormat::Bf16), cuda_avail);
            assert!(!is_supported_for(SsdKvFormat::Int8));
        }
    }

    #[test]
    fn ssd_kv_planes_rejects_zero_dimensions() {
        assert!(SsdKvPlanes::new(0, 16, 4).is_err());
        assert!(SsdKvPlanes::new(2, 0, 4).is_err());
        assert!(SsdKvPlanes::new(2, 16, 0).is_err());
        #[cfg(not(target_os = "macos"))]
        assert!(SsdKvPlanes::new_with_format(2, 16, 4, SsdKvFormat::Int8).is_err());
    }

    #[cfg(target_os = "macos")]
    fn assert_array_meta(
        raw: *mut mlx_sys::mlx_array,
        expected_shape: &[i64],
        expected_dtype: i32,
        expected_nbytes: usize,
        expected_metal_ptr: *mut std::ffi::c_void,
    ) {
        assert!(!raw.is_null(), "mlx_array handle must be non-null");
        unsafe {
            let ndim = mlx_sys::mlx_array_ndim(raw);
            let mut shape = vec![0i64; ndim];
            mlx_sys::mlx_array_shape(raw, shape.as_mut_ptr());
            assert_eq!(shape, expected_shape, "unexpected array shape");
            assert_eq!(
                mlx_sys::mlx_array_dtype(raw),
                expected_dtype,
                "unexpected array dtype"
            );
            assert_eq!(
                mlx_sys::mlx_array_nbytes(raw),
                expected_nbytes,
                "unexpected array nbytes"
            );
            assert_eq!(
                mlx_sys::mlx_array_get_metal_buffer(raw),
                expected_metal_ptr,
                "array view must alias the exact MTLBuffer"
            );
            mlx_sys::mlx_array_delete(raw);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ssd_kv_planes_slot_and_index_roundtrip() {
        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 16;
        const NUM_IDX_PAGES: u32 = 4;

        let planes = match SsdKvPlanes::new(NUM_LAYERS, HOT_SLOTS, NUM_IDX_PAGES) {
            Ok(p) => p,
            Err(e) if e.contains("no Metal device") || e.contains("unified memory") => {
                eprintln!("skipping ssd_kv_planes_slot_and_index_roundtrip: {e}");
                return;
            }
            Err(e) => panic!("unexpected SsdKvPlanes::new failure: {e}"),
        };

        assert_eq!(planes.num_layers(), NUM_LAYERS);
        assert_eq!(planes.hot_slots(), HOT_SLOTS);
        assert_eq!(planes.num_idx_pages(), NUM_IDX_PAGES);

        let expected_per_layer = (HOT_SLOTS as u64)
            * ((SSD_KV_K_SLOT_BYTES + SSD_KV_V_SLOT_BYTES + 2 * SSD_KV_SCALE_SLOT_BYTES) as u64)
            + (NUM_IDX_PAGES as u64) * (SSD_KV_INDEX_PAGE_BYTES as u64);
        assert_eq!(
            planes.allocated_bytes(),
            (NUM_LAYERS as u64) * expected_per_layer
        );

        // Freshly allocated planes must be zero-initialized.
        let mut buf_kv = [0xAAu8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
        unsafe {
            planes.read_kv_slot(0, 0, &mut buf_kv).unwrap();
        }
        assert!(buf_kv.iter().all(|&b| b == 0));
        let mut buf_idx = [0xAAu8; SSD_KV_INDEX_PAGE_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
        unsafe {
            planes.read_index_page(1, 3, &mut buf_idx).unwrap();
        }
        assert!(buf_idx.iter().all(|&b| b == 0));

        // Write distinct patterns across layers and slots/pages.
        let make_kv = |layer: usize, slot: u32| -> [u8; SSD_KV_RECORD_BYTES] {
            let mut rec = [0u8; SSD_KV_RECORD_BYTES];
            for (i, b) in rec.iter_mut().enumerate() {
                *b = ((layer * 53 + (slot as usize) * 97 + i * 13 + 7) % 251) as u8;
            }
            rec
        };
        let make_idx = |layer: usize, page: u32| -> [u8; SSD_KV_INDEX_PAGE_BYTES] {
            let mut rec = [0u8; SSD_KV_INDEX_PAGE_BYTES];
            for (i, b) in rec.iter_mut().enumerate() {
                *b = ((layer * 71 + (page as usize) * 41 + i * 19 + 3) % 251) as u8;
            }
            rec
        };

        let kv_targets = [(0, 0u32), (0, 7), (0, 15), (1, 1), (1, 14)];
        for &(layer, slot) in &kv_targets {
            let expected = make_kv(layer, slot);
            // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
            unsafe {
                planes.write_kv_slot(layer, slot, &expected).unwrap();
            }
        }
        let idx_targets = [(0, 0u32), (0, 3), (1, 1), (1, 2)];
        for &(layer, page) in &idx_targets {
            let expected = make_idx(layer, page);
            // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
            unsafe {
                planes.write_index_page(layer, page, &expected).unwrap();
            }
        }

        // Read back and verify exact byte equality; untouched slots remain zero.
        for &(layer, slot) in &kv_targets {
            let expected = make_kv(layer, slot);
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
            unsafe {
                planes.read_kv_slot(layer, slot, &mut actual).unwrap();
            }
            assert_eq!(actual, expected, "KV mismatch at layer={layer} slot={slot}");
        }
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
        unsafe {
            planes.read_kv_slot(0, 8, &mut buf_kv).unwrap();
        }
        assert!(
            buf_kv.iter().all(|&b| b == 0),
            "untouched KV slot must stay zero"
        );

        for &(layer, page) in &idx_targets {
            let expected = make_idx(layer, page);
            let mut actual = [0u8; SSD_KV_INDEX_PAGE_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
            unsafe {
                planes.read_index_page(layer, page, &mut actual).unwrap();
            }
            assert_eq!(
                actual, expected,
                "index mismatch at layer={layer} page={page}"
            );
        }
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
        unsafe {
            planes.read_index_page(0, 1, &mut buf_idx).unwrap();
        }
        assert!(
            buf_idx.iter().all(|&b| b == 0),
            "untouched index page must stay zero"
        );

        // Verify zero-copy MLX array views for every layer.
        for layer in 0..NUM_LAYERS {
            let [k_ptr, v_ptr, ks_ptr, vs_ptr, idx_ptr] = planes.layer_buffer_ptrs(layer);
            let k = planes.key_array_raw(layer).unwrap();
            assert_array_meta(
                k,
                &[HOT_SLOTS as i64, 2, 4, 256],
                6,
                (HOT_SLOTS as usize) * SSD_KV_K_SLOT_BYTES,
                k_ptr,
            );
            let v = planes.value_array_raw(layer).unwrap();
            assert_array_meta(
                v,
                &[HOT_SLOTS as i64, 2, 4, 256],
                6,
                (HOT_SLOTS as usize) * SSD_KV_V_SLOT_BYTES,
                v_ptr,
            );
            let (ks, vs) = planes.scale_arrays_raw(layer).unwrap();
            assert_array_meta(
                ks,
                &[HOT_SLOTS as i64, 2, 4],
                0,
                (HOT_SLOTS as usize) * SSD_KV_SCALE_SLOT_BYTES,
                ks_ptr,
            );
            assert_array_meta(
                vs,
                &[HOT_SLOTS as i64, 2, 4],
                0,
                (HOT_SLOTS as usize) * SSD_KV_SCALE_SLOT_BYTES,
                vs_ptr,
            );
            let idx = planes.index_array_raw(layer).unwrap();
            assert_array_meta(
                idx,
                &[NUM_IDX_PAGES as i64, 8, 128],
                3,
                (NUM_IDX_PAGES as usize) * SSD_KV_INDEX_PAGE_BYTES,
                idx_ptr,
            );
        }

        // Verify out-of-bounds layer/slot/page return Err.
        assert!(planes.key_array_raw(NUM_LAYERS).is_err());
        assert!(planes.value_array_raw(NUM_LAYERS).is_err());
        assert!(planes.scale_arrays_raw(NUM_LAYERS).is_err());
        assert!(planes.index_array_raw(NUM_LAYERS).is_err());
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
        unsafe {
            assert!(planes.read_kv_slot(NUM_LAYERS, 0, &mut buf_kv).is_err());
            assert!(planes.read_kv_slot(0, HOT_SLOTS, &mut buf_kv).is_err());
            assert!(planes.write_kv_slot(NUM_LAYERS, 0, &buf_kv).is_err());
            assert!(planes.write_kv_slot(0, HOT_SLOTS, &buf_kv).is_err());
            assert!(planes.read_index_page(NUM_LAYERS, 0, &mut buf_idx).is_err());
            assert!(
                planes
                    .read_index_page(0, NUM_IDX_PAGES, &mut buf_idx)
                    .is_err()
            );
            assert!(planes.write_index_page(NUM_LAYERS, 0, &buf_idx).is_err());
            assert!(planes.write_index_page(0, NUM_IDX_PAGES, &buf_idx).is_err());

            // Verify zero_all clears every plane across all layers.
            planes.zero_all().expect("zero_all must succeed");
            for &(layer, slot) in &kv_targets {
                let mut actual = [0xFFu8; SSD_KV_RECORD_BYTES];
                planes.read_kv_slot(layer, slot, &mut actual).unwrap();
                assert!(
                    actual.iter().all(|&b| b == 0),
                    "zero_all did not clear KV layer={layer} slot={slot}"
                );
            }
            for &(layer, page) in &idx_targets {
                let mut actual = [0xFFu8; SSD_KV_INDEX_PAGE_BYTES];
                planes.read_index_page(layer, page, &mut actual).unwrap();
                assert!(
                    actual.iter().all(|&b| b == 0),
                    "zero_all did not clear index layer={layer} page={page}"
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn layer_kv_pool_read_page_layer_split_4tok_exact_mapping() {
        use crate::config::PagedAttentionConfig;
        use crate::layer_kv_pool::{LayerKVPool, PageLayout};
        use crate::metal::MetalDtype;

        const NUM_LAYERS: usize = 2;
        const NUM_BLOCKS: u32 = 4;

        let config = PagedAttentionConfig {
            block_size: 32,
            gpu_memory_mb: 256,
            head_size: 256,
            num_kv_heads: 2,
            num_layers: NUM_LAYERS as u32,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let pool = match LayerKVPool::new_with_layout(
            config.clone(),
            NUM_BLOCKS,
            NUM_BLOCKS,
            MetalDtype::Int8,
            layout,
        ) {
            Ok(p) => p,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping layer_kv_pool_read_page_layer_split_4tok_exact_mapping: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new_with_layout failure: {e}"),
        };

        // 32-token Qwen4 Int8 page per layer:
        //   K = [2, 32, 256] Int8 = 16,384 B; K scales = [2, 32] F32 = 256 B -> key_blob = 16,640 B
        //   V = [2, 32, 256] Int8 = 16,384 B; V scales = [2, 32] F32 = 256 B;
        //   Index = [8, 128] BF16 = 2,048 B -> value_blob = 18,688 B
        const KV_PAGE_BYTES: usize = 2 * 32 * 256;
        const SCALE_PAGE_BYTES: usize = 2 * 32 * 4;
        const IDX_PAGE_BYTES: usize = 8 * 128 * 2;
        assert_eq!(
            pool.block_blob_bytes().unwrap(),
            (
                (KV_PAGE_BYTES + SCALE_PAGE_BYTES) as u64,
                (KV_PAGE_BYTES + SCALE_PAGE_BYTES + IDX_PAGE_BYTES) as u64,
            )
        );

        let tag_kv = |layer: usize, block: u32, is_v: usize, h: usize, t: usize, d: usize| -> u8 {
            let x = (layer as u64)
                .wrapping_mul(0x9E37)
                .wrapping_add((block as u64).wrapping_mul(0x7F4A))
                .wrapping_add((is_v as u64).wrapping_mul(0x517C))
                .wrapping_add((h as u64).wrapping_mul(0x3C6E))
                .wrapping_add((t as u64).wrapping_mul(0x1B87))
                .wrapping_add((d as u64).wrapping_mul(0x0101))
                .wrapping_add(17);
            ((x ^ (x >> 8)) & 0xFF) as u8
        };
        let tag_scale = |layer: usize, block: u32, is_v: usize, h: usize, t: usize| -> [u8; 4] {
            let val: u32 = ((layer as u32) << 24)
                | ((block & 0xF) << 20)
                | ((is_v as u32) << 16)
                | ((h as u32) << 8)
                | (t as u32)
                | 0x0000_8000;
            val.to_le_bytes()
        };
        let tag_index = |layer: usize, block: u32, idx: usize| -> u8 {
            let x = (layer as u64)
                .wrapping_mul(0x45D9)
                .wrapping_add((block as u64).wrapping_mul(0x27D4))
                .wrapping_add((idx as u64).wrapping_mul(0x0131))
                .wrapping_add(0xA5);
            ((x ^ (x >> 8)) & 0xFF) as u8
        };

        // Write distinct payloads to blocks 0 and 2 across all layers.
        for block_id in [0u32, 2u32] {
            let mut owned: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(NUM_LAYERS);
            for layer in 0..NUM_LAYERS {
                let mut key_blob = vec![0u8; KV_PAGE_BYTES + SCALE_PAGE_BYTES];
                let mut val_blob = vec![0u8; KV_PAGE_BYTES + SCALE_PAGE_BYTES + IDX_PAGE_BYTES];
                for h in 0..2 {
                    for t in 0..32 {
                        let kv_base = (h * 32 + t) * 256;
                        for d in 0..256 {
                            key_blob[kv_base + d] = tag_kv(layer, block_id, 0, h, t, d);
                            val_blob[kv_base + d] = tag_kv(layer, block_id, 1, h, t, d);
                        }
                        let s_base = KV_PAGE_BYTES + (h * 32 + t) * 4;
                        key_blob[s_base..s_base + 4]
                            .copy_from_slice(&tag_scale(layer, block_id, 0, h, t));
                        val_blob[s_base..s_base + 4]
                            .copy_from_slice(&tag_scale(layer, block_id, 1, h, t));
                    }
                }
                let idx_base = KV_PAGE_BYTES + SCALE_PAGE_BYTES;
                for i in 0..IDX_PAGE_BYTES {
                    val_blob[idx_base + i] = tag_index(layer, block_id, i);
                }
                owned.push((key_blob, val_blob));
            }
            let refs: Vec<(&[u8], &[u8])> = owned
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            pool.write_block_all_layers(block_id, &refs).unwrap();
        }

        let planes = SsdKvPlanes::new(NUM_LAYERS, 16, NUM_BLOCKS).unwrap();

        for block_id in [0u32, 2u32] {
            for layer in 0..NUM_LAYERS {
                let mut out_kv = [[0u8; SSD_KV_RECORD_BYTES]; 8];
                let mut out_index = [0u8; SSD_KV_INDEX_PAGE_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `pool`; all
                // writes via `write_block_all_layers` have completed and no GPU work is in flight.
                unsafe {
                    pool.read_page_layer_split_4tok(layer, block_id, &mut out_kv, &mut out_index)
                        .unwrap();
                }

                for (sub, rec) in out_kv.iter().enumerate() {
                    for h in 0..2 {
                        for lt in 0..4 {
                            let t = sub * 4 + lt;
                            for d in 0..256 {
                                let k_off = h * 1024 + lt * 256 + d;
                                assert_eq!(
                                    rec[k_off],
                                    tag_kv(layer, block_id, 0, h, t, d),
                                    "K mismatch layer={layer} block={block_id} sub={sub} h={h} t={t} d={d}"
                                );
                                let v_off = 2048 + h * 1024 + lt * 256 + d;
                                assert_eq!(
                                    rec[v_off],
                                    tag_kv(layer, block_id, 1, h, t, d),
                                    "V mismatch layer={layer} block={block_id} sub={sub} h={h} t={t} d={d}"
                                );
                            }
                            let ks_off = 4096 + h * 16 + lt * 4;
                            assert_eq!(
                                &rec[ks_off..ks_off + 4],
                                &tag_scale(layer, block_id, 0, h, t),
                                "K scale mismatch layer={layer} block={block_id} sub={sub} h={h} t={t}"
                            );
                            let vs_off = 4128 + h * 16 + lt * 4;
                            assert_eq!(
                                &rec[vs_off..vs_off + 4],
                                &tag_scale(layer, block_id, 1, h, t),
                                "V scale mismatch layer={layer} block={block_id} sub={sub} h={h} t={t}"
                            );
                        }
                    }

                    // Also round-trip the split 4-token record through SsdKvPlanes.
                    let slot = (block_id / 2) * 8 + (sub as u32);
                    let mut readback = [0u8; SSD_KV_RECORD_BYTES];
                    // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
                    unsafe {
                        planes.write_kv_slot(layer, slot, rec).unwrap();
                        planes.read_kv_slot(layer, slot, &mut readback).unwrap();
                    }
                    assert_eq!(&readback, rec);
                }

                for (i, &byte) in out_index.iter().enumerate() {
                    assert_eq!(
                        byte,
                        tag_index(layer, block_id, i),
                        "index mismatch layer={layer} block={block_id} i={i}"
                    );
                }
                let mut idx_readback = [0u8; SSD_KV_INDEX_PAGE_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
                unsafe {
                    planes
                        .write_index_page(layer, block_id, &out_index)
                        .unwrap();
                    planes
                        .read_index_page(layer, block_id, &mut idx_readback)
                        .unwrap();
                }
                assert_eq!(idx_readback, out_index);
            }
        }

        // Validation error paths.
        let mut out_kv = [[0u8; SSD_KV_RECORD_BYTES]; 8];
        let mut out_index = [0u8; SSD_KV_INDEX_PAGE_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of each pool and no GPU work in flight.
        unsafe {
            assert!(
                pool.read_page_layer_split_4tok(NUM_LAYERS, 0, &mut out_kv, &mut out_index)
                    .is_err()
            );
            assert!(
                pool.read_page_layer_split_4tok(0, NUM_BLOCKS, &mut out_kv, &mut out_index)
                    .is_err()
            );
        }

        // Non-Int8 pool must be rejected.
        let bf16_pool =
            LayerKVPool::new_with_layout(config.clone(), 2, 2, MetalDtype::BFloat16, layout)
                .unwrap();
        // SAFETY: Freshly created single-threaded test pool with no GPU work in flight.
        unsafe {
            assert!(
                bf16_pool
                    .read_page_layer_split_4tok(0, 0, &mut out_kv, &mut out_index)
                    .is_err()
            );
        }

        // Wrong layout (vLLM default, no index plane / not values_token_major) must be rejected.
        let vllm_pool = LayerKVPool::new(config.clone(), 2, 2, MetalDtype::Int8).unwrap();
        // SAFETY: Freshly created single-threaded test pool with no GPU work in flight.
        unsafe {
            assert!(
                vllm_pool
                    .read_page_layer_split_4tok(0, 0, &mut out_kv, &mut out_index)
                    .is_err()
            );
        }

        // Non-shared (private) pool must be rejected.
        let private_pool = LayerKVPool::new_for_test(config, 2, 2, MetalDtype::Int8).unwrap();
        // SAFETY: Freshly created single-threaded test pool with no GPU work in flight.
        unsafe {
            assert!(
                private_pool
                    .read_page_layer_split_4tok(0, 0, &mut out_kv, &mut out_index)
                    .is_err()
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ssd_kv_planes_enter_and_exit_layer_prefill_zero_extra_ram() {
        const NUM_LAYERS: usize = 6;
        const HOT_SLOTS: u32 = 10;
        const NUM_IDX_PAGES: u32 = 8;

        let mut planes = match SsdKvPlanes::new(NUM_LAYERS, HOT_SLOTS, NUM_IDX_PAGES) {
            Ok(p) => p,
            Err(e) if e.contains("no Metal device") || e.contains("unified memory") => {
                eprintln!(
                    "skipping ssd_kv_planes_enter_and_exit_layer_prefill_zero_extra_ram: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected SsdKvPlanes::new failure: {e}"),
        };

        let normal_bytes = planes.allocated_bytes();
        assert!(!planes.is_in_layer_prefill());
        assert_eq!(planes.active_kv_slots(), HOT_SLOTS);

        // Write sentinel index page on layer 4; it must survive enter/exit untouched.
        let idx_sentinel = [0x5Au8; SSD_KV_INDEX_PAGE_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work.
        unsafe {
            planes.write_index_page(4, 3, &idx_sentinel).unwrap();
        }

        // Reject invalid geometries without disturbing normal buffers.
        assert!(planes.enter_layer_prefill(0, 10).is_err());
        assert!(planes.enter_layer_prefill(NUM_LAYERS + 1, 5).is_err());
        assert!(planes.enter_layer_prefill(2, 0).is_err());
        assert!(planes.enter_layer_prefill(3, 21).is_err()); // 3*21 = 63 > 6*10 = 60
        assert!(!planes.is_in_layer_prefill());
        assert_eq!(planes.allocated_bytes(), normal_bytes);

        // Enter layer prefill with width=2, window_slots=28 (56 <= 60).
        planes.enter_layer_prefill(2, 28).unwrap();
        assert!(planes.is_in_layer_prefill());
        assert_eq!(planes.prefill_window_width(), Some(2));
        assert_eq!(planes.active_kv_slots(), 28);
        assert!(
            planes.allocated_bytes() <= normal_bytes,
            "prefill window allocated_bytes ({}) must not exceed normal ({normal_bytes})",
            planes.allocated_bytes()
        );
        // Re-entering while active must fail.
        assert!(planes.enter_layer_prefill(2, 28).is_err());

        // Verify layer routing `layer % width` and expanded slot bounds `0..28`.
        let rec_a = [0x11u8; SSD_KV_RECORD_BYTES];
        let rec_b = [0x22u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work.
        unsafe {
            planes.write_kv_slot(0, 27, &rec_a).unwrap();
            planes.write_kv_slot(1, 27, &rec_b).unwrap();
            let mut out = [0u8; SSD_KV_RECORD_BYTES];
            // Layer 2 aliases slot `2 % 2 = 0`; layer 3 aliases slot `3 % 2 = 1`.
            planes.read_kv_slot(2, 27, &mut out).unwrap();
            assert_eq!(out, rec_a);
            planes.read_kv_slot(3, 27, &mut out).unwrap();
            assert_eq!(out, rec_b);
            assert!(planes.read_kv_slot(0, 28, &mut out).is_err());
        }

        // Verify MLX views have shape `[28, 2, 4, 256]` and `[28, 2, 4]`.
        let [k_ptr, v_ptr, ks_ptr, vs_ptr, idx_ptr] = planes.layer_buffer_ptrs(2);
        let [k0_ptr, _, _, _, _] = planes.layer_buffer_ptrs(0);
        assert_eq!(
            k_ptr, k0_ptr,
            "layer 2 must share window buffer 0 with layer 0"
        );
        assert_array_meta(
            planes.key_array_raw(2).unwrap(),
            &[28, 2, 4, 256],
            6,
            28 * SSD_KV_K_SLOT_BYTES,
            k_ptr,
        );
        assert_array_meta(
            planes.value_array_raw(2).unwrap(),
            &[28, 2, 4, 256],
            6,
            28 * SSD_KV_V_SLOT_BYTES,
            v_ptr,
        );
        let (ks, vs) = planes.scale_arrays_raw(2).unwrap();
        assert_array_meta(ks, &[28, 2, 4], 0, 28 * SSD_KV_SCALE_SLOT_BYTES, ks_ptr);
        assert_array_meta(vs, &[28, 2, 4], 0, 28 * SSD_KV_SCALE_SLOT_BYTES, vs_ptr);
        assert_array_meta(
            planes.index_array_raw(2).unwrap(),
            &[NUM_IDX_PAGES as i64, 8, 128],
            3,
            (NUM_IDX_PAGES as usize) * SSD_KV_INDEX_PAGE_BYTES,
            idx_ptr,
        );

        // Exit layer prefill and confirm normal buffers + untouched index page.
        planes.exit_layer_prefill().unwrap();
        assert!(planes.has_all_normal_kv_planes());
        assert!(!planes.is_in_layer_prefill());
        assert_eq!(planes.prefill_window_width(), None);
        assert_eq!(planes.active_kv_slots(), HOT_SLOTS);
        assert_eq!(planes.allocated_bytes(), normal_bytes);
        // Idempotent second exit.
        planes.exit_layer_prefill().unwrap();

        let mut idx_readback = [0u8; SSD_KV_INDEX_PAGE_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work.
        unsafe {
            planes.read_index_page(4, 3, &mut idx_readback).unwrap();
        }
        assert_eq!(idx_readback, idx_sentinel);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ssd_kv_planes_exit_layer_prefill_atomic_rollback_and_recovery() {
        const NUM_LAYERS: usize = 3;
        const HOT_SLOTS: u32 = 8;
        const NUM_IDX_PAGES: u32 = 4;

        let mut planes = match SsdKvPlanes::new(NUM_LAYERS, HOT_SLOTS, NUM_IDX_PAGES) {
            Ok(p) => p,
            Err(e) if e.contains("no Metal device") || e.contains("unified memory") => {
                eprintln!(
                    "skipping ssd_kv_planes_exit_layer_prefill_atomic_rollback_and_recovery: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected SsdKvPlanes::new failure: {e}"),
        };

        let normal_bytes = planes.allocated_bytes();
        assert!(planes.has_all_normal_kv_planes());

        planes.enter_layer_prefill(1, 20).unwrap();
        assert!(planes.is_in_layer_prefill());
        assert!(!planes.has_all_normal_kv_planes());

        // Inject an allocation failure on layer 1: layer 0's newly allocated
        // buffers MUST be dropped cleanly and NOT installed into `self.layers`.
        {
            let _guard = scoped_fail_exit_layer_prefill_at_layer(Some(1));
            let err = planes
                .exit_layer_prefill()
                .expect_err("layer 1 allocation failure must propagate");
            assert!(err.contains("layer 1"), "unexpected error: {err}");
        }

        assert!(!planes.is_in_layer_prefill());
        assert!(!planes.has_all_normal_kv_planes());
        for layer in 0..NUM_LAYERS {
            assert!(
                planes.key_array_raw(layer).is_err(),
                "layer {layer} must not be partially installed after failed exit_layer_prefill"
            );
        }
        let expected_index_bytes =
            (NUM_LAYERS * (NUM_IDX_PAGES as usize) * SSD_KV_INDEX_PAGE_BYTES) as u64;
        assert!(
            planes.allocated_bytes() < normal_bytes
                && planes.allocated_bytes() >= expected_index_bytes,
            "allocated_bytes ({}) after failed exit must reflect index buffers only (normal={normal_bytes})",
            planes.allocated_bytes()
        );

        // Once pressure subsides, retrying `exit_layer_prefill()` restores all layers cleanly.
        planes.exit_layer_prefill().unwrap();
        assert!(planes.has_all_normal_kv_planes());
        assert_eq!(planes.allocated_bytes(), normal_bytes);
        for layer in 0..NUM_LAYERS {
            let raw = planes.key_array_raw(layer).unwrap();
            unsafe {
                mlx_sys::mlx_array_delete(raw);
            }
        }
    }
    #[test]
    fn bf16_and_fp8_e4m3_rne_conversions_exact() {
        // F32 <-> BF16 RNE edge cases: +/-0, +/-Inf, NaN, tie-to-even, subnormal.
        assert_eq!(f32_to_bf16_rne(0.0), 0x0000);
        assert_eq!(f32_to_bf16_rne(-0.0), 0x8000);
        assert_eq!(f32_to_bf16_rne(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16_rne(f32::NEG_INFINITY), 0xFF80);
        let qnan = f32_to_bf16_rne(f32::from_bits(0x7F80_0001));
        assert!(bf16_to_f32(qnan).is_nan(), "NaN must not truncate to Inf");
        // Tie to even vs tie to odd around 1.0 (0x3F80_0000):
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F81_8000)), 0x3F82);
        // Subnormal rounding:
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x0000_8001)), 0x0001);

        // FP8 E4M3FN encoder & 256-entry LUT round-trip across every non-NaN bit pattern.
        assert_eq!(f32_to_fp8_e4m3_rne(0.0), 0x00);
        assert_eq!(f32_to_fp8_e4m3_rne(-0.0), 0x00);
        assert_eq!(f32_to_fp8_e4m3_rne(f32::NAN), 0x00);
        assert_eq!(f32_to_fp8_e4m3_rne(-f32::NAN), 0x00);
        assert_eq!(f32_to_fp8_e4m3_rne(f32::INFINITY), 0x7E);
        assert_eq!(f32_to_fp8_e4m3_rne(f32::NEG_INFINITY), 0xFE);
        assert_eq!(f32_to_fp8_e4m3_rne(1000.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3_rne(-1000.0), 0xFE);
        assert_eq!(f32_to_fp8_e4m3_rne(448.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3_rne(-448.0), 0xFE);
        assert_eq!(f32_to_fp8_e4m3_rne(1.0), 0x38);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xFE), -448.0);
        assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(fp8_e4m3_to_f32(0x08), 1.0 / 64.0);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3_to_f32(0xFF).is_nan());

        for b in 0u8..=255u8 {
            if b == 0x7F || b == 0xFF {
                continue;
            }
            let f = fp8_e4m3_to_f32(b);
            let re = f32_to_fp8_e4m3_rne(f);
            let expected = if b == 0x80 { 0x00 } else { b };
            assert_eq!(
                re, expected,
                "FP8 E4M3 round-trip mismatch for 0x{b:02x} (f={f})"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ssd_kv_planes_fp8_index_disk_split_and_shared_block_table() {
        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 8;
        const NUM_IDX_PAGES: u32 = 16;

        let bf16_planes = match SsdKvPlanes::new_with_index_dtype(
            NUM_LAYERS,
            HOT_SLOTS,
            NUM_IDX_PAGES,
            MetalDtype::BFloat16,
        ) {
            Ok(p) => p,
            Err(e) if e.contains("no Metal device") || e.contains("unified memory") => return,
            Err(e) => panic!("unexpected BF16 SsdKvPlanes failure: {e}"),
        };
        let fp8_planes = SsdKvPlanes::new_with_index_dtype(
            NUM_LAYERS,
            HOT_SLOTS,
            NUM_IDX_PAGES,
            MetalDtype::Fp8E4M3,
        )
        .unwrap();

        assert_eq!(bf16_planes.index_dtype(), MetalDtype::BFloat16);
        assert_eq!(bf16_planes.index_page_bytes(), SSD_KV_INDEX_PAGE_BYTES_BF16);
        assert_eq!(fp8_planes.index_dtype(), MetalDtype::Fp8E4M3);
        assert_eq!(fp8_planes.index_page_bytes(), SSD_KV_INDEX_PAGE_BYTES_FP8);

        let expected_saving =
            (NUM_LAYERS as u64) * u64::from(NUM_IDX_PAGES) * (SSD_KV_INDEX_PAGE_BYTES_FP8 as u64);
        assert_eq!(
            bf16_planes.total_bytes() - fp8_planes.total_bytes(),
            expected_saving,
            "FP8 index planes must use exact half the index bytes of BF16"
        );

        // Verify Uint8 MLX view on FP8 index plane (`BridgeDType::UINT8 = 5`).
        let [_, _, _, _, fp8_idx_ptr] = fp8_planes.layer_buffer_ptrs(1);
        assert_array_meta(
            fp8_planes.index_array_raw(1).unwrap(),
            &[NUM_IDX_PAGES as i64, 8, 128],
            5,
            (NUM_IDX_PAGES as usize) * SSD_KV_INDEX_PAGE_BYTES_FP8,
            fp8_idx_ptr,
        );

        // Verify 4,096 B KV + 16 F32 scales split round-trip.
        let mut kv_in = [0u8; SSD_KV_DISK_RECORD_BYTES];
        for (i, b) in kv_in.iter_mut().enumerate() {
            *b = ((i * 37 + 19) % 251) as u8;
        }
        let scales_in: [f32; SSD_KV_SCALE_COUNT_PER_SLOT] =
            std::array::from_fn(|i| ((i as f32) + 1.0) * 0.123_456_79);
        let mut kv_out = [0u8; SSD_KV_DISK_RECORD_BYTES];
        let mut scales_out = [0.0f32; SSD_KV_SCALE_COUNT_PER_SLOT];
        let mut packed = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership and no GPU work.
        unsafe {
            fp8_planes
                .write_kv_slot_from_disk(1, 5, &kv_in, &scales_in)
                .unwrap();
            fp8_planes
                .read_kv_slot_to_disk(1, 5, &mut kv_out, &mut scales_out)
                .unwrap();
            fp8_planes.read_kv_slot(1, 5, &mut packed).unwrap();
        }
        assert_eq!(kv_out, kv_in);
        for i in 0..SSD_KV_SCALE_COUNT_PER_SLOT {
            assert_eq!(scales_out[i].to_bits(), scales_in[i].to_bits());
            let off = SSD_KV_DISK_RECORD_BYTES + i * 4;
            assert_eq!(
                &packed[off..off + 4],
                &scales_in[i].to_ne_bytes(),
                "packed read_kv_slot must agree bit-for-bit with scales sidecar"
            );
        }

        // Verify FP8 index page byte read/write round-trip and BF16-only rejection.
        let mut fp8_page = [0u8; SSD_KV_INDEX_PAGE_BYTES_FP8];
        for (i, b) in fp8_page.iter_mut().enumerate() {
            *b = (i % 126) as u8;
        }
        let mut fp8_readback = [0u8; SSD_KV_INDEX_PAGE_BYTES_FP8];
        let dummy_bf16 = [0u8; SSD_KV_INDEX_PAGE_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership and no GPU work.
        unsafe {
            assert!(fp8_planes.write_index_page(0, 0, &dummy_bf16).is_err());
            fp8_planes.write_index_page_bytes(0, 3, &fp8_page).unwrap();
            fp8_planes
                .read_index_page_bytes(0, 3, &mut fp8_readback)
                .unwrap();
        }
        assert_eq!(fp8_readback, fp8_page);

        // Verify reusable StorageModeShared Int32 block table helper (cached ptr path).
        let shared_bt = SsdSharedInt32Table::new(4, 32, -1).unwrap();
        // SAFETY: Single-threaded test with exclusive ownership and no GPU work.
        unsafe {
            assert_eq!(shared_bt.get(2, 15).unwrap(), -1);
            shared_bt.set(2, 15, 77).unwrap();
            assert_eq!(shared_bt.get(2, 15).unwrap(), 77);
            shared_bt.write_row(1, 4, &[10, 11, 12]).unwrap();
            assert_eq!(shared_bt.get(1, 5).unwrap(), 11);
            shared_bt.fill_row_range(0, 2, 6, 42).unwrap();
            assert_eq!(shared_bt.get(0, 1).unwrap(), -1);
            assert_eq!(shared_bt.get(0, 2).unwrap(), 42);
            assert_eq!(shared_bt.get(0, 5).unwrap(), 42);
            assert_eq!(shared_bt.get(0, 6).unwrap(), -1);
            assert!(shared_bt.set(4, 0, 1).is_err());
            assert!(shared_bt.get(0, 32).is_err());
            assert!(shared_bt.write_row(0, 30, &[1, 2, 3]).is_err());
            assert!(shared_bt.fill_row_range(0, 5, 4, 1).is_err());
            shared_bt.fill_all(9);
            assert_eq!(shared_bt.get(3, 31).unwrap(), 9);
            assert_eq!(shared_bt.get(0, 0).unwrap(), 9);
        }
        // Repeated `is_supported()` calls hit the cached `OnceLock` deterministically.
        assert_eq!(is_supported(), SsdKvPlanes::is_supported());
        assert_eq!(is_supported(), SsdKvPlanes::is_supported());
        let raw = shared_bt.array_raw(3).unwrap();
        assert!(!raw.is_null());
        unsafe {
            assert_eq!(mlx_sys::mlx_array_dtype(raw), 1); // Int32
            assert_eq!(mlx_sys::mlx_array_nbytes(raw), 3 * 32 * 4);
            mlx_sys::mlx_array_delete(raw);
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn assert_cuda_array_meta(
        raw: *mut mlx_sys::mlx_array,
        expected_shape: &[i64],
        expected_dtype: i32,
        expected_nbytes: usize,
    ) {
        assert!(!raw.is_null(), "mlx_array handle must be non-null");
        unsafe {
            let ndim = mlx_sys::mlx_array_ndim(raw);
            let mut shape = vec![0i64; ndim];
            mlx_sys::mlx_array_shape(raw, shape.as_mut_ptr());
            assert_eq!(shape, expected_shape, "unexpected CUDA array shape");
            assert_eq!(
                mlx_sys::mlx_array_dtype(raw),
                expected_dtype,
                "unexpected CUDA array dtype"
            );
            assert_eq!(
                mlx_sys::mlx_array_nbytes(raw),
                expected_nbytes,
                "unexpected CUDA array nbytes"
            );
            mlx_sys::mlx_array_delete(raw);
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn run_cuda_slot_and_index_roundtrip(format: SsdKvFormat) {
        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 16;
        const NUM_IDX_PAGES: u32 = 4;

        let planes =
            match SsdKvPlanes::new_with_format(NUM_LAYERS, HOT_SLOTS, NUM_IDX_PAGES, format) {
                Ok(p) => p,
                Err(e) if e.contains("CUDA is unavailable") => {
                    eprintln!("skipping CUDA SsdKvPlanes roundtrip ({format:?}): {e}");
                    return;
                }
                Err(e) => {
                    panic!("unexpected SsdKvPlanes::new_with_format({format:?}) failure: {e}")
                }
            };

        assert_eq!(planes.format(), format);
        assert_eq!(planes.num_layers(), NUM_LAYERS);
        assert_eq!(planes.hot_slots(), HOT_SLOTS);
        assert_eq!(planes.num_idx_pages(), NUM_IDX_PAGES);

        let rec_bytes = format.record_bytes();
        let idx_bytes = format.index_page_bytes();
        let max_bt_blocks = u64::from(NUM_IDX_PAGES) * (SSD_KV_INDEX_ROWS_PER_PAGE as u64);
        let meta_per_layer = max_bt_blocks * 4 + max_bt_blocks.div_ceil(32) * 4;
        let expected_per_layer = u64::from(HOT_SLOTS) * (rec_bytes as u64)
            + u64::from(NUM_IDX_PAGES) * (idx_bytes as u64)
            + meta_per_layer;
        assert_eq!(
            planes.allocated_bytes(),
            (NUM_LAYERS as u64) * expected_per_layer
        );

        // Freshly allocated planes must be zero-initialized.
        let mut buf_kv = vec![0xAAu8; rec_bytes];
        unsafe {
            planes.read_kv_slot_slice(0, 0, &mut buf_kv).unwrap();
        }
        assert!(buf_kv.iter().all(|&b| b == 0), "fresh KV slot must be zero");
        let mut buf_idx = vec![0xAAu8; idx_bytes];
        unsafe {
            planes.read_index_page_slice(1, 3, &mut buf_idx).unwrap();
        }
        assert!(
            buf_idx.iter().all(|&b| b == 0),
            "fresh index page must be zero"
        );

        let make_kv = |layer: usize, slot: u32| -> Vec<u8> {
            (0..rec_bytes)
                .map(|i| ((layer * 53 + (slot as usize) * 97 + i * 13 + 7) % 251) as u8)
                .collect()
        };
        let make_idx = |layer: usize, page: u32| -> Vec<u8> {
            (0..idx_bytes)
                .map(|i| ((layer * 71 + (page as usize) * 41 + i * 19 + 3) % 251) as u8)
                .collect()
        };

        // Batched KV write + readback across multiple non-contiguous slots.
        for layer in 0..NUM_LAYERS {
            let slots = [0u32, 5, 11, 15];
            let mut batch_src = Vec::with_capacity(slots.len() * rec_bytes);
            for &slot in &slots {
                batch_src.extend_from_slice(&make_kv(layer, slot));
            }
            let mut batch_dst = vec![0xEEu8; slots.len() * rec_bytes];
            unsafe {
                planes
                    .write_kv_slots_batch(layer, &slots, &batch_src)
                    .unwrap();
                planes
                    .read_kv_slots_batch(layer, &slots, &mut batch_dst)
                    .unwrap();
            }
            assert_eq!(
                batch_dst, batch_src,
                "batched KV roundtrip mismatch ({format:?} layer={layer})"
            );

            // Untouched slot remains zero.
            let mut untouched = vec![0xFFu8; rec_bytes];
            unsafe {
                planes.read_kv_slot_slice(layer, 8, &mut untouched).unwrap();
            }
            assert!(
                untouched.iter().all(|&b| b == 0),
                "untouched KV slot must stay zero"
            );

            // Batched index write + readback.
            let pages = [0u32, 2, 3];
            let mut idx_src = Vec::with_capacity(pages.len() * idx_bytes);
            for &page in &pages {
                idx_src.extend_from_slice(&make_idx(layer, page));
            }
            let mut idx_dst = vec![0xDDu8; pages.len() * idx_bytes];
            unsafe {
                planes
                    .write_index_pages_batch(layer, &pages, &idx_src)
                    .unwrap();
                planes
                    .read_index_pages_batch(layer, &pages, &mut idx_dst)
                    .unwrap();
            }
            assert_eq!(
                idx_dst, idx_src,
                "batched index roundtrip mismatch ({format:?} layer={layer})"
            );

            // Untouched index page remains zero.
            let mut untouched_idx = vec![0xFFu8; idx_bytes];
            unsafe {
                planes
                    .read_index_page_slice(layer, 1, &mut untouched_idx)
                    .unwrap();
            }
            assert!(
                untouched_idx.iter().all(|&b| b == 0),
                "untouched index page must stay zero"
            );
        }

        // Verify zero-copy MLX array handles match expected shapes & dtypes.
        let (kv_shape, kv_dtype, idx_dtype) = match format {
            SsdKvFormat::Nvfp4 => ([HOT_SLOTS as i64, 2, 4, 128], 5, 5),
            SsdKvFormat::Bf16 => ([HOT_SLOTS as i64, 2, 4, 256], 3, 3),
            SsdKvFormat::Int8 => unreachable!(),
        };
        for layer in 0..NUM_LAYERS {
            assert_cuda_array_meta(
                planes.key_array_raw(layer).unwrap(),
                &kv_shape,
                kv_dtype,
                (HOT_SLOTS as usize) * format.k_slot_bytes(),
            );
            assert_cuda_array_meta(
                planes.value_array_raw(layer).unwrap(),
                &kv_shape,
                kv_dtype,
                (HOT_SLOTS as usize) * format.v_slot_bytes(),
            );
            match format {
                SsdKvFormat::Nvfp4 => {
                    let (ks, vs) = planes
                        .opt_scale_arrays_raw(layer)
                        .unwrap()
                        .expect("Nvfp4 must have scale planes");
                    assert_cuda_array_meta(
                        ks,
                        &[HOT_SLOTS as i64, 2, 4, 16],
                        5,
                        (HOT_SLOTS as usize) * format.scale_slot_bytes(),
                    );
                    assert_cuda_array_meta(
                        vs,
                        &[HOT_SLOTS as i64, 2, 4, 16],
                        5,
                        (HOT_SLOTS as usize) * format.scale_slot_bytes(),
                    );
                    let (ks2, vs2) = planes.scale_arrays_raw(layer).unwrap();
                    unsafe {
                        mlx_sys::mlx_array_delete(ks2);
                        mlx_sys::mlx_array_delete(vs2);
                    }
                }
                SsdKvFormat::Bf16 => {
                    assert!(planes.opt_scale_arrays_raw(layer).unwrap().is_none());
                    assert!(planes.scale_arrays_raw(layer).is_err());
                }
                SsdKvFormat::Int8 => unreachable!(),
            }
            assert_cuda_array_meta(
                planes.index_array_raw(layer).unwrap(),
                &[NUM_IDX_PAGES as i64, 8, 128],
                idx_dtype,
                (NUM_IDX_PAGES as usize) * idx_bytes,
            );
        }

        // Validation error paths.
        assert!(planes.key_array_raw(NUM_LAYERS).is_err());
        assert!(planes.value_array_raw(NUM_LAYERS).is_err());
        assert!(planes.opt_scale_arrays_raw(NUM_LAYERS).is_err());
        assert!(planes.index_array_raw(NUM_LAYERS).is_err());
        unsafe {
            assert!(
                planes
                    .read_kv_slot_slice(NUM_LAYERS, 0, &mut buf_kv)
                    .is_err()
            );
            assert!(
                planes
                    .read_kv_slot_slice(0, HOT_SLOTS, &mut buf_kv)
                    .is_err()
            );
            assert!(
                planes
                    .read_kv_slot_slice(0, 0, &mut buf_kv[..rec_bytes - 1])
                    .is_err()
            );
            assert!(planes.write_kv_slot_slice(0, HOT_SLOTS, &buf_kv).is_err());
            assert!(
                planes
                    .write_kv_slot_slice(0, 0, &buf_kv[..rec_bytes - 1])
                    .is_err()
            );
            assert!(
                planes
                    .read_index_page_slice(NUM_LAYERS, 0, &mut buf_idx)
                    .is_err()
            );
            assert!(
                planes
                    .read_index_page_slice(0, NUM_IDX_PAGES, &mut buf_idx)
                    .is_err()
            );
            assert!(
                planes
                    .write_index_page_slice(0, 0, &buf_idx[..idx_bytes - 1])
                    .is_err()
            );

            // Empty batch is a valid no-op.
            planes.write_kv_slots_batch(0, &[], &[]).unwrap();
            planes.read_kv_slots_batch(0, &[], &mut []).unwrap();
            planes.write_index_pages_batch(0, &[], &[]).unwrap();
            planes.read_index_pages_batch(0, &[], &mut []).unwrap();

            // zero_all clears every plane across all layers.
            planes.zero_all().expect("zero_all must succeed");
            for layer in 0..NUM_LAYERS {
                for slot in [0u32, 5, 11, 15] {
                    let mut actual = vec![0xFFu8; rec_bytes];
                    planes.read_kv_slot_slice(layer, slot, &mut actual).unwrap();
                    assert!(
                        actual.iter().all(|&b| b == 0),
                        "zero_all did not clear KV ({format:?} layer={layer} slot={slot})"
                    );
                }
                for page in [0u32, 2, 3] {
                    let mut actual = vec![0xFFu8; idx_bytes];
                    planes
                        .read_index_page_slice(layer, page, &mut actual)
                        .unwrap();
                    assert!(
                        actual.iter().all(|&b| b == 0),
                        "zero_all did not clear index ({format:?} layer={layer} page={page})"
                    );
                }
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_planes_nvfp4_roundtrip() {
        run_cuda_slot_and_index_roundtrip(SsdKvFormat::Nvfp4);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_planes_bf16_roundtrip() {
        run_cuda_slot_and_index_roundtrip(SsdKvFormat::Bf16);
    }

    #[cfg(not(target_os = "macos"))]
    fn run_cuda_enter_exit_prefill_and_rollback(format: SsdKvFormat) {
        const NUM_LAYERS: usize = 6;
        const HOT_SLOTS: u32 = 10;
        const NUM_IDX_PAGES: u32 = 8;

        let mut planes =
            match SsdKvPlanes::new_with_format(NUM_LAYERS, HOT_SLOTS, NUM_IDX_PAGES, format) {
                Ok(p) => p,
                Err(e) if e.contains("CUDA is unavailable") => {
                    eprintln!("skipping CUDA prefill test ({format:?}): {e}");
                    return;
                }
                Err(e) => {
                    panic!("unexpected SsdKvPlanes::new_with_format({format:?}) failure: {e}")
                }
            };

        let normal_bytes = planes.allocated_bytes();
        let rec_bytes = format.record_bytes();
        let idx_bytes = format.index_page_bytes();

        // Sentinel index page must survive enter/exit untouched.
        let idx_sentinel = vec![0x5Au8; idx_bytes];
        unsafe {
            planes.write_index_page_slice(4, 3, &idx_sentinel).unwrap();
        }

        // Invalid geometries rejected without mutating state.
        assert!(planes.enter_layer_prefill(0, 10).is_err());
        assert!(planes.enter_layer_prefill(NUM_LAYERS + 1, 5).is_err());
        assert!(planes.enter_layer_prefill(2, 0).is_err());
        assert!(planes.enter_layer_prefill(3, 21).is_err()); // 63 > 60
        assert!(!planes.is_in_layer_prefill());
        assert_eq!(planes.allocated_bytes(), normal_bytes);

        // Enter layer prefill with width=2, window_slots=28 (56 <= 60).
        planes.enter_layer_prefill(2, 28).unwrap();
        assert!(planes.is_in_layer_prefill());
        assert_eq!(planes.prefill_window_width(), Some(2));
        assert_eq!(planes.active_kv_slots(), 28);
        assert!(
            planes.allocated_bytes() <= normal_bytes,
            "prefill allocated_bytes ({}) must not exceed normal ({normal_bytes})",
            planes.allocated_bytes()
        );
        assert!(planes.enter_layer_prefill(2, 28).is_err());

        // Layer routing `layer % width` and expanded slot bounds `0..28`.
        let rec_a = vec![0x11u8; rec_bytes];
        let rec_b = vec![0x22u8; rec_bytes];
        unsafe {
            planes.write_kv_slot_slice(0, 27, &rec_a).unwrap();
            planes.write_kv_slot_slice(1, 27, &rec_b).unwrap();
            let mut out = vec![0u8; rec_bytes];
            planes.read_kv_slot_slice(2, 27, &mut out).unwrap();
            assert_eq!(out, rec_a);
            planes.read_kv_slot_slice(3, 27, &mut out).unwrap();
            assert_eq!(out, rec_b);
            assert!(planes.read_kv_slot_slice(0, 28, &mut out).is_err());
        }

        // Inject allocation failure at layer 2 during exit_layer_prefill:
        // layers 0..2 partial allocations MUST roll back atomically.
        {
            let _guard = scoped_fail_exit_layer_prefill_at_layer(Some(2));
            let err = planes
                .exit_layer_prefill()
                .expect_err("layer 2 allocation failure must propagate");
            assert!(err.contains("layer 2"), "unexpected error: {err}");
        }
        assert!(!planes.is_in_layer_prefill());
        assert!(!planes.has_all_normal_kv_planes());
        for layer in 0..NUM_LAYERS {
            assert!(
                planes.key_array_raw(layer).is_err(),
                "layer {layer} must not be partially installed after failed exit_layer_prefill"
            );
        }
        let max_bt_blocks = u64::from(NUM_IDX_PAGES) * (SSD_KV_INDEX_ROWS_PER_PAGE as u64);
        let meta_per_layer = max_bt_blocks * 4 + max_bt_blocks.div_ceil(32) * 4;
        let expected_index_only =
            (NUM_LAYERS as u64) * (u64::from(NUM_IDX_PAGES) * (idx_bytes as u64) + meta_per_layer);
        assert_eq!(planes.allocated_bytes(), expected_index_only);

        // Retry exit_layer_prefill succeeds and restores full normal capacity + index sentinel.
        planes.exit_layer_prefill().unwrap();
        assert!(planes.has_all_normal_kv_planes());
        assert_eq!(planes.active_kv_slots(), HOT_SLOTS);
        assert_eq!(planes.allocated_bytes(), normal_bytes);
        // Idempotent second exit.
        planes.exit_layer_prefill().unwrap();

        let mut idx_readback = vec![0u8; idx_bytes];
        unsafe {
            planes
                .read_index_page_slice(4, 3, &mut idx_readback)
                .unwrap();
        }
        assert_eq!(idx_readback, idx_sentinel);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_planes_enter_exit_prefill_nvfp4_and_bf16() {
        run_cuda_enter_exit_prefill_and_rollback(SsdKvFormat::Nvfp4);
        run_cuda_enter_exit_prefill_and_rollback(SsdKvFormat::Bf16);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_planes_concurrent_worker_writes() {
        use std::sync::Arc;

        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 32;
        const NUM_IDX_PAGES: u32 = 4;
        const NUM_WORKERS: usize = 4;
        const SLOTS_PER_WORKER: u32 = HOT_SLOTS / (NUM_WORKERS as u32);

        let format = SsdKvFormat::Nvfp4;
        let planes =
            match SsdKvPlanes::new_with_format(NUM_LAYERS, HOT_SLOTS, NUM_IDX_PAGES, format) {
                Ok(p) => Arc::new(p),
                Err(e) if e.contains("CUDA is unavailable") => {
                    eprintln!("skipping cuda_ssd_kv_planes_concurrent_worker_writes: {e}");
                    return;
                }
                Err(e) => panic!("unexpected SsdKvPlanes::new_with_format failure: {e}"),
            };

        let rec_bytes = format.record_bytes();
        let make_rec = move |layer: usize, slot: u32| -> Vec<u8> {
            (0..rec_bytes)
                .map(|i| ((layer * 37 + (slot as usize) * 89 + i * 11 + 5) % 251) as u8)
                .collect()
        };

        let mut handles = Vec::with_capacity(NUM_WORKERS);
        for worker_id in 0..NUM_WORKERS {
            let planes = Arc::clone(&planes);
            handles.push(std::thread::spawn(move || {
                let start = (worker_id as u32) * SLOTS_PER_WORKER;
                let slots: Vec<u32> = (start..start + SLOTS_PER_WORKER).collect();
                for layer in 0..NUM_LAYERS {
                    let mut payload = Vec::with_capacity(slots.len() * rec_bytes);
                    for &slot in &slots {
                        payload.extend_from_slice(&make_rec(layer, slot));
                    }
                    // SAFETY: Workers write strictly disjoint slot ranges with no GPU work in flight.
                    unsafe {
                        planes
                            .write_kv_slots_batch(layer, &slots, &payload)
                            .unwrap();
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }

        // Verify all 32 slots across all layers read back bit-exact.
        let all_slots: Vec<u32> = (0..HOT_SLOTS).collect();
        for layer in 0..NUM_LAYERS {
            let mut actual = vec![0u8; all_slots.len() * rec_bytes];
            unsafe {
                planes
                    .read_kv_slots_batch(layer, &all_slots, &mut actual)
                    .unwrap();
            }
            for &slot in &all_slots {
                let expected = make_rec(layer, slot);
                let s = (slot as usize) * rec_bytes;
                assert_eq!(
                    &actual[s..s + rec_bytes],
                    expected.as_slice(),
                    "concurrent write mismatch layer={layer} slot={slot}"
                );
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn run_cuda_layer_kv_pool_split_4tok_exact_mapping(format: SsdKvFormat) {
        use crate::config::PagedAttentionConfig;
        use crate::layer_kv_pool::{LayerKVPool, PageLayout};

        const NUM_LAYERS: usize = 2;
        const NUM_BLOCKS: u32 = 4;

        let config = PagedAttentionConfig {
            block_size: 32,
            gpu_memory_mb: 256,
            head_size: 256,
            num_kv_heads: 2,
            num_layers: NUM_LAYERS as u32,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let pool = match LayerKVPool::new_with_index_dtype(
            config.clone(),
            NUM_BLOCKS,
            NUM_BLOCKS,
            format.metal_dtype(),
            layout,
            format.index_metal_dtype(),
        ) {
            Ok(p) => p,
            Err(e) if e.contains("CUDA is unavailable") => {
                eprintln!("skipping CUDA split_4tok test ({format:?}): {e}");
                return;
            }
            Err(e) => {
                panic!("unexpected LayerKVPool::new_with_index_dtype({format:?}) failure: {e}")
            }
        };

        let kv_row_bytes = format.kv_row_bytes();
        let scale_row_bytes = format.scale_row_bytes();
        let kv_page_bytes = 2 * 32 * kv_row_bytes;
        let scale_page_bytes = 2 * 32 * scale_row_bytes;
        let idx_page_bytes = format.index_page_bytes();
        assert_eq!(
            pool.block_blob_bytes().unwrap(),
            (
                (kv_page_bytes + scale_page_bytes) as u64,
                (kv_page_bytes + scale_page_bytes + idx_page_bytes) as u64,
            )
        );

        let tag_kv = |layer: usize, block: u32, is_v: usize, h: usize, t: usize, b: usize| -> u8 {
            let x = (layer as u64)
                .wrapping_mul(0x9E37)
                .wrapping_add((block as u64).wrapping_mul(0x7F4A))
                .wrapping_add((is_v as u64).wrapping_mul(0x517C))
                .wrapping_add((h as u64).wrapping_mul(0x3C6E))
                .wrapping_add((t as u64).wrapping_mul(0x1B87))
                .wrapping_add((b as u64).wrapping_mul(0x0101))
                .wrapping_add(17);
            ((x ^ (x >> 8)) & 0xFF) as u8
        };
        let tag_scale =
            |layer: usize, block: u32, is_v: usize, h: usize, t: usize, b: usize| -> u8 {
                let x = (layer as u64)
                    .wrapping_mul(0x2545)
                    .wrapping_add((block as u64).wrapping_mul(0x4F6C))
                    .wrapping_add((is_v as u64).wrapping_mul(0x6C8E))
                    .wrapping_add((h as u64).wrapping_mul(0x1D2B))
                    .wrapping_add((t as u64).wrapping_mul(0x0917))
                    .wrapping_add((b as u64).wrapping_mul(0x0043))
                    .wrapping_add(0x55);
                ((x ^ (x >> 8)) & 0xFF) as u8
            };
        let tag_index = |layer: usize, block: u32, idx: usize| -> u8 {
            let x = (layer as u64)
                .wrapping_mul(0x45D9)
                .wrapping_add((block as u64).wrapping_mul(0x27D4))
                .wrapping_add((idx as u64).wrapping_mul(0x0131))
                .wrapping_add(0xA5);
            ((x ^ (x >> 8)) & 0xFF) as u8
        };

        // Populate blocks 0 and 2 across all layers.
        for block_id in [0u32, 2u32] {
            let mut owned: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(NUM_LAYERS);
            for layer in 0..NUM_LAYERS {
                let mut key_blob = vec![0u8; kv_page_bytes + scale_page_bytes];
                let mut val_blob = vec![0u8; kv_page_bytes + scale_page_bytes + idx_page_bytes];
                for h in 0..2 {
                    for t in 0..32 {
                        let kv_base = (h * 32 + t) * kv_row_bytes;
                        for b in 0..kv_row_bytes {
                            key_blob[kv_base + b] = tag_kv(layer, block_id, 0, h, t, b);
                            val_blob[kv_base + b] = tag_kv(layer, block_id, 1, h, t, b);
                        }
                        if scale_row_bytes > 0 {
                            let s_base = kv_page_bytes + (h * 32 + t) * scale_row_bytes;
                            for b in 0..scale_row_bytes {
                                key_blob[s_base + b] = tag_scale(layer, block_id, 0, h, t, b);
                                val_blob[s_base + b] = tag_scale(layer, block_id, 1, h, t, b);
                            }
                        }
                    }
                }
                let idx_base = kv_page_bytes + scale_page_bytes;
                for i in 0..idx_page_bytes {
                    val_blob[idx_base + i] = tag_index(layer, block_id, i);
                }
                owned.push((key_blob, val_blob));
            }
            let refs: Vec<(&[u8], &[u8])> = owned
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            pool.write_block_all_layers(block_id, &refs).unwrap();
        }

        let planes = SsdKvPlanes::new_with_format(NUM_LAYERS, 16, NUM_BLOCKS, format).unwrap();
        let rec_bytes = format.record_bytes();
        let head_kv_chunk = 4 * kv_row_bytes;
        let head_scale_chunk = 4 * scale_row_bytes;
        let v_off = format.v_record_offset();
        let ks_off = format.k_scale_record_offset();
        let vs_off = format.v_scale_record_offset();

        let verify_split_page = |layer: usize, block_id: u32, kv_8rec: &[u8], idx_page: &[u8]| {
            for sub in 0..8 {
                let rec = &kv_8rec[sub * rec_bytes..(sub + 1) * rec_bytes];
                for h in 0..2 {
                    for lt in 0..4 {
                        let t = sub * 4 + lt;
                        for b in 0..kv_row_bytes {
                            let k_off = h * head_kv_chunk + lt * kv_row_bytes + b;
                            assert_eq!(
                                rec[k_off],
                                tag_kv(layer, block_id, 0, h, t, b),
                                "K mismatch ({format:?}) layer={layer} block={block_id} sub={sub} h={h} t={t} b={b}"
                            );
                            let v_pos = v_off + h * head_kv_chunk + lt * kv_row_bytes + b;
                            assert_eq!(
                                rec[v_pos],
                                tag_kv(layer, block_id, 1, h, t, b),
                                "V mismatch ({format:?}) layer={layer} block={block_id} sub={sub} h={h} t={t} b={b}"
                            );
                        }
                        for b in 0..scale_row_bytes {
                            let ks_pos = ks_off + h * head_scale_chunk + lt * scale_row_bytes + b;
                            assert_eq!(
                                rec[ks_pos],
                                tag_scale(layer, block_id, 0, h, t, b),
                                "KS mismatch ({format:?}) layer={layer} block={block_id} sub={sub} h={h} t={t} b={b}"
                            );
                            let vs_pos = vs_off + h * head_scale_chunk + lt * scale_row_bytes + b;
                            assert_eq!(
                                rec[vs_pos],
                                tag_scale(layer, block_id, 1, h, t, b),
                                "VS mismatch ({format:?}) layer={layer} block={block_id} sub={sub} h={h} t={t} b={b}"
                            );
                        }
                    }
                }
            }
            for (i, &byte) in idx_page.iter().enumerate() {
                assert_eq!(
                    byte,
                    tag_index(layer, block_id, i),
                    "index mismatch ({format:?}) layer={layer} block={block_id} i={i}"
                );
            }
        };

        // 1. Test single-page `read_page_layer_split_4tok_slice` + SsdKvPlanes round-trip.
        for block_id in [0u32, 2u32] {
            for layer in 0..NUM_LAYERS {
                let mut out_kv = vec![0u8; 8 * rec_bytes];
                let mut out_index = vec![0u8; idx_page_bytes];
                unsafe {
                    pool.read_page_layer_split_4tok_slice(
                        layer,
                        block_id,
                        format,
                        &mut out_kv,
                        &mut out_index,
                    )
                    .unwrap();
                }
                verify_split_page(layer, block_id, &out_kv, &out_index);

                let slots: Vec<u32> = (0..8u32).map(|sub| (block_id / 2) * 8 + sub).collect();
                let mut kv_readback = vec![0u8; 8 * rec_bytes];
                let mut idx_readback = vec![0u8; idx_page_bytes];
                unsafe {
                    planes.write_kv_slots_batch(layer, &slots, &out_kv).unwrap();
                    planes
                        .read_kv_slots_batch(layer, &slots, &mut kv_readback)
                        .unwrap();
                    planes
                        .write_index_page_slice(layer, block_id, &out_index)
                        .unwrap();
                    planes
                        .read_index_page_slice(layer, block_id, &mut idx_readback)
                        .unwrap();
                }
                assert_eq!(kv_readback, out_kv);
                assert_eq!(idx_readback, out_index);
            }
        }

        // 2. Test batched `read_pages_layer_split_4tok_batch` across [0, 2].
        let batch_blocks = [0u32, 2u32];
        for layer in 0..NUM_LAYERS {
            let mut batch_kv = vec![0u8; batch_blocks.len() * 8 * rec_bytes];
            let mut batch_idx = vec![0u8; batch_blocks.len() * idx_page_bytes];
            unsafe {
                pool.read_pages_layer_split_4tok_batch(
                    layer,
                    &batch_blocks,
                    format,
                    &mut batch_kv,
                    &mut batch_idx,
                )
                .unwrap();
            }
            for (p, &block_id) in batch_blocks.iter().enumerate() {
                verify_split_page(
                    layer,
                    block_id,
                    &batch_kv[p * 8 * rec_bytes..(p + 1) * 8 * rec_bytes],
                    &batch_idx[p * idx_page_bytes..(p + 1) * idx_page_bytes],
                );
            }
        }

        // 3. Validation error paths.
        let mut out_kv = vec![0u8; 8 * rec_bytes];
        let mut out_index = vec![0u8; idx_page_bytes];
        let wrong_format = match format {
            SsdKvFormat::Nvfp4 => SsdKvFormat::Bf16,
            SsdKvFormat::Bf16 => SsdKvFormat::Nvfp4,
            SsdKvFormat::Int8 => unreachable!(),
        };
        unsafe {
            assert!(
                pool.read_page_layer_split_4tok_slice(
                    NUM_LAYERS,
                    0,
                    format,
                    &mut out_kv,
                    &mut out_index,
                )
                .is_err()
            );
            assert!(
                pool.read_page_layer_split_4tok_slice(
                    0,
                    NUM_BLOCKS,
                    format,
                    &mut out_kv,
                    &mut out_index,
                )
                .is_err()
            );
            assert!(
                pool.read_page_layer_split_4tok_slice(
                    0,
                    0,
                    wrong_format,
                    &mut vec![0u8; 8 * wrong_format.record_bytes()],
                    &mut vec![0u8; wrong_format.index_page_bytes()],
                )
                .is_err()
            );
            assert!(
                pool.read_page_layer_split_4tok_slice(
                    0,
                    0,
                    format,
                    &mut out_kv[..8 * rec_bytes - 1],
                    &mut out_index,
                )
                .is_err()
            );
            assert!(
                pool.read_page_layer_split_4tok_slice(
                    0,
                    0,
                    format,
                    &mut out_kv,
                    &mut out_index[..idx_page_bytes - 1],
                )
                .is_err()
            );
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_layer_kv_pool_read_page_layer_split_4tok_nvfp4_and_bf16() {
        run_cuda_layer_kv_pool_split_4tok_exact_mapping(SsdKvFormat::Nvfp4);
        run_cuda_layer_kv_pool_split_4tok_exact_mapping(SsdKvFormat::Bf16);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_planes_no_compute_sync_batch_roundtrip() {
        for format in [SsdKvFormat::Nvfp4, SsdKvFormat::Bf16] {
            if !SsdKvPlanes::is_supported_for(format) {
                continue;
            }
            let planes = SsdKvPlanes::new_with_format(2, 16, 4, format).unwrap();
            let rec_bytes = format.record_bytes();
            let slots = [1u32, 4, 7, 12];
            let src: Vec<u8> = (0..slots.len() * rec_bytes)
                .map(|i| ((i.wrapping_mul(29).wrapping_add(11)) & 0xFF) as u8)
                .collect();
            let mut dst = vec![0u8; src.len()];
            // SAFETY: Single-threaded test with exclusive ownership and no active GPU work.
            unsafe {
                planes
                    .write_kv_slots_batch_no_compute_sync(1, &slots, &src)
                    .unwrap();
                planes
                    .read_kv_slots_batch_no_compute_sync(1, &slots, &mut dst)
                    .unwrap();
            }
            assert_eq!(dst, src);
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_planes_write_kv_slots_and_patch_meta_roundtrip() {
        for format in [SsdKvFormat::Nvfp4, SsdKvFormat::Bf16] {
            if !SsdKvPlanes::is_supported_for(format) {
                continue;
            }
            let planes = SsdKvPlanes::new_with_format(2, 16, 8, format).unwrap();
            assert_eq!(planes.max_bt_blocks(), 64);
            let rec_bytes = format.record_bytes();
            let slots = [2u32, 9];
            let kv_src: Vec<u8> = (0..slots.len() * rec_bytes)
                .map(|i| ((i.wrapping_mul(31).wrapping_add(7)) & 0xFF) as u8)
                .collect();
            let bt_run0 = [2i32, -1i32, 9i32];
            let bt_run1 = [14i32];
            let res_run0 = [0x0000_0005u32];
            let res_run1 = [0x0000_0001u32];
            // SAFETY: Single-threaded test with exclusive ownership and no active GPU work.
            unsafe {
                planes
                    .write_kv_slots_and_patch_meta(
                        1,
                        &slots,
                        &kv_src,
                        &[(0, &bt_run0), (32, &bt_run1)],
                        &[(0, &res_run0), (1, &res_run1)],
                        false,
                    )
                    .unwrap();
            }

            let mut kv_dst = vec![0u8; kv_src.len()];
            // SAFETY: Single-threaded test with no active GPU work.
            unsafe {
                planes
                    .read_kv_slots_batch_no_compute_sync(1, &slots, &mut kv_dst)
                    .unwrap();
            }
            assert_eq!(kv_dst, kv_src);

            let bt_raw = planes.bt_array_raw(1).unwrap();
            let res_raw = planes.res_bits_array_raw(1).unwrap();
            let mut bt_host = vec![0i32; 64];
            let mut res_host = vec![0u32; 2];
            let srcs = [
                bt_raw as *const mlx_sys::mlx_array,
                res_raw as *const mlx_sys::mlx_array,
            ];
            let src_offs = [0usize, 0usize];
            let dsts = [
                bt_host.as_mut_ptr().cast::<std::ffi::c_void>(),
                res_host.as_mut_ptr().cast::<std::ffi::c_void>(),
            ];
            let nbytes = [64 * 4, 2 * 4];
            // SAFETY: Both handles are valid CUDA KV plane views and host buffers are sized exactly.
            let ok = unsafe {
                mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                    srcs.as_ptr(),
                    src_offs.as_ptr(),
                    dsts.as_ptr(),
                    nbytes.as_ptr(),
                    2,
                )
            };
            unsafe {
                mlx_sys::mlx_array_delete(bt_raw);
                mlx_sys::mlx_array_delete(res_raw);
            }
            assert!(ok);
            assert_eq!(&bt_host[0..3], &bt_run0);
            assert_eq!(bt_host[32], 14);
            assert_eq!(res_host, vec![0x0000_0005u32, 0x0000_0001u32]);

            // Meta-only patch rejects overlapping runs and accepts sorted non-overlapping runs.
            let err = unsafe {
                planes.write_kv_slots_and_patch_meta(
                    1,
                    &[],
                    &[],
                    &[(4, &[1, 2]), (5, &[3])],
                    &[],
                    false,
                )
            };
            assert!(err.is_err());
        }
    }
}
