//! CUDA device-resident GPU plane backing for NemoChonk DSA SSD-tiered KV
//! blocks (`P = 8` tokens per slot, `Hkv = 1`, `head_dim = 256`) and linear
//! Lightning Indexer key buffers (`index_dim = 128`).
//!
//! Each NemoChonk DSA layer owns:
//! - Hot KV planes in one of [`NemoChonkSsdKvFormat`]:
//!   - [`NemoChonkSsdKvFormat::Fp8`] (`Fp8E4M3Ue8m0`):
//!     - `k_pool`:   `[hot_slots, 1, 8, 256]` Uint8  (`hot_slots * 2,048` B)
//!     - `v_pool`:   `[hot_slots, 1, 8, 256]` Uint8  (`hot_slots * 2,048` B)
//!     - `k_scales`: `[hot_slots, 1, 8, 2]`   Uint8  (`hot_slots * 16` B, 1 UE8M0 / 128 elems)
//!     - `v_scales`: `[hot_slots, 1, 8, 2]`   Uint8  (`hot_slots * 16` B)
//!     - Packed 4,128-byte host/SSD record: `K[0..2048) | V[2048..4096) | KS[4096..4112) | VS[4112..4128)`
//!   - [`NemoChonkSsdKvFormat::Int8`]:
//!     - `k_pool`:   `[hot_slots, 1, 8, 256]` Int8   (`hot_slots * 2,048` B)
//!     - `v_pool`:   `[hot_slots, 1, 8, 256]` Int8   (`hot_slots * 2,048` B)
//!     - `k_scales`: `[hot_slots, 1, 8]`      F32    (`hot_slots * 32` B)
//!     - `v_scales`: `[hot_slots, 1, 8]`      F32    (`hot_slots * 32` B)
//!     - Packed 4,160-byte host/SSD record: `K[0..2048) | V[2048..4096) | KS[4096..4128) | VS[4128..4160)`
//!   - [`NemoChonkSsdKvFormat::Bf16`]:
//!     - `k_pool`:   `[hot_slots, 1, 8, 256]` BF16   (`hot_slots * 4,096` B)
//!     - `v_pool`:   `[hot_slots, 1, 8, 256]` BF16   (`hot_slots * 4,096` B)
//!     - (no scale planes)
//!     - Packed 8,192-byte host/SSD record: `K[0..4096) | V[4096..8192)`
//! - Persistent device metadata planes:
//!   - `bt`:       `[max_blocks]` Int32 (initialized to `-1`, `max_blocks = max_tokens.div_ceil(8)`)
//!   - `res_bits`: `[res_words]`  Uint32 (initialized to `0`, `res_words = max_blocks.div_ceil(32).max(1)`)
//! - Optional linear Lightning Indexer planes ONLY on `DsaMode::Full` layers
//!   (`has_indexer[layer] == true`; `DsaMode::Shared` layers allocate 0 bytes of
//!   index VRAM):
//!   - [`NemoChonkSsdIndexFormat::Fp8`]:
//!     - `index_k`:      `[max_tokens, 128]` Uint8 (`max_tokens * 128` B)
//!     - `index_scales`: `[max_tokens]`      Uint8 (`max_tokens * 1` B)
//!   - [`NemoChonkSsdIndexFormat::Bf16`]:
//!     - `index_k`:      `[max_tokens, 128]` BF16  (`max_tokens * 256` B)
//!     - (no scale plane)

/// Tokens per SSD-tiered NemoChonk DSA KV block (`P = 8`).
pub const NEMOCHONK_SSD_KV_PAGE_TOKENS: usize = 8;

/// KV heads per NemoChonk DSA MQA layer (`Hkv = 1`).
pub const NEMOCHONK_SSD_KV_HEADS: usize = 1;

/// KV head dimension (`D = 256`).
pub const NEMOCHONK_SSD_KV_HEAD_DIM: usize = 256;

/// Lightning Indexer key dimension (`128`).
pub const NEMOCHONK_SSD_KV_INDEX_DIM: usize = 128;

/// On-GPU / on-SSD storage format for 8-token NemoChonk DSA KV slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NemoChonkSsdKvFormat {
    /// FP8 E4M3 with UE8M0 scales (1 scale per 128 elements): 4,128 B/slot.
    Fp8,
    /// Per-token symmetric INT8 with F32 scales: 4,160 B/slot.
    Int8,
    /// Unquantized BF16 (scaleless): 8,192 B/slot.
    Bf16,
}

impl NemoChonkSsdKvFormat {
    /// Byte size of one `(head, token)` K or V row.
    pub const fn kv_row_bytes(self) -> usize {
        match self {
            Self::Fp8 | Self::Int8 => NEMOCHONK_SSD_KV_HEAD_DIM,
            Self::Bf16 => NEMOCHONK_SSD_KV_HEAD_DIM * 2,
        }
    }

    /// Byte size of one `(head, token)` K or V scale row (`0` when scaleless).
    pub const fn scale_row_bytes(self) -> usize {
        match self {
            Self::Fp8 => NEMOCHONK_SSD_KV_HEAD_DIM / 128,
            Self::Int8 => 4,
            Self::Bf16 => 0,
        }
    }

    /// Key plane bytes for one 8-token slot (`[1, 8, kv_row_bytes]`).
    pub const fn k_slot_bytes(self) -> usize {
        NEMOCHONK_SSD_KV_HEADS * NEMOCHONK_SSD_KV_PAGE_TOKENS * self.kv_row_bytes()
    }

    /// Value plane bytes for one 8-token slot (`[1, 8, kv_row_bytes]`).
    pub const fn v_slot_bytes(self) -> usize {
        self.k_slot_bytes()
    }

    /// Scale plane bytes per side (K or V) for one 8-token slot (`0` when scaleless).
    pub const fn scale_slot_bytes(self) -> usize {
        NEMOCHONK_SSD_KV_HEADS * NEMOCHONK_SSD_KV_PAGE_TOKENS * self.scale_row_bytes()
    }

    /// Whether this format carries separate K/V scale planes.
    pub const fn has_scales(self) -> bool {
        self.scale_slot_bytes() > 0
    }

    /// Packed host/SSD record size in bytes for one 8-token KV slot.
    pub const fn record_bytes(self) -> usize {
        self.k_slot_bytes() + self.v_slot_bytes() + 2 * self.scale_slot_bytes()
    }

    /// Byte offset of V inside a packed 8-token record.
    pub const fn v_record_offset(self) -> usize {
        self.k_slot_bytes()
    }

    /// Byte offset of K scales inside a packed 8-token record.
    pub const fn k_scale_record_offset(self) -> usize {
        self.k_slot_bytes() + self.v_slot_bytes()
    }

    /// Byte offset of V scales inside a packed 8-token record.
    pub const fn v_scale_record_offset(self) -> usize {
        self.k_slot_bytes() + self.v_slot_bytes() + self.scale_slot_bytes()
    }
}

/// On-GPU storage format for linear Lightning Indexer keys on `DsaMode::Full` layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NemoChonkSsdIndexFormat {
    /// FP8 E4M3 (`[max_tokens, 128]` u8) + UE8M0 scale (`[max_tokens]` u8) = 129 B/token.
    Fp8,
    /// Unquantized BF16 (`[max_tokens, 128]` bf16), no scales = 256 B/token.
    Bf16,
}

impl NemoChonkSsdIndexFormat {
    /// Index key bytes per token (`[128]` element row).
    pub const fn k_bytes_per_token(self) -> usize {
        match self {
            Self::Fp8 => NEMOCHONK_SSD_KV_INDEX_DIM,
            Self::Bf16 => NEMOCHONK_SSD_KV_INDEX_DIM * 2,
        }
    }

    /// Index scale bytes per token (`1` for FP8 UE8M0, `0` for BF16).
    pub const fn scale_bytes_per_token(self) -> usize {
        match self {
            Self::Fp8 => 1,
            Self::Bf16 => 0,
        }
    }

    /// Whether this index format allocates a separate `index_scales` plane.
    pub const fn has_scales(self) -> bool {
        self.scale_bytes_per_token() > 0
    }

    /// Total device bytes per token for one `DsaMode::Full` layer's indexer planes.
    pub const fn bytes_per_token(self) -> usize {
        self.k_bytes_per_token() + self.scale_bytes_per_token()
    }
}

const _: () = {
    assert!(NEMOCHONK_SSD_KV_PAGE_TOKENS == 8);
    assert!(NEMOCHONK_SSD_KV_HEADS == 1);
    assert!(NEMOCHONK_SSD_KV_HEAD_DIM == 256);
    assert!(NEMOCHONK_SSD_KV_INDEX_DIM == 128);

    assert!(NemoChonkSsdKvFormat::Fp8.k_slot_bytes() == 2048);
    assert!(NemoChonkSsdKvFormat::Fp8.v_slot_bytes() == 2048);
    assert!(NemoChonkSsdKvFormat::Fp8.scale_slot_bytes() == 16);
    assert!(NemoChonkSsdKvFormat::Fp8.has_scales());
    assert!(NemoChonkSsdKvFormat::Fp8.record_bytes() == 4128);
    assert!(NemoChonkSsdKvFormat::Fp8.v_record_offset() == 2048);
    assert!(NemoChonkSsdKvFormat::Fp8.k_scale_record_offset() == 4096);
    assert!(NemoChonkSsdKvFormat::Fp8.v_scale_record_offset() == 4112);

    assert!(NemoChonkSsdKvFormat::Int8.k_slot_bytes() == 2048);
    assert!(NemoChonkSsdKvFormat::Int8.v_slot_bytes() == 2048);
    assert!(NemoChonkSsdKvFormat::Int8.scale_slot_bytes() == 32);
    assert!(NemoChonkSsdKvFormat::Int8.has_scales());
    assert!(NemoChonkSsdKvFormat::Int8.record_bytes() == 4160);
    assert!(NemoChonkSsdKvFormat::Int8.v_record_offset() == 2048);
    assert!(NemoChonkSsdKvFormat::Int8.k_scale_record_offset() == 4096);
    assert!(NemoChonkSsdKvFormat::Int8.v_scale_record_offset() == 4128);

    assert!(NemoChonkSsdKvFormat::Bf16.k_slot_bytes() == 4096);
    assert!(NemoChonkSsdKvFormat::Bf16.v_slot_bytes() == 4096);
    assert!(NemoChonkSsdKvFormat::Bf16.scale_slot_bytes() == 0);
    assert!(!NemoChonkSsdKvFormat::Bf16.has_scales());
    assert!(NemoChonkSsdKvFormat::Bf16.record_bytes() == 8192);
    assert!(NemoChonkSsdKvFormat::Bf16.v_record_offset() == 4096);

    assert!(NemoChonkSsdIndexFormat::Fp8.k_bytes_per_token() == 128);
    assert!(NemoChonkSsdIndexFormat::Fp8.scale_bytes_per_token() == 1);
    assert!(NemoChonkSsdIndexFormat::Fp8.has_scales());
    assert!(NemoChonkSsdIndexFormat::Fp8.bytes_per_token() == 129);

    assert!(NemoChonkSsdIndexFormat::Bf16.k_bytes_per_token() == 256);
    assert!(NemoChonkSsdIndexFormat::Bf16.scale_bytes_per_token() == 0);
    assert!(!NemoChonkSsdIndexFormat::Bf16.has_scales());
    assert!(NemoChonkSsdIndexFormat::Bf16.bytes_per_token() == 256);

    let neg_one = (-1i32).to_ne_bytes();
    assert!(neg_one[0] == 0xFF && neg_one[1] == 0xFF && neg_one[2] == 0xFF && neg_one[3] == 0xFF);
};

/// Returns `true` when this host supports [`NemoChonkSsdKvPlanes`] (non-macOS
/// with CUDA available).
pub fn is_supported() -> bool {
    #[cfg(target_os = "macos")]
    {
        false
    }
    #[cfg(not(target_os = "macos"))]
    {
        // SAFETY: `mlx_cuda_is_available` catches C++ exceptions internally.
        unsafe { mlx_sys::mlx_cuda_is_available() }
    }
}

/// Compute the exact device byte footprint that [`NemoChonkSsdKvPlanes::new`]
/// allocates for the given geometry and formats.
///
/// Only layers with `has_indexer[layer] == true` (`DsaMode::Full`) include
/// linear indexer bytes; `DsaMode::Shared` layers contribute `0` index bytes.
pub fn estimate_allocated_bytes(
    has_indexer: &[bool],
    hot_slots: u32,
    max_tokens: u32,
    kv_format: NemoChonkSsdKvFormat,
    index_format: NemoChonkSsdIndexFormat,
) -> Result<u64, String> {
    const CTX: &str = "NemoChonkSsdKvPlanes::estimate_allocated_bytes";
    if has_indexer.is_empty() {
        return Err(format!("{CTX}: has_indexer must be non-empty"));
    }
    if hot_slots == 0 {
        return Err(format!("{CTX}: hot_slots must be > 0"));
    }
    if max_tokens == 0 {
        return Err(format!("{CTX}: max_tokens must be > 0"));
    }

    let max_blocks = max_tokens.div_ceil(NEMOCHONK_SSD_KV_PAGE_TOKENS as u32);
    let res_words = max_blocks.div_ceil(32).max(1);

    let kv_per_layer = u64::from(hot_slots)
        .checked_mul(kv_format.record_bytes() as u64)
        .ok_or_else(|| format!("{CTX}: KV per-layer byte size overflows u64"))?;
    let bt_per_layer = u64::from(max_blocks)
        .checked_mul(4)
        .ok_or_else(|| format!("{CTX}: bt per-layer byte size overflows u64"))?;
    let res_per_layer = u64::from(res_words)
        .checked_mul(4)
        .ok_or_else(|| format!("{CTX}: res_bits per-layer byte size overflows u64"))?;
    let idx_per_full_layer = u64::from(max_tokens)
        .checked_mul(index_format.bytes_per_token() as u64)
        .ok_or_else(|| format!("{CTX}: indexer per-layer byte size overflows u64"))?;

    let base_per_layer = kv_per_layer
        .checked_add(bt_per_layer)
        .and_then(|v| v.checked_add(res_per_layer))
        .ok_or_else(|| format!("{CTX}: base per-layer byte size overflows u64"))?;

    let mut total = 0u64;
    for &full in has_indexer {
        let layer_bytes = if full {
            base_per_layer
                .checked_add(idx_per_full_layer)
                .ok_or_else(|| format!("{CTX}: full-layer byte size overflows u64"))?
        } else {
            base_per_layer
        };
        total = total
            .checked_add(layer_bytes)
            .ok_or_else(|| format!("{CTX}: total byte size overflows u64"))?;
    }
    Ok(total)
}

/// Zero-copy cloned MLX array handles for one NemoChonk DSA layer's hot KV,
/// optional scale, and persistent metadata device planes.
///
/// Each handle is an owning reference produced via
/// `mlx_sys::mlx_array_clone_handle` (zero GPU copy, sharing the underlying
/// CUDA buffer refcount). The caller owns every handle in this struct and must
/// either adopt each into `MxArray::from_handle` or release it with
/// `mlx_sys::mlx_array_delete` (or call [`Self::delete_all`]).
#[derive(Debug)]
pub struct NemoChonkKvLayerHandles {
    pub k: *mut mlx_sys::mlx_array,
    pub v: *mut mlx_sys::mlx_array,
    pub k_scales: Option<*mut mlx_sys::mlx_array>,
    pub v_scales: Option<*mut mlx_sys::mlx_array>,
    pub bt: *mut mlx_sys::mlx_array,
    pub res_bits: *mut mlx_sys::mlx_array,
}

impl NemoChonkKvLayerHandles {
    /// Release all owned raw `mlx_array` handles in this bundle.
    ///
    /// # Safety
    ///
    /// Every non-null handle in `self` must still be uniquely owned and not
    /// already adopted into an `MxArray` or deleted.
    pub unsafe fn delete_all(self) {
        // SAFETY: Caller guarantees every non-null handle is still owned here.
        unsafe {
            if !self.k.is_null() {
                mlx_sys::mlx_array_delete(self.k);
            }
            if !self.v.is_null() {
                mlx_sys::mlx_array_delete(self.v);
            }
            if let Some(ks) = self.k_scales
                && !ks.is_null()
            {
                mlx_sys::mlx_array_delete(ks);
            }
            if let Some(vs) = self.v_scales
                && !vs.is_null()
            {
                mlx_sys::mlx_array_delete(vs);
            }
            if !self.bt.is_null() {
                mlx_sys::mlx_array_delete(self.bt);
            }
            if !self.res_bits.is_null() {
                mlx_sys::mlx_array_delete(self.res_bits);
            }
        }
    }
}

/// Zero-copy cloned MLX array handles for one `DsaMode::Full` layer's linear
/// Lightning Indexer device planes.
///
/// Each handle is an owning reference produced via
/// `mlx_sys::mlx_array_clone_handle` (zero GPU copy). The caller owns every
/// handle in this struct and must either adopt each into `MxArray::from_handle`
/// or release it with `mlx_sys::mlx_array_delete` (or call [`Self::delete_all`]).
#[derive(Debug)]
pub struct NemoChonkIndexLayerHandles {
    pub index_k: *mut mlx_sys::mlx_array,
    pub index_scales: Option<*mut mlx_sys::mlx_array>,
}

impl NemoChonkIndexLayerHandles {
    /// Release all owned raw `mlx_array` handles in this bundle.
    ///
    /// # Safety
    ///
    /// Every non-null handle in `self` must still be uniquely owned and not
    /// already adopted into an `MxArray` or deleted.
    pub unsafe fn delete_all(self) {
        // SAFETY: Caller guarantees every non-null handle is still owned here.
        unsafe {
            if !self.index_k.is_null() {
                mlx_sys::mlx_array_delete(self.index_k);
            }
            if let Some(idx_s) = self.index_scales
                && !idx_s.is_null()
            {
                mlx_sys::mlx_array_delete(idx_s);
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{
        NemoChonkIndexLayerHandles, NemoChonkKvLayerHandles, NemoChonkSsdIndexFormat,
        NemoChonkSsdKvFormat,
    };

    const UNSUPPORTED_MSG: &str = "NemoChonkSsdKvPlanes is only supported on CUDA backends";

    /// macOS/non-CUDA stub for [`NemoChonkSsdKvPlanes`]. Always returns an
    /// unsupported error from [`Self::new`].
    pub struct NemoChonkSsdKvPlanes {
        _private: (),
    }

    impl NemoChonkSsdKvPlanes {
        pub fn new(
            has_indexer: &[bool],
            hot_slots: u32,
            max_tokens: u32,
            kv_format: NemoChonkSsdKvFormat,
            index_format: NemoChonkSsdIndexFormat,
        ) -> Result<Self, String> {
            let _ = super::estimate_allocated_bytes(
                has_indexer,
                hot_slots,
                max_tokens,
                kv_format,
                index_format,
            )?;
            Err(format!("NemoChonkSsdKvPlanes::new: {UNSUPPORTED_MSG}"))
        }

        pub fn num_layers(&self) -> usize {
            0
        }

        pub fn has_indexer(&self, _layer: usize) -> bool {
            false
        }

        pub fn num_indexer_layers(&self) -> usize {
            0
        }

        pub fn hot_slots(&self) -> u32 {
            0
        }

        pub fn max_tokens(&self) -> u32 {
            0
        }

        pub fn max_blocks(&self) -> u32 {
            0
        }

        pub fn res_words(&self) -> u32 {
            0
        }

        pub fn kv_format(&self) -> NemoChonkSsdKvFormat {
            NemoChonkSsdKvFormat::Fp8
        }

        pub fn index_format(&self) -> NemoChonkSsdIndexFormat {
            NemoChonkSsdIndexFormat::Fp8
        }

        pub fn allocated_bytes(&self) -> u64 {
            0
        }

        pub fn kv_pool_handles(&self, _layer: usize) -> Result<NemoChonkKvLayerHandles, String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::kv_pool_handles: {UNSUPPORTED_MSG}"
            ))
        }

        pub fn index_pool_handles(&self, _layer: usize) -> Option<NemoChonkIndexLayerHandles> {
            None
        }

        pub fn try_index_pool_handles(
            &self,
            _layer: usize,
        ) -> Result<Option<NemoChonkIndexLayerHandles>, String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::try_index_pool_handles: {UNSUPPORTED_MSG}"
            ))
        }

        pub fn device_bt_handle(&self, _layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::device_bt_handle: {UNSUPPORTED_MSG}"
            ))
        }

        pub fn device_res_bits_handle(
            &self,
            _layer: usize,
        ) -> Result<*mut mlx_sys::mlx_array, String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::device_res_bits_handle: {UNSUPPORTED_MSG}"
            ))
        }

        /// # Safety
        ///
        /// Non-CUDA stub always returning `Err`.
        pub unsafe fn read_kv_slot_slice(
            &self,
            _layer: usize,
            _slot: u32,
            _dst: &mut [u8],
        ) -> Result<(), String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::read_kv_slot_slice: {UNSUPPORTED_MSG}"
            ))
        }

        /// # Safety
        ///
        /// Non-CUDA stub always returning `Err`.
        pub unsafe fn read_kv_slots_batch(
            &self,
            _ops: &[(usize, u32, *mut u8)],
            _sync_compute: bool,
        ) -> Result<(), String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::read_kv_slots_batch: {UNSUPPORTED_MSG}"
            ))
        }

        /// # Safety
        ///
        /// Non-CUDA stub always returning `Err`.
        pub unsafe fn write_kv_slot_slice(
            &self,
            _layer: usize,
            _slot: u32,
            _src: &[u8],
        ) -> Result<(), String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::write_kv_slot_slice: {UNSUPPORTED_MSG}"
            ))
        }

        /// # Safety
        ///
        /// Non-CUDA stub always returning `Err`.
        pub unsafe fn write_kv_slots_batch(
            &self,
            _ops: &[(usize, u32, *const u8)],
            _sync_compute: bool,
        ) -> Result<(), String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::write_kv_slots_batch: {UNSUPPORTED_MSG}"
            ))
        }

        /// # Safety
        ///
        /// Non-CUDA stub always returning `Err`.
        pub unsafe fn apply_h2d_kv_and_meta_batch(
            &self,
            _kv_ops: &[(usize, u32, *const u8)],
            _bt_patches: &[(usize, u32, i32)],
            _res_patches: &[(usize, u32, u32)],
            _sync_compute: bool,
        ) -> Result<(), String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::apply_h2d_kv_and_meta_batch: {UNSUPPORTED_MSG}"
            ))
        }

        /// # Safety
        ///
        /// Non-CUDA stub always returning `Err`.
        pub unsafe fn write_full_meta_layer(
            &self,
            _layer: usize,
            _bt: &[i32],
            _res_bits: &[u32],
        ) -> Result<(), String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::write_full_meta_layer: {UNSUPPORTED_MSG}"
            ))
        }

        /// # Safety
        ///
        /// Non-CUDA stub always returning `Err`.
        pub unsafe fn write_full_meta_layer_ex(
            &self,
            _layer: usize,
            _bt: &[i32],
            _res_bits: &[u32],
            _sync_compute: bool,
        ) -> Result<(), String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::write_full_meta_layer_ex: {UNSUPPORTED_MSG}"
            ))
        }

        /// # Safety
        ///
        /// Non-CUDA stub always returning `Err`.
        pub unsafe fn read_full_meta_layer(
            &self,
            _layer: usize,
            _bt_dst: &mut [i32],
            _res_bits_dst: &mut [u32],
        ) -> Result<(), String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::read_full_meta_layer: {UNSUPPORTED_MSG}"
            ))
        }

        /// # Safety
        ///
        /// Non-CUDA stub always returning `Err`.
        pub unsafe fn read_i32_arrays_d2h_batch(
            &self,
            _arrays: &[(*mut mlx_sys::mlx_array, *mut i32, usize)],
            _sync_compute: bool,
        ) -> Result<(), String> {
            Err(format!(
                "NemoChonkSsdKvPlanes::read_i32_arrays_d2h_batch: {UNSUPPORTED_MSG}"
            ))
        }

        /// # Safety
        ///
        /// Non-CUDA stub always returning `Err`.
        pub unsafe fn zero_all(&self) -> Result<(), String> {
            Err(format!("NemoChonkSsdKvPlanes::zero_all: {UNSUPPORTED_MSG}"))
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub(super) fn inject_zero_all_failure_once() {}
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::{
        NEMOCHONK_SSD_KV_HEAD_DIM, NEMOCHONK_SSD_KV_HEADS, NEMOCHONK_SSD_KV_INDEX_DIM,
        NEMOCHONK_SSD_KV_PAGE_TOKENS, NemoChonkIndexLayerHandles, NemoChonkKvLayerHandles,
        NemoChonkSsdIndexFormat, NemoChonkSsdKvFormat,
    };
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::{Mutex, OnceLock};

    /// `BridgeDType` integer codes from `crates/mlx-sys/src/common/mlx_common.h`.
    const BRIDGE_DTYPE_FLOAT32: i32 = 0;
    const BRIDGE_DTYPE_INT32: i32 = 1;
    const BRIDGE_DTYPE_BFLOAT16: i32 = 3;
    const BRIDGE_DTYPE_UINT32: i32 = 4;
    const BRIDGE_DTYPE_UINT8: i32 = 5;
    const BRIDGE_DTYPE_INT8: i32 = 6;

    /// Read-only `.bss` zero chunk for `zero_all` H2D transfers (zero binary/VRAM bloat).
    static ZERO_HOST_CHUNK: [u8; 256 * 1024] = [0u8; 256 * 1024];

    /// Lazily initialized read-only `0xFF` chunk (each 4 bytes = `-1i32`) for
    /// initializing and resetting device `bt` planes without binary `.rodata` bloat.
    fn neg_one_host_chunk() -> &'static [u8] {
        static CHUNK: OnceLock<Box<[u8]>> = OnceLock::new();
        CHUNK.get_or_init(|| vec![0xFFu8; 256 * 1024].into_boxed_slice())
    }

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

    /// RAII guard for a cloned raw `*mut mlx_sys::mlx_array` while assembling a
    /// multi-handle struct so partial failures never leak handles.
    struct OwnedRawArray(*mut mlx_sys::mlx_array);

    impl OwnedRawArray {
        fn into_raw(mut self) -> *mut mlx_sys::mlx_array {
            let ptr = self.0;
            self.0 = std::ptr::null_mut();
            ptr
        }
    }

    impl Drop for OwnedRawArray {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is uniquely owned here until `into_raw`.
                unsafe { mlx_sys::mlx_array_delete(self.0) };
                self.0 = std::ptr::null_mut();
            }
        }
    }

    /// Owning external CUDA device plane allocated via
    /// `mlx_array_alloc_cuda_kv_plane` (automatically tracked by
    /// `mlx_cuda_kv_legacy_live_bytes()` through `crate::live_kv_pool_bytes()`).
    struct CudaPlane {
        ptr: *mut mlx_sys::mlx_array,
        nbytes: u64,
    }

    // SAFETY: `ptr` owns a CUDA device array whose device address is immutable
    // for its lifetime; `mlx_array_clone_handle` / `mlx_array_delete` use atomic
    // refcounts, and H2D/D2H transfers are serialized via `NemoChonkSsdKvPlanes::io_lock`
    // and C++ `cuda_alloc_stream().mu`.
    unsafe impl Send for CudaPlane {}
    unsafe impl Sync for CudaPlane {}

    impl CudaPlane {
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

        fn clone_guarded(&self, context: &str) -> Result<OwnedRawArray, String> {
            // SAFETY: `self.ptr` is a valid non-null `mlx_array*` owned by `self`.
            // `mlx_array_clone_handle` returns a new owning handle sharing the
            // same `ArrayDesc` / `allocator::Data` refcount with zero GPU copy.
            let cloned = unsafe { mlx_sys::mlx_array_clone_handle(self.ptr) };
            if cloned.is_null() {
                return Err(format!("{context}: mlx_array_clone_handle returned null"));
            }
            Ok(OwnedRawArray(cloned))
        }

        fn clone_raw(&self, context: &str) -> Result<*mut mlx_sys::mlx_array, String> {
            Ok(self.clone_guarded(context)?.into_raw())
        }
    }

    impl Drop for CudaPlane {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` is uniquely owned by this `CudaPlane`.
                unsafe { mlx_sys::mlx_array_delete(self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    struct ScalePlaneSpec {
        shape: [i64; 4],
        ndim: usize,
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
        format: NemoChonkSsdKvFormat,
        hot_slots: u32,
        context: &str,
    ) -> Result<KvPlaneSpecs, String> {
        let slots_i64 = i64::from(hot_slots);
        let h = NEMOCHONK_SSD_KV_HEADS as i64;
        let t = NEMOCHONK_SSD_KV_PAGE_TOKENS as i64;
        let d = NEMOCHONK_SSD_KV_HEAD_DIM as i64;

        let kv_bytes = u64::from(hot_slots)
            .checked_mul(format.k_slot_bytes() as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: KV plane size overflows u64 (hot_slots={hot_slots} x {})",
                    format.k_slot_bytes()
                )
            })?;
        usize::try_from(kv_bytes)
            .map_err(|_| format!("{context}: KV plane size {kv_bytes} overflows usize"))?;

        let scale_bytes = u64::from(hot_slots)
            .checked_mul(format.scale_slot_bytes() as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: scale plane size overflows u64 (hot_slots={hot_slots} x {})",
                    format.scale_slot_bytes()
                )
            })?;
        usize::try_from(scale_bytes)
            .map_err(|_| format!("{context}: scale plane size {scale_bytes} overflows usize"))?;

        match format {
            NemoChonkSsdKvFormat::Fp8 => Ok(KvPlaneSpecs {
                kv_shape: [slots_i64, h, t, d],
                kv_dtype: BRIDGE_DTYPE_UINT8,
                kv_bytes,
                scale: Some(ScalePlaneSpec {
                    shape: [slots_i64, h, t, (NEMOCHONK_SSD_KV_HEAD_DIM / 128) as i64],
                    ndim: 4,
                    dtype: BRIDGE_DTYPE_UINT8,
                    bytes: scale_bytes,
                }),
            }),
            NemoChonkSsdKvFormat::Int8 => Ok(KvPlaneSpecs {
                kv_shape: [slots_i64, h, t, d],
                kv_dtype: BRIDGE_DTYPE_INT8,
                kv_bytes,
                scale: Some(ScalePlaneSpec {
                    shape: [slots_i64, h, t, 0],
                    ndim: 3,
                    dtype: BRIDGE_DTYPE_FLOAT32,
                    bytes: scale_bytes,
                }),
            }),
            NemoChonkSsdKvFormat::Bf16 => Ok(KvPlaneSpecs {
                kv_shape: [slots_i64, h, t, d],
                kv_dtype: BRIDGE_DTYPE_BFLOAT16,
                kv_bytes,
                scale: None,
            }),
        }
    }

    struct IndexPlaneSpecs {
        k_shape: [i64; 2],
        k_dtype: i32,
        k_bytes: u64,
        scale_shape: Option<[i64; 1]>,
        scale_dtype: i32,
        scale_bytes: u64,
    }

    fn index_plane_specs(
        format: NemoChonkSsdIndexFormat,
        max_tokens: u32,
        context: &str,
    ) -> Result<IndexPlaneSpecs, String> {
        let k_bytes = u64::from(max_tokens)
            .checked_mul(format.k_bytes_per_token() as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: index_k plane size overflows u64 (max_tokens={max_tokens} x {})",
                    format.k_bytes_per_token()
                )
            })?;
        usize::try_from(k_bytes)
            .map_err(|_| format!("{context}: index_k plane size {k_bytes} overflows usize"))?;

        let scale_bytes = u64::from(max_tokens)
            .checked_mul(format.scale_bytes_per_token() as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: index_scales plane size overflows u64 (max_tokens={max_tokens})"
                )
            })?;
        usize::try_from(scale_bytes).map_err(|_| {
            format!("{context}: index_scales plane size {scale_bytes} overflows usize")
        })?;

        let k_shape = [i64::from(max_tokens), NEMOCHONK_SSD_KV_INDEX_DIM as i64];
        match format {
            NemoChonkSsdIndexFormat::Fp8 => Ok(IndexPlaneSpecs {
                k_shape,
                k_dtype: BRIDGE_DTYPE_UINT8,
                k_bytes,
                scale_shape: Some([i64::from(max_tokens)]),
                scale_dtype: BRIDGE_DTYPE_UINT8,
                scale_bytes,
            }),
            NemoChonkSsdIndexFormat::Bf16 => Ok(IndexPlaneSpecs {
                k_shape,
                k_dtype: BRIDGE_DTYPE_BFLOAT16,
                k_bytes,
                scale_shape: None,
                scale_dtype: BRIDGE_DTYPE_UINT8,
                scale_bytes: 0,
            }),
        }
    }

    struct CudaNemoChonkKvBuffers {
        key: CudaPlane,
        value: CudaPlane,
        scales: Option<(CudaPlane, CudaPlane)>,
    }

    impl CudaNemoChonkKvBuffers {
        fn planes(&self) -> impl Iterator<Item = &CudaPlane> {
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

    struct CudaNemoChonkIndexBuffers {
        index_k: CudaPlane,
        index_scales: Option<CudaPlane>,
    }

    impl CudaNemoChonkIndexBuffers {
        fn planes(&self) -> impl Iterator<Item = &CudaPlane> {
            [Some(&self.index_k), self.index_scales.as_ref()]
                .into_iter()
                .flatten()
        }

        fn length(&self) -> u64 {
            self.planes()
                .fold(0u64, |acc, p| acc.saturating_add(p.length()))
        }
    }

    struct CudaNemoChonkLayerBuffers {
        kv: CudaNemoChonkKvBuffers,
        index: Option<CudaNemoChonkIndexBuffers>,
        /// Persistent `[max_blocks]` Int32 block table device plane (initialized to `-1`).
        bt: CudaPlane,
        /// Persistent `[res_words]` Uint32 residency bitmap device plane (initialized to `0`).
        res_bits: CudaPlane,
    }

    fn checked_slot_offset(
        plane: &CudaPlane,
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

    fn enqueue_fill_plane(
        plane: &CudaPlane,
        fill_chunk: &[u8],
        dsts: &mut Vec<*mut mlx_sys::mlx_array>,
        dst_offsets: &mut Vec<usize>,
        host_srcs: &mut Vec<*const c_void>,
        nbytes: &mut Vec<usize>,
        context: &str,
    ) -> Result<(), String> {
        let total_len = usize::try_from(plane.length())
            .map_err(|_| format!("{context}: plane length {} overflows usize", plane.length()))?;
        let chunk_cap = fill_chunk.len();
        let fill_ptr = fill_chunk.as_ptr().cast::<c_void>();
        let mut offset = 0usize;
        while offset < total_len {
            let len = (total_len - offset).min(chunk_cap);
            dsts.push(plane.as_ptr());
            dst_offsets.push(offset);
            host_srcs.push(fill_ptr);
            nbytes.push(len);
            offset += len;
        }
        Ok(())
    }

    /// CUDA device-resident GPU plane backing for NemoChonk DSA SSD-tiered
    /// 8-token KV blocks, persistent per-layer `bt`/`res_bits` metadata, and
    /// linear Lightning Indexer buffers on `DsaMode::Full` layers.
    pub struct NemoChonkSsdKvPlanes {
        layers: Vec<CudaNemoChonkLayerBuffers>,
        hot_slots: u32,
        max_tokens: u32,
        max_blocks: u32,
        res_words: u32,
        kv_format: NemoChonkSsdKvFormat,
        index_format: NemoChonkSsdIndexFormat,
        num_indexer_layers: usize,
        allocated_bytes: u64,
        /// Serializes CUDA batched D2H/H2D transfers across worker threads so
        /// concurrent reader/writer threads never race on MLX's default GPU
        /// `CommandEncoder::synchronize()`.
        io_lock: Mutex<()>,
    }

    // SAFETY: All owned `CudaPlane` handles are `Send + Sync` and batched CUDA
    // transfers serialize through `io_lock`. Callers ensure GPU work using
    // these planes is synchronized and concurrent CPU writers touch disjoint
    // `(layer, slot)` regions.
    unsafe impl Send for NemoChonkSsdKvPlanes {}
    unsafe impl Sync for NemoChonkSsdKvPlanes {}

    impl NemoChonkSsdKvPlanes {
        /// Allocate device planes for all NemoChonk DSA layers:
        /// - Every layer gets hot KV (+ optional scale) planes, `bt` (`[max_blocks]`
        ///   Int32 initialized to `-1`), and `res_bits` (`[res_words]` Uint32
        ///   initialized to `0`).
        /// - ONLY layers with `has_indexer[layer] == true` (`DsaMode::Full`)
        ///   allocate linear `index_k` (and `index_scales` for FP8).
        ///   `DsaMode::Shared` layers allocate `0` bytes of index VRAM.
        ///
        /// Allocated bytes are automatically registered with
        /// [`crate::live_kv_pool_bytes`] via `mlx_array_alloc_cuda_kv_plane`
        /// and released cleanly in `Drop`.
        pub fn new(
            has_indexer: &[bool],
            hot_slots: u32,
            max_tokens: u32,
            kv_format: NemoChonkSsdKvFormat,
            index_format: NemoChonkSsdIndexFormat,
        ) -> Result<Self, String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::new";
            let expected_total = super::estimate_allocated_bytes(
                has_indexer,
                hot_slots,
                max_tokens,
                kv_format,
                index_format,
            )?;

            let kv_specs = kv_plane_specs(kv_format, hot_slots, CTX)?;
            let idx_specs = index_plane_specs(index_format, max_tokens, CTX)?;

            let max_blocks = max_tokens.div_ceil(NEMOCHONK_SSD_KV_PAGE_TOKENS as u32);
            let res_words = max_blocks.div_ceil(32).max(1);
            let bt_bytes = u64::from(max_blocks)
                .checked_mul(4)
                .ok_or_else(|| format!("{CTX}: bt plane size overflows u64"))?;
            usize::try_from(bt_bytes)
                .map_err(|_| format!("{CTX}: bt plane size {bt_bytes} overflows usize"))?;
            let res_bytes = u64::from(res_words)
                .checked_mul(4)
                .ok_or_else(|| format!("{CTX}: res_bits plane size overflows u64"))?;
            usize::try_from(res_bytes)
                .map_err(|_| format!("{CTX}: res_bits plane size {res_bytes} overflows usize"))?;

            let bt_shape = [i64::from(max_blocks)];
            let res_shape = [i64::from(res_words)];

            ensure_cuda_available(CTX)?;

            let num_layers = has_indexer.len();
            let mut layers = Vec::new();
            layers.try_reserve_exact(num_layers).map_err(|_| {
                format!("{CTX}: failed to reserve layer table for {num_layers} layers")
            })?;

            let mut num_indexer_layers = 0usize;
            for (layer, &is_full) in has_indexer.iter().enumerate() {
                let key = CudaPlane::alloc_zero(
                    &kv_specs.kv_shape,
                    kv_specs.kv_dtype,
                    kv_specs.kv_bytes,
                    layer,
                    "k_pool",
                    CTX,
                )?;
                let value = CudaPlane::alloc_zero(
                    &kv_specs.kv_shape,
                    kv_specs.kv_dtype,
                    kv_specs.kv_bytes,
                    layer,
                    "v_pool",
                    CTX,
                )?;
                let scales = match &kv_specs.scale {
                    Some(sc) => {
                        let k_scales = CudaPlane::alloc_zero(
                            &sc.shape[..sc.ndim],
                            sc.dtype,
                            sc.bytes,
                            layer,
                            "k_scales",
                            CTX,
                        )?;
                        let v_scales = CudaPlane::alloc_zero(
                            &sc.shape[..sc.ndim],
                            sc.dtype,
                            sc.bytes,
                            layer,
                            "v_scales",
                            CTX,
                        )?;
                        Some((k_scales, v_scales))
                    }
                    None => None,
                };
                let kv = CudaNemoChonkKvBuffers { key, value, scales };

                let index = if is_full {
                    num_indexer_layers += 1;
                    let index_k = CudaPlane::alloc_zero(
                        &idx_specs.k_shape,
                        idx_specs.k_dtype,
                        idx_specs.k_bytes,
                        layer,
                        "index_k",
                        CTX,
                    )?;
                    let index_scales = match idx_specs.scale_shape {
                        Some(ref s_shape) => Some(CudaPlane::alloc_zero(
                            s_shape,
                            idx_specs.scale_dtype,
                            idx_specs.scale_bytes,
                            layer,
                            "index_scales",
                            CTX,
                        )?),
                        None => None,
                    };
                    Some(CudaNemoChonkIndexBuffers {
                        index_k,
                        index_scales,
                    })
                } else {
                    None
                };

                let bt = CudaPlane::alloc_zero(
                    &bt_shape,
                    BRIDGE_DTYPE_INT32,
                    bt_bytes,
                    layer,
                    "bt",
                    CTX,
                )?;
                let res_bits = CudaPlane::alloc_zero(
                    &res_shape,
                    BRIDGE_DTYPE_UINT32,
                    res_bytes,
                    layer,
                    "res_bits",
                    CTX,
                )?;

                layers.push(CudaNemoChonkLayerBuffers {
                    kv,
                    index,
                    bt,
                    res_bits,
                });
            }

            // Flush all queued async `cudaMallocAsync` + `cudaMemsetAsync(0)` in one barrier.
            sync_cuda_kv_allocs(CTX)?;

            // Initialize every layer's `bt` plane to `-1i32` (`0xFF` bytes) in
            // ONE batched H2D call (no compute stream has touched these planes).
            let neg_one = neg_one_host_chunk();
            let mut dsts: Vec<*mut mlx_sys::mlx_array> = Vec::with_capacity(num_layers);
            let mut dst_offsets: Vec<usize> = Vec::with_capacity(num_layers);
            let mut host_srcs: Vec<*const c_void> = Vec::with_capacity(num_layers);
            let mut nbytes: Vec<usize> = Vec::with_capacity(num_layers);
            for layer in &layers {
                enqueue_fill_plane(
                    &layer.bt,
                    neg_one,
                    &mut dsts,
                    &mut dst_offsets,
                    &mut host_srcs,
                    &mut nbytes,
                    CTX,
                )?;
            }
            if !dsts.is_empty() {
                // SAFETY: Every `layer.bt` is uniquely owned here, freshly synced
                // on `cuda_alloc_stream`, never touched by compute, and `neg_one`
                // is a `'static` read-only slice of length `>= len`.
                let ok = unsafe {
                    mlx_sys::mlx_cuda_kv_copy_h2d_batch_no_compute_sync(
                        dsts.as_ptr(),
                        dst_offsets.as_ptr(),
                        host_srcs.as_ptr(),
                        nbytes.as_ptr(),
                        dsts.len(),
                    )
                };
                if !ok {
                    return Err(format!(
                        "{CTX}: failed to initialize bt planes to -1 via \
                         mlx_cuda_kv_copy_h2d_batch_no_compute_sync"
                    ));
                }
            }

            let mut actual_total = 0u64;
            for layer in &layers {
                actual_total = actual_total
                    .saturating_add(layer.kv.length())
                    .saturating_add(layer.index.as_ref().map_or(0, |i| i.length()))
                    .saturating_add(layer.bt.length())
                    .saturating_add(layer.res_bits.length());
            }
            debug_assert_eq!(actual_total, expected_total);

            Ok(Self {
                layers,
                hot_slots,
                max_tokens,
                max_blocks,
                res_words,
                kv_format,
                index_format,
                num_indexer_layers,
                allocated_bytes: actual_total,
                io_lock: Mutex::new(()),
            })
        }

        fn layer(&self, layer: usize, context: &str) -> Result<&CudaNemoChonkLayerBuffers, String> {
            self.layers.get(layer).ok_or_else(|| {
                format!(
                    "{context}: layer {layer} out of range (num_layers = {})",
                    self.layers.len()
                )
            })
        }

        /// Total number of NemoChonk DSA layers backed by this plane set.
        pub fn num_layers(&self) -> usize {
            self.layers.len()
        }

        /// Whether `layer` is a `DsaMode::Full` layer with allocated linear
        /// Lightning Indexer planes (`false` for `DsaMode::Shared` or out-of-range).
        pub fn has_indexer(&self, layer: usize) -> bool {
            self.layers.get(layer).is_some_and(|l| l.index.is_some())
        }

        /// Number of `DsaMode::Full` layers with allocated indexer planes.
        pub fn num_indexer_layers(&self) -> usize {
            self.num_indexer_layers
        }

        /// Number of hot 8-token KV slots per DSA layer.
        pub fn hot_slots(&self) -> u32 {
            self.hot_slots
        }

        /// Maximum sequence token capacity (`index_k` length on Full layers).
        pub fn max_tokens(&self) -> u32 {
            self.max_tokens
        }

        /// Maximum logical 8-token blocks (`max_tokens.div_ceil(8)`).
        pub fn max_blocks(&self) -> u32 {
            self.max_blocks
        }

        /// Number of `u32` words in each layer's residency bitmap (`max_blocks.div_ceil(32).max(1)`).
        pub fn res_words(&self) -> u32 {
            self.res_words
        }

        /// On-GPU / on-SSD format for the hot KV planes.
        pub fn kv_format(&self) -> NemoChonkSsdKvFormat {
            self.kv_format
        }

        /// On-GPU format for the linear Lightning Indexer planes.
        pub fn index_format(&self) -> NemoChonkSsdIndexFormat {
            self.index_format
        }

        /// Exact total CUDA device bytes allocated across all layers.
        pub fn allocated_bytes(&self) -> u64 {
            self.allocated_bytes
        }

        /// Return zero-copy cloned MLX array handles for `layer`'s hot KV,
        /// optional scale, `bt`, and `res_bits` planes.
        pub fn kv_pool_handles(&self, layer: usize) -> Result<NemoChonkKvLayerHandles, String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::kv_pool_handles";
            let l = self.layer(layer, CTX)?;
            let k = l.kv.key.clone_guarded(CTX)?;
            let v = l.kv.value.clone_guarded(CTX)?;
            let (k_scales, v_scales) = match &l.kv.scales {
                Some((ks, vs)) => (Some(ks.clone_guarded(CTX)?), Some(vs.clone_guarded(CTX)?)),
                None => (None, None),
            };
            let bt = l.bt.clone_guarded(CTX)?;
            let res_bits = l.res_bits.clone_guarded(CTX)?;

            Ok(NemoChonkKvLayerHandles {
                k: k.into_raw(),
                v: v.into_raw(),
                k_scales: k_scales.map(OwnedRawArray::into_raw),
                v_scales: v_scales.map(OwnedRawArray::into_raw),
                bt: bt.into_raw(),
                res_bits: res_bits.into_raw(),
            })
        }

        /// Return zero-copy cloned MLX array handles for `layer`'s linear
        /// Lightning Indexer planes (`None` for `DsaMode::Shared` layers or
        /// out-of-range layer indices).
        pub fn index_pool_handles(&self, layer: usize) -> Option<NemoChonkIndexLayerHandles> {
            self.try_index_pool_handles(layer).ok().flatten()
        }

        /// Fallible variant of [`Self::index_pool_handles`] that distinguishes
        /// out-of-range `layer` / clone failure (`Err`) from a `DsaMode::Shared`
        /// layer (`Ok(None)`).
        pub fn try_index_pool_handles(
            &self,
            layer: usize,
        ) -> Result<Option<NemoChonkIndexLayerHandles>, String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::try_index_pool_handles";
            let l = self.layer(layer, CTX)?;
            let Some(ref idx) = l.index else {
                return Ok(None);
            };
            let index_k = idx.index_k.clone_guarded(CTX)?;
            let index_scales = match &idx.index_scales {
                Some(s) => Some(s.clone_guarded(CTX)?),
                None => None,
            };
            Ok(Some(NemoChonkIndexLayerHandles {
                index_k: index_k.into_raw(),
                index_scales: index_scales.map(OwnedRawArray::into_raw),
            }))
        }

        /// Return a zero-copy cloned MLX array handle referencing `layer`'s
        /// persistent `[max_blocks]` Int32 block table device plane.
        pub fn device_bt_handle(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::device_bt_handle";
            let l = self.layer(layer, CTX)?;
            l.bt.clone_raw(CTX)
        }

        /// Return a zero-copy cloned MLX array handle referencing `layer`'s
        /// persistent `[res_words]` Uint32 residency bitmap device plane.
        pub fn device_res_bits_handle(
            &self,
            layer: usize,
        ) -> Result<*mut mlx_sys::mlx_array, String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::device_res_bits_handle";
            let l = self.layer(layer, CTX)?;
            l.res_bits.clone_raw(CTX)
        }

        /// Read one packed 8-token KV record (`self.kv_format().record_bytes()`)
        /// from `(layer, slot)` into `dst`, synchronizing MLX's default GPU
        /// compute stream first.
        ///
        /// # Safety
        ///
        /// Caller must ensure no concurrent CPU writes target `(layer, slot)`.
        pub unsafe fn read_kv_slot_slice(
            &self,
            layer: usize,
            slot: u32,
            dst: &mut [u8],
        ) -> Result<(), String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::read_kv_slot_slice";
            let rec_bytes = self.kv_format.record_bytes();
            if dst.len() != rec_bytes {
                return Err(format!(
                    "{CTX}: dst length {} != expected {rec_bytes} for {:?}",
                    dst.len(),
                    self.kv_format
                ));
            }
            // SAFETY: `dst` is exclusively borrowed and sized to `record_bytes()`.
            unsafe { self.read_kv_slots_batch(&[(layer, slot, dst.as_mut_ptr())], true) }
        }

        /// Batched cross-layer D2H read of packed 8-token KV records.
        ///
        /// Each entry `(layer, slot, dst_ptr)` packs `[k | v | k_scales | v_scales]`
        /// contiguously into `dst_ptr[0..self.kv_format().record_bytes())` in
        /// 2 sub-ops for `Bf16` or 4 sub-ops for `Fp8`/`Int8`, all submitted in
        /// ONE `mlx_cuda_kv_copy_d2h_batch(_no_compute_sync)` call.
        ///
        /// # Safety
        ///
        /// - Every `dst_ptr` must be valid for writes of `self.kv_format().record_bytes()`
        ///   bytes and strictly non-overlapping with every other `dst_ptr` in `ops`.
        /// - When `sync_compute == false`, caller must have already synchronized
        ///   all GPU streams writing the source slots and ensure those slots are
        ///   disjoint from any concurrent work on MLX's default GPU compute stream.
        pub unsafe fn read_kv_slots_batch(
            &self,
            ops: &[(usize, u32, *mut u8)],
            sync_compute: bool,
        ) -> Result<(), String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::read_kv_slots_batch";
            if ops.is_empty() {
                return Ok(());
            }

            let k_bytes = self.kv_format.k_slot_bytes();
            let v_bytes = self.kv_format.v_slot_bytes();
            let scale_bytes = self.kv_format.scale_slot_bytes();
            let v_off = self.kv_format.v_record_offset();
            let ks_off = self.kv_format.k_scale_record_offset();
            let vs_off = self.kv_format.v_scale_record_offset();

            let sub_planes = if self.kv_format.has_scales() {
                4usize
            } else {
                2usize
            };
            let cap = ops.len().saturating_mul(sub_planes);
            let mut srcs: Vec<*const mlx_sys::mlx_array> = Vec::with_capacity(cap);
            let mut src_offsets: Vec<usize> = Vec::with_capacity(cap);
            let mut host_dsts: Vec<*mut c_void> = Vec::with_capacity(cap);
            let mut nbytes: Vec<usize> = Vec::with_capacity(cap);

            for (i, &(layer, slot, dst_ptr)) in ops.iter().enumerate() {
                let l = self.layer(layer, CTX)?;
                if slot >= self.hot_slots {
                    return Err(format!(
                        "{CTX}: op {i}: slot {slot} >= hot_slots {}",
                        self.hot_slots
                    ));
                }
                if dst_ptr.is_null() {
                    return Err(format!("{CTX}: op {i}: dst pointer is null"));
                }
                let k_off = checked_slot_offset(&l.kv.key, slot, k_bytes, CTX)?;
                let v_plane_off = checked_slot_offset(&l.kv.value, slot, v_bytes, CTX)?;

                srcs.push(l.kv.key.as_ptr() as *const mlx_sys::mlx_array);
                src_offsets.push(k_off);
                host_dsts.push(dst_ptr.cast::<c_void>());
                nbytes.push(k_bytes);

                srcs.push(l.kv.value.as_ptr() as *const mlx_sys::mlx_array);
                src_offsets.push(v_plane_off);
                // SAFETY: Caller guarantees `dst_ptr` has `record_bytes()` writable bytes
                // and `v_off + v_bytes <= record_bytes()`.
                host_dsts.push(unsafe { dst_ptr.add(v_off) }.cast::<c_void>());
                nbytes.push(v_bytes);

                if let Some((ref ks, ref vs)) = l.kv.scales {
                    let ks_plane_off = checked_slot_offset(ks, slot, scale_bytes, CTX)?;
                    let vs_plane_off = checked_slot_offset(vs, slot, scale_bytes, CTX)?;

                    srcs.push(ks.as_ptr() as *const mlx_sys::mlx_array);
                    src_offsets.push(ks_plane_off);
                    // SAFETY: `ks_off + scale_bytes <= record_bytes()`.
                    host_dsts.push(unsafe { dst_ptr.add(ks_off) }.cast::<c_void>());
                    nbytes.push(scale_bytes);

                    srcs.push(vs.as_ptr() as *const mlx_sys::mlx_array);
                    src_offsets.push(vs_plane_off);
                    // SAFETY: `vs_off + scale_bytes <= record_bytes()`.
                    host_dsts.push(unsafe { dst_ptr.add(vs_off) }.cast::<c_void>());
                    nbytes.push(scale_bytes);
                }
            }

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: All source planes are owned by `&self`, offsets are
                // bounds-checked above, and caller guarantees disjoint writable
                // host destination buffers.
                unsafe {
                    if sync_compute {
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
                    if sync_compute {
                        "mlx_cuda_kv_copy_d2h_batch"
                    } else {
                        "mlx_cuda_kv_copy_d2h_batch_no_compute_sync"
                    }
                ));
            }
            Ok(())
        }

        /// Write one packed 8-token KV record (`self.kv_format().record_bytes()`)
        /// from `src` into `(layer, slot)`, synchronizing MLX's default GPU
        /// compute stream first.
        ///
        /// # Safety
        ///
        /// Caller must ensure exclusive CPU access to `(layer, slot)`.
        pub unsafe fn write_kv_slot_slice(
            &self,
            layer: usize,
            slot: u32,
            src: &[u8],
        ) -> Result<(), String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::write_kv_slot_slice";
            let rec_bytes = self.kv_format.record_bytes();
            if src.len() != rec_bytes {
                return Err(format!(
                    "{CTX}: src length {} != expected {rec_bytes} for {:?}",
                    src.len(),
                    self.kv_format
                ));
            }
            // SAFETY: `src` is valid for `record_bytes()` readable bytes.
            unsafe { self.write_kv_slots_batch(&[(layer, slot, src.as_ptr())], true) }
        }

        /// Batched cross-layer H2D write of packed 8-token KV records in ONE
        /// `mlx_cuda_kv_copy_h2d_batch(_no_compute_sync)` call.
        ///
        /// Duplicate `(layer, slot)` entries are deduplicated with last-write-wins
        /// semantics before launching the GPU scatter kernel so parallel device
        /// writes never race on the same slot.
        ///
        /// # Safety
        ///
        /// - Every `src_ptr` must be valid for reads of `self.kv_format().record_bytes()`
        ///   bytes for the duration of this call.
        /// - When `sync_compute == false`, caller must have already synchronized
        ///   all GPU streams reading/writing the target slots and ensure those
        ///   slots are disjoint from any concurrent work on MLX's default GPU stream.
        pub unsafe fn write_kv_slots_batch(
            &self,
            ops: &[(usize, u32, *const u8)],
            sync_compute: bool,
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `apply_h2d_kv_and_meta_batch`.
            unsafe { self.apply_h2d_kv_and_meta_batch(ops, &[], &[], sync_compute) }
        }

        /// Coalesced cross-layer H2D upload of KV slot writes (`kv_ops`) AND
        /// per-block `bt` delta patches (`bt_patches`: `(layer, logical_block,
        /// new_slot_or_neg1)`) AND per-word `res_bits` delta patches
        /// (`res_patches`: `(layer, word_idx, new_word)`) in ONE single
        /// `mlx_cuda_kv_copy_h2d_batch(_no_compute_sync)` call.
        ///
        /// Duplicate targets within `kv_ops`, `bt_patches`, or `res_patches`
        /// are deduplicated (last-write-wins) and contiguous metadata runs are
        /// coalesced into single wider H2D descriptors so the GPU scatter kernel
        /// never races on overlapping destination ranges.
        ///
        /// # Safety
        ///
        /// - Every `src_ptr` in `kv_ops` must remain valid for reads of
        ///   `self.kv_format().record_bytes()` bytes until this call returns.
        /// - When `sync_compute == false`, caller must have already synchronized
        ///   all GPU streams reading/writing the target KV slots, `bt`, and
        ///   `res_bits` entries, and ensure those regions are disjoint from any
        ///   concurrent work on MLX's default GPU compute stream.
        pub unsafe fn apply_h2d_kv_and_meta_batch(
            &self,
            kv_ops: &[(usize, u32, *const u8)],
            bt_patches: &[(usize, u32, i32)],
            res_patches: &[(usize, u32, u32)],
            sync_compute: bool,
        ) -> Result<(), String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::apply_h2d_kv_and_meta_batch";

            // Validate every input before issuing any GPU work.
            for (i, &(layer, slot, src_ptr)) in kv_ops.iter().enumerate() {
                let _ = self.layer(layer, CTX)?;
                if slot >= self.hot_slots {
                    return Err(format!(
                        "{CTX}: kv_ops[{i}]: slot {slot} >= hot_slots {}",
                        self.hot_slots
                    ));
                }
                if src_ptr.is_null() {
                    return Err(format!("{CTX}: kv_ops[{i}]: src pointer is null"));
                }
            }
            for (i, &(layer, block, _)) in bt_patches.iter().enumerate() {
                let _ = self.layer(layer, CTX)?;
                if block >= self.max_blocks {
                    return Err(format!(
                        "{CTX}: bt_patches[{i}]: logical_block {block} >= max_blocks {}",
                        self.max_blocks
                    ));
                }
            }
            for (i, &(layer, word_idx, _)) in res_patches.iter().enumerate() {
                let _ = self.layer(layer, CTX)?;
                if word_idx >= self.res_words {
                    return Err(format!(
                        "{CTX}: res_patches[{i}]: word_idx {word_idx} >= res_words {}",
                        self.res_words
                    ));
                }
            }

            if kv_ops.is_empty() && bt_patches.is_empty() && res_patches.is_empty() {
                return Ok(());
            }

            let kv_sub_planes = if self.kv_format.has_scales() {
                4usize
            } else {
                2usize
            };
            let cap = kv_ops
                .len()
                .saturating_mul(kv_sub_planes)
                .saturating_add(bt_patches.len())
                .saturating_add(res_patches.len());

            let mut dsts: Vec<*mut mlx_sys::mlx_array> = Vec::with_capacity(cap);
            let mut dst_offsets: Vec<usize> = Vec::with_capacity(cap);
            let mut host_srcs: Vec<*const c_void> = Vec::with_capacity(cap);
            let mut nbytes: Vec<usize> = Vec::with_capacity(cap);

            // 1. Enqueue deduplicated KV slot writes (last-write-wins per `(layer, slot)`).
            if !kv_ops.is_empty() {
                let k_bytes = self.kv_format.k_slot_bytes();
                let v_bytes = self.kv_format.v_slot_bytes();
                let scale_bytes = self.kv_format.scale_slot_bytes();
                let v_off = self.kv_format.v_record_offset();
                let ks_off = self.kv_format.k_scale_record_offset();
                let vs_off = self.kv_format.v_scale_record_offset();

                let mut push_kv =
                    |layer: usize, slot: u32, src_ptr: *const u8| -> Result<(), String> {
                        let l = &self.layers[layer];
                        let k_off = checked_slot_offset(&l.kv.key, slot, k_bytes, CTX)?;
                        let v_plane_off = checked_slot_offset(&l.kv.value, slot, v_bytes, CTX)?;

                        dsts.push(l.kv.key.as_ptr());
                        dst_offsets.push(k_off);
                        host_srcs.push(src_ptr.cast::<c_void>());
                        nbytes.push(k_bytes);

                        dsts.push(l.kv.value.as_ptr());
                        dst_offsets.push(v_plane_off);
                        // SAFETY: Caller guarantees `src_ptr` has `record_bytes()` readable bytes
                        // and `v_off + v_bytes <= record_bytes()`.
                        host_srcs.push(unsafe { src_ptr.add(v_off) }.cast::<c_void>());
                        nbytes.push(v_bytes);

                        if let Some((ref ks, ref vs)) = l.kv.scales {
                            let ks_plane_off = checked_slot_offset(ks, slot, scale_bytes, CTX)?;
                            let vs_plane_off = checked_slot_offset(vs, slot, scale_bytes, CTX)?;

                            dsts.push(ks.as_ptr());
                            dst_offsets.push(ks_plane_off);
                            // SAFETY: `ks_off + scale_bytes <= record_bytes()`.
                            host_srcs.push(unsafe { src_ptr.add(ks_off) }.cast::<c_void>());
                            nbytes.push(scale_bytes);

                            dsts.push(vs.as_ptr());
                            dst_offsets.push(vs_plane_off);
                            // SAFETY: `vs_off + scale_bytes <= record_bytes()`.
                            host_srcs.push(unsafe { src_ptr.add(vs_off) }.cast::<c_void>());
                            nbytes.push(scale_bytes);
                        }
                        Ok(())
                    };

                if kv_ops.len() == 1 {
                    let (layer, slot, src_ptr) = kv_ops[0];
                    push_kv(layer, slot, src_ptr)?;
                } else {
                    let mut order: Vec<(usize, u32, usize)> = kv_ops
                        .iter()
                        .enumerate()
                        .map(|(i, &(l, s, _))| (l, s, i))
                        .collect();
                    order.sort_unstable();
                    for idx in 0..order.len() {
                        let (layer, slot, orig_idx) = order[idx];
                        if idx + 1 < order.len()
                            && order[idx + 1].0 == layer
                            && order[idx + 1].1 == slot
                        {
                            // Keep only the last write for duplicate `(layer, slot)`.
                            continue;
                        }
                        push_kv(layer, slot, kv_ops[orig_idx].2)?;
                    }
                }
            }

            // 2. Deduplicate (last-write-wins) and coalesce contiguous `bt` patches.
            // `bt_vals` stays alive and unmodified after pointers into it are taken.
            let mut bt_vals: Vec<i32> = Vec::with_capacity(bt_patches.len());
            let mut bt_runs: Vec<(usize, u32, usize, usize)> = Vec::new();
            if !bt_patches.is_empty() {
                let mut sorted: Vec<(usize, u32, usize, i32)> = bt_patches
                    .iter()
                    .enumerate()
                    .map(|(i, &(l, b, val))| (l, b, i, val))
                    .collect();
                sorted.sort_unstable_by_key(|&(l, b, i, _)| (l, b, i));

                for idx in 0..sorted.len() {
                    let (layer, block, _, val) = sorted[idx];
                    if idx + 1 < sorted.len()
                        && sorted[idx + 1].0 == layer
                        && sorted[idx + 1].1 == block
                    {
                        continue;
                    }
                    let val_idx = bt_vals.len();
                    bt_vals.push(val);
                    if let Some(last) = bt_runs.last_mut()
                        && last.0 == layer
                        && last.1.checked_add(last.3 as u32) == Some(block)
                    {
                        last.3 += 1;
                    } else {
                        bt_runs.push((layer, block, val_idx, 1));
                    }
                }

                for &(layer, start_block, val_start, run_len) in &bt_runs {
                    let l = &self.layers[layer];
                    let byte_off = (start_block as usize)
                        .checked_mul(size_of::<i32>())
                        .ok_or_else(|| format!("{CTX}: bt byte offset overflows usize"))?;
                    let byte_len = run_len
                        .checked_mul(size_of::<i32>())
                        .ok_or_else(|| format!("{CTX}: bt byte length overflows usize"))?;
                    dsts.push(l.bt.as_ptr());
                    dst_offsets.push(byte_off);
                    // SAFETY: `val_start + run_len <= bt_vals.len()`, and `bt_vals`
                    // is not mutated again before the synchronized FFI call returns.
                    host_srcs.push(unsafe { bt_vals.as_ptr().add(val_start) }.cast::<c_void>());
                    nbytes.push(byte_len);
                }
            }

            // 3. Deduplicate (last-write-wins) and coalesce contiguous `res_bits` patches.
            // `res_vals` stays alive and unmodified after pointers into it are taken.
            let mut res_vals: Vec<u32> = Vec::with_capacity(res_patches.len());
            let mut res_runs: Vec<(usize, u32, usize, usize)> = Vec::new();
            if !res_patches.is_empty() {
                let mut sorted: Vec<(usize, u32, usize, u32)> = res_patches
                    .iter()
                    .enumerate()
                    .map(|(i, &(l, w, val))| (l, w, i, val))
                    .collect();
                sorted.sort_unstable_by_key(|&(l, w, i, _)| (l, w, i));

                for idx in 0..sorted.len() {
                    let (layer, word, _, val) = sorted[idx];
                    if idx + 1 < sorted.len()
                        && sorted[idx + 1].0 == layer
                        && sorted[idx + 1].1 == word
                    {
                        continue;
                    }
                    let val_idx = res_vals.len();
                    res_vals.push(val);
                    if let Some(last) = res_runs.last_mut()
                        && last.0 == layer
                        && last.1.checked_add(last.3 as u32) == Some(word)
                    {
                        last.3 += 1;
                    } else {
                        res_runs.push((layer, word, val_idx, 1));
                    }
                }

                for &(layer, start_word, val_start, run_len) in &res_runs {
                    let l = &self.layers[layer];
                    let byte_off = (start_word as usize)
                        .checked_mul(size_of::<u32>())
                        .ok_or_else(|| format!("{CTX}: res_bits byte offset overflows usize"))?;
                    let byte_len = run_len
                        .checked_mul(size_of::<u32>())
                        .ok_or_else(|| format!("{CTX}: res_bits byte length overflows usize"))?;
                    dsts.push(l.res_bits.as_ptr());
                    dst_offsets.push(byte_off);
                    // SAFETY: `val_start + run_len <= res_vals.len()`, and `res_vals`
                    // is not mutated again before the synchronized FFI call returns.
                    host_srcs.push(unsafe { res_vals.as_ptr().add(val_start) }.cast::<c_void>());
                    nbytes.push(byte_len);
                }
            }

            if dsts.is_empty() {
                return Ok(());
            }

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: All destination planes are owned by `&self`, all ranges
                // are strictly disjoint and bounds-checked, and `kv_ops`,
                // `bt_vals`, and `res_vals` stay alive until this synchronized
                // H2D batch returns.
                unsafe {
                    if sync_compute {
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
            drop(bt_vals);
            drop(res_vals);

            if !ok {
                return Err(format!(
                    "{CTX}: {} failed",
                    if sync_compute {
                        "mlx_cuda_kv_copy_h2d_batch"
                    } else {
                        "mlx_cuda_kv_copy_h2d_batch_no_compute_sync"
                    }
                ));
            }
            Ok(())
        }

        /// Bulk-write the full `bt` (`[max_blocks]`) and `res_bits` (`[res_words]`)
        /// metadata planes for `layer` in one synchronized H2D batch
        /// (`sync_compute = true`).
        ///
        /// # Safety
        ///
        /// Caller must ensure no concurrent CPU writes target `layer`'s `bt` or
        /// `res_bits` planes.
        pub unsafe fn write_full_meta_layer(
            &self,
            layer: usize,
            bt: &[i32],
            res_bits: &[u32],
        ) -> Result<(), String> {
            // SAFETY: Preconditions forwarded directly to `write_full_meta_layer_ex`.
            unsafe { self.write_full_meta_layer_ex(layer, bt, res_bits, true) }
        }

        /// Bulk-write the full `bt` (`[max_blocks]`) and `res_bits` (`[res_words]`)
        /// metadata planes for `layer` in one H2D batch with explicit
        /// `sync_compute` control.
        ///
        /// # Safety
        ///
        /// When `sync_compute == false`, caller must have already synchronized
        /// all GPU streams reading/writing `layer`'s `bt` and `res_bits` planes.
        pub unsafe fn write_full_meta_layer_ex(
            &self,
            layer: usize,
            bt: &[i32],
            res_bits: &[u32],
            sync_compute: bool,
        ) -> Result<(), String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::write_full_meta_layer";
            let l = self.layer(layer, CTX)?;
            if bt.len() != self.max_blocks as usize {
                return Err(format!(
                    "{CTX}: bt length {} != max_blocks {}",
                    bt.len(),
                    self.max_blocks
                ));
            }
            if res_bits.len() != self.res_words as usize {
                return Err(format!(
                    "{CTX}: res_bits length {} != res_words {}",
                    res_bits.len(),
                    self.res_words
                ));
            }

            let dsts = [l.bt.as_ptr(), l.res_bits.as_ptr()];
            let dst_offsets = [0usize, 0usize];
            let host_srcs = [
                bt.as_ptr().cast::<c_void>(),
                res_bits.as_ptr().cast::<c_void>(),
            ];
            let nbytes = [std::mem::size_of_val(bt), std::mem::size_of_val(res_bits)];

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: `l.bt` and `l.res_bits` are owned by `&self` with exact
                // matching byte lengths, and `bt`/`res_bits` live through completion.
                unsafe {
                    if sync_compute {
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
                    if sync_compute {
                        "mlx_cuda_kv_copy_h2d_batch"
                    } else {
                        "mlx_cuda_kv_copy_h2d_batch_no_compute_sync"
                    }
                ));
            }
            Ok(())
        }

        /// Read the full `bt` (`[max_blocks]`) and `res_bits` (`[res_words]`)
        /// metadata planes for `layer` into host slices in one synchronized D2H batch.
        ///
        /// # Safety
        ///
        /// Caller must ensure no concurrent CPU writes target `layer`'s `bt` or
        /// `res_bits` planes.
        pub unsafe fn read_full_meta_layer(
            &self,
            layer: usize,
            bt_dst: &mut [i32],
            res_bits_dst: &mut [u32],
        ) -> Result<(), String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::read_full_meta_layer";
            let l = self.layer(layer, CTX)?;
            if bt_dst.len() != self.max_blocks as usize {
                return Err(format!(
                    "{CTX}: bt_dst length {} != max_blocks {}",
                    bt_dst.len(),
                    self.max_blocks
                ));
            }
            if res_bits_dst.len() != self.res_words as usize {
                return Err(format!(
                    "{CTX}: res_bits_dst length {} != res_words {}",
                    res_bits_dst.len(),
                    self.res_words
                ));
            }

            let srcs = [
                l.bt.as_ptr() as *const mlx_sys::mlx_array,
                l.res_bits.as_ptr() as *const mlx_sys::mlx_array,
            ];
            let src_offsets = [0usize, 0usize];
            let host_dsts = [
                bt_dst.as_mut_ptr().cast::<c_void>(),
                res_bits_dst.as_mut_ptr().cast::<c_void>(),
            ];
            let nbytes = [
                std::mem::size_of_val(bt_dst),
                std::mem::size_of_val(res_bits_dst),
            ];

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: `l.bt` and `l.res_bits` are owned by `&self` with exact
                // matching byte lengths, and `bt_dst`/`res_bits_dst` are disjoint
                // mutable host slices.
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

        /// Batched D2H readback of multiple evaluated row-contiguous `int32`
        /// CUDA `mlx_array` handles (for example, coalesced `sel_next` `[2048]`
        /// top-k selection readback across all `DsaMode::Full` layers in ONE
        /// single D2H sync).
        ///
        /// Each entry is `(array_handle, host_dst_ptr, num_i32_elements)`.
        ///
        /// # Safety
        ///
        /// - Every `array_handle` must be a valid, evaluated, row-contiguous
        ///   `int32` CUDA `mlx_array` alive for the duration of this call.
        /// - Every `host_dst_ptr` (when `num_i32_elements > 0`) must be valid
        ///   for writes of `num_i32_elements` `i32`s and non-overlapping with
        ///   every other entry's destination buffer.
        /// - When `sync_compute == false`, caller must have already synchronized
        ///   the GPU stream producing the arrays.
        pub unsafe fn read_i32_arrays_d2h_batch(
            &self,
            arrays: &[(*mut mlx_sys::mlx_array, *mut i32, usize)],
            sync_compute: bool,
        ) -> Result<(), String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::read_i32_arrays_d2h_batch";
            if arrays.is_empty() {
                return Ok(());
            }

            let mut srcs: Vec<*const mlx_sys::mlx_array> = Vec::with_capacity(arrays.len());
            let mut src_offsets: Vec<usize> = Vec::with_capacity(arrays.len());
            let mut host_dsts: Vec<*mut c_void> = Vec::with_capacity(arrays.len());
            let mut nbytes: Vec<usize> = Vec::with_capacity(arrays.len());

            for (i, &(arr, dst, count)) in arrays.iter().enumerate() {
                if arr.is_null() {
                    return Err(format!("{CTX}: entry {i}: mlx_array handle is null"));
                }
                // SAFETY: Caller guarantees `arr` is a valid live `mlx_array*`.
                let dtype = unsafe { mlx_sys::mlx_array_dtype(arr) };
                if dtype != BRIDGE_DTYPE_INT32 {
                    return Err(format!(
                        "{CTX}: entry {i}: expected INT32 dtype ({BRIDGE_DTYPE_INT32}), got {dtype}"
                    ));
                }
                let byte_len = count
                    .checked_mul(size_of::<i32>())
                    .ok_or_else(|| format!("{CTX}: entry {i}: count {count} overflows usize"))?;
                // SAFETY: Caller guarantees `arr` is a valid live `mlx_array*`.
                let actual_nbytes = unsafe { mlx_sys::mlx_array_nbytes(arr) };
                if byte_len > actual_nbytes {
                    return Err(format!(
                        "{CTX}: entry {i}: requested {byte_len} bytes exceeds array nbytes {actual_nbytes}"
                    ));
                }
                if count == 0 {
                    continue;
                }
                if dst.is_null() {
                    return Err(format!(
                        "{CTX}: entry {i}: host dst pointer is null for {count} elements"
                    ));
                }
                srcs.push(arr as *const mlx_sys::mlx_array);
                src_offsets.push(0);
                host_dsts.push(dst.cast::<c_void>());
                nbytes.push(byte_len);
            }

            if srcs.is_empty() {
                return Ok(());
            }

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: Every handle was validated non-null/int32/in-bounds
                // above and caller guarantees evaluated arrays and disjoint
                // writable host destinations.
                unsafe {
                    if sync_compute {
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
                    if sync_compute {
                        "mlx_cuda_kv_copy_d2h_batch"
                    } else {
                        "mlx_cuda_kv_copy_d2h_batch_no_compute_sync"
                    }
                ));
            }
            Ok(())
        }

        /// Fail-closed reset of every allocated device plane across all layers
        /// in ONE batched H2D transfer (zero extra VRAM allocation):
        /// - `k_pool`, `v_pool`, `k_scales`, `v_scales`, `index_k`,
        ///   `index_scales`, and `res_bits` are reset to `0`.
        /// - `bt` is reset to `-1i32` (`0xFF` bytes).
        ///
        /// # Safety
        ///
        /// Caller must ensure no concurrent CPU access touches any plane byte
        /// while this call executes.
        pub unsafe fn zero_all(&self) -> Result<(), String> {
            const CTX: &str = "NemoChonkSsdKvPlanes::zero_all";
            #[cfg(any(test, feature = "test-hooks"))]
            if take_injected_zero_all_failure() {
                return Err(format!("{CTX}: injected CUDA H2D clear failure"));
            }

            let zero_chunk = ZERO_HOST_CHUNK.as_slice();
            let neg_one_chunk = neg_one_host_chunk();

            let mut dsts: Vec<*mut mlx_sys::mlx_array> = Vec::new();
            let mut dst_offsets: Vec<usize> = Vec::new();
            let mut host_srcs: Vec<*const c_void> = Vec::new();
            let mut nbytes: Vec<usize> = Vec::new();

            for layer in &self.layers {
                for plane in layer.kv.planes() {
                    enqueue_fill_plane(
                        plane,
                        zero_chunk,
                        &mut dsts,
                        &mut dst_offsets,
                        &mut host_srcs,
                        &mut nbytes,
                        CTX,
                    )?;
                }
                if let Some(ref idx) = layer.index {
                    for plane in idx.planes() {
                        enqueue_fill_plane(
                            plane,
                            zero_chunk,
                            &mut dsts,
                            &mut dst_offsets,
                            &mut host_srcs,
                            &mut nbytes,
                            CTX,
                        )?;
                    }
                }
                enqueue_fill_plane(
                    &layer.bt,
                    neg_one_chunk,
                    &mut dsts,
                    &mut dst_offsets,
                    &mut host_srcs,
                    &mut nbytes,
                    CTX,
                )?;
                enqueue_fill_plane(
                    &layer.res_bits,
                    zero_chunk,
                    &mut dsts,
                    &mut dst_offsets,
                    &mut host_srcs,
                    &mut nbytes,
                    CTX,
                )?;
            }

            if dsts.is_empty() {
                return Ok(());
            }

            let ok = {
                let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                // SAFETY: Every destination plane is owned by `&self`, all
                // `(plane, offset..offset+len)` slices are strictly disjoint
                // and in-bounds, and both static chunks live for `'static`.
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
    }
}

pub use imp::NemoChonkSsdKvPlanes;

impl NemoChonkSsdKvPlanes {
    /// Returns `true` when this host supports [`NemoChonkSsdKvPlanes`]
    /// (non-macOS with CUDA available).
    pub fn is_supported() -> bool {
        is_supported()
    }

    /// Test hook: force the next [`NemoChonkSsdKvPlanes::zero_all`] call to
    /// fail once so callers can verify fail-closed error propagation.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn inject_zero_all_failure_once_for_test() {
        imp::inject_zero_all_failure_once();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_byte_sizes_and_shared_layer_zero_index_bytes() {
        // KV formats (P = 8, Hkv = 1, D = 256)
        assert_eq!(NemoChonkSsdKvFormat::Fp8.k_slot_bytes(), 2048);
        assert_eq!(NemoChonkSsdKvFormat::Fp8.v_slot_bytes(), 2048);
        assert_eq!(NemoChonkSsdKvFormat::Fp8.scale_slot_bytes(), 16);
        assert!(NemoChonkSsdKvFormat::Fp8.has_scales());
        assert_eq!(NemoChonkSsdKvFormat::Fp8.record_bytes(), 4128);

        assert_eq!(NemoChonkSsdKvFormat::Int8.k_slot_bytes(), 2048);
        assert_eq!(NemoChonkSsdKvFormat::Int8.v_slot_bytes(), 2048);
        assert_eq!(NemoChonkSsdKvFormat::Int8.scale_slot_bytes(), 32);
        assert!(NemoChonkSsdKvFormat::Int8.has_scales());
        assert_eq!(NemoChonkSsdKvFormat::Int8.record_bytes(), 4160);

        assert_eq!(NemoChonkSsdKvFormat::Bf16.k_slot_bytes(), 4096);
        assert_eq!(NemoChonkSsdKvFormat::Bf16.v_slot_bytes(), 4096);
        assert_eq!(NemoChonkSsdKvFormat::Bf16.scale_slot_bytes(), 0);
        assert!(!NemoChonkSsdKvFormat::Bf16.has_scales());
        assert_eq!(NemoChonkSsdKvFormat::Bf16.record_bytes(), 8192);

        // Index formats (index_dim = 128)
        assert_eq!(NemoChonkSsdIndexFormat::Fp8.k_bytes_per_token(), 128);
        assert_eq!(NemoChonkSsdIndexFormat::Fp8.scale_bytes_per_token(), 1);
        assert!(NemoChonkSsdIndexFormat::Fp8.has_scales());
        assert_eq!(NemoChonkSsdIndexFormat::Fp8.bytes_per_token(), 129);

        assert_eq!(NemoChonkSsdIndexFormat::Bf16.k_bytes_per_token(), 256);
        assert_eq!(NemoChonkSsdIndexFormat::Bf16.scale_bytes_per_token(), 0);
        assert!(!NemoChonkSsdIndexFormat::Bf16.has_scales());
        assert_eq!(NemoChonkSsdIndexFormat::Bf16.bytes_per_token(), 256);

        // Verify Shared layers allocate 0 index bytes while Full layers allocate exact bytes.
        let hot_slots = 64u32;
        let max_tokens = 1000u32;
        let max_blocks = max_tokens.div_ceil(8); // 125
        let res_words = max_blocks.div_ceil(32).max(1); // 4
        let meta_per_layer = u64::from(max_blocks) * 4 + u64::from(res_words) * 4;

        for kv_fmt in [
            NemoChonkSsdKvFormat::Fp8,
            NemoChonkSsdKvFormat::Int8,
            NemoChonkSsdKvFormat::Bf16,
        ] {
            let base_per_layer =
                u64::from(hot_slots) * (kv_fmt.record_bytes() as u64) + meta_per_layer;
            for idx_fmt in [NemoChonkSsdIndexFormat::Fp8, NemoChonkSsdIndexFormat::Bf16] {
                let idx_bytes = u64::from(max_tokens) * (idx_fmt.bytes_per_token() as u64);

                let all_shared = [false, false, false, false];
                assert_eq!(
                    estimate_allocated_bytes(&all_shared, hot_slots, max_tokens, kv_fmt, idx_fmt)
                        .unwrap(),
                    4 * base_per_layer,
                    "Shared layers must contribute 0 index bytes"
                );

                // 8 Full + 8 Shared (NemoChonk pattern)
                let mixed = [
                    true, false, true, false, true, false, true, false, true, false, true, false,
                    true, false, true, false,
                ];
                assert_eq!(
                    estimate_allocated_bytes(&mixed, hot_slots, max_tokens, kv_fmt, idx_fmt)
                        .unwrap(),
                    16 * base_per_layer + 8 * idx_bytes
                );
            }
        }
    }

    #[test]
    fn is_supported_and_validation_checks() {
        assert_eq!(NemoChonkSsdKvPlanes::is_supported(), is_supported());
        assert!(
            NemoChonkSsdKvPlanes::new(
                &[],
                16,
                64,
                NemoChonkSsdKvFormat::Fp8,
                NemoChonkSsdIndexFormat::Fp8,
            )
            .is_err()
        );
        assert!(
            NemoChonkSsdKvPlanes::new(
                &[true],
                0,
                64,
                NemoChonkSsdKvFormat::Fp8,
                NemoChonkSsdIndexFormat::Fp8,
            )
            .is_err()
        );
        assert!(
            NemoChonkSsdKvPlanes::new(
                &[true],
                16,
                0,
                NemoChonkSsdKvFormat::Fp8,
                NemoChonkSsdIndexFormat::Fp8,
            )
            .is_err()
        );
        #[cfg(target_os = "macos")]
        {
            assert!(!is_supported());
            assert!(
                NemoChonkSsdKvPlanes::new(
                    &[true, false],
                    16,
                    64,
                    NemoChonkSsdKvFormat::Fp8,
                    NemoChonkSsdIndexFormat::Fp8,
                )
                .is_err()
            );
        }
    }

    #[cfg(not(target_os = "macos"))]
    mod cuda_tests {
        use super::*;
        use std::ffi::c_void;
        use std::sync::{Mutex, MutexGuard};

        static NEMOCHONK_CUDA_TEST_LOCK: Mutex<()> = Mutex::new(());

        fn cuda_guard() -> MutexGuard<'static, ()> {
            NEMOCHONK_CUDA_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        }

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
            }
        }

        fn run_kv_format_roundtrip(
            kv_format: NemoChonkSsdKvFormat,
            index_format: NemoChonkSsdIndexFormat,
        ) {
            let _serial = cuda_guard();
            if !NemoChonkSsdKvPlanes::is_supported() {
                eprintln!(
                    "skipping CUDA NemoChonkSsdKvPlanes roundtrip ({kv_format:?}/{index_format:?}): CUDA unavailable"
                );
                return;
            }

            let has_indexer = [true, false, true, false];
            let hot_slots = 16u32;
            let max_tokens = 260u32; // max_blocks = 33 -> res_words = 2
            let planes = NemoChonkSsdKvPlanes::new(
                &has_indexer,
                hot_slots,
                max_tokens,
                kv_format,
                index_format,
            )
            .expect("NemoChonkSsdKvPlanes::new");

            assert_eq!(planes.num_layers(), 4);
            assert_eq!(planes.num_indexer_layers(), 2);
            assert_eq!(planes.hot_slots(), hot_slots);
            assert_eq!(planes.max_tokens(), max_tokens);
            assert_eq!(planes.max_blocks(), 33);
            assert_eq!(planes.res_words(), 2);
            assert_eq!(planes.kv_format(), kv_format);
            assert_eq!(planes.index_format(), index_format);
            assert!(planes.has_indexer(0));
            assert!(!planes.has_indexer(1));
            assert!(planes.has_indexer(2));
            assert!(!planes.has_indexer(3));
            assert!(!planes.has_indexer(4));

            let expected_bytes = estimate_allocated_bytes(
                &has_indexer,
                hot_slots,
                max_tokens,
                kv_format,
                index_format,
            )
            .unwrap();
            assert_eq!(planes.allocated_bytes(), expected_bytes);

            // Verify zero-copy handles, shapes, dtypes, and Shared => None index handles.
            let kv_dtype = match kv_format {
                NemoChonkSsdKvFormat::Fp8 => 5,  // UINT8
                NemoChonkSsdKvFormat::Int8 => 6, // INT8
                NemoChonkSsdKvFormat::Bf16 => 3, // BFLOAT16
            };
            for (layer, &is_full) in has_indexer.iter().enumerate() {
                let h = planes.kv_pool_handles(layer).unwrap();
                assert_cuda_array_meta(
                    h.k,
                    &[hot_slots as i64, 1, 8, 256],
                    kv_dtype,
                    (hot_slots as usize) * kv_format.k_slot_bytes(),
                );
                assert_cuda_array_meta(
                    h.v,
                    &[hot_slots as i64, 1, 8, 256],
                    kv_dtype,
                    (hot_slots as usize) * kv_format.v_slot_bytes(),
                );
                match kv_format {
                    NemoChonkSsdKvFormat::Fp8 => {
                        assert_cuda_array_meta(
                            h.k_scales.expect("Fp8 k_scales"),
                            &[hot_slots as i64, 1, 8, 2],
                            5,
                            (hot_slots as usize) * 16,
                        );
                        assert_cuda_array_meta(
                            h.v_scales.expect("Fp8 v_scales"),
                            &[hot_slots as i64, 1, 8, 2],
                            5,
                            (hot_slots as usize) * 16,
                        );
                    }
                    NemoChonkSsdKvFormat::Int8 => {
                        assert_cuda_array_meta(
                            h.k_scales.expect("Int8 k_scales"),
                            &[hot_slots as i64, 1, 8],
                            0,
                            (hot_slots as usize) * 32,
                        );
                        assert_cuda_array_meta(
                            h.v_scales.expect("Int8 v_scales"),
                            &[hot_slots as i64, 1, 8],
                            0,
                            (hot_slots as usize) * 32,
                        );
                    }
                    NemoChonkSsdKvFormat::Bf16 => {
                        assert!(h.k_scales.is_none());
                        assert!(h.v_scales.is_none());
                    }
                }
                assert_cuda_array_meta(h.bt, &[33], 1, 33 * 4);
                assert_cuda_array_meta(h.res_bits, &[2], 4, 2 * 4);
                unsafe { h.delete_all() };

                let bt_h = planes.device_bt_handle(layer).unwrap();
                assert_cuda_array_meta(bt_h, &[33], 1, 33 * 4);
                unsafe { mlx_sys::mlx_array_delete(bt_h) };

                let res_h = planes.device_res_bits_handle(layer).unwrap();
                assert_cuda_array_meta(res_h, &[2], 4, 2 * 4);
                unsafe { mlx_sys::mlx_array_delete(res_h) };

                if is_full {
                    let idx_h = planes
                        .index_pool_handles(layer)
                        .expect("Full layer must have indexer handles");
                    match index_format {
                        NemoChonkSsdIndexFormat::Fp8 => {
                            assert_cuda_array_meta(
                                idx_h.index_k,
                                &[max_tokens as i64, 128],
                                5,
                                (max_tokens as usize) * 128,
                            );
                            assert_cuda_array_meta(
                                idx_h.index_scales.expect("Fp8 index_scales"),
                                &[max_tokens as i64],
                                5,
                                max_tokens as usize,
                            );
                        }
                        NemoChonkSsdIndexFormat::Bf16 => {
                            assert_cuda_array_meta(
                                idx_h.index_k,
                                &[max_tokens as i64, 128],
                                3,
                                (max_tokens as usize) * 256,
                            );
                            assert!(idx_h.index_scales.is_none());
                        }
                    }
                    unsafe { idx_h.delete_all() };
                } else {
                    assert!(
                        planes.index_pool_handles(layer).is_none(),
                        "Shared layer must have None index handles"
                    );
                    assert!(planes.try_index_pool_handles(layer).unwrap().is_none());
                }
            }

            // Fresh state: KV == 0, res_bits == 0, bt == -1 across all layers.
            let rec_bytes = kv_format.record_bytes();
            for layer in 0..has_indexer.len() {
                let mut kv_buf = vec![0xAAu8; rec_bytes];
                let mut bt_buf = vec![0i32; 33];
                let mut res_buf = vec![0xFFFF_FFFFu32; 2];
                unsafe {
                    planes.read_kv_slot_slice(layer, 0, &mut kv_buf).unwrap();
                    planes
                        .read_full_meta_layer(layer, &mut bt_buf, &mut res_buf)
                        .unwrap();
                }
                assert!(kv_buf.iter().all(|&b| b == 0), "fresh KV must be 0");
                assert!(
                    bt_buf.iter().all(|&v| v == -1),
                    "fresh bt must be -1 for layer {layer}"
                );
                assert!(
                    res_buf.iter().all(|&w| w == 0),
                    "fresh res_bits must be 0 for layer {layer}"
                );
            }

            // Cross-layer batched KV write + readback (both sync_compute = true and false).
            let make_rec = |layer: usize, slot: u32| -> Vec<u8> {
                (0..rec_bytes)
                    .map(|i| ((layer * 53 + (slot as usize) * 97 + i * 13 + 7) % 251) as u8)
                    .collect()
            };
            let targets = [(0usize, 0u32), (1, 5), (2, 11), (3, 15)];
            let srcs_owned: Vec<Vec<u8>> = targets.iter().map(|&(l, s)| make_rec(l, s)).collect();
            let write_ops: Vec<(usize, u32, *const u8)> = targets
                .iter()
                .zip(srcs_owned.iter())
                .map(|(&(l, s), buf)| (l, s, buf.as_ptr()))
                .collect();

            let mut dsts_owned: Vec<Vec<u8>> =
                targets.iter().map(|_| vec![0xEEu8; rec_bytes]).collect();
            let read_ops: Vec<(usize, u32, *mut u8)> = targets
                .iter()
                .zip(dsts_owned.iter_mut())
                .map(|(&(l, s), buf)| (l, s, buf.as_mut_ptr()))
                .collect();

            unsafe {
                planes.write_kv_slots_batch(&write_ops, true).unwrap();
                planes.read_kv_slots_batch(&read_ops, true).unwrap();
            }
            assert_eq!(dsts_owned, srcs_owned);

            // Single-slot slice round-trip + no_compute_sync path.
            let single_src = make_rec(2, 7);
            let mut single_dst = vec![0u8; rec_bytes];
            unsafe {
                planes.write_kv_slot_slice(2, 7, &single_src).unwrap();
                planes.read_kv_slot_slice(2, 7, &mut single_dst).unwrap();
            }
            assert_eq!(single_dst, single_src);

            let mut no_sync_dst = vec![0u8; rec_bytes];
            unsafe {
                planes
                    .read_kv_slots_batch(&[(2, 7, no_sync_dst.as_mut_ptr())], false)
                    .unwrap();
            }
            assert_eq!(no_sync_dst, single_src);

            // Untouched slot remains zero.
            let mut untouched = vec![0xFFu8; rec_bytes];
            unsafe {
                planes.read_kv_slot_slice(0, 8, &mut untouched).unwrap();
            }
            assert!(untouched.iter().all(|&b| b == 0));

            // Bounds and validation checks.
            assert!(planes.kv_pool_handles(4).is_err());
            assert!(planes.try_index_pool_handles(4).is_err());
            assert!(planes.device_bt_handle(4).is_err());
            assert!(planes.device_res_bits_handle(4).is_err());
            unsafe {
                assert!(planes.read_kv_slot_slice(4, 0, &mut untouched).is_err());
                assert!(
                    planes
                        .read_kv_slot_slice(0, hot_slots, &mut untouched)
                        .is_err()
                );
                assert!(
                    planes
                        .read_kv_slot_slice(0, 0, &mut untouched[..rec_bytes - 1])
                        .is_err()
                );
                assert!(
                    planes
                        .write_kv_slot_slice(0, 0, &single_src[..rec_bytes - 1])
                        .is_err()
                );
                assert!(
                    planes
                        .read_kv_slots_batch(&[(0, 0, std::ptr::null_mut())], true)
                        .is_err()
                );
                assert!(
                    planes
                        .write_kv_slots_batch(&[(0, 0, std::ptr::null())], true)
                        .is_err()
                );
            }
        }

        #[test]
        fn cuda_nemochonk_kv_roundtrip_all_formats() {
            run_kv_format_roundtrip(NemoChonkSsdKvFormat::Fp8, NemoChonkSsdIndexFormat::Fp8);
            run_kv_format_roundtrip(NemoChonkSsdKvFormat::Int8, NemoChonkSsdIndexFormat::Fp8);
            run_kv_format_roundtrip(NemoChonkSsdKvFormat::Bf16, NemoChonkSsdIndexFormat::Bf16);
        }

        #[test]
        fn cuda_nemochonk_coalesced_h2d_kv_meta_and_sel_readback_and_zero_all() {
            let _serial = cuda_guard();
            if !NemoChonkSsdKvPlanes::is_supported() {
                eprintln!(
                    "skipping cuda_nemochonk_coalesced_h2d_kv_meta_and_sel_readback_and_zero_all: CUDA unavailable"
                );
                return;
            }

            let has_indexer = [true, false, true];
            let hot_slots = 16u32;
            let max_tokens = 264u32; // max_blocks = 33, res_words = 2
            let kv_fmt = NemoChonkSsdKvFormat::Fp8;
            let idx_fmt = NemoChonkSsdIndexFormat::Fp8;
            let planes =
                NemoChonkSsdKvPlanes::new(&has_indexer, hot_slots, max_tokens, kv_fmt, idx_fmt)
                    .expect("NemoChonkSsdKvPlanes::new");
            let rec_bytes = kv_fmt.record_bytes();

            // Coalesced KV + bt + res_bits patch across multiple layers, including
            // contiguous runs AND duplicate last-write-wins entries!
            let rec_a = vec![0x3Cu8; rec_bytes];
            let rec_b_old = vec![0x11u8; rec_bytes];
            let rec_b_new = vec![0x7Au8; rec_bytes];
            let kv_ops = [
                (0usize, 3u32, rec_a.as_ptr()),
                (2usize, 9u32, rec_b_old.as_ptr()),
                (2usize, 9u32, rec_b_new.as_ptr()), // last-write-wins
            ];
            let bt_patches = [
                (0usize, 0u32, 3i32),
                (0, 1, 7),
                (0, 2, 11),
                (0, 1, 4), // overwrite block 1 -> 4
                (0, 32, 15),
                (2, 5, 9),
                (2, 6, -1),
            ];
            let res_patches = [
                (0usize, 0u32, 0x0000_0001u32),
                (0, 0, 0x0000_0007u32), // last-write-wins on word 0
                (0, 1, 0x0000_0001u32),
                (2, 0, 0x0000_0020u32),
            ];

            unsafe {
                planes
                    .apply_h2d_kv_and_meta_batch(&kv_ops, &bt_patches, &res_patches, false)
                    .unwrap();
            }

            // Verify KV records.
            let mut out_a = vec![0u8; rec_bytes];
            let mut out_b = vec![0u8; rec_bytes];
            unsafe {
                planes.read_kv_slot_slice(0, 3, &mut out_a).unwrap();
                planes.read_kv_slot_slice(2, 9, &mut out_b).unwrap();
            }
            assert_eq!(out_a, rec_a);
            assert_eq!(out_b, rec_b_new);

            // Verify device bt & res_bits via read_full_meta_layer.
            let mut bt0 = vec![0i32; 33];
            let mut res0 = vec![0u32; 2];
            let mut bt2 = vec![0i32; 33];
            let mut res2 = vec![0u32; 2];
            unsafe {
                planes.read_full_meta_layer(0, &mut bt0, &mut res0).unwrap();
                planes.read_full_meta_layer(2, &mut bt2, &mut res2).unwrap();
            }
            assert_eq!(bt0[0], 3);
            assert_eq!(bt0[1], 4);
            assert_eq!(bt0[2], 11);
            assert_eq!(bt0[3], -1);
            assert_eq!(bt0[32], 15);
            assert_eq!(res0, vec![0x0000_0007u32, 0x0000_0001u32]);
            assert_eq!(bt2[5], 9);
            assert_eq!(bt2[6], -1);
            assert_eq!(res2, vec![0x0000_0020u32, 0]);

            // Verify batched int32 D2H readback (`read_i32_arrays_d2h_batch`) across layers.
            let bt0_h = planes.device_bt_handle(0).unwrap();
            let bt2_h = planes.device_bt_handle(2).unwrap();
            let mut sel0 = vec![0i32; 33];
            let mut sel2 = vec![0i32; 33];
            unsafe {
                planes
                    .read_i32_arrays_d2h_batch(
                        &[
                            (bt0_h, sel0.as_mut_ptr(), 33),
                            (bt2_h, sel2.as_mut_ptr(), 33),
                        ],
                        true,
                    )
                    .unwrap();
                mlx_sys::mlx_array_delete(bt0_h);
                mlx_sys::mlx_array_delete(bt2_h);
            }
            assert_eq!(sel0, bt0);
            assert_eq!(sel2, bt2);

            // Verify write_full_meta_layer bulk update.
            let bulk_bt: Vec<i32> = (0..33i32).map(|i| i * 2).collect();
            let bulk_res = [0xAAAA_5555u32, 0x0000_0001u32];
            unsafe {
                planes
                    .write_full_meta_layer(1, &bulk_bt, &bulk_res)
                    .unwrap();
                let mut bt1_out = vec![0i32; 33];
                let mut res1_out = vec![0u32; 2];
                planes
                    .read_full_meta_layer(1, &mut bt1_out, &mut res1_out)
                    .unwrap();
                assert_eq!(bt1_out, bulk_bt);
                assert_eq!(res1_out, bulk_res);
            }

            // Dirty layer 0's index_k & index_scales so we verify zero_all clears them too.
            let idx0 = planes.index_pool_handles(0).unwrap();
            let dirty_k = vec![0x5Au8; (max_tokens as usize) * 128];
            let dirty_s = vec![0xA5u8; max_tokens as usize];
            unsafe {
                let idx_s = idx0.index_scales.unwrap();
                let dsts = [idx0.index_k, idx_s];
                let offs = [0usize, 0usize];
                let srcs = [
                    dirty_k.as_ptr().cast::<c_void>(),
                    dirty_s.as_ptr().cast::<c_void>(),
                ];
                let lens = [dirty_k.len(), dirty_s.len()];
                assert!(mlx_sys::mlx_cuda_kv_copy_h2d_batch(
                    dsts.as_ptr(),
                    offs.as_ptr(),
                    srcs.as_ptr(),
                    lens.as_ptr(),
                    2,
                ));
            }

            // Test fault injection hook on zero_all (fails once, then succeeds).
            NemoChonkSsdKvPlanes::inject_zero_all_failure_once_for_test();
            unsafe {
                assert!(
                    planes.zero_all().is_err(),
                    "injected zero_all failure must return Err"
                );
                planes.zero_all().expect("subsequent zero_all must succeed");
            }

            // Verify zero_all reset bt -> -1 and kv / res_bits / index_k / index_scales -> 0.
            for layer in 0..3 {
                let mut kv_out = vec![0xFFu8; rec_bytes];
                let mut bt_out = vec![0i32; 33];
                let mut res_out = vec![0xFFFF_FFFFu32; 2];
                unsafe {
                    planes.read_kv_slot_slice(layer, 3, &mut kv_out).unwrap();
                    planes
                        .read_full_meta_layer(layer, &mut bt_out, &mut res_out)
                        .unwrap();
                }
                assert!(kv_out.iter().all(|&b| b == 0));
                assert!(bt_out.iter().all(|&v| v == -1));
                assert!(res_out.iter().all(|&w| w == 0));
            }
            let mut idx_k_out = vec![0xFFu8; (max_tokens as usize) * 128];
            let mut idx_s_out = vec![0xFFu8; max_tokens as usize];
            unsafe {
                let idx_s = idx0.index_scales.unwrap();
                let srcs = [
                    idx0.index_k as *const mlx_sys::mlx_array,
                    idx_s as *const mlx_sys::mlx_array,
                ];
                let offs = [0usize, 0usize];
                let dsts = [
                    idx_k_out.as_mut_ptr().cast::<c_void>(),
                    idx_s_out.as_mut_ptr().cast::<c_void>(),
                ];
                let lens = [idx_k_out.len(), idx_s_out.len()];
                assert!(mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                    srcs.as_ptr(),
                    offs.as_ptr(),
                    dsts.as_ptr(),
                    lens.as_ptr(),
                    2,
                ));
                idx0.delete_all();
            }
            assert!(idx_k_out.iter().all(|&b| b == 0));
            assert!(idx_s_out.iter().all(|&b| b == 0));
        }

        #[test]
        fn cuda_nemochonk_live_kv_pool_bytes_returns_to_baseline_on_drop() {
            let _serial = cuda_guard();
            if !NemoChonkSsdKvPlanes::is_supported() {
                eprintln!(
                    "skipping cuda_nemochonk_live_kv_pool_bytes_returns_to_baseline_on_drop: CUDA unavailable"
                );
                return;
            }

            let baseline = crate::live_kv_pool_bytes();
            let has_indexer = [true, false, true, false];
            let planes = NemoChonkSsdKvPlanes::new(
                &has_indexer,
                32,
                512,
                NemoChonkSsdKvFormat::Fp8,
                NemoChonkSsdIndexFormat::Fp8,
            )
            .expect("NemoChonkSsdKvPlanes::new");
            let alloc = planes.allocated_bytes();
            assert!(alloc > 0);
            assert_eq!(
                crate::live_kv_pool_bytes(),
                baseline + alloc,
                "live_kv_pool_bytes must include NemoChonkSsdKvPlanes allocations"
            );

            // Retain one cloned bt view across drop(planes): its bytes must stay
            // accounted until the surviving view is deleted.
            let bt_retained = planes.device_bt_handle(0).unwrap();
            let bt_bytes = u64::from(planes.max_blocks()) * 4;
            drop(planes);
            assert_eq!(
                crate::live_kv_pool_bytes(),
                baseline + bt_bytes,
                "surviving cloned view must keep its bytes accounted across drop"
            );

            unsafe { mlx_sys::mlx_array_delete(bt_retained) };
            assert_eq!(
                crate::live_kv_pool_bytes(),
                baseline,
                "deleting final retained view must return live_kv_pool_bytes to baseline"
            );
        }
    }
}
