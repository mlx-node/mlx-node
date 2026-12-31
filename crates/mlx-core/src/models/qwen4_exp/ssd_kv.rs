//! SSD-backed 4-token-block KV swap pool (`SsdKvPool`) and zero-double-allocation
//! `LayerKVPool` migration staging (`SsdKvStaging`) for Qwen4-Exp long contexts.
//!
//! Architecture overview:
//! - Each full-attention layer keeps `hot_slots` 4-token Int8 KV slots + BF16
//!   index pages in `StorageModeShared` Metal buffers via [`SsdKvPlanes`].
//! - Cold 4-token records (`4,160` bytes each: K, V, K scales, V scales) spill
//!   to an unlinked temporary swap file in layer-major layout via a single FIFO
//!   async [`WriteBehind`] thread bounded by [`SSD_KV_WRITE_STAGING_BUDGET_BYTES`].
//! - Cold misses hit the in-flight staging map first (RAM copy, zero I/O) and
//!   otherwise coalesce into sorted contiguous runs (`<= 64` blocks = 266 KiB)
//!   dispatched to a persistent parallel [`ReadPool`] using `F_RDAHEAD = 0` `pread`.
//! - [`SsdKvStaging`] streams live 32-token `LayerKVPool` pages into the swap
//!   file with O(1) host RAM and zero GPU memory BEFORE the caller drops
//!   `LayerKVPool` and allocates [`SsdKvPlanes`].

use std::collections::{HashMap, VecDeque};
use std::fs::File;
#[cfg(not(target_os = "windows"))]
use std::fs::OpenOptions;
use std::io;
use std::path::PathBuf;
#[cfg(target_os = "macos")]
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use mlx_paged_attn::SsdKvPlanes;
use mlx_paged_attn::metal::MetalDtype;
pub use mlx_paged_attn::ssd_kv_planes::SsdKvFormat;
use mlx_paged_attn::ssd_kv_planes::{
    SsdSharedInt32Table, dequantize_fp8_index_bytes_to_bf16_bits, quantize_bf16_index_page_to_fp8,
};
use napi::{Error, Result};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::array::{DType, MxArray};

/// Maximum logical context length supported per single sequence in [`SsdKvPool`] (256 Ki tokens).
pub const SSD_KV_MAX_CONTEXT_TOKENS: u32 = 262_144;

/// Maximum aggregate virtual context tokens across concurrent sequences in [`SsdKvPool`] (1 Mi tokens).
pub const SSD_KV_MAX_AGGREGATE_TOKENS: u32 = 1_048_576;

/// Blocks per virtual slab (`256` 4-token blocks = `1,024` tokens = `32` 8-row
/// index pages = exact `1 MiB` KV/layer on SSD = exact `64 × 16 KiB` aligned pages).
pub const SSD_KV_SLAB_BLOCKS: usize = 256;

/// Tokens per virtual slab (`256` 4-token blocks × `4` tokens = `1,024` tokens).
pub const SSD_KV_SLAB_TOKENS: usize = SSD_KV_SLAB_BLOCKS * SSD_KV_PAGE_TOKENS;

/// 8-row index pages per virtual slab (`256 / 8 = 32`).
pub const SSD_KV_SLAB_INDEX_PAGES: usize = SSD_KV_SLAB_BLOCKS / SSD_KV_INDEX_ROWS_PER_PAGE;

/// Implicit primary sequence ID used by legacy single-sequence [`SsdKvPool`] methods.
pub const PRIMARY_SEQ_ID: u32 = 0;

/// Canonical substring included in every [`SsdKvPool`] virtual-slab exhaustion error.
pub const SSD_KV_SLAB_EXHAUSTED_MSG: &str = "virtual slab pool exhausted";

/// Canonical substring included in every [`SsdKvPool`] sequence-slot cap error
/// (matched by `is_paged_allocation_blocked` and [`SsdKvPool::is_slab_exhausted_error`]).
pub const SSD_KV_SEQ_SLOT_EXHAUSTED_MSG: &str = "active sequence count reached cap";

/// Maximum combined producer-staging + queued/active async write-behind bytes
/// permitted at any instant (`16 MiB`).
pub const SSD_KV_WRITE_STAGING_BUDGET_BYTES: u64 = 16 * 1024 * 1024;

/// Minimum recommended hot 4-token KV slots per layer (8,192 hot tokens/layer).
pub const SSD_KV_MIN_HOT_SLOTS_PER_LAYER: u32 = 2_048;

/// Tokens per SSD KV logical block / hot slot (`4`).
pub const SSD_KV_PAGE_TOKENS: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_PAGE_TOKENS;

/// Exact 4 KiB NVMe-aligned disk record size (`2,048` B Int8 K + `2,048` B Int8 V).
/// Four blocks equal exact 16 KiB (`SWAP_IO_ALIGN`).
pub const SSD_KV_DISK_RECORD_BYTES: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_DISK_RECORD_BYTES;

/// Alias for [`SSD_KV_DISK_RECORD_BYTES`] (raw K+V Int8 payload per 4-token slot).
pub const SSD_KV_SLOT_KV_BYTES: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_SLOT_KV_BYTES;

/// Number of F32 scale values per 4-token KV slot (`16`: 8 K + 8 V).
pub const SSD_KV_SCALE_COUNT_PER_SLOT: usize =
    mlx_paged_attn::ssd_kv_planes::SSD_KV_SCALE_COUNT_PER_SLOT;

/// Byte size of the exact F32 scale sidecar per 4-token KV block (`16 * 4 = 64` B).
pub const SSD_KV_SCALE_BYTES_PER_BLOCK: usize = SSD_KV_SCALE_COUNT_PER_SLOT * 4;

/// GPU hot-slot byte footprint (`K + V + K_scales + V_scales` = `4,160` B) and
/// legacy packed 4-token record size (matching `LayerKVPool::read_page_layer_split_4tok`).
pub const SSD_KV_RECORD_BYTES: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_RECORD_BYTES;

/// Byte size of one 8-row BF16 index page (`2,048` B).
pub const SSD_KV_INDEX_PAGE_BYTES: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_PAGE_BYTES;

/// Explicit alias for one 8-row BF16 index page (`2,048` B).
pub const SSD_KV_INDEX_PAGE_BYTES_BF16: usize =
    mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_PAGE_BYTES_BF16;

/// Byte size of one 8-row FP8 E4M3FN index page (`1,024` B).
pub const SSD_KV_INDEX_PAGE_BYTES_FP8: usize =
    mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_PAGE_BYTES_FP8;

/// Index rows (4-token blocks) per index page (`8`).
pub const SSD_KV_INDEX_ROWS_PER_PAGE: usize =
    mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_ROWS_PER_PAGE;

#[cfg(not(feature = "test-hooks"))]
pub(super) const SSD_KV_INDEX_DIM: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_DIM;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const SSD_KV_INDEX_DIM: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_DIM;
const SOURCE_PAGE_TOKENS: u32 = (SSD_KV_PAGE_TOKENS * SSD_KV_INDEX_ROWS_PER_PAGE) as u32;
const MAX_COALESCE_BLOCKS: usize = 64;

/// Byte size of one 8-row index page in `dtype` (`1,024` for FP8 E4M3FN, `2,048` for BF16).
#[inline]
const fn index_page_bytes_for_dtype(dtype: MetalDtype) -> usize {
    match dtype {
        MetalDtype::Fp8E4M3 => SSD_KV_INDEX_PAGE_BYTES_FP8,
        _ => SSD_KV_INDEX_PAGE_BYTES_BF16,
    }
}

/// Write one staged 8-row index page (`staged_slice`) of `staged_index_dtype`
/// into `planes` at `(layer, dst_page)` with `target_index_dtype`, handling all
/// 4 `(BFloat16 | Fp8E4M3) -> (BFloat16 | Fp8E4M3)` pairs cleanly.
///
/// # Safety
///
/// Caller guarantees all prior GPU writes/reads touching `(layer, dst_page)` in
/// `planes` have completed and no concurrent reader/writer accesses it.
#[allow(clippy::too_many_arguments)]
unsafe fn write_staged_index_page(
    planes: &SsdKvPlanes,
    layer: usize,
    dst_page: u32,
    staged_slice: &[u8],
    staged_index_dtype: MetalDtype,
    target_index_dtype: MetalDtype,
    idx_fp8_buf: &mut [u8; SSD_KV_INDEX_PAGE_BYTES_FP8],
    idx_bf16_bits: &mut [u16; SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_INDEX_DIM],
    idx_bf16_buf: &mut [u8; SSD_KV_INDEX_PAGE_BYTES_BF16],
    ctx: &str,
) -> Result<()> {
    match (staged_index_dtype, target_index_dtype) {
        (MetalDtype::BFloat16, MetalDtype::BFloat16)
        | (MetalDtype::Fp8E4M3, MetalDtype::Fp8E4M3) => {
            // SAFETY: Preconditions forwarded directly from caller.
            unsafe { planes.write_index_page_bytes(layer, dst_page, staged_slice) }
                .map_err(Error::from_reason)
        }
        (MetalDtype::BFloat16, MetalDtype::Fp8E4M3) => {
            let idx_bf16: &[u8; SSD_KV_INDEX_PAGE_BYTES_BF16] =
                staged_slice.try_into().map_err(|_| {
                    Error::from_reason(format!("{ctx}: BF16 index page byte length mismatch"))
                })?;
            quantize_bf16_index_page_to_fp8(idx_bf16, idx_fp8_buf);
            // SAFETY: Preconditions forwarded directly from caller.
            unsafe { planes.write_index_page_bytes(layer, dst_page, idx_fp8_buf) }
                .map_err(Error::from_reason)
        }
        (MetalDtype::Fp8E4M3, MetalDtype::BFloat16) => {
            if staged_slice.len() != SSD_KV_INDEX_PAGE_BYTES_FP8 {
                return Err(Error::from_reason(format!(
                    "{ctx}: FP8 index page byte length {} != {SSD_KV_INDEX_PAGE_BYTES_FP8}",
                    staged_slice.len()
                )));
            }
            dequantize_fp8_index_bytes_to_bf16_bits(staged_slice, idx_bf16_bits);
            for (dst, &bits) in idx_bf16_buf
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(idx_bf16_bits.iter())
            {
                *dst = bits.to_le_bytes();
            }
            // SAFETY: Preconditions forwarded directly from caller.
            unsafe { planes.write_index_page_bytes(layer, dst_page, idx_bf16_buf) }
                .map_err(Error::from_reason)
        }
        (src, dst) => Err(Error::from_reason(format!(
            "{ctx}: unsupported staged->target index dtype conversion ({src:?} -> {dst:?})"
        ))),
    }
}

/// On-disk swap record size in bytes for `format`:
/// - `SsdKvFormat::Int8` (Metal): exact 4 KiB (`SSD_KV_DISK_RECORD_BYTES = 4,096` B)
///   with 16 F32 scales held in the compact resident host-RAM sidecar (`scales_sidecar`).
/// - `SsdKvFormat::Nvfp4` / `SsdKvFormat::Bf16` (CUDA): full packed `format.record_bytes()`
///   (`2,304` B / `8,192` B).
#[inline]
const fn disk_record_bytes(format: SsdKvFormat) -> usize {
    match format {
        SsdKvFormat::Int8 => SSD_KV_DISK_RECORD_BYTES,
        SsdKvFormat::Nvfp4 | SsdKvFormat::Bf16 => format.record_bytes(),
    }
}

/// Maximum dirty 4-token blocks packed into a single write-behind sub-batch
/// (`1024 * 4,096 = 4,194,304 B` = exact `4.00 MiB` for `Int8`; clamped to
/// `256..=2048` blocks, strictly `<= 16 MiB` for every format).
const MAX_WRITE_BATCH_BLOCKS: usize = 1024;

#[inline]
const fn max_write_batch_blocks(format: SsdKvFormat) -> usize {
    let n = (4 * 1024 * 1024) / disk_record_bytes(format);
    if n < 256 {
        256
    } else if n > 2048 {
        2048
    } else {
        n
    }
}

/// Maximum contiguous 4-token blocks read or written per batched scale swap I/O
/// (`4,096 * 64 B = 256 KiB` = exact `16 × 16 KiB` aligned pages).
const MAX_SCALE_IO_BLOCKS: usize = 4_096;

const _: () = {
    assert!(MAX_WRITE_BATCH_BLOCKS == max_write_batch_blocks(SsdKvFormat::Int8));
    assert!(MAX_SCALE_IO_BLOCKS > 0);
    assert!(MAX_SCALE_IO_BLOCKS.is_multiple_of(SSD_KV_SLAB_BLOCKS));
    assert!(SSD_KV_DISK_RECORD_BYTES == 4_096);
    assert!(SSD_KV_SLAB_BLOCKS * SSD_KV_SCALE_BYTES_PER_BLOCK == 16 * 1024);
    assert!((SSD_KV_SLAB_INDEX_PAGES * SSD_KV_INDEX_PAGE_BYTES_BF16).is_multiple_of(16 * 1024));
    assert!((SSD_KV_SLAB_INDEX_PAGES * SSD_KV_INDEX_PAGE_BYTES_FP8).is_multiple_of(16 * 1024));
    assert!(SSD_KV_SLAB_BLOCKS.is_multiple_of(SSD_KV_INDEX_ROWS_PER_PAGE));
    assert!(SSD_KV_SLAB_BLOCKS.is_multiple_of(4));
    assert!(SSD_KV_SLAB_TOKENS == 1024);
    assert!(
        (max_write_batch_blocks(SsdKvFormat::Int8) as u64)
            * (disk_record_bytes(SsdKvFormat::Int8) as u64)
            <= SSD_KV_WRITE_STAGING_BUDGET_BYTES
    );
    assert!(
        (max_write_batch_blocks(SsdKvFormat::Nvfp4) as u64)
            * (disk_record_bytes(SsdKvFormat::Nvfp4) as u64)
            <= SSD_KV_WRITE_STAGING_BUDGET_BYTES
    );
    assert!(
        (max_write_batch_blocks(SsdKvFormat::Bf16) as u64)
            * (disk_record_bytes(SsdKvFormat::Bf16) as u64)
            <= SSD_KV_WRITE_STAGING_BUDGET_BYTES
    );
};

/// Collision-free chained SHA-256 digest for one complete 1,024-token virtual slab.
///
/// Binds a domain tag, `prev` slab digest (`[0u8; 32]` for slab 0), `salt`,
/// `slab_tokens.len()`, and the little-endian token IDs so two sequences share
/// a slab digest iff they share the exact token prefix and cache salt.
pub fn ssd_kv_slab_hash(prev: &[u8; 32], salt: u64, slab_tokens: &[u32]) -> [u8; 32] {
    const DOMAIN: &[u8] = b"qwen4-ssd-kv-slab-v1";
    let mut hasher = Sha256::new();
    hasher.update(DOMAIN);
    hasher.update(prev);
    hasher.update(salt.to_le_bytes());
    hasher.update((slab_tokens.len() as u64).to_le_bytes());
    let mut chunk_buf = [0u8; 1024];
    for chunk in slab_tokens.chunks(256) {
        for (i, &tok) in chunk.iter().enumerate() {
            let off = i * 4;
            chunk_buf[off..off + 4].copy_from_slice(&tok.to_le_bytes());
        }
        hasher.update(&chunk_buf[..chunk.len() * 4]);
    }
    hasher.finalize().into()
}

/// Compute chained SHA-256 slab digests for every complete 1,024-token slab
/// (`0..(tokens.len() / SSD_KV_SLAB_TOKENS)`) of `tokens` under `salt`.
pub fn ssd_kv_slab_hashes_for_tokens(salt: u64, tokens: &[u32]) -> Vec<[u8; 32]> {
    let full_slabs = tokens.len() / SSD_KV_SLAB_TOKENS;
    let mut out = Vec::with_capacity(full_slabs);
    let mut prev = [0u8; 32];
    for k in 0..full_slabs {
        let start = k * SSD_KV_SLAB_TOKENS;
        let digest = ssd_kv_slab_hash(&prev, salt, &tokens[start..start + SSD_KV_SLAB_TOKENS]);
        out.push(digest);
        prev = digest;
    }
    out
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static SSD_KV_INDEX_FP8_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// RAII guard restoring the thread-local FP8 index override on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct SsdKvIndexFp8OverrideGuard(Option<bool>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for SsdKvIndexFp8OverrideGuard {
    fn drop(&mut self) {
        SSD_KV_INDEX_FP8_OVERRIDE.with(|cell| cell.set(self.0));
    }
}

/// Temporarily override `MLX_QWEN4_SSD_KV_INDEX_FP8` on the current thread for tests.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_ssd_kv_index_fp8_override(enabled: Option<bool>) -> SsdKvIndexFp8OverrideGuard {
    SsdKvIndexFp8OverrideGuard(SSD_KV_INDEX_FP8_OVERRIDE.with(|cell| cell.replace(enabled)))
}

/// Resolve the default resident index plane dtype for [`SsdKvPool`]:
/// `MetalDtype::Fp8E4M3` (`128 B/block`) on Metal unless
/// `MLX_QWEN4_SSD_KV_INDEX_FP8` is explicitly set to `0|false|no|off`.
pub fn default_ssd_kv_index_dtype() -> MetalDtype {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(enabled) = SSD_KV_INDEX_FP8_OVERRIDE.with(std::cell::Cell::get) {
        return if enabled {
            MetalDtype::Fp8E4M3
        } else {
            MetalDtype::BFloat16
        };
    }

    match std::env::var("MLX_QWEN4_SSD_KV_INDEX_FP8")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "false" | "no" | "off") => MetalDtype::BFloat16,
        _ => MetalDtype::Fp8E4M3,
    }
}

/// Resolve the default resident index plane dtype for `format`:
/// `default_ssd_kv_index_dtype()` for Metal `Int8`, and `format.index_metal_dtype()`
/// (`Fp8E4M3` for CUDA `Nvfp4`, `BFloat16` for CUDA `Bf16`) otherwise.
#[inline]
fn default_index_dtype_for_format(format: SsdKvFormat) -> MetalDtype {
    match format {
        SsdKvFormat::Int8 => default_ssd_kv_index_dtype(),
        SsdKvFormat::Nvfp4 | SsdKvFormat::Bf16 => format.index_metal_dtype(),
    }
}

/// Chunk size (in 4-token blocks) for direct CUDA layer-prefill flush transfers
/// (`flush_layer_prefill_group`, which bypasses `WriteBehind`'s 16 MiB staging
/// ring). Uses 32 MiB chunks so each layer group needs ~8x fewer D2H stream syncs.
#[cfg(not(target_os = "macos"))]
#[inline]
const fn prefill_transfer_chunk_blocks(format: SsdKvFormat) -> usize {
    let n = (32 * 1024 * 1024) / disk_record_bytes(format);
    if n < 256 { 256 } else { n }
}

/// Upload an `i32` host slice into an [`MxArray`], routing payloads `>= 16 KiB`
/// on CUDA through the persistent pinned staging ring (`sync_after_copy = true`)
/// so MLX's 16 KiB `move_to_device_memory` `encoder.synchronize()` cliff never
/// stalls the compute stream.
#[inline]
pub(super) fn from_i32_cuda_pooled(
    data: &[i32],
    shape: &[i64],
    ctx: &'static str,
) -> Result<MxArray> {
    let nbytes = std::mem::size_of_val(data);
    if crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu
        && nbytes >= 16_384
    {
        // SAFETY: `data` and `shape` are valid for the duration of this
        // synchronized call; null return falls back cleanly to `from_int32`.
        let handle = unsafe {
            mlx_sys::mlx_array_from_host_bytes_cuda_pooled(
                data.as_ptr().cast(),
                nbytes,
                shape.as_ptr(),
                shape.len(),
                DType::Int32 as i32,
                true,
            )
        };
        if !handle.is_null() {
            return MxArray::from_handle(handle, ctx);
        }
    }
    MxArray::from_int32(data, shape)
}
/// Telemetry counters for [`SsdKvPool`].
#[derive(Debug, Clone, Default)]
pub struct SsdKvStats {
    pub hot_hits: u64,
    pub inflight_hits: u64,
    pub ssd_reads: u64,
    pub ssd_read_blocks: u64,
    pub ssd_read_bytes: u64,
    pub ssd_read_micros: u64,
    pub prefill_warm_read_blocks: u64,
    pub evictions: u64,
    pub ssd_writes: u64,
    pub ssd_write_blocks: u64,
    pub ssd_write_bytes: u64,
    pub gpu_syncs: u64,
    pub prefill_sub_tiles: u64,
    pub gpu_sync_micros: u64,
    pub prep_write_syncs: u64,
    pub prep_write_sync_micros: u64,
    pub evict_pack_micros: u64,
    pub bt_build_micros: u64,
    pub async_wait_micros: u64,
    pub rollback_calls: u64,
    pub rollback_sync_micros: u64,
    pub rollback_drain_micros: u64,
    pub layer_hits: [u64; 16],
    pub layer_misses: [u64; 16],
    pub layer_prices: [f32; 16],
    /// Count of `L - 3` lookahead index-select dispatches submitted.
    pub lookahead_launches: u64,
    /// Count of `L - 3` lookahead dispatches that blended `prev_iq_rot` (`0.5 * (q_la + q_prev)`).
    pub lookahead_blends: u64,
    /// Count of QSA layers where an `L - 3` lookahead wave landed cleanly before Layer `L`.
    pub lookahead_hits: u64,
    /// Count of `paged_indexer_select_resident_only` (`score_resident`) dispatches at Layer `L`.
    pub score_resident_calls: u64,
    /// Count of full per-layer shared KV block table syncs (lazy alloc, grow,
    /// lane-set reorder/change, or `full_sync_needed`).
    pub shared_bt_full_syncs: u64,
    /// Count of zero-copy shared KV block table hits served via O(delta) patching
    /// or zero-mutation read-only reuse (no full re-sync).
    pub shared_bt_delta_hits: u64,
    /// Total individual `(lane, local_block)` `i32` entries written via O(delta) patching.
    pub shared_bt_delta_patches: u64,
    /// Count of fallback calls to dense `build_lanes_kv_block_table` because the
    /// layer's shared KV block table had an in-flight GPU read, a live `MxArray`
    /// view, or `sync_forced`.
    pub shared_bt_busy_fallbacks: u64,
    /// Count of fallback calls to dense `build_lanes_kv_block_table` because
    /// lazily allocating or growing the shared Metal table would exceed the
    /// registered unified-memory ceiling.
    pub shared_bt_budget_fallbacks: u64,
}

/// Default per-row cold SSD block read budget before adaptive cache-hit
/// pricing (`price[q]`) ramps up.
pub const SSD_KV_DEFAULT_READ_BUDGET_PER_ROW: usize = 16;

/// Default upper clamp for per-layer adaptive cache-hit bonus (`price[q]`).
pub const SSD_KV_DEFAULT_CACHE_BONUS_MAX_PRICE: f32 = 2.0;

/// Per-pool configuration for per-layer adaptive cache-hit bonus (`price[q]`).
///
/// Controlled by:
/// - `MLX_QWEN4_SSD_KV_CACHE_BONUS`: default on (`1|true|yes|on|auto`);
///   set `0|false|no|off` to disable.
/// - `MLX_QWEN4_SSD_KV_READ_BUDGET`: cold blocks read per row before `price[q]`
///   ramps up (default `16`; explicit `0` disables adaptive pricing).
/// - `MLX_QWEN4_SSD_KV_CACHE_BONUS_MAX`: finite upper clamp on `price[q]`
///   (default `2.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsdKvCacheBonusConfig {
    pub enabled: bool,
    pub read_budget_per_row: usize,
    pub max_price: f32,
}

impl Default for SsdKvCacheBonusConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            read_budget_per_row: SSD_KV_DEFAULT_READ_BUDGET_PER_ROW,
            max_price: SSD_KV_DEFAULT_CACHE_BONUS_MAX_PRICE,
        }
    }
}

impl SsdKvCacheBonusConfig {
    /// Parse cache-bonus configuration from explicit optional string values
    /// (shared by [`Self::from_env`] and deterministic unit tests).
    pub fn parse(bonus_env: Option<&str>, budget_env: Option<&str>, max_env: Option<&str>) -> Self {
        let mut enabled = match bonus_env.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") | Some("1" | "true" | "yes" | "on") => true,
            Some("0" | "false" | "no" | "off") => false,
            Some(other) => {
                eprintln!(
                    "Qwen4Exp: unknown MLX_QWEN4_SSD_KV_CACHE_BONUS='{other}'; defaulting to on"
                );
                true
            }
        };

        let read_budget_per_row = match budget_env.map(str::trim).filter(|s| !s.is_empty()) {
            None => SSD_KV_DEFAULT_READ_BUDGET_PER_ROW,
            Some(raw) => match raw.parse::<usize>() {
                Ok(0) => {
                    enabled = false;
                    0
                }
                Ok(v) => v,
                Err(_) => {
                    eprintln!(
                        "Qwen4Exp: invalid MLX_QWEN4_SSD_KV_READ_BUDGET='{raw}'; defaulting to {SSD_KV_DEFAULT_READ_BUDGET_PER_ROW}"
                    );
                    SSD_KV_DEFAULT_READ_BUDGET_PER_ROW
                }
            },
        };

        let max_price = match max_env.map(str::trim).filter(|s| !s.is_empty()) {
            None => SSD_KV_DEFAULT_CACHE_BONUS_MAX_PRICE,
            Some(raw) => match raw.parse::<f32>() {
                Ok(v) if v.is_finite() && v > 0.0 => v,
                _ => {
                    eprintln!(
                        "Qwen4Exp: invalid MLX_QWEN4_SSD_KV_CACHE_BONUS_MAX='{raw}'; defaulting to {SSD_KV_DEFAULT_CACHE_BONUS_MAX_PRICE}"
                    );
                    SSD_KV_DEFAULT_CACHE_BONUS_MAX_PRICE
                }
            },
        };

        Self {
            enabled,
            read_budget_per_row,
            max_price,
        }
    }

    pub fn from_env() -> Self {
        let bonus = std::env::var("MLX_QWEN4_SSD_KV_CACHE_BONUS").ok();
        let budget = std::env::var("MLX_QWEN4_SSD_KV_READ_BUDGET").ok();
        let max_p = std::env::var("MLX_QWEN4_SSD_KV_CACHE_BONUS_MAX").ok();
        Self::parse(bonus.as_deref(), budget.as_deref(), max_p.as_deref())
    }

    /// True when adaptive cache-hit pricing is active (`enabled`, positive
    /// `read_budget_per_row`, and finite positive `max_price`).
    #[inline]
    pub fn is_active(&self) -> bool {
        self.enabled
            && self.read_budget_per_row > 0
            && self.max_price.is_finite()
            && self.max_price > 0.0
    }
}

// ============================================================================
// SwapFile
// ============================================================================

#[cfg(any(test, feature = "test-hooks"))]
type TestBarrier = (Arc<(Mutex<bool>, Condvar)>, Arc<(Mutex<bool>, Condvar)>);

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static SWAP_FREE_SPACE_OVERRIDE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    static HYDRATION_BARRIER: std::cell::RefCell<Option<TestBarrier>> = const { std::cell::RefCell::new(None) };
    static FAIL_HYDRATE_WARM_READ_ONCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CANCEL_AFTER_LAYER_PREFILL_WARM_EXIT_ONCE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// RAII guard restoring the thread-local swap volume free-space override on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct SwapFreeSpaceOverrideGuard(Option<u64>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for SwapFreeSpaceOverrideGuard {
    fn drop(&mut self) {
        SWAP_FREE_SPACE_OVERRIDE.with(|cell| cell.set(self.0));
    }
}

/// Temporarily override the free-space check in `SwapFile::create` on the
/// current thread for deterministic tests without filling a real volume.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_swap_free_space_override(available_bytes: Option<u64>) -> SwapFreeSpaceOverrideGuard {
    SwapFreeSpaceOverrideGuard(SWAP_FREE_SPACE_OVERRIDE.with(|cell| cell.replace(available_bytes)))
}

/// RAII guard restoring the thread-local migration hydration barrier on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct HydrationBarrierGuard(Option<TestBarrier>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for HydrationBarrierGuard {
    fn drop(&mut self) {
        HYDRATION_BARRIER.with(|cell| {
            *cell.borrow_mut() = self.0.take();
        });
    }
}

/// Temporarily install a deterministic barrier inside
/// [`SsdKvPool::hydrate_from_staging`] on the current thread. When hydration
/// starts, it sets `entered` to `true` (notifying its condvar) and blocks until
/// `release` becomes `true`.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_hydration_barrier_for_test(
    entered: Arc<(Mutex<bool>, Condvar)>,
    release: Arc<(Mutex<bool>, Condvar)>,
) -> HydrationBarrierGuard {
    let prev = HYDRATION_BARRIER.with(|cell| cell.borrow_mut().replace((entered, release)));
    HydrationBarrierGuard(prev)
}

/// RAII guard restoring the one-shot warm-read failure hook in
/// [`SsdKvPool::hydrate_from_staging`] on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct HydrateWarmReadFailGuard(bool);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for HydrateWarmReadFailGuard {
    fn drop(&mut self) {
        FAIL_HYDRATE_WARM_READ_ONCE.with(|cell| cell.set(self.0));
    }
}

/// Inject a one-shot warm-read failure during Step 4 of
/// [`SsdKvPool::hydrate_from_staging`] on the current thread.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_fail_hydrate_warm_read_for_test() -> HydrateWarmReadFailGuard {
    HydrateWarmReadFailGuard(FAIL_HYDRATE_WARM_READ_ONCE.with(|cell| cell.replace(true)))
}

/// RAII guard restoring the one-shot post-warm-exit cancellation hook in
/// [`SsdKvPool::exit_layer_prefill_and_warm`] on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct CancelAfterLayerPrefillWarmExitGuard(bool);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for CancelAfterLayerPrefillWarmExitGuard {
    fn drop(&mut self) {
        CANCEL_AFTER_LAYER_PREFILL_WARM_EXIT_ONCE.with(|cell| cell.set(self.0));
    }
}

/// Flip the caller's `cancelled` flag to `true` immediately after
/// [`SsdKvPool::exit_layer_prefill_and_warm`] clears `self.layer_prefill` and
/// succeeds, deterministically exercising late post-warm-exit cancellation.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_cancel_after_layer_prefill_warm_exit_for_test() -> CancelAfterLayerPrefillWarmExitGuard
{
    CancelAfterLayerPrefillWarmExitGuard(
        CANCEL_AFTER_LAYER_PREFILL_WARM_EXIT_ONCE.with(|cell| cell.replace(true)),
    )
}

pub(super) fn swap_temp_dir() -> PathBuf {
    std::env::var("MLX_QWEN4_SSD_KV_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}

pub(super) fn query_swap_available_bytes(
    #[cfg(any(unix, windows))] file: &File,
    #[cfg(all(not(unix), not(windows)))] _file: &File,
) -> Option<u64> {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(avail) = SWAP_FREE_SPACE_OVERRIDE.with(std::cell::Cell::get) {
        return Some(avail);
    }

    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `libc::statvfs` is a POD C struct safe to zero-initialize,
        // and `file.as_raw_fd()` is a live open file descriptor.
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstatvfs(file.as_raw_fd(), &mut st) };
        if rc == 0 {
            let block_size = if st.f_frsize != 0 {
                st.f_frsize as u64
            } else {
                st.f_bsize as u64
            };
            return Some((st.f_bavail as u64).saturating_mul(block_size));
        }
        None
    }

    #[cfg(windows)]
    {
        use std::ffi::{OsStr, OsString};
        use std::os::windows::ffi::{OsStrExt, OsStringExt};
        use std::os::windows::io::AsRawHandle;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetDiskFreeSpaceExW(
                lpDirectoryName: *const u16,
                lpFreeBytesAvailableToCaller: *mut u64,
                lpTotalNumberOfBytes: *mut u64,
                lpTotalNumberOfFreeBytes: *mut u64,
            ) -> i32;
            fn GetFinalPathNameByHandleW(
                hFile: *mut std::ffi::c_void,
                lpszFilePath: *mut u16,
                cchFilePath: u32,
                dwFlags: u32,
            ) -> u32;
        }

        // Resolve the volume/parent directory directly from the open handle so
        // this works for any `&File`, falling back to `swap_temp_dir()`.
        let dir_path = (|| -> Option<PathBuf> {
            let handle = file.as_raw_handle();
            let mut buf = vec![0u16; 1024];
            // SAFETY: `handle` is a live Win32 file handle and `buf` is writable for `buf.len()`.
            let len =
                unsafe { GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), buf.len() as u32, 0) };
            let final_len = if len == 0 {
                return None;
            } else if (len as usize) >= buf.len() {
                buf.resize((len as usize) + 1, 0);
                // SAFETY: `buf` has been resized to hold `len + 1` UTF-16 code units.
                let len2 = unsafe {
                    GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), buf.len() as u32, 0)
                };
                if len2 == 0 || (len2 as usize) >= buf.len() {
                    return None;
                }
                len2 as usize
            } else {
                len as usize
            };
            let path = PathBuf::from(OsString::from_wide(&buf[..final_len]));
            path.parent().map(PathBuf::from)
        })()
        .unwrap_or_else(swap_temp_dir);

        let wide: Vec<u16> = OsStr::new(&dir_path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_bytes_avail: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_free_bytes: u64 = 0;
        // SAFETY: `wide` is null-terminated UTF-16 and all out-pointers are valid `u64`s.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_bytes_avail,
                &mut total_bytes,
                &mut total_free_bytes,
            )
        };
        if ok != 0 {
            return Some(free_bytes_avail);
        }
        None
    }

    #[cfg(all(not(unix), not(windows)))]
    {
        None
    }
}

/// 16 KiB alignment required for true `F_NOCACHE` direct I/O on Apple Silicon.
#[cfg(target_os = "macos")]
const SWAP_IO_ALIGN: usize = 16 * 1024;

/// Number of striped page locks serializing partial-page 16 KiB edge RMWs in
/// `SwapFile::write_all_at` against concurrent `ReadPool` reads on sibling
/// 4,160-byte blocks sharing the same 16 KiB page.
#[cfg(target_os = "macos")]
const SWAP_PAGE_LOCK_STRIPES: usize = 64;

/// Reusable 16 KiB-aligned scratch buffer for `F_NOCACHE` swap I/O.
struct AlignedSwapBuf {
    #[cfg(target_os = "macos")]
    alloc: Option<(std::ptr::NonNull<u8>, std::alloc::Layout)>,
    #[cfg(not(target_os = "macos"))]
    buf: Vec<u8>,
}

#[cfg(target_os = "macos")]
// SAFETY: `AlignedSwapBuf` owns a uniquely allocated heap buffer with no
// interior mutability or thread-local state.
unsafe impl Send for AlignedSwapBuf {}

impl AlignedSwapBuf {
    fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self { alloc: None }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self { buf: Vec::new() }
        }
    }

    #[cfg(target_os = "macos")]
    fn ensure_aligned_len(&mut self, needed: usize) -> io::Result<&mut [u8]> {
        let aligned = needed.max(SWAP_IO_ALIGN).next_multiple_of(SWAP_IO_ALIGN);
        let cap = self.alloc.map_or(0, |(_, layout)| layout.size());
        let ptr = if aligned > cap {
            let new_layout = std::alloc::Layout::from_size_align(aligned, SWAP_IO_ALIGN)
                .map_err(|e| io::Error::other(format!("AlignedSwapBuf layout: {e}")))?;
            let raw = unsafe { std::alloc::alloc_zeroed(new_layout) };
            let new_ptr = std::ptr::NonNull::new(raw)
                .ok_or_else(|| io::Error::other("AlignedSwapBuf allocation failed"))?;
            if let Some((old_ptr, old_layout)) = self.alloc.replace((new_ptr, new_layout)) {
                unsafe {
                    std::alloc::dealloc(old_ptr.as_ptr(), old_layout);
                }
            }
            new_ptr
        } else {
            let Some((ptr, _)) = self.alloc else {
                return Err(io::Error::other("AlignedSwapBuf unallocated"));
            };
            ptr
        };
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), aligned) })
    }

    #[cfg(not(target_os = "macos"))]
    fn ensure_len(&mut self, needed: usize) -> &mut [u8] {
        if self.buf.len() < needed {
            self.buf.resize(needed, 0);
        }
        &mut self.buf[..needed]
    }
}

#[cfg(target_os = "macos")]
impl Drop for AlignedSwapBuf {
    fn drop(&mut self) {
        if let Some((ptr, layout)) = self.alloc.take() {
            unsafe {
                std::alloc::dealloc(ptr.as_ptr(), layout);
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn pread_up_to_aligned(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut total = 0usize;
    while total < dst.len() {
        match file.read_at(&mut dst[total..], offset + total as u64) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

#[cfg(target_os = "macos")]
fn pwrite_all_aligned(file: &File, offset: u64, src: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut total = 0usize;
    while total < src.len() {
        match file.write_at(&src[total..], offset + total as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "SwapFile pwrite returned 0 bytes",
                ));
            }
            Ok(n) => total += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
static NEXT_SWAP_FILE_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(windows)]
fn windows_read_exact_at(file: &File, offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut cur_off = offset;
    while !buf.is_empty() {
        match file.seek_read(buf, cur_off) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("SwapFile short seek_read at offset {cur_off}"),
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                cur_off = cur_off.saturating_add(n as u64);
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn windows_write_all_at(file: &File, offset: u64, mut buf: &[u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut cur_off = offset;
    while !buf.is_empty() {
        match file.seek_write(buf, cur_off) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "SwapFile seek_write returned 0 bytes",
                ));
            }
            Ok(n) => {
                buf = &buf[n..];
                cur_off = cur_off.saturating_add(n as u64);
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

struct SwapFile {
    #[cfg(unix)]
    file: File,
    #[cfg(windows)]
    id: u64,
    #[cfg(windows)]
    file: Option<File>,
    #[cfg(all(not(unix), not(windows)))]
    file: Mutex<File>,
    #[cfg(not(unix))]
    #[cfg_attr(all(windows, not(any(test, feature = "test-hooks"))), allow(dead_code))]
    path: PathBuf,
    #[cfg(target_os = "macos")]
    page_locks: Box<[RwLock<()>; SWAP_PAGE_LOCK_STRIPES]>,
    #[cfg(all(target_os = "macos", any(test, feature = "test-hooks")))]
    rmw_pread_count: AtomicU64,
    #[cfg(any(test, feature = "test-hooks"))]
    scale_read_ops: AtomicU64,
    #[cfg(any(test, feature = "test-hooks"))]
    scale_write_ops: AtomicU64,
    format: SsdKvFormat,
    staged_index_dtype: MetalDtype,
    max_logical_blocks: u32,
    num_idx_pages: u32,
    index_area_base: u64,
    scales_area_base: u64,
    required_bytes: u64,
}

impl SwapFile {
    fn create(
        num_layers: usize,
        max_logical_blocks: u32,
        num_idx_pages: u32,
        format: SsdKvFormat,
        staged_index_dtype: MetalDtype,
    ) -> Result<Self> {
        if num_layers == 0 || max_logical_blocks == 0 || num_idx_pages == 0 {
            return Err(Error::from_reason(format!(
                "SwapFile::create: invalid geometry (layers={num_layers}, max_blocks={max_logical_blocks}, idx_pages={num_idx_pages})"
            )));
        }
        let rec_bytes = disk_record_bytes(format) as u64;
        let idx_page_bytes = index_page_bytes_for_dtype(staged_index_dtype) as u64;
        let kv_area_bytes = (num_layers as u64)
            .checked_mul(u64::from(max_logical_blocks))
            .and_then(|blocks| blocks.checked_mul(rec_bytes))
            .ok_or_else(|| {
                Error::from_reason("SwapFile::create: KV area byte size overflows u64")
            })?;
        // Align the index staging base to 16 KiB so KV records and index pages
        // never share a 16 KiB page during `F_NOCACHE` aligned I/O.
        let index_area_base = kv_area_bytes
            .checked_next_multiple_of(16 * 1024)
            .ok_or_else(|| {
                Error::from_reason("SwapFile::create: aligned index area base overflows u64")
            })?;
        let idx_area_bytes = (num_layers as u64)
            .checked_mul(u64::from(num_idx_pages))
            .and_then(|pages| pages.checked_mul(idx_page_bytes))
            .ok_or_else(|| {
                Error::from_reason("SwapFile::create: index staging area byte size overflows u64")
            })?;
        let scales_area_base = index_area_base
            .checked_add(idx_area_bytes)
            .and_then(|v| v.checked_next_multiple_of(16 * 1024))
            .ok_or_else(|| {
                Error::from_reason("SwapFile::create: aligned scales area base overflows u64")
            })?;
        let scales_area_bytes = if format == SsdKvFormat::Int8 {
            (num_layers as u64)
                .checked_mul(u64::from(max_logical_blocks))
                .and_then(|blocks| blocks.checked_mul(SSD_KV_SCALE_BYTES_PER_BLOCK as u64))
                .ok_or_else(|| {
                    Error::from_reason(
                        "SwapFile::create: scales staging area byte size overflows u64",
                    )
                })?
        } else {
            0
        };
        let required_bytes = scales_area_base
            .checked_add(scales_area_bytes)
            .ok_or_else(|| {
                Error::from_reason("SwapFile::create: total swap offset overflows u64")
            })?;

        let dir = swap_temp_dir();

        std::fs::create_dir_all(&dir).map_err(|e| {
            Error::from_reason(format!(
                "SwapFile::create: failed to ensure swap directory {}: {e}",
                dir.display()
            ))
        })?;

        let path = dir.join(format!(
            "mlx-qwen4-ssd-kv-{}-{}.swap",
            std::process::id(),
            Uuid::new_v4()
        ));
        #[cfg(target_os = "windows")]
        let file =
            mlx_paged_attn::win_security::create_private_delete_on_close_file(&path, true, true)
                .map_err(|e| {
                    Error::from_reason(format!(
                        "SwapFile::create: failed to create private sparse swap file {}: {e}",
                        path.display()
                    ))
                })?;
        #[cfg(not(target_os = "windows"))]
        let file = {
            let mut open_opts = OpenOptions::new();
            open_opts.read(true).write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                // Restrict swap file permissions to the current user so prompt-derived
                // KV records cannot be opened by other local accounts in shared temp dirs.
                open_opts.mode(0o600);
            }
            open_opts.open(&path).map_err(|e| {
                Error::from_reason(format!(
                    "SwapFile::create: failed to create swap file {}: {e}",
                    path.display()
                ))
            })?
        };

        #[cfg(unix)]
        {
            // Unlink immediately while holding the open descriptor so no named
            // file remains on disk and the OS reclaims space even on crash/SIGKILL.
            std::fs::remove_file(&path).map_err(|e| {
                Error::from_reason(format!(
                    "SwapFile::create: failed to unlink swap file {}: {e}",
                    path.display()
                ))
            })?;
        }

        if let Some(avail) = query_swap_available_bytes(&file)
            && avail < required_bytes
        {
            drop(file);
            #[cfg(not(unix))]
            let _ = std::fs::remove_file(&path);
            return Err(Error::from_reason(format!(
                "SwapFile::create: insufficient free disk space in {} ({:.1} MiB available < {:.1} MiB required for SSD KV swap)",
                dir.display(),
                avail as f64 / (1024.0 * 1024.0),
                required_bytes as f64 / (1024.0 * 1024.0),
            )));
        }

        #[cfg(target_os = "macos")]
        {
            use std::os::unix::io::AsRawFd;
            // Bypass macOS UBC (`F_NOCACHE = 1`) and suppress 128 KiB kernel
            // speculative sequential readahead (`F_RDAHEAD = 0`) on random
            // 4,096-byte swap I/O (best-effort). Paired with 16 KiB-aligned
            // bounce-buffered `pread`/`pwrite` below so XNU keeps direct I/O.
            unsafe {
                let fd = file.as_raw_fd();
                let _ = libc::fcntl(fd, libc::F_NOCACHE, 1);
                let _ = libc::fcntl(fd, libc::F_RDAHEAD, 0);
            }
        }

        #[cfg(target_os = "macos")]
        let page_locks: Box<[RwLock<()>; SWAP_PAGE_LOCK_STRIPES]> =
            Box::new(std::array::from_fn(|_| RwLock::new(())));

        Ok(Self {
            #[cfg(unix)]
            file,
            #[cfg(windows)]
            id: NEXT_SWAP_FILE_ID.fetch_add(1, Ordering::Relaxed),
            #[cfg(windows)]
            file: Some(file),
            #[cfg(all(not(unix), not(windows)))]
            file: Mutex::new(file),
            #[cfg(not(unix))]
            path,
            #[cfg(target_os = "macos")]
            page_locks,
            #[cfg(all(target_os = "macos", any(test, feature = "test-hooks")))]
            rmw_pread_count: AtomicU64::new(0),
            #[cfg(any(test, feature = "test-hooks"))]
            scale_read_ops: AtomicU64::new(0),
            #[cfg(any(test, feature = "test-hooks"))]
            scale_write_ops: AtomicU64::new(0),
            format,
            staged_index_dtype,
            max_logical_blocks,
            num_idx_pages,
            index_area_base,
            scales_area_base,
            required_bytes,
        })
    }

    #[inline]
    fn record_bytes(&self) -> usize {
        disk_record_bytes(self.format)
    }

    #[inline]
    fn index_page_bytes(&self) -> usize {
        index_page_bytes_for_dtype(self.staged_index_dtype)
    }

    #[inline]
    fn kv_offset(&self, layer: usize, block: u32) -> u64 {
        ((layer as u64) * u64::from(self.max_logical_blocks) + u64::from(block))
            * (self.record_bytes() as u64)
    }

    #[inline]
    fn index_staging_offset(&self, layer: usize, page_idx: u32) -> u64 {
        self.index_area_base
            + ((layer as u64) * u64::from(self.num_idx_pages) + u64::from(page_idx))
                * (self.index_page_bytes() as u64)
    }

    #[inline]
    fn scales_staging_offset(&self, layer: usize, block: u32) -> u64 {
        self.scales_area_base
            + ((layer as u64) * u64::from(self.max_logical_blocks) + u64::from(block))
                * (SSD_KV_SCALE_BYTES_PER_BLOCK as u64)
    }

    /// Read `count` contiguous 4-token blocks' exact F32 scales (`count * 16`
    /// floats) for `layer` starting at `start_block` in `<= 256 KiB` aligned
    /// chunks (`<= 4,096` blocks = `16 × 16 KiB` pages), reusing `scratch`.
    fn read_scales_batch(
        &self,
        layer: usize,
        start_block: u32,
        count: usize,
        dst_f32: &mut [f32],
        scratch: &mut AlignedSwapBuf,
    ) -> io::Result<()> {
        if count == 0 {
            return Ok(());
        }
        let expected_f32 = count
            .checked_mul(SSD_KV_SCALE_COUNT_PER_SLOT)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "scale count overflow"))?;
        if dst_f32.len() < expected_f32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "SwapFile::read_scales_batch: dst_f32 len {} < expected {expected_f32}",
                    dst_f32.len()
                ),
            ));
        }
        let end_block = u64::from(start_block)
            .checked_add(count as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "scale block overflow"))?;
        if end_block > u64::from(self.max_logical_blocks) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "SwapFile::read_scales_batch: block range {start_block}..{end_block} > max_logical_blocks {}",
                    self.max_logical_blocks
                ),
            ));
        }

        let mut done = 0usize;
        while done < count {
            let chunk_blocks = (count - done).min(MAX_SCALE_IO_BLOCKS);
            let off = self.scales_staging_offset(layer, start_block + done as u32);
            let byte_len = chunk_blocks * SSD_KV_SCALE_BYTES_PER_BLOCK;
            #[cfg(any(test, feature = "test-hooks"))]
            self.scale_read_ops.fetch_add(1, Ordering::Relaxed);
            let raw = self.read_exact_at_aligned(off, byte_len, scratch)?;
            let dst_base = done * SSD_KV_SCALE_COUNT_PER_SLOT;
            let dst_count = chunk_blocks * SSD_KV_SCALE_COUNT_PER_SLOT;
            for (dst, &bytes) in dst_f32[dst_base..dst_base + dst_count]
                .iter_mut()
                .zip(raw.as_chunks::<4>().0)
            {
                *dst = f32::from_le_bytes(bytes);
            }
            done += chunk_blocks;
        }
        Ok(())
    }

    /// Write `count` contiguous 4-token blocks' packed little-endian F32 scale
    /// bytes (`count * 64` bytes) for `layer` starting at `start_block` in
    /// `<= 256 KiB` aligned chunks, reusing `scratch`.
    fn write_scales_batch(
        &self,
        layer: usize,
        start_block: u32,
        count: usize,
        src_bytes: &[u8],
        scratch: &mut AlignedSwapBuf,
    ) -> io::Result<()> {
        if count == 0 {
            return Ok(());
        }
        let expected_bytes = count
            .checked_mul(SSD_KV_SCALE_BYTES_PER_BLOCK)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "scale byte len overflow")
            })?;
        if src_bytes.len() != expected_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "SwapFile::write_scales_batch: src_bytes len {} != expected {expected_bytes}",
                    src_bytes.len()
                ),
            ));
        }
        let end_block = u64::from(start_block)
            .checked_add(count as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "scale block overflow"))?;
        if end_block > u64::from(self.max_logical_blocks) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "SwapFile::write_scales_batch: block range {start_block}..{end_block} > max_logical_blocks {}",
                    self.max_logical_blocks
                ),
            ));
        }

        let mut done = 0usize;
        while done < count {
            let chunk_blocks = (count - done).min(MAX_SCALE_IO_BLOCKS);
            let off = self.scales_staging_offset(layer, start_block + done as u32);
            let byte_off = done * SSD_KV_SCALE_BYTES_PER_BLOCK;
            let byte_len = chunk_blocks * SSD_KV_SCALE_BYTES_PER_BLOCK;
            #[cfg(any(test, feature = "test-hooks"))]
            self.scale_write_ops.fetch_add(1, Ordering::Relaxed);
            self.write_all_at_with_buf(off, &src_bytes[byte_off..byte_off + byte_len], scratch)?;
            done += chunk_blocks;
        }
        Ok(())
    }

    #[cfg(windows)]
    fn open_read_handle(&self) -> io::Result<File> {
        use std::os::windows::io::{AsRawHandle, FromRawHandle};
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_GENERIC_READ, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, ReOpenFile,
        };
        let primary = self
            .file
            .as_ref()
            .ok_or_else(|| io::Error::other("SwapFile handle already closed"))?;
        // Re-open an independent read-only handle directly from the live kernel
        // file object (no filesystem pathname re-resolution, immune to ancestor
        // renames/TOCTOU). Include `FILE_SHARE_WRITE` because the primary handle
        // holds `GENERIC_WRITE`.
        // SAFETY: `primary.as_raw_handle()` is a valid open file handle for the
        // duration of this call.
        let raw = unsafe {
            ReOpenFile(
                primary.as_raw_handle() as _,
                FILE_GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                0,
            )
        };
        if raw.is_null() || raw == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `raw` is a fresh owned Win32 file handle returned by `ReOpenFile`.
        Ok(unsafe { File::from_raw_handle(raw as _) })
    }

    /// Read `len` bytes at `offset` into `scratch` and return the exact slice.
    /// On macOS, performs 16 KiB-aligned `F_NOCACHE` `pread` under ascending
    /// striped page read locks so sibling-block RMWs on edge pages never race.
    #[cfg(target_os = "macos")]
    fn read_exact_at_aligned<'a>(
        &self,
        offset: u64,
        len: usize,
        scratch: &'a mut AlignedSwapBuf,
    ) -> io::Result<&'a [u8]> {
        if len == 0 {
            return Ok(&[]);
        }
        let align_mask = (SWAP_IO_ALIGN as u64) - 1;
        let aligned_start = offset & !align_mask;
        let head = (offset - aligned_start) as usize;
        let needed = head
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "SwapFile read overflow"))?;
        let aligned_len = needed.next_multiple_of(SWAP_IO_ALIGN);
        let first_page = aligned_start >> 14;
        let last_page = (aligned_start + aligned_len as u64 - 1) >> 14;

        let mut stripes = [false; SWAP_PAGE_LOCK_STRIPES];
        for p in first_page..=last_page {
            stripes[(p as usize) & (SWAP_PAGE_LOCK_STRIPES - 1)] = true;
            if (p - first_page) as usize >= SWAP_PAGE_LOCK_STRIPES {
                break;
            }
        }
        let mut guards = Vec::with_capacity(4);
        for (idx, &need) in stripes.iter().enumerate() {
            if need {
                guards.push(
                    self.page_locks[idx]
                        .read()
                        .unwrap_or_else(|e| e.into_inner()),
                );
            }
        }

        let buf = scratch.ensure_aligned_len(aligned_len)?;
        let got = pread_up_to_aligned(&self.file, aligned_start, &mut buf[..aligned_len])?;
        drop(guards);
        if got < needed {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "SwapFile short pread at offset {offset} (aligned {aligned_start}): got {got} < {needed}"
                ),
            ));
        }
        Ok(&buf[head..head + len])
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    fn read_exact_at_aligned<'a>(
        &self,
        offset: u64,
        len: usize,
        scratch: &'a mut AlignedSwapBuf,
    ) -> io::Result<&'a [u8]> {
        use std::os::unix::fs::FileExt;
        let dst = scratch.ensure_len(len);
        self.file.read_exact_at(dst, offset)?;
        Ok(dst)
    }

    #[cfg(not(unix))]
    fn read_exact_at_aligned<'a>(
        &self,
        offset: u64,
        len: usize,
        scratch: &'a mut AlignedSwapBuf,
    ) -> io::Result<&'a [u8]> {
        let dst = scratch.ensure_len(len);
        self.read_exact_at(offset, dst)?;
        Ok(dst)
    }

    #[cfg(target_os = "macos")]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let mut scratch = AlignedSwapBuf::new();
        let slice = self.read_exact_at_aligned(offset, buf.len(), &mut scratch)?;
        buf.copy_from_slice(slice);
        Ok(())
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.read_exact_at(buf, offset)
    }

    /// Write `buf` at `offset` using `scratch` as a 16 KiB-aligned bounce buffer
    /// on macOS. Partial head/tail 16 KiB edge pages perform aligned RMW under
    /// ascending striped page write locks (sparse holes zero-filled).
    #[cfg(target_os = "macos")]
    fn write_all_at_with_buf(
        &self,
        offset: u64,
        buf: &[u8],
        scratch: &mut AlignedSwapBuf,
    ) -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let align_u64 = SWAP_IO_ALIGN as u64;
        let align_mask = align_u64 - 1;
        let aligned_start = offset & !align_mask;
        let end = offset.checked_add(buf.len() as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "SwapFile write overflow")
        })?;
        let aligned_end = end.checked_next_multiple_of(align_u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "SwapFile align overflow")
        })?;
        let aligned_len = (aligned_end - aligned_start) as usize;
        let head = (offset - aligned_start) as usize;

        let has_head_rmw = offset > aligned_start;
        let has_tail_rmw = end < aligned_end;
        let head_page = aligned_start >> 14;
        let tail_page = (aligned_end - align_u64) >> 14;

        // Acquire write locks ONLY on partial edge pages (at most 2 stripes),
        // strictly in ascending stripe order to preclude deadlocks.
        let mut s0: Option<usize> = None;
        let mut s1: Option<usize> = None;
        if has_head_rmw {
            s0 = Some((head_page as usize) & (SWAP_PAGE_LOCK_STRIPES - 1));
        }
        if has_tail_rmw {
            let ts = (tail_page as usize) & (SWAP_PAGE_LOCK_STRIPES - 1);
            match s0 {
                None => s0 = Some(ts),
                Some(hs) if hs == ts => {}
                Some(hs) if ts < hs => {
                    s1 = Some(hs);
                    s0 = Some(ts);
                }
                Some(_) => s1 = Some(ts),
            }
        }
        let _g0 = s0.map(|i| {
            self.page_locks[i]
                .write()
                .unwrap_or_else(|e| e.into_inner())
        });
        let _g1 = s1.map(|i| {
            self.page_locks[i]
                .write()
                .unwrap_or_else(|e| e.into_inner())
        });

        let aligned_buf = &mut scratch.ensure_aligned_len(aligned_len)?[..aligned_len];
        if has_head_rmw {
            #[cfg(any(test, feature = "test-hooks"))]
            self.rmw_pread_count.fetch_add(1, Ordering::Relaxed);
            let got =
                pread_up_to_aligned(&self.file, aligned_start, &mut aligned_buf[..SWAP_IO_ALIGN])?;
            if got < SWAP_IO_ALIGN {
                aligned_buf[got..SWAP_IO_ALIGN].fill(0);
            }
        }
        if has_tail_rmw && (tail_page != head_page || !has_head_rmw) {
            #[cfg(any(test, feature = "test-hooks"))]
            self.rmw_pread_count.fetch_add(1, Ordering::Relaxed);
            let tail_off = aligned_end - align_u64;
            let tail_slice = &mut aligned_buf[aligned_len - SWAP_IO_ALIGN..aligned_len];
            let got = pread_up_to_aligned(&self.file, tail_off, tail_slice)?;
            if got < SWAP_IO_ALIGN {
                tail_slice[got..SWAP_IO_ALIGN].fill(0);
            }
        }
        aligned_buf[head..head + buf.len()].copy_from_slice(buf);
        pwrite_all_aligned(&self.file, aligned_start, aligned_buf)
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    fn write_all_at_with_buf(
        &self,
        offset: u64,
        buf: &[u8],
        _scratch: &mut AlignedSwapBuf,
    ) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.write_all_at(buf, offset)
    }

    #[cfg(not(unix))]
    fn write_all_at_with_buf(
        &self,
        offset: u64,
        buf: &[u8],
        _scratch: &mut AlignedSwapBuf,
    ) -> io::Result<()> {
        self.write_all_at(offset, buf)
    }

    #[cfg(windows)]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let file = self
            .file
            .as_ref()
            .ok_or_else(|| io::Error::other("SwapFile handle already closed"))?;
        windows_read_exact_at(file, offset, buf)
    }

    #[cfg(windows)]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
        let file = self
            .file
            .as_ref()
            .ok_or_else(|| io::Error::other("SwapFile handle already closed"))?;
        windows_write_all_at(file, offset, buf)
    }

    #[cfg(all(not(unix), not(windows)))]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)
    }

    #[cfg(all(not(unix), not(windows)))]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(buf)
    }
}

#[cfg(not(unix))]
impl Drop for SwapFile {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            // `SwapFile::create` opens with `FILE_FLAG_DELETE_ON_CLOSE`, so
            // closing the handle deletes the exact kernel file object without
            // re-resolving `self.path` in the filesystem namespace.
            let _ = self.file.take();
        }
        #[cfg(not(windows))]
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// ============================================================================
// WriteBehind (single FIFO async writer thread with RAM staging lookup)
// ============================================================================

struct WriteRun {
    start_block: u32,
    count: u32,
    data_offset: usize,
}

struct WriteBatch {
    layer: u32,
    generation: u64,
    reserved_bytes: u64,
    data: Arc<Vec<u8>>,
    runs: Vec<WriteRun>,
    blocks: Vec<u32>,
}

struct StagedWriteBatch {
    layer: u32,
    data: Vec<u8>,
    runs: Vec<WriteRun>,
    blocks: Vec<u32>,
}

#[cfg(any(test, feature = "test-hooks"))]
type WriterShutdownBarrier = TestBarrier;

struct WriteBehindState {
    queue: VecDeque<WriteBatch>,
    in_flight: HashMap<(u32, u32), (u64, Arc<Vec<u8>>, usize)>,
    /// Total staging bytes currently accounted for across BOTH active producer
    /// [`StagingLease`] reservations AND queued/active [`WriteBatch`] buffers.
    reserved_bytes: u64,
    /// Bytes owned by the batch currently being written by `writer_loop`.
    active_batch_bytes: u64,
    active_writing: bool,
    /// Layer and global blocks of the single batch currently being written by `writer_loop`.
    active_layer: u32,
    active_blocks: Vec<u32>,
    next_gen: u64,
    io_error: Option<String>,
    shutdown: bool,
    #[cfg(feature = "test-hooks")]
    paused: bool,
    #[cfg(feature = "test-hooks")]
    peak_reserved_bytes: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    shutdown_barrier: Option<WriterShutdownBarrier>,
    #[cfg(any(test, feature = "test-hooks"))]
    drain_hook: Option<Box<dyn FnOnce() + Send>>,
}

struct WriteBehindShared {
    swap_file: Arc<SwapFile>,
    state: Mutex<WriteBehindState>,
    cv_work: Condvar,
    cv_space: Condvar,
}

/// RAII staging reservation acquired BEFORE allocating/packing a write-behind
/// buffer. Dropping without handing it to [`WriteBehind::submit_with_lease`]
/// releases the reserved bytes and wakes waiting producers.
struct StagingLease {
    shared: Arc<WriteBehindShared>,
    bytes: u64,
}

impl StagingLease {
    fn take(&mut self) -> u64 {
        let bytes = self.bytes;
        self.bytes = 0;
        bytes
    }
}

impl Drop for StagingLease {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.reserved_bytes = state.reserved_bytes.saturating_sub(self.bytes);
            self.bytes = 0;
            self.shared.cv_space.notify_all();
        }
    }
}

struct WriterPanicGuard<'a> {
    shared: &'a WriteBehindShared,
}

impl Drop for WriterPanicGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.io_error.is_none() {
                state.io_error = Some("qwen4-ssd-kv-writer thread panicked".to_string());
            }
            while let Some(dropped) = state.queue.pop_front() {
                let dropped_bytes = dropped.reserved_bytes;
                remove_batch_in_flight_entries(&mut state, &dropped);
                drop(dropped);
                state.reserved_bytes = state.reserved_bytes.saturating_sub(dropped_bytes);
            }
            let active_bytes = state.active_batch_bytes;
            state.active_batch_bytes = 0;
            state.reserved_bytes = state.reserved_bytes.saturating_sub(active_bytes);
            state.active_writing = false;
            state.active_blocks.clear();
            state.in_flight.clear();
            self.shared.cv_space.notify_all();
        }
    }
}

struct WriteBehind {
    shared: Arc<WriteBehindShared>,
    handle: Option<JoinHandle<()>>,
}

impl WriteBehind {
    fn new(swap_file: Arc<SwapFile>) -> Result<Self> {
        let shared = Arc::new(WriteBehindShared {
            swap_file,
            state: Mutex::new(WriteBehindState {
                queue: VecDeque::new(),
                in_flight: HashMap::new(),
                reserved_bytes: 0,
                active_batch_bytes: 0,
                active_writing: false,
                active_layer: 0,
                active_blocks: Vec::new(),
                next_gen: 1,
                io_error: None,
                shutdown: false,
                #[cfg(feature = "test-hooks")]
                paused: false,
                #[cfg(feature = "test-hooks")]
                peak_reserved_bytes: 0,
                #[cfg(any(test, feature = "test-hooks"))]
                shutdown_barrier: None,
                #[cfg(any(test, feature = "test-hooks"))]
                drain_hook: None,
            }),
            cv_work: Condvar::new(),
            cv_space: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("qwen4-ssd-kv-writer".to_string())
            .spawn(move || writer_loop(worker_shared))
            .map_err(|e| {
                Error::from_reason(format!(
                    "WriteBehind::new: failed to spawn qwen4-ssd-kv-writer thread: {e}"
                ))
            })?;
        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    /// Reserve `bytes` of staging budget BEFORE allocating/packing a write
    /// batch. Rejects any single request `> SSD_KV_WRITE_STAGING_BUDGET_BYTES`
    /// and blocks on `cv_space` until `reserved_bytes + bytes <= budget`.
    fn reserve_staging(&self, bytes: u64) -> Result<StagingLease> {
        if bytes > SSD_KV_WRITE_STAGING_BUDGET_BYTES {
            return Err(Error::from_reason(format!(
                "WriteBehind::reserve_staging: requested {bytes} bytes exceeds staging budget {SSD_KV_WRITE_STAGING_BUDGET_BYTES}"
            )));
        }

        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.io_error.is_none()
            && !state.shutdown
            && state.reserved_bytes.saturating_add(bytes) > SSD_KV_WRITE_STAGING_BUDGET_BYTES
        {
            state = self
                .shared
                .cv_space
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }

        if let Some(err) = &state.io_error {
            return Err(Error::from_reason(format!(
                "SsdKvPool async write-behind failed: {err}"
            )));
        }
        if state.shutdown {
            return Err(Error::from_reason(
                "SsdKvPool async write-behind is shut down".to_string(),
            ));
        }

        state.reserved_bytes = state.reserved_bytes.saturating_add(bytes);
        #[cfg(feature = "test-hooks")]
        {
            state.peak_reserved_bytes = state.peak_reserved_bytes.max(state.reserved_bytes);
        }
        Ok(StagingLease {
            shared: Arc::clone(&self.shared),
            bytes,
        })
    }

    /// Non-blocking check for whether at least `min_bytes` of staging budget
    /// are currently free, while still propagating sticky I/O errors or
    /// shutdown state.
    fn has_staging_headroom(&self, min_bytes: u64) -> Result<bool> {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.io_error {
            return Err(Error::from_reason(format!(
                "SsdKvPool async write-behind failed: {err}"
            )));
        }
        if state.shutdown {
            return Err(Error::from_reason(
                "SsdKvPool async write-behind is shut down".to_string(),
            ));
        }
        Ok(state.reserved_bytes.saturating_add(min_bytes) <= SSD_KV_WRITE_STAGING_BUDGET_BYTES)
    }

    /// Non-blocking variant of [`Self::reserve_staging`]: returns `Ok(None)`
    /// immediately if `reserved_bytes + bytes > SSD_KV_WRITE_STAGING_BUDGET_BYTES`
    /// instead of waiting on `cv_space`, while still propagating sticky I/O
    /// errors, shutdown state, or oversized single requests.
    fn try_reserve_staging(&self, bytes: u64) -> Result<Option<StagingLease>> {
        if bytes > SSD_KV_WRITE_STAGING_BUDGET_BYTES {
            return Err(Error::from_reason(format!(
                "WriteBehind::try_reserve_staging: requested {bytes} bytes exceeds staging budget {SSD_KV_WRITE_STAGING_BUDGET_BYTES}"
            )));
        }

        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.io_error {
            return Err(Error::from_reason(format!(
                "SsdKvPool async write-behind failed: {err}"
            )));
        }
        if state.shutdown {
            return Err(Error::from_reason(
                "SsdKvPool async write-behind is shut down".to_string(),
            ));
        }
        if state.reserved_bytes.saturating_add(bytes) > SSD_KV_WRITE_STAGING_BUDGET_BYTES {
            return Ok(None);
        }

        state.reserved_bytes = state.reserved_bytes.saturating_add(bytes);
        #[cfg(feature = "test-hooks")]
        {
            state.peak_reserved_bytes = state.peak_reserved_bytes.max(state.reserved_bytes);
        }
        Ok(Some(StagingLease {
            shared: Arc::clone(&self.shared),
            bytes,
        }))
    }

    /// Transfer `lease`'s byte accounting into a queued [`WriteBatch`]. On any
    /// error, `batch.data` is dropped before `lease` releases its reservation.
    fn submit_with_lease(&self, mut lease: StagingLease, batch: StagedWriteBatch) -> Result<()> {
        if !Arc::ptr_eq(&self.shared, &lease.shared) {
            return Err(Error::from_reason(
                "WriteBehind::submit_with_lease: lease belongs to a different WriteBehind instance"
                    .to_string(),
            ));
        }
        let batch_bytes = batch.data.len() as u64;
        if batch_bytes != lease.bytes {
            return Err(Error::from_reason(format!(
                "WriteBehind::submit_with_lease: data length {batch_bytes} != leased bytes {}",
                lease.bytes
            )));
        }
        if batch.blocks.is_empty() {
            return Ok(());
        }

        let StagedWriteBatch {
            layer,
            data,
            runs,
            blocks,
        } = batch;
        let data = Arc::new(data);

        // Scope `state` lock strictly inside this block so that on error `state`
        // is unlocked and `data` is dropped BEFORE `lease`'s `Drop` re-acquires
        // the mutex to release `lease.bytes`.
        let err_msg = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(err) = &state.io_error {
                Some(format!("SsdKvPool async write-behind failed: {err}"))
            } else if state.shutdown {
                Some("SsdKvPool async write-behind is shut down".to_string())
            } else {
                let reserved_bytes = lease.take();
                let generation = state.next_gen;
                state.next_gen = state.next_gen.wrapping_add(1).max(1);

                let rec_bytes = self.shared.swap_file.record_bytes();
                for (i, &block) in blocks.iter().enumerate() {
                    let byte_off = i * rec_bytes;
                    state
                        .in_flight
                        .insert((layer, block), (generation, Arc::clone(&data), byte_off));
                }
                state.queue.push_back(WriteBatch {
                    layer,
                    generation,
                    reserved_bytes,
                    data,
                    runs,
                    blocks,
                });
                self.shared.cv_work.notify_one();
                None
            }
        };

        if let Some(msg) = err_msg {
            return Err(Error::from_reason(msg));
        }
        Ok(())
    }

    fn lookup_in_flight(&self, layer: usize, block: u32, dst: &mut [u8]) -> Result<bool> {
        let rec_bytes = self.shared.swap_file.record_bytes();
        if dst.len() != rec_bytes {
            return Err(Error::from_reason(format!(
                "SsdKvPool in-flight staging buffer length {} != expected {rec_bytes}",
                dst.len()
            )));
        }
        let hit = {
            let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(err) = &state.io_error {
                return Err(Error::from_reason(format!(
                    "SsdKvPool async write-behind failed: {err}"
                )));
            }
            state
                .in_flight
                .get(&(layer as u32, block))
                .map(|(_, data, off)| (Arc::clone(data), *off))
        };
        let Some((data, off)) = hit else {
            return Ok(false);
        };
        let end = off.saturating_add(rec_bytes);
        let Some(src) = data.get(off..end) else {
            return Err(Error::from_reason(format!(
                "SsdKvPool in-flight staging slice out of bounds ({off}..{end}, len={})",
                data.len()
            )));
        };
        dst.copy_from_slice(src);
        Ok(true)
    }

    fn drain(&self) -> Result<()> {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while (!state.queue.is_empty() || state.active_writing) && !state.shutdown {
            state = self
                .shared
                .cv_space
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        if let Some(err) = &state.io_error {
            return Err(Error::from_reason(format!(
                "SsdKvPool async write-behind failed: {err}"
            )));
        }
        if state.shutdown {
            return Err(Error::from_reason(
                "SsdKvPool async write-behind is shut down".to_string(),
            ));
        }
        #[cfg(any(test, feature = "test-hooks"))]
        let drain_hook = state.drain_hook.take();
        drop(state);
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(hook) = drain_hook {
            hook();
        }
        Ok(())
    }

    fn check_health(&self) -> Result<()> {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.io_error {
            return Err(Error::from_reason(format!(
                "SsdKvPool async write-behind failed: {err}"
            )));
        }
        if state.shutdown {
            return Err(Error::from_reason(
                "SsdKvPool async write-behind is shut down".to_string(),
            ));
        }
        Ok(())
    }

    /// Poison the pool with a sticky error (e.g. after a failed CUDA device
    /// clear) so `check_health` / future resets force pool teardown & recreation.
    fn mark_unusable(&self, msg: String) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.io_error.get_or_insert(msg);
        self.shared.cv_space.notify_all();
        self.shared.cv_work.notify_all();
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn inject_error_for_test(&self, msg: &str) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.io_error = Some(msg.to_string());
        self.shared.cv_space.notify_all();
        self.shared.cv_work.notify_all();
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn set_shutdown_barrier_for_test(&self, barrier: WriterShutdownBarrier) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.shutdown_barrier = Some(barrier);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn set_drain_hook_for_test(&self, hook: Box<dyn FnOnce() + Send>) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.drain_hook = Some(hook);
    }

    /// Signal the background writer thread to stop and join it. Idempotent:
    /// repeated calls (including `Drop`) are an immediate no-op.
    fn shutdown(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            #[cfg(feature = "test-hooks")]
            {
                state.paused = false;
            }
            self.shared.cv_work.notify_all();
            self.shared.cv_space.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    /// Scoped write-behind invalidation for a set of half-open global block
    /// ranges `(start_global, end_global)` (optionally restricted to one layer).
    ///
    /// Surgically removes ONLY matching blocks from `in_flight` and queued
    /// `WriteBatch`es — preserving sibling sequences' dirty blocks even inside
    /// mixed cross-sequence eviction batches — and waits ONLY if the single
    /// currently-executing active `pwrite` batch overlaps `ranges` so a freed
    /// slab can never race with a stale write after reallocation.
    fn invalidate_global_ranges(
        &self,
        layer_opt: Option<usize>,
        ranges: &[(u32, u32)],
    ) -> Result<()> {
        if ranges.is_empty() {
            return self.check_health();
        }
        let matches = |layer: u32, block: u32| -> bool {
            layer_opt.is_none_or(|l| l as u32 == layer)
                && ranges.iter().any(|&(lo, hi)| block >= lo && block < hi)
        };

        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.io_error {
            return Err(Error::from_reason(format!(
                "SsdKvPool async write-behind failed: {err}"
            )));
        }
        if state.shutdown {
            return Err(Error::from_reason(
                "SsdKvPool async write-behind is shut down".to_string(),
            ));
        }

        // 1. Scrub matching `(layer, global_block)` entries from RAM lookup map.
        state.in_flight.retain(|&(l, b), _| !matches(l, b));

        // 2. Surgically excise matching blocks from queued (not-yet-active) batches
        //    so sibling sequences' dirty blocks survive intact and empty batches
        //    release their staging reservation immediately.
        let rec_bytes = self.shared.swap_file.record_bytes();
        let mut freed_bytes = 0u64;
        let mut dropped_batches: Vec<WriteBatch> = Vec::new();
        let old_len = state.queue.len();
        for _ in 0..old_len {
            let Some(mut batch) = state.queue.pop_front() else {
                break;
            };
            let layer = batch.layer;
            if layer_opt.is_some_and(|l| l as u32 != layer)
                || !batch.blocks.iter().any(|&b| matches(layer, b))
            {
                state.queue.push_back(batch);
                continue;
            }
            let mut new_runs: Vec<WriteRun> = Vec::with_capacity(batch.runs.len());
            let mut new_blocks: Vec<u32> = Vec::with_capacity(batch.blocks.len());
            for run in &batch.runs {
                for i in 0..run.count {
                    let b = run.start_block.saturating_add(i);
                    if matches(layer, b) {
                        continue;
                    }
                    let off = run.data_offset.saturating_add((i as usize) * rec_bytes);
                    new_blocks.push(b);
                    let extend = new_runs.last().is_some_and(|r| {
                        r.start_block.saturating_add(r.count) == b
                            && r.data_offset.saturating_add((r.count as usize) * rec_bytes) == off
                    });
                    if extend {
                        if let Some(last) = new_runs.last_mut() {
                            last.count = last.count.saturating_add(1);
                        }
                    } else {
                        new_runs.push(WriteRun {
                            start_block: b,
                            count: 1,
                            data_offset: off,
                        });
                    }
                }
            }
            if new_blocks.is_empty() {
                freed_bytes = freed_bytes.saturating_add(batch.reserved_bytes);
                dropped_batches.push(batch);
            } else {
                batch.runs = new_runs;
                batch.blocks = new_blocks;
                state.queue.push_back(batch);
            }
        }
        // Drop excised batches BEFORE releasing `reserved_bytes` and waking producers.
        drop(dropped_batches);
        if freed_bytes > 0 {
            state.reserved_bytes = state.reserved_bytes.saturating_sub(freed_bytes);
            self.shared.cv_space.notify_all();
        }

        // 3. Wait ONLY if the single active `pwrite` currently in `writer_loop`
        //    touches a block in `ranges` (never stalls on sibling queued batches).
        while state.active_writing
            && !state.shutdown
            && state.io_error.is_none()
            && state
                .active_blocks
                .iter()
                .any(|&b| matches(state.active_layer, b))
        {
            state = self
                .shared
                .cv_space
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        if let Some(err) = &state.io_error {
            return Err(Error::from_reason(format!(
                "SsdKvPool async write-behind failed: {err}"
            )));
        }
        if state.shutdown {
            return Err(Error::from_reason(
                "SsdKvPool async write-behind is shut down".to_string(),
            ));
        }
        Ok(())
    }

    #[allow(dead_code)]
    fn invalidate_global_blocks(
        &self,
        layer_opt: Option<usize>,
        global_blocks: &[u32],
    ) -> Result<()> {
        if global_blocks.is_empty() {
            return self.check_health();
        }
        let mut sorted = global_blocks.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for b in sorted {
            if let Some(last) = ranges.last_mut()
                && last.1 == b
            {
                last.1 = b.saturating_add(1);
            } else {
                ranges.push((b, b.saturating_add(1)));
            }
        }
        self.invalidate_global_ranges(layer_opt, &ranges)
    }

    #[cfg(feature = "test-hooks")]
    fn set_paused(&self, paused: bool) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.paused = paused;
        if !paused {
            self.shared.cv_work.notify_all();
        }
    }

    #[cfg(feature = "test-hooks")]
    fn reserved_bytes(&self) -> u64 {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reserved_bytes
    }

    #[cfg(feature = "test-hooks")]
    fn peak_reserved_bytes(&self) -> u64 {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peak_reserved_bytes
    }
}

impl Drop for WriteBehind {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn writer_loop(shared: Arc<WriteBehindShared>) {
    crate::utils::host::set_current_thread_qos_user_initiated();
    let _panic_guard = WriterPanicGuard { shared: &shared };
    let mut write_scratch = AlignedSwapBuf::new();
    loop {
        let batch = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.shutdown {
                    #[cfg(any(test, feature = "test-hooks"))]
                    let shutdown_barrier = state.shutdown_barrier.take();
                    drop(state);
                    #[cfg(any(test, feature = "test-hooks"))]
                    if let Some((entered, release)) = shutdown_barrier {
                        {
                            let (mu, cv) = &*entered;
                            let mut reached = mu.lock().unwrap_or_else(|e| e.into_inner());
                            *reached = true;
                            cv.notify_all();
                        }
                        {
                            let (mu, cv) = &*release;
                            let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                            while !*go {
                                go = cv.wait(go).unwrap_or_else(|e| e.into_inner());
                            }
                        }
                    }
                    return;
                }
                if state.io_error.is_some() {
                    // Drop any remaining queued batches so waiting submitters/drainers unblock.
                    while let Some(dropped) = state.queue.pop_front() {
                        let dropped_bytes = dropped.reserved_bytes;
                        remove_batch_in_flight_entries(&mut state, &dropped);
                        drop(dropped);
                        state.reserved_bytes = state.reserved_bytes.saturating_sub(dropped_bytes);
                    }
                    shared.cv_space.notify_all();
                    state = shared
                        .cv_work
                        .wait(state)
                        .unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                #[cfg(feature = "test-hooks")]
                if state.paused {
                    state = shared
                        .cv_work
                        .wait(state)
                        .unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                if let Some(batch) = state.queue.pop_front() {
                    state.active_writing = true;
                    state.active_batch_bytes = batch.reserved_bytes;
                    state.active_layer = batch.layer;
                    state.active_blocks = batch.blocks.clone();
                    break batch;
                }
                state = shared
                    .cv_work
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };

        let rec_bytes = shared.swap_file.record_bytes();
        let mut write_err: Option<String> = None;
        for run in &batch.runs {
            let byte_len = (run.count as usize).saturating_mul(rec_bytes);
            let end = run.data_offset.saturating_add(byte_len);
            let Some(slice) = batch.data.get(run.data_offset..end) else {
                write_err = Some(format!(
                    "write run out of bounds ({}..{}, len={})",
                    run.data_offset,
                    end,
                    batch.data.len()
                ));
                break;
            };
            let offset = shared
                .swap_file
                .kv_offset(batch.layer as usize, run.start_block);
            if let Err(err) =
                shared
                    .swap_file
                    .write_all_at_with_buf(offset, slice, &mut write_scratch)
            {
                write_err = Some(format!(
                    "pwrite failed (layer={}, block={}, count={}): {err}",
                    batch.layer, run.start_block, run.count
                ));
                break;
            }
        }

        let batch_bytes = batch.reserved_bytes;
        let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        remove_batch_in_flight_entries(&mut state, &batch);
        // Drop `batch` (releasing its `Arc<Vec<u8>>`) BEFORE releasing its
        // `reserved_bytes` and waking waiting producers so live staging memory
        // never exceeds `SSD_KV_WRITE_STAGING_BUDGET_BYTES`.
        drop(batch);
        state.reserved_bytes = state.reserved_bytes.saturating_sub(batch_bytes);
        state.active_batch_bytes = 0;
        state.active_blocks.clear();
        if let Some(err) = write_err
            && state.io_error.is_none()
        {
            state.io_error = Some(err);
        }
        state.active_writing = false;
        shared.cv_space.notify_all();
    }
}

fn remove_batch_in_flight_entries(state: &mut WriteBehindState, batch: &WriteBatch) {
    for &block in &batch.blocks {
        let key = (batch.layer, block);
        if state
            .in_flight
            .get(&key)
            .is_some_and(|entry| entry.0 == batch.generation)
        {
            state.in_flight.remove(&key);
        }
    }
}

// ============================================================================
// ReadPool (persistent parallel pread workers into disjoint SsdKvPlanes slots)
// ============================================================================

struct ReadRun {
    layer: usize,
    start_block: u32,
    slots: Vec<u32>,
    #[cfg(target_os = "macos")]
    scales: Vec<[f32; SSD_KV_SCALE_COUNT_PER_SLOT]>,
}

/// Lightweight atomic completion state shared between [`ReadJob`] and
/// [`PendingSsdPrefetchWave`] with ZERO references to `SsdKvPlanes`,
/// `SwapFile`, or `ReadJob`.
struct WaveCompletion {
    aborted: AtomicBool,
    layer_remaining: Box<[AtomicUsize]>,
}

struct ReadJob {
    swap_file: Arc<SwapFile>,
    #[cfg(target_os = "macos")]
    planes: Arc<SsdKvPlanes>,
    runs: Vec<ReadRun>,
    /// On non-macOS (CUDA), background `ReadPool` workers perform pure parallel
    /// SSD reads into these per-run host buffers (zero CUDA calls on worker
    /// threads!). The main thread then uploads all completed runs for a layer
    /// in one batched `SsdKvPlanes::write_kv_slots_batch` call.
    #[cfg(not(target_os = "macos"))]
    run_buffers: Vec<Mutex<Vec<u8>>>,
    /// Exclusive end index in `runs` for each layer `0..num_layers` (non-decreasing
    /// because `runs` are ordered ascending by `layer`).
    layer_run_ends: Vec<usize>,
    /// Shared per-layer remaining counts + abort flag readable lock-free by
    /// [`PendingSsdPrefetchWave::is_layer_io_done`] without pinning `ReadJob`.
    completion: Arc<WaveCompletion>,
    /// Elapsed microseconds from `started` to the completion of the last run in each layer.
    layer_elapsed_us: Vec<AtomicU64>,
    /// High-water mark of elapsed microseconds already recorded into
    /// `SsdKvStats::ssd_read_micros` for this wave so summing across layers
    /// reports the true non-overlapping wall-clock NVMe wave duration
    /// (`max(layer_elapsed_us)`) instead of summing cumulative per-layer times.
    wave_recorded_us: AtomicU64,
    layer_done_mu: Mutex<()>,
    layer_done_cv: Condvar,
    next_run: AtomicUsize,
    remaining_runs: AtomicUsize,
    started: Instant,
    done: AtomicBool,
    error: Mutex<Option<String>>,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

impl ReadJob {
    fn new(
        swap_file: &Arc<SwapFile>,
        #[cfg(target_os = "macos")] planes: &Arc<SsdKvPlanes>,
        #[cfg(not(target_os = "macos"))] _planes: &Arc<SsdKvPlanes>,
        runs: Vec<ReadRun>,
        layer_run_ends: Vec<usize>,
        layer_counts: Vec<usize>,
    ) -> Arc<Self> {
        let num_runs = runs.len();
        let num_layers = layer_counts.len();
        let layer_remaining: Box<[AtomicUsize]> =
            layer_counts.into_iter().map(AtomicUsize::new).collect();
        let completion = Arc::new(WaveCompletion {
            aborted: AtomicBool::new(false),
            layer_remaining,
        });
        let layer_elapsed_us = (0..num_layers).map(|_| AtomicU64::new(0)).collect();
        #[cfg(not(target_os = "macos"))]
        let run_buffers = (0..num_runs).map(|_| Mutex::new(Vec::new())).collect();
        Arc::new(Self {
            swap_file: Arc::clone(swap_file),
            #[cfg(target_os = "macos")]
            planes: Arc::clone(planes),
            runs,
            #[cfg(not(target_os = "macos"))]
            run_buffers,
            layer_run_ends,
            completion,
            layer_elapsed_us,
            wave_recorded_us: AtomicU64::new(0),
            layer_done_mu: Mutex::new(()),
            layer_done_cv: Condvar::new(),
            next_run: AtomicUsize::new(0),
            remaining_runs: AtomicUsize::new(num_runs),
            started: Instant::now(),
            done: AtomicBool::new(false),
            error: Mutex::new(None),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
        })
    }

    fn new_single_layer(
        swap_file: &Arc<SwapFile>,
        planes: &Arc<SsdKvPlanes>,
        layer: usize,
        runs: Vec<ReadRun>,
    ) -> Arc<Self> {
        let num_runs = runs.len();
        let num_layers = layer + 1;
        let mut layer_run_ends = vec![0usize; num_layers];
        layer_run_ends[layer] = num_runs;
        let mut layer_counts = vec![0usize; num_layers];
        layer_counts[layer] = num_runs;
        Self::new(swap_file, planes, runs, layer_run_ends, layer_counts)
    }

    /// Upload all completed host-buffered SSD runs for `layer` into `planes`
    /// together with sorted, non-overlapping `bt_runs` and `res_runs` delta
    /// patches in ONE batched `write_kv_slots_and_patch_meta(..., false)` call
    /// on the main thread (without stalling MLX's default GPU compute stream).
    ///
    /// # Safety
    ///
    /// Caller must have already observed `layer_remaining[layer] == 0` with
    /// `Ordering::Acquire` and ensured all prior GPU streams touching `layer`'s
    /// planes have synchronized and that `layer`'s target slots/meta planes
    /// are disjoint from any concurrent work on MLX's default GPU compute stream.
    #[cfg(not(target_os = "macos"))]
    unsafe fn upload_layer_to_planes_with_meta(
        &self,
        planes: &SsdKvPlanes,
        layer: usize,
        bt_runs: &[(u32, &[i32])],
        res_runs: &[(u32, &[u32])],
    ) -> Result<()> {
        let run_end = self.layer_run_ends.get(layer).copied().unwrap_or(0);
        let run_start = if layer == 0 {
            0
        } else {
            self.layer_run_ends.get(layer - 1).copied().unwrap_or(0)
        };
        if run_start >= run_end {
            if bt_runs.is_empty() && res_runs.is_empty() {
                return Ok(());
            }
            // SAFETY: Preconditions forwarded from caller.
            return unsafe {
                planes.write_kv_slots_and_patch_meta(layer, &[], &[], bt_runs, res_runs, false)
            }
            .map_err(Error::from_reason);
        }
        if run_end - run_start == 1 {
            let run = &self.runs[run_start];
            let buf = std::mem::take(
                &mut *self.run_buffers[run_start]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            // SAFETY: Preconditions forwarded from caller.
            return unsafe {
                planes.write_kv_slots_and_patch_meta(
                    layer, &run.slots, &buf, bt_runs, res_runs, false,
                )
            }
            .map_err(Error::from_reason);
        }
        let rec_bytes = self.swap_file.record_bytes();
        let total_slots: usize = self.runs[run_start..run_end]
            .iter()
            .map(|r| r.slots.len())
            .sum();
        let mut slots = Vec::with_capacity(total_slots);
        let mut bytes = Vec::with_capacity(total_slots * rec_bytes);
        for idx in run_start..run_end {
            slots.extend_from_slice(&self.runs[idx].slots);
            let buf = std::mem::take(
                &mut *self.run_buffers[idx]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            bytes.extend_from_slice(&buf);
        }
        // SAFETY: Preconditions forwarded from caller.
        unsafe {
            planes.write_kv_slots_and_patch_meta(layer, &slots, &bytes, bt_runs, res_runs, false)
        }
        .map_err(Error::from_reason)
    }

    #[cfg(not(target_os = "macos"))]
    unsafe fn upload_layer_to_planes(&self, planes: &SsdKvPlanes, layer: usize) -> Result<()> {
        // SAFETY: Preconditions forwarded directly to `upload_layer_to_planes_with_meta`.
        unsafe { self.upload_layer_to_planes_with_meta(planes, layer, &[], &[]) }
    }

    fn signal_abort(&self) {
        let _layer_lock = self.layer_done_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.completion.aborted.store(true, Ordering::Release);
        self.layer_done_cv.notify_all();
    }

    fn record_error(&self, err: String) {
        {
            let mut slot = self.error.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(err);
            }
        }
        self.signal_abort();
    }
}

struct RunGuard<'a> {
    job: &'a ReadJob,
    layer: usize,
}

impl Drop for RunGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.job
                .record_error("qwen4-ssd-kv-reader worker panicked".to_string());
        }
        let elapsed = self.job.started.elapsed().as_micros() as u64;
        if let Some(slot) = self.job.layer_elapsed_us.get(self.layer) {
            slot.fetch_max(elapsed, Ordering::Relaxed);
        }
        if let Some(rem) = self.job.completion.layer_remaining.get(self.layer)
            && rem.fetch_sub(1, Ordering::AcqRel) == 1
        {
            let _lock = self
                .job
                .layer_done_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.job.layer_done_cv.notify_all();
        }
        if self.job.remaining_runs.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _lock = self.job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.job.done.store(true, Ordering::Release);
            self.job.done_cv.notify_all();
        }
    }
}

struct ReadPoolState {
    shutdown: bool,
    job_id: u64,
    active_job: Option<Arc<ReadJob>>,
    busy_workers: usize,
    max_active_workers: usize,
    claimed_workers: usize,
}

struct ReadPoolShared {
    state: Mutex<ReadPoolState>,
    cv_work: Condvar,
    cv_idle: Condvar,
}

/// Drops a worker's `Arc<ReadJob>` (and therefore its `Arc<SsdKvPlanes>`)
/// BEFORE decrementing `busy_workers` and notifying `cv_idle`, even on panic,
/// so no completed parallel read can retain Metal planes past `wait_idle()`.
struct WorkerJobGuard<'a> {
    shared: &'a ReadPoolShared,
    job: Option<Arc<ReadJob>>,
}

impl Drop for WorkerJobGuard<'_> {
    fn drop(&mut self) {
        drop(self.job.take());
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.busy_workers = state.busy_workers.saturating_sub(1);
        if state.busy_workers == 0 {
            self.shared.cv_idle.notify_all();
        }
    }
}

/// Per-thread reader state: 16 KiB-aligned scratch buffer on macOS (`F_NOCACHE`),
/// or a lazily opened independent read-only `File` handle on Windows for lock-free
/// parallel NVMe queue depth across `ReadPool` threads.
struct WorkerReader {
    #[cfg(target_os = "macos")]
    scratch: AlignedSwapBuf,
    #[cfg(windows)]
    cached_handle: Option<(u64, File)>,
}

impl WorkerReader {
    fn new() -> Self {
        Self {
            #[cfg(target_os = "macos")]
            scratch: AlignedSwapBuf::new(),
            #[cfg(windows)]
            cached_handle: None,
        }
    }

    #[cfg(windows)]
    fn clear_handle(&mut self) {
        self.cached_handle = None;
    }

    #[cfg(windows)]
    fn read_exact_at(
        &mut self,
        swap_file: &SwapFile,
        offset: u64,
        dst: &mut [u8],
    ) -> io::Result<()> {
        let id = swap_file.id;
        let file = match &self.cached_handle {
            Some((hid, file)) if *hid == id => file,
            _ => {
                let file = swap_file.open_read_handle()?;
                &self.cached_handle.insert((id, file)).1
            }
        };
        windows_read_exact_at(file, offset, dst)
    }
}

struct ReadPool {
    shared: Arc<ReadPoolShared>,
    workers: Vec<JoinHandle<()>>,
    inline_reader: WorkerReader,
}

impl ReadPool {
    fn new() -> Result<Self> {
        let num_workers = thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(2, 16);
        let shared = Arc::new(ReadPoolShared {
            state: Mutex::new(ReadPoolState {
                shutdown: false,
                job_id: 0,
                active_job: None,
                busy_workers: 0,
                max_active_workers: 0,
                claimed_workers: 0,
            }),
            cv_work: Condvar::new(),
            cv_idle: Condvar::new(),
        });

        // Build `Self` first so a partial thread-spawn error shuts down and joins
        // any already-started workers via `Drop`.
        let mut pool = Self {
            shared: Arc::clone(&shared),
            workers: Vec::with_capacity(num_workers),
            inline_reader: WorkerReader::new(),
        };
        for idx in 0..num_workers {
            let worker_shared = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("qwen4-ssd-kv-reader-{idx}"))
                .spawn(move || reader_worker_loop(worker_shared))
                .map_err(|e| {
                    Error::from_reason(format!(
                        "ReadPool::new: failed to spawn qwen4-ssd-kv-reader-{idx}: {e}"
                    ))
                })?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    #[inline]
    fn target_workers(&self, num_runs: usize) -> usize {
        let max_workers = self.workers.len().max(1);
        (num_runs / 2).clamp(1, max_workers)
    }

    /// Dispatch a multi-layer priority read wave (`runs` sorted ascending by
    /// `layer`) onto background `ReadPool` workers with a single targeted wakeup
    /// pass. Does NOT block the calling thread.
    fn start_async_wave(
        &mut self,
        swap_file: &Arc<SwapFile>,
        planes: &Arc<SsdKvPlanes>,
        runs: Vec<ReadRun>,
        layer_run_ends: Vec<usize>,
        layer_counts: Vec<usize>,
    ) -> Option<Arc<ReadJob>> {
        if runs.is_empty() {
            return None;
        }
        let num_runs = runs.len();
        let target_workers = self.target_workers(num_runs);
        let job = ReadJob::new(swap_file, planes, runs, layer_run_ends, layer_counts);
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.job_id = state.job_id.wrapping_add(1);
            state.active_job = Some(Arc::clone(&job));
            state.max_active_workers = target_workers;
            state.claimed_workers = 0;
            for _ in 0..target_workers {
                self.shared.cv_work.notify_one();
            }
        }
        Some(job)
    }

    /// Wait ONLY for `layer`'s runs in an in-flight wave `job` to finish
    /// (helping inline only on runs `<= layer`), without stalling on later
    /// layers or waiting for `busy_workers == 0`. Returns `layer`'s NVMe wall
    /// time in microseconds from `job.started` to `layer`'s last run completion.
    fn wait_for_wave_layer(&mut self, job: &Arc<ReadJob>, layer: usize) -> Result<u64> {
        let Some(rem) = job.completion.layer_remaining.get(layer) else {
            return Ok(0);
        };
        // Lock-free fast path when background workers already finished `layer`.
        if rem.load(Ordering::Acquire) == 0 {
            if job.completion.aborted.load(Ordering::Acquire)
                && let Some(err) = job.error.lock().unwrap_or_else(|e| e.into_inner()).clone()
            {
                return Err(Error::from_reason(err));
            }
            let elapsed_us = job
                .layer_elapsed_us
                .get(layer)
                .map_or(0, |a| a.load(Ordering::Relaxed));
            return Ok(elapsed_us);
        }

        let limit = job.layer_run_ends.get(layer).copied().unwrap_or(0);
        // Help finish (or fast-drain on abort) only unclaimed runs at index `< limit`
        // so the main thread never delays encoding `layer` by executing later layers.
        while rem.load(Ordering::Acquire) > 0 {
            if !execute_one_run_below(job, limit, &mut self.inline_reader) {
                break;
            }
        }

        // Wait until every active worker executing a run for `layer` has exited
        // `read_single_run` (even on error/abort) before returning so releasing
        // `layer`'s slots on error can never race with a worker writing `planes`.
        if rem.load(Ordering::Acquire) > 0 {
            let mut guard = job.layer_done_mu.lock().unwrap_or_else(|e| e.into_inner());
            while rem.load(Ordering::Acquire) > 0 {
                guard = job
                    .layer_done_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }

        if job.completion.aborted.load(Ordering::Acquire) {
            let err = job
                .error
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_else(|| "SsdKvPool async read wave aborted".to_string());
            return Err(Error::from_reason(err));
        }

        let elapsed_us = job
            .layer_elapsed_us
            .get(layer)
            .map_or(0, |a| a.load(Ordering::Relaxed));
        Ok(elapsed_us)
    }

    /// Close an in-flight wave (or single-layer) `ReadJob`, waiting ONCE for
    /// all workers to exit and drop their `Arc<ReadJob>` (`busy_workers == 0`).
    fn finish_wave(&mut self, job: Arc<ReadJob>, abort: bool) -> Result<()> {
        if abort {
            job.signal_abort();
        } else if !job.done.load(Ordering::Acquire) {
            execute_read_job(&job, &mut self.inline_reader);
            if !job.done.load(Ordering::Acquire) {
                let mut guard = job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                while !job.done.load(Ordering::Acquire) {
                    guard = job.done_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if state
                .active_job
                .as_ref()
                .is_some_and(|active| Arc::ptr_eq(active, &job))
            {
                state.active_job = None;
                state.max_active_workers = 0;
            }
            while state.busy_workers > 0 {
                state = self
                    .shared
                    .cv_idle
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        let err = if abort {
            None
        } else {
            job.error.lock().unwrap_or_else(|e| e.into_inner()).take()
        };
        drop(job);
        if let Some(err) = err {
            return Err(Error::from_reason(err));
        }
        Ok(())
    }

    fn read_runs_into_planes(
        &mut self,
        swap_file: &Arc<SwapFile>,
        planes: &Arc<SsdKvPlanes>,
        layer: usize,
        runs: Vec<ReadRun>,
        inline_only: bool,
    ) -> Result<()> {
        if runs.is_empty() {
            return Ok(());
        }
        if inline_only || runs.len() <= 3 || self.workers.is_empty() {
            #[cfg(target_os = "macos")]
            {
                for run in &runs {
                    read_single_run_macos(swap_file, planes, run, &mut self.inline_reader.scratch)
                        .map_err(Error::from_reason)?;
                }
                return Ok(());
            }
            #[cfg(not(target_os = "macos"))]
            {
                let rec_bytes = swap_file.record_bytes();
                let total_slots: usize = runs.iter().map(|r| r.slots.len()).sum();
                let mut all_slots = Vec::with_capacity(total_slots);
                let mut all_bytes = vec![0u8; total_slots * rec_bytes];
                let mut byte_cursor = 0usize;
                for run in &runs {
                    let run_bytes =
                        run.slots.len().checked_mul(rec_bytes).ok_or_else(|| {
                            Error::from_reason("SSD KV read run byte size overflow")
                        })?;
                    let offset = swap_file.kv_offset(run.layer, run.start_block);
                    let dst = &mut all_bytes[byte_cursor..byte_cursor + run_bytes];
                    #[cfg(windows)]
                    let read_res = self.inline_reader.read_exact_at(swap_file, offset, dst);
                    #[cfg(not(windows))]
                    let read_res = swap_file.read_exact_at(offset, dst);
                    read_res.map_err(|e| {
                        Error::from_reason(format!(
                            "SSD KV pread failed (layer={}, block={}, count={}): {e}",
                            run.layer,
                            run.start_block,
                            run.slots.len()
                        ))
                    })?;
                    all_slots.extend_from_slice(&run.slots);
                    byte_cursor += run_bytes;
                }
                // SAFETY: Caller synchronized GPU work for `layer`, slots are
                // strictly disjoint, and this executes on the main thread.
                return unsafe {
                    planes.write_kv_slots_batch_no_compute_sync(layer, &all_slots, &all_bytes)
                }
                .map_err(Error::from_reason);
            }
        }

        let num_runs = runs.len();
        let target_workers = self.target_workers(num_runs);
        let job = ReadJob::new_single_layer(swap_file, planes, layer, runs);

        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.job_id = state.job_id.wrapping_add(1);
            state.active_job = Some(Arc::clone(&job));
            state.max_active_workers = target_workers;
            state.claimed_workers = 0;
            for _ in 0..target_workers {
                self.shared.cv_work.notify_one();
            }
        }

        // Participate inline so the caller makes progress even if workers wake slowly.
        execute_read_job(&job, &mut self.inline_reader);
        #[cfg(target_os = "macos")]
        {
            self.finish_wave(job, false)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let wait_res = self.wait_for_wave_layer(&job, layer);
            let upload_res = match wait_res {
                Ok(_) => {
                    // SAFETY: `wait_for_wave_layer` observed `layer_remaining[layer] == 0`,
                    // caller synchronized GPU work for `layer`, and we upload on the main thread.
                    unsafe { job.upload_layer_to_planes(planes, layer) }
                }
                Err(err) => Err(err),
            };
            let finish_res = self.finish_wave(job, upload_res.is_err());
            upload_res?;
            finish_res
        }
    }

    /// Abort any active `ReadJob`, clear it from worker dispatch, and wait
    /// until every reader worker has dropped its `Arc<ReadJob>` so no worker
    /// holds a strong reference to `SsdKvPlanes` or writes into `planes`.
    fn abort_active_and_wait_idle(&self) {
        let active = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.max_active_workers = 0;
            state.active_job.take()
        };
        if let Some(job) = active {
            job.signal_abort();
            drop(job);
        }
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.busy_workers > 0 {
            state = self
                .shared
                .cv_idle
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Signal all reader worker threads to exit and join them. Idempotent:
    /// repeated calls (including `Drop`) are an immediate no-op.
    fn shutdown(&mut self) {
        let active = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            state.max_active_workers = 0;
            self.shared.cv_work.notify_all();
            state.active_job.take()
        };
        if let Some(job) = active {
            job.signal_abort();
            drop(job);
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        #[cfg(windows)]
        self.inline_reader.clear_handle();
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn reader_worker_loop(shared: Arc<ReadPoolShared>) {
    crate::utils::host::set_current_thread_qos_user_initiated();
    let mut last_job_id = 0u64;
    let mut reader = WorkerReader::new();
    loop {
        let job = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.shutdown {
                    break None;
                }
                if state.job_id != last_job_id {
                    last_job_id = state.job_id;
                    if state.claimed_workers < state.max_active_workers
                        && let Some(active) = state.active_job.clone()
                    {
                        state.claimed_workers += 1;
                        state.busy_workers = state.busy_workers.saturating_add(1);
                        break Some(active);
                    }
                }
                state = shared
                    .cv_work
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(job) = job else {
            break;
        };
        let guard = WorkerJobGuard {
            shared: &shared,
            job: Some(job),
        };
        if let Some(job_ref) = guard.job.as_deref() {
            execute_read_job(job_ref, &mut reader);
        }
    }
}

/// Atomically claim and execute at most one run at index `< limit` (so a main
/// thread waiting on `layer` only helps on `0..=layer` and never delays
/// returning to encode `layer` by executing runs belonging to later layers).
fn execute_one_run_below(job: &ReadJob, limit: usize, reader: &mut WorkerReader) -> bool {
    let mut cur = job.next_run.load(Ordering::Acquire);
    let idx = loop {
        if cur >= limit {
            return false;
        }
        match job
            .next_run
            .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(claimed) => break claimed,
            Err(observed) => cur = observed,
        }
    };
    let run = &job.runs[idx];
    let _guard = RunGuard {
        job,
        layer: run.layer,
    };
    if !job.completion.aborted.load(Ordering::Acquire)
        && let Err(err) = read_single_run(job, idx, reader)
    {
        job.record_error(err);
    }
    true
}

fn execute_read_job(job: &ReadJob, reader: &mut WorkerReader) {
    let total = job.runs.len();
    loop {
        if job.next_run.load(Ordering::Acquire) >= total {
            return;
        }
        let idx = job.next_run.fetch_add(1, Ordering::AcqRel);
        if idx >= total {
            return;
        }
        let run = &job.runs[idx];
        let _guard = RunGuard {
            job,
            layer: run.layer,
        };
        if job.completion.aborted.load(Ordering::Acquire) {
            continue;
        }
        if let Err(err) = read_single_run(job, idx, reader) {
            job.record_error(err);
        }
    }
}

#[cfg(target_os = "macos")]
fn read_single_run_macos(
    swap_file: &SwapFile,
    planes: &SsdKvPlanes,
    run: &ReadRun,
    scratch: &mut AlignedSwapBuf,
) -> std::result::Result<(), String> {
    let layer = run.layer;
    if run.slots.len() != run.scales.len() {
        return Err("SSD KV read run slots/scales length mismatch".to_string());
    }
    let rec_bytes = swap_file.record_bytes();
    let total_bytes = run
        .slots
        .len()
        .checked_mul(rec_bytes)
        .ok_or_else(|| "SSD KV read run byte size overflow".to_string())?;
    let offset = swap_file.kv_offset(layer, run.start_block);
    let buf = swap_file
        .read_exact_at_aligned(offset, total_bytes, scratch)
        .map_err(|e| {
            format!(
                "SSD KV pread failed (layer={layer}, block={}, count={}): {e}",
                run.start_block,
                run.slots.len()
            )
        })?;
    for (i, (&slot, scales)) in run.slots.iter().zip(run.scales.iter()).enumerate() {
        let start = i * SSD_KV_DISK_RECORD_BYTES;
        let rec: &[u8; SSD_KV_DISK_RECORD_BYTES] = buf[start..start + SSD_KV_DISK_RECORD_BYTES]
            .try_into()
            .map_err(|_| "SSD KV read record length mismatch".to_string())?;
        // SAFETY: Callers synchronized or quiesced GPU work for `layer` before
        // dispatching `ReadPool`, `allocate_slots_for_layer` assigned strictly
        // disjoint physical slots across all runs in this `ReadJob`, and no
        // other thread accesses `(layer, slot)` until this run finishes.
        unsafe {
            planes.write_kv_slot_from_disk(layer, slot, rec, scales)?;
        }
    }
    Ok(())
}

fn read_single_run(
    job: &ReadJob,
    run_idx: usize,
    reader: &mut WorkerReader,
) -> std::result::Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        read_single_run_macos(
            &job.swap_file,
            &job.planes,
            &job.runs[run_idx],
            &mut reader.scratch,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let run = &job.runs[run_idx];
        let layer = run.layer;
        let rec_bytes = job.swap_file.record_bytes();
        let total_bytes = run
            .slots
            .len()
            .checked_mul(rec_bytes)
            .ok_or_else(|| "SSD KV read run byte size overflow".to_string())?;
        let offset = job.swap_file.kv_offset(layer, run.start_block);
        let mut buf = vec![0u8; total_bytes];
        #[cfg(windows)]
        let read_res = reader.read_exact_at(&job.swap_file, offset, &mut buf);
        #[cfg(not(windows))]
        let read_res = {
            let _ = reader;
            job.swap_file.read_exact_at(offset, &mut buf)
        };
        read_res.map_err(|e| {
            format!(
                "SSD KV pread failed (layer={layer}, block={}, count={}): {e}",
                run.start_block,
                run.slots.len()
            )
        })?;
        *job.run_buffers[run_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = buf;
        Ok(())
    }
}

// ============================================================================
// Zero-Double-Allocation Migration Staging (`SsdKvStaging`)
// ============================================================================

/// Per-sequence source descriptor for [`SsdKvStaging::extract_from_paged_multi`]
/// and [`SsdKvStaging::extract_from_paged_multi_with_prefixes`].
pub struct SsdKvPagedSeqSource<'a> {
    pub seq_id: u32,
    pub salt: u64,
    pub page_ids: &'a [u32],
    pub tokens: &'a [u32],
}

/// Complete 1,024-token cached prefix slabs extracted from `LayerKVPool` during
/// promotion to [`SsdKvPool`], hydrated directly into `SsdKvPool`'s unpinned
/// sealed prefix cache (`cached_lru`, `refcount = 0`).
pub struct StagedPrefixSpec<'a> {
    /// Physical 32-token `LayerKVPool` page IDs covering at least
    /// `slab_hashes.len() * SSD_KV_SLAB_INDEX_PAGES` (`slab_hashes.len() * 32`) pages.
    pub page_ids: &'a [u32],
    /// Chained SHA-256 digests for local slabs `0..slab_hashes.len()`.
    pub slab_hashes: &'a [[u8; 32]],
}

#[derive(Clone)]
struct StagedSeqMeta {
    seq_id: u32,
    salt: u64,
    tokens: Vec<u32>,
    /// Assigned global slabs inside `staging.swap_file`.
    slabs: Vec<u32>,
    /// Corresponding seq-local slab index `k` for each entry in `slabs`.
    slab_local_indices: Vec<u32>,
    /// Optional chained SHA-256 slab digests to seal (`slab_hashes[i]` corresponds
    /// to `slabs[i]` with local index `slab_local_indices[i]`).
    slab_hashes: Vec<[u8; 32]>,
    /// When `true`, this entry represents unpinned sealed prefix slabs hydrated
    /// directly into `hash_to_slabs` + `cached_lru` (`refcount = 0`) without
    /// registering an active `SsdSeqState`.
    cached_only: bool,
    seq_tokens: usize,
    staged_idx_pages: u32,
}

#[inline]
fn round_up_virtual_blocks(blocks: u32) -> Result<u32> {
    let slab = SSD_KV_SLAB_BLOCKS as u32;
    blocks
        .max(1)
        .checked_next_multiple_of(slab)
        .ok_or_else(|| Error::from_reason("SsdKvPool: virtual_capacity_blocks overflow"))
}

/// Staged on-disk migration snapshot extracted from a live [`mlx_paged_attn::LayerKVPool`]
/// with zero GPU allocation and O(1) (~68 KiB) host RAM.
///
/// The caller drops `LayerKVPool` + clears MLX's cache BEFORE calling
/// [`SsdKvPool::from_staging`] or [`SsdKvPool::from_staging_multi`] so
/// `LayerKVPool` and [`SsdKvPlanes`] never overlap in unified memory.
pub struct SsdKvStaging {
    swap_file: Arc<SwapFile>,
    format: SsdKvFormat,
    staged_index_dtype: MetalDtype,
    num_layers: usize,
    max_tokens: u32,
    max_logical_blocks: u32,
    virtual_capacity_blocks: u32,
    num_idx_pages: u32,
    seq_tokens: usize,
    staged_seqs: Vec<StagedSeqMeta>,
}

impl SsdKvStaging {
    /// On-GPU / on-SSD KV storage format of this staged snapshot.
    pub fn format(&self) -> SsdKvFormat {
        self.format
    }

    /// Staged index plane dtype extracted from the source `LayerKVPool`.
    pub fn staged_index_dtype(&self) -> MetalDtype {
        self.staged_index_dtype
    }

    /// Streams live K/V/scales and index pages from `source_pool` in `format`
    /// into a freshly created swap file BEFORE the caller drops `LayerKVPool`,
    /// polling `check_cancelled` before swap-file creation, at the start of
    /// every layer, and between page batches (<= 1 MiB host staging per batch).
    /// Allocates ZERO GPU memory.
    ///
    /// # Safety
    ///
    /// All prior GPU writes to every page in `page_ids` within `source_pool`
    /// MUST have completed on every GPU stream, and no concurrent GPU work or
    /// host thread may mutate those pages while staging runs.
    pub unsafe fn extract_from_paged_cancellable_with_format<F: Fn() -> Result<()>>(
        source_pool: &mlx_paged_attn::LayerKVPool,
        page_ids: &[u32],
        seq_tokens: usize,
        max_tokens: u32,
        format: SsdKvFormat,
        check_cancelled: F,
    ) -> Result<Self> {
        validate_max_tokens(max_tokens, "SsdKvStaging::extract_from_paged")?;
        if seq_tokens > max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvStaging::extract_from_paged: seq_tokens {seq_tokens} > max_tokens {max_tokens}"
            )));
        }
        if source_pool.block_size() != SOURCE_PAGE_TOKENS {
            return Err(Error::from_reason(format!(
                "SsdKvStaging::extract_from_paged: expected block_size={SOURCE_PAGE_TOKENS}, got {}",
                source_pool.block_size()
            )));
        }

        let num_layers = source_pool.num_layers();
        if num_layers == 0 {
            return Err(Error::from_reason(
                "SsdKvStaging::extract_from_paged: source_pool has 0 layers".to_string(),
            ));
        }

        let max_logical_blocks = max_tokens.div_ceil(SSD_KV_PAGE_TOKENS as u32);
        let virtual_capacity_blocks = round_up_virtual_blocks(max_logical_blocks)?;
        let num_idx_pages = virtual_capacity_blocks / (SSD_KV_INDEX_ROWS_PER_PAGE as u32);
        let num_blocks = seq_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
        let needed_32tok_pages = seq_tokens.div_ceil(SOURCE_PAGE_TOKENS as usize);
        let needed_slabs = num_blocks.div_ceil(SSD_KV_SLAB_BLOCKS);

        if page_ids.len() < needed_32tok_pages {
            return Err(Error::from_reason(format!(
                "SsdKvStaging::extract_from_paged: page_ids len {} < needed 32-token pages {needed_32tok_pages} for seq_tokens={seq_tokens}",
                page_ids.len()
            )));
        }

        let staged_index_dtype = source_pool.index_dtype();
        let valid_index_dtype = match format {
            SsdKvFormat::Int8 => {
                matches!(
                    staged_index_dtype,
                    MetalDtype::BFloat16 | MetalDtype::Fp8E4M3
                )
            }
            SsdKvFormat::Nvfp4 | SsdKvFormat::Bf16 => {
                staged_index_dtype == format.index_metal_dtype()
            }
        };
        if !valid_index_dtype {
            return Err(Error::from_reason(format!(
                "SsdKvStaging::extract_from_paged: unsupported source index_dtype {staged_index_dtype:?} for format {format:?}"
            )));
        }
        let staged_idx_bytes = index_page_bytes_for_dtype(staged_index_dtype);

        check_cancelled()?;

        let swap_file = Arc::new(SwapFile::create(
            num_layers,
            virtual_capacity_blocks,
            num_idx_pages,
            format,
            staged_index_dtype,
        )?);

        if format == SsdKvFormat::Int8 {
            // Single O(1) host staging buffer reused across all layers & pages;
            // splits 4,096 B NVMe-aligned KV payloads from the 64 B F32 scales sidecar.
            let mut kv_packed_buf = vec![0u8; SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_RECORD_BYTES];
            let mut kv_disk_buf = vec![0u8; SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_DISK_RECORD_BYTES];
            let mut slab_scales_buf = vec![0u8; SSD_KV_SLAB_BLOCKS * SSD_KV_SCALE_BYTES_PER_BLOCK];
            let mut idx_buf = vec![0u8; staged_idx_bytes];
            let mut swap_scratch = AlignedSwapBuf::new();

            for layer in 0..num_layers {
                check_cancelled()?;
                let mut slab_filled = 0usize;
                for (logical_page_idx, &phys_block_id) in
                    page_ids.iter().take(needed_32tok_pages).enumerate()
                {
                    if logical_page_idx > 0 && logical_page_idx.is_multiple_of(16) {
                        check_cancelled()?;
                    }
                    // SAFETY: Caller guarantees all prior GPU writes to `page_ids`
                    // in `source_pool` have completed on every GPU stream and no
                    // concurrent GPU or host thread mutates those pages during staging.
                    unsafe {
                        source_pool.read_page_layer_split_4tok_slice(
                            layer,
                            phys_block_id,
                            SsdKvFormat::Int8,
                            &mut kv_packed_buf,
                            &mut idx_buf,
                        )
                    }
                    .map_err(Error::from_reason)?;

                    let base_block = (logical_page_idx * SSD_KV_INDEX_ROWS_PER_PAGE) as u32;
                    let sub_count = (num_blocks.saturating_sub(base_block as usize))
                        .min(SSD_KV_INDEX_ROWS_PER_PAGE);
                    let slab_idx = logical_page_idx / SSD_KV_SLAB_INDEX_PAGES;
                    let sub_page = logical_page_idx % SSD_KV_SLAB_INDEX_PAGES;
                    let slab_block_off = sub_page * SSD_KV_INDEX_ROWS_PER_PAGE;
                    if sub_count > 0 {
                        for i in 0..sub_count {
                            let rec = &kv_packed_buf
                                [i * SSD_KV_RECORD_BYTES..(i + 1) * SSD_KV_RECORD_BYTES];
                            let kv_dst_off = i * SSD_KV_DISK_RECORD_BYTES;
                            kv_disk_buf[kv_dst_off..kv_dst_off + SSD_KV_DISK_RECORD_BYTES]
                                .copy_from_slice(&rec[..SSD_KV_DISK_RECORD_BYTES]);
                            let sc_dst_off = (slab_block_off + i) * SSD_KV_SCALE_BYTES_PER_BLOCK;
                            slab_scales_buf[sc_dst_off..sc_dst_off + SSD_KV_SCALE_BYTES_PER_BLOCK]
                                .copy_from_slice(
                                    &rec[SSD_KV_DISK_RECORD_BYTES..SSD_KV_RECORD_BYTES],
                                );
                        }
                        slab_filled = slab_block_off + sub_count;
                        let kv_off = swap_file.kv_offset(layer, base_block);
                        swap_file
                            .write_all_at_with_buf(
                                kv_off,
                                &kv_disk_buf[..sub_count * SSD_KV_DISK_RECORD_BYTES],
                                &mut swap_scratch,
                            )
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvStaging::extract_from_paged: failed writing KV blocks (layer={layer}, page={logical_page_idx}): {e}"
                                ))
                            })?;
                    }
                    let at_slab_end = sub_page + 1 == SSD_KV_SLAB_INDEX_PAGES
                        || logical_page_idx + 1 == needed_32tok_pages;
                    if at_slab_end && slab_filled > 0 {
                        let slab_start_block = (slab_idx * SSD_KV_SLAB_BLOCKS) as u32;
                        swap_file
                            .write_scales_batch(
                                layer,
                                slab_start_block,
                                slab_filled,
                                &slab_scales_buf[..slab_filled * SSD_KV_SCALE_BYTES_PER_BLOCK],
                                &mut swap_scratch,
                            )
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvStaging::extract_from_paged: failed writing scales (layer={layer}, slab={slab_idx}): {e}"
                                ))
                            })?;
                        slab_filled = 0;
                    }

                    let idx_off = swap_file.index_staging_offset(layer, logical_page_idx as u32);
                    swap_file
                        .write_all_at_with_buf(idx_off, &idx_buf, &mut swap_scratch)
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "SsdKvStaging::extract_from_paged: failed writing index page (layer={layer}, page={logical_page_idx}): {e}"
                            ))
                        })?;
                }
            }
        } else {
            let rec_bytes = format.record_bytes();
            let idx_bytes = staged_idx_bytes;
            // Keep host staging <= 1 MiB across CUDA formats (up to 32 pages for Nvfp4, 15 for Bf16).
            let max_batch_pages = match format {
                SsdKvFormat::Int8 => unreachable!(),
                SsdKvFormat::Nvfp4 => 32,
                SsdKvFormat::Bf16 => 15,
            };
            let batch_cap = max_batch_pages.min(needed_32tok_pages.max(1));
            let mut kv_buf = vec![0u8; batch_cap * SSD_KV_INDEX_ROWS_PER_PAGE * rec_bytes];
            let mut idx_buf = vec![0u8; batch_cap * idx_bytes];
            let mut swap_scratch = AlignedSwapBuf::new();

            for layer in 0..num_layers {
                check_cancelled()?;
                let mut batch_start = 0usize;
                while batch_start < needed_32tok_pages {
                    if batch_start > 0 {
                        check_cancelled()?;
                    }
                    let batch_pages = (needed_32tok_pages - batch_start).min(max_batch_pages);
                    let batch_page_ids = &page_ids[batch_start..batch_start + batch_pages];
                    let kv_len = batch_pages * SSD_KV_INDEX_ROWS_PER_PAGE * rec_bytes;
                    let idx_len = batch_pages * idx_bytes;

                    // SAFETY: Caller guarantees all prior GPU writes to `page_ids`
                    // in `source_pool` have completed on every GPU stream and no
                    // concurrent GPU or host thread mutates those pages during staging.
                    unsafe {
                        source_pool.read_pages_layer_split_4tok_batch(
                            layer,
                            batch_page_ids,
                            format,
                            &mut kv_buf[..kv_len],
                            &mut idx_buf[..idx_len],
                        )
                    }
                    .map_err(Error::from_reason)?;

                    let base_block = (batch_start * SSD_KV_INDEX_ROWS_PER_PAGE) as u32;
                    let batch_blocks = (num_blocks.saturating_sub(base_block as usize))
                        .min(batch_pages * SSD_KV_INDEX_ROWS_PER_PAGE);
                    if batch_blocks > 0 {
                        let kv_off = swap_file.kv_offset(layer, base_block);
                        let kv_write_len = batch_blocks * rec_bytes;
                        swap_file
                            .write_all_at_with_buf(kv_off, &kv_buf[..kv_write_len], &mut swap_scratch)
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvStaging::extract_from_paged: failed writing KV blocks (layer={layer}, page={batch_start}): {e}"
                                ))
                            })?;
                    }

                    let idx_off = swap_file.index_staging_offset(layer, batch_start as u32);
                    swap_file
                        .write_all_at_with_buf(idx_off, &idx_buf[..idx_len], &mut swap_scratch)
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "SsdKvStaging::extract_from_paged: failed writing index pages (layer={layer}, page={batch_start}): {e}"
                            ))
                        })?;

                    batch_start += batch_pages;
                }
            }
        }

        let slabs: Vec<u32> = (0..needed_slabs as u32).collect();
        let staged_seqs = if seq_tokens > 0 || needed_32tok_pages > 0 {
            vec![StagedSeqMeta {
                seq_id: PRIMARY_SEQ_ID,
                salt: 0,
                tokens: Vec::new(),
                slab_local_indices: slabs.clone(),
                slab_hashes: Vec::new(),
                cached_only: false,
                slabs,
                seq_tokens,
                staged_idx_pages: needed_32tok_pages as u32,
            }]
        } else {
            Vec::new()
        };

        Ok(Self {
            swap_file,
            format,
            staged_index_dtype,
            num_layers,
            max_tokens,
            max_logical_blocks,
            virtual_capacity_blocks,
            num_idx_pages,
            seq_tokens,
            staged_seqs,
        })
    }

    /// Streams multiple live sequences from `source_pool` into a freshly created
    /// unlinked swap file with disjoint 256-block virtual slabs per sequence,
    /// allocating ZERO GPU memory and O(1) host RAM.
    ///
    /// # Safety
    ///
    /// All prior GPU writes to every page referenced by `seqs` within
    /// `source_pool` MUST have completed on every GPU stream, and no concurrent
    /// GPU work or host thread may mutate those pages while staging runs.
    pub unsafe fn extract_from_paged_multi<F: Fn() -> Result<()>>(
        source_pool: &mlx_paged_attn::LayerKVPool,
        seqs: &[SsdKvPagedSeqSource<'_>],
        max_aggregate_tokens: u32,
        check_cancelled: F,
    ) -> Result<Self> {
        // SAFETY: Identical preconditions to `extract_from_paged_multi_with_prefixes`.
        unsafe {
            Self::extract_from_paged_multi_with_prefixes(
                source_pool,
                seqs,
                &[],
                &[],
                max_aggregate_tokens,
                check_cancelled,
            )
        }
    }

    /// Streams multiple live sequences plus optional sealed prefix slabs from
    /// `source_pool` into a freshly created unlinked swap file with ZERO GPU
    /// memory allocation and O(1) host RAM.
    ///
    /// - When `seq_slab_hashes` is non-empty, it must have `seqs.len()` entries;
    ///   each active sequence's `seq_slab_hashes[i]` complete 1,024-token slabs
    ///   are sealed into `hash_to_slabs` during [`SsdKvPool::hydrate_from_staging`].
    /// - Each [`StagedPrefixSpec`] in `prefixes` extracts complete 1,024-token
    ///   cached prefix slabs (`cached_only = true`) deduplicated by digest and
    ///   hydrated directly into `SsdKvPool`'s unpinned sealed slab cache
    ///   (`cached_lru`, `refcount = 0`). Optional `prefixes` slabs that exceed
    ///   remaining `max_aggregate_tokens` slab capacity are cleanly truncated.
    ///
    /// # Safety
    ///
    /// All prior GPU writes to every page referenced by `seqs` and `prefixes`
    /// within `source_pool` MUST have completed on every GPU stream, and no
    /// concurrent GPU work or host thread may mutate those pages while staging
    /// runs.
    pub unsafe fn extract_from_paged_multi_with_prefixes<F: Fn() -> Result<()>>(
        source_pool: &mlx_paged_attn::LayerKVPool,
        seqs: &[SsdKvPagedSeqSource<'_>],
        seq_slab_hashes: &[&[[u8; 32]]],
        prefixes: &[StagedPrefixSpec<'_>],
        max_aggregate_tokens: u32,
        check_cancelled: F,
    ) -> Result<Self> {
        validate_max_aggregate_tokens(
            max_aggregate_tokens,
            "SsdKvStaging::extract_from_paged_multi",
        )?;
        if !seq_slab_hashes.is_empty() && seq_slab_hashes.len() != seqs.len() {
            return Err(Error::from_reason(format!(
                "SsdKvStaging::extract_from_paged_multi_with_prefixes: seq_slab_hashes len {} != seqs len {}",
                seq_slab_hashes.len(),
                seqs.len()
            )));
        }
        if source_pool.block_size() != SOURCE_PAGE_TOKENS {
            return Err(Error::from_reason(format!(
                "SsdKvStaging::extract_from_paged_multi: expected block_size={SOURCE_PAGE_TOKENS}, got {}",
                source_pool.block_size()
            )));
        }
        let num_layers = source_pool.num_layers();
        if num_layers == 0 {
            return Err(Error::from_reason(
                "SsdKvStaging::extract_from_paged_multi: source_pool has 0 layers".to_string(),
            ));
        }

        let agg_blocks = max_aggregate_tokens.div_ceil(SSD_KV_PAGE_TOKENS as u32);
        let virtual_capacity_blocks = round_up_virtual_blocks(agg_blocks)?;
        let total_slabs = (virtual_capacity_blocks as usize) / SSD_KV_SLAB_BLOCKS;
        let num_idx_pages = virtual_capacity_blocks / (SSD_KV_INDEX_ROWS_PER_PAGE as u32);
        let max_tokens = max_aggregate_tokens.min(SSD_KV_MAX_CONTEXT_TOKENS);
        let max_logical_blocks = max_tokens.div_ceil(SSD_KV_PAGE_TOKENS as u32);

        let mut seen_ids: HashMap<u32, ()> = HashMap::with_capacity(seqs.len());
        // Map `digest -> (global_slab, local_slab_idx)` across both live `seqs`
        // and `cached_only` `prefixes` so verified shared prefix slabs are
        // allocated and extracted to `swap_file` ONCE.
        let mut digest_to_staged_slab: HashMap<[u8; 32], (u32, u32, &[u32])> = HashMap::new();
        let mut staged_seqs: Vec<StagedSeqMeta> = Vec::with_capacity(seqs.len() + prefixes.len());
        let mut extract_page_ids: Vec<Vec<u32>> = Vec::with_capacity(seqs.len() + prefixes.len());
        let mut extract_slab_flags: Vec<Vec<bool>> =
            Vec::with_capacity(seqs.len() + prefixes.len());
        let mut next_slab: u32 = 0;

        for (seq_idx, src) in seqs.iter().enumerate() {
            if seen_ids.insert(src.seq_id, ()).is_some() {
                return Err(Error::from_reason(format!(
                    "SsdKvStaging::extract_from_paged_multi: duplicate seq_id {}",
                    src.seq_id
                )));
            }
            if src.tokens.len() > max_tokens as usize {
                return Err(Error::from_reason(format!(
                    "SsdKvStaging::extract_from_paged_multi: seq {} tokens {} > per-seq max_tokens {max_tokens}",
                    src.seq_id,
                    src.tokens.len()
                )));
            }
            let seq_blocks = src.tokens.len().div_ceil(SSD_KV_PAGE_TOKENS);
            let needed_32tok_pages = src.tokens.len().div_ceil(SOURCE_PAGE_TOKENS as usize);
            if src.page_ids.len() < needed_32tok_pages {
                return Err(Error::from_reason(format!(
                    "SsdKvStaging::extract_from_paged_multi: seq {} page_ids len {} < needed {needed_32tok_pages}",
                    src.seq_id,
                    src.page_ids.len()
                )));
            }
            let needed_slabs = seq_blocks.div_ceil(SSD_KV_SLAB_BLOCKS);
            let hashes = if seq_slab_hashes.is_empty() {
                &[][..]
            } else {
                let h = seq_slab_hashes[seq_idx];
                let full_slabs = src.tokens.len() / SSD_KV_SLAB_TOKENS;
                if h.len() > full_slabs {
                    return Err(Error::from_reason(format!(
                        "SsdKvStaging::extract_from_paged_multi_with_prefixes: seq {} slab_hashes len {} > complete slabs {full_slabs}",
                        src.seq_id,
                        h.len()
                    )));
                }
                h
            };
            let mut slabs: Vec<u32> = Vec::with_capacity(needed_slabs);
            let mut slab_local_indices: Vec<u32> = Vec::with_capacity(needed_slabs);
            let mut should_extract: Vec<bool> = Vec::with_capacity(needed_slabs);
            for k in 0..needed_slabs {
                if k < hashes.len() {
                    let digest = hashes[k];
                    let p_lo = k * SSD_KV_SLAB_INDEX_PAGES;
                    let slab_pages = &src.page_ids[p_lo..p_lo + SSD_KV_SLAB_INDEX_PAGES];
                    if let Some(&(existing_gslab, prev_k, prev_pages)) =
                        digest_to_staged_slab.get(&digest)
                    {
                        if prev_k != k as u32 {
                            return Err(Error::from_reason(format!(
                                "SsdKvStaging::extract_from_paged_multi_with_prefixes: conflicting local slab index for digest ({prev_k} vs {k})"
                            )));
                        }
                        if prev_pages != slab_pages {
                            return Err(Error::from_reason(format!(
                                "SsdKvStaging::extract_from_paged_multi_with_prefixes: seq {} slab {k} has conflicting source page_ids for shared digest",
                                src.seq_id
                            )));
                        }
                        slabs.push(existing_gslab);
                        slab_local_indices.push(k as u32);
                        should_extract.push(false);
                        continue;
                    }
                    if (next_slab as usize) >= total_slabs {
                        return Err(Error::from_reason(format!(
                            "SsdKvStaging::extract_from_paged_multi: aggregate slabs {} exceed capacity {total_slabs}",
                            (next_slab as usize) + 1
                        )));
                    }
                    let gslab = next_slab;
                    next_slab += 1;
                    digest_to_staged_slab.insert(digest, (gslab, k as u32, slab_pages));
                    slabs.push(gslab);
                    slab_local_indices.push(k as u32);
                    should_extract.push(true);
                } else {
                    if (next_slab as usize) >= total_slabs {
                        return Err(Error::from_reason(format!(
                            "SsdKvStaging::extract_from_paged_multi: aggregate slabs {} exceed capacity {total_slabs}",
                            (next_slab as usize) + 1
                        )));
                    }
                    let gslab = next_slab;
                    next_slab += 1;
                    slabs.push(gslab);
                    slab_local_indices.push(k as u32);
                    should_extract.push(true);
                }
            }
            staged_seqs.push(StagedSeqMeta {
                seq_id: src.seq_id,
                salt: src.salt,
                tokens: src.tokens.to_vec(),
                slabs,
                slab_local_indices,
                slab_hashes: hashes.to_vec(),
                cached_only: false,
                seq_tokens: src.tokens.len(),
                staged_idx_pages: needed_32tok_pages as u32,
            });
            extract_page_ids.push(src.page_ids[..needed_32tok_pages].to_vec());
            extract_slab_flags.push(should_extract);
        }

        for (prefix_idx, prefix) in prefixes.iter().enumerate() {
            let needed_pages = prefix
                .slab_hashes
                .len()
                .checked_mul(SSD_KV_SLAB_INDEX_PAGES)
                .ok_or_else(|| {
                    Error::from_reason(
                        "SsdKvStaging::extract_from_paged_multi_with_prefixes: prefix page count overflow",
                    )
                })?;
            if prefix.page_ids.len() < needed_pages {
                return Err(Error::from_reason(format!(
                    "SsdKvStaging::extract_from_paged_multi_with_prefixes: prefix[{prefix_idx}] page_ids len {} < needed {needed_pages}",
                    prefix.page_ids.len()
                )));
            }
            if prefix.slab_hashes.len() * SSD_KV_SLAB_TOKENS > max_tokens as usize {
                return Err(Error::from_reason(format!(
                    "SsdKvStaging::extract_from_paged_multi_with_prefixes: prefix[{prefix_idx}] tokens {} > per-seq max_tokens {max_tokens}",
                    prefix.slab_hashes.len() * SSD_KV_SLAB_TOKENS
                )));
            }
            let mut prefix_slabs: Vec<u32> = Vec::new();
            let mut prefix_local_indices: Vec<u32> = Vec::new();
            let mut prefix_hashes: Vec<[u8; 32]> = Vec::new();
            let mut prefix_pages: Vec<u32> = Vec::new();
            for (local_k, &digest) in prefix.slab_hashes.iter().enumerate() {
                let p_lo = local_k * SSD_KV_SLAB_INDEX_PAGES;
                let slab_pages = &prefix.page_ids[p_lo..p_lo + SSD_KV_SLAB_INDEX_PAGES];
                if let Some(&(_, existing_k, prev_pages)) = digest_to_staged_slab.get(&digest) {
                    if existing_k != local_k as u32 {
                        return Err(Error::from_reason(format!(
                            "SsdKvStaging::extract_from_paged_multi_with_prefixes: prefix[{prefix_idx}] conflicting local slab index for digest ({existing_k} vs {local_k})"
                        )));
                    }
                    if prev_pages != slab_pages {
                        return Err(Error::from_reason(format!(
                            "SsdKvStaging::extract_from_paged_multi_with_prefixes: prefix[{prefix_idx}] slab {local_k} has conflicting source page_ids for shared digest"
                        )));
                    }
                    continue;
                }
                if (next_slab as usize) >= total_slabs {
                    break;
                }
                let gslab = next_slab;
                next_slab += 1;
                digest_to_staged_slab.insert(digest, (gslab, local_k as u32, slab_pages));
                prefix_slabs.push(gslab);
                prefix_local_indices.push(local_k as u32);
                prefix_hashes.push(digest);
                prefix_pages.extend_from_slice(slab_pages);
            }
            if !prefix_slabs.is_empty() {
                let slab_count = prefix_slabs.len();
                staged_seqs.push(StagedSeqMeta {
                    seq_id: u32::MAX,
                    salt: 0,
                    tokens: Vec::new(),
                    slabs: prefix_slabs,
                    slab_local_indices: prefix_local_indices,
                    slab_hashes: prefix_hashes,
                    cached_only: true,
                    seq_tokens: slab_count * SSD_KV_SLAB_TOKENS,
                    staged_idx_pages: (slab_count * SSD_KV_SLAB_INDEX_PAGES) as u32,
                });
                extract_page_ids.push(prefix_pages);
                extract_slab_flags.push(vec![true; slab_count]);
            }
        }

        let staged_index_dtype = source_pool.index_dtype();
        if !matches!(
            staged_index_dtype,
            MetalDtype::BFloat16 | MetalDtype::Fp8E4M3
        ) {
            return Err(Error::from_reason(format!(
                "SsdKvStaging::extract_from_paged_multi: unsupported source index_dtype {staged_index_dtype:?} (expected BFloat16 or Fp8E4M3)"
            )));
        }
        let staged_idx_bytes = index_page_bytes_for_dtype(staged_index_dtype);

        check_cancelled()?;

        let swap_file = Arc::new(SwapFile::create(
            num_layers,
            virtual_capacity_blocks,
            num_idx_pages,
            SsdKvFormat::Int8,
            staged_index_dtype,
        )?);

        let mut kv_packed_buf = vec![0u8; SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_RECORD_BYTES];
        let mut slab_kv_buf = vec![0u8; SSD_KV_SLAB_BLOCKS * SSD_KV_DISK_RECORD_BYTES];
        let mut slab_scales_buf = vec![0u8; SSD_KV_SLAB_BLOCKS * SSD_KV_SCALE_BYTES_PER_BLOCK];
        let mut slab_idx_buf = vec![0u8; SSD_KV_SLAB_INDEX_PAGES * staged_idx_bytes];
        let mut swap_scratch = AlignedSwapBuf::new();

        for layer in 0..num_layers {
            check_cancelled()?;
            for ((page_ids, should_extract), meta) in extract_page_ids
                .iter()
                .zip(extract_slab_flags.iter())
                .zip(staged_seqs.iter())
            {
                let seq_blocks = meta.seq_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
                let total_pages = meta.staged_idx_pages as usize;
                for (slab_idx, (&global_slab, &do_extract)) in
                    meta.slabs.iter().zip(should_extract.iter()).enumerate()
                {
                    if !do_extract {
                        continue;
                    }
                    let page_lo = slab_idx * SSD_KV_SLAB_INDEX_PAGES;
                    let page_hi = (page_lo + SSD_KV_SLAB_INDEX_PAGES).min(total_pages);
                    if page_lo >= page_hi {
                        continue;
                    }
                    let mut slab_filled = 0usize;
                    let global_slab_start = global_slab * (SSD_KV_SLAB_BLOCKS as u32);
                    let global_slab_idx_start = global_slab * (SSD_KV_SLAB_INDEX_PAGES as u32);

                    for (sub_page, &phys_block_id) in page_ids[page_lo..page_hi].iter().enumerate()
                    {
                        let logical_page_idx = page_lo + sub_page;
                        if logical_page_idx > 0 && logical_page_idx.is_multiple_of(16) {
                            check_cancelled()?;
                        }
                        let idx_dst_off = sub_page * staged_idx_bytes;
                        let idx_dst =
                            &mut slab_idx_buf[idx_dst_off..idx_dst_off + staged_idx_bytes];
                        // SAFETY: Caller guarantees GPU completion and exclusive read access.
                        unsafe {
                            source_pool.read_page_layer_split_4tok_slice(
                                layer,
                                phys_block_id,
                                SsdKvFormat::Int8,
                                &mut kv_packed_buf,
                                idx_dst,
                            )
                        }
                        .map_err(Error::from_reason)?;

                        let local_base_block = logical_page_idx * SSD_KV_INDEX_ROWS_PER_PAGE;
                        let sub_count = seq_blocks
                            .saturating_sub(local_base_block)
                            .min(SSD_KV_INDEX_ROWS_PER_PAGE);
                        let slab_block_off = sub_page * SSD_KV_INDEX_ROWS_PER_PAGE;
                        if sub_count > 0 {
                            for i in 0..sub_count {
                                let rec = &kv_packed_buf
                                    [i * SSD_KV_RECORD_BYTES..(i + 1) * SSD_KV_RECORD_BYTES];
                                let kv_dst_off = (slab_block_off + i) * SSD_KV_DISK_RECORD_BYTES;
                                slab_kv_buf[kv_dst_off..kv_dst_off + SSD_KV_DISK_RECORD_BYTES]
                                    .copy_from_slice(&rec[..SSD_KV_DISK_RECORD_BYTES]);
                                let sc_dst_off =
                                    (slab_block_off + i) * SSD_KV_SCALE_BYTES_PER_BLOCK;
                                slab_scales_buf
                                    [sc_dst_off..sc_dst_off + SSD_KV_SCALE_BYTES_PER_BLOCK]
                                    .copy_from_slice(
                                        &rec[SSD_KV_DISK_RECORD_BYTES..SSD_KV_RECORD_BYTES],
                                    );
                            }
                            slab_filled = slab_block_off + sub_count;
                        }
                    }

                    if slab_filled > 0 {
                        let kv_off = swap_file.kv_offset(layer, global_slab_start);
                        swap_file
                            .write_all_at_with_buf(
                                kv_off,
                                &slab_kv_buf[..slab_filled * SSD_KV_DISK_RECORD_BYTES],
                                &mut swap_scratch,
                            )
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvStaging::extract_from_paged_multi: failed writing KV (seq={}, layer={layer}, slab={slab_idx}): {e}",
                                    meta.seq_id
                                ))
                            })?;
                        swap_file
                            .write_scales_batch(
                                layer,
                                global_slab_start,
                                slab_filled,
                                &slab_scales_buf[..slab_filled * SSD_KV_SCALE_BYTES_PER_BLOCK],
                                &mut swap_scratch,
                            )
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvStaging::extract_from_paged_multi: failed writing scales (seq={}, layer={layer}, slab={slab_idx}): {e}",
                                    meta.seq_id
                                ))
                            })?;
                    }
                    let slab_idx_filled = page_hi - page_lo;
                    let idx_off = swap_file.index_staging_offset(layer, global_slab_idx_start);
                    swap_file
                        .write_all_at_with_buf(
                            idx_off,
                            &slab_idx_buf[..slab_idx_filled * staged_idx_bytes],
                            &mut swap_scratch,
                        )
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "SsdKvStaging::extract_from_paged_multi: failed writing index (seq={}, layer={layer}, slab={slab_idx}): {e}",
                                meta.seq_id
                            ))
                        })?;
                }
            }
        }

        let seq_tokens = if staged_seqs.len() == 1 && !staged_seqs[0].cached_only {
            staged_seqs[0].seq_tokens
        } else {
            0
        };
        Ok(Self {
            swap_file,
            format: SsdKvFormat::Int8,
            staged_index_dtype,
            num_layers,
            max_tokens,
            max_logical_blocks,
            virtual_capacity_blocks,
            num_idx_pages,
            seq_tokens,
            staged_seqs,
        })
    }

    /// Streams live K/V/scales and index pages from `source_pool` (`Int8`
    /// default) into a freshly created unlinked swap file BEFORE the caller
    /// drops `LayerKVPool`, polling `check_cancelled` before swap-file
    /// creation, at the start of every layer, and every 16 pages within a layer.
    ///
    /// # Safety
    ///
    /// All prior GPU writes to every page in `page_ids` within `source_pool`
    /// MUST have completed on every GPU stream, and no concurrent GPU work or
    /// host thread may mutate those pages while staging runs.
    pub unsafe fn extract_from_paged_cancellable<F: Fn() -> Result<()>>(
        source_pool: &mlx_paged_attn::LayerKVPool,
        page_ids: &[u32],
        seq_tokens: usize,
        max_tokens: u32,
        check_cancelled: F,
    ) -> Result<Self> {
        // SAFETY: Identical preconditions to `extract_from_paged_cancellable_with_format`.
        unsafe {
            Self::extract_from_paged_cancellable_with_format(
                source_pool,
                page_ids,
                seq_tokens,
                max_tokens,
                SsdKvFormat::Int8,
                check_cancelled,
            )
        }
    }

    /// Format-aware non-cancellable variant of
    /// [`Self::extract_from_paged_cancellable_with_format`].
    ///
    /// # Safety
    ///
    /// All prior GPU writes to every page in `page_ids` within `source_pool`
    /// MUST have completed on every GPU stream, and no concurrent GPU work or
    /// host thread may mutate those pages while staging runs.
    pub unsafe fn extract_from_paged_with_format(
        source_pool: &mlx_paged_attn::LayerKVPool,
        page_ids: &[u32],
        seq_tokens: usize,
        max_tokens: u32,
        format: SsdKvFormat,
    ) -> Result<Self> {
        // SAFETY: Identical preconditions to `extract_from_paged_cancellable_with_format`.
        unsafe {
            Self::extract_from_paged_cancellable_with_format(
                source_pool,
                page_ids,
                seq_tokens,
                max_tokens,
                format,
                || Ok(()),
            )
        }
    }

    /// Streams live K/V/scales and index pages from `source_pool` (`Int8`
    /// default) into a freshly created unlinked swap file BEFORE the caller
    /// drops `LayerKVPool`.
    ///
    /// # Safety
    ///
    /// All prior GPU writes to every page in `page_ids` within `source_pool`
    /// MUST have completed on every GPU stream, and no concurrent GPU work or
    /// host thread may mutate those pages while staging runs.
    pub unsafe fn extract_from_paged(
        source_pool: &mlx_paged_attn::LayerKVPool,
        page_ids: &[u32],
        seq_tokens: usize,
        max_tokens: u32,
    ) -> Result<Self> {
        // SAFETY: Identical preconditions to `extract_from_paged_cancellable`.
        unsafe {
            Self::extract_from_paged_cancellable(
                source_pool,
                page_ids,
                seq_tokens,
                max_tokens,
                || Ok(()),
            )
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn swap_scale_read_ops_for_test(&self) -> u64 {
        self.swap_file.scale_read_ops.load(Ordering::Relaxed)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn swap_scale_write_ops_for_test(&self) -> u64 {
        self.swap_file.scale_write_ops.load(Ordering::Relaxed)
    }

    #[cfg(all(target_os = "macos", feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn swap_rmw_pread_count_for_test(&self) -> u64 {
        self.swap_file.rmw_pread_count.load(Ordering::Relaxed)
    }
}

/// Pre-opened swap file and pre-spawned I/O worker threads (`WriteBehind` +
/// `ReadPool`) for [`SsdKvPool`], allocating ZERO GPU memory.
///
/// Constructed BEFORE releasing live sessions or dropping `LayerKVPool` so any
/// swap-directory or thread-spawn failure returns `Err` without disturbing live
/// paged state.
pub struct SsdKvPreflight {
    // Drop `readers` BEFORE `writer` and `swap_file` so on Windows all worker
    // read handles are closed before `SwapFile::drop` unlinks the swap file.
    readers: ReadPool,
    writer: WriteBehind,
    swap_file: Arc<SwapFile>,
    format: SsdKvFormat,
    staged_index_dtype: MetalDtype,
    num_layers: usize,
    max_tokens: u32,
    max_logical_blocks: u32,
    virtual_capacity_blocks: u32,
    num_idx_pages: u32,
    seq_tokens: usize,
    staged_seqs: Vec<StagedSeqMeta>,
}

impl SsdKvPreflight {
    /// On-GPU / on-SSD KV storage format of this preflighted swap pool.
    pub fn format(&self) -> SsdKvFormat {
        self.format
    }

    /// Validate geometry, create a swap file in `format`, and spawn async
    /// write-behind and parallel read workers with zero GPU memory allocation.
    pub fn prepare_empty_with_format(
        num_layers: usize,
        max_tokens: u32,
        format: SsdKvFormat,
    ) -> Result<Self> {
        if num_layers == 0 {
            return Err(Error::from_reason(
                "SsdKvPreflight::prepare_empty: num_layers must be > 0".to_string(),
            ));
        }
        validate_max_tokens(max_tokens, "SsdKvPreflight::prepare_empty")?;
        let max_logical_blocks = max_tokens.div_ceil(SSD_KV_PAGE_TOKENS as u32);
        let virtual_capacity_blocks = round_up_virtual_blocks(max_logical_blocks)?;
        let num_idx_pages = virtual_capacity_blocks / (SSD_KV_INDEX_ROWS_PER_PAGE as u32);
        let staged_index_dtype = default_index_dtype_for_format(format);
        let swap_file = Arc::new(SwapFile::create(
            num_layers,
            virtual_capacity_blocks,
            num_idx_pages,
            format,
            staged_index_dtype,
        )?);
        let writer = WriteBehind::new(Arc::clone(&swap_file))?;
        let readers = ReadPool::new()?;
        Ok(Self {
            readers,
            writer,
            swap_file,
            format,
            staged_index_dtype,
            num_layers,
            max_tokens,
            max_logical_blocks,
            virtual_capacity_blocks,
            num_idx_pages,
            seq_tokens: 0,
            staged_seqs: Vec::new(),
        })
    }

    /// Validate multi-sequence aggregate geometry (up to
    /// [`SSD_KV_MAX_AGGREGATE_TOKENS`]), create an unlinked swap file, and
    /// spawn async write-behind and parallel read workers with zero GPU allocation.
    pub fn prepare_empty_multi(num_layers: usize, max_aggregate_tokens: u32) -> Result<Self> {
        if num_layers == 0 {
            return Err(Error::from_reason(
                "SsdKvPreflight::prepare_empty_multi: num_layers must be > 0".to_string(),
            ));
        }
        validate_max_aggregate_tokens(max_aggregate_tokens, "SsdKvPreflight::prepare_empty_multi")?;
        let max_tokens = max_aggregate_tokens.min(SSD_KV_MAX_CONTEXT_TOKENS);
        let max_logical_blocks = max_tokens.div_ceil(SSD_KV_PAGE_TOKENS as u32);
        let agg_blocks = max_aggregate_tokens.div_ceil(SSD_KV_PAGE_TOKENS as u32);
        let virtual_capacity_blocks = round_up_virtual_blocks(agg_blocks)?;
        let num_idx_pages = virtual_capacity_blocks / (SSD_KV_INDEX_ROWS_PER_PAGE as u32);
        let staged_index_dtype = default_ssd_kv_index_dtype();
        let swap_file = Arc::new(SwapFile::create(
            num_layers,
            virtual_capacity_blocks,
            num_idx_pages,
            SsdKvFormat::Int8,
            staged_index_dtype,
        )?);
        let writer = WriteBehind::new(Arc::clone(&swap_file))?;
        let readers = ReadPool::new()?;
        Ok(Self {
            readers,
            writer,
            swap_file,
            format: SsdKvFormat::Int8,
            staged_index_dtype,
            num_layers,
            max_tokens,
            max_logical_blocks,
            virtual_capacity_blocks,
            num_idx_pages,
            seq_tokens: 0,
            staged_seqs: Vec::new(),
        })
    }

    /// Validate geometry, create an unlinked swap file (`Int8` default), and
    /// spawn async write-behind and parallel read workers with zero GPU memory
    /// allocation.
    pub fn prepare_empty(num_layers: usize, max_tokens: u32) -> Result<Self> {
        Self::prepare_empty_with_format(num_layers, max_tokens, SsdKvFormat::Int8)
    }

    /// Spawn async write-behind and parallel read workers on an existing
    /// [`SsdKvStaging`] snapshot with zero GPU memory allocation.
    pub fn from_staging(staging: SsdKvStaging) -> Result<Self> {
        let writer = WriteBehind::new(Arc::clone(&staging.swap_file))?;
        let readers = ReadPool::new()?;
        Ok(Self {
            readers,
            writer,
            swap_file: staging.swap_file,
            format: staging.format,
            staged_index_dtype: staging.staged_index_dtype,
            num_layers: staging.num_layers,
            max_tokens: staging.max_tokens,
            max_logical_blocks: staging.max_logical_blocks,
            virtual_capacity_blocks: staging.virtual_capacity_blocks,
            num_idx_pages: staging.num_idx_pages,
            seq_tokens: staging.seq_tokens,
            staged_seqs: staging.staged_seqs,
        })
    }
}

// ============================================================================
// Virtual 256-Block Slab Allocator & Per-Sequence Registry
// ============================================================================

pub const MAX_CONCURRENT_SEQS: usize = 64;
const _: () = assert!(MAX_CONCURRENT_SEQS <= 64);

/// Virtual 256-block slab allocator backing concurrent sequences inside [`SsdKvPool`].
///
/// Each slab covers:
/// - `256` 4-token KV blocks (`1,024` tokens)
/// - `32` 8-row index pages (`256 / 8`)
/// - exact `1 MiB` (`256 * 4,096 B`) KV/layer on SSD (`64 × 16 KiB` aligned pages)
struct SlabAllocator {
    total_slabs: u32,
    free_slabs: Vec<u32>,
}

impl SlabAllocator {
    fn new(virtual_capacity_blocks: u32) -> Self {
        debug_assert!(virtual_capacity_blocks.is_multiple_of(SSD_KV_SLAB_BLOCKS as u32));
        let total_slabs = virtual_capacity_blocks / (SSD_KV_SLAB_BLOCKS as u32);
        Self {
            total_slabs,
            free_slabs: (0..total_slabs).rev().collect(),
        }
    }

    fn alloc_n(&mut self, count: usize) -> Option<Vec<u32>> {
        if self.free_slabs.len() < count {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(slab) = self.free_slabs.pop() {
                out.push(slab);
            }
        }
        Some(out)
    }

    fn alloc_specific(&mut self, requested: &[u32]) -> Result<()> {
        for &slab in requested {
            if slab >= self.total_slabs {
                return Err(Error::from_reason(format!(
                    "SlabAllocator::alloc_specific: slab {slab} >= total_slabs {}",
                    self.total_slabs
                )));
            }
        }
        let mut positions = Vec::with_capacity(requested.len());
        for &slab in requested {
            let Some(pos) = self.free_slabs.iter().position(|&s| s == slab) else {
                return Err(Error::from_reason(format!(
                    "SlabAllocator::alloc_specific: slab {slab} is already allocated"
                )));
            };
            if positions.contains(&pos) {
                return Err(Error::from_reason(format!(
                    "SlabAllocator::alloc_specific: duplicate slab {slab}"
                )));
            }
            positions.push(pos);
        }
        positions.sort_unstable_by(|a, b| b.cmp(a));
        for pos in positions {
            self.free_slabs.remove(pos);
        }
        Ok(())
    }

    fn free_all(&mut self, slabs: &[u32]) {
        for &slab in slabs.iter().rev() {
            debug_assert!(slab < self.total_slabs);
            self.free_slabs.push(slab);
        }
    }

    fn reset(&mut self) {
        self.free_slabs.clear();
        self.free_slabs.extend((0..self.total_slabs).rev());
    }

    #[inline]
    fn allocated_slabs(&self) -> usize {
        (self.total_slabs as usize).saturating_sub(self.free_slabs.len())
    }

    #[inline]
    fn free_slabs_count(&self) -> usize {
        self.free_slabs.len()
    }
}

struct SsdSeqState {
    #[allow(dead_code)]
    seq_id: u32,
    #[allow(dead_code)]
    seq_slot: u16,
    salt: u64,
    tokens: Vec<u32>,
    /// Maps seq-local `slab_idx` -> `global_slab` (`0..total_slabs`).
    virtual_slabs: Vec<u32>,
    /// Per-QSA-layer seq-local residency bitmap `[num_layers][virtual_slabs.len() * 8]`.
    resident_bits: Vec<Vec<u32>>,
    /// Per-QSA-layer cold-block flag for this sequence.
    evicted_any: Vec<bool>,
    /// Seq-local 8-row index page -> global index page (`global_slab * 32 + sub_page`).
    index_block_table: Vec<i32>,
    /// Cached `[1, pages]` Int32 `MxArray` view of `index_block_table[..pages]`,
    /// keyed by `pages = effective_blocks().div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE).min(index_block_table.len())`.
    cached_index_bt: Option<(usize, MxArray)>,
    /// Highest materialized seq-local block count (from tokens, writes, or staging).
    materialized_blocks: usize,
}

impl SsdSeqState {
    fn new(seq_id: u32, seq_slot: u16, salt: u64, num_layers: usize) -> Self {
        Self {
            seq_id,
            seq_slot,
            salt,
            tokens: Vec::new(),
            virtual_slabs: Vec::new(),
            resident_bits: (0..num_layers).map(|_| Vec::new()).collect(),
            evicted_any: vec![false; num_layers],
            index_block_table: Vec::new(),
            cached_index_bt: None,
            materialized_blocks: 0,
        }
    }

    #[inline]
    fn effective_blocks(&self) -> usize {
        self.materialized_blocks
            .max(self.tokens.len().div_ceil(SSD_KV_PAGE_TOKENS))
    }

    #[inline]
    fn local_to_global(&self, local_b: usize) -> Option<u32> {
        let slab_idx = local_b / SSD_KV_SLAB_BLOCKS;
        let sub = local_b % SSD_KV_SLAB_BLOCKS;
        self.virtual_slabs
            .get(slab_idx)
            .map(|&global_slab| global_slab * (SSD_KV_SLAB_BLOCKS as u32) + (sub as u32))
    }

    #[inline]
    fn set_resident_bit(&mut self, layer: usize, local_b: usize) {
        let word = local_b >> 5;
        if let Some(slot) = self.resident_bits[layer].get_mut(word) {
            *slot |= 1u32 << (local_b & 31);
        }
    }

    #[inline]
    fn clear_resident_bit(&mut self, layer: usize, local_b: usize) {
        let word = local_b >> 5;
        if let Some(slot) = self.resident_bits[layer].get_mut(word) {
            *slot &= !(1u32 << (local_b & 31));
        }
    }

    fn append_slabs(&mut self, new_slabs: &[u32]) {
        const WORDS_PER_SLAB: usize = SSD_KV_SLAB_BLOCKS / 32;
        self.virtual_slabs.extend_from_slice(new_slabs);
        for bits in &mut self.resident_bits {
            bits.resize(bits.len() + new_slabs.len() * WORDS_PER_SLAB, 0);
        }
        self.index_block_table
            .reserve(new_slabs.len() * SSD_KV_SLAB_INDEX_PAGES);
        for &gslab in new_slabs {
            let base_page = (gslab as i32) * (SSD_KV_SLAB_INDEX_PAGES as i32);
            for sub in 0..(SSD_KV_SLAB_INDEX_PAGES as i32) {
                self.index_block_table.push(base_page + sub);
            }
        }
        self.cached_index_bt = None;
    }
}

/// Zero-allocation result of [`SsdKvPool::prepare_write_single_seq`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleWritePlan {
    pub seq_id: u32,
    /// Flat physical token slot (`hot_slot * 4 + (pos % 4)`).
    pub slot: i32,
    /// Seq-local 4-token logical block (`pos / 4`).
    pub local_block: u32,
    /// Physical GPU hot slot (`0..hot_slots`).
    pub hot_slot: u32,
}

/// Result of [`SsdKvPool::prepare_write_seq`] or one lane of
/// [`SsdKvPool::prepare_write_batch`].
#[derive(Debug, Clone)]
pub struct PreparedWrite {
    pub seq_id: u32,
    /// Flat physical token slots (`phys_hot_slot * 4 + (pos % 4)`) for
    /// `write_start..write_start + write_count`.
    pub slot_mapping: Vec<i32>,
    /// Seq-local logical blocks touched (`write_start / 4 .. (write_start + write_count).div_ceil(4)`).
    pub local_blocks: Vec<u32>,
    /// Corresponding physical GPU hot slots for `local_blocks`.
    pub hot_slots: Vec<u32>,
}

/// Per-lane multi-layer predicted block prefetch request for
/// [`SsdKvPool::begin_async_prefetch_wave_multi`].
pub struct MultiLanePrefetchReq<'a> {
    pub seq_id: u32,
    /// `(qsa_layer, predicted_seq_local_blocks)` pairs for this lane.
    pub layer_requests: &'a [(usize, &'a [u32])],
    /// Total valid seq-local logical blocks for this lane.
    pub total_logical_blocks: usize,
    /// Optional `(write_start_pos, write_token_count)` upcoming write range
    /// for this lane so its write blocks are pinned and any partial cold
    /// frontier block is faulted in the same wave.
    pub write_pos_range: Option<(usize, usize)>,
}

/// Type alias for [`PendingSsdPrefetchWave`] returned by multi-lane prefetch.
pub type PendingPrefetchWave = PendingSsdPrefetchWave;

/// Reusable per-layer `StorageModeShared` Int32 KV block tables `[max_lanes, max_blocks]`
/// supporting O(delta) CPU patching without copying 12 MiB/step to MLX on multi-lane decode.
pub struct SsdKvSharedBlockTables {
    tables: Vec<SsdSharedInt32Table>,
    max_lanes: usize,
    max_blocks: usize,
}

impl SsdKvSharedBlockTables {
    pub fn new(num_layers: usize, max_lanes: usize, max_blocks: usize) -> Result<Self> {
        if num_layers == 0 {
            return Err(Error::from_reason(
                "SsdKvSharedBlockTables::new: num_layers must be > 0",
            ));
        }
        let mut tables = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            tables.push(
                SsdSharedInt32Table::new(max_lanes, max_blocks, -1).map_err(Error::from_reason)?,
            );
        }
        Ok(Self {
            tables,
            max_lanes,
            max_blocks,
        })
    }

    pub fn max_lanes(&self) -> usize {
        self.max_lanes
    }

    pub fn max_blocks(&self) -> usize {
        self.max_blocks
    }

    /// O(1) patch of one `(layer, lane, local_block)` entry.
    ///
    /// # Safety
    ///
    /// Caller MUST guarantee no in-flight GPU work reads `layer`'s table while patching.
    pub unsafe fn patch_slot(
        &self,
        layer: usize,
        lane: usize,
        local_block: usize,
        hot_slot: i32,
    ) -> Result<()> {
        let table = self.tables.get(layer).ok_or_else(|| {
            Error::from_reason(format!(
                "SsdKvSharedBlockTables::patch_slot: layer {layer} out of range"
            ))
        })?;
        // SAFETY: Caller upholds GPU quiescence and exclusive write access.
        unsafe { table.set(lane, local_block, hot_slot) }.map_err(Error::from_reason)
    }

    /// Populate one lane row in `layer` directly from `pool`'s current mapping for `seq_id`.
    ///
    /// # Safety
    ///
    /// Caller MUST guarantee GPU quiescence for `layer`'s table while writing `lane`.
    pub unsafe fn sync_lane(
        &self,
        layer: usize,
        lane: usize,
        pool: &SsdKvPool,
        seq_id: u32,
        active_cols: usize,
    ) -> Result<()> {
        let table = self.tables.get(layer).ok_or_else(|| {
            Error::from_reason(format!(
                "SsdKvSharedBlockTables::sync_lane: layer {layer} out of range"
            ))
        })?;
        if active_cols > self.max_blocks {
            return Err(Error::from_reason(format!(
                "SsdKvSharedBlockTables::sync_lane: active_cols {active_cols} > max_blocks {}",
                self.max_blocks
            )));
        }
        let seq = pool.seq_ref(seq_id, "SsdKvSharedBlockTables::sync_lane")?;
        let state = pool.layers.get(layer).ok_or_else(|| {
            Error::from_reason(format!(
                "SsdKvSharedBlockTables::sync_lane: layer {layer} out of range"
            ))
        })?;
        let seq_blocks = seq.effective_blocks().min(active_cols);
        for local_b in 0..seq_blocks {
            let slot = seq
                .local_to_global(local_b)
                .map_or(-1, |gb| state.global_to_slot[gb as usize]);
            // SAFETY: Caller upholds GPU quiescence.
            unsafe { table.set(lane, local_b, slot) }.map_err(Error::from_reason)?;
        }
        if seq_blocks < active_cols {
            // SAFETY: Caller upholds GPU quiescence.
            unsafe { table.fill_row_range(lane, seq_blocks, active_cols, -1) }
                .map_err(Error::from_reason)?;
        }
        Ok(())
    }

    /// Zero-copy MLX Int32 view `[active_lanes, active_cols]` for `layer`.
    pub fn view(&self, layer: usize, active_lanes: usize, active_cols: usize) -> Result<MxArray> {
        let table = self.tables.get(layer).ok_or_else(|| {
            Error::from_reason(format!(
                "SsdKvSharedBlockTables::view: layer {layer} out of range"
            ))
        })?;
        if active_cols > self.max_blocks {
            return Err(Error::from_reason(format!(
                "SsdKvSharedBlockTables::view: active_cols {active_cols} > max_blocks {}",
                self.max_blocks
            )));
        }
        let raw = table.array_raw(active_lanes).map_err(Error::from_reason)?;
        let full = MxArray::from_handle(raw, "ssd_kv_shared_block_table")?;
        if active_cols == self.max_blocks {
            Ok(full)
        } else {
            full.slice_axis(1, 0, active_cols as i64)
        }
    }
}

// ============================================================================
// LayerSlots & SsdKvPool
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvictPolicy {
    Clock,
    Lru,
}

impl EvictPolicy {
    fn from_env() -> Self {
        match std::env::var("MLX_QWEN4_SSD_KV_EVICT")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some(v) if v.eq_ignore_ascii_case("clock") => Self::Clock,
            _ => Self::Lru,
        }
    }
}

/// Maximum queued O(delta) patches per layer before falling back to a single
/// full row sync on the next quiescent call (keeps delta memory strictly bounded).
const SHARED_BT_MAX_DIRTY_ENTRIES: usize = 4096;

fn shared_bt_target_dims(
    active_lanes: usize,
    needed_blocks: usize,
    max_seq_blocks: usize,
    cur_rows: usize,
    cur_cols: usize,
) -> (usize, usize) {
    let cap_lanes = if cur_rows >= active_lanes {
        cur_rows
    } else {
        active_lanes
            .next_power_of_two()
            .clamp(active_lanes, MAX_CONCURRENT_SEQS)
    };
    let cap_blocks = if cur_cols >= needed_blocks {
        cur_cols
    } else if needed_blocks <= 64 {
        64usize.min(max_seq_blocks).max(needed_blocks)
    } else if needed_blocks < 128 {
        127usize.min(max_seq_blocks).max(needed_blocks)
    } else {
        needed_blocks
            .next_multiple_of(SSD_KV_SLAB_BLOCKS)
            .min(max_seq_blocks)
            .max(needed_blocks)
    };
    (cap_lanes, cap_blocks)
}

struct LayerSharedBt {
    table: Option<SsdSharedInt32Table>,
    /// Active `seq_id` order currently materialized in rows `0..cached_seq_ids.len()`.
    cached_seq_ids: Vec<u32>,
    /// Exact `seq.effective_blocks()` prefix mirrored in each cached row
    /// (`cached_seq_blocks.len() == cached_seq_ids.len()`).
    /// Invariant: every column `c >= cached_seq_blocks[lane]` in `table` holds `-1`.
    cached_seq_blocks: Vec<usize>,
    /// Exclusive upper bound on columns ever written with a non-`-1` entry per row
    /// (`row_valid_cols.len() == table.rows()`). Invariant: every column
    /// `c >= row_valid_cols[row]` in `table` holds `-1`.
    row_valid_cols: Vec<usize>,
    /// Queued O(delta) `(lane_idx, local_block, hot_slot)` updates inside
    /// `0..cached_seq_blocks[lane]` for `cached_seq_ids`.
    dirty_entries: Vec<(u16, u32, i32)>,
    /// Forces a full sync of all active lanes before reusing `table`.
    full_sync_needed: bool,
    /// True after a zero-copy `MxArray` view of `table` has been handed out
    /// (or `record_kv_reader` ran while `table.is_some()`), until either a
    /// checked GPU sync confirms completion OR a tracked `record_kv_reader`
    /// completes and `table.is_uniquely_owned()` proves Metal released the buffer.
    gpu_read_in_flight: bool,
    /// True once `record_kv_reader` attached a GPU completion handle to the
    /// currently in-flight shared block table view.
    reader_recorded: bool,
    /// True after `lanes_kv_block_table_shared` returned a shared view and
    /// before the next `record_kv_reader` attaches its output handle (reset to
    /// `false` on dense fallback so dense readers stay isolated from
    /// `pending_bt_readers`).
    expecting_reader: bool,
    /// Unevaluated attention output handles that actually read `self.table`
    /// (distinct from `LayerSlots::pending_readers` so private dense-fallback
    /// dispatches never keep shared-table O(delta) patching blocked).
    pending_bt_readers: Vec<MxArray>,
    /// Stream on which `table` was read (`None` if not in flight).
    read_stream: Option<crate::stream::Stream>,
    /// Additional streams that also read `table` before the next sync.
    extra_read_streams: Vec<crate::stream::Stream>,
}

impl LayerSharedBt {
    fn new() -> Self {
        Self {
            table: None,
            cached_seq_ids: Vec::new(),
            cached_seq_blocks: Vec::new(),
            row_valid_cols: Vec::new(),
            dirty_entries: Vec::new(),
            full_sync_needed: true,
            gpu_read_in_flight: false,
            reader_recorded: false,
            expecting_reader: false,
            pending_bt_readers: Vec::new(),
            read_stream: None,
            extra_read_streams: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.table = None;
        self.cached_seq_ids.clear();
        self.cached_seq_blocks.clear();
        self.row_valid_cols.clear();
        self.dirty_entries.clear();
        self.full_sync_needed = true;
        self.gpu_read_in_flight = false;
        self.reader_recorded = false;
        self.expecting_reader = false;
        self.pending_bt_readers.clear();
        self.read_stream = None;
        self.extra_read_streams.clear();
    }

    #[inline]
    fn mark_full_sync_needed(&mut self) {
        self.dirty_entries.clear();
        self.full_sync_needed = true;
    }

    #[inline]
    fn invalidate_if_seq_cached(&mut self, seq_id: u32) {
        if self.table.is_some() && !self.full_sync_needed && self.cached_seq_ids.contains(&seq_id) {
            self.mark_full_sync_needed();
        }
    }

    #[inline]
    fn note_read_stream(&mut self, stream: crate::stream::Stream) {
        self.gpu_read_in_flight = true;
        match self.read_stream {
            None => self.read_stream = Some(stream),
            Some(prev) if stream_eq(prev, stream) => {}
            Some(_) => {
                if !self
                    .extra_read_streams
                    .iter()
                    .any(|&s| stream_eq(s, stream))
                {
                    self.extra_read_streams.push(stream);
                }
            }
        }
    }

    #[inline]
    fn mark_view_handed_out(&mut self, stream: crate::stream::Stream) {
        self.note_read_stream(stream);
        self.reader_recorded = false;
        self.expecting_reader = true;
    }

    #[inline]
    fn clear_gpu_read_in_flight(&mut self) {
        self.gpu_read_in_flight = false;
        self.reader_recorded = false;
        self.expecting_reader = false;
        self.pending_bt_readers.clear();
        self.read_stream = None;
        self.extra_read_streams.clear();
    }

    #[inline]
    fn record_delta(&mut self, seq_id: u32, local_block: usize, hot_slot: i32) {
        let Some(table) = self.table.as_ref() else {
            return;
        };
        if self.full_sync_needed || local_block >= table.cols() {
            return;
        }
        let Ok(local_b_u32) = u32::try_from(local_block) else {
            self.mark_full_sync_needed();
            return;
        };
        for (lane_idx, &cached_id) in self.cached_seq_ids.iter().enumerate() {
            if cached_id == seq_id {
                // Mirror deltas inside the row's already-visible extent
                // `0..cached_seq_blocks[lane_idx]`. Slots mapped ahead of
                // `effective_blocks()` (e.g. a prefetched upcoming write page)
                // are picked up automatically when `effective_blocks()` grows,
                // keeping trailing columns strictly `-1`.
                let visible_cols = self.cached_seq_blocks.get(lane_idx).copied().unwrap_or(0);
                if local_block >= visible_cols {
                    continue;
                }
                if self.dirty_entries.len() >= SHARED_BT_MAX_DIRTY_ENTRIES {
                    self.mark_full_sync_needed();
                    return;
                }
                self.dirty_entries
                    .push((lane_idx as u16, local_b_u32, hot_slot));
            }
        }
    }

    fn make_view(&self, active_lanes: usize) -> Result<MxArray> {
        let table = self.table.as_ref().ok_or_else(|| {
            Error::from_reason("LayerSharedBt::make_view: shared table is not allocated")
        })?;
        let raw = table.array_raw(active_lanes).map_err(Error::from_reason)?;
        // Always return the full `[active_lanes, cap_blocks]` Metal buffer view
        // directly for BOTH `active_lanes == 1` and `active_lanes > 1` (strictly
        // row-contiguous, stride `[cap_blocks, 1]`, ZERO lazy Slice graph node
        // on solo decode and ZERO GPU repack copy in `ensure_paged_qsa_contiguous_ref`!).
        // Trailing columns `[seq.effective_blocks()..cap_blocks]` are guaranteed `-1`,
        // and all callers pass `bt_logical_cols` to `paged_qsa_attention`.
        MxArray::from_handle(raw, "ssd_kv_shared_block_table")
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ResidencyBonusConfig {
    Disabled,
    Adaptive { base_scale: f32 },
}

impl ResidencyBonusConfig {
    fn parse(raw: Option<&str>) -> Self {
        let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::Adaptive { base_scale: 0.0 };
        };
        if s.eq_ignore_ascii_case("auto") {
            return Self::Adaptive { base_scale: 0.0 };
        }
        if s.eq_ignore_ascii_case("off")
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("none")
        {
            return Self::Disabled;
        }
        if let Ok(v) = s.parse::<f32>()
            && v.is_finite()
        {
            if v <= 0.0 {
                return Self::Disabled;
            }
            return Self::Adaptive { base_scale: v };
        }
        Self::Adaptive { base_scale: 0.0 }
    }

    fn from_env() -> Self {
        let raw = std::env::var("MLX_QWEN4_SSD_KV_RESIDENCY_BONUS").ok();
        Self::parse(raw.as_deref())
    }
}

/// Persistent CUDA device `bt` & `res_bits` view + delta patch tracker for a
/// single QSA layer. Avoids re-uploading the full `[1, total_blocks]` Int32
/// block table (64 KiB at 64K ctx) on every decode step by coalescing tiny
/// per-block delta patches into the layer's KV slot H2D batch.
#[cfg(not(target_os = "macos"))]
struct MetaDeviceState {
    bt_view: Option<MxArray>,
    res_view: Option<MxArray>,
    dirty_bt_blocks: Vec<u32>,
    meta_full_sync: bool,
}

#[cfg(not(target_os = "macos"))]
fn collect_meta_patch_runs<'a>(
    global_to_slot: &'a [i32],
    resident_bits: &'a [u32],
    meta: &mut MetaDeviceState,
) -> (Vec<(u32, &'a [i32])>, Vec<(u32, &'a [u32])>) {
    if meta.meta_full_sync {
        return (vec![(0u32, global_to_slot)], vec![(0u32, resident_bits)]);
    }
    if meta.dirty_bt_blocks.is_empty() {
        return (Vec::new(), Vec::new());
    }
    meta.dirty_bt_blocks.sort_unstable();
    meta.dirty_bt_blocks.dedup();
    let mut bt_runs: Vec<(u32, &'a [i32])> = Vec::new();
    let mut run_start = meta.dirty_bt_blocks[0];
    let mut run_end = run_start + 1;
    for &b in &meta.dirty_bt_blocks[1..] {
        if b == run_end {
            run_end += 1;
        } else {
            bt_runs.push((
                run_start,
                &global_to_slot[run_start as usize..run_end as usize],
            ));
            run_start = b;
            run_end = b + 1;
        }
    }
    bt_runs.push((
        run_start,
        &global_to_slot[run_start as usize..run_end as usize],
    ));

    let mut res_runs: Vec<(u32, &'a [u32])> = Vec::new();
    let mut w_start = meta.dirty_bt_blocks[0] >> 5;
    let mut w_end = w_start + 1;
    for &b in &meta.dirty_bt_blocks[1..] {
        let w = b >> 5;
        if w < w_end {
            continue;
        } else if w == w_end {
            w_end += 1;
        } else {
            res_runs.push((w_start, &resident_bits[w_start as usize..w_end as usize]));
            w_start = w;
            w_end = w + 1;
        }
    }
    res_runs.push((w_start, &resident_bits[w_start as usize..w_end as usize]));
    (bt_runs, res_runs)
}
struct LayerSlots {
    global_to_slot: Vec<i32>,
    slot_to_global: Vec<i32>,
    /// Exact count of occupied hot slots (`slot_to_global[s] >= 0`), maintained in O(1).
    occupied_count: usize,
    on_disk: Vec<u8>,
    /// Compact resident host-RAM exact F32 scale sidecar (`16` f32s = `64` B per
    /// virtual block: `[0..8]` K scales, `[8..16]` V scales).
    scales_sidecar: Vec<f32>,
    dirty: Vec<u8>,
    referenced: Vec<u8>,
    pinned: Vec<u8>,
    /// Exact list of occupied slots with `pinned[s] == 1` for O(`pinned_ones.len()`)
    /// `unpin_layer` and O(1) `unpinned_occupied()` calculation.
    pinned_ones: Vec<u32>,
    reserved_count: usize,
    free_slots: Vec<u32>,
    clock_hand: usize,
    lru_prev: Vec<i32>,
    lru_next: Vec<i32>,
    lru_head: i32,
    lru_tail: i32,
    evicted_any: bool,
    current_kv_views: Option<(MxArray, MxArray, Option<(MxArray, MxArray)>)>,
    pending_writers: Vec<MxArray>,
    submitted_writers: Vec<MxArray>,
    pending_readers: Vec<MxArray>,
    index_array: Option<MxArray>,
    index_dirty: bool,
    sync_forced: bool,
    gpu_busy: bool,
    submitted_stream: Option<crate::stream::Stream>,
    extra_streams: Vec<crate::stream::Stream>,
    price: f32,
    shared_bt: LayerSharedBt,
    /// Global residency bitmap mirrored into persistent CUDA device `res_bits` plane.
    #[cfg(not(target_os = "macos"))]
    resident_bits: Vec<u32>,
    /// Persistent device `bt` + `res_bits` view and delta patch list on CUDA.
    #[cfg(not(target_os = "macos"))]
    meta_device: Mutex<MetaDeviceState>,
}

#[inline]
fn stream_eq(a: crate::stream::Stream, b: crate::stream::Stream) -> bool {
    a.inner.index == b.inner.index && a.inner.device_type == b.inner.device_type
}

#[inline]
fn active_gpu_stream() -> crate::stream::Stream {
    crate::stream::Stream::default(crate::accelerator::default_stream_device())
}

#[inline]
fn note_layer_stream(state: &mut LayerSlots, stream: crate::stream::Stream) {
    match state.submitted_stream {
        None => state.submitted_stream = Some(stream),
        Some(prev) if stream_eq(prev, stream) => {}
        Some(_) => {
            // Layer touched by multiple GPU streams: require a full
            // multi-stream `sync_all_layers_gpu` before clearing `gpu_busy`.
            state.sync_forced = true;
            if !state.extra_streams.iter().any(|&s| stream_eq(s, stream)) {
                state.extra_streams.push(stream);
            }
        }
    }
}

fn collect_recorded_streams(layers: &[LayerSlots]) -> Vec<crate::stream::Stream> {
    let mut streams = Vec::new();
    let mut push_unique = |stream: crate::stream::Stream| {
        if !streams.iter().any(|&s| stream_eq(s, stream)) {
            streams.push(stream);
        }
    };
    for state in layers {
        if let Some(stream) = state.submitted_stream {
            push_unique(stream);
        }
        for &stream in &state.extra_streams {
            push_unique(stream);
        }
        if let Some(stream) = state.shared_bt.read_stream {
            push_unique(stream);
        }
        for &stream in &state.shared_bt.extra_read_streams {
            push_unique(stream);
        }
    }
    streams
}

impl LayerSlots {
    fn new(hot_slots: u32, virtual_capacity_blocks: u32, format: SsdKvFormat) -> Self {
        let hot = hot_slots as usize;
        let max_b = virtual_capacity_blocks as usize;
        let scale_len = if format == SsdKvFormat::Int8 {
            max_b * SSD_KV_SCALE_COUNT_PER_SLOT
        } else {
            0
        };
        Self {
            global_to_slot: vec![-1; max_b],
            slot_to_global: vec![-1; hot],
            occupied_count: 0,
            on_disk: vec![0; max_b],
            scales_sidecar: vec![0.0f32; scale_len],
            dirty: vec![0; hot],
            referenced: vec![0; hot],
            pinned: vec![0; hot],
            pinned_ones: Vec::new(),
            reserved_count: 0,
            free_slots: (0..hot_slots).rev().collect(),
            clock_hand: 0,
            lru_prev: vec![-1; hot],
            lru_next: vec![-1; hot],
            lru_head: -1,
            lru_tail: -1,
            evicted_any: false,
            current_kv_views: None,
            pending_writers: Vec::new(),
            submitted_writers: Vec::new(),
            pending_readers: Vec::new(),
            index_array: None,
            index_dirty: false,
            sync_forced: false,
            gpu_busy: false,
            submitted_stream: None,
            extra_streams: Vec::new(),
            price: 0.0,
            shared_bt: LayerSharedBt::new(),
            #[cfg(not(target_os = "macos"))]
            resident_bits: vec![0u32; max_b.div_ceil(32)],
            #[cfg(not(target_os = "macos"))]
            meta_device: Mutex::new(MetaDeviceState {
                bt_view: None,
                res_view: None,
                dirty_bt_blocks: Vec::new(),
                meta_full_sync: true,
            }),
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[inline]
    fn mark_bt_dirty_block(&mut self, block: usize) {
        let meta = self
            .meta_device
            .get_mut()
            .unwrap_or_else(|e| e.into_inner());
        if !meta.meta_full_sync {
            if meta.dirty_bt_blocks.len() >= 256 {
                meta.dirty_bt_blocks.clear();
                meta.meta_full_sync = true;
            } else {
                meta.dirty_bt_blocks.push(block as u32);
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[inline]
    fn set_global_resident_bit(&mut self, block: usize) {
        self.resident_bits[block >> 5] |= 1u32 << (block & 31);
        self.mark_bt_dirty_block(block);
    }

    #[cfg(not(target_os = "macos"))]
    #[inline]
    fn clear_global_resident_bit(&mut self, block: usize) {
        self.resident_bits[block >> 5] &= !(1u32 << (block & 31));
        self.mark_bt_dirty_block(block);
    }

    #[inline]
    fn mark_meta_full_sync(&mut self, drop_views: bool) {
        #[cfg(target_os = "macos")]
        {
            let _ = drop_views;
        }
        #[cfg(not(target_os = "macos"))]
        {
            let meta = self
                .meta_device
                .get_mut()
                .unwrap_or_else(|e| e.into_inner());
            meta.dirty_bt_blocks.clear();
            meta.meta_full_sync = true;
            if drop_views {
                meta.bt_view = None;
                meta.res_view = None;
            }
        }
    }

    /// Pin an occupied slot (`pinned: 0 -> 1`) and record it in `pinned_ones`
    /// only on the `0 -> 1` transition so `unpin_all_ones` and `unpinned_occupied`
    /// stay exact in O(`pinned_ones.len()`) / O(1).
    #[inline]
    fn set_pin_one(&mut self, slot: u32) {
        let s = slot as usize;
        debug_assert!(
            self.slot_to_global[s] >= 0,
            "LayerSlots::set_pin_one called on unmapped slot {slot}"
        );
        debug_assert_ne!(
            self.pinned[s], 2,
            "LayerSlots::set_pin_one called on reserved slot {slot}"
        );
        if self.pinned[s] == 0 {
            self.pinned[s] = 1;
            self.pinned_ones.push(slot);
        }
    }

    /// Unpin every `pinned == 1` slot in O(`pinned_ones.len()`), leaving
    /// reserved (`pinned == 2`) slots intact.
    #[inline]
    fn unpin_all_ones(&mut self) {
        for slot in self.pinned_ones.drain(..) {
            let s = slot as usize;
            if self.pinned[s] == 1 {
                self.pinned[s] = 0;
            }
        }
        debug_assert!(
            !self.pinned.contains(&1),
            "LayerSlots::unpin_all_ones left a stray pinned==1 slot"
        );
    }

    /// Exact count of occupied slots with `pinned == 0` in O(1).
    /// Invariant: `pinned[s] == 1` holds ONLY on occupied slots (each present
    /// once in `pinned_ones`), and `pinned[s] == 2` outside active eviction
    /// selection holds ONLY on unmapped reserved slots (`slot_to_global[s] == -1`).
    #[inline]
    fn unpinned_occupied(&self) -> usize {
        debug_assert_eq!(
            self.occupied_count,
            self.slot_to_global.iter().filter(|&&g| g >= 0).count(),
            "LayerSlots::occupied_count drifted"
        );
        debug_assert_eq!(
            self.pinned_ones.len(),
            self.pinned.iter().filter(|&&p| p == 1).count(),
            "LayerSlots::pinned_ones len drifted from pinned==1 count"
        );
        debug_assert!(
            self.pinned_ones
                .iter()
                .all(|&slot| self.pinned[slot as usize] == 1
                    && self.slot_to_global[slot as usize] >= 0),
            "LayerSlots::pinned_ones contains non-pinned or unmapped slot"
        );
        let exact = self.occupied_count.saturating_sub(self.pinned_ones.len());
        debug_assert_eq!(
            exact,
            self.slot_to_global
                .iter()
                .zip(self.pinned.iter())
                .filter(|&(&g, &p)| g >= 0 && p == 0)
                .count(),
            "LayerSlots::unpinned_occupied drifted"
        );
        exact
    }

    /// Clear ONLY hot-slot mappings, LRU links, pins, and free list while
    /// preserving `on_disk`, `scales_sidecar`, `index_array`, and `price`.
    fn clear_hot_slots_preserving_disk(&mut self, hot_slots: u32) {
        self.global_to_slot.fill(-1);
        self.slot_to_global.fill(-1);
        self.occupied_count = 0;
        self.dirty.fill(0);
        self.referenced.fill(0);
        self.pinned.fill(0);
        self.pinned_ones.clear();
        self.reserved_count = 0;
        self.free_slots.clear();
        self.free_slots.extend((0..hot_slots).rev());
        self.clock_hand = 0;
        self.lru_prev.fill(-1);
        self.lru_next.fill(-1);
        self.lru_head = -1;
        self.lru_tail = -1;
        self.current_kv_views = None;
        self.shared_bt.mark_full_sync_needed();
        #[cfg(not(target_os = "macos"))]
        {
            self.resident_bits.fill(0);
        }
        self.mark_meta_full_sync(false);
    }

    #[inline]
    fn scales_for_block(&self, global_block: usize) -> [f32; SSD_KV_SCALE_COUNT_PER_SLOT] {
        let base = global_block * SSD_KV_SCALE_COUNT_PER_SLOT;
        let mut out = [0.0f32; SSD_KV_SCALE_COUNT_PER_SLOT];
        if base + SSD_KV_SCALE_COUNT_PER_SLOT <= self.scales_sidecar.len() {
            out.copy_from_slice(&self.scales_sidecar[base..base + SSD_KV_SCALE_COUNT_PER_SLOT]);
        }
        out
    }

    #[inline]
    fn set_scales_for_block(
        &mut self,
        global_block: usize,
        scales: &[f32; SSD_KV_SCALE_COUNT_PER_SLOT],
    ) {
        let base = global_block * SSD_KV_SCALE_COUNT_PER_SLOT;
        if base + SSD_KV_SCALE_COUNT_PER_SLOT <= self.scales_sidecar.len() {
            self.scales_sidecar[base..base + SSD_KV_SCALE_COUNT_PER_SLOT].copy_from_slice(scales);
        }
    }

    #[inline]
    fn clear_scales_for_block(&mut self, global_block: usize) {
        let base = global_block * SSD_KV_SCALE_COUNT_PER_SLOT;
        if base + SSD_KV_SCALE_COUNT_PER_SLOT <= self.scales_sidecar.len() {
            self.scales_sidecar[base..base + SSD_KV_SCALE_COUNT_PER_SLOT].fill(0.0);
        }
    }

    #[inline]
    fn lru_remove(&mut self, slot: u32) {
        let s = slot as usize;
        let si = slot as i32;
        let prev = self.lru_prev[s];
        let next = self.lru_next[s];
        if prev == -1 && next == -1 && self.lru_head != si {
            return;
        }
        if prev >= 0 {
            self.lru_next[prev as usize] = next;
        } else {
            self.lru_head = next;
        }
        if next >= 0 {
            self.lru_prev[next as usize] = prev;
        } else {
            self.lru_tail = prev;
        }
        self.lru_prev[s] = -1;
        self.lru_next[s] = -1;
    }

    #[inline]
    fn lru_touch(&mut self, slot: u32) {
        let si = slot as i32;
        if self.lru_head == si {
            return;
        }
        self.lru_remove(slot);
        let s = slot as usize;
        let old_head = self.lru_head;
        self.lru_prev[s] = -1;
        self.lru_next[s] = old_head;
        if old_head >= 0 {
            self.lru_prev[old_head as usize] = si;
        } else {
            self.lru_tail = si;
        }
        self.lru_head = si;
    }

    fn reset(&mut self, hot_slots: u32) {
        self.global_to_slot.fill(-1);
        self.slot_to_global.fill(-1);
        self.occupied_count = 0;
        self.on_disk.fill(0);
        self.scales_sidecar.fill(0.0);
        self.dirty.fill(0);
        self.referenced.fill(0);
        self.pinned.fill(0);
        self.pinned_ones.clear();
        self.reserved_count = 0;
        self.free_slots.clear();
        self.free_slots.extend((0..hot_slots).rev());
        self.clock_hand = 0;
        self.lru_prev.fill(-1);
        self.lru_next.fill(-1);
        self.lru_head = -1;
        self.lru_tail = -1;
        self.evicted_any = false;
        self.current_kv_views = None;
        self.pending_writers.clear();
        self.submitted_writers.clear();
        self.pending_readers.clear();
        self.index_array = None;
        self.index_dirty = false;
        self.sync_forced = false;
        self.gpu_busy = false;
        self.submitted_stream = None;
        self.extra_streams.clear();
        self.price = 0.0;
        self.shared_bt.reset();
        #[cfg(not(target_os = "macos"))]
        {
            self.resident_bits.fill(0);
        }
        self.mark_meta_full_sync(true);
    }
}

/// Active zero-extra-RAM layer-grouped prefill state.
struct LayerPrefillState {
    seq_id: u32,
    width: usize,
    window_slots: u32,
    linear_block_table: MxArray,
    seq_index_block_table: MxArray,
    flushed_layers: Vec<bool>,
}

/// Lifecycle phase of zero-extra-RAM layer-grouped prefill on [`SsdKvPool`].
enum LayerPrefillPhase {
    /// Active layer-grouped prefill using shared window planes.
    Active(LayerPrefillState),
    /// Normal planes were reallocated by `exit_layer_prefill_and_warm`, but
    /// warmup failed or was cancelled before all layers finished. Pool stays
    /// gated against BOTH prefill-window and normal ops until
    /// `abort_layer_prefill()` or `reset()` clears it cleanly.
    WarmIncomplete(u32),
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_PREFILL_CANCEL_AFTER_CHECKS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// RAII guard restoring [`TEST_PREFILL_CANCEL_AFTER_CHECKS`] on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct PrefillCancelAfterChecksGuard(usize);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for PrefillCancelAfterChecksGuard {
    fn drop(&mut self) {
        TEST_PREFILL_CANCEL_AFTER_CHECKS.with(|cell| cell.set(self.0));
    }
}

/// Test-only guard: after `after` passing [`check_prefill_cancelled`] calls on
/// this thread, sets the passed `cancelled` flag to `true` so the very next
/// check cancels deterministically (e.g. mid-group inside `flush_layer_prefill_group`).
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_trip_prefill_cancel_after_checks_for_test(
    after: usize,
) -> PrefillCancelAfterChecksGuard {
    let prev = TEST_PREFILL_CANCEL_AFTER_CHECKS.with(|cell| cell.replace(after));
    PrefillCancelAfterChecksGuard(prev)
}

#[inline]
fn check_prefill_cancelled(cancelled: Option<&AtomicBool>) -> Result<()> {
    if let Some(c) = cancelled {
        if c.load(Ordering::Relaxed) {
            return Err(Error::from_reason("prefill cancelled"));
        }
        #[cfg(any(test, feature = "test-hooks"))]
        TEST_PREFILL_CANCEL_AFTER_CHECKS.with(|cell| {
            let rem = cell.get();
            if rem > 0 {
                let next = rem - 1;
                cell.set(next);
                if next == 0 {
                    c.store(true, Ordering::Relaxed);
                }
            }
        });
    }
    Ok(())
}

static NEXT_SSD_KV_POOL_ID: AtomicU64 = AtomicU64::new(1);

struct PendingWaveLayer {
    mapped: Vec<(u32, u32)>,
    write_slots: Vec<(u32, u32)>,
    num_runs: u64,
    num_blocks: u64,
    predicted_disk_misses: usize,
    committed: bool,
}

/// Multi-layer priority asynchronous SSD prefetch wave returned by
/// [`SsdKvPool::begin_async_prefetch_wave`], committed incrementally per layer
/// via [`SsdKvPool::finish_async_prefetch_wave_layer`], and closed via
/// [`SsdKvPool::finish_async_prefetch_wave`] or
/// [`SsdKvPool::abort_async_prefetch_wave`].
pub struct PendingSsdPrefetchWave {
    pool_id: u64,
    epoch: u64,
    base: usize,
    completion: Option<Arc<WaveCompletion>>,
    layers: Vec<Option<PendingWaveLayer>>,
}

impl PendingSsdPrefetchWave {
    /// Sequence base position tag recorded when this wave was launched.
    pub fn base(&self) -> usize {
        self.base
    }

    /// Whether `layer` was scheduled in this wave and has not yet been committed.
    pub fn has_pending_layer(&self, layer: usize) -> bool {
        self.layers
            .get(layer)
            .and_then(Option::as_ref)
            .is_some_and(|entry| !entry.committed)
    }

    /// Lock-free check of whether all SSD reads for `layer` have completed.
    pub fn is_layer_io_done(&self, layer: usize) -> bool {
        let Some(ref completion) = self.completion else {
            return true;
        };
        completion.aborted.load(Ordering::Acquire)
            || completion
                .layer_remaining
                .get(layer)
                .is_none_or(|rem| rem.load(Ordering::Acquire) == 0)
    }
}

/// Outcome of [`SsdKvPool::reset_cancellable`], distinguishing cancellation
/// observed after GPU sync / `writer.drain()` (before any destructive plane
/// zeroing or layer metadata reset) from GPU sync or async writer I/O errors.
pub enum SsdKvResetOutcome {
    /// Pool was quiesced, zeroed, and reset cleanly for reuse.
    Reset,
    /// `check_cancelled` tripped before destructive plane zeroing or metadata
    /// reset; the pool remains completely intact for its current owner.
    Cancelled(Error),
}

/// Deferred disk-hydration descriptor returned by
/// [`SsdKvPool::allocate_from_preflight`] so callers can drop
/// `pool_growth_lock()` BEFORE reading staged index pages, scales sidecar, and
/// any partial frontier blocks from the swap file.
pub struct SsdKvHydration {
    format: SsdKvFormat,
    staged_index_dtype: MetalDtype,
    staged_seqs: Vec<StagedSeqMeta>,
}

/// Detached background I/O workers (`WriteBehind` + `ReadPool`) split out of
/// [`SsdKvPool`] via [`SsdKvPool::detach_io`] after releasing GPU planes.
///
/// Dropping `SsdKvDetachedIo` shuts down and joins both worker pools so callers
/// can drop GPU planes under `pool_growth_lock()` and join threads strictly
/// OUTSIDE the lock.
pub struct SsdKvDetachedIo {
    // Drop `_readers` BEFORE `_writer` so on Windows all worker read handles
    // close before `_writer` drops the last `Arc<SwapFile>` and unlinks `path`.
    _readers: ReadPool,
    _writer: WriteBehind,
}

/// Coordinator accounting state owned by [`SsdKvPool`], declared AFTER `planes`
/// and `layers` so pool-owned Metal buffers drop BEFORE [`Drop::drop`] checks
/// whether any external MLX view still retains a `LayerSharedBt` Metal buffer
/// across pool teardown (`detach_io` or `Drop`).
struct SsdKvCoordinatorAccounting {
    pool_id: u64,
    /// Fixed normal-mode Metal planes footprint (`planes.allocated_bytes()` at
    /// construction), preserved across layer-grouped prefill so sibling loads
    /// never double-spend headroom that warm exit / abort / reset will reclaim.
    normal_planes_bytes: u64,
    /// Live normal-planes reservation exposed weakly to `cache_limit::coordinator()`.
    planes_reserved_bytes: Arc<AtomicU64>,
    /// Exact sum of physically live `LayerSharedBt` Metal buffers for this pool,
    /// incremented on allocation and decremented inside `KvPoolBytesGuard::drop`
    /// strictly after `MTLBuffer::release()` (including buffers still retained
    /// by external MLX views across replacement, reset, or pool teardown).
    shared_bt_live_bytes: Arc<AtomicU64>,
    /// Registered `PoolCacheLimitGuard` id when attached to the coordinator.
    pool_guard_id: Option<u64>,
    /// Unified-memory ceiling (`memory_plan.ceiling_bytes()`, `0` = uncapped)
    /// enforced under `pool_growth_lock()` before lazily allocating or growing
    /// `LayerSharedBt` Metal buffers.
    memory_ceiling_bytes: u64,
}

impl Drop for SsdKvCoordinatorAccounting {
    fn drop(&mut self) {
        self.planes_reserved_bytes.store(0, Ordering::Release);
        if let Some(guard_id) = self.pool_guard_id
            && self.shared_bt_live_bytes.load(Ordering::Acquire) > 0
        {
            crate::cache_limit::coordinator().handoff_orphaned_pool_bytes(
                guard_id,
                self.pool_id,
                Arc::downgrade(&self.shared_bt_live_bytes),
            );
        }
    }
}

/// SSD-tiered 4-token-block KV swap pool with multi-sequence virtual 256-block
/// slab allocation, cross-sequence shared Clock/LRU eviction, exact 4 KiB
/// NVMe-aligned swap I/O, resident exact F32 scale sidecar, FIFO async
/// write-behind, and persistent parallel `pread` fault-in.
pub struct SsdKvPool {
    pool_id: u64,
    prefetch_epoch: u64,
    active_prefetch: Option<u64>,
    active_wave_job: Option<Arc<ReadJob>>,
    // Drop `readers` BEFORE `writer` and `swap_file` so on Windows all worker
    // read handles are closed before `SwapFile::drop` unlinks `path`.
    readers: ReadPool,
    writer: WriteBehind,
    planes: Arc<SsdKvPlanes>,
    swap_file: Arc<SwapFile>,
    format: SsdKvFormat,
    layers: Vec<LayerSlots>,
    hot_slots: u32,
    max_tokens: u32,
    max_logical_blocks: u32,
    virtual_capacity_blocks: u32,
    index_block_table: MxArray,
    slab_alloc: SlabAllocator,
    /// Bit `seq_slot` is set iff active `seqs[seq_slot]` maps this global slab.
    slab_seq_mask: Vec<u64>,
    /// Sequence-local slab index `k` (identical across every sequence sharing a prefix slab).
    slab_local_idx: Vec<u32>,
    /// Number of active sequences pinning this global slab (`0` = free or unpinned cached).
    slab_refcount: Vec<u32>,
    /// `Some(digest)` once sealed as a strictly immutable 1,024-token prefix slab;
    /// `None` while private/unsealed or free.
    slab_hash: Vec<Option<[u8; 32]>>,
    /// Per-slab monotonic generation counter bumped whenever a slab is allocated,
    /// hydrated, unsealed, freed, reclaimed/evicted, or reset so prefix cells
    /// bind to the exact physical `(global_slab, slab_gen)` lineage.
    slab_gen: Vec<u64>,
    /// Next generation value to assign on slab lifecycle transitions (never 0).
    next_slab_gen: u64,
    /// Multi-lineage index `sealed_digest -> live sealed global_slabs` holding
    /// that digest. Authoritative per-slab sealing lives in `slab_hash[gi]`,
    /// `slab_gen[gi]`, and `slab_local_idx[gi]`; multiple physical slabs may
    /// legally hold the same digest across independent prefix lineages.
    hash_to_slabs: HashMap<[u8; 32], Vec<u32>>,
    /// Exact count of currently sealed physical slabs (`slab_hash[gi].is_some()`).
    sealed_slab_count: usize,
    /// Generation-stamped LRU queue of unpinned sealed slabs (`refcount == 0`).
    /// May contain stale entries from re-pinned slabs; verified against
    /// `in_cached_lru` and `cached_lru_gen` on pop.
    cached_lru: VecDeque<(u32, u64)>,
    /// Latest LRU push generation per global slab.
    cached_lru_gen: Vec<u64>,
    /// Monotonic counter for `cached_lru` generations.
    cached_lru_clock: u64,
    /// Exact membership bitmap for unpinned reclaimable cached slabs.
    in_cached_lru: Vec<bool>,
    /// Exact count of unpinned reclaimable cached slabs (`in_cached_lru` true count).
    cached_unpinned_count: usize,
    /// Monotonically incremented whenever a cached slab is reclaimed or the pool resets.
    slab_eviction_epoch: u64,
    seqs: Vec<Option<SsdSeqState>>,
    seq_id_to_slot: HashMap<u32, u16>,
    free_seq_slots: Vec<u16>,
    seen_stamp: Vec<u32>,
    stamp_counter: u32,
    evict_policy: EvictPolicy,
    cache_bonus: SsdKvCacheBonusConfig,
    layer_prefill: Option<LayerPrefillPhase>,
    /// Declared AFTER `planes`, `layers`, `index_block_table`, and `layer_prefill`
    /// so all pool-owned Metal buffers drop BEFORE teardown checks surviving views.
    coordinator_accounting: SsdKvCoordinatorAccounting,
    gpu_fault: Option<String>,
    planes_corrupted: bool,
    layer_residency_price: Vec<f32>,
    residency_bonus_cfg: ResidencyBonusConfig,
    #[cfg(feature = "test-hooks")]
    injected_commit_sync_error: Option<String>,
    #[cfg(feature = "test-hooks")]
    injected_stream_sync_error: Option<(i32, String)>,
    #[cfg(feature = "test-hooks")]
    last_install_staged_scale_read_ops: u64,
    stats: SsdKvStats,
    last_logged_stats: SsdKvStats,
}

impl SsdKvPool {
    /// Allocate Metal/CUDA [`SsdKvPlanes`], `index_block_table`, and [`LayerSlots`]
    /// from a preflighted [`SsdKvPreflight`] with **zero disk reads** using an
    /// explicit resident index plane dtype (`MetalDtype::Fp8E4M3` or `MetalDtype::BFloat16`).
    pub fn allocate_from_preflight_with_index_dtype(
        mut preflight: SsdKvPreflight,
        hot_slots: u32,
        tokens: Vec<u32>,
        index_dtype: MetalDtype,
    ) -> Result<(Self, Option<SsdKvHydration>)> {
        if hot_slots == 0 {
            return Err(Error::from_reason(
                "SsdKvPool::allocate_from_preflight: hot_slots must be > 0".to_string(),
            ));
        }
        let is_multi_staged = preflight.staged_seqs.len() > 1
            || (preflight.staged_seqs.len() == 1
                && (preflight.staged_seqs[0].seq_id != PRIMARY_SEQ_ID
                    || preflight.staged_seqs[0].cached_only));
        if !is_multi_staged && tokens.len() != preflight.seq_tokens {
            return Err(Error::from_reason(format!(
                "SsdKvPool::allocate_from_preflight: tokens len {} != preflight seq_tokens {}",
                tokens.len(),
                preflight.seq_tokens
            )));
        }

        let planes = Arc::new(
            SsdKvPlanes::new_with_format_and_index_dtype(
                preflight.num_layers,
                hot_slots,
                preflight.num_idx_pages,
                preflight.format,
                index_dtype,
            )
            .map_err(Error::from_reason)?,
        );

        let layers: Vec<LayerSlots> = (0..preflight.num_layers)
            .map(|_| {
                LayerSlots::new(
                    hot_slots,
                    preflight.virtual_capacity_blocks,
                    preflight.format,
                )
            })
            .collect();

        let index_block_table = build_index_block_table(preflight.num_idx_pages)?;
        let total_slabs = (preflight.virtual_capacity_blocks as usize) / SSD_KV_SLAB_BLOCKS;

        let mut staged_seqs = std::mem::take(&mut preflight.staged_seqs);
        if !is_multi_staged && staged_seqs.len() == 1 && staged_seqs[0].tokens.is_empty() {
            staged_seqs[0].tokens = tokens.clone();
        }
        let has_hydration = !staged_seqs.is_empty();
        let hydration = has_hydration.then_some(SsdKvHydration {
            format: preflight.format,
            staged_index_dtype: preflight.staged_index_dtype,
            staged_seqs: staged_seqs.clone(),
        });

        let pool_id = NEXT_SSD_KV_POOL_ID.fetch_add(1, Ordering::Relaxed);
        let initial_allocated_bytes = planes.allocated_bytes();
        let mut pool = Self {
            pool_id,
            prefetch_epoch: 0,
            active_prefetch: None,
            active_wave_job: None,
            readers: preflight.readers,
            writer: preflight.writer,
            planes,
            swap_file: preflight.swap_file,
            format: preflight.format,
            layers,
            hot_slots,
            max_tokens: preflight.max_tokens,
            max_logical_blocks: preflight.max_logical_blocks,
            virtual_capacity_blocks: preflight.virtual_capacity_blocks,
            index_block_table,
            slab_alloc: SlabAllocator::new(preflight.virtual_capacity_blocks),
            slab_seq_mask: vec![0; total_slabs],
            slab_local_idx: vec![0; total_slabs],
            slab_refcount: vec![0; total_slabs],
            slab_hash: vec![None; total_slabs],
            slab_gen: vec![1; total_slabs],
            next_slab_gen: 2,
            hash_to_slabs: HashMap::new(),
            sealed_slab_count: 0,
            cached_lru: VecDeque::new(),
            cached_lru_gen: vec![0; total_slabs],
            cached_lru_clock: 0,
            in_cached_lru: vec![false; total_slabs],
            cached_unpinned_count: 0,
            slab_eviction_epoch: 0,
            seqs: Vec::new(),
            seq_id_to_slot: HashMap::new(),
            free_seq_slots: Vec::new(),
            seen_stamp: vec![0; preflight.virtual_capacity_blocks as usize],
            stamp_counter: 0,
            evict_policy: EvictPolicy::from_env(),
            cache_bonus: SsdKvCacheBonusConfig::from_env(),
            layer_prefill: None,
            coordinator_accounting: SsdKvCoordinatorAccounting {
                pool_id,
                normal_planes_bytes: initial_allocated_bytes,
                planes_reserved_bytes: Arc::new(AtomicU64::new(initial_allocated_bytes)),
                shared_bt_live_bytes: Arc::new(AtomicU64::new(0)),
                pool_guard_id: None,
                memory_ceiling_bytes: 0,
            },
            gpu_fault: None,
            planes_corrupted: false,
            layer_residency_price: vec![0.0f32; preflight.num_layers],
            residency_bonus_cfg: ResidencyBonusConfig::from_env(),
            #[cfg(feature = "test-hooks")]
            injected_commit_sync_error: None,
            #[cfg(feature = "test-hooks")]
            injected_stream_sync_error: None,
            #[cfg(feature = "test-hooks")]
            last_install_staged_scale_read_ops: 0,
            stats: SsdKvStats::default(),
            last_logged_stats: SsdKvStats::default(),
        };

        // Pre-register staged sequences (claiming their slabs + tokens, sharing
        // deduplicated prefix slabs across live sequences) and claim slabs for
        // `cached_only` prefix entries while leaving `on_disk`, `scales_sidecar`,
        // `hash_to_slabs`, and hot slots clean until `hydrate_from_staging` runs
        // outside `pool_growth_lock()`.
        let mut claimed_slabs = vec![false; total_slabs];
        for meta in &staged_seqs {
            if meta.cached_only {
                for &gslab in &meta.slabs {
                    let gi = gslab as usize;
                    if gi >= total_slabs || claimed_slabs[gi] {
                        return Err(Error::from_reason(format!(
                            "SsdKvPool::allocate_from_preflight: cached_only slab {gslab} invalid or already claimed"
                        )));
                    }
                }
                pool.slab_alloc.alloc_specific(&meta.slabs)?;
                for (&gslab, &local_k) in meta.slabs.iter().zip(meta.slab_local_indices.iter()) {
                    let gi = gslab as usize;
                    claimed_slabs[gi] = true;
                    pool.slab_seq_mask[gi] = 0;
                    pool.slab_local_idx[gi] = local_k;
                    pool.slab_refcount[gi] = 0;
                    pool.slab_hash[gi] = None;
                    pool.bump_slab_gen(gslab);
                }
            } else {
                pool.register_seq_with_slabs(
                    meta.seq_id,
                    meta.salt,
                    meta.tokens.clone(),
                    &meta.slabs,
                    meta.seq_tokens.div_ceil(SSD_KV_PAGE_TOKENS),
                    &mut claimed_slabs,
                )?;
            }
        }
        if staged_seqs.is_empty() && !tokens.is_empty() {
            pool.begin_seq(PRIMARY_SEQ_ID, 0, &tokens)?;
        }

        Ok((pool, hydration))
    }

    /// Allocate Metal [`SsdKvPlanes`], `index_block_table`, and [`LayerSlots`]
    /// from a preflighted [`SsdKvPreflight`] with **zero disk reads**.
    ///
    /// Returns `Some(SsdKvHydration)` whenever migrated index pages or a
    /// partial frontier block remain to be hydrated via
    /// [`Self::hydrate_from_staging`] (which callers should invoke OUTSIDE
    /// `pool_growth_lock()`).
    pub fn allocate_from_preflight(
        preflight: SsdKvPreflight,
        hot_slots: u32,
        tokens: Vec<u32>,
    ) -> Result<(Self, Option<SsdKvHydration>)> {
        let index_dtype = default_index_dtype_for_format(preflight.format);
        Self::allocate_from_preflight_with_index_dtype(preflight, hot_slots, tokens, index_dtype)
    }

    /// Stream staged index pages, F32 scales sidecar, and any incomplete
    /// partial frontier blocks from `self.swap_file` into `self.planes` /
    /// `self.layers` and initialize `on_disk`/`evicted_any` metadata. Safe to
    /// invoke OUTSIDE `pool_growth_lock()` once [`Self::allocate_from_preflight`]
    /// has finished GPU allocation.
    pub fn hydrate_from_staging(&mut self, hydration: SsdKvHydration) -> Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            let barrier = HYDRATION_BARRIER.with(|cell| cell.borrow_mut().take());
            if let Some((entered, release)) = barrier {
                {
                    let (mu, cv) = &*entered;
                    let mut reached = mu.lock().unwrap_or_else(|e| e.into_inner());
                    *reached = true;
                    cv.notify_all();
                }
                {
                    let (mu, cv) = &*release;
                    let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                    while !*go {
                        go = cv.wait(go).unwrap_or_else(|e| e.into_inner());
                    }
                }
            }
        }

        if hydration.format != self.format {
            return Err(Error::from_reason(format!(
                "SsdKvPool::hydrate_from_staging: hydration format {:?} != pool format {:?}",
                hydration.format, self.format
            )));
        }

        if hydration.staged_seqs.is_empty() {
            return Ok(());
        }

        let num_layers = self.layers.len();
        if self.format != SsdKvFormat::Int8 {
            // CUDA `Nvfp4` / `Bf16` single-sequence hydration: stream staged
            // index pages in batches and pre-fault any partial frontier block.
            const HYDRATE_IDX_BATCH_PAGES: usize = 128;
            let meta = &hydration.staged_seqs[0];
            let idx_bytes = index_page_bytes_for_dtype(hydration.staged_index_dtype);
            let rec_bytes = self.format.record_bytes();
            let staged_pages = meta.staged_idx_pages as usize;
            let mut scratch = AlignedSwapBuf::new();
            let mut page_ids = Vec::with_capacity(HYDRATE_IDX_BATCH_PAGES.min(staged_pages));

            for layer in 0..num_layers {
                let mut page_start = 0usize;
                while page_start < staged_pages {
                    let count = (staged_pages - page_start).min(HYDRATE_IDX_BATCH_PAGES);
                    let byte_len = count * idx_bytes;
                    let off = self
                        .swap_file
                        .index_staging_offset(layer, page_start as u32);
                    let slice = self
                        .swap_file
                        .read_exact_at_aligned(off, byte_len, &mut scratch)
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "SsdKvPool::hydrate_from_staging: failed reading index pages (layer={layer}, page={page_start}, count={count}): {e}"
                            ))
                        })?;
                    page_ids.clear();
                    page_ids.extend((page_start..page_start + count).map(|p| p as u32));
                    // SAFETY: `self.planes` was freshly allocated and is exclusively
                    // owned by `&mut self`; no GPU work or worker threads reference it.
                    unsafe { self.planes.write_index_pages_batch(layer, &page_ids, slice) }
                        .map_err(Error::from_reason)?;
                    page_start += count;
                }
            }

            if meta.seq_tokens == 0 {
                return Ok(());
            }

            let num_blocks = meta.seq_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
            if num_blocks > self.max_logical_blocks as usize {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::hydrate_from_staging: num_blocks {num_blocks} exceeds max_logical_blocks {}",
                    self.max_logical_blocks
                )));
            }
            let has_partial_frontier = !meta.seq_tokens.is_multiple_of(SSD_KV_PAGE_TOKENS);
            let frontier_block = (meta.seq_tokens / SSD_KV_PAGE_TOKENS) as u32;
            let seq_slot = self.seq_id_to_slot.get(&meta.seq_id).copied();

            let mut rec_buf = vec![0u8; rec_bytes];
            for layer in 0..num_layers {
                self.layers[layer].on_disk[..num_blocks].fill(1);
                if has_partial_frontier {
                    let off = self.swap_file.kv_offset(layer, frontier_block);
                    self.swap_file
                        .read_exact_at(off, &mut rec_buf)
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "SsdKvPool::hydrate_from_staging: failed pre-faulting frontier block {frontier_block} (layer={layer}): {e}"
                            ))
                        })?;
                    let slot = self.layers[layer].free_slots.pop().ok_or_else(|| {
                        Error::from_reason(format!(
                            "SsdKvPool::hydrate_from_staging: no free hot slot for frontier block (layer={layer})"
                        ))
                    })?;
                    debug_assert_eq!(slot, 0);
                    // SAFETY: `self.planes` was freshly allocated and is exclusively
                    // owned by `&mut self`; no GPU work or worker threads reference it.
                    unsafe { self.planes.write_kv_slot_slice(layer, slot, &rec_buf) }
                        .map_err(Error::from_reason)?;
                    {
                        let state = &mut self.layers[layer];
                        state.global_to_slot[frontier_block as usize] = slot as i32;
                        state.slot_to_global[slot as usize] = frontier_block as i32;
                        state.occupied_count += 1;
                        state.dirty[slot as usize] = 1;
                        state.referenced[slot as usize] = 1;
                        state.pinned[slot as usize] = 0;
                        state.lru_touch(slot);
                    }
                    self.set_resident_bit_for_global(layer, frontier_block as usize);
                }
                let cold = (0..num_blocks).any(|b| self.layers[layer].global_to_slot[b] < 0);
                if let Some(s) = seq_slot
                    && let Some(seq) = self.seqs[s as usize].as_mut()
                {
                    seq.evicted_any[layer] = cold;
                }
                self.layers[layer].evicted_any = cold;
            }
            return Ok(());
        }

        let staged_index_dtype = hydration.staged_index_dtype;
        let staged_idx_bytes = index_page_bytes_for_dtype(staged_index_dtype);
        let target_index_dtype = self.planes.index_dtype();
        let mut idx_fp8_buf = [0u8; SSD_KV_INDEX_PAGE_BYTES_FP8];
        let mut idx_bf16_bits = [0u16; SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_INDEX_DIM];
        let mut idx_bf16_buf = [0u8; SSD_KV_INDEX_PAGE_BYTES_BF16];
        let mut swap_scratch = AlignedSwapBuf::new();

        // Track `(seq_slot, num_blocks, frontier_resident_local_block)` for Step 4 warm hydration.
        let mut migrated_meta: Vec<(u16, usize, Option<usize>, &StagedSeqMeta)> =
            Vec::with_capacity(hydration.staged_seqs.len());
        // Track unique global slabs already streamed from `swap_file` so slabs
        // shared across multiple staged live sequences are hydrated, sealed,
        // and generation-bumped ONCE.
        let mut hydrated_slabs = vec![false; self.slab_gen.len()];

        for meta in &hydration.staged_seqs {
            let num_blocks = meta.seq_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
            let seq_slot_opt = if meta.cached_only {
                None
            } else {
                let Some(&seq_slot) = self.seq_id_to_slot.get(&meta.seq_id) else {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::hydrate_from_staging: seq {} not registered",
                        meta.seq_id
                    )));
                };
                Some(seq_slot)
            };
            let has_partial_frontier = !meta.cached_only
                && meta.seq_tokens > 0
                && !meta.seq_tokens.is_multiple_of(SSD_KV_PAGE_TOKENS);
            let frontier_local_block = meta.seq_tokens / SSD_KV_PAGE_TOKENS;
            let scale_runs = contiguous_unhydrated_slab_block_runs(
                &meta.slabs,
                &meta.slabs,
                num_blocks,
                &hydrated_slabs,
            )?;
            let mut frontier_prefaulted = false;

            for layer in 0..num_layers {
                // 1. Stream staged index pages per slab (`<= 32` pages = `<= 64 KiB` BF16
                //    or `<= 32 KiB` FP8 in ONE aligned `pread` per slab per layer) into
                //    Metal index planes, handling all 4 `(staged, target)` dtype pairs.
                let total_idx_pages = meta.staged_idx_pages as usize;
                let mut local_page_base = 0usize;
                while local_page_base < total_idx_pages {
                    let slab_idx = local_page_base / SSD_KV_SLAB_INDEX_PAGES;
                    let pages_in_slab =
                        (total_idx_pages - local_page_base).min(SSD_KV_SLAB_INDEX_PAGES);
                    let global_slab = meta.slabs[slab_idx];
                    if hydrated_slabs[global_slab as usize] {
                        local_page_base += pages_in_slab;
                        continue;
                    }
                    let global_idx_start = global_slab * (SSD_KV_SLAB_INDEX_PAGES as u32);
                    let off = self.swap_file.index_staging_offset(layer, global_idx_start);
                    let byte_len = pages_in_slab * staged_idx_bytes;
                    let slab_idx_slice = self
                        .swap_file
                        .read_exact_at_aligned(off, byte_len, &mut swap_scratch)
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "SsdKvPool::hydrate_from_staging: failed reading index slab (seq={}, layer={layer}, slab={slab_idx}): {e}",
                                meta.seq_id
                            ))
                        })?;
                    for sub_page in 0..pages_in_slab {
                        let p_off = sub_page * staged_idx_bytes;
                        let staged_slice = &slab_idx_slice[p_off..p_off + staged_idx_bytes];
                        let global_idx_page = global_idx_start + sub_page as u32;
                        // SAFETY: Freshly allocated `self.planes`, exclusive `&mut self`, no GPU work.
                        unsafe {
                            write_staged_index_page(
                                &self.planes,
                                layer,
                                global_idx_page,
                                staged_slice,
                                staged_index_dtype,
                                target_index_dtype,
                                &mut idx_fp8_buf,
                                &mut idx_bf16_bits,
                                &mut idx_bf16_buf,
                                "SsdKvPool::hydrate_from_staging",
                            )?;
                        }
                    }
                    local_page_base += pages_in_slab;
                }

                if num_blocks == 0 {
                    continue;
                }

                // 2. Stream staged F32 scales sidecar in slab-aligned contiguous
                //    batches (`<= 256 KiB` per pread) and mark `on_disk = 1`.
                {
                    let state = &mut self.layers[layer];
                    for &(start_gb, _, run_blocks) in &scale_runs {
                        let start_usize = start_gb as usize;
                        let sc_lo = start_usize * SSD_KV_SCALE_COUNT_PER_SLOT;
                        let sc_hi = (start_usize + run_blocks) * SSD_KV_SCALE_COUNT_PER_SLOT;
                        self.swap_file
                            .read_scales_batch(
                                layer,
                                start_gb,
                                run_blocks,
                                &mut state.scales_sidecar[sc_lo..sc_hi],
                                &mut swap_scratch,
                            )
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvPool::hydrate_from_staging: failed reading scales (seq={}, layer={layer}, start_block={start_gb}, count={run_blocks}): {e}",
                                    meta.seq_id
                                ))
                            })?;
                        state.on_disk[start_usize..start_usize + run_blocks].fill(1);
                    }
                }

                // 3. Pre-fault incomplete partial frontier block into a free hot slot (`dirty = 1`)
                //    so the next appended token writes directly without a cold fault.
                if has_partial_frontier
                    && let Some(_seq_slot) = seq_slot_opt
                    && !self.layers[layer].free_slots.is_empty()
                {
                    let slab_idx = frontier_local_block / SSD_KV_SLAB_BLOCKS;
                    let sub = frontier_local_block % SSD_KV_SLAB_BLOCKS;
                    let frontier_global =
                        meta.slabs[slab_idx] * (SSD_KV_SLAB_BLOCKS as u32) + sub as u32;
                    if self.layers[layer].global_to_slot[frontier_global as usize] >= 0 {
                        self.set_resident_bit_for_global(layer, frontier_global as usize);
                        frontier_prefaulted = true;
                        continue;
                    }
                    let off = self.swap_file.kv_offset(layer, frontier_global);
                    let kv_slice = self
                        .swap_file
                        .read_exact_at_aligned(off, SSD_KV_DISK_RECORD_BYTES, &mut swap_scratch)
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "SsdKvPool::hydrate_from_staging: failed pre-faulting frontier block {frontier_global} (layer={layer}): {e}"
                            ))
                        })?;
                    let kv_arr: &[u8; SSD_KV_DISK_RECORD_BYTES] =
                        kv_slice.try_into().map_err(|_| {
                            Error::from_reason(
                                "SsdKvPool::hydrate_from_staging: frontier KV block byte length mismatch",
                            )
                        })?;
                    let scales = self.layers[layer].scales_for_block(frontier_global as usize);
                    let slot = self.layers[layer].free_slots.pop().ok_or_else(|| {
                        Error::from_reason(format!(
                            "SsdKvPool::hydrate_from_staging: no free hot slot for frontier block (layer={layer})"
                        ))
                    })?;
                    // SAFETY: Freshly allocated `self.planes`, exclusive `&mut self`, no GPU work.
                    unsafe {
                        self.planes
                            .write_kv_slot_from_disk(layer, slot, kv_arr, &scales)
                    }
                    .map_err(Error::from_reason)?;
                    {
                        let state = &mut self.layers[layer];
                        debug_assert_eq!(state.slot_to_global[slot as usize], -1);
                        state.global_to_slot[frontier_global as usize] = slot as i32;
                        state.slot_to_global[slot as usize] = frontier_global as i32;
                        state.occupied_count += 1;
                        state.dirty[slot as usize] = 1;
                        state.referenced[slot as usize] = 1;
                        state.pinned[slot as usize] = 0;
                        state.lru_touch(slot);
                        state.shared_bt.mark_full_sync_needed();
                    }
                    self.set_resident_bit_for_global(layer, frontier_global as usize);
                    frontier_prefaulted = true;
                }
            }

            if meta.cached_only {
                for ((&gslab, &local_k), &digest) in meta
                    .slabs
                    .iter()
                    .zip(meta.slab_local_indices.iter())
                    .zip(meta.slab_hashes.iter())
                {
                    let gi = gslab as usize;
                    if !hydrated_slabs[gi] {
                        self.bump_slab_gen(gslab);
                        hydrated_slabs[gi] = true;
                    }
                    self.slab_seq_mask[gi] = 0;
                    self.slab_local_idx[gi] = local_k;
                    self.slab_refcount[gi] = 0;
                    self.set_slab_sealed(gslab, digest);
                    self.push_cached_lru(gslab);
                }
            } else if let Some(seq_slot) = seq_slot_opt {
                for &gslab in &meta.slabs {
                    let gi = gslab as usize;
                    if !hydrated_slabs[gi] {
                        self.bump_slab_gen(gslab);
                        hydrated_slabs[gi] = true;
                    }
                }
                for ((&gslab, &local_k), &digest) in meta
                    .slabs
                    .iter()
                    .zip(meta.slab_local_indices.iter())
                    .zip(meta.slab_hashes.iter())
                {
                    let gi = gslab as usize;
                    if self.slab_hash[gi].is_none() {
                        debug_assert_eq!(self.slab_local_idx[gi], local_k);
                        self.set_slab_sealed(gslab, digest);
                    } else {
                        debug_assert_eq!(self.slab_hash[gi], Some(digest));
                    }
                }
                migrated_meta.push((
                    seq_slot,
                    num_blocks,
                    frontier_prefaulted.then_some(frontier_local_block),
                    meta,
                ));
            }
        }

        // 4. Warm-hydrate migrated sequences into free hot slots across all layers
        //    in parallel using `self.readers` (`ReadPool`), leaving headroom for
        //    incoming prefill / writes.
        let free_slots_after_frontier = self
            .layers
            .iter()
            .map(|l| l.free_slots.len())
            .min()
            .unwrap_or(0);
        let hot = self.hot_slots as usize;
        let min_keep_free = (hot / 4).min(2048);
        let warm_total_budget =
            (hot / 2).min(free_slots_after_frontier.saturating_sub(min_keep_free));

        if warm_total_budget > 0 {
            struct WarmSeqPlan<'a> {
                num_blocks: usize,
                skip_frontier: Option<usize>,
                avail_count: usize,
                meta: &'a StagedSeqMeta,
            }
            let non_empty: Vec<WarmSeqPlan<'_>> = migrated_meta
                .iter()
                .filter_map(|&(_, num_blocks, skip_frontier, meta)| {
                    let avail_count =
                        num_blocks.saturating_sub(usize::from(skip_frontier.is_some()));
                    (avail_count > 0).then_some(WarmSeqPlan {
                        num_blocks,
                        skip_frontier,
                        avail_count,
                        meta,
                    })
                })
                .collect();

            if !non_empty.is_empty() {
                // Fair water-fill budget division across non-empty migrated sequences.
                let mut budgets = vec![0usize; non_empty.len()];
                let mut remaining = warm_total_budget;
                let mut active: Vec<usize> = (0..non_empty.len()).collect();
                while remaining > 0 && !active.is_empty() {
                    let share = (remaining / active.len()).max(1);
                    let mut next_active = Vec::new();
                    for &idx in &active {
                        if remaining == 0 {
                            break;
                        }
                        let room = non_empty[idx].avail_count.saturating_sub(budgets[idx]);
                        let grant = room.min(share).min(remaining);
                        budgets[idx] += grant;
                        remaining -= grant;
                        if budgets[idx] < non_empty[idx].avail_count {
                            next_active.push(idx);
                        }
                    }
                    active = next_active;
                }

                // Choose sink (`min(64, seq_budget / 4)`) + recent tail blocks per seq,
                // deduplicating shared global blocks so a shared prefix slab is never
                // double-allocated into two hot slots.
                let mut chosen_gbs: Vec<u32> = Vec::with_capacity(warm_total_budget);
                let mut seen_gbs: std::collections::HashSet<u32> =
                    std::collections::HashSet::with_capacity(warm_total_budget);
                for (plan, &seq_budget) in non_empty.iter().zip(budgets.iter()) {
                    if seq_budget == 0 {
                        continue;
                    }
                    let sink_cap = 64usize.min(seq_budget / 4);
                    let mut sink_local: Vec<usize> = Vec::with_capacity(sink_cap);
                    for local_b in 0..plan.num_blocks {
                        if sink_local.len() >= sink_cap {
                            break;
                        }
                        if plan.skip_frontier == Some(local_b) {
                            continue;
                        }
                        sink_local.push(local_b);
                    }
                    let sink_after = sink_local.last().map_or(0, |&b| b + 1);
                    let rem = seq_budget.saturating_sub(sink_local.len());
                    let mut tail_local: Vec<usize> = Vec::with_capacity(rem);
                    for local_b in (sink_after..plan.num_blocks).rev() {
                        if tail_local.len() >= rem {
                            break;
                        }
                        if plan.skip_frontier == Some(local_b) {
                            continue;
                        }
                        tail_local.push(local_b);
                    }
                    tail_local.reverse();
                    for local_b in sink_local.into_iter().chain(tail_local) {
                        let slab_idx = local_b / SSD_KV_SLAB_BLOCKS;
                        let sub = local_b % SSD_KV_SLAB_BLOCKS;
                        let gb =
                            plan.meta.slabs[slab_idx] * (SSD_KV_SLAB_BLOCKS as u32) + sub as u32;
                        if seen_gbs.insert(gb) {
                            chosen_gbs.push(gb);
                        }
                    }
                }

                if !chosen_gbs.is_empty() {
                    let mut all_runs: Vec<ReadRun> = Vec::new();
                    let mut layer_counts: Vec<usize> = vec![0; num_layers];
                    let mut layer_run_ends: Vec<usize> = vec![0; num_layers];
                    // Per-layer `(global_b, phys_slot)` in LRU insertion order
                    // (sink first, then ascending tail so most recent blocks stay nearest MRU).
                    let mut per_layer_assigns: Vec<Vec<(u32, u32)>> =
                        Vec::with_capacity(num_layers);

                    for layer in 0..num_layers {
                        let mut assigns: Vec<(u32, u32)> = Vec::with_capacity(chosen_gbs.len());
                        let mut disk_pairs: Vec<(u32, u32)> = Vec::with_capacity(chosen_gbs.len());
                        for &gb in &chosen_gbs {
                            if self.layers[layer].global_to_slot[gb as usize] >= 0 {
                                continue;
                            }
                            let Some(slot) = self.layers[layer].free_slots.pop() else {
                                break;
                            };
                            assigns.push((gb, slot));
                            disk_pairs.push((gb, slot));
                        }
                        disk_pairs.sort_unstable_by_key(|&(gb, _)| gb);
                        let runs_before = all_runs.len();
                        for &(gb, slot) in &disk_pairs {
                            let scales = self.layers[layer].scales_for_block(gb as usize);
                            let extend = all_runs.last().is_some_and(|r| {
                                r.layer == layer
                                    && r.slots.len() < MAX_COALESCE_BLOCKS
                                    && r.start_block.saturating_add(r.slots.len() as u32) == gb
                            });
                            if extend {
                                if let Some(last) = all_runs.last_mut() {
                                    last.slots.push(slot);
                                    #[cfg(target_os = "macos")]
                                    last.scales.push(scales);
                                }
                            } else {
                                all_runs.push(ReadRun {
                                    layer,
                                    start_block: gb,
                                    slots: vec![slot],
                                    #[cfg(target_os = "macos")]
                                    scales: vec![scales],
                                });
                            }
                            #[cfg(not(target_os = "macos"))]
                            let _ = scales;
                        }
                        layer_counts[layer] = all_runs.len() - runs_before;
                        layer_run_ends[layer] = all_runs.len();
                        per_layer_assigns.push(assigns);
                    }

                    if !all_runs.is_empty() {
                        let total_runs = all_runs.len() as u64;
                        let total_blocks: u64 = all_runs.iter().map(|r| r.slots.len() as u64).sum();
                        let t_warm = Instant::now();
                        let warm_res: Result<()> = if let Some(job) = self.readers.start_async_wave(
                            &self.swap_file,
                            &self.planes,
                            all_runs,
                            layer_run_ends,
                            layer_counts,
                        ) {
                            let res = self.readers.finish_wave(job, false);
                            #[cfg(any(test, feature = "test-hooks"))]
                            let res = match res {
                                Ok(()) => {
                                    if FAIL_HYDRATE_WARM_READ_ONCE.with(|c| c.replace(false)) {
                                        Err(Error::from_reason(
                                            "injected hydrate_from_staging warm read error"
                                                .to_string(),
                                        ))
                                    } else {
                                        Ok(())
                                    }
                                }
                                Err(err) => Err(err),
                            };
                            res
                        } else {
                            Ok(())
                        };
                        if let Err(err) = warm_res {
                            for (layer, assigns) in per_layer_assigns.iter().enumerate() {
                                let slots: Vec<u32> = assigns.iter().map(|&(_, s)| s).collect();
                                if !slots.is_empty() {
                                    self.release_unmapped_slots(layer, &slots);
                                }
                            }
                            tracing::warn!(
                                "SsdKvPool::hydrate_from_staging: optional warm hydration failed ({err}); continuing with cold-backed pool"
                            );
                        } else {
                            let elapsed_us = t_warm.elapsed().as_micros() as u64;
                            self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(total_runs);
                            self.stats.ssd_read_blocks =
                                self.stats.ssd_read_blocks.saturating_add(total_blocks);
                            self.stats.ssd_read_bytes = self.stats.ssd_read_bytes.saturating_add(
                                total_blocks.saturating_mul(SSD_KV_DISK_RECORD_BYTES as u64),
                            );
                            self.stats.ssd_read_micros =
                                self.stats.ssd_read_micros.saturating_add(elapsed_us);
                            self.stats.prefill_warm_read_blocks = self
                                .stats
                                .prefill_warm_read_blocks
                                .saturating_add(total_blocks);

                            for (layer, assigns) in per_layer_assigns.into_iter().enumerate() {
                                for (gb, slot) in assigns {
                                    let s = slot as usize;
                                    {
                                        let state = &mut self.layers[layer];
                                        debug_assert_eq!(state.global_to_slot[gb as usize], -1);
                                        debug_assert_eq!(state.slot_to_global[s], -1);
                                        state.global_to_slot[gb as usize] = slot as i32;
                                        state.slot_to_global[s] = gb as i32;
                                        state.occupied_count += 1;
                                        state.dirty[s] = 0;
                                        state.referenced[s] = 1;
                                        state.pinned[s] = 0;
                                        state.lru_touch(slot);
                                        state.shared_bt.mark_full_sync_needed();
                                    }
                                    self.set_resident_bit_for_global(layer, gb as usize);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Recompute `seq.evicted_any[layer]` and `layers[layer].evicted_any` after frontier + warm hydration.
        for layer in 0..num_layers {
            for &(seq_slot, num_blocks, _, meta) in &migrated_meta {
                let seq_cold = (0..num_blocks).any(|local_b| {
                    let slab_idx = local_b / SSD_KV_SLAB_BLOCKS;
                    let sub = local_b % SSD_KV_SLAB_BLOCKS;
                    let gb = (meta.slabs[slab_idx] as usize) * SSD_KV_SLAB_BLOCKS + sub;
                    self.layers[layer].global_to_slot[gb] < 0
                });
                if let Some(seq) = self.seqs[seq_slot as usize].as_mut() {
                    seq.evicted_any[layer] = seq_cold;
                }
            }
            self.layers[layer].evicted_any =
                self.seqs.iter().flatten().any(|s| s.evicted_any[layer]);
        }

        Ok(())
    }

    /// Allocate Metal/CUDA [`SsdKvPlanes`] and assemble [`SsdKvPool`] from a
    /// preflighted [`SsdKvPreflight`] with an explicit index dtype.
    pub fn from_preflight_with_index_dtype(
        preflight: SsdKvPreflight,
        hot_slots: u32,
        tokens: Vec<u32>,
        index_dtype: MetalDtype,
    ) -> Result<Self> {
        let (mut pool, hydration) = Self::allocate_from_preflight_with_index_dtype(
            preflight,
            hot_slots,
            tokens,
            index_dtype,
        )?;
        if let Some(hydration) = hydration {
            pool.hydrate_from_staging(hydration)?;
        }
        Ok(pool)
    }

    /// Allocate Metal/CUDA [`SsdKvPlanes`] and assemble [`SsdKvPool`] from a
    /// preflighted [`SsdKvPreflight`] (swap file + workers already ready).
    pub fn from_preflight(
        preflight: SsdKvPreflight,
        hot_slots: u32,
        tokens: Vec<u32>,
    ) -> Result<Self> {
        let index_dtype = default_index_dtype_for_format(preflight.format);
        Self::from_preflight_with_index_dtype(preflight, hot_slots, tokens, index_dtype)
    }

    /// Create a fresh zero-initialized SSD-tiered KV pool with an explicit
    /// resident index plane dtype (`MetalDtype::Fp8E4M3` or `MetalDtype::BFloat16`).
    pub fn new_with_index_dtype(
        num_layers: usize,
        hot_slots: u32,
        max_tokens: u32,
        index_dtype: MetalDtype,
    ) -> Result<Self> {
        if hot_slots == 0 {
            return Err(Error::from_reason(
                "SsdKvPool::new: hot_slots must be > 0".to_string(),
            ));
        }
        let preflight = SsdKvPreflight::prepare_empty(num_layers, max_tokens)?;
        Self::from_preflight_with_index_dtype(preflight, hot_slots, Vec::new(), index_dtype)
    }

    /// Create a fresh zero-initialized SSD-tiered KV pool in `format`.
    pub fn new_with_format(
        num_layers: usize,
        hot_slots: u32,
        max_tokens: u32,
        format: SsdKvFormat,
    ) -> Result<Self> {
        if hot_slots == 0 {
            return Err(Error::from_reason(
                "SsdKvPool::new_with_format: hot_slots must be > 0".to_string(),
            ));
        }
        let preflight = SsdKvPreflight::prepare_empty_with_format(num_layers, max_tokens, format)?;
        Self::from_preflight(preflight, hot_slots, Vec::new())
    }

    /// Create a fresh multi-sequence SSD-tiered KV pool sized up to
    /// `max_aggregate_tokens` (up to [`SSD_KV_MAX_AGGREGATE_TOKENS`] = 1M tokens)
    /// with an explicit resident index plane dtype.
    pub fn new_multi(
        num_layers: usize,
        hot_slots: u32,
        max_aggregate_tokens: u32,
        index_dtype: MetalDtype,
    ) -> Result<Self> {
        if hot_slots == 0 {
            return Err(Error::from_reason(
                "SsdKvPool::new_multi: hot_slots must be > 0".to_string(),
            ));
        }
        let preflight = SsdKvPreflight::prepare_empty_multi(num_layers, max_aggregate_tokens)?;
        Self::from_preflight_with_index_dtype(preflight, hot_slots, Vec::new(), index_dtype)
    }

    /// Create a fresh zero-initialized SSD-tiered KV pool (using
    /// [`default_ssd_kv_index_dtype`]).
    pub fn new(num_layers: usize, hot_slots: u32, max_tokens: u32) -> Result<Self> {
        Self::new_with_index_dtype(
            num_layers,
            hot_slots,
            max_tokens,
            default_ssd_kv_index_dtype(),
        )
    }

    /// Construct [`SsdKvPool`] from a [`SsdKvStaging`] snapshot with an explicit
    /// resident index plane dtype.
    pub fn from_staging_with_index_dtype(
        staging: SsdKvStaging,
        hot_slots: u32,
        tokens: Vec<u32>,
        index_dtype: MetalDtype,
    ) -> Result<Self> {
        if hot_slots == 0 {
            return Err(Error::from_reason(
                "SsdKvPool::from_staging: hot_slots must be > 0".to_string(),
            ));
        }
        if tokens.len() != staging.seq_tokens {
            return Err(Error::from_reason(format!(
                "SsdKvPool::from_staging: tokens len {} != staged seq_tokens {}",
                tokens.len(),
                staging.seq_tokens
            )));
        }
        let preflight = SsdKvPreflight::from_staging(staging)?;
        Self::from_preflight_with_index_dtype(preflight, hot_slots, tokens, index_dtype)
    }

    /// Construct a multi-sequence [`SsdKvPool`] directly from a multi-sequence
    /// [`SsdKvStaging`] snapshot extracted via
    /// [`SsdKvStaging::extract_from_paged_multi`].
    pub fn from_staging_multi(
        staging: SsdKvStaging,
        hot_slots: u32,
        index_dtype: MetalDtype,
    ) -> Result<Self> {
        if hot_slots == 0 {
            return Err(Error::from_reason(
                "SsdKvPool::from_staging_multi: hot_slots must be > 0".to_string(),
            ));
        }
        let preflight = SsdKvPreflight::from_staging(staging)?;
        let (mut pool, hydration) = Self::allocate_from_preflight_with_index_dtype(
            preflight,
            hot_slots,
            Vec::new(),
            index_dtype,
        )?;
        if let Some(hydration) = hydration {
            pool.hydrate_from_staging(hydration)?;
        }
        Ok(pool)
    }

    /// Install all sequences staged in `staging` into an already-live multi-seq
    /// [`SsdKvPool`] without disturbing any existing resident/dirty peer sequences.
    pub fn install_staged_multi(&mut self, staging: SsdKvStaging) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::install_staged_multi")?;
        self.ensure_normal_kv_planes("SsdKvPool::install_staged_multi")?;
        if staging.num_layers != self.layers.len() {
            return Err(Error::from_reason(format!(
                "SsdKvPool::install_staged_multi: staging num_layers {} != pool num_layers {}",
                staging.num_layers,
                self.layers.len()
            )));
        }
        if staging.staged_seqs.is_empty() {
            return Ok(());
        }

        // Validate all sequence IDs, token lengths, and deduplicated unique slab capacity upfront.
        let mut unique_src_slabs: Vec<u32> = Vec::new();
        let mut seen_src_slabs: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut new_active_seqs = 0usize;
        for meta in &staging.staged_seqs {
            if !meta.cached_only {
                if self.seq_id_to_slot.contains_key(&meta.seq_id) {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::install_staged_multi: seq {} is already active",
                        meta.seq_id
                    )));
                }
                if meta.seq_tokens > self.max_tokens as usize {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::install_staged_multi: seq {} tokens {} > max_tokens {}",
                        meta.seq_id, meta.seq_tokens, self.max_tokens
                    )));
                }
                new_active_seqs += 1;
            }
            for &src_gslab in &meta.slabs {
                if seen_src_slabs.insert(src_gslab) {
                    unique_src_slabs.push(src_gslab);
                }
            }
        }
        let total_slabs_needed = unique_src_slabs.len();
        let avail_seq_slots =
            self.free_seq_slots.len() + MAX_CONCURRENT_SEQS.saturating_sub(self.seqs.len());
        if new_active_seqs > avail_seq_slots {
            return Err(Error::from_reason(format!(
                "SsdKvPool::install_staged_multi: {SSD_KV_SEQ_SLOT_EXHAUSTED_MSG} {MAX_CONCURRENT_SEQS} (need {new_active_seqs}, {avail_seq_slots} free)"
            )));
        }
        if total_slabs_needed > self.free_and_reclaimable_slab_count() {
            return Err(Error::from_reason(format!(
                "SsdKvPool::install_staged_multi: {SSD_KV_SLAB_EXHAUSTED_MSG} (need {total_slabs_needed} slabs, {} free + {} cached of {})",
                self.free_slab_count(),
                self.cached_unpinned_slab_count(),
                self.slab_alloc.total_slabs
            )));
        }

        // Sync GPU before writing migrated index pages into `self.planes`.
        if self.any_layer_gpu_busy() {
            self.sync_all_layers_gpu(false, "qwen4::ssd_kv::install_staged_multi")?;
        }

        let staged_index_dtype = staging.staged_index_dtype;
        let staged_idx_bytes = index_page_bytes_for_dtype(staged_index_dtype);
        let target_index_dtype = self.planes.index_dtype();
        let num_layers = self.layers.len();
        let mut idx_fp8_buf = [0u8; SSD_KV_INDEX_PAGE_BYTES_FP8];
        let mut idx_bf16_bits = [0u16; SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_INDEX_DIM];
        let mut idx_bf16_buf = [0u8; SSD_KV_INDEX_PAGE_BYTES_BF16];
        let mut src_scratch = AlignedSwapBuf::new();
        let mut dst_scratch = AlignedSwapBuf::new();

        // Allocate all unique destination slabs atomically upfront (reclaiming cached LRU if needed).
        let all_dst_slabs =
            self.allocate_slabs(total_slabs_needed, "SsdKvPool::install_staged_multi")?;
        let src_to_dst: HashMap<u32, u32> = unique_src_slabs
            .iter()
            .copied()
            .zip(all_dst_slabs.iter().copied())
            .collect();
        let mut dst_slabs_per_seq: Vec<Vec<u32>> = Vec::with_capacity(staging.staged_seqs.len());
        for meta in &staging.staged_seqs {
            dst_slabs_per_seq.push(meta.slabs.iter().map(|s| src_to_dst[s]).collect());
        }

        // Copy each unique staged slab's KV blocks, scales, and index pages ONCE
        // into its freshly allocated global slab in `self`.
        let mut copied_dst_slabs = vec![false; self.slab_gen.len()];
        let copy_res = (|| -> Result<()> {
            for (meta, dst_slabs) in staging.staged_seqs.iter().zip(dst_slabs_per_seq.iter()) {
                let num_blocks = meta.seq_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
                let block_runs = contiguous_unhydrated_slab_block_runs(
                    &meta.slabs,
                    dst_slabs,
                    num_blocks,
                    &copied_dst_slabs,
                )?;
                for layer in 0..num_layers {
                    for local_page in 0..(meta.staged_idx_pages as usize) {
                        let slab_idx = local_page / SSD_KV_SLAB_INDEX_PAGES;
                        let dst_slab = dst_slabs[slab_idx];
                        if copied_dst_slabs[dst_slab as usize] {
                            continue;
                        }
                        let sub_page = local_page % SSD_KV_SLAB_INDEX_PAGES;
                        let src_idx_page = meta.slabs[slab_idx] * (SSD_KV_SLAB_INDEX_PAGES as u32)
                            + sub_page as u32;
                        let dst_idx_page =
                            dst_slab * (SSD_KV_SLAB_INDEX_PAGES as u32) + sub_page as u32;
                        let off = staging.swap_file.index_staging_offset(layer, src_idx_page);
                        let staged_slice = staging
                            .swap_file
                            .read_exact_at_aligned(off, staged_idx_bytes, &mut src_scratch)
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvPool::install_staged_multi: read index failed: {e}"
                                ))
                            })?;
                        // SAFETY: GPU synced above and `&mut self` holds exclusive CPU access.
                        unsafe {
                            write_staged_index_page(
                                &self.planes,
                                layer,
                                dst_idx_page,
                                staged_slice,
                                staged_index_dtype,
                                target_index_dtype,
                                &mut idx_fp8_buf,
                                &mut idx_bf16_bits,
                                &mut idx_bf16_buf,
                                "SsdKvPool::install_staged_multi",
                            )?;
                        }
                    }

                    for &(src_start, dst_start, run_blocks) in &block_runs {
                        let mut done = 0usize;
                        while done < run_blocks {
                            let chunk_blocks = (run_blocks - done).min(MAX_COALESCE_BLOCKS);
                            let byte_len = chunk_blocks * SSD_KV_DISK_RECORD_BYTES;
                            let src_kv_off =
                                staging.swap_file.kv_offset(layer, src_start + done as u32);
                            let kv_bytes = staging
                                .swap_file
                                .read_exact_at_aligned(src_kv_off, byte_len, &mut src_scratch)
                                .map_err(|e| {
                                    Error::from_reason(format!(
                                        "SsdKvPool::install_staged_multi: read kv failed: {e}"
                                    ))
                                })?;
                            let dst_kv_off =
                                self.swap_file.kv_offset(layer, dst_start + done as u32);
                            self.swap_file
                                .write_all_at_with_buf(dst_kv_off, kv_bytes, &mut dst_scratch)
                                .map_err(|e| {
                                    Error::from_reason(format!(
                                        "SsdKvPool::install_staged_multi: write kv failed: {e}"
                                    ))
                                })?;
                            done += chunk_blocks;
                        }

                        let dst_usize = dst_start as usize;
                        let sc_lo = dst_usize * SSD_KV_SCALE_COUNT_PER_SLOT;
                        let sc_hi = (dst_usize + run_blocks) * SSD_KV_SCALE_COUNT_PER_SLOT;
                        staging
                            .swap_file
                            .read_scales_batch(
                                layer,
                                src_start,
                                run_blocks,
                                &mut self.layers[layer].scales_sidecar[sc_lo..sc_hi],
                                &mut src_scratch,
                            )
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvPool::install_staged_multi: read scales failed: {e}"
                                ))
                            })?;
                        self.layers[layer].on_disk[dst_usize..dst_usize + run_blocks].fill(1);
                    }
                    if num_blocks > 0 && !meta.cached_only {
                        self.layers[layer].evicted_any = true;
                    }
                }
                for &dst_slab in dst_slabs {
                    copied_dst_slabs[dst_slab as usize] = true;
                }
            }
            Ok(())
        })();

        #[cfg(feature = "test-hooks")]
        {
            self.last_install_staged_scale_read_ops =
                staging.swap_file.scale_read_ops.load(Ordering::Relaxed);
        }

        if let Err(err) = copy_res {
            for &gslab in &all_dst_slabs {
                let base = (gslab as usize) * SSD_KV_SLAB_BLOCKS;
                for state in &mut self.layers {
                    state.on_disk[base..base + SSD_KV_SLAB_BLOCKS].fill(0);
                    state.scales_sidecar[base * SSD_KV_SCALE_COUNT_PER_SLOT
                        ..(base + SSD_KV_SLAB_BLOCKS) * SSD_KV_SCALE_COUNT_PER_SLOT]
                        .fill(0.0);
                }
                self.slab_seq_mask[gslab as usize] = 0;
                self.slab_local_idx[gslab as usize] = 0;
                self.slab_refcount[gslab as usize] = 0;
                self.bump_slab_gen(gslab);
            }
            self.slab_alloc.free_all(&all_dst_slabs);
            return Err(err);
        }

        // Infallibly register every migrated sequence (sharing deduplicated
        // prefix slabs) and seal any `cached_only` prefix slabs.
        let mut claimed_dst_slabs = vec![false; self.slab_gen.len()];
        for (meta, dst_slabs) in staging.staged_seqs.into_iter().zip(dst_slabs_per_seq) {
            if meta.cached_only {
                for ((&gslab, &local_k), &digest) in dst_slabs
                    .iter()
                    .zip(meta.slab_local_indices.iter())
                    .zip(meta.slab_hashes.iter())
                {
                    let gi = gslab as usize;
                    claimed_dst_slabs[gi] = true;
                    self.slab_seq_mask[gi] = 0;
                    self.slab_local_idx[gi] = local_k;
                    self.slab_refcount[gi] = 0;
                    self.set_slab_sealed(gslab, digest);
                    self.push_cached_lru(gslab);
                }
                continue;
            }
            let num_blocks = meta.seq_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
            let seq_slot = self.alloc_seq_slot()?;
            let mut seq = SsdSeqState::new(meta.seq_id, seq_slot, meta.salt, num_layers);
            seq.tokens = meta.tokens;
            seq.materialized_blocks = num_blocks;
            seq.append_slabs(&dst_slabs);
            for (local_slab_idx, &gslab) in dst_slabs.iter().enumerate() {
                let gi = gslab as usize;
                if !claimed_dst_slabs[gi] {
                    claimed_dst_slabs[gi] = true;
                    self.slab_seq_mask[gi] = 1u64 << seq_slot;
                    self.slab_local_idx[gi] = local_slab_idx as u32;
                    self.slab_refcount[gi] = 1;
                } else {
                    debug_assert_eq!(self.slab_local_idx[gi], local_slab_idx as u32);
                    self.slab_seq_mask[gi] |= 1u64 << seq_slot;
                    self.slab_refcount[gi] = self.slab_refcount[gi].saturating_add(1);
                    debug_assert_eq!(self.slab_seq_mask[gi].count_ones(), self.slab_refcount[gi]);
                }
            }
            for ((&gslab, &local_k), &digest) in dst_slabs
                .iter()
                .zip(meta.slab_local_indices.iter())
                .zip(meta.slab_hashes.iter())
            {
                let gi = gslab as usize;
                if self.slab_hash[gi].is_none() {
                    debug_assert_eq!(self.slab_local_idx[gi], local_k);
                    self.set_slab_sealed(gslab, digest);
                } else {
                    debug_assert_eq!(self.slab_hash[gi], Some(digest));
                }
            }
            if num_blocks > 0 {
                seq.evicted_any.fill(true);
            }
            self.seq_id_to_slot.insert(meta.seq_id, seq_slot);
            self.seqs[seq_slot as usize] = Some(seq);
            for state in &mut self.layers {
                state.shared_bt.invalidate_if_seq_cached(meta.seq_id);
            }
        }
        Ok(())
    }

    /// Construct [`SsdKvPool`] from a [`SsdKvStaging`] snapshot after the caller
    /// has dropped `LayerKVPool` and cleared MLX's cache.
    pub fn from_staging(staging: SsdKvStaging, hot_slots: u32, tokens: Vec<u32>) -> Result<Self> {
        let index_dtype = default_index_dtype_for_format(staging.format);
        Self::from_staging_with_index_dtype(staging, hot_slots, tokens, index_dtype)
    }

    /// Resident index plane storage dtype (`MetalDtype::Fp8E4M3` or `MetalDtype::BFloat16`).
    pub fn index_dtype(&self) -> MetalDtype {
        self.planes.index_dtype()
    }

    /// Byte size of one 8-row resident index page (`1,024` for FP8 E4M3FN, `2,048` for BF16).
    pub fn index_page_bytes(&self) -> usize {
        self.planes.index_page_bytes()
    }

    /// Non-blocking health check for the async write-behind worker. Returns
    /// `Err` if a prior background `pwrite` failed or the worker shut down.
    pub fn check_writer_health(&self) -> Result<()> {
        if self.planes_corrupted {
            return Err(Error::from_reason(
                "SsdKvPool: planes corrupted after failed device clear",
            ));
        }
        self.writer.check_health()
    }

    /// Whether normal per-layer KV+scale Metal buffers are currently allocated
    /// and warmed for every layer (false while in layer-prefill mode, if warmup
    /// did not finish, or if a prior `exit_layer_prefill()` allocation failed).
    pub fn has_normal_kv_planes(&self) -> bool {
        !self.planes_corrupted
            && self.layer_prefill.is_none()
            && self.planes.has_all_normal_kv_planes()
    }

    /// Shut down and join the background `ReadPool` and `WriteBehind` worker
    /// threads. Idempotent so callers can join I/O threads outside
    /// `pool_growth_lock()` before dropping `SsdKvPool`.
    pub fn shutdown_io(&mut self) {
        self.readers.shutdown();
        self.writer.shutdown();
    }

    /// Immediately release GPU planes (`SsdKvPlanes`), `MxArray` views,
    /// layer/token tables, and this pool's `SwapFile` handle WITHOUT joining
    /// background I/O threads, returning [`SsdKvDetachedIo`] whose `Drop` shuts
    /// down and joins `ReadPool` and `WriteBehind`.
    ///
    /// Safe because `WriteBehind` only holds `Arc<SwapFile>` (never touches
    /// `SsdKvPlanes`), and taking `self` by value guarantees no `ReadJob` is
    /// actively running in `ReadPool`. Callers should quiesce GPU streams first
    /// (e.g. via [`Self::quiesce_for_reset`]) and drop the returned
    /// [`SsdKvDetachedIo`] strictly OUTSIDE `pool_growth_lock()`.
    pub fn detach_io(self) -> SsdKvDetachedIo {
        let Self {
            pool_id: _,
            prefetch_epoch: _,
            active_prefetch: _,
            active_wave_job,
            readers,
            writer,
            planes,
            swap_file,
            format: _,
            layers,
            index_block_table,
            slab_alloc: _,
            slab_seq_mask: _,
            slab_local_idx: _,
            slab_refcount: _,
            slab_hash: _,
            slab_gen: _,
            next_slab_gen: _,
            hash_to_slabs: _,
            sealed_slab_count: _,
            cached_lru: _,
            cached_lru_gen: _,
            cached_lru_clock: _,
            in_cached_lru: _,
            cached_unpinned_count: _,
            slab_eviction_epoch: _,
            seqs,
            seq_id_to_slot: _,
            free_seq_slots: _,
            seen_stamp,
            hot_slots: _,
            max_tokens: _,
            max_logical_blocks: _,
            virtual_capacity_blocks: _,
            stamp_counter: _,
            evict_policy: _,
            cache_bonus: _,
            layer_prefill,
            coordinator_accounting,
            gpu_fault: _,
            planes_corrupted: _,
            layer_residency_price: _,
            residency_bonus_cfg: _,
            #[cfg(feature = "test-hooks")]
                injected_commit_sync_error: _,
            #[cfg(feature = "test-hooks")]
                injected_stream_sync_error: _,
            #[cfg(feature = "test-hooks")]
                last_install_staged_scale_read_ops: _,
            stats: _,
            last_logged_stats: _,
        } = self;
        // Signal abort on and release the pool's strong `ReadJob` handle and
        // ensure no reader worker still holds an `Arc<ReadJob>` referencing
        // `planes`, then drop `MxArray` views before dropping `SsdKvPlanes` so
        // GPU buffer retain counts drop to zero immediately inside `detach_io`.
        if let Some(job) = active_wave_job {
            job.signal_abort();
        }
        readers.abort_active_and_wait_idle();
        drop(layer_prefill);
        drop(layers);
        drop(index_block_table);
        debug_assert_eq!(Arc::strong_count(&planes), 1);
        drop(planes);
        // Drop AFTER all pool-owned Metal buffers so `SsdKvCoordinatorAccounting::drop`
        // hands off any still-live external MLX view charge cleanly to the coordinator.
        drop(coordinator_accounting);
        drop(swap_file);
        drop(seqs);
        drop(seen_stamp);
        SsdKvDetachedIo {
            _readers: readers,
            _writer: writer,
        }
    }

    /// Test hook: inject a sticky async write-behind error to simulate a late
    /// `pwrite` failure (e.g. `ENOSPC`) after turn finalization.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn inject_writer_error_for_test(&self, msg: &str) {
        self.writer.inject_error_for_test(msg);
    }

    /// Test hook: install a deterministic shutdown barrier on the async
    /// write-behind worker. When `shutdown_io()` (or `Drop`) signals shutdown,
    /// the writer sets `entered` to `true` (notifying its condvar) and blocks
    /// until `release` becomes `true`, simulating an in-progress `pwrite` that
    /// cannot be interrupted until completion.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_writer_shutdown_barrier_for_test(
        &self,
        entered: Arc<(Mutex<bool>, Condvar)>,
        release: Arc<(Mutex<bool>, Condvar)>,
    ) {
        self.writer
            .set_shutdown_barrier_for_test((entered, release));
    }

    /// Test hook: install a one-shot callback invoked inside `WriteBehind::drain`
    /// right before `drain()` returns `Ok(())` (with `WriteBehind`'s mutex dropped),
    /// allowing deterministic tests to trip cancellation while `writer.drain()` is
    /// executing during [`Self::reset_cancellable`].
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_writer_drain_hook_for_test(&self, hook: impl FnOnce() + Send + 'static) {
        self.writer.set_drain_hook_for_test(Box::new(hook));
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn planes_for_test(&self) -> &Arc<SsdKvPlanes> {
        &self.planes
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_logical_to_slot_for_test(&self, layer: usize) -> &[i32] {
        &self.layers[layer].global_to_slot
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_slot_to_logical_for_test(&self, layer: usize) -> &[i32] {
        &self.layers[layer].slot_to_global
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_on_disk_for_test(&self, layer: usize) -> &[u8] {
        &self.layers[layer].on_disk
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_dirty_for_test(&self, layer: usize) -> &[u8] {
        &self.layers[layer].dirty
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_layer_slot_dirty_for_test(&mut self, layer: usize, slot: usize, dirty: u8) {
        self.layers[layer].dirty[slot] = dirty;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_free_slots_len_for_test(&self, layer: usize) -> usize {
        self.layers[layer].free_slots.len()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_gpu_busy_for_test(&self, layer: usize) -> bool {
        self.layers[layer].gpu_busy
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_shared_bt_in_flight_for_test(&self, layer: usize) -> bool {
        self.layers[layer].shared_bt.gpu_read_in_flight
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_shared_bt_capacity_for_test(&self, layer: usize) -> Option<(usize, usize)> {
        self.layers[layer]
            .shared_bt
            .table
            .as_ref()
            .map(|t| (t.rows(), t.cols()))
    }

    /// Whether this pool is poisoned by an earlier GPU synchronization failure.
    pub fn is_gpu_faulted(&self) -> bool {
        self.gpu_fault.is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_gpu_faulted_for_test(&self) -> bool {
        self.is_gpu_faulted()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn swap_scale_read_ops_for_test(&self) -> u64 {
        self.swap_file.scale_read_ops.load(Ordering::Relaxed)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reset_swap_scale_read_ops_for_test(&self) {
        self.swap_file.scale_read_ops.store(0, Ordering::Relaxed);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn swap_scale_write_ops_for_test(&self) -> u64 {
        self.swap_file.scale_write_ops.load(Ordering::Relaxed)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reset_swap_scale_write_ops_for_test(&self) {
        self.swap_file.scale_write_ops.store(0, Ordering::Relaxed);
    }

    #[cfg(all(target_os = "macos", feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn swap_rmw_pread_count_for_test(&self) -> u64 {
        self.swap_file.rmw_pread_count.load(Ordering::Relaxed)
    }

    #[cfg(all(target_os = "macos", feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn reset_swap_rmw_pread_count_for_test(&self) {
        self.swap_file.rmw_pread_count.store(0, Ordering::Relaxed);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn last_install_staged_scale_read_ops_for_test(&self) -> u64 {
        self.last_install_staged_scale_read_ops
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn inject_next_commit_sync_error_for_test(&mut self, err: &str) {
        self.injected_commit_sync_error = Some(err.to_string());
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn inject_stream_sync_error_for_test(&mut self, stream_index: i32, err: &str) {
        self.injected_stream_sync_error = Some((stream_index, err.to_string()));
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_pending_readers_for_test(&self, layer: usize) -> &[MxArray] {
        &self.layers[layer].pending_readers
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_evicted_any_for_test(&self, layer: usize) -> bool {
        self.layers[layer].evicted_any
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_has_index_array_for_test(&self, layer: usize) -> bool {
        self.layers[layer].index_array.is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn drain_writer_for_test(&self) -> Result<()> {
        self.writer.drain()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_writer_paused_for_test(&self, paused: bool) {
        self.writer.set_paused(paused);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn writer_reserve_staging_for_test(&self, bytes: u64) -> Result<TestStagingLease> {
        self.writer.reserve_staging(bytes).map(TestStagingLease)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn writer_reserved_bytes_for_test(&self) -> u64 {
        self.writer.reserved_bytes()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn writer_peak_reserved_bytes_for_test(&self) -> u64 {
        self.writer.peak_reserved_bytes()
    }

    /// On-GPU / on-SSD KV storage format of this pool.
    pub fn format(&self) -> SsdKvFormat {
        self.format
    }

    /// Whether this pool stores its 8-row index planes as FP8 E4M3 (`uint8`).
    pub fn index_is_fp8(&self) -> bool {
        self.planes.index_dtype() == MetalDtype::Fp8E4M3
    }

    /// Per-layer adaptive residency prices (`price[q]` in `[0.0, 2.5]`).
    pub fn layer_residency_prices(&self) -> &[f32] {
        &self.layer_residency_price
    }

    /// Effective residency bonus for QSA `layer` (`0.0` when `layer` has no
    /// cold blocks or when disabled via `MLX_QWEN4_SSD_KV_RESIDENCY_BONUS`).
    ///
    /// Quantized to `0.25` steps so `Qwen4SsdKvAttentionBatchCuda::is_equivalent`
    /// hits MLX's CUDA Graph cache across consecutive decode tokens instead of
    /// re-capturing graphs on every floating-point controller drift.
    pub fn residency_bonus_for_layer(&self, layer: usize) -> f32 {
        if !self.has_cold_blocks(layer) {
            return 0.0;
        }
        match self.residency_bonus_cfg {
            ResidencyBonusConfig::Disabled => 0.0,
            ResidencyBonusConfig::Adaptive { base_scale } => {
                let raw = base_scale
                    + self
                        .layer_residency_price
                        .get(layer)
                        .copied()
                        .unwrap_or(0.0);
                (raw * 4.0).round() * 0.25
            }
        }
    }

    /// Update MFlashKV's per-layer adaptive residency price (`price[q]`) using
    /// an integral controller with a per-row miss budget of 16 blocks (capped
    /// at 128 blocks/step).
    pub fn update_layer_residency_price(&mut self, layer: usize, misses: usize, batch_rows: usize) {
        let Some(p) = self.layer_residency_price.get_mut(layer) else {
            return;
        };
        let bs = batch_rows.max(1);
        let budget = (16 * bs).min(128);
        let excess = (misses as f32 - budget as f32) / (192.0 * bs as f32);
        *p = (*p + excess).clamp(0.0, 2.5);
    }

    /// Whether every layer's pending GPU KV/index write arrays and reader
    /// outputs have already been submitted/evaluated (`is_available() == true`),
    /// meaning an immediately preceding `default_stream(Gpu)` sync guarantees
    /// all prior GPU work on every layer has completed.
    pub fn all_layers_writers_and_readers_submitted(&self) -> bool {
        if self.gpu_fault.is_some() {
            return false;
        }
        let cur_stream = active_gpu_stream();
        self.layers.iter().all(|state| {
            let bt = &state.shared_bt;
            let bt_active = bt.gpu_read_in_flight
                || bt.read_stream.is_some()
                || !bt.extra_read_streams.is_empty();
            let bt_ok = !bt_active
                || (!bt.expecting_reader
                    && bt.extra_read_streams.is_empty()
                    && bt.read_stream.is_some_and(|st| stream_eq(st, cur_stream))
                    && bt.pending_bt_readers.iter().all(MxArray::is_available));
            !state.sync_forced
                && state.extra_streams.is_empty()
                && (!state.gpu_busy
                    || state
                        .submitted_stream
                        .is_some_and(|st| stream_eq(st, cur_stream)))
                && state
                    .submitted_stream
                    .is_none_or(|st| stream_eq(st, cur_stream))
                && bt_ok
                && state.pending_writers.iter().all(MxArray::is_available)
                && state.submitted_writers.iter().all(MxArray::is_available)
                && state.pending_readers.iter().all(MxArray::is_available)
                && (!state.index_dirty
                    || state.index_array.as_ref().is_none_or(MxArray::is_available))
        })
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.planes.allocated_bytes().saturating_add(
            self.coordinator_accounting
                .shared_bt_live_bytes
                .load(Ordering::Acquire),
        )
    }

    /// Host RAM consumed by the live F32 K/V scale sidecars across all QSA
    /// layers for the pool's actual allocated aggregate slab capacity (`0` on
    /// CUDA formats that do not keep an Int8 host scale sidecar).
    pub fn scale_sidecar_bytes(&self) -> u64 {
        if self.format != SsdKvFormat::Int8 {
            return 0;
        }
        (self.layers.len() as u64)
            .saturating_mul(self.slab_hash.len() as u64)
            .saturating_mul((SSD_KV_SLAB_BLOCKS * SSD_KV_SCALE_BYTES_PER_BLOCK) as u64)
    }

    /// Coordinator-reserved byte total: preserves the full normal-planes
    /// reservation across layer-grouped prefill (so sibling loads never
    /// double-spend headroom that warm exit / abort / reset will reclaim)
    /// plus all physically live `LayerSharedBt` Metal buffers (including any
    /// buffers still retained by surviving external MLX views).
    #[inline]
    fn coordinator_reserved_bytes(&self) -> u64 {
        let planes_reserved = self
            .planes
            .allocated_bytes()
            .max(self.coordinator_accounting.normal_planes_bytes);
        planes_reserved.saturating_add(
            self.coordinator_accounting
                .shared_bt_live_bytes
                .load(Ordering::Acquire),
        )
    }

    /// Wire this pool's live Metal byte reservation (normal-plane floor +
    /// physically live `LayerSharedBt` Metal buffers) into
    /// `cache_limit::coordinator()` via weak counters and enforce
    /// `ceiling_bytes` under `pool_growth_lock()` before lazily allocating or
    /// growing `LayerSharedBt` tables.
    pub(crate) fn attach_memory_coordinator(
        &mut self,
        guard: &crate::cache_limit::PoolCacheLimitGuard,
        ceiling_bytes: u64,
    ) {
        let planes_reserved = self
            .planes
            .allocated_bytes()
            .max(self.coordinator_accounting.normal_planes_bytes);
        self.coordinator_accounting
            .planes_reserved_bytes
            .store(planes_reserved, Ordering::Release);
        self.coordinator_accounting.pool_guard_id = Some(guard.id());
        self.coordinator_accounting.memory_ceiling_bytes = ceiling_bytes;
        let total = self.coordinator_reserved_bytes();
        let weak_planes = Arc::downgrade(&self.coordinator_accounting.planes_reserved_bytes);
        let weak_bt = Arc::downgrade(&self.coordinator_accounting.shared_bt_live_bytes);
        crate::cache_limit::coordinator().set_pool_live_reader_with_token(
            guard.id(),
            self.pool_id,
            Some(Arc::new(move || {
                let p = weak_planes.upgrade().map(|a| a.load(Ordering::Acquire));
                let b = weak_bt.upgrade().map(|a| a.load(Ordering::Acquire));
                match (p, b) {
                    (None, None) => None,
                    (p, b) => Some(p.unwrap_or(0).saturating_add(b.unwrap_or(0))),
                }
            })),
        );
        crate::cache_limit::coordinator().update_pool(guard.id(), total);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn attach_memory_coordinator_for_test(
        &mut self,
        guard: &crate::cache_limit::PoolCacheLimitGuard,
        ceiling_bytes: u64,
    ) {
        self.attach_memory_coordinator(guard, ceiling_bytes);
    }

    #[inline]
    fn sync_live_allocated_bytes(&self) {
        let planes_reserved = self
            .planes
            .allocated_bytes()
            .max(self.coordinator_accounting.normal_planes_bytes);
        self.coordinator_accounting
            .planes_reserved_bytes
            .store(planes_reserved, Ordering::Release);
        let total = planes_reserved.saturating_add(
            self.coordinator_accounting
                .shared_bt_live_bytes
                .load(Ordering::Acquire),
        );
        if let Some(guard_id) = self.coordinator_accounting.pool_guard_id {
            crate::cache_limit::coordinator().update_pool(guard_id, total);
        }
    }

    pub fn required_swap_bytes(&self) -> u64 {
        self.swap_file.required_bytes
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn hot_slots(&self) -> u32 {
        self.hot_slots
    }

    pub fn max_tokens(&self) -> u32 {
        self.max_tokens
    }

    pub fn max_logical_blocks(&self) -> u32 {
        self.max_logical_blocks
    }

    pub fn stats(&self) -> &SsdKvStats {
        &self.stats
    }

    pub fn record_lookahead_launch(&mut self, blended: bool) {
        self.stats.lookahead_launches = self.stats.lookahead_launches.saturating_add(1);
        if blended {
            self.stats.lookahead_blends = self.stats.lookahead_blends.saturating_add(1);
        }
    }

    pub fn record_lookahead_hit(&mut self) {
        self.stats.lookahead_hits = self.stats.lookahead_hits.saturating_add(1);
    }

    pub fn record_score_resident_call(&mut self) {
        self.stats.score_resident_calls = self.stats.score_resident_calls.saturating_add(1);
    }

    /// Current adaptive cache-hit bonus configuration for this pool.
    pub fn cache_bonus_config(&self) -> SsdKvCacheBonusConfig {
        self.cache_bonus
    }

    /// Current adaptive cache-hit residency bonus `price[layer]` (`0.0` when
    /// disabled or out of range).
    pub fn layer_cache_bonus(&self, layer: usize) -> f32 {
        if !self.cache_bonus.is_active() || layer >= self.layers.len() {
            return 0.0;
        }
        self.layers[layer].price
    }

    /// Update per-layer adaptive cache-hit bonus `price[layer]` from the
    /// observed predicted cold SSD blocks read in a committed prefetch wave:
    ///
    /// `budget = read_budget_per_row * batch_rows`
    /// `excess = (cold_blocks_read - budget) / (topk * batch_rows)`
    /// `price[layer] = clamp(price[layer] + excess, 0.0, max_price)`
    pub fn update_layer_cache_bonus(
        &mut self,
        layer: usize,
        cold_blocks_read: usize,
        topk: usize,
        batch_rows: usize,
    ) -> f32 {
        if !self.cache_bonus.is_active()
            || layer >= self.layers.len()
            || topk == 0
            || batch_rows == 0
        {
            return 0.0;
        }
        let budget = self
            .cache_bonus
            .read_budget_per_row
            .saturating_mul(batch_rows) as f32;
        let denom = topk.saturating_mul(batch_rows) as f32;
        let excess = (cold_blocks_read as f32 - budget) / denom;
        let next = (self.layers[layer].price + excess).clamp(0.0, self.cache_bonus.max_price);
        self.layers[layer].price = next;
        if layer < self.stats.layer_prices.len() {
            self.stats.layer_prices[layer] = next;
        }
        next
    }

    /// Reset all per-layer adaptive cache-hit bonus prices to `0.0`.
    pub fn reset_cache_bonus_prices(&mut self) {
        for state in &mut self.layers {
            state.price = 0.0;
        }
        self.stats.layer_prices.fill(0.0);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_cache_bonus_config_for_test(&mut self, mut cfg: SsdKvCacheBonusConfig) {
        if cfg.read_budget_per_row == 0 || !cfg.max_price.is_finite() || cfg.max_price <= 0.0 {
            cfg.enabled = false;
        }
        self.cache_bonus = cfg;
        if !self.cache_bonus.is_active() {
            self.reset_cache_bonus_prices();
        } else {
            for (l, state) in self.layers.iter_mut().enumerate() {
                state.price = state.price.clamp(0.0, self.cache_bonus.max_price);
                if l < self.stats.layer_prices.len() {
                    self.stats.layer_prices[l] = state.price;
                }
            }
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_evict_policy_lru_for_test(&mut self, use_lru: bool) {
        self.evict_policy = if use_lru {
            EvictPolicy::Lru
        } else {
            EvictPolicy::Clock
        };
    }

    pub fn log_phase_delta(&mut self, label: &str) {
        let cur = &self.stats;
        let prev = &self.last_logged_stats;
        let d_hits = cur.hot_hits.saturating_sub(prev.hot_hits);
        let d_inflight = cur.inflight_hits.saturating_sub(prev.inflight_hits);
        let d_reads = cur.ssd_reads.saturating_sub(prev.ssd_reads);
        let d_read_blks = cur.ssd_read_blocks.saturating_sub(prev.ssd_read_blocks);
        let d_read_bytes = cur.ssd_read_bytes.saturating_sub(prev.ssd_read_bytes);
        let d_read_us = cur.ssd_read_micros.saturating_sub(prev.ssd_read_micros);
        let d_warm_blks = cur
            .prefill_warm_read_blocks
            .saturating_sub(prev.prefill_warm_read_blocks);
        let d_evict = cur.evictions.saturating_sub(prev.evictions);
        let d_writes = cur.ssd_writes.saturating_sub(prev.ssd_writes);
        let d_write_blks = cur.ssd_write_blocks.saturating_sub(prev.ssd_write_blocks);
        let d_syncs = cur.gpu_syncs.saturating_sub(prev.gpu_syncs);
        let d_sync_us = cur.gpu_sync_micros.saturating_sub(prev.gpu_sync_micros);
        let d_pw_syncs = cur.prep_write_syncs.saturating_sub(prev.prep_write_syncs);
        let d_pw_us = cur
            .prep_write_sync_micros
            .saturating_sub(prev.prep_write_sync_micros);
        let d_evict_us = cur.evict_pack_micros.saturating_sub(prev.evict_pack_micros);
        let d_bt_us = cur.bt_build_micros.saturating_sub(prev.bt_build_micros);
        let d_async_us = cur.async_wait_micros.saturating_sub(prev.async_wait_micros);
        let d_rb_calls = cur.rollback_calls.saturating_sub(prev.rollback_calls);
        let d_rb_sync_us = cur
            .rollback_sync_micros
            .saturating_sub(prev.rollback_sync_micros);
        let d_rb_drain_us = cur
            .rollback_drain_micros
            .saturating_sub(prev.rollback_drain_micros);
        let d_sub = cur.prefill_sub_tiles.saturating_sub(prev.prefill_sub_tiles);
        let d_la_launches = cur
            .lookahead_launches
            .saturating_sub(prev.lookahead_launches);
        let d_la_hits = cur.lookahead_hits.saturating_sub(prev.lookahead_hits);
        let d_score_res = cur
            .score_resident_calls
            .saturating_sub(prev.score_resident_calls);
        let d_sbt_delta = cur
            .shared_bt_delta_hits
            .saturating_sub(prev.shared_bt_delta_hits);
        let d_sbt_full = cur
            .shared_bt_full_syncs
            .saturating_sub(prev.shared_bt_full_syncs);
        let d_sbt_fb = cur
            .shared_bt_busy_fallbacks
            .saturating_sub(prev.shared_bt_busy_fallbacks);
        let d_sbt_budget_fb = cur
            .shared_bt_budget_fallbacks
            .saturating_sub(prev.shared_bt_budget_fallbacks);
        let d_sbt_patches = cur
            .shared_bt_delta_patches
            .saturating_sub(prev.shared_bt_delta_patches);
        let nlayers = self.layers.len().min(16);
        let mut per_layer_misses = String::new();
        let mut per_layer_prices = String::new();
        for l in 0..nlayers {
            let dm = cur.layer_misses[l].saturating_sub(prev.layer_misses[l]);
            let dh = cur.layer_hits[l].saturating_sub(prev.layer_hits[l]);
            if l > 0 {
                per_layer_misses.push(',');
                per_layer_prices.push(',');
            }
            per_layer_misses.push_str(&format!("L{l}:{dm}/{}", dm + dh));
            per_layer_prices.push_str(&format!("L{l}:{:.3}", cur.layer_prices[l]));
        }
        tracing::debug!(
            "Qwen4Exp ssd_kv_phase[{label}]: hits={d_hits} inflight={d_inflight} reads={d_reads} ({d_read_blks} blks, warm={d_warm_blks} blks, {:.2} MiB, {:.2} ms, async_wait={:.2} ms) | gpu_syncs={d_syncs} ({:.2} ms) pw_syncs={d_pw_syncs} ({:.2} ms) evict_pack={:.2} ms (evicts={d_evict}, wr={d_writes}/{d_write_blks}blks) bt_build={:.2} ms sbt={d_sbt_delta}/{d_sbt_full}/{d_sbt_fb}+{d_sbt_budget_fb}({d_sbt_patches}) | rollback={d_rb_calls} (sync={:.2} ms, drain={:.2} ms) sub_tiles={d_sub} | la={d_la_launches}/{d_la_hits} score_res={d_score_res} | per_layer_miss=[{per_layer_misses}] | per_layer_price=[{per_layer_prices}]",
            d_read_bytes as f64 / (1024.0 * 1024.0),
            d_read_us as f64 / 1000.0,
            d_async_us as f64 / 1000.0,
            d_sync_us as f64 / 1000.0,
            d_pw_us as f64 / 1000.0,
            d_evict_us as f64 / 1000.0,
            d_bt_us as f64 / 1000.0,
            d_rb_sync_us as f64 / 1000.0,
            d_rb_drain_us as f64 / 1000.0,
        );
        self.last_logged_stats = self.stats.clone();
    }

    pub fn add_prefill_sub_tiles(&mut self, count: u64) {
        self.stats.prefill_sub_tiles = self.stats.prefill_sub_tiles.saturating_add(count);
    }

    #[inline]
    fn pre_evict_headroom(&self) -> usize {
        if self.hot_slots < SSD_KV_MIN_HOT_SLOTS_PER_LAYER {
            return 0;
        }
        ((self.hot_slots as usize) / 64).min(64)
    }

    /// Maintain at least `min_free` pre-evicted free slots on `layer` while
    /// `layer` is already GPU-quiescent so subsequent write preparations
    /// (`prepare_write_single` / `prepare_write_blocks`) avoid redundant
    /// pre-write GPU sync barriers. Evicts ONLY `extra` slots directly without
    /// popping and re-pushing existing `free_slots`.
    fn top_up_pre_evict_headroom(&mut self, layer: usize, min_free: usize) {
        if self.gpu_fault.is_some() {
            return;
        }
        let cur_free = self.layers[layer].free_slots.len();
        if min_free == 0 || cur_free >= min_free {
            return;
        }
        let deficit = min_free - cur_free;
        let unpinned_occ = self.layers[layer].unpinned_occupied();
        let extra = deficit.min(unpinned_occ);
        if extra > 0
            && let Ok(evicted) = self.evict_slots_for_layer(layer, extra)
        {
            self.release_unmapped_slots(layer, &evicted);
        }
    }

    #[inline]
    pub fn is_layer_prefill_warm_incomplete(&self) -> bool {
        matches!(
            self.layer_prefill,
            Some(LayerPrefillPhase::WarmIncomplete(_))
        )
    }

    fn ensure_not_warm_incomplete(&self, ctx: &str) -> Result<()> {
        if matches!(
            self.layer_prefill,
            Some(LayerPrefillPhase::WarmIncomplete(_))
        ) {
            return Err(Error::from_reason(format!(
                "{ctx}: layer prefill warmup did not complete; call abort_layer_prefill() or reset()"
            )));
        }
        Ok(())
    }

    #[inline]
    fn active_layer_prefill(&self) -> Option<&LayerPrefillState> {
        match self.layer_prefill {
            Some(LayerPrefillPhase::Active(ref lp)) => Some(lp),
            _ => None,
        }
    }

    fn invalidate_inflight_prefetches(&mut self) {
        if let Some(job) = self.active_wave_job.take() {
            job.signal_abort();
        }
        self.readers.abort_active_and_wait_idle();
        for state in &mut self.layers {
            if state.reserved_count > 0 {
                for s in 0..state.pinned.len() {
                    if state.pinned[s] == 2 {
                        state.pinned[s] = 0;
                        debug_assert_eq!(state.slot_to_global[s], -1);
                        state.free_slots.push(s as u32);
                    }
                }
                state.reserved_count = 0;
            }
        }
        self.active_prefetch = None;
        self.prefetch_epoch = self.prefetch_epoch.wrapping_add(1);
    }

    /// Ensure normal per-layer Metal KV+scale buffers are allocated and ready
    /// before mutating pool state or creating GPU views. Rejects active layer
    /// prefill and incomplete post-prefill warmup. When `self.layer_prefill` is
    /// `None` (or `WarmIncomplete` with no active sequences) and all sequences
    /// are empty (e.g., after a failed `exit_layer_prefill` /
    /// `abort_layer_prefill` under temporary OOM), attempts to self-heal by
    /// reallocating normal KV planes while preserving any cached prefix slabs
    /// and their `index` planes.
    fn ensure_normal_kv_planes(&mut self, ctx: &str) -> Result<()> {
        let has_preserved_cache =
            self.cached_unpinned_slab_count() > 0 || self.sealed_slab_count > 0;
        match self.layer_prefill {
            Some(LayerPrefillPhase::Active(_)) => {
                return Err(Error::from_reason(format!(
                    "{ctx}: pool is in layer-prefill mode"
                )));
            }
            Some(LayerPrefillPhase::WarmIncomplete(_))
                if self.planes.has_all_normal_kv_planes() || self.active_seq_count() > 0 =>
            {
                return Err(Error::from_reason(format!(
                    "{ctx}: layer prefill warmup did not complete; call abort_layer_prefill() or reset()"
                )));
            }
            Some(LayerPrefillPhase::WarmIncomplete(_)) if has_preserved_cache => {
                return self.abort_layer_prefill().map_err(|err| {
                    Error::from_reason(format!(
                        "{ctx}: failed to restore missing normal KV planes while preserving cached prefixes: {err}"
                    ))
                });
            }
            Some(LayerPrefillPhase::WarmIncomplete(_)) | None => {}
        }
        if self.planes.has_all_normal_kv_planes() {
            return Ok(());
        }
        let all_seqs_empty = self
            .seqs
            .iter()
            .flatten()
            .all(|s| s.tokens.is_empty() && s.materialized_blocks == 0);
        if all_seqs_empty {
            if has_preserved_cache {
                self.invalidate_inflight_prefetches();
                let t_sync = Instant::now();
                let streams = collect_recorded_streams(&self.layers);
                self.synchronize_recorded_and_gpu_streams_checked(
                    &streams,
                    "qwen4::ssd_kv::ensure_normal_kv_planes",
                )?;
                self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
                self.stats.gpu_sync_micros = self
                    .stats
                    .gpu_sync_micros
                    .saturating_add(t_sync.elapsed().as_micros() as u64);
                self.discard_pending_gpu_writes();
                let _ = self.writer.drain();
                let hot = self.hot_slots;
                for state in &mut self.layers {
                    state.current_kv_views = None;
                    state.pending_writers.clear();
                    state.submitted_writers.clear();
                    state.pending_readers.clear();
                    state.index_array = None;
                    state.index_dirty = false;
                    state.sync_forced = false;
                    state.gpu_busy = false;
                    state.submitted_stream = None;
                    state.extra_streams.clear();
                    state.shared_bt.clear_gpu_read_in_flight();
                    state.clear_hot_slots_preserving_disk(hot);
                    state.evicted_any = false;
                    state.mark_meta_full_sync(true);
                }
                if let Some(planes_mut) = Arc::get_mut(&mut self.planes) {
                    let exit_res = planes_mut.exit_layer_prefill();
                    self.sync_live_allocated_bytes();
                    exit_res.map_err(|err| {
                        Error::from_reason(format!(
                            "{ctx}: failed to restore missing normal KV planes: {err}"
                        ))
                    })?;
                    // `exit_layer_prefill` allocates freshly zeroed Metal KV+scale
                    // planes while leaving preserved `layer.index` planes untouched.
                    self.layer_prefill = None;
                    return Ok(());
                }
            } else {
                self.invalidate_inflight_prefetches();
                for state in &mut self.layers {
                    state.current_kv_views = None;
                    state.pending_writers.clear();
                    state.submitted_writers.clear();
                    state.pending_readers.clear();
                    state.index_array = None;
                    state.index_dirty = false;
                    state.sync_forced = false;
                    state.gpu_busy = false;
                    state.submitted_stream = None;
                    state.extra_streams.clear();
                    state.shared_bt.reset();
                    state.mark_meta_full_sync(true);
                }
                if let Some(planes_mut) = Arc::get_mut(&mut self.planes) {
                    let exit_res = planes_mut.exit_layer_prefill();
                    // SAFETY: `all_seqs_empty` holds, no preserved cached prefix
                    // slabs exist, all views and active reader jobs were cleared
                    // above, and `&mut self` guarantees exclusive CPU access.
                    let zero_res = match &exit_res {
                        Ok(()) => unsafe { planes_mut.zero_all() },
                        Err(_) => Ok(()),
                    };
                    self.sync_live_allocated_bytes();
                    exit_res.map_err(|err| {
                        Error::from_reason(format!(
                            "{ctx}: failed to restore missing normal KV planes: {err}"
                        ))
                    })?;
                    if let Err(err) = zero_res {
                        let msg = format!("{ctx}: failed to clear restored KV planes: {err}");
                        self.planes_corrupted = true;
                        self.writer.mark_unusable(msg.clone());
                        return Err(Error::from_reason(msg));
                    }
                    self.layer_prefill = None;
                    return Ok(());
                }
            }
        }
        Err(Error::from_reason(format!(
            "{ctx}: normal KV planes are missing; call reset() or replace SsdKvPool"
        )))
    }

    fn release_wave_layers(&mut self, wave_layers: &mut [Option<PendingWaveLayer>]) {
        for (layer, slot_opt) in wave_layers.iter_mut().enumerate() {
            if let Some(entry) = slot_opt.take()
                && !entry.committed
                && layer < self.layers.len()
            {
                let mut all_slots: Vec<u32> =
                    Vec::with_capacity(entry.mapped.len() + entry.write_slots.len());
                all_slots.extend(entry.mapped.iter().map(|&(_, s)| s));
                all_slots.extend(entry.write_slots.iter().map(|&(_, s)| s));
                if !all_slots.is_empty() {
                    self.release_unmapped_slots(layer, &all_slots);
                }
            }
        }
    }

    // ========================================================================
    // Multi-Sequence Registry & Virtual Slab Management
    // ========================================================================

    fn alloc_seq_slot(&mut self) -> Result<u16> {
        if let Some(slot) = self.free_seq_slots.pop() {
            return Ok(slot);
        }
        let next = self.seqs.len();
        if next >= MAX_CONCURRENT_SEQS {
            return Err(Error::from_reason(format!(
                "SsdKvPool: {SSD_KV_SEQ_SLOT_EXHAUSTED_MSG} {MAX_CONCURRENT_SEQS}"
            )));
        }
        self.seqs.push(None);
        Ok(next as u16)
    }

    #[inline]
    fn bump_slab_gen(&mut self, gslab: u32) {
        let gi = gslab as usize;
        if gi < self.slab_gen.len() {
            self.slab_gen[gi] = self.next_slab_gen;
            self.next_slab_gen = self.next_slab_gen.wrapping_add(1).max(1);
        }
    }

    #[inline]
    fn insert_hash_slab(&mut self, digest: [u8; 32], gslab: u32) {
        let slabs = self.hash_to_slabs.entry(digest).or_default();
        if !slabs.contains(&gslab) {
            slabs.push(gslab);
        }
    }

    #[inline]
    fn remove_hash_slab(&mut self, digest: &[u8; 32], gslab: u32) {
        if let Some(slabs) = self.hash_to_slabs.get_mut(digest) {
            if let Some(pos) = slabs.iter().position(|&g| g == gslab) {
                slabs.remove(pos);
            }
            if slabs.is_empty() {
                self.hash_to_slabs.remove(digest);
            }
        }
    }

    #[inline]
    fn set_slab_sealed(&mut self, gslab: u32, digest: [u8; 32]) {
        let gi = gslab as usize;
        if let Some(prev) = self.slab_hash[gi] {
            if prev == digest {
                self.insert_hash_slab(digest, gslab);
                return;
            }
            self.remove_hash_slab(&prev, gslab);
            self.sealed_slab_count = self.sealed_slab_count.saturating_sub(1);
        }
        self.slab_hash[gi] = Some(digest);
        self.sealed_slab_count = self.sealed_slab_count.saturating_add(1);
        self.insert_hash_slab(digest, gslab);
    }

    #[inline]
    fn clear_slab_sealed(&mut self, gslab: u32) -> Option<[u8; 32]> {
        let gi = gslab as usize;
        let digest = self.slab_hash[gi].take()?;
        self.sealed_slab_count = self.sealed_slab_count.saturating_sub(1);
        self.remove_hash_slab(&digest, gslab);
        Some(digest)
    }

    #[inline]
    fn ensure_slab_mutable(&self, gslab: usize, ctx: &str) -> Result<()> {
        if gslab < self.slab_hash.len()
            && (self.slab_hash[gslab].is_some() || self.slab_refcount[gslab] > 1)
        {
            return Err(Error::from_reason(format!(
                "{ctx}: cannot write into immutable sealed/shared prefix slab {gslab} (sealed={}, refcount={})",
                self.slab_hash[gslab].is_some(),
                self.slab_refcount[gslab]
            )));
        }
        Ok(())
    }

    fn push_cached_lru(&mut self, gslab: u32) {
        let gi = gslab as usize;
        debug_assert_eq!(self.slab_refcount[gi], 0);
        debug_assert!(self.slab_hash[gi].is_some());
        if self.in_cached_lru[gi] {
            return;
        }
        self.cached_lru_clock = self.cached_lru_clock.wrapping_add(1).max(1);
        let lru_gen = self.cached_lru_clock;
        self.cached_lru_gen[gi] = lru_gen;
        self.in_cached_lru[gi] = true;
        self.cached_unpinned_count = self.cached_unpinned_count.saturating_add(1);
        self.cached_lru.push_back((gslab, lru_gen));
        let cap = (self.slab_alloc.total_slabs as usize)
            .saturating_mul(2)
            .max(16);
        if self.cached_lru.len() > cap {
            let in_lru = &self.in_cached_lru;
            let gens = &self.cached_lru_gen;
            self.cached_lru
                .retain(|&(g, entry_gen)| in_lru[g as usize] && gens[g as usize] == entry_gen);
        }
    }

    /// Detach any hot slots, clear `on_disk` / `scales_sidecar`, and clean up
    /// `pinned_ones` across all layers for the global block ranges `ranges`.
    /// Callers MUST ensure GPU quiescence and write-behind invalidation for
    /// `ranges` beforehand.
    fn clear_global_slab_ranges(&mut self, ranges: &[(u32, u32)]) {
        for state in &mut self.layers {
            for &(lo, hi) in ranges {
                for gb in (lo as usize)..(hi as usize) {
                    let slot = state.global_to_slot[gb];
                    if slot >= 0 {
                        let s = slot as usize;
                        debug_assert!(state.slot_to_global[s] >= 0);
                        state.global_to_slot[gb] = -1;
                        state.slot_to_global[s] = -1;
                        #[cfg(not(target_os = "macos"))]
                        {
                            state.clear_global_resident_bit(gb);
                        }
                        state.occupied_count -= 1;
                        state.dirty[s] = 0;
                        state.referenced[s] = 0;
                        state.pinned[s] = 0;
                        state.lru_remove(slot as u32);
                        state.free_slots.push(slot as u32);
                    }
                    state.on_disk[gb] = 0;
                    state.clear_scales_for_block(gb);
                }
            }
            state
                .pinned_ones
                .retain(|&slot| state.pinned[slot as usize] == 1);
        }
    }

    /// Unseal and reclaim every unpinned (`slab_refcount == 0`) sealed slab
    /// whose `(global_slab, slab_gen)` is NOT referenced by any live
    /// `SsdPrefixCellStore` entry (`live_cell_chains`), enforcing the strict
    /// invariant that zero orphaned unpinned sealed slabs remain in
    /// `hash_to_slabs`.
    ///
    /// Runs in O(1) with zero GPU syncs when no orphaned unpinned slabs exist.
    pub fn unseal_orphaned_cached_slabs(
        &mut self,
        live_cell_chains: &std::collections::HashSet<(u32, u64)>,
    ) -> Result<usize> {
        if self.cached_unpinned_count == 0
            || self.is_gpu_faulted()
            || self.in_layer_prefill()
            || !self.has_normal_kv_planes()
        {
            return Ok(0);
        }
        let mut orphans: Vec<u32> = Vec::new();
        for gi in 0..self.slab_hash.len() {
            if self.slab_hash[gi].is_some()
                && self.slab_refcount[gi] == 0
                && !live_cell_chains.contains(&(gi as u32, self.slab_gen[gi]))
            {
                orphans.push(gi as u32);
            }
        }
        if orphans.is_empty() {
            return Ok(0);
        }
        if self.any_layer_gpu_busy() {
            self.sync_all_layers_for_commit("qwen4::ssd_kv::unseal_orphaned_cached_slabs")?;
        }
        let orphan_ranges = slabs_to_global_ranges(&orphans);
        self.writer.invalidate_global_ranges(None, &orphan_ranges)?;
        self.clear_global_slab_ranges(&orphan_ranges);

        for &gslab in &orphans {
            let gi = gslab as usize;
            self.clear_slab_sealed(gslab);
            if self.in_cached_lru[gi] {
                self.in_cached_lru[gi] = false;
                self.cached_unpinned_count = self.cached_unpinned_count.saturating_sub(1);
            }
            self.slab_seq_mask[gi] = 0;
            self.slab_local_idx[gi] = 0;
            self.slab_refcount[gi] = 0;
            self.bump_slab_gen(gslab);
        }
        let in_lru = &self.in_cached_lru;
        let gens = &self.cached_lru_gen;
        self.cached_lru
            .retain(|&(g, entry_gen)| in_lru[g as usize] && gens[g as usize] == entry_gen);
        self.slab_alloc.free_all(&orphans);
        self.slab_eviction_epoch = self.slab_eviction_epoch.wrapping_add(1);
        Ok(orphans.len())
    }

    /// Unseal any pinned (`slab_refcount >= 1`) sealed slabs whose
    /// `(global_slab, slab_gen)` is NOT referenced by any live entry in
    /// `live_cell_chains`, removing them from `hash_to_slabs` and clearing
    /// `slab_hash` while keeping `slab_refcount`, `slab_seq_mask`,
    /// `virtual_slabs`, hot slots, `on_disk`, `scales_sidecar`, and index
    /// pages completely intact.
    ///
    /// Runs in O(1) when no slabs are sealed with ZERO GPU syncs and ZERO
    /// disk I/O.
    pub fn unseal_unbacked_pinned_slabs(
        &mut self,
        live_cell_chains: &std::collections::HashSet<(u32, u64)>,
    ) -> usize {
        if self.sealed_slab_count == 0 {
            return 0;
        }
        let mut unsealed = 0usize;
        for gi in 0..self.slab_hash.len() {
            if self.slab_refcount[gi] >= 1
                && self.slab_hash[gi].is_some()
                && !live_cell_chains.contains(&(gi as u32, self.slab_gen[gi]))
            {
                let gslab = gi as u32;
                self.clear_slab_sealed(gslab);
                debug_assert!(!self.in_cached_lru[gi]);
                self.bump_slab_gen(gslab);
                unsealed += 1;
            }
        }
        if unsealed > 0 {
            self.slab_eviction_epoch = self.slab_eviction_epoch.wrapping_add(1);
        }
        unsealed
    }

    /// Allocate `count` clean global slabs, drawing from `slab_alloc.free_slabs`
    /// first and reclaiming LRU victims from `cached_lru` (`refcount == 0`) if
    /// needed (ensuring GPU quiescence once across layers, invalidating
    /// write-behind, detaching hot slots, and clearing disk/scales/hash state).
    fn allocate_slabs(&mut self, count: usize, ctx: &str) -> Result<Vec<u32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let avail = self.free_and_reclaimable_slab_count();
        if count > avail {
            return Err(Error::from_reason(format!(
                "{ctx}: {SSD_KV_SLAB_EXHAUSTED_MSG} (need {count} more slabs, {} free + {} cached reclaimable of {})",
                self.free_slab_count(),
                self.cached_unpinned_slab_count(),
                self.slab_alloc.total_slabs
            )));
        }
        let from_free = self.slab_alloc.free_slabs_count().min(count);
        let need_reclaim = count - from_free;
        if need_reclaim == 0 {
            let slabs = self.slab_alloc.alloc_n(count).ok_or_else(|| {
                Error::from_reason(format!(
                    "{ctx}: {SSD_KV_SLAB_EXHAUSTED_MSG} (need {count} slabs)"
                ))
            })?;
            for &gslab in &slabs {
                self.bump_slab_gen(gslab);
            }
            return Ok(slabs);
        }

        // Ensure GPU quiescence ONCE across layers before reclaiming any cached
        // slab so a recently-released turn's GPU read on a cached slab cannot
        // race with slab reuse.
        if self.any_layer_gpu_busy() {
            self.ensure_all_layers_gpu_quiescent_checked(ctx)?;
        }

        // Collect `need_reclaim` valid LRU victims without mutating metadata yet
        // so any write-behind error restores `cached_lru` atomically.
        let mut victims: Vec<(u32, u64)> = Vec::with_capacity(need_reclaim);
        while victims.len() < need_reclaim {
            let Some((v, lru_gen)) = self.cached_lru.pop_front() else {
                break;
            };
            let vi = v as usize;
            if self.in_cached_lru[vi]
                && self.cached_lru_gen[vi] == lru_gen
                && self.slab_refcount[vi] == 0
                && self.slab_hash[vi].is_some()
            {
                victims.push((v, lru_gen));
            }
        }
        if victims.len() < need_reclaim {
            for entry in victims.into_iter().rev() {
                self.cached_lru.push_front(entry);
            }
            return Err(Error::from_reason(format!(
                "{ctx}: {SSD_KV_SLAB_EXHAUSTED_MSG} (cached_lru underflow: need {need_reclaim})"
            )));
        }

        let victim_ids: Vec<u32> = victims.iter().map(|&(v, _)| v).collect();
        let victim_ranges = slabs_to_global_ranges(&victim_ids);
        if let Err(err) = self.writer.invalidate_global_ranges(None, &victim_ranges) {
            for entry in victims.into_iter().rev() {
                self.cached_lru.push_front(entry);
            }
            return Err(err);
        }

        // Infallibly clean and reclaim all chosen victims.
        self.clear_global_slab_ranges(&victim_ranges);

        for &v in &victim_ids {
            let vi = v as usize;
            self.clear_slab_sealed(v);
            self.in_cached_lru[vi] = false;
            self.cached_unpinned_count = self.cached_unpinned_count.saturating_sub(1);
            self.slab_seq_mask[vi] = 0;
            self.slab_local_idx[vi] = 0;
            self.slab_refcount[vi] = 0;
            self.slab_eviction_epoch = self.slab_eviction_epoch.wrapping_add(1);
        }

        let mut out = Vec::with_capacity(count);
        if from_free > 0 {
            let free_batch = self.slab_alloc.alloc_n(from_free).ok_or_else(|| {
                Error::from_reason(format!(
                    "{ctx}: {SSD_KV_SLAB_EXHAUSTED_MSG} (free_slabs underflow)"
                ))
            })?;
            out.extend_from_slice(&free_batch);
        }
        out.extend_from_slice(&victim_ids);
        for &gslab in &out {
            self.bump_slab_gen(gslab);
        }
        Ok(out)
    }

    fn register_seq_with_slabs(
        &mut self,
        seq_id: u32,
        salt: u64,
        tokens: Vec<u32>,
        slabs: &[u32],
        materialized_blocks: usize,
        claimed_slabs: &mut [bool],
    ) -> Result<u16> {
        if self.seq_id_to_slot.contains_key(&seq_id) {
            return Err(Error::from_reason(format!(
                "SsdKvPool: seq {seq_id} is already registered"
            )));
        }
        let mut new_slabs: Vec<u32> = Vec::with_capacity(slabs.len());
        for (local_slab_idx, &gslab) in slabs.iter().enumerate() {
            if slabs[..local_slab_idx].contains(&gslab) {
                return Err(Error::from_reason(format!(
                    "SsdKvPool: seq {seq_id} duplicate slab {gslab}"
                )));
            }
            let gi = gslab as usize;
            if gi >= claimed_slabs.len() {
                return Err(Error::from_reason(format!(
                    "SsdKvPool: seq {seq_id} slab {gslab} >= total_slabs {}",
                    claimed_slabs.len()
                )));
            }
            if claimed_slabs[gi] {
                if self.slab_refcount[gi] == 0 {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool: seq {seq_id} cannot share unpinned cached_only slab {gslab}"
                    )));
                }
                if self.slab_local_idx[gi] != local_slab_idx as u32 {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool: seq {seq_id} shared slab {gslab} local_idx mismatch ({} vs {local_slab_idx})",
                        self.slab_local_idx[gi]
                    )));
                }
            } else {
                new_slabs.push(gslab);
            }
        }
        self.slab_alloc.alloc_specific(&new_slabs)?;
        let seq_slot = match self.alloc_seq_slot() {
            Ok(slot) => slot,
            Err(err) => {
                self.slab_alloc.free_all(&new_slabs);
                return Err(err);
            }
        };
        let num_layers = self.layers.len();
        let mut seq = SsdSeqState::new(seq_id, seq_slot, salt, num_layers);
        seq.tokens = tokens;
        seq.materialized_blocks = materialized_blocks;
        seq.append_slabs(slabs);
        for (local_slab_idx, &gslab) in slabs.iter().enumerate() {
            let gi = gslab as usize;
            if !claimed_slabs[gi] {
                claimed_slabs[gi] = true;
                self.slab_seq_mask[gi] = 1u64 << seq_slot;
                self.slab_local_idx[gi] = local_slab_idx as u32;
                self.slab_refcount[gi] = 1;
                self.slab_hash[gi] = None;
                self.bump_slab_gen(gslab);
            } else {
                self.slab_seq_mask[gi] |= 1u64 << seq_slot;
                self.slab_refcount[gi] = self.slab_refcount[gi].saturating_add(1);
                debug_assert_eq!(self.slab_seq_mask[gi].count_ones(), self.slab_refcount[gi]);
            }
        }
        self.seq_id_to_slot.insert(seq_id, seq_slot);
        self.seqs[seq_slot as usize] = Some(seq);
        Ok(seq_slot)
    }

    fn seq_slot_for(&self, seq_id: u32, ctx: &str) -> Result<u16> {
        self.seq_id_to_slot
            .get(&seq_id)
            .copied()
            .ok_or_else(|| Error::from_reason(format!("{ctx}: unknown seq_id {seq_id}")))
    }

    fn seq_ref(&self, seq_id: u32, ctx: &str) -> Result<&SsdSeqState> {
        let slot = self.seq_slot_for(seq_id, ctx)?;
        self.seqs[slot as usize]
            .as_ref()
            .ok_or_else(|| Error::from_reason(format!("{ctx}: missing seq slot for {seq_id}")))
    }

    fn ensure_primary_seq_slot(&mut self, ctx: &str) -> Result<u16> {
        if let Some(&slot) = self.seq_id_to_slot.get(&PRIMARY_SEQ_ID) {
            return Ok(slot);
        }
        let seq_slot = self.alloc_seq_slot()?;
        let seq = SsdSeqState::new(PRIMARY_SEQ_ID, seq_slot, 0, self.layers.len());
        self.seq_id_to_slot.insert(PRIMARY_SEQ_ID, seq_slot);
        self.seqs[seq_slot as usize] = Some(seq);
        let _ = ctx;
        Ok(seq_slot)
    }

    fn ensure_seq_slabs_for_blocks(
        &mut self,
        seq_slot: u16,
        needed_blocks: usize,
        ctx: &str,
    ) -> Result<()> {
        if needed_blocks > self.max_logical_blocks as usize {
            return Err(Error::from_reason(format!(
                "{ctx}: needed_blocks {needed_blocks} exceeds per-seq max_logical_blocks {}",
                self.max_logical_blocks
            )));
        }
        let needed_slabs = needed_blocks.div_ceil(SSD_KV_SLAB_BLOCKS);
        let cur_slabs = self.seqs[seq_slot as usize]
            .as_ref()
            .map_or(0, |s| s.virtual_slabs.len());
        if needed_slabs <= cur_slabs {
            return Ok(());
        }
        let add = needed_slabs - cur_slabs;
        let new_slabs = self.allocate_slabs(add, ctx)?;
        for (i, &gslab) in new_slabs.iter().enumerate() {
            let gi = gslab as usize;
            self.slab_seq_mask[gi] = 1u64 << seq_slot;
            self.slab_local_idx[gi] = (cur_slabs + i) as u32;
            self.slab_refcount[gi] = 1;
            self.slab_hash[gi] = None;
        }
        if let Some(seq) = self.seqs[seq_slot as usize].as_mut() {
            seq.append_slabs(&new_slabs);
        }
        Ok(())
    }

    #[inline]
    fn set_resident_bit_for_global(&mut self, layer: usize, global_b: usize) {
        #[cfg(not(target_os = "macos"))]
        {
            self.layers[layer].set_global_resident_bit(global_b);
        }
        let gslab = global_b / SSD_KV_SLAB_BLOCKS;
        let sub = global_b % SSD_KV_SLAB_BLOCKS;
        let mut mask = self.slab_seq_mask.get(gslab).copied().unwrap_or(0);
        if mask == 0 {
            return;
        }
        let local_b = (self.slab_local_idx[gslab] as usize) * SSD_KV_SLAB_BLOCKS + sub;
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(seq) = self.seqs.get_mut(s).and_then(Option::as_mut) {
                seq.set_resident_bit(layer, local_b);
            }
        }
    }

    #[inline]
    fn clear_resident_bit_for_global(&mut self, layer: usize, global_b: usize, mark_evicted: bool) {
        #[cfg(not(target_os = "macos"))]
        {
            self.layers[layer].clear_global_resident_bit(global_b);
        }
        let gslab = global_b / SSD_KV_SLAB_BLOCKS;
        let sub = global_b % SSD_KV_SLAB_BLOCKS;
        let mut mask = self.slab_seq_mask.get(gslab).copied().unwrap_or(0);
        if mask == 0 {
            return;
        }
        let local_b = (self.slab_local_idx[gslab] as usize) * SSD_KV_SLAB_BLOCKS + sub;
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(seq) = self.seqs.get_mut(s).and_then(Option::as_mut) {
                seq.clear_resident_bit(layer, local_b);
                if mark_evicted {
                    seq.evicted_any[layer] = true;
                }
            }
        }
    }

    #[inline]
    fn record_shared_bt_delta_for_global(&mut self, layer: usize, global_b: usize, hot_slot: i32) {
        let state = &mut self.layers[layer];
        if state.shared_bt.table.is_none() || state.shared_bt.full_sync_needed {
            return;
        }
        let gslab = global_b / SSD_KV_SLAB_BLOCKS;
        let sub = global_b % SSD_KV_SLAB_BLOCKS;
        let mut mask = self.slab_seq_mask.get(gslab).copied().unwrap_or(0);
        if mask == 0 {
            return;
        }
        let local_b = (self.slab_local_idx[gslab] as usize) * SSD_KV_SLAB_BLOCKS + sub;
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(seq) = self.seqs.get(s).and_then(Option::as_ref) {
                state.shared_bt.record_delta(seq.seq_id, local_b, hot_slot);
            }
        }
    }

    fn reset_all_seq_state(&mut self) {
        self.seqs.clear();
        self.seq_id_to_slot.clear();
        self.free_seq_slots.clear();
        self.slab_seq_mask.fill(0);
        self.slab_local_idx.fill(0);
        self.slab_refcount.fill(0);
        self.slab_hash.fill(None);
        for g in 0..self.slab_gen.len() {
            self.bump_slab_gen(g as u32);
        }
        self.hash_to_slabs.clear();
        self.sealed_slab_count = 0;
        self.cached_lru.clear();
        self.cached_lru_gen.fill(0);
        self.in_cached_lru.fill(false);
        self.cached_unpinned_count = 0;
        self.slab_eviction_epoch = self.slab_eviction_epoch.wrapping_add(1);
        self.slab_alloc.reset();
    }

    /// Match the longest contiguous prefix of chained 1,024-token slab digests
    /// `hashes` (`k = 0, 1, ...`) currently sealed in this pool, returning the
    /// first live `(global_slab, slab_gen)` matching each local slab index `k`.
    pub fn match_prefix_slabs_with_gens(&self, hashes: &[[u8; 32]]) -> Vec<(u32, u64)> {
        let mut matched = Vec::with_capacity(hashes.len());
        for (k, digest) in hashes.iter().enumerate() {
            let Some(slabs) = self.hash_to_slabs.get(digest) else {
                break;
            };
            let found = slabs.iter().copied().find(|&gslab| {
                let gi = gslab as usize;
                gi < self.slab_hash.len()
                    && self.slab_local_idx[gi] == k as u32
                    && self.slab_hash[gi] == Some(*digest)
            });
            let Some(gslab) = found else {
                break;
            };
            matched.push((gslab, self.slab_gen[gslab as usize]));
        }
        matched
    }

    /// Match the longest contiguous prefix of chained 1,024-token slab digests
    /// `hashes` (`k = 0, 1, ...`) currently sealed in this pool, returning the
    /// matched global slab IDs in local slab order (`0..matched.len()`).
    pub fn match_prefix_slabs(&self, hashes: &[[u8; 32]]) -> Vec<u32> {
        self.match_prefix_slabs_with_gens(hashes)
            .into_iter()
            .map(|(gslab, _)| gslab)
            .collect()
    }

    /// Returns `true` iff every `(global_slab, expected_gen)` in `chain` is still
    /// live at the exact recorded generation, sealed in `slab_hash` /
    /// `hash_to_slabs`, and at the matching local slab index `k`.
    pub fn slab_chain_live(&self, chain: &[(u32, u64)]) -> bool {
        if chain.is_empty() {
            return false;
        }
        for (k, &(gslab, expected_gen)) in chain.iter().enumerate() {
            let gi = gslab as usize;
            if self.slab_gen.get(gi) != Some(&expected_gen) {
                return false;
            }
            if self.slab_local_idx.get(gi) != Some(&(k as u32)) {
                return false;
            }
            let Some(digest) = self.slab_hash.get(gi).copied().flatten() else {
                return false;
            };
            if !self
                .hash_to_slabs
                .get(&digest)
                .is_some_and(|slabs| slabs.contains(&gslab))
            {
                return false;
            }
        }
        true
    }

    /// Returns `true` iff `chain.len() == hashes.len()` (non-empty) and every
    /// `(gslab, gen)` in `chain` is still live at that exact generation, sealed
    /// with `hashes[k]`, and positioned at local slab index `k`.
    pub fn slab_chain_live_for_hashes(&self, chain: &[(u32, u64)], hashes: &[[u8; 32]]) -> bool {
        if chain.is_empty() || chain.len() != hashes.len() {
            return false;
        }
        for (k, (&(gslab, expected_gen), &digest)) in chain.iter().zip(hashes.iter()).enumerate() {
            let gi = gslab as usize;
            if self.slab_gen.get(gi) != Some(&expected_gen) {
                return false;
            }
            if self.slab_hash.get(gi) != Some(&Some(digest)) {
                return false;
            }
            if self.slab_local_idx.get(gi) != Some(&(k as u32)) {
                return false;
            }
        }
        true
    }

    /// Register a new sequence `seq_id` pre-attached to the exact physical
    /// `(global_slab, slab_gen)` lineage `matched_chain`, verifying every
    /// generation, digest, and local slab index BEFORE incrementing any
    /// refcount.
    pub fn begin_seq_with_prefix_chain(
        &mut self,
        seq_id: u32,
        cache_salt: u64,
        prefix_tokens: &[u32],
        matched_chain: &[(u32, u64)],
    ) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::begin_seq_with_prefix_chain")?;
        self.ensure_normal_kv_planes("SsdKvPool::begin_seq_with_prefix_chain")?;
        let mut gslabs = Vec::with_capacity(matched_chain.len());
        for (k, &(gslab, expected_gen)) in matched_chain.iter().enumerate() {
            let gi = gslab as usize;
            if self.slab_gen.get(gi) != Some(&expected_gen) {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::begin_seq_with_prefix_chain: slab {gslab} at index {k} generation mismatch (expected {expected_gen}, live {:?})",
                    self.slab_gen.get(gi)
                )));
            }
            gslabs.push(gslab);
        }
        self.begin_seq_with_prefix_slabs(seq_id, cache_salt, prefix_tokens, &gslabs)
    }

    /// Register a new sequence `seq_id` pre-attached to `matched_gslabs`
    /// (sealed 1,024-token prefix slabs), pinning each slab (incrementing
    /// `slab_refcount` and setting `seq_slot` in `slab_seq_mask`) and
    /// initializing `resident_bits` + `evicted_any` from current hot-slot
    /// residency with **ZERO GPU work and ZERO disk I/O**.
    pub fn begin_seq_with_prefix_slabs(
        &mut self,
        seq_id: u32,
        cache_salt: u64,
        prefix_tokens: &[u32],
        matched_gslabs: &[u32],
    ) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::begin_seq_with_prefix_slabs")?;
        self.ensure_normal_kv_planes("SsdKvPool::begin_seq_with_prefix_slabs")?;
        if self.seq_id_to_slot.contains_key(&seq_id) {
            return Err(Error::from_reason(format!(
                "SsdKvPool::begin_seq_with_prefix_slabs: seq_id {seq_id} is already registered"
            )));
        }
        let expected_tokens = matched_gslabs
            .len()
            .checked_mul(SSD_KV_SLAB_TOKENS)
            .ok_or_else(|| {
                Error::from_reason(
                    "SsdKvPool::begin_seq_with_prefix_slabs: prefix token count overflow",
                )
            })?;
        if prefix_tokens.len() != expected_tokens {
            return Err(Error::from_reason(format!(
                "SsdKvPool::begin_seq_with_prefix_slabs: prefix_tokens len {} != matched_gslabs.len() * {SSD_KV_SLAB_TOKENS} ({expected_tokens})",
                prefix_tokens.len()
            )));
        }
        if prefix_tokens.len() > self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::begin_seq_with_prefix_slabs: prefix_tokens len {} > max_tokens {}",
                prefix_tokens.len(),
                self.max_tokens
            )));
        }
        if self.free_seq_slots.is_empty() && self.seqs.len() >= MAX_CONCURRENT_SEQS {
            return Err(Error::from_reason(format!(
                "SsdKvPool::begin_seq_with_prefix_slabs: {SSD_KV_SEQ_SLOT_EXHAUSTED_MSG} {MAX_CONCURRENT_SEQS}"
            )));
        }
        let expected_hashes = ssd_kv_slab_hashes_for_tokens(cache_salt, prefix_tokens);
        if expected_hashes.len() != matched_gslabs.len() {
            return Err(Error::from_reason(format!(
                "SsdKvPool::begin_seq_with_prefix_slabs: hash count {} != matched_gslabs.len() {}",
                expected_hashes.len(),
                matched_gslabs.len()
            )));
        }
        for (k, &gslab) in matched_gslabs.iter().enumerate() {
            let gi = gslab as usize;
            let Some(digest) = self.slab_hash.get(gi).copied().flatten() else {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::begin_seq_with_prefix_slabs: slab {gslab} at index {k} is not sealed"
                )));
            };
            if digest != expected_hashes[k] {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::begin_seq_with_prefix_slabs: slab {gslab} at index {k} digest mismatch for supplied prefix_tokens/cache_salt"
                )));
            }
            if !self
                .hash_to_slabs
                .get(&digest)
                .is_some_and(|slabs| slabs.contains(&gslab))
            {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::begin_seq_with_prefix_slabs: slab {gslab} at index {k} is not indexed in hash_to_slabs"
                )));
            }
            if self.slab_local_idx[gi] != k as u32 {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::begin_seq_with_prefix_slabs: slab {gslab} local_idx {} != expected {k}",
                    self.slab_local_idx[gi]
                )));
            }
        }

        let seq_slot = self.alloc_seq_slot()?;
        for &gslab in matched_gslabs {
            let gi = gslab as usize;
            if self.slab_refcount[gi] == 0 && self.in_cached_lru[gi] {
                self.in_cached_lru[gi] = false;
                self.cached_unpinned_count = self.cached_unpinned_count.saturating_sub(1);
            }
            self.slab_refcount[gi] = self.slab_refcount[gi].saturating_add(1);
            self.slab_seq_mask[gi] |= 1u64 << seq_slot;
            debug_assert_eq!(self.slab_seq_mask[gi].count_ones(), self.slab_refcount[gi]);
        }

        let num_layers = self.layers.len();
        let mut seq = SsdSeqState::new(seq_id, seq_slot, cache_salt, num_layers);
        seq.tokens = prefix_tokens.to_vec();
        seq.materialized_blocks = matched_gslabs.len() * SSD_KV_SLAB_BLOCKS;
        seq.append_slabs(matched_gslabs);

        for layer in 0..num_layers {
            let state = &self.layers[layer];
            let mut has_cold = false;
            for (k, &gslab) in matched_gslabs.iter().enumerate() {
                let global_base = (gslab as usize) * SSD_KV_SLAB_BLOCKS;
                let local_base = k * SSD_KV_SLAB_BLOCKS;
                for sub in 0..SSD_KV_SLAB_BLOCKS {
                    if state.global_to_slot[global_base + sub] >= 0 {
                        seq.set_resident_bit(layer, local_base + sub);
                    } else {
                        has_cold = true;
                    }
                }
            }
            seq.evicted_any[layer] = has_cold;
            if has_cold {
                self.layers[layer].evicted_any = true;
            }
            self.layers[layer]
                .shared_bt
                .invalidate_if_seq_cached(seq_id);
        }

        self.seq_id_to_slot.insert(seq_id, seq_slot);
        self.seqs[seq_slot as usize] = Some(seq);
        Ok(())
    }

    /// Seal `hashes.len()` complete 1,024-token prefix slabs (`0..hashes.len()`)
    /// of active sequence `seq_id` on `seq_id`'s OWN physical slabs in
    /// O(`hashes.len()`) with **ZERO GPU syncs**.
    ///
    /// - Slabs already sealed with the same digest on `seq_id`'s own physical
    ///   slab are kept idempotently.
    /// - Slabs already sealed with a different digest ON THAT SAME physical
    ///   slab return `Err` without partially sealing any slab.
    /// - Multi-lineage sealing: NEVER rejects solely because a DIFFERENT
    ///   physical slab (`other_gslab != seq.virtual_slabs[k]`) also holds
    ///   `hashes[k]`; each lineage binds its recurrent `Cell` strictly to its
    ///   own returned `(gslab, slab_gen)` chain.
    ///
    /// Returns `Ok(Some(chain))` where `chain[k] = (gslab, slab_gen[gslab])`
    /// for `seq_id`'s own physical slabs `0..hashes.len()`.
    pub fn seal_seq_prefix_slabs(
        &mut self,
        seq_id: u32,
        hashes: &[[u8; 32]],
    ) -> Result<Option<Vec<(u32, u64)>>> {
        self.check_gpu_fault("SsdKvPool::seal_seq_prefix_slabs")?;
        self.ensure_normal_kv_planes("SsdKvPool::seal_seq_prefix_slabs")?;
        let seq_slot = self.seq_slot_for(seq_id, "SsdKvPool::seal_seq_prefix_slabs")?;
        let needed_tokens = hashes
            .len()
            .checked_mul(SSD_KV_SLAB_TOKENS)
            .ok_or_else(|| {
                Error::from_reason("SsdKvPool::seal_seq_prefix_slabs: token count overflow")
            })?;
        let needed_blocks = hashes
            .len()
            .checked_mul(SSD_KV_SLAB_BLOCKS)
            .ok_or_else(|| {
                Error::from_reason("SsdKvPool::seal_seq_prefix_slabs: block count overflow")
            })?;

        let virtual_slabs = {
            let seq = self.seqs[seq_slot as usize].as_ref().ok_or_else(|| {
                Error::from_reason(format!(
                    "SsdKvPool::seal_seq_prefix_slabs: missing seq slot for {seq_id}"
                ))
            })?;
            if seq.tokens.len() < needed_tokens {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::seal_seq_prefix_slabs: seq {seq_id} tokens {} < needed {needed_tokens}",
                    seq.tokens.len()
                )));
            }
            if seq.materialized_blocks < needed_blocks {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::seal_seq_prefix_slabs: seq {seq_id} materialized_blocks {} < needed {needed_blocks}",
                    seq.materialized_blocks
                )));
            }
            if seq.virtual_slabs.len() < hashes.len() {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::seal_seq_prefix_slabs: seq {seq_id} virtual_slabs len {} < {}",
                    seq.virtual_slabs.len(),
                    hashes.len()
                )));
            }
            for (k, &digest) in hashes.iter().enumerate() {
                let gslab = seq.virtual_slabs[k];
                if seq.virtual_slabs[..k].contains(&gslab) {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::seal_seq_prefix_slabs: seq {seq_id} duplicate slab {gslab} at index {k}"
                    )));
                }
                let gi = gslab as usize;
                if let Some(existing) = self.slab_hash[gi]
                    && existing != digest
                {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::seal_seq_prefix_slabs: seq {seq_id} slab {k} (global {gslab}) already sealed with a different digest"
                    )));
                }
                if self.slab_local_idx[gi] != k as u32 {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::seal_seq_prefix_slabs: seq {seq_id} slab {k} (global {gslab}) local_idx {} != {k}",
                        self.slab_local_idx[gi]
                    )));
                }
            }
            seq.virtual_slabs[..hashes.len()].to_vec()
        };

        let mut chain = Vec::with_capacity(hashes.len());
        for (k, &digest) in hashes.iter().enumerate() {
            let gslab = virtual_slabs[k];
            let gi = gslab as usize;
            if self.slab_hash[gi] != Some(digest) {
                self.set_slab_sealed(gslab, digest);
            }
            chain.push((gslab, self.slab_gen[gi]));
        }
        Ok(Some(chain))
    }

    /// Inspect `seq_id`'s OWN physical slab lineage for `hashes` under
    /// multi-lineage per-slab sealing.
    ///
    /// Returns `Some((all_already_sealed_on_seq, chain))` where
    /// `chain[k] = (seq.virtual_slabs[k], slab_gen[gslab])` iff `seq_id`'s own
    /// physical slabs `0..hashes.len()` are valid, unique, at local index `k`,
    /// and have no conflicting existing digest on those same physical slabs
    /// (never failing solely because another physical slab holds the same
    /// digest).
    pub fn seq_prefix_slab_lineage(
        &self,
        seq_id: u32,
        hashes: &[[u8; 32]],
    ) -> Option<(bool, Vec<(u32, u64)>)> {
        let &seq_slot = self.seq_id_to_slot.get(&seq_id)?;
        let seq = self.seqs[seq_slot as usize].as_ref()?;
        let needed_tokens = hashes.len().checked_mul(SSD_KV_SLAB_TOKENS)?;
        let needed_blocks = hashes.len().checked_mul(SSD_KV_SLAB_BLOCKS)?;
        if seq.tokens.len() < needed_tokens
            || seq.materialized_blocks < needed_blocks
            || seq.virtual_slabs.len() < hashes.len()
        {
            return None;
        }
        let mut all_already_sealed = true;
        let mut chain = Vec::with_capacity(hashes.len());
        for (k, &digest) in hashes.iter().enumerate() {
            let gslab = seq.virtual_slabs[k];
            if seq.virtual_slabs[..k].contains(&gslab) {
                return None;
            }
            let gi = gslab as usize;
            if self.slab_local_idx[gi] != k as u32 {
                return None;
            }
            match self.slab_hash[gi] {
                Some(existing) if existing != digest => return None,
                Some(_) => {}
                None => {
                    all_already_sealed = false;
                }
            }
            chain.push((gslab, self.slab_gen[gi]));
        }
        Some((all_already_sealed, chain))
    }

    /// Returns `true` iff every slab digest in `hashes` (`0..hashes.len()`) is
    /// already sealed on `seq_id`'s OWN physical slabs at the matching local
    /// slab index.
    pub fn seq_prefix_slabs_all_sealed(&self, seq_id: u32, hashes: &[[u8; 32]]) -> bool {
        self.seq_prefix_slab_lineage(seq_id, hashes)
            .is_some_and(|(all_sealed, _)| all_sealed)
    }

    /// Register a new sequence `seq_id` with `salt` and `initial_tokens`,
    /// allocating its required 256-block virtual slabs atomically (reclaiming
    /// unpinned cached prefix slabs via LRU if `free_slabs` is empty).
    pub fn begin_seq(&mut self, seq_id: u32, salt: u64, initial_tokens: &[u32]) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::begin_seq")?;
        if !self.in_layer_prefill() {
            self.ensure_normal_kv_planes("SsdKvPool::begin_seq")?;
        }
        if self.seq_id_to_slot.contains_key(&seq_id) {
            return Err(Error::from_reason(format!(
                "SsdKvPool::begin_seq: seq_id {seq_id} is already registered"
            )));
        }
        if initial_tokens.len() > self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::begin_seq: initial_tokens len {} > max_tokens {}",
                initial_tokens.len(),
                self.max_tokens
            )));
        }
        if self.free_seq_slots.is_empty() && self.seqs.len() >= MAX_CONCURRENT_SEQS {
            return Err(Error::from_reason(format!(
                "SsdKvPool::begin_seq: {SSD_KV_SEQ_SLOT_EXHAUSTED_MSG} {MAX_CONCURRENT_SEQS}"
            )));
        }
        let needed_blocks = initial_tokens.len().div_ceil(SSD_KV_PAGE_TOKENS);
        let needed_slabs = needed_blocks.div_ceil(SSD_KV_SLAB_BLOCKS);
        let slabs = self.allocate_slabs(needed_slabs, "SsdKvPool::begin_seq")?;
        let seq_slot = match self.alloc_seq_slot() {
            Ok(slot) => slot,
            Err(err) => {
                self.slab_alloc.free_all(&slabs);
                return Err(err);
            }
        };
        let mut seq = SsdSeqState::new(seq_id, seq_slot, salt, self.layers.len());
        seq.tokens = initial_tokens.to_vec();
        seq.materialized_blocks = needed_blocks;
        seq.append_slabs(&slabs);
        for (local_slab_idx, &gslab) in slabs.iter().enumerate() {
            let gi = gslab as usize;
            self.slab_seq_mask[gi] = 1u64 << seq_slot;
            self.slab_local_idx[gi] = local_slab_idx as u32;
            self.slab_refcount[gi] = 1;
            self.slab_hash[gi] = None;
            self.bump_slab_gen(gslab);
        }
        self.seq_id_to_slot.insert(seq_id, seq_slot);
        self.seqs[seq_slot as usize] = Some(seq);
        for state in &mut self.layers {
            state.shared_bt.invalidate_if_seq_cached(seq_id);
        }
        Ok(())
    }

    /// Release `seq_id`:
    /// - Sealed prefix slabs have `seq_slot` cleared from `slab_seq_mask` and
    ///   `slab_refcount` decremented; when `slab_refcount` hits `0`, they move
    ///   to `cached_lru` with their hot slots, `on_disk`, `scales_sidecar`, and
    ///   index pages preserved intact for future prefix reuse.
    /// - Unsealed private slabs are invalidated in [`WriteBehind`], detached
    ///   from hot slots, cleared from `on_disk`/`scales_sidecar`, and returned
    ///   to `free_slabs`. When ALL slabs of `seq_id` are sealed and every layer
    ///   is already GPU-quiescent, `release_seq` performs **ZERO GPU sync** and
    ///   **ZERO write-behind invalidation** (if any layer still has pending or
    ///   submitted GPU work, it quiesces them via `sync_all_layers_for_commit`
    ///   before moving slabs to `cached_lru`).
    ///
    /// NEVER disturbs peer sequences.
    pub fn release_seq(&mut self, seq_id: u32) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::release_seq")?;
        if self.in_layer_prefill() {
            return Err(Error::from_reason(
                "SsdKvPool::release_seq: cannot release sequence during layer prefill".to_string(),
            ));
        }
        let Some(&seq_slot) = self.seq_id_to_slot.get(&seq_id) else {
            return Ok(());
        };
        self.ensure_normal_kv_planes("SsdKvPool::release_seq")?;

        // Abort any in-flight prefetch wave so no background `ReadPool` worker
        // writes into slots or slabs being released.
        self.invalidate_inflight_prefetches();

        let slabs = self.seqs[seq_slot as usize]
            .as_ref()
            .map(|s| s.virtual_slabs.clone())
            .unwrap_or_default();

        let mut sealed_slabs: Vec<u32> = Vec::new();
        let mut unsealed_slabs: Vec<u32> = Vec::new();
        for &gslab in &slabs {
            let gi = gslab as usize;
            if self.slab_hash[gi].is_some() || self.slab_refcount[gi] > 1 {
                sealed_slabs.push(gslab);
            } else {
                unsealed_slabs.push(gslab);
            }
        }

        let unsealed_ranges = if !unsealed_slabs.is_empty() {
            if self.any_layer_gpu_busy() {
                self.sync_all_layers_gpu(false, "qwen4::ssd_kv::release_seq")?;
            }
            let ranges = slabs_to_global_ranges(&unsealed_slabs);
            self.writer.invalidate_global_ranges(None, &ranges)?;
            ranges
        } else {
            if self.any_layer_gpu_busy() {
                self.sync_all_layers_for_commit("qwen4::ssd_kv::release_seq")?;
            }
            self.writer.check_health()?;
            Vec::new()
        };

        // Infallibly detach unsealed private slabs and decrement sealed slabs.
        for state in &mut self.layers {
            state.shared_bt.invalidate_if_seq_cached(seq_id);
            for &(lo, hi) in &unsealed_ranges {
                for gb in (lo as usize)..(hi as usize) {
                    let slot = state.global_to_slot[gb];
                    if slot >= 0 {
                        let s = slot as usize;
                        debug_assert!(state.slot_to_global[s] >= 0);
                        state.global_to_slot[gb] = -1;
                        state.slot_to_global[s] = -1;
                        #[cfg(not(target_os = "macos"))]
                        {
                            state.clear_global_resident_bit(gb);
                        }
                        state.occupied_count -= 1;
                        state.dirty[s] = 0;
                        state.referenced[s] = 0;
                        state.pinned[s] = 0;
                        state.lru_remove(slot as u32);
                        state.free_slots.push(slot as u32);
                    }
                    state.on_disk[gb] = 0;
                    state.clear_scales_for_block(gb);
                }
            }
        }

        for &gslab in &unsealed_slabs {
            let gi = gslab as usize;
            self.slab_seq_mask[gi] = 0;
            self.slab_local_idx[gi] = 0;
            self.slab_refcount[gi] = 0;
            self.bump_slab_gen(gslab);
            debug_assert!(self.slab_hash[gi].is_none());
            debug_assert!(!self.in_cached_lru[gi]);
        }
        if !unsealed_slabs.is_empty() {
            self.slab_alloc.free_all(&unsealed_slabs);
        }

        for &gslab in &sealed_slabs {
            let gi = gslab as usize;
            self.slab_seq_mask[gi] &= !(1u64 << seq_slot);
            self.slab_refcount[gi] = self.slab_refcount[gi].saturating_sub(1);
            debug_assert_eq!(self.slab_seq_mask[gi].count_ones(), self.slab_refcount[gi]);
            if self.slab_refcount[gi] == 0 {
                if self.slab_hash[gi].is_some() {
                    self.push_cached_lru(gslab);
                } else {
                    self.slab_local_idx[gi] = 0;
                    self.bump_slab_gen(gslab);
                    self.slab_alloc.free_all(&[gslab]);
                }
            }
        }

        // Unpin hot slots belonging to freed or now-unpinned (`refcount == 0`)
        // slabs so `evict_slots_for_layer` can evict them cleanly while leaving
        // still-active peer sequences' pins intact.
        for state in &mut self.layers {
            state.pinned_ones.retain(|&slot| {
                let s = slot as usize;
                if state.pinned[s] != 1 {
                    return false;
                }
                let gb = state.slot_to_global[s];
                if gb < 0 {
                    state.pinned[s] = 0;
                    return false;
                }
                let gslab = (gb as usize) / SSD_KV_SLAB_BLOCKS;
                if self.slab_refcount[gslab] == 0 {
                    state.pinned[s] = 0;
                    return false;
                }
                true
            });
        }

        self.seq_id_to_slot.remove(&seq_id);
        self.seqs[seq_slot as usize] = None;
        self.free_seq_slots.push(seq_slot);

        // Refresh global per-layer `evicted_any` from remaining active sequences.
        for layer in 0..self.layers.len() {
            self.layers[layer].evicted_any =
                self.seqs.iter().flatten().any(|s| s.evicted_any[layer]);
            self.layers[layer].mark_meta_full_sync(false);
        }
        if self.active_seq_count() == 0 {
            self.layer_residency_price.fill(0.0);
        }
        Ok(())
    }

    pub fn has_seq(&self, seq_id: u32) -> bool {
        self.seq_id_to_slot.contains_key(&seq_id)
    }

    pub fn active_seq_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self.seq_id_to_slot.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    pub fn active_seq_count(&self) -> usize {
        self.seq_id_to_slot.len()
    }

    /// Maximum number of concurrently registered sequences supported by this
    /// pool (`64`, matching the `u64` `slab_seq_mask` bitset).
    pub fn seq_slot_cap(&self) -> usize {
        MAX_CONCURRENT_SEQS
    }

    /// Remaining free sequence registry slots (`seq_slot_cap() - active_seq_count()`).
    pub fn free_seq_slot_count(&self) -> usize {
        MAX_CONCURRENT_SEQS.saturating_sub(self.seq_id_to_slot.len())
    }

    /// Returns `true` iff `seq_id == PRIMARY_SEQ_ID`, no other sequences are
    /// active, and `PRIMARY_SEQ_ID`'s virtual slabs are strictly identity-mapped
    /// (`virtual_slabs[i] == i` for every slab `i`).
    #[inline]
    pub fn is_solo_identity_primary(&self, seq_id: u32) -> bool {
        if seq_id != PRIMARY_SEQ_ID || self.active_seq_count() > 1 {
            return false;
        }
        match self.seq_id_to_slot.get(&PRIMARY_SEQ_ID) {
            Some(&slot) => self.seqs[slot as usize].as_ref().is_some_and(|seq| {
                seq.virtual_slabs
                    .iter()
                    .enumerate()
                    .all(|(i, &slab)| slab as usize == i)
            }),
            None => self.active_seq_count() == 0,
        }
    }

    pub fn seq_len(&self, seq_id: u32) -> Option<usize> {
        self.seq_id_to_slot
            .get(&seq_id)
            .and_then(|&slot| self.seqs[slot as usize].as_ref())
            .map(|s| s.tokens.len())
    }

    pub fn seq_tokens(&self, seq_id: u32) -> Option<&[u32]> {
        self.seq_id_to_slot
            .get(&seq_id)
            .and_then(|&slot| self.seqs[slot as usize].as_ref())
            .map(|s| s.tokens.as_slice())
    }

    pub fn seq_salt(&self, seq_id: u32) -> Option<u64> {
        self.seq_id_to_slot
            .get(&seq_id)
            .and_then(|&slot| self.seqs[slot as usize].as_ref())
            .map(|s| s.salt)
    }

    /// Total 4-token virtual block capacity (`total_slab_count() * SSD_KV_SLAB_BLOCKS`).
    pub fn virtual_capacity_blocks(&self) -> usize {
        self.virtual_capacity_blocks as usize
    }

    /// Total allocated **slab-rounded** 4-token virtual blocks across all active
    /// sequences (`allocated_slabs * SSD_KV_SLAB_BLOCKS`).
    pub fn allocated_virtual_blocks(&self) -> usize {
        self.slab_alloc.allocated_slabs() * SSD_KV_SLAB_BLOCKS
    }

    /// Remaining free 256-block virtual slabs in the pool's slab allocator (not
    /// including unpinned cached prefix slabs in `cached_lru`).
    pub fn free_slab_count(&self) -> usize {
        self.slab_alloc.free_slabs_count()
    }

    /// Number of unpinned sealed 1,024-token prefix slabs (`refcount == 0`)
    /// currently held in `cached_lru` and immediately reclaimable on demand.
    pub fn cached_unpinned_slab_count(&self) -> usize {
        self.cached_unpinned_count
    }

    /// Total number of sealed 1,024-token prefix slabs (pinned + unpinned).
    pub fn sealed_slab_count(&self) -> usize {
        self.sealed_slab_count
    }

    /// Total immediately allocatable slabs (`free_slab_count() + cached_unpinned_slab_count()`).
    pub fn free_and_reclaimable_slab_count(&self) -> usize {
        self.free_slab_count()
            .saturating_add(self.cached_unpinned_slab_count())
    }

    /// Whether `needed_slabs` additional virtual slabs fit right now (using
    /// free slabs first and reclaiming unpinned `cached_lru` slabs if needed).
    pub fn can_fit_slabs(&self, needed_slabs: usize) -> bool {
        needed_slabs <= self.free_and_reclaimable_slab_count()
    }

    /// Monotonic epoch incremented whenever a cached prefix slab is reclaimed
    /// or the pool resets.
    pub fn slab_eviction_epoch(&self) -> u64 {
        self.slab_eviction_epoch
    }

    /// Whether at least one sealed 1,024-token prefix slab with `hash` is
    /// currently cached.
    pub fn has_sealed_slab(&self, hash: &[u8; 32]) -> bool {
        self.hash_to_slabs
            .get(hash)
            .is_some_and(|slabs| !slabs.is_empty())
    }

    /// Current active-sequence reference count for global slab `global_slab`,
    /// or `None` if out of range.
    pub fn slab_refcount(&self, global_slab: u32) -> Option<u32> {
        self.slab_refcount.get(global_slab as usize).copied()
    }

    /// Current active-sequence reference count for the first live sealed slab
    /// matching `hash`, or `None` if not cached.
    pub fn slab_refcount_for_hash(&self, hash: &[u8; 32]) -> Option<u32> {
        let &gslab = self.hash_to_slabs.get(hash)?.first()?;
        self.slab_refcount.get(gslab as usize).copied()
    }

    /// Total 256-block virtual slabs managed by the pool's slab allocator.
    pub fn total_slab_count(&self) -> usize {
        self.slab_alloc.total_slabs as usize
    }

    /// Virtual slabs currently owned by active `seq_id`, if registered.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn seq_virtual_slabs_for_test(&self, seq_id: u32) -> Option<Vec<u32>> {
        let &slot = self.seq_id_to_slot.get(&seq_id)?;
        self.seqs[slot as usize]
            .as_ref()
            .map(|s| s.virtual_slabs.clone())
    }

    /// Number of 256-block virtual slabs currently owned by `seq_id` (`0` if
    /// not registered). Multiply by [`SSD_KV_SLAB_BLOCKS`] for slab-rounded
    /// 4-token virtual blocks owned by `seq_id`.
    pub fn seq_slab_count(&self, seq_id: u32) -> usize {
        self.seq_id_to_slot
            .get(&seq_id)
            .and_then(|&slot| self.seqs[slot as usize].as_ref())
            .map_or(0, |s| s.virtual_slabs.len())
    }

    /// Additional 256-block virtual slabs required for `seq_id` to reach
    /// `target_tokens` (`0` if `seq_id` already owns enough slabs; if `seq_id`
    /// is not registered, returns `target_tokens.div_ceil(SSD_KV_SLAB_TOKENS)`).
    pub fn slabs_needed_for_len(&self, seq_id: u32, target_tokens: usize) -> usize {
        let total_needed = target_tokens.div_ceil(SSD_KV_SLAB_TOKENS);
        total_needed.saturating_sub(self.seq_slab_count(seq_id))
    }

    /// Whether `err` represents exhaustion of this pool's 256-block virtual
    /// slab allocator or its 64-slot concurrent sequence registry.
    pub fn is_slab_exhausted_error(err: &Error) -> bool {
        err.reason.contains(SSD_KV_SLAB_EXHAUSTED_MSG)
            || err.reason.contains(SSD_KV_SEQ_SLOT_EXHAUSTED_MSG)
    }

    /// Unrounded count of materialized 4-token logical blocks for `seq_id`
    /// (`max(materialized_blocks, ceil(tokens / 4))`; `0` if not registered).
    /// Unlike [`Self::allocated_virtual_blocks`] and [`Self::seq_slab_count`],
    /// this is NOT rounded up to 256-block slab granularity.
    pub fn seq_materialized_blocks(&self, seq_id: u32) -> usize {
        self.seq_id_to_slot
            .get(&seq_id)
            .and_then(|&slot| self.seqs[slot as usize].as_ref())
            .map_or(0, SsdSeqState::effective_blocks)
    }

    /// Maximum concurrent decode lanes whose combined working set
    /// (`topk + max_write_blocks` per lane) fits simultaneously in `hot_slots`.
    pub fn max_concurrent_lanes(&self, topk: usize, max_write_blocks: usize) -> usize {
        let per_lane = topk.saturating_add(max_write_blocks);
        (self.hot_slots as usize).checked_div(per_lane).unwrap_or(0)
    }

    /// Whether `seq_id` has any cold (on-disk, non-resident) blocks in `layer`.
    pub fn seq_has_cold_blocks(&self, seq_id: u32, layer: usize) -> bool {
        if self.in_layer_prefill() {
            return false;
        }
        self.seq_id_to_slot
            .get(&seq_id)
            .and_then(|&slot| self.seqs[slot as usize].as_ref())
            .and_then(|s| s.evicted_any.get(layer).copied())
            .unwrap_or(false)
    }

    /// Resolve `(seq_id, local_block)` to its global virtual block ID, if allocated.
    pub fn seq_global_block(&self, seq_id: u32, local_block: u32) -> Option<u32> {
        self.seq_id_to_slot
            .get(&seq_id)
            .and_then(|&slot| self.seqs[slot as usize].as_ref())
            .and_then(|s| s.local_to_global(local_block as usize))
    }

    /// Current physical GPU hot slot (`>= 0`) or `-1` (cold) for `(seq_id, layer, local_block)`.
    pub fn seq_block_hot_slot(&self, seq_id: u32, layer: usize, local_block: u32) -> Option<i32> {
        let state = self.layers.get(layer)?;
        let gb = self.seq_global_block(seq_id, local_block)? as usize;
        state.global_to_slot.get(gb).copied()
    }

    /// Whether seq-local `local_block` of `seq_id` in `layer` is currently
    /// resident in GPU hot slots or backed on disk.
    pub fn is_seq_block_available(&self, seq_id: u32, layer: usize, local_block: u32) -> bool {
        let Some(state) = self.layers.get(layer) else {
            return false;
        };
        let Some(gb) = self.seq_global_block(seq_id, local_block) else {
            return false;
        };
        let gbu = gb as usize;
        gbu < self.virtual_capacity_blocks as usize
            && (state.global_to_slot[gbu] >= 0 || state.on_disk[gbu] != 0)
    }

    /// Append `tokens` to `seq_id`, growing its 256-block virtual slabs atomically.
    pub fn record_seq_tokens(&mut self, seq_id: u32, tokens: &[u32]) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::record_seq_tokens")?;
        if !self.in_layer_prefill() {
            self.ensure_normal_kv_planes("SsdKvPool::record_seq_tokens")?;
        }
        let seq_slot = self.seq_slot_for(seq_id, "SsdKvPool::record_seq_tokens")?;
        let cur_len = self.seqs[seq_slot as usize]
            .as_ref()
            .map_or(0, |s| s.tokens.len());
        let new_len = cur_len.checked_add(tokens.len()).ok_or_else(|| {
            Error::from_reason("SsdKvPool::record_seq_tokens: token count overflow".to_string())
        })?;
        if new_len > self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::record_seq_tokens: {new_len} exceeds max_tokens {}",
                self.max_tokens
            )));
        }
        let needed_blocks = new_len.div_ceil(SSD_KV_PAGE_TOKENS);
        self.ensure_seq_slabs_for_blocks(seq_slot, needed_blocks, "SsdKvPool::record_seq_tokens")?;
        if let Some(seq) = self.seqs[seq_slot as usize].as_mut() {
            seq.tokens.extend_from_slice(tokens);
            seq.materialized_blocks = seq.materialized_blocks.max(needed_blocks);
        }
        Ok(())
    }

    /// Roll back `seq_id` to `new_len` tokens, freeing trailing hot slots and
    /// trailing whole 256-block slabs, and invalidating ONLY `seq_id`'s
    /// rolled-back global blocks in [`WriteBehind`]. If `seq_id` is not
    /// registered, returns `Ok(())` immediately as a no-op. NEVER disturbs
    /// sibling sequences.
    pub fn rollback_seq_to_len(&mut self, seq_id: u32, new_len: usize) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::rollback_seq_to_len")?;
        if !self.in_layer_prefill() {
            self.ensure_normal_kv_planes("SsdKvPool::rollback_seq_to_len")?;
        }
        if new_len > self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::rollback_seq_to_len: new_len {new_len} > max_tokens {}",
                self.max_tokens
            )));
        }
        let Some(&seq_slot) = self.seq_id_to_slot.get(&seq_id) else {
            return Ok(());
        };
        if self
            .seqs
            .get(seq_slot as usize)
            .and_then(Option::as_ref)
            .is_none()
        {
            return Ok(());
        }

        self.invalidate_inflight_prefetches();
        self.stats.rollback_calls = self.stats.rollback_calls.saturating_add(1);
        if self.any_layer_gpu_busy() {
            let t_rb0 = Instant::now();
            self.sync_all_layers_gpu(false, "qwen4::ssd_kv::rollback_seq")?;
            self.stats.rollback_sync_micros = self
                .stats
                .rollback_sync_micros
                .saturating_add(t_rb0.elapsed().as_micros() as u64);
        }

        let keep_blocks = new_len.div_ceil(SSD_KV_PAGE_TOKENS);
        let keep_slabs = keep_blocks.div_ceil(SSD_KV_SLAB_BLOCKS);
        let old_slabs = self.seqs[seq_slot as usize]
            .as_ref()
            .map(|s| s.virtual_slabs.clone())
            .unwrap_or_default();

        // Partition trailing whole slabs `keep_slabs..old_slabs.len()` into
        // sealed/shared (NEVER mutated or destroyed) vs private unsealed.
        let mut detached_sealed: Vec<u32> = Vec::new();
        let mut detached_unsealed: Vec<u32> = Vec::new();
        if keep_slabs < old_slabs.len() {
            for &gslab in &old_slabs[keep_slabs..] {
                let gi = gslab as usize;
                if self.slab_hash[gi].is_some() || self.slab_refcount[gi] > 1 {
                    detached_sealed.push(gslab);
                } else {
                    detached_unsealed.push(gslab);
                }
            }
        }

        // Determine action for kept frontier slab `keep_slabs - 1` (if any).
        enum FrontierAction {
            None,
            /// Unsealed (or refcount==1 sealed to be unsealed) frontier slab;
            /// truncate trailing blocks `sub_keep..256` when `sub_keep != 0`.
            TruncateLocal {
                gslab: u32,
                unseal: bool,
                sub_keep: usize,
            },
            /// Sealed shared (`refcount > 1`) frontier slab with
            /// `new_len % SSD_KV_SLAB_TOKENS != 0`: copy kept blocks
            /// `0..kept_sub_blocks` + index + scales into a fresh private slab.
            CowShared {
                src_slab: u32,
                kept_sub_blocks: usize,
            },
        }

        let frontier_action = if keep_slabs > 0 && keep_slabs <= old_slabs.len() {
            let gslab = old_slabs[keep_slabs - 1];
            let gi = gslab as usize;
            let sub_keep = keep_blocks % SSD_KV_SLAB_BLOCKS;
            let partial_in_slab = !new_len.is_multiple_of(SSD_KV_SLAB_TOKENS);
            let is_sealed = self.slab_hash[gi].is_some();
            let is_shared = self.slab_refcount[gi] > 1;
            if is_sealed || is_shared {
                if !partial_in_slab {
                    FrontierAction::None
                } else if !is_shared {
                    FrontierAction::TruncateLocal {
                        gslab,
                        unseal: is_sealed,
                        sub_keep,
                    }
                } else {
                    let kept_sub_blocks = if sub_keep == 0 {
                        SSD_KV_SLAB_BLOCKS
                    } else {
                        sub_keep
                    };
                    FrontierAction::CowShared {
                        src_slab: gslab,
                        kept_sub_blocks,
                    }
                }
            } else if sub_keep != 0 {
                FrontierAction::TruncateLocal {
                    gslab,
                    unseal: false,
                    sub_keep,
                }
            } else {
                FrontierAction::None
            }
        } else {
            FrontierAction::None
        };

        // If rolling back mid-way into a shared (`refcount > 1`) sealed prefix
        // slab, allocate and populate a fresh private COW slab BEFORE mutating
        // `WriteBehind` or any slab metadata so failures remain 100% atomic.
        let cow_slab_opt: Option<u32> = if let FrontierAction::CowShared {
            src_slab,
            kept_sub_blocks,
        } = frontier_action
        {
            let allocated = self.allocate_slabs(1, "SsdKvPool::rollback_seq_to_len(cow)")?;
            let cow_slab = allocated[0];
            let num_layers = self.layers.len();
            let kept_idx_pages = kept_sub_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE);
            let idx_page_bytes = self.planes.index_page_bytes();
            let rec_bytes = disk_record_bytes(self.format);
            let mut idx_page_buf = vec![0u8; idx_page_bytes];
            let mut kv_buf = vec![0u8; rec_bytes];
            let mut scales_tmp = [0.0f32; SSD_KV_SCALE_COUNT_PER_SLOT];
            let mut swap_scratch = AlignedSwapBuf::new();

            let copy_res = (|| -> Result<()> {
                for layer in 0..num_layers {
                    for p in 0..kept_idx_pages {
                        let src_page = src_slab * (SSD_KV_SLAB_INDEX_PAGES as u32) + p as u32;
                        let dst_page = cow_slab * (SSD_KV_SLAB_INDEX_PAGES as u32) + p as u32;
                        // SAFETY: GPU streams were synced above; `&mut self` holds exclusive access.
                        unsafe {
                            self.planes
                                .read_index_page_bytes(layer, src_page, &mut idx_page_buf)
                                .map_err(Error::from_reason)?;
                            self.planes
                                .write_index_page_bytes(layer, dst_page, &idx_page_buf)
                                .map_err(Error::from_reason)?;
                        }
                    }

                    let src_base = (src_slab as usize) * SSD_KV_SLAB_BLOCKS;
                    let dst_base = (cow_slab as usize) * SSD_KV_SLAB_BLOCKS;
                    // Coalesce contiguous populated blocks in `0..kept_sub_blocks`
                    // into minimal aligned `SwapFile` writes.
                    let mut run_start: Option<usize> = None;
                    let mut run_buf: Vec<u8> = Vec::new();
                    let flush_run = |swap_file: &SwapFile,
                                     scratch: &mut AlignedSwapBuf,
                                     start_sub: usize,
                                     buf: &mut Vec<u8>|
                     -> Result<()> {
                        if buf.is_empty() {
                            return Ok(());
                        }
                        let off = swap_file.kv_offset(layer, (dst_base + start_sub) as u32);
                        swap_file
                            .write_all_at_with_buf(off, buf, scratch)
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvPool::rollback_seq_to_len(cow): pwrite failed (layer={layer}, block={}): {e}",
                                    dst_base + start_sub
                                ))
                            })?;
                        buf.clear();
                        Ok(())
                    };

                    for sub in 0..kept_sub_blocks {
                        let src_gb = src_base + sub;
                        let dst_gb = dst_base + sub;
                        let slot = self.layers[layer].global_to_slot[src_gb];
                        let has_data = if slot >= 0 {
                            if self.format == SsdKvFormat::Int8 {
                                let kv_arr: &mut [u8; SSD_KV_DISK_RECORD_BYTES] =
                                    kv_buf.as_mut_slice().try_into().map_err(|_| {
                                        Error::from_reason(
                                            "SsdKvPool::rollback_seq_to_len(cow): record size mismatch",
                                        )
                                    })?;
                                // SAFETY: GPU streams were synced above; `&mut self` holds exclusive access.
                                unsafe {
                                    self.planes
                                        .read_kv_slot_to_disk(
                                            layer,
                                            slot as u32,
                                            kv_arr,
                                            &mut scales_tmp,
                                        )
                                        .map_err(Error::from_reason)?;
                                }
                            } else {
                                // SAFETY: GPU streams were synced above; `&mut self` holds exclusive access.
                                unsafe {
                                    self.planes
                                        .read_kv_slot_slice(layer, slot as u32, &mut kv_buf)
                                        .map_err(Error::from_reason)?;
                                }
                            }
                            true
                        } else if self.layers[layer].on_disk[src_gb] != 0 {
                            if !self
                                .writer
                                .lookup_in_flight(layer, src_gb as u32, &mut kv_buf)?
                            {
                                let off = self.swap_file.kv_offset(layer, src_gb as u32);
                                self.swap_file
                                    .read_exact_at(off, &mut kv_buf)
                                    .map_err(|e| {
                                        Error::from_reason(format!(
                                            "SsdKvPool::rollback_seq_to_len(cow): pread failed (layer={layer}, block={src_gb}): {e}"
                                        ))
                                    })?;
                            }
                            scales_tmp = self.layers[layer].scales_for_block(src_gb);
                            true
                        } else {
                            false
                        };

                        if has_data {
                            if run_start.is_none() {
                                run_start = Some(sub);
                            }
                            run_buf.extend_from_slice(&kv_buf);
                            self.layers[layer].set_scales_for_block(dst_gb, &scales_tmp);
                            self.layers[layer].on_disk[dst_gb] = 1;
                        } else if let Some(s0) = run_start.take() {
                            flush_run(&self.swap_file, &mut swap_scratch, s0, &mut run_buf)?;
                        }
                    }
                    if let Some(s0) = run_start.take() {
                        flush_run(&self.swap_file, &mut swap_scratch, s0, &mut run_buf)?;
                    }
                }
                Ok(())
            })();

            if let Err(err) = copy_res {
                let dst_base = (cow_slab as usize) * SSD_KV_SLAB_BLOCKS;
                for state in &mut self.layers {
                    state.on_disk[dst_base..dst_base + SSD_KV_SLAB_BLOCKS].fill(0);
                    if !state.scales_sidecar.is_empty() {
                        state.scales_sidecar[dst_base * SSD_KV_SCALE_COUNT_PER_SLOT
                            ..(dst_base + SSD_KV_SLAB_BLOCKS) * SSD_KV_SCALE_COUNT_PER_SLOT]
                            .fill(0.0);
                    }
                }
                self.slab_seq_mask[cow_slab as usize] = 0;
                self.slab_local_idx[cow_slab as usize] = 0;
                self.slab_refcount[cow_slab as usize] = 0;
                self.slab_alloc.free_all(&[cow_slab]);
                return Err(err);
            }
            Some(cow_slab)
        } else {
            None
        };

        // Collect ONLY private unsealed rolled-back global block ranges:
        //   1. Partial tail of kept unsealed (or freshly unsealed) frontier slab
        //   2. Every trailing unsealed whole slab in `detached_unsealed`
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        if let FrontierAction::TruncateLocal {
            gslab, sub_keep, ..
        } = frontier_action
            && sub_keep != 0
        {
            let base = gslab * (SSD_KV_SLAB_BLOCKS as u32);
            ranges.push((base + sub_keep as u32, base + SSD_KV_SLAB_BLOCKS as u32));
        }
        for &gslab in &detached_unsealed {
            let base = gslab * (SSD_KV_SLAB_BLOCKS as u32);
            ranges.push((base, base + SSD_KV_SLAB_BLOCKS as u32));
        }
        coalesce_global_ranges(&mut ranges);

        let t_rb1 = Instant::now();
        let inv_res = self.writer.invalidate_global_ranges(None, &ranges);
        self.stats.rollback_drain_micros = self
            .stats
            .rollback_drain_micros
            .saturating_add(t_rb1.elapsed().as_micros() as u64);
        if let Err(err) = inv_res {
            if let Some(cow_slab) = cow_slab_opt {
                let dst_base = (cow_slab as usize) * SSD_KV_SLAB_BLOCKS;
                for state in &mut self.layers {
                    state.on_disk[dst_base..dst_base + SSD_KV_SLAB_BLOCKS].fill(0);
                    if !state.scales_sidecar.is_empty() {
                        state.scales_sidecar[dst_base * SSD_KV_SCALE_COUNT_PER_SLOT
                            ..(dst_base + SSD_KV_SLAB_BLOCKS) * SSD_KV_SCALE_COUNT_PER_SLOT]
                            .fill(0.0);
                    }
                }
                self.slab_seq_mask[cow_slab as usize] = 0;
                self.slab_local_idx[cow_slab as usize] = 0;
                self.slab_refcount[cow_slab as usize] = 0;
                self.slab_alloc.free_all(&[cow_slab]);
            }
            return Err(err);
        }

        // Infallible commit from here down.
        let mut invalidate_shared_bt = !detached_sealed.is_empty() || cow_slab_opt.is_some();
        if let FrontierAction::TruncateLocal {
            gslab,
            unseal: true,
            ..
        } = frontier_action
            && self.clear_slab_sealed(gslab).is_some()
        {
            self.bump_slab_gen(gslab);
            self.slab_eviction_epoch = self.slab_eviction_epoch.wrapping_add(1);
        }
        if let (FrontierAction::CowShared { src_slab, .. }, Some(cow_slab)) =
            (frontier_action, cow_slab_opt)
        {
            let src_i = src_slab as usize;
            let cow_i = cow_slab as usize;
            let frontier_local_slab = (keep_slabs - 1) as u32;
            self.slab_seq_mask[src_i] &= !(1u64 << seq_slot);
            self.slab_refcount[src_i] = self.slab_refcount[src_i].saturating_sub(1);
            debug_assert_eq!(
                self.slab_seq_mask[src_i].count_ones(),
                self.slab_refcount[src_i]
            );
            if self.slab_refcount[src_i] == 0 && self.slab_hash[src_i].is_some() {
                self.push_cached_lru(src_slab);
            }
            self.slab_seq_mask[cow_i] = 1u64 << seq_slot;
            self.slab_local_idx[cow_i] = frontier_local_slab;
            self.slab_refcount[cow_i] = 1;
            self.slab_hash[cow_i] = None;
            if let Some(seq) = self.seqs[seq_slot as usize].as_mut() {
                seq.virtual_slabs[keep_slabs - 1] = cow_slab;
                let idx_lo = (keep_slabs - 1) * SSD_KV_SLAB_INDEX_PAGES;
                let cow_idx_base = (cow_slab as i32) * (SSD_KV_SLAB_INDEX_PAGES as i32);
                for sub_p in 0..SSD_KV_SLAB_INDEX_PAGES {
                    seq.index_block_table[idx_lo + sub_p] = cow_idx_base + sub_p as i32;
                }
                const WORDS_PER_SLAB: usize = SSD_KV_SLAB_BLOCKS / 32;
                let w_lo = (keep_slabs - 1) * WORDS_PER_SLAB;
                for bits in &mut seq.resident_bits {
                    bits[w_lo..w_lo + WORDS_PER_SLAB].fill(0);
                }
            }
            invalidate_shared_bt = true;
        }

        // Detach trailing sealed slabs without mutating their hot slots / disk / scales.
        for &gslab in &detached_sealed {
            let gi = gslab as usize;
            self.slab_seq_mask[gi] &= !(1u64 << seq_slot);
            self.slab_refcount[gi] = self.slab_refcount[gi].saturating_sub(1);
            debug_assert_eq!(self.slab_seq_mask[gi].count_ones(), self.slab_refcount[gi]);
            if self.slab_refcount[gi] == 0 {
                if self.slab_hash[gi].is_some() {
                    self.push_cached_lru(gslab);
                } else {
                    self.slab_local_idx[gi] = 0;
                    self.bump_slab_gen(gslab);
                    self.slab_alloc.free_all(&[gslab]);
                }
            }
        }

        let seq_bit = 1u64 << seq_slot;
        let single_active = self.active_seq_count() <= 1;
        for state in &mut self.layers {
            if invalidate_shared_bt {
                state.shared_bt.invalidate_if_seq_cached(seq_id);
            }
            if single_active {
                state.unpin_all_ones();
            } else {
                // Unpin only slots exclusively owned by `seq_slot` (or now unpinned
                // with `refcount == 0`) so peer sequences' pins remain intact.
                state.pinned_ones.retain(|&slot| {
                    let s = slot as usize;
                    if state.pinned[s] != 1 {
                        return false;
                    }
                    let gb = state.slot_to_global[s];
                    if gb >= 0 {
                        let gslab = (gb as usize) / SSD_KV_SLAB_BLOCKS;
                        if self.slab_refcount[gslab] == 0 || self.slab_seq_mask[gslab] == seq_bit {
                            state.pinned[s] = 0;
                            return false;
                        }
                    }
                    true
                });
            }
            for &(lo, hi) in &ranges {
                for gb in (lo as usize)..(hi as usize) {
                    let slot = state.global_to_slot[gb];
                    if slot >= 0 {
                        let s = slot as usize;
                        debug_assert!(state.slot_to_global[s] >= 0);
                        state.global_to_slot[gb] = -1;
                        state.slot_to_global[s] = -1;
                        #[cfg(not(target_os = "macos"))]
                        {
                            state.clear_global_resident_bit(gb);
                        }
                        state.occupied_count -= 1;
                        state.dirty[s] = 0;
                        state.referenced[s] = 0;
                        state.pinned[s] = 0;
                        state.lru_remove(slot as u32);
                        state.free_slots.push(slot as u32);
                        if !invalidate_shared_bt
                            && state.shared_bt.table.is_some()
                            && !state.shared_bt.full_sync_needed
                        {
                            let gslab = gb / SSD_KV_SLAB_BLOCKS;
                            let sub = gb % SSD_KV_SLAB_BLOCKS;
                            let local_b =
                                (self.slab_local_idx[gslab] as usize) * SSD_KV_SLAB_BLOCKS + sub;
                            state.shared_bt.record_delta(seq_id, local_b, -1);
                        }
                    }
                    state.on_disk[gb] = 0;
                    state.clear_scales_for_block(gb);
                }
            }
            state
                .pinned_ones
                .retain(|&slot| state.pinned[slot as usize] == 1);
        }

        for &gslab in &detached_unsealed {
            let gi = gslab as usize;
            self.slab_seq_mask[gi] = 0;
            self.slab_local_idx[gi] = 0;
            self.slab_refcount[gi] = 0;
            self.bump_slab_gen(gslab);
            debug_assert!(self.slab_hash[gi].is_none());
        }
        if !detached_unsealed.is_empty() {
            self.slab_alloc.free_all(&detached_unsealed);
        }

        let kept_slabs_len = keep_slabs.min(old_slabs.len());
        if let Some(seq) = self.seqs[seq_slot as usize].as_mut() {
            seq.tokens.truncate(new_len);
            seq.materialized_blocks = seq.materialized_blocks.min(keep_blocks);
            seq.virtual_slabs.truncate(kept_slabs_len);
            seq.index_block_table
                .truncate(kept_slabs_len * SSD_KV_SLAB_INDEX_PAGES);
            seq.cached_index_bt = None;
            const WORDS_PER_SLAB: usize = SSD_KV_SLAB_BLOCKS / 32;
            let keep_words = kept_slabs_len * WORDS_PER_SLAB;
            for bits in &mut seq.resident_bits {
                bits.truncate(keep_words);
                // Clear bits `>= keep_blocks` inside the kept trailing partial slab.
                if keep_blocks < kept_slabs_len * SSD_KV_SLAB_BLOCKS {
                    let first_word = keep_blocks >> 5;
                    let bit_off = keep_blocks & 31;
                    if let Some(w) = bits.get_mut(first_word) {
                        *w &= (1u32 << bit_off).wrapping_sub(1);
                    }
                    for w in bits.iter_mut().skip(first_word + 1) {
                        *w = 0;
                    }
                }
            }
            let virtual_slabs = &seq.virtual_slabs;
            for (layer, evicted) in seq.evicted_any.iter_mut().enumerate() {
                *evicted = (0..keep_blocks).any(|local_b| {
                    let slab_idx = local_b / SSD_KV_SLAB_BLOCKS;
                    let sub = local_b % SSD_KV_SLAB_BLOCKS;
                    virtual_slabs.get(slab_idx).is_some_and(|&gslab| {
                        let gb = (gslab as usize) * SSD_KV_SLAB_BLOCKS + sub;
                        self.layers[layer].global_to_slot[gb] < 0
                    })
                });
            }
        }

        for layer in 0..self.layers.len() {
            self.layers[layer].evicted_any =
                self.seqs.iter().flatten().any(|s| s.evicted_any[layer]);
            self.layers[layer].mark_meta_full_sync(false);
        }
        if new_len == 0 && (seq_id == PRIMARY_SEQ_ID || self.active_seq_count() <= 1) {
            self.layer_residency_price.fill(0.0);
        }
        Ok(())
    }

    /// Store `keys` (`[n, 128]`) for `seq_id` starting at seq-local block
    /// `start_local_block`, resolving each local block through `seq_id`'s
    /// virtual slabs to its global index row.
    pub fn store_index_rows_seq(
        &mut self,
        seq_id: u32,
        layer: usize,
        keys: &MxArray,
        start_local_block: u32,
    ) -> Result<MxArray> {
        self.check_gpu_fault("SsdKvPool::store_index_rows_seq")?;
        self.validate_layer(layer, "SsdKvPool::store_index_rows_seq")?;
        self.ensure_not_warm_incomplete("SsdKvPool::store_index_rows_seq")?;
        if keys.ndim()? != 2 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::store_index_rows_seq: expected 2D [n, {SSD_KV_INDEX_DIM}] keys, got ndim={}",
                keys.ndim()?
            )));
        }
        let count = keys.shape_at(0)?;
        let dim = keys.shape_at(1)?;
        if dim != SSD_KV_INDEX_DIM as i64 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::store_index_rows_seq: expected key dim {SSD_KV_INDEX_DIM}, got {dim}"
            )));
        }
        if count == 0 {
            return self.index_pool_array(layer);
        }
        let count_usize = usize::try_from(count).map_err(|_| {
            Error::from_reason(format!(
                "SsdKvPool::store_index_rows_seq: row count {count} out of range"
            ))
        })?;
        let end_local = (start_local_block as usize)
            .checked_add(count_usize)
            .ok_or_else(|| {
                Error::from_reason("SsdKvPool::store_index_rows_seq: block overflow".to_string())
            })?;
        let seq_slot = self.seq_slot_for(seq_id, "SsdKvPool::store_index_rows_seq")?;
        // Reject writes into any already-mapped sealed/shared prefix slab BEFORE
        // allocating new slabs or mutating `materialized_blocks`.
        if let Some(seq) = self.seqs[seq_slot as usize].as_ref() {
            let mut last_checked_slab: Option<usize> = None;
            for local_b in (start_local_block as usize)..end_local {
                if let Some(gb) = seq.local_to_global(local_b) {
                    let gslab = (gb as usize) / SSD_KV_SLAB_BLOCKS;
                    if last_checked_slab != Some(gslab) {
                        self.ensure_slab_mutable(gslab, "SsdKvPool::store_index_rows_seq")?;
                        last_checked_slab = Some(gslab);
                    }
                }
            }
        }
        self.ensure_seq_slabs_for_blocks(seq_slot, end_local, "SsdKvPool::store_index_rows_seq")?;
        let slot_ids: Vec<i32> = {
            let seq = self.seqs[seq_slot as usize].as_ref().ok_or_else(|| {
                Error::from_reason(format!(
                    "SsdKvPool::store_index_rows_seq: missing seq {seq_id}"
                ))
            })?;
            let mut ids = Vec::with_capacity(count_usize);
            for local_b in (start_local_block as usize)..end_local {
                let gb = seq.local_to_global(local_b).ok_or_else(|| {
                    Error::from_reason(format!(
                        "SsdKvPool::store_index_rows_seq: seq {seq_id} local block {local_b} unmapped"
                    ))
                })?;
                self.ensure_slab_mutable(
                    (gb as usize) / SSD_KV_SLAB_BLOCKS,
                    "SsdKvPool::store_index_rows_seq",
                )?;
                ids.push(gb as i32);
            }
            ids
        };
        if let Some(seq) = self.seqs[seq_slot as usize].as_mut() {
            seq.materialized_blocks = seq.materialized_blocks.max(end_local);
        }
        self.store_index_rows_at_global_slots(layer, keys, &slot_ids)
    }

    /// Prepare hot slots for writing `write_start..write_start + write_count`
    /// tokens of `seq_id` in `layer`.
    pub fn prepare_write_seq(
        &mut self,
        seq_id: u32,
        layer: usize,
        write_start: usize,
        write_count: usize,
    ) -> Result<PreparedWrite> {
        let mut res = self.prepare_write_batch(layer, &[(seq_id, write_start, write_count)])?;
        res.pop().ok_or_else(|| {
            Error::from_reason("SsdKvPool::prepare_write_seq: empty batch result".to_string())
        })
    }

    /// Prepare hot slots across multiple lanes `(seq_id, write_start, write_count)`
    /// in `layer`, pinning ALL lanes' write slots together so no lane in the
    /// batch can evict another lane's write slot.
    pub fn prepare_write_batch(
        &mut self,
        layer: usize,
        writes: &[(u32, usize, usize)],
    ) -> Result<Vec<PreparedWrite>> {
        self.check_gpu_fault("SsdKvPool::prepare_write_batch")?;
        self.validate_layer(layer, "SsdKvPool::prepare_write_batch")?;
        self.ensure_normal_kv_planes("SsdKvPool::prepare_write_batch")?;
        if self.layers[layer].reserved_count > 0 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::prepare_write_batch: layer {layer} has an uncommitted async prefetch; finish or abort it first"
            )));
        }
        if writes.is_empty() {
            return Ok(Vec::new());
        }

        // Validate every lane upfront and compute additional slabs needed across all lanes
        // so slab exhaustion fails atomically without partially mutating earlier lanes.
        struct LanePlanItem {
            seq_id: u32,
            seq_slot: u16,
            write_start: usize,
            write_count: usize,
            w_start: usize,
            w_end: usize,
        }
        let mut items: Vec<LanePlanItem> = Vec::with_capacity(writes.len());
        let mut per_slot_max_blocks: HashMap<u16, usize> = HashMap::with_capacity(writes.len());
        for &(seq_id, write_start, write_count) in writes {
            let seq_slot = self.seq_slot_for(seq_id, "SsdKvPool::prepare_write_batch")?;
            let end_tok = write_start.checked_add(write_count).ok_or_else(|| {
                Error::from_reason("SsdKvPool::prepare_write_batch: token range overflow")
            })?;
            if end_tok > self.max_tokens as usize {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::prepare_write_batch: seq {seq_id} end token {end_tok} > max_tokens {}",
                    self.max_tokens
                )));
            }
            let (w_start, w_end) = if write_count == 0 {
                (0, 0)
            } else {
                (
                    write_start / SSD_KV_PAGE_TOKENS,
                    end_tok.div_ceil(SSD_KV_PAGE_TOKENS),
                )
            };
            let entry = per_slot_max_blocks.entry(seq_slot).or_insert(0);
            *entry = (*entry).max(w_end);
            items.push(LanePlanItem {
                seq_id,
                seq_slot,
                write_start,
                write_count,
                w_start,
                w_end,
            });
        }

        // Reject writes targeting any already-mapped sealed/shared prefix slab
        // BEFORE allocating new slabs or mutating pool state.
        for item in &items {
            if item.write_count == 0 {
                continue;
            }
            if let Some(seq) = self.seqs[item.seq_slot as usize].as_ref() {
                let mut last_checked_slab: Option<usize> = None;
                for local_b in item.w_start..item.w_end {
                    if let Some(gb) = seq.local_to_global(local_b) {
                        let gslab = (gb as usize) / SSD_KV_SLAB_BLOCKS;
                        if last_checked_slab != Some(gslab) {
                            self.ensure_slab_mutable(gslab, "SsdKvPool::prepare_write_batch")?;
                            last_checked_slab = Some(gslab);
                        }
                    }
                }
            }
        }

        let mut total_new_slabs = 0usize;
        for (&seq_slot, &needed_blocks) in &per_slot_max_blocks {
            let cur_slabs = self.seqs[seq_slot as usize]
                .as_ref()
                .map_or(0, |s| s.virtual_slabs.len());
            let needed_slabs = needed_blocks.div_ceil(SSD_KV_SLAB_BLOCKS);
            total_new_slabs =
                total_new_slabs.saturating_add(needed_slabs.saturating_sub(cur_slabs));
        }
        if total_new_slabs > self.free_and_reclaimable_slab_count() {
            return Err(Error::from_reason(format!(
                "SsdKvPool::prepare_write_batch: {SSD_KV_SLAB_EXHAUSTED_MSG} (need {total_new_slabs} more slabs, {} free + {} cached of {})",
                self.free_slab_count(),
                self.cached_unpinned_slab_count(),
                self.slab_alloc.total_slabs
            )));
        }
        for (&seq_slot, &needed_blocks) in &per_slot_max_blocks {
            self.ensure_seq_slabs_for_blocks(
                seq_slot,
                needed_blocks,
                "SsdKvPool::prepare_write_batch",
            )?;
        }

        // Deduplicate all global write blocks across lanes and verify total <= hot_slots.
        self.stamp_counter = self.stamp_counter.wrapping_add(1);
        if self.stamp_counter == 0 {
            self.seen_stamp.fill(0);
            self.stamp_counter = 1;
        }
        let stamp = self.stamp_counter;

        let mut all_global_writes: Vec<(u32, bool)> = Vec::new();
        for item in &items {
            if item.write_count == 0 {
                continue;
            }
            let partial_start = !item.write_start.is_multiple_of(SSD_KV_PAGE_TOKENS);
            let seq = self.seqs[item.seq_slot as usize].as_ref().ok_or_else(|| {
                Error::from_reason(format!(
                    "SsdKvPool::prepare_write_batch: missing seq {}",
                    item.seq_id
                ))
            })?;
            for local_b in item.w_start..item.w_end {
                let gb = seq.local_to_global(local_b).ok_or_else(|| {
                    Error::from_reason(format!(
                        "SsdKvPool::prepare_write_batch: seq {} local block {local_b} unmapped",
                        item.seq_id
                    ))
                })?;
                let gbu = gb as usize;
                let needs_partial = partial_start
                    && local_b == item.w_start
                    && self.layers[layer].on_disk[gbu] != 0;
                if self.seen_stamp[gbu] != stamp {
                    self.seen_stamp[gbu] = stamp;
                    all_global_writes.push((gb, needs_partial));
                } else if needs_partial
                    && let Some(prev) = all_global_writes.iter_mut().find(|(b, _)| *b == gb)
                {
                    prev.1 = true;
                }
            }
        }
        if all_global_writes.len() > self.hot_slots as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::prepare_write_batch: {} unique write blocks across {} lanes exceed hot_slots {}",
                all_global_writes.len(),
                writes.len(),
                self.hot_slots
            )));
        }

        self.unpin_layer(layer);

        let mut missing: Vec<(u32, bool)> = Vec::new();
        let needs_eviction;
        let any_partial_fault;
        {
            let state = &mut self.layers[layer];
            for &(gb, partial) in &all_global_writes {
                let slot = state.global_to_slot[gb as usize];
                if slot >= 0 {
                    let s = slot as usize;
                    state.set_pin_one(slot as u32);
                    state.referenced[s] = 1;
                    state.dirty[s] = 1;
                    state.lru_touch(slot as u32);
                } else {
                    missing.push((gb, partial));
                }
            }
            needs_eviction = missing.len() > state.free_slots.len();
            any_partial_fault = missing.iter().any(|&(_, partial)| partial);
        }

        if needs_eviction || any_partial_fault {
            let t_pw = Instant::now();
            self.sync_layer_before_cpu_touch(layer)?;
            self.stats.prep_write_syncs = self.stats.prep_write_syncs.saturating_add(1);
            self.stats.prep_write_sync_micros = self
                .stats
                .prep_write_sync_micros
                .saturating_add(t_pw.elapsed().as_micros() as u64);
        }

        if !missing.is_empty() {
            let allocated = self.allocate_slots_for_layer(layer, missing.len())?;

            for (&(gb, needs_fault), &slot) in missing.iter().zip(allocated.iter()) {
                if needs_fault && let Err(err) = self.fault_single_block_into_slot(layer, gb, slot)
                {
                    self.release_unmapped_slots(layer, &allocated);
                    return Err(err);
                }
            }

            for (&(gb, _), &slot) in missing.iter().zip(allocated.iter()) {
                let s = slot as usize;
                let state = &mut self.layers[layer];
                debug_assert_eq!(state.slot_to_global[s], -1);
                state.global_to_slot[gb as usize] = slot as i32;
                state.slot_to_global[s] = gb as i32;
                state.occupied_count += 1;
                state.dirty[s] = 1;
                state.referenced[s] = 1;
                state.set_pin_one(slot);
                state.lru_touch(slot);
                self.set_resident_bit_for_global(layer, gb as usize);
                self.record_shared_bt_delta_for_global(layer, gb as usize, slot as i32);
            }
        }

        // Build per-lane `PreparedWrite` results and update `materialized_blocks`.
        let mut results = Vec::with_capacity(items.len());
        for item in items {
            if let Some(seq) = self.seqs[item.seq_slot as usize].as_mut() {
                seq.materialized_blocks = seq.materialized_blocks.max(item.w_end);
            }
            if item.write_count == 0 {
                results.push(PreparedWrite {
                    seq_id: item.seq_id,
                    slot_mapping: Vec::new(),
                    local_blocks: Vec::new(),
                    hot_slots: Vec::new(),
                });
                continue;
            }
            let seq = self.seqs[item.seq_slot as usize].as_ref().ok_or_else(|| {
                Error::from_reason(format!(
                    "SsdKvPool::prepare_write_batch: missing seq {}",
                    item.seq_id
                ))
            })?;
            let state = &self.layers[layer];
            let mut local_blocks = Vec::with_capacity(item.w_end - item.w_start);
            let mut hot_slots_vec = Vec::with_capacity(item.w_end - item.w_start);
            for local_b in item.w_start..item.w_end {
                let gb = seq.local_to_global(local_b).ok_or_else(|| {
                    Error::from_reason("SsdKvPool::prepare_write_batch: unmapped local block")
                })?;
                let slot = state.global_to_slot[gb as usize];
                debug_assert!(slot >= 0);
                local_blocks.push(local_b as u32);
                hot_slots_vec.push(slot as u32);
            }
            let end_tok = item.write_start + item.write_count;
            let mut slot_mapping = Vec::with_capacity(item.write_count);
            for pos in item.write_start..end_tok {
                let local_b = pos / SSD_KV_PAGE_TOKENS;
                let gb = seq.local_to_global(local_b).ok_or_else(|| {
                    Error::from_reason("SsdKvPool::prepare_write_batch: unmapped token block")
                })?;
                let phys_slot = state.global_to_slot[gb as usize];
                slot_mapping.push(
                    phys_slot * (SSD_KV_PAGE_TOKENS as i32) + (pos % SSD_KV_PAGE_TOKENS) as i32,
                );
            }
            results.push(PreparedWrite {
                seq_id: item.seq_id,
                slot_mapping,
                local_blocks,
                hot_slots: hot_slots_vec,
            });
        }
        Ok(results)
    }

    /// Resolve seq-local blocks across all `(seq_id, local_blocks)` lanes in
    /// `requests`, fault all cold misses concurrently in ONE `ReadPool` batch,
    /// pin all requested blocks together, and return per-lane physical GPU hot
    /// slots matching the order of each lane's `local_blocks`.
    pub fn ensure_blocks_resident_batch(
        &mut self,
        layer: usize,
        requests: &[(u32, &[u32])],
    ) -> Result<Vec<Vec<i32>>> {
        self.check_gpu_fault("SsdKvPool::ensure_blocks_resident_batch")?;
        self.validate_layer(layer, "SsdKvPool::ensure_blocks_resident_batch")?;
        self.ensure_normal_kv_planes("SsdKvPool::ensure_blocks_resident_batch")?;
        if self.layers[layer].reserved_count > 0 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::ensure_blocks_resident_batch: layer {layer} has an uncommitted async prefetch; finish or abort it first"
            )));
        }
        if requests.is_empty() {
            return Ok(Vec::new());
        }

        self.stamp_counter = self.stamp_counter.wrapping_add(1);
        if self.stamp_counter == 0 {
            self.seen_stamp.fill(0);
            self.stamp_counter = 1;
        }
        let stamp = self.stamp_counter;

        let mut resolved_lanes: Vec<Vec<u32>> = Vec::with_capacity(requests.len());
        let mut unique_global: Vec<u32> = Vec::new();
        for &(seq_id, local_blocks) in requests {
            let seq_slot = self.seq_slot_for(seq_id, "SsdKvPool::ensure_blocks_resident_batch")?;
            let seq = self.seqs[seq_slot as usize].as_ref().ok_or_else(|| {
                Error::from_reason(format!(
                    "SsdKvPool::ensure_blocks_resident_batch: missing seq slot for {seq_id}"
                ))
            })?;
            let mut lane_globals = Vec::with_capacity(local_blocks.len());
            for &local_b in local_blocks {
                let gb = seq.local_to_global(local_b as usize).ok_or_else(|| {
                    Error::from_reason(format!(
                        "SsdKvPool::ensure_blocks_resident_batch: seq {seq_id} local block {local_b} is out of allocated slabs"
                    ))
                })?;
                lane_globals.push(gb);
                if self.seen_stamp[gb as usize] != stamp {
                    self.seen_stamp[gb as usize] = stamp;
                    unique_global.push(gb);
                }
            }
            resolved_lanes.push(lane_globals);
        }

        if unique_global.len() > self.hot_slots as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::ensure_blocks_resident_batch: {} unique blocks across {} lanes exceed hot_slots {}",
                unique_global.len(),
                requests.len(),
                self.hot_slots
            )));
        }

        self.fault_global_blocks_resident(
            layer,
            &unique_global,
            "SsdKvPool::ensure_blocks_resident_batch",
        )?;

        let state = &self.layers[layer];
        let mut out = Vec::with_capacity(resolved_lanes.len());
        for lane_globals in resolved_lanes {
            let mut slots = Vec::with_capacity(lane_globals.len());
            for gb in lane_globals {
                slots.push(state.global_to_slot[gb as usize]);
            }
            out.push(slots);
        }
        Ok(out)
    }

    /// Merge cold predicted misses and optional upcoming write ranges across all
    /// active lanes in `lanes` per QSA layer into ONE priority `ReadPool` wave,
    /// deduplicating cleanly and skipping already-hot blocks.
    ///
    /// Returns `Ok(None)` when `lanes` contains no layer requests and no write ranges.
    pub fn begin_async_prefetch_wave_multi(
        &mut self,
        lanes: &[MultiLanePrefetchReq<'_>],
    ) -> Result<Option<PendingPrefetchWave>> {
        self.check_gpu_fault("SsdKvPool::begin_async_prefetch_wave_multi")?;
        if self.layer_prefill.is_some() {
            return Err(Error::from_reason(
                "SsdKvPool::begin_async_prefetch_wave_multi: cannot prefetch during layer prefill"
                    .to_string(),
            ));
        }
        self.ensure_normal_kv_planes("SsdKvPool::begin_async_prefetch_wave_multi")?;
        if self.active_prefetch.is_some() || self.layers.iter().any(|l| l.reserved_count > 0) {
            return Err(Error::from_reason(
                "SsdKvPool::begin_async_prefetch_wave_multi: another prefetch is already active; finish or abort it first"
                    .to_string(),
            ));
        }
        if lanes.is_empty() {
            return Ok(None);
        }

        let num_layers = self.layers.len();
        let mut layer_active = vec![false; num_layers];

        // Validate all lanes and pre-grow slabs for any `write_pos_range`.
        struct ValidatedLane {
            seq_slot: u16,
            total_logical_blocks: usize,
            w_start: usize,
            w_end: usize,
            partial_write_start: bool,
        }
        let mut vlanes: Vec<ValidatedLane> = Vec::with_capacity(lanes.len());
        for lane in lanes {
            let seq_slot =
                self.seq_slot_for(lane.seq_id, "SsdKvPool::begin_async_prefetch_wave_multi")?;
            if lane.total_logical_blocks > self.max_logical_blocks as usize {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::begin_async_prefetch_wave_multi: seq {} total_logical_blocks {} > max_logical_blocks {}",
                    lane.seq_id, lane.total_logical_blocks, self.max_logical_blocks
                )));
            }
            let (w_start, w_end, partial_write_start) = if let Some((w_base, rows)) =
                lane.write_pos_range
            {
                let end_tok = w_base.checked_add(rows).ok_or_else(|| {
                    Error::from_reason(
                        "SsdKvPool::begin_async_prefetch_wave_multi: write_pos_range overflow",
                    )
                })?;
                if end_tok > self.max_tokens as usize {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::begin_async_prefetch_wave_multi: seq {} write end {end_tok} > max_tokens {}",
                        lane.seq_id, self.max_tokens
                    )));
                }
                if rows == 0 {
                    (0, 0, false)
                } else {
                    (
                        w_base / SSD_KV_PAGE_TOKENS,
                        end_tok.div_ceil(SSD_KV_PAGE_TOKENS),
                        !w_base.is_multiple_of(SSD_KV_PAGE_TOKENS),
                    )
                }
            } else {
                (0, 0, false)
            };
            if w_end > 0 {
                self.ensure_seq_slabs_for_blocks(
                    seq_slot,
                    w_end,
                    "SsdKvPool::begin_async_prefetch_wave_multi",
                )?;
            }
            let mut seen_layer = vec![false; num_layers];
            for &(layer, _) in lane.layer_requests {
                self.validate_layer(layer, "SsdKvPool::begin_async_prefetch_wave_multi")?;
                if seen_layer[layer] {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::begin_async_prefetch_wave_multi: seq {} duplicate layer {layer}",
                        lane.seq_id
                    )));
                }
                seen_layer[layer] = true;
                layer_active[layer] = true;
            }
            vlanes.push(ValidatedLane {
                seq_slot,
                total_logical_blocks: lane.total_logical_blocks,
                w_start,
                w_end,
                partial_write_start,
            });
        }

        if !layer_active.iter().any(|&a| a) {
            return Ok(None);
        }

        // Resolve per-layer merged global predicted blocks and global write blocks.
        let mut layer_inputs: Vec<(usize, Vec<u32>, Vec<(u32, bool)>)> = Vec::new();
        for (layer, &active) in layer_active.iter().enumerate() {
            if !active {
                continue;
            }
            let mut pred_globals: Vec<u32> = Vec::new();
            let mut write_globals: Vec<(u32, bool)> = Vec::new();
            for (lane, vl) in lanes.iter().zip(vlanes.iter()) {
                let seq = self.seqs[vl.seq_slot as usize].as_ref().ok_or_else(|| {
                    Error::from_reason(format!(
                        "SsdKvPool::begin_async_prefetch_wave_multi: missing seq {}",
                        lane.seq_id
                    ))
                })?;
                if let Some(&(_, blocks)) = lane.layer_requests.iter().find(|&&(l, _)| l == layer) {
                    for &local_b in blocks {
                        let lbi = local_b as usize;
                        if lbi < vl.total_logical_blocks
                            && let Some(gb) = seq.local_to_global(lbi)
                        {
                            pred_globals.push(gb);
                        }
                    }
                }
                for local_b in vl.w_start..vl.w_end {
                    if let Some(gb) = seq.local_to_global(local_b) {
                        let partial = vl.partial_write_start && local_b == vl.w_start;
                        write_globals.push((gb, partial));
                    }
                }
            }
            layer_inputs.push((layer, pred_globals, write_globals));
        }

        let batch_rows: usize = lanes
            .iter()
            .filter_map(|req| req.write_pos_range.map(|(_, rows)| rows))
            .sum::<usize>()
            .max(lanes.len())
            .max(1);
        let wave = self.launch_async_prefetch_wave_global(
            0,
            &layer_inputs,
            0,
            batch_rows,
            false,
            "SsdKvPool::begin_async_prefetch_wave_multi",
        )?;
        Ok(Some(wave))
    }

    /// Build a `[L, max_seq_blocks]` Int32 KV block table mapping
    /// `(lane, local_b) -> hot_slot (>= 0) or -1` across `seq_ids`.
    pub fn build_lanes_kv_block_table(&self, layer: usize, seq_ids: &[u32]) -> Result<MxArray> {
        self.validate_layer(layer, "SsdKvPool::build_lanes_kv_block_table")?;
        if !self.planes.has_all_normal_kv_planes() {
            return Err(Error::from_reason(
                "SsdKvPool::build_lanes_kv_block_table: normal KV planes are missing".to_string(),
            ));
        }
        if seq_ids.is_empty() {
            return Err(Error::from_reason(
                "SsdKvPool::build_lanes_kv_block_table: seq_ids must not be empty".to_string(),
            ));
        }
        let mut seq_refs = Vec::with_capacity(seq_ids.len());
        let mut max_blocks = 0usize;
        for &seq_id in seq_ids {
            let seq = self.seq_ref(seq_id, "SsdKvPool::build_lanes_kv_block_table")?;
            max_blocks = max_blocks.max(seq.effective_blocks());
            seq_refs.push(seq);
        }
        let state = &self.layers[layer];
        let mut data = vec![-1i32; seq_refs.len() * max_blocks];
        for (lane, seq) in seq_refs.iter().enumerate() {
            let blocks = seq.effective_blocks();
            let row_base = lane * max_blocks;
            for local_b in 0..blocks {
                if let Some(gb) = seq.local_to_global(local_b) {
                    data[row_base + local_b] = state.global_to_slot[gb as usize];
                }
            }
        }
        MxArray::from_int32(&data, &[seq_refs.len() as i64, max_blocks as i64])
    }

    /// Whether `layer` currently has pending/submitted GPU work or an in-flight
    /// shared KV block table read.
    pub fn is_layer_gpu_busy(&self, layer: usize) -> bool {
        layer < self.layers.len() && self.layer_is_gpu_busy(layer)
    }

    /// Return a zero-copy `StorageModeShared` Int32 KV block table `[L, cols]`
    /// (`cols >= max_seq_blocks`) for `seq_ids` in `layer`, applying only O(delta)
    /// CPU patches since the previous call when GPU quiescence and unique buffer
    /// ownership hold, or performing zero-mutation read-only reuse when nothing
    /// changed.
    ///
    /// Guarantees:
    /// - For every `(lane, local_b)` with `local_b < seq.effective_blocks()`,
    ///   `bt[lane, local_b] == global_to_slot[gb]` (bit-exact with
    ///   [`Self::build_lanes_kv_block_table`]).
    /// - Every trailing padding cell `bt[lane, seq.effective_blocks()..cols]` is `-1`.
    /// - **Zero GPU-CPU race hazard**: never mutates a `StorageModeShared` buffer
    ///   while a prior GPU read is in flight (`gpu_read_in_flight`), `sync_forced`
    ///   is set, or any live `MxArray` / unevaluated MLX graph node still holds a
    ///   strong reference (`!is_uniquely_owned()`). In those cases it preserves
    ///   queued deltas and falls back cleanly to [`Self::build_lanes_kv_block_table`].
    ///
    /// Return `(block_table, logical_cols)` where `block_table` is the `[L, cols]`
    /// Int32 KV block table backed by a reusable `StorageModeShared` Metal buffer
    /// (patched in `O(delta)` entries) and `logical_cols` is the exact active
    /// logical page width (`max(seq.effective_blocks())`) to pass to paged QSA
    /// attention's split-K estimator so padded row-contiguous `[L, cap_blocks]`
    /// tables preserve bit-exact split-K dispatch parity with exact-width dense
    /// tables across all widths and lane-set shrinks.
    pub fn lanes_kv_block_table_shared(
        &mut self,
        layer: usize,
        seq_ids: &[u32],
    ) -> Result<(MxArray, usize)> {
        let t0 = Instant::now();
        self.check_gpu_fault("SsdKvPool::lanes_kv_block_table_shared")?;
        self.validate_layer(layer, "SsdKvPool::lanes_kv_block_table_shared")?;
        self.ensure_not_warm_incomplete("SsdKvPool::lanes_kv_block_table_shared")?;
        if !self.planes.has_all_normal_kv_planes() {
            return Err(Error::from_reason(
                "SsdKvPool::lanes_kv_block_table_shared: normal KV planes are missing".to_string(),
            ));
        }
        if seq_ids.is_empty() {
            return Err(Error::from_reason(
                "SsdKvPool::lanes_kv_block_table_shared: seq_ids must not be empty".to_string(),
            ));
        }

        let mut seq_slots = Vec::with_capacity(seq_ids.len());
        let mut lane_blocks = Vec::with_capacity(seq_ids.len());
        let mut needed_blocks = 0usize;
        for &seq_id in seq_ids {
            let slot = self.seq_slot_for(seq_id, "SsdKvPool::lanes_kv_block_table_shared")?;
            let seq = self.seqs[slot as usize].as_ref().ok_or_else(|| {
                Error::from_reason(format!(
                    "SsdKvPool::lanes_kv_block_table_shared: missing seq slot for {seq_id}"
                ))
            })?;
            let eff_blocks = seq.effective_blocks();
            needed_blocks = needed_blocks.max(eff_blocks);
            seq_slots.push(slot);
            lane_blocks.push(eff_blocks);
        }

        if needed_blocks == 0 {
            self.layers[layer].shared_bt.expecting_reader = false;
            let out = self.build_lanes_kv_block_table(layer, seq_ids)?;
            let cols = out.shape_at(1)? as usize;
            self.stats.bt_build_micros = self
                .stats
                .bt_build_micros
                .saturating_add(t0.elapsed().as_micros() as u64);
            return Ok((out, cols));
        }

        let active_lanes = seq_ids.len();
        let stream = active_gpu_stream();
        let max_seq_blocks = self.max_logical_blocks as usize;

        // Collect any newly exposed non-`-1` columns when a cached lane's
        // `effective_blocks()` grew since the last sync (e.g. a prefetched
        // upcoming write page mapped ahead of `effective_blocks()` and later
        // consumed via `prepare_write_seq`'s already-resident fast path).
        let mut newly_exposed: Vec<(usize, usize, i32)> = Vec::new();
        let mut can_reuse_cached_layout = false;
        {
            let state = &self.layers[layer];
            let bt = &state.shared_bt;
            let table_fits = bt
                .table
                .as_ref()
                .is_some_and(|t| t.rows() >= active_lanes && t.cols() >= needed_blocks);
            if table_fits
                && bt.cached_seq_ids.as_slice() == seq_ids
                && bt.cached_seq_blocks.len() == active_lanes
                && !bt.full_sync_needed
            {
                can_reuse_cached_layout = true;
                for (lane, &seq_slot) in seq_slots.iter().enumerate() {
                    let prev_blocks = bt.cached_seq_blocks[lane];
                    let cur_blocks = lane_blocks[lane];
                    if cur_blocks > prev_blocks
                        && let Some(seq) = self.seqs[seq_slot as usize].as_ref()
                    {
                        for local_b in prev_blocks..cur_blocks {
                            let slot = seq
                                .local_to_global(local_b)
                                .map_or(-1, |gb| state.global_to_slot[gb as usize]);
                            if slot >= 0 {
                                newly_exposed.push((lane, local_b, slot));
                            }
                        }
                    }
                }
            }
        }

        // Branch A: Zero-mutation read-only reuse. When no cached entry changed
        // and no newly exposed column holds a hot slot, CPU performs 0 writes
        // to the shared Metal buffer, so returning another read-only view is
        // 100% race-free even if a prior GPU command buffer is still reading it.
        if can_reuse_cached_layout
            && self.layers[layer].shared_bt.dirty_entries.is_empty()
            && newly_exposed.is_empty()
        {
            let bt = &mut self.layers[layer].shared_bt;
            for (lane, &cur_blocks) in lane_blocks.iter().enumerate() {
                bt.cached_seq_blocks[lane] = cur_blocks;
            }
            let view = bt.make_view(active_lanes)?;
            bt.mark_view_handed_out(stream);
            self.stats.shared_bt_delta_hits = self.stats.shared_bt_delta_hits.saturating_add(1);
            self.stats.bt_build_micros = self
                .stats
                .bt_build_micros
                .saturating_add(t0.elapsed().as_micros() as u64);
            return Ok((view, needed_blocks));
        }

        // Branch B: Mutation (lazy init, grow, full re-sync, or O(delta) patch).
        let has_existing_table = self.layers[layer].shared_bt.table.is_some();
        if has_existing_table {
            let state = &mut self.layers[layer];
            let uniquely_owned = state
                .shared_bt
                .table
                .as_mut()
                .is_some_and(SsdSharedInt32Table::is_uniquely_owned);
            // Retire a completed tracked GPU reader without issuing a blocking
            // GPU sync (preserving 0 `gpu_syncs` and `state.gpu_busy == true`
            // on hot-only decode while preventing sticky dense fallback after
            // crossing a 4-token page boundary). Safe iff `!sync_forced`, the
            // prior view's reader registered via `record_kv_reader` on a single
            // stream, all tracked readers completed (`is_available()`), AND
            // `Arc::get_mut` (`uniquely_owned`) proves MLX's Metal
            // `addCompletedHandler` already released `pending_retained_` after
            // GPU execution finished.
            if state.shared_bt.gpu_read_in_flight
                && !state.sync_forced
                && state.shared_bt.reader_recorded
                && state.shared_bt.extra_read_streams.is_empty()
                && uniquely_owned
            {
                state
                    .shared_bt
                    .pending_bt_readers
                    .retain(|a| !a.is_available());
                if state.shared_bt.pending_bt_readers.is_empty() {
                    state.shared_bt.clear_gpu_read_in_flight();
                }
            }
            let can_mutate_in_place =
                !state.sync_forced && !state.shared_bt.gpu_read_in_flight && uniquely_owned;
            if !can_mutate_in_place {
                // Keep queued `dirty_entries`, `cached_seq_blocks`, and
                // `full_sync_needed` intact so the next quiescent call still
                // converges the shared table cleanly, and mark that the upcoming
                // `record_kv_reader` belongs to this private dense fallback.
                state.shared_bt.expecting_reader = false;
                self.stats.shared_bt_busy_fallbacks =
                    self.stats.shared_bt_busy_fallbacks.saturating_add(1);
                let out = self.build_lanes_kv_block_table(layer, seq_ids)?;
                self.stats.bt_build_micros = self
                    .stats
                    .bt_build_micros
                    .saturating_add(t0.elapsed().as_micros() as u64);
                return Ok((out, needed_blocks));
            }
        }

        // Fast O(delta) path when existing idle table fits and active lane layout matches.
        if can_reuse_cached_layout {
            let bt = &mut self.layers[layer].shared_bt;
            let mut patched = 0u64;
            if let Some(table) = bt.table.as_ref() {
                for &(lane_idx, local_b, slot) in &bt.dirty_entries {
                    let lane = lane_idx as usize;
                    let col = local_b as usize;
                    if lane < active_lanes && col < table.cols() {
                        // Enforce invariant: any column `>= lane_blocks[lane]` must
                        // remain `-1` even if a prefetch mapped a future write block
                        // inside a recently rolled-back range before `cached_seq_blocks`
                        // shrank.
                        let effective_slot = if col < lane_blocks[lane] { slot } else { -1 };
                        // SAFETY: `!sync_forced`, `!gpu_read_in_flight`, and
                        // `table.is_uniquely_owned()` verified above; `&mut self`
                        // guarantees exclusive CPU access.
                        unsafe { table.set(lane, col, effective_slot) }
                            .map_err(Error::from_reason)?;
                        if effective_slot >= 0 {
                            bt.row_valid_cols[lane] = bt.row_valid_cols[lane].max(col + 1);
                        }
                        patched = patched.saturating_add(1);
                    }
                }
                for &(lane, col, slot) in &newly_exposed {
                    if lane < active_lanes && col < table.cols() {
                        // SAFETY: GPU quiescence & unique ownership verified above.
                        unsafe { table.set(lane, col, slot) }.map_err(Error::from_reason)?;
                        if slot >= 0 {
                            bt.row_valid_cols[lane] = bt.row_valid_cols[lane].max(col + 1);
                        }
                        patched = patched.saturating_add(1);
                    }
                }
            }
            bt.dirty_entries.clear();
            for (lane, &cur_blocks) in lane_blocks.iter().enumerate() {
                bt.cached_seq_blocks[lane] = cur_blocks;
            }
            let view = bt.make_view(active_lanes)?;
            bt.mark_view_handed_out(stream);
            self.stats.shared_bt_delta_hits = self.stats.shared_bt_delta_hits.saturating_add(1);
            self.stats.shared_bt_delta_patches =
                self.stats.shared_bt_delta_patches.saturating_add(patched);
            self.stats.bt_build_micros = self
                .stats
                .bt_build_micros
                .saturating_add(t0.elapsed().as_micros() as u64);
            return Ok((view, needed_blocks));
        }

        // Lazy allocate or grow the layer's shared table if needed, then full-sync active rows.
        let (cur_rows, cur_cols) = self.layers[layer]
            .shared_bt
            .table
            .as_ref()
            .map_or((0, 0), |t| (t.rows(), t.cols()));
        if cur_rows < active_lanes || cur_cols < needed_blocks {
            let (cap_lanes, cap_blocks) = shared_bt_target_dims(
                active_lanes,
                needed_blocks,
                max_seq_blocks,
                cur_rows,
                cur_cols,
            );
            let new_table_bytes = (cap_lanes as u64)
                .saturating_mul(cap_blocks as u64)
                .saturating_mul(std::mem::size_of::<i32>() as u64);
            // Serialize headroom check + Metal allocation + coordinator update with
            // `pool_growth_lock()` whenever attached to a coordinator or memory ceiling
            // so sibling loads never observe stale headroom and growth never breaches
            // the registered unified-memory ceiling.
            let _growth_guard = (self.coordinator_accounting.pool_guard_id.is_some()
                || self.coordinator_accounting.memory_ceiling_bytes > 0)
                .then(|| {
                    crate::cache_limit::pool_growth_lock()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                });
            if self.coordinator_accounting.memory_ceiling_bytes > 0 {
                // Fail closed when a memory ceiling is configured and live memory
                // cannot be probed so capped pools never allocate Metal buffers
                // blindly past the ceiling.
                let over_ceiling = match super::memory::live_memory() {
                    Some(live) => {
                        let sibling_pools = crate::cache_limit::coordinator()
                            .registered_pool_bytes_excluding(
                                self.coordinator_accounting.pool_guard_id,
                            );
                        // Conservative peak check: include this pool's coordinator-reserved
                        // bytes (normal planes + physically live shared tables, including
                        // any retained views) + incoming table bytes (coexistence peak).
                        let projected = live
                            .active_bytes
                            .saturating_add(sibling_pools)
                            .saturating_add(self.coordinator_reserved_bytes())
                            .saturating_add(new_table_bytes);
                        projected > self.coordinator_accounting.memory_ceiling_bytes
                    }
                    None => true,
                };
                if over_ceiling {
                    self.layers[layer].shared_bt.expecting_reader = false;
                    self.stats.shared_bt_budget_fallbacks =
                        self.stats.shared_bt_budget_fallbacks.saturating_add(1);
                    drop(_growth_guard);
                    let out = self.build_lanes_kv_block_table(layer, seq_ids)?;
                    self.stats.bt_build_micros = self
                        .stats
                        .bt_build_micros
                        .saturating_add(t0.elapsed().as_micros() as u64);
                    return Ok((out, needed_blocks));
                }
            }
            match SsdSharedInt32Table::new_with_counter(
                cap_lanes,
                cap_blocks,
                -1,
                Some(Arc::clone(
                    &self.coordinator_accounting.shared_bt_live_bytes,
                )),
            ) {
                Ok(new_table) => {
                    {
                        let bt = &mut self.layers[layer].shared_bt;
                        bt.table = Some(new_table);
                        bt.row_valid_cols = vec![0; cap_lanes];
                    }
                    self.sync_live_allocated_bytes();
                }
                Err(err) => {
                    tracing::warn!(
                        "SsdKvPool::lanes_kv_block_table_shared: layer {layer} shared table alloc ({cap_lanes}x{cap_blocks}) failed ({err}); falling back to dense table"
                    );
                    self.layers[layer].shared_bt.expecting_reader = false;
                    drop(_growth_guard);
                    let out = self.build_lanes_kv_block_table(layer, seq_ids)?;
                    self.stats.bt_build_micros = self
                        .stats
                        .bt_build_micros
                        .saturating_add(t0.elapsed().as_micros() as u64);
                    return Ok((out, needed_blocks));
                }
            }
        }

        let seqs = &self.seqs;
        let state = &mut self.layers[layer];
        let global_to_slot = &state.global_to_slot;
        let bt = &mut state.shared_bt;
        let cap_blocks = bt.table.as_ref().map_or(0, SsdSharedInt32Table::cols);
        bt.cached_seq_blocks.clear();
        if let Some(table) = bt.table.as_ref() {
            for (lane, &seq_slot) in seq_slots.iter().enumerate() {
                let seq = seqs[seq_slot as usize].as_ref().ok_or_else(|| {
                    Error::from_reason(
                        "SsdKvPool::lanes_kv_block_table_shared: missing sequence during full sync",
                    )
                })?;
                let seq_blocks = seq.effective_blocks().min(cap_blocks);
                for local_b in 0..seq_blocks {
                    let slot = seq
                        .local_to_global(local_b)
                        .map_or(-1, |gb| global_to_slot[gb as usize]);
                    // SAFETY: Fresh allocation or verified GPU-quiescent + uniquely owned table.
                    unsafe { table.set(lane, local_b, slot) }.map_err(Error::from_reason)?;
                }
                let prev_valid = bt.row_valid_cols[lane];
                if seq_blocks < prev_valid {
                    // SAFETY: Fresh allocation or verified GPU-quiescent + uniquely owned table.
                    unsafe { table.fill_row_range(lane, seq_blocks, prev_valid, -1) }
                        .map_err(Error::from_reason)?;
                }
                bt.row_valid_cols[lane] = seq_blocks;
                bt.cached_seq_blocks.push(seq_blocks);
            }
        }
        bt.cached_seq_ids.clear();
        bt.cached_seq_ids.extend_from_slice(seq_ids);
        bt.dirty_entries.clear();
        bt.full_sync_needed = false;
        let view = bt.make_view(active_lanes)?;
        bt.mark_view_handed_out(stream);
        self.stats.shared_bt_full_syncs = self.stats.shared_bt_full_syncs.saturating_add(1);
        self.stats.bt_build_micros = self
            .stats
            .bt_build_micros
            .saturating_add(t0.elapsed().as_micros() as u64);
        Ok((view, needed_blocks))
    }

    /// Build a `[L, max_idx_pages]` Int32 index block table mapping
    /// `(lane, local_idx_page) -> global_idx_page` (or `-1` padding) across `seq_ids`.
    pub fn build_lanes_index_block_table(&self, seq_ids: &[u32]) -> Result<MxArray> {
        self.ensure_not_warm_incomplete("SsdKvPool::build_lanes_index_block_table")?;
        if seq_ids.is_empty() {
            return Err(Error::from_reason(
                "SsdKvPool::build_lanes_index_block_table: seq_ids must not be empty".to_string(),
            ));
        }
        let mut seq_refs = Vec::with_capacity(seq_ids.len());
        let mut max_idx_pages = 0usize;
        for &seq_id in seq_ids {
            let seq = self.seq_ref(seq_id, "SsdKvPool::build_lanes_index_block_table")?;
            let pages = seq
                .effective_blocks()
                .div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE)
                .min(seq.index_block_table.len());
            max_idx_pages = max_idx_pages.max(pages);
            seq_refs.push((seq, pages));
        }
        let mut data = vec![-1i32; seq_refs.len() * max_idx_pages];
        for (lane, (seq, pages)) in seq_refs.iter().enumerate() {
            let row_base = lane * max_idx_pages;
            data[row_base..row_base + *pages].copy_from_slice(&seq.index_block_table[..*pages]);
        }
        MxArray::from_int32(&data, &[seq_refs.len() as i64, max_idx_pages as i64])
    }

    /// Return a cached `[1, pages]` Int32 index block table for `seq_id`,
    /// rebuilding ONLY when `pages = effective_blocks().div_ceil(8).min(index_block_table.len())`
    /// changes (once every 32 tokens instead of 10× per token on solo decode).
    pub fn seq_index_block_table_array(&mut self, seq_id: u32) -> Result<MxArray> {
        self.ensure_not_warm_incomplete("SsdKvPool::seq_index_block_table_array")?;
        let seq_slot = self.seq_slot_for(seq_id, "SsdKvPool::seq_index_block_table_array")?;
        let seq = self.seqs[seq_slot as usize].as_mut().ok_or_else(|| {
            Error::from_reason(format!(
                "SsdKvPool::seq_index_block_table_array: missing seq slot for {seq_id}"
            ))
        })?;
        let pages = seq
            .effective_blocks()
            .div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE)
            .min(seq.index_block_table.len());
        if let Some((cached_pages, ref arr)) = seq.cached_index_bt
            && cached_pages == pages
        {
            return Ok(arr.clone());
        }
        let arr = MxArray::from_int32(&seq.index_block_table[..pages], &[1, pages as i64])?;
        seq.cached_index_bt = Some((pages, arr.clone()));
        Ok(arr)
    }

    /// Proactively flush completed, 16 KiB-aligned (4-block) dirty resident
    /// groups of `seq_id` to `WriteBehind` across all QSA layers so subsequent
    /// decode evictions find clean slots (0 NVMe writes on hot decode and 0
    /// `F_NOCACHE` read-modify-writes).
    ///
    /// Strictly excludes any incomplete partial frontier block (`tokens.len() / 4`),
    /// aligns down to a 4-block (16 KiB) boundary, and only flushes 4-block groups
    /// where all 4 blocks are currently resident and at least 1 is dirty.
    /// Returns the total number of blocks submitted across all layers.
    pub fn flush_completed_dirty_aligned_for_seq(&mut self, seq_id: u32) -> Result<u64> {
        self.flush_completed_dirty_aligned_for_seq_budgeted(seq_id, None, false)
    }

    /// Bounded, optionally non-blocking variant of
    /// [`Self::flush_completed_dirty_aligned_for_seq`] for contended scheduler
    /// passes.
    ///
    /// - When `max_duration == Some(Duration::ZERO)`, returns `Ok(0)` immediately
    ///   without syncing GPU streams or iterating layers.
    /// - When `max_duration` elapses before syncing or before packing a chunk,
    ///   stops cleanly and leaves remaining dirty groups `dirty = 1`.
    /// - When `nonblocking_staging == true`, never invokes a GPU stream
    ///   synchronize (reusing an already-confirmed completion boundary when
    ///   `!self.any_layer_gpu_busy()`, or deferring cleanly with `Ok(0)`), and
    ///   uses non-blocking staging reservation so it stops cleanly without
    ///   waiting if the write-behind staging budget is full.
    pub fn flush_completed_dirty_aligned_for_seq_budgeted(
        &mut self,
        seq_id: u32,
        max_duration: Option<std::time::Duration>,
        nonblocking_staging: bool,
    ) -> Result<u64> {
        self.check_gpu_fault("SsdKvPool::flush_completed_dirty_aligned_for_seq")?;
        if max_duration == Some(std::time::Duration::ZERO) {
            return Ok(0);
        }
        let t_start = Instant::now();
        self.ensure_normal_kv_planes("SsdKvPool::flush_completed_dirty_aligned_for_seq")?;
        if self.active_prefetch.is_some() || self.layers.iter().any(|l| l.reserved_count > 0) {
            return Err(Error::from_reason(
                "SsdKvPool::flush_completed_dirty_aligned_for_seq: cannot flush while an async prefetch wave is active"
                    .to_string(),
            ));
        }
        let seq_slot =
            self.seq_slot_for(seq_id, "SsdKvPool::flush_completed_dirty_aligned_for_seq")?;
        let (virtual_slabs, completed_blocks) = {
            let seq = self.seqs[seq_slot as usize].as_ref().ok_or_else(|| {
                Error::from_reason(format!(
                    "SsdKvPool::flush_completed_dirty_aligned_for_seq: missing seq slot for {seq_id}"
                ))
            })?;
            (
                seq.virtual_slabs.clone(),
                seq.tokens.len() / SSD_KV_PAGE_TOKENS,
            )
        };
        let aligned_blocks = completed_blocks & !3;
        if aligned_blocks == 0 {
            return Ok(0);
        }

        // Fast check before touching GPU streams: see if any layer has an aligned
        // 4-block resident group containing at least 1 dirty slot.
        let num_layers = self.layers.len();
        let any_dirty_group = (0..num_layers).any(|layer| {
            let state = &self.layers[layer];
            (0..aligned_blocks).step_by(4).any(|g| {
                let slab_idx = g / SSD_KV_SLAB_BLOCKS;
                let sub = g % SSD_KV_SLAB_BLOCKS;
                let Some(&gslab) = virtual_slabs.get(slab_idx) else {
                    return false;
                };
                let gb0 = (gslab as usize) * SSD_KV_SLAB_BLOCKS + sub;
                let s0 = state.global_to_slot[gb0];
                let s1 = state.global_to_slot[gb0 + 1];
                let s2 = state.global_to_slot[gb0 + 2];
                let s3 = state.global_to_slot[gb0 + 3];
                s0 >= 0
                    && s1 >= 0
                    && s2 >= 0
                    && s3 >= 0
                    && (state.dirty[s0 as usize] != 0
                        || state.dirty[s1 as usize] != 0
                        || state.dirty[s2 as usize] != 0
                        || state.dirty[s3 as usize] != 0)
            })
        });
        if !any_dirty_group {
            return Ok(0);
        }
        if max_duration.is_some_and(|limit| t_start.elapsed() >= limit) {
            return Ok(0);
        }
        let rec_bytes = disk_record_bytes(self.format);
        let max_batch_blocks = (max_write_batch_blocks(self.format) & !3).max(4);
        if nonblocking_staging && !self.writer.has_staging_headroom((4 * rec_bytes) as u64)? {
            return Ok(0);
        }

        if nonblocking_staging {
            // Non-blocking contended flush must NEVER invoke a GPU stream
            // synchronize (which would wait on unrelated async GPU work queued
            // on the same stream). Reuse an already-confirmed completion
            // boundary (`!self.any_layer_gpu_busy()`) or defer cleanly (`Ok(0)`).
            if self.any_layer_gpu_busy() {
                return Ok(0);
            }
        } else {
            // Ensure all GPU writes have completed before packing slots on CPU.
            self.ensure_all_layers_gpu_quiescent_checked(
                "qwen4::ssd_kv::flush_completed_dirty_aligned_for_seq",
            )?;
        }

        let mut total_flushed: u64 = 0;
        let mut scales_tmp = [0.0f32; SSD_KV_SCALE_COUNT_PER_SLOT];

        'layers: for layer in 0..num_layers {
            if max_duration.is_some_and(|limit| t_start.elapsed() >= limit) {
                break 'layers;
            }
            let mut to_flush: Vec<(u32, u32)> = Vec::new();
            {
                let state = &self.layers[layer];
                for g in (0..aligned_blocks).step_by(4) {
                    let slab_idx = g / SSD_KV_SLAB_BLOCKS;
                    let sub = g % SSD_KV_SLAB_BLOCKS;
                    let Some(&gslab) = virtual_slabs.get(slab_idx) else {
                        break;
                    };
                    let gb0 = (gslab as usize) * SSD_KV_SLAB_BLOCKS + sub;
                    debug_assert_eq!(gb0 % 4, 0);
                    let s0 = state.global_to_slot[gb0];
                    let s1 = state.global_to_slot[gb0 + 1];
                    let s2 = state.global_to_slot[gb0 + 2];
                    let s3 = state.global_to_slot[gb0 + 3];
                    if s0 >= 0
                        && s1 >= 0
                        && s2 >= 0
                        && s3 >= 0
                        && (state.dirty[s0 as usize] != 0
                            || state.dirty[s1 as usize] != 0
                            || state.dirty[s2 as usize] != 0
                            || state.dirty[s3 as usize] != 0)
                    {
                        to_flush.push((gb0 as u32, s0 as u32));
                        to_flush.push(((gb0 + 1) as u32, s1 as u32));
                        to_flush.push(((gb0 + 2) as u32, s2 as u32));
                        to_flush.push(((gb0 + 3) as u32, s3 as u32));
                    }
                }
            }
            if to_flush.is_empty() {
                continue;
            }
            // Sort by global block so every 4-block 16 KiB group stays intact and
            // adjacent slabs coalesce into large aligned runs.
            to_flush.sort_unstable_by_key(|&(gb, _)| gb);
            debug_assert_eq!(to_flush.len() % 4, 0);

            // `max_batch_blocks` is an exact multiple of 4 blocks (16 KiB on Metal Int8).
            let t_pack = Instant::now();
            let mut stopped_early = false;
            for chunk in to_flush.chunks(max_batch_blocks) {
                if max_duration.is_some_and(|limit| t_start.elapsed() >= limit) {
                    stopped_early = true;
                    break;
                }
                debug_assert_eq!(chunk.len() % 4, 0);
                let chunk_bytes_usize = chunk.len() * rec_bytes;
                let lease = if nonblocking_staging {
                    match self.writer.try_reserve_staging(chunk_bytes_usize as u64)? {
                        Some(lease) => lease,
                        None => {
                            stopped_early = true;
                            break;
                        }
                    }
                } else {
                    self.writer.reserve_staging(chunk_bytes_usize as u64)?
                };

                let mut data = vec![0u8; chunk_bytes_usize];
                let mut blocks = Vec::with_capacity(chunk.len());
                let mut runs: Vec<WriteRun> = Vec::new();

                if self.format == SsdKvFormat::Int8 {
                    for (i, &(global, slot)) in chunk.iter().enumerate() {
                        let off = i * SSD_KV_DISK_RECORD_BYTES;
                        let kv_dst: &mut [u8; SSD_KV_DISK_RECORD_BYTES] = (&mut data
                            [off..off + SSD_KV_DISK_RECORD_BYTES])
                            .try_into()
                            .map_err(|_| {
                                Error::from_reason(
                                    "SsdKvPool::flush_completed_dirty_aligned_for_seq: internal pack mismatch",
                                )
                            })?;
                        // SAFETY: `ensure_all_layers_gpu_quiescent_checked` synchronized GPU
                        // streams above and `&mut self` guarantees exclusive CPU access.
                        unsafe {
                            self.planes
                                .read_kv_slot_to_disk(layer, slot, kv_dst, &mut scales_tmp)
                        }
                        .map_err(Error::from_reason)?;
                        self.layers[layer].set_scales_for_block(global as usize, &scales_tmp);
                        blocks.push(global);
                        let extend = runs
                            .last()
                            .is_some_and(|r| r.start_block.saturating_add(r.count) == global);
                        if extend {
                            if let Some(last) = runs.last_mut() {
                                last.count = last.count.saturating_add(1);
                            }
                        } else {
                            runs.push(WriteRun {
                                start_block: global,
                                count: 1,
                                data_offset: off,
                            });
                        }
                    }
                } else {
                    let slots: Vec<u32> = chunk.iter().map(|&(_, slot)| slot).collect();
                    // SAFETY: `ensure_all_layers_gpu_quiescent_checked` synchronized GPU
                    // streams above and `&mut self` guarantees exclusive CPU access.
                    unsafe {
                        self.planes
                            .read_kv_slots_batch_no_compute_sync(layer, &slots, &mut data)
                    }
                    .map_err(Error::from_reason)?;
                    for (i, &(global, _)) in chunk.iter().enumerate() {
                        let off = i * rec_bytes;
                        blocks.push(global);
                        let extend = runs
                            .last()
                            .is_some_and(|r| r.start_block.saturating_add(r.count) == global);
                        if extend {
                            if let Some(last) = runs.last_mut() {
                                last.count = last.count.saturating_add(1);
                            }
                        } else {
                            runs.push(WriteRun {
                                start_block: global,
                                count: 1,
                                data_offset: off,
                            });
                        }
                    }
                }

                let num_runs = runs.len() as u64;
                let num_blocks = blocks.len() as u64;
                let write_bytes = data.len() as u64;

                self.writer.submit_with_lease(
                    lease,
                    StagedWriteBatch {
                        layer: layer as u32,
                        data,
                        runs,
                        blocks,
                    },
                )?;

                {
                    let state = &mut self.layers[layer];
                    for &(global, slot) in chunk {
                        state.dirty[slot as usize] = 0;
                        state.on_disk[global as usize] = 1;
                    }
                }
                self.stats.ssd_writes = self.stats.ssd_writes.saturating_add(num_runs);
                self.stats.ssd_write_blocks =
                    self.stats.ssd_write_blocks.saturating_add(num_blocks);
                self.stats.ssd_write_bytes = self.stats.ssd_write_bytes.saturating_add(write_bytes);
                total_flushed = total_flushed.saturating_add(num_blocks);
            }
            self.stats.evict_pack_micros = self
                .stats
                .evict_pack_micros
                .saturating_add(t_pack.elapsed().as_micros() as u64);
            if stopped_early {
                break 'layers;
            }
        }

        Ok(total_flushed)
    }

    /// Build a 2D `[L, lane_res_words]` Uint32 residency bitmap for `layer`
    /// across `seq_ids`, matching the exact layout consumed by the 2D
    /// `resident_bits` Metal indexer kernel (`bit b` of row `l` is `1` iff
    /// seq-local block `b` of `seq_ids[l]` is currently resident in GPU hot slots).
    pub fn build_lanes_resident_bits(&self, layer: usize, seq_ids: &[u32]) -> Result<MxArray> {
        self.validate_layer(layer, "SsdKvPool::build_lanes_resident_bits")?;
        if seq_ids.is_empty() {
            return Err(Error::from_reason(
                "SsdKvPool::build_lanes_resident_bits: seq_ids must not be empty".to_string(),
            ));
        }
        let mut seq_refs = Vec::with_capacity(seq_ids.len());
        let mut max_blocks = 0usize;
        for &seq_id in seq_ids {
            let seq = self.seq_ref(seq_id, "SsdKvPool::build_lanes_resident_bits")?;
            max_blocks = max_blocks.max(seq.effective_blocks());
            seq_refs.push(seq);
        }
        let lane_res_words = max_blocks.div_ceil(32).max(1);
        let mut data = vec![0u32; seq_refs.len() * lane_res_words];
        for (lane, seq) in seq_refs.iter().enumerate() {
            let src = &seq.resident_bits[layer];
            let copy_len = src.len().min(lane_res_words);
            let row_base = lane * lane_res_words;
            data[row_base..row_base + copy_len].copy_from_slice(&src[..copy_len]);
        }
        MxArray::from_uint32(&data, &[seq_refs.len() as i64, lane_res_words as i64])
    }

    // ========================================================================
    // Single-Sequence Backward-Compatible API (via `PRIMARY_SEQ_ID = 0`)
    // ========================================================================

    pub fn request_tokens(&self) -> &[u32] {
        self.seq_tokens(PRIMARY_SEQ_ID).unwrap_or(&[])
    }

    pub fn record_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::record_tokens")?;
        if !self.in_layer_prefill() {
            self.ensure_normal_kv_planes("SsdKvPool::record_tokens")?;
        }
        let seq_slot = self.ensure_primary_seq_slot("SsdKvPool::record_tokens")?;
        let cur_len = self.seqs[seq_slot as usize]
            .as_ref()
            .map_or(0, |s| s.tokens.len());
        let new_len = cur_len.checked_add(tokens.len()).ok_or_else(|| {
            Error::from_reason("SsdKvPool::record_tokens: token count overflow".to_string())
        })?;
        if new_len > self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::record_tokens: {new_len} exceeds max_tokens {}",
                self.max_tokens
            )));
        }
        let needed_blocks = new_len.div_ceil(SSD_KV_PAGE_TOKENS);
        self.ensure_seq_slabs_for_blocks(seq_slot, needed_blocks, "SsdKvPool::record_tokens")?;
        if let Some(seq) = self.seqs[seq_slot as usize].as_mut() {
            seq.tokens.extend_from_slice(tokens);
            seq.materialized_blocks = seq.materialized_blocks.max(needed_blocks);
        }
        Ok(())
    }

    pub fn has_cold_blocks(&self, layer: usize) -> bool {
        if self.in_layer_prefill() {
            return false;
        }
        self.layers.get(layer).is_some_and(|l| l.evicted_any)
    }

    /// Whether logical `block` in `layer` is currently resident in hot slots
    /// or backed on disk (returns `false` for out-of-range or rolled-back blocks).
    pub fn is_block_available(&self, layer: usize, block: u32) -> bool {
        let Some(state) = self.layers.get(layer) else {
            return false;
        };
        if let Some(gb) = self.seq_global_block(PRIMARY_SEQ_ID, block) {
            let gbu = gb as usize;
            return gbu < self.virtual_capacity_blocks as usize
                && (state.global_to_slot[gbu] >= 0 || state.on_disk[gbu] != 0);
        }
        let b = block as usize;
        b < self.max_logical_blocks as usize
            && (state.global_to_slot[b] >= 0 || state.on_disk[b] != 0)
    }

    /// Whether this pool is currently operating in zero-extra-RAM layer-grouped
    /// prefill mode.
    pub fn in_layer_prefill(&self) -> bool {
        matches!(self.layer_prefill, Some(LayerPrefillPhase::Active(_)))
    }

    /// Active QSA layer group width when in layer-grouped prefill mode.
    pub fn layer_prefill_width(&self) -> Option<usize> {
        self.active_layer_prefill().map(|lp| lp.width)
    }

    /// Active sequence's `[1, prompt_idx_pages]` Int32 index block table when in
    /// layer-grouped prefill mode.
    pub fn layer_prefill_index_block_table(&self) -> Option<MxArray> {
        self.active_layer_prefill()
            .map(|lp| lp.seq_index_block_table.clone())
    }

    /// Active target `seq_id` when in layer-grouped prefill mode.
    pub fn layer_prefill_seq_id(&self) -> Option<u32> {
        self.active_layer_prefill().map(|lp| lp.seq_id)
    }

    /// Build a compact `[eff_words]` Uint32 residency bitmap for `layer`
    /// (`bit b` is `1` iff primary-seq logical block `b` is currently resident in GPU hot slots).
    pub fn resident_bits_array(&self, layer: usize) -> Result<MxArray> {
        self.validate_layer(layer, "SsdKvPool::resident_bits_array")?;
        #[cfg(target_os = "macos")]
        {
            if let Some(&slot) = self.seq_id_to_slot.get(&PRIMARY_SEQ_ID)
                && let Some(seq) = self.seqs[slot as usize].as_ref()
            {
                let words = &seq.resident_bits[layer];
                if !words.is_empty() {
                    let eff_words = seq.effective_blocks().div_ceil(32).max(1).min(words.len());
                    return MxArray::from_uint32(&words[..eff_words], &[eff_words as i64]);
                }
            }
            MxArray::from_uint32(&[0u32], &[1])
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.flush_layer_meta_to_device(layer)?;
            let state = &self.layers[layer];
            let mut meta = state.meta_device.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(view) = meta.res_view.as_ref() {
                return Ok(view.clone());
            }
            let raw = self
                .planes
                .res_bits_array_raw(layer)
                .map_err(Error::from_reason)?;
            let view = MxArray::from_handle(raw, "ssd_kv_res_bits_view")?;
            meta.res_view = Some(view.clone());
            Ok(view)
        }
    }

    /// Enter zero-extra-RAM layer-grouped prefill mode for [`PRIMARY_SEQ_ID`]
    /// if `prompt_tokens` spills past `hot_slots` and fits within the combined
    /// pool capacity (`num_layers * hot_slots`). Delegates to
    /// [`Self::enter_layer_prefill_for_seq`].
    pub fn enter_layer_prefill(&mut self, prompt_tokens: usize) -> Result<Option<usize>> {
        self.enter_layer_prefill_for_seq(PRIMARY_SEQ_ID, prompt_tokens)
    }

    /// Enter zero-extra-RAM layer-grouped prefill mode for `seq_id` while
    /// preserving any existing parked sibling sequences on SSD.
    ///
    /// Returns `Ok(Some(width))` when entered, or `Ok(None)` if `seq_id` already
    /// has non-empty tokens / materialized blocks, `prompt_tokens` already fits
    /// in `hot_slots`, exceeds `num_layers * hot_slots` or `max_tokens`, or
    /// insufficient virtual slabs remain in `self.slab_alloc`.
    pub fn enter_layer_prefill_for_seq(
        &mut self,
        seq_id: u32,
        prompt_tokens: usize,
    ) -> Result<Option<usize>> {
        self.check_gpu_fault("SsdKvPool::enter_layer_prefill_for_seq")?;
        if self.layer_prefill.is_some() {
            return Err(Error::from_reason(
                "SsdKvPool::enter_layer_prefill_for_seq: already in layer prefill mode".to_string(),
            ));
        }

        // Check target `seq_id` eligibility, prompt bounds, and slab headroom
        // BEFORE quiescing GPU or mutating any planes / sibling state.
        let existing_slot = self.seq_id_to_slot.get(&seq_id).copied();
        if let Some(slot) = existing_slot
            && self.seqs[slot as usize]
                .as_ref()
                .is_some_and(|s| !s.tokens.is_empty() || s.materialized_blocks > 0)
        {
            return Ok(None);
        }
        if existing_slot.is_none()
            && self.free_seq_slots.is_empty()
            && self.seqs.len() >= MAX_CONCURRENT_SEQS
        {
            return Ok(None);
        }
        if prompt_tokens == 0 || prompt_tokens > self.max_tokens as usize {
            return Ok(None);
        }
        let prompt_blocks = prompt_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
        if prompt_blocks <= self.hot_slots as usize {
            return Ok(None);
        }
        let num_layers = self.layers.len();
        let total_slots = (num_layers as u64).saturating_mul(u64::from(self.hot_slots));
        let width = (total_slots / (prompt_blocks as u64)).min(num_layers as u64) as usize;
        if width == 0 {
            return Ok(None);
        }
        let needed_slabs = self.slabs_needed_for_len(seq_id, prompt_tokens);
        if needed_slabs > self.free_and_reclaimable_slab_count() {
            return Ok(None);
        }
        let window_slots = u32::try_from(prompt_blocks).map_err(|_| {
            Error::from_reason(format!(
                "SsdKvPool::enter_layer_prefill_for_seq: prompt_blocks {prompt_blocks} overflows u32"
            ))
        })?;
        self.ensure_normal_kv_planes("SsdKvPool::enter_layer_prefill_for_seq")?;

        self.quiesce_for_reset()?;
        if Arc::strong_count(&self.planes) > 1 {
            self.sync_live_allocated_bytes();
            return Ok(None);
        }

        // Flush ALL occupied dirty hot slots (both parked active siblings AND
        // unpinned cached prefix slabs!) synchronously to `self.swap_file`
        // BEFORE releasing normal per-layer KV planes so zero sibling or cached
        // prefix KV state is ever lost.
        let has_siblings = self.seqs.iter().flatten().any(|s| s.seq_id != seq_id);
        let has_preserved = has_siblings || self.cached_unpinned_slab_count() > 0;
        if !has_preserved {
            self.layer_residency_price.fill(0.0);
        }
        if has_preserved {
            let rec_bytes = disk_record_bytes(self.format);
            let write_batch_blocks = max_write_batch_blocks(self.format);
            let mut pack_buf = Vec::new();
            let mut swap_scratch = AlignedSwapBuf::new();
            let mut scales_tmp = [0.0f32; SSD_KV_SCALE_COUNT_PER_SLOT];
            for layer in 0..num_layers {
                let mut dirty_slots: Vec<(u32, u32)> = Vec::new();
                {
                    let state = &self.layers[layer];
                    for (s, &gb) in state.slot_to_global.iter().enumerate() {
                        if gb >= 0 && state.dirty[s] != 0 {
                            dirty_slots.push((gb as u32, s as u32));
                        }
                    }
                }
                if dirty_slots.is_empty() {
                    continue;
                }
                dirty_slots.sort_unstable_by_key(|&(gb, _)| gb);
                let mut idx = 0usize;
                while idx < dirty_slots.len() {
                    let start_gb = dirty_slots[idx].0;
                    let mut run_len = 1usize;
                    while idx + run_len < dirty_slots.len()
                        && run_len < write_batch_blocks
                        && dirty_slots[idx + run_len].0 == start_gb + run_len as u32
                    {
                        run_len += 1;
                    }
                    let byte_len = run_len * rec_bytes;
                    if pack_buf.len() < byte_len {
                        pack_buf.resize(byte_len, 0);
                    }
                    if self.format == SsdKvFormat::Int8 {
                        for i in 0..run_len {
                            let (gb, slot) = dirty_slots[idx + i];
                            let off = i * SSD_KV_DISK_RECORD_BYTES;
                            let dst: &mut [u8; SSD_KV_DISK_RECORD_BYTES] = (&mut pack_buf
                                [off..off + SSD_KV_DISK_RECORD_BYTES])
                                .try_into()
                                .map_err(|_| {
                                    Error::from_reason(
                                        "SsdKvPool::enter_layer_prefill_for_seq: internal pack mismatch",
                                    )
                                })?;
                            // SAFETY: `quiesce_for_reset` synchronized GPU streams and drained
                            // `WriteBehind`, and `&mut self` guarantees exclusive CPU access.
                            unsafe {
                                self.planes
                                    .read_kv_slot_to_disk(layer, slot, dst, &mut scales_tmp)
                            }
                            .map_err(Error::from_reason)?;
                            self.layers[layer].set_scales_for_block(gb as usize, &scales_tmp);
                        }
                    } else {
                        let slots: Vec<u32> = dirty_slots[idx..idx + run_len]
                            .iter()
                            .map(|&(_, slot)| slot)
                            .collect();
                        // SAFETY: `quiesce_for_reset` synchronized GPU streams and drained
                        // `WriteBehind`, and `&mut self` guarantees exclusive CPU access.
                        unsafe {
                            self.planes.read_kv_slots_batch_no_compute_sync(
                                layer,
                                &slots,
                                &mut pack_buf[..byte_len],
                            )
                        }
                        .map_err(Error::from_reason)?;
                    }
                    let file_off = self.swap_file.kv_offset(layer, start_gb);
                    self.swap_file
                        .write_all_at_with_buf(file_off, &pack_buf[..byte_len], &mut swap_scratch)
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "SsdKvPool::enter_layer_prefill_for_seq: failed flushing sibling dirty KV (layer={layer}, block={start_gb}, count={run_len}): {e}"
                            ))
                        })?;
                    {
                        let state = &mut self.layers[layer];
                        for i in 0..run_len {
                            let (gb, slot) = dirty_slots[idx + i];
                            state.on_disk[gb as usize] = 1;
                            state.dirty[slot as usize] = 0;
                        }
                    }
                    self.stats.ssd_writes = self.stats.ssd_writes.saturating_add(1);
                    self.stats.ssd_write_blocks =
                        self.stats.ssd_write_blocks.saturating_add(run_len as u64);
                    self.stats.ssd_write_bytes =
                        self.stats.ssd_write_bytes.saturating_add(byte_len as u64);
                    idx += run_len;
                }
            }
        }

        // Clear every sibling's `resident_bits` (all sibling blocks now live on SSD)
        // and clear ONLY hot-slot mappings on every layer — preserving sibling `seqs`,
        // `slab_owner`, `slab_alloc`, `on_disk`, `scales_sidecar`, and index planes.
        for seq in self.seqs.iter_mut().flatten() {
            if seq.seq_id != seq_id {
                let has_blocks = seq.effective_blocks() > 0;
                for layer in 0..num_layers {
                    seq.resident_bits[layer].fill(0);
                    seq.evicted_any[layer] = has_blocks;
                }
            }
        }
        let hot = self.hot_slots;
        for (layer, state) in self.layers.iter_mut().enumerate() {
            state.clear_hot_slots_preserving_disk(hot);
            state.evicted_any = self.seqs.iter().flatten().any(|s| s.evicted_any[layer]);
        }

        // Register `seq_id` if unregistered and pre-allocate its `needed_slabs`.
        let (seq_slot, registered_fresh, prev_slab_len) = match existing_slot {
            Some(slot) => {
                let prev = self.seqs[slot as usize]
                    .as_ref()
                    .map_or(0, |s| s.virtual_slabs.len());
                (slot, false, prev)
            }
            None => {
                let slot = self.alloc_seq_slot()?;
                let seq = SsdSeqState::new(seq_id, slot, 0, num_layers);
                self.seq_id_to_slot.insert(seq_id, slot);
                self.seqs[slot as usize] = Some(seq);
                (slot, true, 0)
            }
        };
        if let Err(err) = self.ensure_seq_slabs_for_blocks(
            seq_slot,
            prompt_blocks,
            "SsdKvPool::enter_layer_prefill_for_seq",
        ) {
            if registered_fresh {
                self.seq_id_to_slot.remove(&seq_id);
                self.seqs[seq_slot as usize] = None;
                self.free_seq_slots.push(seq_slot);
            }
            return Err(err);
        }

        // Ensure all of `seq_id`'s target slabs start with `on_disk = 0` so
        // `exit_layer_prefill_and_warm`'s unflushed-layer guard stays exact.
        let target_slabs = self.seqs[seq_slot as usize]
            .as_ref()
            .map(|s| s.virtual_slabs.clone())
            .unwrap_or_default();
        for &gslab in &target_slabs {
            let base = (gslab as usize) * SSD_KV_SLAB_BLOCKS;
            for state in &mut self.layers {
                state.on_disk[base..base + SSD_KV_SLAB_BLOCKS].fill(0);
                if self.format == SsdKvFormat::Int8 {
                    state.scales_sidecar[base * SSD_KV_SCALE_COUNT_PER_SLOT
                        ..(base + SSD_KV_SLAB_BLOCKS) * SSD_KV_SCALE_COUNT_PER_SLOT]
                        .fill(0.0);
                }
            }
        }

        let rollback_target_slabs = |pool: &mut Self| {
            if let Some(seq) = pool.seqs[seq_slot as usize].as_mut() {
                let added: Vec<u32> = seq.virtual_slabs.drain(prev_slab_len..).collect();
                for &gslab in &added {
                    let gi = gslab as usize;
                    pool.slab_seq_mask[gi] = 0;
                    pool.slab_local_idx[gi] = 0;
                    pool.slab_refcount[gi] = 0;
                }
                pool.slab_alloc.free_all(&added);
                const WORDS_PER_SLAB: usize = SSD_KV_SLAB_BLOCKS / 32;
                for bits in &mut seq.resident_bits {
                    bits.truncate(prev_slab_len * WORDS_PER_SLAB);
                }
                seq.index_block_table
                    .truncate(prev_slab_len * SSD_KV_SLAB_INDEX_PAGES);
                seq.cached_index_bt = None;
            }
            if registered_fresh {
                pool.seq_id_to_slot.remove(&seq_id);
                pool.seqs[seq_slot as usize] = None;
                pool.free_seq_slots.push(seq_slot);
            }
        };

        let Some(planes_mut) = Arc::get_mut(&mut self.planes) else {
            rollback_target_slabs(self);
            self.sync_live_allocated_bytes();
            return Ok(None);
        };
        let enter_res = planes_mut
            .enter_layer_prefill(width, window_slots)
            .map_err(Error::from_reason);
        self.sync_live_allocated_bytes();
        if let Err(err) = enter_res {
            rollback_target_slabs(self);
            if !self.planes.has_all_normal_kv_planes() {
                self.layer_prefill = Some(LayerPrefillPhase::WarmIncomplete(seq_id));
            }
            return Err(err);
        }

        let linear_ids: Vec<i32> = (0..window_slots).map(|b| b as i32).collect();
        let prompt_idx_pages = prompt_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE);
        let tables_res = (|| -> Result<(MxArray, MxArray)> {
            let linear_bt = from_i32_cuda_pooled(
                &linear_ids,
                &[1, i64::from(window_slots)],
                "ssd_kv_linear_bt",
            )?;
            let seq = self.seqs[seq_slot as usize].as_ref().ok_or_else(|| {
                Error::from_reason(format!(
                    "SsdKvPool::enter_layer_prefill_for_seq: missing seq {seq_id}"
                ))
            })?;
            let seq_idx_bt = from_i32_cuda_pooled(
                &seq.index_block_table[..prompt_idx_pages],
                &[1, prompt_idx_pages as i64],
                "ssd_kv_layer_prefill_idx_bt",
            )?;
            Ok((linear_bt, seq_idx_bt))
        })();
        let (linear_block_table, seq_index_block_table) = match tables_res {
            Ok(pair) => pair,
            Err(err) => {
                if let Some(planes_mut) = Arc::get_mut(&mut self.planes) {
                    let _ = planes_mut.exit_layer_prefill();
                }
                rollback_target_slabs(self);
                if !self.planes.has_all_normal_kv_planes() {
                    self.layer_prefill = Some(LayerPrefillPhase::WarmIncomplete(seq_id));
                }
                self.sync_live_allocated_bytes();
                return Err(err);
            }
        };

        self.layer_prefill = Some(LayerPrefillPhase::Active(LayerPrefillState {
            seq_id,
            width,
            window_slots,
            linear_block_table,
            seq_index_block_table,
            flushed_layers: vec![false; num_layers],
        }));
        self.sync_live_allocated_bytes();
        Ok(Some(width))
    }

    /// Flush all `0..prompt_blocks` KV blocks for finished layer-prefill group
    /// `qsa_start..qsa_end` sequentially to `self.swap_file` in ~4 MiB slab-aligned
    /// chunks mapped through the active prefill sequence's virtual slabs,
    /// performing ONE GPU sync for the entire group.
    pub fn flush_layer_prefill_group(
        &mut self,
        qsa_start: usize,
        qsa_end: usize,
        prompt_blocks: usize,
        cancelled: Option<&AtomicBool>,
    ) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::flush_layer_prefill_group")?;
        check_prefill_cancelled(cancelled)?;
        let (target_seq_id, window_slots) = match self.layer_prefill {
            Some(LayerPrefillPhase::Active(ref lp)) => {
                if qsa_start > qsa_end || qsa_end > self.layers.len() {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::flush_layer_prefill_group: invalid QSA layer range {qsa_start}..{qsa_end} (num_layers={})",
                        self.layers.len()
                    )));
                }
                if prompt_blocks > lp.window_slots as usize {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::flush_layer_prefill_group: prompt_blocks {prompt_blocks} > window_slots {}",
                        lp.window_slots
                    )));
                }
                if let Some(rel) = lp.flushed_layers[qsa_start..qsa_end]
                    .iter()
                    .position(|&flushed| flushed)
                {
                    let q = qsa_start + rel;
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::flush_layer_prefill_group: layer {q} was already flushed in this prefill"
                    )));
                }
                (lp.seq_id, lp.window_slots)
            }
            _ => {
                return Err(Error::from_reason(
                    "SsdKvPool::flush_layer_prefill_group: not in layer prefill mode".to_string(),
                ));
            }
        };
        let _ = window_slots;
        let virtual_slabs = self
            .seq_ref(target_seq_id, "SsdKvPool::flush_layer_prefill_group")?
            .virtual_slabs
            .clone();
        let block_runs = contiguous_slab_block_runs(&virtual_slabs, &virtual_slabs, prompt_blocks)?;

        // Single GPU sync for the entire finished layer group.
        let t_sync = Instant::now();
        let mut to_eval: Vec<MxArray> = Vec::new();
        for state in &self.layers[qsa_start..qsa_end] {
            for arr in state
                .pending_writers
                .iter()
                .chain(state.submitted_writers.iter())
                .chain(state.pending_readers.iter())
            {
                if !arr.is_available() {
                    to_eval.push(arr.clone());
                }
            }
            if state.index_dirty
                && let Some(idx_arr) = &state.index_array
                && !idx_arr.is_available()
            {
                to_eval.push(idx_arr.clone());
            }
        }
        if !to_eval.is_empty() {
            let refs: Vec<&MxArray> = to_eval.iter().collect();
            if let Err(err) = MxArray::eval_arrays(&refs) {
                self.latch_gpu_fault(&err);
                return Err(err);
            }
        }
        let cur_stream = active_gpu_stream();
        let needs_multi_stream = self.layers[qsa_start..qsa_end].iter().any(|state| {
            state.sync_forced
                || !state.extra_streams.is_empty()
                || (state.gpu_busy
                    && !state
                        .submitted_stream
                        .is_some_and(|st| stream_eq(st, cur_stream)))
                || state
                    .submitted_stream
                    .is_some_and(|st| !stream_eq(st, cur_stream))
                || state.shared_bt.gpu_read_in_flight
                || !state.shared_bt.extra_read_streams.is_empty()
                || state
                    .shared_bt
                    .read_stream
                    .is_some_and(|st| !stream_eq(st, cur_stream))
        });
        if needs_multi_stream {
            let streams = collect_recorded_streams(&self.layers[qsa_start..qsa_end]);
            self.synchronize_recorded_and_gpu_streams_checked(
                &streams,
                "qwen4::ssd_kv::flush_layer_prefill_group",
            )?;
        } else if let Err(err) =
            crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked(
                "qwen4::ssd_kv::flush_layer_prefill_group",
            )
        {
            self.latch_gpu_fault(&err);
            return Err(err);
        }
        self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
        self.stats.gpu_sync_micros = self
            .stats
            .gpu_sync_micros
            .saturating_add(t_sync.elapsed().as_micros() as u64);

        for state in &mut self.layers[qsa_start..qsa_end] {
            state.pending_writers.clear();
            state.submitted_writers.clear();
            state.pending_readers.clear();
            state.current_kv_views = None;
            state.index_dirty = false;
            state.sync_forced = false;
            state.gpu_busy = false;
            state.submitted_stream = None;
            state.extra_streams.clear();
            state.shared_bt.clear_gpu_read_in_flight();
        }

        if prompt_blocks == 0 || qsa_start == qsa_end {
            check_prefill_cancelled(cancelled)?;
            return Ok(());
        }

        #[cfg(target_os = "macos")]
        {
            // Sequential exact 4 MiB slab-aligned chunked `F_NOCACHE` pwrite of
            // `0..prompt_blocks` mapped through `target_seq_id`'s `virtual_slabs`
            // (4,096 B/block -> 0 RMW preads on 4-block 16 KiB aligned chunks) plus
            // exact F32 scale sidecar capture.
            const FLUSH_CHUNK_BLOCKS: usize = MAX_WRITE_BATCH_BLOCKS;
            let chunk_cap = FLUSH_CHUNK_BLOCKS.min(prompt_blocks);
            let mut pack_buf = vec![0u8; chunk_cap * SSD_KV_DISK_RECORD_BYTES];
            let mut swap_scratch = AlignedSwapBuf::new();
            let zero_kv = [0u8; SSD_KV_DISK_RECORD_BYTES];
            let zero_scales = [0.0f32; SSD_KV_SCALE_COUNT_PER_SLOT];
            let mut scales_tmp = [0.0f32; SSD_KV_SCALE_COUNT_PER_SLOT];

            for q in qsa_start..qsa_end {
                check_prefill_cancelled(cancelled)?;
                let mut local_cursor = 0usize;
                for &(run_global_start, _, run_blocks) in &block_runs {
                    let mut done = 0usize;
                    while done < run_blocks {
                        check_prefill_cancelled(cancelled)?;
                        let count = (run_blocks - done).min(FLUSH_CHUNK_BLOCKS);
                        let byte_len = count * SSD_KV_DISK_RECORD_BYTES;
                        let global_base = run_global_start as usize + done;
                        for i in 0..count {
                            let local_b = local_cursor + done + i;
                            let global_b = global_base + i;
                            let off = i * SSD_KV_DISK_RECORD_BYTES;
                            let dst: &mut [u8; SSD_KV_DISK_RECORD_BYTES] = (&mut pack_buf
                                [off..off + SSD_KV_DISK_RECORD_BYTES])
                                .try_into()
                                .map_err(|_| {
                                    Error::from_reason(
                                        "SsdKvPool::flush_layer_prefill_group: internal pack mismatch",
                                    )
                                })?;
                            // SAFETY: GPU streams were synchronized above, `&mut self`
                            // guarantees exclusive CPU access, and `local_b < prompt_blocks <= window_slots`.
                            unsafe {
                                self.planes.read_kv_slot_to_disk(
                                    q,
                                    local_b as u32,
                                    dst,
                                    &mut scales_tmp,
                                )
                            }
                            .map_err(Error::from_reason)?;
                            self.layers[q].set_scales_for_block(global_b, &scales_tmp);
                        }
                        let file_off = self.swap_file.kv_offset(q, global_base as u32);
                        self.swap_file
                            .write_all_at_with_buf(
                                file_off,
                                &pack_buf[..byte_len],
                                &mut swap_scratch,
                            )
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvPool::flush_layer_prefill_group: pwrite failed (layer={q}, seq={target_seq_id}, global_block={global_base}, count={count}): {e}"
                                ))
                            })?;
                        self.stats.ssd_writes = self.stats.ssd_writes.saturating_add(1);
                        self.stats.ssd_write_blocks =
                            self.stats.ssd_write_blocks.saturating_add(count as u64);
                        self.stats.ssd_write_bytes =
                            self.stats.ssd_write_bytes.saturating_add(byte_len as u64);
                        done += count;
                    }
                    local_cursor += run_blocks;
                }
                for &(run_global_start, _, run_blocks) in &block_runs {
                    let lo = run_global_start as usize;
                    self.layers[q].on_disk[lo..lo + run_blocks].fill(1);
                }
            }

            // Clear the trailing slot AFTER every layer in the group has flushed
            // successfully so a mid-group cancellation/error never leaves an
            // earlier layer's trailing window slot zeroed.
            for q in qsa_start..qsa_end {
                // SAFETY: GPU streams were synchronized above and `&mut self` holds exclusive access.
                unsafe {
                    self.planes.write_kv_slot_from_disk(
                        q,
                        (prompt_blocks - 1) as u32,
                        &zero_kv,
                        &zero_scales,
                    )
                }
                .map_err(Error::from_reason)?;
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            // Double-buffered 32 MiB D2H + NVMe write pipeline: while a scoped
            // writer thread writes chunk `k` to `self.swap_file`, the main thread
            // D2H-copies chunk `k+1` via `read_kv_slots_batch_no_compute_sync`.
            let rec_bytes = disk_record_bytes(self.format);
            let flush_chunk_blocks = prefill_transfer_chunk_blocks(self.format);
            let chunk_cap = flush_chunk_blocks.min(prompt_blocks);
            let mut slot_ids = Vec::with_capacity(chunk_cap);
            let zero_rec = vec![0u8; rec_bytes];
            let buf_bytes = chunk_cap * rec_bytes;
            let (tx_work, rx_work) =
                std::sync::mpsc::sync_channel::<(usize, usize, usize, u64, Vec<u8>)>(2);
            let (tx_free, rx_free) = std::sync::mpsc::sync_channel::<Vec<u8>>(2);
            let _ = tx_free.send(vec![0u8; buf_bytes]);
            let _ = tx_free.send(vec![0u8; buf_bytes]);

            let swap_file_ref = &self.swap_file;
            let planes_ref = &self.planes;
            let mut total_writes = 0u64;
            let mut total_write_blocks = 0u64;
            let mut total_write_bytes = 0u64;
            let mut completed_layers: Vec<usize> = Vec::with_capacity(qsa_end - qsa_start);

            let pipe_res: Result<()> = std::thread::scope(|scope| {
                let writer_handle = scope.spawn(move || -> Result<()> {
                    let mut swap_scratch = AlignedSwapBuf::new();
                    while let Ok((q, b, byte_len, file_off, buf)) = rx_work.recv() {
                        swap_file_ref
                            .write_all_at_with_buf(file_off, &buf[..byte_len], &mut swap_scratch)
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvPool::flush_layer_prefill_group: pwrite failed (layer={q}, block={b}, bytes={byte_len}): {e}"
                                ))
                            })?;
                        let _ = tx_free.send(buf);
                    }
                    Ok(())
                });

                let prod_res: Result<()> = (|| {
                    for q in qsa_start..qsa_end {
                        check_prefill_cancelled(cancelled)?;
                        let mut local_cursor = 0usize;
                        for &(run_global_start, _, run_blocks) in &block_runs {
                            let mut done = 0usize;
                            while done < run_blocks {
                                check_prefill_cancelled(cancelled)?;
                                let count = (run_blocks - done).min(flush_chunk_blocks);
                                let byte_len = count * rec_bytes;
                                let local_base = local_cursor + done;
                                let global_base = run_global_start as usize + done;
                                let mut pack_buf = rx_free.recv().map_err(|_| {
                                    Error::from_reason(
                                        "SsdKvPool::flush_layer_prefill_group: writer thread exited early",
                                    )
                                })?;
                                slot_ids.clear();
                                slot_ids.extend((local_base..local_base + count).map(|s| s as u32));
                                // SAFETY: GPU streams were synchronized above, `&mut self`
                                // guarantees exclusive CPU access, and `local_base + count <= prompt_blocks <= window_slots`.
                                unsafe {
                                    planes_ref.read_kv_slots_batch_no_compute_sync(
                                        q,
                                        &slot_ids,
                                        &mut pack_buf[..byte_len],
                                    )
                                }
                                .map_err(Error::from_reason)?;
                                let file_off = swap_file_ref.kv_offset(q, global_base as u32);
                                tx_work
                                    .send((q, global_base, byte_len, file_off, pack_buf))
                                    .map_err(|_| {
                                        Error::from_reason(
                                            "SsdKvPool::flush_layer_prefill_group: writer channel closed",
                                        )
                                    })?;
                                total_writes = total_writes.saturating_add(1);
                                total_write_blocks =
                                    total_write_blocks.saturating_add(count as u64);
                                total_write_bytes =
                                    total_write_bytes.saturating_add(byte_len as u64);
                                done += count;
                            }
                            local_cursor += run_blocks;
                        }
                        completed_layers.push(q);
                    }
                    Ok(())
                })();

                drop(tx_work);
                let writer_res = writer_handle.join().map_err(|_| {
                    Error::from_reason(
                        "SsdKvPool::flush_layer_prefill_group: writer thread panicked",
                    )
                })?;
                writer_res?;
                prod_res
            });

            self.stats.ssd_writes = self.stats.ssd_writes.saturating_add(total_writes);
            self.stats.ssd_write_blocks = self
                .stats
                .ssd_write_blocks
                .saturating_add(total_write_blocks);
            self.stats.ssd_write_bytes =
                self.stats.ssd_write_bytes.saturating_add(total_write_bytes);
            pipe_res?;
            for q in completed_layers {
                for &(run_global_start, _, run_blocks) in &block_runs {
                    let lo = run_global_start as usize;
                    self.layers[q].on_disk[lo..lo + run_blocks].fill(1);
                }
            }

            // Clear the trailing slot AFTER every layer in the group has flushed
            // successfully so a mid-group cancellation/error never leaves an
            // earlier layer's trailing window slot zeroed.
            for q in qsa_start..qsa_end {
                // SAFETY: GPU streams were synchronized above and `&mut self` holds exclusive access.
                unsafe {
                    self.planes.write_kv_slots_batch_no_compute_sync(
                        q,
                        &[(prompt_blocks - 1) as u32],
                        &zero_rec,
                    )
                }
                .map_err(Error::from_reason)?;
            }
        }
        if let Some(LayerPrefillPhase::Active(ref mut lp)) = self.layer_prefill {
            lp.flushed_layers[qsa_start..qsa_end].fill(true);
        }
        Ok(())
    }

    /// Exit layer-grouped prefill mode (reallocating normal per-layer `hot_slots`
    /// Metal buffers) and sequentially preload a warm working set (sink blocks
    /// and most recent tail blocks of the active prefill sequence, leaving
    /// headroom free slots for Turn 1 writes and marking any partial frontier
    /// block `dirty = 1`) from `self.swap_file`, while preserving any parked
    /// sibling sequences cleanly on SSD.
    pub fn exit_layer_prefill_and_warm(
        &mut self,
        prompt_blocks: usize,
        cancelled: Option<&AtomicBool>,
    ) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::exit_layer_prefill_and_warm")?;
        check_prefill_cancelled(cancelled)?;
        let (target_seq_id, expected_blocks) = match self.layer_prefill {
            Some(LayerPrefillPhase::Active(ref lp)) => (lp.seq_id, lp.window_slots as usize),
            _ => {
                return Err(Error::from_reason(
                    "SsdKvPool::exit_layer_prefill_and_warm: not in layer prefill mode".to_string(),
                ));
            }
        };
        if prompt_blocks != expected_blocks {
            return Err(Error::from_reason(format!(
                "SsdKvPool::exit_layer_prefill_and_warm: prompt_blocks {prompt_blocks} != active layer prefill window_slots {expected_blocks}"
            )));
        }
        let recorded_len = self.seq_len(target_seq_id).unwrap_or(0);
        if recorded_len > 0 && recorded_len.div_ceil(SSD_KV_PAGE_TOKENS) != expected_blocks {
            return Err(Error::from_reason(format!(
                "SsdKvPool::exit_layer_prefill_and_warm: seq {target_seq_id} recorded tokens ({recorded_len}) expect {} blocks, != window_slots {expected_blocks}",
                recorded_len.div_ceil(SSD_KV_PAGE_TOKENS)
            )));
        }
        if prompt_blocks > self.max_logical_blocks as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::exit_layer_prefill_and_warm: prompt_blocks {prompt_blocks} > max_logical_blocks {}",
                self.max_logical_blocks
            )));
        }
        let target_slot =
            self.seq_slot_for(target_seq_id, "SsdKvPool::exit_layer_prefill_and_warm")?;
        let virtual_slabs = self.seqs[target_slot as usize]
            .as_ref()
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "SsdKvPool::exit_layer_prefill_and_warm: missing seq slot for {target_seq_id}"
                ))
            })?
            .virtual_slabs
            .clone();
        let block_runs = contiguous_slab_block_runs(&virtual_slabs, &virtual_slabs, prompt_blocks)?;

        // Validate every layer flushed all of `target_seq_id`'s global blocks
        // to `self.swap_file` BEFORE dropping the prefill window so a reused
        // swap file can never publish stale blocks from an earlier sequence.
        for (layer, state) in self.layers.iter().enumerate() {
            for &(start_gb, _, run_blocks) in &block_runs {
                let lo = start_gb as usize;
                if state.on_disk[lo..lo + run_blocks].contains(&0) {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::exit_layer_prefill_and_warm: layer {layer} has unflushed blocks in 0..{prompt_blocks}"
                    )));
                }
            }
        }

        // Release all MLX views of the prefill window BEFORE reallocating planes
        // while keeping `index_array` views intact (index buffers are preserved).
        self.invalidate_inflight_prefetches();
        self.sync_all_layers_gpu(false, "qwen4::ssd_kv::exit_layer_prefill")?;
        check_prefill_cancelled(cancelled)?;

        let planes_mut = Arc::get_mut(&mut self.planes).ok_or_else(|| {
            Error::from_reason(
                "SsdKvPool::exit_layer_prefill_and_warm: planes still referenced externally"
                    .to_string(),
            )
        })?;
        // Transition out of `Active(...)` BEFORE `exit_layer_prefill()` drops
        // `prefill_window` so an allocation failure never leaves window ops
        // thinking the dropped prefill window is still active.
        self.layer_prefill = Some(LayerPrefillPhase::WarmIncomplete(target_seq_id));
        let exit_res = planes_mut.exit_layer_prefill().map_err(Error::from_reason);
        self.sync_live_allocated_bytes();
        exit_res?;

        if let Some(seq) = self.seqs[target_slot as usize].as_mut() {
            seq.materialized_blocks = seq.materialized_blocks.max(prompt_blocks);
            for bits in &mut seq.resident_bits {
                bits.fill(0);
            }
        }

        let hot = self.hot_slots as usize;
        let headroom = self.pre_evict_headroom();
        let budget = (hot.saturating_sub(headroom)).min(prompt_blocks);
        let sink_end = if budget == 0 {
            0
        } else {
            128.min(budget / 4)
                .min(budget.saturating_sub(1))
                .min(prompt_blocks)
        };
        let rem = budget.saturating_sub(sink_end);
        let tail_start = prompt_blocks.saturating_sub(rem).max(sink_end);
        let is_partial_frontier =
            recorded_len > 0 && !recorded_len.is_multiple_of(SSD_KV_PAGE_TOKENS);
        let frontier_block = prompt_blocks.saturating_sub(1);

        let num_layers = self.layers.len();
        let hot_u32 = self.hot_slots;

        #[cfg(target_os = "macos")]
        {
            const WARM_CHUNK_BLOCKS: usize = MAX_WRITE_BATCH_BLOCKS;
            let mut scratch = AlignedSwapBuf::new();

            for layer in 0..num_layers {
                check_prefill_cancelled(cancelled)?;
                self.layers[layer].clear_hot_slots_preserving_disk(hot_u32);

                let ranges = [(0usize, sink_end), (tail_start, prompt_blocks)];
                let mut warm_loaded = 0usize;
                for (r_start, r_end) in ranges {
                    let mut local_b = r_start;
                    while local_b < r_end {
                        check_prefill_cancelled(cancelled)?;
                        let slab_idx = local_b / SSD_KV_SLAB_BLOCKS;
                        let sub = local_b % SSD_KV_SLAB_BLOCKS;
                        let start_gb =
                            (virtual_slabs[slab_idx] as usize) * SSD_KV_SLAB_BLOCKS + sub;
                        let mut count = (r_end - local_b)
                            .min(SSD_KV_SLAB_BLOCKS - sub)
                            .min(WARM_CHUNK_BLOCKS);
                        let mut cur_slab_idx = slab_idx;
                        while local_b + count < r_end && count < WARM_CHUNK_BLOCKS {
                            let next_slab_idx = cur_slab_idx + 1;
                            if virtual_slabs.get(next_slab_idx).copied()
                                == virtual_slabs[cur_slab_idx].checked_add(1)
                            {
                                let add = (r_end - (local_b + count))
                                    .min(SSD_KV_SLAB_BLOCKS)
                                    .min(WARM_CHUNK_BLOCKS - count);
                                count += add;
                                cur_slab_idx = next_slab_idx;
                            } else {
                                break;
                            }
                        }

                        let byte_len = count * SSD_KV_DISK_RECORD_BYTES;
                        let file_off = self.swap_file.kv_offset(layer, start_gb as u32);
                        let t_warm = Instant::now();
                        let slice = self
                            .swap_file
                            .read_exact_at_aligned(file_off, byte_len, &mut scratch)
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvPool::exit_layer_prefill_and_warm: pread failed (layer={layer}, seq={target_seq_id}, global_block={start_gb}, count={count}): {e}"
                                ))
                            })?;
                        let elapsed_us = t_warm.elapsed().as_micros() as u64;
                        self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(1);
                        self.stats.ssd_read_blocks =
                            self.stats.ssd_read_blocks.saturating_add(count as u64);
                        self.stats.ssd_read_bytes =
                            self.stats.ssd_read_bytes.saturating_add(byte_len as u64);
                        self.stats.ssd_read_micros =
                            self.stats.ssd_read_micros.saturating_add(elapsed_us);
                        self.stats.prefill_warm_read_blocks = self
                            .stats
                            .prefill_warm_read_blocks
                            .saturating_add(count as u64);
                        for i in 0..count {
                            let lb = local_b + i;
                            let gb = start_gb + i;
                            let Some(slot) = self.layers[layer].free_slots.pop() else {
                                break;
                            };
                            let off = i * SSD_KV_DISK_RECORD_BYTES;
                            let rec: &[u8; SSD_KV_DISK_RECORD_BYTES] = slice
                                [off..off + SSD_KV_DISK_RECORD_BYTES]
                                .try_into()
                                .map_err(|_| {
                                    Error::from_reason(
                                        "SsdKvPool::exit_layer_prefill_and_warm: record length mismatch",
                                    )
                                })?;
                            let scales = self.layers[layer].scales_for_block(gb);
                            // SAFETY: Planes were freshly reallocated and GPU was synchronized
                            // above; `&mut self` guarantees exclusive CPU access.
                            unsafe {
                                self.planes
                                    .write_kv_slot_from_disk(layer, slot, rec, &scales)
                            }
                            .map_err(Error::from_reason)?;
                            let s = slot as usize;
                            let state = &mut self.layers[layer];
                            debug_assert_eq!(state.slot_to_global[s], -1);
                            state.global_to_slot[gb] = slot as i32;
                            state.slot_to_global[s] = gb as i32;
                            state.occupied_count += 1;
                            state.dirty[s] = u8::from(is_partial_frontier && lb == frontier_block);
                            state.referenced[s] = 1;
                            state.pinned[s] = 0;
                            state.lru_touch(slot);
                            if let Some(seq) = self.seqs[target_slot as usize].as_mut() {
                                seq.set_resident_bit(layer, lb);
                            }
                            warm_loaded += 1;
                        }
                        local_b += count;
                    }
                }
                let spilled = prompt_blocks.saturating_sub(warm_loaded);
                if let Some(seq) = self.seqs[target_slot as usize].as_mut() {
                    seq.evicted_any[layer] = spilled > 0;
                }
                self.layers[layer].evicted_any =
                    self.seqs.iter().flatten().any(|s| s.evicted_any[layer]);
                self.stats.evictions = self.stats.evictions.saturating_add(spilled as u64);
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            // Dispatch all `num_layers` sink + tail cold warmup ranges in parallel
            // via `ReadPool`, uploading each layer's KV slots + initial full `bt`
            // and `res_bits` planes via `upload_layer_to_planes_with_meta` as each
            // layer completes on NVMe.
            let rec_bytes = disk_record_bytes(self.format);
            let ranges = [(0usize, sink_end), (tail_start, prompt_blocks)];
            // Bound peak host staging during parallel warmup to <= 64 MiB so
            // large BF16 hot caches (e.g. 12L x 16K slots = 1.5 GiB) never
            // spike host RAM while device KV planes are already resident.
            const MAX_WARMUP_WAVE_BYTES: usize = 64 * 1024 * 1024;
            const MAX_WARMUP_RUN_BYTES: usize = 16 * 1024 * 1024;
            let run_chunk_blocks = (MAX_WARMUP_RUN_BYTES / rec_bytes).max(1);
            let max_wave_blocks = (MAX_WARMUP_WAVE_BYTES / rec_bytes).max(run_chunk_blocks);

            struct WarmChunk {
                layer: usize,
                start_local_block: usize,
                start_global_block: usize,
                slots: Vec<u32>,
            }
            let mut pending_chunks: Vec<WarmChunk> = Vec::new();
            let mut layer_total_chunks = vec![0usize; num_layers];

            for layer in 0..num_layers {
                self.layers[layer].clear_hot_slots_preserving_disk(hot_u32);
                let state = &mut self.layers[layer];

                for (r_start, r_end) in ranges {
                    let mut local_b = r_start;
                    while local_b < r_end {
                        let slab_idx = local_b / SSD_KV_SLAB_BLOCKS;
                        let sub = local_b % SSD_KV_SLAB_BLOCKS;
                        let start_gb =
                            (virtual_slabs[slab_idx] as usize) * SSD_KV_SLAB_BLOCKS + sub;
                        let mut count = (r_end - local_b)
                            .min(SSD_KV_SLAB_BLOCKS - sub)
                            .min(run_chunk_blocks);
                        let mut cur_slab_idx = slab_idx;
                        while local_b + count < r_end && count < run_chunk_blocks {
                            let next_slab_idx = cur_slab_idx + 1;
                            if virtual_slabs.get(next_slab_idx).copied()
                                == virtual_slabs[cur_slab_idx].checked_add(1)
                            {
                                let add = (r_end - (local_b + count))
                                    .min(SSD_KV_SLAB_BLOCKS)
                                    .min(run_chunk_blocks - count);
                                count += add;
                                cur_slab_idx = next_slab_idx;
                            } else {
                                break;
                            }
                        }
                        let mut slots = Vec::with_capacity(count);
                        for _ in 0..count {
                            let Some(slot) = state.free_slots.pop() else {
                                break;
                            };
                            slots.push(slot);
                        }
                        if slots.is_empty() {
                            break;
                        }
                        let load_count = slots.len();
                        pending_chunks.push(WarmChunk {
                            layer,
                            start_local_block: local_b,
                            start_global_block: start_gb,
                            slots,
                        });
                        layer_total_chunks[layer] += 1;
                        local_b += load_count;
                    }
                }
            }

            let mut layer_done_chunks = vec![0usize; num_layers];
            let mut layer_loaded_blocks = vec![0usize; num_layers];
            let mut cursor = 0usize;

            while cursor < pending_chunks.len() {
                check_prefill_cancelled(cancelled)?;
                let wave_start = cursor;
                let mut wave_blocks = 0usize;
                while cursor < pending_chunks.len() {
                    let n = pending_chunks[cursor].slots.len();
                    if cursor > wave_start && wave_blocks + n > max_wave_blocks {
                        break;
                    }
                    wave_blocks += n;
                    cursor += 1;
                }

                let mut wave_runs: Vec<ReadRun> = Vec::with_capacity(cursor - wave_start);
                let mut wave_layer_counts = vec![0usize; num_layers];
                for chunk in &pending_chunks[wave_start..cursor] {
                    wave_runs.push(ReadRun {
                        layer: chunk.layer,
                        start_block: chunk.start_global_block as u32,
                        slots: chunk.slots.clone(),
                    });
                    wave_layer_counts[chunk.layer] += 1;
                }
                let mut wave_layer_ends = vec![0usize; num_layers];
                let mut acc = 0usize;
                for l in 0..num_layers {
                    acc += wave_layer_counts[l];
                    wave_layer_ends[l] = acc;
                }

                let job = self.readers.start_async_wave(
                    &self.swap_file,
                    &self.planes,
                    wave_runs,
                    wave_layer_ends,
                    wave_layer_counts.clone(),
                );

                let wave_res: Result<()> = (|| {
                    let mut idx = wave_start;
                    for layer in 0..num_layers {
                        let count = wave_layer_counts[layer];
                        if count == 0 {
                            continue;
                        }
                        check_prefill_cancelled(cancelled)?;
                        let elapsed_us = if let Some(ref j) = job {
                            self.readers.wait_for_wave_layer(j, layer)?
                        } else {
                            0
                        };

                        let mut wave_layer_blocks = 0usize;
                        for chunk in &pending_chunks[idx..idx + count] {
                            for (i, &slot) in chunk.slots.iter().enumerate() {
                                let lb = chunk.start_local_block + i;
                                let gb = chunk.start_global_block + i;
                                let s = slot as usize;
                                {
                                    let state = &mut self.layers[layer];
                                    debug_assert_eq!(state.slot_to_global[s], -1);
                                    state.global_to_slot[gb] = slot as i32;
                                    state.slot_to_global[s] = gb as i32;
                                    state.occupied_count += 1;
                                    state.dirty[s] =
                                        u8::from(is_partial_frontier && lb == frontier_block);
                                    state.referenced[s] = 1;
                                    state.pinned[s] = 0;
                                    state.lru_touch(slot);
                                }
                                self.set_resident_bit_for_global(layer, gb);
                                wave_layer_blocks += 1;
                            }
                        }
                        idx += count;
                        layer_done_chunks[layer] += count;
                        layer_loaded_blocks[layer] += wave_layer_blocks;
                        let layer_complete = layer_done_chunks[layer] == layer_total_chunks[layer];

                        {
                            if layer_complete {
                                let spilled =
                                    prompt_blocks.saturating_sub(layer_loaded_blocks[layer]);
                                if let Some(seq) = self.seqs[target_slot as usize].as_mut() {
                                    seq.evicted_any[layer] = spilled > 0;
                                }
                                self.layers[layer].evicted_any =
                                    self.seqs.iter().flatten().any(|s| s.evicted_any[layer]);
                                let state = &mut self.layers[layer];
                                let bt_runs = [(0u32, state.global_to_slot.as_slice())];
                                let res_runs = [(0u32, state.resident_bits.as_slice())];
                                if let Some(ref j) = job {
                                    // SAFETY: `wait_for_wave_layer` observed `layer_remaining[layer] == 0`,
                                    // planes were freshly reallocated after GPU sync, and `&mut self`
                                    // guarantees exclusive main-thread access.
                                    unsafe {
                                        j.upload_layer_to_planes_with_meta(
                                            &self.planes,
                                            layer,
                                            &bt_runs,
                                            &res_runs,
                                        )?;
                                    }
                                }
                                let meta = state
                                    .meta_device
                                    .get_mut()
                                    .unwrap_or_else(|e| e.into_inner());
                                meta.dirty_bt_blocks.clear();
                                meta.meta_full_sync = false;
                            } else if let Some(ref j) = job {
                                // SAFETY: Same invariants; `bt` and `res_bits` publish on final wave.
                                unsafe {
                                    j.upload_layer_to_planes(&self.planes, layer)?;
                                }
                            }
                        }

                        let byte_len = (wave_layer_blocks as u64).saturating_mul(rec_bytes as u64);
                        self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(count as u64);
                        self.stats.ssd_read_blocks = self
                            .stats
                            .ssd_read_blocks
                            .saturating_add(wave_layer_blocks as u64);
                        self.stats.ssd_read_bytes =
                            self.stats.ssd_read_bytes.saturating_add(byte_len);
                        self.stats.ssd_read_micros =
                            self.stats.ssd_read_micros.saturating_add(elapsed_us);
                        self.stats.prefill_warm_read_blocks = self
                            .stats
                            .prefill_warm_read_blocks
                            .saturating_add(wave_layer_blocks as u64);
                    }
                    Ok(())
                })();

                if let Some(j) = job {
                    let finish_res = self.readers.finish_wave(j, wave_res.is_err());
                    wave_res?;
                    finish_res?;
                } else {
                    wave_res?;
                }
            }

            // Publish empty metadata planes and eviction stats for any layer
            // with 0 warmup chunks (e.g. `prompt_blocks == 0`).
            for layer in 0..num_layers {
                if layer_total_chunks[layer] == 0 {
                    if let Some(seq) = self.seqs[target_slot as usize].as_mut() {
                        seq.evicted_any[layer] = prompt_blocks > 0;
                    }
                    self.layers[layer].evicted_any =
                        self.seqs.iter().flatten().any(|s| s.evicted_any[layer]);
                    let state = &mut self.layers[layer];
                    let bt_runs = [(0u32, state.global_to_slot.as_slice())];
                    let res_runs = [(0u32, state.resident_bits.as_slice())];
                    // SAFETY: Planes were freshly reallocated after GPU sync.
                    unsafe {
                        self.planes.write_kv_slots_and_patch_meta(
                            layer,
                            &[],
                            &[],
                            &bt_runs,
                            &res_runs,
                            false,
                        )
                    }
                    .map_err(Error::from_reason)?;
                    let meta = state
                        .meta_device
                        .get_mut()
                        .unwrap_or_else(|e| e.into_inner());
                    meta.dirty_bt_blocks.clear();
                    meta.meta_full_sync = false;
                }
                let spilled = prompt_blocks.saturating_sub(layer_loaded_blocks[layer]);
                self.stats.evictions = self.stats.evictions.saturating_add(spilled as u64);
            }
        }

        self.layer_prefill = None;
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(flag) = cancelled
            && CANCEL_AFTER_LAYER_PREFILL_WARM_EXIT_ONCE.with(|c| c.replace(false))
        {
            flag.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Cleanly abort an active or incomplete layer-grouped prefill phase on
    /// error or cancellation, restoring normal per-layer Metal buffers.
    ///
    /// When no layer-prefill phase is active (`self.layer_prefill.is_none()`),
    /// this is a clean no-op that preserves all existing sequences. Callers
    /// cleaning up a specific sequence (including late cancellation after
    /// [`Self::exit_layer_prefill_and_warm`] already restored normal KV planes)
    /// should use [`Self::abort_layer_prefill_for_seq`].
    pub fn abort_layer_prefill(&mut self) -> Result<()> {
        let Some(target_seq_id) = (match self.layer_prefill {
            Some(LayerPrefillPhase::Active(ref lp)) => Some(lp.seq_id),
            Some(LayerPrefillPhase::WarmIncomplete(id)) => Some(id),
            None => None,
        }) else {
            return Ok(());
        };
        self.abort_layer_prefill_phase(target_seq_id)
    }

    /// Cleanly abort layer-grouped prefill for `seq_id` on error or cancellation.
    ///
    /// - When a layer-prefill phase (`Active` or `WarmIncomplete`) is active,
    ///   restores normal KV planes and preserves parked siblings (or resets the
    ///   pool when no siblings exist).
    /// - When `self.layer_prefill` is already `None` (e.g., late cancellation
    ///   after [`Self::exit_layer_prefill_and_warm`] already restored normal KV
    ///   planes), releases ONLY `seq_id` if parked siblings exist, or resets
    ///   the pool via [`Self::reset`] if no other sequence exists.
    pub fn abort_layer_prefill_for_seq(&mut self, seq_id: u32) -> Result<()> {
        if let Some(target_seq_id) = match self.layer_prefill {
            Some(LayerPrefillPhase::Active(ref lp)) => Some(lp.seq_id),
            Some(LayerPrefillPhase::WarmIncomplete(id)) => Some(id),
            None => None,
        } {
            if target_seq_id != seq_id {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::abort_layer_prefill_for_seq: active layer-prefill owner is seq {target_seq_id}, not {seq_id}"
                )));
            }
            return self.abort_layer_prefill_phase(target_seq_id);
        }
        let has_preserved = self.seqs.iter().flatten().any(|s| s.seq_id != seq_id)
            || self.cached_unpinned_slab_count() > 0
            || self.sealed_slab_count > 0;
        if has_preserved {
            self.release_seq(seq_id)
        } else {
            self.reset()
        }
    }

    fn abort_layer_prefill_phase(&mut self, target_seq_id: u32) -> Result<()> {
        let has_siblings = self
            .seqs
            .iter()
            .flatten()
            .any(|s| s.seq_id != target_seq_id);
        let has_preserved =
            has_siblings || self.cached_unpinned_slab_count() > 0 || self.sealed_slab_count > 0;

        self.invalidate_inflight_prefetches();
        let t_sync = Instant::now();
        let streams = collect_recorded_streams(&self.layers);
        if let Err(sync_err) = self.synchronize_recorded_and_gpu_streams_checked(
            &streams,
            "qwen4::ssd_kv::abort_layer_prefill",
        ) {
            // GPU drain failed: gate the pool without releasing, reallocating,
            // or zeroing any Metal planes and leave `gpu_busy` intact so
            // in-flight GPU work cannot race with CPU teardown.
            self.layer_prefill = Some(LayerPrefillPhase::WarmIncomplete(target_seq_id));
            return Err(sync_err);
        }
        self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
        self.stats.gpu_sync_micros = self
            .stats
            .gpu_sync_micros
            .saturating_add(t_sync.elapsed().as_micros() as u64);
        self.discard_pending_gpu_writes();
        let _ = self.writer.drain();
        for state in &mut self.layers {
            state.current_kv_views = None;
            state.pending_writers.clear();
            state.submitted_writers.clear();
            state.pending_readers.clear();
            state.index_array = None;
            state.index_dirty = false;
            state.sync_forced = false;
            state.gpu_busy = false;
            state.submitted_stream = None;
            state.extra_streams.clear();
            state.shared_bt.clear_gpu_read_in_flight();
            state.mark_meta_full_sync(true);
        }

        let restore_res = if let Some(planes_mut) = Arc::get_mut(&mut self.planes) {
            match planes_mut.exit_layer_prefill() {
                Ok(()) => {
                    if !has_preserved {
                        // SAFETY: Checked GPU sync succeeded above, all `MxArray` views
                        // were dropped, no siblings or cached prefix slabs exist, and
                        // `&mut self` guarantees exclusive CPU access.
                        if let Err(err) = unsafe { planes_mut.zero_all() } {
                            let msg = format!(
                                "SsdKvPool::abort_layer_prefill: failed to clear KV planes: {err}"
                            );
                            self.planes_corrupted = true;
                            self.writer.mark_unusable(msg.clone());
                            Err(Error::from_reason(msg))
                        } else {
                            Ok(())
                        }
                    } else {
                        Ok(())
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        "SsdKvPool::abort_layer_prefill: failed to restore normal KV planes: {err}"
                    );
                    if !has_preserved {
                        // SAFETY: Checked GPU sync succeeded above, all `MxArray` views
                        // were dropped, no siblings or cached prefix slabs exist, and
                        // `&mut self` guarantees exclusive CPU access; `zero_all` safely
                        // zeroes remaining index buffers when `kv` is `None`.
                        if let Err(zerr) = unsafe { planes_mut.zero_all() } {
                            self.planes_corrupted = true;
                            self.writer.mark_unusable(format!(
                                "SsdKvPool::abort_layer_prefill: failed to clear remaining planes: {zerr}"
                            ));
                        }
                    }
                    Err(Error::from_reason(format!(
                        "SsdKvPool::abort_layer_prefill: failed to restore normal KV planes: {err}"
                    )))
                }
            }
        } else {
            tracing::warn!(
                "SsdKvPool::abort_layer_prefill: planes still referenced externally; normal KV planes not restored"
            );
            Err(Error::from_reason(
                "SsdKvPool::abort_layer_prefill: planes still referenced externally; normal KV planes not restored"
                    .to_string(),
            ))
        };

        if restore_res.is_ok() && self.planes.has_all_normal_kv_planes() {
            self.layer_prefill = None;
        } else {
            self.layer_prefill = Some(LayerPrefillPhase::WarmIncomplete(target_seq_id));
        }
        let hot = self.hot_slots;
        if !has_preserved {
            self.reset_all_seq_state();
            self.layer_residency_price.fill(0.0);
            for state in &mut self.layers {
                state.reset(hot);
            }
            self.stats.layer_prices.fill(0.0);
        } else {
            // Preserve parked siblings AND unpinned cached prefix slabs (`on_disk`,
            // `scales_sidecar`, `index` planes, `hash_to_slabs`, `cached_lru`);
            // release ONLY `target_seq_id` and reset hot-slot maps cleanly.
            if let Some(seq_slot) = self.seq_id_to_slot.remove(&target_seq_id) {
                let slabs = self.seqs[seq_slot as usize]
                    .take()
                    .map(|s| s.virtual_slabs)
                    .unwrap_or_default();
                self.free_seq_slots.push(seq_slot);
                let mut sealed_slabs: Vec<u32> = Vec::new();
                let mut unsealed_slabs: Vec<u32> = Vec::new();
                for &gslab in &slabs {
                    let gi = gslab as usize;
                    if self.slab_hash[gi].is_some() || self.slab_refcount[gi] > 1 {
                        sealed_slabs.push(gslab);
                    } else {
                        unsealed_slabs.push(gslab);
                    }
                }
                let ranges = slabs_to_global_ranges(&unsealed_slabs);
                for state in &mut self.layers {
                    state.shared_bt.invalidate_if_seq_cached(target_seq_id);
                    for &(lo, hi) in &ranges {
                        let lo_u = lo as usize;
                        let hi_u = hi as usize;
                        state.on_disk[lo_u..hi_u].fill(0);
                        for gb in lo_u..hi_u {
                            state.clear_scales_for_block(gb);
                        }
                    }
                }
                for &gslab in &unsealed_slabs {
                    let gi = gslab as usize;
                    self.slab_seq_mask[gi] = 0;
                    self.slab_local_idx[gi] = 0;
                    self.slab_refcount[gi] = 0;
                    self.bump_slab_gen(gslab);
                }
                if !unsealed_slabs.is_empty() {
                    self.slab_alloc.free_all(&unsealed_slabs);
                }
                for &gslab in &sealed_slabs {
                    let gi = gslab as usize;
                    self.slab_seq_mask[gi] &= !(1u64 << seq_slot);
                    self.slab_refcount[gi] = self.slab_refcount[gi].saturating_sub(1);
                    if self.slab_refcount[gi] == 0 {
                        if self.slab_hash[gi].is_some() {
                            self.push_cached_lru(gslab);
                        } else {
                            self.slab_local_idx[gi] = 0;
                            self.bump_slab_gen(gslab);
                            self.slab_alloc.free_all(&[gslab]);
                        }
                    }
                }
            }
            let num_layers = self.layers.len();
            for seq in self.seqs.iter_mut().flatten() {
                let has_blocks = seq.effective_blocks() > 0;
                for layer in 0..num_layers {
                    seq.resident_bits[layer].fill(0);
                    seq.evicted_any[layer] = has_blocks;
                }
            }
            for (layer, state) in self.layers.iter_mut().enumerate() {
                state.clear_hot_slots_preserving_disk(hot);
                state.evicted_any = self.seqs.iter().flatten().any(|s| s.evicted_any[layer]);
            }
        }
        self.sync_live_allocated_bytes();
        if restore_res.is_ok() && !has_preserved {
            self.gpu_fault = None;
            #[cfg(feature = "test-hooks")]
            {
                self.injected_commit_sync_error = None;
                self.injected_stream_sync_error = None;
            }
        }
        restore_res
    }

    /// Launch a single multi-layer priority SSD prefetch wave covering every
    /// `(layer, predicted_blocks)` in `layer_requests` (dispatched in strict
    /// ascending `layer` order so workers finish `q = 0`, then `q = 1`, ...
    /// with ONE condvar wakeup and ONE worker-idle barrier for the whole wave).
    ///
    /// While each layer is quiescent, also tops up `free_slots` to
    /// `self.pre_evict_headroom().max(min_write_headroom)` so subsequent
    /// write preparations (`prepare_write_single` / `prepare_write_blocks`)
    /// avoid redundant pre-write GPU syncs.
    pub fn begin_async_prefetch_wave(
        &mut self,
        base: usize,
        layer_requests: &[(usize, &[u32])],
        total_logical_blocks: usize,
        write_pos_range: Option<(usize, usize)>,
        min_write_headroom: usize,
    ) -> Result<PendingSsdPrefetchWave> {
        self.begin_async_prefetch_wave_with_sync_hint(
            base,
            layer_requests,
            total_logical_blocks,
            write_pos_range,
            min_write_headroom,
            false,
        )
    }

    /// Variant of [`Self::begin_async_prefetch_wave`] that accepts
    /// `already_synced_active_stream`: when `true` and
    /// [`Self::all_layers_writers_and_readers_submitted`] holds (e.g. right
    /// after a batched `sel_next` D2H call synchronized `default_stream(Gpu)`),
    /// skips issuing a redundant second GPU stream synchronization.
    pub fn begin_async_prefetch_wave_with_sync_hint(
        &mut self,
        base: usize,
        layer_requests: &[(usize, &[u32])],
        total_logical_blocks: usize,
        write_pos_range: Option<(usize, usize)>,
        min_write_headroom: usize,
        already_synced_active_stream: bool,
    ) -> Result<PendingSsdPrefetchWave> {
        self.check_gpu_fault("SsdKvPool::begin_async_prefetch_wave")?;
        if self.layer_prefill.is_some() {
            return Err(Error::from_reason(
                "SsdKvPool::begin_async_prefetch_wave: cannot prefetch during layer prefill"
                    .to_string(),
            ));
        }
        self.ensure_normal_kv_planes("SsdKvPool::begin_async_prefetch_wave")?;
        if self.active_prefetch.is_some() || self.layers.iter().any(|l| l.reserved_count > 0) {
            return Err(Error::from_reason(
                "SsdKvPool::begin_async_prefetch_wave: another prefetch is already active; finish or abort it first"
                    .to_string(),
            ));
        }
        if total_logical_blocks > self.max_logical_blocks as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::begin_async_prefetch_wave: total_logical_blocks {total_logical_blocks} > max_logical_blocks {}",
                self.max_logical_blocks
            )));
        }

        let (w_start, w_end, partial_write_start) = if let Some((w_base, rows)) = write_pos_range {
            let end_tok = w_base.checked_add(rows).ok_or_else(|| {
                Error::from_reason(
                    "SsdKvPool::begin_async_prefetch_wave: write_pos_range overflow".to_string(),
                )
            })?;
            if end_tok > self.max_tokens as usize {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::begin_async_prefetch_wave: write end {end_tok} > max_tokens {}",
                    self.max_tokens
                )));
            }
            if rows == 0 {
                (0usize, 0usize, false)
            } else {
                (
                    w_base / SSD_KV_PAGE_TOKENS,
                    end_tok.div_ceil(SSD_KV_PAGE_TOKENS),
                    !w_base.is_multiple_of(SSD_KV_PAGE_TOKENS),
                )
            }
        } else {
            (0usize, 0usize, false)
        };

        let num_layers = self.layers.len();
        let mut seen_layer = vec![false; num_layers];
        for &(layer, _) in layer_requests {
            self.validate_layer(layer, "SsdKvPool::begin_async_prefetch_wave")?;
            if seen_layer[layer] {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::begin_async_prefetch_wave: duplicate layer {layer}"
                )));
            }
            seen_layer[layer] = true;
        }

        let mut order: Vec<usize> = (0..layer_requests.len()).collect();
        order.sort_unstable_by_key(|&idx| layer_requests[idx].0);

        // Ensure primary seq has slabs covering `total_logical_blocks.max(w_end)`.
        let max_needed = total_logical_blocks.max(w_end);
        let primary_slot = self.ensure_primary_seq_slot("SsdKvPool::begin_async_prefetch_wave")?;
        if max_needed > 0 {
            self.ensure_seq_slabs_for_blocks(
                primary_slot,
                max_needed,
                "SsdKvPool::begin_async_prefetch_wave",
            )?;
        }

        let mut layer_inputs: Vec<(usize, Vec<u32>, Vec<(u32, bool)>)> =
            Vec::with_capacity(order.len());
        {
            let seq = self.seqs[primary_slot as usize].as_ref().ok_or_else(|| {
                Error::from_reason("SsdKvPool::begin_async_prefetch_wave: primary seq missing")
            })?;
            for req_idx in order {
                let (layer, predicted_blocks) = layer_requests[req_idx];
                let mut pred_globals = Vec::with_capacity(predicted_blocks.len());
                for &b in predicted_blocks {
                    if (b as usize) < total_logical_blocks
                        && let Some(gb) = seq.local_to_global(b as usize)
                    {
                        pred_globals.push(gb);
                    }
                }
                let mut write_globals = Vec::with_capacity(w_end.saturating_sub(w_start));
                for b in w_start..w_end {
                    if let Some(gb) = seq.local_to_global(b) {
                        write_globals.push((gb, partial_write_start && b == w_start));
                    }
                }
                layer_inputs.push((layer, pred_globals, write_globals));
            }
        }

        let batch_rows = write_pos_range.map_or(1, |(_, rows)| rows.max(1));
        self.launch_async_prefetch_wave_global(
            base,
            &layer_inputs,
            min_write_headroom,
            batch_rows,
            already_synced_active_stream,
            "SsdKvPool::begin_async_prefetch_wave",
        )
    }

    /// Shared global-block prefetch wave launcher backing both single-sequence
    /// [`Self::begin_async_prefetch_wave`] and multi-lane
    /// [`Self::begin_async_prefetch_wave_multi`].
    fn launch_async_prefetch_wave_global(
        &mut self,
        base: usize,
        layer_inputs: &[(usize, Vec<u32>, Vec<(u32, bool)>)],
        min_write_headroom: usize,
        batch_rows: usize,
        already_synced_active_stream: bool,
        ctx: &str,
    ) -> Result<PendingSsdPrefetchWave> {
        for (_, _, write_globals) in layer_inputs {
            for &(gb, _) in write_globals {
                if (gb as usize) < self.virtual_capacity_blocks as usize {
                    self.ensure_slab_mutable((gb as usize) / SSD_KV_SLAB_BLOCKS, ctx)?;
                }
            }
        }
        let num_layers = self.layers.len();
        let mut wave_layers: Vec<Option<PendingWaveLayer>> =
            (0..num_layers).map(|_| None).collect();
        let mut all_runs: Vec<ReadRun> = Vec::new();
        let mut layer_counts: Vec<usize> = vec![0; num_layers];
        let mut layer_step_misses: Vec<(usize, usize)> = Vec::with_capacity(layer_inputs.len());
        let target_free = self.pre_evict_headroom().max(min_write_headroom);
        let rec_bytes = disk_record_bytes(self.format);
        let mut rec_buf = vec![0u8; rec_bytes];

        let pre_synced =
            already_synced_active_stream && self.all_layers_writers_and_readers_submitted();
        if pre_synced {
            for state in &mut self.layers {
                state.pending_writers.clear();
                state.submitted_writers.clear();
                state.pending_readers.clear();
                state.current_kv_views = None;
                state.index_dirty = false;
                state.sync_forced = false;
                state.gpu_busy = false;
                state.submitted_stream = None;
                state.extra_streams.clear();
                state.shared_bt.clear_gpu_read_in_flight();
            }
        }

        let build_res = (|| -> Result<()> {
            let mut synced_gpu = pre_synced;
            let mut synced_active = pre_synced;
            for (layer_ref, pred_globals, write_globals) in layer_inputs {
                let layer = *layer_ref;

                self.stamp_counter = self.stamp_counter.wrapping_add(1);
                if self.stamp_counter == 0 {
                    self.seen_stamp.fill(0);
                    self.stamp_counter = 1;
                }
                let pred_stamp = self.stamp_counter;

                let mut unique_predicted: Vec<u32> =
                    Vec::with_capacity(pred_globals.len().min(self.hot_slots as usize));
                for &gb in pred_globals {
                    let gbi = gb as usize;
                    if gbi < self.virtual_capacity_blocks as usize
                        && self.seen_stamp[gbi] != pred_stamp
                    {
                        self.seen_stamp[gbi] = pred_stamp;
                        unique_predicted.push(gb);
                    }
                }

                // Stamp write blocks into a deduplicated set (remembering which
                // write blocks were also predicted vs non-predicted write-only).
                self.stamp_counter = self.stamp_counter.wrapping_add(1);
                if self.stamp_counter == 0 {
                    self.seen_stamp.fill(0);
                    self.stamp_counter = 1;
                    for &gb in &unique_predicted {
                        self.seen_stamp[gb as usize] = 1;
                    }
                    self.stamp_counter = 2;
                }
                let write_stamp = self.stamp_counter;
                let effective_pred_stamp = write_stamp - 1;

                let mut unique_write_only: Vec<(u32, bool)> = Vec::new();
                let mut predicted_in_write: HashMap<u32, bool> = HashMap::new();
                for &(gb, partial) in write_globals {
                    let gbi = gb as usize;
                    if gbi >= self.virtual_capacity_blocks as usize {
                        continue;
                    }
                    let prev = self.seen_stamp[gbi];
                    if prev == effective_pred_stamp {
                        self.seen_stamp[gbi] = write_stamp;
                        predicted_in_write.insert(gb, partial);
                    } else if prev == write_stamp {
                        if partial {
                            if let Some(flag) = predicted_in_write.get_mut(&gb) {
                                *flag = true;
                            } else if let Some(entry) =
                                unique_write_only.iter_mut().find(|(b, _)| *b == gb)
                            {
                                entry.1 = true;
                            }
                        }
                    } else {
                        self.seen_stamp[gbi] = write_stamp;
                        unique_write_only.push((gb, partial));
                    }
                }

                let unique_count = unique_predicted.len() + unique_write_only.len();
                if unique_count > self.hot_slots as usize {
                    return Err(Error::from_reason(format!(
                        "{ctx}: layer {layer}: {unique_count} unique blocks exceed hot_slots {}",
                        self.hot_slots
                    )));
                }

                self.unpin_layer(layer);

                let mut cold_predicted: Vec<u32> = Vec::new();
                // `(global_block, needs_disk_read, is_predicted)`
                let mut cold_writes: Vec<(u32, bool, bool)> = Vec::new();
                let mut layer_miss_count = 0usize;
                {
                    let state = &mut self.layers[layer];
                    for &gb in &unique_predicted {
                        let gbi = gb as usize;
                        let in_write_range = predicted_in_write.contains_key(&gb);
                        let slot = state.global_to_slot[gbi];
                        if slot >= 0 {
                            let s = slot as usize;
                            state.set_pin_one(slot as u32);
                            state.referenced[s] = 1;
                            if in_write_range {
                                state.dirty[s] = 1;
                            }
                            state.lru_touch(slot as u32);
                            self.stats.hot_hits = self.stats.hot_hits.saturating_add(1);
                            if layer < self.stats.layer_hits.len() {
                                self.stats.layer_hits[layer] =
                                    self.stats.layer_hits[layer].saturating_add(1);
                            }
                        } else {
                            layer_miss_count += 1;
                            if layer < self.stats.layer_misses.len() {
                                self.stats.layer_misses[layer] =
                                    self.stats.layer_misses[layer].saturating_add(1);
                            }
                            if in_write_range {
                                cold_writes.push((gb, state.on_disk[gbi] != 0, true));
                            } else {
                                if state.on_disk[gbi] == 0 {
                                    return Err(Error::from_reason(format!(
                                        "{ctx}: layer {layer} global block {gb} is neither hot nor on disk"
                                    )));
                                }
                                cold_predicted.push(gb);
                            }
                        }
                    }
                    for &(gb, partial) in &unique_write_only {
                        let gbi = gb as usize;
                        let slot = state.global_to_slot[gbi];
                        if slot >= 0 {
                            let s = slot as usize;
                            state.dirty[s] = 1;
                            state.set_pin_one(slot as u32);
                            state.referenced[s] = 1;
                            state.lru_touch(slot as u32);
                        } else {
                            let needs_read = partial && state.on_disk[gbi] != 0;
                            cold_writes.push((gb, needs_read, false));
                        }
                    }
                }
                layer_step_misses.push((layer, layer_miss_count));

                let total_missing = cold_predicted.len() + cold_writes.len();
                let free_now = self.layers[layer].free_slots.len();
                let needs_eviction = total_missing > free_now;
                let needs_cpu_plane_write = !cold_predicted.is_empty()
                    || cold_writes.iter().any(|&(_, needs_read, _)| needs_read);
                let low_water = if target_free == 0 {
                    0
                } else {
                    (target_free / 4).clamp(1, 16).max(min_write_headroom)
                };
                let post_missing_free = free_now.saturating_sub(total_missing);
                let needs_headroom_evict = post_missing_free < low_water;
                let needs_meta_upload = cfg!(not(target_os = "macos")) && !cold_writes.is_empty();

                if (needs_eviction
                    || needs_cpu_plane_write
                    || needs_headroom_evict
                    || needs_meta_upload)
                    && !synced_gpu
                    && self.layer_is_gpu_busy(layer)
                {
                    if !synced_active {
                        let all_quiescent = self.confirm_submitted_gpu_completed_checked(
                            "qwen4::ssd_kv::begin_async_prefetch_wave",
                        )?;
                        synced_active = true;
                        if all_quiescent {
                            synced_gpu = true;
                        }
                    }
                    if self.layer_is_gpu_busy(layer) {
                        self.sync_all_layers_gpu(
                            false,
                            "qwen4::ssd_kv::begin_async_prefetch_wave",
                        )?;
                        synced_gpu = true;
                    }
                }
                if needs_cpu_plane_write {
                    self.layers[layer].current_kv_views = None;
                }

                if total_missing == 0 {
                    if needs_headroom_evict {
                        self.top_up_pre_evict_headroom(layer, target_free);
                    }
                    wave_layers[layer] = Some(PendingWaveLayer {
                        mapped: Vec::new(),
                        write_slots: Vec::new(),
                        num_runs: 0,
                        num_blocks: 0,
                        predicted_disk_misses: 0,
                        committed: false,
                    });
                    continue;
                }

                // Fold missing-slot evictions + headroom refill into ONE single
                // `evict_slots_for_layer` call (eliminates double eviction,
                // double `WriteBatch`, and double victim scans).
                let take_free = free_now.min(total_missing);
                let evicts_for_missing = total_missing - take_free;
                let headroom_extra = if needs_headroom_evict {
                    let avail_unpinned = self.layers[layer]
                        .unpinned_occupied()
                        .saturating_sub(evicts_for_missing);
                    target_free
                        .saturating_sub(post_missing_free)
                        .min(avail_unpinned)
                } else {
                    0
                };
                let evicted =
                    self.evict_slots_for_layer(layer, evicts_for_missing + headroom_extra)?;
                let mut allocated = Vec::with_capacity(total_missing);
                {
                    let state = &mut self.layers[layer];
                    for _ in 0..take_free {
                        if let Some(slot) = state.free_slots.pop() {
                            let s = slot as usize;
                            state.slot_to_global[s] = -1;
                            state.dirty[s] = 0;
                            state.referenced[s] = 0;
                            allocated.push(slot);
                        }
                    }
                    allocated.extend_from_slice(&evicted[..evicts_for_missing]);
                    for &slot in &allocated {
                        state.pinned[slot as usize] = 2;
                    }
                    state.reserved_count = state.reserved_count.saturating_add(allocated.len());
                }
                if headroom_extra > 0 {
                    self.release_unmapped_slots(layer, &evicted[evicts_for_missing..]);
                }

                let mut mapped: Vec<(u32, u32)> = Vec::with_capacity(cold_predicted.len());
                let mut write_slots: Vec<(u32, u32)> = Vec::with_capacity(cold_writes.len());
                // `(global_block, physical_slot, is_predicted)`
                let mut to_load: Vec<(u32, u32, bool)> = Vec::with_capacity(total_missing);

                for (&gb, &slot) in cold_predicted.iter().zip(allocated.iter()) {
                    mapped.push((gb, slot));
                    to_load.push((gb, slot, true));
                }
                for (&(gb, needs_read, is_predicted), &slot) in cold_writes
                    .iter()
                    .zip(allocated[cold_predicted.len()..].iter())
                {
                    write_slots.push((gb, slot));
                    if needs_read {
                        to_load.push((gb, slot, is_predicted));
                    }
                }

                let mut disk_misses: Vec<(u32, u32)> = Vec::new();
                let mut predicted_disk_misses: usize = 0;
                let mut inflight_slots: Vec<u32> = Vec::new();
                let mut inflight_bytes: Vec<u8> = Vec::new();
                for &(gb, slot, is_predicted) in &to_load {
                    match self.writer.lookup_in_flight(layer, gb, &mut rec_buf) {
                        Ok(true) => {
                            if self.format == SsdKvFormat::Int8 {
                                let kv_arr: &[u8; SSD_KV_DISK_RECORD_BYTES] =
                                    match rec_buf.as_slice().try_into() {
                                        Ok(arr) => arr,
                                        Err(_) => {
                                            self.release_unmapped_slots(layer, &allocated);
                                            return Err(Error::from_reason(
                                                "SsdKvPool: in-flight KV buffer length mismatch",
                                            ));
                                        }
                                    };
                                let scales = self.layers[layer].scales_for_block(gb as usize);
                                // SAFETY: `layer`'s own GPU arrays were evaluated above and
                                // `&mut self` guarantees exclusive CPU access before starting
                                // the wave `ReadJob`.
                                if let Err(err) = unsafe {
                                    self.planes
                                        .write_kv_slot_from_disk(layer, slot, kv_arr, &scales)
                                }
                                .map_err(Error::from_reason)
                                {
                                    self.release_unmapped_slots(layer, &allocated);
                                    return Err(err);
                                }
                            } else {
                                inflight_slots.push(slot);
                                inflight_bytes.extend_from_slice(&rec_buf);
                            }
                            self.stats.inflight_hits = self.stats.inflight_hits.saturating_add(1);
                        }
                        Ok(false) => {
                            disk_misses.push((gb, slot));
                            if is_predicted {
                                predicted_disk_misses = predicted_disk_misses.saturating_add(1);
                            }
                        }
                        Err(err) => {
                            self.release_unmapped_slots(layer, &allocated);
                            return Err(err);
                        }
                    }
                }
                if !inflight_slots.is_empty() {
                    // SAFETY: `sync_all_layers_gpu` completed above and `&mut self`
                    // guarantees exclusive CPU access before starting the wave `ReadJob`.
                    if let Err(err) = unsafe {
                        self.planes.write_kv_slots_batch_no_compute_sync(
                            layer,
                            &inflight_slots,
                            &inflight_bytes,
                        )
                    }
                    .map_err(Error::from_reason)
                    {
                        self.release_unmapped_slots(layer, &allocated);
                        return Err(err);
                    }
                }

                let runs_before = all_runs.len();
                let num_blocks = disk_misses.len() as u64;
                if !disk_misses.is_empty() {
                    disk_misses.sort_unstable_by_key(|&(gb, _)| gb);
                    for &(gb, slot) in &disk_misses {
                        #[cfg(target_os = "macos")]
                        let scales = self.layers[layer].scales_for_block(gb as usize);
                        let extend = all_runs.last().is_some_and(|r| {
                            r.layer == layer
                                && r.slots.len() < MAX_COALESCE_BLOCKS
                                && r.start_block.saturating_add(r.slots.len() as u32) == gb
                        });
                        if extend {
                            if let Some(last) = all_runs.last_mut() {
                                last.slots.push(slot);
                                #[cfg(target_os = "macos")]
                                last.scales.push(scales);
                            }
                        } else {
                            all_runs.push(ReadRun {
                                layer,
                                start_block: gb,
                                slots: vec![slot],
                                #[cfg(target_os = "macos")]
                                scales: vec![scales],
                            });
                        }
                    }
                }
                let runs_for_layer = all_runs.len() - runs_before;
                layer_counts[layer] = runs_for_layer;
                wave_layers[layer] = Some(PendingWaveLayer {
                    mapped,
                    write_slots,
                    num_runs: runs_for_layer as u64,
                    num_blocks,
                    predicted_disk_misses,
                    committed: false,
                });
            }
            Ok(())
        })();

        if let Err(err) = build_res {
            self.release_wave_layers(&mut wave_layers);
            return Err(err);
        }

        for (layer, misses) in layer_step_misses {
            self.update_layer_residency_price(layer, misses, batch_rows);
        }

        let mut layer_run_ends = vec![0usize; num_layers];
        let mut acc = 0usize;
        for l in 0..num_layers {
            acc += layer_counts[l];
            layer_run_ends[l] = acc;
        }

        let job = self.readers.start_async_wave(
            &self.swap_file,
            &self.planes,
            all_runs,
            layer_run_ends,
            layer_counts,
        );
        let completion = job.as_ref().map(|j| Arc::clone(&j.completion));
        self.active_wave_job = job;

        self.prefetch_epoch = self.prefetch_epoch.wrapping_add(1);
        let epoch = self.prefetch_epoch;
        self.active_prefetch = Some(epoch);
        Ok(PendingSsdPrefetchWave {
            pool_id: self.pool_id,
            epoch,
            base,
            completion,
            layers: wave_layers,
        })
    }

    /// Wait ONLY for `layer` in `wave`, commit its mapped and write slots into
    /// `logical_to_slot` / `slot_to_logical` / `resident_bits` / LRU state,
    /// record exposed CPU wait in `stats.async_wait_micros` and actual NVMe
    /// wall time in `stats.ssd_read_micros`, and return
    /// `Ok(Some(predicted_disk_misses))` (the cold predicted blocks read from
    /// SSD for `layer`, excluding non-predicted partial write-frontier reads;
    /// `stats.ssd_read_blocks` still records total physical blocks read).
    /// Returns `Ok(None)` if `layer` is not pending in `wave`.
    ///
    /// Does NOT wait on later layers (`> layer`) or for `busy_workers == 0`.
    pub fn finish_async_prefetch_wave_layer(
        &mut self,
        wave: &mut PendingSsdPrefetchWave,
        layer: usize,
    ) -> Result<Option<usize>> {
        self.check_gpu_fault("SsdKvPool::finish_async_prefetch_wave_layer")?;
        if wave.pool_id != self.pool_id {
            return Err(Error::from_reason(
                "SsdKvPool::finish_async_prefetch_wave_layer: prefetch wave handle belongs to a different pool"
                    .to_string(),
            ));
        }
        if self.active_prefetch != Some(wave.epoch) || wave.epoch != self.prefetch_epoch {
            wave.layers.clear();
            wave.completion = None;
            return Err(Error::from_reason(
                "SsdKvPool::finish_async_prefetch_wave_layer: stale prefetch wave handle"
                    .to_string(),
            ));
        }
        self.validate_layer(layer, "SsdKvPool::finish_async_prefetch_wave_layer")?;
        let Some(slot_opt) = wave.layers.get_mut(layer) else {
            return Ok(None);
        };
        let (num_runs, num_blocks) = match slot_opt.as_ref() {
            Some(entry) if !entry.committed => (entry.num_runs, entry.num_blocks),
            _ => return Ok(None),
        };

        #[cfg(target_os = "macos")]
        {
            if num_runs > 0
                && let Some(job) = self.active_wave_job.clone()
            {
                let t_wait = Instant::now();
                let res = self.readers.wait_for_wave_layer(&job, layer);
                let wait_us = t_wait.elapsed().as_micros() as u64;
                let rec_bytes = disk_record_bytes(self.format) as u64;
                match res {
                    Ok(elapsed_us) => {
                        let prev_us = job.wave_recorded_us.fetch_max(elapsed_us, Ordering::AcqRel);
                        let wall_delta_us = elapsed_us.saturating_sub(prev_us);
                        drop(job);
                        self.stats.async_wait_micros =
                            self.stats.async_wait_micros.saturating_add(wait_us);
                        self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(num_runs);
                        self.stats.ssd_read_blocks =
                            self.stats.ssd_read_blocks.saturating_add(num_blocks);
                        self.stats.ssd_read_bytes = self
                            .stats
                            .ssd_read_bytes
                            .saturating_add(num_blocks.saturating_mul(rec_bytes));
                        self.stats.ssd_read_micros =
                            self.stats.ssd_read_micros.saturating_add(wall_delta_us);
                    }
                    Err(err) => {
                        drop(job);
                        // `wait_for_wave_layer` already waited for `layer_remaining[layer] == 0`
                        // so releasing `layer`'s slots here cannot race with any worker.
                        if let Some(failed) = slot_opt.take() {
                            let mut all_slots: Vec<u32> =
                                Vec::with_capacity(failed.mapped.len() + failed.write_slots.len());
                            all_slots.extend(failed.mapped.iter().map(|&(_, s)| s));
                            all_slots.extend(failed.write_slots.iter().map(|&(_, s)| s));
                            self.release_unmapped_slots(layer, &all_slots);
                        }
                        return Err(err);
                    }
                }
            }

            let Some(mut entry) = slot_opt.take() else {
                return Ok(None);
            };
            entry.committed = true;
            let touched_planes = !entry.mapped.is_empty() || !entry.write_slots.is_empty();
            for (gb, slot) in entry.mapped {
                let s = slot as usize;
                let state = &mut self.layers[layer];
                if state.pinned[s] == 2 {
                    state.reserved_count = state.reserved_count.saturating_sub(1);
                    state.pinned[s] = 0;
                }
                debug_assert_eq!(state.slot_to_global[s], -1);
                state.global_to_slot[gb as usize] = slot as i32;
                state.slot_to_global[s] = gb as i32;
                state.occupied_count += 1;
                state.dirty[s] = 0;
                state.referenced[s] = 1;
                state.set_pin_one(slot);
                state.lru_touch(slot);
                self.set_resident_bit_for_global(layer, gb as usize);
                self.record_shared_bt_delta_for_global(layer, gb as usize, slot as i32);
            }
            for (gb, slot) in entry.write_slots {
                let s = slot as usize;
                let state = &mut self.layers[layer];
                if state.pinned[s] == 2 {
                    state.reserved_count = state.reserved_count.saturating_sub(1);
                    state.pinned[s] = 0;
                }
                debug_assert_eq!(state.slot_to_global[s], -1);
                state.global_to_slot[gb as usize] = slot as i32;
                state.slot_to_global[s] = gb as i32;
                state.occupied_count += 1;
                state.dirty[s] = 1;
                state.referenced[s] = 1;
                state.set_pin_one(slot);
                state.lru_touch(slot);
                self.set_resident_bit_for_global(layer, gb as usize);
                self.record_shared_bt_delta_for_global(layer, gb as usize, slot as i32);
            }
            debug_assert_eq!(self.layers[layer].reserved_count, 0);
            if touched_planes {
                self.layers[layer].current_kv_views = None;
            }
            Ok(Some(entry.predicted_disk_misses))
        }

        #[cfg(not(target_os = "macos"))]
        {
            let t_wait = Instant::now();
            let wave_job = if num_runs > 0 {
                self.active_wave_job.clone()
            } else {
                None
            };
            let wall_delta_us = if let Some(ref job) = wave_job {
                match self.readers.wait_for_wave_layer(job, layer) {
                    Ok(elapsed_us) => {
                        let prev_us = job.wave_recorded_us.fetch_max(elapsed_us, Ordering::AcqRel);
                        elapsed_us.saturating_sub(prev_us)
                    }
                    Err(err) => {
                        drop(wave_job);
                        // `wait_for_wave_layer` already waited for `layer_remaining[layer] == 0`
                        // so releasing `layer`'s slots here cannot race with any worker.
                        if let Some(failed) = slot_opt.take() {
                            let mut all_slots: Vec<u32> =
                                Vec::with_capacity(failed.mapped.len() + failed.write_slots.len());
                            all_slots.extend(failed.mapped.iter().map(|&(_, s)| s));
                            all_slots.extend(failed.write_slots.iter().map(|&(_, s)| s));
                            self.release_unmapped_slots(layer, &all_slots);
                        }
                        return Err(err);
                    }
                }
            } else {
                0
            };

            let Some(mut entry) = slot_opt.take() else {
                return Ok(None);
            };
            entry.committed = true;
            let touched_planes = !entry.mapped.is_empty() || !entry.write_slots.is_empty();

            // Commit `mapped` and `write_slots` into host `global_to_slot` /
            // `resident_bits` BEFORE H2D so we can coalesce all KV slots + all
            // `bt` / `res_bits` delta patches (from both `begin_async_prefetch_wave`
            // evictions and this layer's faults/writes) into ONE single
            // `write_kv_slots_and_patch_meta(..., false)` call.
            for &(gb, slot) in &entry.mapped {
                let s = slot as usize;
                {
                    let state = &mut self.layers[layer];
                    if state.pinned[s] == 2 {
                        state.reserved_count = state.reserved_count.saturating_sub(1);
                        state.pinned[s] = 0;
                    }
                    debug_assert_eq!(state.slot_to_global[s], -1);
                    state.global_to_slot[gb as usize] = slot as i32;
                    state.slot_to_global[s] = gb as i32;
                    state.occupied_count += 1;
                    state.dirty[s] = 0;
                    state.referenced[s] = 1;
                    state.set_pin_one(slot);
                    state.lru_touch(slot);
                }
                self.set_resident_bit_for_global(layer, gb as usize);
            }
            for &(gb, slot) in &entry.write_slots {
                let s = slot as usize;
                {
                    let state = &mut self.layers[layer];
                    if state.pinned[s] == 2 {
                        state.reserved_count = state.reserved_count.saturating_sub(1);
                        state.pinned[s] = 0;
                    }
                    debug_assert_eq!(state.slot_to_global[s], -1);
                    state.global_to_slot[gb as usize] = slot as i32;
                    state.slot_to_global[s] = gb as i32;
                    state.occupied_count += 1;
                    state.dirty[s] = 1;
                    state.referenced[s] = 1;
                    state.set_pin_one(slot);
                    state.lru_touch(slot);
                }
                self.set_resident_bit_for_global(layer, gb as usize);
            }

            let upload_res = {
                let state = &mut self.layers[layer];
                let mut meta = state.meta_device.lock().unwrap_or_else(|e| e.into_inner());
                let (bt_runs, res_runs) =
                    collect_meta_patch_runs(&state.global_to_slot, &state.resident_bits, &mut meta);
                let res = if let Some(ref job) = wave_job {
                    // SAFETY: `wait_for_wave_layer` observed `layer_remaining[layer] == 0`,
                    // GPU work for `layer` was synchronized in `begin_async_prefetch_wave`
                    // with disjoint target slots/meta planes, and this runs on the main thread.
                    unsafe {
                        job.upload_layer_to_planes_with_meta(
                            &self.planes,
                            layer,
                            &bt_runs,
                            &res_runs,
                        )
                    }
                } else if !bt_runs.is_empty() || !res_runs.is_empty() {
                    // SAFETY: `begin_async_prefetch_wave` synchronized GPU work for `layer`
                    // before Layer 0 started, and `layer`'s `bt`/`res_bits` planes are
                    // disjoint from earlier layers executing on `gpu_stream`.
                    unsafe {
                        self.planes.write_kv_slots_and_patch_meta(
                            layer,
                            &[],
                            &[],
                            &bt_runs,
                            &res_runs,
                            false,
                        )
                    }
                    .map_err(Error::from_reason)
                } else {
                    Ok(())
                };
                if res.is_ok() {
                    meta.dirty_bt_blocks.clear();
                    meta.meta_full_sync = false;
                }
                res
            };
            drop(wave_job);

            if let Err(err) = upload_res {
                // Roll back newly mapped slots cleanly and force full meta resync on next use.
                for &(gb, slot) in entry.mapped.iter().chain(entry.write_slots.iter()) {
                    let s = slot as usize;
                    {
                        let state = &mut self.layers[layer];
                        state.global_to_slot[gb as usize] = -1;
                        state.slot_to_global[s] = -1;
                        state.occupied_count = state.occupied_count.saturating_sub(1);
                        state.dirty[s] = 0;
                        state.referenced[s] = 0;
                        state.pinned[s] = 0;
                        state.lru_remove(slot);
                        state.free_slots.push(slot);
                    }
                    self.clear_resident_bit_for_global(layer, gb as usize, false);
                }
                let state = &mut self.layers[layer];
                state
                    .pinned_ones
                    .retain(|&slot| state.pinned[slot as usize] == 1);
                state.mark_meta_full_sync(false);
                return Err(err);
            }

            if num_runs > 0 {
                let wait_us = t_wait.elapsed().as_micros() as u64;
                let rec_bytes = disk_record_bytes(self.format) as u64;
                self.stats.async_wait_micros = self.stats.async_wait_micros.saturating_add(wait_us);
                self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(num_runs);
                self.stats.ssd_read_blocks = self.stats.ssd_read_blocks.saturating_add(num_blocks);
                self.stats.ssd_read_bytes = self
                    .stats
                    .ssd_read_bytes
                    .saturating_add(num_blocks.saturating_mul(rec_bytes));
                self.stats.ssd_read_micros =
                    self.stats.ssd_read_micros.saturating_add(wall_delta_us);
            }

            let state = &mut self.layers[layer];
            debug_assert_eq!(state.reserved_count, 0);
            if touched_planes {
                state.current_kv_views = None;
            }
            Ok(Some(entry.predicted_disk_misses))
        }
    }

    /// Close a [`PendingSsdPrefetchWave`] cleanly, waiting ONCE for all workers
    /// to drop their `Arc<ReadJob>` (`busy_workers == 0`) and releasing any
    /// unconsumed layers' reserved slots.
    pub fn finish_async_prefetch_wave(&mut self, mut wave: PendingSsdPrefetchWave) -> Result<()> {
        if wave.pool_id != self.pool_id {
            return Err(Error::from_reason(
                "SsdKvPool::finish_async_prefetch_wave: prefetch wave handle belongs to a different pool"
                    .to_string(),
            ));
        }
        if self.active_prefetch != Some(wave.epoch) || wave.epoch != self.prefetch_epoch {
            wave.layers.clear();
            wave.completion = None;
            return Err(Error::from_reason(
                "SsdKvPool::finish_async_prefetch_wave: stale prefetch wave handle".to_string(),
            ));
        }
        self.active_prefetch = None;
        let res = if let Some(job) = self.active_wave_job.take() {
            self.readers.finish_wave(job, false)
        } else {
            Ok(())
        };
        self.release_wave_layers(&mut wave.layers);
        res
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn active_wave_layer_elapsed_stats_for_test(&self) -> Option<(u64, u64)> {
        let job = self.active_wave_job.as_ref()?;
        let mut max_us = 0u64;
        let mut sum_us = 0u64;
        for slot in &job.layer_elapsed_us {
            let v = slot.load(Ordering::Acquire);
            max_us = max_us.max(v);
            sum_us = sum_us.saturating_add(v);
        }
        Some((max_us, sum_us))
    }

    /// Abort an in-flight [`PendingSsdPrefetchWave`], stopping remaining reads,
    /// waiting for active workers to exit (`busy_workers == 0`), and releasing
    /// all uncommitted layers' reserved physical slots.
    pub fn abort_async_prefetch_wave(&mut self, mut wave: PendingSsdPrefetchWave) {
        if wave.pool_id != self.pool_id {
            return;
        }
        if self.active_prefetch != Some(wave.epoch) || wave.epoch != self.prefetch_epoch {
            wave.layers.clear();
            wave.completion = None;
            return;
        }
        self.active_prefetch = None;
        if let Some(job) = self.active_wave_job.take() {
            let _ = self.readers.finish_wave(job, true);
        }
        self.release_wave_layers(&mut wave.layers);
    }

    pub fn index_block_table(&self) -> &MxArray {
        &self.index_block_table
    }

    pub fn index_pool_array(&mut self, layer: usize) -> Result<MxArray> {
        self.validate_layer(layer, "SsdKvPool::index_pool_array")?;
        self.ensure_not_warm_incomplete("SsdKvPool::index_pool_array")?;
        if let Some(arr) = &self.layers[layer].index_array {
            return Ok(arr.clone());
        }
        let raw = self
            .planes
            .index_array_raw(layer)
            .map_err(Error::from_reason)?;
        let arr = MxArray::from_handle(raw, "ssd_kv_index_view")?;
        self.layers[layer].index_array = Some(arr.clone());
        Ok(arr)
    }

    pub fn store_index_rows(
        &mut self,
        layer: usize,
        keys: &MxArray,
        start_block: u32,
    ) -> Result<MxArray> {
        self.check_gpu_fault("SsdKvPool::store_index_rows")?;
        self.validate_layer(layer, "SsdKvPool::store_index_rows")?;
        self.ensure_not_warm_incomplete("SsdKvPool::store_index_rows")?;
        if keys.ndim()? != 2 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::store_index_rows: expected 2D [n, {SSD_KV_INDEX_DIM}] keys, got ndim={}",
                keys.ndim()?
            )));
        }
        let count = keys.shape_at(0)?;
        let dim = keys.shape_at(1)?;
        if dim != SSD_KV_INDEX_DIM as i64 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::store_index_rows: expected key dim {SSD_KV_INDEX_DIM}, got {dim}"
            )));
        }
        if count == 0 {
            return self.index_pool_array(layer);
        }
        let count_u32 = u32::try_from(count).map_err(|_| {
            Error::from_reason(format!(
                "SsdKvPool::store_index_rows: row count {count} out of range"
            ))
        })?;
        let total_rows = u64::from(self.planes.num_idx_pages())
            .saturating_mul(SSD_KV_INDEX_ROWS_PER_PAGE as u64);
        let end_block = u64::from(start_block).saturating_add(u64::from(count_u32));
        if end_block > total_rows || end_block > i32::MAX as u64 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::store_index_rows: blocks {start_block}..{end_block} exceed index capacity {total_rows}"
            )));
        }

        let mut last_checked_slab: Option<usize> = None;
        for b in start_block..start_block + count_u32 {
            let gslab = (b as usize) / SSD_KV_SLAB_BLOCKS;
            if last_checked_slab != Some(gslab) {
                self.ensure_slab_mutable(gslab, "SsdKvPool::store_index_rows")?;
                last_checked_slab = Some(gslab);
            }
        }
        let slot_ids: Vec<i32> = (start_block..start_block + count_u32)
            .map(|b| b as i32)
            .collect();
        self.store_index_rows_at_global_slots(layer, keys, &slot_ids)
    }

    fn store_index_rows_at_global_slots(
        &mut self,
        layer: usize,
        keys: &MxArray,
        slot_ids: &[i32],
    ) -> Result<MxArray> {
        let count = slot_ids.len() as i64;
        let slots = MxArray::from_int32(slot_ids, &[count])?;
        let rows = if keys.dtype()? == DType::BFloat16 {
            keys.clone()
        } else {
            keys.astype(DType::BFloat16)?
        };
        let plane = self.index_pool_array(layer)?;
        let mut out = std::ptr::null_mut();
        // SAFETY: `plane`, `rows`, and `slots` are live MLX array handles; `out`
        // is populated only on success and adopted by `MxArray::from_handle`.
        let ok = unsafe {
            mlx_sys::mlx_paged_index_store(
                plane.as_raw_ptr(),
                rows.as_raw_ptr(),
                slots.as_raw_ptr(),
                &mut out,
            )
        };
        if !ok || out.is_null() {
            return Err(Error::from_reason(format!(
                "SsdKvPool::store_index_rows: mlx_paged_index_store failed (layer {layer})"
            )));
        }
        let written = MxArray::from_handle(out, "ssd_kv_paged_index_store")?;
        let stream = active_gpu_stream();
        let state = &mut self.layers[layer];
        state.index_array = Some(written.clone());
        state.index_dirty = true;
        state.gpu_busy = true;
        note_layer_stream(state, stream);
        Ok(written)
    }

    /// Commit a directly written index-pool handle (BF16 or Uint8 FP8 matching
    /// `self.index_dtype()`) produced in-place by
    /// `block_indexer_k_pool_store[_tail](write_plane = true)` without an extra
    /// `mlx_paged_index_store` dispatch.
    pub fn commit_native_index_write(&mut self, layer: usize, written: MxArray) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::commit_native_index_write")?;
        self.validate_layer(layer, "SsdKvPool::commit_native_index_write")?;
        self.ensure_not_warm_incomplete("SsdKvPool::commit_native_index_write")?;
        let expected_pages = i64::from(self.planes.num_idx_pages());
        let expected_rows = SSD_KV_INDEX_ROWS_PER_PAGE as i64;
        let expected_dim = SSD_KV_INDEX_DIM as i64;
        let expected_dtype = match self.planes.index_dtype() {
            MetalDtype::Fp8E4M3 => DType::Uint8,
            _ => DType::BFloat16,
        };
        if written.ndim()? != 3
            || written.dtype()? != expected_dtype
            || written.shape_at(0)? != expected_pages
            || written.shape_at(1)? != expected_rows
            || written.shape_at(2)? != expected_dim
        {
            return Err(Error::from_reason(format!(
                "SsdKvPool::commit_native_index_write: expected [{expected_pages}, {expected_rows}, {expected_dim}] {expected_dtype:?} (layer {layer})"
            )));
        }
        let stream = active_gpu_stream();
        let state = &mut self.layers[layer];
        state.index_array = Some(written);
        state.index_dirty = true;
        state.gpu_busy = true;
        note_layer_stream(state, stream);
        Ok(())
    }

    fn maybe_dequant_index_rows(&self, layer: usize, rows: MxArray) -> Result<MxArray> {
        if !self.format.index_is_fp8() {
            return Ok(rows);
        }
        // SAFETY: `rows` is a valid owning `MxArray` of dtype `uint8` (FP8 E4M3);
        // returns null on non-CUDA builds or error.
        let raw = unsafe { mlx_sys::mlx_paged_index_dequant_fp8_cuda(rows.as_raw_ptr()) };
        if raw.is_null() {
            return Err(Error::from_reason(format!(
                "SsdKvPool::index_rows: FP8 E4M3 dequantization failed (layer {layer})"
            )));
        }
        MxArray::from_handle(raw, "ssd_kv_index_dequant_fp8_cuda")
    }

    pub fn index_rows(&mut self, layer: usize, num_blocks: u32) -> Result<MxArray> {
        self.validate_layer(layer, "SsdKvPool::index_rows")?;
        let total_rows =
            i64::from(self.planes.num_idx_pages()) * (SSD_KV_INDEX_ROWS_PER_PAGE as i64);
        if i64::from(num_blocks) > total_rows {
            return Err(Error::from_reason(format!(
                "SsdKvPool::index_rows: num_blocks {num_blocks} exceeds capacity {total_rows}"
            )));
        }
        let plane = self.index_pool_array(layer)?;
        if self.format.index_is_fp8() {
            let sliced = plane
                .reshape(&[total_rows, SSD_KV_INDEX_DIM as i64])?
                .slice_axis(0, 0, i64::from(num_blocks))?;
            self.maybe_dequant_index_rows(layer, sliced)
        } else {
            slice_index_rows_as_bf16(&plane, total_rows, num_blocks)
        }
    }

    /// Read-only `&self` variant of [`Self::index_rows`] for callers without `&mut self`.
    pub fn index_rows_ref(&self, layer: usize, num_blocks: u32) -> Result<MxArray> {
        self.validate_layer(layer, "SsdKvPool::index_rows_ref")?;
        self.ensure_not_warm_incomplete("SsdKvPool::index_rows_ref")?;
        let total_rows =
            i64::from(self.planes.num_idx_pages()) * (SSD_KV_INDEX_ROWS_PER_PAGE as i64);
        if i64::from(num_blocks) > total_rows {
            return Err(Error::from_reason(format!(
                "SsdKvPool::index_rows_ref: num_blocks {num_blocks} exceeds capacity {total_rows}"
            )));
        }
        let plane = if let Some(arr) = &self.layers[layer].index_array {
            arr.clone()
        } else {
            let raw = self
                .planes
                .index_array_raw(layer)
                .map_err(Error::from_reason)?;
            MxArray::from_handle(raw, "ssd_kv_index_view_ref")?
        };
        if self.format.index_is_fp8() {
            let sliced = plane
                .reshape(&[total_rows, SSD_KV_INDEX_DIM as i64])?
                .slice_axis(0, 0, i64::from(num_blocks))?;
            self.maybe_dequant_index_rows(layer, sliced)
        } else {
            slice_index_rows_as_bf16(&plane, total_rows, num_blocks)
        }
    }

    /// Optional scale plane views `(k_scales, v_scales)` for `layer`, returning
    /// `Ok(None)` when `!self.format.has_scales()` (e.g. [`SsdKvFormat::Bf16`]).
    pub fn opt_scale_arrays(&self, layer: usize) -> Result<Option<(MxArray, MxArray)>> {
        self.validate_layer(layer, "SsdKvPool::opt_scale_arrays")?;
        self.ensure_not_warm_incomplete("SsdKvPool::opt_scale_arrays")?;
        if !self.in_layer_prefill() && !self.planes.has_all_normal_kv_planes() {
            return Err(Error::from_reason(
                "SsdKvPool::opt_scale_arrays: normal KV planes are missing; call reset() or replace SsdKvPool"
                    .to_string(),
            ));
        }
        if !self.format.has_scales() {
            return Ok(None);
        }
        if let Some((_, _, Some((ks, vs)))) = &self.layers[layer].current_kv_views {
            return Ok(Some((ks.clone(), vs.clone())));
        }
        let Some((ks_raw, vs_raw)) = self
            .planes
            .opt_scale_arrays_raw(layer)
            .map_err(Error::from_reason)?
        else {
            return Ok(None);
        };
        let ks = match MxArray::from_handle(ks_raw, "ssd_kv_k_scale_view") {
            Ok(arr) => arr,
            Err(err) => {
                // SAFETY: `vs_raw` is uniquely owned here and not yet adopted.
                unsafe {
                    mlx_sys::mlx_array_delete(vs_raw);
                }
                return Err(err);
            }
        };
        let vs = MxArray::from_handle(vs_raw, "ssd_kv_v_scale_view")?;
        Ok(Some((ks, vs)))
    }

    /// Format-aware KV plane views `(key, value, Option<(k_scales, v_scales)>)`,
    /// supporting both scaled (`Int8`, `Nvfp4`) and scaleless (`Bf16`) formats.
    pub fn kv_pool_arrays_opt(
        &mut self,
        layer: usize,
    ) -> Result<(MxArray, MxArray, Option<(MxArray, MxArray)>)> {
        self.validate_layer(layer, "SsdKvPool::kv_pool_arrays_opt")?;
        if !self.in_layer_prefill() {
            self.ensure_normal_kv_planes("SsdKvPool::kv_pool_arrays_opt")?;
        }
        if let Some(views) = &self.layers[layer].current_kv_views {
            return Ok(views.clone());
        }
        self.fresh_kv_pool_arrays_opt(layer)
    }

    /// Fresh format-aware KV plane views `(key, value, Option<(k_scales, v_scales)>)`.
    pub fn fresh_kv_pool_arrays_opt(
        &mut self,
        layer: usize,
    ) -> Result<(MxArray, MxArray, Option<(MxArray, MxArray)>)> {
        self.validate_layer(layer, "SsdKvPool::fresh_kv_pool_arrays_opt")?;
        if !self.in_layer_prefill() {
            self.ensure_normal_kv_planes("SsdKvPool::fresh_kv_pool_arrays_opt")?;
        }
        let k_raw = self
            .planes
            .key_array_raw(layer)
            .map_err(Error::from_reason)?;
        let k = MxArray::from_handle(k_raw, "ssd_kv_key_view")?;
        let v_raw = self
            .planes
            .value_array_raw(layer)
            .map_err(Error::from_reason)?;
        let v = MxArray::from_handle(v_raw, "ssd_kv_value_view")?;
        let scales = match self
            .planes
            .opt_scale_arrays_raw(layer)
            .map_err(Error::from_reason)?
        {
            Some((ks_raw, vs_raw)) => {
                let ks = match MxArray::from_handle(ks_raw, "ssd_kv_k_scale_view") {
                    Ok(arr) => arr,
                    Err(err) => {
                        // SAFETY: `vs_raw` is uniquely owned here and not yet adopted.
                        unsafe {
                            mlx_sys::mlx_array_delete(vs_raw);
                        }
                        return Err(err);
                    }
                };
                let vs = MxArray::from_handle(vs_raw, "ssd_kv_v_scale_view")?;
                Some((ks, vs))
            }
            None => None,
        };
        let views = (k, v, scales);
        self.layers[layer].current_kv_views = Some(views.clone());
        Ok(views)
    }

    pub fn kv_pool_arrays(&mut self, layer: usize) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        let (k, v, scales) = self.kv_pool_arrays_opt(layer)?;
        let (ks, vs) = scales.ok_or_else(|| {
            Error::from_reason(format!(
                "SsdKvPool::kv_pool_arrays: format {:?} has no scale planes; use kv_pool_arrays_opt",
                self.format
            ))
        })?;
        Ok((k, v, ks, vs))
    }

    pub fn fresh_kv_pool_arrays(
        &mut self,
        layer: usize,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        let (k, v, scales) = self.fresh_kv_pool_arrays_opt(layer)?;
        let (ks, vs) = scales.ok_or_else(|| {
            Error::from_reason(format!(
                "SsdKvPool::fresh_kv_pool_arrays: format {:?} has no scale planes; use fresh_kv_pool_arrays_opt",
                self.format
            ))
        })?;
        Ok((k, v, ks, vs))
    }

    /// Format-aware commit of GPU-written KV planes `(k, v, optional scales)`.
    pub fn commit_kv_write_opt(
        &mut self,
        layer: usize,
        k: MxArray,
        v: MxArray,
        scales: Option<(MxArray, MxArray)>,
    ) {
        let Some(state) = self.layers.get_mut(layer) else {
            return;
        };
        let stream = active_gpu_stream();
        state.current_kv_views = Some((k.clone(), v.clone(), scales.clone()));
        state.pending_writers.push(k);
        state.pending_writers.push(v);
        if let Some((ks, vs)) = scales {
            state.pending_writers.push(ks);
            state.pending_writers.push(vs);
        }
        state.gpu_busy = true;
        note_layer_stream(state, stream);
    }

    pub fn commit_kv_write(
        &mut self,
        layer: usize,
        k: MxArray,
        v: MxArray,
        ks: MxArray,
        vs: MxArray,
    ) {
        self.commit_kv_write_opt(layer, k, v, Some((ks, vs)));
    }

    pub fn record_kv_reader(&mut self, layer: usize, out: &MxArray) {
        let Some(state) = self.layers.get_mut(layer) else {
            return;
        };
        let stream = active_gpu_stream();
        // Drop completed attention outputs so long hot-only prefill prefixes do
        // not pin hundreds of megabytes per layer before the first eviction sync.
        state.pending_readers.retain(|a| !a.is_available());
        if !out.is_available() {
            state.pending_readers.push(out.clone());
        }
        state.gpu_busy = true;
        if state.shared_bt.expecting_reader {
            state.shared_bt.expecting_reader = false;
            state.shared_bt.note_read_stream(stream);
            state
                .shared_bt
                .pending_bt_readers
                .retain(|a| !a.is_available());
            if !out.is_available() {
                state.shared_bt.pending_bt_readers.push(out.clone());
            }
            state.shared_bt.reader_recorded = true;
        }
        note_layer_stream(state, stream);
    }

    /// Enforce unified-memory GPU-to-CPU / CPU-to-GPU coherence before the CPU
    /// reads (evicts) or writes (faults in) any slot of `layer`.
    pub fn sync_layer_before_cpu_touch(&mut self, layer: usize) -> Result<()> {
        self.eval_with_layer_sync(layer, &[])
    }

    /// Evaluate `extra` arrays (e.g., `selected_blocks`) together with all
    /// pending GPU writers/readers of `layer` in ONE `MxArray::eval_arrays` +
    /// GPU stream barrier so spilled layers pay at most one sync per layer.
    pub fn eval_with_layer_sync(&mut self, layer: usize, extra: &[&MxArray]) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::eval_with_layer_sync")?;
        self.validate_layer(layer, "SsdKvPool::eval_with_layer_sync")?;
        let mut to_eval: Vec<MxArray> = Vec::with_capacity(extra.len() + 6);
        for arr in extra {
            if !arr.is_available() {
                to_eval.push((*arr).clone());
            }
        }
        let was_gpu_busy = {
            let state = &self.layers[layer];
            for arr in state
                .pending_writers
                .iter()
                .chain(state.submitted_writers.iter())
                .chain(state.pending_readers.iter())
            {
                if !arr.is_available() {
                    to_eval.push(arr.clone());
                }
            }
            if state.index_dirty
                && let Some(idx_arr) = &state.index_array
                && !idx_arr.is_available()
            {
                to_eval.push(idx_arr.clone());
            }
            state.gpu_busy
                || state.sync_forced
                || state.submitted_stream.is_some()
                || !state.extra_streams.is_empty()
                || state.shared_bt.gpu_read_in_flight
                || state.shared_bt.read_stream.is_some()
                || !state.shared_bt.extra_read_streams.is_empty()
        };

        let t_sync0 = Instant::now();
        let evaluated_any = !to_eval.is_empty();
        if evaluated_any {
            // Mark `gpu_busy` before evaluating so a partial eval or subsequent
            // GPU sync failure never leaves callers believing slots are clean.
            let stream = active_gpu_stream();
            self.layers[layer].gpu_busy = true;
            note_layer_stream(&mut self.layers[layer], stream);
            let refs: Vec<&MxArray> = to_eval.iter().collect();
            if let Err(err) = MxArray::eval_arrays(&refs) {
                self.latch_gpu_fault(&err);
                return Err(err);
            }
        }

        if was_gpu_busy || evaluated_any {
            let streams = collect_recorded_streams(&self.layers);
            self.synchronize_recorded_and_gpu_streams_checked(
                &streams,
                "qwen4::ssd_kv::sync_layer",
            )?;
            self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
            self.stats.gpu_sync_micros = self
                .stats
                .gpu_sync_micros
                .saturating_add(t_sync0.elapsed().as_micros() as u64);
        }

        // Clear pending tracking ONLY after eval and checked GPU sync succeed.
        let state = &mut self.layers[layer];
        state.pending_writers.clear();
        state.submitted_writers.clear();
        state.pending_readers.clear();
        state.current_kv_views = None;
        state.index_dirty = false;
        state.sync_forced = false;
        state.submitted_stream = None;
        state.extra_streams.clear();
        state.shared_bt.clear_gpu_read_in_flight();

        if was_gpu_busy || evaluated_any {
            for l in &mut self.layers {
                l.pending_readers.retain(|a| !a.is_available());
                l.submitted_writers.retain(|a| !a.is_available());
                l.shared_bt.pending_bt_readers.retain(|a| !a.is_available());
                if l.pending_writers.is_empty()
                    && l.pending_readers.is_empty()
                    && l.submitted_writers.is_empty()
                    && !l.index_dirty
                {
                    l.gpu_busy = false;
                    l.sync_forced = false;
                    l.submitted_stream = None;
                    l.extra_streams.clear();
                    if !l.shared_bt.expecting_reader && l.shared_bt.pending_bt_readers.is_empty() {
                        l.shared_bt.clear_gpu_read_in_flight();
                    }
                }
            }
        }
        Ok(())
    }

    /// Ensure hot slots are assigned for logical tokens `base..base + rows`,
    /// evicting unpinned slots and faulting in a partial cold `w_start` block
    /// (`base % 4 != 0`) when needed. Returns `(block_table [1, w_end], slot_mapping)`.
    pub fn prepare_write_blocks(
        &mut self,
        layer: usize,
        base: usize,
        rows: usize,
    ) -> Result<(MxArray, Vec<i32>)> {
        self.check_gpu_fault("SsdKvPool::prepare_write_blocks")?;
        self.validate_layer(layer, "SsdKvPool::prepare_write_blocks")?;
        if !self.in_layer_prefill() {
            self.ensure_normal_kv_planes("SsdKvPool::prepare_write_blocks")?;
        }
        if self.layers[layer].reserved_count > 0 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::prepare_write_blocks: layer {layer} has an uncommitted async prefetch; finish or abort it first"
            )));
        }
        let end_tok = base.checked_add(rows).ok_or_else(|| {
            Error::from_reason("SsdKvPool::prepare_write_blocks: token range overflow".to_string())
        })?;
        if end_tok > self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::prepare_write_blocks: end token {end_tok} > max_tokens {}",
                self.max_tokens
            )));
        }
        if rows == 0 {
            let w_end = base.div_ceil(SSD_KV_PAGE_TOKENS);
            return Ok((self.build_current_block_table(layer, w_end)?, Vec::new()));
        }

        let w_start = base / SSD_KV_PAGE_TOKENS;
        let w_end = end_tok.div_ceil(SSD_KV_PAGE_TOKENS);
        if let Some(LayerPrefillPhase::Active(ref lp)) = self.layer_prefill {
            if w_end > lp.window_slots as usize {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::prepare_write_blocks: w_end {w_end} exceeds layer prefill window_slots {}",
                    lp.window_slots
                )));
            }
            let block_table = lp.linear_block_table.slice_axis(1, 0, w_end as i64)?;
            let slot_mapping: Vec<i32> = (base..end_tok).map(|pos| pos as i32).collect();
            return Ok((block_table, slot_mapping));
        }

        let span = w_end - w_start;
        if span > self.hot_slots as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::prepare_write_blocks: write span {span} blocks exceeds hot_slots {}",
                self.hot_slots
            )));
        }

        self.ensure_primary_seq_slot("SsdKvPool::prepare_write_blocks")?;
        let prepared = self.prepare_write_seq(PRIMARY_SEQ_ID, layer, base, rows)?;
        let block_table = self.build_current_block_table(layer, w_end)?;
        Ok((block_table, prepared.slot_mapping))
    }

    /// Zero-heap-allocation 1-token write preparation fast path for any
    /// registered `seq_id` (generalizing [`Self::prepare_write_single`] so
    /// scheduled solo decode avoids per-step heap allocations in
    /// [`Self::prepare_write_batch`]).
    pub fn prepare_write_single_seq(
        &mut self,
        layer: usize,
        seq_id: u32,
        pos: usize,
    ) -> Result<SingleWritePlan> {
        self.check_gpu_fault("SsdKvPool::prepare_write_single_seq")?;
        self.validate_layer(layer, "SsdKvPool::prepare_write_single_seq")?;
        self.ensure_normal_kv_planes("SsdKvPool::prepare_write_single_seq")?;
        if self.layers[layer].reserved_count > 0 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::prepare_write_single_seq: layer {layer} has an uncommitted async prefetch; finish or abort it first"
            )));
        }
        if pos >= self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::prepare_write_single_seq: pos {pos} >= max_tokens {}",
                self.max_tokens
            )));
        }

        let local_b = pos / SSD_KV_PAGE_TOKENS;
        let tok_off = (pos % SSD_KV_PAGE_TOKENS) as i32;
        let seq_slot = self.seq_slot_for(seq_id, "SsdKvPool::prepare_write_single_seq")?;
        if let Some(existing_gb) = self.seqs[seq_slot as usize]
            .as_ref()
            .and_then(|s| s.local_to_global(local_b))
        {
            self.ensure_slab_mutable(
                (existing_gb as usize) / SSD_KV_SLAB_BLOCKS,
                "SsdKvPool::prepare_write_single_seq",
            )?;
        }
        self.ensure_seq_slabs_for_blocks(
            seq_slot,
            local_b + 1,
            "SsdKvPool::prepare_write_single_seq",
        )?;
        let gb = self.seqs[seq_slot as usize]
            .as_ref()
            .and_then(|s| s.local_to_global(local_b))
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "SsdKvPool::prepare_write_single_seq: seq {seq_id} local block {local_b} unmapped"
                ))
            })? as usize;
        self.ensure_slab_mutable(
            gb / SSD_KV_SLAB_BLOCKS,
            "SsdKvPool::prepare_write_single_seq",
        )?;

        self.unpin_layer(layer);

        let existing = self.layers[layer].global_to_slot[gb];
        if existing >= 0 {
            let s = existing as usize;
            let state = &mut self.layers[layer];
            state.dirty[s] = 1;
            state.referenced[s] = 1;
            state.set_pin_one(existing as u32);
            state.lru_touch(existing as u32);
            if let Some(seq) = self.seqs[seq_slot as usize].as_mut() {
                seq.materialized_blocks = seq.materialized_blocks.max(local_b + 1);
            }
            return Ok(SingleWritePlan {
                seq_id,
                slot: existing * (SSD_KV_PAGE_TOKENS as i32) + tok_off,
                local_block: local_b as u32,
                hot_slot: existing as u32,
            });
        }

        let needs_eviction = self.layers[layer].free_slots.is_empty();
        let needs_partial_fault =
            !pos.is_multiple_of(SSD_KV_PAGE_TOKENS) && self.layers[layer].on_disk[gb] != 0;

        if needs_eviction || needs_partial_fault {
            let t_pw = Instant::now();
            self.sync_layer_before_cpu_touch(layer)?;
            self.stats.prep_write_syncs = self.stats.prep_write_syncs.saturating_add(1);
            self.stats.prep_write_sync_micros = self
                .stats
                .prep_write_sync_micros
                .saturating_add(t_pw.elapsed().as_micros() as u64);
        }

        // Zero-alloc fast path when a free slot is already available; only call
        // `evict_slots_for_layer` when `free_slots` is empty.
        let slot = if let Some(free_slot) = self.layers[layer].free_slots.pop() {
            let s = free_slot as usize;
            let state = &mut self.layers[layer];
            state.slot_to_global[s] = -1;
            state.dirty[s] = 0;
            state.referenced[s] = 0;
            state.pinned[s] = 0;
            free_slot
        } else {
            let evicted = self.evict_slots_for_layer(layer, 1)?;
            evicted[0]
        };

        if needs_partial_fault
            && let Err(err) = self.fault_single_block_into_slot(layer, gb as u32, slot)
        {
            self.release_unmapped_slots(layer, &[slot]);
            return Err(err);
        }

        {
            let state = &mut self.layers[layer];
            let s = slot as usize;
            debug_assert_eq!(state.slot_to_global[s], -1);
            state.global_to_slot[gb] = slot as i32;
            state.slot_to_global[s] = gb as i32;
            state.occupied_count += 1;
            state.dirty[s] = 1;
            state.referenced[s] = 1;
            state.set_pin_one(slot);
            state.lru_touch(slot);
        }
        if let Some(seq) = self.seqs[seq_slot as usize].as_mut() {
            seq.materialized_blocks = seq.materialized_blocks.max(local_b + 1);
        }
        self.set_resident_bit_for_global(layer, gb);
        self.record_shared_bt_delta_for_global(layer, gb, slot as i32);

        Ok(SingleWritePlan {
            seq_id,
            slot: (slot as i32) * (SSD_KV_PAGE_TOKENS as i32) + tok_off,
            local_block: local_b as u32,
            hot_slot: slot,
        })
    }

    /// Fast 1-token write preparation path for autoregressive decode on
    /// [`PRIMARY_SEQ_ID`]. Delegates to [`Self::prepare_write_single_seq`] and
    /// returns the flat physical token slot `phys_slot * 4 + (pos % 4)`.
    pub fn prepare_write_single(&mut self, layer: usize, pos: usize) -> Result<i32> {
        self.check_gpu_fault("SsdKvPool::prepare_write_single")?;
        self.validate_layer(layer, "SsdKvPool::prepare_write_single")?;
        self.ensure_normal_kv_planes("SsdKvPool::prepare_write_single")?;
        if self.layers[layer].reserved_count > 0 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::prepare_write_single: layer {layer} has an uncommitted async prefetch; finish or abort it first"
            )));
        }
        if pos >= self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::prepare_write_single: pos {pos} >= max_tokens {}",
                self.max_tokens
            )));
        }
        self.ensure_primary_seq_slot("SsdKvPool::prepare_write_single")?;
        Ok(self
            .prepare_write_single_seq(layer, PRIMARY_SEQ_ID, pos)?
            .slot)
    }

    /// Internal helper: pin already-resident blocks in `unique_global` and fault
    /// all cold misses from `WriteBehind` staging RAM or parallel `ReadPool`.
    fn fault_global_blocks_resident(
        &mut self,
        layer: usize,
        unique_global: &[u32],
        ctx: &str,
    ) -> Result<()> {
        self.unpin_layer(layer);

        let mut missing: Vec<u32> = Vec::new();
        {
            let state = &mut self.layers[layer];
            for &gb in unique_global {
                let slot = state.global_to_slot[gb as usize];
                if slot >= 0 {
                    let s = slot as usize;
                    state.set_pin_one(slot as u32);
                    state.referenced[s] = 1;
                    state.lru_touch(slot as u32);
                    self.stats.hot_hits = self.stats.hot_hits.saturating_add(1);
                    if layer < self.stats.layer_hits.len() {
                        self.stats.layer_hits[layer] =
                            self.stats.layer_hits[layer].saturating_add(1);
                    }
                } else {
                    missing.push(gb);
                    if layer < self.stats.layer_misses.len() {
                        self.stats.layer_misses[layer] =
                            self.stats.layer_misses[layer].saturating_add(1);
                    }
                }
            }
        }

        if !missing.is_empty() {
            // Validate every missing block actually exists on disk before touching GPU/slots.
            for &gb in &missing {
                if self.layers[layer].on_disk[gb as usize] == 0 {
                    return Err(Error::from_reason(format!(
                        "{ctx}: layer {layer} global block {gb} is neither hot nor on disk"
                    )));
                }
            }

            self.sync_layer_before_cpu_touch(layer)?;
            let allocated = self.allocate_slots_for_layer(layer, missing.len())?;

            // Maintain a dynamic reserve of pre-evicted free slots on
            // production-sized pools (>= 2,048 hot slots) while `layer` is
            // already GPU-synced so subsequent write preparations avoid
            // redundant pre-write GPU sync barriers.
            let headroom = self.pre_evict_headroom();
            self.top_up_pre_evict_headroom(layer, headroom);

            let rec_bytes = disk_record_bytes(self.format);
            let mut disk_misses: Vec<(u32, u32)> = Vec::new();
            let mut inflight_slots: Vec<u32> = Vec::new();
            let mut inflight_bytes: Vec<u8> = Vec::new();
            let mut rec_buf = vec![0u8; rec_bytes];
            for (&gb, &slot) in missing.iter().zip(allocated.iter()) {
                match self.writer.lookup_in_flight(layer, gb, &mut rec_buf) {
                    Ok(true) => {
                        if self.format == SsdKvFormat::Int8 {
                            let kv_arr: &[u8; SSD_KV_DISK_RECORD_BYTES] =
                                match rec_buf.as_slice().try_into() {
                                    Ok(arr) => arr,
                                    Err(_) => {
                                        self.release_unmapped_slots(layer, &allocated);
                                        return Err(Error::from_reason(
                                            "SsdKvPool: in-flight KV buffer length mismatch",
                                        ));
                                    }
                                };
                            let scales = self.layers[layer].scales_for_block(gb as usize);
                            // SAFETY: `sync_layer_before_cpu_touch(layer)` completed all
                            // GPU work on `layer`, and `&mut self` guarantees exclusive
                            // CPU access on this thread (no `ReadPool` job is running).
                            if let Err(err) = unsafe {
                                self.planes
                                    .write_kv_slot_from_disk(layer, slot, kv_arr, &scales)
                            }
                            .map_err(Error::from_reason)
                            {
                                self.release_unmapped_slots(layer, &allocated);
                                return Err(err);
                            }
                        } else {
                            inflight_slots.push(slot);
                            inflight_bytes.extend_from_slice(&rec_buf);
                        }
                        self.stats.inflight_hits = self.stats.inflight_hits.saturating_add(1);
                    }
                    Ok(false) => {
                        disk_misses.push((gb, slot));
                    }
                    Err(err) => {
                        self.release_unmapped_slots(layer, &allocated);
                        return Err(err);
                    }
                }
            }
            if !inflight_slots.is_empty() {
                // SAFETY: `sync_layer_before_cpu_touch(layer)` completed all
                // GPU work on `layer`, and `&mut self` guarantees exclusive
                // CPU access on this thread (no `ReadPool` job is running).
                if let Err(err) = unsafe {
                    self.planes.write_kv_slots_batch_no_compute_sync(
                        layer,
                        &inflight_slots,
                        &inflight_bytes,
                    )
                }
                .map_err(Error::from_reason)
                {
                    self.release_unmapped_slots(layer, &allocated);
                    return Err(err);
                }
            }

            if !disk_misses.is_empty() {
                disk_misses.sort_unstable_by_key(|&(gb, _)| gb);
                let mut runs: Vec<ReadRun> = Vec::new();
                for &(gb, slot) in &disk_misses {
                    #[cfg(target_os = "macos")]
                    let scales = self.layers[layer].scales_for_block(gb as usize);
                    let extend = runs.last().is_some_and(|r| {
                        r.layer == layer
                            && r.slots.len() < MAX_COALESCE_BLOCKS
                            && r.start_block.saturating_add(r.slots.len() as u32) == gb
                    });
                    if extend {
                        if let Some(last) = runs.last_mut() {
                            last.slots.push(slot);
                            #[cfg(target_os = "macos")]
                            last.scales.push(scales);
                        }
                    } else {
                        runs.push(ReadRun {
                            layer,
                            start_block: gb,
                            slots: vec![slot],
                            #[cfg(target_os = "macos")]
                            scales: vec![scales],
                        });
                    }
                }

                let num_runs = runs.len() as u64;
                let num_blocks = disk_misses.len() as u64;
                let t0 = Instant::now();
                if let Err(err) = self.readers.read_runs_into_planes(
                    &self.swap_file,
                    &self.planes,
                    layer,
                    runs,
                    self.active_prefetch.is_some(),
                ) {
                    self.release_unmapped_slots(layer, &allocated);
                    return Err(err);
                }
                let elapsed_us = t0.elapsed().as_micros() as u64;
                self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(num_runs);
                self.stats.ssd_read_blocks = self.stats.ssd_read_blocks.saturating_add(num_blocks);
                self.stats.ssd_read_bytes = self
                    .stats
                    .ssd_read_bytes
                    .saturating_add(num_blocks.saturating_mul(rec_bytes as u64));
                self.stats.ssd_read_micros = self.stats.ssd_read_micros.saturating_add(elapsed_us);
            }

            for (&gb, &slot) in missing.iter().zip(allocated.iter()) {
                let s = slot as usize;
                let state = &mut self.layers[layer];
                debug_assert_eq!(state.slot_to_global[s], -1);
                state.global_to_slot[gb as usize] = slot as i32;
                state.slot_to_global[s] = gb as i32;
                state.occupied_count += 1;
                state.dirty[s] = 0;
                state.referenced[s] = 1;
                state.set_pin_one(slot);
                state.lru_touch(slot);
                self.set_resident_bit_for_global(layer, gb as usize);
                self.record_shared_bt_delta_for_global(layer, gb as usize, slot as i32);
            }
        }
        Ok(())
    }

    /// Ensure every block in `needed_blocks` (`< total_logical_blocks`) is hot
    /// in `layer`, faulting misses from in-flight staging RAM or parallel SSD
    /// `pread`, and return a fresh `[1, total_logical_blocks]` Int32 block table.
    pub fn ensure_blocks_resident_and_build_table(
        &mut self,
        layer: usize,
        needed_blocks: &[u32],
        total_logical_blocks: usize,
    ) -> Result<MxArray> {
        self.check_gpu_fault("SsdKvPool::ensure_blocks_resident_and_build_table")?;
        self.validate_layer(layer, "SsdKvPool::ensure_blocks_resident_and_build_table")?;
        self.ensure_normal_kv_planes("SsdKvPool::ensure_blocks_resident_and_build_table")?;
        if self.layers[layer].reserved_count > 0 {
            return Err(Error::from_reason(format!(
                "SsdKvPool::ensure_blocks_resident_and_build_table: layer {layer} has an uncommitted async prefetch; finish or abort it first"
            )));
        }
        if total_logical_blocks > self.max_logical_blocks as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::ensure_blocks_resident_and_build_table: total_logical_blocks {total_logical_blocks} > max_logical_blocks {}",
                self.max_logical_blocks
            )));
        }

        // O(1)-clear stamp deduplication mapped through `PRIMARY_SEQ_ID` slabs.
        self.stamp_counter = self.stamp_counter.wrapping_add(1);
        if self.stamp_counter == 0 {
            self.seen_stamp.fill(0);
            self.stamp_counter = 1;
        }
        let stamp = self.stamp_counter;

        let mut unique: Vec<u32> =
            Vec::with_capacity(needed_blocks.len().min(self.hot_slots as usize));
        for &b in needed_blocks {
            let bi = b as usize;
            if bi < total_logical_blocks {
                let gb = self.seq_global_block(PRIMARY_SEQ_ID, b).unwrap_or(b);
                if self.seen_stamp[gb as usize] != stamp {
                    self.seen_stamp[gb as usize] = stamp;
                    unique.push(gb);
                }
            }
        }
        if unique.len() > self.hot_slots as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::ensure_blocks_resident_and_build_table: {} unique blocks exceed hot_slots {}",
                unique.len(),
                self.hot_slots
            )));
        }

        self.fault_global_blocks_resident(
            layer,
            &unique,
            "SsdKvPool::ensure_blocks_resident_and_build_table",
        )?;

        self.build_current_block_table(layer, total_logical_blocks)
    }

    pub fn build_current_block_table(
        &self,
        layer: usize,
        total_logical_blocks: usize,
    ) -> Result<MxArray> {
        self.validate_layer(layer, "SsdKvPool::build_current_block_table")?;
        match self.layer_prefill {
            Some(LayerPrefillPhase::Active(ref lp)) => {
                if total_logical_blocks > lp.window_slots as usize {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::build_current_block_table: total_logical_blocks {total_logical_blocks} > layer prefill window_slots {}",
                        lp.window_slots
                    )));
                }
                return lp
                    .linear_block_table
                    .slice_axis(1, 0, total_logical_blocks as i64);
            }
            Some(LayerPrefillPhase::WarmIncomplete(_)) => {
                return Err(Error::from_reason(
                    "SsdKvPool::build_current_block_table: layer prefill warmup did not complete; call abort_layer_prefill() or reset()"
                        .to_string(),
                ));
            }
            None => {}
        }
        if !self.planes.has_all_normal_kv_planes() {
            return Err(Error::from_reason(
                "SsdKvPool::build_current_block_table: normal KV planes are missing; call reset() or replace SsdKvPool"
                    .to_string(),
            ));
        }
        if total_logical_blocks > self.max_logical_blocks as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::build_current_block_table: total_logical_blocks {total_logical_blocks} > max_logical_blocks {}",
                self.max_logical_blocks
            )));
        }
        #[cfg(target_os = "macos")]
        {
            let state = &self.layers[layer];
            if let Some(&slot) = self.seq_id_to_slot.get(&PRIMARY_SEQ_ID)
                && let Some(seq) = self.seqs[slot as usize].as_ref()
            {
                // Fast path when primary seq slabs are identity-mapped `0, 1, 2, ...`.
                let is_identity = seq
                    .virtual_slabs
                    .iter()
                    .enumerate()
                    .all(|(idx, &gslab)| gslab as usize == idx)
                    && total_logical_blocks <= seq.virtual_slabs.len() * SSD_KV_SLAB_BLOCKS;
                if is_identity {
                    return MxArray::from_int32(
                        &state.global_to_slot[..total_logical_blocks],
                        &[1, total_logical_blocks as i64],
                    );
                }
                let mut mapped = vec![-1i32; total_logical_blocks];
                for (local_b, dst) in mapped.iter_mut().enumerate() {
                    if let Some(gb) = seq.local_to_global(local_b) {
                        *dst = state.global_to_slot[gb as usize];
                    }
                }
                return MxArray::from_int32(&mapped, &[1, total_logical_blocks as i64]);
            }
            if self.active_seq_count() > 0 {
                let unmapped = vec![-1i32; total_logical_blocks];
                return MxArray::from_int32(&unmapped, &[1, total_logical_blocks as i64]);
            }
            MxArray::from_int32(
                &state.global_to_slot[..total_logical_blocks],
                &[1, total_logical_blocks as i64],
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.flush_layer_meta_to_device(layer)?;
            let state = &self.layers[layer];
            let mut meta = state.meta_device.lock().unwrap_or_else(|e| e.into_inner());
            let bt_view = if let Some(view) = meta.bt_view.as_ref() {
                view.clone()
            } else {
                let raw = self
                    .planes
                    .bt_array_raw(layer)
                    .map_err(Error::from_reason)?;
                let view = MxArray::from_handle(raw, "ssd_kv_bt_view")?;
                meta.bt_view = Some(view.clone());
                view
            };
            drop(meta);
            bt_view.slice_axis(1, 0, total_logical_blocks as i64)
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn flush_layer_meta_to_device(&self, layer: usize) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::flush_layer_meta_to_device")?;
        let state = &self.layers[layer];
        let mut meta = state.meta_device.lock().unwrap_or_else(|e| e.into_inner());
        if !meta.meta_full_sync && meta.dirty_bt_blocks.is_empty() {
            return Ok(());
        }
        let (bt_runs, res_runs) =
            collect_meta_patch_runs(&state.global_to_slot, &state.resident_bits, &mut meta);
        if !bt_runs.is_empty() || !res_runs.is_empty() {
            // SAFETY: `self.planes` owns `layer`'s persistent `bt`/`res_bits` planes;
            // `sync_compute_stream = self.layer_is_gpu_busy(layer)` synchronizes MLX's
            // default GPU stream whenever prior kernels on `layer` may still read
            // `bt`/`res_bits`.
            unsafe {
                self.planes.write_kv_slots_and_patch_meta(
                    layer,
                    &[],
                    &[],
                    &bt_runs,
                    &res_runs,
                    self.layer_is_gpu_busy(layer),
                )
            }
            .map_err(Error::from_reason)?;
        }
        meta.dirty_bt_blocks.clear();
        meta.meta_full_sync = false;
        Ok(())
    }

    pub fn unpin_layer(&mut self, layer: usize) {
        if let Some(state) = self.layers.get_mut(layer) {
            state.unpin_all_ones();
        }
    }

    /// Roll back primary sequence (`PRIMARY_SEQ_ID`) state to `new_len` tokens,
    /// synchronizing GPU streams, invalidating ONLY `PRIMARY_SEQ_ID`'s
    /// rolled-back write-behind blocks, and freeing its logical blocks
    /// `>= new_len.div_ceil(4)`. Returns `Ok(())` as a no-op when
    /// `PRIMARY_SEQ_ID` is not registered, never disturbing sibling sequences.
    pub fn rollback_to_len(&mut self, new_len: usize) -> Result<()> {
        self.rollback_seq_to_len(PRIMARY_SEQ_ID, new_len)
    }

    /// Refresh each layer's `evicted_any` cold-block flag for a fully accepted
    /// primary sequence of `len` tokens without calling `rollback_to_len`.
    ///
    /// O(1) fast-out for genuinely spilled layers (`mapped_slots < keep_blocks`),
    /// and exact scan only when a previously migrated/cold layer now has enough
    /// mapped hot slots to cover all `0..keep_blocks` blocks.
    pub fn refresh_evicted_any_for_len(&mut self, len: usize) {
        let keep_blocks = len
            .div_ceil(SSD_KV_PAGE_TOKENS)
            .min(self.max_logical_blocks as usize);
        let hot = self.hot_slots as usize;
        if let Some(&slot) = self.seq_id_to_slot.get(&PRIMARY_SEQ_ID)
            && self.active_seq_count() == 1
        {
            for layer in 0..self.layers.len() {
                if !self.layers[layer].evicted_any {
                    continue;
                }
                let mapped = hot.saturating_sub(self.layers[layer].free_slots.len());
                if mapped >= keep_blocks {
                    let cold = self.seqs[slot as usize].as_ref().is_some_and(|seq| {
                        (0..keep_blocks).any(|local_b| {
                            seq.local_to_global(local_b).is_some_and(|gb| {
                                self.layers[layer].global_to_slot[gb as usize] < 0
                            })
                        })
                    });
                    self.layers[layer].evicted_any = cold;
                    if let Some(seq) = self.seqs[slot as usize].as_mut() {
                        seq.evicted_any[layer] = cold;
                    }
                }
            }
            return;
        }
        for state in &mut self.layers {
            if !state.evicted_any {
                continue;
            }
            let mapped = hot.saturating_sub(state.free_slots.len());
            if mapped >= keep_blocks {
                state.evicted_any = (0..keep_blocks).any(|b| state.global_to_slot[b] < 0);
            }
        }
    }

    /// Collect all unevaluated GPU write arrays across all layers without
    /// clearing dirty tracking, so callers can submit them in one combined eval.
    pub fn pending_gpu_write_arrays(&self) -> Vec<MxArray> {
        let mut arrays = Vec::new();
        for state in &self.layers {
            for arr in &state.pending_writers {
                if !arr.is_available() {
                    arrays.push(arr.clone());
                }
            }
            if state.index_dirty
                && let Some(idx_arr) = &state.index_array
                && !idx_arr.is_available()
            {
                arrays.push(idx_arr.clone());
            }
        }
        arrays
    }

    /// Collect all unevaluated GPU reader outputs across all layers so callers
    /// that drop the final-layer residual stream on non-final prefill chunks
    /// can evaluate and prune them immediately instead of retaining 20+ chunks
    /// of lazy attention graphs until group flush.
    pub fn pending_gpu_reader_arrays(&self) -> Vec<MxArray> {
        let mut arrays = Vec::new();
        for state in &self.layers {
            for arr in &state.pending_readers {
                if !arr.is_available() {
                    arrays.push(arr.clone());
                }
            }
        }
        arrays
    }

    /// Clear pending writer queues after caller submitted [`Self::pending_gpu_write_arrays`],
    /// move any still-unevaluated write handles into `submitted_writers`, and prune any
    /// completed submitted writers or reader outputs that are already available.
    pub fn mark_pending_gpu_writes_submitted(&mut self) {
        let stream = active_gpu_stream();
        for state in &mut self.layers {
            if !state.pending_writers.is_empty() || state.index_dirty {
                state.gpu_busy = true;
                note_layer_stream(state, stream);
            }
            for arr in state.pending_writers.drain(..) {
                if !arr.is_available() {
                    state.submitted_writers.push(arr);
                }
            }
            if state.index_dirty
                && let Some(idx_arr) = &state.index_array
                && !idx_arr.is_available()
            {
                state.submitted_writers.push(idx_arr.clone());
            }
            state.submitted_writers.retain(|a| !a.is_available());
            state.pending_readers.retain(|a| !a.is_available());
            state.index_dirty = false;
        }
    }

    /// Record an already-confirmed checked GPU stream synchronize covering the
    /// active GPU stream and `Stream::generation()` (such as
    /// `synchronize_gpu_streams_checked` at the end of a resumable prefill
    /// pass), clearing `gpu_busy` on layers whose submitted work ran on those
    /// synced streams and has already materialized (`is_available()`).
    ///
    /// Never invokes a GPU stream synchronize itself, and leaves any layer with
    /// unsubmitted writes, `index_dirty`, `sync_forced`, unattached shared-BT
    /// reader views, cross-stream work, or still-in-flight handles GPU-busy.
    pub fn note_gpu_streams_synced_checked(&mut self) {
        let cur_stream = active_gpu_stream();
        let gen_stream = crate::stream::Stream::generation();
        self.note_synced_streams_checked(|s| stream_eq(s, cur_stream) || stream_eq(s, gen_stream));
    }

    /// Active-stream-only counterpart to [`Self::note_gpu_streams_synced_checked`]:
    /// records that ONLY the thread's active GPU stream passed a checked
    /// synchronize (e.g. `synchronize_active_gpu_stream_checked`), so layers
    /// whose work ran on a distinct `Stream::generation()` stay GPU-busy until
    /// that stream is checked-synced too.
    pub fn note_active_gpu_stream_synced_checked(&mut self) {
        let cur_stream = active_gpu_stream();
        self.note_synced_streams_checked(|s| stream_eq(s, cur_stream));
    }

    fn note_synced_streams_checked(&mut self, is_synced: impl Fn(crate::stream::Stream) -> bool) {
        if self.gpu_fault.is_some() {
            return;
        }
        let stream_synced = |st: Option<crate::stream::Stream>| st.is_some_and(&is_synced);
        for state in &mut self.layers {
            if state.sync_forced || !state.pending_writers.is_empty() || state.index_dirty {
                continue;
            }
            let kv_eligible = state.gpu_busy
                && state.extra_streams.is_empty()
                && stream_synced(state.submitted_stream);
            let bt_eligible = state.shared_bt.gpu_read_in_flight
                && !state.shared_bt.expecting_reader
                && state.shared_bt.extra_read_streams.is_empty()
                && stream_synced(state.shared_bt.read_stream);
            if !kv_eligible && !bt_eligible {
                continue;
            }
            state.pending_readers.retain(|a| !a.is_available());
            state.submitted_writers.retain(|a| !a.is_available());
            if state.pending_readers.is_empty() && state.submitted_writers.is_empty() {
                if kv_eligible {
                    state.current_kv_views = None;
                    state.submitted_stream = None;
                    state.extra_streams.clear();
                    state.gpu_busy = false;
                }
                if bt_eligible {
                    state
                        .shared_bt
                        .pending_bt_readers
                        .retain(|a| !a.is_available());
                    if state.shared_bt.pending_bt_readers.is_empty() {
                        state.shared_bt.clear_gpu_read_in_flight();
                    }
                }
            }
        }
    }

    /// Run a checked active-stream synchronization BEFORE polling `is_available()`
    /// on any handle so a failed async Metal command buffer (which still signals
    /// events on `MTLCommandBufferStatusError`) cannot clear `gpu_busy`. Layers
    /// whose work ran on a different stream or across multiple streams remain
    /// `gpu_busy` so callers fall back to full multi-stream `sync_all_layers_gpu`.
    ///
    /// Returns `Ok(true)` when every layer is GPU-quiescent after the check, or
    /// `Ok(false)` when at least one layer remains GPU-busy and requires a full
    /// multi-stream `sync_all_layers_gpu`.
    fn confirm_submitted_gpu_completed_checked_with_sync<F>(
        &mut self,
        context: &str,
        sync_active: F,
    ) -> Result<bool>
    where
        F: FnOnce(&str) -> Result<()>,
    {
        self.check_gpu_fault("SsdKvPool::confirm_submitted_gpu_completed_checked")?;
        if !self.any_layer_gpu_busy() {
            return Ok(true);
        }
        let cur_stream = active_gpu_stream();
        let any_eligible = self.layers.iter().any(|s| {
            !s.sync_forced
                && s.pending_writers.is_empty()
                && !s.index_dirty
                && ((s.extra_streams.is_empty()
                    && s.submitted_stream
                        .is_some_and(|st| stream_eq(st, cur_stream)))
                    || (s.shared_bt.gpu_read_in_flight
                        && s.shared_bt.extra_read_streams.is_empty()
                        && s.shared_bt
                            .read_stream
                            .is_some_and(|st| stream_eq(st, cur_stream))))
        });
        if !any_eligible {
            return Ok(false);
        }
        let t_sync = Instant::now();
        if let Err(err) = sync_active(context) {
            self.latch_gpu_fault(&err);
            return Err(err);
        }
        self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
        self.stats.gpu_sync_micros = self
            .stats
            .gpu_sync_micros
            .saturating_add(t_sync.elapsed().as_micros() as u64);
        for state in &mut self.layers {
            if !state.sync_forced && state.pending_writers.is_empty() && !state.index_dirty {
                let kv_eligible = state.extra_streams.is_empty()
                    && state
                        .submitted_stream
                        .is_some_and(|st| stream_eq(st, cur_stream));
                let bt_eligible = state.shared_bt.gpu_read_in_flight
                    && state.shared_bt.extra_read_streams.is_empty()
                    && state
                        .shared_bt
                        .read_stream
                        .is_some_and(|st| stream_eq(st, cur_stream));
                if kv_eligible || bt_eligible {
                    state.pending_readers.retain(|a| !a.is_available());
                    state.submitted_writers.retain(|a| !a.is_available());
                    if state.pending_readers.is_empty() && state.submitted_writers.is_empty() {
                        if kv_eligible {
                            state.current_kv_views = None;
                            state.submitted_stream = None;
                            state.extra_streams.clear();
                            state.gpu_busy = false;
                        }
                        if bt_eligible {
                            state
                                .shared_bt
                                .pending_bt_readers
                                .retain(|a| !a.is_available());
                            if state.shared_bt.pending_bt_readers.is_empty() {
                                state.shared_bt.clear_gpu_read_in_flight();
                            }
                        }
                    }
                }
            }
        }
        Ok(!self.any_layer_gpu_busy())
    }

    /// Confirm submitted GPU writers/readers completed cleanly on the active
    /// GPU stream via a checked active-stream sync before polling
    /// `is_available()` and clearing `gpu_busy`.
    ///
    /// Returns `Ok(true)` when every layer is GPU-quiescent after the check, or
    /// `Ok(false)` when at least one layer remains GPU-busy.
    pub fn confirm_submitted_gpu_completed_checked(&mut self, context: &str) -> Result<bool> {
        self.confirm_submitted_gpu_completed_checked_with_sync(
            context,
            crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked,
        )
    }

    /// Confirm every layer is error-free and GPU-quiescent before committing a
    /// full-accept draft state without `rollback_to_len`. Uses the fast
    /// active-stream checked sync when all layers ran on the active stream, and
    /// falls back to a full multi-stream checked barrier if any layer remains
    /// GPU-busy (e.g. cross-stream writes, `sync_forced`, or unsubmitted ops).
    pub fn ensure_all_layers_gpu_quiescent_checked(&mut self, context: &str) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::ensure_all_layers_gpu_quiescent_checked")?;
        if !self.confirm_submitted_gpu_completed_checked(context)? && self.any_layer_gpu_busy() {
            self.sync_all_layers_gpu(false, context)?;
        }
        Ok(())
    }

    /// Synchronize all GPU streams and evaluate any pending/submitted layer
    /// writers/readers during a draft commit whose verify `logits` have not
    /// been evaluated yet. Latches `gpu_fault` on any failure so a consumed
    /// Metal stream error can never leave `SsdKvPool` unpoisoned, and marks
    /// all layers quiescent so the subsequent full-accept or rollback path
    /// performs zero redundant GPU syncs.
    pub fn sync_all_layers_for_commit(&mut self, context: &str) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::sync_all_layers_for_commit")?;
        #[cfg(feature = "test-hooks")]
        if let Some(msg) = self.injected_commit_sync_error.take() {
            let err = Error::from_reason(msg);
            self.latch_gpu_fault(&err);
            return Err(err);
        }
        self.sync_all_layers_gpu(false, context)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn confirm_submitted_gpu_completed_with_injected_sync_error_for_test(
        &mut self,
        err: &str,
    ) -> Result<bool> {
        self.confirm_submitted_gpu_completed_checked_with_sync(
            "qwen4::ssd_kv::confirm_submitted_gpu_completed_injected_sync_error_for_test",
            |_| Err(Error::from_reason(err.to_string())),
        )
    }

    /// Evaluate all pending GPU write arrays across all layers.
    pub fn eval_pending_gpu_writes(&mut self) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::eval_pending_gpu_writes")?;
        let arrays = self.pending_gpu_write_arrays();
        if !arrays.is_empty() {
            let refs: Vec<&MxArray> = arrays.iter().collect();
            if let Err(err) = MxArray::eval_arrays(&refs) {
                self.latch_gpu_fault(&err);
                return Err(err);
            }
        }
        self.mark_pending_gpu_writes_submitted();
        Ok(())
    }

    /// Discard pending GPU write/reader graphs on an error abort path.
    ///
    /// Preserves `submitted_stream`, `extra_streams`, `shared_bt.read_stream`,
    /// and `shared_bt.extra_read_streams` so the next multi-stream
    /// synchronization still checks every stream that touched the pool before
    /// clearing `gpu_busy`.
    pub fn discard_pending_gpu_writes(&mut self) {
        for state in &mut self.layers {
            if state.gpu_busy
                || state.submitted_stream.is_some()
                || !state.extra_streams.is_empty()
                || state.shared_bt.gpu_read_in_flight
                || state.shared_bt.read_stream.is_some()
                || !state.shared_bt.extra_read_streams.is_empty()
                || !state.pending_writers.is_empty()
                || !state.submitted_writers.is_empty()
                || !state.pending_readers.is_empty()
                || state.index_dirty
            {
                state.sync_forced = true;
                state.gpu_busy = true;
            }
            state.pending_writers.clear();
            state.submitted_writers.clear();
            state.pending_readers.clear();
            state.current_kv_views = None;
            state.shared_bt.reader_recorded = false;
            state.shared_bt.expecting_reader = false;
            state.shared_bt.pending_bt_readers.clear();
            if state.index_dirty {
                state.index_array = None;
                state.index_dirty = false;
            }
        }
    }

    /// Sync GPU streams across all layers and drain async write-behind without
    /// zeroing Metal planes, clearing `index_array` views, clearing `tokens`, or
    /// mutating layer tables.
    pub fn quiesce_for_reset(&mut self) -> Result<()> {
        self.invalidate_inflight_prefetches();
        self.sync_all_layers_gpu(false, "qwen4::ssd_kv::quiesce")?;
        self.writer.drain()
    }

    /// Sync GPU and drain async write-behind via [`Self::quiesce_for_reset`],
    /// then re-check `check_cancelled` BEFORE zeroing Metal planes or resetting
    /// tokens and layer tables.
    ///
    /// Returns:
    /// - `Ok(SsdKvResetOutcome::Reset)` when the reset committed cleanly.
    /// - `Ok(SsdKvResetOutcome::Cancelled(err))` when `check_cancelled` tripped
    ///   before destructive zeroing; `planes`, `tokens`, `layers`, and
    ///   `index_array` views remain completely untouched for the current owner.
    /// - `Err(err)` when GPU sync or `writer.drain()` failed (e.g. sticky
    ///   background `pwrite` error).
    pub fn reset_cancellable<F: Fn() -> Result<()>>(
        &mut self,
        check_cancelled: F,
    ) -> Result<SsdKvResetOutcome> {
        if let Err(cancel_err) = check_cancelled() {
            return Ok(SsdKvResetOutcome::Cancelled(cancel_err));
        }
        self.quiesce_for_reset()?;
        if let Err(cancel_err) = check_cancelled() {
            return Ok(SsdKvResetOutcome::Cancelled(cancel_err));
        }
        for state in &mut self.layers {
            state.index_array = None;
            state.mark_meta_full_sync(true);
        }
        if self.layer_prefill.is_some() || !self.planes.has_all_normal_kv_planes() {
            let planes_mut = Arc::get_mut(&mut self.planes).ok_or_else(|| {
                Error::from_reason(
                    "SsdKvPool::reset: planes still referenced externally while restoring normal KV planes"
                        .to_string(),
                )
            })?;
            let target_seq_id = match self.layer_prefill {
                Some(LayerPrefillPhase::Active(ref lp)) => lp.seq_id,
                Some(LayerPrefillPhase::WarmIncomplete(id)) => id,
                None => PRIMARY_SEQ_ID,
            };
            // Transition out of `Active(...)` BEFORE `exit_layer_prefill()` drops
            // `prefill_window` so an allocation failure never leaves window ops
            // thinking the dropped prefill window is still active.
            self.layer_prefill = Some(LayerPrefillPhase::WarmIncomplete(target_seq_id));
            let exit_res = planes_mut.exit_layer_prefill().map_err(Error::from_reason);
            self.sync_live_allocated_bytes();
            exit_res?;
            self.layer_prefill = None;
        }
        // SAFETY: `quiesce_for_reset` completed all GPU work across every layer
        // and drained async write-behind, all `index_array` views were dropped,
        // and `&mut self` guarantees no `ReadPool` job or other CPU thread
        // accesses `self.planes`.
        if let Err(err) = unsafe { self.planes.zero_all() } {
            let msg = format!("SsdKvPool::reset_cancellable: device clear failed: {err}");
            self.planes_corrupted = true;
            self.writer.mark_unusable(msg.clone());
            return Err(Error::from_reason(msg));
        }
        self.reset_all_seq_state();
        self.layer_residency_price.fill(0.0);
        let hot = self.hot_slots;
        for state in &mut self.layers {
            state.reset(hot);
        }
        self.sync_live_allocated_bytes();
        self.stats.layer_prices.fill(0.0);
        self.gpu_fault = None;
        #[cfg(feature = "test-hooks")]
        {
            self.injected_commit_sync_error = None;
            self.injected_stream_sync_error = None;
            self.last_install_staged_scale_read_ops = 0;
        }
        Ok(SsdKvResetOutcome::Reset)
    }

    /// Sync GPU, drain async write-behind, zero all Metal planes, and reset all
    /// layer tables and tokens for reuse on a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        match self.reset_cancellable(|| Ok(()))? {
            SsdKvResetOutcome::Reset => Ok(()),
            SsdKvResetOutcome::Cancelled(err) => Err(err),
        }
    }

    // ------------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------------

    fn check_gpu_fault(&self, op: &str) -> Result<()> {
        if let Some(reason) = &self.gpu_fault {
            return Err(Error::from_reason(format!(
                "{op}: SsdKvPool is poisoned by an earlier GPU sync failure ({reason}); reset the pool before reusing it"
            )));
        }
        Ok(())
    }

    pub(super) fn latch_gpu_fault(&mut self, err: &Error) {
        if self.gpu_fault.is_none() {
            self.gpu_fault = Some(err.reason.clone());
        }
    }

    fn validate_layer(&self, layer: usize, ctx: &str) -> Result<()> {
        if self.planes_corrupted {
            return Err(Error::from_reason(format!(
                "{ctx}: SsdKvPool planes corrupted after failed device clear"
            )));
        }
        if layer >= self.layers.len() {
            return Err(Error::from_reason(format!(
                "{ctx}: layer {layer} out of range (num_layers = {})",
                self.layers.len()
            )));
        }
        Ok(())
    }

    #[inline]
    fn layer_is_gpu_busy(&self, layer: usize) -> bool {
        let st = &self.layers[layer];
        st.gpu_busy
            || st.sync_forced
            || st.submitted_stream.is_some()
            || !st.extra_streams.is_empty()
            || st.shared_bt.gpu_read_in_flight
            || st.shared_bt.read_stream.is_some()
            || !st.shared_bt.extra_read_streams.is_empty()
            || !st.pending_writers.is_empty()
            || !st.pending_readers.is_empty()
            || !st.submitted_writers.is_empty()
            || st.index_dirty
    }

    #[inline]
    pub(super) fn any_layer_gpu_busy(&self) -> bool {
        (0..self.layers.len()).any(|l| self.layer_is_gpu_busy(l))
    }

    fn synchronize_recorded_and_gpu_streams_checked(
        &mut self,
        streams: &[crate::stream::Stream],
        context: &str,
    ) -> Result<()> {
        // Explicitly check every recorded stream that differs from the
        // generation and active default streams so an uncached base stream
        // (when `BASE_GPU_STREAM` was never populated on this thread) or custom
        // stream is still synchronized and error-checked before clearing
        // `gpu_busy`. Drain every recorded stream and the standard GPU streams
        // without short-circuiting on the first error so no stream is left
        // holding pool buffers if a caller tears down the pool after failure.
        let default_dev = crate::accelerator::default_stream_device();
        let generation = crate::stream::Stream::generation();
        let current_default = crate::stream::Stream::default(default_dev);
        let mut first_err: Option<Error> = None;
        for &stream in streams {
            if stream_eq(stream, generation) || stream_eq(stream, current_default) {
                continue;
            }
            #[cfg(feature = "test-hooks")]
            if let Some((_, msg)) = self
                .injected_stream_sync_error
                .as_ref()
                .filter(|(idx, _)| *idx == stream.inner.index)
                .cloned()
            {
                self.injected_stream_sync_error = None;
                let err = Error::from_reason(msg);
                self.latch_gpu_fault(&err);
                if first_err.is_none() {
                    first_err = Some(err);
                }
                continue;
            }
            if let Err(err) = crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                stream, context,
            ) {
                self.latch_gpu_fault(&err);
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        if let Some(err) = first_err {
            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(context);
            return Err(err);
        }
        if let Err(err) =
            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(context)
        {
            self.latch_gpu_fault(&err);
            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(context);
            return Err(err);
        }
        Ok(())
    }

    fn sync_all_layers_gpu(&mut self, clear_index_arrays: bool, context: &str) -> Result<()> {
        let t_sync = Instant::now();
        let mut to_eval: Vec<MxArray> = Vec::new();
        for state in &self.layers {
            for arr in state
                .pending_writers
                .iter()
                .chain(state.submitted_writers.iter())
                .chain(state.pending_readers.iter())
            {
                if !arr.is_available() {
                    to_eval.push(arr.clone());
                }
            }
            if state.index_dirty
                && let Some(idx_arr) = &state.index_array
                && !idx_arr.is_available()
            {
                to_eval.push(idx_arr.clone());
            }
        }
        if !to_eval.is_empty() {
            let refs: Vec<&MxArray> = to_eval.iter().collect();
            if let Err(err) = MxArray::eval_arrays(&refs) {
                self.latch_gpu_fault(&err);
                return Err(err);
            }
        }
        let streams = collect_recorded_streams(&self.layers);
        self.synchronize_recorded_and_gpu_streams_checked(&streams, context)?;
        self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
        self.stats.gpu_sync_micros = self
            .stats
            .gpu_sync_micros
            .saturating_add(t_sync.elapsed().as_micros() as u64);
        for state in &mut self.layers {
            state.pending_writers.clear();
            state.submitted_writers.clear();
            state.pending_readers.clear();
            state.current_kv_views = None;
            state.index_dirty = false;
            if clear_index_arrays {
                state.index_array = None;
            }
            state.sync_forced = false;
            state.gpu_busy = false;
            state.submitted_stream = None;
            state.extra_streams.clear();
            state.shared_bt.clear_gpu_read_in_flight();
        }
        Ok(())
    }

    fn fault_single_block_into_slot(&mut self, layer: usize, block: u32, slot: u32) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::fault_single_block_into_slot")?;
        let rec_bytes = disk_record_bytes(self.format);
        let mut rec = vec![0u8; rec_bytes];
        if self.writer.lookup_in_flight(layer, block, &mut rec)? {
            self.stats.inflight_hits = self.stats.inflight_hits.saturating_add(1);
        } else {
            let t0 = Instant::now();
            let off = self.swap_file.kv_offset(layer, block);
            self.swap_file.read_exact_at(off, &mut rec).map_err(|e| {
                Error::from_reason(format!(
                    "SsdKvPool: pread failed for partial block (layer={layer}, block={block}): {e}"
                ))
            })?;
            let elapsed_us = t0.elapsed().as_micros() as u64;
            self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(1);
            self.stats.ssd_read_blocks = self.stats.ssd_read_blocks.saturating_add(1);
            self.stats.ssd_read_bytes = self.stats.ssd_read_bytes.saturating_add(rec_bytes as u64);
            self.stats.ssd_read_micros = self.stats.ssd_read_micros.saturating_add(elapsed_us);
        }
        if self.format == SsdKvFormat::Int8 {
            let kv_arr: &[u8; SSD_KV_DISK_RECORD_BYTES] =
                rec.as_slice().try_into().map_err(|_| {
                    Error::from_reason("SsdKvPool: partial block KV buffer length mismatch")
                })?;
            let scales = self.layers[layer].scales_for_block(block as usize);
            // SAFETY: Callers (`prepare_write_blocks`, `prepare_write_single`, `prepare_write_batch`)
            // ran `sync_layer_before_cpu_touch(layer)` whenever `needs_partial_fault` holds,
            // and `&mut self` guarantees exclusive CPU access to `(layer, slot)`.
            unsafe {
                self.planes
                    .write_kv_slot_from_disk(layer, slot, kv_arr, &scales)
            }
            .map_err(Error::from_reason)
        } else {
            // SAFETY: Callers (`prepare_write_blocks`, `prepare_write_single`) ran
            // `sync_layer_before_cpu_touch(layer)` whenever `needs_partial_fault`
            // holds, and `&mut self` guarantees exclusive CPU access to `(layer, slot)`.
            unsafe {
                self.planes
                    .write_kv_slots_batch_no_compute_sync(layer, &[slot], &rec)
            }
            .map_err(Error::from_reason)
        }
    }

    fn release_unmapped_slots(&mut self, layer: usize, slots: &[u32]) {
        let state = &mut self.layers[layer];
        for &slot in slots {
            let s = slot as usize;
            debug_assert_eq!(
                state.slot_to_global[s], -1,
                "release_unmapped_slots called on mapped slot {slot}"
            );
            debug_assert_ne!(
                state.pinned[s], 1,
                "release_unmapped_slots called on pinned==1 slot {slot}"
            );
            if state.pinned[s] == 2 {
                state.reserved_count = state.reserved_count.saturating_sub(1);
            }
            state.slot_to_global[s] = -1;
            state.dirty[s] = 0;
            state.referenced[s] = 0;
            state.pinned[s] = 0;
            state.lru_remove(slot);
            state.free_slots.push(slot);
        }
    }

    /// Evict exactly `need_evict` occupied unpinned slots from `layer` using
    /// clean-first cross-sequence shared Clock or True LRU eviction, streaming
    /// evicted dirty blocks (exact 4,096 B K+V) into bounded coalesced
    /// [`WriteBehind`] sub-batches (`<= MAX_WRITE_BATCH_BLOCKS` blocks = 4 MiB)
    /// while saving exact F32 scales into `scales_sidecar`.
    ///
    /// Returns `need_evict` freshly unmapped slots (`slot_to_global == -1`,
    /// `pinned == 0`, removed from LRU and NOT pushed to `free_slots`).
    ///
    /// Caller MUST have already synced GPU work if `need_evict > 0` and pinned
    /// all blocks that must remain resident.
    fn evict_slots_for_layer(&mut self, layer: usize, need_evict: usize) -> Result<Vec<u32>> {
        self.check_gpu_fault("SsdKvPool::evict_slots_for_layer")?;
        if need_evict == 0 {
            return Ok(Vec::new());
        }
        let hot = self.hot_slots as usize;
        let mut victims: Vec<(u32, i32, bool)> = Vec::with_capacity(need_evict);
        let new_hand;

        let t_ev = Instant::now();
        let evict_policy = self.evict_policy;
        {
            let state = &mut self.layers[layer];
            let unpinned_occupied = state.unpinned_occupied();
            if unpinned_occupied < need_evict {
                return Err(Error::from_reason(format!(
                    "SsdKvPool: layer {layer} needs {need_evict} eviction slots but only {unpinned_occupied} occupied slots are unpinned"
                )));
            }

            if evict_policy == EvictPolicy::Lru {
                // Pass 1 (clean-first): scan up to `hot.min(512)` nodes from
                // `lru_tail` preferring clean (`dirty == 0`) unpinned slots.
                let clean_scan_cap = hot.min(512);
                let mut cur = state.lru_tail;
                let mut steps = 0usize;
                while victims.len() < need_evict && cur >= 0 && steps < clean_scan_cap {
                    steps += 1;
                    let s = cur as usize;
                    let prev = state.lru_prev[s];
                    if state.slot_to_global[s] >= 0 && state.pinned[s] == 0 && state.dirty[s] == 0 {
                        let old_global = state.slot_to_global[s];
                        // Sentinel `2` prevents re-selection during Pass 2 and
                        // allows clean rollback if write-behind submission fails.
                        state.pinned[s] = 2;
                        victims.push((s as u32, old_global, false));
                    }
                    cur = prev;
                }
                // Pass 2 (fallback): scan from `lru_tail` taking any unpinned
                // (`pinned == 0`) slots (skipping those already marked sentinel `2`).
                if victims.len() < need_evict {
                    let mut cur = state.lru_tail;
                    let mut steps = 0usize;
                    while victims.len() < need_evict && cur >= 0 && steps < hot {
                        steps += 1;
                        let s = cur as usize;
                        let prev = state.lru_prev[s];
                        if state.slot_to_global[s] >= 0 && state.pinned[s] == 0 {
                            let old_global = state.slot_to_global[s];
                            let was_dirty = state.dirty[s] != 0;
                            state.pinned[s] = 2;
                            victims.push((s as u32, old_global, was_dirty));
                        }
                        cur = prev;
                    }
                }
                if victims.len() < need_evict {
                    for &(slot, _, _) in &victims {
                        state.pinned[slot as usize] = 0;
                    }
                    return Err(Error::from_reason(format!(
                        "SsdKvPool: layer {layer} LRU eviction stalled (need={need_evict}, found={})",
                        victims.len()
                    )));
                }
                new_hand = state.clock_hand;
            } else {
                // Pass 1 (clean-first): bounded scan of at most `hot` steps from
                // `clock_hand` WITHOUT clearing `referenced` bits, collecting
                // unreferenced clean occupied slots (`pinned == 0 && referenced == 0 && dirty == 0`).
                let mut hand = state.clock_hand;
                let mut last_clean_next: Option<usize> = None;
                for _ in 0..hot {
                    if victims.len() >= need_evict {
                        break;
                    }
                    let next_hand = (hand + 1) % hot;
                    if state.slot_to_global[hand] >= 0
                        && state.pinned[hand] == 0
                        && state.referenced[hand] == 0
                        && state.dirty[hand] == 0
                    {
                        let old_global = state.slot_to_global[hand];
                        state.pinned[hand] = 2;
                        victims.push((hand as u32, old_global, false));
                        last_clean_next = Some(next_hand);
                    }
                    hand = next_hand;
                }
                if let Some(next_after_clean) = last_clean_next {
                    hand = next_after_clean;
                }
                // Pass 2: standard Clock sweep from `hand` for any remaining victims.
                let mut steps_without_victim = 0usize;
                while victims.len() < need_evict {
                    if steps_without_victim >= 2 * hot {
                        for &(slot, _, _) in &victims {
                            state.pinned[slot as usize] = 0;
                        }
                        return Err(Error::from_reason(format!(
                            "SsdKvPool: layer {layer} Clock eviction stalled (need={need_evict}, found={})",
                            victims.len()
                        )));
                    }
                    if state.slot_to_global[hand] >= 0 && state.pinned[hand] == 0 {
                        if state.referenced[hand] != 0 {
                            state.referenced[hand] = 0;
                            steps_without_victim += 1;
                        } else {
                            let old_global = state.slot_to_global[hand];
                            let was_dirty = state.dirty[hand] != 0;
                            state.pinned[hand] = 2;
                            victims.push((hand as u32, old_global, was_dirty));
                            steps_without_victim = 0;
                        }
                    } else {
                        steps_without_victim += 1;
                    }
                    hand = (hand + 1) % hot;
                }
                new_hand = hand;
            }
        }

        // Pack and submit dirty victims in bounded chunks (`<= max_write_batch_blocks`),
        // reserving staging budget BEFORE allocating each chunk's `Vec<u8>` so
        // live producer + queued/active write-behind memory stays <= 16 MiB.
        let mut dirty_victims: Vec<(u32, u32)> = victims
            .iter()
            .filter_map(|&(slot, old_global, was_dirty)| {
                (old_global >= 0 && was_dirty).then_some((old_global as u32, slot))
            })
            .collect();

        if !dirty_victims.is_empty() {
            dirty_victims.sort_unstable_by_key(|&(global, _)| global);
            let rec_bytes = disk_record_bytes(self.format);
            let write_batch_blocks = max_write_batch_blocks(self.format);
            let mut scales_tmp = [0.0f32; SSD_KV_SCALE_COUNT_PER_SLOT];

            for chunk in dirty_victims.chunks(write_batch_blocks) {
                let chunk_bytes_usize = chunk.len() * rec_bytes;
                let chunk_bytes = chunk_bytes_usize as u64;

                let lease = match self.writer.reserve_staging(chunk_bytes) {
                    Ok(lease) => lease,
                    Err(err) => {
                        for &(v_slot, _, _) in &victims {
                            self.layers[layer].pinned[v_slot as usize] = 0;
                        }
                        return Err(err);
                    }
                };

                let mut data = vec![0u8; chunk_bytes_usize];
                let mut blocks = Vec::with_capacity(chunk.len());
                let mut runs: Vec<WriteRun> = Vec::new();

                if self.format == SsdKvFormat::Int8 {
                    for (i, &(global, slot)) in chunk.iter().enumerate() {
                        let off = i * SSD_KV_DISK_RECORD_BYTES;
                        let kv_dst: &mut [u8; SSD_KV_DISK_RECORD_BYTES] =
                            match (&mut data[off..off + SSD_KV_DISK_RECORD_BYTES]).try_into() {
                                Ok(dst) => dst,
                                Err(_) => {
                                    for &(v_slot, _, _) in &victims {
                                        self.layers[layer].pinned[v_slot as usize] = 0;
                                    }
                                    return Err(Error::from_reason(
                                        "SsdKvPool: internal write pack mismatch",
                                    ));
                                }
                            };
                        // SAFETY: Callers synchronized GPU streams for `layer` via
                        // `sync_layer_before_cpu_touch(layer)` whenever eviction is
                        // required, and `&mut self` guarantees exclusive CPU access
                        // to `self.planes` while packing dirty victim slots.
                        if let Err(err) = unsafe {
                            self.planes
                                .read_kv_slot_to_disk(layer, slot, kv_dst, &mut scales_tmp)
                        }
                        .map_err(Error::from_reason)
                        {
                            for &(v_slot, _, _) in &victims {
                                self.layers[layer].pinned[v_slot as usize] = 0;
                            }
                            return Err(err);
                        }
                        self.layers[layer].set_scales_for_block(global as usize, &scales_tmp);
                        blocks.push(global);
                        let extend = runs
                            .last()
                            .is_some_and(|r| r.start_block.saturating_add(r.count) == global);
                        if extend {
                            if let Some(last) = runs.last_mut() {
                                last.count = last.count.saturating_add(1);
                            }
                        } else {
                            runs.push(WriteRun {
                                start_block: global,
                                count: 1,
                                data_offset: off,
                            });
                        }
                    }
                } else {
                    let slots: Vec<u32> = chunk.iter().map(|&(_, slot)| slot).collect();
                    // SAFETY: Callers synchronized GPU streams for `layer` via
                    // `sync_layer_before_cpu_touch(layer)` or `sync_all_layers_gpu`
                    // whenever eviction is required, and `&mut self` guarantees
                    // exclusive CPU access to `self.planes` while packing dirty victim slots.
                    if let Err(err) = unsafe {
                        self.planes
                            .read_kv_slots_batch_no_compute_sync(layer, &slots, &mut data)
                    }
                    .map_err(Error::from_reason)
                    {
                        for &(v_slot, _, _) in &victims {
                            self.layers[layer].pinned[v_slot as usize] = 0;
                        }
                        return Err(err);
                    }
                    for (i, &(global, _)) in chunk.iter().enumerate() {
                        let off = i * rec_bytes;
                        blocks.push(global);
                        let extend = runs
                            .last()
                            .is_some_and(|r| r.start_block.saturating_add(r.count) == global);
                        if extend {
                            if let Some(last) = runs.last_mut() {
                                last.count = last.count.saturating_add(1);
                            }
                        } else {
                            runs.push(WriteRun {
                                start_block: global,
                                count: 1,
                                data_offset: off,
                            });
                        }
                    }
                }

                let num_runs = runs.len() as u64;
                let num_blocks = blocks.len() as u64;
                let write_bytes = data.len() as u64;

                if let Err(err) = self.writer.submit_with_lease(
                    lease,
                    StagedWriteBatch {
                        layer: layer as u32,
                        data,
                        runs,
                        blocks,
                    },
                ) {
                    for &(v_slot, _, _) in &victims {
                        self.layers[layer].pinned[v_slot as usize] = 0;
                    }
                    return Err(err);
                }

                self.stats.ssd_writes = self.stats.ssd_writes.saturating_add(num_runs);
                self.stats.ssd_write_blocks =
                    self.stats.ssd_write_blocks.saturating_add(num_blocks);
                self.stats.ssd_write_bytes = self.stats.ssd_write_bytes.saturating_add(write_bytes);
            }
        }
        self.stats.evict_pack_micros = self
            .stats
            .evict_pack_micros
            .saturating_add(t_ev.elapsed().as_micros() as u64);

        // Infallible commit of evicted victim slots.
        self.layers[layer].clock_hand = new_hand;
        let mut evicted = Vec::with_capacity(need_evict);
        for (slot, old_global, was_dirty) in victims {
            if old_global >= 0 {
                let ob = old_global as usize;
                {
                    let state = &mut self.layers[layer];
                    if was_dirty {
                        state.on_disk[ob] = 1;
                    } else {
                        debug_assert_eq!(
                            state.on_disk[ob], 1,
                            "clean victim global block {ob} must already be on_disk"
                        );
                    }
                    state.global_to_slot[ob] = -1;
                    state.evicted_any = true;
                }
                self.clear_resident_bit_for_global(layer, ob, true);
                self.record_shared_bt_delta_for_global(layer, ob, -1);
                self.stats.evictions = self.stats.evictions.saturating_add(1);
            }
            let s = slot as usize;
            let state = &mut self.layers[layer];
            debug_assert!(state.slot_to_global[s] >= 0);
            state.slot_to_global[s] = -1;
            state.occupied_count -= 1;
            state.dirty[s] = 0;
            state.referenced[s] = 0;
            state.pinned[s] = 0;
            state.lru_remove(slot);
            evicted.push(slot);
        }
        Ok(evicted)
    }

    /// Allocate `count` unmapped physical slots (`slot_to_global == -1`,
    /// `pinned == 0`) for `layer` using free slots first and
    /// [`Self::evict_slots_for_layer`] for the remainder.
    ///
    /// Caller MUST have already synced GPU work if eviction is required and
    /// pinned all blocks that must remain resident.
    fn allocate_slots_for_layer(&mut self, layer: usize, count: usize) -> Result<Vec<u32>> {
        self.check_gpu_fault("SsdKvPool::allocate_slots_for_layer")?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let available_free = self.layers[layer].free_slots.len();
        let take_free = available_free.min(count);
        let need_evict = count - take_free;

        let evicted = self.evict_slots_for_layer(layer, need_evict)?;
        let mut allocated = Vec::with_capacity(count);
        {
            let state = &mut self.layers[layer];
            for _ in 0..take_free {
                if let Some(slot) = state.free_slots.pop() {
                    let s = slot as usize;
                    state.slot_to_global[s] = -1;
                    state.dirty[s] = 0;
                    state.referenced[s] = 0;
                    state.pinned[s] = 0;
                    allocated.push(slot);
                }
            }
        }
        allocated.extend(evicted);
        Ok(allocated)
    }
}

fn slabs_to_global_ranges(slabs: &[u32]) -> Vec<(u32, u32)> {
    let mut ranges: Vec<(u32, u32)> = slabs
        .iter()
        .map(|&gslab| {
            let base = gslab * (SSD_KV_SLAB_BLOCKS as u32);
            (base, base + SSD_KV_SLAB_BLOCKS as u32)
        })
        .collect();
    coalesce_global_ranges(&mut ranges);
    ranges
}

/// Coalesce a sequence's `num_blocks` across `src_slabs` -> `dst_slabs` into
/// maximal contiguous `(src_start_block, dst_start_block, count)` runs where
/// both source and destination global slabs are consecutive. Every run begins
/// on a 256-block slab boundary (`256 * 64 B == 16 KiB` aligned for scales,
/// `256 * 4 KiB == 1 MiB` aligned for KV).
fn contiguous_slab_block_runs(
    src_slabs: &[u32],
    dst_slabs: &[u32],
    num_blocks: usize,
) -> Result<Vec<(u32, u32, usize)>> {
    contiguous_unhydrated_slab_block_runs(src_slabs, dst_slabs, num_blocks, &[])
}

fn contiguous_unhydrated_slab_block_runs(
    src_slabs: &[u32],
    dst_slabs: &[u32],
    num_blocks: usize,
    already_hydrated: &[bool],
) -> Result<Vec<(u32, u32, usize)>> {
    if num_blocks == 0 {
        return Ok(Vec::new());
    }
    let used_slabs = num_blocks.div_ceil(SSD_KV_SLAB_BLOCKS);
    if src_slabs.len() < used_slabs || dst_slabs.len() < used_slabs {
        return Err(Error::from_reason(format!(
            "contiguous_slab_block_runs: need {used_slabs} slabs for {num_blocks} blocks, got src={} dst={}",
            src_slabs.len(),
            dst_slabs.len()
        )));
    }
    let mut runs = Vec::with_capacity(used_slabs);
    let mut i = 0usize;
    while i < used_slabs {
        if already_hydrated
            .get(dst_slabs[i] as usize)
            .copied()
            .unwrap_or(false)
        {
            i += 1;
            continue;
        }
        let src_start = src_slabs[i] * (SSD_KV_SLAB_BLOCKS as u32);
        let dst_start = dst_slabs[i] * (SSD_KV_SLAB_BLOCKS as u32);
        let mut count = (num_blocks - i * SSD_KV_SLAB_BLOCKS).min(SSD_KV_SLAB_BLOCKS);
        let mut last_src = src_slabs[i];
        let mut last_dst = dst_slabs[i];
        i += 1;
        while i < used_slabs
            && !already_hydrated
                .get(dst_slabs[i] as usize)
                .copied()
                .unwrap_or(false)
            && last_src.checked_add(1) == Some(src_slabs[i])
            && last_dst.checked_add(1) == Some(dst_slabs[i])
        {
            count += (num_blocks - i * SSD_KV_SLAB_BLOCKS).min(SSD_KV_SLAB_BLOCKS);
            last_src = src_slabs[i];
            last_dst = dst_slabs[i];
            i += 1;
        }
        runs.push((src_start, dst_start, count));
    }
    Ok(runs)
}

fn coalesce_global_ranges(ranges: &mut Vec<(u32, u32)>) {
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable_by_key(|&(lo, _)| lo);
    let mut write_idx = 0usize;
    for i in 1..ranges.len() {
        let (lo, hi) = ranges[i];
        if lo <= ranges[write_idx].1 {
            ranges[write_idx].1 = ranges[write_idx].1.max(hi);
        } else {
            write_idx += 1;
            ranges[write_idx] = (lo, hi);
        }
    }
    ranges.truncate(write_idx + 1);
}

fn slice_index_rows_as_bf16(plane: &MxArray, total_rows: i64, num_blocks: u32) -> Result<MxArray> {
    let sliced = plane
        .reshape(&[total_rows, SSD_KV_INDEX_DIM as i64])?
        .slice_axis(0, 0, i64::from(num_blocks))?;
    if sliced.dtype()? == DType::Uint8 {
        if num_blocks == 0 {
            return MxArray::zeros(&[0, SSD_KV_INDEX_DIM as i64], Some(DType::BFloat16));
        }
        let fp8_bytes = sliced.to_uint8()?;
        let mut bf16_bits = vec![0u16; fp8_bytes.len()];
        dequantize_fp8_index_bytes_to_bf16_bits(&fp8_bytes, &mut bf16_bits);
        MxArray::from_bfloat16(
            &bf16_bits,
            &[i64::from(num_blocks), SSD_KV_INDEX_DIM as i64],
        )
    } else {
        Ok(sliced)
    }
}

fn validate_max_tokens(max_tokens: u32, ctx: &str) -> Result<()> {
    if max_tokens == 0 || max_tokens > SSD_KV_MAX_CONTEXT_TOKENS {
        return Err(Error::from_reason(format!(
            "{ctx}: max_tokens {max_tokens} must be in 1..={SSD_KV_MAX_CONTEXT_TOKENS}"
        )));
    }
    Ok(())
}

fn validate_max_aggregate_tokens(max_aggregate_tokens: u32, ctx: &str) -> Result<()> {
    if max_aggregate_tokens == 0 || max_aggregate_tokens > SSD_KV_MAX_AGGREGATE_TOKENS {
        return Err(Error::from_reason(format!(
            "{ctx}: max_aggregate_tokens {max_aggregate_tokens} must be in 1..={SSD_KV_MAX_AGGREGATE_TOKENS}"
        )));
    }
    Ok(())
}

fn build_index_block_table(num_idx_pages: u32) -> Result<MxArray> {
    let ids: Vec<i32> = (0..num_idx_pages).map(|p| p as i32).collect();
    from_i32_cuda_pooled(&ids, &[1, i64::from(num_idx_pages)], "ssd_kv_index_bt")
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub struct TestStagingLease(#[allow(dead_code)] StagingLease);

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub struct TestWriteBehind(WriteBehind);

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
impl TestWriteBehind {
    pub fn new(num_layers: usize, max_logical_blocks: u32, num_idx_pages: u32) -> Result<Self> {
        let swap = Arc::new(SwapFile::create(
            num_layers,
            max_logical_blocks,
            num_idx_pages,
            SsdKvFormat::Int8,
            MetalDtype::BFloat16,
        )?);
        WriteBehind::new(swap).map(Self)
    }

    pub fn reserve_staging(&self, bytes: u64) -> Result<TestStagingLease> {
        self.0.reserve_staging(bytes).map(TestStagingLease)
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.0.reserved_bytes()
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn test_swap_file_create(
    num_layers: usize,
    max_logical_blocks: u32,
    num_idx_pages: u32,
) -> Result<()> {
    SwapFile::create(
        num_layers,
        max_logical_blocks,
        num_idx_pages,
        SsdKvFormat::Int8,
        MetalDtype::BFloat16,
    )
    .map(|_| ())
}

#[cfg(all(feature = "test-hooks", target_os = "macos"))]
#[doc(hidden)]
pub const TEST_SWAP_IO_ALIGN: usize = SWAP_IO_ALIGN;

#[cfg(all(feature = "test-hooks", target_os = "macos"))]
#[doc(hidden)]
pub struct TestAlignedSwapBuf(AlignedSwapBuf);

#[cfg(all(feature = "test-hooks", target_os = "macos"))]
#[doc(hidden)]
impl TestAlignedSwapBuf {
    pub fn new() -> Self {
        Self(AlignedSwapBuf::new())
    }
}

#[cfg(all(feature = "test-hooks", target_os = "macos"))]
#[doc(hidden)]
impl Default for TestAlignedSwapBuf {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(feature = "test-hooks", target_os = "macos"))]
#[doc(hidden)]
pub struct TestSwapFile(SwapFile);

#[cfg(all(feature = "test-hooks", target_os = "macos"))]
#[doc(hidden)]
impl TestSwapFile {
    pub fn create(num_layers: usize, max_logical_blocks: u32, num_idx_pages: u32) -> Result<Self> {
        SwapFile::create(
            num_layers,
            max_logical_blocks,
            num_idx_pages,
            SsdKvFormat::Int8,
            MetalDtype::BFloat16,
        )
        .map(Self)
    }

    pub fn index_area_base(&self) -> u64 {
        self.0.index_area_base
    }

    pub fn kv_offset(&self, layer: usize, block: u32) -> u64 {
        self.0.kv_offset(layer, block)
    }

    pub fn write_all_at_with_buf(
        &self,
        offset: u64,
        buf: &[u8],
        scratch: &mut TestAlignedSwapBuf,
    ) -> io::Result<()> {
        self.0.write_all_at_with_buf(offset, buf, &mut scratch.0)
    }

    pub fn read_exact_at_aligned<'a>(
        &self,
        offset: u64,
        len: usize,
        scratch: &'a mut TestAlignedSwapBuf,
    ) -> io::Result<&'a [u8]> {
        self.0.read_exact_at_aligned(offset, len, &mut scratch.0)
    }

    pub fn file_len(&self) -> io::Result<u64> {
        Ok(self.0.file.metadata()?.len())
    }

    pub fn as_raw_fd(&self) -> std::os::unix::io::RawFd {
        use std::os::unix::io::AsRawFd;
        self.0.file.as_raw_fd()
    }

    pub fn rmw_pread_count(&self) -> u64 {
        self.0.rmw_pread_count.load(Ordering::Relaxed)
    }

    pub fn reset_rmw_pread_count(&self) {
        self.0.rmw_pread_count.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_os = "macos"))]
    fn make_pattern_record(rec_bytes: usize, layer: usize, block: u32, salt: u8) -> Vec<u8> {
        (0..rec_bytes)
            .map(|i| {
                ((layer as u32)
                    .wrapping_mul(37)
                    .wrapping_add(block.wrapping_mul(17))
                    .wrapping_add((i as u32).wrapping_mul(13))
                    .wrapping_add(u32::from(salt))
                    & 0xFF) as u8
            })
            .collect()
    }

    #[test]
    fn residency_bonus_config_parses_env_values() {
        assert_eq!(
            ResidencyBonusConfig::parse(None),
            ResidencyBonusConfig::Adaptive { base_scale: 0.0 }
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("")),
            ResidencyBonusConfig::Adaptive { base_scale: 0.0 }
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("auto")),
            ResidencyBonusConfig::Adaptive { base_scale: 0.0 }
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("AUTO")),
            ResidencyBonusConfig::Adaptive { base_scale: 0.0 }
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("0")),
            ResidencyBonusConfig::Disabled
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("0.0")),
            ResidencyBonusConfig::Disabled
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("off")),
            ResidencyBonusConfig::Disabled
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("false")),
            ResidencyBonusConfig::Disabled
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("0.15")),
            ResidencyBonusConfig::Adaptive { base_scale: 0.15 }
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("-0.5")),
            ResidencyBonusConfig::Disabled
        );
    }

    #[test]
    fn max_write_batch_blocks_respects_budget_per_format() {
        for fmt in [SsdKvFormat::Int8, SsdKvFormat::Nvfp4, SsdKvFormat::Bf16] {
            let blocks = max_write_batch_blocks(fmt);
            assert!((256..=2048).contains(&blocks));
            assert!(
                (blocks as u64) * (disk_record_bytes(fmt) as u64)
                    <= SSD_KV_WRITE_STAGING_BUDGET_BYTES
            );
        }
        assert_eq!(max_write_batch_blocks(SsdKvFormat::Nvfp4), 1820);
        assert_eq!(max_write_batch_blocks(SsdKvFormat::Int8), 1024);
        assert_eq!(max_write_batch_blocks(SsdKvFormat::Bf16), 512);
    }

    #[cfg(windows)]
    #[test]
    fn windows_query_swap_available_bytes_returns_positive_and_enforces_preflight() {
        let swap = SwapFile::create(
            2,
            16,
            2,
            SsdKvFormat::Nvfp4,
            SsdKvFormat::Nvfp4.index_metal_dtype(),
        )
        .unwrap();
        let file = swap.file.as_ref().expect("SwapFile open on Windows");
        let avail = query_swap_available_bytes(file)
            .expect("GetDiskFreeSpaceExW must return Some on Windows");
        assert!(avail > 0, "expected positive free bytes, got {avail}");
        let swap_path = swap.path.clone();
        assert!(swap_path.exists());
        drop(swap);
        assert!(
            !swap_path.exists(),
            "SwapFile::drop must delete swap file on Windows"
        );

        let _guard = scoped_swap_free_space_override(Some(1));
        let err = SwapFile::create(
            2,
            16,
            2,
            SsdKvFormat::Bf16,
            SsdKvFormat::Bf16.index_metal_dtype(),
        )
        .err()
        .expect("insufficient disk space must fail SwapFile::create");
        assert!(err.reason.contains("insufficient free disk space"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_swap_file_parallel_reads_across_independent_handles() {
        for fmt in [SsdKvFormat::Nvfp4, SsdKvFormat::Bf16] {
            let rec_bytes = fmt.record_bytes();
            let swap = Arc::new(SwapFile::create(2, 32, 4, fmt, fmt.index_metal_dtype()).unwrap());
            let swap_path = swap.path.clone();
            for layer in 0..2 {
                for block in 0..32u32 {
                    let rec = make_pattern_record(rec_bytes, layer, block, 0x5A);
                    swap.write_all_at(swap.kv_offset(layer, block), &rec)
                        .unwrap();
                }
            }

            let mut threads = Vec::new();
            for tid in 0..4usize {
                let s = Arc::clone(&swap);
                threads.push(thread::spawn(move || {
                    let mut reader = WorkerReader::new();
                    let mut buf = vec![0u8; rec_bytes];
                    for round in 0..3 {
                        for layer in 0..2 {
                            for block in ((tid + round) as u32..32).step_by(4) {
                                reader
                                    .read_exact_at(&s, s.kv_offset(layer, block), &mut buf)
                                    .unwrap();
                                let expected = make_pattern_record(rec_bytes, layer, block, 0x5A);
                                assert_eq!(buf, expected);
                            }
                        }
                    }
                    reader.clear_handle();
                }));
            }
            for h in threads {
                h.join().unwrap();
            }
            drop(swap);
            assert!(
                !swap_path.exists(),
                "SwapFile temp file must be cleaned up after parallel readers drop"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_ssd_kv_swap_and_boundary_files_deleted_on_abrupt_kill() {
        use std::io::{BufRead, BufReader};
        use std::process::{Command, Stdio};
        use std::time::Duration;

        const CHILD_ENV: &str = "MLX_QWEN4_SSD_KV_CRASH_CLEANUP_CHILD";
        const TEST_NAME: &str = "models::qwen4_exp::ssd_kv::tests::windows_ssd_kv_swap_and_boundary_files_deleted_on_abrupt_kill";

        if std::env::var_os(CHILD_ENV).is_some() {
            // Child process: create both an SsdKvPool (SwapFile + WriteBehind +
            // ReadPool secondary WorkerReader handle) and a LayerBoundaryFile,
            // write non-empty bytes to both, signal readiness, and sleep until
            // abruptly terminated (`TerminateProcess` via `child.kill()`).
            let fmt = SsdKvFormat::Bf16;
            let rec_bytes = fmt.record_bytes();
            let mut pool = SsdKvPool::new_with_format(2, 4, 64, fmt).unwrap();
            for b in 0..8usize {
                for layer in 0..2usize {
                    let (_bt, mapping) = pool
                        .prepare_write_blocks(layer, b * SSD_KV_PAGE_TOKENS, SSD_KV_PAGE_TOKENS)
                        .unwrap();
                    let slot = (mapping[0] / SSD_KV_PAGE_TOKENS as i32) as u32;
                    let rec = make_pattern_record(rec_bytes, layer, b as u32, 0xA5);
                    // SAFETY: Single-threaded test with exclusive `&mut pool` and no GPU kernels.
                    unsafe { pool.planes.write_kv_slot_slice(layer, slot, &rec) }.unwrap();
                }
            }
            pool.record_tokens(&[7u32; 8 * SSD_KV_PAGE_TOKENS]).unwrap();
            pool.writer.drain().unwrap();
            // Exercise a cold SSD read so ReadPool's WorkerReader opens secondary
            // shared read handles while the primary SwapFile holds DELETE_ON_CLOSE.
            let bt = pool
                .ensure_blocks_resident_and_build_table(0, &[0, 1, 2, 3], 8)
                .unwrap();
            bt.eval();

            let boundary =
                super::super::decoder::prefill::test_create_and_write_layer_boundary_file()
                    .unwrap();

            println!("\nSSD_KV_CRASH_CHILD_READY");
            use std::io::Write;
            std::io::stdout().flush().unwrap();
            // Sleep while holding both handles alive until the parent kills us
            // (bounded at 30s so a broken parent can never orphan this child).
            for _ in 0..300 {
                std::thread::sleep(Duration::from_millis(100));
                std::hint::black_box((&pool, &boundary));
            }
            std::process::exit(2);
        }

        let temp_dir = std::env::temp_dir().join(format!(
            "mlx-qwen4-ssd-kv-crash-{}-{}",
            std::process::id(),
            Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST_NAME, "--nocapture"])
            .env(CHILD_ENV, "1")
            .env("MLX_QWEN4_SSD_KV_DIR", &temp_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();

        let stdout = child.stdout.take().unwrap();
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let mut ready = false;
        while reader.read_line(&mut line).unwrap() > 0 {
            if line.contains("SSD_KV_CRASH_CHILD_READY") {
                ready = true;
                break;
            }
            line.clear();
        }
        assert!(ready, "child process exited before signaling READY");

        let before_entries: Vec<(PathBuf, u64)> = std::fs::read_dir(&temp_dir)
            .unwrap()
            .map(|e| {
                let path = e.unwrap().path();
                let len = std::fs::metadata(&path).unwrap().len();
                (path, len)
            })
            .collect();
        assert_eq!(
            before_entries.len(),
            2,
            "expected SwapFile + LayerBoundaryFile in {}, got {:?}",
            temp_dir.display(),
            before_entries
        );
        assert!(
            before_entries.iter().all(|(_, len)| *len > 0),
            "both SwapFile and LayerBoundaryFile must have non-empty bytes written before kill: {:?}",
            before_entries
        );

        child.kill().unwrap();
        let status = child.wait().unwrap();
        assert!(
            !status.success(),
            "killed child must not report clean exit: {status}"
        );

        let remaining: Vec<PathBuf> = std::fs::read_dir(&temp_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        let _ = std::fs::remove_dir_all(&temp_dir);
        assert!(
            remaining.is_empty(),
            "expected 0 swap/boundary files after abrupt child termination, found {:?}",
            remaining
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_swap_and_boundary_files_have_private_protected_dacl_and_sparse_allocation() {
        use std::collections::BTreeSet;

        let user_sid = mlx_paged_attn::win_security::current_user_sid_string()
            .expect("current Windows process token must yield user SID");
        let mut allowed_sids = BTreeSet::new();
        allowed_sids.insert(user_sid.clone());
        allowed_sids.insert("S-1-5-18".to_string());
        allowed_sids.insert("S-1-5-32-544".to_string());

        // 1. Multi-GiB 256K virtual BF16 swap file (10 layers * 65,536 blocks * 8,192 B = 5 GiB
        //    KV region before `index_area_base`). Write a single index page past `index_area_base`
        //    so logical EOF > 5 GiB, while NTFS sparse allocation stays tiny (< 16 MiB).
        let num_layers = 10usize;
        let max_logical_blocks = SSD_KV_MAX_CONTEXT_TOKENS.div_ceil(SSD_KV_PAGE_TOKENS as u32);
        let num_idx_pages = max_logical_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE as u32);
        let swap = SwapFile::create(
            num_layers,
            max_logical_blocks,
            num_idx_pages,
            SsdKvFormat::Bf16,
            SsdKvFormat::Bf16.index_metal_dtype(),
        )
        .expect("create 256K BF16 sparse SwapFile");
        assert!(
            swap.index_area_base >= 5u64 * 1024 * 1024 * 1024,
            "expected multi-GiB KV region before index area, got {}",
            swap.index_area_base
        );

        let idx_page = vec![0x3Cu8; SsdKvFormat::Bf16.index_page_bytes()];
        swap.write_all_at(swap.index_staging_offset(0, 0), &idx_page)
            .expect("write index page past multi-GiB KV region");

        let swap_path = swap.path.clone();
        let swap_sec = mlx_paged_attn::win_security::inspect_object_security(&swap_path)
            .expect("inspect SwapFile security");
        assert_eq!(swap_sec.owner_sid, user_sid);
        assert!(
            swap_sec.dacl_protected,
            "SwapFile DACL must be protected (no inherited parent ACEs)"
        );
        assert!(
            !swap_sec.ace_sids.is_empty()
                && swap_sec
                    .ace_sids
                    .iter()
                    .all(|sid| allowed_sids.contains(sid)),
            "SwapFile DACL contains unexpected ACE SIDs: {:?} (allowed: {:?})",
            swap_sec.ace_sids,
            allowed_sids
        );

        let logical_len = std::fs::metadata(&swap_path).unwrap().len();
        assert!(
            logical_len > swap.index_area_base,
            "expected logical EOF ({logical_len}) > index_area_base ({})",
            swap.index_area_base
        );
        let allocated = mlx_paged_attn::win_security::file_allocated_bytes(&swap_path)
            .expect("query physical NTFS allocation for SwapFile");
        assert!(
            allocated < 16 * 1024 * 1024,
            "expected NTFS sparse allocation < 16 MiB for {logical_len}-byte logical SwapFile, got {allocated} bytes"
        );

        // 2. LayerBoundaryFile must also carry a protected private DACL.
        let (boundary_guard, boundary_path) =
            super::super::decoder::prefill::test_create_and_write_layer_boundary_file_with_path()
                .expect("create LayerBoundaryFile");
        let boundary_sec = mlx_paged_attn::win_security::inspect_object_security(&boundary_path)
            .expect("inspect LayerBoundaryFile security");
        assert_eq!(boundary_sec.owner_sid, user_sid);
        assert!(
            boundary_sec.dacl_protected,
            "LayerBoundaryFile DACL must be protected (no inherited parent ACEs)"
        );
        assert!(
            !boundary_sec.ace_sids.is_empty()
                && boundary_sec
                    .ace_sids
                    .iter()
                    .all(|sid| allowed_sids.contains(sid)),
            "LayerBoundaryFile DACL contains unexpected ACE SIDs: {:?} (allowed: {:?})",
            boundary_sec.ace_sids,
            allowed_sids
        );

        drop(boundary_guard);
        drop(swap);
        assert!(!swap_path.exists());
        assert!(!boundary_path.exists());
    }

    #[cfg(not(target_os = "macos"))]
    fn run_cuda_pool_lifecycle_for_format(fmt: SsdKvFormat) {
        if !SsdKvPlanes::is_supported_for(fmt) {
            return;
        }
        let rec_bytes = fmt.record_bytes();
        let num_layers = 2usize;
        let hot_slots = 4u32;
        let max_tokens = 64u32; // 16 logical blocks, 2 index pages

        let mut pool = SsdKvPool::new_with_format(num_layers, hot_slots, max_tokens, fmt).unwrap();
        assert_eq!(pool.format(), fmt);
        assert_eq!(pool.index_is_fp8(), fmt.index_is_fp8());
        if fmt.has_scales() {
            assert!(pool.opt_scale_arrays(0).unwrap().is_some());
            assert!(pool.kv_pool_arrays(0).is_ok());
        } else {
            assert!(pool.opt_scale_arrays(0).unwrap().is_none());
            assert!(pool.kv_pool_arrays(0).is_err());
            let (_k, _v, sc) = pool.kv_pool_arrays_opt(0).unwrap();
            assert!(sc.is_none());
        }

        // Write 10 logical blocks across both layers (spilling > 4 hot slots -> SSD).
        let total_blocks = 10usize;
        for b in 0..total_blocks {
            for layer in 0..num_layers {
                let (_bt, mapping) = pool
                    .prepare_write_blocks(layer, b * SSD_KV_PAGE_TOKENS, SSD_KV_PAGE_TOKENS)
                    .unwrap();
                let slot = (mapping[0] / SSD_KV_PAGE_TOKENS as i32) as u32;
                let rec = make_pattern_record(rec_bytes, layer, b as u32, 0x11);
                // SAFETY: Single-threaded test with exclusive `&mut pool` and no GPU kernels.
                unsafe { pool.planes.write_kv_slot_slice(layer, slot, &rec) }.unwrap();
            }
        }
        pool.record_tokens(&vec![42u32; total_blocks * SSD_KV_PAGE_TOKENS])
            .unwrap();
        pool.writer.drain().unwrap();

        assert!(pool.has_cold_blocks(0));
        assert!(pool.has_cold_blocks(1));
        assert!(pool.stats().evictions >= 12);
        assert_eq!(
            pool.stats().ssd_write_bytes,
            pool.stats().ssd_write_blocks * (rec_bytes as u64)
        );

        // Synchronous fault-in via `ensure_blocks_resident_and_build_table`.
        let bt0 = pool
            .ensure_blocks_resident_and_build_table(0, &[0, 1, 2, 3], total_blocks)
            .unwrap();
        bt0.eval();
        let bt0_vals = bt0.to_int32().unwrap();
        let mut readback = vec![0u8; rec_bytes];
        for b in 0..4u32 {
            let slot = bt0_vals[b as usize] as u32;
            // SAFETY: Single-threaded test with no GPU kernels running.
            unsafe { pool.planes.read_kv_slot_slice(0, slot, &mut readback) }.unwrap();
            assert_eq!(readback, make_pattern_record(rec_bytes, 0, b, 0x11));
        }
        assert_eq!(
            pool.stats().ssd_read_bytes,
            pool.stats().ssd_read_blocks * (rec_bytes as u64)
        );

        // Async ReadWave across both layers (parallel ReadPool host reads +
        // main-thread batched H2D upload inside `finish_async_prefetch_wave_layer`).
        let reqs: [(usize, &[u32]); 2] = [(0, &[4, 5, 6, 7]), (1, &[0, 1, 2, 3])];
        let mut wave = pool
            .begin_async_prefetch_wave(
                total_blocks * SSD_KV_PAGE_TOKENS,
                &reqs,
                total_blocks,
                None,
                0,
            )
            .unwrap();
        for layer in 0..num_layers {
            assert!(wave.has_pending_layer(layer));
            let fetched = pool
                .finish_async_prefetch_wave_layer(&mut wave, layer)
                .unwrap();
            assert!(fetched.is_some());
            assert!(!wave.has_pending_layer(layer));
        }
        pool.finish_async_prefetch_wave(wave).unwrap();

        for &(layer, blocks) in &reqs {
            for &b in blocks {
                let slot = pool.layers[layer].global_to_slot[b as usize];
                assert!(slot >= 0, "layer {layer} block {b} must be hot after wave");
                // SAFETY: Single-threaded test with no GPU kernels running.
                unsafe {
                    pool.planes
                        .read_kv_slot_slice(layer, slot as u32, &mut readback)
                }
                .unwrap();
                assert_eq!(readback, make_pattern_record(rec_bytes, layer, b, 0x11));
            }
        }
        assert_eq!(
            pool.stats().ssd_read_bytes,
            pool.stats().ssd_read_blocks * (rec_bytes as u64)
        );

        // Index store + readback (verifies FP8 E4M3 quantization/dequantization for Nvfp4
        // and BF16 round-trip for Bf16).
        let idx_vals: Vec<f32> = (0..(4 * SSD_KV_INDEX_DIM))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
            .collect();
        let keys = MxArray::from_float32(&idx_vals, &[4, SSD_KV_INDEX_DIM as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let written = pool.store_index_rows(0, &keys, 0).unwrap();
        written.eval();
        let got = pool.index_rows(0, 4).unwrap();
        let got_ref = pool.index_rows_ref(0, 4).unwrap();
        assert_eq!(got.dtype().unwrap(), DType::BFloat16);
        assert_eq!(got_ref.dtype().unwrap(), DType::BFloat16);
        let got_f32 = got.astype(DType::Float32).unwrap().to_float32().unwrap();
        let got_ref_f32 = got_ref
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(got_f32.as_ref(), got_ref_f32.as_ref());
        for (a, b) in got_f32.iter().zip(idx_vals.iter()) {
            assert!(
                (a - b).abs() <= 0.125,
                "index row mismatch for {fmt:?}: got {a}, expected {b}"
            );
        }

        // MFlashKV per-layer adaptive residency price convergence.
        pool.residency_bonus_cfg = ResidencyBonusConfig::Adaptive { base_scale: 0.0 };
        assert_eq!(pool.layer_residency_prices(), &[0.0, 0.0]);
        for _ in 0..8 {
            pool.update_layer_residency_price(0, 64, 1);
        }
        let p0 = pool.layer_residency_prices()[0];
        assert!(p0 > 0.5, "price[0] should rise when misses > budget: {p0}");
        let expected_q = (p0 * 4.0).round() * 0.25;
        assert!((pool.residency_bonus_for_layer(0) - expected_q).abs() < 1e-6);
        // Saturates at 2.5 under heavy sustained misses.
        for _ in 0..100 {
            pool.update_layer_residency_price(0, 128, 1);
        }
        assert!((pool.layer_residency_prices()[0] - 2.5).abs() < 1e-6);
        // Decays back to 0.0 when misses drop below budget.
        for _ in 0..200 {
            pool.update_layer_residency_price(0, 0, 1);
        }
        assert_eq!(pool.layer_residency_prices()[0], 0.0);

        // Rollback to len > 0 keeps prefix; rollback_to_len(0) resets prices.
        pool.update_layer_residency_price(0, 80, 1);
        assert!(pool.layer_residency_prices()[0] > 0.0);
        pool.rollback_to_len(8).unwrap();
        assert_eq!(pool.request_tokens().len(), 8);
        assert!(pool.is_block_available(0, 0));
        assert!(pool.is_block_available(0, 1));
        assert!(!pool.is_block_available(0, 2));

        pool.rollback_to_len(0).unwrap();
        assert_eq!(pool.request_tokens().len(), 0);
        assert_eq!(pool.layer_residency_prices(), &[0.0, 0.0]);

        // Layer-grouped prefill: prompt_tokens = 24 (6 blocks > hot_slots=4,
        // total_slots = 2 * 4 = 8 => width = 1, 2 groups of 1 layer).
        let prompt_tokens = 24usize;
        let prompt_blocks = prompt_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
        let width = pool
            .enter_layer_prefill(prompt_tokens)
            .unwrap()
            .expect("must enter layer prefill");
        assert_eq!(width, 1);
        assert!(pool.in_layer_prefill());
        pool.record_tokens(&vec![7u32; prompt_tokens]).unwrap();

        for q in 0..num_layers {
            for b in 0..prompt_blocks {
                let rec = make_pattern_record(rec_bytes, q, b as u32, 0x77);
                // SAFETY: Single-threaded test with exclusive `&mut pool`.
                unsafe { pool.planes.write_kv_slot_slice(q, b as u32, &rec) }.unwrap();
            }
            pool.flush_layer_prefill_group(q, q + 1, prompt_blocks, None)
                .unwrap();
        }
        pool.exit_layer_prefill_and_warm(prompt_blocks, None)
            .unwrap();
        assert!(!pool.in_layer_prefill());
        assert!(pool.has_normal_kv_planes());

        // Fault in all 6 blocks per layer (4 at a time since hot_slots = 4) and verify.
        for q in 0..num_layers {
            for chunk in [&[0u32, 1, 2, 3][..], &[2u32, 3, 4, 5][..]] {
                let bt = pool
                    .ensure_blocks_resident_and_build_table(q, chunk, prompt_blocks)
                    .unwrap();
                bt.eval();
                let vals = bt.to_int32().unwrap();
                for &b in chunk {
                    let slot = vals[b as usize] as u32;
                    // SAFETY: Single-threaded test with no GPU kernels running.
                    unsafe { pool.planes.read_kv_slot_slice(q, slot, &mut readback) }.unwrap();
                    assert_eq!(readback, make_pattern_record(rec_bytes, q, b, 0x77));
                }
            }
        }

        pool.reset().unwrap();
        assert_eq!(pool.request_tokens().len(), 0);
        assert_eq!(pool.layer_residency_prices(), &[0.0, 0.0]);
        let detached = pool.detach_io();
        drop(detached);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_pool_nvfp4_full_lifecycle() {
        run_cuda_pool_lifecycle_for_format(SsdKvFormat::Nvfp4);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_pool_bf16_full_lifecycle() {
        run_cuda_pool_lifecycle_for_format(SsdKvFormat::Bf16);
    }

    #[cfg(not(target_os = "macos"))]
    fn run_cuda_staging_and_hydration_for_format(fmt: SsdKvFormat) {
        if !SsdKvPlanes::is_supported_for(fmt) {
            return;
        }
        let num_layers = 2usize;
        let num_pages = 3u32;
        // 70 tokens = 2 full 32-token pages + 6 tokens in page 2 =>
        // 18 logical 4-token blocks with a partial frontier at block 17 (70 % 4 == 2).
        let seq_tokens = 70usize;
        let config = mlx_paged_attn::PagedAttentionConfig {
            num_kv_heads: 2,
            head_size: 256,
            block_size: 32,
            num_layers: num_layers as u32,
            ..Default::default()
        };
        let layout = mlx_paged_attn::PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let source_pool = mlx_paged_attn::LayerKVPool::new_with_index_dtype(
            config,
            num_pages,
            num_pages,
            fmt.metal_dtype(),
            layout,
            fmt.index_metal_dtype(),
        )
        .unwrap();
        let page_ids: Vec<u32> = (0..num_pages).collect();

        // Populate deterministic host blobs into `source_pool` and capture
        // ground-truth split 4-token records + index pages.
        let (k_blob_len, v_blob_len) = source_pool.block_blob_bytes().unwrap();
        for &pid in &page_ids {
            let blobs: Vec<(Vec<u8>, Vec<u8>)> = (0..num_layers)
                .map(|layer| {
                    let k_blob: Vec<u8> = (0..k_blob_len as usize)
                        .map(|i| ((layer * 53 + pid as usize * 29 + i * 7 + 3) & 0xFF) as u8)
                        .collect();
                    let v_blob: Vec<u8> = (0..v_blob_len as usize)
                        .map(|i| ((layer * 61 + pid as usize * 31 + i * 11 + 5) & 0xFF) as u8)
                        .collect();
                    (k_blob, v_blob)
                })
                .collect();
            let refs: Vec<(&[u8], &[u8])> = blobs
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            source_pool.write_block_all_layers(pid, &refs).unwrap();
        }

        let rec_bytes = fmt.record_bytes();
        let idx_bytes = fmt.index_page_bytes();
        let mut expected_kv = vec![vec![0u8; (num_pages as usize) * 8 * rec_bytes]; num_layers];
        let mut expected_idx = vec![vec![0u8; (num_pages as usize) * idx_bytes]; num_layers];
        for layer in 0..num_layers {
            // SAFETY: Single-threaded test with exclusive ownership of `source_pool`.
            unsafe {
                source_pool.read_pages_layer_split_4tok_batch(
                    layer,
                    &page_ids,
                    fmt,
                    &mut expected_kv[layer],
                    &mut expected_idx[layer],
                )
            }
            .unwrap();
        }

        // SAFETY: Single-threaded test with exclusive ownership of `source_pool`.
        let staging = unsafe {
            SsdKvStaging::extract_from_paged_with_format(
                &source_pool,
                &page_ids,
                seq_tokens,
                128,
                fmt,
            )
        }
        .unwrap();
        assert_eq!(staging.format(), fmt);
        drop(source_pool);

        let tokens = vec![9u32; seq_tokens];
        let mut pool = SsdKvPool::from_staging(staging, 4, tokens).unwrap();
        assert_eq!(pool.format(), fmt);
        assert!(pool.has_cold_blocks(0));

        // Partial frontier block (17) must already be pre-faulted into hot slot 0 (`dirty = 1`).
        let mut got_rec = vec![0u8; rec_bytes];
        let mut got_idx = vec![0u8; idx_bytes];
        for layer in 0..num_layers {
            assert_eq!(pool.layers[layer].global_to_slot[17], 0);
            assert_eq!(pool.layers[layer].dirty[0], 1);
            // SAFETY: Single-threaded test with no GPU kernels running.
            unsafe { pool.planes.read_kv_slot_slice(layer, 0, &mut got_rec) }.unwrap();
            assert_eq!(got_rec, expected_kv[layer][17 * rec_bytes..18 * rec_bytes]);

            for page in 0..num_pages {
                // SAFETY: Single-threaded test with no GPU kernels running.
                unsafe { pool.planes.read_index_page_slice(layer, page, &mut got_idx) }.unwrap();
                let off = (page as usize) * idx_bytes;
                assert_eq!(got_idx, expected_idx[layer][off..off + idx_bytes]);
            }

            // Fault in cold blocks 0, 5, 11, 16 and verify byte-exact match.
            let bt = pool
                .ensure_blocks_resident_and_build_table(layer, &[0, 5, 11, 16], 18)
                .unwrap();
            bt.eval();
            let vals = bt.to_int32().unwrap();
            for &b in &[0u32, 5, 11, 16] {
                let slot = vals[b as usize] as u32;
                // SAFETY: Single-threaded test with no GPU kernels running.
                unsafe { pool.planes.read_kv_slot_slice(layer, slot, &mut got_rec) }.unwrap();
                let off = (b as usize) * rec_bytes;
                assert_eq!(got_rec, expected_kv[layer][off..off + rec_bytes]);
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_staging_and_hydration_nvfp4() {
        run_cuda_staging_and_hydration_for_format(SsdKvFormat::Nvfp4);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_staging_and_hydration_bf16() {
        run_cuda_staging_and_hydration_for_format(SsdKvFormat::Bf16);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_ssd_kv_block_table_and_resident_bits_cache_invalidation() {
        if !SsdKvPlanes::is_supported_for(SsdKvFormat::Nvfp4) {
            return;
        }
        // Use 20,000 tokens (5,000 logical blocks -> 20,000 B > 16 KiB) so the
        // pooled CUDA i32 upload path is exercised alongside cache hit/invalidation.
        let mut pool = SsdKvPool::new_with_format(1, 8, 20_000, SsdKvFormat::Nvfp4).unwrap();
        let (_bt0, _) = pool.prepare_write_blocks(0, 0, 16).unwrap();
        let bt_a = pool.build_current_block_table(0, 5_000).unwrap();
        let bt_b = pool.build_current_block_table(0, 5_000).unwrap();
        assert_eq!(
            bt_a.to_int32().unwrap().as_ref(),
            bt_b.to_int32().unwrap().as_ref()
        );

        let rb_a = pool.resident_bits_array(0).unwrap();
        let rb_b = pool.resident_bits_array(0).unwrap();
        assert_eq!(
            rb_a.to_uint32().unwrap().as_ref(),
            rb_b.to_uint32().unwrap().as_ref()
        );
        assert_eq!(rb_a.to_uint32().unwrap().as_ref()[0] & 0xF, 0xF);

        // Mutating a new logical block must invalidate both caches.
        let _ = pool.prepare_write_single(0, 16).unwrap();
        let bt_c = pool.build_current_block_table(0, 5_000).unwrap();
        let bt_c_vals = bt_c.to_int32().unwrap();
        assert!(bt_c_vals.as_ref()[4] >= 0);
        let rb_c = pool.resident_bits_array(0).unwrap();
        assert_eq!(rb_c.to_uint32().unwrap().as_ref()[0] & 0x1F, 0x1F);

        // Rollback must also invalidate both caches.
        pool.rollback_to_len(8).unwrap();
        let bt_d = pool.build_current_block_table(0, 5_000).unwrap();
        assert_eq!(bt_d.to_int32().unwrap().as_ref()[2], -1);
        let rb_d = pool.resident_bits_array(0).unwrap();
        assert_eq!(rb_d.to_uint32().unwrap().as_ref()[0] & 0x1F, 0x3);
    }
}
