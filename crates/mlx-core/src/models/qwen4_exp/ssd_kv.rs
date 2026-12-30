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
pub use mlx_paged_attn::ssd_kv_planes::SsdKvFormat;
use napi::{Error, Result};
use uuid::Uuid;

use crate::array::{DType, MxArray};

/// Maximum logical context length supported by [`SsdKvPool`] (256 Ki tokens).
pub const SSD_KV_MAX_CONTEXT_TOKENS: u32 = 262_144;

/// Maximum combined producer-staging + queued/active async write-behind bytes
/// permitted at any instant (`16 MiB`).
pub const SSD_KV_WRITE_STAGING_BUDGET_BYTES: u64 = 16 * 1024 * 1024;

/// Minimum recommended hot 4-token KV slots per layer (8,192 hot tokens/layer).
pub const SSD_KV_MIN_HOT_SLOTS_PER_LAYER: u32 = 2_048;

/// Tokens per SSD KV logical block / hot slot (`4`).
pub const SSD_KV_PAGE_TOKENS: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_PAGE_TOKENS;

/// Packed byte size of one 4-token KV record (`4,160` B).
pub const SSD_KV_RECORD_BYTES: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_RECORD_BYTES;

/// Byte size of one 8-row BF16 index page (`2,048` B).
pub const SSD_KV_INDEX_PAGE_BYTES: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_PAGE_BYTES;

/// Index rows (4-token blocks) per BF16 index page (`8`).
pub const SSD_KV_INDEX_ROWS_PER_PAGE: usize =
    mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_ROWS_PER_PAGE;

#[cfg(not(feature = "test-hooks"))]
const SSD_KV_INDEX_DIM: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_DIM;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const SSD_KV_INDEX_DIM: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_DIM;
const SOURCE_PAGE_TOKENS: u32 = (SSD_KV_PAGE_TOKENS * SSD_KV_INDEX_ROWS_PER_PAGE) as u32;
const MAX_COALESCE_BLOCKS: usize = 64;

/// Maximum dirty 4-token blocks packed into a single write-behind sub-batch
/// (~4 MiB, clamped to `256..=2048` blocks, strictly `<= 16 MiB` for every format).
#[inline]
const fn max_write_batch_blocks(format: SsdKvFormat) -> usize {
    let n = (4 * 1024 * 1024) / format.record_bytes();
    if n < 256 {
        256
    } else if n > 2048 {
        2048
    } else {
        n
    }
}

const _: () = {
    assert!(max_write_batch_blocks(SsdKvFormat::Int8) > 0);
    assert!(
        (max_write_batch_blocks(SsdKvFormat::Int8) as u64)
            * (SsdKvFormat::Int8.record_bytes() as u64)
            <= SSD_KV_WRITE_STAGING_BUDGET_BYTES
    );
    assert!(
        (max_write_batch_blocks(SsdKvFormat::Nvfp4) as u64)
            * (SsdKvFormat::Nvfp4.record_bytes() as u64)
            <= SSD_KV_WRITE_STAGING_BUDGET_BYTES
    );
    assert!(
        (max_write_batch_blocks(SsdKvFormat::Bf16) as u64)
            * (SsdKvFormat::Bf16.record_bytes() as u64)
            <= SSD_KV_WRITE_STAGING_BUDGET_BYTES
    );
};

/// Chunk size (in 4-token blocks) for direct layer-prefill flush/warm transfers
/// (`flush_layer_prefill_group` and `exit_layer_prefill_and_warm`, which bypass
/// `WriteBehind`'s 16 MiB staging ring). Uses 32 MiB chunks on non-macOS (CUDA)
/// so each layer group needs ~8x fewer D2H/H2D stream synchronizations.
#[inline]
const fn prefill_transfer_chunk_blocks(format: SsdKvFormat) -> usize {
    #[cfg(target_os = "macos")]
    {
        max_write_batch_blocks(format)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let n = (32 * 1024 * 1024) / format.record_bytes();
        if n < 256 { 256 } else { n }
    }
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

/// Upload a `u32` host slice into an [`MxArray`], routing payloads `>= 16 KiB`
/// on CUDA through the persistent pinned staging ring (`sync_after_copy = true`)
/// so MLX's 16 KiB `move_to_device_memory` `encoder.synchronize()` cliff never
/// stalls the compute stream.
#[cfg(target_os = "macos")]
#[inline]
fn from_u32_cuda_pooled(data: &[u32], shape: &[i64], ctx: &'static str) -> Result<MxArray> {
    let _ = ctx;
    MxArray::from_uint32(data, shape)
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
    format: SsdKvFormat,
    max_logical_blocks: u32,
    num_idx_pages: u32,
    index_area_base: u64,
    required_bytes: u64,
}

impl SwapFile {
    fn create(
        num_layers: usize,
        max_logical_blocks: u32,
        num_idx_pages: u32,
        format: SsdKvFormat,
    ) -> Result<Self> {
        if num_layers == 0 || max_logical_blocks == 0 || num_idx_pages == 0 {
            return Err(Error::from_reason(format!(
                "SwapFile::create: invalid geometry (layers={num_layers}, max_blocks={max_logical_blocks}, idx_pages={num_idx_pages})"
            )));
        }
        let rec_bytes = format.record_bytes() as u64;
        let idx_page_bytes = format.index_page_bytes() as u64;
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
        let required_bytes = index_area_base.checked_add(idx_area_bytes).ok_or_else(|| {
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
            // 4,160-byte swap I/O (best-effort). Paired with 16 KiB-aligned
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
            format,
            max_logical_blocks,
            num_idx_pages,
            index_area_base,
            required_bytes,
        })
    }

    #[inline]
    fn record_bytes(&self) -> usize {
        self.format.record_bytes()
    }

    #[inline]
    fn kv_offset(&self, layer: usize, block: u32) -> u64 {
        ((layer as u64) * u64::from(self.max_logical_blocks) + u64::from(block))
            * (self.format.record_bytes() as u64)
    }

    #[inline]
    fn index_staging_offset(&self, layer: usize, page_idx: u32) -> u64 {
        self.index_area_base
            + ((layer as u64) * u64::from(self.num_idx_pages) + u64::from(page_idx))
                * (self.format.index_page_bytes() as u64)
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
            let got =
                pread_up_to_aligned(&self.file, aligned_start, &mut aligned_buf[..SWAP_IO_ALIGN])?;
            if got < SWAP_IO_ALIGN {
                aligned_buf[got..SWAP_IO_ALIGN].fill(0);
            }
        }
        if has_tail_rmw && (tail_page != head_page || !has_head_rmw) {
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

    fn invalidate_blocks_from(&self, min_block: u32) -> Result<()> {
        // Fast path: when no queued or actively-writing batch holds a block
        // `>= min_block` (the 99.9% case on speculative DFlash2 rollback, where
        // rolled-back draft blocks were still pinned in hot slots and never
        // evicted), skip blocking on `writer.drain()`.
        {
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
            if !state.in_flight.keys().any(|&(_, block)| block >= min_block) {
                return Ok(());
            }
        }
        self.drain()?;
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight.retain(|&(_, block), _| block < min_block);
        Ok(())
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
    // SAFETY: Callers synchronized or quiesced GPU work for `layer` before
    // dispatching `ReadPool`, `allocate_slots_for_layer` assigned strictly
    // disjoint physical slots across all runs in this `ReadJob`, and no
    // other thread accesses `(layer, slot)` until this run finishes.
    unsafe {
        planes.write_kv_slots_batch(layer, &run.slots, buf)?;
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

/// Staged on-disk migration snapshot extracted from a live [`mlx_paged_attn::LayerKVPool`]
/// with zero GPU allocation and O(1) (~35 KiB) host RAM.
///
/// The caller drops `LayerKVPool` + clears MLX's cache BEFORE calling
/// [`SsdKvPool::from_staging`] so `LayerKVPool` and [`SsdKvPlanes`] never overlap
/// in unified memory.
pub struct SsdKvStaging {
    swap_file: Arc<SwapFile>,
    format: SsdKvFormat,
    num_layers: usize,
    max_tokens: u32,
    max_logical_blocks: u32,
    num_idx_pages: u32,
    seq_tokens: usize,
    staged_idx_pages: u32,
}

impl SsdKvStaging {
    /// On-GPU / on-SSD KV storage format of this staged snapshot.
    pub fn format(&self) -> SsdKvFormat {
        self.format
    }

    /// Streams live K/V/scales and index pages from `source_pool` in `format`
    /// into a freshly created swap file BEFORE the caller drops `LayerKVPool`,
    /// polling `check_cancelled` before swap-file creation, at the start of
    /// every layer, and between page batches (<= 1 MiB host staging per batch).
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
        let num_idx_pages = max_logical_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE as u32);
        let num_blocks = seq_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
        let needed_32tok_pages = seq_tokens.div_ceil(SOURCE_PAGE_TOKENS as usize);

        if page_ids.len() < needed_32tok_pages {
            return Err(Error::from_reason(format!(
                "SsdKvStaging::extract_from_paged: page_ids len {} < needed 32-token pages {needed_32tok_pages} for seq_tokens={seq_tokens}",
                page_ids.len()
            )));
        }

        check_cancelled()?;

        let swap_file = Arc::new(SwapFile::create(
            num_layers,
            max_logical_blocks,
            num_idx_pages,
            format,
        )?);

        let rec_bytes = format.record_bytes();
        let idx_bytes = format.index_page_bytes();
        // Keep host staging <= 1 MiB across all formats (16 pages for Int8 to
        // preserve the 16-page cancel cadence, up to 32 pages for Nvfp4, 15 for Bf16).
        let max_batch_pages = match format {
            SsdKvFormat::Int8 => 16,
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

        Ok(Self {
            swap_file,
            format,
            num_layers,
            max_tokens,
            max_logical_blocks,
            num_idx_pages,
            seq_tokens,
            staged_idx_pages: needed_32tok_pages as u32,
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
    num_layers: usize,
    max_tokens: u32,
    max_logical_blocks: u32,
    num_idx_pages: u32,
    seq_tokens: usize,
    staged_idx_pages: u32,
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
        let num_idx_pages = max_logical_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE as u32);
        let swap_file = Arc::new(SwapFile::create(
            num_layers,
            max_logical_blocks,
            num_idx_pages,
            format,
        )?);
        let writer = WriteBehind::new(Arc::clone(&swap_file))?;
        let readers = ReadPool::new()?;
        Ok(Self {
            readers,
            writer,
            swap_file,
            format,
            num_layers,
            max_tokens,
            max_logical_blocks,
            num_idx_pages,
            seq_tokens: 0,
            staged_idx_pages: 0,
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
            num_layers: staging.num_layers,
            max_tokens: staging.max_tokens,
            max_logical_blocks: staging.max_logical_blocks,
            num_idx_pages: staging.num_idx_pages,
            seq_tokens: staging.seq_tokens,
            staged_idx_pages: staging.staged_idx_pages,
        })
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
    logical_to_slot: &'a [i32],
    resident_bits: &'a [u32],
    meta: &mut MetaDeviceState,
) -> (Vec<(u32, &'a [i32])>, Vec<(u32, &'a [u32])>) {
    if meta.meta_full_sync {
        return (vec![(0u32, logical_to_slot)], vec![(0u32, resident_bits)]);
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
                &logical_to_slot[run_start as usize..run_end as usize],
            ));
            run_start = b;
            run_end = b + 1;
        }
    }
    bt_runs.push((
        run_start,
        &logical_to_slot[run_start as usize..run_end as usize],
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
    logical_to_slot: Vec<i32>,
    slot_to_logical: Vec<i32>,
    resident_bits: Vec<u32>,
    on_disk: Vec<u8>,
    dirty: Vec<u8>,
    referenced: Vec<u8>,
    pinned: Vec<u8>,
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
    /// Cached `[1, total_logical_blocks]` Int32 block table for this layer on
    /// macOS unified memory; invalidated on every `logical_to_slot` mutation.
    #[cfg(target_os = "macos")]
    cached_bt: Mutex<Option<(usize, MxArray)>>,
    /// Cached `[num_words]` Uint32 residency bitmap for this layer on macOS.
    #[cfg(target_os = "macos")]
    cached_resident_bits: Mutex<Option<MxArray>>,
    /// Persistent device `bt` + `res_bits` view and delta patch list on CUDA.
    #[cfg(not(target_os = "macos"))]
    meta_device: Mutex<MetaDeviceState>,
    submitted_stream: Option<crate::stream::Stream>,
    extra_streams: Vec<crate::stream::Stream>,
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
    for state in layers {
        if let Some(stream) = state.submitted_stream
            && !streams.iter().any(|&s| stream_eq(s, stream))
        {
            streams.push(stream);
        }
        for &stream in &state.extra_streams {
            if !streams.iter().any(|&s| stream_eq(s, stream)) {
                streams.push(stream);
            }
        }
    }
    streams
}

impl LayerSlots {
    fn new(hot_slots: u32, max_logical_blocks: u32) -> Self {
        let hot = hot_slots as usize;
        let max_b = max_logical_blocks as usize;
        Self {
            logical_to_slot: vec![-1; max_b],
            slot_to_logical: vec![-1; hot],
            resident_bits: vec![0u32; max_b.div_ceil(32)],
            on_disk: vec![0; max_b],
            dirty: vec![0; hot],
            referenced: vec![0; hot],
            pinned: vec![0; hot],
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
            #[cfg(target_os = "macos")]
            cached_bt: Mutex::new(None),
            #[cfg(target_os = "macos")]
            cached_resident_bits: Mutex::new(None),
            #[cfg(not(target_os = "macos"))]
            meta_device: Mutex::new(MetaDeviceState {
                bt_view: None,
                res_view: None,
                dirty_bt_blocks: Vec::new(),
                meta_full_sync: true,
            }),
            submitted_stream: None,
            extra_streams: Vec::new(),
        }
    }

    #[inline]
    fn mark_bt_dirty_block(&mut self, block: usize) {
        #[cfg(target_os = "macos")]
        {
            let _ = block;
            *self.cached_bt.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
            *self
                .cached_resident_bits
                .get_mut()
                .unwrap_or_else(|e| e.into_inner()) = None;
        }
        #[cfg(not(target_os = "macos"))]
        {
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
    }

    #[inline]
    fn mark_meta_full_sync(&mut self, drop_views: bool) {
        #[cfg(target_os = "macos")]
        {
            let _ = drop_views;
            *self.cached_bt.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
            *self
                .cached_resident_bits
                .get_mut()
                .unwrap_or_else(|e| e.into_inner()) = None;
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

    #[inline]
    fn set_resident_bit(&mut self, block: usize) {
        self.resident_bits[block >> 5] |= 1u32 << (block & 31);
        self.mark_bt_dirty_block(block);
    }

    #[inline]
    fn clear_resident_bit(&mut self, block: usize) {
        self.resident_bits[block >> 5] &= !(1u32 << (block & 31));
        self.mark_bt_dirty_block(block);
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
        self.logical_to_slot.fill(-1);
        self.slot_to_logical.fill(-1);
        self.resident_bits.fill(0);
        self.on_disk.fill(0);
        self.dirty.fill(0);
        self.referenced.fill(0);
        self.pinned.fill(0);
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
        self.mark_meta_full_sync(true);
    }
}

/// Active zero-extra-RAM layer-grouped prefill state.
struct LayerPrefillState {
    width: usize,
    window_slots: u32,
    linear_block_table: MxArray,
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
    WarmIncomplete,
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
/// `pool_growth_lock()` BEFORE reading staged index pages and any partial
/// frontier block from the swap file.
pub struct SsdKvHydration {
    format: SsdKvFormat,
    staged_idx_pages: u32,
    seq_tokens: usize,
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

/// SSD-tiered 4-token-block KV swap pool with Clock/LRU eviction, FIFO async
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
    index_block_table: MxArray,
    tokens: Vec<u32>,
    seen_stamp: Vec<u32>,
    stamp_counter: u32,
    evict_policy: EvictPolicy,
    layer_prefill: Option<LayerPrefillPhase>,
    planes_corrupted: bool,
    layer_residency_price: Vec<f32>,
    residency_bonus_cfg: ResidencyBonusConfig,
    gpu_fault: Option<String>,
    #[cfg(feature = "test-hooks")]
    injected_commit_sync_error: Option<String>,
    #[cfg(feature = "test-hooks")]
    injected_stream_sync_error: Option<(i32, String)>,
    stats: SsdKvStats,
    last_logged_stats: SsdKvStats,
}

impl SsdKvPool {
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
        if hot_slots == 0 {
            return Err(Error::from_reason(
                "SsdKvPool::allocate_from_preflight: hot_slots must be > 0".to_string(),
            ));
        }
        if tokens.len() != preflight.seq_tokens {
            return Err(Error::from_reason(format!(
                "SsdKvPool::allocate_from_preflight: tokens len {} != preflight seq_tokens {}",
                tokens.len(),
                preflight.seq_tokens
            )));
        }

        let planes = Arc::new(
            SsdKvPlanes::new_with_format(
                preflight.num_layers,
                hot_slots,
                preflight.num_idx_pages,
                preflight.format,
            )
            .map_err(Error::from_reason)?,
        );

        let layers: Vec<LayerSlots> = (0..preflight.num_layers)
            .map(|_| LayerSlots::new(hot_slots, preflight.max_logical_blocks))
            .collect();

        let index_block_table = build_index_block_table(preflight.num_idx_pages)?;

        let hydration = (preflight.seq_tokens > 0 || preflight.staged_idx_pages > 0).then_some(
            SsdKvHydration {
                format: preflight.format,
                staged_idx_pages: preflight.staged_idx_pages,
                seq_tokens: preflight.seq_tokens,
            },
        );

        let pool = Self {
            pool_id: NEXT_SSD_KV_POOL_ID.fetch_add(1, Ordering::Relaxed),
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
            index_block_table,
            tokens,
            seen_stamp: vec![0; preflight.max_logical_blocks as usize],
            stamp_counter: 0,
            evict_policy: EvictPolicy::from_env(),
            layer_prefill: None,
            planes_corrupted: false,
            layer_residency_price: vec![0.0f32; preflight.num_layers],
            residency_bonus_cfg: ResidencyBonusConfig::from_env(),
            gpu_fault: None,
            #[cfg(feature = "test-hooks")]
            injected_commit_sync_error: None,
            #[cfg(feature = "test-hooks")]
            injected_stream_sync_error: None,
            stats: SsdKvStats::default(),
            last_logged_stats: SsdKvStats::default(),
        };
        Ok((pool, hydration))
    }

    /// Stream staged index pages and any incomplete partial frontier block from
    /// `self.swap_file` into `self.planes` and initialize `on_disk`/`evicted_any`
    /// metadata. Safe to invoke OUTSIDE `pool_growth_lock()` once
    /// [`Self::allocate_from_preflight`] has finished GPU allocation.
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

        if hydration.seq_tokens == 0 && hydration.staged_idx_pages == 0 {
            return Ok(());
        }

        const HYDRATE_IDX_BATCH_PAGES: usize = 128;
        let num_layers = self.layers.len();
        let idx_bytes = self.format.index_page_bytes();
        let rec_bytes = self.format.record_bytes();
        let staged_pages = hydration.staged_idx_pages as usize;
        let mut scratch = AlignedSwapBuf::new();
        let mut page_ids = Vec::with_capacity(HYDRATE_IDX_BATCH_PAGES.min(staged_pages));

        // Stream index pages back from the staging area in batched reads/uploads.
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

        if hydration.seq_tokens == 0 {
            return Ok(());
        }

        let num_blocks = hydration.seq_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
        if num_blocks > self.max_logical_blocks as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::hydrate_from_staging: num_blocks {num_blocks} exceeds max_logical_blocks {}",
                self.max_logical_blocks
            )));
        }
        let has_partial_frontier = !hydration.seq_tokens.is_multiple_of(SSD_KV_PAGE_TOKENS);
        let frontier_block = (hydration.seq_tokens / SSD_KV_PAGE_TOKENS) as u32;

        let mut rec_buf = vec![0u8; rec_bytes];
        for (layer, state) in self.layers.iter_mut().enumerate() {
            state.on_disk[..num_blocks].fill(1);
            if has_partial_frontier {
                // Pre-fault the incomplete frontier block into hot slot 0 (`dirty = 1`)
                // so the next appended token writes directly without a cold fault.
                let off = self.swap_file.kv_offset(layer, frontier_block);
                self.swap_file
                    .read_exact_at(off, &mut rec_buf)
                    .map_err(|e| {
                        Error::from_reason(format!(
                            "SsdKvPool::hydrate_from_staging: failed pre-faulting frontier block {frontier_block} (layer={layer}): {e}"
                        ))
                    })?;
                let slot = state.free_slots.pop().ok_or_else(|| {
                    Error::from_reason(format!(
                        "SsdKvPool::hydrate_from_staging: no free hot slot for frontier block (layer={layer})"
                    ))
                })?;
                debug_assert_eq!(slot, 0);
                // SAFETY: `self.planes` was freshly allocated and is exclusively
                // owned by `&mut self`; no GPU work or worker threads reference it.
                unsafe { self.planes.write_kv_slot_slice(layer, slot, &rec_buf) }
                    .map_err(Error::from_reason)?;
                state.logical_to_slot[frontier_block as usize] = slot as i32;
                state.slot_to_logical[slot as usize] = frontier_block as i32;
                state.set_resident_bit(frontier_block as usize);
                state.dirty[slot as usize] = 1;
                state.referenced[slot as usize] = 1;
                state.pinned[slot as usize] = 0;
                state.lru_touch(slot);
            }
            state.evicted_any = (0..num_blocks).any(|b| state.logical_to_slot[b] < 0);
        }

        Ok(())
    }

    /// Allocate Metal/CUDA [`SsdKvPlanes`] and assemble [`SsdKvPool`] from a
    /// preflighted [`SsdKvPreflight`] (swap file + workers already ready).
    pub fn from_preflight(
        preflight: SsdKvPreflight,
        hot_slots: u32,
        tokens: Vec<u32>,
    ) -> Result<Self> {
        let (mut pool, hydration) = Self::allocate_from_preflight(preflight, hot_slots, tokens)?;
        if let Some(hydration) = hydration {
            pool.hydrate_from_staging(hydration)?;
        }
        Ok(pool)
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

    /// Create a fresh zero-initialized SSD-tiered KV pool (`Int8` default).
    pub fn new(num_layers: usize, hot_slots: u32, max_tokens: u32) -> Result<Self> {
        if hot_slots == 0 {
            return Err(Error::from_reason(
                "SsdKvPool::new: hot_slots must be > 0".to_string(),
            ));
        }
        Self::new_with_format(num_layers, hot_slots, max_tokens, SsdKvFormat::Int8)
    }

    /// Construct [`SsdKvPool`] from a [`SsdKvStaging`] snapshot after the caller
    /// has dropped `LayerKVPool` and cleared MLX's cache.
    pub fn from_staging(staging: SsdKvStaging, hot_slots: u32, tokens: Vec<u32>) -> Result<Self> {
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
        Self::from_preflight(preflight, hot_slots, tokens)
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
            tokens,
            seen_stamp,
            hot_slots: _,
            max_tokens: _,
            max_logical_blocks: _,
            stamp_counter: _,
            evict_policy: _,
            layer_prefill,
            planes_corrupted: _,
            layer_residency_price: _,
            residency_bonus_cfg: _,
            gpu_fault: _,
            #[cfg(feature = "test-hooks")]
                injected_commit_sync_error: _,
            #[cfg(feature = "test-hooks")]
                injected_stream_sync_error: _,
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
        drop(swap_file);
        drop(tokens);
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
        &self.layers[layer].logical_to_slot
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layer_slot_to_logical_for_test(&self, layer: usize) -> &[i32] {
        &self.layers[layer].slot_to_logical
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
    pub fn is_gpu_faulted_for_test(&self) -> bool {
        self.gpu_fault.is_some()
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
        self.format.index_is_fp8()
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
            !state.sync_forced
                && state.extra_streams.is_empty()
                && (!state.gpu_busy
                    || state
                        .submitted_stream
                        .is_some_and(|st| stream_eq(st, cur_stream)))
                && state
                    .submitted_stream
                    .is_none_or(|st| stream_eq(st, cur_stream))
                && state.pending_writers.iter().all(MxArray::is_available)
                && state.submitted_writers.iter().all(MxArray::is_available)
                && state.pending_readers.iter().all(MxArray::is_available)
                && (!state.index_dirty
                    || state.index_array.as_ref().is_none_or(MxArray::is_available))
        })
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.planes.allocated_bytes()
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
        let nlayers = self.layers.len().min(16);
        let mut per_layer_misses = String::new();
        for l in 0..nlayers {
            let dm = cur.layer_misses[l].saturating_sub(prev.layer_misses[l]);
            let dh = cur.layer_hits[l].saturating_sub(prev.layer_hits[l]);
            if l > 0 {
                per_layer_misses.push(',');
            }
            per_layer_misses.push_str(&format!("L{l}:{dm}/{}", dm + dh));
        }
        tracing::debug!(
            "Qwen4Exp ssd_kv_phase[{label}]: hits={d_hits} inflight={d_inflight} reads={d_reads} ({d_read_blks} blks, warm={d_warm_blks} blks, {:.2} MiB, {:.2} ms, async_wait={:.2} ms) | gpu_syncs={d_syncs} ({:.2} ms) pw_syncs={d_pw_syncs} ({:.2} ms) evict_pack={:.2} ms (evicts={d_evict}, wr={d_writes}/{d_write_blks}blks) bt_build={:.2} ms | rollback={d_rb_calls} (sync={:.2} ms, drain={:.2} ms) sub_tiles={d_sub} | per_layer_miss=[{per_layer_misses}]",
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
    /// pre-write GPU sync barriers.
    fn top_up_pre_evict_headroom(&mut self, layer: usize, min_free: usize) {
        if self.gpu_fault.is_some() {
            return;
        }
        let cur_free = self.layers[layer].free_slots.len();
        if min_free == 0 || cur_free >= min_free {
            return;
        }
        let deficit = min_free - cur_free;
        let unpinned_occ = self.layers[layer]
            .slot_to_logical
            .iter()
            .zip(self.layers[layer].pinned.iter())
            .filter(|&(&l, &p)| l >= 0 && p == 0)
            .count();
        let extra = deficit.min(unpinned_occ);
        if extra > 0
            && let Ok(reserve_slots) = self.allocate_slots_for_layer(layer, cur_free + extra)
        {
            self.release_unmapped_slots(layer, &reserve_slots);
        }
    }

    fn ensure_not_warm_incomplete(&self, ctx: &str) -> Result<()> {
        if matches!(self.layer_prefill, Some(LayerPrefillPhase::WarmIncomplete)) {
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
                        debug_assert_eq!(state.slot_to_logical[s], -1);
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
    /// `None` and `self.tokens.is_empty()` (e.g., after a failed
    /// `exit_layer_prefill` / `abort_layer_prefill` under temporary OOM),
    /// attempts to self-heal by reallocating and zeroing normal KV planes.
    fn ensure_normal_kv_planes(&mut self, ctx: &str) -> Result<()> {
        match self.layer_prefill {
            Some(LayerPrefillPhase::Active(_)) => {
                return Err(Error::from_reason(format!(
                    "{ctx}: pool is in layer-prefill mode"
                )));
            }
            Some(LayerPrefillPhase::WarmIncomplete) => {
                return Err(Error::from_reason(format!(
                    "{ctx}: layer prefill warmup did not complete; call abort_layer_prefill() or reset()"
                )));
            }
            None => {}
        }
        if self.planes.has_all_normal_kv_planes() {
            return Ok(());
        }
        if self.tokens.is_empty() {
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
                state.mark_meta_full_sync(true);
            }
            if let Some(planes_mut) = Arc::get_mut(&mut self.planes) {
                planes_mut.exit_layer_prefill().map_err(|err| {
                    Error::from_reason(format!(
                        "{ctx}: failed to restore missing normal KV planes: {err}"
                    ))
                })?;
                // SAFETY: `self.tokens.is_empty()`, all views and active reader jobs
                // were cleared above, and `&mut self` guarantees exclusive CPU access.
                if let Err(err) = unsafe { planes_mut.zero_all() } {
                    let msg = format!("{ctx}: failed to clear restored KV planes: {err}");
                    self.planes_corrupted = true;
                    self.writer.mark_unusable(msg.clone());
                    return Err(Error::from_reason(msg));
                }
                return Ok(());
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

    pub fn request_tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn record_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::record_tokens")?;
        if !self.in_layer_prefill() {
            self.ensure_normal_kv_planes("SsdKvPool::record_tokens")?;
        }
        let new_len = self.tokens.len().checked_add(tokens.len()).ok_or_else(|| {
            Error::from_reason("SsdKvPool::record_tokens: token count overflow".to_string())
        })?;
        if new_len > self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::record_tokens: {new_len} exceeds max_tokens {}",
                self.max_tokens
            )));
        }
        self.tokens.extend_from_slice(tokens);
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
        let b = block as usize;
        b < self.max_logical_blocks as usize
            && (state.logical_to_slot[b] >= 0 || state.on_disk[b] != 0)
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

    /// Build a compact `[num_words]` Uint32 residency bitmap for `layer`
    /// (`bit b` is `1` iff logical block `b` is currently resident in GPU hot slots).
    pub fn resident_bits_array(&self, layer: usize) -> Result<MxArray> {
        self.validate_layer(layer, "SsdKvPool::resident_bits_array")?;
        #[cfg(target_os = "macos")]
        {
            let state = &self.layers[layer];
            {
                let guard = state
                    .cached_resident_bits
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(cached) = guard.as_ref() {
                    return Ok(cached.clone());
                }
            }
            let bits = &state.resident_bits;
            let arr = from_u32_cuda_pooled(bits, &[bits.len() as i64], "ssd_kv_resident_bits")?;
            *state
                .cached_resident_bits
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(arr.clone());
            Ok(arr)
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

    /// Enter zero-extra-RAM layer-grouped prefill mode if `prompt_tokens`
    /// spills past `hot_slots` and fits within the combined pool capacity
    /// (`num_layers * hot_slots`). Returns `Ok(Some(width))` when entered,
    /// or `Ok(None)` if the prompt already fits in `hot_slots`, exceeds
    /// `num_layers * hot_slots`, or the pool is non-empty.
    pub fn enter_layer_prefill(&mut self, prompt_tokens: usize) -> Result<Option<usize>> {
        self.check_gpu_fault("SsdKvPool::enter_layer_prefill")?;
        if self.layer_prefill.is_some() {
            return Err(Error::from_reason(
                "SsdKvPool::enter_layer_prefill: already in layer prefill mode".to_string(),
            ));
        }
        if !self.tokens.is_empty() || prompt_tokens == 0 || prompt_tokens > self.max_tokens as usize
        {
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
        let window_slots = u32::try_from(prompt_blocks).map_err(|_| {
            Error::from_reason(format!(
                "SsdKvPool::enter_layer_prefill: prompt_blocks {prompt_blocks} overflows u32"
            ))
        })?;

        self.quiesce_for_reset()?;
        self.layer_residency_price.fill(0.0);
        let hot = self.hot_slots;
        for state in &mut self.layers {
            state.reset(hot);
        }

        let Some(planes_mut) = Arc::get_mut(&mut self.planes) else {
            return Ok(None);
        };
        planes_mut
            .enter_layer_prefill(width, window_slots)
            .map_err(Error::from_reason)?;

        let linear_ids: Vec<i32> = (0..window_slots).map(|b| b as i32).collect();
        let linear_block_table = match from_i32_cuda_pooled(
            &linear_ids,
            &[1, i64::from(window_slots)],
            "ssd_kv_linear_bt",
        ) {
            Ok(bt) => bt,
            Err(err) => {
                if let Some(planes_mut) = Arc::get_mut(&mut self.planes) {
                    let _ = planes_mut.exit_layer_prefill();
                }
                return Err(err);
            }
        };

        self.layer_prefill = Some(LayerPrefillPhase::Active(LayerPrefillState {
            width,
            window_slots,
            linear_block_table,
            flushed_layers: vec![false; num_layers],
        }));
        Ok(Some(width))
    }

    /// Flush all `0..prompt_blocks` KV blocks for finished layer-prefill group
    /// `qsa_start..qsa_end` sequentially to `self.swap_file` in ~4 MiB chunks,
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
        let Some(LayerPrefillPhase::Active(ref lp)) = self.layer_prefill else {
            return Err(Error::from_reason(
                "SsdKvPool::flush_layer_prefill_group: not in layer prefill mode".to_string(),
            ));
        };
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
        }

        if prompt_blocks == 0 || qsa_start == qsa_end {
            check_prefill_cancelled(cancelled)?;
            return Ok(());
        }

        let rec_bytes = self.format.record_bytes();
        let flush_chunk_blocks = prefill_transfer_chunk_blocks(self.format);
        let chunk_cap = flush_chunk_blocks.min(prompt_blocks);
        let mut slot_ids = Vec::with_capacity(chunk_cap);
        let zero_rec = vec![0u8; rec_bytes];

        #[cfg(target_os = "macos")]
        {
            // Sequential ~4 MiB chunked `F_NOCACHE` pwrite of `0..prompt_blocks`.
            let mut pack_buf = vec![0u8; chunk_cap * rec_bytes];
            let mut swap_scratch = AlignedSwapBuf::new();

            for q in qsa_start..qsa_end {
                check_prefill_cancelled(cancelled)?;
                let mut b = 0usize;
                while b < prompt_blocks {
                    check_prefill_cancelled(cancelled)?;
                    let count = (prompt_blocks - b).min(flush_chunk_blocks);
                    let byte_len = count * rec_bytes;
                    slot_ids.clear();
                    slot_ids.extend((b..b + count).map(|s| s as u32));
                    // SAFETY: GPU streams were synchronized above, `&mut self`
                    // guarantees exclusive CPU access, and `b + count <= prompt_blocks <= window_slots`.
                    unsafe {
                        self.planes.read_kv_slots_batch_no_compute_sync(
                            q,
                            &slot_ids,
                            &mut pack_buf[..byte_len],
                        )
                    }
                    .map_err(Error::from_reason)?;
                    let file_off = self.swap_file.kv_offset(q, b as u32);
                    self.swap_file
                        .write_all_at_with_buf(file_off, &pack_buf[..byte_len], &mut swap_scratch)
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "SsdKvPool::flush_layer_prefill_group: pwrite failed (layer={q}, block={b}, count={count}): {e}"
                            ))
                        })?;
                    self.stats.ssd_writes = self.stats.ssd_writes.saturating_add(1);
                    self.stats.ssd_write_blocks =
                        self.stats.ssd_write_blocks.saturating_add(count as u64);
                    self.stats.ssd_write_bytes =
                        self.stats.ssd_write_bytes.saturating_add(byte_len as u64);
                    b += count;
                }
                self.layers[q].on_disk[..prompt_blocks].fill(1);
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            // Double-buffered 32 MiB D2H + NVMe write pipeline: while a scoped
            // writer thread writes chunk `k` to `self.swap_file`, the main thread
            // D2H-copies chunk `k+1` via `read_kv_slots_batch_no_compute_sync`.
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
                        let mut b = 0usize;
                        while b < prompt_blocks {
                            check_prefill_cancelled(cancelled)?;
                            let count = (prompt_blocks - b).min(flush_chunk_blocks);
                            let byte_len = count * rec_bytes;
                            let mut pack_buf = rx_free.recv().map_err(|_| {
                                Error::from_reason(
                                    "SsdKvPool::flush_layer_prefill_group: writer thread exited early",
                                )
                            })?;
                            slot_ids.clear();
                            slot_ids.extend((b..b + count).map(|s| s as u32));
                            // SAFETY: GPU streams were synchronized above, `&mut self`
                            // guarantees exclusive CPU access, and `b + count <= prompt_blocks <= window_slots`.
                            unsafe {
                                planes_ref.read_kv_slots_batch_no_compute_sync(
                                    q,
                                    &slot_ids,
                                    &mut pack_buf[..byte_len],
                                )
                            }
                            .map_err(Error::from_reason)?;
                            let file_off = swap_file_ref.kv_offset(q, b as u32);
                            tx_work
                                .send((q, b, byte_len, file_off, pack_buf))
                                .map_err(|_| {
                                    Error::from_reason(
                                        "SsdKvPool::flush_layer_prefill_group: writer channel closed",
                                    )
                                })?;
                            total_writes = total_writes.saturating_add(1);
                            total_write_blocks = total_write_blocks.saturating_add(count as u64);
                            total_write_bytes = total_write_bytes.saturating_add(byte_len as u64);
                            b += count;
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
                self.layers[q].on_disk[..prompt_blocks].fill(1);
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
        if let Some(LayerPrefillPhase::Active(ref mut lp)) = self.layer_prefill {
            lp.flushed_layers[qsa_start..qsa_end].fill(true);
        }
        Ok(())
    }

    /// Exit layer-grouped prefill mode (reallocating normal per-layer `hot_slots`
    /// Metal buffers) and sequentially preload a warm working set (sink blocks
    /// and most recent tail blocks, leaving headroom free slots for Turn 1 writes
    /// and marking any partial frontier block `dirty = 1`) from `self.swap_file`.
    pub fn exit_layer_prefill_and_warm(
        &mut self,
        prompt_blocks: usize,
        cancelled: Option<&AtomicBool>,
    ) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::exit_layer_prefill_and_warm")?;
        check_prefill_cancelled(cancelled)?;
        let expected_blocks = match self.layer_prefill {
            Some(LayerPrefillPhase::Active(ref lp)) => lp.window_slots as usize,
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
        if !self.tokens.is_empty()
            && self.tokens.len().div_ceil(SSD_KV_PAGE_TOKENS) != expected_blocks
        {
            return Err(Error::from_reason(format!(
                "SsdKvPool::exit_layer_prefill_and_warm: recorded tokens ({}) expect {} blocks, != window_slots {expected_blocks}",
                self.tokens.len(),
                self.tokens.len().div_ceil(SSD_KV_PAGE_TOKENS)
            )));
        }
        if prompt_blocks > self.max_logical_blocks as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::exit_layer_prefill_and_warm: prompt_blocks {prompt_blocks} > max_logical_blocks {}",
                self.max_logical_blocks
            )));
        }
        // Validate every layer flushed `0..prompt_blocks` to `self.swap_file`
        // BEFORE dropping the prefill window so a reused swap file can never
        // publish stale blocks from an earlier sequence.
        for (layer, state) in self.layers.iter().enumerate() {
            if state.on_disk[..prompt_blocks].contains(&0) {
                return Err(Error::from_reason(format!(
                    "SsdKvPool::exit_layer_prefill_and_warm: layer {layer} has unflushed blocks in 0..{prompt_blocks}"
                )));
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
        self.layer_prefill = Some(LayerPrefillPhase::WarmIncomplete);
        planes_mut
            .exit_layer_prefill()
            .map_err(Error::from_reason)?;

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
            !self.tokens.is_empty() && !self.tokens.len().is_multiple_of(SSD_KV_PAGE_TOKENS);
        let frontier_block = prompt_blocks.saturating_sub(1);

        let rec_bytes = self.format.record_bytes();
        #[cfg(target_os = "macos")]
        let warm_chunk_blocks = prefill_transfer_chunk_blocks(self.format);
        let num_layers = self.layers.len();
        let hot_u32 = self.hot_slots;

        #[cfg(target_os = "macos")]
        {
            let mut scratch = AlignedSwapBuf::new();
            let mut warm_slots = Vec::with_capacity(warm_chunk_blocks.min(budget));

            for layer in 0..num_layers {
                check_prefill_cancelled(cancelled)?;
                {
                    let state = &mut self.layers[layer];
                    state.logical_to_slot.fill(-1);
                    state.slot_to_logical.fill(-1);
                    state.resident_bits.fill(0);
                    state.dirty.fill(0);
                    state.referenced.fill(0);
                    state.pinned.fill(0);
                    state.reserved_count = 0;
                    state.free_slots.clear();
                    state.free_slots.extend((0..hot_u32).rev());
                    state.clock_hand = 0;
                    state.lru_prev.fill(-1);
                    state.lru_next.fill(-1);
                    state.lru_head = -1;
                    state.lru_tail = -1;
                    state.current_kv_views = None;
                    state.mark_meta_full_sync(false);
                }

                let ranges = [(0usize, sink_end), (tail_start, prompt_blocks)];
                let mut warm_loaded = 0usize;
                for (r_start, r_end) in ranges {
                    let mut b = r_start;
                    while b < r_end {
                        check_prefill_cancelled(cancelled)?;
                        let count = (r_end - b).min(warm_chunk_blocks);
                        let byte_len = count * rec_bytes;
                        let file_off = self.swap_file.kv_offset(layer, b as u32);
                        let t_warm = Instant::now();
                        let slice = self
                            .swap_file
                            .read_exact_at_aligned(file_off, byte_len, &mut scratch)
                            .map_err(|e| {
                                Error::from_reason(format!(
                                    "SsdKvPool::exit_layer_prefill_and_warm: pread failed (layer={layer}, block={b}, count={count}): {e}"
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
                        warm_slots.clear();
                        {
                            let state = &mut self.layers[layer];
                            for _ in 0..count {
                                let Some(slot) = state.free_slots.pop() else {
                                    break;
                                };
                                warm_slots.push(slot);
                            }
                        }
                        let load_count = warm_slots.len();
                        if load_count > 0 {
                            // SAFETY: Planes were freshly reallocated and GPU was synchronized
                            // above; `&mut self` guarantees exclusive CPU access.
                            unsafe {
                                self.planes.write_kv_slots_batch_no_compute_sync(
                                    layer,
                                    &warm_slots,
                                    &slice[..load_count * rec_bytes],
                                )
                            }
                            .map_err(Error::from_reason)?;
                            let state = &mut self.layers[layer];
                            for (i, &slot) in warm_slots.iter().enumerate() {
                                let block = b + i;
                                let s = slot as usize;
                                state.logical_to_slot[block] = slot as i32;
                                state.slot_to_logical[s] = block as i32;
                                state.set_resident_bit(block);
                                state.dirty[s] =
                                    u8::from(is_partial_frontier && block == frontier_block);
                                state.referenced[s] = 1;
                                state.pinned[s] = 0;
                                state.lru_touch(slot);
                                warm_loaded += 1;
                            }
                        }
                        b += count;
                    }
                }
                let spilled = prompt_blocks.saturating_sub(warm_loaded);
                self.layers[layer].evicted_any = spilled > 0;
                self.stats.evictions = self.stats.evictions.saturating_add(spilled as u64);
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            // Dispatch all `num_layers` sink + tail cold warmup ranges in parallel
            // via `ReadPool`, uploading each layer's KV slots + initial full `bt`
            // and `res_bits` planes via `upload_layer_to_planes_with_meta` as each
            // layer completes on NVMe.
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
                start_block: usize,
                slots: Vec<u32>,
            }
            let mut pending_chunks: Vec<WarmChunk> = Vec::new();
            let mut layer_total_chunks = vec![0usize; num_layers];

            for layer in 0..num_layers {
                let state = &mut self.layers[layer];
                state.logical_to_slot.fill(-1);
                state.slot_to_logical.fill(-1);
                state.resident_bits.fill(0);
                state.dirty.fill(0);
                state.referenced.fill(0);
                state.pinned.fill(0);
                state.reserved_count = 0;
                state.free_slots.clear();
                state.free_slots.extend((0..hot_u32).rev());
                state.clock_hand = 0;
                state.lru_prev.fill(-1);
                state.lru_next.fill(-1);
                state.lru_head = -1;
                state.lru_tail = -1;
                state.current_kv_views = None;
                state.mark_meta_full_sync(false);

                for (r_start, r_end) in ranges {
                    let mut b = r_start;
                    while b < r_end {
                        let count = (r_end - b).min(run_chunk_blocks);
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
                            start_block: b,
                            slots,
                        });
                        layer_total_chunks[layer] += 1;
                        b += load_count;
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
                        start_block: chunk.start_block as u32,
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
                            let state = &mut self.layers[layer];
                            for (i, &slot) in chunk.slots.iter().enumerate() {
                                let block = chunk.start_block + i;
                                let s = slot as usize;
                                state.logical_to_slot[block] = slot as i32;
                                state.slot_to_logical[s] = block as i32;
                                state.set_resident_bit(block);
                                state.dirty[s] =
                                    u8::from(is_partial_frontier && block == frontier_block);
                                state.referenced[s] = 1;
                                state.pinned[s] = 0;
                                state.lru_touch(slot);
                                wave_layer_blocks += 1;
                            }
                        }
                        idx += count;
                        layer_done_chunks[layer] += count;
                        layer_loaded_blocks[layer] += wave_layer_blocks;
                        let layer_complete = layer_done_chunks[layer] == layer_total_chunks[layer];

                        {
                            let state = &mut self.layers[layer];
                            if layer_complete {
                                let spilled =
                                    prompt_blocks.saturating_sub(layer_loaded_blocks[layer]);
                                state.evicted_any = spilled > 0;
                                let bt_runs = [(0u32, state.logical_to_slot.as_slice())];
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
                    let state = &mut self.layers[layer];
                    state.evicted_any = prompt_blocks > 0;
                    let bt_runs = [(0u32, state.logical_to_slot.as_slice())];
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
        Ok(())
    }

    /// Cleanly abort layer-grouped prefill on error or cancellation, restoring
    /// normal per-layer Metal buffers and resetting pool metadata so the pool
    /// is never left in a half-mutated prefill-window state. Returns `Err` if
    /// normal KV planes could not be reallocated (e.g., under OOM); pool
    /// metadata is still reset so a subsequent retry or `reset()` can recover.
    pub fn abort_layer_prefill(&mut self) -> Result<()> {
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
            self.layer_prefill = Some(LayerPrefillPhase::WarmIncomplete);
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
            state.mark_meta_full_sync(true);
        }
        let restore_res = if let Some(planes_mut) = Arc::get_mut(&mut self.planes) {
            match planes_mut.exit_layer_prefill() {
                Ok(()) => {
                    // SAFETY: Checked GPU sync succeeded above, all `MxArray` views
                    // were dropped, and `&mut self` guarantees exclusive CPU access.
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
                }
                Err(err) => {
                    tracing::warn!(
                        "SsdKvPool::abort_layer_prefill: failed to restore normal KV planes: {err}"
                    );
                    // SAFETY: Checked GPU sync succeeded above, all `MxArray` views
                    // were dropped, and `&mut self` guarantees exclusive CPU access;
                    // `zero_all` safely zeroes remaining index buffers when `kv` is `None`.
                    if let Err(zerr) = unsafe { planes_mut.zero_all() } {
                        self.planes_corrupted = true;
                        self.writer.mark_unusable(format!(
                            "SsdKvPool::abort_layer_prefill: failed to clear remaining planes: {zerr}"
                        ));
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
        self.layer_prefill = None;
        self.tokens.clear();
        self.layer_residency_price.fill(0.0);
        let hot = self.hot_slots;
        for state in &mut self.layers {
            state.reset(hot);
        }
        if restore_res.is_ok() {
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

        let mut wave_layers: Vec<Option<PendingWaveLayer>> =
            (0..num_layers).map(|_| None).collect();
        let mut all_runs: Vec<ReadRun> = Vec::new();
        let mut layer_counts: Vec<usize> = vec![0; num_layers];
        let mut layer_step_misses: Vec<(usize, usize)> = Vec::with_capacity(order.len());
        let batch_rows = write_pos_range.map_or(1, |(_, rows)| rows.max(1));
        let target_free = self.pre_evict_headroom().max(min_write_headroom);
        let rec_bytes = self.format.record_bytes();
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
            }
        }

        let build_res = (|| -> Result<()> {
            let mut synced_gpu = pre_synced;
            let mut synced_active = pre_synced;
            for req_idx in order {
                let (layer, predicted_blocks) = layer_requests[req_idx];

                self.stamp_counter = self.stamp_counter.wrapping_add(1);
                if self.stamp_counter == 0 {
                    self.seen_stamp.fill(0);
                    self.stamp_counter = 1;
                }
                let stamp = self.stamp_counter;

                let mut unique_predicted: Vec<u32> =
                    Vec::with_capacity(predicted_blocks.len().min(self.hot_slots as usize));
                for &b in predicted_blocks {
                    let bi = b as usize;
                    if bi < total_logical_blocks && self.seen_stamp[bi] != stamp {
                        self.seen_stamp[bi] = stamp;
                        unique_predicted.push(b);
                    }
                }
                let unique_count = unique_predicted.len()
                    + self.seen_stamp[w_start..w_end]
                        .iter()
                        .filter(|&&s| s != stamp)
                        .count();
                if unique_count > self.hot_slots as usize {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::begin_async_prefetch_wave: layer {layer}: {unique_count} unique blocks exceed hot_slots {}",
                        self.hot_slots
                    )));
                }

                self.unpin_layer(layer);

                let mut cold_predicted: Vec<u32> = Vec::new();
                let mut cold_writes: Vec<(u32, bool)> = Vec::new();
                let mut layer_miss_count = 0usize;
                {
                    let state = &mut self.layers[layer];
                    for &b in &unique_predicted {
                        let bi = b as usize;
                        let in_write_range = bi >= w_start && bi < w_end;
                        let slot = state.logical_to_slot[bi];
                        if slot >= 0 {
                            let s = slot as usize;
                            state.pinned[s] = 1;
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
                                cold_writes.push((b, state.on_disk[bi] != 0));
                            } else {
                                if state.on_disk[bi] == 0 {
                                    return Err(Error::from_reason(format!(
                                        "SsdKvPool::begin_async_prefetch_wave: layer {layer} logical block {b} is neither hot nor on disk"
                                    )));
                                }
                                cold_predicted.push(b);
                            }
                        }
                    }
                    for b in w_start..w_end {
                        if self.seen_stamp[b] == stamp {
                            continue;
                        }
                        let slot = state.logical_to_slot[b];
                        if slot >= 0 {
                            let s = slot as usize;
                            state.dirty[s] = 1;
                            state.pinned[s] = 1;
                            state.referenced[s] = 1;
                            state.lru_touch(slot as u32);
                        } else {
                            let needs_read =
                                b == w_start && partial_write_start && state.on_disk[b] != 0;
                            cold_writes.push((b as u32, needs_read));
                        }
                    }
                }
                layer_step_misses.push((layer, layer_miss_count));

                let total_missing = cold_predicted.len() + cold_writes.len();
                let free_now = self.layers[layer].free_slots.len();
                let needs_eviction = total_missing > free_now;
                let needs_cpu_plane_write = !cold_predicted.is_empty()
                    || cold_writes.iter().any(|&(_, needs_read)| needs_read);
                let needs_headroom_evict = free_now.saturating_sub(total_missing) < target_free;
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
                        committed: false,
                    });
                    continue;
                }

                let allocated = self.allocate_slots_for_layer(layer, total_missing)?;
                {
                    let state = &mut self.layers[layer];
                    for &slot in &allocated {
                        state.pinned[slot as usize] = 2;
                    }
                    state.reserved_count = state.reserved_count.saturating_add(allocated.len());
                }
                if needs_headroom_evict {
                    self.top_up_pre_evict_headroom(layer, target_free);
                }

                let mut mapped: Vec<(u32, u32)> = Vec::with_capacity(cold_predicted.len());
                let mut write_slots: Vec<(u32, u32)> = Vec::with_capacity(cold_writes.len());
                let mut to_load: Vec<(u32, u32)> = Vec::with_capacity(total_missing);

                for (&b, &slot) in cold_predicted.iter().zip(allocated.iter()) {
                    mapped.push((b, slot));
                    to_load.push((b, slot));
                }
                for (&(b, needs_read), &slot) in cold_writes
                    .iter()
                    .zip(allocated[cold_predicted.len()..].iter())
                {
                    write_slots.push((b, slot));
                    if needs_read {
                        to_load.push((b, slot));
                    }
                }

                let mut disk_misses: Vec<(u32, u32)> = Vec::new();
                let mut inflight_slots: Vec<u32> = Vec::new();
                let mut inflight_bytes: Vec<u8> = Vec::new();
                for &(b, slot) in &to_load {
                    match self.writer.lookup_in_flight(layer, b, &mut rec_buf) {
                        Ok(true) => {
                            inflight_slots.push(slot);
                            inflight_bytes.extend_from_slice(&rec_buf);
                            self.stats.inflight_hits = self.stats.inflight_hits.saturating_add(1);
                        }
                        Ok(false) => {
                            disk_misses.push((b, slot));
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
                    disk_misses.sort_unstable_by_key(|&(b, _)| b);
                    for &(b, slot) in &disk_misses {
                        let extend = all_runs.last().is_some_and(|r| {
                            r.layer == layer
                                && r.slots.len() < MAX_COALESCE_BLOCKS
                                && r.start_block.saturating_add(r.slots.len() as u32) == b
                        });
                        if extend {
                            if let Some(last) = all_runs.last_mut() {
                                last.slots.push(slot);
                            }
                        } else {
                            all_runs.push(ReadRun {
                                layer,
                                start_block: b,
                                slots: vec![slot],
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
    /// wall time in `stats.ssd_read_micros`, and return `Ok(Some(num_blocks))`.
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
                drop(job);
                let wait_us = t_wait.elapsed().as_micros() as u64;
                let rec_bytes = self.format.record_bytes() as u64;
                match res {
                    Ok(elapsed_us) => {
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
                            self.stats.ssd_read_micros.saturating_add(elapsed_us);
                    }
                    Err(err) => {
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
            let state = &mut self.layers[layer];
            for (b, slot) in entry.mapped {
                let s = slot as usize;
                if state.pinned[s] == 2 {
                    state.reserved_count = state.reserved_count.saturating_sub(1);
                }
                state.logical_to_slot[b as usize] = slot as i32;
                state.slot_to_logical[s] = b as i32;
                state.set_resident_bit(b as usize);
                state.dirty[s] = 0;
                state.referenced[s] = 1;
                state.pinned[s] = 1;
                state.lru_touch(slot);
            }
            for (b, slot) in entry.write_slots {
                let s = slot as usize;
                if state.pinned[s] == 2 {
                    state.reserved_count = state.reserved_count.saturating_sub(1);
                }
                state.logical_to_slot[b as usize] = slot as i32;
                state.slot_to_logical[s] = b as i32;
                state.set_resident_bit(b as usize);
                state.dirty[s] = 1;
                state.referenced[s] = 1;
                state.pinned[s] = 1;
                state.lru_touch(slot);
            }
            debug_assert_eq!(state.reserved_count, 0);
            if touched_planes {
                state.current_kv_views = None;
            }
            Ok(Some(num_blocks as usize))
        }

        #[cfg(not(target_os = "macos"))]
        {
            let t_wait = Instant::now();
            let wave_job = if num_runs > 0 {
                self.active_wave_job.clone()
            } else {
                None
            };
            let elapsed_us = if let Some(ref job) = wave_job {
                match self.readers.wait_for_wave_layer(job, layer) {
                    Ok(us) => us,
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

            // Commit `mapped` and `write_slots` into host `logical_to_slot` /
            // `resident_bits` BEFORE H2D so we can coalesce all KV slots + all
            // `bt` / `res_bits` delta patches (from both `begin_async_prefetch_wave`
            // evictions and this layer's faults/writes) into ONE single
            // `write_kv_slots_and_patch_meta(..., false)` call.
            {
                let state = &mut self.layers[layer];
                for &(b, slot) in &entry.mapped {
                    let s = slot as usize;
                    if state.pinned[s] == 2 {
                        state.reserved_count = state.reserved_count.saturating_sub(1);
                    }
                    state.logical_to_slot[b as usize] = slot as i32;
                    state.slot_to_logical[s] = b as i32;
                    state.set_resident_bit(b as usize);
                    state.dirty[s] = 0;
                    state.referenced[s] = 1;
                    state.pinned[s] = 1;
                    state.lru_touch(slot);
                }
                for &(b, slot) in &entry.write_slots {
                    let s = slot as usize;
                    if state.pinned[s] == 2 {
                        state.reserved_count = state.reserved_count.saturating_sub(1);
                    }
                    state.logical_to_slot[b as usize] = slot as i32;
                    state.slot_to_logical[s] = b as i32;
                    state.set_resident_bit(b as usize);
                    state.dirty[s] = 1;
                    state.referenced[s] = 1;
                    state.pinned[s] = 1;
                    state.lru_touch(slot);
                }
            }

            let upload_res = {
                let state = &mut self.layers[layer];
                let mut meta = state.meta_device.lock().unwrap_or_else(|e| e.into_inner());
                let (bt_runs, res_runs) = collect_meta_patch_runs(
                    &state.logical_to_slot,
                    &state.resident_bits,
                    &mut meta,
                );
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
                let state = &mut self.layers[layer];
                for &(b, slot) in entry.mapped.iter().chain(entry.write_slots.iter()) {
                    let s = slot as usize;
                    state.logical_to_slot[b as usize] = -1;
                    state.clear_resident_bit(b as usize);
                    state.slot_to_logical[s] = -1;
                    state.dirty[s] = 0;
                    state.referenced[s] = 0;
                    state.pinned[s] = 0;
                    state.lru_remove(slot);
                    state.free_slots.push(slot);
                }
                state.mark_meta_full_sync(false);
                return Err(err);
            }

            if num_runs > 0 {
                let wait_us = t_wait.elapsed().as_micros() as u64;
                let rec_bytes = self.format.record_bytes() as u64;
                self.stats.async_wait_micros = self.stats.async_wait_micros.saturating_add(wait_us);
                self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(num_runs);
                self.stats.ssd_read_blocks = self.stats.ssd_read_blocks.saturating_add(num_blocks);
                self.stats.ssd_read_bytes = self
                    .stats
                    .ssd_read_bytes
                    .saturating_add(num_blocks.saturating_mul(rec_bytes));
                self.stats.ssd_read_micros = self.stats.ssd_read_micros.saturating_add(elapsed_us);
            }

            let state = &mut self.layers[layer];
            debug_assert_eq!(state.reserved_count, 0);
            if touched_planes {
                state.current_kv_views = None;
            }
            Ok(Some(num_blocks as usize))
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

        let slot_ids: Vec<i32> = (start_block..start_block + count_u32)
            .map(|b| b as i32)
            .collect();
        let slots = MxArray::from_int32(&slot_ids, &[count])?;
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

    /// Commit a directly written BF16 index-pool handle produced in-place by
    /// `block_indexer_k_pool_store[_tail](write_plane = true)` without an extra
    /// `mlx_paged_index_store` dispatch.
    pub fn commit_native_index_write(&mut self, layer: usize, written: MxArray) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::commit_native_index_write")?;
        self.validate_layer(layer, "SsdKvPool::commit_native_index_write")?;
        self.ensure_not_warm_incomplete("SsdKvPool::commit_native_index_write")?;
        if self.format.index_is_fp8() {
            return Err(Error::from_reason(format!(
                "SsdKvPool::commit_native_index_write: direct BFloat16 index write is unsupported for {:?} FP8 index planes (layer {layer})",
                self.format
            )));
        }
        let expected_pages = i64::from(self.planes.num_idx_pages());
        let expected_rows = SSD_KV_INDEX_ROWS_PER_PAGE as i64;
        let expected_dim = SSD_KV_INDEX_DIM as i64;
        if written.ndim()? != 3
            || written.dtype()? != DType::BFloat16
            || written.shape_at(0)? != expected_pages
            || written.shape_at(1)? != expected_rows
            || written.shape_at(2)? != expected_dim
        {
            return Err(Error::from_reason(format!(
                "SsdKvPool::commit_native_index_write: expected [{expected_pages}, {expected_rows}, {expected_dim}] BFloat16 (layer {layer})"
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
        let sliced = plane
            .reshape(&[total_rows, SSD_KV_INDEX_DIM as i64])?
            .slice_axis(0, 0, i64::from(num_blocks))?;
        self.maybe_dequant_index_rows(layer, sliced)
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
        let sliced = plane
            .reshape(&[total_rows, SSD_KV_INDEX_DIM as i64])?
            .slice_axis(0, 0, i64::from(num_blocks))?;
        self.maybe_dequant_index_rows(layer, sliced)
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

        if was_gpu_busy || evaluated_any {
            for l in &mut self.layers {
                l.pending_readers.retain(|a| !a.is_available());
                l.submitted_writers.retain(|a| !a.is_available());
                if l.pending_writers.is_empty()
                    && l.pending_readers.is_empty()
                    && l.submitted_writers.is_empty()
                    && !l.index_dirty
                {
                    l.gpu_busy = false;
                    l.sync_forced = false;
                    l.submitted_stream = None;
                    l.extra_streams.clear();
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

        self.unpin_layer(layer);

        let mut missing: Vec<u32> = Vec::new();
        let needs_eviction;
        let needs_partial_fault;
        {
            let state = &mut self.layers[layer];
            for b in w_start..w_end {
                let slot = state.logical_to_slot[b];
                if slot >= 0 {
                    let s = slot as usize;
                    state.pinned[s] = 1;
                    state.referenced[s] = 1;
                    state.lru_touch(slot as u32);
                } else {
                    missing.push(b as u32);
                }
            }
            needs_eviction = missing.len() > state.free_slots.len();
            needs_partial_fault = !base.is_multiple_of(SSD_KV_PAGE_TOKENS)
                && state.logical_to_slot[w_start] < 0
                && state.on_disk[w_start] != 0;
        }

        if needs_eviction || needs_partial_fault {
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

            if needs_partial_fault {
                // `w_start` is guaranteed to be `missing[0]` because we scanned `w_start..w_end` in order.
                debug_assert_eq!(missing[0], w_start as u32);
                if let Err(err) =
                    self.fault_single_block_into_slot(layer, w_start as u32, allocated[0])
                {
                    self.release_unmapped_slots(layer, &allocated);
                    return Err(err);
                }
            }

            let state = &mut self.layers[layer];
            for (&b, &slot) in missing.iter().zip(allocated.iter()) {
                let s = slot as usize;
                state.logical_to_slot[b as usize] = slot as i32;
                state.slot_to_logical[s] = b as i32;
                state.set_resident_bit(b as usize);
                state.dirty[s] = 1;
                state.referenced[s] = 1;
                state.pinned[s] = 1;
                state.lru_touch(slot);
            }
        }

        // Mark all blocks in `w_start..w_end` (including already-resident ones) dirty/pinned/referenced.
        let mut slot_mapping = Vec::with_capacity(rows);
        {
            let state = &mut self.layers[layer];
            for b in w_start..w_end {
                let slot = state.logical_to_slot[b] as u32;
                let s = slot as usize;
                state.dirty[s] = 1;
                state.referenced[s] = 1;
                state.pinned[s] = 1;
                state.lru_touch(slot);
            }
            for pos in base..end_tok {
                let b = pos / SSD_KV_PAGE_TOKENS;
                let phys_slot = state.logical_to_slot[b];
                slot_mapping.push(
                    phys_slot * (SSD_KV_PAGE_TOKENS as i32) + (pos % SSD_KV_PAGE_TOKENS) as i32,
                );
            }
        }

        let block_table = self.build_current_block_table(layer, w_end)?;
        Ok((block_table, slot_mapping))
    }

    /// Fast 1-token write preparation path for autoregressive decode.
    /// Returns the flat physical token slot `phys_slot * 4 + (pos % 4)`.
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

        let b = pos / SSD_KV_PAGE_TOKENS;
        let tok_off = (pos % SSD_KV_PAGE_TOKENS) as i32;

        self.unpin_layer(layer);

        let existing = self.layers[layer].logical_to_slot[b];
        if existing >= 0 {
            let s = existing as usize;
            let state = &mut self.layers[layer];
            state.dirty[s] = 1;
            state.referenced[s] = 1;
            state.pinned[s] = 1;
            state.lru_touch(existing as u32);
            return Ok(existing * (SSD_KV_PAGE_TOKENS as i32) + tok_off);
        }

        let needs_eviction = self.layers[layer].free_slots.is_empty();
        let needs_partial_fault =
            !pos.is_multiple_of(SSD_KV_PAGE_TOKENS) && self.layers[layer].on_disk[b] != 0;

        if needs_eviction || needs_partial_fault {
            let t_pw = Instant::now();
            self.sync_layer_before_cpu_touch(layer)?;
            self.stats.prep_write_syncs = self.stats.prep_write_syncs.saturating_add(1);
            self.stats.prep_write_sync_micros = self
                .stats
                .prep_write_sync_micros
                .saturating_add(t_pw.elapsed().as_micros() as u64);
        }

        let allocated = self.allocate_slots_for_layer(layer, 1)?;
        let slot = allocated[0];

        if needs_partial_fault
            && let Err(err) = self.fault_single_block_into_slot(layer, b as u32, slot)
        {
            self.release_unmapped_slots(layer, &allocated);
            return Err(err);
        }

        let state = &mut self.layers[layer];
        let s = slot as usize;
        state.logical_to_slot[b] = slot as i32;
        state.slot_to_logical[s] = b as i32;
        state.set_resident_bit(b);
        state.dirty[s] = 1;
        state.referenced[s] = 1;
        state.pinned[s] = 1;
        state.lru_touch(slot);

        Ok((slot as i32) * (SSD_KV_PAGE_TOKENS as i32) + tok_off)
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

        // O(1)-clear stamp deduplication.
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
            if bi < total_logical_blocks && self.seen_stamp[bi] != stamp {
                self.seen_stamp[bi] = stamp;
                unique.push(b);
            }
        }
        if unique.len() > self.hot_slots as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::ensure_blocks_resident_and_build_table: {} unique blocks exceed hot_slots {}",
                unique.len(),
                self.hot_slots
            )));
        }

        self.unpin_layer(layer);

        let mut missing: Vec<u32> = Vec::new();
        {
            let state = &mut self.layers[layer];
            for &b in &unique {
                let slot = state.logical_to_slot[b as usize];
                if slot >= 0 {
                    let s = slot as usize;
                    state.pinned[s] = 1;
                    state.referenced[s] = 1;
                    state.lru_touch(slot as u32);
                    self.stats.hot_hits = self.stats.hot_hits.saturating_add(1);
                    if layer < self.stats.layer_hits.len() {
                        self.stats.layer_hits[layer] =
                            self.stats.layer_hits[layer].saturating_add(1);
                    }
                } else {
                    missing.push(b);
                    if layer < self.stats.layer_misses.len() {
                        self.stats.layer_misses[layer] =
                            self.stats.layer_misses[layer].saturating_add(1);
                    }
                }
            }
        }

        if !missing.is_empty() {
            // Validate every missing block actually exists on disk before touching GPU/slots.
            for &b in &missing {
                if self.layers[layer].on_disk[b as usize] == 0 {
                    return Err(Error::from_reason(format!(
                        "SsdKvPool::ensure_blocks_resident_and_build_table: layer {layer} logical block {b} is neither hot nor on disk"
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

            let rec_bytes = self.format.record_bytes();
            let mut disk_misses: Vec<(u32, u32)> = Vec::new();
            let mut inflight_slots: Vec<u32> = Vec::new();
            let mut inflight_bytes: Vec<u8> = Vec::new();
            let mut rec_buf = vec![0u8; rec_bytes];
            for (&b, &slot) in missing.iter().zip(allocated.iter()) {
                match self.writer.lookup_in_flight(layer, b, &mut rec_buf) {
                    Ok(true) => {
                        inflight_slots.push(slot);
                        inflight_bytes.extend_from_slice(&rec_buf);
                        self.stats.inflight_hits = self.stats.inflight_hits.saturating_add(1);
                    }
                    Ok(false) => {
                        disk_misses.push((b, slot));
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
                disk_misses.sort_unstable_by_key(|&(b, _)| b);
                let mut runs: Vec<ReadRun> = Vec::new();
                for &(b, slot) in &disk_misses {
                    let extend = runs.last().is_some_and(|r| {
                        r.layer == layer
                            && r.slots.len() < MAX_COALESCE_BLOCKS
                            && r.start_block.saturating_add(r.slots.len() as u32) == b
                    });
                    if extend {
                        if let Some(last) = runs.last_mut() {
                            last.slots.push(slot);
                        }
                    } else {
                        runs.push(ReadRun {
                            layer,
                            start_block: b,
                            slots: vec![slot],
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

            let state = &mut self.layers[layer];
            for (&b, &slot) in missing.iter().zip(allocated.iter()) {
                let s = slot as usize;
                state.logical_to_slot[b as usize] = slot as i32;
                state.slot_to_logical[s] = b as i32;
                state.set_resident_bit(b as usize);
                state.dirty[s] = 0;
                state.referenced[s] = 1;
                state.pinned[s] = 1;
                state.lru_touch(slot);
            }
        }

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
            Some(LayerPrefillPhase::WarmIncomplete) => {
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
            {
                let guard = state.cached_bt.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((cached_len, cached_arr)) = guard.as_ref()
                    && *cached_len == total_logical_blocks
                {
                    return Ok(cached_arr.clone());
                }
            }
            let t_bt = Instant::now();
            let arr = from_i32_cuda_pooled(
                &state.logical_to_slot[..total_logical_blocks],
                &[1, total_logical_blocks as i64],
                "ssd_kv_block_table",
            )?;
            *state.cached_bt.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((total_logical_blocks, arr.clone()));
            // Note: build_current_block_table takes &self; record timing inside callers if needed.
            let _ = t_bt;
            Ok(arr)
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
            collect_meta_patch_runs(&state.logical_to_slot, &state.resident_bits, &mut meta);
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
            if state.reserved_count == 0 {
                state.pinned.fill(0);
            } else {
                for p in &mut state.pinned {
                    if *p == 1 {
                        *p = 0;
                    }
                }
            }
        }
    }

    /// Roll back sequence state to `new_len` tokens, synchronizing GPU streams,
    /// draining async write-behind, and freeing every logical block `>= new_len.div_ceil(4)`.
    pub fn rollback_to_len(&mut self, new_len: usize) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::rollback_to_len")?;
        if !self.in_layer_prefill() {
            self.ensure_normal_kv_planes("SsdKvPool::rollback_to_len")?;
        }
        if new_len > self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::rollback_to_len: new_len {new_len} > max_tokens {}",
                self.max_tokens
            )));
        }

        self.invalidate_inflight_prefetches();
        self.stats.rollback_calls = self.stats.rollback_calls.saturating_add(1);
        if self.any_layer_gpu_busy() {
            let t_rb0 = Instant::now();
            self.sync_all_layers_gpu(false, "qwen4::ssd_kv::rollback")?;
            self.stats.rollback_sync_micros = self
                .stats
                .rollback_sync_micros
                .saturating_add(t_rb0.elapsed().as_micros() as u64);
        }

        let keep_blocks = new_len.div_ceil(SSD_KV_PAGE_TOKENS);
        let t_rb1 = Instant::now();
        self.writer.invalidate_blocks_from(keep_blocks as u32)?;
        self.stats.rollback_drain_micros = self
            .stats
            .rollback_drain_micros
            .saturating_add(t_rb1.elapsed().as_micros() as u64);
        self.tokens.truncate(new_len);
        if new_len == 0 {
            self.layer_residency_price.fill(0.0);
        }

        let max_b = self.max_logical_blocks as usize;
        for state in &mut self.layers {
            state.pinned.fill(0);
            for b in keep_blocks..max_b {
                let slot = state.logical_to_slot[b];
                if slot >= 0 {
                    let s = slot as usize;
                    state.logical_to_slot[b] = -1;
                    state.clear_resident_bit(b);
                    state.slot_to_logical[s] = -1;
                    state.dirty[s] = 0;
                    state.referenced[s] = 0;
                    state.pinned[s] = 0;
                    state.lru_remove(slot as u32);
                    state.free_slots.push(slot as u32);
                }
                state.on_disk[b] = 0;
            }
            state.evicted_any = (0..keep_blocks).any(|b| state.logical_to_slot[b] < 0);
            state.mark_meta_full_sync(false);
        }
        Ok(())
    }

    /// Refresh each layer's `evicted_any` cold-block flag for a fully accepted
    /// sequence of `len` tokens without calling `rollback_to_len`.
    ///
    /// O(1) fast-out for genuinely spilled layers (`mapped_slots < keep_blocks`),
    /// and exact scan only when a previously migrated/cold layer now has enough
    /// mapped hot slots to cover all `0..keep_blocks` blocks.
    pub fn refresh_evicted_any_for_len(&mut self, len: usize) {
        let keep_blocks = len
            .div_ceil(SSD_KV_PAGE_TOKENS)
            .min(self.max_logical_blocks as usize);
        let hot = self.hot_slots as usize;
        for state in &mut self.layers {
            if !state.evicted_any {
                continue;
            }
            let mapped = hot.saturating_sub(state.free_slots.len());
            if mapped >= keep_blocks {
                state.evicted_any = (0..keep_blocks).any(|b| state.logical_to_slot[b] < 0);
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
                && s.extra_streams.is_empty()
                && s.pending_writers.is_empty()
                && !s.index_dirty
                && s.submitted_stream
                    .is_some_and(|st| stream_eq(st, cur_stream))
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
            if !state.sync_forced
                && state.extra_streams.is_empty()
                && state.pending_writers.is_empty()
                && !state.index_dirty
                && state
                    .submitted_stream
                    .is_some_and(|st| stream_eq(st, cur_stream))
            {
                state.pending_readers.retain(|a| !a.is_available());
                state.submitted_writers.retain(|a| !a.is_available());
                if state.pending_readers.is_empty() && state.submitted_writers.is_empty() {
                    state.current_kv_views = None;
                    state.submitted_stream = None;
                    state.extra_streams.clear();
                    state.gpu_busy = false;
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
    /// Preserves `submitted_stream` and `extra_streams` so the next multi-stream
    /// synchronization still checks every stream that touched the pool before
    /// clearing `gpu_busy`.
    pub fn discard_pending_gpu_writes(&mut self) {
        for state in &mut self.layers {
            if state.gpu_busy
                || state.submitted_stream.is_some()
                || !state.extra_streams.is_empty()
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
            // Transition out of `Active(...)` BEFORE `exit_layer_prefill()` drops
            // `prefill_window` so an allocation failure never leaves window ops
            // thinking the dropped prefill window is still active.
            self.layer_prefill = Some(LayerPrefillPhase::WarmIncomplete);
            planes_mut
                .exit_layer_prefill()
                .map_err(Error::from_reason)?;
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
        self.tokens.clear();
        self.layer_residency_price.fill(0.0);
        let hot = self.hot_slots;
        for state in &mut self.layers {
            state.reset(hot);
        }
        self.gpu_fault = None;
        #[cfg(feature = "test-hooks")]
        {
            self.injected_commit_sync_error = None;
            self.injected_stream_sync_error = None;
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

    fn latch_gpu_fault(&mut self, err: &Error) {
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
            || !st.pending_writers.is_empty()
            || !st.pending_readers.is_empty()
            || !st.submitted_writers.is_empty()
            || st.index_dirty
    }

    #[inline]
    fn any_layer_gpu_busy(&self) -> bool {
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
        }
        Ok(())
    }

    fn fault_single_block_into_slot(&mut self, layer: usize, block: u32, slot: u32) -> Result<()> {
        self.check_gpu_fault("SsdKvPool::fault_single_block_into_slot")?;
        let rec_bytes = self.format.record_bytes();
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
        // SAFETY: Callers (`prepare_write_blocks`, `prepare_write_single`) ran
        // `sync_layer_before_cpu_touch(layer)` whenever `needs_partial_fault`
        // holds, and `&mut self` guarantees exclusive CPU access to `(layer, slot)`.
        unsafe {
            self.planes
                .write_kv_slots_batch_no_compute_sync(layer, &[slot], &rec)
        }
        .map_err(Error::from_reason)
    }

    fn release_unmapped_slots(&mut self, layer: usize, slots: &[u32]) {
        let state = &mut self.layers[layer];
        for &slot in slots {
            let s = slot as usize;
            if state.pinned[s] == 2 {
                state.reserved_count = state.reserved_count.saturating_sub(1);
            }
            state.slot_to_logical[s] = -1;
            state.dirty[s] = 0;
            state.referenced[s] = 0;
            state.pinned[s] = 0;
            state.lru_remove(slot);
            state.free_slots.push(slot);
        }
    }

    /// Allocate `count` physical slots for `layer` using free slots first and
    /// Clock or True LRU eviction for the remainder, streaming evicted dirty
    /// blocks into bounded coalesced [`WriteBehind`] sub-batches
    /// (`<= MAX_WRITE_BATCH_BLOCKS` blocks each) with staging budget reserved
    /// BEFORE allocation.
    ///
    /// Caller MUST have already synced GPU work if eviction is required and
    /// pinned all blocks that must remain resident.
    fn allocate_slots_for_layer(&mut self, layer: usize, count: usize) -> Result<Vec<u32>> {
        self.check_gpu_fault("SsdKvPool::allocate_slots_for_layer")?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let hot = self.hot_slots as usize;
        let available_free = self.layers[layer].free_slots.len();
        let take_free = available_free.min(count);
        let need_evict = count - take_free;

        let mut victims: Vec<(u32, i32, bool)> = Vec::with_capacity(need_evict);
        let new_hand;

        if need_evict > 0 {
            let t_ev = Instant::now();
            let evict_policy = self.evict_policy;
            let state = &mut self.layers[layer];
            let unpinned_occupied = state
                .slot_to_logical
                .iter()
                .zip(state.pinned.iter())
                .filter(|&(&logical, &p)| logical >= 0 && p == 0)
                .count();
            if unpinned_occupied < need_evict {
                return Err(Error::from_reason(format!(
                    "SsdKvPool: layer {layer} needs {need_evict} eviction slots but only {unpinned_occupied} occupied slots are unpinned"
                )));
            }

            if evict_policy == EvictPolicy::Lru {
                let mut cur = state.lru_tail;
                let mut steps = 0usize;
                while victims.len() < need_evict && cur >= 0 {
                    if steps >= hot {
                        break;
                    }
                    steps += 1;
                    let s = cur as usize;
                    let prev = state.lru_prev[s];
                    if state.slot_to_logical[s] >= 0 && state.pinned[s] == 0 {
                        let old_logical = state.slot_to_logical[s];
                        let was_dirty = state.dirty[s] != 0;
                        // Sentinel `2` prevents re-selection during this sweep and
                        // allows clean rollback if write-behind submission fails.
                        state.pinned[s] = 2;
                        victims.push((s as u32, old_logical, was_dirty));
                    }
                    cur = prev;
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
                let mut hand = state.clock_hand;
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
                    // Only evict occupied, unpinned slots; free slots (`slot_to_logical < 0`)
                    // are already accounted for by `take_free` from `free_slots`.
                    if state.slot_to_logical[hand] >= 0 && state.pinned[hand] == 0 {
                        if state.referenced[hand] != 0 {
                            state.referenced[hand] = 0;
                            steps_without_victim += 1;
                        } else {
                            let old_logical = state.slot_to_logical[hand];
                            let was_dirty = state.dirty[hand] != 0;
                            // Sentinel `2` prevents re-selection during this sweep and
                            // allows clean rollback if write-behind submission fails.
                            state.pinned[hand] = 2;
                            victims.push((hand as u32, old_logical, was_dirty));
                            steps_without_victim = 0;
                        }
                    } else {
                        steps_without_victim += 1;
                    }
                    hand = (hand + 1) % hot;
                }
                new_hand = hand;
            }

            // Pack and submit dirty victims in bounded chunks (`<= max_write_batch_blocks`),
            // reserving staging budget BEFORE allocating each chunk's `Vec<u8>` so
            // live producer + queued/active write-behind memory stays <= 16 MiB.
            let mut dirty_victims: Vec<(u32, u32)> = victims
                .iter()
                .filter_map(|&(slot, old_logical, was_dirty)| {
                    (old_logical >= 0 && was_dirty).then_some((old_logical as u32, slot))
                })
                .collect();

            if !dirty_victims.is_empty() {
                dirty_victims.sort_unstable_by_key(|&(logical, _)| logical);
                let rec_bytes = self.format.record_bytes();
                let write_batch_blocks = max_write_batch_blocks(self.format);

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

                    let mut blocks = Vec::with_capacity(chunk.len());
                    let mut runs: Vec<WriteRun> = Vec::new();
                    for (i, &(logical, _)) in chunk.iter().enumerate() {
                        let off = i * rec_bytes;
                        blocks.push(logical);
                        let extend = runs
                            .last()
                            .is_some_and(|r| r.start_block.saturating_add(r.count) == logical);
                        if extend {
                            if let Some(last) = runs.last_mut() {
                                last.count = last.count.saturating_add(1);
                            }
                        } else {
                            runs.push(WriteRun {
                                start_block: logical,
                                count: 1,
                                data_offset: off,
                            });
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
                    self.stats.ssd_write_bytes =
                        self.stats.ssd_write_bytes.saturating_add(write_bytes);
                }
            }
            self.stats.evict_pack_micros = self
                .stats
                .evict_pack_micros
                .saturating_add(t_ev.elapsed().as_micros() as u64);
        } else {
            new_hand = self.layers[layer].clock_hand;
        }

        // Infallible commit of allocated free slots and evicted victim slots.
        let mut allocated = Vec::with_capacity(count);
        let state = &mut self.layers[layer];
        for _ in 0..take_free {
            if let Some(slot) = state.free_slots.pop() {
                let s = slot as usize;
                state.slot_to_logical[s] = -1;
                state.dirty[s] = 0;
                state.referenced[s] = 0;
                state.pinned[s] = 1;
                allocated.push(slot);
            }
        }
        state.clock_hand = new_hand;
        for (slot, old_logical, was_dirty) in victims {
            if old_logical >= 0 {
                let ob = old_logical as usize;
                if was_dirty {
                    state.on_disk[ob] = 1;
                }
                state.logical_to_slot[ob] = -1;
                state.clear_resident_bit(ob);
                state.evicted_any = true;
                self.stats.evictions = self.stats.evictions.saturating_add(1);
            }
            let s = slot as usize;
            state.slot_to_logical[s] = -1;
            state.dirty[s] = 0;
            state.referenced[s] = 0;
            state.pinned[s] = 1;
            state.lru_remove(slot);
            allocated.push(slot);
        }

        Ok(allocated)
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
                (blocks as u64) * (fmt.record_bytes() as u64) <= SSD_KV_WRITE_STAGING_BUDGET_BYTES
            );
        }
        assert_eq!(max_write_batch_blocks(SsdKvFormat::Nvfp4), 1820);
        assert_eq!(max_write_batch_blocks(SsdKvFormat::Int8), 1008);
        assert_eq!(max_write_batch_blocks(SsdKvFormat::Bf16), 512);
    }

    #[cfg(windows)]
    #[test]
    fn windows_query_swap_available_bytes_returns_positive_and_enforces_preflight() {
        let swap = SwapFile::create(2, 16, 2, SsdKvFormat::Nvfp4).unwrap();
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
        let err = SwapFile::create(2, 16, 2, SsdKvFormat::Bf16)
            .err()
            .expect("insufficient disk space must fail SwapFile::create");
        assert!(err.reason.contains("insufficient free disk space"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_swap_file_parallel_reads_across_independent_handles() {
        for fmt in [SsdKvFormat::Nvfp4, SsdKvFormat::Bf16] {
            let rec_bytes = fmt.record_bytes();
            let swap = Arc::new(SwapFile::create(2, 32, 4, fmt).unwrap());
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
                let slot = pool.layers[layer].logical_to_slot[b as usize];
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
            assert_eq!(pool.layers[layer].logical_to_slot[17], 0);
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
