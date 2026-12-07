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
use std::fs::{File, OpenOptions};
use std::io;
use std::path::PathBuf;
#[cfg(target_os = "macos")]
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use mlx_paged_attn::SsdKvPlanes;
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

const SSD_KV_INDEX_DIM: usize = mlx_paged_attn::ssd_kv_planes::SSD_KV_INDEX_DIM;
const SOURCE_PAGE_TOKENS: u32 = (SSD_KV_PAGE_TOKENS * SSD_KV_INDEX_ROWS_PER_PAGE) as u32;
const MAX_COALESCE_BLOCKS: usize = 64;
/// Maximum dirty 4-token blocks packed into a single write-behind sub-batch
/// (`1024 * 4,160 = 4,259,840 B` ≈ `4.06 MiB`, strictly `<= 16 MiB`).
const MAX_WRITE_BATCH_BLOCKS: usize = 1024;

const _: () = {
    assert!(MAX_WRITE_BATCH_BLOCKS > 0);
    assert!(
        (MAX_WRITE_BATCH_BLOCKS as u64) * (SSD_KV_RECORD_BYTES as u64)
            <= SSD_KV_WRITE_STAGING_BUDGET_BYTES
    );
};

/// Telemetry counters for [`SsdKvPool`].
#[derive(Debug, Clone, Default)]
pub struct SsdKvStats {
    pub hot_hits: u64,
    pub inflight_hits: u64,
    pub ssd_reads: u64,
    pub ssd_read_blocks: u64,
    pub ssd_read_bytes: u64,
    pub ssd_read_micros: u64,
    pub evictions: u64,
    pub ssd_writes: u64,
    pub ssd_write_blocks: u64,
    pub ssd_write_bytes: u64,
    pub gpu_syncs: u64,
    pub prefill_sub_tiles: u64,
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

fn query_swap_available_bytes(
    #[cfg(unix)] file: &File,
    #[cfg(not(unix))] _file: &File,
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

    #[cfg(not(unix))]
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
    ptr: Option<std::ptr::NonNull<u8>>,
    #[cfg(target_os = "macos")]
    cap: usize,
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
            Self { ptr: None, cap: 0 }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self { buf: Vec::new() }
        }
    }

    #[cfg(target_os = "macos")]
    fn ensure_aligned_len(&mut self, needed: usize) -> io::Result<&mut [u8]> {
        let aligned = needed.max(SWAP_IO_ALIGN).next_multiple_of(SWAP_IO_ALIGN);
        if aligned > self.cap {
            let new_layout = std::alloc::Layout::from_size_align(aligned, SWAP_IO_ALIGN)
                .map_err(|e| io::Error::other(format!("AlignedSwapBuf layout: {e}")))?;
            let raw = unsafe { std::alloc::alloc_zeroed(new_layout) };
            let ptr = std::ptr::NonNull::new(raw)
                .ok_or_else(|| io::Error::other("AlignedSwapBuf allocation failed"))?;
            if let Some(old_ptr) = self.ptr.replace(ptr) {
                let old_layout = std::alloc::Layout::from_size_align(self.cap, SWAP_IO_ALIGN)
                    .expect("previous AlignedSwapBuf layout was valid");
                unsafe {
                    std::alloc::dealloc(old_ptr.as_ptr(), old_layout);
                }
            }
            self.cap = aligned;
        }
        let ptr = self.ptr.expect("AlignedSwapBuf allocated").as_ptr();
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, aligned) })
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
        if let Some(ptr) = self.ptr.take() {
            let layout = std::alloc::Layout::from_size_align(self.cap, SWAP_IO_ALIGN)
                .expect("AlignedSwapBuf layout valid on drop");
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

struct SwapFile {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    #[cfg(not(unix))]
    path: PathBuf,
    #[cfg(target_os = "macos")]
    page_locks: Box<[RwLock<()>; SWAP_PAGE_LOCK_STRIPES]>,
    max_logical_blocks: u32,
    num_idx_pages: u32,
    index_area_base: u64,
}

impl SwapFile {
    fn create(num_layers: usize, max_logical_blocks: u32, num_idx_pages: u32) -> Result<Self> {
        if num_layers == 0 || max_logical_blocks == 0 || num_idx_pages == 0 {
            return Err(Error::from_reason(format!(
                "SwapFile::create: invalid geometry (layers={num_layers}, max_blocks={max_logical_blocks}, idx_pages={num_idx_pages})"
            )));
        }
        let kv_area_bytes = (num_layers as u64)
            .checked_mul(u64::from(max_logical_blocks))
            .and_then(|blocks| blocks.checked_mul(SSD_KV_RECORD_BYTES as u64))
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
            .and_then(|pages| pages.checked_mul(SSD_KV_INDEX_PAGE_BYTES as u64))
            .ok_or_else(|| {
                Error::from_reason("SwapFile::create: index staging area byte size overflows u64")
            })?;
        let required_bytes = index_area_base.checked_add(idx_area_bytes).ok_or_else(|| {
            Error::from_reason("SwapFile::create: total swap offset overflows u64")
        })?;

        let dir = std::env::var("MLX_QWEN4_SSD_KV_DIR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);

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
        let mut open_opts = OpenOptions::new();
        open_opts.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // Restrict swap file permissions to the current user so prompt-derived
            // KV records cannot be opened by other local accounts in shared temp dirs.
            open_opts.mode(0o600);
        }
        let file = open_opts.open(&path).map_err(|e| {
            Error::from_reason(format!(
                "SwapFile::create: failed to create swap file {}: {e}",
                path.display()
            ))
        })?;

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
            #[cfg(not(unix))]
            file: Mutex::new(file),
            #[cfg(not(unix))]
            path,
            #[cfg(target_os = "macos")]
            page_locks,
            max_logical_blocks,
            num_idx_pages,
            index_area_base,
        })
    }

    #[inline]
    fn kv_offset(&self, layer: usize, block: u32) -> u64 {
        ((layer as u64) * u64::from(self.max_logical_blocks) + u64::from(block))
            * (SSD_KV_RECORD_BYTES as u64)
    }

    #[inline]
    fn index_staging_offset(&self, layer: usize, page_idx: u32) -> u64 {
        self.index_area_base
            + ((layer as u64) * u64::from(self.num_idx_pages) + u64::from(page_idx))
                * (SSD_KV_INDEX_PAGE_BYTES as u64)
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

    #[cfg(target_os = "macos")]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
        let mut scratch = AlignedSwapBuf::new();
        self.write_all_at_with_buf(offset, buf, &mut scratch)
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.write_all_at(buf, offset)
    }

    #[cfg(not(unix))]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)
    }

    #[cfg(not(unix))]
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
        let _ = std::fs::remove_file(&self.path);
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
    #[cfg(test)]
    paused: bool,
    #[cfg(test)]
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
                #[cfg(test)]
                paused: false,
                #[cfg(test)]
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
        #[cfg(test)]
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

                for (i, &block) in blocks.iter().enumerate() {
                    let byte_off = i * SSD_KV_RECORD_BYTES;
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

    fn lookup_in_flight(
        &self,
        layer: usize,
        block: u32,
        dst: &mut [u8; SSD_KV_RECORD_BYTES],
    ) -> Result<bool> {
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
        let end = off.saturating_add(SSD_KV_RECORD_BYTES);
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
            #[cfg(test)]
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
        self.drain()?;
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight.retain(|&(_, block), _| block < min_block);
        Ok(())
    }

    #[cfg(test)]
    fn set_paused(&self, paused: bool) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.paused = paused;
        if !paused {
            self.shared.cv_work.notify_all();
        }
    }

    #[cfg(test)]
    fn reserved_bytes(&self) -> u64 {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reserved_bytes
    }

    #[cfg(test)]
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
                #[cfg(test)]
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

        let mut write_err: Option<String> = None;
        for run in &batch.runs {
            let byte_len = (run.count as usize).saturating_mul(SSD_KV_RECORD_BYTES);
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
    start_block: u32,
    slots: Vec<u32>,
}

struct ReadJob {
    swap_file: Arc<SwapFile>,
    planes: Arc<SsdKvPlanes>,
    layer: usize,
    runs: Vec<ReadRun>,
    next_run: AtomicUsize,
    remaining_runs: AtomicUsize,
    aborted: AtomicBool,
    done: AtomicBool,
    error: Mutex<Option<String>>,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

impl ReadJob {
    fn record_error(&self, err: String) {
        let mut slot = self.error.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(err);
        }
        self.aborted.store(true, Ordering::Release);
    }
}

struct RunGuard<'a> {
    job: &'a ReadJob,
}

impl Drop for RunGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.job
                .record_error("qwen4-ssd-kv-reader worker panicked".to_string());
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

struct ReadPool {
    shared: Arc<ReadPoolShared>,
    workers: Vec<JoinHandle<()>>,
    inline_buf: AlignedSwapBuf,
}

impl ReadPool {
    fn new() -> Result<Self> {
        let num_workers = thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(2, 8);
        let shared = Arc::new(ReadPoolShared {
            state: Mutex::new(ReadPoolState {
                shutdown: false,
                job_id: 0,
                active_job: None,
                busy_workers: 0,
            }),
            cv_work: Condvar::new(),
            cv_idle: Condvar::new(),
        });

        // Build `Self` first so a partial thread-spawn error shuts down and joins
        // any already-started workers via `Drop`.
        let mut pool = Self {
            shared: Arc::clone(&shared),
            workers: Vec::with_capacity(num_workers),
            inline_buf: AlignedSwapBuf::new(),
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

    fn read_runs_into_planes(
        &mut self,
        swap_file: &Arc<SwapFile>,
        planes: &Arc<SsdKvPlanes>,
        layer: usize,
        runs: Vec<ReadRun>,
    ) -> Result<()> {
        if runs.is_empty() {
            return Ok(());
        }
        if runs.len() <= 2 || self.workers.is_empty() {
            for run in &runs {
                read_single_run(swap_file, planes, layer, run, &mut self.inline_buf)
                    .map_err(Error::from_reason)?;
            }
            return Ok(());
        }

        let num_runs = runs.len();
        let job = Arc::new(ReadJob {
            swap_file: Arc::clone(swap_file),
            planes: Arc::clone(planes),
            layer,
            runs,
            next_run: AtomicUsize::new(0),
            remaining_runs: AtomicUsize::new(num_runs),
            aborted: AtomicBool::new(false),
            done: AtomicBool::new(false),
            error: Mutex::new(None),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
        });

        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.job_id = state.job_id.wrapping_add(1);
            state.active_job = Some(Arc::clone(&job));
            self.shared.cv_work.notify_all();
        }

        // Participate inline so the caller makes progress even if workers wake slowly.
        execute_read_job(&job, &mut self.inline_buf);

        if !job.done.load(Ordering::Acquire) {
            let mut guard = job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            while !job.done.load(Ordering::Acquire) {
                guard = job.done_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        }

        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.active_job = None;
            // Wait for every participating worker to exit `execute_read_job`
            // and drop its `Arc<ReadJob>` (releasing `Arc<SsdKvPlanes>`) before
            // returning to the caller.
            while state.busy_workers > 0 {
                state = self
                    .shared
                    .cv_idle
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }

        let err = job.error.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(job);
        if let Some(err) = err {
            return Err(Error::from_reason(err));
        }
        Ok(())
    }

    /// Wait until every reader worker has dropped its `Arc<ReadJob>` so no
    /// worker holds a strong reference to `SsdKvPlanes`.
    fn wait_idle(&self) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active_job = None;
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
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            state.active_job = None;
            self.shared.cv_work.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn reader_worker_loop(shared: Arc<ReadPoolShared>) {
    let mut last_job_id = 0u64;
    let mut scratch = AlignedSwapBuf::new();
    loop {
        let job = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while !state.shutdown && state.job_id == last_job_id {
                state = shared
                    .cv_work
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
            if state.shutdown {
                break;
            }
            last_job_id = state.job_id;
            let job = state.active_job.clone();
            if job.is_some() {
                state.busy_workers = state.busy_workers.saturating_add(1);
            }
            job
        };
        if let Some(job) = job {
            let guard = WorkerJobGuard {
                shared: &shared,
                job: Some(job),
            };
            if let Some(job_ref) = guard.job.as_deref() {
                execute_read_job(job_ref, &mut scratch);
            }
        }
    }
}

fn execute_read_job(job: &ReadJob, scratch: &mut AlignedSwapBuf) {
    let total = job.runs.len();
    loop {
        if job.next_run.load(Ordering::Acquire) >= total {
            return;
        }
        let idx = job.next_run.fetch_add(1, Ordering::AcqRel);
        if idx >= total {
            return;
        }
        let _guard = RunGuard { job };
        if job.aborted.load(Ordering::Acquire) {
            continue;
        }
        if let Err(err) = read_single_run(
            &job.swap_file,
            &job.planes,
            job.layer,
            &job.runs[idx],
            scratch,
        ) {
            job.record_error(err);
        }
    }
}

fn read_single_run(
    swap_file: &SwapFile,
    planes: &SsdKvPlanes,
    layer: usize,
    run: &ReadRun,
    scratch: &mut AlignedSwapBuf,
) -> std::result::Result<(), String> {
    let total_bytes = run
        .slots
        .len()
        .checked_mul(SSD_KV_RECORD_BYTES)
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
    for (i, &slot) in run.slots.iter().enumerate() {
        let start = i * SSD_KV_RECORD_BYTES;
        let rec: &[u8; SSD_KV_RECORD_BYTES] = buf[start..start + SSD_KV_RECORD_BYTES]
            .try_into()
            .map_err(|_| "SSD KV read record length mismatch".to_string())?;
        // SAFETY: `ensure_blocks_resident_and_build_table` synchronized GPU
        // streams for `layer` before dispatching `ReadPool`, `allocate_slots_for_layer`
        // assigned strictly disjoint physical slots across all runs in this
        // `ReadJob`, and the caller holds `&mut SsdKvPool` until every worker finishes.
        unsafe {
            planes.write_kv_slot(layer, slot, rec)?;
        }
    }
    Ok(())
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
    num_layers: usize,
    max_tokens: u32,
    max_logical_blocks: u32,
    num_idx_pages: u32,
    seq_tokens: usize,
    staged_idx_pages: u32,
}

impl SsdKvStaging {
    /// Streams live K/V/scales and index pages from `source_pool` into a freshly
    /// created unlinked swap file BEFORE the caller drops `LayerKVPool`,
    /// polling `check_cancelled` before swap-file creation, at the start of
    /// every layer, and every 16 pages within a layer so cancelled migrations
    /// abort promptly without disturbing live paged state.
    /// Allocates ZERO GPU memory and only O(1) (~35 KiB) host RAM.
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
        )?);

        // Single O(1) (~35 KiB) host staging buffer reused across all layers & pages.
        let mut kv_vec = vec![[0u8; SSD_KV_RECORD_BYTES]; SSD_KV_INDEX_ROWS_PER_PAGE];
        let kv_batch: &mut [[u8; SSD_KV_RECORD_BYTES]; SSD_KV_INDEX_ROWS_PER_PAGE] = kv_vec
            .as_mut_slice()
            .try_into()
            .map_err(|_| Error::from_reason("SsdKvStaging: internal kv staging buffer mismatch"))?;
        let mut idx_buf = [0u8; SSD_KV_INDEX_PAGE_BYTES];

        for layer in 0..num_layers {
            check_cancelled()?;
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
                    source_pool.read_page_layer_split_4tok(
                        layer,
                        phys_block_id,
                        kv_batch,
                        &mut idx_buf,
                    )
                }
                .map_err(Error::from_reason)?;

                let base_block = (logical_page_idx * SSD_KV_INDEX_ROWS_PER_PAGE) as u32;
                let sub_count = (num_blocks.saturating_sub(base_block as usize))
                    .min(SSD_KV_INDEX_ROWS_PER_PAGE);
                if sub_count > 0 {
                    let kv_off = swap_file.kv_offset(layer, base_block);
                    swap_file
                        .write_all_at(kv_off, kv_batch[..sub_count].as_flattened())
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "SsdKvStaging::extract_from_paged: failed writing KV blocks (layer={layer}, page={logical_page_idx}): {e}"
                            ))
                        })?;
                }

                let idx_off = swap_file.index_staging_offset(layer, logical_page_idx as u32);
                swap_file.write_all_at(idx_off, &idx_buf).map_err(|e| {
                    Error::from_reason(format!(
                        "SsdKvStaging::extract_from_paged: failed writing index page (layer={layer}, page={logical_page_idx}): {e}"
                    ))
                })?;
            }
        }

        Ok(Self {
            swap_file,
            num_layers,
            max_tokens,
            max_logical_blocks,
            num_idx_pages,
            seq_tokens,
            staged_idx_pages: needed_32tok_pages as u32,
        })
    }

    /// Streams live K/V/scales and index pages from `source_pool` into a freshly
    /// created unlinked swap file BEFORE the caller drops `LayerKVPool`.
    /// Allocates ZERO GPU memory and only O(1) (~35 KiB) host RAM.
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
    swap_file: Arc<SwapFile>,
    writer: WriteBehind,
    readers: ReadPool,
    num_layers: usize,
    max_tokens: u32,
    max_logical_blocks: u32,
    num_idx_pages: u32,
    seq_tokens: usize,
    staged_idx_pages: u32,
}

impl SsdKvPreflight {
    /// Validate geometry, create an unlinked swap file, and spawn async
    /// write-behind and parallel read workers with zero GPU memory allocation.
    pub fn prepare_empty(num_layers: usize, max_tokens: u32) -> Result<Self> {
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
        )?);
        let writer = WriteBehind::new(Arc::clone(&swap_file))?;
        let readers = ReadPool::new()?;
        Ok(Self {
            swap_file,
            writer,
            readers,
            num_layers,
            max_tokens,
            max_logical_blocks,
            num_idx_pages,
            seq_tokens: 0,
            staged_idx_pages: 0,
        })
    }

    /// Spawn async write-behind and parallel read workers on an existing
    /// [`SsdKvStaging`] snapshot with zero GPU memory allocation.
    pub fn from_staging(staging: SsdKvStaging) -> Result<Self> {
        let writer = WriteBehind::new(Arc::clone(&staging.swap_file))?;
        let readers = ReadPool::new()?;
        Ok(Self {
            swap_file: staging.swap_file,
            writer,
            readers,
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

struct LayerSlots {
    logical_to_slot: Vec<i32>,
    slot_to_logical: Vec<i32>,
    on_disk: Vec<u8>,
    dirty: Vec<u8>,
    referenced: Vec<u8>,
    pinned: Vec<u8>,
    free_slots: Vec<u32>,
    clock_hand: usize,
    evicted_any: bool,
    current_kv_views: Option<(MxArray, MxArray, MxArray, MxArray)>,
    pending_writers: Vec<MxArray>,
    pending_readers: Vec<MxArray>,
    index_array: Option<MxArray>,
    index_dirty: bool,
    gpu_busy: bool,
}

impl LayerSlots {
    fn new(hot_slots: u32, max_logical_blocks: u32) -> Self {
        let hot = hot_slots as usize;
        let max_b = max_logical_blocks as usize;
        Self {
            logical_to_slot: vec![-1; max_b],
            slot_to_logical: vec![-1; hot],
            on_disk: vec![0; max_b],
            dirty: vec![0; hot],
            referenced: vec![0; hot],
            pinned: vec![0; hot],
            free_slots: (0..hot_slots).rev().collect(),
            clock_hand: 0,
            evicted_any: false,
            current_kv_views: None,
            pending_writers: Vec::new(),
            pending_readers: Vec::new(),
            index_array: None,
            index_dirty: false,
            gpu_busy: false,
        }
    }

    fn reset(&mut self, hot_slots: u32) {
        self.logical_to_slot.fill(-1);
        self.slot_to_logical.fill(-1);
        self.on_disk.fill(0);
        self.dirty.fill(0);
        self.referenced.fill(0);
        self.pinned.fill(0);
        self.free_slots.clear();
        self.free_slots.extend((0..hot_slots).rev());
        self.clock_hand = 0;
        self.evicted_any = false;
        self.current_kv_views = None;
        self.pending_writers.clear();
        self.pending_readers.clear();
        self.index_array = None;
        self.index_dirty = false;
        self.gpu_busy = false;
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
    staged_idx_pages: u32,
    seq_tokens: usize,
}

/// Detached background I/O workers (`WriteBehind` + `ReadPool`) split out of
/// [`SsdKvPool`] via [`SsdKvPool::detach_io`] after releasing Metal GPU planes.
///
/// Dropping `SsdKvDetachedIo` shuts down and joins both worker pools so callers
/// can drop GPU planes under `pool_growth_lock()` and join threads strictly
/// OUTSIDE the lock.
pub struct SsdKvDetachedIo {
    _writer: WriteBehind,
    _readers: ReadPool,
}

/// SSD-tiered 4-token-block KV swap pool with Clock eviction, FIFO async
/// write-behind, and persistent parallel `pread` fault-in.
pub struct SsdKvPool {
    planes: Arc<SsdKvPlanes>,
    swap_file: Arc<SwapFile>,
    writer: WriteBehind,
    readers: ReadPool,
    layers: Vec<LayerSlots>,
    hot_slots: u32,
    max_tokens: u32,
    max_logical_blocks: u32,
    index_block_table: MxArray,
    tokens: Vec<u32>,
    seen_stamp: Vec<u32>,
    stamp_counter: u32,
    stats: SsdKvStats,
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
            SsdKvPlanes::new(preflight.num_layers, hot_slots, preflight.num_idx_pages)
                .map_err(Error::from_reason)?,
        );

        let layers: Vec<LayerSlots> = (0..preflight.num_layers)
            .map(|_| LayerSlots::new(hot_slots, preflight.max_logical_blocks))
            .collect();

        let index_block_table = build_index_block_table(preflight.num_idx_pages)?;

        let hydration = (preflight.seq_tokens > 0 || preflight.staged_idx_pages > 0).then_some(
            SsdKvHydration {
                staged_idx_pages: preflight.staged_idx_pages,
                seq_tokens: preflight.seq_tokens,
            },
        );

        let pool = Self {
            planes,
            swap_file: preflight.swap_file,
            writer: preflight.writer,
            readers: preflight.readers,
            layers,
            hot_slots,
            max_tokens: preflight.max_tokens,
            max_logical_blocks: preflight.max_logical_blocks,
            index_block_table,
            tokens,
            seen_stamp: vec![0; preflight.max_logical_blocks as usize],
            stamp_counter: 0,
            stats: SsdKvStats::default(),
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

        if hydration.seq_tokens == 0 && hydration.staged_idx_pages == 0 {
            return Ok(());
        }

        let num_layers = self.layers.len();
        // Stream index pages back from the staging area into Metal index planes.
        let mut idx_buf = [0u8; SSD_KV_INDEX_PAGE_BYTES];
        for layer in 0..num_layers {
            for page_idx in 0..hydration.staged_idx_pages {
                let off = self.swap_file.index_staging_offset(layer, page_idx);
                self.swap_file
                    .read_exact_at(off, &mut idx_buf)
                    .map_err(|e| {
                        Error::from_reason(format!(
                            "SsdKvPool::hydrate_from_staging: failed reading index page (layer={layer}, page={page_idx}): {e}"
                        ))
                    })?;
                // SAFETY: `self.planes` was freshly allocated and is exclusively
                // owned by `&mut self`; no GPU work or worker threads reference it.
                unsafe { self.planes.write_index_page(layer, page_idx, &idx_buf) }
                    .map_err(Error::from_reason)?;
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

        let mut rec_buf = [0u8; SSD_KV_RECORD_BYTES];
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
                unsafe { self.planes.write_kv_slot(layer, slot, &rec_buf) }
                    .map_err(Error::from_reason)?;
                state.logical_to_slot[frontier_block as usize] = slot as i32;
                state.slot_to_logical[slot as usize] = frontier_block as i32;
                state.dirty[slot as usize] = 1;
                state.referenced[slot as usize] = 1;
                state.pinned[slot as usize] = 0;
            }
            state.evicted_any = (0..num_blocks).any(|b| state.logical_to_slot[b] < 0);
        }

        Ok(())
    }

    /// Allocate Metal [`SsdKvPlanes`] and assemble [`SsdKvPool`] from a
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

    /// Create a fresh zero-initialized SSD-tiered KV pool.
    pub fn new(num_layers: usize, hot_slots: u32, max_tokens: u32) -> Result<Self> {
        if hot_slots == 0 {
            return Err(Error::from_reason(
                "SsdKvPool::new: hot_slots must be > 0".to_string(),
            ));
        }
        let preflight = SsdKvPreflight::prepare_empty(num_layers, max_tokens)?;
        Self::from_preflight(preflight, hot_slots, Vec::new())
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
        self.writer.check_health()
    }

    /// Shut down and join the background `WriteBehind` and `ReadPool` worker
    /// threads. Idempotent so callers can join I/O threads outside
    /// `pool_growth_lock()` before dropping `SsdKvPool`.
    pub fn shutdown_io(&mut self) {
        self.writer.shutdown();
        self.readers.shutdown();
    }

    /// Immediately release Metal GPU planes (`SsdKvPlanes`), `MxArray` views,
    /// layer/token tables, and this pool's `SwapFile` handle WITHOUT joining
    /// background I/O threads, returning [`SsdKvDetachedIo`] whose `Drop` shuts
    /// down and joins `WriteBehind` and `ReadPool`.
    ///
    /// Safe because `WriteBehind` only holds `Arc<SwapFile>` (never touches
    /// `SsdKvPlanes`), and taking `self` by value guarantees no `ReadJob` is
    /// actively running in `ReadPool`. Callers should quiesce GPU streams first
    /// (e.g. via [`Self::quiesce_for_reset`]) and drop the returned
    /// [`SsdKvDetachedIo`] strictly OUTSIDE `pool_growth_lock()`.
    pub fn detach_io(self) -> SsdKvDetachedIo {
        let Self {
            planes,
            swap_file,
            writer,
            readers,
            layers,
            index_block_table,
            tokens,
            seen_stamp,
            hot_slots: _,
            max_tokens: _,
            max_logical_blocks: _,
            stamp_counter: _,
            stats: _,
        } = self;
        // Ensure no reader worker still holds an `Arc<ReadJob>` referencing
        // `planes`, then drop `MxArray` views before dropping `SsdKvPlanes` so
        // Metal buffer retain counts drop to zero immediately inside `detach_io`.
        readers.wait_idle();
        drop(layers);
        drop(index_block_table);
        debug_assert_eq!(Arc::strong_count(&planes), 1);
        drop(planes);
        drop(swap_file);
        drop(tokens);
        drop(seen_stamp);
        SsdKvDetachedIo {
            _writer: writer,
            _readers: readers,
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

    pub fn allocated_bytes(&self) -> u64 {
        self.planes.allocated_bytes()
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

    pub fn add_prefill_sub_tiles(&mut self, count: u64) {
        self.stats.prefill_sub_tiles = self.stats.prefill_sub_tiles.saturating_add(count);
    }

    pub fn request_tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn record_tokens(&mut self, tokens: &[u32]) -> Result<()> {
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
        self.layers.get(layer).is_some_and(|l| l.evicted_any)
    }

    pub fn index_block_table(&self) -> &MxArray {
        &self.index_block_table
    }

    pub fn index_pool_array(&mut self, layer: usize) -> Result<MxArray> {
        self.validate_layer(layer, "SsdKvPool::index_pool_array")?;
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
        self.validate_layer(layer, "SsdKvPool::store_index_rows")?;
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
        let state = &mut self.layers[layer];
        state.index_array = Some(written.clone());
        state.index_dirty = true;
        state.gpu_busy = true;
        Ok(written)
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
        plane
            .reshape(&[total_rows, SSD_KV_INDEX_DIM as i64])?
            .slice_axis(0, 0, i64::from(num_blocks))
    }

    /// Read-only `&self` variant of [`Self::index_rows`] for callers without `&mut self`.
    pub fn index_rows_ref(&self, layer: usize, num_blocks: u32) -> Result<MxArray> {
        self.validate_layer(layer, "SsdKvPool::index_rows_ref")?;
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
        plane
            .reshape(&[total_rows, SSD_KV_INDEX_DIM as i64])?
            .slice_axis(0, 0, i64::from(num_blocks))
    }

    pub fn kv_pool_arrays(&mut self, layer: usize) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        self.validate_layer(layer, "SsdKvPool::kv_pool_arrays")?;
        if let Some(views) = &self.layers[layer].current_kv_views {
            return Ok(views.clone());
        }
        self.fresh_kv_pool_arrays(layer)
    }

    pub fn fresh_kv_pool_arrays(
        &mut self,
        layer: usize,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        self.validate_layer(layer, "SsdKvPool::fresh_kv_pool_arrays")?;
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
        let (ks_raw, vs_raw) = self
            .planes
            .scale_arrays_raw(layer)
            .map_err(Error::from_reason)?;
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
        let views = (k, v, ks, vs);
        self.layers[layer].current_kv_views = Some(views.clone());
        Ok(views)
    }

    pub fn commit_kv_write(
        &mut self,
        layer: usize,
        k: MxArray,
        v: MxArray,
        ks: MxArray,
        vs: MxArray,
    ) {
        let Some(state) = self.layers.get_mut(layer) else {
            return;
        };
        state.current_kv_views = Some((k.clone(), v.clone(), ks.clone(), vs.clone()));
        state.pending_writers.push(k);
        state.pending_writers.push(v);
        state.pending_writers.push(ks);
        state.pending_writers.push(vs);
        state.gpu_busy = true;
    }

    pub fn record_kv_reader(&mut self, layer: usize, out: &MxArray) {
        let Some(state) = self.layers.get_mut(layer) else {
            return;
        };
        // Drop completed attention outputs so long hot-only prefill prefixes do
        // not pin hundreds of megabytes per layer before the first eviction sync.
        state.pending_readers.retain(|a| !a.is_available());
        if !out.is_available() {
            state.pending_readers.push(out.clone());
        }
        state.gpu_busy = true;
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
        };

        let evaluated_any = !to_eval.is_empty();
        if evaluated_any {
            // Mark `gpu_busy` before evaluating so a partial eval or subsequent
            // GPU sync failure never leaves callers believing slots are clean.
            self.layers[layer].gpu_busy = true;
            let refs: Vec<&MxArray> = to_eval.iter().collect();
            MxArray::eval_arrays(&refs)?;
        }

        if was_gpu_busy || evaluated_any {
            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                "qwen4::ssd_kv::sync_layer",
            )?;
            self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
        }

        // Clear pending tracking ONLY after eval and checked GPU sync succeed.
        let state = &mut self.layers[layer];
        state.pending_writers.clear();
        state.pending_readers.clear();
        state.current_kv_views = None;
        state.index_dirty = false;

        if was_gpu_busy || evaluated_any {
            for l in &mut self.layers {
                l.pending_readers.retain(|a| !a.is_available());
                if l.pending_writers.is_empty() && l.pending_readers.is_empty() && !l.index_dirty {
                    l.gpu_busy = false;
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
        self.validate_layer(layer, "SsdKvPool::prepare_write_blocks")?;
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
            self.sync_layer_before_cpu_touch(layer)?;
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
                state.dirty[s] = 1;
                state.referenced[s] = 1;
                state.pinned[s] = 1;
            }
        }

        // Mark all blocks in `w_start..w_end` (including already-resident ones) dirty/pinned/referenced.
        let mut slot_mapping = Vec::with_capacity(rows);
        {
            let state = &mut self.layers[layer];
            for b in w_start..w_end {
                let s = state.logical_to_slot[b] as usize;
                state.dirty[s] = 1;
                state.referenced[s] = 1;
                state.pinned[s] = 1;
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
        self.validate_layer(layer, "SsdKvPool::prepare_write_single")?;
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
            return Ok(existing * (SSD_KV_PAGE_TOKENS as i32) + tok_off);
        }

        let needs_eviction = self.layers[layer].free_slots.is_empty();
        let needs_partial_fault =
            !pos.is_multiple_of(SSD_KV_PAGE_TOKENS) && self.layers[layer].on_disk[b] != 0;

        if needs_eviction || needs_partial_fault {
            self.sync_layer_before_cpu_touch(layer)?;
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
        state.dirty[s] = 1;
        state.referenced[s] = 1;
        state.pinned[s] = 1;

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
        self.validate_layer(layer, "SsdKvPool::ensure_blocks_resident_and_build_table")?;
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
                    self.stats.hot_hits = self.stats.hot_hits.saturating_add(1);
                } else {
                    missing.push(b);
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

            let mut disk_misses: Vec<(u32, u32)> = Vec::new();
            let mut rec_buf = [0u8; SSD_KV_RECORD_BYTES];
            for (&b, &slot) in missing.iter().zip(allocated.iter()) {
                match self.writer.lookup_in_flight(layer, b, &mut rec_buf) {
                    Ok(true) => {
                        // SAFETY: `sync_layer_before_cpu_touch(layer)` completed all
                        // GPU work on `layer`, and `&mut self` guarantees exclusive
                        // CPU access on this thread (no `ReadPool` job is running).
                        if let Err(err) =
                            unsafe { self.planes.write_kv_slot(layer, slot, &rec_buf) }
                                .map_err(Error::from_reason)
                        {
                            self.release_unmapped_slots(layer, &allocated);
                            return Err(err);
                        }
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

            if !disk_misses.is_empty() {
                disk_misses.sort_unstable_by_key(|&(b, _)| b);
                let mut runs: Vec<ReadRun> = Vec::new();
                for &(b, slot) in &disk_misses {
                    let extend = runs.last().is_some_and(|r| {
                        r.slots.len() < MAX_COALESCE_BLOCKS
                            && r.start_block.saturating_add(r.slots.len() as u32) == b
                    });
                    if extend {
                        if let Some(last) = runs.last_mut() {
                            last.slots.push(slot);
                        }
                    } else {
                        runs.push(ReadRun {
                            start_block: b,
                            slots: vec![slot],
                        });
                    }
                }

                let num_runs = runs.len() as u64;
                let num_blocks = disk_misses.len() as u64;
                let t0 = Instant::now();
                if let Err(err) =
                    self.readers
                        .read_runs_into_planes(&self.swap_file, &self.planes, layer, runs)
                {
                    self.release_unmapped_slots(layer, &allocated);
                    return Err(err);
                }
                let elapsed_us = t0.elapsed().as_micros() as u64;
                self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(num_runs);
                self.stats.ssd_read_blocks = self.stats.ssd_read_blocks.saturating_add(num_blocks);
                self.stats.ssd_read_bytes = self
                    .stats
                    .ssd_read_bytes
                    .saturating_add(num_blocks.saturating_mul(SSD_KV_RECORD_BYTES as u64));
                self.stats.ssd_read_micros = self.stats.ssd_read_micros.saturating_add(elapsed_us);
            }

            let state = &mut self.layers[layer];
            for (&b, &slot) in missing.iter().zip(allocated.iter()) {
                let s = slot as usize;
                state.logical_to_slot[b as usize] = slot as i32;
                state.slot_to_logical[s] = b as i32;
                state.dirty[s] = 0;
                state.referenced[s] = 1;
                state.pinned[s] = 1;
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
        if total_logical_blocks > self.max_logical_blocks as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::build_current_block_table: total_logical_blocks {total_logical_blocks} > max_logical_blocks {}",
                self.max_logical_blocks
            )));
        }
        MxArray::from_int32(
            &self.layers[layer].logical_to_slot[..total_logical_blocks],
            &[1, total_logical_blocks as i64],
        )
    }

    pub fn unpin_layer(&mut self, layer: usize) {
        if let Some(state) = self.layers.get_mut(layer) {
            state.pinned.fill(0);
        }
    }

    /// Roll back sequence state to `new_len` tokens, synchronizing GPU streams,
    /// draining async write-behind, and freeing every logical block `>= new_len.div_ceil(4)`.
    pub fn rollback_to_len(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.max_tokens as usize {
            return Err(Error::from_reason(format!(
                "SsdKvPool::rollback_to_len: new_len {new_len} > max_tokens {}",
                self.max_tokens
            )));
        }

        self.sync_all_layers_gpu(false, "qwen4::ssd_kv::rollback")?;

        let keep_blocks = new_len.div_ceil(SSD_KV_PAGE_TOKENS);
        self.writer.invalidate_blocks_from(keep_blocks as u32)?;
        self.tokens.truncate(new_len);

        let max_b = self.max_logical_blocks as usize;
        for state in &mut self.layers {
            state.pinned.fill(0);
            for b in keep_blocks..max_b {
                let slot = state.logical_to_slot[b];
                if slot >= 0 {
                    let s = slot as usize;
                    state.logical_to_slot[b] = -1;
                    state.slot_to_logical[s] = -1;
                    state.dirty[s] = 0;
                    state.referenced[s] = 0;
                    state.pinned[s] = 0;
                    state.free_slots.push(slot as u32);
                }
                state.on_disk[b] = 0;
            }
            state.evicted_any = (0..keep_blocks).any(|b| state.logical_to_slot[b] < 0);
        }
        Ok(())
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
    /// and prune any completed reader outputs that are already available.
    pub fn mark_pending_gpu_writes_submitted(&mut self) {
        for state in &mut self.layers {
            if !state.pending_writers.is_empty() || state.index_dirty {
                state.gpu_busy = true;
            }
            state.pending_writers.clear();
            state.pending_readers.retain(|a| !a.is_available());
            state.index_dirty = false;
        }
    }

    /// Evaluate all pending GPU write arrays across all layers.
    pub fn eval_pending_gpu_writes(&mut self) -> Result<()> {
        let arrays = self.pending_gpu_write_arrays();
        if !arrays.is_empty() {
            let refs: Vec<&MxArray> = arrays.iter().collect();
            MxArray::eval_arrays(&refs)?;
        }
        self.mark_pending_gpu_writes_submitted();
        Ok(())
    }

    /// Discard pending GPU write/reader graphs on an error abort path.
    pub fn discard_pending_gpu_writes(&mut self) {
        for state in &mut self.layers {
            state.pending_writers.clear();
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
        self.sync_all_layers_gpu(false, "qwen4::ssd_kv::quiesce")?;
        self.readers.wait_idle();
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
        }
        // SAFETY: `quiesce_for_reset` completed all GPU work across every layer
        // and drained async write-behind, all `index_array` views were dropped,
        // and `&mut self` guarantees no `ReadPool` job or other CPU thread
        // accesses `self.planes`.
        unsafe {
            self.planes.zero_all();
        }
        self.tokens.clear();
        let hot = self.hot_slots;
        for state in &mut self.layers {
            state.reset(hot);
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

    fn validate_layer(&self, layer: usize, ctx: &str) -> Result<()> {
        if layer >= self.layers.len() {
            return Err(Error::from_reason(format!(
                "{ctx}: layer {layer} out of range (num_layers = {})",
                self.layers.len()
            )));
        }
        Ok(())
    }

    fn sync_all_layers_gpu(&mut self, clear_index_arrays: bool, context: &str) -> Result<()> {
        let mut to_eval: Vec<MxArray> = Vec::new();
        for state in &self.layers {
            for arr in state
                .pending_writers
                .iter()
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
            MxArray::eval_arrays(&refs)?;
        }
        crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(context)?;
        self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
        for state in &mut self.layers {
            state.pending_writers.clear();
            state.pending_readers.clear();
            state.current_kv_views = None;
            state.index_dirty = false;
            if clear_index_arrays {
                state.index_array = None;
            }
            state.gpu_busy = false;
        }
        Ok(())
    }

    fn fault_single_block_into_slot(&mut self, layer: usize, block: u32, slot: u32) -> Result<()> {
        let mut rec = [0u8; SSD_KV_RECORD_BYTES];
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
            self.stats.ssd_read_bytes = self
                .stats
                .ssd_read_bytes
                .saturating_add(SSD_KV_RECORD_BYTES as u64);
            self.stats.ssd_read_micros = self.stats.ssd_read_micros.saturating_add(elapsed_us);
        }
        // SAFETY: Callers (`prepare_write_blocks`, `prepare_write_single`) ran
        // `sync_layer_before_cpu_touch(layer)` whenever `needs_partial_fault`
        // holds, and `&mut self` guarantees exclusive CPU access to `(layer, slot)`.
        unsafe { self.planes.write_kv_slot(layer, slot, &rec) }.map_err(Error::from_reason)
    }

    fn release_unmapped_slots(&mut self, layer: usize, slots: &[u32]) {
        let state = &mut self.layers[layer];
        for &slot in slots {
            let s = slot as usize;
            state.slot_to_logical[s] = -1;
            state.dirty[s] = 0;
            state.referenced[s] = 0;
            state.pinned[s] = 0;
            state.free_slots.push(slot);
        }
    }

    /// Allocate `count` physical slots for `layer` using free slots first and
    /// Clock eviction for the remainder, streaming evicted dirty blocks into
    /// bounded coalesced [`WriteBehind`] sub-batches (`<= MAX_WRITE_BATCH_BLOCKS`
    /// blocks each) with staging budget reserved BEFORE allocation.
    ///
    /// Caller MUST have already synced GPU work if eviction is required and
    /// pinned all blocks that must remain resident.
    fn allocate_slots_for_layer(&mut self, layer: usize, count: usize) -> Result<Vec<u32>> {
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

            // Pack and submit dirty victims in bounded chunks (`<= MAX_WRITE_BATCH_BLOCKS`),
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

                for chunk in dirty_victims.chunks(MAX_WRITE_BATCH_BLOCKS) {
                    let chunk_bytes_usize = chunk.len() * SSD_KV_RECORD_BYTES;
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

                    for (i, &(logical, slot)) in chunk.iter().enumerate() {
                        let off = i * SSD_KV_RECORD_BYTES;
                        let rec_dst: &mut [u8; SSD_KV_RECORD_BYTES] =
                            match (&mut data[off..off + SSD_KV_RECORD_BYTES]).try_into() {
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
                        if let Err(err) = unsafe { self.planes.read_kv_slot(layer, slot, rec_dst) }
                            .map_err(Error::from_reason)
                        {
                            for &(v_slot, _, _) in &victims {
                                self.layers[layer].pinned[v_slot as usize] = 0;
                            }
                            return Err(err);
                        }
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
                state.evicted_any = true;
                self.stats.evictions = self.stats.evictions.saturating_add(1);
            }
            let s = slot as usize;
            state.slot_to_logical[s] = -1;
            state.dirty[s] = 0;
            state.referenced[s] = 0;
            state.pinned[s] = 1;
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
    MxArray::from_int32(&ids, &[1, i64::from(num_idx_pages)])
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tagged_record(
        layer: usize,
        logical_block: u32,
        version: u8,
    ) -> [u8; SSD_KV_RECORD_BYTES] {
        let mut rec = [0u8; SSD_KV_RECORD_BYTES];
        for (i, byte) in rec.iter_mut().enumerate() {
            let x = (layer as u64)
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((logical_block as u64).wrapping_mul(0x7F4A_7C15))
                .wrapping_add((version as u64).wrapping_mul(0x517C_C1B7))
                .wrapping_add((i as u64).wrapping_mul(0x0131))
                .wrapping_add(0x2D);
            *byte = ((x ^ (x >> 8) ^ (x >> 16)) & 0xFF) as u8;
        }
        rec
    }

    #[test]
    fn ssd_kv_eviction_write_behind_and_parallel_pread_roundtrip() {
        if !crate::accelerator::host_has_metal() {
            return;
        }

        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 16;
        const MAX_TOKENS: u32 = 256;
        const TOTAL_BLOCKS: u32 = MAX_TOKENS / (SSD_KV_PAGE_TOKENS as u32); // 64

        let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
        assert_eq!(pool.num_layers(), NUM_LAYERS);
        assert_eq!(pool.hot_slots(), HOT_SLOTS);
        assert_eq!(pool.max_tokens(), MAX_TOKENS);
        assert_eq!(pool.max_logical_blocks(), TOTAL_BLOCKS);
        assert!(pool.allocated_bytes() > 0);

        // Write unique tagged records into all 64 logical blocks across 2 layers in
        // 4-block (16-token) waves, forcing heavy eviction (`>= 48` blocks/layer).
        for chunk_start in (0..TOTAL_BLOCKS).step_by(4) {
            let base = (chunk_start as usize) * SSD_KV_PAGE_TOKENS;
            let rows = 4 * SSD_KV_PAGE_TOKENS;
            for layer in 0..NUM_LAYERS {
                let (bt, slot_map) = pool.prepare_write_blocks(layer, base, rows).unwrap();
                assert_eq!(bt.shape_at(0).unwrap(), 1);
                assert_eq!(bt.shape_at(1).unwrap(), (chunk_start + 4) as i64);
                assert_eq!(slot_map.len(), rows);

                for b in chunk_start..(chunk_start + 4) {
                    let slot = pool.layers[layer].logical_to_slot[b as usize];
                    assert!(
                        slot >= 0,
                        "block {b} must be resident after prepare_write_blocks"
                    );
                    let rec = make_tagged_record(layer, b, 1);
                    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                    unsafe {
                        pool.planes.write_kv_slot(layer, slot as u32, &rec).unwrap();
                    }
                }
            }
        }

        assert!(pool.has_cold_blocks(0));
        assert!(pool.has_cold_blocks(1));
        assert!(
            pool.stats().evictions >= 96,
            "expected >= 96 evictions, got {}",
            pool.stats().evictions
        );
        assert!(pool.stats().ssd_writes > 0);
        assert!(pool.stats().ssd_write_blocks >= 96);
        assert_eq!(
            pool.stats().ssd_write_bytes,
            pool.stats().ssd_write_blocks * (SSD_KV_RECORD_BYTES as u64)
        );

        // Phase 1: Pause writer to deterministically verify `in_flight` RAM hits
        // AND generation-ordered overwrites (`gen 1` -> `gen 2`) before disk flush.
        pool.writer.drain().unwrap();
        pool.writer.set_paused(true);

        // Rewrite block 60 with version 2, then evict it by writing blocks 0..16?
        // Even simpler: touch block 60 (currently resident in last wave 48..64) with
        // version 2, then fault in 16 cold blocks (0..16) to force block 60 into `in_flight`!
        let l0_slot_60 = pool.layers[0].logical_to_slot[60];
        assert!(l0_slot_60 >= 0);
        let rec_60_v2 = make_tagged_record(0, 60, 2);
        // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
        unsafe {
            pool.planes
                .write_kv_slot(0, l0_slot_60 as u32, &rec_60_v2)
                .unwrap();
        }
        pool.layers[0].dirty[l0_slot_60 as usize] = 1;

        let cold_wave: Vec<u32> = (0..16).collect();
        pool.ensure_blocks_resident_and_build_table(0, &cold_wave, TOTAL_BLOCKS as usize)
            .unwrap();
        assert_eq!(
            pool.layers[0].logical_to_slot[60], -1,
            "block 60 should be evicted when all 16 hot slots load 0..16"
        );

        // Immediately fault block 60 back while writer is paused -> MUST be an in-flight hit!
        let inflight_before = pool.stats().inflight_hits;
        pool.ensure_blocks_resident_and_build_table(0, &[60], TOTAL_BLOCKS as usize)
            .unwrap();
        assert_eq!(pool.stats().inflight_hits, inflight_before + 1);
        let slot_60_back = pool.layers[0].logical_to_slot[60];
        assert!(slot_60_back >= 0);
        let mut actual_60 = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
        unsafe {
            pool.planes
                .read_kv_slot(0, slot_60_back as u32, &mut actual_60)
                .unwrap();
        }
        assert_eq!(actual_60, rec_60_v2);

        // Overwrite block 60 back to version 1 and evict again while paused (tests gen_new > gen_old).
        let rec_60_v1 = make_tagged_record(0, 60, 1);
        // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
        unsafe {
            pool.planes
                .write_kv_slot(0, slot_60_back as u32, &rec_60_v1)
                .unwrap();
        }
        pool.layers[0].dirty[slot_60_back as usize] = 1;
        pool.ensure_blocks_resident_and_build_table(0, &cold_wave, TOTAL_BLOCKS as usize)
            .unwrap();

        // Unpause and drain -> FIFO writer MUST flush gen 1 then gen 2 (version 1 final on disk).
        pool.writer.set_paused(false);
        pool.writer.drain().unwrap();

        // Phase 2: Post-drain SSD parallel `pread` verification!
        // First: scattered subset (> 2 runs -> exercises persistent parallel ReadPool workers!).
        let scattered = [1u32, 7, 13, 19, 25, 31, 37, 43, 49, 55, 60, 63, 7, 60, 999];
        for layer in 0..NUM_LAYERS {
            let bt = pool
                .ensure_blocks_resident_and_build_table(layer, &scattered, TOTAL_BLOCKS as usize)
                .unwrap();
            let bt_vec = bt.to_int32().unwrap();
            assert_eq!(bt_vec.len(), TOTAL_BLOCKS as usize);
            for &b in &scattered {
                if b >= TOTAL_BLOCKS {
                    continue;
                }
                let slot = pool.layers[layer].logical_to_slot[b as usize];
                assert!(slot >= 0);
                assert_eq!(bt_vec[b as usize], slot);
                let mut actual = [0u8; SSD_KV_RECORD_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes
                        .read_kv_slot(layer, slot as u32, &mut actual)
                        .unwrap();
                }
                assert_eq!(
                    actual,
                    make_tagged_record(layer, b, 1),
                    "scattered read mismatch layer={layer} block={b}"
                );
            }
        }

        // Re-requesting the exact same subset MUST be 100% hot hits (zero SSD reads).
        let reads_before = pool.stats().ssd_reads;
        let hits_before = pool.stats().hot_hits;
        pool.ensure_blocks_resident_and_build_table(0, &scattered, TOTAL_BLOCKS as usize)
            .unwrap();
        assert_eq!(pool.stats().ssd_reads, reads_before);
        assert_eq!(pool.stats().hot_hits, hits_before + 12);

        // Phase 3: Contiguous runs verifying EVERY SINGLE BYTE of all 64 blocks across both layers.
        for layer in 0..NUM_LAYERS {
            for start in (0..TOTAL_BLOCKS).step_by(HOT_SLOTS as usize) {
                let run: Vec<u32> = (start..(start + HOT_SLOTS)).collect();
                pool.ensure_blocks_resident_and_build_table(layer, &run, TOTAL_BLOCKS as usize)
                    .unwrap();
                for &b in &run {
                    let slot = pool.layers[layer].logical_to_slot[b as usize];
                    assert!(slot >= 0);
                    let mut actual = [0u8; SSD_KV_RECORD_BYTES];
                    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                    unsafe {
                        pool.planes
                            .read_kv_slot(layer, slot as u32, &mut actual)
                            .unwrap();
                    }
                    assert_eq!(
                        actual,
                        make_tagged_record(layer, b, 1),
                        "full scan mismatch layer={layer} block={b}"
                    );
                }
            }
        }

        let stats = pool.stats();
        assert!(stats.hot_hits > 0);
        assert!(stats.inflight_hits > 0);
        assert!(stats.ssd_reads > 0);
        assert!(stats.ssd_read_blocks > 0);
        assert_eq!(
            stats.ssd_read_bytes,
            stats.ssd_read_blocks * (SSD_KV_RECORD_BYTES as u64)
        );
    }

    #[test]
    fn ssd_kv_partial_block_write_faults_cold_block_first() {
        if !crate::accelerator::host_has_metal() {
            return;
        }

        let mut pool = SsdKvPool::new(1, 4, 64).unwrap();

        // Write tokens 0..2 into block 0.
        let (_bt, slot_map) = pool.prepare_write_blocks(0, 0, 2).unwrap();
        assert_eq!(slot_map, vec![0, 1]);
        let slot0 = pool.layers[0].logical_to_slot[0];
        assert_eq!(slot0, 0);

        // Populate distinct bytes for tokens 0 and 1 inside block 0 (leave tokens 2 and 3 zero).
        let mut block0_prefix = [0u8; SSD_KV_RECORD_BYTES];
        for h in 0..2 {
            for lt in 0..2 {
                let k_off = h * 1024 + lt * 256;
                let v_off = 2048 + h * 1024 + lt * 256;
                let ks_off = 4096 + h * 16 + lt * 4;
                let vs_off = 4128 + h * 16 + lt * 4;
                for d in 0..256 {
                    block0_prefix[k_off + d] = ((h * 64 + lt * 32 + d) as u8).wrapping_add(0x11);
                    block0_prefix[v_off + d] = ((h * 64 + lt * 32 + d) as u8).wrapping_add(0x73);
                }
                block0_prefix[ks_off..ks_off + 4].copy_from_slice(
                    &((0x3F80_0000u32 + (h as u32) * 16 + lt as u32).to_le_bytes()),
                );
                block0_prefix[vs_off..vs_off + 4].copy_from_slice(
                    &((0x4000_0000u32 + (h as u32) * 16 + lt as u32).to_le_bytes()),
                );
            }
        }
        // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
        unsafe {
            pool.planes
                .write_kv_slot(0, slot0 as u32, &block0_prefix)
                .unwrap();
        }

        // Write blocks 1..9 (2 waves of 4 blocks) to force block 0 to evict to SSD.
        for wave in 0..2 {
            let base = (1 + wave * 4) * SSD_KV_PAGE_TOKENS;
            let (_bt, _) = pool
                .prepare_write_blocks(0, base, 4 * SSD_KV_PAGE_TOKENS)
                .unwrap();
            for b in (1 + wave * 4)..(5 + wave * 4) {
                let s = pool.layers[0].logical_to_slot[b];
                assert!(s >= 0);
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes
                        .write_kv_slot(0, s as u32, &make_tagged_record(0, b as u32, 1))
                        .unwrap();
                }
            }
        }
        assert_eq!(pool.layers[0].logical_to_slot[0], -1);
        assert_eq!(pool.layers[0].on_disk[0], 1);
        pool.writer.drain().unwrap();

        // Now call `prepare_write_blocks(0, 2, 2)` (mid-block `base % 4 == 2`!):
        // block 0 MUST be faulted back from SSD before writing tokens 2..4!
        let reads_before = pool.stats().ssd_reads;
        let (_bt, sm) = pool.prepare_write_blocks(0, 2, 2).unwrap();
        let restored_slot = pool.layers[0].logical_to_slot[0];
        assert!(restored_slot >= 0);
        assert_eq!(sm, vec![restored_slot * 4 + 2, restored_slot * 4 + 3]);
        assert_eq!(pool.stats().ssd_reads, reads_before + 1);

        let mut actual = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
        unsafe {
            pool.planes
                .read_kv_slot(0, restored_slot as u32, &mut actual)
                .unwrap();
        }
        assert_eq!(
            actual, block0_prefix,
            "tokens 0..2 of cold block 0 must be faulted back and preserved"
        );

        // Also test `prepare_write_single(0, 3)` when block 0 is evicted again.
        pool.prepare_write_blocks(0, 4, 16).unwrap();
        assert_eq!(pool.layers[0].logical_to_slot[0], -1);
        pool.writer.drain().unwrap();

        let single_slot = pool.prepare_write_single(0, 3).unwrap();
        let restored_slot2 = pool.layers[0].logical_to_slot[0];
        assert!(restored_slot2 >= 0);
        assert_eq!(single_slot, restored_slot2 * 4 + 3);
        let mut actual2 = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
        unsafe {
            pool.planes
                .read_kv_slot(0, restored_slot2 as u32, &mut actual2)
                .unwrap();
        }
        assert_eq!(actual2, block0_prefix);
    }

    #[test]
    fn ssd_kv_rollback_discards_tail_blocks_and_preserves_prefix() {
        if !crate::accelerator::host_has_metal() {
            return;
        }

        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 8;
        let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, 128).unwrap();

        let all_tokens: Vec<u32> = (0..80).collect();
        pool.record_tokens(&all_tokens).unwrap();

        // Write blocks 0..20 in 4-block waves (early blocks spill to SSD since hot_slots=8).
        for wave in (0..20u32).step_by(4) {
            for layer in 0..NUM_LAYERS {
                pool.prepare_write_blocks(
                    layer,
                    (wave as usize) * SSD_KV_PAGE_TOKENS,
                    4 * SSD_KV_PAGE_TOKENS,
                )
                .unwrap();
                for b in wave..(wave + 4) {
                    let s = pool.layers[layer].logical_to_slot[b as usize];
                    assert!(s >= 0);
                    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                    unsafe {
                        pool.planes
                            .write_kv_slot(layer, s as u32, &make_tagged_record(layer, b, 3))
                            .unwrap();
                    }
                }
            }
        }
        assert!(pool.has_cold_blocks(0));
        assert!(pool.has_cold_blocks(1));

        // Roll back to 42 tokens (`42.div_ceil(4) = 11` blocks kept: 0..11; 11..20 discarded).
        pool.rollback_to_len(42).unwrap();
        assert_eq!(pool.request_tokens().len(), 42);
        assert_eq!(pool.request_tokens(), &all_tokens[..42]);

        for layer in 0..NUM_LAYERS {
            for b in 11..20 {
                assert_eq!(pool.layers[layer].logical_to_slot[b], -1);
                assert_eq!(pool.layers[layer].on_disk[b], 0);
            }
            let resident = pool.layers[layer]
                .slot_to_logical
                .iter()
                .filter(|&&l| l >= 0)
                .count();
            assert_eq!(
                resident + pool.layers[layer].free_slots.len(),
                HOT_SLOTS as usize,
                "slot accounting must stay exact after rollback"
            );

            // Verify blocks 0..11 read back bit-exact.
            for range in [&[0u32, 1, 2, 3, 4, 5, 6, 7][..], &[8u32, 9, 10][..]] {
                pool.ensure_blocks_resident_and_build_table(layer, range, 11)
                    .unwrap();
                for &b in range {
                    let s = pool.layers[layer].logical_to_slot[b as usize];
                    assert!(s >= 0);
                    let mut actual = [0u8; SSD_KV_RECORD_BYTES];
                    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                    unsafe {
                        pool.planes
                            .read_kv_slot(layer, s as u32, &mut actual)
                            .unwrap();
                    }
                    assert_eq!(
                        actual,
                        make_tagged_record(layer, b, 3),
                        "rollback prefix mismatch layer={layer} block={b}"
                    );
                }
            }

            // Discarded block 11 must fail to fault in.
            assert!(
                pool.ensure_blocks_resident_and_build_table(layer, &[11], 12)
                    .is_err()
            );
        }
    }

    #[test]
    fn ssd_kv_zero_double_alloc_migration_from_layer_kv_pool() {
        if !crate::accelerator::host_has_metal() {
            return;
        }

        use mlx_paged_attn::metal::MetalDtype;
        use mlx_paged_attn::{LayerKVPool, PageLayout, PagedAttentionConfig};

        const NUM_LAYERS: usize = 2;
        const NUM_PAGES: u32 = 4; // 128 tokens capacity
        const SEQ_TOKENS: usize = 102; // 26 4-token blocks; block 25 is partial (2 tokens)
        const NUM_4TOK_BLOCKS: usize = 26;
        const KV_PAGE_BYTES: usize = 2 * 32 * 256;
        const SCALE_PAGE_BYTES: usize = 2 * 32 * 4;
        const IDX_PAGE_BYTES: usize = 8 * 128 * 2;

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
        let source_pool =
            LayerKVPool::new_with_layout(config, NUM_PAGES, NUM_PAGES, MetalDtype::Int8, layout)
                .unwrap();

        // Use non-identity physical page order to verify logical-to-physical mapping.
        let page_ids = [3u32, 1, 0, 2];

        let tag_kv =
            |layer: usize, phys_page: u32, is_v: usize, h: usize, t: usize, d: usize| -> u8 {
                let x = (layer as u64)
                    .wrapping_mul(0x9E37)
                    .wrapping_add((phys_page as u64).wrapping_mul(0x7F4A))
                    .wrapping_add((is_v as u64).wrapping_mul(0x517C))
                    .wrapping_add((h as u64).wrapping_mul(0x3C6E))
                    .wrapping_add((t as u64).wrapping_mul(0x1B87))
                    .wrapping_add((d as u64).wrapping_mul(0x0101))
                    .wrapping_add(23);
                ((x ^ (x >> 8)) & 0xFF) as u8
            };
        let tag_scale =
            |layer: usize, phys_page: u32, is_v: usize, h: usize, t: usize| -> [u8; 4] {
                let val: u32 = ((layer as u32) << 24)
                    | ((phys_page & 0xF) << 20)
                    | ((is_v as u32) << 16)
                    | ((h as u32) << 8)
                    | (t as u32)
                    | 0x3F80_0000;
                val.to_le_bytes()
            };
        let tag_index = |layer: usize, phys_page: u32, idx: usize| -> u8 {
            let x = (layer as u64)
                .wrapping_mul(0x45D9)
                .wrapping_add((phys_page as u64).wrapping_mul(0x27D4))
                .wrapping_add((idx as u64).wrapping_mul(0x0131))
                .wrapping_add(0xA5);
            ((x ^ (x >> 8)) & 0xFF) as u8
        };

        let expected_record = |layer: usize, logical_block: usize| -> [u8; SSD_KV_RECORD_BYTES] {
            let logical_page = logical_block / 8;
            let sub = logical_block % 8;
            let phys_page = page_ids[logical_page];
            let mut rec = [0u8; SSD_KV_RECORD_BYTES];
            for h in 0..2 {
                for lt in 0..4 {
                    let t = sub * 4 + lt;
                    for d in 0..256 {
                        rec[h * 1024 + lt * 256 + d] = tag_kv(layer, phys_page, 0, h, t, d);
                        rec[2048 + h * 1024 + lt * 256 + d] = tag_kv(layer, phys_page, 1, h, t, d);
                    }
                    let ks_off = 4096 + h * 16 + lt * 4;
                    rec[ks_off..ks_off + 4].copy_from_slice(&tag_scale(layer, phys_page, 0, h, t));
                    let vs_off = 4128 + h * 16 + lt * 4;
                    rec[vs_off..vs_off + 4].copy_from_slice(&tag_scale(layer, phys_page, 1, h, t));
                }
            }
            rec
        };

        // Populate all 4 pages in `LayerKVPool`.
        for phys_page in 0..NUM_PAGES {
            let mut owned: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(NUM_LAYERS);
            for layer in 0..NUM_LAYERS {
                let mut key_blob = vec![0u8; KV_PAGE_BYTES + SCALE_PAGE_BYTES];
                let mut val_blob = vec![0u8; KV_PAGE_BYTES + SCALE_PAGE_BYTES + IDX_PAGE_BYTES];
                for h in 0..2 {
                    for t in 0..32 {
                        let kv_base = (h * 32 + t) * 256;
                        for d in 0..256 {
                            key_blob[kv_base + d] = tag_kv(layer, phys_page, 0, h, t, d);
                            val_blob[kv_base + d] = tag_kv(layer, phys_page, 1, h, t, d);
                        }
                        let s_base = KV_PAGE_BYTES + (h * 32 + t) * 4;
                        key_blob[s_base..s_base + 4]
                            .copy_from_slice(&tag_scale(layer, phys_page, 0, h, t));
                        val_blob[s_base..s_base + 4]
                            .copy_from_slice(&tag_scale(layer, phys_page, 1, h, t));
                    }
                }
                let idx_base = KV_PAGE_BYTES + SCALE_PAGE_BYTES;
                for i in 0..IDX_PAGE_BYTES {
                    val_blob[idx_base + i] = tag_index(layer, phys_page, i);
                }
                owned.push((key_blob, val_blob));
            }
            let refs: Vec<(&[u8], &[u8])> = owned
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            source_pool
                .write_block_all_layers(phys_page, &refs)
                .unwrap();
        }

        // Stage BEFORE dropping `source_pool`, then drop `source_pool` + clear cache,
        // then build `SsdKvPool::from_staging` with zero double GPU allocation!
        // SAFETY: `source_pool` was populated synchronously from host memory in
        // this single-threaded test with no GPU work in flight.
        let staging =
            unsafe { SsdKvStaging::extract_from_paged(&source_pool, &page_ids, SEQ_TOKENS, 256) }
                .unwrap();
        drop(source_pool);
        crate::array::clear_cache();

        let tokens: Vec<u32> = (1000..(1000 + SEQ_TOKENS as u32)).collect();
        let mut pool = SsdKvPool::from_staging(staging, 8, tokens.clone()).unwrap();
        assert_eq!(pool.request_tokens(), tokens.as_slice());

        for layer in 0..NUM_LAYERS {
            assert!(pool.has_cold_blocks(layer));

            // Verify incomplete frontier block 25 is ALREADY hot in slot 0 and dirty!
            assert_eq!(pool.layers[layer].logical_to_slot[25], 0);
            assert_eq!(pool.layers[layer].slot_to_logical[0], 25);
            assert_eq!(pool.layers[layer].dirty[0], 1);
            let mut frontier_actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
            unsafe {
                pool.planes
                    .read_kv_slot(layer, 0, &mut frontier_actual)
                    .unwrap();
            }
            assert_eq!(
                frontier_actual,
                expected_record(layer, 25),
                "pre-faulted frontier block 25 mismatch layer={layer}"
            );

            // Verify all 4 migrated index pages match bit-for-bit.
            for (logical_page, &phys_page) in page_ids.iter().enumerate() {
                let mut actual_idx = [0u8; SSD_KV_INDEX_PAGE_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes
                        .read_index_page(layer, logical_page as u32, &mut actual_idx)
                        .unwrap();
                }
                for (i, &b) in actual_idx.iter().enumerate() {
                    assert_eq!(
                        b,
                        tag_index(layer, phys_page, i),
                        "index page mismatch layer={layer} logical_page={logical_page} i={i}"
                    );
                }
            }

            // Verify all 26 4-token KV blocks match bit-for-bit when faulted in.
            for start in (0..NUM_4TOK_BLOCKS).step_by(8) {
                let end = (start + 8).min(NUM_4TOK_BLOCKS);
                let batch: Vec<u32> = (start..end).map(|b| b as u32).collect();
                pool.ensure_blocks_resident_and_build_table(layer, &batch, NUM_4TOK_BLOCKS)
                    .unwrap();
                for &b in &batch {
                    let slot = pool.layers[layer].logical_to_slot[b as usize];
                    assert!(slot >= 0);
                    let mut actual = [0u8; SSD_KV_RECORD_BYTES];
                    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                    unsafe {
                        pool.planes
                            .read_kv_slot(layer, slot as u32, &mut actual)
                            .unwrap();
                    }
                    assert_eq!(
                        actual,
                        expected_record(layer, b as usize),
                        "migrated KV block mismatch layer={layer} block={b}"
                    );
                }
            }

            // Verify `store_index_rows` + `index_rows` works directly on the migrated index plane.
            let new_row_vals: Vec<f32> = (0..SSD_KV_INDEX_DIM)
                .map(|i| (layer as f32) * 10.0 + (i as f32) * 0.25)
                .collect();
            let new_row = MxArray::from_float32(&new_row_vals, &[1, SSD_KV_INDEX_DIM as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let written_plane = pool.store_index_rows(layer, &new_row, 26).unwrap();
            assert_eq!(written_plane.shape_at(1).unwrap(), 8);
            assert_eq!(written_plane.shape_at(2).unwrap(), 128);
            let rows_view = pool.index_rows(layer, 27).unwrap();
            MxArray::eval_arrays(&[&rows_view]).unwrap();
            assert_eq!(rows_view.shape_at(0).unwrap(), 27);
            assert_eq!(rows_view.shape_at(1).unwrap(), 128);
            let row26 = rows_view
                .slice_axis(0, 26, 27)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let expected_bf16 = new_row
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(row26.as_ref(), expected_bf16.as_ref());
        }
        pool.eval_pending_gpu_writes().unwrap();
    }

    #[test]
    fn ssd_kv_reset_reuses_buffers_cleanly() {
        if !crate::accelerator::host_has_metal() {
            return;
        }

        let mut pool = SsdKvPool::new(2, 4, 64).unwrap();
        pool.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();

        // Spill blocks across both layers.
        for wave in (0..12u32).step_by(4) {
            for layer in 0..2 {
                pool.prepare_write_blocks(
                    layer,
                    (wave as usize) * SSD_KV_PAGE_TOKENS,
                    4 * SSD_KV_PAGE_TOKENS,
                )
                .unwrap();
                for b in wave..(wave + 4) {
                    let s = pool.layers[layer].logical_to_slot[b as usize];
                    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                    unsafe {
                        pool.planes
                            .write_kv_slot(layer, s as u32, &make_tagged_record(layer, b, 5))
                            .unwrap();
                    }
                }
            }
        }
        assert!(pool.has_cold_blocks(0));
        assert!(pool.has_cold_blocks(1));

        pool.reset().unwrap();
        assert!(pool.request_tokens().is_empty());
        for layer in 0..2 {
            assert!(!pool.has_cold_blocks(layer));
            assert_eq!(pool.layers[layer].free_slots.len(), 4);
            assert!(pool.layers[layer].logical_to_slot.iter().all(|&s| s == -1));
            assert!(pool.layers[layer].on_disk.iter().all(|&d| d == 0));
            for slot in 0..4u32 {
                let mut buf = [0xFFu8; SSD_KV_RECORD_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes.read_kv_slot(layer, slot, &mut buf).unwrap();
                }
                assert!(buf.iter().all(|&b| b == 0));
            }
        }

        // Fresh writes & evictions after reset must work cleanly.
        pool.record_tokens(&[42, 43, 44, 45]).unwrap();
        for wave in (0..8u32).step_by(4) {
            pool.prepare_write_blocks(
                0,
                (wave as usize) * SSD_KV_PAGE_TOKENS,
                4 * SSD_KV_PAGE_TOKENS,
            )
            .unwrap();
            for b in wave..(wave + 4) {
                let s = pool.layers[0].logical_to_slot[b as usize];
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes
                        .write_kv_slot(0, s as u32, &make_tagged_record(0, b, 9))
                        .unwrap();
                }
            }
        }
        assert!(pool.has_cold_blocks(0));
        pool.writer.drain().unwrap();
        pool.ensure_blocks_resident_and_build_table(0, &[0, 1, 2, 3], 8)
            .unwrap();
        for b in 0..4u32 {
            let s = pool.layers[0].logical_to_slot[b as usize];
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
            unsafe {
                pool.planes.read_kv_slot(0, s as u32, &mut actual).unwrap();
            }
            assert_eq!(actual, make_tagged_record(0, b, 9));
        }
    }

    #[test]
    fn ssd_kv_sync_preserves_other_layer_unsubmitted_gpu_busy() {
        if !crate::accelerator::host_has_metal() {
            return;
        }

        let mut pool = SsdKvPool::new(2, 4, 64).unwrap();
        let (k0, v0, ks0, vs0) = pool.kv_pool_arrays(0).unwrap();
        let (k1, v1, ks1, vs1) = pool.kv_pool_arrays(1).unwrap();
        pool.commit_kv_write(0, k0, v0, ks0, vs0);
        pool.commit_kv_write(1, k1, v1, ks1, vs1);

        // Syncing layer 0 must NOT clear `gpu_busy` on layer 1 while layer 1 still
        // holds unsubmitted pending writers.
        let syncs_before = pool.stats().gpu_syncs;
        pool.sync_layer_before_cpu_touch(0).unwrap();
        assert_eq!(pool.stats().gpu_syncs, syncs_before + 1);
        assert!(!pool.layers[0].gpu_busy);
        assert!(pool.layers[1].gpu_busy);

        // After external async submission (`mark_pending_gpu_writes_submitted`),
        // layer 1 must still trigger a GPU sync before CPU touch.
        pool.mark_pending_gpu_writes_submitted();
        assert!(pool.layers[1].gpu_busy);
        pool.sync_layer_before_cpu_touch(1).unwrap();
        assert_eq!(pool.stats().gpu_syncs, syncs_before + 2);
        assert!(!pool.layers[1].gpu_busy);
    }

    #[test]
    fn ssd_kv_write_staging_never_exceeds_budget() {
        // Part 1: Platform-independent `WriteBehind::reserve_staging` checks.
        let swap = Arc::new(SwapFile::create(1, 16, 2).unwrap());
        let writer = WriteBehind::new(swap).unwrap();

        // Any single request > 16 MiB must be rejected immediately, even on an empty queue.
        assert!(
            writer
                .reserve_staging(SSD_KV_WRITE_STAGING_BUDGET_BYTES + 1)
                .is_err()
        );
        assert_eq!(writer.reserved_bytes(), 0);

        // Dropping an unsubmitted `StagingLease` must release its reserved bytes cleanly.
        {
            let _lease = writer.reserve_staging(4 * 1024 * 1024).unwrap();
            assert_eq!(writer.reserved_bytes(), 4 * 1024 * 1024);
        }
        assert_eq!(writer.reserved_bytes(), 0);
        drop(writer);

        // Part 2: Burst eviction of 4,608 dirty blocks (> 4,500 blocks, ~18.28 MiB > 16 MiB)
        // in a single `prepare_write_blocks` call must chunk, apply backpressure, and never
        // exceed `SSD_KV_WRITE_STAGING_BUDGET_BYTES`.
        if !SsdKvPlanes::is_supported() {
            return;
        }

        const BURST_BLOCKS: u32 = 4_608;
        const MAX_TOKENS: u32 = BURST_BLOCKS * 2 * (SSD_KV_PAGE_TOKENS as u32);
        assert!(
            (BURST_BLOCKS as u64) * (SSD_KV_RECORD_BYTES as u64) > 18 * 1024 * 1024,
            "burst payload must exceed 18 MiB"
        );

        let make_burst_record = |block: u32| -> [u8; SSD_KV_RECORD_BYTES] {
            let fill = ((block.wrapping_mul(37) ^ (block >> 4)) & 0xFF) as u8;
            let mut rec = [fill; SSD_KV_RECORD_BYTES];
            let tag = block.to_le_bytes();
            rec[0..4].copy_from_slice(&tag);
            rec[2048..2052].copy_from_slice(&tag);
            rec[4096..4100].copy_from_slice(&tag);
            rec[4156..4160].copy_from_slice(&tag);
            rec
        };

        let mut pool = SsdKvPool::new(1, BURST_BLOCKS, MAX_TOKENS).unwrap();
        assert!(
            pool.writer
                .reserve_staging(SSD_KV_WRITE_STAGING_BUDGET_BYTES + 1)
                .is_err()
        );

        // Wave 1: Fill all 4,608 hot slots with dirty tagged blocks.
        pool.prepare_write_blocks(0, 0, (BURST_BLOCKS as usize) * SSD_KV_PAGE_TOKENS)
            .unwrap();
        for b in 0..BURST_BLOCKS {
            let slot = pool.layers[0].logical_to_slot[b as usize];
            assert!(slot >= 0);
            let rec = make_burst_record(b);
            // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
            unsafe {
                pool.planes.write_kv_slot(0, slot as u32, &rec).unwrap();
            }
        }

        // Wave 2: Evict ALL 4,608 dirty blocks in ONE single call (~18.28 MiB > 16 MiB budget).
        pool.prepare_write_blocks(
            0,
            (BURST_BLOCKS as usize) * SSD_KV_PAGE_TOKENS,
            (BURST_BLOCKS as usize) * SSD_KV_PAGE_TOKENS,
        )
        .unwrap();

        let peak = pool.writer.peak_reserved_bytes();
        assert!(
            peak > 0,
            "expected non-zero staging reservation during burst"
        );
        assert!(
            peak <= SSD_KV_WRITE_STAGING_BUDGET_BYTES,
            "peak reserved staging bytes {peak} exceeded budget {SSD_KV_WRITE_STAGING_BUDGET_BYTES}"
        );
        assert_eq!(pool.stats().evictions, u64::from(BURST_BLOCKS));
        assert_eq!(pool.stats().ssd_write_blocks, u64::from(BURST_BLOCKS));
        assert_eq!(
            pool.stats().ssd_write_bytes,
            u64::from(BURST_BLOCKS) * (SSD_KV_RECORD_BYTES as u64)
        );
        assert!(
            pool.stats().ssd_writes >= 5,
            "expected >= 5 bounded write chunks for {BURST_BLOCKS} blocks, got {}",
            pool.stats().ssd_writes
        );

        pool.writer.drain().unwrap();
        assert_eq!(pool.writer.reserved_bytes(), 0);

        // Verify chunk-boundary records across all 5 sub-batches read back bit-exact from SSD.
        let sample_blocks = [
            0u32, 1, 1023, 1024, 2047, 2048, 3071, 3072, 4095, 4096, 4606, 4607,
        ];
        pool.ensure_blocks_resident_and_build_table(0, &sample_blocks, (BURST_BLOCKS * 2) as usize)
            .unwrap();
        for &b in &sample_blocks {
            let slot = pool.layers[0].logical_to_slot[b as usize];
            assert!(slot >= 0);
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
            unsafe {
                pool.planes
                    .read_kv_slot(0, slot as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(
                actual,
                make_burst_record(b),
                "burst-evicted record mismatch at block {b}"
            );
        }
    }

    #[test]
    fn ssd_kv_prunes_completed_pending_readers_without_dropping_lazy_ones() {
        if !SsdKvPlanes::is_supported() {
            return;
        }

        let mut pool = SsdKvPool::new(2, 4, 64).unwrap();
        let base = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();

        // Lazy reader 1 on layer 0: must be tracked while unevaluated.
        let lazy1 = base.add(&base).unwrap();
        assert!(!lazy1.is_available());
        pool.record_kv_reader(0, &lazy1);
        assert_eq!(pool.layers[0].pending_readers.len(), 1);
        assert!(pool.layers[0].gpu_busy);

        // Once lazy1 finishes evaluating, recording lazy2 must prune lazy1 so
        // completed reader outputs do not accumulate across prefill chunks.
        MxArray::eval_arrays(&[&lazy1]).unwrap();
        assert!(lazy1.is_available());
        let lazy2 = base.mul(&base).unwrap();
        assert!(!lazy2.is_available());
        pool.record_kv_reader(0, &lazy2);
        assert_eq!(pool.layers[0].pending_readers.len(), 1);
        assert!(!pool.layers[0].pending_readers[0].is_available());

        // Keep an unevaluated reader on layer 1, then finish lazy2 on layer 0.
        let lazy_l1 = base.add(&base).unwrap();
        assert!(!lazy_l1.is_available());
        pool.record_kv_reader(1, &lazy_l1);
        MxArray::eval_arrays(&[&lazy2]).unwrap();
        assert!(lazy2.is_available());

        // `mark_pending_gpu_writes_submitted` must prune completed `lazy2` on
        // layer 0 while preserving unevaluated `lazy_l1` on layer 1 AND keeping
        // `gpu_busy = true` until an explicit GPU sync occurs.
        pool.mark_pending_gpu_writes_submitted();
        assert!(pool.layers[0].pending_readers.is_empty());
        assert!(pool.layers[0].gpu_busy);
        assert_eq!(pool.layers[1].pending_readers.len(), 1);
        assert!(pool.layers[1].gpu_busy);

        // An already-available reader must not grow `pending_readers`.
        pool.record_kv_reader(0, &lazy2);
        assert!(pool.layers[0].pending_readers.is_empty());
        assert!(pool.layers[0].gpu_busy);
    }

    #[test]
    fn ssd_kv_preflight_and_writer_health_check() {
        assert!(SsdKvPreflight::prepare_empty(0, 64).is_err());
        assert!(SsdKvPreflight::prepare_empty(1, 0).is_err());

        let preflight = SsdKvPreflight::prepare_empty(2, 64).unwrap();
        if !SsdKvPlanes::is_supported() {
            return;
        }
        // Reject mismatched token count or zero hot slots cleanly.
        assert!(SsdKvPool::from_preflight(preflight, 0, Vec::new()).is_err());

        let preflight = SsdKvPreflight::prepare_empty(2, 64).unwrap();
        let mut pool = SsdKvPool::from_preflight(preflight, 4, Vec::new()).unwrap();
        assert!(pool.check_writer_health().is_ok());

        pool.inject_writer_error_for_test("simulated ENOSPC");
        let health_err = pool
            .check_writer_health()
            .expect_err("injected writer error must fail check_writer_health");
        assert!(health_err.reason.contains("simulated ENOSPC"));
        let reset_err = pool
            .reset()
            .expect_err("injected writer error must fail reset()");
        assert!(reset_err.reason.contains("simulated ENOSPC"));
    }

    #[test]
    fn ssd_kv_swap_free_space_preflight_and_shutdown_io_idempotent() {
        {
            let _guard = scoped_swap_free_space_override(Some(1024));
            let err = SwapFile::create(2, 256, 32)
                .err()
                .expect("1024 bytes available must fail SwapFile::create free-space preflight");
            assert!(
                err.reason.contains("insufficient free disk space"),
                "expected insufficient free disk space error, got: {}",
                err.reason
            );
        }
        // Restored after guard drop: SwapFile::create succeeds on normal disk.
        assert!(SwapFile::create(2, 256, 32).is_ok());

        if !SsdKvPlanes::is_supported() {
            return;
        }
        let mut pool = SsdKvPool::new(1, 4, 64).unwrap();
        // Calling `shutdown_io()` twice before `Drop` must be cleanly idempotent.
        pool.shutdown_io();
        pool.shutdown_io();
        drop(pool);
    }

    #[test]
    fn ssd_kv_staging_extract_cancellable_checks_before_swap_per_layer_and_every_16_pages() {
        if !crate::accelerator::host_has_metal() {
            return;
        }

        use mlx_paged_attn::metal::MetalDtype;
        use mlx_paged_attn::{LayerKVPool, PageLayout, PagedAttentionConfig};

        const NUM_LAYERS: usize = 2;
        const NUM_PAGES: u32 = 20; // > 16 pages so every-16-pages check fires at page 16!
        const SEQ_TOKENS: usize = (NUM_PAGES as usize) * 32;

        let config = PagedAttentionConfig {
            block_size: 32,
            gpu_memory_mb: 256,
            head_size: 256,
            num_kv_heads: 2,
            num_layers: NUM_LAYERS as u32,
            max_seq_len: Some(SEQ_TOKENS as u32),
            max_batch_size: Some(1),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let source_pool =
            LayerKVPool::new_with_layout(config, NUM_PAGES, NUM_PAGES, MetalDtype::Int8, layout)
                .unwrap();
        let page_ids: Vec<u32> = (0..NUM_PAGES).collect();

        // Full run: 1 pre-swap + 2 layers * (1 layer-start + 1 at page 16) = 5 checks.
        let checks = AtomicUsize::new(0);
        // SAFETY: Single-threaded test with exclusive ownership of `source_pool` and no GPU work.
        let staged = unsafe {
            SsdKvStaging::extract_from_paged_cancellable(
                &source_pool,
                &page_ids,
                SEQ_TOKENS,
                1024,
                || {
                    checks.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
        }
        .unwrap();
        assert_eq!(checks.load(Ordering::Relaxed), 5);
        drop(staged);

        // Cancel on check #3 (page 16 of layer 0): aborts mid-layer!
        let abort_checks = AtomicUsize::new(0);
        // SAFETY: Single-threaded test with exclusive ownership of `source_pool` and no GPU work.
        let err = unsafe {
            SsdKvStaging::extract_from_paged_cancellable(
                &source_pool,
                &page_ids,
                SEQ_TOKENS,
                1024,
                || {
                    let n = abort_checks.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 3 {
                        Err(Error::from_reason("prefill cancelled"))
                    } else {
                        Ok(())
                    }
                },
            )
        }
        .err()
        .expect("check #3 at page 16 must abort staging");
        assert!(err.reason.contains("prefill cancelled"));
        assert_eq!(abort_checks.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn ssd_kv_allocate_from_preflight_defers_hydration_and_fires_barrier() {
        if !SsdKvPlanes::is_supported() {
            return;
        }
        use mlx_paged_attn::metal::MetalDtype;
        use mlx_paged_attn::{LayerKVPool, PageLayout, PagedAttentionConfig};

        // Empty preflight requires no hydration.
        let empty_pf = SsdKvPreflight::prepare_empty(2, 64).unwrap();
        let (_empty_pool, empty_hydration) =
            SsdKvPool::allocate_from_preflight(empty_pf, 4, Vec::new()).unwrap();
        assert!(empty_hydration.is_none());

        // Staged migration with a non-4-aligned frontier (35 tokens: 9 blocks,
        // partial frontier block 8) returns `Some(hydration)` and performs zero
        // hydration until `hydrate_from_staging` is explicitly invoked.
        const NUM_LAYERS: usize = 2;
        const SEQ_TOKENS: usize = 35;
        let config = PagedAttentionConfig {
            block_size: 32,
            gpu_memory_mb: 256,
            head_size: 256,
            num_kv_heads: 2,
            num_layers: NUM_LAYERS as u32,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let source_pool =
            LayerKVPool::new_with_layout(config, 2, 2, MetalDtype::Int8, layout).unwrap();
        // SAFETY: Single-threaded test with exclusive ownership of `source_pool`.
        let staging =
            unsafe { SsdKvStaging::extract_from_paged(&source_pool, &[0, 1], SEQ_TOKENS, 128) }
                .unwrap();
        let preflight = SsdKvPreflight::from_staging(staging).unwrap();
        let tokens: Vec<u32> = (0..SEQ_TOKENS as u32).collect();
        let (mut pool, hydration) = SsdKvPool::allocate_from_preflight(preflight, 8, tokens)
            .expect("allocate_from_preflight must succeed");
        let hydration = hydration.expect("non-empty staged migration must return SsdKvHydration");

        // Before `hydrate_from_staging`: no blocks marked on_disk or pre-faulted.
        for layer_slots in &pool.layers {
            assert!(layer_slots.on_disk.iter().all(|&b| b == 0));
            assert_eq!(layer_slots.logical_to_slot[8], -1);
            assert!(!layer_slots.evicted_any);
        }

        // Verify the deterministic hydration barrier triggers during `hydrate_from_staging`.
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let _guard = scoped_hydration_barrier_for_test(Arc::clone(&entered), Arc::clone(&release));
        std::thread::scope(|scope| {
            let entered_obs = Arc::clone(&entered);
            let release_obs = Arc::clone(&release);
            let obs = scope.spawn(move || {
                let (mu, cv) = &*entered_obs;
                let mut reached = mu.lock().unwrap();
                while !*reached {
                    reached = cv.wait(reached).unwrap();
                }
                let (rmu, rcv) = &*release_obs;
                let mut go = rmu.lock().unwrap();
                *go = true;
                rcv.notify_all();
            });
            pool.hydrate_from_staging(hydration).unwrap();
            obs.join().unwrap();
        });

        for layer_slots in &pool.layers {
            assert!(layer_slots.on_disk[..9].iter().all(|&b| b == 1));
            assert_eq!(layer_slots.logical_to_slot[8], 0);
            assert_eq!(layer_slots.slot_to_logical[0], 8);
            assert_eq!(layer_slots.dirty[0], 1);
            assert!(layer_slots.evicted_any);
        }
    }

    #[test]
    fn ssd_kv_reset_cancellable_preserves_state_on_cancel_during_drain() {
        if !crate::accelerator::host_has_metal() {
            return;
        }

        let mut pool = SsdKvPool::new(2, 4, 64).unwrap();
        let tokens: Vec<u32> = (10..58).collect();
        pool.record_tokens(&tokens).unwrap();

        // Populate 12 blocks across both layers so blocks 0..8 spill to SSD and
        // blocks 8..12 stay hot in `planes`.
        for wave in (0..12u32).step_by(4) {
            for layer in 0..2 {
                pool.prepare_write_blocks(
                    layer,
                    (wave as usize) * SSD_KV_PAGE_TOKENS,
                    4 * SSD_KV_PAGE_TOKENS,
                )
                .unwrap();
                for b in wave..(wave + 4) {
                    let s = pool.layers[layer].logical_to_slot[b as usize];
                    // SAFETY: Single-threaded test with exclusive ownership of `pool`.
                    unsafe {
                        pool.planes
                            .write_kv_slot(layer, s as u32, &make_tagged_record(layer, b, 7))
                            .unwrap();
                    }
                }
            }
        }
        // Populate `index_array` views so we verify `quiesce_for_reset` keeps them intact.
        for layer in 0..2 {
            let _ = pool.index_pool_array(layer).unwrap();
            assert!(pool.layers[layer].index_array.is_some());
        }

        // Trip cancellation DURING `writer.drain()`.
        let cancelled = Arc::new(AtomicBool::new(false));
        let hook_fired = Arc::new(AtomicBool::new(false));
        {
            let c_hook = Arc::clone(&cancelled);
            let f_hook = Arc::clone(&hook_fired);
            pool.set_writer_drain_hook_for_test(move || {
                f_hook.store(true, Ordering::Release);
                c_hook.store(true, Ordering::Release);
            });
        }
        let outcome = pool
            .reset_cancellable(|| {
                if cancelled.load(Ordering::Acquire) {
                    Err(Error::from_reason("prefill cancelled"))
                } else {
                    Ok(())
                }
            })
            .expect("post-drain cancellation must return Ok(Cancelled), not writer Err");
        assert!(hook_fired.load(Ordering::Acquire));
        assert!(
            matches!(outcome, SsdKvResetOutcome::Cancelled(ref err) if err.reason.contains("cancelled"))
        );

        // Tokens, layer metadata, index_array views, hot slots, and spilled cold
        // blocks MUST all remain completely intact!
        assert_eq!(pool.request_tokens(), tokens.as_slice());
        for layer in 0..2 {
            assert!(pool.has_cold_blocks(layer));
            assert!(pool.layers[layer].index_array.is_some());
            for b in 8..12u32 {
                let s = pool.layers[layer].logical_to_slot[b as usize];
                assert!(s >= 0, "hot block {b} must stay resident after cancel");
                let mut actual = [0u8; SSD_KV_RECORD_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `pool`.
                unsafe {
                    pool.planes
                        .read_kv_slot(layer, s as u32, &mut actual)
                        .unwrap();
                }
                assert_eq!(actual, make_tagged_record(layer, b, 7));
            }
            // Verify cold blocks fault back bit-exact from SSD too.
            pool.ensure_blocks_resident_and_build_table(layer, &[0, 1, 2, 3], 12)
                .unwrap();
            for b in 0..4u32 {
                let s = pool.layers[layer].logical_to_slot[b as usize];
                assert!(s >= 0);
                let mut actual = [0u8; SSD_KV_RECORD_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `pool`.
                unsafe {
                    pool.planes
                        .read_kv_slot(layer, s as u32, &mut actual)
                        .unwrap();
                }
                assert_eq!(actual, make_tagged_record(layer, b, 7));
            }
        }

        // Clearing cancellation lets `reset_cancellable` commit cleanly.
        cancelled.store(false, Ordering::Release);
        let ok_outcome = pool.reset_cancellable(|| Ok(())).unwrap();
        assert!(matches!(ok_outcome, SsdKvResetOutcome::Reset));
        assert!(pool.request_tokens().is_empty());
        for layer_slots in &pool.layers {
            assert!(!layer_slots.evicted_any);
            assert!(layer_slots.index_array.is_none());
            assert_eq!(layer_slots.free_slots.len(), 4);
        }

        // A sticky writer I/O error still surfaces as `Err`, NOT `Cancelled`.
        pool.inject_writer_error_for_test("simulated drain failure");
        let io_err = pool
            .reset_cancellable(|| Ok(()))
            .err()
            .expect("writer I/O error must return Err from reset_cancellable");
        assert!(io_err.reason.contains("simulated drain failure"));
    }

    #[test]
    fn ssd_kv_detach_io_releases_planes_without_joining_workers_until_dropped() {
        if !SsdKvPlanes::is_supported() {
            return;
        }
        let mut pool = SsdKvPool::new(2, 8, 128).unwrap();
        let _ = pool.index_pool_array(0).unwrap();

        // Exercise a parallel multi-run `ReadPool` dispatch (>2 non-contiguous
        // runs) before `detach_io` to verify no reader worker retains `planes`.
        for wave in (0..16u32).step_by(4) {
            pool.prepare_write_blocks(0, (wave as usize) * SSD_KV_PAGE_TOKENS, 16)
                .unwrap();
            for b in wave..(wave + 4) {
                let s = pool.layers[0].logical_to_slot[b as usize];
                // SAFETY: Single-threaded test with exclusive ownership of `pool`.
                unsafe {
                    pool.planes
                        .write_kv_slot(0, s as u32, &make_tagged_record(0, b, 3))
                        .unwrap();
                }
            }
        }
        pool.writer.drain().unwrap();
        pool.ensure_blocks_resident_and_build_table(0, &[0, 2, 4, 6], 16)
            .unwrap();
        let planes_weak = Arc::downgrade(&pool.planes);

        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        pool.set_writer_shutdown_barrier_for_test(Arc::clone(&entered), Arc::clone(&release));

        // `detach_io` must release Metal planes/views immediately (refcount -> 0)
        // WITHOUT signaling shutdown or joining the writer thread.
        let detached = pool.detach_io();
        assert!(
            planes_weak.upgrade().is_none(),
            "detach_io must release the final Arc<SsdKvPlanes> immediately before workers join"
        );
        assert!(
            !*entered.0.lock().unwrap(),
            "detach_io must not signal or join WriteBehind before SsdKvDetachedIo is dropped"
        );

        // Dropping `SsdKvDetachedIo` must signal shutdown and join the writer.
        std::thread::scope(|scope| {
            let entered_obs = Arc::clone(&entered);
            let release_obs = Arc::clone(&release);
            let obs = scope.spawn(move || {
                let (mu, cv) = &*entered_obs;
                let mut reached = mu.lock().unwrap();
                while !*reached {
                    let (guard, timeout) = cv
                        .wait_timeout(reached, std::time::Duration::from_secs(10))
                        .unwrap();
                    assert!(
                        !timeout.timed_out(),
                        "timed out waiting for detached WriteBehind to reach shutdown barrier"
                    );
                    reached = guard;
                }
                let (rmu, rcv) = &*release_obs;
                let mut go = rmu.lock().unwrap();
                *go = true;
                rcv.notify_all();
            });
            drop(detached);
            obs.join().expect("observer thread must not panic");
        });
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ssd_kv_swap_file_zero_ubc_mincore_and_concurrent_rmw_hygiene() {
        use std::os::unix::io::AsRawFd;

        fn count_resident_pages_fd(fd: std::os::unix::io::RawFd, len: usize) -> (usize, usize) {
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            let n_pages = len.div_ceil(page_size);
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED, "mmap failed");
            let mut vec = vec![0u8; n_pages];
            let rc = unsafe { libc::mincore(ptr, len, vec.as_mut_ptr() as *mut libc::c_char) };
            assert_eq!(rc, 0, "mincore failed");
            unsafe {
                libc::munmap(ptr, len);
            }
            (vec.iter().filter(|&&b| (b & 1) != 0).count(), n_pages)
        }

        // 1. Write 64 packed 4,160-byte records individually (exercising partial
        //    16 KiB head/tail RMW on shared pages) + read all 64 back -> 0 UBC pages!
        let swap = Arc::new(SwapFile::create(1, 64, 4).expect("SwapFile::create"));
        assert_eq!(
            swap.index_area_base % (SWAP_IO_ALIGN as u64),
            0,
            "index_area_base must be 16 KiB-aligned"
        );
        let mut scratch = AlignedSwapBuf::new();
        for b in 0..64u32 {
            let rec = make_tagged_record(0, b, 11);
            let off = swap.kv_offset(0, b);
            swap.write_all_at_with_buf(off, &rec, &mut scratch)
                .expect("aligned swap write");
        }
        // Verify bit-exact read back via aligned scratch.
        for b in 0..64u32 {
            let expected = make_tagged_record(0, b, 11);
            let off = swap.kv_offset(0, b);
            let got = swap
                .read_exact_at_aligned(off, SSD_KV_RECORD_BYTES, &mut scratch)
                .expect("aligned swap read");
            assert_eq!(got, &expected[..], "block {b} mismatch after RMW");
        }
        let swap_len = swap.file.metadata().expect("swap metadata").len() as usize;
        assert_eq!(swap_len % SWAP_IO_ALIGN, 0);
        let (swap_resident, swap_pages) = count_resident_pages_fd(swap.file.as_raw_fd(), swap_len);
        assert_eq!(
            swap_resident, 0,
            "SwapFile F_NOCACHE aligned RMW + read must leave 0/{swap_pages} pages in UBC (got {swap_resident})"
        );

        // 2. Positive control: normal cached temp file write+read MUST populate UBC.
        let ctrl_path = std::env::temp_dir().join(format!(
            "ssd_kv_mincore_ctrl_{}_{}.tmp",
            std::process::id(),
            Uuid::new_v4()
        ));
        {
            use std::io::{Read, Seek, SeekFrom, Write};
            let mut ctrl = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&ctrl_path)
                .unwrap();
            let blob = vec![0x5Au8; swap_len];
            ctrl.write_all(&blob).unwrap();
            ctrl.seek(SeekFrom::Start(0)).unwrap();
            let mut back = vec![0u8; swap_len];
            ctrl.read_exact(&mut back).unwrap();
            let (ctrl_res, ctrl_pages) = count_resident_pages_fd(ctrl.as_raw_fd(), swap_len);
            assert!(
                ctrl_res > 0,
                "positive control cached file must populate UBC (got 0/{ctrl_pages})"
            );
        }
        let _ = std::fs::remove_file(&ctrl_path);

        // 3. Concurrent stress: writer thread updates odd blocks via WriteBehind
        //    RMW while reader threads continuously read even sibling blocks
        //    sharing the exact same 16 KiB pages!
        let done = Arc::new(AtomicBool::new(false));
        std::thread::scope(|scope| {
            for r_id in 0..3usize {
                let swap_r = Arc::clone(&swap);
                let done_r = Arc::clone(&done);
                scope.spawn(move || {
                    let mut r_scratch = AlignedSwapBuf::new();
                    let mut iter = 0usize;
                    while !done_r.load(Ordering::Acquire) || iter < 10 {
                        for b in (0..64u32).step_by(2) {
                            let expected = make_tagged_record(0, b, 11);
                            let off = swap_r.kv_offset(0, b);
                            let got = swap_r
                                .read_exact_at_aligned(off, SSD_KV_RECORD_BYTES, &mut r_scratch)
                                .expect("concurrent reader pread");
                            assert_eq!(
                                got,
                                &expected[..],
                                "reader {r_id} observed corruption on even block {b}"
                            );
                        }
                        iter += 1;
                    }
                });
            }

            let mut w_scratch = AlignedSwapBuf::new();
            for round in 0..8u8 {
                for b in (1..64u32).step_by(2) {
                    let rec = make_tagged_record(0, b, 100 + round);
                    let off = swap.kv_offset(0, b);
                    swap.write_all_at_with_buf(off, &rec, &mut w_scratch)
                        .expect("concurrent writer RMW");
                }
            }
            done.store(true, Ordering::Release);
        });

        // Verify final state of both even (untouched) and odd (round 7) blocks.
        for b in 0..64u32 {
            let tag = if b % 2 == 0 { 11 } else { 107 };
            let expected = make_tagged_record(0, b, tag);
            let got = swap
                .read_exact_at_aligned(swap.kv_offset(0, b), SSD_KV_RECORD_BYTES, &mut scratch)
                .unwrap();
            assert_eq!(got, &expected[..], "final mismatch on block {b}");
        }
        let (final_resident, _) = count_resident_pages_fd(swap.file.as_raw_fd(), swap_len);
        assert_eq!(
            final_resident, 0,
            "SwapFile must remain 0-UBC after concurrent RMW stress (got {final_resident})"
        );
    }
}
