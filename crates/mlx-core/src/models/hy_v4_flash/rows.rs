//! Engram table rows (F8_E4M3 `head_dim` B/row or Q8_0 `(head_dim / 32) * 34`
//! B/row) read by `pread` through the load's one shard set (`F_NOCACHE` +
//! `F_RDAHEAD 0` on macOS, per-worker `FILE_FLAG_NO_BUFFERING` on Windows;
//! never mapped, never a Metal buffer). Misses are coalesced into 16 KiB-aligned
//! page spans up to `MAX_COALESCE_BYTES`, served by a persistent worker pool
//! with one reusable `AlignedBuf` per worker and a bounded raw-row LRU cache.
//!
//! Supported on-disk encodings:
//! - Type 43 (`GgufTensorType::MXFP8` tag): read as raw F8_E4M3 only when its
//!   bytes to the end of the shard are exactly `rows · head_dim`; the MXFP8
//!   size (`rows · head_dim / 32 · 33`) and any other size are refused.
//! - Type 8 (`GgufTensorType::Q8_0`): `(head_dim / 32) * 34` bytes/row, located
//!   anywhere in the shard (`base + rows * row_bytes <= file_len`, not EOF).

use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(test)]
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use napi::{Error, Result};

use super::f8::decode_f8_rows;
#[cfg(test)]
use super::scan::Scan;
use super::scan::{ENGRAM_TABLE, Located};
use crate::models::engram_hash::EngramConfig;
use crate::moe_stream::io::{AlignedBuf, Extent, ShardSet};
use crate::utils::gguf::GgufTensorType;

const ALIGN: u64 = 16 << 10;
#[cfg(not(target_os = "macos"))]
const MMAP_PAGE: u64 = 4 << 10;
#[cfg(not(target_os = "macos"))]
const MIN_AUTO_MMAP_BYTES: u64 = 4 << 20;
pub(crate) const MAX_COALESCE_BYTES: u64 = 256 << 10;
pub const DEFAULT_ENGRAM_THREADS: usize = 16;
pub const ENGRAM_CACHE_ENV: &str = "MLX_HY4_ENGRAM_CACHE_MB";
pub const DEFAULT_ENGRAM_CACHE_MB: usize = 256;
/// Opt-in / opt-out for OS page-cached mmap of `per_layer_token_embd.weight`
/// on non-macOS CUDA hosts (`1`/`true` forces on, `0`/`false` forces off,
/// unset auto-enables on CUDA when table size >= 4 MiB). Ignored on macOS.
pub const ENGRAM_MMAP_ENV: &str = "MLX_HY4_ENGRAM_MMAP";

#[cfg(not(target_os = "macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MmapPolicy {
    Auto,
    ForceOn,
    ForceOff,
}

#[cfg(not(target_os = "macos"))]
fn parse_mmap_policy(raw: Option<&str>) -> MmapPolicy {
    let Some(v) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return MmapPolicy::Auto;
    };
    if v == "0"
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("no")
    {
        MmapPolicy::ForceOff
    } else if v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("yes")
    {
        MmapPolicy::ForceOn
    } else {
        MmapPolicy::Auto
    }
}

#[cfg(not(target_os = "macos"))]
mod os_mmap {
    use std::fs::File;

    use napi::Result;

    use super::bad;

    #[cfg(windows)]
    mod imp {
        use std::ffi::c_void;
        use std::fs::File;
        use std::os::windows::io::AsRawHandle;
        use std::ptr::null;
        use std::sync::OnceLock;

        use napi::Result;

        use super::bad;

        const PAGE_READONLY: u32 = 0x02;
        const FILE_MAP_READ: u32 = 0x0004;

        #[repr(C)]
        struct Win32MemoryRangeEntry {
            virtual_address: *mut c_void,
            number_of_bytes: usize,
        }

        type PrefetchVirtualMemoryFn =
            unsafe extern "system" fn(*mut c_void, usize, *mut Win32MemoryRangeEntry, u32) -> i32;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateFileMappingW(
                hFile: *mut c_void,
                lpFileMappingAttributes: *const c_void,
                flProtect: u32,
                dwMaximumSizeHigh: u32,
                dwMaximumSizeLow: u32,
                lpName: *const u16,
            ) -> *mut c_void;
            fn MapViewOfFile(
                hFileMappingObject: *mut c_void,
                dwDesiredAccess: u32,
                dwFileOffsetHigh: u32,
                dwFileOffsetLow: u32,
                dwNumberOfBytesToMap: usize,
            ) -> *mut c_void;
            fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
            fn CloseHandle(hObject: *mut c_void) -> i32;
            fn GetCurrentProcess() -> *mut c_void;
            fn GetModuleHandleA(lpModuleName: *const u8) -> *mut c_void;
            fn GetProcAddress(hModule: *mut c_void, lpProcName: *const u8) -> *const c_void;
        }

        fn prefetch_virtual_memory_fn() -> Option<PrefetchVirtualMemoryFn> {
            static FN: OnceLock<Option<PrefetchVirtualMemoryFn>> = OnceLock::new();
            *FN.get_or_init(|| {
                // SAFETY: `kernel32.dll` is always loaded in Win32 processes and
                // both string literals are NUL-terminated ASCII.
                unsafe {
                    let hmod = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
                    if hmod.is_null() {
                        return None;
                    }
                    let proc = GetProcAddress(hmod, c"PrefetchVirtualMemory".as_ptr().cast());
                    if proc.is_null() {
                        return None;
                    }
                    Some(std::mem::transmute::<*const c_void, PrefetchVirtualMemoryFn>(proc))
                }
            })
        }

        pub(in super::super) struct MmapRegion {
            ptr: *const u8,
            len: usize,
            mapping: *mut c_void,
        }

        // SAFETY: Read-only immutable view of an immutable GGUF shard file.
        unsafe impl Send for MmapRegion {}
        // SAFETY: Read-only immutable view shared across Engram decode workers.
        unsafe impl Sync for MmapRegion {}

        impl MmapRegion {
            pub(in super::super) fn map_readonly(file: &File, file_len: u64) -> Result<Self> {
                let len = usize::try_from(file_len)
                    .map_err(|_| bad(format!("mmap length {file_len} exceeds usize")))?;
                if len == 0 {
                    return Err(bad("cannot mmap empty file"));
                }
                let handle = file.as_raw_handle();
                // SAFETY: `handle` is a valid open read-only file handle; `CreateFileMappingW`
                // and `MapViewOfFile` map the full file read-only (`PAGE_READONLY` / `FILE_MAP_READ`).
                let mapping =
                    unsafe { CreateFileMappingW(handle, null(), PAGE_READONLY, 0, 0, null()) };
                if mapping.is_null() {
                    return Err(bad(format!(
                        "CreateFileMappingW failed: {}",
                        std::io::Error::last_os_error()
                    )));
                }
                let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
                if ptr.is_null() {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        CloseHandle(mapping);
                    }
                    return Err(bad(format!("MapViewOfFile failed: {err}")));
                }
                Ok(Self {
                    ptr: ptr.cast::<u8>(),
                    len,
                    mapping,
                })
            }

            #[inline]
            pub(in super::super) fn as_slice(&self) -> &[u8] {
                // SAFETY: `self.ptr` is a valid read-only mapping of `self.len` bytes
                // alive for `&self`.
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }

            pub(in super::super) fn prefetch_ranges(&self, ranges: &[(usize, usize)]) {
                if ranges.is_empty() {
                    return;
                }
                let Some(prefetch_fn) = prefetch_virtual_memory_fn() else {
                    return;
                };
                let base = self.ptr as usize;
                let mut entries: Vec<Win32MemoryRangeEntry> = Vec::with_capacity(ranges.len());
                for &(off, len) in ranges {
                    if len == 0 || off >= self.len {
                        continue;
                    }
                    let clamped = len.min(self.len - off);
                    entries.push(Win32MemoryRangeEntry {
                        virtual_address: (base + off) as *mut c_void,
                        number_of_bytes: clamped,
                    });
                }
                if entries.is_empty() {
                    return;
                }
                // SAFETY: Every entry points inside `[self.ptr, self.ptr + self.len)` and
                // `PrefetchVirtualMemory` is a non-mutating OS page-in hint.
                unsafe {
                    let _ =
                        prefetch_fn(GetCurrentProcess(), entries.len(), entries.as_mut_ptr(), 0);
                }
            }
        }

        impl Drop for MmapRegion {
            fn drop(&mut self) {
                // SAFETY: `ptr` came from `MapViewOfFile` and `mapping` from `CreateFileMappingW`.
                unsafe {
                    let _ = UnmapViewOfFile(self.ptr.cast::<c_void>());
                    let _ = CloseHandle(self.mapping);
                }
            }
        }
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    mod imp {
        use std::ffi::c_void;
        use std::fs::File;
        use std::os::fd::AsRawFd;
        use std::ptr::null_mut;

        use napi::Result;

        use super::bad;

        pub(in super::super) struct MmapRegion {
            ptr: *const u8,
            len: usize,
        }

        // SAFETY: Read-only immutable view of an immutable GGUF shard file.
        unsafe impl Send for MmapRegion {}
        // SAFETY: Read-only immutable view shared across Engram decode workers.
        unsafe impl Sync for MmapRegion {}

        impl MmapRegion {
            pub(in super::super) fn map_readonly(file: &File, file_len: u64) -> Result<Self> {
                let len = usize::try_from(file_len)
                    .map_err(|_| bad(format!("mmap length {file_len} exceeds usize")))?;
                if len == 0 {
                    return Err(bad("cannot mmap empty file"));
                }
                // SAFETY: `file` is an open read-only file descriptor; `MAP_PRIVATE | PROT_READ`
                // maps `[0, len)` read-only.
                let ptr = unsafe {
                    libc::mmap(
                        null_mut(),
                        len,
                        libc::PROT_READ,
                        libc::MAP_PRIVATE,
                        file.as_raw_fd(),
                        0,
                    )
                };
                if ptr == libc::MAP_FAILED {
                    return Err(bad(format!(
                        "mmap failed: {}",
                        std::io::Error::last_os_error()
                    )));
                }
                Ok(Self {
                    ptr: ptr.cast::<u8>(),
                    len,
                })
            }

            #[inline]
            pub(in super::super) fn as_slice(&self) -> &[u8] {
                // SAFETY: `self.ptr` is a valid read-only mapping of `self.len` bytes
                // alive for `&self`.
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }

            pub(in super::super) fn prefetch_ranges(&self, ranges: &[(usize, usize)]) {
                let base = self.ptr as usize;
                for &(off, len) in ranges {
                    if len == 0 || off >= self.len {
                        continue;
                    }
                    let clamped = len.min(self.len - off);
                    // SAFETY: `[base + off, base + off + clamped)` lies inside the mapping;
                    // `MADV_WILLNEED` is a non-mutating OS page-in hint.
                    unsafe {
                        let _ = libc::madvise(
                            (base + off) as *mut c_void,
                            clamped,
                            libc::MADV_WILLNEED,
                        );
                    }
                }
            }
        }

        impl Drop for MmapRegion {
            fn drop(&mut self) {
                // SAFETY: `ptr` and `len` came from `libc::mmap`.
                unsafe {
                    let _ = libc::munmap(self.ptr as *mut c_void, self.len);
                }
            }
        }
    }

    #[cfg(not(any(windows, unix)))]
    mod imp {
        use std::fs::File;

        use napi::Result;

        use super::bad;

        pub(in super::super) struct MmapRegion;

        impl MmapRegion {
            pub(in super::super) fn map_readonly(_file: &File, _file_len: u64) -> Result<Self> {
                Err(bad("mmap unsupported on this platform"))
            }

            pub(in super::super) fn as_slice(&self) -> &[u8] {
                &[]
            }

            pub(in super::super) fn prefetch_ranges(&self, _ranges: &[(usize, usize)]) {}
        }
    }

    pub(super) use imp::MmapRegion;

    pub(super) fn try_map(file: &File, file_len: u64) -> Result<MmapRegion> {
        MmapRegion::map_readonly(file, file_len)
    }
}

#[cfg(not(target_os = "macos"))]
fn coalesce_mmap_ranges(
    id_slices: &[&[u32]],
    base: u64,
    row_bytes: usize,
    file_len: u64,
) -> (Vec<(usize, usize)>, u64) {
    if row_bytes == 0 || file_len == 0 {
        return (Vec::new(), 0);
    }
    let total_ids: usize = id_slices.iter().map(|s| s.len()).sum();
    if total_ids == 0 {
        return (Vec::new(), 0);
    }
    let stride = row_bytes as u64;
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(total_ids);
    for slice in id_slices {
        for &id in *slice {
            let off = base + u64::from(id) * stride;
            let start = off & !(MMAP_PAGE - 1);
            let end = (off + stride)
                .checked_next_multiple_of(MMAP_PAGE)
                .unwrap_or(file_len)
                .min(file_len);
            if end > start {
                intervals.push((start, end));
            }
        }
    }
    if intervals.is_empty() {
        return (Vec::new(), 0);
    }
    intervals.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    let mut total_bytes = 0u64;
    let (mut cur_s, mut cur_e) = intervals[0];
    for (s, e) in intervals.into_iter().skip(1) {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            total_bytes += cur_e - cur_s;
            merged.push((cur_s as usize, (cur_e - cur_s) as usize));
            cur_s = s;
            cur_e = e;
        }
    }
    total_bytes += cur_e - cur_s;
    merged.push((cur_s as usize, (cur_e - cur_s) as usize));
    (merged, total_bytes)
}

/// Minimum cached-row hit count to offload row decoding to the Engram
/// worker pool when a prefetch has zero miss spans.
const HIT_OFFLOAD_MIN_ROWS: usize = 16;
/// Rows per worker hit-decode chunk.
const HIT_CHUNK_ROWS: usize = 32;

const NONE: u32 = u32::MAX;
/// Per-entry index budget alongside `head_dim` raw bytes and `LruNode` (12 B):
/// at `head_dim = 96`, 128 B/entry fits 2,097,152 rows inside 256 MiB.
const CACHE_INDEX_OVERHEAD: usize = 20;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 Engram rows: {msg}"))
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Decoded rows `[ids.len(), head_dim]` (f32, exact) for global row ids of
/// the one table, laid out `[pos][col]` for Engram layer `layer` (its index
/// in the Engram layer list).
pub trait EngramRows {
    fn rows(&self, layer: usize, ids: &[u32]) -> Result<Vec<f32>>;

    fn prefetch(&self, _layer: usize, _ids: &[u32]) -> Result<Option<PrefetchHandle>> {
        Ok(None)
    }

    /// Prefetches multiple Engram layers together. On OS page-cached mmap
    /// tables, issues one batched `PrefetchVirtualMemory` / `MADV_WILLNEED`
    /// across all requested layers before dispatching decode jobs.
    fn prefetch_all(&self, layers: &[(usize, &[u32])]) -> Result<Vec<Option<PrefetchHandle>>> {
        layers
            .iter()
            .map(|&(layer, ids)| self.prefetch(layer, ids))
            .collect()
    }

    fn take_prefetched(&self, handle: PrefetchHandle) -> Result<Vec<f32>> {
        handle.wait()
    }

    /// Whether [`Self::prefetch`] populates an in-memory row cache that
    /// subsequent lookups can reuse.
    fn cache_enabled(&self) -> bool {
        false
    }
}

const Q8_0_VALUES: usize = 32;
const Q8_0_BYTES: usize = 34;

/// On-disk encoding of `per_layer_token_embd.weight`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramRowFormat {
    /// Raw F8_E4M3 (type 43 tag), 1 B/elem, located at shard EOF.
    F8E4M3,
    /// GGUF Q8_0 (type 8), `(head_dim / 32) * 34` B/row, located anywhere in shard.
    Q8_0,
}

impl EngramRowFormat {
    pub fn row_bytes(self, head_dim: usize) -> Result<usize> {
        if head_dim == 0 {
            return Err(bad("empty engram head_dim"));
        }
        match self {
            Self::F8E4M3 => Ok(head_dim),
            Self::Q8_0 => {
                if !head_dim.is_multiple_of(Q8_0_VALUES) {
                    return Err(bad(format!(
                        "Q8_0 engram head_dim {head_dim} is not divisible by {Q8_0_VALUES}"
                    )));
                }
                (head_dim / Q8_0_VALUES)
                    .checked_mul(Q8_0_BYTES)
                    .ok_or_else(|| bad("Q8_0 engram row_bytes overflows usize"))
            }
        }
    }
}

/// Validates that a Q8_0 Engram table `[n_rows, head_dim]` fits inside `file_len`
/// starting at `base` (does NOT require EOF) and returns `row_bytes`.
pub fn prove_q8_0_extent(file_len: u64, base: u64, n_rows: u64, head_dim: usize) -> Result<usize> {
    if n_rows == 0 || head_dim == 0 {
        return Err(bad(format!("empty table [{n_rows}, {head_dim}]")));
    }
    let row_bytes = EngramRowFormat::Q8_0.row_bytes(head_dim)?;
    let total = n_rows
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| bad("Q8_0 engram table size overflows u64"))?;
    let end = base
        .checked_add(total)
        .ok_or_else(|| bad("Q8_0 engram table end overflows u64"))?;
    if end > file_len {
        return Err(bad(format!(
            "Q8_0 table [{n_rows}, {head_dim}] ({total} bytes at {base}) runs past file end ({file_len})"
        )));
    }
    Ok(row_bytes)
}

/// Decodes one Q8_0 row (each 32-value block = LE f16 `d` + 32 signed i8 codes)
/// into `out` (exact f32), refusing non-finite block scales.
pub fn decode_q8_0_row(raw: &[u8], out: &mut [f32]) -> Result<()> {
    let blocks = raw.len() / Q8_0_BYTES;
    if !raw.len().is_multiple_of(Q8_0_BYTES) || blocks.checked_mul(Q8_0_VALUES) != Some(out.len()) {
        return Err(bad(format!(
            "Q8_0 row: {} bytes for {} values",
            raw.len(),
            out.len()
        )));
    }
    for (b, o) in raw
        .as_chunks::<Q8_0_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<Q8_0_VALUES>().0)
    {
        let d = half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
        if !d.is_finite() {
            return Err(bad("non-finite Q8_0 block scale"));
        }
        for (dst, &q) in o.iter_mut().zip(&b[2..]) {
            *dst = d * f32::from(i8::from_le_bytes([q]));
        }
    }
    Ok(())
}

fn decode_row(format: EngramRowFormat, raw: &[u8], out: &mut [f32]) -> Result<()> {
    match format {
        EngramRowFormat::F8E4M3 => decode_f8_rows(raw, out),
        EngramRowFormat::Q8_0 => decode_q8_0_row(raw, out),
    }
}

/// Accepts `extent` (bytes from the table start to the shard end) only as an
/// F8_E4M3 table of `n_rows × head_dim`.
pub fn prove_f8_extent(extent: u64, n_rows: u64, head_dim: usize) -> Result<()> {
    if n_rows == 0 || head_dim == 0 {
        return Err(bad(format!("empty table [{n_rows}, {head_dim}]")));
    }
    let f8 = n_rows
        .checked_mul(head_dim as u64)
        .ok_or_else(|| bad("table size overflows u64"))?;
    if extent == f8 {
        return Ok(());
    }
    let mxfp8 = head_dim
        .is_multiple_of(32)
        .then(|| n_rows.checked_mul(head_dim as u64 / 32 * 33))
        .flatten();
    if mxfp8 == Some(extent) {
        return Err(bad(format!(
            "{extent} bytes is an MXFP8 table [{n_rows}, {head_dim}], not F8_E4M3"
        )));
    }
    Err(bad(format!(
        "{extent} bytes to the end of the shard; F8_E4M3 [{n_rows}, {head_dim}] is {f8}"
    )))
}

/// One coalesced 16 KiB-aligned page read covering one or more sorted unique
/// miss row IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PageSpan {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) rows: Vec<u32>,
}

/// Coalesces unique miss row IDs into 16 KiB-aligned windows clipped at
/// `file_len`, merging consecutive windows whenever `next_start <= cur_end`
/// and the merged length is at most `MAX_COALESCE_BYTES`. `row_bytes` is the
/// byte stride per row (`head_dim` for F8_E4M3, `(head_dim / 32) * 34` for Q8_0).
pub(crate) fn coalesce_spans(
    miss_ids: &[u32],
    base: u64,
    row_bytes: usize,
    file_len: u64,
) -> Vec<PageSpan> {
    if miss_ids.is_empty() || row_bytes == 0 {
        return Vec::new();
    }
    let mut sorted = miss_ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let stride = row_bytes as u64;
    let mut spans: Vec<PageSpan> = Vec::new();
    for id in sorted {
        let off = base + u64::from(id) * stride;
        let win_start = off & !(ALIGN - 1);
        let win_end = (off + stride)
            .checked_next_multiple_of(ALIGN)
            .unwrap_or(file_len)
            .min(file_len);
        if let Some(cur) = spans.last_mut()
            && win_start <= cur.end
        {
            let merged_end = cur.end.max(win_end);
            if merged_end - cur.start <= MAX_COALESCE_BYTES {
                cur.end = merged_end;
                cur.rows.push(id);
                continue;
            }
        }
        spans.push(PageSpan {
            start: win_start,
            end: win_end,
            rows: vec![id],
        });
    }
    spans
}

struct LruNode {
    key: u32,
    prev: u32,
    next: u32,
}

/// Bounded raw-F8 LRU cache backed by a flat byte slab + intrusive doubly-linked
/// list. Only NaN-validated raw rows are inserted.
pub(crate) struct F8RowCache {
    head_dim: usize,
    cap: usize,
    head: u32,
    tail: u32,
    nodes: Vec<LruNode>,
    slab: Vec<u8>,
    index: HashMap<u32, u32>,
}

impl F8RowCache {
    pub(crate) fn new(cap_rows: usize, head_dim: usize) -> Self {
        let cap = if head_dim == 0 {
            0
        } else {
            cap_rows.min((NONE - 1) as usize)
        };
        Self {
            head_dim,
            cap,
            head: NONE,
            tail: NONE,
            nodes: Vec::new(),
            slab: Vec::new(),
            index: HashMap::new(),
        }
    }

    pub(crate) fn from_budget_bytes(budget_bytes: usize, head_dim: usize) -> Self {
        if budget_bytes == 0 || head_dim == 0 {
            return Self::new(0, head_dim);
        }
        let entry_bytes = head_dim + std::mem::size_of::<LruNode>() + CACHE_INDEX_OVERHEAD;
        Self::new(budget_bytes / entry_bytes, head_dim)
    }

    pub(crate) fn capacity(&self) -> usize {
        self.cap
    }

    pub(crate) fn len(&self) -> usize {
        self.index.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, row_id: u32) -> bool {
        self.index.contains_key(&row_id)
    }

    fn move_to_front(&mut self, slot: u32) {
        if self.head == slot {
            return;
        }
        let prev = self.nodes[slot as usize].prev;
        let next = self.nodes[slot as usize].next;
        if prev != NONE {
            self.nodes[prev as usize].next = next;
        }
        if next != NONE {
            self.nodes[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        let old_head = self.head;
        self.nodes[slot as usize].prev = NONE;
        self.nodes[slot as usize].next = old_head;
        if old_head != NONE {
            self.nodes[old_head as usize].prev = slot;
        }
        self.head = slot;
    }

    pub(crate) fn get(&mut self, row_id: u32) -> Option<&[u8]> {
        if self.cap == 0 {
            return None;
        }
        let &slot = self.index.get(&row_id)?;
        self.move_to_front(slot);
        let off = slot as usize * self.head_dim;
        Some(&self.slab[off..off + self.head_dim])
    }

    pub(crate) fn insert(&mut self, row_id: u32, raw: &[u8]) {
        if self.cap == 0 || raw.len() != self.head_dim {
            return;
        }
        if let Some(&slot) = self.index.get(&row_id) {
            let off = slot as usize * self.head_dim;
            self.slab[off..off + self.head_dim].copy_from_slice(raw);
            self.move_to_front(slot);
            return;
        }
        if self.nodes.len() < self.cap {
            if self.nodes.len() == self.nodes.capacity() {
                // Bounded geometric growth avoids both eager allocation on small tables
                // and Vec 2x overshoot past the configured MiB cap.
                let next_cap = (self.nodes.capacity().max(64) * 2).min(self.cap);
                let add = next_cap - self.nodes.len();
                self.nodes.reserve_exact(add);
                self.slab.reserve_exact(add * self.head_dim);
            }
            let slot = self.nodes.len() as u32;
            let old_head = self.head;
            self.nodes.push(LruNode {
                key: row_id,
                prev: NONE,
                next: old_head,
            });
            self.slab.extend_from_slice(raw);
            if old_head != NONE {
                self.nodes[old_head as usize].prev = slot;
            } else {
                self.tail = slot;
            }
            self.head = slot;
            self.index.insert(row_id, slot);
            return;
        }
        let slot = self.tail;
        let evicted = self.nodes[slot as usize].key;
        self.index.remove(&evicted);
        self.nodes[slot as usize].key = row_id;
        let off = slot as usize * self.head_dim;
        self.slab[off..off + self.head_dim].copy_from_slice(raw);
        self.index.insert(row_id, slot);
        self.move_to_front(slot);
    }
}

pub(crate) fn parse_cache_mb(raw: Option<&str>) -> Result<usize> {
    let Some(v) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(DEFAULT_ENGRAM_CACHE_MB);
    };
    v.parse::<usize>().map_err(|_| {
        bad(format!(
            "{ENGRAM_CACHE_ENV}={v:?}: expected a non-negative integer (MiB)"
        ))
    })
}

/// Which global rows each (layer, column) may address.
struct Columns {
    cols: usize,
    n_rows: u64,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
}

impl Columns {
    fn new(cfg: &EngramConfig, n_rows: u64) -> Result<Self> {
        let cols = cfg.n_cols();
        let want = cols * cfg.layers.len();
        if cols == 0 || cfg.head_offsets.len() < want || cfg.head_vocab_sizes.len() < want {
            return Err(bad("head offsets / sizes do not cover every column"));
        }
        if n_rows > u64::from(u32::MAX) + 1 {
            return Err(bad(format!("{n_rows} rows exceed u32 row ids")));
        }
        Ok(Self {
            cols,
            n_rows,
            offsets: cfg.head_offsets.clone(),
            sizes: cfg.head_vocab_sizes.clone(),
        })
    }

    fn check(&self, layer: usize, ids: &[u32]) -> Result<()> {
        if !ids.len().is_multiple_of(self.cols) {
            return Err(bad(format!("{} ids for {} columns", ids.len(), self.cols)));
        }
        for (i, &id) in ids.iter().enumerate() {
            let g = layer * self.cols + i % self.cols;
            let (lo, n) = match (self.offsets.get(g), self.sizes.get(g)) {
                (Some(&lo), Some(&n)) => (lo, n),
                _ => return Err(bad(format!("Engram layer {layer} has no column {g}"))),
            };
            let id = u64::from(id);
            if id < lo || id >= lo + n || id >= self.n_rows {
                return Err(bad(format!(
                    "row {id} outside column {g}'s [{lo}, {}) (table {} rows)",
                    lo + n,
                    self.n_rows
                )));
            }
        }
        Ok(())
    }
}

/// Owned heap buffer transferred out of a `Vec<T>` so workers can write
/// strictly disjoint element ranges concurrently via [`RawSlice`] without
/// aliasing `&mut Vec<T>`, then recovered zero-copy into `Vec<T>` once all
/// workers complete.
struct RawBuf<T> {
    ptr: *mut T,
    len: usize,
    cap: usize,
}

// SAFETY: `RawBuf<T>` exclusively owns its heap allocation (equivalent to `Vec<T>`).
unsafe impl<T: Send> Send for RawBuf<T> {}

impl<T> RawBuf<T> {
    fn from_vec(v: Vec<T>) -> Self {
        let mut md = std::mem::ManuallyDrop::new(v);
        Self {
            ptr: md.as_mut_ptr(),
            len: md.len(),
            cap: md.capacity(),
        }
    }

    fn view(&self) -> RawSlice<T> {
        RawSlice {
            ptr: self.ptr,
            len: self.len,
        }
    }

    /// SAFETY: caller must guarantee no concurrent writers remain.
    unsafe fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// SAFETY: caller must guarantee all concurrent writes have happened-before
    /// this call and no further accesses through any [`RawSlice`] occur.
    unsafe fn take_vec(&mut self) -> Vec<T> {
        let (ptr, len, cap) = (self.ptr, self.len, self.cap);
        self.ptr = std::ptr::NonNull::dangling().as_ptr();
        self.len = 0;
        self.cap = 0;
        if cap == 0 {
            Vec::new()
        } else {
            unsafe { Vec::from_raw_parts(ptr, len, cap) }
        }
    }
}

impl<T> Drop for RawBuf<T> {
    fn drop(&mut self) {
        if self.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct RawSlice<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: `RawSlice<T>` is only written at strictly disjoint element ranges by
// workers claiming unique span or hit-chunk indices via `next_span` /
// `next_hit_chunk` while `tasks_remaining > 0`, and the owning `RawBuf<T>`
// stays alive inside `Arc<EngramBatch>` until after `completed` is set (`Release`).
unsafe impl<T: Send> Send for RawSlice<T> {}
unsafe impl<T: Send> Sync for RawSlice<T> {}

impl<T: Copy> RawSlice<T> {
    /// SAFETY: caller must guarantee `offset + src.len() <= self.len`, the
    /// backing `RawBuf<T>` is still alive, and no other thread reads or writes
    /// `offset..offset + src.len()` concurrently.
    unsafe fn write_at(&self, offset: usize, src: &[T]) {
        assert!(offset + src.len() <= self.len);
        if !src.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
            }
        }
    }
}

struct SpanDesc {
    start: u64,
    end: u64,
    targets_lo: usize,
    targets_hi: usize,
}

struct HitChunkDesc {
    targets_lo: usize,
    targets_hi: usize,
}

#[derive(Clone, Copy)]
enum BatchTask {
    Span(usize),
    HitChunk(usize),
}

#[derive(Default)]
struct QueueState {
    batches: VecDeque<Arc<EngramBatch>>,
    shutdown: bool,
}

struct TableShared {
    shards: Arc<ShardSet>,
    shard: usize,
    /// File offset of row 0.
    base: u64,
    file_len: u64,
    format: EngramRowFormat,
    head_dim: usize,
    row_bytes: usize,
    #[cfg(not(target_os = "macos"))]
    mmap: Option<os_mmap::MmapRegion>,
    cache_enabled: bool,
    cache: Mutex<F8RowCache>,
    queue: Mutex<QueueState>,
    ready: Condvar,
    bytes: AtomicU64,
    ns: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    #[cfg(test)]
    next_done_seq: AtomicU64,
}

struct BatchState {
    output: RawBuf<f32>,
    miss_raw: RawBuf<u8>,
    err: Option<Error>,
    #[cfg(test)]
    done_seq: u64,
}

struct EngramBatch {
    cancelled: AtomicBool,
    completed: AtomicBool,
    tasks_remaining: AtomicUsize,
    next_span: AtomicUsize,
    spans: Vec<SpanDesc>,
    /// Flat `(miss_idx, uniq_idx, row_id)` targets sliced by each [`SpanDesc`].
    targets: Vec<(usize, usize, u32)>,
    next_hit_chunk: AtomicUsize,
    hit_chunks: Vec<HitChunkDesc>,
    /// Flat `(hit_idx, uniq_idx, row_id)` targets sliced by each [`HitChunkDesc`].
    hit_targets: Vec<(usize, usize, u32)>,
    /// Contiguous raw row bytes (`n_hits * row_bytes`) copied under cache lock
    /// for worker-side decoding; immutable once published.
    hit_raw: Vec<u8>,
    output_view: RawSlice<f32>,
    miss_raw_view: RawSlice<u8>,
    state: Mutex<BatchState>,
    done: Condvar,
    shared: Arc<TableShared>,
    ids: Vec<u32>,
    uniq: Vec<u32>,
    miss_ids: Vec<u32>,
    ids_are_uniq_order: bool,
}

impl EngramBatch {
    fn claim_task(&self) -> Option<BatchTask> {
        let n_spans = self.spans.len();
        if self.next_span.load(Ordering::Relaxed) < n_spans {
            let idx = self.next_span.fetch_add(1, Ordering::Relaxed);
            if idx < n_spans {
                return Some(BatchTask::Span(idx));
            }
        }
        let n_hits = self.hit_chunks.len();
        if self.next_hit_chunk.load(Ordering::Relaxed) < n_hits {
            let idx = self.next_hit_chunk.fetch_add(1, Ordering::Relaxed);
            if idx < n_hits {
                return Some(BatchTask::HitChunk(idx));
            }
        }
        None
    }

    fn has_unclaimed_tasks(&self) -> bool {
        self.next_span.load(Ordering::Relaxed) < self.spans.len()
            || self.next_hit_chunk.load(Ordering::Relaxed) < self.hit_chunks.len()
    }
}

/// Handle for an in-flight asynchronous Engram row fetch.
/// Dropping without calling [`PrefetchHandle::wait`] sets `cancelled` without
/// blocking; workers hold an `Arc` to the batch and safely drop or skip work.
pub struct PrefetchHandle {
    batch: Arc<EngramBatch>,
    waited: bool,
}

impl PrefetchHandle {
    /// Non-blocking, lock-free check for whether every coalesced miss span in
    /// this batch has completed (including LRU cache population).
    pub fn is_ready(&self) -> bool {
        self.batch.completed.load(Ordering::Acquire)
    }

    /// Waits for all coalesced miss spans to finish (validated raw misses
    /// are inserted into the LRU cache by the completing worker) and returns
    /// `[ids.len(), head_dim]` f32 rows.
    pub fn wait(mut self) -> Result<Vec<f32>> {
        self.waited = true;
        let t0 = Instant::now();
        let mut st = lock(&self.batch.state);
        while !self.batch.completed.load(Ordering::Acquire) {
            st = self
                .batch
                .done
                .wait(st)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if let Some(err) = st.err.take() {
            let wait_ns = t0.elapsed().as_nanos() as u64;
            self.batch.shared.ns.fetch_add(wait_ns, Ordering::Relaxed);
            return Err(err);
        }
        // SAFETY: `completed` was observed with `Acquire`, so all worker writes
        // to `output_view` have happened-before this call.
        let uniq_dec = unsafe { st.output.take_vec() };
        drop(st);

        let hd = self.batch.shared.head_dim;
        let out = if self.batch.ids_are_uniq_order {
            uniq_dec
        } else {
            let mut out = vec![0f32; self.batch.ids.len() * hd];
            for (&id, o) in self.batch.ids.iter().zip(out.chunks_mut(hd)) {
                let k = self
                    .batch
                    .uniq
                    .binary_search(&id)
                    .map_err(|_| bad("lost row"))?;
                o.copy_from_slice(&uniq_dec[k * hd..(k + 1) * hd]);
            }
            out
        };

        let wait_ns = t0.elapsed().as_nanos() as u64;
        self.batch.shared.ns.fetch_add(wait_ns, Ordering::Relaxed);
        Ok(out)
    }

    #[cfg(test)]
    pub(crate) fn done_seq(&self) -> u64 {
        let mut st = lock(&self.batch.state);
        while !self.batch.completed.load(Ordering::Acquire) {
            st = self
                .batch
                .done
                .wait(st)
                .unwrap_or_else(PoisonError::into_inner);
        }
        st.done_seq
    }
}

impl Drop for PrefetchHandle {
    fn drop(&mut self) {
        if !self.waited {
            self.batch.cancelled.store(true, Ordering::Release);
        }
    }
}

fn next_batch(shared: &TableShared) -> Option<(Arc<EngramBatch>, BatchTask)> {
    let mut q = lock(&shared.queue);
    loop {
        while let Some(front) = q.batches.front() {
            if let Some(task) = front.claim_task() {
                let batch = Arc::clone(front);
                if !front.has_unclaimed_tasks() {
                    q.batches.pop_front();
                }
                return Some((batch, task));
            }
            q.batches.pop_front();
        }
        if q.shutdown {
            return None;
        }
        q = shared.ready.wait(q).unwrap_or_else(PoisonError::into_inner);
    }
}

fn run_span(
    shared: &TableShared,
    batch: &EngramBatch,
    span: &SpanDesc,
    targets: &[(usize, usize, u32)],
    buf: &mut AlignedBuf,
    #[cfg(windows)] unbuf: Option<&std::fs::File>,
    raw_scratch: &mut Vec<u8>,
    dec_scratch: &mut Vec<f32>,
) -> Result<()> {
    let hd = shared.head_dim;
    let rb = shared.row_bytes;
    let n = targets.len();
    let span_len = span.end - span.start;
    #[cfg(not(target_os = "macos"))]
    if let Some(mmap) = shared.mmap.as_ref() {
        if batch.cancelled.load(Ordering::Relaxed) {
            return Ok(());
        }
        let slice = mmap.as_slice();
        dec_scratch.resize(n * hd, 0.0);
        for (i, &(_miss_idx, _uniq_idx, row_id)) in targets.iter().enumerate() {
            let off = (shared.base + u64::from(row_id) * rb as u64) as usize;
            let raw = &slice[off..off + rb];
            decode_row(shared.format, raw, &mut dec_scratch[i * hd..(i + 1) * hd])
                .map_err(|err| bad(format!("row {row_id}: {}", err.reason)))?;
        }
        shared.bytes.fetch_add(span_len, Ordering::Relaxed);
        if batch.cancelled.load(Ordering::Relaxed) {
            return Ok(());
        }
        for (i, &(_miss_idx, uniq_idx, _row_id)) in targets.iter().enumerate() {
            // SAFETY: Every target across all spans of `batch` has a strictly
            // distinct `uniq_idx`, and `tasks_remaining > 0` guarantees the
            // owning `RawBuf` stays alive and unaccessed by the waiter.
            unsafe {
                batch
                    .output_view
                    .write_at(uniq_idx * hd, &dec_scratch[i * hd..(i + 1) * hd]);
            }
        }
        return Ok(());
    }

    let e = Extent {
        shard: shared.shard,
        offset: span.start,
        len: span_len,
    };
    #[cfg(windows)]
    let page_bytes = match unbuf {
        Some(f) => shared.shards.read_aligned_unbuffered(f, e, buf)?,
        None => shared.shards.read_aligned(e, buf)?,
    };
    #[cfg(not(windows))]
    let page_bytes = shared.shards.read_aligned(e, buf)?;
    shared.bytes.fetch_add(span_len, Ordering::Relaxed);
    if batch.cancelled.load(Ordering::Relaxed) {
        return Ok(());
    }
    dec_scratch.resize(n * hd, 0.0);
    raw_scratch.clear();
    if shared.cache_enabled {
        raw_scratch.reserve(n * rb);
    }
    for (i, &(_miss_idx, _uniq_idx, row_id)) in targets.iter().enumerate() {
        let off = shared.base + u64::from(row_id) * rb as u64;
        let rel = (off - span.start) as usize;
        let raw = &page_bytes[rel..rel + rb];
        decode_row(shared.format, raw, &mut dec_scratch[i * hd..(i + 1) * hd])
            .map_err(|err| bad(format!("row {row_id}: {}", err.reason)))?;
        if shared.cache_enabled {
            raw_scratch.extend_from_slice(raw);
        }
    }
    if batch.cancelled.load(Ordering::Relaxed) {
        return Ok(());
    }
    for (i, &(miss_idx, uniq_idx, _row_id)) in targets.iter().enumerate() {
        // SAFETY: Every target across all spans and hit chunks of `batch` has
        // strictly distinct `uniq_idx` and `miss_idx`, and `tasks_remaining > 0`
        // guarantees the owning `RawBuf`s stay alive and unaccessed by the waiter.
        unsafe {
            batch
                .output_view
                .write_at(uniq_idx * hd, &dec_scratch[i * hd..(i + 1) * hd]);
            if shared.cache_enabled {
                batch
                    .miss_raw_view
                    .write_at(miss_idx * rb, &raw_scratch[i * rb..(i + 1) * rb]);
            }
        }
    }
    Ok(())
}

fn run_hit_chunk(
    shared: &TableShared,
    batch: &EngramBatch,
    targets: &[(usize, usize, u32)],
    dec_scratch: &mut Vec<f32>,
) -> Result<()> {
    if batch.cancelled.load(Ordering::Relaxed) {
        return Ok(());
    }
    let hd = shared.head_dim;
    let rb = shared.row_bytes;
    let n = targets.len();
    dec_scratch.resize(n * hd, 0.0);
    for (i, &(hit_idx, _uniq_idx, row_id)) in targets.iter().enumerate() {
        let raw = &batch.hit_raw[hit_idx * rb..(hit_idx + 1) * rb];
        decode_row(shared.format, raw, &mut dec_scratch[i * hd..(i + 1) * hd])
            .map_err(|err| bad(format!("row {row_id}: {}", err.reason)))?;
    }
    if batch.cancelled.load(Ordering::Relaxed) {
        return Ok(());
    }
    for (i, &(_hit_idx, uniq_idx, _row_id)) in targets.iter().enumerate() {
        // SAFETY: Every target across all spans and hit chunks of `batch` has
        // strictly distinct `uniq_idx`, and `tasks_remaining > 0` guarantees
        // the owning `RawBuf` stays alive and unaccessed by the waiter.
        unsafe {
            batch
                .output_view
                .write_at(uniq_idx * hd, &dec_scratch[i * hd..(i + 1) * hd]);
        }
    }
    Ok(())
}

fn process_task(
    shared: &TableShared,
    batch: &EngramBatch,
    task: BatchTask,
    buf: &mut AlignedBuf,
    #[cfg(windows)] unbuf: Option<&std::fs::File>,
    raw_scratch: &mut Vec<u8>,
    dec_scratch: &mut Vec<f32>,
) {
    let rb = shared.row_bytes;
    if !batch.cancelled.load(Ordering::Relaxed) {
        let res = match task {
            BatchTask::Span(span_idx) => {
                let span = &batch.spans[span_idx];
                let targets = &batch.targets[span.targets_lo..span.targets_hi];
                catch_unwind(AssertUnwindSafe(|| {
                    run_span(
                        shared,
                        batch,
                        span,
                        targets,
                        buf,
                        #[cfg(windows)]
                        unbuf,
                        raw_scratch,
                        dec_scratch,
                    )
                }))
                .unwrap_or_else(|_| Err(bad("reader panicked")))
            }
            BatchTask::HitChunk(chunk_idx) => {
                let chunk = &batch.hit_chunks[chunk_idx];
                let targets = &batch.hit_targets[chunk.targets_lo..chunk.targets_hi];
                catch_unwind(AssertUnwindSafe(|| {
                    run_hit_chunk(shared, batch, targets, dec_scratch)
                }))
                .unwrap_or_else(|_| Err(bad("decoder panicked")))
            }
        };
        if let Err(e) = res {
            let mut st = lock(&batch.state);
            st.err.get_or_insert(e);
            drop(st);
            batch.cancelled.store(true, Ordering::Release);
        }
    }
    if batch.tasks_remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
        let mut st = lock(&batch.state);
        if shared.cache_enabled
            && !batch.miss_ids.is_empty()
            && st.err.is_none()
            && !batch.cancelled.load(Ordering::Acquire)
        {
            // SAFETY: `tasks_remaining` reached 0 with `AcqRel`, so all worker
            // writes to `miss_raw_view` have completed.
            let miss_raw = unsafe { st.miss_raw.as_slice() };
            let mut cache = lock(&shared.cache);
            for (i, &row_id) in batch.miss_ids.iter().enumerate() {
                cache.insert(row_id, &miss_raw[i * rb..(i + 1) * rb]);
            }
        }
        // SAFETY: no worker accesses `miss_raw_view` after `tasks_remaining` reaches 0.
        let _ = unsafe { st.miss_raw.take_vec() };
        #[cfg(test)]
        {
            st.done_seq = shared.next_done_seq.fetch_add(1, Ordering::Relaxed) + 1;
        }
        batch.completed.store(true, Ordering::Release);
        drop(st);
        batch.done.notify_all();
    }
}

fn worker(shared: &TableShared) {
    let mut buf = AlignedBuf::new();
    #[cfg(windows)]
    let unbuf = if shared.mmap.is_some() {
        None
    } else {
        shared
            .shards
            .path(shared.shard)
            .and_then(|p| crate::moe_stream::io::open_unbuffered(p).ok())
    };
    let mut raw_scratch: Vec<u8> = Vec::new();
    let mut dec_scratch: Vec<f32> = Vec::new();
    while let Some((batch, first_task)) = next_batch(shared) {
        let mut task = first_task;
        loop {
            process_task(
                shared,
                &batch,
                task,
                &mut buf,
                #[cfg(windows)]
                unbuf.as_ref(),
                &mut raw_scratch,
                &mut dec_scratch,
            );
            match batch.claim_task() {
                Some(next) => task = next,
                None => break,
            }
        }
    }
}

/// The real table, read by coalesced 16 KiB page spans through a persistent
/// worker pool with a bounded raw-F8 LRU cache.
pub struct F8Table {
    shared: Arc<TableShared>,
    columns: Columns,
    workers: Vec<JoinHandle<()>>,
}

impl F8Table {
    #[cfg(test)]
    pub fn open(scan: &Scan) -> Result<Self> {
        Self::open_in(
            Arc::new(ShardSet::open(&scan.paths)?),
            &scan.engram_table,
            &scan.cfg.engram,
        )
    }

    /// `loc` is `per_layer_token_embd.weight` in the shard at `path`.
    #[cfg(test)]
    pub(crate) fn open_at(path: &Path, loc: &Located, cfg: &EngramConfig) -> Result<Self> {
        Self::on_shard(Arc::new(ShardSet::open(&[path])?), 0, loc, cfg)
    }

    /// `loc` is `per_layer_token_embd.weight` in shard `loc.shard` of
    /// `shards`, the descriptors every other reader of the load uses.
    pub fn open_in(shards: Arc<ShardSet>, loc: &Located, cfg: &EngramConfig) -> Result<Self> {
        Self::on_shard(shards, loc.shard, loc, cfg)
    }

    fn on_shard(
        shards: Arc<ShardSet>,
        shard: usize,
        loc: &Located,
        cfg: &EngramConfig,
    ) -> Result<Self> {
        let cache_mb = parse_cache_mb(std::env::var(ENGRAM_CACHE_ENV).ok().as_deref())?;
        let budget_bytes = cache_mb
            .checked_mul(1 << 20)
            .ok_or_else(|| bad(format!("{ENGRAM_CACHE_ENV}={cache_mb}: overflows usize")))?;
        Self::build(
            shards,
            shard,
            loc,
            cfg,
            DEFAULT_ENGRAM_THREADS,
            true,
            |row_bytes| F8RowCache::from_budget_bytes(budget_bytes, row_bytes),
        )
    }

    #[cfg(test)]
    pub(crate) fn open_with_options(
        shards: Arc<ShardSet>,
        shard: usize,
        loc: &Located,
        cfg: &EngramConfig,
        threads: usize,
        cache_rows: usize,
    ) -> Result<Self> {
        Self::build(shards, shard, loc, cfg, threads, false, |row_bytes| {
            F8RowCache::new(cache_rows, row_bytes)
        })
    }

    fn build(
        shards: Arc<ShardSet>,
        shard: usize,
        loc: &Located,
        cfg: &EngramConfig,
        threads: usize,
        allow_mmap: bool,
        make_cache: impl FnOnce(usize) -> F8RowCache,
    ) -> Result<Self> {
        if threads == 0 {
            return Err(bad("0 engram worker threads"));
        }
        let (n_rows, format) = table_rows(loc, cfg)?;
        let columns = Columns::new(cfg, n_rows)?;
        let (file, path) = shards
            .file(shard)
            .zip(shards.path(shard))
            .ok_or_else(|| bad(format!("no shard {shard} of {}", shards.len())))?;
        let file_len = file
            .metadata()
            .map_err(|e| bad(format!("stat '{}': {e}", path.display())))?
            .len();
        let base = loc.abs_offset()?;
        let row_bytes = match format {
            EngramRowFormat::F8E4M3 => {
                let extent = file_len.checked_sub(base).ok_or_else(|| {
                    bad(format!(
                        "'{}': table starts at {base}, past the end ({file_len})",
                        path.display()
                    ))
                })?;
                prove_f8_extent(extent, n_rows, cfg.head_dim)
                    .map_err(|e| bad(format!("'{}': {}", path.display(), e.reason)))?;
                cfg.head_dim
            }
            EngramRowFormat::Q8_0 => prove_q8_0_extent(file_len, base, n_rows, cfg.head_dim)
                .map_err(|e| bad(format!("'{}': {}", path.display(), e.reason)))?,
        };
        #[cfg(not(target_os = "macos"))]
        let mmap = {
            let table_bytes = n_rows.saturating_mul(row_bytes as u64);
            let policy = parse_mmap_policy(std::env::var(ENGRAM_MMAP_ENV).ok().as_deref());
            let want_mmap = allow_mmap
                && match policy {
                    MmapPolicy::ForceOff => false,
                    MmapPolicy::ForceOn => true,
                    MmapPolicy::Auto => {
                        crate::accelerator::cuda_ops_available()
                            && table_bytes >= MIN_AUTO_MMAP_BYTES
                    }
                };
            if want_mmap {
                match os_mmap::try_map(file, file_len) {
                    Ok(region) => {
                        tracing::info!(
                            "hy_v4_flash Engram mmap enabled: '{}' ({} MiB, OS page-cached)",
                            path.display(),
                            file_len >> 20
                        );
                        Some(region)
                    }
                    Err(e) => {
                        tracing::warn!(
                            "hy_v4_flash Engram mmap failed on '{}' ({}), falling back to pread",
                            path.display(),
                            e.reason
                        );
                        None
                    }
                }
            } else {
                None
            }
        };
        #[cfg(target_os = "macos")]
        let _ = allow_mmap;
        #[cfg(not(target_os = "macos"))]
        let mmap_active = mmap.is_some();
        #[cfg(target_os = "macos")]
        let mmap_active = false;
        // When OS page-cached mmap is active, bypass the tiny 256 MiB user LRU:
        // OS page cache automatically holds tens of GiB of hot 4 KiB pages with
        // zero user-space mutex contention.
        let cache = if mmap_active {
            F8RowCache::new(0, row_bytes)
        } else {
            make_cache(row_bytes)
        };
        let shared = Arc::new(TableShared {
            shards,
            shard,
            base,
            file_len,
            format,
            head_dim: cfg.head_dim,
            row_bytes,
            #[cfg(not(target_os = "macos"))]
            mmap,
            cache_enabled: cache.capacity() > 0,
            cache: Mutex::new(cache),
            queue: Mutex::new(QueueState::default()),
            ready: Condvar::new(),
            bytes: AtomicU64::new(0),
            ns: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            #[cfg(test)]
            next_done_seq: AtomicU64::new(0),
        });
        // Construct Self before spawning so a failed spawn drops Self and joins
        // workers already running.
        let mut table = Self {
            shared,
            columns,
            workers: Vec::with_capacity(threads),
        };
        for i in 0..threads {
            let shared = Arc::clone(&table.shared);
            let handle = std::thread::Builder::new()
                .name(format!("hy4-engram-{i}"))
                .spawn(move || worker(&shared))
                .map_err(|e| bad(format!("spawn engram worker {i}: {e}")))?;
            table.workers.push(handle);
        }
        Ok(table)
    }

    pub fn n_rows(&self) -> u64 {
        self.columns.n_rows
    }

    pub fn format(&self) -> EngramRowFormat {
        self.shared.format
    }

    pub fn head_dim(&self) -> usize {
        self.shared.head_dim
    }

    pub fn row_bytes(&self) -> usize {
        self.shared.row_bytes
    }

    /// Real aligned bytes read from disk and foreground nanoseconds spent, since open.
    pub fn read_stats(&self) -> (u64, u64) {
        (
            self.shared.bytes.load(Ordering::Relaxed),
            self.shared.ns.load(Ordering::Relaxed),
        )
    }

    /// Cumulative raw-F8 LRU cache `(hits, misses)` counted over unique rows requested.
    pub fn cache_stats(&self) -> (u64, u64) {
        (
            self.shared.hits.load(Ordering::Relaxed),
            self.shared.misses.load(Ordering::Relaxed),
        )
    }

    #[cfg(test)]
    pub(crate) fn cache_len(&self) -> usize {
        lock(&self.shared.cache).len()
    }

    #[cfg(test)]
    pub(crate) fn cache_capacity(&self) -> usize {
        lock(&self.shared.cache).capacity()
    }

    fn empty_prefetch(&self) -> PrefetchHandle {
        let output = RawBuf::from_vec(Vec::new());
        let miss_raw = RawBuf::from_vec(Vec::new());
        let output_view = output.view();
        let miss_raw_view = miss_raw.view();
        let batch = Arc::new(EngramBatch {
            cancelled: AtomicBool::new(false),
            completed: AtomicBool::new(true),
            tasks_remaining: AtomicUsize::new(0),
            next_span: AtomicUsize::new(0),
            spans: Vec::new(),
            targets: Vec::new(),
            next_hit_chunk: AtomicUsize::new(0),
            hit_chunks: Vec::new(),
            hit_targets: Vec::new(),
            hit_raw: Vec::new(),
            output_view,
            miss_raw_view,
            state: Mutex::new(BatchState {
                output,
                miss_raw,
                err: None,
                #[cfg(test)]
                done_seq: 0,
            }),
            done: Condvar::new(),
            shared: Arc::clone(&self.shared),
            ids: Vec::new(),
            uniq: Vec::new(),
            miss_ids: Vec::new(),
            ids_are_uniq_order: true,
        });
        PrefetchHandle {
            batch,
            waited: false,
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn prefetch_rows_mmap(
        &self,
        mmap: &os_mmap::MmapRegion,
        ids: &[u32],
        already_prefetched: bool,
    ) -> Result<PrefetchHandle> {
        let t0 = Instant::now();
        if let Some(&id) = ids.iter().find(|&&id| u64::from(id) >= self.columns.n_rows) {
            return Err(bad(format!(
                "row {id} outside the table ({} rows)",
                self.columns.n_rows
            )));
        }
        if ids.is_empty() {
            return Ok(self.empty_prefetch());
        }

        let hd = self.shared.head_dim;
        let rb = self.shared.row_bytes;
        let ids_are_uniq_order = ids.windows(2).all(|w| w[0] < w[1]);
        let uniq = if ids_are_uniq_order {
            ids.to_vec()
        } else {
            let mut u = ids.to_vec();
            u.sort_unstable();
            u.dedup();
            u
        };

        let total_page_bytes = if !already_prefetched {
            let (ranges, bytes) =
                coalesce_mmap_ranges(&[&uniq], self.shared.base, rb, self.shared.file_len);
            mmap.prefetch_ranges(&ranges);
            bytes
        } else {
            coalesce_mmap_ranges(&[&uniq], self.shared.base, rb, self.shared.file_len).1
        };

        let chunk_rows = if uniq.len() <= 64 {
            (uniq.len() / 4).clamp(1, 4)
        } else {
            uniq.len().div_ceil(32).max(8)
        };
        let n_spans = uniq.len().div_ceil(chunk_rows);
        let mut spans = Vec::with_capacity(n_spans);
        let mut targets = Vec::with_capacity(uniq.len());
        for (ji, chunk) in uniq.chunks(chunk_rows).enumerate() {
            let lo = targets.len();
            let base_idx = ji * chunk_rows;
            for (k, &row_id) in chunk.iter().enumerate() {
                targets.push((0, base_idx + k, row_id));
            }
            let job_bytes = if ji == 0 { total_page_bytes } else { 0 };
            spans.push(SpanDesc {
                start: 0,
                end: job_bytes,
                targets_lo: lo,
                targets_hi: targets.len(),
            });
        }

        let output = RawBuf::from_vec(vec![0f32; uniq.len() * hd]);
        let miss_raw = RawBuf::from_vec(Vec::new());
        let output_view = output.view();
        let miss_raw_view = miss_raw.view();
        let batch = Arc::new(EngramBatch {
            cancelled: AtomicBool::new(false),
            completed: AtomicBool::new(n_spans == 0),
            tasks_remaining: AtomicUsize::new(n_spans),
            next_span: AtomicUsize::new(0),
            spans,
            targets,
            next_hit_chunk: AtomicUsize::new(0),
            hit_chunks: Vec::new(),
            hit_targets: Vec::new(),
            hit_raw: Vec::new(),
            output_view,
            miss_raw_view,
            state: Mutex::new(BatchState {
                output,
                miss_raw,
                err: None,
                #[cfg(test)]
                done_seq: 0,
            }),
            done: Condvar::new(),
            shared: Arc::clone(&self.shared),
            ids: if ids_are_uniq_order {
                Vec::new()
            } else {
                ids.to_vec()
            },
            uniq: if ids_are_uniq_order { Vec::new() } else { uniq },
            miss_ids: Vec::new(),
            ids_are_uniq_order,
        });

        if n_spans > 0 {
            {
                let mut q = lock(&self.shared.queue);
                if q.shutdown {
                    return Err(bad("engram worker pool is shut down"));
                }
                q.batches.push_back(Arc::clone(&batch));
            }
            let wake = n_spans.min(self.workers.len());
            if wake >= self.workers.len() {
                self.shared.ready.notify_all();
            } else {
                for _ in 0..wake {
                    self.shared.ready.notify_one();
                }
            }
        }
        self.shared
            .ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(PrefetchHandle {
            batch,
            waited: false,
        })
    }

    /// Submits coalesced 16 KiB-aligned misses and (when large or mixed) raw
    /// LRU hit decoding to the persistent worker pool after copying raw hit
    /// bytes under a single short cache lock.
    pub fn prefetch_rows(&self, ids: &[u32]) -> Result<PrefetchHandle> {
        self.prefetch_rows_inner(ids, true)
    }

    fn prefetch_rows_inner(&self, ids: &[u32], offload_hits: bool) -> Result<PrefetchHandle> {
        #[cfg(not(target_os = "macos"))]
        if let Some(mmap) = self.shared.mmap.as_ref() {
            return self.prefetch_rows_mmap(mmap, ids, false);
        }
        let t0 = Instant::now();
        if let Some(&id) = ids.iter().find(|&&id| u64::from(id) >= self.columns.n_rows) {
            return Err(bad(format!(
                "row {id} outside the table ({} rows)",
                self.columns.n_rows
            )));
        }
        if ids.is_empty() {
            return Ok(self.empty_prefetch());
        }

        let hd = self.shared.head_dim;
        let rb = self.shared.row_bytes;
        let ids_are_uniq_order = ids.windows(2).all(|w| w[0] < w[1]);
        let uniq = if ids_are_uniq_order {
            ids.to_vec()
        } else {
            let mut u = ids.to_vec();
            u.sort_unstable();
            u.dedup();
            u
        };

        let mut uniq_dec = vec![0f32; uniq.len() * hd];
        let mut misses: Vec<(usize, u32)> = Vec::new();
        let mut hit_raw: Vec<u8> = Vec::new();
        let mut hit_targets: Vec<(usize, usize, u32)> = Vec::new();
        let mut hit_count = 0u64;
        let mut miss_count = 0u64;
        if self.shared.cache_enabled {
            let mut cache = lock(&self.shared.cache);
            if !cache.is_empty() {
                let est = uniq.len().min(cache.len());
                hit_raw.reserve(est * rb);
                hit_targets.reserve(est);
            }
            for (u_idx, &id) in uniq.iter().enumerate() {
                if let Some(raw) = cache.get(id) {
                    let hit_idx = hit_targets.len();
                    hit_raw.extend_from_slice(raw);
                    hit_targets.push((hit_idx, u_idx, id));
                    hit_count += 1;
                } else {
                    misses.push((u_idx, id));
                    miss_count += 1;
                }
            }
        } else {
            misses.extend(uniq.iter().copied().enumerate());
            miss_count = uniq.len() as u64;
        }
        if hit_count > 0 {
            self.shared.hits.fetch_add(hit_count, Ordering::Relaxed);
        }
        if miss_count > 0 {
            self.shared.misses.fetch_add(miss_count, Ordering::Relaxed);
        }

        let miss_ids: Vec<u32> = misses.iter().map(|&(_, id)| id).collect();
        let raw_spans = coalesce_spans(&miss_ids, self.shared.base, rb, self.shared.file_len);
        let n_spans = raw_spans.len();
        let mut spans = Vec::with_capacity(n_spans);
        let mut targets = Vec::with_capacity(misses.len());
        let mut cursor = 0usize;
        for span in raw_spans {
            let lo = targets.len();
            for row_id in span.rows {
                let miss_idx = cursor;
                let (uniq_idx, expected_id) = misses[miss_idx];
                debug_assert_eq!(row_id, expected_id);
                targets.push((miss_idx, uniq_idx, row_id));
                cursor += 1;
            }
            spans.push(SpanDesc {
                start: span.start,
                end: span.end,
                targets_lo: lo,
                targets_hi: targets.len(),
            });
        }
        assert_eq!(cursor, misses.len());

        let worker_decode_hits = offload_hits
            && !hit_targets.is_empty()
            && (hit_targets.len() >= HIT_OFFLOAD_MIN_ROWS || n_spans > 0);
        let (hit_chunks, batch_hit_targets, batch_hit_raw) = if worker_decode_hits {
            let n_chunks = hit_targets.len().div_ceil(HIT_CHUNK_ROWS);
            let mut chunks = Vec::with_capacity(n_chunks);
            let mut lo = 0usize;
            while lo < hit_targets.len() {
                let hi = (lo + HIT_CHUNK_ROWS).min(hit_targets.len());
                chunks.push(HitChunkDesc {
                    targets_lo: lo,
                    targets_hi: hi,
                });
                lo = hi;
            }
            (chunks, hit_targets, hit_raw)
        } else {
            for &(hit_idx, u_idx, id) in &hit_targets {
                let raw = &hit_raw[hit_idx * rb..(hit_idx + 1) * rb];
                decode_row(
                    self.shared.format,
                    raw,
                    &mut uniq_dec[u_idx * hd..(u_idx + 1) * hd],
                )
                .map_err(|err| bad(format!("row {id}: {}", err.reason)))?;
            }
            (Vec::new(), Vec::new(), Vec::new())
        };
        let total_tasks = n_spans + hit_chunks.len();

        let miss_raw_vec = if self.shared.cache_enabled && !miss_ids.is_empty() {
            vec![0u8; miss_ids.len() * rb]
        } else {
            Vec::new()
        };
        let output = RawBuf::from_vec(uniq_dec);
        let miss_raw = RawBuf::from_vec(miss_raw_vec);
        let output_view = output.view();
        let miss_raw_view = miss_raw.view();

        let batch = Arc::new(EngramBatch {
            cancelled: AtomicBool::new(false),
            completed: AtomicBool::new(total_tasks == 0),
            tasks_remaining: AtomicUsize::new(total_tasks),
            next_span: AtomicUsize::new(0),
            spans,
            targets,
            next_hit_chunk: AtomicUsize::new(0),
            hit_chunks,
            hit_targets: batch_hit_targets,
            hit_raw: batch_hit_raw,
            output_view,
            miss_raw_view,
            state: Mutex::new(BatchState {
                output,
                miss_raw,
                err: None,
                #[cfg(test)]
                done_seq: 0,
            }),
            done: Condvar::new(),
            shared: Arc::clone(&self.shared),
            ids: if ids_are_uniq_order {
                Vec::new()
            } else {
                ids.to_vec()
            },
            uniq,
            miss_ids,
            ids_are_uniq_order,
        });

        if total_tasks > 0 {
            {
                let mut q = lock(&self.shared.queue);
                if q.shutdown {
                    return Err(bad("engram worker pool is shut down"));
                }
                q.batches.push_back(Arc::clone(&batch));
            }
            let wake = total_tasks.min(self.workers.len());
            if wake >= self.workers.len() {
                self.shared.ready.notify_all();
            } else {
                for _ in 0..wake {
                    self.shared.ready.notify_one();
                }
            }
        }

        self.shared
            .ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(PrefetchHandle {
            batch,
            waited: false,
        })
    }

    /// Decoded rows `[ids.len(), head_dim]` for any global row ids, in order.
    pub fn read_rows(&self, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefetch_rows_inner(ids, false)?.wait()
    }
}

impl Drop for F8Table {
    fn drop(&mut self) {
        {
            let mut q = lock(&self.shared.queue);
            q.shutdown = true;
        }
        self.shared.ready.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl EngramRows for F8Table {
    fn rows(&self, layer: usize, ids: &[u32]) -> Result<Vec<f32>> {
        self.columns.check(layer, ids)?;
        self.read_rows(ids)
    }

    fn prefetch(&self, layer: usize, ids: &[u32]) -> Result<Option<PrefetchHandle>> {
        self.columns.check(layer, ids)?;
        self.prefetch_rows(ids).map(Some)
    }

    fn prefetch_all(&self, layers: &[(usize, &[u32])]) -> Result<Vec<Option<PrefetchHandle>>> {
        for &(layer, ids) in layers {
            self.columns.check(layer, ids)?;
        }
        #[cfg(not(target_os = "macos"))]
        if let Some(mmap) = self.shared.mmap.as_ref() {
            let t0 = Instant::now();
            let id_slices: Vec<&[u32]> = layers.iter().map(|&(_, ids)| ids).collect();
            let (ranges, _) = coalesce_mmap_ranges(
                &id_slices,
                self.shared.base,
                self.shared.row_bytes,
                self.shared.file_len,
            );
            mmap.prefetch_ranges(&ranges);
            self.shared
                .ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let mut out = Vec::with_capacity(layers.len());
            for &(_, ids) in layers {
                out.push(Some(self.prefetch_rows_mmap(mmap, ids, true)?));
            }
            return Ok(out);
        }
        layers
            .iter()
            .map(|&(_, ids)| self.prefetch_rows(ids).map(Some))
            .collect()
    }

    fn take_prefetched(&self, handle: PrefetchHandle) -> Result<Vec<f32>> {
        handle.wait()
    }

    fn cache_enabled(&self) -> bool {
        self.shared.cache_enabled
    }
}

/// The whole table held in memory (tiny fixtures; the real 63 GB table is
/// read by row).
pub struct ResidentF8Table {
    codes: Vec<u8>,
    head_dim: usize,
    columns: Columns,
}

impl ResidentF8Table {
    pub fn new(codes: Vec<u8>, cfg: &EngramConfig) -> Result<Self> {
        let n_rows = cfg.head_vocab_sizes.iter().sum::<u64>();
        prove_f8_extent(codes.len() as u64, n_rows, cfg.head_dim)?;
        Ok(Self {
            codes,
            head_dim: cfg.head_dim,
            columns: Columns::new(cfg, n_rows)?,
        })
    }
}

impl EngramRows for ResidentF8Table {
    fn rows(&self, layer: usize, ids: &[u32]) -> Result<Vec<f32>> {
        self.columns.check(layer, ids)?;
        let hd = self.head_dim;
        let mut out = vec![0f32; ids.len() * hd];
        for (&id, o) in ids.iter().zip(out.chunks_mut(hd)) {
            let at = id as usize * hd;
            decode_f8_rows(&self.codes[at..at + hd], o)
                .map_err(|err| bad(format!("row {id}: {}", err.reason)))?;
        }
        Ok(out)
    }
}

/// Name, supported type (43 = F8_E4M3 or 8 = Q8_0) and ggml dims
/// `[head_dim, Σ head_vocab_sizes]`; returns `(n_rows, format)`.
fn table_rows(loc: &Located, cfg: &EngramConfig) -> Result<(u64, EngramRowFormat)> {
    let info = &loc.info;
    if info.name != ENGRAM_TABLE {
        return Err(bad(format!("'{}' is not {ENGRAM_TABLE}", info.name)));
    }
    let format = match info.tensor_type {
        GgufTensorType::MXFP8 => EngramRowFormat::F8E4M3,
        GgufTensorType::Q8_0 => EngramRowFormat::Q8_0,
        other => {
            return Err(bad(format!(
                "{}: type {} is not GGUF type 43 (F8_E4M3) or Q8_0",
                info.name,
                other.name()
            )));
        }
    };
    let n_rows = cfg.head_vocab_sizes.iter().sum::<u64>();
    if info.dims != [cfg.head_dim as u64, n_rows] {
        return Err(bad(format!(
            "{}: ggml dims {:?}, expected [{}, {n_rows}]",
            info.name, info.dims, cfg.head_dim
        )));
    }
    Ok((n_rows, format))
}

#[cfg(test)]
mod unit_tests {
    use std::time::Duration;

    use super::super::f8::is_nan_code;
    use super::super::test_support::{Rng, Temp};
    use super::*;
    use crate::utils::gguf::GgufTensorInfo;

    const HD: usize = 64;
    const PAGE: u64 = 16 << 10;

    fn test_fixture(
        seed: u64,
        threads: usize,
        cache_rows: usize,
    ) -> (Temp, Vec<u8>, EngramConfig, F8Table, Arc<ShardSet>) {
        let stride = 2 * (PAGE / HD as u64);
        let sizes = [stride; 16];
        let mut acc = 0u64;
        let offsets: Vec<u64> = sizes
            .iter()
            .map(|&s| {
                let o = acc;
                acc += s;
                o
            })
            .collect();
        let cfg = EngramConfig {
            layers: vec![1, 11, 21, 31],
            max_ngram: 3,
            n_heads: 2,
            head_dim: HD,
            multipliers: (0..12).map(|i| 2 * i as u64 + 1).collect(),
            head_offsets: offsets,
            head_vocab_sizes: sizes.to_vec(),
            pad_token_id: 0,
            token_map: (0..16).collect(),
            compressed_vocab_size: 16,
            vocab_size: None,
        };
        let n_rows: u64 = sizes.iter().sum();
        let codes: Vec<u8> = Rng::new(seed)
            .bytes(n_rows as usize * HD)
            .into_iter()
            .map(|c| if is_nan_code(c) { c ^ 1 } else { c })
            .collect();
        let tmp = Temp::new("rows-unit");
        let path = tmp.write("table.gguf", &codes);
        let loc = Located {
            shard: 0,
            data_offset: 0,
            info: GgufTensorInfo {
                name: ENGRAM_TABLE.into(),
                n_dims: 2,
                dims: vec![HD as u64, n_rows],
                tensor_type: GgufTensorType::MXFP8,
                offset: 0,
            },
        };
        let shards = Arc::new(ShardSet::open(&[path.as_path()]).unwrap());
        let table =
            F8Table::open_with_options(Arc::clone(&shards), 0, &loc, &cfg, threads, cache_rows)
                .unwrap();
        (tmp, codes, cfg, table, shards)
    }

    fn wait_ready(h: &PrefetchHandle) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !h.is_ready() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for is_ready()"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn prefetch_is_ready_cache_stats_and_atomic_batch_work_claiming() {
        let (_tmp, codes, cfg, table, shards) = test_fixture(101, 4, 64);
        let resident = ResidentF8Table::new(codes, &cfg).unwrap();
        // 16 distinct 2-page-apart rows -> 16 independent spans claimed atomically by 4 workers.
        let ids: Vec<u32> = cfg.head_offsets.iter().map(|&o| o as u32).collect();
        let want: Vec<u32> = resident
            .rows(0, &ids[..4])
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();

        assert_eq!(table.cache_stats(), (0, 0));
        shards.delay_ms.store(20, Ordering::Relaxed);
        let h = table.prefetch_rows(&ids).unwrap();
        assert!(
            !h.is_ready(),
            "delayed multi-span prefetch must not be ready yet"
        );
        shards.delay_ms.store(0, Ordering::Relaxed);
        wait_ready(&h);
        assert!(h.is_ready());
        let got = h.wait().unwrap();
        assert_eq!(got.len(), ids.len() * HD);
        let got_l0: Vec<u32> = got[..4 * HD].iter().copied().map(f32::to_bits).collect();
        assert_eq!(got_l0, want);
        assert_eq!(table.cache_stats(), (0, 16));
        assert_eq!(table.cache_len(), 16);

        // Full cache hit batch (>= HIT_OFFLOAD_MIN_ROWS): decoded by workers with zero disk reads.
        let bytes_before = table.read_stats().0;
        let h_hit = table.prefetch_rows(&ids).unwrap();
        wait_ready(&h_hit);
        assert!(
            h_hit.is_ready(),
            "100% cache hit batch must complete on worker pool"
        );
        let got_hit = h_hit.wait().unwrap();
        assert_eq!(
            got_hit
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            got.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
        );
        assert_eq!(table.read_stats().0, bytes_before);
        assert_eq!(table.cache_stats(), (16, 16));

        // Partial hit + partial miss: 8 cached + 8 uncached (+1 offset from each).
        let mut mixed: Vec<u32> = ids[..8].to_vec();
        mixed.extend(ids[8..16].iter().map(|&id| id + 1));
        let h_mixed = table.prefetch_rows(&mixed).unwrap();
        let got_mixed = h_mixed.wait().unwrap();
        assert_eq!(got_mixed.len(), 16 * HD);
        assert_eq!(table.cache_stats(), (24, 24));
        assert_eq!(table.cache_len(), 24);

        // Worker-side LRU cache warming: keeping handle alive until is_ready()
        // populates cache even when dropped without calling wait().
        let warm_ids: Vec<u32> = ids[..4].iter().map(|&id| id + 2).collect();
        let h_warm = table.prefetch_rows(&warm_ids).unwrap();
        wait_ready(&h_warm);
        drop(h_warm);
        assert_eq!(table.cache_len(), 28);
        let bytes_after_warm = table.read_stats().0;
        let h_check = table.prefetch_rows(&warm_ids).unwrap();
        assert!(h_check.is_ready(), "warmed rows must hit cache immediately");
        let _ = h_check.wait().unwrap();
        assert_eq!(table.read_stats().0, bytes_after_warm);
        assert_eq!(table.cache_stats(), (28, 28));
    }

    #[test]
    fn worker_reuses_scratch_without_per_span_reallocation() {
        let (_tmp, codes, cfg, table, _) = test_fixture(202, 1, 64);
        let shared = Arc::clone(&table.shared);
        let r0 = cfg.head_offsets[0] as u32;
        let r1 = cfg.head_offsets[1] as u32;
        let r2 = cfg.head_offsets[2] as u32;
        let targets = vec![
            (0, 0, r0),
            (1, 1, r0 + 1),
            (2, 2, r1),
            (3, 3, r1 + 1),
            (4, 4, r2),
        ];
        let spans = vec![
            SpanDesc {
                start: u64::from(r0) * HD as u64,
                end: u64::from(r0) * HD as u64 + PAGE,
                targets_lo: 0,
                targets_hi: 2,
            },
            SpanDesc {
                start: u64::from(r1) * HD as u64,
                end: u64::from(r1) * HD as u64 + PAGE,
                targets_lo: 2,
                targets_hi: 4,
            },
            SpanDesc {
                start: u64::from(r2) * HD as u64,
                end: u64::from(r2) * HD as u64 + PAGE,
                targets_lo: 4,
                targets_hi: 5,
            },
        ];
        let output = RawBuf::from_vec(vec![0f32; 5 * HD]);
        let miss_raw = RawBuf::from_vec(vec![0u8; 5 * HD]);
        let batch = Arc::new(EngramBatch {
            cancelled: AtomicBool::new(false),
            completed: AtomicBool::new(false),
            tasks_remaining: AtomicUsize::new(spans.len()),
            next_span: AtomicUsize::new(0),
            spans,
            targets,
            next_hit_chunk: AtomicUsize::new(0),
            hit_chunks: Vec::new(),
            hit_targets: Vec::new(),
            hit_raw: Vec::new(),
            output_view: output.view(),
            miss_raw_view: miss_raw.view(),
            state: Mutex::new(BatchState {
                output,
                miss_raw,
                err: None,
                done_seq: 0,
            }),
            done: Condvar::new(),
            shared: Arc::clone(&shared),
            ids: Vec::new(),
            uniq: vec![r0, r0 + 1, r1, r1 + 1, r2],
            miss_ids: vec![r0, r0 + 1, r1, r1 + 1, r2],
            ids_are_uniq_order: true,
        });

        let mut buf = AlignedBuf::new();
        let mut raw_scratch: Vec<u8> = Vec::new();
        let mut dec_scratch: Vec<f32> = Vec::new();

        // Span 0 (2 rows) warms scratch capacities.
        run_span(
            &shared,
            &batch,
            &batch.spans[0],
            &batch.targets[0..2],
            &mut buf,
            #[cfg(windows)]
            None,
            &mut raw_scratch,
            &mut dec_scratch,
        )
        .unwrap();
        let (raw_ptr, raw_cap) = (raw_scratch.as_ptr(), raw_scratch.capacity());
        let (dec_ptr, dec_cap) = (dec_scratch.as_ptr(), dec_scratch.capacity());
        assert!(raw_cap >= 2 * HD && dec_cap >= 2 * HD);

        // Span 1 (2 rows) and Span 2 (1 row) must reuse exact scratch allocations.
        for s_idx in [1usize, 2] {
            let sp = &batch.spans[s_idx];
            run_span(
                &shared,
                &batch,
                sp,
                &batch.targets[sp.targets_lo..sp.targets_hi],
                &mut buf,
                #[cfg(windows)]
                None,
                &mut raw_scratch,
                &mut dec_scratch,
            )
            .unwrap();
            assert_eq!(
                (raw_scratch.as_ptr(), raw_scratch.capacity()),
                (raw_ptr, raw_cap),
                "raw_scratch reallocated on span {s_idx}"
            );
            assert_eq!(
                (dec_scratch.as_ptr(), dec_scratch.capacity()),
                (dec_ptr, dec_cap),
                "dec_scratch reallocated on span {s_idx}"
            );
        }

        // Verify disjoint outputs wrote every target's raw & decoded values accurately.
        let mut st = lock(&batch.state);
        // SAFETY: no concurrent workers ran in this direct unit test.
        let got_out = unsafe { st.output.take_vec() };
        let got_raw = unsafe { st.miss_raw.take_vec() };
        for (idx, &row_id) in batch.miss_ids.iter().enumerate() {
            let want_raw = &codes[row_id as usize * HD..(row_id as usize + 1) * HD];
            assert_eq!(&got_raw[idx * HD..(idx + 1) * HD], want_raw);
            let mut want_dec = vec![0f32; HD];
            decode_f8_rows(want_raw, &mut want_dec).unwrap();
            assert_eq!(
                got_out[idx * HD..(idx + 1) * HD]
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                want_dec
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn multi_span_nan_error_cancels_and_becomes_ready_without_caching() {
        let (tmp, mut codes, cfg, _, _) = test_fixture(303, 4, 32);
        let bad_row = cfg.head_offsets[5] as usize;
        codes[bad_row * HD + 3] = 0xFF;
        let path = tmp.write("table-nan.gguf", &codes);
        let n_rows: u64 = cfg.head_vocab_sizes.iter().sum();
        let loc = Located {
            shard: 0,
            data_offset: 0,
            info: GgufTensorInfo {
                name: ENGRAM_TABLE.into(),
                n_dims: 2,
                dims: vec![HD as u64, n_rows],
                tensor_type: GgufTensorType::MXFP8,
                offset: 0,
            },
        };
        let shards = Arc::new(ShardSet::open(&[path.as_path()]).unwrap());
        let table = F8Table::open_with_options(shards, 0, &loc, &cfg, 4, 32).unwrap();
        let ids: Vec<u32> = cfg.head_offsets.iter().map(|&o| o as u32).collect();
        let h = table.prefetch_rows(&ids).unwrap();
        wait_ready(&h);
        assert!(h.is_ready());
        let err = h.wait().unwrap_err();
        assert!(err.reason.contains(&format!("row {bad_row}")));
        assert_eq!(table.cache_len(), 0);
    }

    #[test]
    fn engram_rows_cache_enabled_reflects_cache_capacity() {
        let (_tmp0, codes0, cfg0, table_disabled, _) = test_fixture(401, 2, 0);
        assert!(!table_disabled.cache_enabled());
        assert_eq!(table_disabled.cache_capacity(), 0);

        let (_tmp1, _, _, table_enabled, _) = test_fixture(402, 2, 16);
        assert!(table_enabled.cache_enabled());
        assert_eq!(table_enabled.cache_capacity(), 16);

        let resident = ResidentF8Table::new(codes0, &cfg0).unwrap();
        assert!(!resident.cache_enabled());
    }

    #[test]
    fn prefetch_offloads_lru_hit_decoding_mixed_and_cancellation() {
        let (_tmp, codes, cfg, table, shards) = test_fixture(505, 4, 256);
        let resident = ResidentF8Table::new(codes, &cfg).unwrap();
        // Build 96 unique row IDs spanning 3 worker hit-decode chunks (HIT_CHUNK_ROWS = 32),
        // all inside layer 0's columns so we can cross-check directly against `EngramRows::rows`.
        let mut l0_ids: Vec<u32> = Vec::with_capacity(96);
        for step in 0..24u32 {
            for &off in &cfg.head_offsets[..4] {
                l0_ids.push(off as u32 + step);
            }
        }
        assert_eq!(l0_ids.len(), 96);

        // Warm all 96 rows via synchronous read_rows.
        let sync_want = table.rows(0, &l0_ids).unwrap();
        let res_want = resident.rows(0, &l0_ids).unwrap();
        let to_bits = |v: &[f32]| -> Vec<u32> { v.iter().copied().map(f32::to_bits).collect() };
        assert_eq!(to_bits(&sync_want), to_bits(&res_want));
        assert_eq!(table.cache_stats(), (0, 96));
        assert_eq!(table.cache_len(), 96);

        // 1. 100% cache hit prefetch (>= 64 rows -> offloaded across 3 hit chunks, 0 disk bytes).
        let bytes_before = table.read_stats().0;
        let h_hits = table.prefetch(0, &l0_ids).unwrap().unwrap();
        assert_eq!(h_hits.batch.hit_chunks.len(), 3);
        assert!(h_hits.batch.spans.is_empty());
        let got_hits = table.take_prefetched(h_hits).unwrap();
        assert_eq!(to_bits(&got_hits), to_bits(&sync_want));
        assert_eq!(table.read_stats().0, bytes_before);
        assert_eq!(table.cache_stats(), (96, 96));

        // 2. Mixed hits + misses (64 cached hits + 32 new misses + repeated rows in unsorted order).
        let mut mixed_ids: Vec<u32> = Vec::with_capacity(112);
        // 64 cached rows (steps 0..16, all 4 cols)
        for step in (0..16u32).rev() {
            for &off in &cfg.head_offsets[..4] {
                mixed_ids.push(off as u32 + step);
            }
        }
        // 32 uncached miss rows (steps 24..32, all 4 cols)
        for step in 24..32u32 {
            for &off in &cfg.head_offsets[..4] {
                mixed_ids.push(off as u32 + step);
            }
        }
        // 16 duplicate rows (both hits and misses) to exercise scatter from uniq_dec.
        mixed_ids.extend_from_slice(&l0_ids[..8]);
        mixed_ids.extend_from_within(64..72);

        let h_mixed = table.prefetch(0, &mixed_ids).unwrap().unwrap();
        assert_eq!(h_mixed.batch.hit_chunks.len(), 2);
        assert!(!h_mixed.batch.spans.is_empty());
        let got_mixed = table.take_prefetched(h_mixed).unwrap();
        let want_mixed = table.rows(0, &mixed_ids).unwrap();
        assert_eq!(to_bits(&got_mixed), to_bits(&want_mixed));
        assert_eq!(
            to_bits(&got_mixed),
            to_bits(&resident.rows(0, &mixed_ids).unwrap())
        );
        // Before `want_mixed`: 96 + 64 = 160 hits, 96 + 32 = 128 misses; `want_mixed` added 96 unique hits.
        assert_eq!(table.cache_stats(), (256, 128));
        assert_eq!(table.cache_len(), 128);

        // 3. Clean cancellation on 100%-hit and delayed mixed batches: drop without wait()
        // must not block, corrupt cache, or fail subsequent reads.
        let h_cancel_hit = table.prefetch(0, &l0_ids).unwrap().unwrap();
        let t0 = Instant::now();
        drop(h_cancel_hit);
        assert!(t0.elapsed() < Duration::from_millis(50));

        let mut cancel_mixed: Vec<u32> = l0_ids[..64].to_vec();
        for step in 32..40u32 {
            for &off in &cfg.head_offsets[..4] {
                cancel_mixed.push(off as u32 + step);
            }
        }
        shards.delay_ms.store(15, Ordering::Relaxed);
        let h_cancel_mix = table.prefetch(0, &cancel_mixed).unwrap().unwrap();
        let t1 = Instant::now();
        drop(h_cancel_mix);
        assert!(t1.elapsed() < Duration::from_millis(50));
        shards.delay_ms.store(0, Ordering::Relaxed);

        let verify_after = table.prefetch(0, &cancel_mixed).unwrap().unwrap();
        let got_after = table.take_prefetched(verify_after).unwrap();
        assert_eq!(
            to_bits(&got_after),
            to_bits(&resident.rows(0, &cancel_mixed).unwrap())
        );
    }
}
