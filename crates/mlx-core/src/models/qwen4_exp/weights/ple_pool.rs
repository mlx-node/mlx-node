//! Persistent parallel `pread` + NEON decode worker pool for Unix GGUF PLE
//! tables (`Q8_0` and `IQ4_NL`).
//!
//! On macOS/XNU, `madvise(MADV_WILLNEED)` blocks synchronously on SSD page-ins
//! and parallel `mmap` faults serialize on `vm_object` locks. Issuing parallel
//! positional `pread`s (`FileExt::read_exact_at`) from a persistent worker pool
//! with `F_RDAHEAD = 0` overlaps random SSD/page-cache reads and BF16 decoding
//! cleanly with Layer 0 GPU compute.

use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::mem::ManuallyDrop;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};

use crate::moe_stream::row_io::{RawSpan, coalesce_unaligned_spans};

/// Fixed row width (in BF16 `u16` elements = 256 B/row) served by [`PleRowCache`].
pub const PLE_ROW_CACHE_WIDTH: usize = 128;
/// Number of independent `RwLock` shards in [`PleRowCache`] (64 shards -> near-zero
/// contention across 16 concurrent worker threads).
pub const PLE_ROW_CACHE_SHARDS: usize = 64;
/// Set associativity per shard in [`PleRowCache`] (8-way CLOCK).
pub const PLE_ROW_CACHE_WAYS: usize = 8;
/// Default [`PleRowCache`] payload size on >= 32 GiB hosts (32 MiB = 131,072 rows).
pub const PLE_ROW_CACHE_DEFAULT_MB: usize = 32;

/// Auto-size [`PleRowCache`] payload (MiB) from host physical memory:
/// - `>= 32 GiB`: 32 MiB (131,072 rows × 256 B)
/// - `>= 24 GiB`: 16 MiB (65,536 rows × 256 B)
/// - `< 24 GiB` (`<= 16 GiB`): 0 MiB (disabled)
#[inline]
pub const fn ple_cache_mb_for_physical_bytes(phys_bytes: u64) -> usize {
    const GIB: u64 = 1u64 << 30;
    if phys_bytes >= 32 * GIB {
        PLE_ROW_CACHE_DEFAULT_MB
    } else if phys_bytes >= 24 * GIB {
        16
    } else {
        0
    }
}

/// Resolve [`PleRowCache`] payload budget (MiB), respecting `MLX_QWEN4_PLE_CACHE_MB`
/// (`0` disables) before falling back to host-RAM auto-sizing.
pub fn default_ple_cache_mb() -> usize {
    if let Ok(v) = std::env::var("MLX_QWEN4_PLE_CACHE_MB")
        && let Ok(mb) = v.trim().parse::<usize>()
    {
        return mb.min(4096);
    }
    let phys_bytes = crate::utils::host::physical_memory().unwrap_or(32u64 << 30);
    ple_cache_mb_for_physical_bytes(phys_bytes)
}

#[inline]
fn mix_cache_key(table_id: u32, row_id: u32) -> u64 {
    let mut x = ((table_id as u64) << 32) | (row_id as u64);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

struct CacheSet {
    /// Packed `(table_id, row_id)` tags (`table_id == 0` marks an empty way).
    keys: [(u32, u32); PLE_ROW_CACHE_WAYS],
    /// Per-way CLOCK reference bits (`1 << way`), updated atomically on read hits.
    ref_bits: AtomicU8,
    /// CLOCK replacement hand (`0..PLE_ROW_CACHE_WAYS`).
    hand: u8,
}

impl CacheSet {
    fn new() -> Self {
        Self {
            keys: [(0, 0); PLE_ROW_CACHE_WAYS],
            ref_bits: AtomicU8::new(0),
            hand: 0,
        }
    }
}

struct CacheShard {
    sets: Vec<CacheSet>,
    /// Fixed-allocation contiguous BF16 row slab (`sets.len() * 8` rows × 256 B).
    payload: Vec<[u16; PLE_ROW_CACHE_WIDTH]>,
}

impl CacheShard {
    fn new(sets_per_shard: usize) -> Self {
        let mut sets = Vec::with_capacity(sets_per_shard);
        for _ in 0..sets_per_shard {
            sets.push(CacheSet::new());
        }
        let payload = vec![[0u16; PLE_ROW_CACHE_WIDTH]; sets_per_shard * PLE_ROW_CACHE_WAYS];
        Self { sets, payload }
    }

    fn clear(&mut self) {
        for set in &mut self.sets {
            set.keys = [(0, 0); PLE_ROW_CACHE_WAYS];
            set.ref_bits.store(0, Ordering::Relaxed);
            set.hand = 0;
        }
    }

    fn resident_bytes(&self) -> usize {
        self.payload
            .capacity()
            .saturating_mul(std::mem::size_of::<[u16; PLE_ROW_CACHE_WIDTH]>())
            .saturating_add(
                self.sets
                    .capacity()
                    .saturating_mul(std::mem::size_of::<CacheSet>()),
            )
    }

    fn release(&mut self) -> usize {
        let bytes = self.resident_bytes();
        self.sets = Vec::new();
        self.payload = Vec::new();
        bytes
    }

    fn ensure_allocated(&mut self, sets_per_shard: usize) {
        if self.sets.is_empty() && sets_per_shard > 0 {
            *self = Self::new(sets_per_shard);
        }
    }
}

/// Fixed-allocation 64-shard, 8-way set-associative CLOCK slab cache for decoded
/// `width == 128` BF16 PLE rows (`256 B/row`), keyed by `(table_id, row_id)`.
pub struct PleRowCache {
    shards: Vec<RwLock<CacheShard>>,
    sets_per_shard: usize,
    /// Non-zero bitmask (`sets_per_shard - 1`) when `sets_per_shard` is a power of 2.
    set_mask: usize,
    /// Registered table identities mapping `TableIdentity -> table_id` (`1..=N`).
    tables: RwLock<Vec<TableIdentity>>,
}

impl PleRowCache {
    /// Allocate a [`PleRowCache`] with `cache_mb` MiB of BF16 row payload
    /// (`0` disables the cache with zero slab allocation).
    pub fn new(cache_mb: usize) -> Self {
        if cache_mb == 0 {
            return Self::disabled();
        }
        let row_bytes = PLE_ROW_CACHE_WIDTH * std::mem::size_of::<u16>();
        let total_rows = cache_mb.saturating_mul(1024 * 1024) / row_bytes;
        let sets_per_shard = (total_rows / (PLE_ROW_CACHE_SHARDS * PLE_ROW_CACHE_WAYS)).max(1);
        Self::with_sets_per_shard(sets_per_shard)
    }

    pub fn disabled() -> Self {
        Self {
            shards: Vec::new(),
            sets_per_shard: 0,
            set_mask: 0,
            tables: RwLock::new(Vec::new()),
        }
    }

    /// Allocate a [`PleRowCache`] with an exact number of 8-way sets per shard
    /// (useful for deterministic CLOCK eviction unit tests).
    pub fn with_sets_per_shard(sets_per_shard: usize) -> Self {
        if sets_per_shard == 0 {
            return Self::disabled();
        }
        let mut shards = Vec::with_capacity(PLE_ROW_CACHE_SHARDS);
        for _ in 0..PLE_ROW_CACHE_SHARDS {
            shards.push(RwLock::new(CacheShard::new(sets_per_shard)));
        }
        let set_mask = if sets_per_shard.is_power_of_two() {
            sets_per_shard - 1
        } else {
            0
        };
        Self {
            shards,
            sets_per_shard,
            set_mask,
            tables: RwLock::new(Vec::new()),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.sets_per_shard > 0
    }

    #[inline]
    pub fn capacity_rows(&self) -> usize {
        self.sets_per_shard
            .saturating_mul(PLE_ROW_CACHE_SHARDS)
            .saturating_mul(PLE_ROW_CACHE_WAYS)
    }

    #[inline]
    fn locate(&self, table_id: u32, row_id: u32) -> (usize, usize) {
        let h = mix_cache_key(table_id, row_id);
        let shard_idx = (h as usize) & (PLE_ROW_CACHE_SHARDS - 1);
        let upper = (h >> 6) as usize;
        let set_idx = if self.sets_per_shard == 1 {
            0
        } else if self.set_mask != 0 {
            upper & self.set_mask
        } else {
            upper % self.sets_per_shard
        };
        (shard_idx, set_idx)
    }

    /// Resolve or assign a non-zero `table_id` for `table`. Returns `0` when the
    /// cache is disabled or `table.width != PLE_ROW_CACHE_WIDTH`.
    pub fn register_table(&self, table: &TableIdentity) -> u32 {
        if !self.is_enabled() || table.width != PLE_ROW_CACHE_WIDTH {
            return 0;
        }
        {
            let tables = self.tables.read().unwrap_or_else(|e| e.into_inner());
            for (idx, existing) in tables.iter().enumerate() {
                if existing.table_offset == table.table_offset
                    && existing.format == table.format
                    && existing.width == table.width
                    && existing.row_bytes == table.row_bytes
                    && existing.path == table.path
                {
                    return (idx + 1) as u32;
                }
            }
        }
        let mut tables = self.tables.write().unwrap_or_else(|e| e.into_inner());
        for (idx, existing) in tables.iter().enumerate() {
            if existing.table_offset == table.table_offset
                && existing.format == table.format
                && existing.width == table.width
                && existing.row_bytes == table.row_bytes
                && existing.path == table.path
            {
                return (idx + 1) as u32;
            }
        }
        if tables.len() >= (u32::MAX as usize) - 1 {
            for shard in &self.shards {
                shard.write().unwrap_or_else(|e| e.into_inner()).clear();
            }
            tables.clear();
        }
        tables.push(table.clone());
        tables.len() as u32
    }

    /// Look up `(table_id, row_id)` under a shared shard read lock, copying 256 B
    /// directly into `dst` and setting its CLOCK reference bit atomically on hit.
    #[inline]
    pub fn get(&self, table_id: u32, row_id: usize, dst: &mut [u16]) -> bool {
        if table_id == 0 || !self.is_enabled() || dst.len() != PLE_ROW_CACHE_WIDTH {
            return false;
        }
        let Ok(row_u32) = u32::try_from(row_id) else {
            return false;
        };
        let (shard_idx, set_idx) = self.locate(table_id, row_u32);
        let shard = self.shards[shard_idx]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if shard.sets.is_empty() {
            return false;
        }
        let set = &shard.sets[set_idx];
        let target = (table_id, row_u32);
        for w in 0..PLE_ROW_CACHE_WAYS {
            if set.keys[w] == target {
                let bit = 1u8 << w;
                if (set.ref_bits.load(Ordering::Relaxed) & bit) == 0 {
                    set.ref_bits.fetch_or(bit, Ordering::Relaxed);
                }
                let slot = set_idx * PLE_ROW_CACHE_WAYS + w;
                dst.copy_from_slice(&shard.payload[slot]);
                return true;
            }
        }
        false
    }

    /// Non-mutating presence check (does not set CLOCK reference bits so
    /// background page-cache prefetch probes do not mark cold entries hot).
    #[inline]
    pub fn contains(&self, table_id: u32, row_id: usize) -> bool {
        if table_id == 0 || !self.is_enabled() {
            return false;
        }
        let Ok(row_u32) = u32::try_from(row_id) else {
            return false;
        };
        let (shard_idx, set_idx) = self.locate(table_id, row_u32);
        let shard = self.shards[shard_idx]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if shard.sets.is_empty() {
            return false;
        }
        let set = &shard.sets[set_idx];
        let target = (table_id, row_u32);
        set.keys.contains(&target)
    }

    /// Insert one decoded BF16 row into its shard/set using 8-way CLOCK eviction.
    #[inline]
    pub fn insert(&self, table_id: u32, row_id: usize, src: &[u16]) {
        if table_id == 0 || !self.is_enabled() || src.len() != PLE_ROW_CACHE_WIDTH {
            return;
        }
        let Ok(row_u32) = u32::try_from(row_id) else {
            return;
        };
        let (shard_idx, set_idx) = self.locate(table_id, row_u32);
        let mut shard = self.shards[shard_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        shard.ensure_allocated(self.sets_per_shard);
        let target = (table_id, row_u32);
        let base = set_idx * PLE_ROW_CACHE_WAYS;
        let mut first_empty: Option<usize> = None;
        {
            let set = &shard.sets[set_idx];
            for w in 0..PLE_ROW_CACHE_WAYS {
                let k = set.keys[w];
                if k == target {
                    let bit = 1u8 << w;
                    set.ref_bits.fetch_or(bit, Ordering::Relaxed);
                    shard.payload[base + w].copy_from_slice(src);
                    return;
                }
                if k.0 == 0 && first_empty.is_none() {
                    first_empty = Some(w);
                }
            }
        }
        let victim = if let Some(empty_w) = first_empty {
            let set = &mut shard.sets[set_idx];
            set.keys[empty_w] = target;
            let cur = set.ref_bits.load(Ordering::Relaxed);
            set.ref_bits
                .store(cur & !(1u8 << empty_w), Ordering::Relaxed);
            empty_w
        } else {
            let set = &mut shard.sets[set_idx];
            let mut ref_bits = set.ref_bits.load(Ordering::Relaxed);
            let mut hand = set.hand as usize;
            let chosen = loop {
                let w = hand;
                hand = (hand + 1) & (PLE_ROW_CACHE_WAYS - 1);
                let bit = 1u8 << w;
                if (ref_bits & bit) != 0 {
                    ref_bits &= !bit;
                } else {
                    break w;
                }
            };
            set.keys[chosen] = target;
            ref_bits &= !(1u8 << chosen);
            set.ref_bits.store(ref_bits, Ordering::Relaxed);
            set.hand = hand as u8;
            chosen
        };
        shard.payload[base + victim].copy_from_slice(src);
    }

    /// Clear all cached rows and table registrations.
    pub fn clear(&self) {
        if !self.is_enabled() {
            return;
        }
        let mut tables = self.tables.write().unwrap_or_else(|e| e.into_inner());
        for shard in &self.shards {
            shard.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
        tables.clear();
    }

    /// Total heap bytes currently allocated across all cache shards.
    pub fn resident_bytes(&self) -> usize {
        if !self.is_enabled() {
            return 0;
        }
        self.shards
            .iter()
            .map(|s| s.read().unwrap_or_else(|e| e.into_inner()).resident_bytes())
            .sum()
    }

    /// Memory-pressure release hook: deallocates shard backing slabs until
    /// resident bytes are at or below `target_bytes`, returning bytes freed.
    ///
    /// Passing `0` drops every shard's `payload` and `sets` vectors back to the
    /// allocator; subsequent inserts lazily re-allocate only touched shards.
    pub fn evict_to(&self, target_bytes: usize) -> usize {
        if !self.is_enabled() {
            return 0;
        }
        if target_bytes == 0 {
            let mut freed = 0usize;
            for shard in &self.shards {
                freed = freed
                    .saturating_add(shard.write().unwrap_or_else(|e| e.into_inner()).release());
            }
            return freed;
        }
        let mut current = self.resident_bytes();
        let mut freed = 0usize;
        if current <= target_bytes {
            return 0;
        }
        for shard in &self.shards {
            if current <= target_bytes {
                break;
            }
            let drop_bytes = shard.write().unwrap_or_else(|e| e.into_inner()).release();
            current = current.saturating_sub(drop_bytes);
            freed = freed.saturating_add(drop_bytes);
        }
        freed
    }
}

/// Maximum unique rows cached in [`AnchorCache`] (`512 × 128 × 2 B = 128 KiB`).
pub const MAX_ANCHOR_CACHE_ROWS: usize = 512;

/// Maximum decoded BF16 payload cached in [`AnchorCache`] (`128 KiB`).
pub(super) const MAX_ANCHOR_CACHE_BYTES: usize = 128 * 1024;

/// Stack read buffer threshold for `pread`: covers Qwen4 `width = 128` for both
/// `IQ4_NL` (`4 × 18 = 72 B`) and `Q8_0` (`4 × 34 = 136 B`) with zero heap
/// allocations per worker.
pub const STACK_RAW_ROW_BYTES: usize = 256;

/// Number of rows a worker processes per `cache_decoded` prefetch slice before
/// re-checking whether a higher-priority urgent decode job has arrived.
const PREFETCH_CHUNK_ROWS: usize = 4;

/// Number of rows a worker processes per page-cache-only (`!cache_decoded`)
/// prefetch slice before returning to the work loop (reducing `PoolState` mutex
/// traffic by 16x while still preempting immediately on urgent arrivals).
const PREFETCH_WARM_CHUNK_ROWS: usize = 64;

/// Default persistent worker count (`4..=16`, clamped from host parallelism).
pub(super) fn default_worker_count() -> usize {
    thread::available_parallelism()
        .map_or(8, std::num::NonZeroUsize::get)
        .clamp(4, 16)
}

/// Supported inline GGUF quantized PLE row encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlinePleFormat {
    Iq4Nl,
    Q8_0,
}

impl InlinePleFormat {
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Iq4Nl => 18,
            Self::Q8_0 => 34,
        }
    }

    #[inline]
    pub fn decode_row(self, src: &[u8], dst: &mut [u16]) {
        match self {
            Self::Iq4Nl => super::lookup::decode_iq4nl_row_bf16(src, dst),
            Self::Q8_0 => super::lookup::decode_q8_0_row_bf16(src, dst),
        }
    }
}

/// Uniquely identifies a tensor payload within a checkpoint shard so
/// [`AnchorCache`] lookups can never collide across tables or files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableIdentity {
    pub path: PathBuf,
    pub table_offset: u64,
    pub format: InlinePleFormat,
    pub width: usize,
    pub row_bytes: usize,
}

/// Bounded snapshot of recently prefetched decoded BF16 rows (`<= 512` rows,
/// `<= 128 KiB`), shared lock-free across lookups via `Arc::clone`.
pub struct AnchorCache {
    table: TableIdentity,
    /// Strictly ascending unique row IDs (`binary_search` <= 9 comparisons).
    row_ids: Vec<usize>,
    /// Flat decoded BF16 rows (`row_ids.len() * table.width` `u16` elements).
    data: Vec<u16>,
}

impl AnchorCache {
    #[inline]
    pub fn matches_table(&self, table: &TableIdentity) -> bool {
        self.table == *table
    }

    #[inline]
    pub fn get_row(&self, row_id: usize) -> Option<&[u16]> {
        let idx = self.row_ids.binary_search(&row_id).ok()?;
        let start = idx * self.table.width;
        Some(&self.data[start..start + self.table.width])
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.row_ids.len()
    }
}

/// One deduplicated row decode task targeting a strictly unique output slot.
#[derive(Clone, Copy)]
struct DecodeTask {
    row_id: usize,
    first_out_slot: usize,
}

/// Shared state for one urgent async PLE decode batch.
///
/// Ownership of the output `Vec<u16>` buffer is transferred via
/// [`ManuallyDrop`] into `(out_ptr, out_len, out_cap)` guarded by `out_owned`:
/// - Each [`DecodeTask`] has a strictly disjoint `first_out_slot`, so workers
///   write to non-overlapping slices `[first_out_slot * width .. +width]`.
/// - On normal completion, `remaining_tasks` reaches `0` (with `AcqRel`
///   ordering) before `done` is stored `Release`; `join()` observes `done`
///   with `Acquire` and reclaims `Vec<u16>` via `out_owned.swap(false, AcqRel)`.
/// - On I/O error, worker panic, or early [`PleDecodeHandle::drop`], `out_owned`
///   remains `true` and [`DecodeJob::drop`] frees the buffer once the last
///   `Arc<DecodeJob>` (including every worker's clone) drops.
struct DecodeJob {
    file: Arc<File>,
    table_offset: u64,
    format: InlinePleFormat,
    width: usize,
    row_bytes: usize,
    table_id: u32,
    row_cache: Arc<PleRowCache>,
    tasks: Vec<DecodeTask>,
    spans: Vec<RawSpan>,
    out_ptr: *mut u16,
    out_len: usize,
    out_cap: usize,
    out_owned: AtomicBool,
    next_span: AtomicUsize,
    remaining_spans: AtomicUsize,
    active_workers: AtomicUsize,
    aborted: AtomicBool,
    done: AtomicBool,
    done_mu: Mutex<()>,
    done_cv: Condvar,
    error: Mutex<Option<io::Error>>,
}

// SAFETY: `DecodeJob` coordinates disjoint per-task writes to `out_ptr` via
// atomic task claiming (`next_task`), completion ordering (`remaining_tasks` +
// `done`), and exclusive reclamation via `out_owned` / `Arc` reference count.
unsafe impl Send for DecodeJob {}
unsafe impl Sync for DecodeJob {}

impl Drop for DecodeJob {
    fn drop(&mut self) {
        if self.out_owned.swap(false, Ordering::AcqRel) {
            // SAFETY: No worker or handle holds an `Arc<DecodeJob>` anymore and
            // `out_ptr`/`out_len`/`out_cap` originated from `ManuallyDrop<Vec<u16>>`.
            unsafe {
                drop(Vec::from_raw_parts(
                    self.out_ptr,
                    self.out_len,
                    self.out_cap,
                ));
            }
        }
    }
}

/// RAII guard tracking workers actively executing a [`DecodeJob`] so errors
/// and panics always wake any joiner without leaking or hanging.
struct ActiveWorkerGuard<'a> {
    job: &'a DecodeJob,
}

impl<'a> ActiveWorkerGuard<'a> {
    #[inline]
    fn enter(job: &'a DecodeJob) -> Self {
        job.active_workers.fetch_add(1, Ordering::AcqRel);
        Self { job }
    }
}

impl DecodeJob {
    fn record_error_and_wake(&self, err: io::Error) {
        let mut err_slot = self.error.lock().unwrap_or_else(|e| e.into_inner());
        if err_slot.is_none() {
            *err_slot = Some(err);
        }
        drop(err_slot);
        self.aborted.store(true, Ordering::Release);
        // Wake any joiner immediately rather than waiting for sibling workers
        // that may be stalled in `read_exact_at`. `join()` inspects `error`
        // before taking `out_owned`, so `DecodeJob::drop` keeps `out_ptr` alive
        // until every active worker drops its `Arc<DecodeJob>`.
        let _lock = self.done_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(true, Ordering::Release);
        self.done_cv.notify_all();
    }
}

impl Drop for ActiveWorkerGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.job
                .record_error_and_wake(io::Error::other("PLE decode worker panicked"));
        }
        let prev = self.job.active_workers.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 && self.job.aborted.load(Ordering::Acquire) {
            let _lock = self.job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.job.done.store(true, Ordering::Release);
            self.job.done_cv.notify_all();
        }
    }
}

/// Handle to an in-flight (or anchor-cache-ready) async PLE decode batch.
///
/// Dropping this handle early sets `aborted = true` without blocking; any
/// remaining workers exit promptly and [`DecodeJob::drop`] frees the output
/// buffer once the last worker releases its `Arc`.
pub struct PleDecodeHandle {
    job: Option<Arc<DecodeJob>>,
    ready_out: Option<Vec<u16>>,
    dups: Vec<(usize, usize)>,
    width: usize,
}

impl PleDecodeHandle {
    /// Join the async decode batch, helping steal any remaining tasks inline
    /// if workers have not finished yet (which also services 0-worker mode),
    /// scatter any duplicate row slots, and return the contiguous BF16 buffer.
    pub fn join(mut self) -> io::Result<Vec<u16>> {
        let mut out = if let Some(ready) = self.ready_out.take() {
            ready
        } else {
            let job = self
                .job
                .take()
                .ok_or_else(|| io::Error::other("PLE decode handle already joined"))?;

            // Lock-free fast path when workers already completed the batch
            // during Layer 0 GPU compute.
            if !job.done.load(Ordering::Acquire) {
                run_decode_job(&job);
                if !job.done.load(Ordering::Acquire) {
                    let mut guard = job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                    while !job.done.load(Ordering::Acquire) {
                        guard = job.done_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                }
            }

            if let Some(err) = job.error.lock().unwrap_or_else(|e| e.into_inner()).take() {
                // Leave `out_owned = true` so `DecodeJob::drop` frees the buffer
                // after all workers drop their `Arc<DecodeJob>`.
                return Err(err);
            }

            if !job.out_owned.swap(false, Ordering::AcqRel) {
                return Err(io::Error::other(
                    "PLE decode output buffer ownership already taken",
                ));
            }
            // SAFETY: `job.done == true` with `error.is_none()` means every
            // task completed (`remaining_tasks == 0` with `AcqRel` ordering
            // before `done.store(true, Release)`), no worker can claim further
            // tasks or touch `out_ptr`, and we atomically claimed `out_owned`.
            unsafe { Vec::from_raw_parts(job.out_ptr, job.out_len, job.out_cap) }
        };

        for &(dst_slot, src_slot) in &self.dups {
            let src_start = src_slot * self.width;
            let dst_start = dst_slot * self.width;
            out.copy_within(src_start..src_start + self.width, dst_start);
        }
        Ok(out)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn is_done(&self) -> bool {
        match (&self.ready_out, &self.job) {
            (Some(_), _) => true,
            (None, Some(job)) => job.done.load(Ordering::Acquire),
            (None, None) => true,
        }
    }
}

impl Drop for PleDecodeHandle {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            job.aborted.store(true, Ordering::Release);
        }
    }
}

/// Replaceable generation-tagged background prefetch job.
struct PrefetchJob {
    generation: u64,
    file: Arc<File>,
    table: TableIdentity,
    table_id: u32,
    /// Strictly ascending unique row IDs.
    row_ids: Vec<usize>,
    /// True when `row_ids.len() <= MAX_ANCHOR_CACHE_ROWS` and decoded bytes
    /// `<= MAX_ANCHOR_CACHE_BYTES`; false warms the OS page cache only via
    /// stack `pread` with zero decoded buffer allocation.
    cache_decoded: bool,
    out_ptr: *mut u16,
    out_len: usize,
    out_cap: usize,
    out_owned: AtomicBool,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
    cancelled: AtomicBool,
    failed: AtomicBool,
}

// SAFETY: Same disjoint-index write / atomic-completion protocol as `DecodeJob`.
unsafe impl Send for PrefetchJob {}
unsafe impl Sync for PrefetchJob {}

impl Drop for PrefetchJob {
    fn drop(&mut self) {
        if self.out_owned.swap(false, Ordering::AcqRel) {
            // SAFETY: Last `Arc<PrefetchJob>` dropped; `out_ptr`/`out_len`/`out_cap`
            // came from `ManuallyDrop<Vec<u16>>` when `cache_decoded == true`.
            unsafe {
                drop(Vec::from_raw_parts(
                    self.out_ptr,
                    self.out_len,
                    self.out_cap,
                ));
            }
        }
    }
}

struct PrefetchPanicGuard<'a> {
    job: &'a PrefetchJob,
}

impl Drop for PrefetchPanicGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.job.failed.store(true, Ordering::Release);
            self.job.cancelled.store(true, Ordering::Release);
        }
    }
}

struct PoolState {
    stop: bool,
    /// Weak handles so dropping a [`PleDecodeHandle`] before any worker claims
    /// the job immediately frees its BF16 output buffer even if all workers are
    /// blocked in `read_exact_at`.
    urgent: VecDeque<std::sync::Weak<DecodeJob>>,
    prefetch: Option<Arc<PrefetchJob>>,
    prefetch_gen: u64,
}

struct PoolShared {
    state: Mutex<PoolState>,
    cv: Condvar,
    /// Mirrors `!state.urgent.is_empty()` under `state` so background
    /// page-cache-only prefetch chunks can yield immediately when an urgent
    /// decode arrives without polling the mutex per row.
    has_urgent: AtomicBool,
    anchor_cache: RwLock<Option<Arc<AnchorCache>>>,
    row_cache: Arc<PleRowCache>,
}

/// Persistent worker pool serving urgent PLE row decodes ahead of replaceable
/// generation-tagged background prefetches.
pub struct PlePool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static FAIL_PLE_POOL_SPAWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct FailPlePoolSpawnGuard(bool);

#[cfg(any(test, feature = "test-hooks"))]
impl FailPlePoolSpawnGuard {
    pub fn arm() -> Self {
        Self(FAIL_PLE_POOL_SPAWN.with(|flag| flag.replace(true)))
    }
}

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for FailPlePoolSpawnGuard {
    fn drop(&mut self) {
        FAIL_PLE_POOL_SPAWN.with(|flag| flag.set(self.0));
    }
}

impl PlePool {
    /// Start a persistent pool of `worker_count` threads (`0` is valid for
    /// tests where `PleDecodeHandle::join()` executes all tasks inline),
    /// auto-sizing the [`PleRowCache`] slab from host RAM / `MLX_QWEN4_PLE_CACHE_MB`.
    pub fn new(worker_count: usize) -> io::Result<Self> {
        Self::new_with_cache_mb(worker_count, default_ple_cache_mb())
    }

    /// Start a persistent pool with an explicit [`PleRowCache`] payload size in
    /// MiB (`0` disables the slab cache).
    pub fn new_with_cache_mb(worker_count: usize, cache_mb: usize) -> io::Result<Self> {
        #[cfg(any(test, feature = "test-hooks"))]
        if worker_count > 0 && FAIL_PLE_POOL_SPAWN.with(std::cell::Cell::get) {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "injected PLE worker thread spawn failure",
            ));
        }
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                stop: false,
                urgent: VecDeque::new(),
                prefetch: None,
                prefetch_gen: 0,
            }),
            cv: Condvar::new(),
            has_urgent: AtomicBool::new(false),
            anchor_cache: RwLock::new(None),
            row_cache: Arc::new(PleRowCache::new(cache_mb)),
        });
        // Construct `Self` before spawning so a partial spawn failure joins
        // any already-started workers cleanly via `Drop`.
        let mut pool = Self {
            shared: Arc::clone(&shared),
            workers: Vec::with_capacity(worker_count),
        };
        for idx in 0..worker_count {
            let shared = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("qwen4-ple-{idx}"))
                .spawn(move || worker_loop(shared))?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    /// Register `table` in the pool's [`PleRowCache`] (`0` if disabled or width != 128).
    #[inline]
    pub fn register_row_cache_table(&self, table: &TableIdentity) -> u32 {
        self.shared.row_cache.register_table(table)
    }

    /// Look up one row in the pool's [`PleRowCache`].
    #[inline]
    pub fn row_cache_get(&self, table_id: u32, row_id: usize, dst: &mut [u16]) -> bool {
        self.shared.row_cache.get(table_id, row_id, dst)
    }

    /// Insert one decoded BF16 row into the pool's [`PleRowCache`].
    #[inline]
    pub fn row_cache_insert(&self, table_id: u32, row_id: usize, src: &[u16]) {
        self.shared.row_cache.insert(table_id, row_id, src);
    }

    /// Release cached PLE rows under memory pressure down to `target_bytes`
    /// (`0` frees all [`PleRowCache`] slabs and drops the [`AnchorCache`]).
    pub fn evict_to(&self, target_bytes: usize) -> usize {
        let mut freed = self.shared.row_cache.evict_to(target_bytes);
        if target_bytes == 0
            && let Some(old) = self
                .shared
                .anchor_cache
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .take()
        {
            freed = freed.saturating_add(old.data.len().saturating_mul(std::mem::size_of::<u16>()));
        }
        freed
    }

    /// Snapshot the current [`AnchorCache`] (`Arc::clone` under read lock,
    /// uncontended with `PoolState` job scheduling).
    #[inline]
    pub fn anchor_cache_snapshot(&self) -> Option<Arc<AnchorCache>> {
        self.shared
            .anchor_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Enqueue a non-blocking replaceable background prefetch with generation
    /// `generation`. Any older in-flight prefetch is cancelled immediately.
    ///
    /// - Unique rows `<= MAX_ANCHOR_CACHE_ROWS` (512) and decoded bytes
    ///   `<= MAX_ANCHOR_CACHE_BYTES` (128 KiB): workers decode into a bounded
    ///   [`AnchorCache`] published on completion.
    /// - Larger batches: workers warm the OS page cache via stack `pread` only
    ///   with zero `AnchorCache` allocation.
    pub fn submit_prefetch(
        &self,
        generation: u64,
        file: Arc<File>,
        table: TableIdentity,
        rows: &[usize],
    ) {
        if rows.is_empty() || self.workers.is_empty() {
            return;
        }
        let mut row_ids: Vec<usize> = rows.to_vec();
        row_ids.sort_unstable();
        row_ids.dedup();
        if row_ids.is_empty() {
            return;
        }

        let decoded_elems = row_ids.len().checked_mul(table.width);
        let decoded_bytes = decoded_elems.and_then(|n| n.checked_mul(2));
        let cache_decoded = row_ids.len() <= MAX_ANCHOR_CACHE_ROWS
            && decoded_bytes.is_some_and(|b| b <= MAX_ANCHOR_CACHE_BYTES);

        let (out_ptr, out_len, out_cap, out_owned) = if cache_decoded {
            let total_elems = decoded_elems.unwrap_or(0);
            let mut buf = ManuallyDrop::new(vec![0u16; total_elems]);
            (buf.as_mut_ptr(), buf.len(), buf.capacity(), true)
        } else {
            (std::ptr::null_mut(), 0, 0, false)
        };

        let n_rows = row_ids.len();
        let table_id = self.shared.row_cache.register_table(&table);
        let job = Arc::new(PrefetchJob {
            generation,
            file,
            table,
            table_id,
            row_ids,
            cache_decoded,
            out_ptr,
            out_len,
            out_cap,
            out_owned: AtomicBool::new(out_owned),
            next_idx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(n_rows),
            cancelled: AtomicBool::new(false),
            failed: AtomicBool::new(false),
        });

        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.stop {
            return;
        }
        if let Some(old) = state.prefetch.take() {
            old.cancelled.store(true, Ordering::Release);
        }
        state.prefetch_gen = generation;
        state.prefetch = Some(job);
        drop(state);
        self.shared.cv.notify_all();
    }

    /// Submit an urgent async decode batch for `ids`.
    ///
    /// Deduplicates `ids`, sorts unique misses ascending by `row_id`, serves
    /// any hits directly from a lock-free [`AnchorCache`] snapshot, and wakes
    /// the worker pool to decode only the remaining unique rows in parallel.
    pub fn submit_decode(
        &self,
        file: Arc<File>,
        table: TableIdentity,
        ids: &[usize],
    ) -> io::Result<PleDecodeHandle> {
        let total_elems = ids
            .len()
            .checked_mul(table.width)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "PLE decode overflow"))?;
        let mut out_vec = vec![0u16; total_elems];

        let cache = self
            .anchor_cache_snapshot()
            .filter(|c| c.matches_table(&table));
        let table_id = self.shared.row_cache.register_table(&table);
        let width = table.width;

        // Sort `(row_id, out_slot)` ascending: deduplicates without a HashMap,
        // orders SSD/page-cache reads sequentially, and assigns strictly unique
        // `first_out_slot` targets.
        let mut order: Vec<(usize, usize)> = ids
            .iter()
            .enumerate()
            .map(|(slot, &row_id)| (row_id, slot))
            .collect();
        order.sort_unstable();

        let mut tasks: Vec<DecodeTask> = Vec::with_capacity(order.len());
        let mut dups: Vec<(usize, usize)> = Vec::new();
        let mut prev: Option<(usize, usize)> = None;

        // Both `order` and `cache.row_ids` are sorted ascending, so a linear
        // two-pointer merge scan replaces `N` binary searches and fast-skips
        // whenever the cache is empty or has a disjoint min/max range.
        let active_cache = cache.as_deref().filter(|c| {
            let (Some(&c_first), Some(&c_last)) = (c.row_ids.first(), c.row_ids.last()) else {
                return false;
            };
            let (Some(&(o_first, _)), Some(&(o_last, _))) = (order.first(), order.last()) else {
                return false;
            };
            o_first <= c_last && c_first <= o_last
        });

        if let Some(c) = active_cache {
            let cache_ids = &c.row_ids;
            let cache_len = cache_ids.len();
            let mut cache_idx = 0usize;
            for (row_id, out_slot) in order {
                if let Some((prev_row, canonical_slot)) = prev
                    && prev_row == row_id
                {
                    dups.push((out_slot, canonical_slot));
                    continue;
                }
                while cache_idx < cache_len && cache_ids[cache_idx] < row_id {
                    cache_idx += 1;
                }
                let dst_start = out_slot * width;
                if cache_idx < cache_len && cache_ids[cache_idx] == row_id {
                    let src_start = cache_idx * width;
                    out_vec[dst_start..dst_start + width]
                        .copy_from_slice(&c.data[src_start..src_start + width]);
                    cache_idx += 1;
                } else if table_id != 0
                    && self.shared.row_cache.get(
                        table_id,
                        row_id,
                        &mut out_vec[dst_start..dst_start + width],
                    )
                {
                    // Served directly from the 64-shard CLOCK slab cache.
                } else {
                    tasks.push(DecodeTask {
                        row_id,
                        first_out_slot: out_slot,
                    });
                }
                prev = Some((row_id, out_slot));
            }
        } else {
            for (row_id, out_slot) in order {
                if let Some((prev_row, canonical_slot)) = prev
                    && prev_row == row_id
                {
                    dups.push((out_slot, canonical_slot));
                    continue;
                }
                let dst_start = out_slot * width;
                if table_id == 0
                    || !self.shared.row_cache.get(
                        table_id,
                        row_id,
                        &mut out_vec[dst_start..dst_start + width],
                    )
                {
                    tasks.push(DecodeTask {
                        row_id,
                        first_out_slot: out_slot,
                    });
                }
                prev = Some((row_id, out_slot));
            }
        }

        // 100% AnchorCache + PleRowCache hit: zero mutex locks, zero worker wakeups, zero preads.
        if tasks.is_empty() {
            return Ok(PleDecodeHandle {
                job: None,
                ready_out: Some(out_vec),
                dups,
                width: table.width,
            });
        }

        let ranges: Vec<(u64, u64)> = tasks
            .iter()
            .map(|t| {
                let start = table.table_offset + (t.row_id as u64) * (table.row_bytes as u64);
                (start, start + table.row_bytes as u64)
            })
            .collect();
        let spans = coalesce_unaligned_spans(&ranges);
        let n_spans = spans.len();
        let mut out_md = ManuallyDrop::new(out_vec);
        let out_ptr = out_md.as_mut_ptr();
        let out_len = out_md.len();
        let out_cap = out_md.capacity();

        let job = Arc::new(DecodeJob {
            file,
            table_offset: table.table_offset,
            format: table.format,
            width: table.width,
            row_bytes: table.row_bytes,
            table_id,
            row_cache: Arc::clone(&self.shared.row_cache),
            tasks,
            spans,
            out_ptr,
            out_len,
            out_cap,
            out_owned: AtomicBool::new(true),
            next_span: AtomicUsize::new(0),
            remaining_spans: AtomicUsize::new(n_spans),
            active_workers: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
            done: AtomicBool::new(false),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            error: Mutex::new(None),
        });

        if !self.workers.is_empty() {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.stop {
                state.urgent.retain(|w| w.strong_count() > 0);
                state.urgent.push_back(Arc::downgrade(&job));
                self.shared.has_urgent.store(true, Ordering::Release);
                drop(state);
                self.shared.cv.notify_all();
            }
        }

        Ok(PleDecodeHandle {
            job: Some(job),
            ready_out: None,
            dups,
            width: table.width,
        })
    }
}

impl Drop for PlePool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.stop = true;
            state.urgent.clear();
            self.shared.has_urgent.store(false, Ordering::Release);
            if let Some(pf) = state.prefetch.take() {
                pf.cancelled.store(true, Ordering::Release);
            }
        }
        self.shared.cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: Arc<PoolShared>) {
    loop {
        enum Work {
            Urgent(Arc<DecodeJob>),
            Prefetch(Arc<PrefetchJob>),
        }

        let work = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.stop {
                    return;
                }
                // Drain dropped/completed/aborted/claimed urgent jobs from front.
                let mut next_urgent = None;
                while let Some(front) = state.urgent.front() {
                    let Some(job) = front.upgrade() else {
                        state.urgent.pop_front();
                        continue;
                    };
                    if job.aborted.load(Ordering::Acquire)
                        || job.next_span.load(Ordering::Relaxed) >= job.spans.len()
                    {
                        state.urgent.pop_front();
                    } else {
                        next_urgent = Some(job);
                        break;
                    }
                }
                if let Some(job) = next_urgent {
                    shared.has_urgent.store(true, Ordering::Release);
                    break Work::Urgent(job);
                }
                shared.has_urgent.store(false, Ordering::Release);
                // Drop finished/cancelled prefetch jobs.
                if let Some(pf) = state.prefetch.as_ref()
                    && (pf.cancelled.load(Ordering::Acquire)
                        || pf.next_idx.load(Ordering::Relaxed) >= pf.row_ids.len())
                {
                    state.prefetch = None;
                }
                if let Some(pf) = state.prefetch.as_ref() {
                    break Work::Prefetch(Arc::clone(pf));
                }
                state = shared.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };

        match work {
            Work::Urgent(job) => run_decode_job(&job),
            Work::Prefetch(pf) => run_prefetch_chunk(&pf, &shared),
        }
    }
}

/// Execute coalesced span reads from `job` until all spans are claimed or
/// `job.aborted` is set. Called both by worker threads and inline by
/// [`PleDecodeHandle::join`].
fn run_decode_job(job: &DecodeJob) {
    let _guard = ActiveWorkerGuard::enter(job);
    let mut stack_buf = [0u8; STACK_RAW_ROW_BYTES];
    let mut span_buf: Vec<u8> = Vec::new();

    loop {
        if job.aborted.load(Ordering::Acquire) {
            break;
        }
        let span_idx = job.next_span.fetch_add(1, Ordering::Relaxed);
        if span_idx >= job.spans.len() {
            break;
        }
        let span = job.spans[span_idx];
        let span_len = span.len();
        let read_buf: &mut [u8] = if span_len <= stack_buf.len() {
            &mut stack_buf[..span_len]
        } else {
            if span_buf.len() < span_len {
                span_buf.resize(span_len, 0);
            }
            &mut span_buf[..span_len]
        };

        match job.file.read_exact_at(read_buf, span.start_off) {
            Ok(()) => {
                for task in &job.tasks[span.lo..span.hi] {
                    if job.aborted.load(Ordering::Acquire) {
                        return;
                    }
                    let off = job.table_offset + (task.row_id as u64) * (job.row_bytes as u64);
                    let rel = (off - span.start_off) as usize;
                    let raw = &read_buf[rel..rel + job.row_bytes];
                    // SAFETY: Every `DecodeTask` has a strictly unique
                    // `first_out_slot`, `first_out_slot * width + width <= out_len`,
                    // and `out_ptr` stays live until `join()` observes `done`
                    // (after `remaining_spans` reaches 0) or `DecodeJob::drop`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            job.out_ptr.add(task.first_out_slot * job.width),
                            job.width,
                        )
                    };
                    job.format.decode_row(raw, dst);
                    if job.table_id != 0 {
                        job.row_cache.insert(job.table_id, task.row_id, dst);
                    }
                }
                let prev = job.remaining_spans.fetch_sub(1, Ordering::AcqRel);
                if prev == 1 {
                    let _lock = job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                    job.done.store(true, Ordering::Release);
                    job.done_cv.notify_all();
                }
            }
            Err(io_err) => {
                job.record_error_and_wake(io_err);
                break;
            }
        }
    }
}

/// Process one bounded chunk of a background [`PrefetchJob`] so urgent decode
/// requests can preempt prefetch work promptly.
fn run_prefetch_chunk(job: &PrefetchJob, shared: &PoolShared) {
    let _guard = PrefetchPanicGuard { job };
    if job.cancelled.load(Ordering::Acquire) {
        return;
    }
    let row_bytes = job.table.row_bytes;
    let width = job.table.width;

    let mut stack_buf = [0u8; STACK_RAW_ROW_BYTES];
    let mut heap_buf = if row_bytes > stack_buf.len() {
        vec![0u8; row_bytes]
    } else {
        Vec::new()
    };
    let raw_buf: &mut [u8] = if row_bytes <= stack_buf.len() {
        &mut stack_buf[..row_bytes]
    } else {
        &mut heap_buf[..row_bytes]
    };

    if !job.cache_decoded {
        // Warm-only page-cache prefetch: process up to `PREFETCH_WARM_CHUNK_ROWS`
        // rows without re-locking `shared.state`, claiming one index at a time
        // AFTER checking `has_urgent` so yielding to an urgent decode never skips
        // any unread suffix of the prefetch queue.
        for _ in 0..PREFETCH_WARM_CHUNK_ROWS {
            if job.cancelled.load(Ordering::Acquire) || shared.has_urgent.load(Ordering::Acquire) {
                return;
            }
            let idx = job.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= job.row_ids.len() {
                return;
            }
            let row_id = job.row_ids[idx];
            if job.table_id != 0 && shared.row_cache.contains(job.table_id, row_id) {
                continue;
            }
            let off = job.table.table_offset + (row_id as u64) * (row_bytes as u64);
            if job.file.read_exact_at(raw_buf, off).is_err() {
                job.failed.store(true, Ordering::Release);
                job.cancelled.store(true, Ordering::Release);
                return;
            }
        }
        return;
    }

    let start = job
        .next_idx
        .fetch_add(PREFETCH_CHUNK_ROWS, Ordering::Relaxed);
    if start >= job.row_ids.len() {
        return;
    }
    let end = (start + PREFETCH_CHUNK_ROWS).min(job.row_ids.len());

    let mut completed = 0usize;
    for idx in start..end {
        if job.cancelled.load(Ordering::Acquire) {
            return;
        }
        let row_id = job.row_ids[idx];
        // SAFETY: Each `idx` in `0..row_ids.len()` is claimed at most once
        // via `next_idx.fetch_add`, giving strictly disjoint slices inside
        // `[out_ptr .. out_ptr + out_len]`.
        let dst = unsafe { std::slice::from_raw_parts_mut(job.out_ptr.add(idx * width), width) };
        if job.table_id == 0 || !shared.row_cache.get(job.table_id, row_id, dst) {
            let off = job.table.table_offset + (row_id as u64) * (row_bytes as u64);
            if job.file.read_exact_at(raw_buf, off).is_err() {
                job.failed.store(true, Ordering::Release);
                job.cancelled.store(true, Ordering::Release);
                return;
            }
            job.table.format.decode_row(raw_buf, dst);
            if job.table_id != 0 {
                shared.row_cache.insert(job.table_id, row_id, dst);
            }
        }
        completed += 1;
    }

    if job.cache_decoded && completed > 0 {
        let prev = job.remaining.fetch_sub(completed, Ordering::AcqRel);
        if prev == completed
            && !job.cancelled.load(Ordering::Acquire)
            && !job.failed.load(Ordering::Acquire)
            && job.out_owned.swap(false, Ordering::AcqRel)
        {
            // SAFETY: Every `idx` completed (`remaining == 0` with `AcqRel`),
            // no worker can touch `out_ptr` again, and we claimed `out_owned`.
            let data = unsafe { Vec::from_raw_parts(job.out_ptr, job.out_len, job.out_cap) };
            let cache = Arc::new(AnchorCache {
                table: job.table.clone(),
                row_ids: job.row_ids.clone(),
                data,
            });
            // Hold `state` across the generation check and `anchor_cache`
            // publication (strict lock order `state -> anchor_cache`, never
            // reversed) so a superseded prefetch can never overwrite a newer
            // decoded snapshot.
            let state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.stop && state.prefetch_gen == job.generation {
                *shared
                    .anchor_cache
                    .write()
                    .unwrap_or_else(|e| e.into_inner()) = Some(cache);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn dummy_table(
        name: &str,
        offset: u64,
        format: InlinePleFormat,
        width: usize,
    ) -> TableIdentity {
        TableIdentity {
            path: PathBuf::from(name),
            table_offset: offset,
            format,
            width,
            row_bytes: (width / 32) * format.block_bytes(),
        }
    }

    fn make_row(seed: u16) -> [u16; PLE_ROW_CACHE_WIDTH] {
        std::array::from_fn(|i| seed.wrapping_mul(31).wrapping_add(i as u16))
    }

    #[test]
    fn ple_row_cache_auto_size_and_disabled_mode() {
        const GIB: u64 = 1u64 << 30;
        assert_eq!(ple_cache_mb_for_physical_bytes(8 * GIB), 0);
        assert_eq!(ple_cache_mb_for_physical_bytes(16 * GIB), 0);
        assert_eq!(ple_cache_mb_for_physical_bytes(18 * GIB), 0);
        assert_eq!(ple_cache_mb_for_physical_bytes(24 * GIB), 16);
        assert_eq!(ple_cache_mb_for_physical_bytes(32 * GIB), 32);
        assert_eq!(ple_cache_mb_for_physical_bytes(128 * GIB), 32);

        let full = PleRowCache::new(32);
        assert!(full.is_enabled());
        assert_eq!(full.capacity_rows(), 131_072);

        let disabled = PleRowCache::new(0);
        assert!(!disabled.is_enabled());
        assert_eq!(disabled.capacity_rows(), 0);
        let t = dummy_table("/tmp/a.gguf", 0, InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH);
        assert_eq!(disabled.register_table(&t), 0);
        let mut dst = [0u16; PLE_ROW_CACHE_WIDTH];
        disabled.insert(1, 0, &make_row(7));
        assert!(!disabled.get(1, 0, &mut dst));
    }

    #[test]
    fn ple_row_cache_hit_miss_parity_and_table_identity_isolation() {
        let cache = PleRowCache::with_sets_per_shard(4);
        let t1 = dummy_table(
            "/tmp/a.gguf",
            64,
            InlinePleFormat::Q8_0,
            PLE_ROW_CACHE_WIDTH,
        );
        let t2 = dummy_table(
            "/tmp/a.gguf",
            128,
            InlinePleFormat::Q8_0,
            PLE_ROW_CACHE_WIDTH,
        );
        let t3 = dummy_table(
            "/tmp/a.gguf",
            64,
            InlinePleFormat::Iq4Nl,
            PLE_ROW_CACHE_WIDTH,
        );
        let t4 = dummy_table(
            "/tmp/b.gguf",
            64,
            InlinePleFormat::Q8_0,
            PLE_ROW_CACHE_WIDTH,
        );
        let t_wide = dummy_table("/tmp/a.gguf", 64, InlinePleFormat::Q8_0, 256);

        let id1 = cache.register_table(&t1);
        let id1_again = cache.register_table(&t1);
        let id2 = cache.register_table(&t2);
        let id3 = cache.register_table(&t3);
        let id4 = cache.register_table(&t4);
        assert_eq!(id1, id1_again);
        assert_ne!(id1, 0);
        assert_ne!(id1, id2);
        assert_ne!(id1, id3);
        assert_ne!(id1, id4);
        assert_eq!(cache.register_table(&t_wide), 0);

        let r1 = make_row(11);
        let r2 = make_row(22);
        let r3 = make_row(33);
        let r4 = make_row(44);
        cache.insert(id1, 42, &r1);
        cache.insert(id2, 42, &r2);
        cache.insert(id3, 42, &r3);
        cache.insert(id4, 42, &r4);

        let mut dst = [0u16; PLE_ROW_CACHE_WIDTH];
        assert!(cache.get(id1, 42, &mut dst));
        assert_eq!(dst, r1);
        assert!(cache.get(id2, 42, &mut dst));
        assert_eq!(dst, r2);
        assert!(cache.get(id3, 42, &mut dst));
        assert_eq!(dst, r3);
        assert!(cache.get(id4, 42, &mut dst));
        assert_eq!(dst, r4);
        assert!(!cache.get(id1, 43, &mut dst));

        // Verify end-to-end PlePool hit serves synchronously (`is_done() == true`)
        // from PleRowCache even with an empty AnchorCache.
        let width = PLE_ROW_CACHE_WIDTH;
        let row_bytes = (width / 32) * InlinePleFormat::Q8_0.block_bytes();
        let mut raw = vec![0u8; 32 + 64 * row_bytes];
        for r in 0..64usize {
            for b in 0..(width / 32) {
                let off = 32 + r * row_bytes + b * 34;
                let s = half::f16::from_f32(((r + b) as f32) * 0.01 - 0.2);
                raw[off..off + 2].copy_from_slice(&s.to_le_bytes());
                for j in 2..34 {
                    raw[off + j] = ((r * 17 + b * 5 + j) & 0xFF) as u8;
                }
            }
        }
        let path = std::env::temp_dir().join(format!(
            "mlx-qwen4-ple-row-cache-test-{}.bin",
            std::process::id()
        ));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&raw).unwrap();
            f.sync_all().unwrap();
        }
        let file = Arc::new(File::open(&path).unwrap());
        let table = TableIdentity {
            path: path.clone(),
            table_offset: 32,
            format: InlinePleFormat::Q8_0,
            width,
            row_bytes,
        };
        let pool = PlePool::new_with_cache_mb(2, 1).unwrap();
        let ids = vec![5usize, 17, 3, 17, 41, 0, 5];
        let first = pool
            .submit_decode(Arc::clone(&file), table.clone(), &ids)
            .unwrap()
            .join()
            .unwrap();
        // AnchorCache was never populated, yet the 2nd submit_decode must hit
        // 100% in PleRowCache and return a synchronously completed handle!
        assert!(pool.anchor_cache_snapshot().is_none());
        let second_handle = pool.submit_decode(Arc::clone(&file), table, &ids).unwrap();
        assert!(
            second_handle.is_done(),
            "warm PleRowCache hit must complete synchronously without worker wakeup"
        );
        let second = second_handle.join().unwrap();
        assert_eq!(first, second);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ple_row_cache_clock_eviction_gives_referenced_ways_second_chance() {
        let cache = PleRowCache::with_sets_per_shard(1);
        let t = dummy_table(
            "/tmp/clock.gguf",
            0,
            InlinePleFormat::Iq4Nl,
            PLE_ROW_CACHE_WIDTH,
        );
        let tid = cache.register_table(&t);

        // Collect 10 distinct row IDs that hash to shard 0 (set 0).
        let mut same_set = Vec::new();
        let mut candidate = 0usize;
        while same_set.len() < PLE_ROW_CACHE_WAYS + 2 {
            let (shard, set) = cache.locate(tid, candidate as u32);
            if shard == 0 && set == 0 {
                same_set.push(candidate);
            }
            candidate += 1;
        }

        // Fill all 8 ways of (shard=0, set=0) with ref_bits == 0.
        for (i, &r) in same_set[..PLE_ROW_CACHE_WAYS].iter().enumerate() {
            cache.insert(tid, r, &make_row((i + 1) as u16));
        }
        // Hit way 0 (`same_set[0]`) so CLOCK sets its reference bit.
        let mut dst = [0u16; PLE_ROW_CACHE_WIDTH];
        assert!(cache.get(tid, same_set[0], &mut dst));
        assert_eq!(dst, make_row(1));
        // `contains()` on way 1 must NOT set its reference bit.
        assert!(cache.contains(tid, same_set[1]));

        // Inserting a 9th row into the full set must give way 0 a second chance
        // and evict unreferenced way 1 (`same_set[1]`)!
        cache.insert(tid, same_set[PLE_ROW_CACHE_WAYS], &make_row(99));
        assert!(
            cache.contains(tid, same_set[0]),
            "referenced way 0 must survive CLOCK eviction via second chance"
        );
        assert!(
            !cache.contains(tid, same_set[1]),
            "unreferenced way 1 must be evicted by CLOCK"
        );
        assert!(cache.get(tid, same_set[PLE_ROW_CACHE_WAYS], &mut dst));
        assert_eq!(dst, make_row(99));
    }

    #[test]
    fn ple_row_cache_concurrent_multithread_safety() {
        let cache = Arc::new(PleRowCache::with_sets_per_shard(8));
        let table = dummy_table(
            "/tmp/mt.gguf",
            0,
            InlinePleFormat::Q8_0,
            PLE_ROW_CACHE_WIDTH,
        );
        let tid = cache.register_table(&table);

        let mut handles = Vec::new();
        for t_idx in 0..16usize {
            let cache = Arc::clone(&cache);
            let table = table.clone();
            handles.push(thread::spawn(move || {
                let my_tid = cache.register_table(&table);
                assert_eq!(my_tid, tid);
                let mut dst = [0u16; PLE_ROW_CACHE_WIDTH];
                for iter in 0..2000usize {
                    let row_id = (t_idx * 97 + iter * 13) % 4096;
                    let expected = make_row((row_id & 0xFFFF) as u16);
                    if cache.get(tid, row_id, &mut dst) {
                        assert_eq!(dst, expected, "torn read detected for row {row_id}");
                    } else {
                        cache.insert(tid, row_id, &expected);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn ple_row_cache_evict_to_zero_frees_slabs_and_refills() {
        let cache = PleRowCache::with_sets_per_shard(4);
        assert!(cache.resident_bytes() > 0);
        let t = dummy_table(
            "/tmp/evict.gguf",
            0,
            InlinePleFormat::Q8_0,
            PLE_ROW_CACHE_WIDTH,
        );
        let tid = cache.register_table(&t);
        let r0 = make_row(7);
        cache.insert(tid, 12, &r0);
        let mut dst = [0u16; PLE_ROW_CACHE_WIDTH];
        assert!(cache.get(tid, 12, &mut dst));
        assert_eq!(dst, r0);

        let freed = cache.evict_to(0);
        assert!(freed > 0);
        assert_eq!(cache.resident_bytes(), 0);
        assert!(!cache.contains(tid, 12));
        assert!(!cache.get(tid, 12, &mut dst));

        // Subsequent insert lazily re-allocates only the touched shard.
        cache.insert(tid, 12, &r0);
        assert!(cache.resident_bytes() > 0 && cache.resident_bytes() < freed);
        assert!(cache.get(tid, 12, &mut dst));
        assert_eq!(dst, r0);
    }

    #[test]
    fn ple_pool_coalesces_32k_gap_spans_with_exact_decode_parity() {
        let width = PLE_ROW_CACHE_WIDTH;
        let row_bytes = (width / 32) * InlinePleFormat::Q8_0.block_bytes(); // 136 B
        let n_rows = 2048usize;
        let mut raw = vec![0u8; 64 + n_rows * row_bytes];
        for r in 0..n_rows {
            for b in 0..(width / 32) {
                let off = 64 + r * row_bytes + b * 34;
                let s = half::f16::from_f32(((r % 31 + b) as f32) * 0.01 - 0.15);
                raw[off..off + 2].copy_from_slice(&s.to_le_bytes());
                for j in 2..34 {
                    raw[off + j] = ((r * 11 + b * 3 + j) & 0xFF) as u8;
                }
            }
        }
        let path = std::env::temp_dir().join(format!(
            "mlx-qwen4-ple-coalesce-{}-{}.bin",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, &raw).unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let table = TableIdentity {
            path: path.clone(),
            table_offset: 64,
            format: InlinePleFormat::Q8_0,
            width,
            row_bytes,
        };
        let pool = PlePool::new_with_cache_mb(2, 1).unwrap();
        // Mix rows within 32 KiB gap (rows 0, 50, 200 -> span ~27 KiB) and beyond 32 KiB (row 1200).
        let ids = vec![1200usize, 50, 0, 200, 50, 1201];
        let got = pool
            .submit_decode(Arc::clone(&file), table.clone(), &ids)
            .unwrap()
            .join()
            .unwrap();
        for (slot, &rid) in ids.iter().enumerate() {
            let off = 64 + rid * row_bytes;
            let mut want = vec![0u16; width];
            InlinePleFormat::Q8_0.decode_row(&raw[off..off + row_bytes], &mut want);
            assert_eq!(&got[slot * width..(slot + 1) * width], &want[..]);
        }
        // Pool evict_to(0) releases cache and clears anchor cache cleanly.
        assert!(pool.evict_to(0) > 0);
        let got2 = pool
            .submit_decode(Arc::clone(&file), table, &ids)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(got, got2);
        let _ = std::fs::remove_file(&path);
    }
}
