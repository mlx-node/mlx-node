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
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};

/// Maximum unique rows cached in [`AnchorCache`] (`512 × 128 × 2 B = 128 KiB`).
pub(super) const MAX_ANCHOR_CACHE_ROWS: usize = 512;

/// Maximum decoded BF16 payload cached in [`AnchorCache`] (`128 KiB`).
pub(super) const MAX_ANCHOR_CACHE_BYTES: usize = 128 * 1024;

/// Stack read buffer threshold for `pread`: covers Qwen4 `width = 128` for both
/// `IQ4_NL` (`4 × 18 = 72 B`) and `Q8_0` (`4 × 34 = 136 B`) with zero heap
/// allocations per worker.
const STACK_RAW_ROW_BYTES: usize = 256;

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
pub(super) enum InlinePleFormat {
    Iq4Nl,
    Q8_0,
}

impl InlinePleFormat {
    #[inline]
    pub(super) const fn block_bytes(self) -> usize {
        match self {
            Self::Iq4Nl => 18,
            Self::Q8_0 => 34,
        }
    }

    #[inline]
    pub(super) fn decode_row(self, src: &[u8], dst: &mut [u16]) {
        match self {
            Self::Iq4Nl => super::lookup::decode_iq4nl_row_bf16(src, dst),
            Self::Q8_0 => super::lookup::decode_q8_0_row_bf16(src, dst),
        }
    }
}

/// Uniquely identifies a tensor payload within a checkpoint shard so
/// [`AnchorCache`] lookups can never collide across tables or files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TableIdentity {
    pub(super) path: PathBuf,
    pub(super) table_offset: u64,
    pub(super) format: InlinePleFormat,
    pub(super) width: usize,
    pub(super) row_bytes: usize,
}

/// Bounded snapshot of recently prefetched decoded BF16 rows (`<= 512` rows,
/// `<= 128 KiB`), shared lock-free across lookups via `Arc::clone`.
pub(super) struct AnchorCache {
    table: TableIdentity,
    /// Strictly ascending unique row IDs (`binary_search` <= 9 comparisons).
    row_ids: Vec<usize>,
    /// Flat decoded BF16 rows (`row_ids.len() * table.width` `u16` elements).
    data: Vec<u16>,
}

impl AnchorCache {
    #[inline]
    pub(super) fn matches_table(&self, table: &TableIdentity) -> bool {
        self.table == *table
    }

    #[inline]
    pub(super) fn get_row(&self, row_id: usize) -> Option<&[u16]> {
        let idx = self.row_ids.binary_search(&row_id).ok()?;
        let start = idx * self.table.width;
        Some(&self.data[start..start + self.table.width])
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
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
    tasks: Vec<DecodeTask>,
    out_ptr: *mut u16,
    out_len: usize,
    out_cap: usize,
    out_owned: AtomicBool,
    next_task: AtomicUsize,
    remaining_tasks: AtomicUsize,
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
pub(super) struct PleDecodeHandle {
    job: Option<Arc<DecodeJob>>,
    ready_out: Option<Vec<u16>>,
    dups: Vec<(usize, usize)>,
    width: usize,
}

impl PleDecodeHandle {
    /// Join the async decode batch, helping steal any remaining tasks inline
    /// if workers have not finished yet (which also services 0-worker mode),
    /// scatter any duplicate row slots, and return the contiguous BF16 buffer.
    pub(super) fn join(mut self) -> io::Result<Vec<u16>> {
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

    #[cfg(test)]
    pub(super) fn is_done(&self) -> bool {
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
}

/// Persistent worker pool serving urgent PLE row decodes ahead of replaceable
/// generation-tagged background prefetches.
pub(super) struct PlePool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

#[cfg(test)]
thread_local! {
    static FAIL_PLE_POOL_SPAWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(super) struct FailPlePoolSpawnGuard(bool);

#[cfg(test)]
impl FailPlePoolSpawnGuard {
    pub(super) fn arm() -> Self {
        Self(FAIL_PLE_POOL_SPAWN.with(|flag| flag.replace(true)))
    }
}

#[cfg(test)]
impl Drop for FailPlePoolSpawnGuard {
    fn drop(&mut self) {
        FAIL_PLE_POOL_SPAWN.with(|flag| flag.set(self.0));
    }
}

impl PlePool {
    /// Start a persistent pool of `worker_count` threads (`0` is valid for
    /// tests where `PleDecodeHandle::join()` executes all tasks inline).
    pub(super) fn new(worker_count: usize) -> io::Result<Self> {
        #[cfg(test)]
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

    /// Snapshot the current [`AnchorCache`] (`Arc::clone` under read lock,
    /// uncontended with `PoolState` job scheduling).
    #[inline]
    pub(super) fn anchor_cache_snapshot(&self) -> Option<Arc<AnchorCache>> {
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
    pub(super) fn submit_prefetch(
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
        let job = Arc::new(PrefetchJob {
            generation,
            file,
            table,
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
    pub(super) fn submit_decode(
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
            let width = table.width;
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
                if cache_idx < cache_len && cache_ids[cache_idx] == row_id {
                    let src_start = cache_idx * width;
                    let dst_start = out_slot * width;
                    out_vec[dst_start..dst_start + width]
                        .copy_from_slice(&c.data[src_start..src_start + width]);
                    cache_idx += 1;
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
                tasks.push(DecodeTask {
                    row_id,
                    first_out_slot: out_slot,
                });
                prev = Some((row_id, out_slot));
            }
        }

        // 100% AnchorCache hit: zero mutex locks, zero worker wakeups, zero preads.
        if tasks.is_empty() {
            return Ok(PleDecodeHandle {
                job: None,
                ready_out: Some(out_vec),
                dups,
                width: table.width,
            });
        }

        let n_tasks = tasks.len();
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
            tasks,
            out_ptr,
            out_len,
            out_cap,
            out_owned: AtomicBool::new(true),
            next_task: AtomicUsize::new(0),
            remaining_tasks: AtomicUsize::new(n_tasks),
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
                        || job.next_task.load(Ordering::Relaxed) >= job.tasks.len()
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

/// Execute tasks from `job` until all tasks are claimed or `job.aborted` is set.
/// Called both by worker threads and inline by [`PleDecodeHandle::join`].
fn run_decode_job(job: &DecodeJob) {
    let _guard = ActiveWorkerGuard::enter(job);
    let mut stack_buf = [0u8; STACK_RAW_ROW_BYTES];
    let mut heap_buf = if job.row_bytes > stack_buf.len() {
        vec![0u8; job.row_bytes]
    } else {
        Vec::new()
    };
    let total = job.tasks.len();
    let stride = if total > 4096 {
        32
    } else if total > 1024 {
        8
    } else {
        1
    };

    loop {
        if job.aborted.load(Ordering::Acquire) {
            break;
        }
        let start = job.next_task.fetch_add(stride, Ordering::Relaxed);
        if start >= job.tasks.len() {
            break;
        }
        let end = (start + stride).min(job.tasks.len());
        let raw_buf: &mut [u8] = if job.row_bytes <= stack_buf.len() {
            &mut stack_buf[..job.row_bytes]
        } else {
            &mut heap_buf[..job.row_bytes]
        };

        let mut completed = 0usize;
        for task in &job.tasks[start..end] {
            if job.aborted.load(Ordering::Acquire) {
                break;
            }
            let off = job.table_offset + (task.row_id as u64) * (job.row_bytes as u64);
            match job.file.read_exact_at(raw_buf, off) {
                Ok(()) => {
                    // SAFETY: Every `DecodeTask` has a strictly unique
                    // `first_out_slot`, `first_out_slot * width + width <= out_len`,
                    // and `out_ptr` stays live until `join()` observes `done`
                    // (after `remaining_tasks` reaches 0) or `DecodeJob::drop`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            job.out_ptr.add(task.first_out_slot * job.width),
                            job.width,
                        )
                    };
                    job.format.decode_row(raw_buf, dst);
                    completed += 1;
                }
                Err(io_err) => {
                    job.record_error_and_wake(io_err);
                    break;
                }
            }
        }
        if completed > 0 {
            let prev = job.remaining_tasks.fetch_sub(completed, Ordering::AcqRel);
            if prev == completed {
                let _lock = job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                job.done.store(true, Ordering::Release);
                job.done_cv.notify_all();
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
        let off = job.table.table_offset + (row_id as u64) * (row_bytes as u64);
        if job.file.read_exact_at(raw_buf, off).is_err() {
            job.failed.store(true, Ordering::Release);
            job.cancelled.store(true, Ordering::Release);
            return;
        }
        // SAFETY: Each `idx` in `0..row_ids.len()` is claimed at most once
        // via `next_idx.fetch_add`, giving strictly disjoint slices inside
        // `[out_ptr .. out_ptr + out_len]`.
        let dst = unsafe { std::slice::from_raw_parts_mut(job.out_ptr.add(idx * width), width) };
        job.table.format.decode_row(raw_buf, dst);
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
    use std::time::{Duration, Instant};

    struct TempBin {
        path: PathBuf,
    }

    impl TempBin {
        fn new(bytes: &[u8]) -> Self {
            let path = std::env::temp_dir().join(format!(
                "mlx-qwen4-ple-pool-test-{}.bin",
                uuid::Uuid::new_v4()
            ));
            let mut file = File::create(&path).unwrap();
            file.write_all(bytes).unwrap();
            file.sync_all().unwrap();
            Self { path }
        }
    }

    impl Drop for TempBin {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn build_synthetic_table(
        format: InlinePleFormat,
        rows: usize,
        width: usize,
        prefix_offset: usize,
    ) -> (Vec<u8>, usize) {
        assert_eq!(width % 32, 0);
        let blocks_per_row = width / 32;
        let blk_bytes = format.block_bytes();
        let row_bytes = blocks_per_row * blk_bytes;
        let mut raw = vec![0xA5u8; prefix_offset + rows * row_bytes];
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let off = prefix_offset + r * row_bytes + b * blk_bytes;
                let scale = half::f16::from_f32(((r * 13 + b * 7) % 31) as f32 * 0.025 - 0.35);
                raw[off..off + 2].copy_from_slice(&scale.to_le_bytes());
                for j in 2..blk_bytes {
                    raw[off + j] = ((r * 37 + b * 19 + j * 11 + 5) & 0xFF) as u8;
                }
            }
        }
        (raw, row_bytes)
    }

    fn reference_decode(
        format: InlinePleFormat,
        raw: &[u8],
        offset: usize,
        row_bytes: usize,
        width: usize,
        ids: &[usize],
    ) -> Vec<u16> {
        let mut out = vec![0u16; ids.len() * width];
        for (slot, &row_id) in ids.iter().enumerate() {
            let src = &raw[offset + row_id * row_bytes..offset + (row_id + 1) * row_bytes];
            format.decode_row(src, &mut out[slot * width..(slot + 1) * width]);
        }
        out
    }

    fn wait_for_anchor_cache(pool: &PlePool, expected_rows: usize) -> Arc<AnchorCache> {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if let Some(cache) = pool.anchor_cache_snapshot()
                && cache.len() == expected_rows
            {
                return cache;
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for AnchorCache with {expected_rows} rows");
    }

    #[test]
    fn ple_pool_async_lookup_dedup_anchor_cache_early_drop_and_zero_worker_parity() {
        for format in [InlinePleFormat::Q8_0, InlinePleFormat::Iq4Nl] {
            let rows = 700usize;
            let width = 128usize;
            let offset = 64usize;
            let (raw, row_bytes) = build_synthetic_table(format, rows, width, offset);
            let tmp = TempBin::new(&raw);
            let file = Arc::new(File::open(&tmp.path).unwrap());
            let table = TableIdentity {
                path: tmp.path.clone(),
                table_offset: offset as u64,
                format,
                width,
                row_bytes,
            };

            // Request with heavy duplicates and unsorted row IDs.
            let query_ids: Vec<usize> = vec![
                612, 7, 19, 7, 511, 0, 19, 612, 3, 255, 7, 42, 0, 699, 42, 100, 100, 101, 102, 7,
            ];
            let expected = reference_decode(format, &raw, offset, row_bytes, width, &query_ids);

            // 1. Multi-worker pool: cold async lookup + dedup parity.
            let pool = PlePool::new(4).unwrap();
            let got = pool
                .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(got, expected, "async pool lookup mismatch for {format:?}");

            // 2. AnchorCache hit + partial miss parity: prefetch a subset <= 512 rows.
            let prefetch_ids: Vec<usize> = vec![7, 19, 42, 100, 101, 102, 612, 7, 19];
            pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &prefetch_ids);
            let cache = wait_for_anchor_cache(&pool, 7);
            assert!(cache.matches_table(&table));
            assert!(cache.get_row(7).is_some());
            assert!(cache.get_row(699).is_none());

            // 100% cache hit returns pre-completed handle immediately.
            let hit_ids = vec![612, 7, 7, 100, 42];
            let hit_handle = pool
                .submit_decode(Arc::clone(&file), table.clone(), &hit_ids)
                .unwrap();
            assert!(
                hit_handle.is_done(),
                "100% AnchorCache hit must complete synchronously without worker wakeup"
            );
            assert_eq!(
                hit_handle.join().unwrap(),
                reference_decode(format, &raw, offset, row_bytes, width, &hit_ids)
            );

            // Mixed hit + miss lookup matches bit-for-bit.
            let mixed = pool
                .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(mixed, expected, "mixed hit/miss mismatch for {format:?}");

            // 3. Large prefetch (> 512 unique rows) warms page cache ONLY without
            //    allocating/replacing AnchorCache with > 512 rows.
            let big_prefetch: Vec<usize> = (0..600).collect();
            pool.submit_prefetch(2, Arc::clone(&file), table.clone(), &big_prefetch);
            // Submit a follow-up urgent lookup right away to verify preemption + parity.
            let after_big = pool
                .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(after_big, expected);
            // AnchorCache stays bounded <= 512 (still holds gen 1's 7-row snapshot).
            assert!(
                pool.anchor_cache_snapshot()
                    .is_none_or(|c| c.len() <= MAX_ANCHOR_CACHE_ROWS)
            );

            // 4. Early-drop cancellation must never block, leak, or corrupt subsequent jobs.
            let many_ids: Vec<usize> = (0..rows).collect();
            let dropped = pool
                .submit_decode(Arc::clone(&file), table.clone(), &many_ids)
                .unwrap();
            drop(dropped);
            let after_drop = pool
                .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(after_drop, expected, "lookup after early drop failed");
            drop(pool);

            // 5. Zero-worker mode: `join()` steals all tasks inline and matches bit-for-bit.
            let zero_pool = PlePool::new(0).unwrap();
            zero_pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &prefetch_ids);
            assert!(zero_pool.anchor_cache_snapshot().is_none());
            let zero_got = zero_pool
                .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(zero_got, expected, "0-worker inline steal mismatch");

            // 6. Heap fallback when `row_bytes > STACK_RAW_ROW_BYTES` (`width = 512` -> 544 B Q8_0 / 288 B IQ4_NL).
            let wide = 512usize;
            let (wide_raw, wide_row_bytes) = build_synthetic_table(format, 32, wide, 16);
            assert!(wide_row_bytes > STACK_RAW_ROW_BYTES);
            let wide_tmp = TempBin::new(&wide_raw);
            let wide_file = Arc::new(File::open(&wide_tmp.path).unwrap());
            let wide_table = TableIdentity {
                path: wide_tmp.path.clone(),
                table_offset: 16,
                format,
                width: wide,
                row_bytes: wide_row_bytes,
            };
            let wide_ids = vec![31, 0, 15, 0, 8, 23];
            let wide_pool = PlePool::new(2).unwrap();
            let wide_got = wide_pool
                .submit_decode(wide_file, wide_table, &wide_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(
                wide_got,
                reference_decode(format, &wide_raw, 16, wide_row_bytes, wide, &wide_ids),
                "wide row (>256B) heap-buffer fallback mismatch for {format:?}"
            );
        }
    }

    #[test]
    fn ple_pool_large_batch_stride_and_two_pointer_merge_parity() {
        for format in [InlinePleFormat::Q8_0, InlinePleFormat::Iq4Nl] {
            let rows = 6000usize;
            let width = 128usize;
            let offset = 32usize;
            let (raw, row_bytes) = build_synthetic_table(format, rows, width, offset);
            let tmp = TempBin::new(&raw);
            let file = Arc::new(File::open(&tmp.path).unwrap());
            let table = TableIdentity {
                path: tmp.path.clone(),
                table_offset: offset as u64,
                format,
                width,
                row_bytes,
            };

            // 5,000+ unsorted IDs with duplicates and > 4,096 unique misses so
            // `run_decode_job` takes the `stride = 32` path and `submit_decode`
            // exercises both the two-pointer merge scan and duplicate scatter.
            let mut query_ids = Vec::with_capacity(5600);
            for k in 0..4600usize {
                query_ids.push((k * 137 + 19) % rows);
            }
            for k in 0..1000usize {
                query_ids.push(query_ids[(k * 7) % 4600]);
            }
            let expected = reference_decode(format, &raw, offset, row_bytes, width, &query_ids);

            let pool = PlePool::new(4).unwrap();

            // 1. Cold large batch (empty AnchorCache fast-skip).
            let cold = pool
                .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(cold, expected, "large cold batch mismatch for {format:?}");

            // 2. Overlapping AnchorCache (256 rows scattered across the table,
            //    including boundary hits and duplicate hits via two-pointer merge).
            let anchor_ids: Vec<usize> = (0..256).map(|k| (k * 23) % rows).collect();
            pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &anchor_ids);
            let cache = wait_for_anchor_cache(&pool, 256);
            assert!(cache.matches_table(&table));
            let merged = pool
                .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(
                merged, expected,
                "large two-pointer merge batch mismatch for {format:?}"
            );

            // 3. Disjoint min/max fast-skip against populated AnchorCache:
            //    cache covers [100..200), query covers [0..50) and [5500..5600).
            let mid_anchor: Vec<usize> = (100..200).collect();
            pool.submit_prefetch(2, Arc::clone(&file), table.clone(), &mid_anchor);
            let _ = wait_for_anchor_cache(&pool, 100);
            for disjoint_ids in [
                (0..50).rev().chain(0..10).collect::<Vec<_>>(),
                (5500..5600).rev().chain(5500..5515).collect::<Vec<_>>(),
            ] {
                let got = pool
                    .submit_decode(Arc::clone(&file), table.clone(), &disjoint_ids)
                    .unwrap()
                    .join()
                    .unwrap();
                assert_eq!(
                    got,
                    reference_decode(format, &raw, offset, row_bytes, width, &disjoint_ids),
                    "disjoint AnchorCache fast-skip mismatch for {format:?}"
                );
            }

            // 4. Large warm-only prefetch (> 512 rows, 64-row chunks) preempted
            //    immediately by an urgent 5,000+ batch.
            let warm_ids: Vec<usize> = (0..rows).collect();
            pool.submit_prefetch(3, Arc::clone(&file), table.clone(), &warm_ids);
            let preempted = pool
                .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(
                preempted, expected,
                "urgent preemption during 64-row warm prefetch mismatch for {format:?}"
            );
        }
    }
}
