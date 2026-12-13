//! Persistent parallel positional-read (`ReadAt`) + decode worker pool for
//! Unix/Windows GGUF PLE tables (`Q8_0` and `IQ4_NL`).
//!
//! On macOS/XNU, `madvise(MADV_WILLNEED)` blocks synchronously on SSD page-ins
//! and parallel `mmap` faults serialize on `vm_object` locks. Issuing parallel
//! positional reads (`ReadAt::read_exact_at`) from a persistent worker pool
//! with `F_RDAHEAD = 0` overlaps random SSD/page-cache reads and BF16 decoding
//! cleanly with Layer 0 GPU compute.

use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::mem::ManuallyDrop;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::moe_stream::row_io::{RawSpan, coalesce_unaligned_spans};
use crate::utils::gguf_read::ReadAt;

/// Default row width (in BF16 `u16` elements = 256 B/row) served by [`PleRowCache`].
pub const PLE_ROW_CACHE_WIDTH: usize = 128;
/// Maximum row width (in BF16 `u16` elements) supported by [`PleRowCache`]
/// (covers both Qwen4-Plus/Flash `width = 128` and Flash-Next `width = 160`
/// up to `width = 256`).
pub const PLE_ROW_CACHE_MAX_WIDTH: usize = 256;
/// Number of independent `RwLock` shards in [`PleRowCache`] (64 shards -> near-zero
/// contention across 16 concurrent worker threads).
pub const PLE_ROW_CACHE_SHARDS: usize = 64;
/// Set associativity per shard in [`PleRowCache`] (8-way CLOCK).
pub const PLE_ROW_CACHE_WAYS: usize = 8;
/// Default [`PleRowCache`] payload size on `>= 32 GiB` hosts (256 MiB).
pub const PLE_ROW_CACHE_DEFAULT_MB: usize = 256;
/// Default [`PleRowCache`] payload size on `>= 64 GiB` hosts (512 MiB).
pub const PLE_ROW_CACHE_LARGE_HOST_MB: usize = 512;
/// Maximum unique disk-missed rows in a [`PleDecodePriority::Prefill`] batch
/// that still populate [`PleRowCache`]. Larger cold prefill batches still probe
/// `AnchorCache` and `PleRowCache::get`, but bypass cache inserts so they do
/// not evict warm decode rows.
pub const PLE_PREFILL_CACHE_INSERT_MAX_MISSES: usize = 512;

/// Scheduling and cache-admission priority for [`PlePool`] decode batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleDecodePriority {
    /// Latency-critical decode/verify step: scheduled ahead of in-flight
    /// prefill spans and always populates [`PleRowCache`].
    Decode,
    /// Prefill chunk: yields cleanly between spans when a `Decode` batch
    /// arrives and bypasses [`PleRowCache`] writes when unique misses exceed
    /// [`PLE_PREFILL_CACHE_INSERT_MAX_MISSES`].
    Prefill,
}

/// Maximum batch size served synchronously on the calling thread from a
/// [`PinnedPleTable`] (zero syscalls, zero mutexes, zero worker wakeups).
pub const PINNED_PLE_SYNC_MAX_ROWS: usize = 64;

/// Process-wide host RAM bytes currently reserved by live or in-flight
/// [`PinnedPleTable`] allocations across all loaded [`super::Store`] instances.
static PINNED_PLE_TOTAL_BYTES: AtomicU64 = AtomicU64::new(0);

/// Process-wide host RAM bytes currently reserved by in-flight [`PinnedPleTable`]
/// loads whose pages have not yet finished faulting into `host.anonymous`.
static PINNED_PLE_IN_FLIGHT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Monotonic counter bumped whenever an in-flight PLE reservation is published,
/// transitions to resident, is released, or has its slot cleared so host-gated
/// admission checks can detect a mid-sample change and never pair a stale
/// in-flight read with `host_memory()`.
static PINNED_PLE_RESIDENCY_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Monotonic counter bumped ONLY when a [`PinnedPleReservation`] finishes
/// dropping (after unregistering its `CacheLimitCoordinator` host-pool guard
/// and decrementing [`PINNED_PLE_TOTAL_BYTES`]). Separate from
/// [`PINNED_PLE_RESIDENCY_EPOCH`], which also advances on slot visibility clear
/// while in-flight readers may still hold a cloned `Arc<PinnedPleTable>`.
static PINNED_PLE_RECLAMATION_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Count of [`PinnedPleReservation`]s evicted from a [`PinnedPleSlot`] that are
/// still waiting for their final `Arc<PinnedPleTable>` to drop and unregister
/// from `CacheLimitCoordinator` and [`PINNED_PLE_TOTAL_BYTES`], plus active
/// [`PendingReclamationPassGuard`]s covering the window from draining
/// [`PINNED_PLE_SLOTS`] until Phase 1 finishes marking drained slots.
/// Lock order: leaf lock (may be acquired under `PinnedPleSlot::table` or
/// `PINNED_PLE_SLOTS`, never acquires any other lock while held).
static PENDING_PLE_RECLAMATIONS: OnceLock<(Mutex<usize>, Condvar)> = OnceLock::new();

#[inline]
fn pending_ple_reclamations_state() -> &'static (Mutex<usize>, Condvar) {
    PENDING_PLE_RECLAMATIONS.get_or_init(|| (Mutex::new(0), Condvar::new()))
}

/// Process-wide registry of auto-pinned (releasable) [`PinnedPleSlot`] handles
/// so critical host memory pressure can drop multi-GiB anonymous PLE tables
/// asynchronously without `&mut Store`. Dead `Weak`s are pruned on register and
/// release.
static PINNED_PLE_SLOTS: Mutex<Vec<Weak<PinnedPleSlot>>> = Mutex::new(Vec::new());

/// Minimum interval between consecutive `governor::host::query_pressure()`
/// sysctl checks on hot turn/decode paths.
const CRITICAL_PRESSURE_POLL_INTERVAL_MS: u64 = 500;

/// Process-local monotonic clock origin for throttling critical-pressure polls.
static PRESSURE_CLOCK_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Last monotonic timestamp (`elapsed_ms + 1`; `0` means never polled yet) at
/// which `maybe_release_pinned_ple_on_critical_pressure` queried host pressure.
static LAST_PRESSURE_POLL_MS: AtomicU64 = AtomicU64::new(0);

#[cfg(not(any(test, feature = "test-hooks")))]
static IDLE_PRESSURE_WATCHER: OnceLock<(Mutex<bool>, Condvar)> = OnceLock::new();

#[cfg(not(any(test, feature = "test-hooks")))]
fn idle_pressure_watcher_state() -> &'static (Mutex<bool>, Condvar) {
    IDLE_PRESSURE_WATCHER.get_or_init(|| (Mutex::new(false), Condvar::new()))
}

#[cfg(not(any(test, feature = "test-hooks")))]
fn ensure_idle_pressure_watcher() {
    if total_pinned_ple_bytes() == 0 {
        return;
    }
    let (mu, cv) = idle_pressure_watcher_state();
    let mut running = mu.lock().unwrap_or_else(|e| e.into_inner());
    if *running {
        cv.notify_all();
        return;
    }
    if total_pinned_ple_bytes() == 0 {
        return;
    }
    *running = true;
    drop(running);
    let spawned = thread::Builder::new()
        .name("qwen4-ple-pressure".to_string())
        .spawn(idle_pressure_watcher_loop);
    if let Err(error) = spawned {
        let mut running = mu.lock().unwrap_or_else(|e| e.into_inner());
        *running = false;
        tracing::debug!(
            target: "mlx_core::qwen4_exp",
            %error,
            "Failed to spawn qwen4-ple-pressure idle watcher thread"
        );
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[inline]
fn ensure_idle_pressure_watcher() {}

#[cfg(not(any(test, feature = "test-hooks")))]
fn notify_idle_pressure_watcher() {
    if let Some((mu, cv)) = IDLE_PRESSURE_WATCHER.get() {
        let _guard = mu.lock().unwrap_or_else(|e| e.into_inner());
        cv.notify_all();
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[inline]
fn notify_idle_pressure_watcher() {}

#[cfg(not(any(test, feature = "test-hooks")))]
fn idle_pressure_watcher_loop() {
    const IDLE_PRESSURE_WATCH_INTERVAL: std::time::Duration =
        std::time::Duration::from_millis(1000);

    struct RunningGuard {
        armed: bool,
    }

    impl Drop for RunningGuard {
        fn drop(&mut self) {
            if self.armed {
                let (mu, _) = idle_pressure_watcher_state();
                let mut running = mu.lock().unwrap_or_else(|e| e.into_inner());
                *running = false;
            }
        }
    }

    let mut panic_guard = RunningGuard { armed: true };
    let (mu, cv) = idle_pressure_watcher_state();
    loop {
        {
            let mut guard = mu.lock().unwrap_or_else(|e| e.into_inner());
            if total_pinned_ple_bytes() == 0 {
                *guard = false;
                panic_guard.armed = false;
                return;
            }
            let _ = cv
                .wait_timeout(guard, IDLE_PRESSURE_WATCH_INTERVAL)
                .unwrap_or_else(|e| e.into_inner());
        }
        if total_pinned_ple_bytes() == 0 {
            let mut guard = mu.lock().unwrap_or_else(|e| e.into_inner());
            if total_pinned_ple_bytes() == 0 {
                *guard = false;
                panic_guard.armed = false;
                return;
            }
            continue;
        }
        let _ = maybe_release_pinned_ple_on_critical_pressure();
    }
}

/// Serializes host-RAM GGUF PLE admission check -> reservation publication
/// across all callers (including direct `Store` helper calls outside
/// `pool_growth_lock()`). Never held across buffer allocation or file reads.
/// Lock order: `pool_growth_lock` -> `ple_pin_admission_lock` -> `coordinator`.
pub(crate) fn ple_pin_admission_lock() -> &'static Mutex<()> {
    static LOCK: Mutex<()> = Mutex::new(());
    &LOCK
}

/// Total host RAM bytes currently held (or being loaded) by all
/// [`PinnedPleTable`] instances in this process.
#[inline]
pub fn total_pinned_ple_bytes() -> u64 {
    PINNED_PLE_TOTAL_BYTES.load(Ordering::Acquire)
}

/// Total host RAM bytes currently reserved by in-flight [`PinnedPleTable`]
/// loads that have not yet finished faulting into host RAM.
#[inline]
pub fn in_flight_pinned_ple_bytes() -> u64 {
    PINNED_PLE_IN_FLIGHT_BYTES.load(Ordering::Acquire)
}

/// Monotonic residency transition epoch for [`PinnedPleReservation::mark_resident`]
/// and [`PinnedPleSlot`] visibility changes.
#[inline]
pub fn pinned_ple_residency_epoch() -> u64 {
    PINNED_PLE_RESIDENCY_EPOCH.load(Ordering::Acquire)
}

/// Monotonic accounting release epoch bumped only after a
/// [`PinnedPleReservation`] unregisters its `CacheLimitCoordinator` host-pool
/// guard and decrements [`PINNED_PLE_TOTAL_BYTES`].
#[inline]
pub fn pinned_ple_reclamation_epoch() -> u64 {
    PINNED_PLE_RECLAMATION_EPOCH.load(Ordering::Acquire)
}

/// Number of cleared [`PinnedPleSlot`] tables whose final
/// `Arc<PinnedPleTable>` has not yet finished dropping and unregistering its
/// reservation, plus any active critical-pressure reclamation pass in Phase 1
/// (between draining [`PINNED_PLE_SLOTS`] and marking drained slots).
pub fn pending_ple_reclamations() -> usize {
    let Some((mu, _)) = PENDING_PLE_RECLAMATIONS.get() else {
        return 0;
    };
    *mu.lock().unwrap_or_else(|e| e.into_inner())
}

/// Wait up to `timeout` for [`pinned_ple_reclamation_epoch()`] to advance past
/// `since_epoch` while at least one cleared [`PinnedPleSlot`] reclamation is
/// pending across the process.
///
/// Returns the latest [`pinned_ple_reclamation_epoch()`] immediately when the
/// epoch has already advanced, when no reclamations are pending, or once
/// `timeout` elapses.
pub fn wait_for_ple_reclamation_advance(since_epoch: u64, timeout: std::time::Duration) -> u64 {
    let current = pinned_ple_reclamation_epoch();
    if current != since_epoch {
        return current;
    }
    let Some((mu, cv)) = PENDING_PLE_RECLAMATIONS.get() else {
        return pinned_ple_reclamation_epoch();
    };
    let mut count = mu.lock().unwrap_or_else(|e| e.into_inner());
    let mut current = pinned_ple_reclamation_epoch();
    if current != since_epoch || *count == 0 || timeout.is_zero() {
        return current;
    }
    let deadline = Instant::now().checked_add(timeout);
    while current == since_epoch && *count > 0 {
        let remaining = match deadline {
            Some(dl) => {
                let Some(rem) = dl.checked_duration_since(Instant::now()) else {
                    break;
                };
                if rem.is_zero() {
                    break;
                }
                rem
            }
            None => timeout,
        };
        let (guard, result) = cv
            .wait_timeout(count, remaining)
            .unwrap_or_else(|e| e.into_inner());
        count = guard;
        current = pinned_ple_reclamation_epoch();
        if current != since_epoch || *count == 0 {
            break;
        }
        if result.timed_out()
            && deadline.is_some_and(|dl| dl.checked_duration_since(Instant::now()).is_none())
        {
            break;
        }
    }
    current
}

/// Total pinned PLE bytes in this process that share the device's unified
/// memory pool (`0` on discrete GPUs where host `Box<[u8]>` does not consume
/// device VRAM).
#[inline]
pub fn total_pinned_ple_unified_bytes() -> u64 {
    if crate::accelerator::caps().is_unified_memory {
        total_pinned_ple_bytes()
    } else {
        0
    }
}

/// RAII reservation keeping [`PINNED_PLE_TOTAL_BYTES`],
/// [`PINNED_PLE_IN_FLIGHT_BYTES`], and (on unified memory)
/// [`crate::cache_limit::CacheLimitCoordinator::register_host_pool`] accurate
/// across in-flight loads, OOM/I/O failures, `Arc<PinnedPleTable>` clones, and
/// final drops.
pub(crate) struct PinnedPleReservation {
    bytes: u64,
    in_flight: bool,
    reclaiming: AtomicBool,
    // Declared after `bytes` (and inside `PinnedPleTable`, after `data`) so
    // host memory (`data`) frees before `PinnedPleReservation::drop` runs;
    // `Drop::drop` explicitly drops `_host_pool_guard` first to unregister
    // from `CacheLimitCoordinator` before decrementing `PINNED_PLE_TOTAL_BYTES`,
    // bumping `PINNED_PLE_RECLAMATION_EPOCH` / `PINNED_PLE_RESIDENCY_EPOCH`,
    // and clearing `PENDING_PLE_RECLAMATIONS`.
    _host_pool_guard: Option<crate::cache_limit::HostPoolCacheLimitGuard>,
}

impl PinnedPleReservation {
    #[inline]
    pub(crate) fn new(bytes: u64) -> Self {
        // Lock ordering (`cache_limit.rs`): callers holding `pool_growth_lock()`
        // may safely acquire `CacheLimitCoordinator`'s mutex here
        // (`pool_growth_lock` -> `coordinator` mutex). Register the unified
        // host pool BEFORE bumping `PINNED_PLE_TOTAL_BYTES` and
        // `PINNED_PLE_RESIDENCY_EPOCH` so observers seeing the epoch advance
        // also observe the updated `registered_pool_bytes()`.
        let _host_pool_guard = (bytes > 0 && crate::accelerator::caps().is_unified_memory)
            .then(|| crate::cache_limit::coordinator().register_host_pool(bytes));
        let in_flight = bytes > 0;
        if in_flight {
            PINNED_PLE_TOTAL_BYTES.fetch_add(bytes, Ordering::AcqRel);
            PINNED_PLE_IN_FLIGHT_BYTES.fetch_add(bytes, Ordering::AcqRel);
            PINNED_PLE_RESIDENCY_EPOCH.fetch_add(1, Ordering::AcqRel);
        }
        Self {
            bytes,
            in_flight,
            reclaiming: AtomicBool::new(false),
            _host_pool_guard,
        }
    }

    #[inline]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Record that this reservation's owning [`PinnedPleSlot`] has been
    /// cleared/replaced and its final `Arc<PinnedPleTable>` drop is pending
    /// reclamation. Idempotent; balanced 1-to-1 by [`Self::drop`].
    pub(crate) fn mark_reclaiming(&self) {
        if self.bytes > 0 && !self.reclaiming.swap(true, Ordering::AcqRel) {
            let (mu, _) = pending_ple_reclamations_state();
            let mut count = mu.lock().unwrap_or_else(|e| e.into_inner());
            *count += 1;
        }
    }

    /// Transition this reservation from in-flight to resident once all table
    /// pages have been faulted into host RAM so host-gated probes stop
    /// subtracting it on top of `host.non_reclaimable()`.
    #[inline]
    pub(crate) fn mark_resident(&mut self) {
        if self.in_flight && self.bytes > 0 {
            PINNED_PLE_IN_FLIGHT_BYTES.fetch_sub(self.bytes, Ordering::AcqRel);
            PINNED_PLE_RESIDENCY_EPOCH.fetch_add(1, Ordering::AcqRel);
            self.in_flight = false;
        }
    }
}

impl Drop for PinnedPleReservation {
    fn drop(&mut self) {
        // Unregister from `CacheLimitCoordinator` BEFORE decrementing
        // `PINNED_PLE_TOTAL_BYTES`, decrementing `PENDING_PLE_RECLAMATIONS`,
        // and advancing `PINNED_PLE_RECLAMATION_EPOCH` /
        // `PINNED_PLE_RESIDENCY_EPOCH` so any thread observing the drop via
        // any counter, epoch advance, or wakeup is guaranteed to see both
        // `registered_pool_bytes()` and `pending_ple_reclamations()` updated.
        drop(self._host_pool_guard.take());
        if self.in_flight && self.bytes > 0 {
            PINNED_PLE_IN_FLIGHT_BYTES.fetch_sub(self.bytes, Ordering::AcqRel);
            self.in_flight = false;
        }
        if self.bytes > 0 {
            let prev = PINNED_PLE_TOTAL_BYTES.fetch_sub(self.bytes, Ordering::AcqRel);
            if self.reclaiming.load(Ordering::Acquire) {
                let (mu, cv) = pending_ple_reclamations_state();
                let mut count = mu.lock().unwrap_or_else(|e| e.into_inner());
                *count = count.saturating_sub(1);
                PINNED_PLE_RECLAMATION_EPOCH.fetch_add(1, Ordering::AcqRel);
                PINNED_PLE_RESIDENCY_EPOCH.fetch_add(1, Ordering::AcqRel);
                cv.notify_all();
            } else {
                PINNED_PLE_RECLAMATION_EPOCH.fetch_add(1, Ordering::AcqRel);
                PINNED_PLE_RESIDENCY_EPOCH.fetch_add(1, Ordering::AcqRel);
                if let Some((mu, cv)) = PENDING_PLE_RECLAMATIONS.get() {
                    let _count = mu.lock().unwrap_or_else(|e| e.into_inner());
                    cv.notify_all();
                }
            }
            if prev <= self.bytes {
                notify_idle_pressure_watcher();
            }
        }
    }
}

/// Reserve `bytes` of host-pinned PLE memory up front in
/// [`PINNED_PLE_TOTAL_BYTES`] and (on unified memory)
/// [`crate::cache_limit::CacheLimitCoordinator`], before allocating or reading
/// the table.
#[inline]
pub(crate) fn reserve_pinned_ple(bytes: u64) -> PinnedPleReservation {
    PinnedPleReservation::new(bytes)
}

#[cfg(any(test, feature = "test-hooks"))]
type TestBarrier = (Arc<(Mutex<bool>, Condvar)>, Arc<(Mutex<bool>, Condvar)>);

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static PLE_PIN_LOAD_BARRIER: std::cell::RefCell<Option<TestBarrier>> =
        const { std::cell::RefCell::new(None) };
}

/// RAII guard restoring the thread-local PLE pin load barrier on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct PlePinLoadBarrierGuard(Option<TestBarrier>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for PlePinLoadBarrierGuard {
    fn drop(&mut self) {
        PLE_PIN_LOAD_BARRIER.with(|cell| {
            *cell.borrow_mut() = self.0.take();
        });
    }
}

/// Temporarily install a deterministic barrier inside
/// [`PinnedPleTable::load_from_file_with_reservation`] on the current thread.
/// Right before allocating the table buffer and reading chunks, it sets
/// `entered` to `true` (notifying its condvar) and blocks until `release`
/// becomes `true`.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_ple_pin_load_barrier(
    entered: Arc<(Mutex<bool>, Condvar)>,
    release: Arc<(Mutex<bool>, Condvar)>,
) -> PlePinLoadBarrierGuard {
    let prev = PLE_PIN_LOAD_BARRIER.with(|cell| cell.borrow_mut().replace((entered, release)));
    PlePinLoadBarrierGuard(prev)
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static PLE_RELEASE_DROP_BARRIERS: std::cell::RefCell<VecDeque<TestBarrier>> =
        const { std::cell::RefCell::new(VecDeque::new()) };
}

/// RAII guard restoring the thread-local critical-pressure PLE release barriers on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct PleReleaseDropBarrierGuard(VecDeque<TestBarrier>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for PleReleaseDropBarrierGuard {
    fn drop(&mut self) {
        PLE_RELEASE_DROP_BARRIERS.with(|cell| {
            *cell.borrow_mut() = std::mem::take(&mut self.0);
        });
    }
}

/// Temporarily install a deterministic one-shot barrier inside
/// [`release_pinned_ple_if_critical`] on the current thread. When a
/// critical-pressure pass takes at least two releasable slots, right after the
/// first taken slot finishes dropping (and before dropping the second), it sets
/// `entered` to `true` (notifying its condvar) and blocks until `release`
/// becomes `true`.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_ple_release_drop_barrier(
    entered: Arc<(Mutex<bool>, Condvar)>,
    release: Arc<(Mutex<bool>, Condvar)>,
) -> PleReleaseDropBarrierGuard {
    scoped_ple_release_drop_barriers([(entered, release)])
}

/// Temporarily install a sequence of deterministic barriers inside
/// [`release_pinned_ple_if_critical`] on the current thread. After each
/// intermediate slot finishes dropping (`idx + 1 < total_taken`), pops the next
/// `(entered, release)` barrier if available, sets `entered` to `true`
/// (notifying its condvar), and blocks until `release` becomes `true` before
/// dropping the following slot.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_ple_release_drop_barriers<I>(barriers: I) -> PleReleaseDropBarrierGuard
where
    I: IntoIterator<Item = (Arc<(Mutex<bool>, Condvar)>, Arc<(Mutex<bool>, Condvar)>)>,
{
    let queue: VecDeque<TestBarrier> = barriers.into_iter().collect();
    let prev = PLE_RELEASE_DROP_BARRIERS.with(|cell| cell.replace(queue));
    PleReleaseDropBarrierGuard(prev)
}

#[cfg(any(test, feature = "test-hooks"))]
fn maybe_pause_between_release_drops(idx: usize, total_taken: usize) {
    if idx + 1 < total_taken {
        let barrier = PLE_RELEASE_DROP_BARRIERS.with(|cell| cell.borrow_mut().pop_front());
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
}

#[cfg(not(any(test, feature = "test-hooks")))]
#[inline]
fn maybe_pause_between_release_drops(_idx: usize, _total_taken: usize) {}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static PLE_RELEASE_PRE_TAKE_BARRIER: std::cell::RefCell<Option<TestBarrier>> =
        const { std::cell::RefCell::new(None) };
}

/// RAII guard restoring the thread-local pre-take critical-pressure PLE release
/// barrier on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct PleReleasePreTakeBarrierGuard(Option<TestBarrier>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for PleReleasePreTakeBarrierGuard {
    fn drop(&mut self) {
        PLE_RELEASE_PRE_TAKE_BARRIER.with(|cell| {
            *cell.borrow_mut() = self.0.take();
        });
    }
}

/// Temporarily install a deterministic one-shot barrier inside
/// [`release_pinned_ple_if_critical`] on the current thread. Right after
/// draining non-empty `PINNED_PLE_SLOTS` and BEFORE Phase 1's first
/// `take_if_releasable()`, it sets `entered` to `true` (notifying its condvar)
/// and blocks until `release` becomes `true`.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_ple_release_pre_take_barrier(
    entered: Arc<(Mutex<bool>, Condvar)>,
    release: Arc<(Mutex<bool>, Condvar)>,
) -> PleReleasePreTakeBarrierGuard {
    let prev =
        PLE_RELEASE_PRE_TAKE_BARRIER.with(|cell| cell.borrow_mut().replace((entered, release)));
    PleReleasePreTakeBarrierGuard(prev)
}

#[cfg(any(test, feature = "test-hooks"))]
fn maybe_pause_before_release_take() {
    let barrier = PLE_RELEASE_PRE_TAKE_BARRIER.with(|cell| cell.borrow_mut().take());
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

#[cfg(not(any(test, feature = "test-hooks")))]
#[inline]
fn maybe_pause_before_release_take() {}

#[cfg(any(test, feature = "test-hooks"))]
type TestPressureOverride = Option<Option<crate::engine::governor::host::Pressure>>;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_PRESSURE_OVERRIDE: std::cell::Cell<TestPressureOverride> =
        const { std::cell::Cell::new(None) };
}

/// RAII guard restoring the thread-local host pressure override on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct TestPressureGuard(TestPressureOverride);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for TestPressureGuard {
    fn drop(&mut self) {
        TEST_PRESSURE_OVERRIDE.with(|cell| cell.set(self.0));
    }
}

/// Temporarily override the host memory pressure returned to
/// `maybe_release_pinned_ple_on_critical_pressure` and
/// `PinnedPleSlot::arm_pressure_release` on the current thread.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_test_pressure(
    pressure: Option<crate::engine::governor::host::Pressure>,
) -> TestPressureGuard {
    let prev = TEST_PRESSURE_OVERRIDE.with(|cell| cell.replace(Some(pressure)));
    TestPressureGuard(prev)
}

#[cfg(not(any(test, feature = "test-hooks")))]
#[inline]
fn query_host_pressure() -> Option<crate::engine::governor::host::Pressure> {
    crate::engine::governor::host::query_pressure()
}

#[cfg(any(test, feature = "test-hooks"))]
#[inline]
fn query_host_pressure() -> Option<crate::engine::governor::host::Pressure> {
    TEST_PRESSURE_OVERRIDE.with(|cell| match cell.get() {
        Some(override_val) => override_val,
        None => crate::engine::governor::host::query_pressure(),
    })
}

/// Auto-size [`PleRowCache`] payload (MiB) from host physical memory:
/// - `>= 64 GiB`: 512 MiB
/// - `>= 32 GiB`: 256 MiB
/// - `>= 24 GiB`: 16 MiB
/// - `< 24 GiB` (`<= 16 GiB`): 0 MiB (disabled)
#[inline]
pub const fn ple_cache_mb_for_physical_bytes(phys_bytes: u64) -> usize {
    const GIB: u64 = 1u64 << 30;
    if phys_bytes >= 64 * GIB {
        PLE_ROW_CACHE_LARGE_HOST_MB
    } else if phys_bytes >= 32 * GIB {
        PLE_ROW_CACHE_DEFAULT_MB
    } else if phys_bytes >= 24 * GIB {
        16
    } else {
        0
    }
}

/// Parse an optional `MLX_QWEN4_PLE_PIN` value:
/// - `"1" | "true" | "yes" | "on"` (ASCII case-insensitive) -> `Some(true)`
/// - `"0" | "false" | "no" | "off"` (ASCII case-insensitive) -> `Some(false)`
/// - `None` / empty / `"auto"` / unrecognized -> `None` (automatic policy)
#[inline]
pub fn parse_ple_pin_env(value: Option<&str>) -> Option<bool> {
    let raw = value?.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
        return None;
    }
    if raw == "1"
        || raw.eq_ignore_ascii_case("true")
        || raw.eq_ignore_ascii_case("yes")
        || raw.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else if raw == "0"
        || raw.eq_ignore_ascii_case("false")
        || raw.eq_ignore_ascii_case("no")
        || raw.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

#[cfg(any(test, feature = "test-hooks"))]
type PlePinOverride = Option<Option<bool>>;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static PLE_PIN_OVERRIDE: std::cell::Cell<PlePinOverride> =
        const { std::cell::Cell::new(None) };
}

/// RAII guard restoring the thread-local `MLX_QWEN4_PLE_PIN` override on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct PlePinOverrideGuard(PlePinOverride);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for PlePinOverrideGuard {
    fn drop(&mut self) {
        PLE_PIN_OVERRIDE.with(|cell| cell.set(self.0));
    }
}

/// Temporarily override `MLX_QWEN4_PLE_PIN` on the current thread for tests
/// without mutating process environment variables (`None` forces `auto`,
/// `Some(false)` simulates `0`, `Some(true)` simulates `1`).
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_ple_pin_override(override_val: Option<bool>) -> PlePinOverrideGuard {
    let prev = PLE_PIN_OVERRIDE.with(|cell| cell.replace(Some(override_val)));
    PlePinOverrideGuard(prev)
}

/// Resolve explicit host-RAM PLE pin override from `MLX_QWEN4_PLE_PIN`.
pub fn ple_pin_env_override() -> Option<bool> {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(override_val) = PLE_PIN_OVERRIDE.with(std::cell::Cell::get) {
        return override_val;
    }
    let val = std::env::var("MLX_QWEN4_PLE_PIN").ok();
    parse_ple_pin_env(val.as_deref())
}

/// Decide whether to host-pin a raw quantized GGUF PLE table of `ple_bytes`:
/// - `ple_bytes == 0`: always `false`.
/// - `None` (default `auto`) or `Some(false)` (`MLX_QWEN4_PLE_PIN=0`):
///   always `false` — stream through `PlePool` + bounded `PleRowCache`
///   regardless of host RAM (matching Splash's `--ple-memory auto`).
/// - `Some(true)` (`MLX_QWEN4_PLE_PIN=1`): explicit opt-in full-table pin
///   (matching Splash's `--ple-memory off`), refusing only if
///   `ple_bytes > phys_bytes` to prevent a guaranteed OOM panic.
#[inline]
pub const fn should_pin_ple(
    env_override: Option<bool>,
    phys_bytes: u64,
    _free_headroom_bytes: u64,
    ple_bytes: u64,
) -> bool {
    if ple_bytes == 0 {
        return false;
    }
    match env_override {
        Some(true) => ple_bytes <= phys_bytes,
        None | Some(false) => false,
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
    /// Non-zero bitmask (`sets.len() - 1`) when `sets.len()` is a power of 2.
    set_mask: usize,
    /// Target set count for lazy allocation (`ensure_allocated`).
    target_sets: usize,
    /// Row width in BF16 `u16` elements (`payload.len() == sets.len() * 8 * row_width`).
    row_width: usize,
    /// Flat contiguous BF16 row slab (`sets.len() * 8 * row_width` `u16` elements).
    payload: Vec<u16>,
}

impl CacheShard {
    fn new(sets_per_shard: usize, row_width: usize) -> Self {
        let mut sets = Vec::with_capacity(sets_per_shard);
        for _ in 0..sets_per_shard {
            sets.push(CacheSet::new());
        }
        let set_mask = if sets_per_shard.is_power_of_two() {
            sets_per_shard - 1
        } else {
            0
        };
        let payload = vec![0u16; sets_per_shard * PLE_ROW_CACHE_WAYS * row_width];
        Self {
            sets,
            set_mask,
            target_sets: sets_per_shard,
            row_width,
            payload,
        }
    }

    fn new_unallocated(target_sets: usize, row_width: usize) -> Self {
        Self {
            sets: Vec::new(),
            set_mask: 0,
            target_sets,
            row_width,
            payload: Vec::new(),
        }
    }

    fn clear(&mut self) {
        for set in &mut self.sets {
            set.keys = [(0, 0); PLE_ROW_CACHE_WAYS];
            set.ref_bits.store(0, Ordering::Relaxed);
            set.hand = 0;
        }
    }

    fn reconfigure(&mut self, new_sets: usize, new_width: usize) {
        self.target_sets = new_sets;
        self.row_width = new_width;
        if !self.sets.is_empty() {
            *self = Self::new(new_sets, new_width);
        }
    }

    fn resident_bytes(&self) -> usize {
        self.payload
            .capacity()
            .saturating_mul(std::mem::size_of::<u16>())
            .saturating_add(
                self.sets
                    .capacity()
                    .saturating_mul(std::mem::size_of::<CacheSet>()),
            )
    }

    fn release_counted(&mut self) -> (usize, u64, u64) {
        let bytes = self.resident_bytes();
        let mut occupied_rows = 0u64;
        for set in &self.sets {
            for &(tid, _) in &set.keys {
                if tid != 0 {
                    occupied_rows += 1;
                }
            }
        }
        let evicted_bytes = occupied_rows
            .saturating_mul(self.row_width.saturating_mul(std::mem::size_of::<u16>()) as u64);
        self.sets = Vec::new();
        self.set_mask = 0;
        self.payload = Vec::new();
        (bytes, occupied_rows, evicted_bytes)
    }

    fn ensure_allocated(&mut self) {
        if self.sets.is_empty() && self.target_sets > 0 {
            *self = Self::new(self.target_sets, self.row_width);
        }
    }
}

/// 64-shard, 8-way set-associative CLOCK slab cache for decoded BF16 PLE rows
/// (widths `1..=PLE_ROW_CACHE_MAX_WIDTH`, including `width = 128` for
/// Qwen4-Plus/Flash and `width = 160` for Flash-Next), keyed by `(table_id, row_id)`.
pub struct PleRowCache {
    shards: Vec<RwLock<CacheShard>>,
    /// Configured payload byte budget (`0` for `disabled()` or fixed-set
    /// `with_sets_per_shard`).
    budget_bytes: usize,
    /// Current 8-way sets per shard (`0` when disabled).
    sets_per_shard: AtomicUsize,
    /// Active row width in BF16 `u16` elements (defaults to
    /// [`PLE_ROW_CACHE_WIDTH`], reconfigured automatically on first registration
    /// if a table of another supported width registers).
    row_width: AtomicUsize,
    /// Registered table identities mapping `TableIdentity -> table_id` (`1..=N`).
    tables: RwLock<Vec<TableIdentity>>,
    /// Total occupied-way CLOCK replacements and pressure-evicted rows.
    evictions: AtomicU64,
    /// Total decoded BF16 payload bytes evicted across CLOCK replacements and `evict_to`.
    evicted_bytes: AtomicU64,
    /// Optional shared `Store::lookup` telemetry sink for `residencyInfo()`.
    lookup_stats: Option<Arc<super::LookupStats>>,
}

impl PleRowCache {
    /// True when `width` can be served by [`PleRowCache`].
    #[inline]
    pub const fn supports_width(width: usize) -> bool {
        width > 0 && width <= PLE_ROW_CACHE_MAX_WIDTH
    }

    #[inline]
    fn sets_for_budget(budget_bytes: usize, row_width: usize) -> usize {
        let row_bytes = row_width.saturating_mul(std::mem::size_of::<u16>()).max(1);
        let total_rows = budget_bytes / row_bytes;
        (total_rows / (PLE_ROW_CACHE_SHARDS * PLE_ROW_CACHE_WAYS)).max(1)
    }

    /// Create a [`PleRowCache`] with up to `cache_mb` MiB of BF16 row payload
    /// (`0` disables the cache with zero slab allocation). Shards allocate
    /// lazily on first insert so unused pools or width reconfigurations
    /// (e.g. Flash-Next `width = 160`) incur zero throwaway allocations.
    pub fn new(cache_mb: usize) -> Self {
        Self::new_with_stats(cache_mb, None)
    }

    /// Create a [`PleRowCache`] with up to `cache_mb` MiB of BF16 row payload
    /// and an optional [`super::LookupStats`] telemetry sink.
    pub fn new_with_stats(cache_mb: usize, lookup_stats: Option<Arc<super::LookupStats>>) -> Self {
        if cache_mb == 0 {
            return Self::disabled();
        }
        let budget_bytes = cache_mb.saturating_mul(1024 * 1024);
        let sets_per_shard = Self::sets_for_budget(budget_bytes, PLE_ROW_CACHE_WIDTH);
        let mut shards = Vec::with_capacity(PLE_ROW_CACHE_SHARDS);
        for _ in 0..PLE_ROW_CACHE_SHARDS {
            shards.push(RwLock::new(CacheShard::new_unallocated(
                sets_per_shard,
                PLE_ROW_CACHE_WIDTH,
            )));
        }
        Self {
            shards,
            budget_bytes,
            sets_per_shard: AtomicUsize::new(sets_per_shard),
            row_width: AtomicUsize::new(PLE_ROW_CACHE_WIDTH),
            tables: RwLock::new(Vec::new()),
            evictions: AtomicU64::new(0),
            evicted_bytes: AtomicU64::new(0),
            lookup_stats,
        }
    }

    pub fn disabled() -> Self {
        Self {
            shards: Vec::new(),
            budget_bytes: 0,
            sets_per_shard: AtomicUsize::new(0),
            row_width: AtomicUsize::new(0),
            tables: RwLock::new(Vec::new()),
            evictions: AtomicU64::new(0),
            evicted_bytes: AtomicU64::new(0),
            lookup_stats: None,
        }
    }

    /// Eagerly allocate a [`PleRowCache`] with an exact number of 8-way sets
    /// per shard (useful for deterministic CLOCK eviction unit tests).
    pub fn with_sets_per_shard(sets_per_shard: usize) -> Self {
        Self::with_sets_per_shard_and_stats(sets_per_shard, None)
    }

    /// Like [`Self::with_sets_per_shard`], forwarding evictions to `lookup_stats`.
    pub fn with_sets_per_shard_and_stats(
        sets_per_shard: usize,
        lookup_stats: Option<Arc<super::LookupStats>>,
    ) -> Self {
        if sets_per_shard == 0 {
            return Self::disabled();
        }
        let mut shards = Vec::with_capacity(PLE_ROW_CACHE_SHARDS);
        for _ in 0..PLE_ROW_CACHE_SHARDS {
            shards.push(RwLock::new(CacheShard::new(
                sets_per_shard,
                PLE_ROW_CACHE_WIDTH,
            )));
        }
        Self {
            shards,
            budget_bytes: 0,
            sets_per_shard: AtomicUsize::new(sets_per_shard),
            row_width: AtomicUsize::new(PLE_ROW_CACHE_WIDTH),
            tables: RwLock::new(Vec::new()),
            evictions: AtomicU64::new(0),
            evicted_bytes: AtomicU64::new(0),
            lookup_stats,
        }
    }

    #[inline]
    pub fn evictions(&self) -> u64 {
        self.evictions.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn evicted_bytes(&self) -> u64 {
        self.evicted_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn record_evictions(&self, rows: u64, bytes: u64) {
        if rows == 0 {
            return;
        }
        self.evictions.fetch_add(rows, Ordering::Relaxed);
        self.evicted_bytes.fetch_add(bytes, Ordering::Relaxed);
        if let Some(stats) = &self.lookup_stats {
            stats.evicted_rows.fetch_add(rows, Ordering::Relaxed);
            stats.evicted_row_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.shards.is_empty()
    }

    #[inline]
    pub fn row_width(&self) -> usize {
        self.row_width.load(Ordering::Acquire)
    }

    #[inline]
    pub fn capacity_rows(&self) -> usize {
        self.sets_per_shard
            .load(Ordering::Acquire)
            .saturating_mul(PLE_ROW_CACHE_SHARDS)
            .saturating_mul(PLE_ROW_CACHE_WAYS)
    }

    #[inline]
    fn hash_and_shard(table_id: u32, row_id: u32) -> (u64, usize) {
        let h = mix_cache_key(table_id, row_id);
        let shard_idx = (h as usize) & (PLE_ROW_CACHE_SHARDS - 1);
        (h, shard_idx)
    }

    #[inline]
    fn set_index(h: u64, num_sets: usize, set_mask: usize) -> usize {
        let upper = (h >> 6) as usize;
        if num_sets == 1 {
            0
        } else if set_mask != 0 {
            upper & set_mask
        } else {
            upper % num_sets
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[inline]
    pub fn locate_for_test(&self, table_id: u32, row_id: u32) -> (usize, usize) {
        let (h, shard_idx) = Self::hash_and_shard(table_id, row_id);
        let num_sets = self.sets_per_shard.load(Ordering::Acquire);
        let set_idx = if num_sets == 0 {
            0
        } else {
            let set_mask = if num_sets.is_power_of_two() {
                num_sets - 1
            } else {
                0
            };
            Self::set_index(h, num_sets, set_mask)
        };
        (shard_idx, set_idx)
    }

    /// Resolve or assign a non-zero `table_id` for `table`.
    ///
    /// Returns `0` when the cache is disabled, `table.width` exceeds
    /// [`PLE_ROW_CACHE_MAX_WIDTH`], or another table with a different width is
    /// already registered in this cache. When registering the first table of a
    /// different supported width (e.g. Flash-Next `width = 160`), shards are
    /// reconfigured cleanly to match `table.width` while respecting the byte
    /// budget.
    pub fn register_table(&self, table: &TableIdentity) -> u32 {
        if !self.is_enabled() || !Self::supports_width(table.width) {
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
            if let Some(first) = tables.first()
                && first.width != table.width
            {
                return 0;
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
        if let Some(first) = tables.first()
            && first.width != table.width
        {
            return 0;
        }
        if tables.is_empty() && table.width != self.row_width.load(Ordering::Acquire) {
            let new_width = table.width;
            let new_sets = if self.budget_bytes > 0 {
                Self::sets_for_budget(self.budget_bytes, new_width)
            } else {
                self.sets_per_shard.load(Ordering::Acquire)
            };
            for shard in &self.shards {
                shard
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .reconfigure(new_sets, new_width);
            }
            self.sets_per_shard.store(new_sets, Ordering::Release);
            self.row_width.store(new_width, Ordering::Release);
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

    /// Look up `(table_id, row_id)` under a shared shard read lock, copying
    /// `row_width` BF16 elements directly into `dst` and setting its CLOCK
    /// reference bit atomically on hit.
    #[inline]
    pub fn get(&self, table_id: u32, row_id: usize, dst: &mut [u16]) -> bool {
        if table_id == 0 || !self.is_enabled() {
            return false;
        }
        let Ok(row_u32) = u32::try_from(row_id) else {
            return false;
        };
        let (h, shard_idx) = Self::hash_and_shard(table_id, row_u32);
        let shard = self.shards[shard_idx]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if shard.sets.is_empty() || dst.len() != shard.row_width {
            return false;
        }
        let set_idx = Self::set_index(h, shard.sets.len(), shard.set_mask);
        let set = &shard.sets[set_idx];
        let target = (table_id, row_u32);
        for w in 0..PLE_ROW_CACHE_WAYS {
            if set.keys[w] == target {
                let bit = 1u8 << w;
                if (set.ref_bits.load(Ordering::Relaxed) & bit) == 0 {
                    set.ref_bits.fetch_or(bit, Ordering::Relaxed);
                }
                let slot_start = (set_idx * PLE_ROW_CACHE_WAYS + w) * shard.row_width;
                dst.copy_from_slice(&shard.payload[slot_start..slot_start + shard.row_width]);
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
        let (h, shard_idx) = Self::hash_and_shard(table_id, row_u32);
        let shard = self.shards[shard_idx]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if shard.sets.is_empty() {
            return false;
        }
        let set_idx = Self::set_index(h, shard.sets.len(), shard.set_mask);
        let set = &shard.sets[set_idx];
        let target = (table_id, row_u32);
        set.keys.contains(&target)
    }

    /// Insert one decoded BF16 row into its shard/set using 8-way CLOCK eviction,
    /// returning the evicted row's decoded BF16 byte size if an occupied way was
    /// replaced (`0` on update-in-place, empty-way fill, or disabled/invalid input).
    #[inline]
    pub(super) fn insert_raw(&self, table_id: u32, row_id: usize, src: &[u16]) -> u64 {
        if table_id == 0 || !self.is_enabled() {
            return 0;
        }
        let Ok(row_u32) = u32::try_from(row_id) else {
            return 0;
        };
        let (h, shard_idx) = Self::hash_and_shard(table_id, row_u32);
        let mut shard = self.shards[shard_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if src.len() != shard.row_width {
            return 0;
        }
        shard.ensure_allocated();
        if shard.sets.is_empty() {
            return 0;
        }
        let width = shard.row_width;
        let set_idx = Self::set_index(h, shard.sets.len(), shard.set_mask);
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
                    let slot_start = (base + w) * width;
                    shard.payload[slot_start..slot_start + width].copy_from_slice(src);
                    return 0;
                }
                if k.0 == 0 && first_empty.is_none() {
                    first_empty = Some(w);
                }
            }
        }
        let (victim, evicted_bytes) = if let Some(empty_w) = first_empty {
            let set = &mut shard.sets[set_idx];
            set.keys[empty_w] = target;
            let cur = set.ref_bits.load(Ordering::Relaxed);
            set.ref_bits
                .store(cur & !(1u8 << empty_w), Ordering::Relaxed);
            (empty_w, 0u64)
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
            (
                chosen,
                width.saturating_mul(std::mem::size_of::<u16>()) as u64,
            )
        };
        let slot_start = (base + victim) * width;
        shard.payload[slot_start..slot_start + width].copy_from_slice(src);
        evicted_bytes
    }

    /// Insert one decoded BF16 row into its shard/set using 8-way CLOCK eviction.
    #[inline]
    pub fn insert(&self, table_id: u32, row_id: usize, src: &[u16]) {
        let evicted_bytes = self.insert_raw(table_id, row_id, src);
        if evicted_bytes > 0 {
            self.record_evictions(1, evicted_bytes);
        }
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
            let mut evicted_rows = 0u64;
            let mut evicted_bytes = 0u64;
            for shard in &self.shards {
                let (drop_bytes, rows, bytes) = shard
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .release_counted();
                freed = freed.saturating_add(drop_bytes);
                evicted_rows = evicted_rows.saturating_add(rows);
                evicted_bytes = evicted_bytes.saturating_add(bytes);
            }
            self.record_evictions(evicted_rows, evicted_bytes);
            return freed;
        }
        let mut current = self.resident_bytes();
        let mut freed = 0usize;
        let mut evicted_rows = 0u64;
        let mut evicted_bytes = 0u64;
        if current <= target_bytes {
            return 0;
        }
        for shard in &self.shards {
            if current <= target_bytes {
                break;
            }
            let (drop_bytes, rows, bytes) = shard
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .release_counted();
            current = current.saturating_sub(drop_bytes);
            freed = freed.saturating_add(drop_bytes);
            evicted_rows = evicted_rows.saturating_add(rows);
            evicted_bytes = evicted_bytes.saturating_add(bytes);
        }
        self.record_evictions(evicted_rows, evicted_bytes);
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

#[cfg(target_os = "macos")]
struct AlignedScratch {
    ptr: *mut u8,
    len: usize,
    layout: std::alloc::Layout,
}

#[cfg(target_os = "macos")]
impl AlignedScratch {
    fn new(len: usize, align: usize) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "AlignedScratch length must be non-zero",
            ));
        }
        let layout = std::alloc::Layout::from_size_align(len, align)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        // SAFETY: `len > 0` and `align` is a power of two (16 KiB). Zero-init
        // guarantees every byte is initialized before exposing `&mut [u8]`.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("failed to allocate {len}-byte aligned PLE staging buffer"),
            ));
        }
        Ok(Self { ptr, len, layout })
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` owns `self.len` uniquely for `&mut self` and was
        // zero-initialized via `alloc_zeroed` in `AlignedScratch::new`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

#[cfg(target_os = "macos")]
impl Drop for AlignedScratch {
    fn drop(&mut self) {
        // SAFETY: Allocated in `AlignedScratch::new` with `self.layout`.
        unsafe {
            std::alloc::dealloc(self.ptr, self.layout);
        }
    }
}

/// Host-RAM pinned raw quantized GGUF PLE table (`Q8_0` or `IQ4_NL`).
///
/// Holds the contiguous raw quantized bytes in plain pageable host RAM (`Box<[u8]>`,
/// freed cleanly on `Drop`) so row lookups perform zero syscalls, zero `mmap`
/// faults, and direct O(1) slice -> NEON BF16 decoding.
pub struct PinnedPleTable {
    pub path: PathBuf,
    pub table_offset: u64,
    pub format: InlinePleFormat,
    pub width: usize,
    pub row_bytes: usize,
    pub total_rows: usize,
    data: Box<[u8]>,
    // Declared after `data` so `Box<[u8]>` is freed before the process-wide
    // reservation counter is decremented and the host pool guard unregisters on `Drop`.
    reservation: PinnedPleReservation,
}

impl PinnedPleTable {
    fn validate_geometry(
        table_offset: u64,
        format: InlinePleFormat,
        width: usize,
        row_bytes: usize,
        total_rows: usize,
    ) -> io::Result<(usize, u64)> {
        if width == 0
            || !width.is_multiple_of(32)
            || row_bytes != (width / 32) * format.block_bytes()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "invalid PinnedPleTable geometry: width={width}, row_bytes={row_bytes}, format={format:?}"
                ),
            ));
        }
        let total_bytes = total_rows.checked_mul(row_bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "PinnedPleTable byte overflow")
        })?;
        let end_off = table_offset
            .checked_add(total_bytes as u64)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "PinnedPleTable offset overflow",
                )
            })?;
        Ok((total_bytes, end_off))
    }

    /// Sequentially load an entire quantized GGUF PLE table into contiguous
    /// host RAM in `8 MiB` chunks.
    ///
    /// On macOS, opens a temporary same-inode descriptor with `F_NOCACHE = 1`
    /// and `F_RDAHEAD = 0` and issues 16 KiB-aligned reads (falling back to
    /// `file` if unavailable) so reading 5–15 GiB does not evict the OS page
    /// cache with a duplicate copy of the file.
    pub fn load_from_file(
        file: &File,
        path: PathBuf,
        table_offset: u64,
        format: InlinePleFormat,
        width: usize,
        row_bytes: usize,
        total_rows: usize,
    ) -> io::Result<Self> {
        let (total_bytes, _) =
            Self::validate_geometry(table_offset, format, width, row_bytes, total_rows)?;
        let reservation = PinnedPleReservation::new(total_bytes as u64);
        Self::load_from_file_with_reservation(
            file,
            path,
            table_offset,
            format,
            width,
            row_bytes,
            total_rows,
            reservation,
        )
    }

    /// Like [`Self::load_from_file`], adopting a pre-registered
    /// [`PinnedPleReservation`] so callers can publish the reservation under
    /// `pool_growth_lock()` and run the multi-GiB allocation and chunk reads
    /// after releasing `pool_growth_lock()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_from_file_with_reservation(
        file: &File,
        path: PathBuf,
        table_offset: u64,
        format: InlinePleFormat,
        width: usize,
        row_bytes: usize,
        total_rows: usize,
        mut reservation: PinnedPleReservation,
    ) -> io::Result<Self> {
        let (total_bytes, end_off) =
            Self::validate_geometry(table_offset, format, width, row_bytes, total_rows)?;
        if reservation.bytes() != total_bytes as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "PinnedPleTable reservation ({} B) does not match table size ({total_bytes} B)",
                    reservation.bytes()
                ),
            ));
        }

        #[cfg(any(test, feature = "test-hooks"))]
        {
            let barrier = PLE_PIN_LOAD_BARRIER.with(|cell| cell.borrow_mut().take());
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

        let mut buf: Vec<u8> = Vec::new();
        buf.try_reserve_exact(total_bytes).map_err(|e| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("PinnedPleTable allocation of {total_bytes} bytes failed: {e}"),
            )
        })?;
        buf.resize(total_bytes, 0);

        const CHUNK_BYTES: usize = 8 << 20;
        if total_bytes > 0 {
            #[cfg(target_os = "macos")]
            let nocache: Option<(File, u64)> = File::open(&path).ok().and_then(|f| {
                use std::os::unix::fs::MetadataExt;
                use std::os::unix::io::AsRawFd;
                let (m_orig, m_new) = (file.metadata().ok()?, f.metadata().ok()?);
                if m_orig.dev() != m_new.dev() || m_orig.ino() != m_new.ino() {
                    return None;
                }
                // SAFETY: `f` is a valid open file descriptor; `F_NOCACHE` and
                // `F_RDAHEAD` only control OS page-cache caching policy.
                unsafe {
                    let _ = libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1);
                    let _ = libc::fcntl(f.as_raw_fd(), libc::F_RDAHEAD, 0);
                }
                Some((f, m_new.len()))
            });

            #[cfg(target_os = "macos")]
            if let Some((nocache_file, file_len)) = nocache {
                if end_off > file_len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "PinnedPleTable range [{table_offset}..{end_off}) exceeds file len {file_len}"
                        ),
                    ));
                }
                const PAGE_ALIGN: u64 = 16 << 10;
                let mut scratch = AlignedScratch::new(
                    CHUNK_BYTES + 2 * (PAGE_ALIGN as usize),
                    PAGE_ALIGN as usize,
                )?;
                let scratch_buf = scratch.as_mut_slice();
                let mut pos = 0usize;
                while pos < total_bytes {
                    let end = (pos + CHUNK_BYTES).min(total_bytes);
                    let req_start = table_offset + pos as u64;
                    let req_end = table_offset + end as u64;
                    let aligned_start = req_start & !(PAGE_ALIGN - 1);
                    let aligned_end = req_end
                        .checked_next_multiple_of(PAGE_ALIGN)
                        .unwrap_or(file_len)
                        .min(file_len);
                    let read_len = (aligned_end - aligned_start) as usize;
                    nocache_file.read_exact_at(&mut scratch_buf[..read_len], aligned_start)?;
                    let head = (req_start - aligned_start) as usize;
                    buf[pos..end].copy_from_slice(&scratch_buf[head..head + (end - pos)]);
                    pos = end;
                }
            } else {
                let mut pos = 0usize;
                while pos < total_bytes {
                    let end = (pos + CHUNK_BYTES).min(total_bytes);
                    file.read_exact_at(&mut buf[pos..end], table_offset + pos as u64)?;
                    pos = end;
                }
            }

            #[cfg(not(target_os = "macos"))]
            {
                let _ = end_off;
                let mut pos = 0usize;
                while pos < total_bytes {
                    let end = (pos + CHUNK_BYTES).min(total_bytes);
                    file.read_exact_at(&mut buf[pos..end], table_offset + pos as u64)?;
                    pos = end;
                }
            }
        }

        reservation.mark_resident();
        Ok(Self {
            path,
            table_offset,
            format,
            width,
            row_bytes,
            total_rows,
            data: buf.into_boxed_slice(),
            reservation,
        })
    }

    #[inline]
    pub(crate) fn mark_reclaiming(&self) {
        self.reservation.mark_reclaiming();
    }

    #[inline]
    pub fn matches(&self, table: &TableIdentity) -> bool {
        self.table_offset == table.table_offset
            && self.format == table.format
            && self.width == table.width
            && self.row_bytes == table.row_bytes
            && self.path == table.path
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// Bounds-checked O(1) zero-syscall decode of one quantized row into `dst`.
    #[inline]
    pub fn decode_row_into(&self, row_id: usize, dst: &mut [u16]) -> io::Result<()> {
        if row_id >= self.total_rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "pinned PLE row {row_id} out of bounds (total {})",
                    self.total_rows
                ),
            ));
        }
        if dst.len() != self.width {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "pinned PLE destination length {} does not match width {}",
                    dst.len(),
                    self.width
                ),
            ));
        }
        let start = row_id * self.row_bytes;
        let raw = &self.data[start..start + self.row_bytes];
        self.format.decode_row(raw, dst);
        Ok(())
    }

    /// Decode an arbitrary slice of row IDs synchronously on the calling thread
    /// with zero syscalls and zero locks.
    pub fn decode_rows_sync(&self, ids: &[usize]) -> io::Result<Vec<u16>> {
        let total_elems = ids
            .len()
            .checked_mul(self.width)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "PLE decode overflow"))?;
        let mut out = vec![0u16; total_elems];
        if ids.len() <= PINNED_PLE_SYNC_MAX_ROWS {
            for (slot, &row_id) in ids.iter().enumerate() {
                let dst = &mut out[slot * self.width..(slot + 1) * self.width];
                self.decode_row_into(row_id, dst)?;
            }
            return Ok(out);
        }

        // Larger sync batches deduplicate repeated n-gram rows so each unique
        // row decodes once before scattering duplicates.
        let mut order: Vec<(usize, usize)> = ids
            .iter()
            .enumerate()
            .map(|(slot, &row_id)| (row_id, slot))
            .collect();
        order.sort_unstable();
        let mut prev: Option<(usize, usize)> = None;
        for (row_id, slot) in order {
            if let Some((prev_row, canonical_slot)) = prev
                && prev_row == row_id
            {
                let src_start = canonical_slot * self.width;
                let dst_start = slot * self.width;
                out.copy_within(src_start..src_start + self.width, dst_start);
                continue;
            }
            let dst = &mut out[slot * self.width..(slot + 1) * self.width];
            self.decode_row_into(row_id, dst)?;
            prev = Some((row_id, slot));
        }
        Ok(out)
    }
}

struct PendingReleaseGuard<'a> {
    slot: &'a PinnedPleSlot,
}

impl Drop for PendingReleaseGuard<'_> {
    fn drop(&mut self) {
        let (mu, cv) = &self.slot.releasing;
        let mut count = mu.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            cv.notify_all();
        }
    }
}

/// Shared slot holding an optional host-RAM [`PinnedPleTable`].
///
/// Unpinned lookups pay a single `AtomicBool::load(Acquire)` fast path (~1 ns)
/// without touching the `RwLock`. Auto-pinned (`releasable == true`) slots
/// register a `Weak<PinnedPleSlot>` in the process-global registry once armed
/// via [`PinnedPleSlot::arm_pressure_release`] (or immediately via
/// [`PinnedPleSlot::install`]) so critical host memory pressure can drop
/// multi-GiB anonymous buffers without `&mut Store` while any in-flight readers
/// holding cloned `Arc<PinnedPleTable>` references finish cleanly.
pub struct PinnedPleSlot {
    is_pinned: AtomicBool,
    releasable: AtomicBool,
    bytes: AtomicUsize,
    table: RwLock<Option<Arc<PinnedPleTable>>>,
    /// Tracks active synchronous `clear()` / `clear_if_releasable()` drops so
    /// [`Self::wait_for_pending_release`] can block until any in-flight
    /// `drop(PinnedPleTable)` finishes unregistering from
    /// `CacheLimitCoordinator` without holding `self.table.write()` across
    /// buffer deallocation. Lock order: `self.table` -> `self.releasing.0`.
    releasing: (Mutex<usize>, Condvar),
}

impl PinnedPleSlot {
    pub fn new_empty() -> Arc<Self> {
        Arc::new(Self {
            is_pinned: AtomicBool::new(false),
            releasable: AtomicBool::new(false),
            bytes: AtomicUsize::new(0),
            table: RwLock::new(None),
            releasing: (Mutex::new(0), Condvar::new()),
        })
    }

    #[inline]
    pub fn is_pinned(&self) -> bool {
        self.is_pinned.load(Ordering::Acquire)
    }

    fn begin_pending_release(&self) -> PendingReleaseGuard<'_> {
        let mut count = self.releasing.0.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
        PendingReleaseGuard { slot: self }
    }

    /// Block until any in-flight `clear()` / `clear_if_releasable()` on this
    /// slot has finished dropping its `Arc<PinnedPleTable>` (unregistering its
    /// `CacheLimitCoordinator` reservation) and bumping
    /// `PINNED_PLE_RESIDENCY_EPOCH`.
    pub fn wait_for_pending_release(&self) {
        let (mu, cv) = &self.releasing;
        let mut count = mu.lock().unwrap_or_else(|e| e.into_inner());
        while *count > 0 {
            count = cv.wait(count).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Install `table` into this slot WITHOUT registering it in
    /// `PINNED_PLE_SLOTS` or starting the idle critical-pressure watcher.
    ///
    /// Callers that must complete post-pin memory planning before permitting
    /// asynchronous critical-pressure release (such as `Qwen4ExpModel::load`)
    /// call this first and then [`Self::arm_pressure_release`] once the load
    /// plan commits.
    pub fn install_unarmed(self: &Arc<Self>, table: Arc<PinnedPleTable>, releasable: bool) {
        let table_bytes = table.bytes();
        let (prev, release_guard) = {
            let mut guard = self.table.write().unwrap_or_else(|e| e.into_inner());
            let prev = guard.replace(table);
            if let Some(ref old) = prev {
                old.mark_reclaiming();
            }
            let release_guard = prev.is_some().then(|| self.begin_pending_release());
            self.releasable.store(releasable, Ordering::Release);
            self.bytes.store(table_bytes, Ordering::Release);
            self.is_pinned.store(true, Ordering::Release);
            (prev, release_guard)
        };
        drop(prev);
        drop(release_guard);
    }

    pub fn install(self: &Arc<Self>, table: Arc<PinnedPleTable>, releasable: bool) {
        self.install_unarmed(table, releasable);
        if releasable {
            register_releasable_pinned_ple_slot(self);
        }
    }

    /// Register this releasable slot in `PINNED_PLE_SLOTS`, run one immediate
    /// unthrottled critical-pressure check (so an already-critical host
    /// releases immediately right after load), and ensure the idle pressure
    /// watcher is running if the slot remains pinned.
    pub fn arm_pressure_release(self: &Arc<Self>) -> bool {
        if !self.is_releasable() || ple_pin_env_override() == Some(true) {
            return false;
        }
        register_releasable_pinned_ple_slot_only(self);
        let _ = check_pinned_ple_critical_pressure_now();
        if self.is_releasable() {
            ensure_idle_pressure_watcher();
        }
        true
    }

    #[inline]
    pub fn get(&self) -> Option<Arc<PinnedPleTable>> {
        if !self.is_pinned.load(Ordering::Acquire) {
            return None;
        }
        self.table
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(Arc::clone)
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        if !self.is_pinned.load(Ordering::Acquire) {
            return 0;
        }
        self.bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_releasable(&self) -> bool {
        self.is_pinned.load(Ordering::Acquire) && self.releasable.load(Ordering::Acquire)
    }

    pub fn clear(&self) -> Option<usize> {
        if !self.is_pinned.load(Ordering::Acquire) {
            self.wait_for_pending_release();
            return None;
        }
        let (prev, release_guard) = {
            let mut guard = self.table.write().unwrap_or_else(|e| e.into_inner());
            let prev = guard.take();
            if let Some(ref pinned) = prev {
                pinned.mark_reclaiming();
            }
            let release_guard = prev.is_some().then(|| self.begin_pending_release());
            self.is_pinned.store(false, Ordering::Release);
            self.bytes.store(0, Ordering::Release);
            self.releasable.store(false, Ordering::Release);
            (prev, release_guard)
        };
        let Some((pinned, release_guard)) = prev.zip(release_guard) else {
            self.wait_for_pending_release();
            return None;
        };
        Some(Self::finish_release(pinned, release_guard))
    }

    fn take_if_releasable(&self) -> Option<(Arc<PinnedPleTable>, PendingReleaseGuard<'_>)> {
        if !self.is_pinned.load(Ordering::Acquire) || !self.releasable.load(Ordering::Acquire) {
            return None;
        }
        let (prev, release_guard) = {
            let mut guard = self.table.write().unwrap_or_else(|e| e.into_inner());
            if !self.releasable.load(Ordering::Acquire) {
                return None;
            }
            let prev = guard.take();
            if let Some(ref pinned) = prev {
                pinned.mark_reclaiming();
            }
            let release_guard = prev.is_some().then(|| self.begin_pending_release());
            self.is_pinned.store(false, Ordering::Release);
            self.bytes.store(0, Ordering::Release);
            self.releasable.store(false, Ordering::Release);
            (prev, release_guard)
        };
        let pinned = prev?;
        let release_guard = release_guard?;
        Some((pinned, release_guard))
    }

    fn finish_release(
        pinned: Arc<PinnedPleTable>,
        release_guard: PendingReleaseGuard<'_>,
    ) -> usize {
        let bytes = pinned.bytes();
        // Drop `pinned` (freeing host RAM and unregistering from
        // `CacheLimitCoordinator` when this was the last `Arc`) BEFORE bumping
        // `PINNED_PLE_RESIDENCY_EPOCH` and releasing `release_guard`. If an
        // in-flight reader still holds a clone, `PENDING_PLE_RECLAMATIONS`
        // remains non-zero until that reader finishes and runs
        // `PinnedPleReservation::drop`.
        drop(pinned);
        PINNED_PLE_RESIDENCY_EPOCH.fetch_add(1, Ordering::AcqRel);
        drop(release_guard);
        bytes
    }

    pub fn clear_if_releasable(&self) -> Option<usize> {
        let (pinned, release_guard) = self.take_if_releasable()?;
        Some(Self::finish_release(pinned, release_guard))
    }
}

impl Drop for PinnedPleSlot {
    fn drop(&mut self) {
        if let Some(prev) = self
            .table
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            prev.mark_reclaiming();
            drop(prev);
        }
    }
}

fn register_releasable_pinned_ple_slot_only(slot: &Arc<PinnedPleSlot>) {
    let weak = Arc::downgrade(slot);
    let mut slots = PINNED_PLE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    slots.retain(|existing| existing.strong_count() > 0);
    if !slots.iter().any(|existing| existing.ptr_eq(&weak)) {
        slots.push(weak);
    }
}

fn register_releasable_pinned_ple_slot(slot: &Arc<PinnedPleSlot>) {
    register_releasable_pinned_ple_slot_only(slot);
    ensure_idle_pressure_watcher();
}

/// RAII guard publishing an in-progress critical-pressure reclamation pass in
/// [`PENDING_PLE_RECLAMATIONS`] from the moment non-empty [`PINNED_PLE_SLOTS`]
/// is drained until Phase 1 finishes calling `take_if_releasable()` on every
/// drained slot.
///
/// Dropping this guard right after Phase 1 hands off seamlessly to the
/// per-table pending entries recorded by Phase 1 (when Phase 1 took `N > 0`
/// tables) or decrements back to `0` and notifies waiters immediately (when
/// Phase 1 took `0` tables).
struct PendingReclamationPassGuard;

impl PendingReclamationPassGuard {
    fn enter() -> Self {
        let (mu, _) = pending_ple_reclamations_state();
        let mut count = mu.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
        Self
    }
}

impl Drop for PendingReclamationPassGuard {
    fn drop(&mut self) {
        let (mu, cv) = pending_ple_reclamations_state();
        let mut count = mu.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        cv.notify_all();
    }
}

fn release_pinned_ple_if_critical_impl(
    pressure: Option<crate::engine::governor::host::Pressure>,
) -> u64 {
    if pressure != Some(crate::engine::governor::host::Pressure::Critical) {
        return 0;
    }
    if ple_pin_env_override() == Some(true) {
        return 0;
    }
    let (live_slots, pass_guard): (Vec<Arc<PinnedPleSlot>>, PendingReclamationPassGuard) = {
        let mut slots = PINNED_PLE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        if slots.is_empty() {
            return 0;
        }
        // Publish the pass in `PENDING_PLE_RECLAMATIONS` (leaf lock) BEFORE
        // draining `PINNED_PLE_SLOTS` so no concurrent loader can observe a
        // drained registry with `pending_ple_reclamations() == 0` before
        // Phase 1 marks the first slot's table reclaiming.
        let guard = PendingReclamationPassGuard::enter();
        let live: Vec<Arc<PinnedPleSlot>> = slots.drain(..).filter_map(|w| w.upgrade()).collect();
        if live.is_empty() {
            return 0;
        }
        (live, guard)
    };
    maybe_pause_before_release_take();
    // Phase 1: pop every releasable table and mark it pending reclamation
    // BEFORE dropping the first table, so an early drop cannot advance
    // `PINNED_PLE_RECLAMATION_EPOCH` and wake a waiting loader with
    // `pending_ple_reclamations() == 0` while later slots in this same pass
    // have not yet been cleared.
    let mut taken: Vec<(Arc<PinnedPleTable>, PendingReleaseGuard<'_>)> =
        Vec::with_capacity(live_slots.len());
    for slot in &live_slots {
        if let Some(entry) = slot.take_if_releasable() {
            taken.push(entry);
        }
    }
    drop(pass_guard);
    // Phase 2: drop each taken table sequentially so every drop advances
    // `PINNED_PLE_RECLAMATION_EPOCH` and wakes waiting loaders while remaining
    // tables in `taken` keep `PENDING_PLE_RECLAMATIONS > 0`.
    let total_taken = taken.len();
    let mut released_bytes = 0u64;
    for (idx, (pinned, release_guard)) in taken.into_iter().enumerate() {
        let bytes = PinnedPleSlot::finish_release(pinned, release_guard);
        released_bytes = released_bytes.saturating_add(bytes as u64);
        maybe_pause_between_release_drops(idx, total_taken);
    }
    if released_bytes > 0 {
        tracing::warn!(
            target: "mlx_core::qwen4_exp",
            released_mib = released_bytes / (1 << 20),
            "Auto-released host-pinned GGUF PLE table under critical memory pressure; falling back to PlePool pread"
        );
    }
    released_bytes
}

/// Release every auto-pinned (`releasable == true`) [`PinnedPleTable`] in this
/// process when `pressure` is `Some(Pressure::Critical)` and `MLX_QWEN4_PLE_PIN=1`
/// did not explicitly force pinning. Returns total released bytes.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn release_pinned_ple_if_critical(
    pressure: Option<crate::engine::governor::host::Pressure>,
) -> u64 {
    release_pinned_ple_if_critical_impl(pressure)
}

/// Release every auto-pinned (`releasable == true`) [`PinnedPleTable`] in this
/// process when `pressure` is `Some(Pressure::Critical)` and `MLX_QWEN4_PLE_PIN=1`
/// did not explicitly force pinning. Returns total released bytes.
#[cfg(feature = "test-hooks")]
pub fn release_pinned_ple_if_critical(
    pressure: Option<crate::engine::governor::host::Pressure>,
) -> u64 {
    release_pinned_ple_if_critical_impl(pressure)
}

/// Unthrottled critical-pressure check used immediately after arming a newly
/// installed releasable [`PinnedPleSlot`] so an already-critical host releases
/// right after load even if another model polled within the last 500 ms.
pub(crate) fn check_pinned_ple_critical_pressure_now() -> u64 {
    if total_pinned_ple_bytes() == 0 {
        return 0;
    }
    let epoch = PRESSURE_CLOCK_EPOCH.get_or_init(Instant::now);
    let now_ms = u64::try_from(epoch.elapsed().as_millis())
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    LAST_PRESSURE_POLL_MS.store(now_ms, Ordering::Release);
    release_pinned_ple_if_critical(query_host_pressure())
}

/// Ultra-cheap throttled critical-pressure check for active turn/decode paths
/// and the background idle watcher.
///
/// Returns `0` in ~1 ns (single atomic load) when no PLE table is pinned, and
/// polls `governor::host::query_pressure()` at most once per 500 ms.
pub fn maybe_release_pinned_ple_on_critical_pressure() -> u64 {
    if total_pinned_ple_bytes() == 0 {
        return 0;
    }
    let epoch = PRESSURE_CLOCK_EPOCH.get_or_init(Instant::now);
    let now_ms = u64::try_from(epoch.elapsed().as_millis())
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let last_ms = LAST_PRESSURE_POLL_MS.load(Ordering::Acquire);
    if last_ms != 0 && now_ms.saturating_sub(last_ms) < CRITICAL_PRESSURE_POLL_INTERVAL_MS {
        return 0;
    }
    if LAST_PRESSURE_POLL_MS
        .compare_exchange(last_ms, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return 0;
    }
    release_pinned_ple_if_critical(query_host_pressure())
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

enum DecodeSource {
    File {
        file: Arc<File>,
        table_offset: u64,
        table_id: u32,
        row_cache: Arc<PleRowCache>,
        cache_inserts: bool,
        spans: Vec<RawSpan>,
    },
    Pinned {
        pinned: Arc<PinnedPleTable>,
        chunk_rows: usize,
        num_chunks: usize,
    },
}

/// Shared state for one urgent async PLE decode batch.
///
/// Ownership of the output `Vec<u16>` buffer is transferred via
/// [`ManuallyDrop`] into `(out_ptr, out_len, out_cap)` guarded by `out_owned`:
/// - Each [`DecodeTask`] has a strictly disjoint `first_out_slot`, so workers
///   write to non-overlapping slices `[first_out_slot * width .. +width]`.
/// - On normal completion, `remaining_units` reaches `0` (with `AcqRel`
///   ordering) before `done` is stored `Release`; `join()` observes `done`
///   with `Acquire` and reclaims `Vec<u16>` via `out_owned.swap(false, AcqRel)`.
/// - On I/O error, worker panic, or early [`PleDecodeHandle::drop`], `out_owned`
///   remains `true` and [`DecodeJob::drop`] frees the buffer once the last
///   `Arc<DecodeJob>` (including every worker's clone) drops.
struct DecodeJob {
    source: DecodeSource,
    format: InlinePleFormat,
    width: usize,
    row_bytes: usize,
    tasks: Vec<DecodeTask>,
    total_units: usize,
    out_ptr: *mut u16,
    out_len: usize,
    out_cap: usize,
    out_owned: AtomicBool,
    next_unit: AtomicUsize,
    remaining_units: AtomicUsize,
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
    misses: usize,
}

impl PleDecodeHandle {
    /// Wrap a synchronously decoded BF16 output buffer with zero worker wakeup
    /// and zero duplicate-scatter work.
    #[inline]
    pub fn ready(out: Vec<u16>) -> Self {
        Self {
            job: None,
            ready_out: Some(out),
            dups: Vec::new(),
            width: 0,
            misses: 0,
        }
    }

    /// Number of unique cache-missed rows requiring disk `pread` in this batch
    /// (`0` for ready, pinned, or 100%-cache-hit handles; `<= ids.len()`).
    #[inline]
    pub fn misses(&self) -> usize {
        self.misses
    }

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
                run_decode_job(&job, None);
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

    #[inline]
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
    /// Weak handles to high-priority (`PleDecodePriority::Decode`) decode jobs
    /// so dropping a [`PleDecodeHandle`] before any worker claims the job
    /// immediately frees its BF16 output buffer even if all workers are blocked
    /// in `read_exact_at`.
    high: VecDeque<Weak<DecodeJob>>,
    /// Weak handles to normal-priority (`PleDecodePriority::Prefill`) decode
    /// jobs, which yield between spans whenever `has_high` is set.
    normal: VecDeque<Weak<DecodeJob>>,
    prefetch: Option<Arc<PrefetchJob>>,
    prefetch_gen: u64,
}

struct PoolShared {
    state: Mutex<PoolState>,
    cv: Condvar,
    /// Mirrors `!state.high.is_empty()` under `state` so workers running
    /// `normal` prefill decode spans yield immediately when a high-priority
    /// `Decode` job arrives without polling the mutex per span.
    has_high: AtomicBool,
    /// Mirrors `!state.high.is_empty() || !state.normal.is_empty()` under
    /// `state` so background page-cache-only prefetch chunks yield immediately
    /// when any decode or prefill job arrives without polling the mutex per row.
    has_urgent: AtomicBool,
    /// Total unique rows served from `AnchorCache` or `PleRowCache` in
    /// `submit_decode*`.
    hits: AtomicU64,
    /// Total unique rows that missed both caches and required disk `pread` in
    /// `submit_decode*`.
    misses: AtomicU64,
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
        Self::new_with_cache_mb_and_stats(worker_count, cache_mb, None)
    }

    /// Start a persistent pool with an explicit [`PleRowCache`] payload size in
    /// MiB (`0` disables the slab cache) and an optional [`super::LookupStats`]
    /// telemetry sink.
    pub fn new_with_cache_mb_and_stats(
        worker_count: usize,
        cache_mb: usize,
        lookup_stats: Option<Arc<super::LookupStats>>,
    ) -> io::Result<Self> {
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
                high: VecDeque::new(),
                normal: VecDeque::new(),
                prefetch: None,
                prefetch_gen: 0,
            }),
            cv: Condvar::new(),
            has_high: AtomicBool::new(false),
            has_urgent: AtomicBool::new(false),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            anchor_cache: RwLock::new(None),
            row_cache: Arc::new(PleRowCache::new_with_stats(cache_mb, lookup_stats)),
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

    /// Capacity of this pool's [`PleRowCache`] in decoded BF16 rows (`0` when disabled).
    #[inline]
    pub fn row_cache_capacity_rows(&self) -> usize {
        self.shared.row_cache.capacity_rows()
    }

    /// Total occupied-way CLOCK replacements and pressure-evicted rows in this
    /// pool's [`PleRowCache`].
    #[inline]
    pub fn row_cache_evictions(&self) -> u64 {
        self.shared.row_cache.evictions()
    }

    /// Total decoded BF16 bytes evicted from this pool's [`PleRowCache`].
    #[inline]
    pub fn row_cache_evicted_bytes(&self) -> u64 {
        self.shared.row_cache.evicted_bytes()
    }

    /// Total unique cache hits served in [`Self::submit_decode`] /
    /// [`Self::submit_decode_with_priority`].
    #[inline]
    pub fn hits(&self) -> u64 {
        self.shared.hits.load(Ordering::Relaxed)
    }

    /// Total unique disk misses observed in [`Self::submit_decode`] /
    /// [`Self::submit_decode_with_priority`].
    #[inline]
    pub fn misses(&self) -> u64 {
        self.shared.misses.load(Ordering::Relaxed)
    }

    fn enqueue_decode_job(&self, job: &Arc<DecodeJob>, priority: PleDecodePriority) {
        if self.workers.is_empty() {
            return;
        }
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.stop {
            return;
        }
        match priority {
            PleDecodePriority::Decode => {
                state.high.retain(|w| w.strong_count() > 0);
                state.high.push_back(Arc::downgrade(job));
                self.shared.has_high.store(true, Ordering::Release);
                self.shared.has_urgent.store(true, Ordering::Release);
            }
            PleDecodePriority::Prefill => {
                state.normal.retain(|w| w.strong_count() > 0);
                state.normal.push_back(Arc::downgrade(job));
                self.shared.has_urgent.store(true, Ordering::Release);
            }
        }
        drop(state);
        self.shared.cv.notify_all();
    }

    /// Register `table` in the pool's [`PleRowCache`] (`0` if disabled or
    /// incompatible width).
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

    /// Submit an urgent async decode batch for `ids` at [`PleDecodePriority::Decode`].
    ///
    /// Deduplicates `ids`, sorts unique misses ascending by `row_id`, serves
    /// any hits directly from a lock-free [`AnchorCache`] snapshot or
    /// [`PleRowCache`], and wakes the worker pool to decode only the remaining
    /// unique rows in parallel.
    pub fn submit_decode(
        &self,
        file: Arc<File>,
        table: TableIdentity,
        ids: &[usize],
    ) -> io::Result<PleDecodeHandle> {
        self.submit_decode_with_priority(file, table, ids, PleDecodePriority::Decode)
    }

    /// Submit an async decode batch for `ids` with explicit [`PleDecodePriority`].
    ///
    /// - [`PleDecodePriority::Decode`] schedules into the high-priority queue
    ///   (preempting in-flight prefill spans) and always inserts decoded misses
    ///   into [`PleRowCache`].
    /// - [`PleDecodePriority::Prefill`] schedules into the normal queue (yielding
    ///   between spans when a `Decode` batch arrives) and skips [`PleRowCache`]
    ///   writes when unique misses exceed [`PLE_PREFILL_CACHE_INSERT_MAX_MISSES`],
    ///   while still probing `AnchorCache` and `PleRowCache::get`.
    pub fn submit_decode_with_priority(
        &self,
        file: Arc<File>,
        table: TableIdentity,
        ids: &[usize],
        priority: PleDecodePriority,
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
        let mut cache_hits = 0usize;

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
                    cache_hits += 1;
                } else if table_id != 0
                    && self.shared.row_cache.get(
                        table_id,
                        row_id,
                        &mut out_vec[dst_start..dst_start + width],
                    )
                {
                    // Served directly from the 64-shard CLOCK slab cache.
                    cache_hits += 1;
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
                if table_id != 0
                    && self.shared.row_cache.get(
                        table_id,
                        row_id,
                        &mut out_vec[dst_start..dst_start + width],
                    )
                {
                    cache_hits += 1;
                } else {
                    tasks.push(DecodeTask {
                        row_id,
                        first_out_slot: out_slot,
                    });
                }
                prev = Some((row_id, out_slot));
            }
        }

        if cache_hits > 0 {
            self.shared
                .hits
                .fetch_add(cache_hits as u64, Ordering::Relaxed);
        }

        // 100% AnchorCache + PleRowCache hit: zero mutex locks, zero worker wakeups, zero preads.
        if tasks.is_empty() {
            return Ok(PleDecodeHandle {
                job: None,
                ready_out: Some(out_vec),
                dups,
                width: table.width,
                misses: 0,
            });
        }

        let misses = tasks.len();
        self.shared
            .misses
            .fetch_add(misses as u64, Ordering::Relaxed);
        let cache_inserts = match priority {
            PleDecodePriority::Decode => true,
            PleDecodePriority::Prefill => misses <= PLE_PREFILL_CACHE_INSERT_MAX_MISSES,
        };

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
            source: DecodeSource::File {
                file,
                table_offset: table.table_offset,
                table_id,
                row_cache: Arc::clone(&self.shared.row_cache),
                cache_inserts,
                spans,
            },
            format: table.format,
            width: table.width,
            row_bytes: table.row_bytes,
            tasks,
            total_units: n_spans,
            out_ptr,
            out_len,
            out_cap,
            out_owned: AtomicBool::new(true),
            next_unit: AtomicUsize::new(0),
            remaining_units: AtomicUsize::new(n_spans),
            active_workers: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
            done: AtomicBool::new(false),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            error: Mutex::new(None),
        });

        self.enqueue_decode_job(&job, priority);

        Ok(PleDecodeHandle {
            job: Some(job),
            ready_out: None,
            dups,
            width: table.width,
            misses,
        })
    }

    /// Decode `ids` directly from a host-pinned [`PinnedPleTable`] with zero
    /// `pread` syscalls, zero span coalescing, and zero [`PleRowCache`] churn
    /// at [`PleDecodePriority::Decode`].
    ///
    /// - Small batches (`<= PINNED_PLE_SYNC_MAX_ROWS`) or 0-worker pools decode
    ///   synchronously on the calling thread and return [`PleDecodeHandle::ready`].
    /// - Larger prefill batches dispatch parallel NEON decode chunks across
    ///   worker threads slicing straight from `Arc<PinnedPleTable>`.
    pub fn submit_decode_pinned(
        &self,
        pinned: Arc<PinnedPleTable>,
        ids: &[usize],
    ) -> io::Result<PleDecodeHandle> {
        self.submit_decode_pinned_with_priority(pinned, ids, PleDecodePriority::Decode)
    }

    /// Like [`Self::submit_decode_pinned`], scheduling parallel pinned chunks
    /// at the requested [`PleDecodePriority`].
    pub fn submit_decode_pinned_with_priority(
        &self,
        pinned: Arc<PinnedPleTable>,
        ids: &[usize],
        priority: PleDecodePriority,
    ) -> io::Result<PleDecodeHandle> {
        if ids.is_empty() {
            return Ok(PleDecodeHandle::ready(Vec::new()));
        }
        if ids.len() <= PINNED_PLE_SYNC_MAX_ROWS || self.workers.is_empty() {
            let out = pinned.decode_rows_sync(ids)?;
            return Ok(PleDecodeHandle::ready(out));
        }

        let width = pinned.width;
        let row_bytes = pinned.row_bytes;
        let format = pinned.format;
        let total_rows = pinned.total_rows;
        let total_elems = ids
            .len()
            .checked_mul(width)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "PLE decode overflow"))?;

        let mut order: Vec<(usize, usize)> = Vec::with_capacity(ids.len());
        for (slot, &row_id) in ids.iter().enumerate() {
            if row_id >= total_rows {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("pinned PLE row {row_id} out of bounds (total {total_rows})"),
                ));
            }
            order.push((row_id, slot));
        }
        order.sort_unstable();

        let mut tasks: Vec<DecodeTask> = Vec::with_capacity(order.len());
        let mut dups: Vec<(usize, usize)> = Vec::new();
        let mut prev: Option<(usize, usize)> = None;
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

        let mut out_vec = vec![0u16; total_elems];
        if tasks.len() <= PINNED_PLE_SYNC_MAX_ROWS {
            for task in &tasks {
                let dst =
                    &mut out_vec[task.first_out_slot * width..(task.first_out_slot + 1) * width];
                pinned.decode_row_into(task.row_id, dst)?;
            }
            return Ok(PleDecodeHandle {
                job: None,
                ready_out: Some(out_vec),
                dups,
                width,
                misses: 0,
            });
        }

        const PINNED_CHUNK_ROWS: usize = 32;
        let num_chunks = tasks.len().div_ceil(PINNED_CHUNK_ROWS);
        let mut out_md = ManuallyDrop::new(out_vec);
        let out_ptr = out_md.as_mut_ptr();
        let out_len = out_md.len();
        let out_cap = out_md.capacity();

        let job = Arc::new(DecodeJob {
            source: DecodeSource::Pinned {
                pinned,
                chunk_rows: PINNED_CHUNK_ROWS,
                num_chunks,
            },
            format,
            width,
            row_bytes,
            tasks,
            total_units: num_chunks,
            out_ptr,
            out_len,
            out_cap,
            out_owned: AtomicBool::new(true),
            next_unit: AtomicUsize::new(0),
            remaining_units: AtomicUsize::new(num_chunks),
            active_workers: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
            done: AtomicBool::new(false),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            error: Mutex::new(None),
        });

        self.enqueue_decode_job(&job, priority);

        Ok(PleDecodeHandle {
            job: Some(job),
            ready_out: None,
            dups,
            width,
            misses: 0,
        })
    }
}

impl Drop for PlePool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.stop = true;
            state.high.clear();
            state.normal.clear();
            self.shared.has_high.store(false, Ordering::Release);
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

fn peek_live_decode_job(queue: &mut VecDeque<Weak<DecodeJob>>) -> Option<Arc<DecodeJob>> {
    while let Some(front) = queue.front() {
        let Some(job) = front.upgrade() else {
            queue.pop_front();
            continue;
        };
        if job.aborted.load(Ordering::Acquire)
            || job.next_unit.load(Ordering::Relaxed) >= job.total_units
        {
            queue.pop_front();
        } else {
            return Some(job);
        }
    }
    None
}

fn worker_loop(shared: Arc<PoolShared>) {
    loop {
        enum Work {
            High(Arc<DecodeJob>),
            Normal(Arc<DecodeJob>),
            Prefetch(Arc<PrefetchJob>),
        }

        let work = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.stop {
                    return;
                }
                if let Some(job) = peek_live_decode_job(&mut state.high) {
                    shared.has_high.store(true, Ordering::Release);
                    shared.has_urgent.store(true, Ordering::Release);
                    break Work::High(job);
                }
                shared.has_high.store(false, Ordering::Release);
                if let Some(job) = peek_live_decode_job(&mut state.normal) {
                    shared.has_urgent.store(true, Ordering::Release);
                    break Work::Normal(job);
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
            Work::High(job) => run_decode_job(&job, None),
            Work::Normal(job) => run_decode_job(&job, Some(&shared.has_high)),
            Work::Prefetch(pf) => run_prefetch_chunk(&pf, &shared),
        }
    }
}

/// Execute coalesced span reads (or pinned RAM chunks) from `job` until all
/// work units are claimed, `job.aborted` is set, or `yield_on` signals higher
/// priority work. Called both by worker threads and inline by
/// [`PleDecodeHandle::join`] (which passes `yield_on = None` so joiners never
/// starve).
fn run_decode_job(job: &DecodeJob, yield_on: Option<&AtomicBool>) {
    let _guard = ActiveWorkerGuard::enter(job);

    match &job.source {
        DecodeSource::Pinned {
            pinned,
            chunk_rows,
            num_chunks,
        } => {
            loop {
                if job.aborted.load(Ordering::Acquire) {
                    break;
                }
                if yield_on.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    break;
                }
                let chunk_idx = job.next_unit.fetch_add(1, Ordering::Relaxed);
                if chunk_idx >= *num_chunks {
                    break;
                }
                let lo = chunk_idx * *chunk_rows;
                let hi = (lo + *chunk_rows).min(job.tasks.len());
                for task in &job.tasks[lo..hi] {
                    if job.aborted.load(Ordering::Acquire) {
                        return;
                    }
                    let start = task.row_id * job.row_bytes;
                    let raw = &pinned.data[start..start + job.row_bytes];
                    // SAFETY: Every `DecodeTask` has a strictly unique
                    // `first_out_slot`, `first_out_slot * width + width <= out_len`,
                    // `row_id < pinned.total_rows` was verified before job
                    // creation, and `out_ptr` stays live until `join()` observes
                    // `done` (after `remaining_units` reaches 0) or `DecodeJob::drop`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            job.out_ptr.add(task.first_out_slot * job.width),
                            job.width,
                        )
                    };
                    job.format.decode_row(raw, dst);
                }
                let prev = job.remaining_units.fetch_sub(1, Ordering::AcqRel);
                if prev == 1 {
                    let _lock = job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                    job.done.store(true, Ordering::Release);
                    job.done_cv.notify_all();
                }
            }
        }
        DecodeSource::File {
            file,
            table_offset,
            table_id,
            row_cache,
            cache_inserts,
            spans,
        } => {
            let mut stack_buf = [0u8; STACK_RAW_ROW_BYTES];
            let mut span_buf: Vec<u8> = Vec::new();

            loop {
                if job.aborted.load(Ordering::Acquire) {
                    break;
                }
                if yield_on.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    break;
                }
                let span_idx = job.next_unit.fetch_add(1, Ordering::Relaxed);
                if span_idx >= spans.len() {
                    break;
                }
                let span = spans[span_idx];
                let span_len = span.len();
                let read_buf: &mut [u8] = if span_len <= stack_buf.len() {
                    &mut stack_buf[..span_len]
                } else {
                    if span_buf.len() < span_len {
                        span_buf.resize(span_len, 0);
                    }
                    &mut span_buf[..span_len]
                };

                match file.read_exact_at(read_buf, span.start_off) {
                    Ok(()) => {
                        let mut span_evicted_rows = 0u64;
                        let mut span_evicted_bytes = 0u64;
                        for task in &job.tasks[span.lo..span.hi] {
                            if job.aborted.load(Ordering::Acquire) {
                                if span_evicted_rows > 0 {
                                    row_cache
                                        .record_evictions(span_evicted_rows, span_evicted_bytes);
                                }
                                return;
                            }
                            let off = *table_offset + (task.row_id as u64) * (job.row_bytes as u64);
                            let rel = (off - span.start_off) as usize;
                            let raw = &read_buf[rel..rel + job.row_bytes];
                            // SAFETY: Every `DecodeTask` has a strictly unique
                            // `first_out_slot`, `first_out_slot * width + width <= out_len`,
                            // and `out_ptr` stays live until `join()` observes `done`
                            // (after `remaining_units` reaches 0) or `DecodeJob::drop`.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    job.out_ptr.add(task.first_out_slot * job.width),
                                    job.width,
                                )
                            };
                            job.format.decode_row(raw, dst);
                            if *cache_inserts && *table_id != 0 {
                                let eb = row_cache.insert_raw(*table_id, task.row_id, dst);
                                if eb > 0 {
                                    span_evicted_rows += 1;
                                    span_evicted_bytes += eb;
                                }
                            }
                        }
                        if span_evicted_rows > 0 {
                            row_cache.record_evictions(span_evicted_rows, span_evicted_bytes);
                        }
                        let prev = job.remaining_units.fetch_sub(1, Ordering::AcqRel);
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
    use crate::engine::governor::host::Pressure;
    use std::io::Write;

    static PIN_SLOT_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct TempTableFile {
        path: PathBuf,
    }

    impl TempTableFile {
        fn new_q8_0(rows: usize, width: usize) -> (Self, usize) {
            let row_bytes = (width / 32) * InlinePleFormat::Q8_0.block_bytes();
            let mut raw = vec![0u8; rows * row_bytes];
            for r in 0..rows {
                for b in 0..(width / 32) {
                    let off = r * row_bytes + b * InlinePleFormat::Q8_0.block_bytes();
                    let scale = half::f16::from_f32(((r * 5 + b * 3) % 19) as f32 * 0.05 - 0.25);
                    raw[off..off + 2].copy_from_slice(&scale.to_le_bytes());
                    for j in 2..InlinePleFormat::Q8_0.block_bytes() {
                        raw[off + j] = ((r * 29 + b * 13 + j * 7 + 1) & 0xFF) as u8;
                    }
                }
            }
            let path = std::env::temp_dir().join(format!(
                "mlx-qwen4-ple-slot-unit-{}.bin",
                uuid::Uuid::new_v4()
            ));
            let mut f = File::create(&path).unwrap();
            f.write_all(&raw).unwrap();
            f.sync_all().unwrap();
            (Self { path }, row_bytes)
        }
    }

    impl Drop for TempTableFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn load_table(
        path: &PathBuf,
        rows: usize,
        width: usize,
        row_bytes: usize,
    ) -> Arc<PinnedPleTable> {
        let f = File::open(path).unwrap();
        Arc::new(
            PinnedPleTable::load_from_file(
                &f,
                path.clone(),
                0,
                InlinePleFormat::Q8_0,
                width,
                row_bytes,
                rows,
            )
            .unwrap(),
        )
    }

    #[test]
    fn critical_pressure_releases_releasable_slot_and_preserves_inflight_reader() {
        let _ple_auto = scoped_ple_pin_override(None);
        let _guard = PIN_SLOT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(maybe_release_pinned_ple_on_critical_pressure(), 0);

        const ROWS: usize = 32;
        const WIDTH: usize = 128;
        let (tmp, row_bytes) = TempTableFile::new_q8_0(ROWS, WIDTH);
        let expected_bytes = ROWS * row_bytes;
        let expected_unified = if crate::accelerator::caps().is_unified_memory {
            expected_bytes as u64
        } else {
            0
        };
        let registered_base = crate::cache_limit::coordinator().registered_pool_bytes();

        let slot = PinnedPleSlot::new_empty();
        assert!(!slot.is_pinned());
        assert!(!slot.is_releasable());
        assert_eq!(slot.bytes(), 0);
        assert!(slot.get().is_none());

        let table = load_table(&tmp.path, ROWS, WIDTH, row_bytes);
        let expected_rows = table.decode_rows_sync(&[0, 7, 31]).unwrap();
        slot.install(table, true);

        assert!(slot.is_pinned());
        assert!(slot.is_releasable());
        assert_eq!(slot.bytes(), expected_bytes);
        assert_eq!(total_pinned_ple_bytes(), expected_bytes as u64);
        assert_eq!(
            crate::cache_limit::coordinator().registered_pool_bytes(),
            registered_base + expected_unified
        );

        // Non-critical pressure levels must NOT release the slot.
        for level in [None, Some(Pressure::Normal), Some(Pressure::Warning)] {
            assert_eq!(
                release_pinned_ple_if_critical(level),
                0,
                "pressure {level:?} must not release pinned PLE slot"
            );
            assert!(slot.is_pinned());
            assert_eq!(slot.bytes(), expected_bytes);
            assert_eq!(total_pinned_ple_bytes(), expected_bytes as u64);
        }

        // Simulate an in-flight worker thread holding a cloned `Arc<PinnedPleTable>`.
        let inflight = slot.get().expect("slot must return active PinnedPleTable");
        let epoch_before = pinned_ple_residency_epoch();
        let reclamation_before = pinned_ple_reclamation_epoch();
        assert_eq!(pending_ple_reclamations(), 0);

        // Critical pressure clears the slot immediately and bumps residency
        // epoch even while the in-flight reader still holds its cloned `Arc`,
        // while keeping `pinned_ple_reclamation_epoch()` unchanged and
        // `pending_ple_reclamations() == 1` until final reservation drop.
        assert_eq!(
            release_pinned_ple_if_critical(Some(Pressure::Critical)),
            expected_bytes as u64
        );
        assert!(!slot.is_pinned());
        assert!(!slot.is_releasable());
        assert_eq!(slot.bytes(), 0);
        assert!(slot.get().is_none());
        assert!(
            pinned_ple_residency_epoch() > epoch_before,
            "critical release must bump pinned_ple_residency_epoch immediately"
        );
        assert_eq!(
            pinned_ple_reclamation_epoch(),
            reclamation_before,
            "reclamation epoch must not advance while in-flight reader still holds reservation"
        );
        assert_eq!(
            pending_ple_reclamations(),
            1,
            "cleared slot with live reader must register as pending reclamation"
        );
        // Repeated critical release is a no-op.
        assert_eq!(release_pinned_ple_if_critical(Some(Pressure::Critical)), 0);

        // In-flight reader still decodes cleanly while holding its `Arc` clone,
        // and bytes stay accounted until the final `Arc` drops.
        assert_eq!(
            inflight.decode_rows_sync(&[0, 7, 31]).unwrap(),
            expected_rows
        );
        assert_eq!(total_pinned_ple_bytes(), expected_bytes as u64);

        // Once the in-flight reader finishes and drops its clone, total bytes,
        // CacheLimitCoordinator registered pool bytes, and pending reclamation
        // count return to zero/baseline, and reclamation epoch advances.
        drop(inflight);
        assert_eq!(pending_ple_reclamations(), 0);
        assert!(
            pinned_ple_reclamation_epoch() > reclamation_before,
            "final Arc drop must advance pinned_ple_reclamation_epoch"
        );
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(
            crate::cache_limit::coordinator().registered_pool_bytes(),
            registered_base
        );
    }

    #[test]
    fn non_releasable_slot_survives_critical_pressure() {
        let _guard = PIN_SLOT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(total_pinned_ple_bytes(), 0);

        const ROWS: usize = 16;
        const WIDTH: usize = 128;
        let (tmp, row_bytes) = TempTableFile::new_q8_0(ROWS, WIDTH);
        let expected_bytes = ROWS * row_bytes;
        let registered_base = crate::cache_limit::coordinator().registered_pool_bytes();

        let slot = PinnedPleSlot::new_empty();
        let table = load_table(&tmp.path, ROWS, WIDTH, row_bytes);
        slot.install(table, false);

        assert!(slot.is_pinned());
        assert!(!slot.is_releasable());
        assert_eq!(slot.bytes(), expected_bytes);
        assert_eq!(slot.clear_if_releasable(), None);
        assert_eq!(release_pinned_ple_if_critical(Some(Pressure::Critical)), 0);
        assert!(slot.is_pinned());
        assert_eq!(slot.bytes(), expected_bytes);
        assert_eq!(total_pinned_ple_bytes(), expected_bytes as u64);

        // Explicit `clear()` still releases non-releasable slots (e.g. `evict_to(0)` / unload).
        let epoch_before = pinned_ple_residency_epoch();
        assert_eq!(slot.clear(), Some(expected_bytes));
        assert!(!slot.is_pinned());
        assert_eq!(slot.bytes(), 0);
        assert!(pinned_ple_residency_epoch() > epoch_before);
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(
            crate::cache_limit::coordinator().registered_pool_bytes(),
            registered_base
        );
    }

    #[test]
    fn install_unarmed_stays_safe_until_arm_pressure_release() {
        let _ple_auto = scoped_ple_pin_override(None);
        let _guard = PIN_SLOT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(total_pinned_ple_bytes(), 0);

        const ROWS: usize = 24;
        const WIDTH: usize = 128;
        let (tmp, row_bytes) = TempTableFile::new_q8_0(ROWS, WIDTH);
        let expected_bytes = ROWS * row_bytes;
        let expected_unified = if crate::accelerator::caps().is_unified_memory {
            expected_bytes as u64
        } else {
            0
        };
        let registered_base = crate::cache_limit::coordinator().registered_pool_bytes();

        let slot = PinnedPleSlot::new_empty();
        let table = load_table(&tmp.path, ROWS, WIDTH, row_bytes);
        slot.install_unarmed(table, true);

        assert!(slot.is_pinned());
        assert!(slot.is_releasable());
        assert_eq!(slot.bytes(), expected_bytes);
        assert_eq!(total_pinned_ple_bytes(), expected_bytes as u64);
        assert_eq!(
            crate::cache_limit::coordinator().registered_pool_bytes(),
            registered_base + expected_unified
        );

        // Before arming, critical pressure MUST NOT clear this slot.
        assert_eq!(release_pinned_ple_if_critical(Some(Pressure::Critical)), 0);
        assert!(slot.is_pinned());
        assert_eq!(slot.bytes(), expected_bytes);
        assert_eq!(total_pinned_ple_bytes(), expected_bytes as u64);

        // Arming under Normal pressure registers the slot without dropping it.
        {
            let _normal = scoped_test_pressure(Some(Pressure::Normal));
            assert!(slot.arm_pressure_release());
        }
        assert!(slot.is_pinned());
        assert_eq!(slot.bytes(), expected_bytes);

        // Once armed, critical pressure clears it and unregisters its reservation
        // before `pinned_ple_residency_epoch()` advances.
        let epoch_before = pinned_ple_residency_epoch();
        assert_eq!(
            release_pinned_ple_if_critical(Some(Pressure::Critical)),
            expected_bytes as u64
        );
        assert!(!slot.is_pinned());
        assert_eq!(slot.bytes(), 0);
        assert!(pinned_ple_residency_epoch() > epoch_before);
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(
            crate::cache_limit::coordinator().registered_pool_bytes(),
            registered_base
        );
    }

    #[test]
    fn arm_pressure_release_immediately_releases_when_already_critical() {
        let _ple_auto = scoped_ple_pin_override(None);
        let _guard = PIN_SLOT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(total_pinned_ple_bytes(), 0);

        const ROWS: usize = 24;
        const WIDTH: usize = 128;
        let (tmp, row_bytes) = TempTableFile::new_q8_0(ROWS, WIDTH);
        let expected_bytes = ROWS * row_bytes;
        let registered_base = crate::cache_limit::coordinator().registered_pool_bytes();

        let slot = PinnedPleSlot::new_empty();
        let table = load_table(&tmp.path, ROWS, WIDTH, row_bytes);
        slot.install_unarmed(table, true);

        // Prime `LAST_PRESSURE_POLL_MS` under Normal pressure so the 500 ms
        // throttle is active before arming.
        {
            let _normal = scoped_test_pressure(Some(Pressure::Normal));
            assert_eq!(maybe_release_pinned_ple_on_critical_pressure(), 0);
        }
        assert!(slot.is_pinned());
        assert_eq!(slot.bytes(), expected_bytes);
        assert_eq!(total_pinned_ple_bytes(), expected_bytes as u64);

        // Arming while the host is already Critical must bypass the 500 ms poll
        // throttle and release immediately.
        let epoch_before = pinned_ple_residency_epoch();
        {
            let _critical = scoped_test_pressure(Some(Pressure::Critical));
            assert!(slot.arm_pressure_release());
        }
        assert!(!slot.is_pinned());
        assert_eq!(slot.bytes(), 0);
        assert!(pinned_ple_residency_epoch() > epoch_before);
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(
            crate::cache_limit::coordinator().registered_pool_bytes(),
            registered_base
        );
    }

    #[test]
    fn wait_for_ple_reclamation_advance_wakes_on_first_drop_while_second_stays_held() {
        let _guard = PIN_SLOT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(pending_ple_reclamations(), 0);

        const ROWS: usize = 16;
        const WIDTH: usize = 128;
        let (tmp, row_bytes) = TempTableFile::new_q8_0(ROWS, WIDTH);
        let expected_bytes = ROWS * row_bytes;

        let slot1 = PinnedPleSlot::new_empty();
        let slot2 = PinnedPleSlot::new_empty();
        slot1.install_unarmed(load_table(&tmp.path, ROWS, WIDTH, row_bytes), true);
        slot2.install_unarmed(load_table(&tmp.path, ROWS, WIDTH, row_bytes), true);

        let reader1 = slot1.get().expect("slot1 must expose PinnedPleTable");
        let reader2 = slot2.get().expect("slot2 must expose PinnedPleTable");

        assert_eq!(slot1.clear(), Some(expected_bytes));
        assert_eq!(slot2.clear(), Some(expected_bytes));
        assert_eq!(pending_ple_reclamations(), 2);

        let epoch_before = pinned_ple_reclamation_epoch();
        let dropper = thread::spawn(move || {
            thread::sleep(std::time::Duration::from_millis(20));
            drop(reader1);
        });

        let started = Instant::now();
        let epoch_after =
            wait_for_ple_reclamation_advance(epoch_before, std::time::Duration::from_millis(500));
        let elapsed = started.elapsed();

        dropper.join().expect("dropper thread must not panic");
        assert!(
            epoch_after > epoch_before,
            "wait_for_ple_reclamation_advance must observe first drop advance"
        );
        assert!(
            elapsed < std::time::Duration::from_millis(250),
            "must wake on first drop without waiting out 500 ms for reader2 (elapsed: {elapsed:?})"
        );
        assert_eq!(
            pending_ple_reclamations(),
            1,
            "second reader must still be held when first wakeup completes"
        );

        // Already-advanced epoch must return immediately without sleeping on reader2.
        let fast_started = Instant::now();
        let fast_epoch =
            wait_for_ple_reclamation_advance(epoch_before, std::time::Duration::from_millis(500));
        assert_eq!(fast_epoch, epoch_after);
        assert!(
            fast_started.elapsed() < std::time::Duration::from_millis(100),
            "already-advanced epoch must take fast path without waiting for reader2"
        );

        drop(reader2);
        assert_eq!(pending_ple_reclamations(), 0);
        assert_eq!(total_pinned_ple_bytes(), 0);
    }

    #[test]
    fn critical_pressure_publishes_all_pending_reclamations_before_first_drop() {
        let _ple_auto = scoped_ple_pin_override(None);
        let _guard = PIN_SLOT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(pending_ple_reclamations(), 0);

        const SMALL_ROWS: usize = 16;
        const LARGE_ROWS: usize = 64;
        const WIDTH: usize = 128;
        let (tmp_small, row_bytes) = TempTableFile::new_q8_0(SMALL_ROWS, WIDTH);
        let (tmp_large, row_bytes_large) = TempTableFile::new_q8_0(LARGE_ROWS, WIDTH);
        assert_eq!(row_bytes, row_bytes_large);
        let small_bytes = SMALL_ROWS * row_bytes;
        let large_bytes = LARGE_ROWS * row_bytes;

        let slot1 = PinnedPleSlot::new_empty();
        let slot2 = PinnedPleSlot::new_empty();
        slot1.install(
            load_table(&tmp_small.path, SMALL_ROWS, WIDTH, row_bytes),
            true,
        );
        slot2.install(
            load_table(&tmp_large.path, LARGE_ROWS, WIDTH, row_bytes),
            true,
        );
        assert_eq!(total_pinned_ple_bytes(), (small_bytes + large_bytes) as u64);

        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                let (mu, cv) = &*self.0;
                let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                *go = true;
                cv.notify_all();
            }
        }
        let _release_guard = ReleaseOnDrop(Arc::clone(&release));

        let epoch_before = pinned_ple_reclamation_epoch();
        let entered_bg = Arc::clone(&entered);
        let release_bg = Arc::clone(&release);
        let pressure_thread = thread::spawn(move || {
            let _ple_auto = scoped_ple_pin_override(None);
            let _barrier = scoped_ple_release_drop_barrier(entered_bg, release_bg);
            release_pinned_ple_if_critical(Some(Pressure::Critical))
        });

        // Wait until slot1 has finished dropping and slot2 is paused before drop.
        {
            let (mu, cv) = &*entered;
            let mut reached = mu.lock().unwrap_or_else(|e| e.into_inner());
            while !*reached {
                let (guard, timeout) = cv
                    .wait_timeout(reached, std::time::Duration::from_secs(5))
                    .unwrap_or_else(|e| e.into_inner());
                assert!(
                    !timeout.timed_out(),
                    "timed out waiting for critical-pressure release drop barrier"
                );
                reached = guard;
            }
        }

        // Phase 1 must already have cleared BOTH slots and published slot2 as
        // pending BEFORE slot1's drop advanced the reclamation epoch.
        assert!(!slot1.is_pinned());
        assert!(!slot2.is_pinned());
        let epoch_after_s1 = pinned_ple_reclamation_epoch();
        assert_eq!(epoch_after_s1, epoch_before + 1);
        assert_eq!(
            total_pinned_ple_bytes(),
            large_bytes as u64,
            "slot2 must still be accounted until Phase 2 drops it"
        );
        assert_eq!(
            pending_ple_reclamations(),
            1,
            "slot2 must already be published in PENDING_PLE_RECLAMATIONS right after slot1 drops"
        );

        // Waiting for the next advance after slot1 must block until slot2 drops
        // (instead of returning immediately with pending == 0).
        let release_unblocker = Arc::clone(&release);
        let unblocker = thread::spawn(move || {
            thread::sleep(std::time::Duration::from_millis(20));
            let (mu, cv) = &*release_unblocker;
            let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
            *go = true;
            cv.notify_all();
        });

        let wait_started = Instant::now();
        let epoch_after_s2 =
            wait_for_ple_reclamation_advance(epoch_after_s1, std::time::Duration::from_millis(500));
        let wait_elapsed = wait_started.elapsed();
        unblocker.join().expect("unblocker thread must not panic");
        let released = pressure_thread
            .join()
            .expect("pressure thread must not panic");

        assert_eq!(released, (small_bytes + large_bytes) as u64);
        assert_eq!(epoch_after_s2, epoch_before + 2);
        assert!(
            wait_elapsed < std::time::Duration::from_millis(250),
            "wait must wake immediately on slot2 drop (elapsed: {wait_elapsed:?})"
        );
        assert_eq!(pending_ple_reclamations(), 0);
        assert_eq!(total_pinned_ple_bytes(), 0);
    }
}
