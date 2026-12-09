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
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};

use crate::moe_stream::row_io::{RawSpan, coalesce_unaligned_spans};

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

/// Minimum host physical RAM (96 GiB) required for automatic host-RAM pinning
/// of the raw quantized GGUF PLE table (`per_layer_token_embd.weight`).
pub const PLE_AUTO_PIN_MIN_PHYSICAL_BYTES: u64 = 96u64 << 30;
/// Minimum free RAM headroom (24 GiB) that must remain *above* the pinned PLE
/// table and the model's own non-PLE weights before auto-pinning activates.
pub const PLE_AUTO_PIN_SAFETY_MARGIN_BYTES: u64 = 24u64 << 30;
/// Maximum batch size served synchronously on the calling thread from a
/// [`PinnedPleTable`] (zero syscalls, zero mutexes, zero worker wakeups).
pub const PINNED_PLE_SYNC_MAX_ROWS: usize = 64;

/// Process-wide host RAM bytes currently reserved by live or in-flight
/// [`PinnedPleTable`] allocations across all loaded [`super::Store`] instances.
static PINNED_PLE_TOTAL_BYTES: AtomicU64 = AtomicU64::new(0);

/// Process-wide host RAM bytes currently reserved by in-flight [`PinnedPleTable`]
/// loads whose pages have not yet finished faulting into `host.anonymous`.
static PINNED_PLE_IN_FLIGHT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Monotonic counter bumped whenever an in-flight PLE reservation is published
/// or transitions to resident so host-gated admission checks can detect a
/// mid-sample change and never pair a stale in-flight read with `host_memory()`.
static PINNED_PLE_RESIDENCY_EPOCH: AtomicU64 = AtomicU64::new(0);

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

/// Monotonic residency transition epoch for [`PinnedPleReservation::mark_resident`].
#[inline]
pub fn pinned_ple_residency_epoch() -> u64 {
    PINNED_PLE_RESIDENCY_EPOCH.load(Ordering::Acquire)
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
    // Declared after `bytes` (and inside `PinnedPleTable`, after `data`) so
    // host memory frees before `PINNED_PLE_TOTAL_BYTES` is decremented in
    // `Drop::drop`, and `_host_pool_guard` then drops automatically to
    // unregister from `CacheLimitCoordinator`.
    _host_pool_guard: Option<crate::cache_limit::HostPoolCacheLimitGuard>,
}

impl PinnedPleReservation {
    #[inline]
    pub(crate) fn new(bytes: u64) -> Self {
        let in_flight = bytes > 0;
        if in_flight {
            PINNED_PLE_TOTAL_BYTES.fetch_add(bytes, Ordering::AcqRel);
            PINNED_PLE_IN_FLIGHT_BYTES.fetch_add(bytes, Ordering::AcqRel);
            PINNED_PLE_RESIDENCY_EPOCH.fetch_add(1, Ordering::AcqRel);
        }
        // Lock ordering (`cache_limit.rs`): callers holding `pool_growth_lock()`
        // may safely acquire `CacheLimitCoordinator`'s mutex here
        // (`pool_growth_lock` -> `coordinator` mutex).
        let _host_pool_guard = (bytes > 0 && crate::accelerator::caps().is_unified_memory)
            .then(|| crate::cache_limit::coordinator().register_host_pool(bytes));
        Self {
            bytes,
            in_flight,
            _host_pool_guard,
        }
    }

    #[inline]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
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
        if self.in_flight && self.bytes > 0 {
            PINNED_PLE_IN_FLIGHT_BYTES.fetch_sub(self.bytes, Ordering::AcqRel);
            self.in_flight = false;
        }
        if self.bytes > 0 {
            PINNED_PLE_TOTAL_BYTES.fetch_sub(self.bytes, Ordering::AcqRel);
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

/// Resolve explicit host-RAM PLE pin override from `MLX_QWEN4_PLE_PIN`.
pub fn ple_pin_env_override() -> Option<bool> {
    let val = std::env::var("MLX_QWEN4_PLE_PIN").ok();
    parse_ple_pin_env(val.as_deref())
}

/// Decide whether to host-pin a raw quantized GGUF PLE table of `ple_bytes`:
/// - `ple_bytes == 0`: always `false`.
/// - `Some(false)`: disabled by user (`MLX_QWEN4_PLE_PIN=0`).
/// - `Some(true)`: forced by user (`MLX_QWEN4_PLE_PIN=1`), refusing only if
///   `ple_bytes > phys_bytes` to prevent a guaranteed OOM panic.
/// - `None` (auto): enabled only on `>= 96 GiB` hosts when live conservative
///   headroom covers `ple_bytes + 24 GiB` safety margin.
#[inline]
pub const fn should_pin_ple(
    env_override: Option<bool>,
    phys_bytes: u64,
    free_headroom_bytes: u64,
    ple_bytes: u64,
) -> bool {
    if ple_bytes == 0 {
        return false;
    }
    match env_override {
        Some(false) => false,
        Some(true) => ple_bytes <= phys_bytes,
        None => {
            phys_bytes >= PLE_AUTO_PIN_MIN_PHYSICAL_BYTES
                && free_headroom_bytes >= ple_bytes.saturating_add(PLE_AUTO_PIN_SAFETY_MARGIN_BYTES)
        }
    }
}

/// Compute host RAM headroom (bytes) available for auto-pinning a raw
/// quantized GGUF PLE table, aligned with `memory::direct_gate_beside` and
/// `memory::bank_gate_beside`:
///
/// - `other_pinned_ple_bytes` is the total host RAM reserved by *other*
///   stores' live or in-flight [`PinnedPleTable`] allocations not already
///   included in `self_mlx_bytes`.
/// - `in_flight_ple_bytes` is the subset of `own_present` reserved by in-flight
///   [`PinnedPleTable`] loads whose pages have not yet faulted into
///   `host.non_reclaimable()`.
/// - When `ignores_other_apps` is `true` (live macOS Metal), other apps' host
///   memory is not subtracted; only this process's MLX footprint, sibling
///   pinned PLE tables, and this store's remaining `hot_bytes` load are
///   subtracted from `host.physical`.
/// - When `ignores_other_apps` is `false` (non-Metal / Linux / host-gated
///   tests), `host.non_reclaimable()` already counts resident sibling pinned
///   PLE bytes inside `host.anonymous`, so `resident_own_present`
///   (`own_present - in_flight_ple_bytes`) is excluded from `other_anon`
///   (preventing compression credit on our own resident footprint) without
///   subtracting resident PLE bytes a second time, while `in_flight_ple_bytes`
///   is subtracted explicitly on top of `non_reclaimable` so unfaulted
///   in-flight reservations cannot be masked by other apps' `non_reclaimable`.
/// - If `active_ceiling_unified` is already set on unified memory, headroom is
///   also clamped to `ceiling - own_footprint`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn ple_auto_pin_headroom_bytes(
    host: &crate::utils::host::HostMemory,
    ignores_other_apps: bool,
    self_mlx_bytes: u64,
    own_resident_bytes: u64,
    other_pinned_ple_bytes: u64,
    in_flight_ple_bytes: u64,
    hot_bytes: u64,
    active_ceiling_unified: Option<u64>,
) -> u64 {
    let remaining_model_load = hot_bytes.saturating_sub(own_resident_bytes);
    let own_present = self_mlx_bytes
        .max(own_resident_bytes)
        .saturating_add(other_pinned_ple_bytes);
    let own_footprint = own_present.saturating_add(remaining_model_load);
    let mut headroom = if ignores_other_apps {
        host.physical.saturating_sub(own_footprint)
    } else {
        let resident_own_present = own_present.saturating_sub(in_flight_ple_bytes);
        let other_anon = host
            .anonymous
            .saturating_sub(host.purgeable)
            .saturating_sub(resident_own_present);
        let credit = host.compressible_spare_credit_for(other_anon);
        let non_reclaimable = host
            .non_reclaimable()
            .saturating_sub(credit)
            .max(resident_own_present);
        host.physical
            .saturating_sub(non_reclaimable)
            .saturating_sub(in_flight_ple_bytes)
            .saturating_sub(remaining_model_load)
    };
    if let Some(ceiling) = active_ceiling_unified {
        let cap_headroom = ceiling.saturating_sub(own_footprint);
        headroom = headroom.min(cap_headroom);
    }
    headroom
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

    fn release(&mut self) -> usize {
        let bytes = self.resident_bytes();
        self.sets = Vec::new();
        self.set_mask = 0;
        self.payload = Vec::new();
        bytes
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
        }
    }

    pub fn disabled() -> Self {
        Self {
            shards: Vec::new(),
            budget_bytes: 0,
            sets_per_shard: AtomicUsize::new(0),
            row_width: AtomicUsize::new(0),
            tables: RwLock::new(Vec::new()),
        }
    }

    /// Eagerly allocate a [`PleRowCache`] with an exact number of 8-way sets
    /// per shard (useful for deterministic CLOCK eviction unit tests).
    pub fn with_sets_per_shard(sets_per_shard: usize) -> Self {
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

    /// Insert one decoded BF16 row into its shard/set using 8-way CLOCK eviction.
    #[inline]
    pub fn insert(&self, table_id: u32, row_id: usize, src: &[u16]) {
        if table_id == 0 || !self.is_enabled() {
            return;
        }
        let Ok(row_u32) = u32::try_from(row_id) else {
            return;
        };
        let (h, shard_idx) = Self::hash_and_shard(table_id, row_u32);
        let mut shard = self.shards[shard_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if src.len() != shard.row_width {
            return;
        }
        shard.ensure_allocated();
        if shard.sets.is_empty() {
            return;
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
        let slot_start = (base + victim) * width;
        shard.payload[slot_start..slot_start + width].copy_from_slice(src);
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
    _reservation: PinnedPleReservation,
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
            _reservation: reservation,
        })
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
        }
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
            source: DecodeSource::File {
                file,
                table_offset: table.table_offset,
                table_id,
                row_cache: Arc::clone(&self.shared.row_cache),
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

    /// Decode `ids` directly from a host-pinned [`PinnedPleTable`] with zero
    /// `pread` syscalls, zero span coalescing, and zero [`PleRowCache`] churn.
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

        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.stop {
            state.urgent.retain(|w| w.strong_count() > 0);
            state.urgent.push_back(Arc::downgrade(&job));
            self.shared.has_urgent.store(true, Ordering::Release);
            drop(state);
            self.shared.cv.notify_all();
        }

        Ok(PleDecodeHandle {
            job: Some(job),
            ready_out: None,
            dups,
            width,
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
                        || job.next_unit.load(Ordering::Relaxed) >= job.total_units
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

/// Execute coalesced span reads (or pinned RAM chunks) from `job` until all
/// work units are claimed or `job.aborted` is set. Called both by worker
/// threads and inline by [`PleDecodeHandle::join`].
fn run_decode_job(job: &DecodeJob) {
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
            spans,
        } => {
            let mut stack_buf = [0u8; STACK_RAW_ROW_BYTES];
            let mut span_buf: Vec<u8> = Vec::new();

            loop {
                if job.aborted.load(Ordering::Acquire) {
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
                        for task in &job.tasks[span.lo..span.hi] {
                            if job.aborted.load(Ordering::Acquire) {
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
                            if *table_id != 0 {
                                row_cache.insert(*table_id, task.row_id, dst);
                            }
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
