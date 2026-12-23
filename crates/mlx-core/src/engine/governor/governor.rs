//! The process memory governor, after Splash `MemoryGovernor`: the limit,
//! the charge, admission of our own allocations, the host's rule and its
//! control pass.
//!
//! The books sit behind one mutex. The MLX and coordinator counters and the
//! host are read before it is taken (lock order: pool growth lock, then the
//! cache-limit coordinator, then the governor), and units are counted and
//! taken outside it, on the caller's model thread.

use std::cell::Cell;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tracing::{info, warn};

use super::host::{
    HOST_MARGIN_BYTES, HOST_SETTLE_SECONDS, HostMemory, HostRule, IOGPU_UNPIN_SETTLE_MAX_SECONDS,
    IOGPU_UNPIN_SETTLE_POLL_SECONDS, Pressure, available_reserve_bytes, query_host_memory,
    query_iogpu_wired_limit, query_phys_footprint, query_pressure, spare_headroom,
    spare_reserve_bytes,
};
use super::ledger::{
    Charge, ClaimClass, ClaimId, ClaimRank, ClaimSpec, FreeOutcome, FreePool, FreeResult, Ledger,
    LedgerSnapshot, Need, NeedTiming, ReachClass, Returning, VictimSource, WantedChains,
    count_available, decide, take_rights,
};
use super::metrics::{Gap, Metrics, TtftParts};
use crate::engine::scheduler::{SchedulerCounterSnapshot, SchedulerCounters};

const MIB: u64 = 1 << 20;
/// Splash `MemoryStatusReporter`'s decision log length.
const DECISIONS_KEPT: usize = 64;
/// Splash `supervision::kStartRetryWindow` and `kStartupMemoryRecoveryPoll`.
pub const START_RETRY_SECONDS: f64 = 30.0;
pub const START_POLL_SECONDS: f64 = 1.0;

/// The counters `charged` is made of: MLX active and free-pool bytes, and
/// the paged pools registered with the cache-limit coordinator, which sit
/// outside MLX.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub active: u64,
    pub pools: u64,
    pub cache: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostSample {
    pub memory: Option<HostMemory>,
    pub pressure: Option<Pressure>,
}

/// What the governor reads and sets outside its books. Every call is made
/// without the governor's mutex.
pub trait GovernorIo: Send + Sync {
    fn stats(&self) -> MemoryStats;
    fn host(&self) -> HostSample;
    /// Seconds on a monotonic clock.
    fn now(&self) -> f64;
    fn sleep(&self, seconds: f64);
    fn clear_cache(&self);
    /// MLX's memory limit; returns the previous one.
    fn set_memory_limit(&self, bytes: u64) -> u64;
    fn physical_memory(&self) -> u64;
    /// Process `ri_phys_footprint` in bytes when measurable. Defaults to `None`
    /// so lightweight test/subsystem mocks do not need to supply it.
    fn phys_footprint(&self) -> Option<u64> {
        None
    }
    /// Host `iogpu.wired_limit_mb` in bytes when set (> 0).
    fn iogpu_wired_limit(&self) -> Option<u64> {
        None
    }
}

pub struct SystemIo {
    start: Instant,
}

impl SystemIo {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl GovernorIo for SystemIo {
    fn stats(&self) -> MemoryStats {
        MemoryStats {
            active: crate::array::memory::active_memory_bytes(),
            pools: crate::cache_limit::coordinator().registered_pool_bytes(),
            cache: crate::array::memory::cache_memory_bytes(),
        }
    }

    fn host(&self) -> HostSample {
        let pressure = query_pressure();
        HostSample {
            memory: query_host_memory(pressure),
            pressure,
        }
    }

    fn now(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    fn sleep(&self, seconds: f64) {
        std::thread::sleep(Duration::from_secs_f64(seconds));
    }

    fn clear_cache(&self) {
        crate::array::memory::clear_cache();
    }

    fn set_memory_limit(&self, bytes: u64) -> u64 {
        crate::array::memory::set_memory_limit_bytes(bytes)
    }

    fn physical_memory(&self) -> u64 {
        crate::utils::host::physical_memory().unwrap_or(0)
    }

    fn phys_footprint(&self) -> Option<u64> {
        query_phys_footprint()
    }

    fn iogpu_wired_limit(&self) -> Option<u64> {
        query_iogpu_wired_limit()
    }
}

/// Why an admission was refused (Splash `AllocationFailure`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    /// The limit, or the room claims ranked above hold.
    EngineBudget,
    HostPressure,
    /// Metal returned no buffer for bytes the governor admitted.
    DriverRejected,
    /// A defect: no claim's scope was entered.
    OutsideScope,
}

impl Failure {
    /// Splash `allocationFailureName`.
    pub fn name(failure: Option<Failure>) -> &'static str {
        match failure {
            None => "none",
            Some(Failure::EngineBudget) => "engine memory budget exceeded",
            Some(Failure::HostPressure) => "host memory reserve protected",
            Some(Failure::DriverRejected) => "Metal driver rejected allocation",
            Some(Failure::OutsideScope) => "allocated outside a claim's scope",
        }
    }
}

thread_local! {
    /// The scope's governor (by address), claim, and whether the scheduler
    /// judges its refusals.
    static SCOPE: Cell<Option<(usize, ClaimId, bool)>> = const { Cell::new(None) };
    /// The refusal an allocation under a scheduled lane's scope left for
    /// the scheduler to judge.
    static LANE_DENIAL: Cell<Option<super::allocate::Denial>> = const { Cell::new(None) };
    /// What refused this thread's latest pool load, and the stage it
    /// reached (Splash `RuntimeBootstrapReport`).
    static START_REFUSAL: Cell<Option<(Failure, u8)>> = const { Cell::new(None) };
    /// This thread's allocations are the start's (Splash's start claim).
    static START: Cell<bool> = const { Cell::new(false) };
    static CANCEL: std::cell::RefCell<Option<Arc<AtomicBool>>> =
        const { std::cell::RefCell::new(None) };
}

/// While one lives, a wait for memory on this thread ends when `flag` is
/// set: the whole turn's cancel.
pub struct CancelScope {
    previous: Option<Arc<AtomicBool>>,
    _thread: PhantomData<*const ()>,
}

impl CancelScope {
    pub fn enter(flag: Arc<AtomicBool>) -> Self {
        Self {
            previous: CANCEL.with(|cancel| cancel.replace(Some(flag))),
            _thread: PhantomData,
        }
    }
}

impl Drop for CancelScope {
    fn drop(&mut self) {
        let previous = self.previous.take();
        CANCEL.with(|cancel| *cancel.borrow_mut() = previous);
    }
}

/// While one lives, this thread's allocations are the start's: class
/// `Floor`, one attempt, nothing freed, and a refused one fails its request
/// (Splash's start claim around its runway, arenas and warm-up). It
/// restores the value it replaced.
pub struct StartScope {
    previous: bool,
    _thread: PhantomData<*const ()>,
}

impl StartScope {
    pub fn enter() -> Self {
        Self {
            previous: START.replace(true),
            _thread: PhantomData,
        }
    }
}

impl Drop for StartScope {
    fn drop(&mut self) {
        START.set(self.previous);
    }
}

/// Whether this thread's allocations are the start's.
pub fn starting() -> bool {
    START.get()
}

/// A turn the start runs failed for `failure`: left for the start's retry.
pub fn start_refused(failure: Option<Failure>) {
    if starting()
        && let Some(failure) = failure
    {
        START_REFUSAL.set(Some((failure, START_WARMUP)));
    }
}

/// What failed a turn of the start since the last take.
pub fn take_start_refusal() -> Option<(Failure, u8)> {
    START_REFUSAL.take()
}

/// The turn this thread runs was cancelled.
pub fn cancelled() -> bool {
    CANCEL.with(|cancel| {
        cancel
            .borrow()
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    })
}

/// While one lives, admissions on this thread are for its claim (Splash
/// `MemoryGovernor::Scope`). It restores the scope it replaced.
pub struct Scope {
    previous: Option<(usize, ClaimId, bool)>,
    _thread: PhantomData<*const ()>,
}

impl Scope {
    pub fn enter(claim: ClaimRef<'_>) -> Self {
        Self::enter_with(claim, false)
    }

    /// A scheduled lane's admission or resume (Splash `Engine::admit`): an
    /// allocation under it neither waits nor judges; it leaves its refusal
    /// for the scheduler ([`take_lane_denial`]), which judges it beside the
    /// resident lanes and defers the request.
    pub fn enter_lane(claim: ClaimRef<'_>) -> Self {
        LANE_DENIAL.with(|denial| denial.set(None));
        Self::enter_with(claim, true)
    }

    fn enter_with(claim: ClaimRef<'_>, lane: bool) -> Self {
        let entry = (std::ptr::from_ref(claim.governor) as usize, claim.id, lane);
        Self {
            previous: SCOPE.with(|scope| scope.replace(Some(entry))),
            _thread: PhantomData,
        }
    }
}

/// This thread's scope is a scheduled lane's admission or resume.
pub fn scheduler_judges() -> bool {
    SCOPE.with(Cell::get).is_some_and(|(_, _, lane)| lane)
}

/// An allocation under a scheduled lane's scope was refused.
pub fn note_lane_denial(denial: super::allocate::Denial) {
    LANE_DENIAL.with(|slot| slot.set(Some(denial)));
}

/// The refusal the latest allocation under a scheduled lane's scope left.
pub fn take_lane_denial() -> Option<super::allocate::Denial> {
    LANE_DENIAL.with(Cell::take)
}

impl Drop for Scope {
    fn drop(&mut self) {
        SCOPE.with(|scope| scope.set(self.previous));
    }
}

/// A claim that closes when dropped (Splash `ClaimHandle`).
pub struct ClaimHandle<'g> {
    governor: &'g Governor,
    id: ClaimId,
}

impl<'g> ClaimHandle<'g> {
    pub fn id(&self) -> ClaimId {
        self.id
    }

    pub fn claim(&self) -> ClaimRef<'g> {
        ClaimRef {
            governor: self.governor,
            id: self.id,
        }
    }
}

/// An open claim, owned by a [`ClaimHandle`] elsewhere (a request's, or the
/// thread scope's).
#[derive(Clone, Copy)]
pub struct ClaimRef<'g> {
    pub governor: &'g Governor,
    pub id: ClaimId,
}

impl Drop for ClaimHandle<'_> {
    fn drop(&mut self) {
        self.governor.ledger(|ledger| ledger.close(self.id));
    }
}

/// Bytes admitted while the allocation that needs them runs; released
/// when dropped.
pub struct Reservation<'g> {
    governor: &'g Governor,
    bytes: u64,
}

impl<'g> Reservation<'g> {
    /// `bytes` of this reservation (at most all of it) as a reservation of
    /// their own; the books do not move.
    pub fn split_off(&mut self, bytes: u64) -> Reservation<'g> {
        let bytes = bytes.min(self.bytes);
        self.bytes -= bytes;
        Reservation {
            governor: self.governor,
            bytes,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let mut books = self.governor.lock();
            books.reserved = books.reserved.saturating_sub(self.bytes);
            books.retired = books.retired.wrapping_add(1);
        }
    }
}

/// A loaded model's terms: its plan's hard budget and untracked reserve
/// (pipeline + runtime overhead + lane transient), and the bytes of one KV
/// block of its pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelRegistration {
    pub model_id: u64,
    pub hard_budget: u64,
    pub untracked: u64,
    pub page_bytes: u64,
}

/// Unregisters its model when dropped.
pub struct ModelGuard<'g> {
    governor: &'g Governor,
    model_id: u64,
}

impl<'g> ModelGuard<'g> {
    pub fn model_id(&self) -> u64 {
        self.model_id
    }

    pub fn governor(&self) -> &'g Governor {
        self.governor
    }
}

impl Drop for ModelGuard<'_> {
    fn drop(&mut self) {
        self.governor.unregister(self.model_id);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostPass {
    pub target: u64,
    pub result: FreeResult,
}

/// What a control pass did: the host's claim, when one ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlPass {
    pub pass: Option<HostPass>,
}

impl ControlPass {
    /// The host's claim waits for what lands: run the pass again at the
    /// next iteration.
    pub fn again(&self) -> bool {
        self.pass
            .is_some_and(|pass| pass.result.outcome == FreeOutcome::Pending)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostStatus {
    pub measured: bool,
    pub available: u64,
    pub available_reserve: u64,
    pub spare: u64,
    pub spare_reserve: u64,
    pub headroom: u64,
    pub system_pressure: Pressure,
    pub growth_allowed: bool,
    /// Host `iogpu.wired_limit_mb` converted to bytes when set (> 0).
    pub iogpu_wired_limit: Option<u64>,
    /// Process `ri_phys_footprint` in bytes when measurable.
    pub phys_footprint: Option<u64>,
}

/// Splash `MemoryGovernorSnapshot`.
#[derive(Clone, Debug, PartialEq)]
pub struct GovernorSnapshot {
    pub limit: u64,
    pub charged: u64,
    pub headroom: u64,
    /// Critical; else warning while macOS warns or the host is in its
    /// band; else normal.
    pub pressure: Pressure,
    pub denied_reservations: u64,
    pub host: HostStatus,
    pub ledger: LedgerSnapshot,
}

/// A model's accounts (Splash `MemoryLedger::Account`): its KV pool, its
/// GDN and draft states, and its image features. Its thread publishes
/// them; the ledger reads them at each fill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryAccounts {
    pub kv: u64,
    pub states: u64,
    pub embeddings: u64,
}

#[derive(Default)]
struct PublishedAccounts {
    kv: AtomicU64,
    states: AtomicU64,
    embeddings: AtomicU64,
    /// Blocks the model's tracked SSD writes free once they land.
    landing_pages: AtomicU64,
}

/// Splash `ResourceWaitSnapshot` of one model.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResourceWaitStatus {
    pub memory: u32,
    pub concurrency: u32,
    pub suspended: u32,
    pub held_behind_refusal: u32,
    pub draining: bool,
    pub oldest_ms: f64,
}

impl ResourceWaitStatus {
    fn merge(&mut self, other: &Self) {
        self.memory += other.memory;
        self.concurrency += other.concurrency;
        self.suspended += other.suspended;
        self.held_behind_refusal += other.held_behind_refusal;
        self.draining |= other.draining;
        self.oldest_ms = self.oldest_ms.max(other.oldest_ms);
    }
}

/// Splash's engine counters, summed over the registered models and the
/// process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub replans: u64,
    pub resource_suspensions: u64,
    pub resource_resumptions: u64,
    pub resource_timeouts: u64,
    pub capacity_exhausted: u64,
    pub metal_out_of_memory: u64,
    pub publications_refused: u64,
}

/// A model's DFlash2 states (Splash `Engine` counters, `CacheLookupSnapshot`
/// `lazyJunctions` and `StateCacheSnapshot`), as its thread last published
/// them; summed over the models in the status.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DFlash2StateStatus {
    pub checkpoint_publications: u64,
    pub replay_state_publications: u64,
    pub junction_materializations: u64,
    pub checkpoint_publication_failures: u64,
    pub replay_state_publication_failures: u64,
    pub junction_materialization_failures: u64,
    pub deduplicated_state_publications: u64,
    pub recycled_state_publications: u64,
    pub checkpoint_retirements: u64,
    pub lazy_junctions: u64,
    pub checkpoint_evictions: u64,
    pub evictions: u64,
    pub entries: u64,
    pub bytes: u64,
    pub checkpoint_entries: u64,
    pub checkpoint_bytes: u64,
    pub in_use: u64,
    pub disk_entries: u64,
    pub disk_bytes: u64,
    pub offloads: u64,
    pub offload_failures: u64,
    pub invalidations: u64,
    pub disk_promotions: u64,
    pub disk_promotions_skipped: u64,
    pub disk_state_publications: u64,
    pub disk: DFlash2DiskStatus,
}

/// The SSD tier a model keeps its states on (Splash `/status` `disk`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum DiskMode {
    #[default]
    Off,
    Temp,
    Persistent,
}

impl DiskMode {
    pub fn name(self) -> &'static str {
        match self {
            DiskMode::Off => "off",
            DiskMode::Temp => "temp",
            DiskMode::Persistent => "persistent",
        }
    }
}

/// Splash `/status` `disk`: the tier's mode and limits, the states it took
/// back at load, and its write-behind (`WriteBehindSnapshot`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DFlash2DiskStatus {
    pub mode: DiskMode,
    pub limit_bytes: u64,
    pub held_bytes: u64,
    pub taken_back: u64,
    pub write_behind_waiting: u64,
    pub write_behind_durable: u64,
    pub write_behind_unneeded: u64,
    pub write_behind_refused: u64,
}

impl DFlash2StateStatus {
    fn merge(&mut self, other: &Self) {
        self.checkpoint_publications += other.checkpoint_publications;
        self.replay_state_publications += other.replay_state_publications;
        self.junction_materializations += other.junction_materializations;
        self.checkpoint_publication_failures += other.checkpoint_publication_failures;
        self.replay_state_publication_failures += other.replay_state_publication_failures;
        self.junction_materialization_failures += other.junction_materialization_failures;
        self.deduplicated_state_publications += other.deduplicated_state_publications;
        self.recycled_state_publications += other.recycled_state_publications;
        self.checkpoint_retirements += other.checkpoint_retirements;
        self.lazy_junctions += other.lazy_junctions;
        self.checkpoint_evictions += other.checkpoint_evictions;
        self.evictions += other.evictions;
        self.entries += other.entries;
        self.bytes += other.bytes;
        self.checkpoint_entries += other.checkpoint_entries;
        self.checkpoint_bytes += other.checkpoint_bytes;
        self.in_use += other.in_use;
        self.disk_entries += other.disk_entries;
        self.disk_bytes += other.disk_bytes;
        self.offloads += other.offloads;
        self.offload_failures += other.offload_failures;
        self.invalidations += other.invalidations;
        self.disk_promotions += other.disk_promotions;
        self.disk_promotions_skipped += other.disk_promotions_skipped;
        self.disk_state_publications += other.disk_state_publications;
        let (disk, theirs) = (&mut self.disk, &other.disk);
        disk.mode = disk.mode.max(theirs.mode);
        disk.limit_bytes += theirs.limit_bytes;
        disk.held_bytes += theirs.held_bytes;
        disk.taken_back += theirs.taken_back;
        disk.write_behind_waiting += theirs.write_behind_waiting;
        disk.write_behind_durable += theirs.write_behind_durable;
        disk.write_behind_unneeded += theirs.write_behind_unneeded;
        disk.write_behind_refused += theirs.write_behind_refused;
    }
}

struct ModelEntry {
    id: u64,
    hard_budget: u64,
    untracked: u64,
    /// Splash `Engine::resourceEpoch_`: moves at what may end a wait.
    epoch: u64,
    /// Splash `Engine::allocationFailed_`.
    allocation_failed: bool,
    /// Splash `Engine::drainEndMilliseconds_`: resident lanes drain
    /// before admission resumes, until then; 0.0 when unset.
    drain_end: f64,
    /// Splash `resourceSuspensions`.
    suspensions: u64,
    /// Splash `resourceResumptions`.
    resumptions: u64,
    /// Splash `Cache::wanted_`.
    wanted: Arc<WantedChains>,
    /// The next control pass's time (Splash `MemoryControl`'s period).
    next_control: f64,
    /// Splash `MemoryGovernor::nextHostPassMilliseconds_`, per model: a
    /// pass sees only its model's units, so one model's pass must not
    /// spend another's settle time.
    next_host_pass: f64,
    /// Publications a refused claim skipped.
    publications_refused: u64,
    /// A command exhausted Metal memory and the model's caches are not
    /// reset yet.
    gpu_oom: bool,
    /// Splash `metal_out_of_memory` restarts.
    metal_out_of_memory: u64,
    accounts: Arc<PublishedAccounts>,
    /// What the model thread last published.
    waits: ResourceWaitStatus,
    replans: u64,
    /// The model's scheduler, read live (Splash `Status.cpp`
    /// `writeScheduler`, one per engine).
    scheduler: Option<Arc<SchedulerCounters>>,
    /// What the model thread last published.
    dflash2_states: DFlash2StateStatus,
}

/// Every per-model counter or timer a request moves, except `epoch`. The
/// process-wide refusal counters are not in them: another model's requests
/// move those. The published copies (`accounts`, `dflash2_states`) are not
/// here: the warm-up republishes them. `scheduler` is never set by a
/// scratch scheduler. A field a request moves that is added to the model's
/// entry belongs here and in [`Governor::restore_model_books`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelBooks {
    pub metal_out_of_memory: u64,
    pub gpu_oom: bool,
    pub suspensions: u64,
    pub resumptions: u64,
    pub replans: u64,
    pub drain_end: f64,
    pub allocation_failed: bool,
    pub publications_refused: u64,
    pub waits: ResourceWaitStatus,
    pub wanted: Arc<WantedChains>,
    pub next_control: f64,
    pub next_host_pass: f64,
    pub open_claims: usize,
}

/// One model's scheduler as the status reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerStatus {
    pub model_id: u64,
    pub(crate) counters: SchedulerCounterSnapshot,
    pub replans: u64,
}

struct Books {
    models: Vec<ModelEntry>,
    reserved: u64,
    denied: u64,
    system_pressure: Pressure,
    host_rule: HostRule,
    ledger: Ledger,
    /// Reservations dropped so far. A drop between a sample and the lock
    /// leaves its bytes in neither: the caller samples again.
    retired: u64,
    band_waived: bool,
    /// MLX's limit before the first model registered, put back when the
    /// last one leaves.
    limit_before: Option<u64>,
    spare_reserve: u64,
    available_reserve: u64,
    /// Opt-in Darwin `phys_footprint` dual-gate (`MLX_GOVERNOR_PHYS_FOOTPRINT_GATE=1`).
    phys_gate_enabled: bool,
    /// `(base_phys_footprint, base_mlx_resident)` captured on first model
    /// registration so overlapping unified-memory growth is never double-counted.
    phys_baseline: Option<(u64, u64)>,
}

fn phys_footprint_gate_from_env() -> bool {
    std::env::var("MLX_GOVERNOR_PHYS_FOOTPRINT_GATE")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
}

fn mlx_resident_bytes(stats: &MemoryStats) -> u64 {
    stats
        .active
        .saturating_add(stats.pools)
        .saturating_add(stats.cache)
}

impl Books {
    /// The smallest registered hard budget.
    fn limit(&self) -> u64 {
        self.models
            .iter()
            .map(|model| model.hard_budget)
            .min()
            .unwrap_or(u64::MAX)
    }

    fn untracked(&self) -> u64 {
        self.models
            .iter()
            .fold(0u64, |sum, model| sum.saturating_add(model.untracked))
    }

    fn charge(&self, stats: &MemoryStats) -> Charge {
        Charge {
            allocated: stats.active.saturating_add(stats.pools),
            untracked: self.untracked(),
            cache: stats.cache,
        }
    }

    /// Splash `MemoryGovernor::roomBytes`.
    fn room(&self, stats: &MemoryStats) -> u64 {
        self.limit()
            .saturating_sub(self.charge(stats).charged())
            .saturating_sub(self.reserved)
    }

    fn critical(&self) -> bool {
        self.host_rule.level() == Pressure::Critical
    }

    /// Splash `MemoryGovernor::sampleHostRule`.
    fn sample_host_rule(&mut self, host: &HostSample) {
        if let Some(pressure) = host.pressure {
            self.system_pressure = pressure;
        }
        let refused = self.ledger.host_refused_waiting_bytes();
        self.host_rule.sample(
            host.memory.as_ref(),
            self.spare_reserve,
            self.reserved,
            self.system_pressure,
            0,
            refused,
            self.band_waived,
        );
        // A waiver lasts the band it ended.
        if !self.host_rule.constrained() {
            self.band_waived = false;
        }
    }

    fn model(&mut self, id: u64) -> Option<&mut ModelEntry> {
        self.models.iter_mut().find(|model| model.id == id)
    }

    /// MLX collects its free pool at the ledger's limit and waits above it,
    /// less the pools MLX does not see.
    fn apply_memory_limit(&mut self, io: &dyn GovernorIo, pools: u64) {
        if self.models.is_empty() {
            if let Some(before) = self.limit_before.take() {
                io.set_memory_limit(before);
            }
            return;
        }
        let previous = io.set_memory_limit(self.limit().saturating_sub(pools));
        if self.limit_before.is_none() {
            self.limit_before = Some(previous);
        }
    }
}

/// The MLX free pool as the ledger's unsized unit.
struct MlxFreePool<'a> {
    io: &'a dyn GovernorIo,
    untracked: u64,
}

impl FreePool for MlxFreePool<'_> {
    fn charge(&self) -> Charge {
        let stats = self.io.stats();
        Charge {
            allocated: stats.active.saturating_add(stats.pools),
            untracked: self.untracked,
            cache: stats.cache,
        }
    }

    fn clear(&mut self) {
        self.io.clear_cache();
    }
}

/// A whole turn's claim, alone on its model (Splash `Engine::growthClass`
/// of a lone lane reaches what turns use). `request_id` 0: the engine's
/// own.
pub fn whole_turn_spec(request_id: u64) -> ClaimSpec {
    ClaimSpec {
        cls: ClaimClass::InService,
        request_id,
        rank: ClaimRank {
            priority: 1,
            decoding: false,
            completed_tokens: 0,
            earliness: u64::MAX - request_id,
        },
        reach: ReachClass::InUse,
        timing: NeedTiming::CanWait,
    }
}

/// A request id for a claim, from 1, never reused.
pub fn next_request_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn host_spec() -> ClaimSpec {
    ClaimSpec {
        cls: ClaimClass::Host,
        request_id: 0,
        rank: ClaimRank::default(),
        reach: ReachClass::Ordinary,
        timing: NeedTiming::Immediate,
    }
}

pub struct Governor {
    io: Arc<dyn GovernorIo>,
    /// Registered models, read without the mutex.
    registered: AtomicUsize,
    books: Mutex<Books>,
    /// After the books in lock order; never held while taking them.
    metrics: Mutex<Metrics>,
    decisions: Arc<Mutex<VecDeque<String>>>,
}

impl Governor {
    pub fn new(io: Arc<dyn GovernorIo>) -> Self {
        let physical = io.physical_memory();
        let mut ledger = Ledger::new();
        let decisions: Arc<Mutex<VecDeque<String>>> = Arc::default();
        let log = Arc::clone(&decisions);
        ledger.set_decision_log(Arc::new(move |line| {
            info!(target: "mlx_core::memory", "{line}");
            let mut log = log.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if log.len() == DECISIONS_KEPT {
                log.pop_front();
            }
            log.push_back(line.to_string());
        }));
        Self {
            io,
            registered: AtomicUsize::new(0),
            metrics: Mutex::default(),
            decisions,
            books: Mutex::new(Books {
                models: Vec::new(),
                reserved: 0,
                denied: 0,
                system_pressure: Pressure::Normal,
                host_rule: HostRule::default(),
                ledger,
                retired: 0,
                band_waived: false,
                limit_before: None,
                spare_reserve: spare_reserve_bytes(physical),
                available_reserve: available_reserve_bytes(physical),
                phys_gate_enabled: phys_footprint_gate_from_env(),
                phys_baseline: None,
            }),
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_phys_footprint_gate(&self, enabled: bool) {
        self.lock().phys_gate_enabled = enabled;
    }

    fn lock(&self) -> MutexGuard<'_, Books> {
        self.books
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Stats and host sampled outside the books (lock order), then the
    /// books with no reservation retired since the sample: Splash
    /// `MemoryGovernor::tryReserve` reads charged and reserved at one
    /// instant.
    fn sample_locked(&self) -> (MemoryStats, HostSample, MutexGuard<'_, Books>) {
        loop {
            let seen = self.lock().retired;
            let stats = self.io.stats();
            let host = self.io.host();
            let books = self.lock();
            if books.retired == seen {
                return (stats, host, books);
            }
        }
    }

    /// The books, under the mutex. Never count or take units inside.
    pub fn ledger<R>(&self, f: impl FnOnce(&mut Ledger) -> R) -> R {
        f(&mut self.lock().ledger)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    #[doc(hidden)]
    /// Splash `MemoryGovernor`'s constructor checks: charged must fit the
    /// new limit, and macOS must have more than its reserve available. The
    /// "memory plan:" prefix is what the TS layer reads as a load refusal.
    pub fn register_model(&self, model: ModelRegistration) -> Result<ModelGuard<'_>, String> {
        self.try_register(model).map_err(|(_, text)| text)
    }

    fn try_register(&self, model: ModelRegistration) -> Result<ModelGuard<'_>, (Failure, String)> {
        let phys_now = self.io.phys_footprint();
        let (stats, host, mut books) = self.sample_locked();
        let limit = books.limit().min(model.hard_budget);
        let charged = Charge {
            untracked: books.untracked().saturating_add(model.untracked),
            ..books.charge(&stats)
        }
        .charged();
        if charged > limit {
            return Err((
                Failure::EngineBudget,
                format!(
                    "memory plan: existing Metal allocations exceed memory governor limit ({} MiB charged, {} MiB limit)",
                    charged / MIB,
                    limit / MIB
                ),
            ));
        }
        let available = host.memory.map_or(0, |memory| memory.available);
        if available <= books.available_reserve {
            return Err((
                Failure::HostPressure,
                format!(
                    "memory plan: macOS is short of memory ({} MiB available, {} MiB kept for macOS); close memory-heavy applications",
                    available / MIB,
                    books.available_reserve / MIB
                ),
            ));
        }
        if books.models.is_empty()
            && let Some(phys) = phys_now
        {
            books.phys_baseline = Some((phys, mlx_resident_bytes(&stats)));
        }
        let accounts = Arc::new(PublishedAccounts::default());
        books.models.push(ModelEntry {
            id: model.model_id,
            hard_budget: model.hard_budget,
            untracked: model.untracked,
            epoch: 0,
            allocation_failed: false,
            drain_end: 0.0,
            suspensions: 0,
            resumptions: 0,
            wanted: Arc::default(),
            next_control: 0.0,
            next_host_pass: 0.0,
            publications_refused: 0,
            gpu_oom: false,
            metal_out_of_memory: 0,
            accounts: Arc::clone(&accounts),
            waits: ResourceWaitStatus::default(),
            replans: 0,
            scheduler: None,
            dflash2_states: DFlash2StateStatus::default(),
        });
        books
            .ledger
            .set_page_bytes(model.model_id, model.page_bytes);
        let read = |field: fn(&PublishedAccounts) -> &AtomicU64| {
            let accounts = Arc::clone(&accounts);
            Arc::new(move || field(&accounts).load(Ordering::Relaxed))
                as Arc<dyn Fn() -> u64 + Send + Sync>
        };
        books
            .ledger
            .add_account(model.model_id, "kv", read(|accounts| &accounts.kv));
        books
            .ledger
            .add_account(model.model_id, "states", read(|accounts| &accounts.states));
        books.ledger.add_account(
            model.model_id,
            "embeddings",
            read(|accounts| &accounts.embeddings),
        );
        let landing = Arc::clone(&accounts);
        books.ledger.add_returning(
            model.model_id,
            Arc::new(move || Returning {
                landing_pages: u32::try_from(landing.landing_pages.load(Ordering::Relaxed))
                    .unwrap_or(u32::MAX),
                ..Returning::default()
            }),
        );
        self.registered.fetch_add(1, Ordering::AcqRel);
        books.apply_memory_limit(&*self.io, stats.pools);
        Ok(ModelGuard {
            governor: self,
            model_id: model.model_id,
        })
    }

    /// A planned pool load (Splash's start): the model registers, then its
    /// runway of `runway_bytes` is admitted as a Floor claim, by the host's
    /// rule and the limit, while `build` allocates it. A refusal is left for
    /// [`start_under_growth_lock`]'s retry.
    pub fn load_pool<R>(
        &self,
        model: ModelRegistration,
        runway_bytes: u64,
        build: impl FnOnce() -> Result<R, String>,
    ) -> Result<(ModelGuard<'_>, R), String> {
        let refused = |failure: Failure, stage: u8, text: String| {
            START_REFUSAL.with(|refusal| refusal.set(Some((failure, stage))));
            text
        };
        let registration = self
            .try_register(model)
            .map_err(|(failure, text)| refused(failure, START_REGISTER, text))?;
        let floor = self.open(
            ClaimSpec {
                cls: ClaimClass::Floor,
                request_id: 0,
                rank: ClaimRank::default(),
                reach: ReachClass::Ordinary,
                timing: NeedTiming::Immediate,
            },
            model.model_id,
        );
        let _scope = Scope::enter(floor.claim());
        let reservation = self.try_reserve(runway_bytes).map_err(|failure| {
            refused(
                failure,
                START_RUNWAY,
                format!(
                    "memory plan: the KV pool's runway ({} MiB) could not be allocated: {}",
                    runway_bytes / MIB,
                    Failure::name(Some(failure))
                ),
            )
        })?;
        let built = build()?;
        drop(reservation);
        Ok((registration, built))
    }

    fn unregister(&self, model_id: u64) {
        let stats = self.io.stats();
        let mut books = self.lock();
        let Some(at) = books.models.iter().position(|model| model.id == model_id) else {
            return;
        };
        books.models.remove(at);
        books.ledger.remove_model(model_id);
        if books.models.is_empty() {
            books.phys_baseline = None;
        }
        self.registered.fetch_sub(1, Ordering::AcqRel);
        books.apply_memory_limit(&*self.io, stats.pools);
    }

    /// A pool's bytes changed: MLX's limit follows. Call only after the
    /// coordinator's lock is released.
    pub fn pools_changed(&self) {
        if self.registered.load(Ordering::Acquire) == 0 {
            return;
        }
        let stats = self.io.stats();
        self.lock().apply_memory_limit(&*self.io, stats.pools);
    }

    /// This thread's scope claim, when it is one of this governor's.
    pub fn scope_claim(&self) -> Option<ClaimId> {
        SCOPE
            .with(Cell::get)
            .filter(|(governor, _, _)| *governor == std::ptr::from_ref(self) as usize)
            .map(|(_, claim, _)| claim)
    }

    /// Opens a claim for `model`'s allocations (0: no registered model).
    pub fn open(&self, spec: ClaimSpec, model: u64) -> ClaimHandle<'_> {
        ClaimHandle {
            governor: self,
            id: self.ledger(|ledger| ledger.open(spec, model)),
        }
    }

    /// Splash `MemoryGovernor::tryReserve`: `bytes` under the limit, beside
    /// the room claims ranked above the scope's claim hold, if the host's
    /// rule admits them for its class. A refusal is the host's when the
    /// host refuses, and records what the claim lacks.
    pub fn try_reserve(&self, bytes: u64) -> Result<Reservation<'_>, Failure> {
        let Some(claim) = self.scope_claim() else {
            return Err(Failure::OutsideScope);
        };
        let phys_now = self.io.phys_footprint();
        let iogpu_wired_limit = self.io.iogpu_wired_limit();
        let (stats, host, mut books) = self.sample_locked();
        books.sample_host_rule(&host);
        let Some(state) = books.ledger.claim(claim) else {
            return Err(Failure::OutsideScope);
        };
        let (cls, exempt) = (state.spec.cls, state.host_exempt);
        let limit = books.limit();
        let observed = books.charge(&stats).charged();
        let mut effective_observed = observed;
        if books.phys_gate_enabled
            && let Some(phys) = phys_now
        {
            let mlx_now = mlx_resident_bytes(&stats);
            let (base_phys, base_mlx) = *books.phys_baseline.get_or_insert((phys, mlx_now));
            // On unified-memory hosts, MLX allocations also raise Darwin
            // `ri_phys_footprint`. Subtract the shared overlap `min(delta_phys,
            // delta_mlx)` so unified-memory growth is never double-counted,
            // while hidden non-MLX growth (`delta_phys > delta_mlx`) is charged
            // and lazy GPU pages (`delta_phys < delta_mlx`) still obey the
            // full MLX ledger.
            let delta_phys = phys.saturating_sub(base_phys);
            let delta_mlx = mlx_now.saturating_sub(base_mlx);
            let overlap = delta_phys.min(delta_mlx);
            let non_mlx_growth = delta_phys.saturating_sub(overlap);
            effective_observed = observed.saturating_add(non_mlx_growth);
        }
        let effective_limit = iogpu_wired_limit.map_or(limit, |cap| limit.min(cap));
        let requested = books.reserved.checked_add(bytes);
        let phys_wired_ok = match (
            books.phys_gate_enabled,
            phys_now,
            iogpu_wired_limit,
            requested,
        ) {
            (true, Some(phys), Some(cap), Some(req)) => {
                phys.checked_add(req).is_some_and(|total| total <= cap)
            }
            (true, Some(_), Some(_), None) => false,
            _ => true,
        };
        let engine_fits = phys_wired_ok
            && requested.is_some_and(|requested| {
                effective_observed <= effective_limit
                    && requested <= effective_limit - effective_observed
            });
        let held = books.ledger.held_bytes(claim);
        let fits =
            engine_fits && held <= effective_limit - effective_observed - requested.unwrap_or(0);
        let host_admits = books.host_rule.admits(cls, bytes, exempt);
        if !fits || !host_admits {
            let failure = if host_admits {
                Failure::EngineBudget
            } else {
                Failure::HostPressure
            };
            books.denied = books.denied.saturating_add(1);
            books.ledger.refused(
                claim,
                Need {
                    bytes,
                    host_refused: !host_admits,
                    ..Need::default()
                },
            );
            books.ledger.set_failure(claim, failure);
            return Err(failure);
        }
        books.reserved = requested.unwrap_or(books.reserved);
        Ok(Reservation {
            governor: self,
            bytes,
        })
    }

    /// Briefly poll `io.phys_footprint()` after draining MLX's free pool or
    /// reclaiming memory so Darwin/IOGPU asynchronous unpin accounting has a
    /// chance to reflect freed pages before the next admission decision.
    ///
    /// Returns immediately when `before_phys` is `None`, exits as soon as
    /// `phys_footprint` drops below `before`, and bounds total wait at
    /// `IOGPU_UNPIN_SETTLE_MAX_SECONDS` (50 ms).
    pub(crate) fn settle_iogpu_unpin(&self, before_phys: Option<u64>) -> Option<u64> {
        let before = before_phys?;
        let start = self.io.now();
        let mut latest = self.io.phys_footprint()?;
        if latest < before {
            return Some(latest);
        }
        let deadline = start + IOGPU_UNPIN_SETTLE_MAX_SECONDS;
        while self.io.now() < deadline {
            let remaining = deadline - self.io.now();
            let step = remaining.min(IOGPU_UNPIN_SETTLE_POLL_SECONDS);
            if step <= 0.0 {
                break;
            }
            self.io.sleep(step);
            let Some(now_phys) = self.io.phys_footprint() else {
                return Some(latest);
            };
            latest = now_phys;
            if latest < before {
                break;
            }
        }
        Some(latest)
    }

    /// Empties MLX's free pool, which the charge counts although its
    /// buffers hold no live array. True when it held bytes.
    pub fn clear_free_pool(&self) -> bool {
        if self.io.stats().cache == 0 {
            return false;
        }
        let before_phys = self.io.phys_footprint();
        self.io.clear_cache();
        self.settle_iogpu_unpin(before_phys);
        true
    }

    /// Metal returned no buffer for `bytes` the scope's claim was admitted:
    /// a refusal of the same bytes (Splash `allocationAdmission` catching
    /// `MetalAllocationError`).
    pub fn driver_rejected(&self, bytes: u64) {
        let Some(claim) = self.scope_claim() else {
            return;
        };
        let mut books = self.lock();
        books.denied = books.denied.saturating_add(1);
        books.ledger.refused(
            claim,
            Need {
                bytes,
                ..Need::default()
            },
        );
        books.ledger.set_failure(claim, Failure::DriverRejected);
    }

    /// What refused the claim's latest attempt.
    pub fn failure(&self, claim: ClaimId) -> Option<Failure> {
        self.ledger(|ledger| ledger.claim(claim).and_then(|state| state.failure))
    }

    /// The claim's spec, while it is open.
    pub fn spec(&self, claim: ClaimId) -> Option<ClaimSpec> {
        self.ledger(|ledger| ledger.claim(claim).map(|state| state.spec))
    }

    /// The blocks held against an allocation in this thread's scope; 0
    /// outside one, or while no claim waits.
    pub fn held_blocks(&self) -> u32 {
        let Some(claim) = self.scope_claim() else {
            return 0;
        };
        if !self.ledger(|ledger| ledger.claim_waiting()) {
            return 0;
        }
        self.held_pages(claim)
    }

    /// `(limit, charged)` when this thread's scope is a registered model's
    /// claim.
    pub fn scope_budget(&self) -> Option<(u64, u64)> {
        let claim = self.scope_claim()?;
        let stats = self.io.stats();
        let books = self.lock();
        let model = books.ledger.claim(claim)?.model;
        books
            .models
            .iter()
            .any(|entry| entry.id == model)
            .then(|| (books.limit(), books.charge(&stats).charged()))
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn reserved_bytes(&self) -> u64 {
        self.lock().reserved
    }

    /// Seconds on the governor's clock.
    pub fn now(&self) -> f64 {
        self.io.now()
    }

    pub fn sleep(&self, seconds: f64) {
        self.io.sleep(seconds);
    }

    /// The need its scope's refusals recorded, with the caller's in-place
    /// part (Splash `MemoryGovernor::need`).
    pub fn need(&self, claim: ClaimId, in_place: Need) -> Need {
        let refusal = self.ledger(|ledger| {
            ledger
                .claim(claim)
                .map(|state| state.refusal)
                .unwrap_or_default()
        });
        Need {
            bytes: refusal.bytes,
            host_refused: refusal.host_refused,
            ..in_place
        }
    }

    /// Splash `MemoryGovernor::heldPages`: the blocks held against
    /// `claim`'s, beside the room admission grants in-service work now.
    pub fn held_pages(&self, claim: ClaimId) -> u32 {
        let stats = self.io.stats();
        let host = self.io.host();
        let books = self.lock();
        let system = host.pressure.unwrap_or(books.system_pressure);
        let host_room = match host.memory {
            Some(memory) if system == Pressure::Normal => {
                spare_headroom(&memory, books.spare_reserve, books.reserved)
                    .saturating_sub(HOST_MARGIN_BYTES)
            }
            _ => 0,
        };
        books
            .ledger
            .held_pages(claim, books.room(&stats).min(host_room))
    }

    /// Splash `MemoryGovernor::free`: an InService claim the host refused
    /// passes the host once nothing in place meets it.
    pub fn free(
        &self,
        claim: ClaimId,
        need: Need,
        sources: &mut [&mut dyn VictimSource],
    ) -> FreeResult {
        self.free_with(claim, need, None, sources)
    }

    fn free_with(
        &self,
        claim: ClaimId,
        need: Need,
        room: Option<u64>,
        sources: &mut [&mut dyn VictimSource],
    ) -> FreeResult {
        let now = self.io.now();
        let stats = self.io.stats();
        let (inputs, room, exempts, untracked) = {
            let mut books = self.lock();
            books.ledger.set_now(now);
            let inputs = books.ledger.free_inputs(claim, need, books.critical());
            let room = room.unwrap_or_else(|| books.room(&stats));
            (
                inputs,
                room,
                inputs.spec.cls == ClaimClass::InService,
                books.untracked(),
            )
        };
        let mut pool = MlxFreePool {
            io: &*self.io,
            untracked,
        };
        let decision = decide(&inputs, room, &mut pool, sources);
        self.lock().ledger.record_free(&inputs, decision, exempts)
    }

    /// Splash `MemoryGovernor::hostPass`: the host's claim of what the
    /// pass finds, up to `target`, asked with no room.
    fn host_pass(
        &self,
        target: u64,
        critical: bool,
        sources: &mut [&mut dyn VictimSource],
    ) -> FreeResult {
        let before_phys = self.io.phys_footprint();
        let stats = self.io.stats();
        let spec = host_spec();
        let need = Need {
            bytes: target,
            ..Need::default()
        };
        let (inputs, charge, claim) = {
            let mut books = self.lock();
            let inputs = books.ledger.available_inputs(&spec, need, critical);
            let charge = books.charge(&stats);
            (inputs, charge, books.ledger.open(spec, 0))
        };
        let found = count_available(&inputs, 0, charge, sources);
        let mut result = self.free_with(
            claim,
            Need {
                bytes: target.min(found),
                ..Need::default()
            },
            Some(0),
            sources,
        );
        {
            let mut books = self.lock();
            books.ledger.close(claim);
            let waits = take_rights(&spec, &need, critical).waits_for_writes;
            if result.outcome == FreeOutcome::Met
                && result.now_bytes == 0
                && result.later_bytes == 0
            {
                result.outcome = if waits && books.ledger.returning().landing_bytes > 0 {
                    FreeOutcome::Pending
                } else {
                    FreeOutcome::Short
                };
            }
        }
        if result.now_bytes > 0 {
            self.settle_iogpu_unpin(before_phys);
        }
        result
    }

    /// Splash `MemoryGovernor::controlPass` over `model`'s sources, once
    /// the host has settled from that model's last pass. Under critical
    /// pressure: one host claim of the margin plus what host-refused claims
    /// wait for, once per settle time. Otherwise, with a deficit, the host
    /// claim frees the lesser of the margin and the deficit.
    pub fn control_pass(&self, model: u64, sources: &mut [&mut dyn VictimSource]) -> ControlPass {
        let now = self.io.now();
        let host = self.io.host();
        let (target, critical) = {
            let mut books = self.lock();
            books.ledger.set_now(now);
            books.sample_host_rule(&host);
            let critical = books.critical();
            let refused = books.ledger.host_refused_waiting_bytes();
            let Some(next) = books.model(model).map(|entry| entry.next_host_pass) else {
                return ControlPass { pass: None };
            };
            let due = now >= next;
            let mut target = None;
            if critical {
                if due {
                    target = Some(HOST_MARGIN_BYTES.saturating_add(refused));
                    if let Some(entry) = books.model(model) {
                        entry.next_host_pass = now + HOST_SETTLE_SECONDS;
                    }
                }
            } else if due {
                let landing = books.ledger.returning().landing_bytes;
                let deficit = books.host_rule.deficit_bytes(refused, landing);
                if deficit > 0 {
                    target = Some(HOST_MARGIN_BYTES.min(deficit));
                }
            }
            (target, critical)
        };
        let Some(target) = target else {
            return ControlPass { pass: None };
        };
        let result = self.host_pass(target, critical, sources);
        let mut books = self.lock();
        // Only a pass while the host is short can waive the band: one that
        // found nothing to take.
        if books.host_rule.constrained() {
            books.band_waived = result.outcome == FreeOutcome::Short;
        }
        if (result.now_bytes > 0
            || result.later_bytes > 0
            || result.outcome == FreeOutcome::Pending)
            && let Some(entry) = books.model(model)
        {
            entry.next_host_pass = now + HOST_SETTLE_SECONDS;
        }
        ControlPass {
            pass: Some(HostPass { target, result }),
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    /// What the host lacks of M and of what host-refused claims wait for,
    /// beyond what lands, at a fresh sample.
    pub fn deficit_bytes(&self) -> u64 {
        let host = self.io.host();
        let mut books = self.lock();
        books.sample_host_rule(&host);
        let refused = books.ledger.host_refused_waiting_bytes();
        let landing = books.ledger.returning().landing_bytes;
        books.host_rule.deficit_bytes(refused, landing)
    }

    /// Splash `MemoryGovernor::snapshot`: a fresh sample read without
    /// moving the band.
    pub fn snapshot(&self) -> GovernorSnapshot {
        let stats = self.io.stats();
        let host = self.io.host();
        let phys_footprint = self.io.phys_footprint();
        let iogpu_wired_limit = self.io.iogpu_wired_limit();
        let books = self.lock();
        let system = host.pressure.unwrap_or(books.system_pressure);
        let mut rule = books.host_rule;
        rule.sample(
            host.memory.as_ref(),
            books.spare_reserve,
            books.reserved,
            system,
            0,
            books.ledger.host_refused_waiting_bytes(),
            books.band_waived,
        );
        let limit = books.limit();
        let charged = books.charge(&stats).charged();
        let pressure = if rule.level() == Pressure::Critical {
            Pressure::Critical
        } else if rule.constrained() {
            Pressure::Warning
        } else {
            rule.level()
        };
        GovernorSnapshot {
            limit,
            charged,
            headroom: limit.saturating_sub(charged.saturating_add(books.reserved)),
            pressure,
            denied_reservations: books.denied,
            host: HostStatus {
                measured: rule.measured(),
                available: host.memory.map_or(0, |memory| memory.available),
                available_reserve: books.available_reserve,
                spare: host.memory.map_or(0, |memory| memory.spare),
                spare_reserve: books.spare_reserve,
                headroom: rule.headroom(),
                system_pressure: system,
                growth_allowed: rule.admits(ClaimClass::Growth, 0, false),
                iogpu_wired_limit,
                phys_footprint,
            },
            ledger: books.ledger.fill(charged, &[("free_pool", stats.cache)]),
        }
    }

    pub fn registered_models(&self) -> usize {
        self.registered.load(Ordering::Acquire)
    }

    /// Splash `MemoryLedger::poolReleases`.
    pub fn pool_releases(&self) -> u64 {
        self.lock().ledger.pool_releases()
    }

    fn metrics_lock(&self) -> MutexGuard<'_, Metrics> {
        self.metrics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// A request's first tokens went out (Splash
    /// `EngineEventSink::firstTokenParts`).
    pub fn first_tokens(&self, parts: &TtftParts) {
        self.metrics_lock().first_tokens(parts);
    }

    pub fn decode_gap(&self, gap: &Gap) {
        self.metrics_lock().gap(gap);
    }

    pub fn resource_timed_out(&self) {
        let mut metrics = self.metrics_lock();
        metrics.resource_timeouts = metrics.resource_timeouts.saturating_add(1);
    }

    pub fn capacity_exhausted(&self) {
        let mut metrics = self.metrics_lock();
        metrics.capacity_exhausted = metrics.capacity_exhausted.saturating_add(1);
    }

    /// A turn failed `capacity_exhausted` for `failure`. A turn the start
    /// runs is not a request: its failure is left for the start's retry.
    pub fn turn_exhausted(&self, failure: Option<Failure>) {
        if starting() {
            start_refused(failure);
        } else {
            self.capacity_exhausted();
        }
    }

    pub fn metrics(&self) -> Metrics {
        self.metrics_lock().clone()
    }

    /// The last decision-log lines, oldest first.
    pub fn decisions(&self) -> Vec<String> {
        self.decisions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .cloned()
            .collect()
    }

    /// The model thread's accounts, read at the next fill.
    pub fn publish_accounts(&self, model: u64, accounts: MemoryAccounts) {
        let Some(published) = self
            .lock()
            .model(model)
            .map(|entry| Arc::clone(&entry.accounts))
        else {
            return;
        };
        published.kv.store(accounts.kv, Ordering::Relaxed);
        published.states.store(accounts.states, Ordering::Relaxed);
        published
            .embeddings
            .store(accounts.embeddings, Ordering::Relaxed);
    }

    /// The blocks the model thread's tracked SSD writes free once they land
    /// (Splash `Cache::returningOf`), read at each decision.
    pub fn publish_landing_pages(&self, model: u64, pages: u32) {
        if let Some(published) = self
            .lock()
            .model(model)
            .map(|entry| Arc::clone(&entry.accounts))
        {
            published
                .landing_pages
                .store(u64::from(pages), Ordering::Relaxed);
        }
    }

    /// The model thread's DFlash2 states, read by the status.
    pub fn publish_dflash2_states(&self, model: u64, states: DFlash2StateStatus) {
        if let Some(entry) = self.lock().model(model) {
            entry.dflash2_states = states;
        }
    }

    /// The registered models' DFlash2 states, summed.
    pub fn dflash2_states(&self) -> DFlash2StateStatus {
        let books = self.lock();
        let mut states = DFlash2StateStatus::default();
        for entry in &books.models {
            states.merge(&entry.dflash2_states);
        }
        states
    }

    /// The model thread's waits and replans, as its last pass left them.
    pub fn publish_waits(&self, model: u64, waits: ResourceWaitStatus, replans: u64) {
        if let Some(entry) = self.lock().model(model) {
            entry.waits = waits;
            entry.replans = replans;
        }
    }

    /// The registered models' waits, merged.
    pub fn resource_waits(&self) -> ResourceWaitStatus {
        let books = self.lock();
        let mut waits = ResourceWaitStatus::default();
        for entry in &books.models {
            waits.merge(&entry.waits);
        }
        waits
    }

    pub fn counters(&self) -> Counters {
        let mut counters = {
            let books = self.lock();
            books
                .models
                .iter()
                .fold(Counters::default(), |sum, entry| Counters {
                    replans: sum.replans + entry.replans,
                    resource_suspensions: sum.resource_suspensions + entry.suspensions,
                    resource_resumptions: sum.resource_resumptions + entry.resumptions,
                    metal_out_of_memory: sum.metal_out_of_memory + entry.metal_out_of_memory,
                    publications_refused: sum.publications_refused + entry.publications_refused,
                    ..sum
                })
        };
        let metrics = self.metrics_lock();
        counters.resource_timeouts = metrics.resource_timeouts;
        counters.capacity_exhausted = metrics.capacity_exhausted;
        counters
    }

    /// Narrow, zero-syscall snapshot of the governor's per-turn delta counters:
    /// `(Counters, denied_reservations, DFlash2StateStatus)`.
    ///
    /// Locks `books` once and `metrics` once without invoking any `GovernorIo`
    /// methods (`stats`, `host`, `phys_footprint`, `iogpu_wired_limit`) or
    /// cloning decision logs / scheduler vectors.
    pub fn turn_counters_snapshot(&self) -> (Counters, u64, DFlash2StateStatus) {
        let (mut counters, denied_reservations, dflash2_states) = {
            let books = self.lock();
            let mut counters = Counters::default();
            let mut dflash2_states = DFlash2StateStatus::default();
            for entry in &books.models {
                counters.replans += entry.replans;
                counters.resource_suspensions += entry.suspensions;
                counters.resource_resumptions += entry.resumptions;
                counters.metal_out_of_memory += entry.metal_out_of_memory;
                counters.publications_refused += entry.publications_refused;
                dflash2_states.merge(&entry.dflash2_states);
            }
            (counters, books.denied, dflash2_states)
        };
        let metrics = self.metrics_lock();
        counters.resource_timeouts = metrics.resource_timeouts;
        counters.capacity_exhausted = metrics.capacity_exhausted;
        (counters, denied_reservations, dflash2_states)
    }

    /// The model's scheduler counters, read by the status until the model
    /// unregisters.
    pub fn register_scheduler(&self, model: u64, counters: Arc<SchedulerCounters>) {
        if let Some(entry) = self.lock().model(model) {
            entry.scheduler = Some(counters);
        }
    }

    /// Each registered model's scheduler, in registration order.
    pub fn schedulers(&self) -> Vec<SchedulerStatus> {
        let registered: Vec<(u64, Arc<SchedulerCounters>, u64)> = {
            let books = self.lock();
            books
                .models
                .iter()
                .filter_map(|entry| {
                    entry
                        .scheduler
                        .as_ref()
                        .map(|counters| (entry.id, Arc::clone(counters), entry.replans))
                })
                .collect()
        };
        registered
            .into_iter()
            .map(|(model_id, counters, replans)| SchedulerStatus {
                model_id,
                counters: counters.snapshot(),
                replans,
            })
            .collect()
    }

    /// The model's wait epoch.
    pub fn epoch(&self, model: u64) -> u64 {
        self.lock().model(model).map_or(0, |entry| entry.epoch)
    }

    /// Splash `Engine::signalResourceProgress`.
    pub fn signal_progress(&self, model: u64) {
        if let Some(entry) = self.lock().model(model) {
            entry.epoch = entry.epoch.saturating_add(1);
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn allocation_failed(&self, model: u64) -> bool {
        self.lock()
            .model(model)
            .is_some_and(|entry| entry.allocation_failed)
    }

    pub fn note_allocation_failed(&self, model: u64) {
        if let Some(entry) = self.lock().model(model) {
            entry.allocation_failed = true;
        }
    }

    /// Splash `Engine::suspendForGrowth`, after the lane was vacated: the
    /// resident lanes drain for the wait limit before admission resumes,
    /// and a limit the host did not set counts as a failure the drain
    /// waits out. The epoch does not move.
    pub fn lane_suspended(&self, model: u64, now: f64, failure: Option<Failure>) {
        if let Some(entry) = self.lock().model(model) {
            entry.drain_end = now + super::wait::RESOURCE_WAIT_SECONDS;
            entry.allocation_failed = failure != Some(Failure::HostPressure);
            entry.suspensions = entry.suspensions.saturating_add(1);
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    /// Splash `resourceSuspensions` of the model.
    pub fn suspensions(&self, model: u64) -> u64 {
        self.lock()
            .model(model)
            .map_or(0, |entry| entry.suspensions)
    }

    /// A suspended lane resumed (Splash `resourceResumptions`).
    pub fn lane_resumed(&self, model: u64) {
        if let Some(entry) = self.lock().model(model) {
            entry.resumptions = entry.resumptions.saturating_add(1);
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn resumptions(&self, model: u64) -> u64 {
        self.lock()
            .model(model)
            .map_or(0, |entry| entry.resumptions)
    }

    /// Splash `Cache::setWantedChains`: the chains the model's requests
    /// without a lane restore once they start.
    pub fn set_wanted_chains(&self, model: u64, wanted: WantedChains) {
        if let Some(entry) = self.lock().model(model) {
            entry.wanted = Arc::new(wanted);
        }
    }

    pub fn wanted_chains(&self, model: u64) -> Arc<WantedChains> {
        self.lock()
            .model(model)
            .map_or_else(Arc::default, |entry| Arc::clone(&entry.wanted))
    }

    /// The drain ends once no lane is suspended.
    pub fn end_drain(&self, model: u64) {
        if let Some(entry) = self.lock().model(model) {
            entry.drain_end = 0.0;
        }
    }

    /// Splash `Engine::drainingForRecovery`: a drain set by a suspension
    /// lasts while `lanes` (some lane exists) and the failure stands or
    /// the host refuses growth; it ends at its time.
    pub fn draining_for_recovery(&self, model: u64, now: f64, lanes: bool) -> bool {
        let mut books = self.lock();
        let growth = books.host_rule.admits(ClaimClass::Growth, 0, false);
        let Some(entry) = books.model(model) else {
            return false;
        };
        if entry.drain_end > 0.0 && now >= entry.drain_end {
            entry.drain_end = 0.0;
        }
        entry.drain_end > 0.0 && lanes && (entry.allocation_failed || !growth)
    }

    /// A lane gave its memory back (Splash `Engine::release`): what failed
    /// for want of it may fit now.
    pub fn lane_released(&self, model: u64) {
        if let Some(entry) = self.lock().model(model) {
            entry.allocation_failed = false;
            entry.epoch = entry.epoch.saturating_add(1);
        }
    }

    pub fn is_registered(&self, model: u64) -> bool {
        model != 0 && self.lock().models.iter().any(|entry| entry.id == model)
    }

    /// The host is short or macOS warns: the model threads run their
    /// control pass (Splash `MemoryPressureMonitor`).
    pub fn needs_control(&self) -> bool {
        if self.registered.load(Ordering::Acquire) == 0 {
            return false;
        }
        let host = self.io.host();
        let mut books = self.lock();
        books.sample_host_rule(&host);
        let refused = books.ledger.host_refused_waiting_bytes();
        let landing = books.ledger.returning().landing_bytes;
        books.system_pressure != Pressure::Normal
            || books.host_rule.deficit_bytes(refused, landing) > 0
    }

    /// Whether `model`'s control pass is due: once per monitor period, or
    /// at once when `forced`. The pass's own host passes keep their settle
    /// time.
    pub fn control_due(&self, model: u64, forced: bool) -> bool {
        let now = self.io.now();
        let mut books = self.lock();
        let Some(entry) = books.model(model) else {
            return false;
        };
        if !forced && now < entry.next_control {
            return false;
        }
        entry.next_control = now + super::monitor::MONITOR_PERIOD_SECONDS;
        true
    }

    /// Whether `model`'s periodic control pass is currently due, without
    /// advancing `next_control`. Used by speculative submit-ahead paths to
    /// defer maintenance until after the current token is drained and known
    /// non-terminal.
    pub fn is_control_due(&self, model: u64) -> bool {
        let now = self.io.now();
        self.lock()
            .model(model)
            .is_some_and(|entry| now >= entry.next_control)
    }

    /// The last pass waits for what lands: the next one runs at once.
    pub fn control_again(&self, model: u64) {
        if let Some(entry) = self.lock().model(model) {
            entry.next_control = 0.0;
        }
    }

    pub fn publication_refused(&self, model: u64) {
        if let Some(entry) = self.lock().model(model) {
            entry.publications_refused = entry.publications_refused.saturating_add(1);
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn publications_refused(&self, model: u64) -> u64 {
        self.lock()
            .model(model)
            .map_or(0, |entry| entry.publications_refused)
    }

    /// A command of `model` exhausted Metal memory: its caches reset at the
    /// model thread's next pass.
    pub fn note_gpu_oom(&self, model: u64) {
        if let Some(entry) = self.lock().model(model) {
            entry.gpu_oom = true;
        }
    }

    /// Takes the note; a taken note counts one reset.
    pub fn take_gpu_oom(&self, model: u64) -> bool {
        let mut books = self.lock();
        let Some(entry) = books.model(model) else {
            return false;
        };
        let noted = std::mem::take(&mut entry.gpu_oom);
        if noted {
            entry.metal_out_of_memory = entry.metal_out_of_memory.saturating_add(1);
        }
        noted
    }

    /// The books a request of `model` can move, as numbers.
    pub fn model_books(&self, model: u64) -> ModelBooks {
        let mut books = self.lock();
        let open_claims = books.ledger.open_claims(model);
        let mut out = ModelBooks {
            open_claims,
            ..ModelBooks::default()
        };
        if let Some(entry) = books.model(model) {
            out.metal_out_of_memory = entry.metal_out_of_memory;
            out.gpu_oom = entry.gpu_oom;
            out.suspensions = entry.suspensions;
            out.resumptions = entry.resumptions;
            out.replans = entry.replans;
            out.drain_end = entry.drain_end;
            out.allocation_failed = entry.allocation_failed;
            out.publications_refused = entry.publications_refused;
            out.waits = entry.waits;
            out.wanted = Arc::clone(&entry.wanted);
            out.next_control = entry.next_control;
            out.next_host_pass = entry.next_host_pass;
        }
        out
    }

    /// Writes `books` back as `model`'s, all but its open claims (the
    /// ledger's). The epoch keeps moving: a wait only needs it to differ.
    pub fn restore_model_books(&self, model: u64, books: &ModelBooks) {
        let mut guard = self.lock();
        let Some(entry) = guard.model(model) else {
            return;
        };
        entry.metal_out_of_memory = books.metal_out_of_memory;
        entry.gpu_oom = books.gpu_oom;
        entry.suspensions = books.suspensions;
        entry.resumptions = books.resumptions;
        entry.replans = books.replans;
        entry.drain_end = books.drain_end;
        entry.allocation_failed = books.allocation_failed;
        entry.publications_refused = books.publications_refused;
        entry.waits = books.waits;
        entry.wanted = Arc::clone(&books.wanted);
        entry.next_control = books.next_control;
        entry.next_host_pass = books.next_host_pass;
    }

    /// The accounts `model`'s thread last published.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn published_accounts(&self, model: u64) -> Option<MemoryAccounts> {
        let published = self
            .lock()
            .model(model)
            .map(|entry| Arc::clone(&entry.accounts))?;
        Some(MemoryAccounts {
            kv: published.kv.load(Ordering::Relaxed),
            states: published.states.load(Ordering::Relaxed),
            embeddings: published.embeddings.load(Ordering::Relaxed),
        })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn metal_out_of_memory(&self, model: u64) -> u64 {
        self.lock()
            .model(model)
            .map_or(0, |entry| entry.metal_out_of_memory)
    }
}

/// The stages a start reaches, in order (Splash `RuntimeResourceStage`).
const START_REGISTER: u8 = 1;
const START_RUNWAY: u8 = 2;
pub const START_WARMUP: u8 = 3;

/// Splash `StartupRetryWindow`: a start the host or the Metal driver
/// refused is retried for 30 s from its first refusal, and again from a
/// refusal at a later stage; one the engine's budget refused fails at once.
#[derive(Default)]
pub struct StartupRetryWindow {
    deadline: Option<f64>,
    stage: u8,
    logged: bool,
}

impl StartupRetryWindow {
    /// Whether the start refused `refusal` at `now` is retried.
    pub fn retry(&mut self, refusal: Option<(Failure, u8)>, now: f64, text: &str) -> bool {
        let Some((failure, stage)) = refusal else {
            return false;
        };
        if !matches!(failure, Failure::HostPressure | Failure::DriverRejected) {
            return false;
        }
        if self.deadline.is_none() || stage > self.stage {
            self.deadline = Some(now + START_RETRY_SECONDS);
            self.stage = stage;
        }
        if self.deadline.is_some_and(|deadline| now >= deadline) {
            return false;
        }
        if !self.logged {
            warn!("Waiting for sufficient available memory to start: {text}");
            self.logged = true;
        }
        true
    }
}

/// A pool load's start (Splash's bootstrap retried by
/// `StartupRetryWindow`): each attempt runs inside the process-wide
/// pool-growth lock, and the wait between attempts outside it, so the
/// other models' pools grow and shrink meanwhile.
pub fn start_under_growth_lock<R>(
    governor: &Governor,
    mut attempt: impl FnMut() -> napi::Result<R>,
) -> napi::Result<R> {
    let mut window = StartupRetryWindow::default();
    loop {
        START_REFUSAL.with(|refusal| refusal.set(None));
        let result = {
            let _growth = crate::cache_limit::pool_growth_lock()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            attempt()
        };
        let error = match result {
            Ok(started) => return Ok(started),
            Err(error) => error,
        };
        let refusal = START_REFUSAL.with(Cell::take);
        if !window.retry(refusal, governor.now(), &error.reason) {
            return Err(error);
        }
        governor.sleep(START_POLL_SECONDS);
    }
}

impl crate::transformer::paged_kv_cache_adapter::PoolAdmission for &'static Governor {
    fn admit_grow(&self, bytes: u64, grow: &mut dyn FnMut() -> Result<bool, String>) -> bool {
        let reservation = match self.try_reserve(bytes) {
            Ok(reservation) => reservation,
            Err(Failure::OutsideScope) => {
                tracing::error!(
                    target: "mlx_core::memory",
                    "logic: memory was allocated outside a claim's scope ({} MiB)",
                    bytes / MIB
                );
                return false;
            }
            Err(_) => return false,
        };
        let grew = match grow() {
            Ok(grew) => grew,
            Err(error) => {
                warn!(target: "mlx_core::memory", "{error}");
                self.driver_rejected(bytes);
                false
            }
        };
        drop(reservation);
        grew
    }

    fn held_blocks(&self) -> u32 {
        Governor::held_blocks(self)
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod harness;
