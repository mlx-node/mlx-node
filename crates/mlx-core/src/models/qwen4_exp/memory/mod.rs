//! Gate each weight allocation against live system headroom; the memory plan
//! sizes the store. Preserve room for other applications and transient work.

pub use crate::utils::host::HostMemory;
use napi::{Error, Result};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

pub const FREE_CACHE_BYTES: u64 = 512 << 20;
pub const WORKING_BYTES: u64 = 4 << 30;

#[derive(Clone, Debug)]
pub struct Plan {
    pub budget: u64,
    pub hot_bytes: u64,
    pub available_bytes: Option<u64>,
    pub physical_bytes: Option<u64>,
    /// Shared with the model handle's clone: banks installed on the model
    /// thread after load (the MTP expert banks) publish their bytes here so
    /// `residencyInfo` reports what is actually pinned.
    pub resident_bank_bytes: Arc<AtomicU64>,
    /// Shared partial-slot capacity, or the expert count at full direct
    /// identity residency.
    pub partial_expert_slots: usize,
    /// Every routed expert has an anonymous direct-GGUF bank at identity
    /// capacity.
    pub direct: bool,
    /// A full-bank refusal selected partial slots under the direct gate.
    pub partial_direct_gate: bool,
    /// Anonymous bytes allocated for direct expert banks.
    pub direct_bytes: u64,
    /// Routed layers in the direct fill schedule.
    pub direct_layers: usize,
    /// Bytes of direct banks the host could hold beside everything that
    /// stays anonymous when the residency was chosen (`bank_gate`).
    pub bank_budget: u64,
    /// `HostMemory::non_reclaimable` when the residency was chosen.
    pub live_non_reclaimable: u64,
    /// The host read behind `live_non_reclaimable` and `bank_budget`.
    pub host: Option<HostMemory>,
    /// What the plan holds beside the experts when the residency was chosen.
    pub anonymous_need: u64,
    /// This process's MLX active plus cache bytes when the residency was
    /// chosen.
    pub self_mlx_bytes: u64,
}

impl Plan {
    pub fn use_direct_turn_floor(&self) -> bool {
        self.direct || self.partial_direct_gate
    }
}

/// Room the direct-bank decision keeps between its need and physical RAM for
/// other processes that allocate during a pass. A refusal selects bounded
/// partial slots instead of allocating the full identity bank set.
pub const DIRECT_MARGIN: u64 = 4 << 30;
/// Minimum free plus file-cache memory during a direct-gated turn. The load
/// gate owns admission; this floor only refuses growth near the kernel's
/// critical level.
pub const DIRECT_TURN_FLOOR: u64 = 2 << 30;

#[cfg(any(test, feature = "test-hooks"))]
pub const FIXTURE_HOST_ENV: &str = "MLX_QWEN4_FIXTURE_HOST";

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_HOST: std::cell::Cell<Option<HostMemory>> =
        const { std::cell::Cell::new(None) };
    /// Anonymous bytes every read of the scoped host adds for the next read.
    static TEST_HOST_DRIFT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Optional explicit override for [`ignores_other_apps_host_memory`] in tests.
    static TEST_IGNORE_OTHER_APPS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct TestIgnoreOtherAppsGuard(Option<bool>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for TestIgnoreOtherAppsGuard {
    fn drop(&mut self) {
        TEST_IGNORE_OTHER_APPS.with(|cell| cell.set(self.0));
    }
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_ignore_other_apps_host_memory(enabled: bool) -> TestIgnoreOtherAppsGuard {
    TestIgnoreOtherAppsGuard(TEST_IGNORE_OTHER_APPS.with(|cell| cell.replace(Some(enabled))))
}

/// On live macOS Metal, guard only against our own process/device working-set
/// budget and do not subtract other apps' host memory consumption — let macOS
/// handle system memory pressure and compression.
///
/// In unit tests that inject a synthetic `TEST_HOST` without an explicit
/// [`scoped_ignore_other_apps_host_memory`] override, preserve host-gate
/// enforcement so existing host-gate / promotion state-machine tests keep
/// exercising both branches deterministically.
#[inline]
pub fn ignores_other_apps_host_memory() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        if let Some(override_val) = TEST_IGNORE_OTHER_APPS.with(std::cell::Cell::get) {
            return override_val;
        }
        if TEST_HOST.with(|host| host.get().is_some())
            || std::env::var_os(FIXTURE_HOST_ENV).is_some()
        {
            return false;
        }
    }
    cfg!(target_os = "macos") && crate::accelerator::host_has_metal()
}

/// Our own process's active + freelist MLX memory plus registered pools
/// (KV pools and, on unified memory, host-pinned PLE buffers via `register_host_pool`).
pub(super) fn self_mlx_memory_bytes() -> u64 {
    let active = crate::array::memory::get_active_memory().max(0.0) as u64;
    let cache = crate::array::memory::get_cache_memory().max(0.0) as u64;
    let pools = crate::cache_limit::coordinator().registered_pool_bytes();
    active.saturating_add(cache).saturating_add(pools)
}

/// Our own process's live (non-freelist) MLX active memory plus registered pools
/// (KV pools and, on unified memory, host-pinned PLE buffers via `register_host_pool`).
pub(super) fn self_active_and_pool_bytes() -> u64 {
    let active = crate::array::memory::get_active_memory().max(0.0) as u64;
    let pools = crate::cache_limit::coordinator().registered_pool_bytes();
    active.saturating_add(pools)
}

fn admit_self_budget(bytes: u64, label: &str) -> Result<()> {
    let host = host_memory()?;
    let budget = host.physical.saturating_sub(DIRECT_MARGIN);
    // Unified-memory pinned PLE buffers are already accounted inside
    // `coordinator().registered_pool_bytes()` via `register_host_pool`.
    let mut own = self_mlx_memory_bytes();
    if own.saturating_add(bytes) > budget {
        let cache = crate::array::memory::cache_memory_bytes();
        if cache > 0 {
            let shortfall = own.saturating_add(bytes).saturating_sub(budget);
            if shortfall >= cache || crate::accelerator::cuda_ops_available() {
                crate::array::memory::clear_cache();
            } else {
                crate::array::memory::trim_cache(cache.saturating_sub(shortfall));
            }
            own = self_mlx_memory_bytes();
            if own.saturating_add(bytes) > budget && crate::array::memory::cache_memory_bytes() > 0
            {
                crate::array::memory::clear_cache();
                own = self_mlx_memory_bytes();
            }
        }
    }
    if own.saturating_add(bytes) > budget {
        let headroom = budget.saturating_sub(own);
        return Err(Error::from_reason(format!(
            "{label}: requested {:.1} GiB, process budget leaves {:.1} GiB beside {:.1} GiB MLX memory and a {:.0} GiB margin",
            bytes as f64 / (1u64 << 30) as f64,
            headroom as f64 / (1u64 << 30) as f64,
            own as f64 / (1u64 << 30) as f64,
            DIRECT_MARGIN as f64 / (1u64 << 30) as f64,
        )));
    }
    Ok(())
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct TestHostGuard(Option<HostMemory>, u64);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for TestHostGuard {
    fn drop(&mut self) {
        TEST_HOST.with(|host| host.set(self.0));
        TEST_HOST_DRIFT.with(|drift| drift.set(self.1));
    }
}

/// A constrained host whose tiny direct fixtures fit the unchanged reserves.
#[cfg(any(test, feature = "test-hooks"))]
pub fn fixture_host() -> HostMemory {
    HostMemory {
        physical: 16 << 30,
        free: 8 << 30,
        file: 4 << 30,
        anonymous: 1 << 30,
        purgeable: 0,
        wired: 2 << 30,
        compressor: 1 << 30,
        ..HostMemory::default()
    }
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_test_host(host: HostMemory) -> TestHostGuard {
    scoped_drifting_test_host(host, 0)
}

/// A scoped host whose anonymous pages grow by `drift` after every read, so
/// two reads never agree.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_drifting_test_host(host: HostMemory, drift: u64) -> TestHostGuard {
    TestHostGuard(
        TEST_HOST.with(|current| current.replace(Some(host))),
        TEST_HOST_DRIFT.with(|current| current.replace(drift)),
    )
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_fixture_host() -> TestHostGuard {
    scoped_test_host(fixture_host())
}

#[cfg(any(test, feature = "test-hooks"))]
fn test_host_override() -> Option<HostMemory> {
    TEST_HOST
        .with(|host| {
            let current = host.get()?;
            let drift = TEST_HOST_DRIFT.with(std::cell::Cell::get);
            if drift > 0 {
                host.set(Some(HostMemory {
                    anonymous: current.anonymous.saturating_add(drift),
                    ..current
                }));
            }
            Some(current)
        })
        .or_else(|| std::env::var_os(FIXTURE_HOST_ENV).map(|_| fixture_host()))
}

/// The device a load plans against; a fixture-host child gets the working set
/// of [`fixture_host`], not the runner's.
pub fn live_memory() -> Option<crate::engine::memory_plan::LiveMemory> {
    let live = if let Some(live) = crate::engine::memory_plan::live_memory() {
        live
    } else if !crate::accelerator::host_has_metal() && crate::accelerator::host_has_cuda() {
        #[cfg(any(test, feature = "test-hooks"))]
        if crate::engine::memory_plan::LIVE_MEMORY_UNREADABLE.with(std::cell::Cell::get) {
            return None;
        }
        let working_set_bytes = crate::accelerator::caps().total_device_bytes;
        if working_set_bytes == 0 {
            return None;
        }
        let mut active_bytes = 0u64;
        // SAFETY: the probe writes one u64 through a valid pointer and reports
        // failure through its return code.
        if unsafe { mlx_sys::mlx_get_active_memory(&mut active_bytes) } != 0 {
            return None;
        }
        crate::engine::memory_plan::LiveMemory {
            working_set_bytes,
            active_bytes,
            registered_pool_bytes: crate::cache_limit::coordinator().registered_pool_bytes(),
        }
    } else {
        return None;
    };
    #[cfg(any(test, feature = "test-hooks"))]
    if std::env::var_os(FIXTURE_HOST_ENV).is_some() {
        return Some(crate::engine::memory_plan::LiveMemory {
            working_set_bytes: fixture_host().physical / 4 * 3,
            ..live
        });
    }
    Some(live)
}

/// The residency decision as a byte budget for anonymous direct banks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankGate {
    pub bank_budget: u64,
    pub non_reclaimable: u64,
    pub anonymous_need: u64,
}

/// Direct banks fit when physical RAM minus the margin, the host's live
/// non-reclaimable memory and the other anonymous need (dense banks, bounded
/// auxiliary inventory, LRU room and the KV pool) covers the whole bank set.
pub fn bank_gate(host: &HostMemory, anonymous_need: u64, margin: u64) -> BankGate {
    bank_gate_beside(host, 0, anonymous_need, margin)
}

/// [`bank_gate`] on a host that already holds `own` bytes of this model:
/// they leave the host's non-reclaimable number first, so the gate reads
/// the host as a load that held none of them did. Under normal macOS memory
/// pressure, other processes' remaining non-purgeable anonymous pages also
/// receive Splash's conservative `spare` compression credit (`<= 25%`, `0`
/// under Warning/Critical or poor compressor ratio).
pub fn bank_gate_beside(host: &HostMemory, own: u64, anonymous_need: u64, margin: u64) -> BankGate {
    let raw_non_reclaimable = host.non_reclaimable().saturating_sub(own);
    // Only credit the *other* processes' remaining anonymous pages, never
    // double-crediting `own`.
    let other_anon = host
        .anonymous
        .saturating_sub(host.purgeable)
        .saturating_sub(own);
    let credit = host.compressible_spare_credit_for(other_anon);
    let non_reclaimable = raw_non_reclaimable.saturating_sub(credit);
    BankGate {
        bank_budget: host
            .physical
            .saturating_sub(margin)
            .saturating_sub(non_reclaimable)
            .saturating_sub(anonymous_need),
        non_reclaimable,
        anonymous_need,
    }
}

/// Record the live host in `plan`: the gates that follow read it, never the
/// plan's sizes. Fixtures and unsupported platforms have no snapshot.
pub fn host_snapshot(plan: &mut Plan) -> Result<()> {
    if !cfg!(any(
        target_os = "macos",
        target_os = "linux",
        target_os = "windows"
    )) {
        return Ok(());
    }
    let host = host_memory()?;
    plan.available_bytes = Some(host.available());
    plan.physical_bytes = Some(host.physical);
    Ok(())
}

/// The host gate of a whole direct bank set the store plan chose: the host
/// must hold `bank_bytes` beside the plan's `anonymous_need` (the fixed
/// weights, the draft banks, the row cache and the KV allowance). A
/// refusal leaves what the host admits in `plan.bank_budget`. Without a host
/// snapshot the gate admits the banks.
pub fn direct_gate(plan: &mut Plan, anonymous_need: u64, bank_bytes: u64) -> Result<()> {
    direct_gate_beside(plan, 0, anonymous_need, bank_bytes)
}

/// [`direct_gate`] read while this model holds `own` bytes of the host
/// (see [`bank_gate_beside`]).
pub(super) fn direct_gate_beside(
    plan: &mut Plan,
    own: u64,
    anonymous_need: u64,
    bank_bytes: u64,
) -> Result<()> {
    let gate = match plan.physical_bytes {
        Some(_) => {
            let host = host_memory()?;
            plan.available_bytes = Some(host.available());
            plan.physical_bytes = Some(host.physical);
            plan.host = Some(host);
            if ignores_other_apps_host_memory() {
                BankGate {
                    bank_budget: host
                        .physical
                        .saturating_sub(DIRECT_MARGIN)
                        .saturating_sub(anonymous_need),
                    non_reclaimable: host.non_reclaimable(),
                    anonymous_need,
                }
            } else {
                bank_gate_beside(&host, own, anonymous_need, DIRECT_MARGIN)
            }
        }
        None => BankGate {
            bank_budget: bank_bytes,
            non_reclaimable: 0,
            anonymous_need,
        },
    };
    plan.bank_budget = gate.bank_budget;
    plan.live_non_reclaimable = gate.non_reclaimable;
    if gate.bank_budget < bank_bytes {
        return Err(Error::from_reason(format!(
            "direct expert banks need {:.1} GiB, the host leaves {:.1} GiB beside {:.1} GiB live memory, {:.1} GiB anonymous need and a {:.0} GiB margin",
            bank_bytes as f64 / (1u64 << 30) as f64,
            gate.bank_budget as f64 / (1u64 << 30) as f64,
            gate.non_reclaimable as f64 / (1u64 << 30) as f64,
            anonymous_need as f64 / (1u64 << 30) as f64,
            DIRECT_MARGIN as f64 / (1u64 << 30) as f64,
        )));
    }
    Ok(())
}

pub fn admit(bytes: u64) -> Result<()> {
    if ignores_other_apps_host_memory() {
        return admit_self_budget(bytes, "Qwen4 cache admission refused");
    }
    if !cfg!(target_os = "macos") && bytes <= super::weights::CACHE_BYTES {
        return Ok(());
    }
    let mut available = available_memory()?;
    let physical = physical_memory()?;
    let ceiling = physical.saturating_mul(3) / 4;
    let reserve = system_reserve(physical);
    if bytes <= ceiling && !fits_with_headroom(bytes, available, reserve) {
        let cache = crate::array::memory::cache_memory_bytes();
        if cache > 0 {
            // Unused allocator buffers must not turn an otherwise admissible SSD
            // read into a failed turn. Reclaim only the shortfall from the
            // freelist first (falling back to a full clear if needed), then
            // obtain fresh pressure/headroom evidence and apply the same limits.
            let shortfall = bytes.saturating_add(reserve).saturating_sub(available);
            if shortfall >= cache || crate::accelerator::cuda_ops_available() {
                crate::array::memory::clear_cache();
            } else {
                crate::array::memory::trim_cache(cache.saturating_sub(shortfall));
            }
            available = available_memory()?;
            if !fits_with_headroom(bytes, available, reserve)
                && crate::array::memory::cache_memory_bytes() > 0
            {
                crate::array::memory::clear_cache();
                available = available_memory()?;
            }
        }
    }
    if bytes > ceiling || !fits_with_headroom(bytes, available, reserve) {
        return Err(Error::from_reason(format!(
            "Qwen4 cache admission refused: requested {:.1} GiB, free/file-backed estimate {:.1} GiB; {:.1} GiB system headroom is required",
            bytes as f64 / (1u64 << 30) as f64,
            available as f64 / (1u64 << 30) as f64,
            system_reserve(physical) as f64 / (1u64 << 30) as f64
        )));
    }
    Ok(())
}

/// Admit one actual direct-residency allocation against the same live-memory
/// budget as the full-bank gate. Unlike slot admission, this does not add the
/// bootstrap system reserve a second time or count banks already allocated by
/// this process as anonymous need.
pub fn admit_direct(bytes: u64) -> Result<()> {
    if ignores_other_apps_host_memory() {
        return admit_self_budget(bytes, "Qwen4 direct residency admission refused");
    }
    let host = host_memory()?;
    let budget = bank_gate(&host, 0, DIRECT_MARGIN).bank_budget;
    if bytes > budget {
        return Err(Error::from_reason(format!(
            "Qwen4 direct residency admission refused: requested {:.1} GiB, the host leaves {:.1} GiB beside {:.1} GiB live memory and a {:.0} GiB margin",
            bytes as f64 / (1u64 << 30) as f64,
            budget as f64 / (1u64 << 30) as f64,
            host.non_reclaimable() as f64 / (1u64 << 30) as f64,
            DIRECT_MARGIN as f64 / (1u64 << 30) as f64,
        )));
    }
    Ok(())
}

/// Reuse a small bounded allocator freelist instead of destroying every
/// temporary Metal buffer at every layer. Also called before cold reads.
pub fn workspace_cache_bytes(physical: Option<u64>) -> u64 {
    // Spend at most half the separately reserved working allowance on reusable
    // buffers. This is derived from the bootstrap device snapshot, not a
    // 128-GiB-machine assumption. Live cold-read admission can reclaim it.
    physical.map_or(FREE_CACHE_BYTES, |bytes| {
        (bytes / 64).min(WORKING_BYTES / 2)
    })
}

pub(super) fn maintain_freelist(physical: Option<u64>) {
    // On CUDA, `clear_cache()` calls `cudaStreamSynchronize + cudaMemPoolTrimTo(0)`
    // (~70 ms stall per hit), while MLX's CudaAllocator already bounds its pool
    // automatically on allocation pressure. On Metal, soft-trim LRU buffers
    // to 75% of the workspace limit instead of nuking the warm working set.
    if crate::accelerator::cuda_ops_available() {
        return;
    }
    let limit = workspace_cache_bytes(physical);
    crate::array::memory::trim_cache_if_above(limit, limit.saturating_mul(3) / 4);
}

pub fn check_growth_headroom(direct_gate: bool) -> Result<()> {
    if ignores_other_apps_host_memory() {
        return Ok(());
    }
    check_growth_headroom_with(&host_memory()?, direct_gate)
}

pub fn check_growth_headroom_with(host: &HostMemory, direct_gate: bool) -> Result<()> {
    let floor = if direct_gate {
        DIRECT_TURN_FLOOR
    } else {
        system_reserve(host.physical)
    };
    if host.available() < floor {
        return Err(Error::from_reason(
            "Qwen4 stopped weight growth to preserve system headroom",
        ));
    }
    Ok(())
}

fn physical_memory() -> Result<u64> {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(host) = test_host_override() {
        return Ok(host.physical);
    }
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    {
        crate::utils::host::physical_memory()
            .ok_or_else(|| Error::from_reason("Cannot read physical memory for Qwen4 residency"))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Ok(crate::utils::host::physical_memory().unwrap_or(0))
    }
}

pub fn system_reserve(physical: u64) -> u64 {
    (physical / 8).clamp(2 << 30, 16 << 30)
}

pub fn fits_with_headroom(bytes: u64, available: u64, reserve: u64) -> bool {
    bytes
        .checked_add(reserve)
        .is_some_and(|need| need <= available)
}

/// How often the bounded active-memory re-poll waits while a reading is
/// still falling, and how many waits it will make.
///
/// MLX's active counter excludes the allocator freelist (see
/// [`check_active_memory_budget`]), so the cache trim cannot lower a flat
/// reading; waiting only helps while another thread is releasing live arrays.
const ACTIVE_MEMORY_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(30);
const ACTIVE_MEMORY_POLL_ATTEMPTS: usize = 3;

/// Re-check the SSD read safety limit: MLX's active bytes within `ceiling`,
/// the memory plan's ceiling less the registered KV pools (MLX's active
/// counter does not see them).
///
/// `active` is live MLX memory. It excludes the allocator freelist on Metal
/// and CUDA, where only freeing array buffers lowers it; `trim_cache` (like
/// `clear_cache` before it) only evicts already-freed buffers and therefore
/// cannot lower the reading. Trim just the shortfall's worth of cache
/// (`cache_bytes - excess`) so the rest of the warm working set survives,
/// then re-check. A reading that is still falling (another thread releasing
/// arrays) is polled at 30 ms for at most 3 attempts; a flat reading is
/// refused immediately instead of paying sleeps the trim cannot help.
pub fn check_active_memory_budget(
    ceiling: u64,
    mut active: impl FnMut() -> f64,
    mut cache_bytes: impl FnMut() -> u64,
    mut trim: impl FnMut(u64) -> u64,
    mut sleep: impl FnMut(std::time::Duration),
) -> Result<()> {
    let limit = ceiling as f64;
    let mut last = active();
    if last <= limit {
        return Ok(());
    }
    let shortfall = (last - limit).ceil().max(1.0) as u64;
    let cache = cache_bytes();
    if cache > 0 {
        let _ = trim(cache.saturating_sub(shortfall));
    }
    for attempt in 0..=ACTIVE_MEMORY_POLL_ATTEMPTS {
        let now = active();
        if now <= limit {
            return Ok(());
        }
        if attempt == ACTIVE_MEMORY_POLL_ATTEMPTS || now >= last {
            break;
        }
        last = now;
        sleep(ACTIVE_MEMORY_POLL_INTERVAL);
    }
    Err(Error::from_reason(
        "qwen4_exp SSD safety limit: active MLX memory exceeds the memory plan's ceiling less the KV pools",
    ))
}

fn available_memory() -> Result<u64> {
    Ok(host_memory()?.available())
}

pub fn host_memory() -> Result<HostMemory> {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(host) = test_host_override() {
        return Ok(host);
    }
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    {
        crate::utils::host::host_memory().ok_or_else(|| {
            Error::from_reason("Cannot establish Qwen4 larger-cache memory headroom")
        })
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Err(Error::from_reason(
            "Qwen4 larger-cache admission is currently available only on macOS, Linux, and Windows",
        ))
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_TILED_CUDA_PREFILL_SCRATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_TILED_METAL_PREFILL_SCRATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_METAL_QSA_NATIVE_SUPPORTED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_CUDA_PLANNED_PREFILL_CHUNK: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn with_tiled_cuda_prefill_scratch<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_TILED_CUDA_PREFILL_SCRATCH.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_TILED_CUDA_PREFILL_SCRATCH.with(|cell| {
        let prev = cell.get();
        cell.set(enabled);
        prev
    });
    let _guard = Guard(prev);
    f()
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn with_tiled_metal_prefill_scratch<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_TILED_METAL_PREFILL_SCRATCH.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_TILED_METAL_PREFILL_SCRATCH.with(|cell| {
        let prev = cell.get();
        cell.set(enabled);
        prev
    });
    let _guard = Guard(prev);
    f()
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn with_metal_qsa_native_supported<R>(supported: Option<bool>, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_METAL_QSA_NATIVE_SUPPORTED.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_METAL_QSA_NATIVE_SUPPORTED.with(|cell| {
        let prev = cell.get();
        cell.set(supported);
        prev
    });
    let _guard = Guard(prev);
    f()
}

/// Whether the loaded Metal `paged_attn.metallib` and GPU device actually
/// export all kernels required by the tiled Metal paged QSA prefill path for
/// checkpoint `c`.
#[inline]
pub(super) fn metal_tiled_qsa_native_supported(c: &super::config::Config) -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(override_val) = TEST_METAL_QSA_NATIVE_SUPPORTED.with(std::cell::Cell::get) {
        return override_val;
    }
    crate::kernels::qwen4::metal::sparse_qsa_prefill_supported(
        c.num_attention_heads as i32,
        c.kv_format == crate::transformer::KvFormat::Int8,
    )
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn with_cuda_planned_prefill_chunk<R>(chunk: Option<usize>, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<usize>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_CUDA_PLANNED_PREFILL_CHUNK.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_CUDA_PLANNED_PREFILL_CHUNK.with(|cell| {
        let prev = cell.get();
        cell.set(chunk);
        prev
    });
    let _guard = Guard(prev);
    f()
}

#[inline]
pub(super) fn tiled_cuda_prefill_scratch_active() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        TEST_TILED_CUDA_PREFILL_SCRATCH.with(std::cell::Cell::get)
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        true
    }
}

#[inline]
pub(super) fn tiled_metal_prefill_scratch_active() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        TEST_TILED_METAL_PREFILL_SCRATCH.with(std::cell::Cell::get)
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        true
    }
}

fn env_cuda_prefill_chunk() -> Option<usize> {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        if let Some(chunk) = TEST_CUDA_PLANNED_PREFILL_CHUNK.with(std::cell::Cell::get) {
            return Some(chunk);
        }
        std::env::var("MLX_QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        *ENV.get_or_init(|| {
            std::env::var("MLX_QWEN4_PREFILL_CHUNK")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
        })
    }
}

/// Effective CUDA prefill chunk limit: defaults to 4096 on paged BF16 (matching
/// `CHECKPOINT_INTERVAL = 4096`) and 8192 on flat KV, overridden via
/// `MLX_QWEN4_PREFILL_CHUNK`, clamped to `256..=8192` and aligned to
/// `BLOCK_ROWS = 32` (minimum `256`).
pub(crate) fn cuda_chunk_limit(paged: bool) -> usize {
    let default_chunk = if paged { 4096 } else { 8192 };
    let raw = env_cuda_prefill_chunk()
        .map(|v| v.clamp(256, 8192))
        .unwrap_or(default_chunk);
    let aligned = (raw / super::prefix_state::BLOCK_ROWS) * super::prefix_state::BLOCK_ROWS;
    aligned.max(256)
}

/// Unified prefill chunk size shared by load planning (`load_plan::transient`,
/// `DraftPrice`, `lane_state`, `states_reserve`), disk staging, scheduler
/// admission, and `Decoder::refresh_prefill_window` / `prefill_rows_at`.
///
/// On live CUDA fast direct BF16, returns [`cuda_chunk_limit`] (4096 paged /
/// 8192 flat / `MLX_QWEN4_PREFILL_CHUNK`). Everywhere else (Metal, CPU,
/// `MLX_QWEN4_CUDA_FAST=0`, Int8 KV, and default Metal-calibrated unit tests)
/// returns [`super::MAX_PREFILL_CHUNK`] (1024).
pub fn planned_prefill_chunk(c: &super::config::Config) -> usize {
    let paged = super::paged_backend_enabled_for_config(c);
    let kv_ok = c.kv_format == crate::transformer::KvFormat::Bf16
        || (paged && c.kv_format == crate::transformer::KvFormat::Nvfp4);
    if tiled_cuda_prefill_scratch_active()
        && !crate::accelerator::host_has_metal()
        && super::cuda_paged_qsa_sm_supported()
        && super::cuda_qwen4_fast_enabled()
        && kv_ok
        && c.activation_bf16
    {
        cuda_chunk_limit(paged)
    } else {
        super::MAX_PREFILL_CHUNK
    }
}

/// A layer's prompt scratch for a chunk of `tokens` rows of a sequence of up
/// to `context` tokens, from checkpoint dimensions: the memory plan prices it
/// as the lane's transient.
pub fn prefill_scratch(c: &super::config::Config, tokens: usize, context: usize) -> u64 {
    prefill_scratch_with_tiled(c, tokens, context, true)
}

/// Like [`prefill_scratch`], allowing runtime callers (e.g. non-tiled / CUDA
/// media M-RoPE turns that bypass tiled QSA) to price full graph QSA scratch
/// explicitly.
pub fn prefill_scratch_with_tiled(
    c: &super::config::Config,
    tokens: usize,
    context: usize,
    allow_tiled: bool,
) -> u64 {
    let h = c.hidden_size as u64;
    let hc = c.hc_count as u64;
    let qkv = (2 * c.linear_num_key_heads * c.linear_key_head_dim
        + c.linear_num_value_heads * c.linear_value_head_dim) as u64;
    let experts = c.num_experts_per_tok as u64 * (4 * h + 8 * c.moe_intermediate_size as u64);
    // Window PLE owns decoded rows, key/query/value intermediates and the
    // dilated F32 convolution taps. The router completion precedes expert
    // execution, so its temporaries and PLE's do not coexist. Reserve the
    // larger stage plus common hidden storage, rather than adding both peaks.
    let ple = if c.ple_layer_ids.is_empty() {
        0
    } else {
        c.ple_embed_dim as u64 + (8 + 2 * c.ple_conv_kernel_size as u64) * hc * h
    };
    let t = tokens as u64;
    // Batched QSA past the budget: on legacy MLX-graph QSA (Metal/CPU or unit
    // tests) price F32 per-head + summed block scores plus the contiguous BF16
    // K/V prefix. On live CUDA tiled QSA (`qsa_paged.cpp`), the L2 score tile
    // and top-k/premerge workspace are bounded without copying the KV prefix.
    let context = context as u64;
    let blocks = context / c.indexer_compress_ratio.max(1) as u64;
    let paged = super::paged_backend_enabled_for_config(c);
    let budget_ok = if paged {
        (1..=512).contains(&(c.indexer_budget / 4))
    } else {
        c.indexer_budget == 2048
    };
    let tiled_cuda_qsa = allow_tiled
        && tiled_cuda_prefill_scratch_active()
        && !crate::accelerator::host_has_metal()
        && super::cuda_paged_qsa_sm_supported()
        && super::cuda_qwen4_fast_enabled()
        && (c.kv_format == crate::transformer::KvFormat::Bf16
            || (paged && c.kv_format == crate::transformer::KvFormat::Nvfp4))
        && c.activation_bf16
        && c.head_dim == 256
        && c.num_key_value_heads > 0
        && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
        && (c.num_attention_heads / c.num_key_value_heads) <= 16
        && c.indexer_compress_ratio == 4
        && c.indexer_n_heads == 4
        && c.indexer_head_dim == 128
        && budget_ok;
    let tiled_metal_qsa = allow_tiled
        && tiled_metal_prefill_scratch_active()
        && crate::accelerator::host_has_metal()
        && !crate::accelerator::cuda_ops_available()
        && paged
        && c.activation_bf16
        && matches!(c.num_attention_heads, 16 | 24)
        && c.num_key_value_heads == 2
        && c.head_dim == 256
        && c.indexer_compress_ratio == 4
        && c.indexer_n_heads == 4
        && c.indexer_head_dim == 128
        && metal_tiled_qsa_native_supported(c);
    let (per_token, window) = if tiled_cuda_qsa || tiled_metal_qsa {
        // Live CUDA / Metal paged tiled BF16/INT8 prefill:
        // - Activations are BF16 (2 B/elem), not legacy FP32 (4 B/elem).
        // - `Qwen4MoePrefillCuda` / `Qwen4PrefillMoe` reuse a bounded workspace;
        //   pricing 2x covers both bucketed fused MoE and BF16 `gather_mm`.
        // - Tiled paged QSA is FlashAttention-style and never materializes an
        //   `Hq * T * indexer_budget` F32 score grid (`window = 0`; its exact
        //   bounded workspace is priced in `qsa`).
        let ple_tiled = if c.ple_layer_ids.is_empty() {
            0
        } else {
            c.ple_embed_dim as u64 + (4 + c.ple_conv_kernel_size as u64) * hc * h
        };
        let moe_tiled =
            h + c.num_experts_per_tok as u64 * (c.moe_intermediate_size as u64 + 2 * h + 128);
        let stage_tiled = ple_tiled.max(4 * qkv + 4 * (c.num_attention_heads * c.head_dim) as u64);
        let per_tok = 2u64
            .saturating_mul(4 * hc * h + stage_tiled)
            .saturating_add(2u64.saturating_mul(moe_tiled));
        (per_tok, 0u64)
    } else {
        let per_tok = 4
            * (8 * hc * h
                + ple.max(8 * qkv + experts + 6 * (c.num_attention_heads * c.head_dim) as u64));
        let chunk = tokens.max(super::MAX_PREFILL_CHUNK);
        let win = 4 * c.num_attention_heads as u64 * t * c.indexer_budget.min(chunk * 2) as u64;
        (per_tok, win)
    };
    let qsa = if tiled_cuda_qsa {
        // Mirror `qsa_paged.cpp` (`kTargetScratchFloats = 8M`, `q_chunk` in `64..=t`,
        // `bucket_elems(need_scores_pre, 2M, 1M)`).
        const TARGET_SCRATCH_FLOATS: u64 = 8 * 1024 * 1024;
        const BUCKET_MIN_FLOATS: u64 = 2 * 1024 * 1024;
        const BUCKET_STEP_FLOATS: u64 = 1024 * 1024;
        let full_stride = blocks.max(1).next_multiple_of(8);
        let q_chunk = ((TARGET_SCRATCH_FLOATS / full_stride) & !63u64)
            .max(64)
            .min(t.max(1));
        let need_scores = q_chunk.saturating_mul(full_stride);
        let cap_scores = if need_scores <= BUCKET_MIN_FLOATS {
            BUCKET_MIN_FLOATS
        } else {
            need_scores.next_multiple_of(BUCKET_STEP_FLOATS)
        };
        let topk = (c.indexer_budget / c.indexer_compress_ratio.max(1)).clamp(1, 512) as u64;
        cap_scores
            .saturating_mul(4)
            .saturating_add(t.saturating_mul(topk).saturating_mul(4))
            .saturating_add(t.saturating_mul(4096))
    } else if tiled_metal_qsa {
        // Metal `Qwen4PagedIndexerSelect` caps the temporary score buffer at
        // `kMaxScoreFloats = 16M` floats (64 MiB, `mlx_qwen4_ops_metal.cpp:1843`)
        // with a minimum of 8 tiled rows (`8 * score_stride * 4`), allocates an
        // uncapped `[T, topk]` int32 `selected` output, and
        // `Qwen4SparseQsaPrefill` allocates `[total_tiles, max(1, block_stride)]`
        // uint32 `entries` (`mlx_qwen4_prefill_ops.cpp:751-770`).
        let ratio = c.indexer_compress_ratio.max(1) as u64;
        let topk = (c.indexer_budget as u64 / ratio).max(1);
        let tile_rows = if c.num_attention_heads == 16 {
            4u64
        } else {
            8u64
        };
        let total_tiles = t.div_ceil(tile_rows);
        let total_blocks = context.div_ceil(ratio);
        let score_stride = total_blocks.max(1).next_multiple_of(32);
        let scores_bytes = (64u64 << 20).max(8u64.saturating_mul(score_stride).saturating_mul(4));
        let selected_bytes = t.saturating_mul(topk).saturating_mul(4);
        let block_stride = total_blocks.min(tile_rows.saturating_mul(topk.saturating_add(1)));
        let entries_bytes = total_tiles
            .saturating_mul(block_stride.max(1))
            .saturating_mul(4);
        scores_bytes
            .saturating_add(selected_bytes)
            .saturating_add(entries_bytes)
            .saturating_add(t.saturating_mul(2048))
    } else {
        (t * c.indexer_n_heads as u64 * blocks * 4 * 2)
            .saturating_add(t * blocks * 4 * 6)
            .saturating_add(2 * c.num_key_value_heads as u64 * context * c.head_dim as u64 * 2)
    };
    per_token.saturating_mul(t).saturating_add(window.max(qsa))
}

/// What a layer-major group of `windows` windows of `rows` rows holds beyond
/// one pass's scratch: every window's residual stream across layers and,
/// inside a union layer from the first window's attention to the last
/// window's injection, each window's attention output, MLP input, injection
/// gate, routes, scores, routed rows and their sum.
pub fn group_scratch(c: &super::config::Config, windows: usize, rows: usize) -> u64 {
    let h = c.hidden_size as u64;
    let hc = c.hc_count as u64;
    let top = c.num_experts_per_tok as u64;
    let per_row = 2 * hc * h * 2 + hc * 4 + 2 * h * 2 + top * (4 + 4 + 4) + top * h * 2;
    per_row
        .saturating_mul(windows as u64)
        .saturating_mul(rows as u64)
}

/// The byte size of the activation dtype the recurrent rows are kept in: the
/// compiled GDN path requires bf16 projections and decoded rows are bf16.
const STATE_ACTIVATION_BYTES: usize = 2;

/// The parts of one sequence's state outside the page pool (Splash
/// `cellBytes` without its 16 KiB alignment): per linear layer the
/// convolution history of `k - 1` qkv rows and the F32 recurrent matrices,
/// the PLE history of `(k - 1) * ngram` rows, and the indexer keys that have
/// not filled a block yet (Splash `indexerPendingBytes`). Pooled index keys
/// live in the KV page.
pub fn row_state_parts(c: &super::config::Config) -> [u64; 4] {
    let linear = (0..c.num_hidden_layers).filter(|&i| c.linear(i)).count();
    let full = c.num_hidden_layers - linear;
    let qkv = 2 * c.linear_num_key_heads * c.linear_key_head_dim
        + c.linear_num_value_heads * c.linear_value_head_dim;
    let conv = linear * c.linear_conv_kernel_dim.saturating_sub(1) * qkv * STATE_ACTIVATION_BYTES;
    let recurrent =
        linear * c.linear_num_value_heads * c.linear_key_head_dim * c.linear_value_head_dim * 4;
    let ple = c.ple_layer_ids.len()
        * c.ple_conv_kernel_size.saturating_sub(1)
        * c.ngram_size
        * c.hc_count
        * c.hidden_size
        * STATE_ACTIVATION_BYTES;
    let pending_keys = full
        * c.indexer_compress_ratio.saturating_sub(1)
        * c.indexer_head_dim
        * STATE_ACTIVATION_BYTES;
    [conv, recurrent, ple, pending_keys].map(|bytes| bytes as u64)
}

pub fn row_state_bytes(c: &super::config::Config) -> u64 {
    row_state_parts(c).iter().sum()
}

/// Transient per-lane wave scratch allocated by zero-clone `VerifyLaneTicket`
/// and `MetalPendingGdn` for up to `rows` speculative verify rows: one settled
/// recurrent+conv frontier (`row_state_bytes`, ~110.3 MiB on Qwen3.8-Flash-Next,
/// transiently live in `GdnVerifyTape::Deferred` beside the lane's pre-wave
/// state until `commit_mtp` / `commit_tree_metal` replaces it) plus the
/// per-row GDN/PLE/QSA/tap tape (~10.8 MiB at `rows = 8`, total ~121.1 MiB/lane
/// vs `8 * row_state_bytes` ~882 MiB/lane).
pub fn verify_wave_scratch_bytes(c: &super::config::Config, rows: usize) -> u64 {
    let linear = (0..c.num_hidden_layers).filter(|&i| c.linear(i)).count();
    let full = c.num_hidden_layers.saturating_sub(linear);
    let qkv_width = 2 * c.linear_num_key_heads * c.linear_key_head_dim
        + c.linear_num_value_heads * c.linear_value_head_dim;
    let gdn_per_row = qkv_width * STATE_ACTIVATION_BYTES
        + c.linear_num_key_heads * c.linear_key_head_dim * STATE_ACTIVATION_BYTES
        + c.linear_num_value_heads * c.linear_value_head_dim * STATE_ACTIVATION_BYTES
        + c.linear_num_value_heads * 4 * 2;
    let gdn_tape = (linear as u64)
        .saturating_mul(rows as u64)
        .saturating_mul(gdn_per_row as u64);
    let ple_tape = (c.ple_layer_ids.len() as u64)
        .saturating_mul(rows as u64)
        .saturating_mul((c.hc_count * c.hidden_size * STATE_ACTIVATION_BYTES) as u64);
    let qsa_tape = (full as u64)
        .saturating_mul(rows as u64)
        .saturating_mul((c.indexer_head_dim * STATE_ACTIVATION_BYTES) as u64);
    let hidden_and_taps = (rows as u64)
        .saturating_mul(((c.hc_count + 5) * c.hidden_size * STATE_ACTIVATION_BYTES) as u64);
    row_state_bytes(c)
        .saturating_add(gdn_tape)
        .saturating_add(ple_tape)
        .saturating_add(qsa_tape)
        .saturating_add(hidden_and_taps)
}

/// F32 draft-layer K/V per token.
pub fn draft_kv_bytes_per_token(c: &super::config::Config) -> u64 {
    (c.num_key_value_heads * c.head_dim * 8) as u64
}

/// Verify snapshots of up to four accepted frontiers plus the draft K/V of
/// `tokens`: what an owner holds once every token is in its draft cache.
pub fn draft_state_bytes(c: &super::config::Config, tokens: u64) -> u64 {
    4 * row_state_bytes(c) + tokens * draft_kv_bytes_per_token(c)
}

/// One BF16 target hidden row (`hc_count x hidden_size`) an MTP owner keeps
/// until the next first draft pass writes it into the draft cache.
pub fn draft_hidden_row_bytes(c: &super::config::Config) -> u64 {
    (c.hc_count * c.hidden_size * 2) as u64
}

/// The draft layer's pooled BF16 indexer keys per token.
pub fn draft_index_bytes_per_token(c: &super::config::Config) -> u64 {
    (c.indexer_head_dim * 2 / c.indexer_compress_ratio.max(1)) as u64
}

/// The rows a cold prefill of `rows` tokens has in its draft cache: draft
/// passes drain whole `chunk`-row windows of the trusted rows, which end one
/// row before the frontier.
pub(super) fn cached_draft_rows(rows: u64, chunk: u64) -> u64 {
    let trusted = rows.saturating_sub(1);
    trusted - trusted % chunk.max(1)
}

/// The draft part of a state at `row`: the draft K/V and indexer keys of its
/// cached rows and the hidden rows waiting beside them (the seed included).
pub(super) fn draft_cell_bytes(c: &super::config::Config, row: u64, chunk: u64) -> u64 {
    let cached = cached_draft_rows(row, chunk);
    cached * (draft_kv_bytes_per_token(c) + draft_index_bytes_per_token(c))
        + (row - cached) * draft_hidden_row_bytes(c)
}

/// One stored state at `row` of a load whose prefill window is `chunk`, its
/// draft part with the MTP head.
pub fn state_bytes(c: &super::config::Config, row: u64, chunk: u64, has_mtp: bool) -> u64 {
    state_cell_bytes(c)
        + if has_mtp {
            draft_cell_bytes(c, row, chunk)
        } else {
            0
        }
}

/// What an MTP owner holds now: draft K/V and indexer keys for the rows in
/// its cache, the hidden rows still waiting (trusted rows and the seed), and
/// the verify snapshots while it is inside an MTP turn. A waiting row has no
/// K/V yet.
pub fn draft_owner_bytes(
    c: &super::config::Config,
    cached_rows: u64,
    hidden_rows: u64,
    speculative: bool,
) -> u64 {
    let snapshots = if speculative {
        4 * row_state_bytes(c)
    } else {
        0
    };
    snapshots
        + cached_rows * (draft_kv_bytes_per_token(c) + draft_index_bytes_per_token(c))
        + hidden_rows * draft_hidden_row_bytes(c)
}

/// The pool's share of the dynamic budget the scheduled state competes
/// with: every physical block the pool holds (it never shrinks; a block is
/// the whole priced page, index keys included), and, while the pool may
/// still grow, the one-layer copy a growth makes of it.
pub struct PoolCharge {
    pub total_blocks: u64,
    pub max_blocks: u64,
    pub physical_block_bytes: u64,
    pub growth_copy_bytes: u64,
}

impl PoolCharge {
    pub fn bytes(&self) -> u64 {
        let growth = if self.total_blocks < self.max_blocks {
            self.growth_copy_bytes
        } else {
            0
        };
        self.total_blocks
            .saturating_mul(self.physical_block_bytes)
            .saturating_add(growth)
    }
}

/// What the plan's dynamic budget leaves for scheduled rows and draft state
/// once one prefill chunk's transient and the pool have their share (Splash
/// lanes share one dynamic budget).
pub fn scheduled_state_budget(dynamic: u64, transient: u64, pool: &PoolCharge) -> u64 {
    dynamic
        .saturating_sub(transient)
        .saturating_sub(pool.bytes())
}

/// Returns `(effective_want, min_positive_release)` bytes to request from
/// `try_release_pool_extents` when reclaiming `shortfall` bytes for scheduled
/// state.
///
/// While `total_blocks < max_blocks` (or `growth_copy_bytes == 0`), shrinking
/// monotonically lowers `PoolCharge::bytes()`, so `(shortfall, 1)` suffices.
///
/// At `total_blocks >= max_blocks`, `PoolCharge::bytes()` omits the one-layer
/// growth copy (`total * physical / full_layers`), so a small shrink that drops
/// `total_blocks` below `max_blocks` re-enables that copy and *increases*
/// `PoolCharge::bytes()` (reducing `scheduled_state_budget` instead of raising
/// it). In that cliff regime:
/// - `min_positive_release` is the smallest release `R` such that the
///   post-shrink charge `(before - R) + (before - R) / L` is strictly `< before`;
/// - `effective_want` is the release `R >= shortfall` needed to bring the
///   post-shrink charge down to `<= before.saturating_sub(shortfall)`.
pub fn pool_release_requirements(
    pool: &PoolCharge,
    full_layers: usize,
    shortfall: u64,
) -> (u64, u64) {
    if pool.total_blocks < pool.max_blocks || pool.growth_copy_bytes == 0 || shortfall == 0 {
        return (shortfall, 1);
    }
    let before = pool.bytes();
    let l = full_layers.max(1) as u128;
    let x0 = (u128::from(before) * l) / (l + 1);
    let max_new_positive = if x0 + x0 / l < u128::from(before) {
        x0 as u64
    } else {
        (x0 as u64).saturating_sub(1)
    };
    let min_positive = before.saturating_sub(max_new_positive).max(1);
    let target = before.saturating_sub(shortfall);
    let max_new_target = ((u128::from(target) * l) / (l + 1)) as u64;
    let effective_want = before
        .saturating_sub(max_new_target)
        .max(shortfall)
        .max(min_positive);
    (effective_want, min_positive)
}

/// Cached GDN recurrent storage across all linear layers: per-32 symmetric
/// INT8 codes + BF16 scales (`1.0625 B/elem`) when `linear_key_head_dim` is
/// a non-zero multiple of `STATE_CODEC_BLOCK` (32) and
/// `MLX_QWEN4_PREFIX_STATE_FP32` is not set, else FP32 (`4 B/elem`).
pub fn cached_recurrent_bytes(c: &super::config::Config) -> u64 {
    let linear = (0..c.num_hidden_layers).filter(|&i| c.linear(i)).count();
    let nh = c.linear_num_value_heads;
    let vd = c.linear_value_head_dim;
    let kd = c.linear_key_head_dim;
    let block = crate::array::state_codec::STATE_CODEC_BLOCK;
    let bytes =
        if !super::decoder::prefix_state_fp32_enabled() && kd > 0 && kd.is_multiple_of(block) {
            linear * nh * vd * (kd + 2 * (kd / block))
        } else {
            linear * nh * vd * kd * 4
        };
    bytes as u64
}

/// One stored state at a grid line: the cell without indexer keys waiting
/// for a block (none wait at a multiple of the compress ratio), using
/// INT8-quantized cached recurrent matrices when `linear_key_head_dim % 32 == 0`.
pub fn state_cell_bytes(c: &super::config::Config) -> u64 {
    let [conv, _, ple, _] = row_state_parts(c);
    conv + cached_recurrent_bytes(c) + ple
}

/// An encoded state's header (shapes, dtypes, index blocks) at most.
const STATE_HEADER_BYTES: u64 = 1 << 16;

/// One state as the disk tier encodes it for a given prefill `window`: the
/// cell, the draft's waiting rows and seed with the MTP head (its segments are
/// objects of their own).
pub fn encoded_state_bytes_for(c: &super::config::Config, window: usize, has_mtp: bool) -> u64 {
    let waiting = if has_mtp {
        (window.max(1) as u64 + 1) * draft_hidden_row_bytes(c)
    } else {
        0
    };
    state_cell_bytes(c) + waiting + STATE_HEADER_BYTES
}

/// One state as the disk tier encodes it: the cell, the draft's waiting rows
/// and seed with the MTP head (its segments are objects of their own).
#[cfg(any(test, feature = "test-hooks"))]
pub fn encoded_state_bytes(c: &super::config::Config, has_mtp: bool) -> u64 {
    encoded_state_bytes_for(
        c,
        planned_prefill_chunk(c).max(super::prefill_chunk_for(c)),
        has_mtp,
    )
}

/// Host bytes the disk tier holds on a load with it on for a given prefill
/// `window`: the one staging buffer every state record is written and read
/// through; one array's host copy while the model thread encodes a state; the
/// parker's queue of block and segment copies (one copy past its bound), the
/// writer's queue behind it and the copy the writer encodes.
pub fn disk_staging_bytes_for(c: &super::config::Config, window: usize, has_mtp: bool) -> u64 {
    let window = window.max(1);
    let window_u64 = window as u64;
    let linear = (0..c.num_hidden_layers).filter(|&i| c.linear(i)).count() as u64;
    let [conv, recurrent, ple, _] = row_state_parts(c);
    let mut largest = (conv / linear.max(1))
        .max(recurrent / linear.max(1))
        .max(ple);
    let mut item = super::load_plan::flash_next_layout(c).page_bytes();
    if has_mtp {
        largest = largest.max(window_u64 * draft_hidden_row_bytes(c));
        item =
            item.max(window_u64 * (draft_kv_bytes_per_token(c) + draft_index_bytes_per_token(c)));
    }
    encoded_state_bytes_for(c, window, has_mtp)
        + largest
        + super::prefix_disk::QUEUE_BYTES
        + (mlx_paged_attn::DEFAULT_QUEUE_DEPTH as u64 + 3) * item
}

/// Host bytes the disk tier holds on a load with it on.
pub fn disk_staging_bytes(c: &super::config::Config, has_mtp: bool) -> u64 {
    disk_staging_bytes_for(
        c,
        planned_prefill_chunk(c).max(super::prefill_chunk_for(c)),
        has_mtp,
    )
}

/// What stored states may hold: the dynamic budget less one pass's transient
/// and the pool, the pool charged as it is and at its largest, so a state
/// never takes room the pool can still grow into, less what the lanes'
/// rows and draft state hold (`held`).
pub fn state_room(dynamic: u64, transient: u64, pool: &PoolCharge, held: u64) -> u64 {
    let largest = PoolCharge {
        total_blocks: pool.max_blocks.max(pool.total_blocks),
        max_blocks: pool.max_blocks.max(pool.total_blocks),
        physical_block_bytes: pool.physical_block_bytes,
        growth_copy_bytes: 0,
    };
    scheduled_state_budget(dynamic, transient, pool)
        .min(scheduled_state_budget(dynamic, transient, &largest))
        .saturating_sub(held)
}

/// Live stored-state room against the pool's current allocated size
/// (`pool.bytes()`, including the one-layer growth copy while
/// `total_blocks < max_blocks`) rather than charging the worst-case
/// `max_blocks` up front. Preserves 1:1 linearity in `dynamic` and `-held` so
/// multi-subagent workloads retain positive room while the live KV pool is
/// small; pre-grow trimming reclaims durable RAM states before the pool grows.
pub fn live_state_room(dynamic: u64, transient: u64, pool: &PoolCharge, held: u64) -> u64 {
    scheduled_state_budget(dynamic, transient, pool).saturating_sub(held)
}

/// Minimum host available bytes required before admitting new stored state.
pub(super) fn state_live_floor(host: &HostMemory, direct_gate: bool) -> u64 {
    if direct_gate {
        DIRECT_TURN_FLOOR
    } else {
        system_reserve(host.physical)
    }
}

/// Whether a state of `bytes` leaves the host the headroom a pass checks
/// for and keeps MLX's active memory within the SSD read limit: the plan's
/// room is a ledger, these are the live readings the passes refuse on.
pub fn state_fits_live(
    host: &HostMemory,
    active: f64,
    limit: Option<u64>,
    bytes: u64,
    direct_gate: bool,
) -> bool {
    let floor = state_live_floor(host, direct_gate);
    host.available() >= floor.saturating_add(bytes)
        && limit.is_none_or(|limit| active + bytes as f64 <= limit as f64)
}

/// Cap `max_window` so a pass ending at up to `context` tokens fits within
/// `budget` bytes of prefill scratch.
///
/// Above `MAX_PREFILL_CHUNK`, steps down by `BLOCK_ROWS` (32) to preserve KV
/// page alignment; at or below `MAX_PREFILL_CHUNK`, halves down to `1`.
pub fn prefill_window_within_mode(
    c: &super::config::Config,
    max_window: usize,
    budget: u64,
    context: usize,
    allow_tiled: bool,
) -> usize {
    let mut window = max_window.max(1);
    while window > super::MAX_PREFILL_CHUNK
        && prefill_scratch_with_tiled(c, window, context, allow_tiled) > budget
    {
        window = window
            .saturating_sub(super::prefix_state::BLOCK_ROWS)
            .max(super::MAX_PREFILL_CHUNK);
    }
    while window > 1 && prefill_scratch_with_tiled(c, window, context, allow_tiled) > budget {
        window /= 2;
    }
    window
}

#[cfg(any(test, feature = "test-hooks"))]
pub(super) fn prefill_window_within(
    c: &super::config::Config,
    max_window: usize,
    budget: u64,
    context: usize,
) -> usize {
    prefill_window_within_mode(c, max_window, budget, context, true)
}

/// The rows of a prefill pass that ends at up to `context` tokens. Every
/// store prefills the `MAX_PREFILL_CHUNK` rows the memory plan prices (Splash
/// sizes its arenas for one fixed chunk; live free memory never cuts it). A
/// store whose host gate refused the whole bank set holds its slots beside the
/// `reserved` scratch that gate priced at the allowance context, so a longer
/// sequence halves the pass until its scratch fits there.
#[cfg(any(test, feature = "test-hooks"))]
pub fn prefill_window(c: &super::config::Config, reserved: Option<u64>, context: usize) -> usize {
    let Some(reserved) = reserved else {
        return super::MAX_PREFILL_CHUNK;
    };
    prefill_window_within(c, super::MAX_PREFILL_CHUNK, reserved, context)
}

/// Pure core of [`preferred_prefill_chunk`]: resolves the preferred GPU
/// (Metal or CUDA) prefill chunk size (`256..=4096`, aligned to 32-token KV blocks).
///
/// - Honours `env_override` (`MLX_QWEN4_PREFILL_CHUNK`) clamped to `256..=4096`.
/// - On Metal or CUDA for compact MoE geometries (`num_hidden_layers <= 48`,
///   `hidden_size <= 2048`, `num_experts <= 256`, e.g. Qwen4-35B-A3B), upgrades
///   `default_chunk` to `4096` on `>= 64 GiB` hosts when memory allows (falling
///   back `4096 -> 2048 -> default_chunk` when `available_bytes` is bounded),
///   while keeping `default_chunk` (`1024`) on `< 64 GiB` hosts and on
///   Flash-Next (`48L/2560H/512E`).
pub fn preferred_prefill_chunk_with(
    c: &super::config::Config,
    default_chunk: usize,
    env_override: Option<usize>,
    on_gpu: bool,
    physical_bytes: Option<u64>,
    available_bytes: Option<u64>,
) -> usize {
    const MIN_CHUNK: usize = 256;
    const MAX_CHUNK: usize = 4096;
    const BLOCK_ALIGN: usize = 32;
    const LARGE_HOST_RAM_BYTES: u64 = 64 << 30;
    if let Some(raw) = env_override {
        let clamped = raw.clamp(MIN_CHUNK, MAX_CHUNK);
        return (clamped / BLOCK_ALIGN) * BLOCK_ALIGN;
    }
    if on_gpu
        && c.num_hidden_layers <= 48
        && c.hidden_size <= 2048
        && c.num_experts <= 256
        && physical_bytes.is_some_and(|p| p >= LARGE_HOST_RAM_BYTES)
    {
        let probe_ctx = (c.served_context_tokens() as usize).min(65_536);
        for raw_cand in [4096, 2048] {
            let candidate = default_chunk.max(raw_cand).min(MAX_CHUNK);
            let need = prefill_scratch(c, candidate, probe_ctx).saturating_add(DIRECT_TURN_FLOOR);
            if available_bytes.is_none_or(|avail| need <= avail) {
                return candidate;
            }
        }
    }
    default_chunk
}

/// Preferred prefill chunk size for checkpoint `c`, checking the
/// `MLX_QWEN4_PREFILL_CHUNK` override (`256..=4096`) and defaulting to `4096`
/// on `>= 64 GiB` Metal or CUDA hosts for compact MoE checkpoints
/// (`L <= 48 && H <= 2048 && num_experts <= 256`), while keeping `1024` on
/// `< 64 GiB` hosts and for Flash-Next (`48L/2560H/512E`).
#[allow(dead_code)]
pub(super) fn preferred_prefill_chunk(c: &super::config::Config, default_chunk: usize) -> usize {
    let env_override = std::env::var("MLX_QWEN4_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    let on_metal =
        crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available();
    let on_cuda = crate::accelerator::cuda_ops_available();
    let host = host_memory().ok();
    let (physical_bytes, available_bytes) = if on_cuda {
        let caps = crate::accelerator::caps();
        let dev_total = (caps.total_device_bytes > 0).then_some(caps.total_device_bytes);
        let dev_free = crate::accelerator::query_free_device_memory();
        let phys = if caps.is_unified_memory {
            host.as_ref().map(|h| h.physical).or(dev_total)
        } else {
            dev_total.or_else(|| host.as_ref().map(|h| h.physical))
        };
        let avail = if caps.is_unified_memory {
            host.as_ref().map(|h| h.available()).or(dev_free)
        } else {
            dev_free.or_else(|| host.as_ref().map(|h| h.available()))
        };
        (phys, avail)
    } else {
        (
            host.as_ref().map(|h| h.physical),
            if ignores_other_apps_host_memory() {
                None
            } else {
                host.as_ref().map(|h| h.available())
            },
        )
    };
    preferred_prefill_chunk_with(
        c,
        default_chunk,
        env_override,
        on_metal || on_cuda,
        physical_bytes,
        available_bytes,
    )
}

/// The released Flash Next geometry (Qwen3.8 Flash Next).
#[cfg(any(test, feature = "test-hooks"))]
#[allow(clippy::unwrap_used)]
pub fn flash_next_config() -> super::config::Config {
    super::config::Config::parse(&serde_json::json!({
        "model_type": "qwen4_exp_text",
        "hidden_size": 2560,
        "num_hidden_layers": 48,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "hc_count": 4,
        "hc_lowrank": 320,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 262144,
        "full_attention_interval": 4,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2560,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 20000000u64,
        "split_ngram_parts": 128,
        "eos_token_id": 248044
    }))
    .unwrap()
}
