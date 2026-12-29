use crate::inference_trace::{elapsed_ms, write as write_inference_trace};
use mlx_sys as sys;
use napi::Error;

/// Error returned by [`set_cache_limit`] when the underlying FFI shim caught
/// a C++ exception (e.g. degraded Metal allocator on a misconfigured host).
///
/// The cache limit was NOT applied. Callers that memoize the most-recently-
/// applied cap (e.g. `cache_limit::CacheLimitCoordinator`) must NOT record
/// the requested value as the new state on receiving this error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SetCacheLimitError;

impl std::fmt::Display for SetCacheLimitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "mlx_set_cache_limit failed: FFI shim caught a C++ exception (likely degraded Metal); \
             cache limit was not applied"
        )
    }
}

impl std::error::Error for SetCacheLimitError {}

// Test-only call counters for `synchronize` / `clear_cache`, thread-local
// so parallel `cargo test` threads never observe each other's counts —
// `cargo test` runs each `#[test]` fn on its own thread, so resetting +
// reading these from within a single test body is race-free without any
// cross-test locking. Let `engine::decode`'s cache-cadence test assert on
// WHICH of the two the FLAT `DecodeStep::maintain_cache` default actually
// invokes, without adding a mockable trait seam to the FFI layer.
#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Incremented once per [`synchronize`] call.
    pub static TEST_SYNCHRONIZE_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Incremented once per [`clear_cache`] call.
    pub static TEST_CLEAR_CACHE_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Incremented once per [`trim_cache`] call.
    pub static TEST_TRIM_CACHE_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Incremented once per [`soft_trim_cache`] invocation (including
    /// fast-path skips when cached memory is at or below the high-water mark).
    pub static TEST_SOFT_TRIM_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Explicitly trim the CUDA default mempool down to 0 reserved bytes after an
/// explicit `mlx_clear_cache()` drain so raising `cudaMemPoolAttrReleaseThreshold`
/// never prevents model unload, idle release, or OOM recovery from returning
/// unused memory back to Windows WDDM / OS.
#[inline]
fn trim_cuda_default_mempool_on_clear() {
    if crate::accelerator::host_has_cuda() {
        unsafe {
            let _ = sys::mlx_cuda_trim_default_mempool(0);
        }
    }
}

/// Clear the MLX memory cache to prevent memory pressure buildup
/// Should be called periodically during long-running operations
/// Internal Rust-only function - memory management is handled automatically by the trainer
pub fn clear_cache() {
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_CLEAR_CACHE_CALLS.with(|c| c.set(c.get() + 1));
    unsafe {
        sys::mlx_clear_cache();
    }
    trim_cuda_default_mempool_on_clear();
}

/// Trim MLX's caching allocator down to at most `target_bytes` by evicting
/// least-recently-used cached buffers without synchronizing GPU streams or
/// wiping external scratch arenas.
///
/// Returns the number of bytes freed from the cache (0 if nothing needed
/// eviction or the underlying FFI shim caught an exception).
pub fn trim_cache(target_bytes: u64) -> u64 {
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_TRIM_CACHE_CALLS.with(|c| c.set(c.get() + 1));
    let mut freed: u64 = 0;
    let rc = unsafe { sys::mlx_trim_cache(target_bytes, &mut freed) };
    if rc != 0 { 0 } else { freed }
}

/// Hysteresis-gated LRU trim: returns `0` immediately when cached bytes are
/// at or below `high_water_bytes`; otherwise trims LRU buffers down to at most
/// `target_bytes` (clamped to `high_water_bytes`).
///
/// The fast-path check is race-safe: if another thread drains the cache below
/// `target_bytes` before `trim_cache` acquires the allocator mutex,
/// `mlx::core::trim_cache` re-checks `current <= target_bytes` under the lock
/// and returns `0` without evicting anything.
#[inline]
pub fn trim_cache_if_above(high_water_bytes: u64, target_bytes: u64) -> u64 {
    if cache_memory_bytes() <= high_water_bytes {
        return 0;
    }
    trim_cache(target_bytes.min(high_water_bytes))
}

/// Workload phase for [`soft_trim_bounds`] and [`soft_trim_cache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftTrimPhase {
    /// Active token decode loop (smaller warm working-set ceiling).
    Decode,
    /// Prefill / chunked prompt / vision encoding (larger burst working-set ceiling).
    Prefill,
}

/// Pure hysteresis-bound computation for Metal: derives
/// `(high_water_bytes, target_bytes)` with 2× hysteresis from an effective
/// cache ceiling `cap_bytes`.
///
/// - `cap_bytes == 0` → `(0, 0)` (immediate drain when cache is disabled).
/// - `Decode` → `high_water = min(cap / 2, 1 GiB)`, `target = min(cap / 4, 512 MiB)`.
/// - `Prefill` → `max_hi = if cap >= 8 GiB { 4 GiB } else { 2 GiB }`;
///   `high_water = min(cap / 2, max_hi)`, `target = high_water / 2`.
pub fn soft_trim_bounds_for_metal_cap(phase: SoftTrimPhase, cap_bytes: u64) -> (u64, u64) {
    const MIB_512: u64 = 512 << 20;
    const GIB_1: u64 = 1u64 << 30;
    const GIB_2: u64 = 2u64 << 30;
    const GIB_4: u64 = 4u64 << 30;
    const GIB_8: u64 = 8u64 << 30;

    if cap_bytes == 0 {
        return (0, 0);
    }
    match phase {
        SoftTrimPhase::Decode => {
            let high_water = (cap_bytes / 2).min(GIB_1);
            let target = (cap_bytes / 4).min(MIB_512).min(high_water);
            (high_water, target)
        }
        SoftTrimPhase::Prefill => {
            let max_hi = if cap_bytes >= GIB_8 { GIB_4 } else { GIB_2 };
            let high_water = (cap_bytes / 2).min(max_hi);
            let target = high_water / 2;
            (high_water, target)
        }
    }
}

/// Pure 2× hysteresis-bound computation for CUDA: derives
/// `(high_water_bytes, target_bytes)` from `phase`, device-derived
/// `threshold_bytes`, and the effective allocator ceiling `effective_cap_bytes`
/// (`None` when uncapped).
///
/// Keeping `high_water <= effective_cap / 2` ensures routine soft-trimming is
/// always reachable strictly below positive allocator ceilings (including the
/// default 8 GiB Windows WDDM CUDA pool ceiling and any tighter
/// [`crate::cache_limit::CacheLimitCoordinator`] cap), while `Some(0)` drains
/// immediately.
#[inline]
pub fn soft_trim_bounds_for_cuda(
    phase: SoftTrimPhase,
    threshold_bytes: u64,
    effective_cap_bytes: Option<u64>,
) -> (u64, u64) {
    const GIB_2: u64 = 2u64 << 30;
    let phase_threshold = match phase {
        SoftTrimPhase::Prefill => threshold_bytes,
        SoftTrimPhase::Decode => threshold_bytes.min(GIB_2),
    };
    let high_water = match effective_cap_bytes {
        Some(0) => 0,
        Some(cap) => phase_threshold.min(cap / 2),
        None => phase_threshold,
    };
    (high_water, high_water / 2)
}

/// Resolve the effective CUDA cache ceiling used by [`soft_trim_bounds_for_cuda`].
///
/// On Windows WDDM, the default allocator pool ceiling is 8 GiB; even when
/// [`crate::cache_limit::CacheLimitCoordinator`] advertises a larger unified-RAM
/// cap (e.g. 100 GiB on Spark N1X), clamping to 8 GiB keeps `Prefill` soft-trim
/// hysteresis (`4 GiB -> 2 GiB`) strictly below the 8 GiB WDDM threshold so
/// prefill never stalls on WDDM pool thrash.
pub fn cuda_soft_trim_effective_cap(
    active_cap_bytes: Option<u64>,
    total_device_bytes: u64,
    is_windows: bool,
) -> Option<u64> {
    const WIN_WDDM_DEFAULT_POOL_CAP: u64 = 8u64 << 30;
    let raw_cap =
        active_cap_bytes.or_else(|| (total_device_bytes > 0).then_some(total_device_bytes));
    raw_cap.map(|cap| {
        if is_windows {
            cap.min(WIN_WDDM_DEFAULT_POOL_CAP)
        } else {
            cap
        }
    })
}

/// Derive `(high_water_bytes, target_bytes)` with 2× hysteresis for the active
/// backend and workload `phase`.
///
/// - On CUDA: derived from [`crate::accelerator::cuda_cache_clear_threshold_bytes`]
///   and the active allocator ceiling (`CacheLimitCoordinator::active_cap_bytes`,
///   falling back to `total_device_bytes`, clamped to the 8 GiB Windows WDDM
///   default pool ceiling on Windows) via [`soft_trim_bounds_for_cuda`].
/// - On Metal: for [`SoftTrimPhase::Prefill`], derived from
///   [`crate::accelerator::metal_cache_clear_threshold_bytes`] (which matches
///   [`soft_trim_bounds_for_metal_cap`] whenever `CacheLimitCoordinator` has an
///   active cap, and applies conservative host-RAM defaults when no cap is set);
///   for [`SoftTrimPhase::Decode`], derived from
///   [`crate::cache_limit::CacheLimitCoordinator::active_cap_bytes`] (falling
///   back to [`crate::accelerator::caps`] `total_device_bytes`) via
///   [`soft_trim_bounds_for_metal_cap`].
/// - On CPU-only hosts: falls back to `active_cap_bytes` / `total_device_bytes`
///   via [`soft_trim_bounds_for_metal_cap`] (`(0, 0)` when uncapped).
pub fn soft_trim_bounds(phase: SoftTrimPhase) -> (u64, u64) {
    if crate::accelerator::cuda_ops_available() {
        let threshold = crate::accelerator::cuda_cache_clear_threshold_bytes().max(0.0) as u64;
        let active_cap = crate::cache_limit::coordinator()
            .active_cap_bytes()
            .map(|c| c as u64);
        let total = crate::accelerator::caps().total_device_bytes;
        let effective_cap =
            cuda_soft_trim_effective_cap(active_cap, total, cfg!(target_os = "windows"));
        soft_trim_bounds_for_cuda(phase, threshold, effective_cap)
    } else if crate::accelerator::metal_ops_available() && phase == SoftTrimPhase::Prefill {
        let high_water = crate::accelerator::metal_cache_clear_threshold_bytes().max(0.0) as u64;
        (high_water, high_water / 2)
    } else {
        let cap = crate::cache_limit::coordinator()
            .active_cap_bytes()
            .map(|c| c as u64)
            .unwrap_or_else(|| crate::accelerator::caps().total_device_bytes);
        soft_trim_bounds_for_metal_cap(phase, cap)
    }
}

/// Env var overriding the steady-state CUDA default mempool
/// `cudaMemPoolAttrReleaseThreshold` on Windows WDDM (in MiB).
///
/// `0` explicitly disables mempool retention (restores CUDA's default `0`).
/// Positive integers pin the exact threshold in MiB. Unset / invalid values
/// use the automatic budget computed by
/// [`compute_win_wddm_mempool_release_threshold`].
pub const CUDA_MEMPOOL_RELEASE_THRESHOLD_MB_ENV: &str = "MLX_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB";

/// Default steady-state working-set cap for MLX's `BufferCache` on Windows
/// WDDM CUDA (4 GiB).
///
/// Shared between [`crate::cache_limit::CacheLimitCoordinator`]'s CUDA cap,
/// [`win_wddm_prefill_soft_trim_target`]'s high-water mark, and the steady
/// CUDA default mempool `ReleaseThreshold` headroom so `CudaAllocator::free()`
/// evicts stale prefill buckets incrementally around 4 GiB into the warm CUDA
/// mempool with zero WDDM kernel unmap stalls.
pub const WIN_WDDM_CUDA_WORKING_CAP_BYTES: u64 = 4u64 << 30;

/// Automatic steady-state working-set cap for MLX's `BufferCache` on all CUDA
/// hosts (Windows WDDM and Linux CUDA, 4 GiB) unless overridden via
/// `MLX_CACHE_LIMIT_GB`.
pub const CUDA_AUTO_CACHE_LIMIT_BYTES: u64 = WIN_WDDM_CUDA_WORKING_CAP_BYTES;

/// Decode-warm MLX `BufferCache` target retained when a CUDA engine
/// transitions from active serving back to idle (256 MiB).
pub const CUDA_IDLE_CACHE_TARGET_BYTES: u64 = 256 << 20;

/// Maximum bytes evicted in a single Windows WDDM `SoftTrimPhase::Prefill`
/// trim when cache memory exceeds the steady working cap.
const WIN_WDDM_PREFILL_MAX_TRIM_STEP: u64 = 512 << 20;

/// Pure parser for [`CUDA_MEMPOOL_RELEASE_THRESHOLD_MB_ENV`].
/// Accepts non-negative integers in MiB (`Some(0)` explicitly disables
/// retention); negative, empty, or non-integer values return `None`.
pub fn parse_cuda_mempool_release_threshold_mb(env_value: Option<&str>) -> Option<u64> {
    env_value?.trim().parse::<u64>().ok()
}

/// Pure computation of the steady-state `cudaMemPoolAttrReleaseThreshold` (in
/// bytes) for Windows WDDM CUDA.
///
/// `cudaMemPoolAttrReleaseThreshold` is compared by CUDA against the default
/// mempool's **total reserved memory** (active model weights + KV pools +
/// in-flight activations + MLX `BufferCache` + free warm segments in the pool).
/// Setting a flat 4 GiB threshold on a 36 GiB model would keep
/// `ReservedMemCurrent > ReleaseThreshold` permanently true and still trigger
/// WDDM `D3DKMTDestroyAllocation` unmaps on every sync.
///
/// Instead, when models/pools are resident (`summed_weights + summed_pools > 0`),
/// we set the threshold to `resident + working_cap + working_cap / 4` (clamped
/// to 85% of `total_device_bytes`), giving 4 GiB for MLX's `BufferCache` plus
/// 1 GiB for active prefill scratch and warm evicted segments while capping
/// total pool retention (avoiding excessive +8 GiB slack). When no models or
/// pools remain (`resident == 0`), the threshold returns to `0` so unloaded
/// memory returns to Windows OS cleanly.
pub fn compute_win_wddm_mempool_release_threshold(
    summed_weights: u64,
    summed_pools: u64,
    policy_cap_bytes: Option<u64>,
    total_device_bytes: u64,
    env_override_mb: Option<u64>,
) -> u64 {
    if let Some(mb) = env_override_mb {
        return mb.saturating_mul(1u64 << 20);
    }
    let resident = summed_weights.saturating_add(summed_pools);
    if resident == 0 {
        return 0;
    }
    let working_cap = policy_cap_bytes
        .unwrap_or(WIN_WDDM_CUDA_WORKING_CAP_BYTES)
        .min(WIN_WDDM_CUDA_WORKING_CAP_BYTES);
    let slack = working_cap.saturating_add(working_cap / 4);
    let desired = resident.saturating_add(slack);
    if total_device_bytes > 0 {
        let max_safe = (total_device_bytes / 20).saturating_mul(17);
        desired.min(max_safe)
    } else {
        desired
    }
}

/// Apply the steady-state Windows WDDM CUDA default mempool
/// `cudaMemPoolAttrReleaseThreshold`, memoized so repeated recomputes with the
/// same threshold (e.g. per-turn decode limits) issue zero FFI calls.
pub(crate) fn configure_win_wddm_cuda_mempool_release_threshold(
    summed_weights: u64,
    summed_pools: u64,
    policy_cap_bytes: Option<u64>,
) {
    use std::sync::atomic::{AtomicU64, Ordering};
    if !(cfg!(target_os = "windows") && crate::accelerator::host_has_cuda()) {
        return;
    }
    static LAST_APPLIED: AtomicU64 = AtomicU64::new(u64::MAX);
    let env_raw = std::env::var(CUDA_MEMPOOL_RELEASE_THRESHOLD_MB_ENV).ok();
    let env_override_mb = parse_cuda_mempool_release_threshold_mb(env_raw.as_deref());
    let total_device_bytes = crate::accelerator::caps().total_device_bytes;
    let threshold = compute_win_wddm_mempool_release_threshold(
        summed_weights,
        summed_pools,
        policy_cap_bytes,
        total_device_bytes,
        env_override_mb,
    );
    if threshold != u64::MAX && LAST_APPLIED.load(Ordering::Acquire) == threshold {
        return;
    }
    let applied = unsafe { sys::mlx_cuda_set_default_mempool_release_threshold(threshold) };
    if applied {
        if threshold != u64::MAX {
            LAST_APPLIED.store(threshold, Ordering::Release);
        }
        tracing::info!(
            "[cache_limit] Windows CUDA default mempool release threshold set to {:.2} GB \
             (weights={:.1}GB, pools={:.1}GB, working_cap={:.1}GB)",
            threshold as f64 / (1u64 << 30) as f64,
            summed_weights as f64 / (1u64 << 30) as f64,
            summed_pools as f64 / (1u64 << 30) as f64,
            policy_cap_bytes.unwrap_or(WIN_WDDM_CUDA_WORKING_CAP_BYTES) as f64
                / (1u64 << 30) as f64,
        );
    }
}

/// Compute the target cache size for a Windows WDDM CUDA `Prefill`
/// [`soft_trim_cache`] call, or `None` when no trim is needed.
///
/// On Windows WDDM, [`crate::cache_limit::CacheLimitCoordinator`] caps
/// `mlx_set_cache_limit` at [`WIN_WDDM_CUDA_WORKING_CAP_BYTES`] (4 GiB), so
/// MLX's `BufferCache` evicts stale entries incrementally on `free()` right at
/// the cap into the warm CUDA mempool. `soft_trim_cache(Prefill)` therefore
/// leaves cache untouched while `cache_bytes <= ceiling` (`min(active_cap, 4 GiB)`),
/// and if cache somehow exceeds `ceiling` (deferred frees or an explicit larger
/// `MLX_CACHE_LIMIT_GB`), trims incrementally by at most 512 MiB instead of
/// cliff-dumping half the prefill working set.
///
/// An explicit `Some(0)` cache cap still drains immediately to `0`.
pub fn win_wddm_prefill_soft_trim_target(
    cache_bytes: u64,
    active_cap_bytes: Option<u64>,
    high_water_fallback: u64,
) -> Option<u64> {
    if active_cap_bytes == Some(0) {
        return (cache_bytes > 0).then_some(0);
    }
    let ceiling = active_cap_bytes
        .unwrap_or(high_water_fallback)
        .min(WIN_WDDM_CUDA_WORKING_CAP_BYTES);
    if cache_bytes <= ceiling {
        return None;
    }
    if ceiling == 0 {
        return Some(0);
    }
    let step = (ceiling / 2).clamp(1, WIN_WDDM_PREFILL_MAX_TRIM_STEP);
    let floor_target = ceiling.saturating_sub(step);
    let target = cache_bytes
        .saturating_sub(WIN_WDDM_PREFILL_MAX_TRIM_STEP)
        .max(floor_target);
    Some(target)
}

/// Maximum bytes evicted in a single Metal `Pressure::Normal` soft-trim step
/// when cache memory exceeds `active_cap_bytes`.
const METAL_NORMAL_MAX_TRIM_STEP: u64 = 512 << 20;

/// Lock-free 250 ms cached read of host memory pressure for Metal
/// [`soft_trim_cache`], avoiding per-slice `sysctlbyname` overhead while still
/// reacting rapidly to `Warning` / `Critical` transitions.
fn cached_metal_pressure() -> Option<crate::engine::governor::host::Pressure> {
    use crate::engine::governor::host::Pressure;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    const POLL_INTERVAL_MS: u64 = 250;
    const STATE_UNINIT: u64 = 0;
    const STATE_NONE: u64 = 1;
    const STATE_NORMAL: u64 = 2;
    const STATE_WARNING: u64 = 3;
    const STATE_CRITICAL: u64 = 4;

    static EPOCH: OnceLock<Instant> = OnceLock::new();
    // Packed as `(elapsed_ms << 3) | state`.
    static CACHED: AtomicU64 = AtomicU64::new(STATE_UNINIT);

    let now_ms = EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let packed = CACHED.load(Ordering::Relaxed);
    let state = packed & 0b111;
    let last_ms = packed >> 3;
    if state != STATE_UNINIT && now_ms.saturating_sub(last_ms) < POLL_INTERVAL_MS {
        return match state {
            STATE_NORMAL => Some(Pressure::Normal),
            STATE_WARNING => Some(Pressure::Warning),
            STATE_CRITICAL => Some(Pressure::Critical),
            _ => None,
        };
    }
    let fresh = crate::engine::governor::host::query_pressure();
    let fresh_state = match fresh {
        Some(Pressure::Normal) => STATE_NORMAL,
        Some(Pressure::Warning) => STATE_WARNING,
        Some(Pressure::Critical) => STATE_CRITICAL,
        None => STATE_NONE,
    };
    CACHED.store((now_ms << 3) | fresh_state, Ordering::Relaxed);
    fresh
}

/// Pure Metal soft-trim target computation for [`soft_trim_cache`].
///
/// Returns `Some(target_bytes)` when MLX's Metal `BufferCache` should be
/// trimmed down to `target_bytes`, or `None` when the cache should stay warm.
///
/// Under [`crate::engine::governor::host::Pressure::Normal`] with a positive
/// `CacheLimitCoordinator` cap (`active_cap_bytes = Some(cap)`), MLX's own
/// `BufferCache` already enforces `<= cap` incrementally on `free()` without
/// wiping `ResidencySets`, so `soft_trim_cache` leaves cache untouched while
/// `cache_bytes <= cap` and trims incrementally (at most 512 MiB per step down
/// to `cap`) if deferred frees push `cache_bytes > cap`.
///
/// Under [`crate::engine::governor::host::Pressure::Warning`] or unknown
/// pressure (`None`), applies a conservative 2× hysteresis trim capped at
/// `1 GiB` (`Prefill`) or `512 MiB` (`Decode`). Under
/// [`crate::engine::governor::host::Pressure::Critical`] or an explicit
/// `Some(0)` cap, drains immediately to `0`.
#[allow(private_interfaces)]
pub fn metal_soft_trim_target(
    phase: SoftTrimPhase,
    cache_bytes: u64,
    active_cap_bytes: Option<u64>,
    total_device_bytes: u64,
    pressure: Option<crate::engine::governor::host::Pressure>,
) -> Option<u64> {
    use crate::engine::governor::host::Pressure;
    const MIB_512: u64 = 512 << 20;
    const GIB_1: u64 = 1u64 << 30;

    if cache_bytes == 0 {
        return None;
    }
    if active_cap_bytes == Some(0) {
        return Some(0);
    }
    match pressure {
        Some(Pressure::Critical) => Some(0),
        Some(Pressure::Warning) | None => {
            let eff_cap = active_cap_bytes.unwrap_or(total_device_bytes);
            let phase_cap = match phase {
                SoftTrimPhase::Prefill => GIB_1,
                SoftTrimPhase::Decode => MIB_512,
            };
            let high_water = (eff_cap / 2).min(phase_cap);
            (cache_bytes > high_water).then_some(high_water / 2)
        }
        Some(Pressure::Normal) => match active_cap_bytes {
            Some(cap) => {
                if cache_bytes <= cap {
                    None
                } else {
                    Some(
                        cache_bytes
                            .saturating_sub(METAL_NORMAL_MAX_TRIM_STEP)
                            .max(cap),
                    )
                }
            }
            None => {
                let (high_water, target) = match phase {
                    SoftTrimPhase::Prefill => {
                        let hi = crate::accelerator::metal_cache_clear_threshold_for(
                            None,
                            total_device_bytes,
                        )
                        .max(0.0) as u64;
                        (hi, hi / 2)
                    }
                    SoftTrimPhase::Decode => {
                        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Decode, total_device_bytes)
                    }
                };
                (cache_bytes > high_water).then_some(target)
            }
        },
    }
}

/// Release excess warm Metal `BufferCache` memory once the engine transitions
/// from active serving back to idle.
///
/// Uses [`SoftTrimPhase::Decode`] 2× hysteresis bounds (`<= 1 GiB` high-water
/// → `<= 512 MiB` target, or tighter under small caps) so active serving keeps
/// its full `<= active_cap` Metal working set warm without `ResidencySets`
/// ping-pong while idle periods still return burst prefill buffers to macOS.
/// No-op on non-Metal hosts.
pub fn trim_metal_cache_on_idle() -> u64 {
    if !crate::accelerator::metal_ops_available() {
        return 0;
    }
    let cap = crate::cache_limit::coordinator()
        .active_cap_bytes()
        .map(|c| c as u64)
        .unwrap_or_else(|| crate::accelerator::caps().total_device_bytes);
    let (high_water, target) = soft_trim_bounds_for_metal_cap(SoftTrimPhase::Decode, cap);
    trim_cache_if_above(high_water, target)
}

/// Pure predicate deciding whether CUDA device memory pressure is currently
/// tight enough to justify releasing warm idle caches / VMM extents / scratch.
///
/// When memory is plentiful, warm CUDA `BufferCache` (`<= 4 GiB`), default
/// mempool segments, VMM extents, and `SafePlePool` buffers stay resident so
/// back-to-back prefill/decode pays zero WDDM/allocator/remap overhead.
///
/// Rules:
/// - Tight when an explicit or tight-fit coordinator cap is `<= 1 GiB`
///   (including `Some(0)`).
/// - Tight when dynamic free memory is known (`Some(free)`) on a positive
///   `total_bytes` device and `free < floor`, where
///   `floor = (total / 10).max(min(4 GiB, total / 4)).min(12 GiB)`.
/// - Otherwise `false` (never speculatively evict warm CUDA pools when
///   pressure cannot be proven).
#[inline]
pub fn cuda_memory_pressure_is_tight(
    free_bytes: Option<u64>,
    total_bytes: u64,
    active_cap_bytes: Option<u64>,
) -> bool {
    const GIB_1: u64 = 1u64 << 30;
    const GIB_4: u64 = 4u64 << 30;
    const GIB_12: u64 = 12u64 << 30;

    if active_cap_bytes.is_some_and(|cap| cap <= GIB_1) {
        return true;
    }
    if let Some(free) = free_bytes
        && total_bytes > 0
    {
        let floor = (total_bytes / 10)
            .max(GIB_4.min(total_bytes / 4))
            .min(GIB_12);
        return free < floor;
    }
    false
}

/// Live wrapper around [`cuda_memory_pressure_is_tight`] querying the active
/// CUDA device's free/total memory and the `CacheLimitCoordinator`'s active
/// cap. Always `false` on Metal / CPU hosts.
pub fn cuda_memory_pressure_is_tight_now() -> bool {
    if crate::accelerator::host_has_metal() || !crate::accelerator::cuda_ops_available() {
        return false;
    }
    // Preserve `Some(0)` when the CUDA probe succeeds with 0 free bytes (an
    // exhausted device MUST still reclaim), returning `None` only on probe error.
    let mut free_raw = 0u64;
    let rc = unsafe { sys::mlx_device_free_memory(&mut free_raw) };
    let free = (rc == 0).then_some(free_raw);
    let total = crate::accelerator::caps().total_device_bytes;
    let active_cap = crate::cache_limit::coordinator()
        .active_cap_bytes()
        .map(|c| c as u64);
    cuda_memory_pressure_is_tight(free, total, active_cap)
}

/// Pure target computation for [`trim_cuda_cache_on_idle`] and
/// [`trim_cuda_cache_on_reset`]: retains at most [`CUDA_IDLE_CACHE_TARGET_BYTES`]
/// (256 MiB) of decode-warm MLX `BufferCache` buffers, or tighter when
/// `active_cap_bytes` is smaller (including `Some(0)`).
#[inline]
pub fn cuda_idle_cache_target_bytes(active_cap_bytes: Option<u64>) -> u64 {
    match active_cap_bytes {
        Some(cap) => cap.min(CUDA_IDLE_CACHE_TARGET_BYTES),
        None => CUDA_IDLE_CACHE_TARGET_BYTES,
    }
}

/// Release excess warm CUDA `BufferCache` and default-mempool memory once the
/// engine transitions from active serving back to idle **only** when CUDA
/// memory pressure is tight ([`cuda_memory_pressure_is_tight_now`]).
///
/// When memory is plentiful, returns `0` immediately without trimming
/// `BufferCache` or calling `mlx_cuda_trim_default_mempool(0)` so back-to-back
/// prefill/decode keeps its warm `<= 4 GiB` `BufferCache` and default mempool
/// resident with zero WDDM/allocator overhead. No-op on Metal / CPU hosts.
pub fn trim_cuda_cache_on_idle() -> u64 {
    if !cuda_memory_pressure_is_tight_now() {
        return 0;
    }
    trim_cuda_cache_on_reset()
}

/// Unconditionally LRU-trim CUDA's `BufferCache` down to at most
/// [`CUDA_IDLE_CACHE_TARGET_BYTES`] (256 MiB, or tighter under smaller caps)
/// and trim the CUDA default mempool (`min_bytes_to_keep = 0`).
///
/// Intended strictly for explicit `reset_caches(ResetScope::Command)` paths so
/// operator/caller-initiated resets still reclaim burst prefill memory even on
/// abundant-memory machines. No-op on Metal / CPU hosts.
pub fn trim_cuda_cache_on_reset() -> u64 {
    if crate::accelerator::host_has_metal() || !crate::accelerator::cuda_ops_available() {
        return 0;
    }
    let active_cap = crate::cache_limit::coordinator()
        .active_cap_bytes()
        .map(|c| c as u64);
    let target = cuda_idle_cache_target_bytes(active_cap);
    let freed = trim_cache_if_above(target, target);
    unsafe {
        let _ = sys::mlx_cuda_trim_default_mempool(0);
    }
    freed
}

/// Soft-trim MLX's caching allocator using backend-aware hysteresis bounds for
/// `phase`.
///
/// Only trims when current cache memory exceeds `high_water`, evicting oldest
/// LRU buffers down to `target` without synchronizing GPU streams, clearing
/// external scratch arenas, or triggering WDDM `cudaMemPoolTrimTo(0)` stalls.
///
/// On Windows WDDM CUDA during [`SoftTrimPhase::Prefill`], cache within the
/// `<= 4 GiB` steady working band is left warm for `CudaAllocator::free()`'s
/// incremental LRU eviction; only excursions above the ceiling are trimmed
/// incrementally (at most 512 MiB per call).
///
/// On Metal, delegates to [`metal_soft_trim_target`] with a 250 ms cached host
/// pressure sample so normal serving keeps the `<= active_cap` working set warm
/// without `BufferCache`/`ResidencySets` ping-pong thrash while `Warning` /
/// `Critical` pressure trims aggressively.
#[inline]
pub fn soft_trim_cache(phase: SoftTrimPhase) -> u64 {
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_SOFT_TRIM_CALLS.with(|c| c.set(c.get() + 1));
    if cfg!(target_os = "windows")
        && phase == SoftTrimPhase::Prefill
        && crate::accelerator::cuda_ops_available()
    {
        let active_cap = crate::cache_limit::coordinator()
            .active_cap_bytes()
            .map(|c| c as u64);
        let (high_water_fallback, _) = soft_trim_bounds(phase);
        let cache = cache_memory_bytes();
        return match win_wddm_prefill_soft_trim_target(cache, active_cap, high_water_fallback) {
            Some(target) => trim_cache(target),
            None => 0,
        };
    }
    if crate::accelerator::metal_ops_available() {
        let cache = cache_memory_bytes();
        if cache == 0 {
            return 0;
        }
        let active_cap = crate::cache_limit::coordinator()
            .active_cap_bytes()
            .map(|c| c as u64);
        let total = crate::accelerator::caps().total_device_bytes;
        let pressure = cached_metal_pressure();
        return match metal_soft_trim_target(phase, cache, active_cap, total, pressure) {
            Some(target) => trim_cache(target),
            None => 0,
        };
    }
    let (high_water, target) = soft_trim_bounds(phase);
    trim_cache_if_above(high_water, target)
}

thread_local! {
    static FREE_RELEASED_SOURCES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Files whose [`FreeReleasedSources::enable`] ran with `on = true`, so a test
/// can check that every GGUF loader turns the guard on.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub static TEST_FREE_RELEASED_SITES: std::sync::Mutex<std::collections::BTreeSet<&str>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// While alive, each build eval point on this thread that can free source
/// arrays ([`materialize_weights`] chunks, `release_tiled_kquant_sources`,
/// eager CLEF residency units) also returns the freed buffers to the OS. Enable it for a build over a map
/// whose arrays are all materialized up front (GGUF preload): nothing later in
/// the build allocates source-sized buffers, so the freed sources would
/// otherwise pile up in the MLX buffer cache until the build ends (+5.4 GiB
/// peak footprint on Qwen3.8-27B, +0.7 GiB on Qwen3.6-35B-A3B). A lazy
/// safetensors map reuses them for the next loads instead.
#[must_use]
pub struct FreeReleasedSources(bool);

impl FreeReleasedSources {
    #[track_caller]
    pub fn enable(on: bool) -> Self {
        #[cfg(any(test, feature = "test-hooks"))]
        if on {
            TEST_FREE_RELEASED_SITES
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(std::panic::Location::caller().file());
        }
        Self(FREE_RELEASED_SOURCES.with(|flag| flag.replace(on)))
    }
}

impl Drop for FreeReleasedSources {
    fn drop(&mut self) {
        FREE_RELEASED_SOURCES.with(|flag| flag.set(self.0));
    }
}

/// Call after a build eval point that may have freed source arrays.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn free_released_sources() {
    free_released_sources_impl();
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn free_released_sources() {
    free_released_sources_impl();
}

fn free_released_sources_impl() {
    if FREE_RELEASED_SOURCES.with(std::cell::Cell::get) {
        clear_cache();
    }
}

/// Synchronize GPU — block until all pending GPU work completes
#[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
pub fn synchronize() {
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_SYNCHRONIZE_CALLS.with(|c| c.set(c.get() + 1));
    #[cfg(any(test, feature = "test-hooks"))]
    let watch = super::data::host_waits::begin_always("synchronize");
    unsafe {
        sys::mlx_synchronize();
    }
    #[cfg(any(test, feature = "test-hooks"))]
    super::data::host_waits::end(watch);
}

/// Synchronize and clear cache - prevents GPU timeout and memory pressure
/// This is the recommended function for long-running training loops
/// Internal Rust-only function - memory management is handled automatically by the trainer
#[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
pub fn synchronize_and_clear_cache() {
    #[cfg(any(test, feature = "test-hooks"))]
    let watch = super::data::host_waits::begin_always("synchronize_and_clear_cache");
    unsafe {
        sys::mlx_synchronize();
        sys::mlx_cuda_release_static_workspaces();
        sys::mlx_clear_cache();
    }
    trim_cuda_default_mempool_on_clear();
    #[cfg(any(test, feature = "test-hooks"))]
    super::data::host_waits::end(watch);
}

/// [`synchronize`] that fails on a native error without clearing the caching
/// allocator. MLX throws a failed GPU command's error (e.g. Metal OOM) once,
/// at the next synchronize, so callers checking whether prior async GPU work
/// succeeded must inspect this result.
#[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
pub fn synchronize_checked(context: &str) -> napi::Result<()> {
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_SYNCHRONIZE_CALLS.with(|c| c.set(c.get() + 1));
    #[cfg(any(test, feature = "test-hooks"))]
    super::data::arm_native_failure_at(context);
    #[cfg(any(test, feature = "test-hooks"))]
    let watch = super::data::host_waits::begin_always("synchronize_checked");
    let synchronized = unsafe { sys::mlx_synchronize() };
    #[cfg(any(test, feature = "test-hooks"))]
    super::data::host_waits::end(watch);
    if synchronized {
        Ok(())
    } else {
        let detail = super::data::take_native_error()
            .unwrap_or_else(|| "unknown native MLX exception".to_owned());
        Err(Error::from_reason(format!(
            "MLX synchronize failed in {context}: {detail}"
        )))
    }
}

/// [`synchronize_and_clear_cache`] that fails on a native error. MLX throws a
/// failed GPU command's error (e.g. Metal OOM) once, at the next
/// synchronize, so a caller that drops it runs on what the command wrote
/// (Splash `NativeRuntime::executionFailed`).
#[cfg(not(feature = "test-hooks"))]
#[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
pub(crate) fn synchronize_and_clear_cache_checked(context: &str) -> napi::Result<()> {
    synchronize_and_clear_cache_checked_inner(context)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
pub fn synchronize_and_clear_cache_checked(context: &str) -> napi::Result<()> {
    synchronize_and_clear_cache_checked_inner(context)
}

#[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
fn synchronize_and_clear_cache_checked_inner(context: &str) -> napi::Result<()> {
    #[cfg(any(test, feature = "test-hooks"))]
    super::data::arm_native_failure_at(context);
    #[cfg(any(test, feature = "test-hooks"))]
    let watch = super::data::host_waits::begin_always("synchronize_and_clear_cache_checked");
    let synchronized = unsafe { sys::mlx_synchronize() };
    #[cfg(any(test, feature = "test-hooks"))]
    super::data::host_waits::end(watch);
    let detail = if synchronized {
        None
    } else {
        Some(
            super::data::take_native_error()
                .unwrap_or_else(|| "unknown native MLX exception".to_owned()),
        )
    };
    unsafe {
        sys::mlx_cuda_release_static_workspaces();
        sys::mlx_clear_cache();
    }
    trim_cuda_default_mempool_on_clear();
    match detail {
        None => Ok(()),
        Some(detail) => Err(Error::from_reason(format!(
            "MLX synchronize failed in {context}: {detail}"
        ))),
    }
}

/// Default paged-decode-step cache cleanup cadence.
///
/// Per-step transients (~30+ MB across many layers from GDN/MoE/attention
/// intermediates) accumulate in MLX's caching allocator until cleared.
/// Each clear pairs a full `synchronize()` GPU stall with a cache wipe;
/// while the paged path's per-layer `synchronize_mlx()` inside
/// `LayerKVPool::gather_attention` already pays a per-step stall cost,
/// the additional pool-wide flush is not free.
///
/// We mirror DFlash's `_DECODE_CLEAR_CACHE_INTERVAL_TOKENS = 1024`
/// (see `dflash_mlx/engine/spec_epoch.py:71`): MLX's caching allocator
/// handles its own internal eviction and 1024 steps' worth of transients
/// fit comfortably within the M3 Max's 128 GB physical ceiling. Bumping
/// from 64 → 1024 cuts the number of forced stalls by 16× over a 1024-
/// token decode (16 stalls → 1).
///
/// Validated on `qwen3.5-4b` paged path at `max_new_tokens=1200` (which
/// crosses the new 1024-step boundary): peak memory is byte-identical
/// at 12.51 GB between `cadence=64` and `cadence=1024`, and decode
/// throughput improves ~2% (7.08 → 7.24 tok/s, wall 170.0s → 166.0s).
/// The flat path keeps its 256-step cadence because its compiled C++
/// forward has its own memory management.
///
/// Override at runtime by exporting `MLX_PAGED_DECODE_CACHE_CLEAR_INTERVAL`
/// (positive integer). The env var is read once on first use and cached;
/// invalid / non-positive values fall back to this default.
pub const PAGED_DECODE_CACHE_CLEAR_INTERVAL_DEFAULT: i32 = 1024;

/// Effective cadence — `MLX_PAGED_DECODE_CACHE_CLEAR_INTERVAL` env override
/// or [`PAGED_DECODE_CACHE_CLEAR_INTERVAL_DEFAULT`]. Read once on first call
/// and cached; subsequent reads hit the OnceLock fast path.
pub fn paged_decode_cache_clear_interval() -> i32 {
    use std::sync::OnceLock;
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(
        || match std::env::var("MLX_PAGED_DECODE_CACHE_CLEAR_INTERVAL") {
            Ok(s) => match s.trim().parse::<i32>() {
                Ok(n) if n > 0 => n,
                _ => PAGED_DECODE_CACHE_CLEAR_INTERVAL_DEFAULT,
            },
            Err(_) => PAGED_DECODE_CACHE_CLEAR_INTERVAL_DEFAULT,
        },
    )
}

/// Helper: clear MLX's caching allocator on every Nth paged decode step.
///
/// `step` is the zero-indexed decode step. Clears are gated on
/// `(step + 1) % paged_decode_cache_clear_interval() == 0` to match the
/// cadence used by the existing call sites and avoid clearing on step 0
/// (right after prefill, which is handled separately).
#[inline]
pub fn maybe_clear_cache_for_paged_step(step: i32) {
    if (step + 1) % paged_decode_cache_clear_interval() == 0 {
        soft_trim_cache(SoftTrimPhase::Decode);
    }
}

/// Default paged-prefill per-layer eval+clear cadence.
///
/// During paged prefill (`run_paged_prefill_chunk` / `run_paged_prefill_layer_loop`)
/// MLX's lazy evaluator stacks the per-layer activation graph into a single
/// monolithic compute DAG. For long contexts on large models the in-flight
/// hidden states + attention scores + MLP intermediates can balloon the
/// caching allocator's retention to ~50 GB before the post-prefill
/// `synchronize_and_clear_cache()` finally fires. On a 128 GB M3 Max with
/// the model weights already pinned (~37 GB for Q8 35B), this can drive
/// the system to 100 GB+ and trigger compression / near-OOM stalls.
///
/// Forcing `hidden_states.eval()` + `clear_cache()` every K layers materializes
/// the in-flight residual stream (so MLX evaluates everything that fed
/// into it — embedding, every prior layer's attention + MLP, every PLE
/// residual) and then releases the upstream graph nodes from the cache
/// pool. This caps the prefill peak to ~K layers' worth of activations
/// at the cost of N/K forced GPU stalls per prefill (~5–10 ms each on
/// M3 Max), which is negligible compared to a 30–60 s prefill.
///
/// Override at runtime via `MLX_PAGED_PREFILL_EVAL_INTERVAL` (positive
/// integer). Operators with more memory headroom can loosen (`=16`);
/// operators with less (M2 Air, etc.) can tighten (`=4`). The env var
/// is read once on first use and cached; invalid / non-positive values
/// fall back to this default.
pub const PAGED_PREFILL_EVAL_INTERVAL_DEFAULT: i32 = 8;

/// Effective paged-prefill eval+clear cadence — `MLX_PAGED_PREFILL_EVAL_INTERVAL`
/// env override or [`PAGED_PREFILL_EVAL_INTERVAL_DEFAULT`]. Read once on first
/// call and cached; subsequent reads hit the OnceLock fast path.
pub fn paged_prefill_eval_interval() -> i32 {
    use std::sync::OnceLock;
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| match std::env::var("MLX_PAGED_PREFILL_EVAL_INTERVAL") {
        Ok(s) => match s.trim().parse::<i32>() {
            Ok(n) if n > 0 => n,
            _ => PAGED_PREFILL_EVAL_INTERVAL_DEFAULT,
        },
        Err(_) => PAGED_PREFILL_EVAL_INTERVAL_DEFAULT,
    })
}

/// Default paged-prefill chunk size in tokens.
///
/// `0` means "the family default": single-shot for the families that have
/// one; Qwen3.5 dense and MoE read `forward::paged_prefill_chunk_rows`, which
/// runs 2,048-row chunks and caps a larger value at 2,048. Any positive value
/// is the number of new (non-cached) tokens to feed through the model per
/// chunk when the chunked-prefill driver is active.
///
/// Override at runtime via `MLX_PAGED_PREFILL_CHUNK_SIZE`. Negative values,
/// non-integer values, and unset env all collapse to this default. The env
/// var is read once on first call and cached via `OnceLock`; subsequent
/// reads hit the cached fast path.
pub const PAGED_PREFILL_CHUNK_SIZE_DEFAULT: i32 = 0;

/// Returns the configured paged-prefill chunk size in tokens.
///
/// Reads `MLX_PAGED_PREFILL_CHUNK_SIZE` env var once via OnceLock.
/// Returns 0 when env unset, set to 0, set to a negative number, or
/// unparseable — the family default (see `PAGED_PREFILL_CHUNK_SIZE_DEFAULT`).
pub fn paged_prefill_chunk_size() -> i32 {
    use std::sync::OnceLock;
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| parse_chunk_size(std::env::var("MLX_PAGED_PREFILL_CHUNK_SIZE").ok()))
}

/// Pure parser for the chunk-size env value. Extracted so it can be unit
/// tested without touching process env state (which `paged_prefill_chunk_size`
/// reads exactly once via `OnceLock` per process).
#[cfg(not(feature = "test-hooks"))]
fn parse_chunk_size(env_value: Option<String>) -> i32 {
    parse_chunk_size_inner(env_value)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_chunk_size(env_value: Option<String>) -> i32 {
    parse_chunk_size_inner(env_value)
}

fn parse_chunk_size_inner(env_value: Option<String>) -> i32 {
    match env_value {
        Some(s) => s
            .trim()
            .parse::<i32>()
            .ok()
            .filter(|&n| n >= 0)
            .unwrap_or(PAGED_PREFILL_CHUNK_SIZE_DEFAULT),
        None => PAGED_PREFILL_CHUNK_SIZE_DEFAULT,
    }
}

/// Helper: eval `hidden_states` + clear the MLX caching allocator every
/// `paged_prefill_eval_interval()` layers during a paged prefill loop.
///
/// `layer_idx` is the zero-indexed layer that just produced `hidden_states`
/// (so the call site fires at the BOTTOM of the per-layer body). Gated on
/// `(layer_idx + 1) % paged_prefill_eval_interval() == 0` so we never fire
/// on the very first layer (saves one stall when the interval is large
/// relative to the layer count) and we always fire at boundaries that
/// align with K layers of completed work.
///
/// The eval MUST be on the residual-stream tensor — that's what every
/// upstream layer feeds into, so MLX materializes the entire dependency
/// chain and `clear_cache` can then release it. Eval'ing a different
/// tensor (e.g. an attention K/V) lets MLX skip the rest of the graph
/// and the memory peak persists.
#[inline]
pub fn maybe_eval_clear_for_paged_prefill_layer(
    layer_idx: usize,
    hidden_states: &super::MxArray,
) -> napi::Result<()> {
    let interval = paged_prefill_eval_interval();
    if interval <= 0 {
        return Ok(());
    }
    if (layer_idx + 1).is_multiple_of(interval as usize) {
        super::MxArray::eval_arrays_with_context(&[hidden_states], "paged_prefill_layer_barrier")?;
        soft_trim_cache(SoftTrimPhase::Prefill);
    }
    Ok(())
}

/// Default `PrivacyFilterModel::classify()` cache-clear cadence, in calls.
///
/// `classify()` is a single-shot (non-autoregressive) forward pass with no
/// caller-supplied step counter, so unlike the paged-decode path this counts
/// *calls* rather than *steps*. The old behavior called
/// [`synchronize_and_clear_cache`] unconditionally after every call — a full
/// GPU stall plus an allocator wipe on top of the actual forward pass, every
/// single time `classify()` runs. For the module's stated use case
/// (PII-scanning a stream of chat messages / document chunks) that tax is
/// paid on every message.
///
/// Unlike the paged-decode / paged-prefill loops, `privacy_filter` model
/// loads never register with [`crate::cache_limit::CacheLimitCoordinator`]
/// (see `models/privacy_filter/persistence.rs::load_from_directory`), so
/// MLX's caching allocator has no size cap of its own for this model — an
/// aggressive cadence would let the cache grow without bound across a long
/// classify stream. The default here is therefore deliberately far more
/// conservative than [`PAGED_DECODE_CACHE_CLEAR_INTERVAL_DEFAULT`] (1024):
/// 8 calls' worth of a small 8-layer/640-hidden forward pass's transients is
/// a few tens of MB at most, while still cutting the number of forced
/// stalls+wipes by 8× over an uninterrupted stream.
///
/// Override at runtime via `MLX_PRIVACY_FILTER_CACHE_CLEAR_INTERVAL`
/// (positive integer). The env var is read once on first use and cached;
/// invalid / non-positive values fall back to this default.
pub const PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT: i32 = 8;

/// Effective cadence — `MLX_PRIVACY_FILTER_CACHE_CLEAR_INTERVAL` env override
/// or [`PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT`]. Read once on first
/// call and cached; subsequent reads hit the OnceLock fast path.
pub fn privacy_filter_cache_clear_interval() -> i32 {
    use std::sync::OnceLock;
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_privacy_filter_cache_clear_interval(
            std::env::var("MLX_PRIVACY_FILTER_CACHE_CLEAR_INTERVAL").ok(),
        )
    })
}

/// Pure parser for the privacy-filter cache-clear-interval env value.
/// Extracted so it can be unit tested without touching process env state
/// (which `privacy_filter_cache_clear_interval` reads exactly once via
/// `OnceLock` per process).
#[cfg(not(feature = "test-hooks"))]
fn parse_privacy_filter_cache_clear_interval(env_value: Option<String>) -> i32 {
    parse_privacy_filter_cache_clear_interval_inner(env_value)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_privacy_filter_cache_clear_interval(env_value: Option<String>) -> i32 {
    parse_privacy_filter_cache_clear_interval_inner(env_value)
}

fn parse_privacy_filter_cache_clear_interval_inner(env_value: Option<String>) -> i32 {
    match env_value {
        Some(s) => s
            .trim()
            .parse::<i32>()
            .ok()
            .filter(|&n| n > 0)
            .unwrap_or(PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT),
        None => PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT,
    }
}

/// Pure predicate: should call number `call_number` (1-indexed count of
/// `classify()` invocations since process start) trigger a cache clear at
/// the given `interval`? Extracted so the cadence boundary logic is
/// unit-testable without the process-wide atomic counter or a live MLX
/// context.
#[cfg(not(feature = "test-hooks"))]
fn should_clear_for_privacy_filter_call(call_number: i64, interval: i32) -> bool {
    should_clear_for_privacy_filter_call_inner(call_number, interval)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn should_clear_for_privacy_filter_call(call_number: i64, interval: i32) -> bool {
    should_clear_for_privacy_filter_call_inner(call_number, interval)
}

fn should_clear_for_privacy_filter_call_inner(call_number: i64, interval: i32) -> bool {
    interval > 0 && call_number % i64::from(interval) == 0
}

/// Helper: clear MLX's caching allocator on every Nth call to
/// `PrivacyFilterModel::classify()`.
///
/// Unlike [`maybe_clear_cache_for_paged_step`], `classify()` has no
/// caller-supplied step index — every call is an independent forward pass
/// — so this keeps its own process-wide call counter (shared across every
/// loaded `PrivacyFilterModel` instance, since MLX's caching allocator is
/// itself process-wide).
///
/// Deliberately does **not** call [`synchronize`] first: `classify()`
/// already forces the entire forward-pass graph to complete on the GPU via
/// `probs.eval()` / `log_probs.eval()` before reaching this call (mirroring
/// how [`maybe_clear_cache_for_paged_step`] relies on the paged loop's own
/// per-step sync rather than synchronizing again here).
#[inline]
pub fn maybe_clear_cache_for_privacy_filter_call() {
    use std::sync::atomic::{AtomicI64, Ordering};
    static CALLS: AtomicI64 = AtomicI64::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if should_clear_for_privacy_filter_call(n, privacy_filter_cache_clear_interval()) {
        if crate::accelerator::metal_ops_available() || crate::accelerator::cuda_ops_available() {
            trim_cache_if_above(256 << 20, 64 << 20);
        } else {
            clear_cache();
        }
    }
}

/// Get actively used memory in bytes (excludes cached memory).
/// Internal Rust-only function — use memoryCleanupThreshold config for
/// memory-based cleanup.
///
/// Returns 0.0 when the underlying FFI shim catches a C++ exception (-1
/// return on the fallible API). For dashboards / heuristics this is the
/// safest fallback: a degraded-Metal host has no meaningful "active"
/// number to report.
pub fn get_active_memory() -> f64 {
    active_memory_bytes() as f64
}

/// [`get_active_memory`] in bytes.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn active_memory_bytes() -> u64 {
    active_memory_bytes_impl()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn active_memory_bytes() -> u64 {
    active_memory_bytes_impl()
}

fn active_memory_bytes_impl() -> u64 {
    let mut v: u64 = 0;
    let rc = unsafe { sys::mlx_get_active_memory(&mut v) };
    if rc != 0 { 0 } else { v }
}

/// Active MLX allocations that admission cannot reclaim on demand: total
/// active bytes minus volatile/empty anonymous banks.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn anonymous_active_memory() -> f64 {
    anonymous_active_memory_inner()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn anonymous_active_memory() -> f64 {
    anonymous_active_memory_inner()
}

fn anonymous_active_memory_inner() -> f64 {
    let reclaimable = crate::array::purgeable::reclaimable_purgeable_bytes();
    (get_active_memory() as u64).saturating_sub(reclaimable) as f64
}

/// Get cache memory size in bytes.
/// Internal Rust-only function — use memoryCleanupThreshold config for
/// memory-based cleanup. Returns 0.0 if the shim caught an exception.
pub fn get_cache_memory() -> f64 {
    cache_memory_bytes() as f64
}

/// [`get_cache_memory`] in bytes.
pub fn cache_memory_bytes() -> u64 {
    let mut v: u64 = 0;
    let rc = unsafe { sys::mlx_get_cache_memory(&mut v) };
    if rc != 0 { 0 } else { v }
}

/// Get peak memory usage in bytes.
/// Internal Rust-only function. Returns 0.0 if the shim caught an
/// exception.
pub fn get_peak_memory() -> f64 {
    let mut v: u64 = 0;
    let rc = unsafe { sys::mlx_get_peak_memory(&mut v) };
    if rc != 0 { 0.0 } else { v as f64 }
}

/// Reset peak memory counter to zero.
/// Internal Rust-only function. Best-effort: silently ignores the failure
/// return on degraded-Metal hosts (the cleanup hooks that call this don't
/// have an error channel).
pub fn reset_peak_memory() {
    let _ = unsafe { sys::mlx_reset_peak_memory() };
}

/// Get current memory limit in bytes, or 0.0 if the shim caught an exception.
/// Internal Rust-only function.
pub fn get_memory_limit() -> f64 {
    memory_limit_bytes() as f64
}

/// [`get_memory_limit`] in bytes.
pub(crate) fn memory_limit_bytes() -> u64 {
    let mut v: u64 = 0;
    let rc = unsafe { sys::mlx_get_memory_limit(&mut v) };
    if rc != 0 { 0 } else { v }
}

/// Set memory limit (guideline for max memory use).
/// Returns the previous limit, or 0.0 if the shim caught an exception.
/// Internal Rust-only function.
pub fn set_memory_limit(limit: f64) -> f64 {
    set_memory_limit_bytes(limit as u64) as f64
}

/// [`set_memory_limit`] in bytes.
pub(crate) fn set_memory_limit_bytes(limit: u64) -> u64 {
    let mut prev: u64 = 0;
    let rc = unsafe { sys::mlx_set_memory_limit(limit, &mut prev) };
    if rc != 0 { 0 } else { prev }
}

/// Set cache limit (controls memory pool/cache size).
/// This limits how much memory MLX pre-allocates for caching.
/// Returns the previous limit in bytes on success, or
/// [`SetCacheLimitError`] when the underlying FFI shim caught a C++
/// exception (the cap was NOT applied).
///
/// Use this to reduce memory pre-allocation, which can prevent the
/// "100GB Alloc" issue on high-memory systems.
///
/// The fallible signature lets the [`crate::cache_limit::CacheLimitCoordinator`]
/// distinguish between "successfully applied a 0-byte cap" (legitimate
/// disable) and "FFI caught an exception so the cap was never set" — the
/// prior infallible signature collapsed the latter into `0.0`, which the
/// coordinator then memoized as `last_applied = Some(0)` and used to
/// suppress retries on later calls.
///
/// # Example
/// ```ignore
/// // Limit cache to 32GB
/// set_cache_limit(32.0 * 1024.0 * 1024.0 * 1024.0).unwrap();
/// ```
pub fn set_cache_limit(limit: f64) -> Result<f64, SetCacheLimitError> {
    let mut prev: u64 = 0;
    let rc = unsafe { sys::mlx_set_cache_limit(limit as u64, &mut prev) };
    if rc != 0 {
        Err(SetCacheLimitError)
    } else {
        Ok(prev as f64)
    }
}

/// TF32 for f32 GEMM/SDPA ops this thread encodes: `None` follows
/// `MLX_ENABLE_TF32`, `Some(false)` forces true f32 (NAX GPUs otherwise run
/// f32 GEMMs with M > 1 in TF32), `Some(true)` allows TF32.
pub fn set_thread_tf32(mode: Option<bool>) {
    let m = match mode {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    unsafe { sys::mlx_set_thread_tf32(m) }
}

/// Last thread-local TF32 mode set on this thread via [`set_thread_tf32`].
pub fn thread_tf32_override() -> Option<bool> {
    match unsafe { sys::mlx_get_thread_tf32() } {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// Current effective MLX TF32 setting on the calling thread
/// (`mlx::core::env::enable_tf32()`). Pure CPU; does not touch the GPU.
pub fn enable_tf32() -> bool {
    unsafe { sys::mlx_enable_tf32() }
}

/// Clear MLX's compiler cache (traced computation graphs)
/// Call this after autograd operations to release traced graph memory
/// Returns true on success, false on failure (error details printed to stderr)
pub fn compile_clear_cache() -> bool {
    unsafe { sys::mlx_compile_clear_cache() }
}

/// Heavy cleanup: synchronize, clear cache, clear compiler cache, and reset peak memory tracking
/// Use periodically (every 25-50 steps) to prevent GPU timeout in long-running training
/// Internal Rust-only function - memory management is handled automatically by the trainer
/// Note: We ignore return values here since cleanup is best-effort (errors logged to stderr)
pub fn heavy_cleanup() {
    unsafe {
        sys::mlx_synchronize();
        sys::mlx_cuda_release_static_workspaces();
        sys::mlx_clear_cache();
        let _ = sys::mlx_compile_clear_cache(); // ignore result, errors logged to stderr
        let _ = sys::mlx_reset_peak_memory(); // best-effort; -1 on degraded-Metal
    }
    trim_cuda_default_mempool_on_clear();
}

const WEIGHT_MATERIALIZE_DEFAULT_CHUNK_MB: usize = 512;
const WEIGHT_MATERIALIZE_MIN_CHUNK_MB: usize = 64;
const WEIGHT_MATERIALIZE_MAX_CHUNK_MB: usize = 1024;

fn weight_materialize_chunk_budget(max_working_set: usize) -> (usize, &'static str) {
    if let Ok(raw) = std::env::var("MLX_WEIGHT_MATERIALIZE_CHUNK_MB")
        && let Ok(mb) = raw.trim().parse::<usize>()
        && mb > 0
    {
        return (mb.saturating_mul(1 << 20), "env");
    }

    if max_working_set > 0 {
        let dynamic = max_working_set / 128;
        let clamped = dynamic.clamp(
            WEIGHT_MATERIALIZE_MIN_CHUNK_MB << 20,
            WEIGHT_MATERIALIZE_MAX_CHUNK_MB << 20,
        );
        return (clamped, "auto_working_set");
    }

    (WEIGHT_MATERIALIZE_DEFAULT_CHUNK_MB << 20, "fallback")
}

fn eval_weight_materialize_chunk(
    chunk_index: u32,
    total_chunks_hint: u32,
    chunk: &[&super::MxArray],
    chunk_bytes: usize,
) -> napi::Result<()> {
    let chunk_start = std::time::Instant::now();
    write_inference_trace(format_args!(
        "[MLX_TRACE] weight_materialize_chunk_start index={} total_hint={} arrays={} bytes_mb={:.1}",
        chunk_index,
        total_chunks_hint,
        chunk.len(),
        chunk_bytes as f64 / (1u64 << 20) as f64,
    ));

    if let Err(error) = super::MxArray::eval_arrays_with_context(chunk, "weight_materialize_chunk")
    {
        write_inference_trace(format_args!(
            "[MLX_TRACE] weight_materialize_chunk_error index={} arrays={} bytes_mb={:.1}",
            chunk_index,
            chunk.len(),
            chunk_bytes as f64 / (1u64 << 20) as f64,
        ));
        return Err(Error::from_reason(format!(
            "MLX eval failed while materializing weight chunk {chunk_index} ({:.1} MB, {} arrays): {error}",
            chunk_bytes as f64 / (1u64 << 20) as f64,
            chunk.len(),
        )));
    }

    write_inference_trace(format_args!(
        "[MLX_TRACE] weight_materialize_chunk_done index={} arrays={} bytes_mb={:.1} elapsed_ms={:.1}",
        chunk_index,
        chunk.len(),
        chunk_bytes as f64 / (1u64 << 20) as f64,
        elapsed_ms(chunk_start),
    ));
    free_released_sources();
    Ok(())
}

/// Proof that a [`materialize_weights`] pass has run, carrying what that pass
/// covered.
///
/// The fields are private to this module and there is no public constructor, so
/// only `materialize_weights` can mint one. A function that takes
/// `&WeightsResident` therefore cannot be called before the weights have been
/// read off disk — the compiler rejects it, no source-order convention needed.
///
/// The cold tier depends on that ordering. MLX loads safetensors lazily: the
/// loader opens one `O_RDONLY` fd per shard and the bulk bytes arrive later, at
/// the `pread` inside this materialize pass. A weight identity computed before
/// that pass describes bytes an in-place, same-inode shard rewrite can still
/// replace, and the identity is never re-derived at read time — so persisted KV
/// would be filed under weights the process never ran.
///
/// The counters are part of the proof rather than telemetry: an empty
/// `materialize_weights(&[])` also mints a witness, so
/// `cold_tier::build_model_fingerprint` refuses a witness that materialized
/// nothing. Without that, the ordering gate would be launderable by an empty
/// call placed above the attach.
///
/// What the counters do NOT prove is that every array the model will read was
/// in the pass. A loader that leaves one weight out of `materialize_weights`
/// still `pread`s it after the fingerprint, and nothing here can see that. The
/// counters bound the laundering hole, they do not close the coverage one. A
/// loader that materializes in several passes must therefore fold them with
/// [`WeightsResident::and`] rather than let the last one shadow the rest.
pub struct WeightsResident {
    arrays: usize,
    bytes: u64,
}

impl WeightsResident {
    /// Number of arrays the materialize pass evaluated.
    pub fn arrays(&self) -> usize {
        self.arrays
    }

    /// Total bytes those arrays occupy.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Fold a later materialize pass into this witness.
    ///
    /// A loader that materializes in more than one pass (qwen3_5 and
    /// qwen3_5_moe run a text pass and then a vision pass) must prove coverage
    /// of ALL of them. Shadowing one witness with the next keeps the ordering
    /// property — the later value is only in scope below the later pass — but
    /// narrows `build_model_fingerprint`'s zero-coverage fail-safe to whatever
    /// the LAST pass happened to read. Combining keeps both.
    ///
    /// Saturating: the counts are a coverage floor, and an overflow must not
    /// wrap one to zero and re-open the door the fail-safe closes.
    #[must_use]
    pub fn and(self, later: WeightsResident) -> Self {
        Self {
            arrays: self.arrays.saturating_add(later.arrays),
            bytes: self.bytes.saturating_add(later.bytes),
        }
    }

    /// Forge a witness with chosen counts so tests can drive the callers that
    /// require one — including the zero-coverage case the fingerprint refuses.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn for_test(arrays: usize, bytes: u64) -> Self {
        Self { arrays, bytes }
    }
}

/// Materialize mmap-backed weight arrays in byte-budgeted chunks.
///
/// A single eval on all weights can cause Metal command buffer timeouts
/// on large models (e.g. 65GB bf16). This function queries GPU memory
/// via `max_recommended_working_set_size` and chunks eval calls so each
/// batch stays within a fraction of available GPU memory.
///
/// Returns a [`WeightsResident`] witness describing what was materialized.
/// Callers that only need the side effect discard it; callers whose
/// correctness depends on running AFTER the shard bytes are resident take it as
/// an argument (see [`WeightsResident`]).
pub fn materialize_weights(arrays: &[&super::MxArray]) -> napi::Result<WeightsResident> {
    use tracing::info;

    if arrays.is_empty() {
        return Ok(WeightsResident {
            arrays: 0,
            bytes: 0,
        });
    }

    let start = std::time::Instant::now();
    let total = arrays.len();

    let max_working_set = crate::stream::WiredLimitContext::get_max_working_set_size();
    let (budget, budget_source) = weight_materialize_chunk_budget(max_working_set);

    // Sum total bytes to decide: single eval or chunked
    let total_bytes: usize = arrays.iter().map(|a| a.nbytes()).sum();
    let total_chunks_hint = u32::try_from(total_bytes.div_ceil(budget.max(1))).unwrap_or(u32::MAX);

    write_inference_trace(format_args!(
        "[MLX_TRACE] weight_materialize_start arrays={} total_gb={:.2} budget_mb={:.0} budget_source={} max_working_set_gb={:.1}",
        total,
        total_bytes as f64 / (1u64 << 30) as f64,
        budget as f64 / (1u64 << 20) as f64,
        budget_source,
        max_working_set as f64 / (1u64 << 30) as f64,
    ));

    if total_bytes <= budget {
        // Small enough for a single eval call
        eval_weight_materialize_chunk(1, 1, arrays, total_bytes)?;
        info!(
            "Materialized {} weight arrays ({:.1} GB) in {:.2}s",
            total,
            total_bytes as f64 / (1u64 << 30) as f64,
            start.elapsed().as_secs_f64()
        );
    } else {
        // Chunk by byte budget to avoid Metal command buffer timeout
        let mut chunk_start = 0;
        let mut chunk_bytes: usize = 0;
        let mut num_chunks = 0u32;

        for i in 0..total {
            chunk_bytes += arrays[i].nbytes();

            if chunk_bytes >= budget || i == total - 1 {
                let chunk = &arrays[chunk_start..=i];
                num_chunks += 1;
                eval_weight_materialize_chunk(num_chunks, total_chunks_hint, chunk, chunk_bytes)?;
                chunk_start = i + 1;
                chunk_bytes = 0;
            }
        }

        info!(
            "Materialized {} weight arrays ({:.1} GB) in {} chunks ({:.2}s, budget {:.0} MB)",
            total,
            total_bytes as f64 / (1u64 << 30) as f64,
            num_chunks,
            start.elapsed().as_secs_f64(),
            budget as f64 / (1u64 << 20) as f64,
        );
    }
    write_inference_trace(format_args!(
        "[MLX_TRACE] weight_materialize_done arrays={} total_gb={:.2} elapsed_ms={:.1}",
        total,
        total_bytes as f64 / (1u64 << 30) as f64,
        elapsed_ms(start),
    ));
    Ok(WeightsResident {
        arrays: total,
        bytes: total_bytes as u64,
    })
}
