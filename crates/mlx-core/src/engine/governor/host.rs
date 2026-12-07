//! The host's memory and macOS's pressure, after the host part of Splash
//! `MemoryGovernor`: `estimateHostMemory`, `queryHostMemory`,
//! `querySystemMemoryPressure` and `HostRule`.

use super::ledger::ClaimClass;

/// Splash `kHostMarginBytes`: the one host margin M.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const HOST_MARGIN_BYTES: u64 = 1 << 30;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const HOST_MARGIN_BYTES: u64 = 1 << 30;
/// Splash `kHostSettleMilliseconds`: host passes are this far apart.
pub(crate) const HOST_SETTLE_SECONDS: f64 = 1.0;
/// Maximum time the governor waits for IOGPU/Metal pages to unpin from
/// `ri_phys_footprint` after draining MLX's free pool or reclaiming memory.
pub(crate) const IOGPU_UNPIN_SETTLE_MAX_SECONDS: f64 = 0.050;
/// Poll step while waiting for IOGPU unpin settlement.
pub(crate) const IOGPU_UNPIN_SETTLE_POLL_SECONDS: f64 = 0.010;

const GIB: u64 = 1 << 30;

/// Mach's page counts (Splash `HostMemoryPages`). `free` includes the
/// speculative pages; `compressor` is the compressor's own pages and
/// `compressed` the pages it holds.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostPages {
    pub free: u64,
    pub speculative: u64,
    pub file_backed: u64,
    pub purgeable: u64,
    pub anonymous: u64,
    pub compressor: u64,
    pub compressed: u64,
}

/// What macOS can hand out without swapping (Splash `HostMemory`):
/// `available` for memory a request needs, `spare` for memory none needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostMemory {
    pub available: u64,
    pub spare: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pressure {
    Normal,
    Warning,
    Critical,
}

impl Pressure {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warning => "warning",
            Self::Critical => "critical",
        }
    }
}

/// Splash `compressionSavings`: what compressing the anonymous pages frees
/// at the compressor's ratio, at most half of them.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub(crate) fn compression_savings(pages: &HostPages) -> u64 {
    if pages.compressor == 0 || pages.compressed / 2 >= pages.compressor {
        return pages.anonymous / 2;
    }
    if pages.compressed <= pages.compressor {
        return 0;
    }
    let kept =
        u128::from(pages.anonymous) * u128::from(pages.compressor) / u128::from(pages.compressed);
    pages.anonymous - kept as u64
}

/// Splash `estimateHostMemory`; zeros when the counts do not add up.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub(crate) fn estimate_host_memory(
    pages: &HostPages,
    page_size: u64,
    compression: bool,
) -> HostMemory {
    if page_size == 0 || pages.speculative > pages.free {
        return HostMemory::default();
    }
    let Some(base) = (pages.free - pages.speculative)
        .checked_add(pages.file_backed)
        .and_then(|sum| sum.checked_add(pages.purgeable))
    else {
        return HostMemory::default();
    };
    let credit = if compression {
        compression_savings(pages)
    } else {
        0
    };
    let Some(available) = base
        .checked_add(credit)
        .and_then(|sum| sum.checked_mul(page_size))
    else {
        return HostMemory::default();
    };
    HostMemory {
        available,
        spare: base.saturating_add(credit / 2).saturating_mul(page_size),
    }
}

/// Splash `queryHostMemory`'s rule: no compression credit under critical
/// pressure or when the pressure cannot be read.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub(crate) fn host_memory_at(
    pages: &HostPages,
    page_size: u64,
    pressure: Option<Pressure>,
) -> HostMemory {
    estimate_host_memory(
        pages,
        page_size,
        pressure.is_some_and(|level| level != Pressure::Critical),
    )
}

/// Splash `EngineMemoryPolicy::hostAvailableReserveBytes`: what macOS
/// keeps; a start needs more than this available.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn available_reserve_bytes(physical: u64) -> u64 {
    (physical / 10).min(2 * GIB)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn available_reserve_bytes(physical: u64) -> u64 {
    (physical / 10).min(2 * GIB)
}

/// Splash `EngineMemoryPolicy::hostSpareReserveBytes`: what elective work
/// leaves other applications, 7% of the Mac's memory from 2 to 7 GiB.
pub fn spare_reserve_bytes(physical: u64) -> u64 {
    (physical / 100 * 7).clamp(2 * GIB, 7 * GIB)
}

/// The host's spare memory above its spare reserve, beside `reserved`
/// being allocated (Splash `spareHeadroom`).
pub(crate) fn spare_headroom(host: &HostMemory, spare_reserve: u64, reserved: u64) -> u64 {
    host.spare
        .saturating_sub(spare_reserve)
        .saturating_sub(reserved)
}

/// Splash `querySystemMemoryPressure`: sysctl
/// `kern.memorystatus_vm_pressure_level` (1 normal, 2 warning, 4 critical).
#[cfg(target_os = "macos")]
pub(crate) fn query_pressure() -> Option<Pressure> {
    let mut level = 0u32;
    let mut size = std::mem::size_of_val(&level);
    // SAFETY: the level is a u32 and `size` holds its byte length.
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&mut level as *mut u32).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size != std::mem::size_of_val(&level) {
        return None;
    }
    match level {
        1 => Some(Pressure::Normal),
        2 => Some(Pressure::Warning),
        4 => Some(Pressure::Critical),
        _ => None,
    }
}

/// Derive host memory pressure from available and total physical bytes on
/// platforms without macOS's `kern.memorystatus_vm_pressure_level` sysctl.
///
/// Thresholds align with the governor's own host reserves:
/// - `available <= available_reserve_bytes(physical)` (<= min(10%, 2 GiB)):
///   `Critical` (matches `Governor::try_register`'s refusal floor).
/// - `available <= max(spare_reserve_bytes(physical), available_reserve_bytes(physical) + HOST_MARGIN_BYTES)`:
///   `Warning` (spare headroom has hit zero or sits within 1 GiB of critical).
/// - otherwise: `Normal` (note `HostRule` still enters its constrained band
///   while `available < spare_reserve + HOST_MARGIN_BYTES`).
#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn pressure_from_memory(available: u64, physical: u64) -> Option<Pressure> {
    if physical == 0 {
        return None;
    }
    let available = available.min(physical);
    let critical = available_reserve_bytes(physical);
    if available <= critical {
        return Some(Pressure::Critical);
    }
    let warning = spare_reserve_bytes(physical).max(critical.saturating_add(HOST_MARGIN_BYTES));
    if available <= warning {
        return Some(Pressure::Warning);
    }
    Some(Pressure::Normal)
}

/// Convert a cross-platform `utils::host::HostMemory` snapshot into the
/// governor's `(available, spare)` view. Without macOS's Mach VM compressor
/// credit, reclaimable available memory is reported directly as both
/// `available` and `spare`.
#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn host_memory_from_snapshot(host: &crate::utils::host::HostMemory) -> HostMemory {
    let available = host.available().min(host.physical);
    HostMemory {
        available,
        spare: available,
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn query_pressure() -> Option<Pressure> {
    let host = crate::utils::host::host_memory()?;
    pressure_from_memory(host.available(), host.physical)
}

/// Splash `sampleHostPages`: the host's page counts and page size.
#[cfg(target_os = "macos")]
fn sample_pages() -> Option<(HostPages, u64)> {
    let stats = crate::utils::host::sample_macos_vm_stats()?;
    Some((
        HostPages {
            free: stats.free,
            speculative: stats.speculative,
            file_backed: stats.file_backed,
            purgeable: stats.purgeable,
            anonymous: stats.anonymous,
            compressor: stats.compressor,
            compressed: stats.compressed,
        },
        stats.page_size,
    ))
}

/// Splash `queryHostMemory`, at the pressure read beside it.
#[cfg(target_os = "macos")]
pub(crate) fn query_host_memory(pressure: Option<Pressure>) -> Option<HostMemory> {
    let (pages, page_size) = sample_pages()?;
    Some(host_memory_at(&pages, page_size, pressure))
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn query_host_memory(_pressure: Option<Pressure>) -> Option<HostMemory> {
    let host = crate::utils::host::host_memory()?;
    Some(host_memory_from_snapshot(&host))
}

/// Host `iogpu.wired_limit_mb` converted to bytes when configured (> 0).
pub(crate) fn query_iogpu_wired_limit() -> Option<u64> {
    crate::utils::host::iogpu_wired_limit_bytes()
}

/// Process physical memory footprint (`ri_phys_footprint`) in bytes when
/// measurable (> 0).
pub(crate) fn query_phys_footprint() -> Option<u64> {
    let (phys, _, _) = crate::utils::host::rusage();
    (phys > 0).then_some(phys)
}

/// Splash `MemoryGovernor::HostRule`: the host's one rule at its latest
/// sample. Headroom h is the spare memory above the spare reserve, less
/// what is being allocated. The band begins when h falls below the margin
/// M or cannot be measured, and ends once h clears M by `reach`, or once a
/// host pass finds nothing to take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostRule {
    measured: bool,
    headroom: u64,
    system: Pressure,
    constrained: bool,
}

impl Default for HostRule {
    fn default() -> Self {
        Self {
            measured: false,
            headroom: 0,
            system: Pressure::Normal,
            constrained: true,
        }
    }
}

impl HostRule {
    /// `hysteresis`: the largest unit a pool grows by (0: mlx-node has no
    /// growth pools); `reclaim_short`: the band's waiver.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample(
        &mut self,
        host: Option<&HostMemory>,
        spare_reserve: u64,
        in_flight: u64,
        system: Pressure,
        hysteresis: u64,
        refused_waiting: u64,
        reclaim_short: bool,
    ) {
        self.measured = host.is_some();
        self.headroom = host.map_or(0, |host| spare_headroom(host, spare_reserve, in_flight));
        self.system = system;
        let reach = if refused_waiting > 0 {
            hysteresis.min(refused_waiting)
        } else {
            hysteresis
        };
        if !self.measured || self.headroom < HOST_MARGIN_BYTES {
            self.constrained = true;
        } else if reclaim_short || self.headroom - HOST_MARGIN_BYTES >= reach {
            self.constrained = false;
        }
    }

    /// Splash `HostRule::admits`.
    pub(crate) fn admits(&self, cls: ClaimClass, bytes: u64, exempt: bool) -> bool {
        if self.system == Pressure::Critical {
            return false;
        }
        if cls == ClaimClass::Floor
            || ((cls == ClaimClass::InService || cls == ClaimClass::Growth) && exempt)
        {
            return true;
        }
        let keeps_margin =
            self.measured && self.headroom >= bytes && self.headroom - bytes >= HOST_MARGIN_BYTES;
        if cls == ClaimClass::InService {
            return keeps_margin && self.system == Pressure::Normal;
        }
        keeps_margin && self.system == Pressure::Normal && !self.constrained
    }

    /// Splash `HostRule::deficitBytes`: what the host lacks of M and of
    /// what the claims it refused wait for, beyond what is landing; nothing
    /// measured, nothing lacking.
    pub(crate) fn deficit_bytes(&self, refused_waiting: u64, returning: u64) -> u64 {
        if !self.measured {
            return 0;
        }
        HOST_MARGIN_BYTES
            .saturating_add(refused_waiting)
            .saturating_sub(self.headroom)
            .saturating_sub(returning)
    }

    pub(crate) fn constrained(&self) -> bool {
        self.constrained
    }

    pub(crate) fn level(&self) -> Pressure {
        self.system
    }

    pub(crate) fn measured(&self) -> bool {
        self.measured
    }

    pub(crate) fn headroom(&self) -> u64 {
        self.headroom
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod cross_platform_tests {
    use std::sync::Arc;

    use super::super::governor::{
        Governor, GovernorIo, HostSample, MemoryStats, ModelRegistration,
    };
    use super::*;
    use crate::utils::host::HostMemory as RawHostMemory;

    const G: u64 = 1 << 30;
    const M: u64 = 1 << 20;

    fn snapshot(physical: u64, available: u64) -> RawHostMemory {
        RawHostMemory {
            physical,
            free: available,
            file: 0,
            anonymous: physical.saturating_sub(available),
            purgeable: 0,
            wired: 0,
            compressor: 0,
            ..RawHostMemory::default()
        }
    }

    #[test]
    fn pressure_from_memory_tracks_governor_reserves_across_host_sizes() {
        assert_eq!(pressure_from_memory(0, 0), None);
        assert_eq!(pressure_from_memory(G, 0), None);

        // 128 GiB host (e.g. RTX Spark): critical <= 2 GiB, warning <= 7 GiB.
        let p128 = 128 * G;
        assert_eq!(pressure_from_memory(0, p128), Some(Pressure::Critical));
        assert_eq!(pressure_from_memory(2 * G, p128), Some(Pressure::Critical));
        assert_eq!(
            pressure_from_memory(2 * G + 1, p128),
            Some(Pressure::Warning)
        );
        assert_eq!(pressure_from_memory(7 * G, p128), Some(Pressure::Warning));
        assert_eq!(
            pressure_from_memory(7 * G + 1, p128),
            Some(Pressure::Normal)
        );
        assert_eq!(pressure_from_memory(100 * G, p128), Some(Pressure::Normal));
        // Oversized available input clamps to physical.
        assert_eq!(pressure_from_memory(200 * G, p128), Some(Pressure::Normal));

        // 16 GiB host: critical <= 1.6 GiB, warning <= max(2 GiB, 2.6 GiB) = 2.6 GiB.
        let p16 = 16 * G;
        let crit16 = available_reserve_bytes(p16);
        let warn16 = spare_reserve_bytes(p16).max(crit16 + HOST_MARGIN_BYTES);
        assert_eq!(crit16, p16 / 10);
        assert_eq!(warn16, crit16 + HOST_MARGIN_BYTES);
        assert_eq!(pressure_from_memory(crit16, p16), Some(Pressure::Critical));
        assert_eq!(
            pressure_from_memory(crit16 + 1, p16),
            Some(Pressure::Warning)
        );
        assert_eq!(pressure_from_memory(warn16, p16), Some(Pressure::Warning));
        assert_eq!(
            pressure_from_memory(warn16 + 1, p16),
            Some(Pressure::Normal)
        );

        // 24 GiB host: available_reserve == spare_reserve == 2 GiB, warning still
        // has a 1 GiB band up to 3 GiB so Warning is reachable before Critical.
        let p24 = 24 * G;
        assert_eq!(pressure_from_memory(2 * G, p24), Some(Pressure::Critical));
        assert_eq!(
            pressure_from_memory(2 * G + 512 * M, p24),
            Some(Pressure::Warning)
        );
        assert_eq!(pressure_from_memory(3 * G + 1, p24), Some(Pressure::Normal));
    }

    #[test]
    fn host_rule_responds_to_non_macos_memory_telemetry() {
        let physical = 128 * G;
        let spare_reserve = spare_reserve_bytes(physical);
        assert_eq!(spare_reserve, 7 * G);

        let mut rule = HostRule::default();
        assert!(!rule.measured());
        assert!(rule.constrained());

        // Plenty of free RAM (100 GiB): measured, unconstrained, Normal, admits growth.
        let plenty = snapshot(physical, 100 * G);
        let host_mem = host_memory_from_snapshot(&plenty);
        let pressure = pressure_from_memory(plenty.available(), plenty.physical).unwrap();
        assert_eq!(host_mem.available, 100 * G);
        assert_eq!(host_mem.spare, 100 * G);
        assert_eq!(pressure, Pressure::Normal);
        rule.sample(Some(&host_mem), spare_reserve, 0, pressure, 0, 0, false);
        assert!(rule.measured());
        assert!(!rule.constrained());
        assert_eq!(rule.level(), Pressure::Normal);
        assert_eq!(rule.headroom(), 93 * G);
        assert!(rule.admits(ClaimClass::Start, G, false));
        assert!(rule.admits(ClaimClass::Growth, G, false));
        assert!(rule.admits(ClaimClass::InService, G, false));

        // Tight headroom band (7.5 GiB available -> 0.5 GiB headroom < 1 GiB margin):
        // Normal system pressure, but constrained = true blocks elective growth.
        let tight = snapshot(physical, 7 * G + 512 * M);
        let host_mem = host_memory_from_snapshot(&tight);
        let pressure = pressure_from_memory(tight.available(), tight.physical).unwrap();
        assert_eq!(pressure, Pressure::Normal);
        rule.sample(Some(&host_mem), spare_reserve, 0, pressure, 0, 0, false);
        assert!(rule.measured());
        assert!(rule.constrained());
        assert_eq!(rule.headroom(), 512 * M);
        assert!(!rule.admits(ClaimClass::Growth, 0, false));
        assert!(rule.admits(ClaimClass::Floor, 0, false));

        // Warning band (5 GiB available <= 7 GiB spare reserve): constrained & Warning.
        let warning = snapshot(physical, 5 * G);
        let host_mem = host_memory_from_snapshot(&warning);
        let pressure = pressure_from_memory(warning.available(), warning.physical).unwrap();
        assert_eq!(pressure, Pressure::Warning);
        rule.sample(Some(&host_mem), spare_reserve, 0, pressure, 0, 0, false);
        assert!(rule.measured());
        assert!(rule.constrained());
        assert_eq!(rule.level(), Pressure::Warning);
        assert!(!rule.admits(ClaimClass::InService, 0, false));
        assert!(rule.admits(ClaimClass::Floor, 0, false));

        // Critical band (1.5 GiB available <= 2 GiB available reserve): blocks all classes.
        let critical = snapshot(physical, G + 512 * M);
        let host_mem = host_memory_from_snapshot(&critical);
        let pressure = pressure_from_memory(critical.available(), critical.physical).unwrap();
        assert_eq!(pressure, Pressure::Critical);
        rule.sample(Some(&host_mem), spare_reserve, 0, pressure, 0, 0, false);
        assert!(rule.measured());
        assert!(rule.constrained());
        assert_eq!(rule.level(), Pressure::Critical);
        assert!(!rule.admits(ClaimClass::Floor, 0, false));
    }

    #[test]
    fn host_memory_from_snapshot_clamps_to_physical() {
        let overshot = RawHostMemory {
            physical: 16 * G,
            free: 12 * G,
            file: 8 * G,
            ..RawHostMemory::default()
        };
        let converted = host_memory_from_snapshot(&overshot);
        assert_eq!(
            converted,
            HostMemory {
                available: 16 * G,
                spare: 16 * G,
            }
        );
    }

    /// Isolated GovernorIo using real host telemetry (`query_pressure`,
    /// `query_host_memory`, `physical_memory`) without mutating process-global
    /// MLX allocator limits during parallel tests.
    struct LiveHostTestIo;

    impl GovernorIo for LiveHostTestIo {
        fn stats(&self) -> MemoryStats {
            MemoryStats::default()
        }

        fn host(&self) -> HostSample {
            let pressure = query_pressure();
            HostSample {
                memory: query_host_memory(pressure),
                pressure,
            }
        }

        fn now(&self) -> f64 {
            0.0
        }

        fn sleep(&self, _seconds: f64) {}

        fn clear_cache(&self) {}

        fn set_memory_limit(&self, _bytes: u64) -> u64 {
            0
        }

        fn physical_memory(&self) -> u64 {
            crate::utils::host::physical_memory().unwrap_or(0)
        }
    }

    #[test]
    fn live_host_telemetry_and_governor_registration_work_on_supported_hosts() {
        if !cfg!(any(
            target_os = "macos",
            target_os = "linux",
            target_os = "windows"
        )) {
            return;
        }
        let pressure = query_pressure();
        assert!(
            pressure.is_some(),
            "supported host should report memory pressure"
        );
        let live = query_host_memory(pressure).expect("supported host reports host memory");
        assert!(live.available >= live.spare, "{live:?}");
        assert!(live.available > 0, "{live:?}");

        let physical = crate::utils::host::physical_memory().expect("physical memory");
        let mut rule = HostRule::default();
        rule.sample(
            Some(&live),
            spare_reserve_bytes(physical),
            0,
            pressure.unwrap(),
            0,
            0,
            false,
        );
        assert!(rule.measured());

        // When the test host has more than its available reserve free (true on
        // healthy dev/CI hosts including 128 GB RTX Spark Windows), registering
        // a model with the governor must succeed instead of failing with 0 MiB.
        if live.available > available_reserve_bytes(physical) {
            let governor = Governor::new(Arc::new(LiveHostTestIo));
            let _guard = governor
                .register_model(ModelRegistration {
                    model_id: 1,
                    hard_budget: 16 * G,
                    untracked: 0,
                    page_bytes: M,
                })
                .expect("governor registration should succeed when host RAM is available");
            let snap = governor.snapshot();
            assert!(snap.host.measured);
            assert!(snap.host.available > 0);
        }
    }
}
