#[cfg(target_os = "macos")]
pub fn physical_memory() -> Option<u64> {
    let mut bytes = 0u64;
    let mut size = std::mem::size_of_val(&bytes);
    // SAFETY: `hw.memsize` is a u64 and `size` holds its byte length.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut bytes as *mut u64).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && bytes > 0).then_some(bytes)
}

#[cfg(target_os = "linux")]
fn raw_physical_memory() -> Option<u64> {
    // SAFETY: sysconf only reads system configuration.
    let (pages, page) = unsafe {
        (
            libc::sysconf(libc::_SC_PHYS_PAGES),
            libc::sysconf(libc::_SC_PAGESIZE),
        )
    };
    if pages <= 0 || page <= 0 {
        return None;
    }
    (pages as u64).checked_mul(page as u64)
}

#[cfg(target_os = "linux")]
pub fn physical_memory() -> Option<u64> {
    let raw = raw_physical_memory()?;
    Some(read_linux_cgroup_v2_memory().map_or(raw, |cg| raw.min(cg.limit)))
}

#[cfg(target_os = "windows")]
pub fn physical_memory() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: `dwLength` is initialized to `size_of::<MEMORYSTATUSEX>()`.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0 && status.ullTotalPhys > 0).then_some(status.ullTotalPhys)
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
pub fn physical_memory() -> Option<u64> {
    None
}

/// One host memory snapshot, in bytes (family-neutral; callers pass the
/// value on, so tests build it by hand).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostMemory {
    pub physical: u64,
    pub free: u64,
    /// Pageable file-backed pages the kernel can drop on demand.
    pub file: u64,
    /// Pageable anonymous pages of every process.
    pub anonymous: u64,
    pub purgeable: u64,
    pub wired: u64,
    /// Physical pages the compressor pool occupies.
    pub compressor: u64,
    /// Uncompressed bytes held in the macOS VM compressor
    /// (`total_uncompressed_pages_in_compressor * page`). Defaults to `0` on
    /// non-macOS hosts and synthetic fixtures.
    pub compressed: u64,
    /// `true` only when macOS reports `Pressure::Normal`
    /// (`kern.memorystatus_vm_pressure_level == 1`). Defaults to `false` so
    /// synthetic fixtures and non-macOS hosts receive zero compression credit
    /// unless explicitly opted in.
    pub pressure_normal: bool,
}

impl HostMemory {
    /// Free plus clean file cache: what the kernel hands out without
    /// touching another process's data.
    pub fn available(&self) -> u64 {
        self.free.saturating_add(self.file)
    }

    /// `host_used` of the guard: wired + compressor + anonymous - purgeable.
    pub fn non_reclaimable(&self) -> u64 {
        self.wired
            .saturating_add(self.compressor)
            .saturating_add(self.anonymous.saturating_sub(self.purgeable))
    }

    /// Splash `MemoryGovernor` conservative `spare` compression credit
    /// (`full_credit / 2`, capped at `<= 25%` of `anon`) for `anon` bytes of
    /// non-purgeable anonymous memory. Strictly `0` unless `pressure_normal`
    /// is `true` and the observed compressor ratio exceeds `1:1` (or the
    /// compressor pool is empty on a quiet normal-pressure Mac).
    pub fn compressible_spare_credit_for(&self, anon: u64) -> u64 {
        if !self.pressure_normal || anon == 0 {
            return 0;
        }
        let full_credit = if self.compressor == 0 || self.compressed / 2 >= self.compressor {
            anon / 2
        } else if self.compressed <= self.compressor {
            return 0;
        } else {
            let kept = u128::from(anon) * u128::from(self.compressor) / u128::from(self.compressed);
            anon.saturating_sub(kept as u64)
        };
        full_credit / 2
    }

    /// [`Self::compressible_spare_credit_for`] applied to all non-purgeable
    /// anonymous pages in this snapshot.
    pub fn compressible_spare_credit(&self) -> u64 {
        self.compressible_spare_credit_for(self.anonymous.saturating_sub(self.purgeable))
    }
}

/// Raw Mach VM page counts and page size from one `host_statistics64` read.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MacosVmStats {
    pub page_size: u64,
    pub free: u64,
    pub speculative: u64,
    pub file_backed: u64,
    pub purgeable: u64,
    pub anonymous: u64,
    pub wired: u64,
    pub compressor: u64,
    pub compressed: u64,
}

/// Sample raw Mach VM page counts and host page size via `host_statistics64`.
#[cfg(target_os = "macos")]
pub(crate) fn sample_macos_vm_stats() -> Option<MacosVmStats> {
    unsafe extern "C" {
        fn mach_host_self() -> libc::mach_port_t;
        static mach_task_self_: libc::mach_port_t;
        fn mach_port_deallocate(
            task: libc::mach_port_t,
            name: libc::mach_port_t,
        ) -> libc::kern_return_t;
        fn host_page_size(
            host: libc::mach_port_t,
            size: *mut libc::vm_size_t,
        ) -> libc::kern_return_t;
    }
    let mut stats = std::mem::MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    let mut page_size: libc::vm_size_t = 0;
    // SAFETY: plain Mach calls on this task's host port; `stats` holds
    // `count` integers and the port is released after the read.
    let (ok, stats) = unsafe {
        let host = mach_host_self();
        let page_ok = host_page_size(host, &mut page_size);
        let ok = if page_ok == 0 {
            libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                stats.as_mut_ptr().cast(),
                &mut count,
            )
        } else {
            page_ok
        };
        mach_port_deallocate(mach_task_self_, host);
        (ok, stats.assume_init())
    };
    if ok != 0 || page_size == 0 {
        return None;
    }
    Some(MacosVmStats {
        page_size: page_size as u64,
        free: u64::from(stats.free_count),
        speculative: u64::from(stats.speculative_count),
        file_backed: u64::from(stats.external_page_count),
        purgeable: u64::from(stats.purgeable_count),
        anonymous: u64::from(stats.internal_page_count),
        wired: u64::from(stats.wire_count),
        compressor: u64::from(stats.compressor_page_count),
        compressed: stats.total_uncompressed_pages_in_compressor,
    })
}

#[cfg(target_os = "macos")]
pub fn host_memory() -> Option<HostMemory> {
    let stats = sample_macos_vm_stats()?;
    let page = stats.page_size;
    let pressure_normal = matches!(
        crate::engine::governor::host::query_pressure(),
        Some(crate::engine::governor::host::Pressure::Normal)
    );
    Some(HostMemory {
        physical: physical_memory()?,
        free: stats.free.saturating_mul(page),
        file: stats.file_backed.saturating_mul(page),
        anonymous: stats.anonymous.saturating_mul(page),
        purgeable: stats.purgeable.saturating_mul(page),
        wired: stats.wired.saturating_mul(page),
        compressor: stats.compressor.saturating_mul(page),
        compressed: stats.compressed.saturating_mul(page),
        pressure_normal,
    })
}

#[cfg(target_os = "windows")]
pub fn host_memory() -> Option<HostMemory> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: `MEMORYSTATUSEX` is a plain Win32 POD struct; zeroed with
    // `dwLength` initialized before calling `GlobalMemoryStatusEx`.
    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 || status.ullTotalPhys == 0 {
        return None;
    }
    let physical = status.ullTotalPhys;
    // Windows `ullAvailPhys` includes free and standby (reclaimable) pages,
    // matching macOS's `free + file`.
    let free = status.ullAvailPhys.min(physical);
    let non_reclaimable = physical.saturating_sub(free);
    Some(HostMemory {
        physical,
        free,
        file: 0,
        anonymous: non_reclaimable,
        purgeable: 0,
        wired: 0,
        compressor: 0,
        compressed: 0,
        pressure_normal: false,
    })
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_linux_meminfo(text: &str, physical: u64) -> Option<HostMemory> {
    if physical == 0 {
        return None;
    }
    let mut mem_free: Option<u64> = None;
    let mut mem_available: Option<u64> = None;
    let mut buffers = 0u64;
    let mut cached = 0u64;
    let mut sreclaimable = 0u64;

    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let Some(value_str) = parts.next() else {
            continue;
        };
        let Ok(kib) = value_str.parse::<u64>() else {
            continue;
        };
        if let Some(unit) = parts.next()
            && !unit.eq_ignore_ascii_case("kB")
        {
            continue;
        }
        let bytes = kib.saturating_mul(1024);
        match key.trim() {
            "MemFree" => mem_free = Some(bytes),
            "MemAvailable" => mem_available = Some(bytes),
            "Buffers" => buffers = bytes,
            "Cached" => cached = bytes,
            "SReclaimable" => sreclaimable = bytes,
            _ => {}
        }
    }

    let mem_free = mem_free?;
    let raw_available = mem_available.unwrap_or_else(|| {
        mem_free
            .saturating_add(buffers)
            .saturating_add(cached)
            .saturating_add(sreclaimable)
    });
    let available = raw_available.min(physical);
    let free = mem_free.min(available);
    let file = available.saturating_sub(free);
    let anonymous = physical.saturating_sub(available);
    Some(HostMemory {
        physical,
        free,
        file,
        anonymous,
        purgeable: 0,
        wired: 0,
        compressor: 0,
        compressed: 0,
        pressure_normal: false,
    })
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod linux_cgroup_vis {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct LinuxCgroupMemory {
        /// Tightest finite `memory.max` across the process's cgroup v2 and its ancestors.
        pub limit: u64,
        /// Tightest available headroom (`limit - (current - inactive_file)`) across bounded ancestors.
        pub available: u64,
    }
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
use linux_cgroup_vis::LinuxCgroupMemory;

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn normalize_cgroup_rel_path(path: &str) -> Option<&str> {
    let rel = path.strip_prefix('/')?.trim_matches('/');
    if rel.split('/').any(|seg| seg == "." || seg == "..") {
        return None;
    }
    Some(rel)
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cgroup_v2_rel_path(proc_self_cgroup: &str) -> Option<&str> {
    for line in proc_self_cgroup.lines() {
        if let Some(path) = line.strip_prefix("0::") {
            return normalize_cgroup_rel_path(path);
        }
    }
    None
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn unescape_mountinfo_field(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\'
            && i + 3 < bytes.len()
            && (b'0'..=b'3').contains(&bytes[i + 1])
            && (b'0'..=b'7').contains(&bytes[i + 2])
            && (b'0'..=b'7').contains(&bytes[i + 3])
        {
            let val =
                ((bytes[i + 1] - b'0') << 6) | ((bytes[i + 2] - b'0') << 3) | (bytes[i + 3] - b'0');
            out.push(val);
            i += 4;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn resolve_cgroup_v2_mounts(
    proc_self_cgroup: &str,
    proc_self_mountinfo: &str,
) -> Vec<(std::path::PathBuf, std::path::PathBuf)> {
    let Some(rel) = parse_cgroup_v2_rel_path(proc_self_cgroup) else {
        return Vec::new();
    };
    let mut matches: Vec<(std::path::PathBuf, std::path::PathBuf)> = Vec::new();

    for line in proc_self_mountinfo.lines() {
        let Some((pre, post)) = line.split_once(" - ") else {
            continue;
        };
        if post.split_whitespace().next() != Some("cgroup2") {
            continue;
        }
        let mut pre_fields = pre.split_whitespace();
        let (
            Some(_mount_id),
            Some(_parent_id),
            Some(_major_minor),
            Some(raw_root),
            Some(raw_mount_point),
        ) = (
            pre_fields.next(),
            pre_fields.next(),
            pre_fields.next(),
            pre_fields.next(),
            pre_fields.next(),
        )
        else {
            continue;
        };

        let root_unescaped = unescape_mountinfo_field(raw_root);
        let Some(mount_root) = normalize_cgroup_rel_path(&root_unescaped) else {
            continue;
        };
        let mount_point = std::path::PathBuf::from(unescape_mountinfo_field(raw_mount_point));
        if !mount_point.has_root() {
            continue;
        }

        let leaf_rel = if mount_root.is_empty() {
            rel
        } else if rel == mount_root {
            ""
        } else if let Some(rest) = rel
            .strip_prefix(mount_root)
            .and_then(|rest| rest.strip_prefix('/'))
        {
            rest.trim_start_matches('/')
        } else {
            continue;
        };

        let start = if leaf_rel.is_empty() {
            mount_point.clone()
        } else {
            mount_point.join(leaf_rel)
        };
        let pair = (start, mount_point);
        if !matches.contains(&pair) {
            matches.push(pair);
        }
    }

    matches
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cgroup_memory_max(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed == "max" {
        return None;
    }
    trimmed.parse::<u64>().ok().filter(|&bytes| bytes > 0)
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cgroup_memory_stat_reclaimable(text: &str) -> u64 {
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some("inactive_file")
            && let Some(val) = parts.next()
            && parts.next().is_none()
            && let Ok(bytes) = val.parse::<u64>()
        {
            return bytes;
        }
    }
    0
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn combine_cgroup_ancestors(levels: &[(Option<u64>, u64, u64)]) -> Option<LinuxCgroupMemory> {
    let mut min_limit = u64::MAX;
    let mut min_avail = u64::MAX;
    let mut found = false;

    for &(memory_max, memory_current, inactive_file) in levels {
        let Some(limit) = memory_max.filter(|&bytes| bytes > 0) else {
            continue;
        };
        let non_reclaimable = memory_current.saturating_sub(inactive_file);
        let avail = limit.saturating_sub(non_reclaimable);
        min_limit = min_limit.min(limit);
        min_avail = min_avail.min(avail);
        found = true;
    }

    found.then_some(LinuxCgroupMemory {
        limit: min_limit,
        available: min_avail.min(min_limit),
    })
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn apply_cgroup_memory_limit(host: HostMemory, cgroup: Option<LinuxCgroupMemory>) -> HostMemory {
    let Some(cg) = cgroup else {
        return host;
    };
    let physical = host.physical.min(cg.limit);
    let available = host.available().min(cg.available).min(physical);
    let free = host.free.min(available);
    let file = available.saturating_sub(free);
    let anonymous = physical.saturating_sub(available);
    HostMemory {
        physical,
        free,
        file,
        anonymous,
        purgeable: 0,
        wired: 0,
        compressor: 0,
        compressed: 0,
        pressure_normal: false,
    }
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn read_cgroup_v2_hierarchy(
    start: &std::path::Path,
    root: &std::path::Path,
) -> Option<LinuxCgroupMemory> {
    let mut levels = Vec::new();
    let mut current_dir = Some(start);
    while let Some(dir) = current_dir {
        if !dir.starts_with(root) {
            break;
        }
        if let Some(limit) = std::fs::read_to_string(dir.join("memory.max"))
            .ok()
            .and_then(|s| parse_cgroup_memory_max(&s))
        {
            let (current, inactive_file) = match std::fs::read_to_string(dir.join("memory.current"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
            {
                Some(current) => {
                    let inactive_file = std::fs::read_to_string(dir.join("memory.stat"))
                        .ok()
                        .map_or(0, |s| parse_cgroup_memory_stat_reclaimable(&s));
                    (current, inactive_file)
                }
                None => (limit, 0),
            };
            levels.push((Some(limit), current, inactive_file));
        }
        if dir == root {
            break;
        }
        current_dir = dir.parent();
    }
    combine_cgroup_ancestors(&levels)
}

#[cfg(any(target_os = "linux", test, feature = "test-hooks"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn read_cgroup_v2_mounts(
    mounts: &[(std::path::PathBuf, std::path::PathBuf)],
) -> Option<LinuxCgroupMemory> {
    let mut min_limit: Option<u64> = None;
    let mut min_available: Option<u64> = None;
    for (start, root) in mounts {
        if let Some(cg) = read_cgroup_v2_hierarchy(start, root) {
            min_limit = Some(min_limit.map_or(cg.limit, |acc| acc.min(cg.limit)));
            min_available = Some(min_available.map_or(cg.available, |acc| acc.min(cg.available)));
        }
    }
    let limit = min_limit?;
    let available = min_available.unwrap_or(limit).min(limit);
    Some(LinuxCgroupMemory { limit, available })
}

#[cfg(target_os = "linux")]
fn read_linux_cgroup_v2_memory() -> Option<LinuxCgroupMemory> {
    let cgroup_text = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let mut mounts = std::fs::read_to_string("/proc/self/mountinfo")
        .ok()
        .map(|mountinfo| resolve_cgroup_v2_mounts(&cgroup_text, &mountinfo))
        .unwrap_or_default();
    if mounts.is_empty() {
        let rel = parse_cgroup_v2_rel_path(&cgroup_text)?;
        let root = std::path::PathBuf::from("/sys/fs/cgroup");
        let start = if rel.is_empty() {
            root.clone()
        } else {
            root.join(rel)
        };
        mounts.push((start, root));
    }
    read_cgroup_v2_mounts(&mounts)
}

#[cfg(target_os = "linux")]
pub fn host_memory() -> Option<HostMemory> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let host = parse_linux_meminfo(&text, raw_physical_memory()?)?;
    Some(apply_cgroup_memory_limit(
        host,
        read_linux_cgroup_v2_memory(),
    ))
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
pub fn host_memory() -> Option<HostMemory> {
    None
}

/// This process: (current footprint, lifetime peak footprint, disk bytes read).
#[cfg(target_os = "macos")]
pub fn rusage() -> (u64, u64, u64) {
    // SAFETY: rusage_info_v4 is plain integers; all-zero is valid.
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a writable rusage_info_v4 for the V4 flavor.
    let rc = unsafe {
        libc::proc_pid_rusage(
            std::process::id() as libc::c_int,
            libc::RUSAGE_INFO_V4,
            (&raw mut info).cast(),
        )
    };
    if rc != 0 {
        return (0, 0, 0);
    }
    (
        info.ri_phys_footprint,
        info.ri_lifetime_max_phys_footprint,
        info.ri_diskio_bytesread,
    )
}

#[cfg(not(target_os = "macos"))]
pub fn rusage() -> (u64, u64, u64) {
    (0, 0, 0)
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut v = [0u8; 8];
    let mut len = v.len();
    // SAFETY: `v` is writable for `len` bytes; the name is NUL-terminated.
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            v.as_mut_ptr().cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    match (rc, len) {
        (0, 4) => Some(u64::from(u32::from_le_bytes([v[0], v[1], v[2], v[3]]))),
        (0, 8) => Some(u64::from_le_bytes(v)),
        _ => None,
    }
}

/// Host `iogpu.wired_limit_mb` converted to bytes when set (> 0) on macOS.
#[cfg(target_os = "macos")]
pub fn iogpu_wired_limit_bytes() -> Option<u64> {
    sysctl_u64("iogpu.wired_limit_mb")
        .filter(|&mb| mb > 0)
        .map(|mb| mb.saturating_mul(1 << 20))
}

#[cfg(not(target_os = "macos"))]
pub fn iogpu_wired_limit_bytes() -> Option<u64> {
    None
}

/// Host `vm.swapusage` `(used_bytes, total_bytes)` on macOS.
#[cfg(target_os = "macos")]
pub fn swap_usage_bytes() -> Option<(u64, u64)> {
    // SAFETY: xsw_usage is plain integers; all-zero is valid.
    let mut s: libc::xsw_usage = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::xsw_usage>();
    // SAFETY: `s` is writable for `len` bytes; the name is NUL-terminated.
    let rc = unsafe {
        libc::sysctlbyname(
            c"vm.swapusage".as_ptr(),
            (&raw mut s).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0).then_some((s.xsu_used, s.xsu_total))
}

#[cfg(not(target_os = "macos"))]
pub fn swap_usage_bytes() -> Option<(u64, u64)> {
    None
}

#[cfg(target_os = "macos")]
fn memorystatus_level() -> Option<u64> {
    sysctl_u64("kern.memorystatus_level")
}

#[cfg(not(target_os = "macos"))]
fn memorystatus_level() -> Option<u64> {
    None
}

/// (`kern.memorystatus_level`, `vm.swapusage` used bytes).
pub fn host_pressure() -> (Option<u64>, Option<u64>) {
    (
        memorystatus_level(),
        swap_usage_bytes().map(|(used, _)| used),
    )
}

#[cfg(target_os = "macos")]
fn thermal_and_power_state() -> (Option<String>, Option<bool>) {
    use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState};

    let info = NSProcessInfo::processInfo();
    let thermal = match info.thermalState() {
        NSProcessInfoThermalState::Nominal => Some("nominal".to_string()),
        NSProcessInfoThermalState::Fair => Some("fair".to_string()),
        NSProcessInfoThermalState::Serious => Some("serious".to_string()),
        NSProcessInfoThermalState::Critical => Some("critical".to_string()),
        _ => None,
    };
    let low_power = Some(info.isLowPowerModeEnabled());
    (thermal, low_power)
}

#[cfg(not(target_os = "macos"))]
fn thermal_and_power_state() -> (Option<String>, Option<bool>) {
    (None, None)
}

/// Elevate the calling OS thread to macOS `QOS_CLASS_USER_INITIATED` so the
/// kernel scheduler keeps hot inference / I/O worker threads on performance
/// cores rather than demoting long-running headless daemon threads to
/// efficiency cores. No-op off macOS.
#[cfg(target_os = "macos")]
pub(crate) fn set_current_thread_qos_user_initiated() {
    // From <sys/qos.h>: QOS_CLASS_USER_INITIATED = 0x19.
    const QOS_CLASS_USER_INITIATED: std::ffi::c_uint = 0x19;
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(
            qos_class: std::ffi::c_uint,
            relative_priority: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }
    // SAFETY: `pthread_set_qos_class_self_np` adjusts only the calling thread's
    // QoS class and accepts any valid `qos_class_t` with relative priority 0.
    let _ = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) };
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn set_current_thread_qos_user_initiated() {}

/// Scoped macOS `NSProcessInfo` activity guard that prevents App Nap and
/// background CPU throttling while model loading or inference is actively
/// running, while still permitting idle display/system sleep once dropped.
/// No-op off macOS.
pub(crate) struct InferenceActivityGuard {
    #[cfg(target_os = "macos")]
    token: Option<
        objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_foundation::NSObjectProtocol>>,
    >,
}

/// Minimal RAII ObjC autorelease pool calling the Apple runtime directly
/// without touching `objc2`'s debug-mode `thread_local!` pool stack, so
/// [`InferenceActivityGuard::drop`] remains safe when invoked from a Rust TLS
/// destructor at thread exit.
#[cfg(target_os = "macos")]
struct RawAutoreleasePool {
    ctx: *mut std::ffi::c_void,
}

#[cfg(target_os = "macos")]
impl RawAutoreleasePool {
    #[inline]
    fn push() -> Self {
        // SAFETY: `objc_autoreleasePoolPush` returns an opaque pool token
        // paired with a matching `objc_autoreleasePoolPop` on the same thread,
        // and `objc2::ffi` binds it with the proper `C-unwind` ABI without
        // touching `objc2::rc::autorelease`'s debug-mode `POOLS` TLS.
        Self {
            ctx: unsafe { objc2::ffi::objc_autoreleasePoolPush() },
        }
    }
}

#[cfg(target_os = "macos")]
impl Drop for RawAutoreleasePool {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `self.ctx` was returned by `objc_autoreleasePoolPush` on the
        // current thread and is popped exactly once in LIFO order.
        unsafe {
            objc2::ffi::objc_autoreleasePoolPop(self.ctx);
        }
    }
}

impl InferenceActivityGuard {
    #[cfg(target_os = "macos")]
    pub(crate) fn begin() -> Self {
        use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};

        let _pool = RawAutoreleasePool::push();
        let info = NSProcessInfo::processInfo();
        let reason = NSString::from_str("mlx-node active inference");
        let token = info.beginActivityWithOptions_reason(
            NSActivityOptions::UserInitiatedAllowingIdleSystemSleep,
            &reason,
        );
        Self { token: Some(token) }
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn begin() -> Self {
        Self {}
    }
}

#[cfg(target_os = "macos")]
impl Drop for InferenceActivityGuard {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() {
            use objc2_foundation::NSProcessInfo;

            let _pool = RawAutoreleasePool::push();
            let info = NSProcessInfo::processInfo();
            // SAFETY: `token` was returned by `beginActivityWithOptions_reason`
            // on this `NSProcessInfo` singleton and is ended at most once.
            unsafe {
                info.endActivity(&token);
            }
            // Drop `token` while `_pool` is active so any objects autoreleased
            // during `_NSActivityAssertion -dealloc` drain on raw pthreads.
            drop(token);
        }
    }
}

thread_local! {
    static THREAD_INFERENCE_ACTIVITY: std::cell::RefCell<Option<InferenceActivityGuard>> =
        const { std::cell::RefCell::new(None) };
}

/// Idempotently toggle the calling thread's scoped `NSProcessInfo` inference
/// activity assertion so active continuous-batching loops stay exempt from
/// macOS App Nap / background throttling without reallocating tokens per step,
/// and release the assertion before parking idle in `blocking_recv()`.
pub(crate) fn set_thread_inference_activity(active: bool) {
    let old = THREAD_INFERENCE_ACTIVITY
        .try_with(|slot| {
            let mut guard = slot.borrow_mut();
            match (active, guard.is_some()) {
                (true, false) => {
                    *guard = Some(InferenceActivityGuard::begin());
                    None
                }
                (false, true) => guard.take(),
                _ => None,
            }
        })
        .ok()
        .flatten();
    // Drop outside the `RefCell` borrow so re-entrant TLS access cannot panic.
    drop(old);
}

/// RAII cleanup guard ensuring any thread-local `InferenceActivityGuard` is
/// released when the owning model thread exits or unwinds on panic.
pub(crate) struct ThreadInferenceActivityCleanup;

impl Drop for ThreadInferenceActivityCleanup {
    fn drop(&mut self) {
        set_thread_inference_activity(false);
    }
}

/// Snapshot of the process's OS-reported memory footprint and host swap/wired
/// limits. All byte values are returned as `f64` to avoid BigInt round-trips
/// in JS (matching `MemoryStats`).
#[napi_derive::napi(object, js_name = "ProcessMemoryStats")]
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessMemoryStats {
    /// Darwin `ri_phys_footprint` in bytes (0 when unsupported or unavailable).
    pub phys_footprint: f64,
    /// Darwin `ri_lifetime_max_phys_footprint` in bytes (0 when unsupported or unavailable).
    pub peak_phys_footprint: f64,
    /// Darwin `ri_diskio_bytesread` in bytes (0 when unsupported or unavailable).
    pub disk_read_bytes: f64,
    /// Host `vm.swapusage` used bytes (`None` off macOS or if unreadable).
    pub swap_used: Option<f64>,
    /// Host `vm.swapusage` total bytes (`None` off macOS or if unreadable).
    pub swap_total: Option<f64>,
    /// Host `kern.memorystatus_level` percentage (`None` off macOS or if unreadable).
    pub memorystatus_level: Option<f64>,
    /// Host `iogpu.wired_limit_mb` in bytes when > 0 (`None` when unset/0/off macOS).
    pub iogpu_wired_limit: Option<f64>,
}

/// Read-only snapshot of OS-level process footprint (`proc_pid_rusage`),
/// swap usage (`vm.swapusage`), memorystatus level, and `iogpu.wired_limit_mb`.
///
/// Deliberately excludes `host_memory()` (`/proc/meminfo`, cgroup,
/// `host_statistics64`) and `NSProcessInfo` reads so per-turn boundaries stay
/// cheap; see [`host_runtime_stats`] for periodic host VM and thermal sampling.
#[napi_derive::napi]
pub fn process_memory_stats() -> ProcessMemoryStats {
    let (phys_footprint, peak_phys_footprint, disk_read_bytes) = rusage();
    let swap = swap_usage_bytes();
    ProcessMemoryStats {
        phys_footprint: phys_footprint as f64,
        peak_phys_footprint: peak_phys_footprint as f64,
        disk_read_bytes: disk_read_bytes as f64,
        swap_used: swap.map(|(used, _)| used as f64),
        swap_total: swap.map(|(_, total)| total as f64),
        memorystatus_level: memorystatus_level().map(|level| level as f64),
        iogpu_wired_limit: iogpu_wired_limit_bytes().map(|bytes| bytes as f64),
    }
}

/// Snapshot of host VM memory counters and macOS thermal / low-power state.
///
/// Separated from [`ProcessMemoryStats`] so per-turn boundaries never incur
/// `host_memory()` (`/proc/meminfo`, cgroup, `host_statistics64`) or
/// `NSProcessInfo` overhead; intended for periodic background runtime sampling.
#[napi_derive::napi(object, js_name = "HostRuntimeStats")]
#[derive(Clone, Debug, PartialEq)]
pub struct HostRuntimeStats {
    /// Host available memory (free + clean file cache) in bytes (`None` if unreadable).
    pub host_available_bytes: Option<f64>,
    /// Host wired memory in bytes (`None` if unreadable).
    pub host_wired_bytes: Option<f64>,
    /// Host VM compressor pool physical bytes (`None` if unreadable).
    pub host_compressor_bytes: Option<f64>,
    /// macOS `NSProcessInfo.thermalState` (`"nominal"`, `"fair"`, `"serious"`, `"critical"`), or `None` off macOS.
    pub thermal_state: Option<String>,
    /// macOS `NSProcessInfo.isLowPowerModeEnabled`, or `None` off macOS.
    pub low_power_mode: Option<bool>,
}

/// Read-only snapshot of host VM memory counters (`host_memory()`) and macOS
/// thermal / low-power state (`NSProcessInfo`). Intended for periodic
/// background sampling rather than per-turn dispatch.
#[napi_derive::napi]
pub fn host_runtime_stats() -> HostRuntimeStats {
    let host = host_memory();
    let (thermal_state, low_power_mode) = thermal_and_power_state();
    HostRuntimeStats {
        host_available_bytes: host.map(|h| h.available() as f64),
        host_wired_bytes: host.map(|h| h.wired as f64),
        host_compressor_bytes: host.map(|h| h.compressor as f64),
        thermal_state,
        low_power_mode,
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use std::path::{Path, PathBuf};

    use super::HostMemory;
    pub use super::linux_cgroup_vis::LinuxCgroupMemory;

    pub fn parse_linux_meminfo(text: &str, physical: u64) -> Option<HostMemory> {
        super::parse_linux_meminfo(text, physical)
    }

    pub fn parse_cgroup_v2_rel_path(proc_self_cgroup: &str) -> Option<&str> {
        super::parse_cgroup_v2_rel_path(proc_self_cgroup)
    }

    pub fn unescape_mountinfo_field(raw: &str) -> String {
        super::unescape_mountinfo_field(raw)
    }

    pub fn resolve_cgroup_v2_mounts(
        proc_self_cgroup: &str,
        proc_self_mountinfo: &str,
    ) -> Vec<(PathBuf, PathBuf)> {
        super::resolve_cgroup_v2_mounts(proc_self_cgroup, proc_self_mountinfo)
    }

    pub fn parse_cgroup_memory_max(text: &str) -> Option<u64> {
        super::parse_cgroup_memory_max(text)
    }

    pub fn parse_cgroup_memory_stat_reclaimable(text: &str) -> u64 {
        super::parse_cgroup_memory_stat_reclaimable(text)
    }

    pub fn combine_cgroup_ancestors(
        levels: &[(Option<u64>, u64, u64)],
    ) -> Option<LinuxCgroupMemory> {
        super::combine_cgroup_ancestors(levels)
    }

    pub fn apply_cgroup_memory_limit(
        host: HostMemory,
        cgroup: Option<LinuxCgroupMemory>,
    ) -> HostMemory {
        super::apply_cgroup_memory_limit(host, cgroup)
    }

    pub fn read_cgroup_v2_hierarchy(start: &Path, root: &Path) -> Option<LinuxCgroupMemory> {
        super::read_cgroup_v2_hierarchy(start, root)
    }

    pub fn read_cgroup_v2_mounts(mounts: &[(PathBuf, PathBuf)]) -> Option<LinuxCgroupMemory> {
        super::read_cgroup_v2_mounts(mounts)
    }

    pub fn exercise_thread_exit_inference_activity_cleanup() -> std::thread::Result<()> {
        std::thread::spawn(|| {
            super::set_current_thread_qos_user_initiated();
            super::set_thread_inference_activity(true);
            // Initialize `objc2`'s debug `POOLS` TLS *after* `THREAD_INFERENCE_ACTIVITY`
            // so LIFO TLS teardown destroys `POOLS` before `InferenceActivityGuard::drop`.
            #[cfg(target_os = "macos")]
            objc2::rc::autoreleasepool(|_| {});
            // Deliberately exit without clearing TLS so `InferenceActivityGuard::drop`
            // runs inside Rust's thread-local destructor chain.
        })
        .join()
    }
}

#[cfg(test)]
mod tests {
    use super::{host_runtime_stats, process_memory_stats};

    #[test]
    fn process_memory_stats_reports_process_only_fields() {
        let stats = process_memory_stats();
        #[cfg(target_os = "macos")]
        {
            assert!(
                stats.phys_footprint > 0.0,
                "expected positive phys_footprint on macOS, got {stats:?}"
            );
            assert!(
                stats.peak_phys_footprint >= stats.phys_footprint,
                "expected peak >= current phys_footprint, got {stats:?}"
            );
            assert!(
                stats.swap_used.is_some() && stats.swap_total.is_some(),
                "expected vm.swapusage on macOS, got {stats:?}"
            );
        }
        #[cfg(not(target_os = "macos"))]
        {
            assert_eq!(stats.phys_footprint, 0.0);
            assert_eq!(stats.swap_used, None);
            assert_eq!(stats.iogpu_wired_limit, None);
        }
    }

    #[test]
    fn host_runtime_stats_populates_host_vm_and_thermal_fields() {
        let stats = host_runtime_stats();
        #[cfg(target_os = "macos")]
        {
            assert!(
                stats.host_available_bytes.is_some_and(|b| b > 0.0),
                "expected positive host_available_bytes on macOS, got {stats:?}"
            );
            assert!(
                stats.host_wired_bytes.is_some_and(|b| b > 0.0),
                "expected positive host_wired_bytes on macOS, got {stats:?}"
            );
            assert!(
                stats.host_compressor_bytes.is_some_and(|b| b >= 0.0),
                "expected host_compressor_bytes on macOS, got {stats:?}"
            );
            assert!(
                matches!(
                    stats.thermal_state.as_deref(),
                    Some("nominal" | "fair" | "serious" | "critical")
                ),
                "expected valid thermal_state on macOS, got {stats:?}"
            );
            assert!(
                stats.low_power_mode.is_some(),
                "expected low_power_mode on macOS, got {stats:?}"
            );
        }
        #[cfg(not(target_os = "macos"))]
        {
            assert_eq!(stats.thermal_state, None);
            assert_eq!(stats.low_power_mode, None);
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                assert!(stats.host_available_bytes.is_some());
                assert!(stats.host_wired_bytes.is_some());
                assert!(stats.host_compressor_bytes.is_some());
            }
        }
    }

    #[test]
    fn thread_qos_and_scoped_inference_activity_guard_toggle_cleanly() {
        super::set_current_thread_qos_user_initiated();
        {
            let _guard = super::InferenceActivityGuard::begin();
        }
        {
            let _cleanup = super::ThreadInferenceActivityCleanup;
            super::set_thread_inference_activity(true);
            super::set_thread_inference_activity(true);
            super::set_thread_inference_activity(false);
            super::set_thread_inference_activity(false);
            super::set_thread_inference_activity(true);
        }
        // Cleanup guard must have cleared thread-local activity on drop.
        super::THREAD_INFERENCE_ACTIVITY.with(|slot| assert!(slot.borrow().is_none()));

        // Thread exit with an active TLS guard must NOT panic when Rust runs
        // TLS destructors (regression for debug-mode `objc2::rc::autorelease`
        // `POOLS` TLS teardown ordering).
        std::thread::spawn(|| {
            super::set_thread_inference_activity(true);
            // Initialize `objc2`'s debug `POOLS` TLS *after* `THREAD_INFERENCE_ACTIVITY`
            // so LIFO TLS teardown destroys `POOLS` before `InferenceActivityGuard::drop`.
            #[cfg(target_os = "macos")]
            objc2::rc::autoreleasepool(|_| {});
            // Deliberately exit without clearing TLS so `InferenceActivityGuard::drop`
            // runs inside Rust's thread-local destructor chain.
        })
        .join()
        .expect("thread exiting with active InferenceActivityGuard TLS must not panic");
    }
}
