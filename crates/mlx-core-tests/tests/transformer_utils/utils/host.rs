use mlx_core::utils::host::test_hooks::{
    LinuxCgroupMemory, apply_cgroup_memory_limit, combine_cgroup_ancestors,
    parse_cgroup_memory_max, parse_cgroup_memory_stat_reclaimable, parse_cgroup_v2_rel_path,
    parse_linux_meminfo, read_cgroup_v2_hierarchy, read_cgroup_v2_mounts, resolve_cgroup_v2_mounts,
    unescape_mountinfo_field,
};
use mlx_core::utils::host::{
    HostMemory, host_memory, host_runtime_stats, physical_memory, process_memory_stats,
};

#[test]
fn physical_memory_is_known_on_supported_hosts() {
    let bytes = physical_memory();
    if cfg!(any(
        target_os = "macos",
        target_os = "linux",
        target_os = "windows"
    )) {
        assert!(bytes.is_some_and(|b| b >= 1 << 30), "{bytes:?}");
    }
}

#[test]
fn host_memory_fields_sane() {
    let Some(h) = host_memory() else {
        if cfg!(any(
            target_os = "macos",
            target_os = "linux",
            target_os = "windows"
        )) {
            panic!("host_memory failed on supported host");
        }
        return;
    };
    println!("{h:?} non_reclaimable {}", h.non_reclaimable());
    assert_eq!(Some(h.physical), physical_memory());
    assert!(
        (!cfg!(target_os = "macos") || h.wired > 0) && h.anonymous > 0 && h.available() > 0,
        "{h:?}"
    );
    let parts = h.free + h.file + h.anonymous + h.wired + h.compressor;
    assert!(parts <= h.physical + (h.physical >> 3), "{h:?}");
    assert!(h.non_reclaimable() < h.physical, "{h:?}");
}

#[test]
fn parse_linux_meminfo_normal() {
    let physical = 128u64 << 30;
    let sample = "\
MemTotal:       134217728 kB
MemFree:         40000000 kB
MemAvailable:    90000000 kB
Buffers:          5000000 kB
Cached:          40000000 kB
SReclaimable:     5000000 kB
";
    let h = parse_linux_meminfo(sample, physical).expect("valid meminfo");
    assert_eq!(h.physical, physical);
    assert_eq!(h.free, 40_000_000 * 1024);
    assert_eq!(h.file, 50_000_000 * 1024);
    assert_eq!(h.available(), 90_000_000 * 1024);
    assert_eq!(h.anonymous, physical - 90_000_000 * 1024);
    assert_eq!(h.non_reclaimable(), physical - 90_000_000 * 1024);
    assert_eq!(h.purgeable, 0);
    assert_eq!(h.wired, 0);
    assert_eq!(h.compressor, 0);
}

#[test]
fn parse_linux_meminfo_fallback_without_mem_available() {
    let physical = 64u64 << 30;
    let sample = "\
MemTotal:       67108864 kB
MemFree:        10000000 kB
Buffers:         1000000 kB
Cached:         20000000
SReclaimable:    3000000 kB
";
    let h = parse_linux_meminfo(sample, physical).expect("fallback meminfo");
    let expected_available = (10_000_000 + 1_000_000 + 20_000_000 + 3_000_000) * 1024;
    assert_eq!(h.free, 10_000_000 * 1024);
    assert_eq!(h.file, (1_000_000 + 20_000_000 + 3_000_000) * 1024);
    assert_eq!(h.available(), expected_available);
    assert_eq!(h.anonymous, physical - expected_available);
}

#[test]
fn parse_linux_meminfo_clamps_to_physical() {
    let physical = 16u64 << 30;
    let sample = "\
MemFree:        10000000 kB
MemAvailable:   99999999 kB
";
    let h = parse_linux_meminfo(sample, physical).expect("clamped meminfo");
    assert_eq!(h.available(), physical);
    assert_eq!(h.free, 10_000_000 * 1024);
    assert_eq!(h.file, physical - 10_000_000 * 1024);
    assert_eq!(h.anonymous, 0);

    let free_gt_avail = "\
MemFree:        12000000 kB
MemAvailable:   10000000 kB
";
    let h2 = parse_linux_meminfo(free_gt_avail, physical).expect("clamped free");
    assert_eq!(h2.available(), 10_000_000 * 1024);
    assert_eq!(h2.free, 10_000_000 * 1024);
    assert_eq!(h2.file, 0);
    assert_eq!(h2.anonymous, physical - 10_000_000 * 1024);
}

#[test]
fn parse_linux_meminfo_missing_mem_free_returns_none() {
    let physical = 16u64 << 30;
    let no_free = "\
MemTotal:       16777216 kB
MemAvailable:    8000000 kB
";
    assert_eq!(parse_linux_meminfo(no_free, physical), None);
    assert_eq!(parse_linux_meminfo("MemFree: 1000 kB\n", 0), None);
}

#[test]
fn parse_cgroup_v2_rel_path_cases() {
    assert_eq!(parse_cgroup_v2_rel_path("0::/\n"), Some(""));
    assert_eq!(
        parse_cgroup_v2_rel_path("0::/docker/123\n"),
        Some("docker/123")
    );
    assert_eq!(
        parse_cgroup_v2_rel_path("0::/docker/123/\n"),
        Some("docker/123")
    );
    assert_eq!(
        parse_cgroup_v2_rel_path("0::/system.slice/foo:bar.service\n"),
        Some("system.slice/foo:bar.service")
    );
    let hybrid = "\
12:memory:/kubepods/pod123
11:cpu,cpuacct:/kubepods/pod123
0::/kubepods/pod123
";
    assert_eq!(parse_cgroup_v2_rel_path(hybrid), Some("kubepods/pod123"));
    let v1_only = "\
12:memory:/docker/123
11:cpu,cpuacct:/docker/123
";
    assert_eq!(parse_cgroup_v2_rel_path(v1_only), None);
    assert_eq!(parse_cgroup_v2_rel_path(""), None);
    assert_eq!(parse_cgroup_v2_rel_path("0::\n"), None);
    assert_eq!(parse_cgroup_v2_rel_path("0::docker/123\n"), None);
    assert_eq!(parse_cgroup_v2_rel_path("0::/../escape\n"), None);
    assert_eq!(parse_cgroup_v2_rel_path("0::/docker/../host\n"), None);
    assert_eq!(parse_cgroup_v2_rel_path("0::/./docker\n"), None);
}

#[test]
fn parse_cgroup_memory_max_and_stat_cases() {
    assert_eq!(parse_cgroup_memory_max("max\n"), None);
    assert_eq!(parse_cgroup_memory_max("0\n"), None);
    assert_eq!(parse_cgroup_memory_max(""), None);
    assert_eq!(parse_cgroup_memory_max("not-a-number\n"), None);
    assert_eq!(parse_cgroup_memory_max("34359738368\n"), Some(32u64 << 30));

    let stat = "\
anon 3964928
file 13481406464
kernel 297738240
slab_reclaimable 536870912
inactive_file 2147483648
active_file 5383471104
";
    assert_eq!(parse_cgroup_memory_stat_reclaimable(stat), 2u64 << 30);
    assert_eq!(parse_cgroup_memory_stat_reclaimable("anon 123\n"), 0);
}

#[test]
fn combine_cgroup_ancestors_cases() {
    const GIB: u64 = 1u64 << 30;
    assert_eq!(combine_cgroup_ancestors(&[]), None);
    assert_eq!(
        combine_cgroup_ancestors(&[(None, 10 * GIB, GIB), (None, 20 * GIB, 2 * GIB)]),
        None
    );
    assert_eq!(combine_cgroup_ancestors(&[(Some(0), GIB, 0)]), None);

    // Single bounded cgroup.
    assert_eq!(
        combine_cgroup_ancestors(&[(Some(32 * GIB), 28 * GIB, 2 * GIB)]),
        Some(LinuxCgroupMemory {
            limit: 32 * GIB,
            available: 6 * GIB,
        })
    );

    // Nested ancestor tighter than child.
    assert_eq!(
        combine_cgroup_ancestors(&[
            (Some(64 * GIB), 10 * GIB, 2 * GIB),
            (Some(32 * GIB), 20 * GIB, 4 * GIB),
        ]),
        Some(LinuxCgroupMemory {
            limit: 32 * GIB,
            available: 16 * GIB,
        })
    );

    // Unbounded child inside bounded ancestor.
    assert_eq!(
        combine_cgroup_ancestors(&[(None, 4 * GIB, GIB), (Some(16 * GIB), 14 * GIB, 2 * GIB)]),
        Some(LinuxCgroupMemory {
            limit: 16 * GIB,
            available: 4 * GIB,
        })
    );

    // Child more pressured than parent.
    assert_eq!(
        combine_cgroup_ancestors(&[
            (Some(16 * GIB), 15 * GIB, GIB),
            (Some(64 * GIB), 30 * GIB, 5 * GIB),
        ]),
        Some(LinuxCgroupMemory {
            limit: 16 * GIB,
            available: 2 * GIB,
        })
    );

    // Saturating arithmetic on transiently over-limit or noisy readings.
    assert_eq!(
        combine_cgroup_ancestors(&[(Some(16 * GIB), 18 * GIB, 0)]),
        Some(LinuxCgroupMemory {
            limit: 16 * GIB,
            available: 0,
        })
    );
    assert_eq!(
        combine_cgroup_ancestors(&[(Some(16 * GIB), 4 * GIB, 6 * GIB)]),
        Some(LinuxCgroupMemory {
            limit: 16 * GIB,
            available: 16 * GIB,
        })
    );
}

#[test]
fn apply_cgroup_memory_limit_bounds_large_host_snapshot() {
    const MIB: u64 = 1u64 << 20;
    const GIB: u64 = 1u64 << 30;
    let host = HostMemory {
        physical: 128 * GIB,
        free: 100 * GIB,
        file: 0,
        anonymous: 28 * GIB,
        purgeable: 0,
        wired: 0,
        compressor: 0,
        ..HostMemory::default()
    };

    // Unbounded leaves host snapshot untouched.
    assert_eq!(apply_cgroup_memory_limit(host, None), host);

    // 128 GiB host with 100 GiB free inside a 32 GiB cgroup with 28 GiB current
    // and 2 GiB inactive_file => physical = 32 GiB, available = 6 GiB, non_reclaimable = 26 GiB.
    let cg = combine_cgroup_ancestors(&[(Some(32 * GIB), 28 * GIB, 2 * GIB)]);
    let bounded = apply_cgroup_memory_limit(host, cg);
    assert_eq!(bounded.physical, 32 * GIB);
    assert_eq!(bounded.available(), 6 * GIB);
    assert_eq!(bounded.free, 6 * GIB);
    assert_eq!(bounded.file, 0);
    assert_eq!(bounded.anonymous, 26 * GIB);
    assert_eq!(bounded.non_reclaimable(), 26 * GIB);
    assert_eq!(bounded.purgeable, 0);
    assert_eq!(bounded.wired, 0);
    assert_eq!(bounded.compressor, 0);
    assert_eq!(
        bounded.free + bounded.file + bounded.anonymous + bounded.wired + bounded.compressor,
        bounded.physical
    );

    // Preserves free/file split when host.free < bounded available.
    let cached_host = HostMemory {
        physical: 128 * GIB,
        free: 2 * GIB,
        file: 98 * GIB,
        anonymous: 28 * GIB,
        purgeable: 0,
        wired: 0,
        compressor: 0,
        ..HostMemory::default()
    };
    let bounded_cached = apply_cgroup_memory_limit(cached_host, cg);
    assert_eq!(bounded_cached.physical, 32 * GIB);
    assert_eq!(bounded_cached.free, 2 * GIB);
    assert_eq!(bounded_cached.file, 4 * GIB);
    assert_eq!(bounded_cached.available(), 6 * GIB);
    assert_eq!(bounded_cached.non_reclaimable(), 26 * GIB);

    // Nearly exhausted cgroup drops available accordingly.
    let tight_cg = combine_cgroup_ancestors(&[(Some(32 * GIB), 32 * GIB - 512 * MIB, 0)]);
    let tight = apply_cgroup_memory_limit(host, tight_cg);
    assert_eq!(tight.physical, 32 * GIB);
    assert_eq!(tight.available(), 512 * MIB);
    assert_eq!(tight.non_reclaimable(), 32 * GIB - 512 * MIB);

    // Host pressure still bounds available when host has less headroom than cgroup.
    let pressured_host = HostMemory {
        physical: 128 * GIB,
        free: GIB,
        file: 3 * GIB,
        anonymous: 124 * GIB,
        purgeable: 0,
        wired: 0,
        compressor: 0,
        ..HostMemory::default()
    };
    let host_bound = apply_cgroup_memory_limit(pressured_host, cg);
    assert_eq!(host_bound.physical, 32 * GIB);
    assert_eq!(host_bound.available(), 4 * GIB);
    assert_eq!(host_bound.free, GIB);
    assert_eq!(host_bound.file, 3 * GIB);
    assert_eq!(host_bound.non_reclaimable(), 28 * GIB);

    // Cgroup limit larger than host physical never inflates physical.
    let loose_cg = combine_cgroup_ancestors(&[(Some(256 * GIB), 10 * GIB, 0)]);
    let loose = apply_cgroup_memory_limit(host, loose_cg);
    assert_eq!(loose.physical, 128 * GIB);
    assert_eq!(loose.available(), 100 * GIB);
}

#[test]
fn read_cgroup_v2_hierarchy_walks_ancestors() {
    const GIB: u64 = 1u64 << 30;
    struct TempDir(std::path::PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let root = std::env::temp_dir().join(format!("mlx-core-cgroup-v2-test-{}", std::process::id()));
    let _guard = TempDir(root.clone());
    let parent = root.join("parent");
    let child = parent.join("child");
    std::fs::create_dir_all(&child).expect("create test cgroup dirs");

    // Unbounded child + unbounded parent + root without memory.max => None.
    std::fs::write(parent.join("memory.max"), "max\n").expect("write parent max");
    std::fs::write(child.join("memory.max"), "max\n").expect("write child max");
    assert_eq!(read_cgroup_v2_hierarchy(&child, &root), None);

    // Parent bounded, child unbounded => parent limit applies.
    std::fs::write(parent.join("memory.max"), format!("{}\n", 32 * GIB))
        .expect("write parent limit");
    std::fs::write(parent.join("memory.current"), format!("{}\n", 20 * GIB))
        .expect("write parent current");
    std::fs::write(
        parent.join("memory.stat"),
        format!("anon 1024\ninactive_file {}\n", 4 * GIB),
    )
    .expect("write parent stat");
    assert_eq!(
        read_cgroup_v2_hierarchy(&child, &root),
        Some(LinuxCgroupMemory {
            limit: 32 * GIB,
            available: 16 * GIB,
        })
    );

    // Child has looser limit (64 GiB) but tighter headroom (6 GiB) than parent (32 GiB / 16 GiB).
    std::fs::write(child.join("memory.max"), format!("{}\n", 64 * GIB)).expect("write child limit");
    std::fs::write(child.join("memory.current"), format!("{}\n", 60 * GIB))
        .expect("write child current");
    std::fs::write(
        child.join("memory.stat"),
        format!("inactive_file {}\n", 2 * GIB),
    )
    .expect("write child stat");
    assert_eq!(
        read_cgroup_v2_hierarchy(&child, &root),
        Some(LinuxCgroupMemory {
            limit: 32 * GIB,
            available: 6 * GIB,
        })
    );

    // Container-namespaced root with finite memory.max directly at root.
    std::fs::write(root.join("memory.max"), format!("{}\n", 16 * GIB)).expect("write root limit");
    std::fs::write(root.join("memory.current"), format!("{}\n", 12 * GIB))
        .expect("write root current");
    assert_eq!(
        read_cgroup_v2_hierarchy(&root, &root),
        Some(LinuxCgroupMemory {
            limit: 16 * GIB,
            available: 4 * GIB,
        })
    );
}

#[test]
fn resolve_cgroup_v2_mount_cases() {
    use std::path::PathBuf;

    // Standard root `/` mount at `/sys/fs/cgroup` (ignoring v1 `cgroup` mounts).
    let standard_mountinfo = "\
28 22 0:25 / /sys/fs/cgroup/memory rw,nosuid - cgroup cgroup rw,memory
29 22 0:26 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime shared:4 - cgroup2 cgroup2 rw,nsdelegate
";
    assert_eq!(
        resolve_cgroup_v2_mounts("0::/\n", standard_mountinfo),
        vec![(
            PathBuf::from("/sys/fs/cgroup"),
            PathBuf::from("/sys/fs/cgroup"),
        )]
    );
    assert_eq!(
        resolve_cgroup_v2_mounts("0::/docker/123\n", standard_mountinfo),
        vec![(
            PathBuf::from("/sys/fs/cgroup/docker/123"),
            PathBuf::from("/sys/fs/cgroup"),
        )]
    );

    // Subtree bind-mount `/batch` mounted at `/sys/fs/cgroup`:
    // process in `0::/batch/model` resolves to `/sys/fs/cgroup/model`, NOT `/sys/fs/cgroup/batch/model`.
    let subtree_mountinfo = "\
30 22 0:26 /other /mnt/other rw shared:5 - cgroup2 cgroup2 rw
31 22 0:26 /batch /sys/fs/cgroup rw,nosuid shared:6 - cgroup2 cgroup2 rw,nsdelegate
";
    assert_eq!(
        resolve_cgroup_v2_mounts("0::/batch/model\n", subtree_mountinfo),
        vec![(
            PathBuf::from("/sys/fs/cgroup/model"),
            PathBuf::from("/sys/fs/cgroup"),
        )]
    );
    assert_eq!(
        resolve_cgroup_v2_mounts("0::/batch\n", subtree_mountinfo),
        vec![(
            PathBuf::from("/sys/fs/cgroup"),
            PathBuf::from("/sys/fs/cgroup"),
        )]
    );

    // Non-matching prefix `/other` and non-segment prefix `/batch` vs `/batch2` are ignored.
    assert_eq!(
        resolve_cgroup_v2_mounts("0::/batch2/model\n", subtree_mountinfo),
        Vec::<(PathBuf, PathBuf)>::new()
    );
    let non_matching = "30 22 0:26 /other /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
    assert_eq!(
        resolve_cgroup_v2_mounts("0::/batch/model\n", non_matching),
        Vec::<(PathBuf, PathBuf)>::new()
    );

    // Layered mounts return ALL matching views so tighter ancestor caps
    // visible only through a broader mount are never missed.
    let layered_mountinfo = "\
29 22 0:26 / /host/cgroup rw - cgroup2 cgroup2 rw
31 22 0:26 /batch /sys/fs/cgroup rw - cgroup2 cgroup2 rw
";
    assert_eq!(
        resolve_cgroup_v2_mounts("0::/batch/model\n", layered_mountinfo),
        vec![
            (
                PathBuf::from("/host/cgroup/batch/model"),
                PathBuf::from("/host/cgroup"),
            ),
            (
                PathBuf::from("/sys/fs/cgroup/model"),
                PathBuf::from("/sys/fs/cgroup"),
            ),
        ]
    );

    // Custom mount point `/mnt/cg2` (with no optional fields before ` - `).
    let custom_mountinfo = "40 22 0:26 / /mnt/cg2 rw,relatime - cgroup2 cgroup2 rw\n";
    assert_eq!(
        resolve_cgroup_v2_mounts("0::/app/worker\n", custom_mountinfo),
        vec![(
            PathBuf::from("/mnt/cg2/app/worker"),
            PathBuf::from("/mnt/cg2")
        )]
    );

    // Octal-escaped spaces (`\040`), tabs (`\011`), newlines (`\012`), and backslashes (`\134`).
    let escaped_mountinfo = "41 22 0:26 /my\\040batch /mnt/my\\040cg2 rw - cgroup2 cgroup2 rw\n";
    assert_eq!(
        resolve_cgroup_v2_mounts("0::/my batch/model\n", escaped_mountinfo),
        vec![(
            PathBuf::from("/mnt/my cg2/model"),
            PathBuf::from("/mnt/my cg2"),
        )]
    );
    assert_eq!(
        unescape_mountinfo_field("/a\\040b\\011c\\012d\\134e\\134040"),
        "/a b\tc\nd\\e\\040"
    );
}

#[test]
fn read_cgroup_v2_subtree_mount_enforces_tighter_leaf() {
    const GIB: u64 = 1u64 << 30;
    struct TempDir(std::path::PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let mount_root = std::env::temp_dir().join(format!(
        "mlx-core-cgroup-v2-subtree-test-{}",
        std::process::id()
    ));
    let _guard = TempDir(mount_root.clone());
    let leaf = mount_root.join("model");
    std::fs::create_dir_all(&leaf).expect("create subtree leaf dir");

    // Mount root has a loose 64 GiB limit; leaf `model` enforces a tighter 16 GiB limit.
    std::fs::write(mount_root.join("memory.max"), format!("{}\n", 64 * GIB))
        .expect("write root limit");
    std::fs::write(mount_root.join("memory.current"), format!("{}\n", 10 * GIB))
        .expect("write root current");
    std::fs::write(leaf.join("memory.max"), format!("{}\n", 16 * GIB)).expect("write leaf limit");
    std::fs::write(leaf.join("memory.current"), format!("{}\n", 12 * GIB))
        .expect("write leaf current");
    std::fs::write(
        leaf.join("memory.stat"),
        format!("inactive_file {}\n", 2 * GIB),
    )
    .expect("write leaf stat");

    let escape_mount = |path: &std::path::Path| {
        let mut out = String::new();
        for ch in path.to_string_lossy().chars() {
            match ch {
                '\\' => out.push_str("\\134"),
                ' ' => out.push_str("\\040"),
                '\t' => out.push_str("\\011"),
                '\n' => out.push_str("\\012"),
                _ => out.push(ch),
            }
        }
        out
    };
    let escaped_mount = escape_mount(&mount_root);
    let mountinfo = format!(
        "30 22 0:26 /other /mnt/other rw - cgroup2 cgroup2 rw\n\
         31 22 0:26 /batch {escaped_mount} rw,nosuid shared:5 - cgroup2 cgroup2 rw\n"
    );
    let mounts = resolve_cgroup_v2_mounts("0::/batch/model\n", &mountinfo);
    assert_eq!(mounts, vec![(leaf.clone(), mount_root.clone())]);
    assert_eq!(
        read_cgroup_v2_mounts(&mounts),
        Some(LinuxCgroupMemory {
            limit: 16 * GIB,
            available: 6 * GIB,
        })
    );

    // Layered mount where a broader `/` mount exposes a tighter 12 GiB root
    // ancestor than the `/batch` subtree mount's 16 GiB leaf.
    let broad_root = std::env::temp_dir().join(format!(
        "mlx-core-cgroup-v2-broad-test-{}",
        std::process::id()
    ));
    let _broad_guard = TempDir(broad_root.clone());
    let broad_leaf = broad_root.join("batch/model");
    std::fs::create_dir_all(&broad_leaf).expect("create broad leaf dir");
    std::fs::write(broad_root.join("memory.max"), format!("{}\n", 12 * GIB))
        .expect("write broad root limit");
    std::fs::write(broad_root.join("memory.current"), format!("{}\n", 9 * GIB))
        .expect("write broad root current");
    let escaped_broad = escape_mount(&broad_root);
    let layered_mountinfo = format!(
        "29 22 0:26 / {escaped_broad} rw - cgroup2 cgroup2 rw\n\
         31 22 0:26 /batch {escaped_mount} rw - cgroup2 cgroup2 rw\n"
    );
    let layered_mounts = resolve_cgroup_v2_mounts("0::/batch/model\n", &layered_mountinfo);
    assert_eq!(layered_mounts.len(), 2);
    assert_eq!(
        read_cgroup_v2_mounts(&layered_mounts),
        Some(LinuxCgroupMemory {
            limit: 12 * GIB,
            available: 3 * GIB,
        })
    );
}

#[test]
fn non_reclaimable_formula() {
    let h = HostMemory {
        physical: 128 << 30,
        free: 1,
        file: 2,
        anonymous: 40 << 30,
        purgeable: 3 << 30,
        wired: 7 << 30,
        compressor: 5 << 30,
        ..HostMemory::default()
    };
    assert_eq!(h.available(), 3);
    assert_eq!(h.non_reclaimable(), (7 + 5 + 40 - 3) << 30);
    let under = HostMemory {
        purgeable: 50 << 30,
        ..h
    };
    assert_eq!(under.non_reclaimable(), 12 << 30);
}

#[test]
fn compressible_spare_credit_matches_splash_and_gates_on_normal_pressure() {
    const GIB: u64 = 1u64 << 30;
    let base = HostMemory {
        physical: 128 * GIB,
        anonymous: 48 * GIB,
        purgeable: 8 * GIB, // non-purgeable anon = 40 GiB
        compressor: 4 * GIB,
        compressed: 8 * GIB, // 2:1 ratio
        pressure_normal: true,
        ..HostMemory::default()
    };
    // 2:1 ratio under Normal pressure -> full_credit = 20 GiB, spare = 10 GiB (25%).
    assert_eq!(base.compressible_spare_credit(), 10 * GIB);
    assert_eq!(base.compressible_spare_credit_for(20 * GIB), 5 * GIB);
    // Ratios > 2:1 still cap at 25%.
    let high_ratio = HostMemory {
        compressed: 24 * GIB,
        ..base
    };
    assert_eq!(high_ratio.compressible_spare_credit(), 10 * GIB);
    // Intermediate 1.5:1 ratio: kept = 40 * 4 / 6 = 26.66.. GiB, full = 13.33.., spare = 6.66..
    let mid_ratio = HostMemory {
        compressed: 6 * GIB,
        ..base
    };
    let expected_full = (40 * GIB) - ((u128::from(40 * GIB) * 4) / 6) as u64;
    assert_eq!(mid_ratio.compressible_spare_credit(), expected_full / 2);
    // Empty compressor on quiet Normal-pressure host -> default 25% cap.
    let empty_comp = HostMemory {
        compressor: 0,
        compressed: 0,
        ..base
    };
    assert_eq!(empty_comp.compressible_spare_credit(), 10 * GIB);
    // Incompressible (compressed <= compressor) -> strictly 0.
    let incompressible = HostMemory {
        compressed: 4 * GIB,
        ..base
    };
    assert_eq!(incompressible.compressible_spare_credit(), 0);
    let worse = HostMemory {
        compressed: 2 * GIB,
        ..base
    };
    assert_eq!(worse.compressible_spare_credit(), 0);
    // Non-normal pressure (Warning/Critical/default) -> strictly 0 even at 2:1 or empty.
    let pressured = HostMemory {
        pressure_normal: false,
        ..base
    };
    assert_eq!(pressured.compressible_spare_credit(), 0);
    assert_eq!(
        HostMemory {
            pressure_normal: false,
            ..empty_comp
        }
        .compressible_spare_credit(),
        0
    );
}

#[test]
fn process_memory_stats_reports_darwin_footprint_and_swap() {
    let stats = process_memory_stats();
    if cfg!(target_os = "macos") {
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
        if let (Some(used), Some(total)) = (stats.swap_used, stats.swap_total) {
            assert!(used >= 0.0 && total >= used, "{stats:?}");
        }
        if let Some(limit) = stats.iogpu_wired_limit {
            assert!(limit >= (1u64 << 20) as f64, "{stats:?}");
        }
    } else {
        assert_eq!(stats.phys_footprint, 0.0);
        assert_eq!(stats.swap_used, None);
        assert_eq!(stats.iogpu_wired_limit, None);
    }
}

#[test]
fn host_runtime_stats_reports_host_vm_and_thermal_state() {
    let stats = host_runtime_stats();
    if cfg!(target_os = "macos") {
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
    } else {
        assert_eq!(stats.thermal_state, None);
        assert_eq!(stats.low_power_mode, None);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            assert!(
                stats.host_available_bytes.is_some(),
                "expected host_available_bytes on supported OS, got {stats:?}"
            );
            assert!(
                stats.host_wired_bytes.is_some(),
                "expected host_wired_bytes on supported OS, got {stats:?}"
            );
            assert!(
                stats.host_compressor_bytes.is_some(),
                "expected host_compressor_bytes on supported OS, got {stats:?}"
            );
        }
    }
}

#[test]
fn thread_exit_with_active_inference_activity_tls_does_not_panic() {
    mlx_core::utils::host::test_hooks::exercise_thread_exit_inference_activity_cleanup()
        .expect("thread exiting with active InferenceActivityGuard TLS must not panic");
}
