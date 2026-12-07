mod tests;

mod cross_platform_tests {
    use std::sync::Arc;

    use mlx_core::engine::governor::governor::{
        Governor, GovernorIo, HostSample, MemoryStats, ModelRegistration,
    };
    use mlx_core::engine::governor::host::*;
    use mlx_core::engine::governor::ledger::ClaimClass;
    use mlx_core::utils::host::HostMemory as RawHostMemory;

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
            mlx_core::utils::host::physical_memory().unwrap_or(0)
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

        let physical = mlx_core::utils::host::physical_memory().expect("physical memory");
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
