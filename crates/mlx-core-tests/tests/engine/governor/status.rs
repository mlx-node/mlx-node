mod tests {
    use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, model, stats};
    use mlx_core::engine::governor::governor::{
        DFlash2StateStatus, Governor, MemoryAccounts, ModelRegistration,
    };
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::engine::governor::metrics::{Gap, GapCause};
    use mlx_core::engine::governor::status::*;

    /// The status reaches JS in milliseconds and bytes, its accounts summing
    /// to charged; with no model registered there is none.
    #[test]
    fn status_converts_for_js() {
        let io = FakeIo::new(stats(6 * G), host(32 * G, Pressure::Normal));
        io.with(|fake| fake.stats.cache = G);
        let governor = Governor::new(io);
        assert!(status(&governor).is_none());
        let _registration = governor.register_model(model(16 * G, 0)).expect("register");
        governor.publish_accounts(
            7,
            MemoryAccounts {
                kv: 2 * G,
                states: G,
                embeddings: 0,
            },
        );
        governor.publish_dflash2_states(
            7,
            DFlash2StateStatus {
                checkpoint_publications: 5,
                lazy_junctions: 1,
                ..DFlash2StateStatus::default()
            },
        );
        governor.first_tokens(&[0.5, 0.25, 0.0, 0.0]);
        governor.decode_gap(&Gap {
            seconds: 0.75,
            cause: Some(GapCause::ClaimWait),
            prefill_seconds: 0.0,
        });
        governor.capacity_exhausted();
        let js = MemoryGovernorStatus::from(status(&governor).expect("registered"));
        assert_eq!(js.charged, (7 * G) as f64);
        let names: Vec<&str> = js.accounts.iter().map(|row| row.name.as_str()).collect();
        assert_eq!(names, ["fixed", "kv", "states", "embeddings", "free_pool"]);
        assert_eq!(
            js.accounts.iter().map(|row| row.current).sum::<f64>(),
            js.charged
        );
        assert_eq!(js.ttft_parts_ms.own_prefill, 500.0);
        assert_eq!(js.ttft_parts_ms.claim_wait, 250.0);
        assert_eq!(js.decode_gap_causes.claim_wait.gaps, 1.0);
        assert_eq!(js.decode_gap_causes.claim_wait.ms, 750.0);
        assert_eq!(js.decode_gap_ms.max, 750.0);
        assert_eq!(js.counters.capacity_exhausted, 1.0);
        assert_eq!(js.dflash2_states.checkpoint_publications, 5.0);
        assert_eq!(js.dflash2_states.lazy_junctions, 1.0);
        assert_eq!(js.pressure, "normal");
        let narrow = turn_counters(&governor).expect("registered");
        assert_eq!(narrow.replans, js.counters.replans);
        assert_eq!(
            narrow.resource_suspensions,
            js.counters.resource_suspensions
        );
        assert_eq!(narrow.resource_timeouts, js.counters.resource_timeouts);
        assert_eq!(narrow.denied_reservations, js.denied_reservations);
        assert_eq!(narrow.metal_out_of_memory, js.counters.metal_out_of_memory);
        assert_eq!(
            narrow.publications_refused,
            js.counters.publications_refused
        );
        assert_eq!(narrow.dflash2_disk, js.dflash2_states.disk.mode);
        assert_eq!(
            narrow.dflash2_disk_publications,
            js.dflash2_states.disk_state_publications
        );
        if let Some(process) = memory_governor_status() {
            assert_eq!(
                process.accounts.iter().map(|row| row.current).sum::<f64>(),
                process.charged
            );
            assert!(memory_governor_counters().is_some());
        }
    }

    /// Splash `Status.cpp` writes one scheduler per engine: each model's
    /// counters are their own entry, read live, and leave with its
    /// registration.
    /// Mutation S1: one entry for all models (the last registration) → red
    /// (len 1).
    #[test]
    fn governor_status_carries_the_cut_counters_per_model() {
        use mlx_core::engine::scheduler::SchedulerCounters;
        use std::sync::Arc;
        use std::sync::atomic::Ordering;

        let io = FakeIo::new(stats(6 * G), host(32 * G, Pressure::Normal));
        let governor = Governor::new(io);
        let register = |model_id| {
            governor
                .register_model(ModelRegistration {
                    model_id,
                    ..model(16 * G, 0)
                })
                .expect("register")
        };
        let _first = register(7);
        let second = register(8);
        let first_counters = Arc::new(SchedulerCounters::new(4));
        first_counters.prefill_units.store(7, Ordering::Relaxed);
        first_counters.bound_cuts.store(3, Ordering::Relaxed);
        first_counters.contended_prefill.add(512_000_000);
        first_counters.contended_prefill.add(640_000_000);
        let second_counters = Arc::new(SchedulerCounters::new(4));
        second_counters.prefill_units.store(1, Ordering::Relaxed);
        governor.register_scheduler(7, Arc::clone(&first_counters));
        governor.register_scheduler(8, second_counters);

        let js = MemoryGovernorStatus::from(status(&governor).expect("registered"));
        assert_eq!(js.scheduler.len(), 2);
        let first = &js.scheduler[0];
        assert_eq!(first.model_id, 7.0);
        assert_eq!(first.prefill_units, 7.0);
        assert_eq!(first.bound_cuts, 3.0);
        assert_eq!(first.contended_prefill_ms.samples, 2.0);
        assert_eq!(first.contended_prefill_ms.max, 640.0);
        assert_eq!(first.decode_gap_target_ms, 500.0);
        assert_eq!(first.decode_batches_by_width.len(), 4);
        assert_eq!(js.scheduler[1].prefill_units, 1.0);

        first_counters.prefill_units.store(9, Ordering::Relaxed);
        drop(second);
        let js = MemoryGovernorStatus::from(status(&governor).expect("registered"));
        assert_eq!(js.scheduler.len(), 1);
        assert_eq!(js.scheduler[0].model_id, 7.0);
        assert_eq!(js.scheduler[0].prefill_units, 9.0, "read live");
    }
}
