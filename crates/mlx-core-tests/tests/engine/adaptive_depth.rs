mod tests {
    //! Pure-Rust unit tests for the adaptive depth policy.
    //! No Metal, no MLX, no model load — these run in `cargo test
    //! -p mlx-core-tests --test engine adaptive_depth`.
    //!
    //! IMPORTANT: the engine's `run_mtp_cycle` only ever
    //! calls `record_cycle` with the depth `pick_depth()` returned. The
    //! `drive_cycles` helper below enforces that contract; any test
    //! that manually injects observations at a depth `pick_depth()`
    //! did NOT return is testing a non-production code path and will
    //! say so in its docstring.

    use mlx_core::engine::adaptive_depth::*;

    /// Drive the policy for `n` cycles, always asking `pick_depth()`
    /// for the depth and computing `(committed, wall_ns)` from the
    /// caller-supplied closure. Mirrors the production loop in
    /// the engine's `run_mtp_cycle` byte-for-byte.
    fn drive_cycles(
        p: &mut AdaptiveDepthPolicy,
        n: u32,
        mut make_stats: impl FnMut(u8) -> (u32, u64),
    ) {
        for _ in 0..n {
            let depth = p.pick_depth();
            let (committed, wall_ns) = make_stats(depth);
            p.record_cycle(CycleStats {
                depth,
                committed,
                wall_ns,
            });
        }
    }

    /// Total cycles required to finish exploration: 5 depths *
    /// MIN_COLD_SAMPLES cycles each.
    const EXPLORE_TOTAL: u32 = (MAX_DEPTH as u32) * MIN_COLD_SAMPLES;

    #[test]
    fn expected_value_gate_stops_low_value_next_depth() {
        let mut p = ExpectedValueDepthPolicy::new(3);
        p.base_depth = 1;
        p.accept_ewma = [0.70, 0.30, 0.10, 0.05, 0.05];
        p.min_extra_accept_probability = 0.30;
        p.draft_cost_s = 0.0;
        p.extra_verify_cost_s = 0.0;

        let decision = p.should_continue_after_draft(1, 3, DraftMetrics::default());
        assert!(
            !decision.continue_drafting,
            "low D2 expected value should stop after D1"
        );
    }

    #[test]
    fn expected_value_gate_continues_high_value_next_depth() {
        let mut p = ExpectedValueDepthPolicy::new(3);
        p.base_depth = 1;
        p.accept_ewma = [0.95, 0.80, 0.50, 0.10, 0.05];
        p.min_extra_accept_probability = 0.30;
        p.draft_cost_s = 0.0;
        p.extra_verify_cost_s = 0.0;
        p.allow_deepen = true;

        let decision = p.should_continue_after_draft(1, 3, DraftMetrics::default());
        assert!(
            decision.continue_drafting,
            "high D2 expected value should continue past D1"
        );
    }

    #[test]
    fn expected_value_observe_updates_attempted_slots_only() {
        let mut p = ExpectedValueDepthPolicy::new(3);
        p.ewma_alpha = 0.5;
        p.accept_ewma = [0.50, 0.50, 0.50, 0.50, 0.50];

        p.observe(2, 1);
        assert!((p.accept_ewma[0] - 0.75).abs() < 1e-9);
        assert!((p.accept_ewma[1] - 0.25).abs() < 1e-9);
        assert!((p.accept_ewma[2] - 0.50).abs() < 1e-9);
    }

    /// Cold-start: first MIN_COLD_SAMPLES samples per depth use a
    /// cumulative mean, not EMA. Verify the rate stored is the exact
    /// mean. Drives the policy directly (bypassing `pick_depth`) since
    /// we want to exercise the cumulative-mean math at a single depth.
    #[test]
    fn cold_start_uses_cumulative_mean() {
        let mut p = AdaptiveDepthPolicy::new(3);
        p.record_cycle(CycleStats {
            depth: 3,
            committed: 4,
            wall_ns: 40_000_000, // 100 tps
        });
        p.record_cycle(CycleStats {
            depth: 3,
            committed: 4,
            wall_ns: 20_000_000, // 200 tps
        });
        let ema_idx = 2; // depth 3
        assert!(
            (p.rate_ema[ema_idx] - 150.0).abs() < 1e-6,
            "expected cumulative mean 150.0, got {}",
            p.rate_ema[ema_idx]
        );
        assert_eq!(p.sample_count[ema_idx], MIN_COLD_SAMPLES);
    }

    /// Bootstrap: the policy must spend `EXPLORE_TOTAL` cycles in
    /// `Explore` and visit every depth in `{1..=5}` before entering
    /// `Full`. The policy is driven entirely via `pick_depth()`, never
    /// manually fed unpicked depths.
    #[test]
    fn explore_visits_every_depth_then_enters_full() {
        let mut p = AdaptiveDepthPolicy::new(3);
        assert_eq!(p.state, AdaptiveState::Explore);

        // Drive exactly the explore-burst length with a non-trivial
        // rate function (rate increases with depth ⇒ depth 5 wins).
        drive_cycles(&mut p, EXPLORE_TOTAL, |d| (d as u32 + 1, 30_000_000));

        // After exploration: every depth has MIN_COLD_SAMPLES samples
        // and the policy entered Full at the best-rate depth.
        for d in MIN_DEPTH..=MAX_DEPTH {
            assert_eq!(
                p.sample_count[(d - 1) as usize],
                MIN_COLD_SAMPLES,
                "depth {d} should have {MIN_COLD_SAMPLES} samples after exploration",
            );
        }
        assert_eq!(p.state, AdaptiveState::Full);
        // Higher depth ⇒ higher rate (committed = depth+1, wall same)
        // ⇒ depth 5 wins.
        assert_eq!(p.current_depth, MAX_DEPTH);
    }

    /// State transition: after exploration, `Full` → `Reduced` when
    /// rolling acceptance over a full window falls below 0.75.
    /// **Production flow only.**
    #[test]
    fn full_to_reduced_on_low_acceptance() {
        let mut p = AdaptiveDepthPolicy::new(3);
        // Exploration with low acceptance (committed = 2 = 1 accepted
        // draft + 1 residual) regardless of depth. Rate ~constant.
        drive_cycles(&mut p, EXPLORE_TOTAL, |_d| (2, 30_000_000));
        assert_eq!(p.state, AdaptiveState::Full);
        // Now Full with low acceptance — window should fill and drop.
        drive_cycles(&mut p, STATE_WINDOW as u32, |_d| (2, 30_000_000));
        assert_eq!(p.state, AdaptiveState::Reduced);
        assert_eq!(p.pick_depth(), MIN_DEPTH);
        // probe_depth = the depth we dropped from. Since exploration
        // saw uniform rates, hill-climb keeps current_depth at the
        // first-tied winner — depth 1 in this case (lowest depth
        // with rate equal to the others). Either way it's in [1, 5].
        assert!((MIN_DEPTH..=MAX_DEPTH).contains(&p.probe_depth));
    }

    /// `Full` stays in `Full` when acceptance is good.
    #[test]
    fn full_stays_full_on_good_acceptance() {
        let mut p = AdaptiveDepthPolicy::new(3);
        drive_cycles(&mut p, EXPLORE_TOTAL, |d| (d as u32 + 1, 30_000_000));
        let pre_state = p.state;
        // A few more cycles at full-accept — should stay in Full
        // until the FULL_REPROBE_INTERVAL fires (which only switches
        // to NeighborProbe momentarily).
        drive_cycles(&mut p, STATE_WINDOW as u32, |d| (d as u32 + 1, 30_000_000));
        assert_eq!(pre_state, AdaptiveState::Full);
        assert!(matches!(
            p.state,
            AdaptiveState::Full | AdaptiveState::NeighborProbe
        ));
    }

    /// State transition: `Reduced` → `Probe` after the burst, then
    /// `Probe` → `Reduced` if the probe's rate is worse than the
    /// reduced baseline. **Production flow only.**
    #[test]
    fn reduced_to_probe_and_back_when_probe_loses() {
        let mut p = AdaptiveDepthPolicy::new(3);
        // Bad-acceptance exploration ⇒ Full at some depth.
        drive_cycles(&mut p, EXPLORE_TOTAL, |_d| (2, 30_000_000));
        // Drive Full → Reduced.
        drive_cycles(&mut p, STATE_WINDOW as u32, |_d| (2, 30_000_000));
        assert_eq!(p.state, AdaptiveState::Reduced);

        // Reduced burst: pick_depth() returns MIN_DEPTH=1; deliver a
        // FAST rate (200 tps) to make Reduced look good.
        drive_cycles(&mut p, REDUCED_CYCLES_BEFORE_PROBE, |_d| {
            (2, 10_000_000) // 200 tps
        });
        assert_eq!(p.state, AdaptiveState::Probe);

        // Probe burst: pick_depth() returns probe_depth. Deliver a
        // SLOW rate (25 tps) so the probe loses vs. the 200 tps
        // baseline ⇒ revert to Reduced.
        drive_cycles(&mut p, PROBE_CYCLES, |_d| (2, 80_000_000));
        assert_eq!(
            p.state,
            AdaptiveState::Reduced,
            "probe lost → back to reduced"
        );
    }

    /// State transition: `Probe` → `Full` when the probe rate exceeds
    /// the Reduced baseline. **Production flow only.**
    #[test]
    fn probe_to_full_when_probe_wins() {
        let mut p = AdaptiveDepthPolicy::new(3);
        drive_cycles(&mut p, EXPLORE_TOTAL, |_d| (2, 30_000_000));
        drive_cycles(&mut p, STATE_WINDOW as u32, |_d| (2, 30_000_000));
        assert_eq!(p.state, AdaptiveState::Reduced);

        // Reduced is SLOW (50 tps baseline).
        drive_cycles(&mut p, REDUCED_CYCLES_BEFORE_PROBE, |_d| {
            (2, 40_000_000) // 50 tps
        });
        assert_eq!(p.state, AdaptiveState::Probe);

        // Probe is FAST (200 tps).
        drive_cycles(&mut p, PROBE_CYCLES, |_d| (4, 20_000_000));
        assert_eq!(p.state, AdaptiveState::Full);
    }

    /// The policy must be able to discover a non-seed depth as the
    /// optimum, driven entirely through the production
    /// `pick_depth()`→`record_cycle()` loop. Bound the acceptance to
    /// "good" so we stay out of Reduced and let Explore + NeighborProbe
    /// do their job.
    ///
    /// Setup: rate is monotonically increasing in depth. Seed = 1
    /// (intentionally the worst). The policy must discover depth 5
    /// is the optimum.
    #[test]
    fn discovers_non_seed_best_depth_via_production_flow() {
        let mut p = AdaptiveDepthPolicy::new(1);
        // committed = depth + 1 (full accept), wall_ns constant ⇒
        // rate proportional to (depth + 1). Higher depth wins.
        drive_cycles(&mut p, EXPLORE_TOTAL + 4, |d| (d as u32 + 1, 30_000_000));
        assert_eq!(p.state, AdaptiveState::Full);
        assert_eq!(
            p.current_depth, MAX_DEPTH,
            "production flow with monotone-in-depth rate must discover MAX_DEPTH"
        );
    }

    /// Periodic `NeighborProbe` fires after `FULL_REPROBE_INTERVAL`
    /// cycles in `Full` *when a neighbor is under-seeded*, and pushes
    /// fresh observations through that neighbor's EMA.
    ///
    /// Under the age-based `stale_neighbor` rule, under-seeded is still a
    /// trigger AND ranks ahead of a merely-aged neighbor. We hand-seed
    /// the policy into `Full` at depth 3 with the upper neighbor (depth
    /// 4) left under-seeded. The lower neighbor (depth 2) is seeded; by
    /// the time the interval fires it has also aged out (it is never
    /// re-sampled in `Full`), but the under-seeded-first tie-break makes
    /// depth 4 the unambiguous probe target regardless.
    #[test]
    fn full_launches_neighbor_probe_at_interval() {
        let mut p = AdaptiveDepthPolicy::new(3);
        // Seed depths 1,2,3 (and 5) to the seeding bar but leave the
        // upper neighbor (depth 4) under-seeded so a reprobe is owed.
        for d in [MIN_DEPTH, 2, 3, MAX_DEPTH] {
            p.sample_count[(d - 1) as usize] = MIN_COLD_SAMPLES;
            p.rate_ema[(d - 1) as usize] = 100.0;
        }
        // Depth 4 stays at 0 samples (the stale neighbor). Make sure
        // the hill-climb keeps `current_depth` at 3 by giving it the
        // strictly-best rate among seeded depths.
        p.rate_ema[(3 - 1) as usize] = 200.0;
        p.current_depth = 3;
        p.enter_full();
        let cur_before = p.current_depth;
        assert_eq!(cur_before, 3);

        // Drive `FULL_REPROBE_INTERVAL` cycles in Full. We should
        // enter NeighborProbe at least once.
        let mut entered_probe = false;
        let mut probe_target = None;
        for _ in 0..(FULL_REPROBE_INTERVAL + NEIGHBOR_PROBE_CYCLES + 4) {
            let d = p.pick_depth();
            // Full accept (committed = depth + 1) keeps acceptance at
            // 1.0 so the policy never drops to Reduced before the
            // reprobe interval fires.
            p.record_cycle(CycleStats {
                depth: d,
                committed: (d as u32) + 1,
                wall_ns: 30_000_000,
            });
            if p.state == AdaptiveState::NeighborProbe {
                entered_probe = true;
                probe_target = Some(p.pick_depth());
            }
        }
        assert!(
            entered_probe,
            "NeighborProbe must fire within FULL_REPROBE_INTERVAL + buffer cycles when a neighbor is under-seeded"
        );
        // The under-seeded neighbor (depth 4) must be the probe target.
        assert_eq!(
            probe_target,
            Some(4),
            "the stale (under-seeded) neighbor must be the reprobe target"
        );
    }

    /// Else-branch reachable: `stale_neighbor` returns `None` (and so
    /// `maybe_full_transition` takes its "both neighbors fresh enough"
    /// branch) when both in-range neighbors are well-seeded AND were
    /// sampled recently (within the last `FULL_REPROBE_INTERVAL`
    /// cycles). Proves a recently-sampled, well-seeded neighbor is NOT a
    /// reprobe candidate, so the else-branch is live.
    ///
    /// Hand-seeds the per-depth state and calls `stale_neighbor`
    /// directly (the "both fresh" configuration is unreachable via the
    /// production Explore sweep, which leaves the current depth's
    /// neighbors un-sampled in `Full`).
    #[test]
    fn stale_neighbor_none_when_neighbors_seeded_and_fresh() {
        let mut p = AdaptiveDepthPolicy::new(3);
        p.current_depth = 3;
        // Both neighbors (depths 2 and 4) seeded to the bar...
        for d in MIN_DEPTH..=MAX_DEPTH {
            p.sample_count[(d - 1) as usize] = MIN_COLD_SAMPLES;
        }
        // ...and freshly sampled: their last-sampled cycle equals the
        // current cycle count, so age == 0 < FULL_REPROBE_INTERVAL.
        p.total_cycles = 100;
        p.last_sampled_cycle[(2 - 1) as usize] = p.total_cycles;
        p.last_sampled_cycle[(4 - 1) as usize] = p.total_cycles;

        assert_eq!(
            p.stale_neighbor(),
            None,
            "stale_neighbor must return None when both neighbors are well-seeded AND freshly sampled"
        );
    }

    /// Drift reprobe restored. With every depth seeded to
    /// `MIN_COLD_SAMPLES`, the policy enters `Full` at depth 3 and runs
    /// constant-rate, full-accept cycles at depth 3 only. The neighbors
    /// (depths 2 and 4) therefore go un-sampled, and once they age out by
    /// `>= FULL_REPROBE_INTERVAL` cycles the periodic drift `NeighborProbe`
    /// MUST fire — this fails under a count-only filter (which never
    /// re-fires once every depth saturates at `MIN_COLD_SAMPLES`).
    /// Acceptance is kept maximal (committed = depth + 1) so the policy
    /// never drops to `Reduced` before the reprobe fires.
    #[test]
    fn full_relaunches_neighbor_probe_on_drift() {
        let mut p = AdaptiveDepthPolicy::new(3);
        // Seed every depth to the bar; make depth 3 the strict winner so
        // the hill-climb pins current_depth at 3 (its neighbors are the
        // ones that drift).
        for d in MIN_DEPTH..=MAX_DEPTH {
            p.sample_count[(d - 1) as usize] = MIN_COLD_SAMPLES;
            p.rate_ema[(d - 1) as usize] = 100.0;
        }
        p.rate_ema[(3 - 1) as usize] = 200.0;
        p.current_depth = 3;
        p.enter_full();

        // Run depth-3-only cycles past the reprobe interval. Neighbors 2
        // and 4 are never re-sampled ⇒ they age out ⇒ drift reprobe.
        let mut entered_probe = false;
        for _ in 0..(FULL_REPROBE_INTERVAL + NEIGHBOR_PROBE_CYCLES + 4) {
            let d = p.pick_depth();
            p.record_cycle(CycleStats {
                depth: d,
                committed: (d as u32) + 1,
                wall_ns: 30_000_000,
            });
            if p.state == AdaptiveState::NeighborProbe {
                entered_probe = true;
            }
        }
        assert!(
            entered_probe,
            "drift reprobe must fire: aged-out neighbors trigger a NeighborProbe even when every depth is seeded to MIN_COLD_SAMPLES"
        );
    }

    /// Bounds: `pick_depth` always returns a value in
    /// `[MIN_DEPTH, MAX_DEPTH]` across every state.
    #[test]
    fn pick_depth_in_bounds() {
        let mut p = AdaptiveDepthPolicy::new(99);
        assert!((MIN_DEPTH..=MAX_DEPTH).contains(&p.pick_depth()));
        // Drive many cycles through real production flow.
        drive_cycles(&mut p, EXPLORE_TOTAL + 50, |d| {
            // Mix of good and bad cycles so we exercise all branches.
            if (d as u32).is_multiple_of(2) {
                (d as u32 + 1, 30_000_000) // full accept
            } else {
                (2, 30_000_000) // mostly reject
            }
        });
        assert!((MIN_DEPTH..=MAX_DEPTH).contains(&p.pick_depth()));
    }

    /// Fixed-depth helper bounds-clamps the input; the seed is the
    /// initial `current_depth`, but exploration will still run on the
    /// first record (production callers pin `mtp_adaptive_depth=false`
    /// to skip exploration entirely).
    #[test]
    fn fixed_constructor_clamps() {
        let p = AdaptiveDepthPolicy::fixed(0);
        // In Explore state, `pick_depth()` returns `explore_depth`
        // which starts at MIN_DEPTH.
        assert_eq!(p.pick_depth(), MIN_DEPTH);
        let p = AdaptiveDepthPolicy::fixed(7);
        assert_eq!(p.pick_depth(), MIN_DEPTH);
        assert_eq!(p.current_depth, MAX_DEPTH);
    }
}
