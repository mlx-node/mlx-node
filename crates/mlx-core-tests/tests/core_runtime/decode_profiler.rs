use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use mlx_core::decode_profiler::{CycleMark, DecodeProfiler, steady_now_s_for_test};
use mlx_core::profiling;

/// Helper: enable programmatic profiling, run closure, disable.
fn with_profiling<F: FnOnce()>(f: F) {
    profiling::PROFILING_ENABLED.store(true, Ordering::Relaxed);
    profiling::PROFILING_STORE.lock().unwrap().clear();
    f();
    profiling::PROFILING_ENABLED.store(false, Ordering::Relaxed);
}

#[test]
fn test_disabled_by_default() {
    // When neither env var nor programmatic API is enabled,
    // profiler should be disabled (unless MLX_PROFILE_DECODE is set in CI).
    let profiler = DecodeProfiler::new("test", "test_model");
    // We can't assert `!profiler.is_enabled()` because the env var
    // might be set in CI. Just verify it doesn't crash.
    drop(profiler);
}

#[test]
fn test_enabled_via_programmatic_api() {
    with_profiling(|| {
        let profiler = DecodeProfiler::new("test_api", "qwen3");
        assert!(profiler.is_enabled());
    });
}

#[test]
fn test_set_label() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("initial", "qwen3_5");
        profiler.set_label("changed");

        // Simulate a decode step so report() actually pushes
        profiler.step();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        assert_eq!(last.label, "changed");
    });
}

#[test]
fn test_set_prompt_tokens() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_prompt", "qwen3");
        profiler.set_prompt_tokens(42);
        profiler.step();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        assert_eq!(last.prompt_tokens, 42);
    });
}

#[test]
fn test_prefill_timing() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_prefill", "qwen3_5");
        profiler.begin_prefill();
        thread::sleep(Duration::from_millis(10));
        profiler.end_prefill();

        profiler.step();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        // Prefill should have recorded at least ~10ms
        assert!(
            last.prefill_ms >= 5.0,
            "prefill_ms {} should be >= 5ms",
            last.prefill_ms
        );
    });
}

#[test]
fn test_decode_timing() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_decode", "qwen3_5");
        // end_prefill resets loop_start for decode measurement
        profiler.end_prefill();

        thread::sleep(Duration::from_millis(10));
        profiler.step();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        assert!(
            last.decode_ms >= 5.0,
            "decode_ms {} should be >= 5ms",
            last.decode_ms
        );
    });
}

#[test]
fn test_total_ms_equals_prefill_plus_decode() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_total", "qwen3_5");
        profiler.begin_prefill();
        thread::sleep(Duration::from_millis(5));
        profiler.end_prefill();

        thread::sleep(Duration::from_millis(5));
        profiler.step();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        let expected_total = last.prefill_ms + last.decode_ms;
        assert!(
            (last.total_ms - expected_total).abs() < 0.01,
            "total_ms {} should equal prefill_ms {} + decode_ms {}",
            last.total_ms,
            last.prefill_ms,
            last.decode_ms
        );
    });
}

#[test]
fn test_tokens_per_second() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_tps", "qwen3");
        profiler.end_prefill(); // reset loop_start

        // Generate 10 "tokens"
        for _ in 0..10 {
            profiler.step();
        }
        thread::sleep(Duration::from_millis(10));
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        assert_eq!(last.num_tokens, 10);
        assert!(
            last.tokens_per_second > 0.0,
            "tok/s should be positive: {}",
            last.tokens_per_second
        );
    });
}

#[test]
fn test_report_separates_total_generated_from_post_first_decode_tokens() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_first_token_convention", "qwen3_5");
        profiler.end_prefill();

        // One TTFT token plus three later committed tokens means the public
        // profile reports four generated tokens, while decode tok/s uses
        // exactly three tokens as its numerator.
        profiler.mark_first_token();
        for _ in 0..4 {
            profiler.step();
        }
        thread::sleep(Duration::from_millis(1));
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        assert_eq!(last.num_tokens, 4);
        let reconstructed_decode_tokens = last.tokens_per_second * (last.decode_ms / 1000.0);
        assert!(
            (reconstructed_decode_tokens - 3.0).abs() < 1e-9,
            "decode throughput numerator should exclude the first token, got {reconstructed_decode_tokens}"
        );
    });
}

#[test]
fn test_single_generated_token_has_zero_decode_throughput() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_single_token", "qwen3_5");
        profiler.end_prefill();
        profiler.mark_first_token();
        profiler.step();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        assert_eq!(last.num_tokens, 1);
        assert_eq!(last.tokens_per_second, 0.0);
    });
}

#[test]
fn test_single_generated_token_stderr_breakdown_is_finite() {
    let mut profiler = DecodeProfiler::new("test_single_stderr", "qwen3_5");
    profiler.enable_for_test();
    profiler.record_duration("forward", Duration::from_micros(250));
    profiler.step();

    // One generated token means zero post-first decode tokens. The stderr
    // phase and TOTAL denominators must remain finite instead of dividing
    // by zero.
    let report = profiler.format_stderr_report_for_test(0.0, 0.0, 0.0);
    let lower = report.to_ascii_lowercase();
    assert!(!lower.contains("inf"), "unexpected infinity: {report}");
    assert!(!lower.contains("nan"), "unexpected NaN: {report}");
    assert!(
        report.contains("0.0us/tok = 0.0 tok/s"),
        "TOTAL line should use finite zero rates: {report}"
    );
}

#[test]
fn test_mark_first_token_ttft() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_ttft", "qwen3_5");
        profiler.begin_prefill();
        thread::sleep(Duration::from_millis(5));
        profiler.end_prefill();

        // First token extracted after a small delay
        thread::sleep(Duration::from_millis(5));
        profiler.mark_first_token();

        profiler.step();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        // TTFT = prefill_ms + time from loop_start to mark_first_token
        assert!(
            last.time_to_first_token_ms >= 5.0,
            "ttft {} should be >= 5ms",
            last.time_to_first_token_ms
        );
    });
}

#[test]
fn test_mark_first_token_only_first_call() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_ttft_once", "qwen3_5");
        profiler.end_prefill();

        profiler.mark_first_token();
        let t1 = profiler.first_token_time_for_test();

        thread::sleep(Duration::from_millis(5));
        profiler.mark_first_token(); // should be no-op
        let t2 = profiler.first_token_time_for_test();

        // Both should be the same instant (second call was no-op)
        assert_eq!(t1, t2);
    });
}

#[test]
fn test_phase_tracking() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_phases", "qwen3");

        for _ in 0..5 {
            profiler.begin("forward");
            thread::sleep(Duration::from_micros(100));
            profiler.end();

            profiler.begin("sample");
            profiler.end();

            profiler.step();
        }

        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();

        assert_eq!(last.phases.len(), 2);

        let forward = last.phases.iter().find(|p| p.name == "forward").unwrap();
        assert_eq!(forward.count, 5);
        assert!(forward.total_ms > 0.0);
        assert!(forward.avg_us_per_token > 0.0);

        let sample = last.phases.iter().find(|p| p.name == "sample").unwrap();
        assert_eq!(sample.count, 5);
    });
}

#[test]
fn test_spans_carry_cycle_index_and_steady_clock() {
    let mut profiler = DecodeProfiler::new("test_spans", "qwen3_5");
    profiler.enable_for_test();
    assert!(profiler.spans().is_empty());

    let before = steady_now_s_for_test();
    for cycle in 1..=2u32 {
        profiler.begin_cycle("dspark_cycle");
        profiler.begin("dspark_verify");
        thread::sleep(Duration::from_micros(200));
        profiler.end();
        profiler.record_mtp_cycle(7, 3);
        profiler.end();
        let marks = profiler.cycle_marks();
        assert_eq!(
            marks.last(),
            Some(&CycleMark {
                cycle,
                depth: 7,
                keep: 4
            })
        );
    }
    let after = steady_now_s_for_test();

    let spans = profiler.spans();
    assert_eq!(
        spans.iter().map(|s| (s.phase, s.cycle)).collect::<Vec<_>>(),
        vec![
            ("dspark_verify", 1),
            ("dspark_cycle", 1),
            ("dspark_verify", 2),
            ("dspark_cycle", 2)
        ]
    );
    for s in spans {
        assert!(before <= s.start_s && s.start_s < s.end_s && s.end_s <= after);
    }
    // Inner span nests inside its cycle span.
    assert!(spans[1].start_s <= spans[0].start_s && spans[0].end_s <= spans[1].end_s);
    assert!(spans[0].end_s - spans[0].start_s >= 150e-6);

    let dump = profiler.format_span_dump_for_test();
    assert_eq!(dump.len(), 1 + 4 + 2);
    assert!(dump[0].starts_with(
        "[dspark-span] {\"kind\":\"turn\",\"label\":\"test_spans\",\"model\":\"qwen3_5\",\"cycles\":2,\"spans\":4}"
    ));
    assert!(dump[1].starts_with(
        "[dspark-span] {\"kind\":\"span\",\"phase\":\"dspark_verify\",\"cycle\":1,\"start\":"
    ));
    assert_eq!(
        dump[5],
        "[dspark-span] {\"kind\":\"cycle\",\"cycle\":1,\"depth\":7,\"keep\":4}\n"
    );
    assert!(dump.iter().all(|line| line.ends_with("}\n")));
}

#[test]
fn test_spans_not_recorded_while_disabled() {
    let mut profiler = DecodeProfiler::new("test_spans_off", "qwen3_5");
    if profiler.is_enabled() {
        return; // MLX_PROFILE_DECODE set in this environment
    }
    profiler.begin_cycle("dspark_cycle");
    profiler.begin("dspark_verify");
    profiler.end();
    profiler.record_mtp_cycle(7, 3);
    profiler.end();
    assert!(profiler.spans().is_empty());
    assert!(profiler.cycle_marks().is_empty());
    assert_eq!(profiler.cycle_index_for_test(), 0);
}

#[test]
fn test_phase_order_preserved() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_order", "qwen3_5");

        profiler.begin("eval_token");
        profiler.end();
        profiler.begin("extract");
        profiler.end();
        profiler.begin("forward");
        profiler.end();
        profiler.begin("sample");
        profiler.end();
        profiler.step();

        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();

        let phase_names: Vec<&str> = last.phases.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            phase_names,
            vec!["eval_token", "extract", "forward", "sample"]
        );
    });
}

#[test]
fn test_nested_phases() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_nested", "qwen3_5");

        // Open outer phase A, then nested phase B.
        profiler.begin("outer_a");
        profiler.begin("inner_b");
        thread::sleep(Duration::from_millis(5));
        profiler.end(); // closes inner_b (records >= 5ms)
        thread::sleep(Duration::from_millis(5));
        profiler.end(); // closes outer_a (records >= 10ms total)

        profiler.step();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();

        // Both phases must be present.
        let outer = last
            .phases
            .iter()
            .find(|p| p.name == "outer_a")
            .expect("outer_a phase should be recorded");
        let inner = last
            .phases
            .iter()
            .find(|p| p.name == "inner_b")
            .expect("inner_b phase should be recorded");

        // Outer's total time encompasses inner's, so outer >= inner.
        assert!(
            outer.total_ms >= inner.total_ms,
            "outer_a total_ms {} should be >= inner_b total_ms {}",
            outer.total_ms,
            inner.total_ms,
        );
        // Inner slept ~5ms; allow generous slack for CI timer jitter.
        assert!(
            inner.total_ms >= 2.0,
            "inner_b total_ms {} should be >= 2ms",
            inner.total_ms,
        );
        // Outer slept ~10ms total (5ms before inner closed + 5ms after).
        assert!(
            outer.total_ms >= 5.0,
            "outer_a total_ms {} should be >= 5ms",
            outer.total_ms,
        );

        // phase_order is first-seen: outer_a was begun first, so it must
        // appear before inner_b in the recorded order.
        let names: Vec<&str> = last.phases.iter().map(|p| p.name.as_str()).collect();
        let pos_outer = names
            .iter()
            .position(|&n| n == "outer_a")
            .expect("outer_a in order");
        let pos_inner = names
            .iter()
            .position(|&n| n == "inner_b")
            .expect("inner_b in order");
        assert!(
            pos_outer < pos_inner,
            "outer_a (pos {}) should appear before inner_b (pos {}) in first-seen order",
            pos_outer,
            pos_inner,
        );
    });
}

#[test]
fn test_record_duration() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_record_duration", "qwen3_5");

        profiler.record_duration("foo", Duration::from_micros(1234));
        // Must not touch the begin/end stack.
        assert!(profiler.phase_stack_is_empty_for_test());

        profiler.step();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();

        let foo = last
            .phases
            .iter()
            .find(|p| p.name == "foo")
            .expect("foo phase should be recorded");
        assert_eq!(foo.count, 1);
        // 1234us = 1.234ms; allow tiny float slack.
        assert!(
            (foo.total_ms - 1.234).abs() < 0.001,
            "foo total_ms {} should be 1.234",
            foo.total_ms,
        );
    });
}

#[test]
fn test_record_mtp_cycle() {
    // record_mtp_cycle is ungated — works on a disabled profiler.
    let mut profiler = DecodeProfiler::new("test_mtp", "qwen3_5");

    // No cycles yet → no summary.
    assert!(profiler.mtp_acceptance_summary().is_none());
    assert!(profiler.mtp_mean_depth().is_none());

    // depth=3 cycles with K = 3, 1, 2 → mean accepted = 6/3 = 2.0.
    profiler.record_mtp_cycle(3, 3);
    profiler.record_mtp_cycle(3, 1);
    profiler.record_mtp_cycle(3, 2);

    let (mean, per_pos, cycles) = profiler
        .mtp_acceptance_summary()
        .expect("summary after 3 cycles");
    assert_eq!(cycles, 3);
    assert!((mean - 2.0).abs() < 1e-9, "mean accepted {mean} != 2.0");
    assert!(
        (profiler.mtp_mean_depth().expect("mean depth") - 3.0).abs() < 1e-9,
        "mean depth should track attempted draft depth"
    );
    // Pos 0 accepted in all 3 cycles (K>=1): 3/3. Pos 1 when K>=2
    // (K=3,2): 2/3. Pos 2 when K>=3 (K=3 only): 1/3.
    assert_eq!(per_pos.len(), 3);
    assert!((per_pos[0] - 1.0).abs() < 1e-9);
    assert!((per_pos[1] - 2.0 / 3.0).abs() < 1e-9);
    assert!((per_pos[2] - 1.0 / 3.0).abs() < 1e-9);

    // fill_mtp_acceptance copies the summary onto PerformanceMetrics.
    // mlx-vlm-comparable: drafts-only mean (2.0) + 1.0 always-verified.
    assert!(
        (profiler
            .mtp_mean_accepted_tokens_total()
            .expect("total after 3 cycles")
            - 3.0)
            .abs()
            < 1e-9,
        "mlx-vlm-comparable total should be drafts-only + 1.0"
    );

    let mut m = profiling::PerformanceMetrics {
        ttft_ms: 0.0,
        prefill_tokens_per_second: 0.0,
        decode_tokens_per_second: 0.0,
        mtp_mean_accepted_tokens: None,
        mtp_mean_accepted_tokens_total: None,
        mtp_acceptance_by_position: None,
        mtp_cycles: None,
        mtp_mean_depth: None,
        profile_phases: None,
        itl_ms: None,
        ttft_parts_ms: None,
        decode_gap_causes: None,
        pool_grow: None,
        prefix_match_source: None,
    };
    profiler.fill_mtp_acceptance(&mut m);
    assert_eq!(m.mtp_cycles, Some(3));
    assert!((m.mtp_mean_depth.expect("mean depth") - 3.0).abs() < 1e-9);
    assert!((m.mtp_mean_accepted_tokens.expect("mean") - 2.0).abs() < 1e-9);
    assert!(
        (m.mtp_mean_accepted_tokens_total.expect("total") - 3.0).abs() < 1e-9,
        "PerformanceMetrics total == drafts-only + 1.0"
    );
    assert_eq!(
        m.mtp_acceptance_by_position
            .as_ref()
            .expect("per_pos")
            .len(),
        3
    );
}

#[test]
fn test_fill_mtp_acceptance_copies_phase_profiles_when_enabled() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_perf_phases", "qwen3_5");
        profiler.begin("forward");
        thread::sleep(Duration::from_micros(100));
        profiler.end();
        profiler.record_mtp_cycle(2, 1);
        profiler.step();

        let mut m = profiling::PerformanceMetrics {
            ttft_ms: 0.0,
            prefill_tokens_per_second: 0.0,
            decode_tokens_per_second: 0.0,
            mtp_mean_accepted_tokens: None,
            mtp_mean_accepted_tokens_total: None,
            mtp_acceptance_by_position: None,
            mtp_cycles: None,
            mtp_mean_depth: None,
            profile_phases: None,
            itl_ms: None,
            ttft_parts_ms: None,
            decode_gap_causes: None,
            pool_grow: None,
            prefix_match_source: None,
        };
        profiler.fill_mtp_acceptance(&mut m);

        assert_eq!(m.mtp_cycles, Some(1));
        assert_eq!(m.mtp_mean_depth, Some(2.0));
        let phases = m.profile_phases.expect("phase profiles");
        assert_eq!(phases.len(), 1);
        assert_eq!(phases[0].name, "forward");
        assert_eq!(phases[0].count, 1);
    });
}

#[test]
fn test_record_mtp_cycle_clamps_overaccept() {
    let mut profiler = DecodeProfiler::new("test_mtp_clamp", "qwen3_5");
    // accepted_drafts > depth is clamped to depth.
    profiler.record_mtp_cycle(2, 5);
    let (mean, per_pos, cycles) = profiler.mtp_acceptance_summary().expect("summary");
    assert_eq!(cycles, 1);
    assert!((mean - 2.0).abs() < 1e-9);
    assert_eq!(per_pos, vec![1.0, 1.0]);
}

/// The mlx-vlm-comparable total is exactly the drafts-only mean + 1.0
/// for any non-zero-cycle state, and `None` when no cycle ran.
#[test]
fn test_mtp_mean_accepted_tokens_total_is_drafts_plus_one() {
    let mut profiler = DecodeProfiler::new("test_mtp_total", "qwen3_5");
    // No cycle recorded yet → total is None (matches drafts-only None).
    assert!(profiler.mtp_mean_accepted_tokens_total().is_none());
    assert!(profiler.mtp_acceptance_summary().is_none());

    // Mixed depths/accepts: drafts-only mean = (2 + 0 + 1) / 3 = 1.0.
    profiler.record_mtp_cycle(2, 2);
    profiler.record_mtp_cycle(1, 0);
    profiler.record_mtp_cycle(2, 1);

    let (drafts_only, _per_pos, cycles) = profiler.mtp_acceptance_summary().expect("summary");
    assert_eq!(cycles, 3);
    assert!((drafts_only - 1.0).abs() < 1e-9);

    let total = profiler
        .mtp_mean_accepted_tokens_total()
        .expect("total after cycles");
    // mlx-vlm: (accepted_drafts + rounds) / rounds == drafts_only + 1.0.
    assert!(
        (total - (drafts_only + 1.0)).abs() < 1e-9,
        "total {total} != drafts_only {drafts_only} + 1.0"
    );
    assert!((total - 2.0).abs() < 1e-9);
}

#[test]
fn test_memory_snapshots() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_memory", "qwen3_5");
        profiler.snapshot_memory_before();
        profiler.step();
        profiler.snapshot_memory_after();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        assert!(last.memory_before.is_some());
        assert!(last.memory_after.is_some());

        let before = last.memory_before.as_ref().unwrap();
        assert!(before.active_bytes >= 0.0);
        assert!(before.peak_bytes >= 0.0);
        assert!(before.cache_bytes >= 0.0);
    });
}

#[test]
fn test_report_does_nothing_when_disabled() {
    // When disabled, report() should not push to the store
    profiling::PROFILING_ENABLED.store(false, Ordering::Relaxed);
    let initial_count = profiling::PROFILING_STORE.lock().unwrap().len();

    let mut profiler = DecodeProfiler::new("test_disabled", "qwen3");
    profiler.step();
    profiler.report();

    let new_count = profiling::PROFILING_STORE.lock().unwrap().len();
    assert_eq!(
        new_count, initial_count,
        "store should not grow when disabled"
    );
}

#[test]
fn test_report_does_nothing_with_zero_tokens() {
    with_profiling(|| {
        let initial_count = profiling::PROFILING_STORE.lock().unwrap().len();

        let profiler = DecodeProfiler::new("test_zero", "qwen3");
        // No step() calls — num_tokens == 0
        profiler.report();

        let new_count = profiling::PROFILING_STORE.lock().unwrap().len();
        assert_eq!(
            new_count, initial_count,
            "store should not grow with zero tokens"
        );
    });
}

#[test]
fn test_disabled_methods_are_noops() {
    profiling::PROFILING_ENABLED.store(false, Ordering::Relaxed);

    let mut profiler = DecodeProfiler::new("test_noop", "qwen3");
    // All of these should be no-ops and not panic
    profiler.set_prompt_tokens(100);
    profiler.begin_prefill();
    profiler.end_prefill();
    profiler.snapshot_memory_before();
    profiler.snapshot_memory_after();
    profiler.mark_first_token();
    profiler.begin("forward");
    profiler.end();
    profiler.step();
    profiler.report();

    // prompt_tokens should remain 0 (was gated by enabled check)
    assert_eq!(profiler.prompt_tokens_for_test(), 0);
}

#[test]
fn test_multiple_reports_push_multiple_profiles() {
    with_profiling(|| {
        let initial_count = profiling::PROFILING_STORE.lock().unwrap().len();

        // First generation
        let mut profiler1 = DecodeProfiler::new("gen1", "qwen3_5");
        profiler1.set_prompt_tokens(10);
        for _ in 0..5 {
            profiler1.step();
        }
        profiler1.report();

        // Second generation
        let mut profiler2 = DecodeProfiler::new("gen2", "qwen3_5");
        profiler2.set_prompt_tokens(20);
        for _ in 0..10 {
            profiler2.step();
        }
        profiler2.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        assert_eq!(store.len(), initial_count + 2);

        let p1 = &store[initial_count];
        let p2 = &store[initial_count + 1];
        assert_eq!(p1.label, "gen1");
        assert_eq!(p1.num_tokens, 5);
        assert_eq!(p1.prompt_tokens, 10);
        assert_eq!(p2.label, "gen2");
        assert_eq!(p2.num_tokens, 10);
        assert_eq!(p2.prompt_tokens, 20);
    });
}

#[test]
fn test_multi_slice_prefill_accumulates_prefill_ms_and_ttft_from_first_slice() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_multi_slice_prefill", "qwen3_5");

        // Slice 1 (~15ms)
        profiler.begin_prefill();
        thread::sleep(Duration::from_millis(15));
        profiler.end_prefill();
        let after_slice1 = profiler.prefill_ms_for_test();
        assert!(
            after_slice1 >= 10.0,
            "slice 1 prefill_ms {after_slice1} should be >= 10ms"
        );

        // Inter-slice gap (~15ms, e.g. scheduler interleaving / sync)
        thread::sleep(Duration::from_millis(15));

        // Slice 2 (~15ms)
        profiler.begin_prefill();
        thread::sleep(Duration::from_millis(15));
        profiler.end_prefill();
        let after_slice2 = profiler.prefill_ms_for_test();
        assert!(
            after_slice2 >= after_slice1 + 10.0,
            "slice 2 must accumulate onto slice 1: after_slice1={after_slice1}, after_slice2={after_slice2}"
        );

        // Short tail slice (~2ms) must accumulate, never overwrite earlier slices
        profiler.begin_prefill();
        thread::sleep(Duration::from_millis(2));
        profiler.end_prefill();
        assert!(
            profiler.prefill_ms_for_test() >= after_slice2,
            "short final slice must not overwrite prior prefill_ms: {} < {}",
            profiler.prefill_ms_for_test(),
            after_slice2
        );

        // Delay before first emitted token (~5ms), then decode
        thread::sleep(Duration::from_millis(5));
        profiler.mark_first_token();
        profiler.step();
        thread::sleep(Duration::from_millis(5));
        profiler.step();
        profiler.report();

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        assert!(
            last.prefill_ms >= 25.0,
            "accumulated prefill_ms {} should reflect all slices (>= 25ms)",
            last.prefill_ms
        );
        assert!(
            last.time_to_first_token_ms >= last.prefill_ms + 10.0,
            "ttft_ms {} must measure from first slice start (including inter-slice gap) >= prefill_ms {} + 10ms",
            last.time_to_first_token_ms,
            last.prefill_ms
        );
        let expected_total = last.time_to_first_token_ms + last.decode_ms;
        assert!(
            (last.total_ms - expected_total).abs() < 0.01,
            "total_ms {} should equal ttft_ms {} + decode_ms {}",
            last.total_ms,
            last.time_to_first_token_ms,
            last.decode_ms
        );
    });
}

#[test]
fn test_post_first_token_replay_prefill_does_not_overwrite_prefill_or_ttft() {
    with_profiling(|| {
        let mut profiler = DecodeProfiler::new("test_replay_prefill", "qwen3_5");

        profiler.begin_prefill();
        thread::sleep(Duration::from_millis(10));
        profiler.end_prefill();
        profiler.mark_first_token();
        profiler.step();

        let initial_prefill_ms = profiler.prefill_ms_for_test();
        let initial_first_prefill = profiler.first_prefill_start_for_test();
        let initial_loop_start = profiler.loop_start_for_test();

        // Preemption replay after first token is already emitted: time belongs
        // to decode_ms, not initial prefill_ms / ttft_ms.
        profiler.begin_prefill();
        thread::sleep(Duration::from_millis(15));
        profiler.end_prefill();
        profiler.step();
        profiler.report();

        assert_eq!(profiler.prefill_ms_for_test(), initial_prefill_ms);
        assert_eq!(
            profiler.first_prefill_start_for_test(),
            initial_first_prefill
        );
        assert_eq!(profiler.loop_start_for_test(), initial_loop_start);

        let store = profiling::PROFILING_STORE.lock().unwrap();
        let last = store.last().unwrap();
        assert_eq!(last.prefill_ms, initial_prefill_ms);
        assert!(
            last.time_to_first_token_ms >= last.prefill_ms,
            "ttft_ms {} must stay >= prefill_ms {}",
            last.time_to_first_token_ms,
            last.prefill_ms
        );
        assert!(
            last.decode_ms >= 10.0,
            "post-first-token replay should remain accounted in decode_ms, got {}",
            last.decode_ms
        );
    });
}

fn empty_perf_metrics() -> profiling::PerformanceMetrics {
    profiling::PerformanceMetrics {
        ttft_ms: 10.0,
        prefill_tokens_per_second: 1000.0,
        decode_tokens_per_second: 50.0,
        mtp_mean_accepted_tokens: None,
        mtp_mean_accepted_tokens_total: None,
        mtp_acceptance_by_position: None,
        mtp_cycles: None,
        mtp_mean_depth: None,
        profile_phases: None,
        itl_ms: None,
        ttft_parts_ms: None,
        decode_gap_causes: None,
        pool_grow: None,
        prefix_match_source: None,
    }
}

#[test]
fn test_new_for_turn_itl_only_keeps_phase_profiling_off_and_records_offset_ms() {
    profiling::PROFILING_ENABLED.store(false, Ordering::Relaxed);
    let mut profiler = DecodeProfiler::new_for_turn("test_itl_only", "qwen4_exp", false, true);
    if std::env::var("MLX_PROFILE_DECODE").is_err()
        && !tracing::enabled!(target: "mlx_core::inference", tracing::Level::INFO)
    {
        assert!(
            !profiler.is_enabled(),
            "ITL-only turn must keep phase profiling disabled"
        );
    }

    // Phase timing calls stay no-ops while ITL records accurately.
    profiler.begin("forward");
    profiler.end();
    profiler.record_duration("sample", Duration::from_micros(500));

    // Order A: step() before mark_first_token() (decode.rs / hybrid_scheduler.rs)
    profiler.step();
    profiler.mark_first_token();
    profiler.step();
    profiler.step();
    assert_eq!(
        profiler.itl_stats().expect("live itl_stats").samples,
        2,
        "3 emitted tokens must yield 2 ITL intervals"
    );

    // Deterministic synthetic stalls for exact offset_ms verification:
    // interval 1: 100ms -> cumulative 100ms
    // interval 2: 600ms (stall) -> cumulative 700ms
    // interval 3: 50ms  -> cumulative 750ms
    // interval 4: 900ms (stall) -> cumulative 1650ms
    let mut synth = DecodeProfiler::new_for_turn("test_itl_synth", "qwen4_exp", false, true);
    synth.step();
    synth.push_itl_us_for_test(100_000);
    synth.push_itl_us_for_test(600_000);
    synth.push_itl_us_for_test(50_000);
    synth.push_itl_us_for_test(900_000);

    let mut metrics = empty_perf_metrics();
    synth.fill_request_perf_metrics(&mut metrics);
    assert!(
        metrics.profile_phases.is_none(),
        "ITL-only turn must not populate profile_phases"
    );
    let itl = metrics.itl_ms.expect("itl_ms must be populated");
    assert_eq!(itl.samples, 4);
    assert_eq!(itl.stalls_over_500ms, 2);
    let stalls = itl.top_stalls.expect("top_stalls");
    assert_eq!(stalls.len(), 2);
    // Sorted descending by ms: 900ms (idx 4, offset 1650ms), then 600ms (idx 2, offset 700ms).
    assert_eq!(stalls[0].token_index, 4);
    assert!((stalls[0].ms - 900.0).abs() < 1e-6);
    assert!(
        (stalls[0].offset_ms.expect("offset_ms") - 1650.0).abs() < 1e-6,
        "got {:?}",
        stalls[0].offset_ms
    );
    assert_eq!(stalls[1].token_index, 2);
    assert!((stalls[1].ms - 600.0).abs() < 1e-6);
    assert!(
        (stalls[1].offset_ms.expect("offset_ms") - 700.0).abs() < 1e-6,
        "got {:?}",
        stalls[1].offset_ms
    );

    // Order B: mark_first_token() before step() (mtp_turn.rs / dspark_turn.rs)
    let mut order_b = DecodeProfiler::new_for_turn("test_itl_order_b", "qwen4_exp", false, true);
    order_b.mark_first_token();
    order_b.step();
    order_b.step();
    order_b.step();
    assert_eq!(
        order_b.itl_stats().expect("order B itl_stats").samples,
        2,
        "3 tokens must yield 2 ITL intervals in order B"
    );
}

#[test]
fn test_new_for_turn_with_phases_populates_both_phases_and_itl_offset_ms() {
    let mut profiler = DecodeProfiler::new_for_turn("test_both", "qwen4_exp", true, true);
    assert!(profiler.is_enabled());
    profiler.record_duration("forward", Duration::from_micros(2500));
    profiler.record_duration("sample", Duration::from_micros(300));
    profiler.step();
    profiler.push_itl_us_for_test(200_000);
    profiler.push_itl_us_for_test(750_000);

    let mut metrics = empty_perf_metrics();
    profiler.fill_request_perf_metrics(&mut metrics);
    let phases = metrics
        .profile_phases
        .expect("profile_phases populated when profile_phases=true");
    assert_eq!(phases.len(), 2);
    assert_eq!(phases[0].name, "forward");
    assert_eq!(phases[1].name, "sample");

    let itl = metrics.itl_ms.expect("itl_ms populated");
    assert_eq!(itl.samples, 2);
    assert_eq!(itl.stalls_over_500ms, 1);
    let stalls = itl.top_stalls.expect("top_stalls");
    assert_eq!(stalls.len(), 1);
    assert_eq!(stalls[0].token_index, 2);
    assert!((stalls[0].ms - 750.0).abs() < 1e-6);
    assert!((stalls[0].offset_ms.expect("offset_ms") - 950.0).abs() < 1e-6);
}

#[test]
fn test_stall_offset_ms_anchors_to_progress_first_token_without_inflating_itl() {
    let mut profiler = DecodeProfiler::new_for_turn("test_stall_origin", "qwen4_exp", false, true);

    // Stamp stall origin at prefill completion (`progress.first_token()`).
    profiler.note_progress_first_token();
    // Simulate an intervening decode forward before the first token commits.
    thread::sleep(Duration::from_millis(120));

    // Commit token #1 (`step()` + `mark_first_token()` as in hybrid_scheduler / decode).
    profiler.step();
    profiler.mark_first_token();
    assert_eq!(
        profiler.stall_records_capacity_for_test(),
        0,
        "stall_records must stay zero-allocated before any >500ms stall"
    );

    // Simulate a >500ms stall before token #2 commits.
    thread::sleep(Duration::from_millis(530));
    profiler.step();

    let itl = profiler.itl_stats().expect("itl_stats after 2 tokens");
    assert_eq!(itl.samples, 1);
    assert_eq!(itl.stalls_over_500ms, 1);
    let stalls = itl.top_stalls.expect("top_stalls populated");
    assert_eq!(stalls.len(), 1);
    assert_eq!(stalls[0].token_index, 1);

    let offset_ms = stalls[0].offset_ms.expect("offset_ms populated");
    // ITL measures only the committed inter-token latency (~530ms), NOT the
    // 120ms pre-commit delay, whereas offset_ms is anchored to
    // note_progress_first_token() (~650ms) so firstTokenTs + offsetMs lands on
    // the exact wall-clock stall timestamp.
    assert!(
        itl.max > 500.0,
        "committed inter-token latency should exceed 500ms stall threshold, got {}",
        itl.max
    );
    assert!(
        (stalls[0].ms - itl.max).abs() < 1e-6,
        "single-sample stall ms {} should equal itl.max {}",
        stalls[0].ms,
        itl.max
    );
    let pre_commit_delta = offset_ms - itl.max;
    assert!(
        pre_commit_delta >= 80.0,
        "offset_ms ({offset_ms:.1}ms) must include the ~120ms pre-commit delay above itl.max ({:.1}ms); delta={pre_commit_delta:.1}ms",
        itl.max
    );
    assert!(
        itl.max < offset_ms - 80.0,
        "itl.max ({:.1}ms) must not be inflated by the pre-commit delay (offset_ms={offset_ms:.1}ms)",
        itl.max
    );
}
