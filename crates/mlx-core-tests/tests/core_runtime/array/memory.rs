use mlx_core::array::memory::{
    CUDA_IDLE_CACHE_TARGET_BYTES, FreeReleasedSources, PAGED_PREFILL_CHUNK_SIZE_DEFAULT,
    PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT, SoftTrimPhase, TEST_CLEAR_CACHE_CALLS,
    TEST_SOFT_TRIM_CALLS, TEST_TRIM_CACHE_CALLS, compute_win_wddm_mempool_release_threshold,
    cuda_idle_cache_target_bytes, cuda_memory_pressure_is_tight, cuda_soft_trim_effective_cap,
    materialize_weights, maybe_clear_cache_for_paged_step, metal_soft_trim_target,
    paged_decode_cache_clear_interval, parse_chunk_size, parse_privacy_filter_cache_clear_interval,
    should_clear_for_privacy_filter_call, soft_trim_bounds, soft_trim_bounds_for_cuda,
    soft_trim_bounds_for_metal_cap, soft_trim_cache, trim_cache, trim_cache_if_above,
    trim_cuda_cache_on_idle, trim_cuda_cache_on_reset, trim_metal_cache_on_idle,
};
use mlx_core::array::{DType, MxArray};
use mlx_core::engine::governor::host::Pressure;

/// The empty pass still mints a witness — nothing was read off disk, so its
/// counts must be zero. `cold_tier::build_model_fingerprint` keys its
/// fail-safe on exactly this value: without it, an
/// `materialize_weights(&[])?` placed above a cold-tier attach would satisfy
/// the compile-time ordering gate while materializing nothing.
#[test]
fn empty_materialize_yields_a_zero_witness() {
    let witness = materialize_weights(&[]).expect("empty materialize cannot fail");
    assert_eq!(
        (witness.arrays(), witness.bytes()),
        (0, 0),
        "an empty pass read no shard bytes, so its witness must not claim coverage"
    );
}

#[test]
fn materialize_frees_sources_only_under_the_guard() {
    let clears = |guard: bool| {
        let _free = guard.then(|| FreeReleasedSources::enable(true));
        let a = MxArray::zeros(&[8], Some(DType::Float32)).unwrap();
        let lazy = a.add(&a).unwrap();
        let before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
        materialize_weights(&[&lazy]).unwrap();
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get) - before
    };
    assert_eq!(clears(false), 0, "lazy-map materialize cleared the cache");
    assert_eq!(clears(true), 1, "preload materialize kept the cache");
    assert_eq!(clears(false), 0, "guard leaked past its scope");
}

/// The witness has to describe the pass truthfully: a witness that
/// under-reports (or reports zero for a real pass) would make the
/// fingerprint's fail-safe fire on a healthy load, and one that over-reports
/// would let the empty pass through.
#[test]
fn witness_counts_every_array_and_byte() {
    let arrays = [
        MxArray::zeros(&[8], Some(DType::Float32)).expect("zeros f32[8]"),
        MxArray::zeros(&[4, 4], Some(DType::BFloat16)).expect("zeros bf16[4,4]"),
        MxArray::zeros(&[3], Some(DType::Float32)).expect("zeros f32[3]"),
    ];
    let expected_bytes: u64 = arrays.iter().map(|a| a.nbytes() as u64).sum();
    assert!(expected_bytes > 0, "fixture must hold real bytes");

    let refs: Vec<&MxArray> = arrays.iter().collect();
    let witness = materialize_weights(&refs).expect("materialize of tiny arrays");

    assert_eq!(
        witness.arrays(),
        arrays.len(),
        "witness must count every array"
    );
    assert_eq!(
        witness.bytes(),
        expected_bytes,
        "witness must count every materialized byte"
    );
}

/// The VLM loaders materialize twice (text, then vision) and hand ONE
/// witness to `build_model_fingerprint`. Shadowing the first with the
/// second would leave that function's zero-coverage fail-safe describing
/// only the vision tensors on a vision-bearing checkpoint.
///
/// Catches, verified by mutation: replacing `weights_resident.and(..)` with
/// the bare vision witness at either loader — the combined counts below
/// then read as the second pass alone.
#[test]
fn combining_two_passes_counts_both() {
    let text = [MxArray::zeros(&[8], Some(DType::Float32)).expect("zeros f32[8]")];
    let vision = [MxArray::zeros(&[4, 4], Some(DType::BFloat16)).expect("zeros bf16[4,4]")];
    let text_refs: Vec<&MxArray> = text.iter().collect();
    let vision_refs: Vec<&MxArray> = vision.iter().collect();

    let text_witness = materialize_weights(&text_refs).expect("text pass");
    let vision_witness = materialize_weights(&vision_refs).expect("vision pass");
    let text_bytes = text_witness.bytes();
    let vision_bytes = vision_witness.bytes();
    assert!(text_bytes > 0 && vision_bytes > 0, "both passes read bytes");

    let combined = text_witness.and(vision_witness);
    assert_eq!(
        combined.arrays(),
        2,
        "combined witness must count both passes"
    );
    assert_eq!(
        combined.bytes(),
        text_bytes + vision_bytes,
        "combined witness must count both passes' bytes"
    );

    // An empty second pass must not erase the first pass's coverage — that
    // is what makes the fail-safe survive a text-only checkpoint.
    let text_only = materialize_weights(&text_refs)
        .expect("text pass")
        .and(materialize_weights(&[]).expect("empty pass"));
    assert_eq!(text_only.bytes(), text_bytes);
}

#[test]
fn parse_chunk_size_returns_default_when_env_unset() {
    assert_eq!(parse_chunk_size(None), PAGED_PREFILL_CHUNK_SIZE_DEFAULT);
}

#[test]
fn parse_chunk_size_returns_default_when_empty_string() {
    assert_eq!(
        parse_chunk_size(Some("".to_string())),
        PAGED_PREFILL_CHUNK_SIZE_DEFAULT
    );
}

#[test]
fn parse_chunk_size_returns_default_when_non_integer() {
    assert_eq!(
        parse_chunk_size(Some("abc".to_string())),
        PAGED_PREFILL_CHUNK_SIZE_DEFAULT
    );
}

#[test]
fn parse_chunk_size_returns_default_when_negative() {
    assert_eq!(
        parse_chunk_size(Some("-1".to_string())),
        PAGED_PREFILL_CHUNK_SIZE_DEFAULT
    );
    assert_eq!(
        parse_chunk_size(Some("-1024".to_string())),
        PAGED_PREFILL_CHUNK_SIZE_DEFAULT
    );
}

#[test]
fn parse_chunk_size_zero_is_zero() {
    assert_eq!(parse_chunk_size(Some("0".to_string())), 0);
}

#[test]
fn parse_chunk_size_positive_returns_value() {
    assert_eq!(parse_chunk_size(Some("1024".to_string())), 1024);
    assert_eq!(parse_chunk_size(Some("256".to_string())), 256);
}

#[test]
fn parse_chunk_size_trims_whitespace() {
    assert_eq!(parse_chunk_size(Some("  512  ".to_string())), 512);
}

#[test]
fn parse_privacy_filter_cache_clear_interval_returns_default_when_env_unset() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(None),
        PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT
    );
}

#[test]
fn parse_privacy_filter_cache_clear_interval_returns_default_when_empty_string() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("".to_string())),
        PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT
    );
}

#[test]
fn parse_privacy_filter_cache_clear_interval_returns_default_when_non_integer() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("abc".to_string())),
        PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT
    );
}

#[test]
fn parse_privacy_filter_cache_clear_interval_returns_default_when_zero_or_negative() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("0".to_string())),
        PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT
    );
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("-8".to_string())),
        PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT
    );
}

#[test]
fn parse_privacy_filter_cache_clear_interval_positive_returns_value() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("32".to_string())),
        32
    );
}

#[test]
fn parse_privacy_filter_cache_clear_interval_trims_whitespace() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("  16  ".to_string())),
        16
    );
}

#[test]
fn should_clear_for_privacy_filter_call_fires_on_multiples_of_interval() {
    let interval = 8;
    for call in 1..8 {
        assert!(
            !should_clear_for_privacy_filter_call(call, interval),
            "call {call} should not clear at interval {interval}"
        );
    }
    assert!(should_clear_for_privacy_filter_call(8, interval));
    for call in 9..16 {
        assert!(
            !should_clear_for_privacy_filter_call(call, interval),
            "call {call} should not clear at interval {interval}"
        );
    }
    assert!(should_clear_for_privacy_filter_call(16, interval));
}

#[test]
fn should_clear_for_privacy_filter_call_never_fires_for_nonpositive_interval() {
    for call in 1..20 {
        assert!(!should_clear_for_privacy_filter_call(call, 0));
        assert!(!should_clear_for_privacy_filter_call(call, -1));
    }
}

#[test]
fn soft_trim_bounds_for_metal_cap_enforces_2x_hysteresis_and_ceilings() {
    const MIB: u64 = 1u64 << 20;
    const GIB: u64 = 1u64 << 30;

    // Zero cap drains immediately in both phases.
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Decode, 0),
        (0, 0)
    );
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Prefill, 0),
        (0, 0)
    );

    // Tiny odd cap never violates target <= high_water.
    for cap in [1, 2, 3, 7, 15] {
        for phase in [SoftTrimPhase::Decode, SoftTrimPhase::Prefill] {
            let (hi, lo) = soft_trim_bounds_for_metal_cap(phase, cap);
            assert!(lo <= hi, "phase={phase:?} cap={cap}: lo={lo} > hi={hi}");
        }
    }

    // Small decode-scoped cap (128 MiB): half / quarter.
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Decode, 128 * MIB),
        (64 * MIB, 32 * MIB)
    );
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Prefill, 128 * MIB),
        (64 * MIB, 32 * MIB)
    );

    // 1 GiB tight-fit cap.
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Decode, GIB),
        (512 * MIB, 256 * MIB)
    );
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Prefill, GIB),
        (512 * MIB, 256 * MIB)
    );

    // 2 GiB cap: Decode hits its (1 GiB, 512 MiB) ceiling.
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Decode, 2 * GIB),
        (GIB, 512 * MIB)
    );
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Prefill, 2 * GIB),
        (GIB, 512 * MIB)
    );

    // 4 GiB steady-state cap: Decode stays at (1 GiB, 512 MiB), Prefill reaches (2 GiB, 1 GiB).
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Decode, 4 * GIB),
        (GIB, 512 * MIB)
    );
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Prefill, 4 * GIB),
        (2 * GIB, GIB)
    );

    // 6 GiB (< 8 GiB): Prefill still caps at 2 GiB high-water.
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Prefill, 6 * GIB),
        (2 * GIB, GIB)
    );

    // >= 8 GiB explicit cap: Prefill lifts to (4 GiB, 2 GiB), Decode stays at (1 GiB, 512 MiB).
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Decode, 8 * GIB),
        (GIB, 512 * MIB)
    );
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Prefill, 8 * GIB),
        (4 * GIB, 2 * GIB)
    );
    assert_eq!(
        soft_trim_bounds_for_metal_cap(SoftTrimPhase::Prefill, 64 * GIB),
        (4 * GIB, 2 * GIB)
    );
}

#[test]
fn trim_cache_and_trim_cache_if_above_exercise_fast_path_and_eviction() {
    // Seed MLX's caching allocator with materialized buffers that drop into the freelist.
    {
        let a = MxArray::zeros(&[1024 * 1024], Some(DType::Float32)).expect("4 MiB zeros");
        let b = a.add(&a).expect("4 MiB add");
        b.eval();
    }

    // Fast path: high_water == u64::MAX is always >= process cache, so it must
    // return 0 without calling `trim_cache` regardless of concurrent test activity.
    let trims_before = TEST_TRIM_CACHE_CALLS.with(std::cell::Cell::get);
    let freed_noop = trim_cache_if_above(u64::MAX, 0);
    assert_eq!(freed_noop, 0);
    assert_eq!(
        TEST_TRIM_CACHE_CALLS.with(std::cell::Cell::get),
        trims_before,
        "trim_cache_if_above below high-water must not invoke trim_cache"
    );

    // Direct `trim_cache(0)` always invokes FFI and increments the thread-local
    // counter without calling nuclear `clear_cache`.
    let clears_before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
    let _freed = trim_cache(0);
    assert_eq!(
        TEST_TRIM_CACHE_CALLS.with(std::cell::Cell::get),
        trims_before + 1
    );
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before
    );

    // `trim_cache_if_above(0, 0)` only invokes `trim_cache` when cached bytes > 0,
    // and never calls nuclear `clear_cache`. (Use a race-tolerant assertion in
    // case a parallel test drained the process-wide cache between eval and trim.)
    {
        let a = MxArray::zeros(&[1024 * 1024], Some(DType::Float32)).expect("4 MiB zeros");
        let b = a.add(&a).expect("4 MiB add");
        b.eval();
    }
    let trims_before_above = TEST_TRIM_CACHE_CALLS.with(std::cell::Cell::get);
    let freed_above = trim_cache_if_above(0, 0);
    let trims_after_above = TEST_TRIM_CACHE_CALLS.with(std::cell::Cell::get);
    if freed_above > 0 {
        assert_eq!(trims_after_above, trims_before_above + 1);
    } else {
        assert!(trims_after_above <= trims_before_above + 1);
    }
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before
    );

    // `soft_trim_cache` records its check counter without calling nuclear `clear_cache`.
    let checks_before = TEST_SOFT_TRIM_CALLS.with(std::cell::Cell::get);
    let _ = soft_trim_cache(SoftTrimPhase::Decode);
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before
    );
    assert_eq!(
        TEST_SOFT_TRIM_CALLS.with(std::cell::Cell::get),
        checks_before + 1
    );
}

#[test]
fn soft_trim_bounds_and_soft_trim_cache_enforce_2x_hysteresis() {
    const MIB: u64 = 1u64 << 20;
    const GIB: u64 = 1u64 << 30;

    assert_eq!(
        soft_trim_bounds_for_cuda(SoftTrimPhase::Prefill, 0, None),
        (0, 0)
    );
    assert_eq!(
        soft_trim_bounds_for_cuda(SoftTrimPhase::Decode, 8 * GIB, Some(0)),
        (0, 0)
    );
    for threshold in [1, 2, 3, 7, 15, GIB, 2 * GIB, 4 * GIB, 8 * GIB] {
        let (hi, lo) = soft_trim_bounds_for_cuda(SoftTrimPhase::Prefill, threshold, None);
        assert_eq!(hi, threshold);
        assert_eq!(lo, threshold / 2);
        assert!(lo <= hi);
    }
    // Windows WDDM default 8 GiB ceiling keeps both Prefill (4G -> 2G) and
    // Decode (2G -> 1G) strictly below the 8 GiB allocator ceiling even when
    // device-derived threshold is 10.67 GiB.
    assert_eq!(
        soft_trim_bounds_for_cuda(SoftTrimPhase::Prefill, 10 * GIB, Some(8 * GIB)),
        (4 * GIB, 2 * GIB)
    );
    assert_eq!(
        soft_trim_bounds_for_cuda(SoftTrimPhase::Decode, 10 * GIB, Some(8 * GIB)),
        (2 * GIB, GIB)
    );
    // Tighter coordinator ceilings (e.g. 2 GiB or 1 GiB) clamp high-water to
    // cap / 2 so trimming remains reachable below the allocator ceiling.
    assert_eq!(
        soft_trim_bounds_for_cuda(SoftTrimPhase::Prefill, 10 * GIB, Some(2 * GIB)),
        (GIB, 512 * MIB)
    );
    assert_eq!(
        soft_trim_bounds_for_cuda(SoftTrimPhase::Decode, 10 * GIB, Some(GIB)),
        (512 * MIB, 256 * MIB)
    );
    // Uncapped / large-cap Linux unified-memory Spark preserves full Prefill threshold
    // while keeping Decode bounded at 2 GiB -> 1 GiB.
    assert_eq!(
        soft_trim_bounds_for_cuda(SoftTrimPhase::Prefill, 10 * GIB, Some(128 * GIB)),
        (10 * GIB, 5 * GIB)
    );
    assert_eq!(
        soft_trim_bounds_for_cuda(SoftTrimPhase::Decode, 10 * GIB, Some(128 * GIB)),
        (2 * GIB, GIB)
    );

    // Windows WDDM clamps even large coordinator active_cap_bytes (e.g. 102 GiB on
    // 128 GiB Spark N1X) to the 8 GiB WDDM pool ceiling so Prefill trims 4 GiB -> 2 GiB
    // instead of climbing past 8 GiB into WDDM thrash; tighter coordinator caps stay intact.
    assert_eq!(
        cuda_soft_trim_effective_cap(Some(102 * GIB), 128 * GIB, true),
        Some(8 * GIB)
    );
    assert_eq!(
        soft_trim_bounds_for_cuda(
            SoftTrimPhase::Prefill,
            8 * GIB,
            cuda_soft_trim_effective_cap(Some(102 * GIB), 128 * GIB, true)
        ),
        (4 * GIB, 2 * GIB)
    );
    assert_eq!(
        cuda_soft_trim_effective_cap(Some(2 * GIB), 128 * GIB, true),
        Some(2 * GIB)
    );
    assert_eq!(
        cuda_soft_trim_effective_cap(Some(102 * GIB), 128 * GIB, false),
        Some(102 * GIB)
    );

    for phase in [SoftTrimPhase::Decode, SoftTrimPhase::Prefill] {
        let (hi, lo) = soft_trim_bounds(phase);
        assert!(lo <= hi, "phase={phase:?}: lo={lo} > hi={hi}");
        assert_eq!(lo, hi / 2, "phase={phase:?}: expected 2x hysteresis");
        if mlx_core::accelerator::cuda_ops_available() {
            assert!(
                hi >= 512 * MIB,
                "CUDA high-water must stay positive under default caps, got {hi}"
            );
            #[cfg(target_os = "windows")]
            assert!(
                hi < 8 * GIB,
                "Windows CUDA high-water ({hi}) must stay strictly below 8 GiB WDDM ceiling"
            );
        }
    }

    // `soft_trim_cache` increments the soft-trim check counter without
    // invoking nuclear `clear_cache`.
    let clears_before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
    let checks_before = TEST_SOFT_TRIM_CALLS.with(std::cell::Cell::get);
    let _ = soft_trim_cache(SoftTrimPhase::Prefill);
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before
    );
    assert_eq!(
        TEST_SOFT_TRIM_CALLS.with(std::cell::Cell::get),
        checks_before + 1
    );

    // `maybe_clear_cache_for_paged_step` at the cadence step routes through
    // unified `soft_trim_cache` instead of calling nuclear `clear_cache`.
    let step = paged_decode_cache_clear_interval() - 1;
    let checks_before_step = TEST_SOFT_TRIM_CALLS.with(std::cell::Cell::get);
    maybe_clear_cache_for_paged_step(step);
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before,
        "paged decode step cadence must not call nuclear clear_cache"
    );
    assert_eq!(
        TEST_SOFT_TRIM_CALLS.with(std::cell::Cell::get),
        checks_before_step + 1,
        "paged decode step cadence must invoke soft_trim_cache"
    );
}

#[test]
fn metal_soft_trim_target_respects_pressure_cap_and_phase_matrix() {
    const MIB: u64 = 1u64 << 20;
    const GIB: u64 = 1u64 << 30;

    // 1. Empty cache never trims regardless of cap, phase, or pressure.
    for phase in [SoftTrimPhase::Prefill, SoftTrimPhase::Decode] {
        for cap in [None, Some(0), Some(4 * GIB)] {
            for pressure in [
                None,
                Some(Pressure::Normal),
                Some(Pressure::Warning),
                Some(Pressure::Critical),
            ] {
                assert_eq!(
                    metal_soft_trim_target(phase, 0, cap, 128 * GIB, pressure),
                    None,
                    "cache_bytes=0 must always return None (phase={phase:?}, cap={cap:?}, pressure={pressure:?})"
                );
            }
        }
    }

    // 2. Explicit zero cap drains immediately whenever cache > 0.
    for phase in [SoftTrimPhase::Prefill, SoftTrimPhase::Decode] {
        for pressure in [
            None,
            Some(Pressure::Normal),
            Some(Pressure::Warning),
            Some(Pressure::Critical),
        ] {
            assert_eq!(
                metal_soft_trim_target(phase, 64 * MIB, Some(0), 128 * GIB, pressure),
                Some(0)
            );
        }
    }

    // 3. Critical pressure always drains immediately to 0.
    for phase in [SoftTrimPhase::Prefill, SoftTrimPhase::Decode] {
        for cap in [None, Some(4 * GIB), Some(16 * GIB)] {
            assert_eq!(
                metal_soft_trim_target(phase, 128 * MIB, cap, 128 * GIB, Some(Pressure::Critical)),
                Some(0)
            );
        }
    }

    // 4. Normal pressure with a positive coordinator cap keeps `<= cap` warm
    //    (eliminating BufferCache / ResidencySets ping-pong thrash) and trims
    //    excursions above `cap` incrementally by at most 512 MiB down to `cap`.
    for phase in [SoftTrimPhase::Prefill, SoftTrimPhase::Decode] {
        assert_eq!(
            metal_soft_trim_target(
                phase,
                2 * GIB,
                Some(4 * GIB),
                128 * GIB,
                Some(Pressure::Normal)
            ),
            None
        );
        assert_eq!(
            metal_soft_trim_target(
                phase,
                4 * GIB,
                Some(4 * GIB),
                128 * GIB,
                Some(Pressure::Normal)
            ),
            None
        );
        // Slightly over cap: clamps to `cap` (4 GiB).
        assert_eq!(
            metal_soft_trim_target(
                phase,
                4 * GIB + 256 * MIB,
                Some(4 * GIB),
                128 * GIB,
                Some(Pressure::Normal)
            ),
            Some(4 * GIB)
        );
        // Far over cap: incremental 512 MiB step (`5 GiB -> 4.5 GiB`).
        assert_eq!(
            metal_soft_trim_target(
                phase,
                5 * GIB,
                Some(4 * GIB),
                128 * GIB,
                Some(Pressure::Normal)
            ),
            Some(4 * GIB + 512 * MIB)
        );
    }

    // 5. Normal pressure without an active coordinator cap falls back to
    //    bounded host-RAM thresholds (`metal_cache_clear_threshold_for(None, total)`
    //    for Prefill, `soft_trim_bounds_for_metal_cap(Decode, total)` for Decode).
    assert_eq!(
        metal_soft_trim_target(
            SoftTrimPhase::Prefill,
            2 * GIB,
            None,
            128 * GIB,
            Some(Pressure::Normal)
        ),
        None
    );
    assert_eq!(
        metal_soft_trim_target(
            SoftTrimPhase::Prefill,
            2 * GIB + 1,
            None,
            128 * GIB,
            Some(Pressure::Normal)
        ),
        Some(GIB)
    );
    assert_eq!(
        metal_soft_trim_target(
            SoftTrimPhase::Prefill,
            GIB + 1,
            None,
            32 * GIB,
            Some(Pressure::Normal)
        ),
        Some(512 * MIB)
    );
    assert_eq!(
        metal_soft_trim_target(
            SoftTrimPhase::Prefill,
            512 * MIB + 1,
            None,
            16 * GIB,
            Some(Pressure::Normal)
        ),
        Some(256 * MIB)
    );
    assert_eq!(
        metal_soft_trim_target(
            SoftTrimPhase::Decode,
            GIB,
            None,
            128 * GIB,
            Some(Pressure::Normal)
        ),
        None
    );
    assert_eq!(
        metal_soft_trim_target(
            SoftTrimPhase::Decode,
            GIB + 1,
            None,
            128 * GIB,
            Some(Pressure::Normal)
        ),
        Some(512 * MIB)
    );

    // 6. Warning or unknown (`None`) pressure enforces conservative 2x trim
    //    capped at 1 GiB (Prefill) / 512 MiB (Decode), respecting tight caps.
    for pressure in [Some(Pressure::Warning), None] {
        // 4 GiB cap -> Prefill high_water = 1 GiB -> target = 512 MiB.
        assert_eq!(
            metal_soft_trim_target(
                SoftTrimPhase::Prefill,
                GIB,
                Some(4 * GIB),
                128 * GIB,
                pressure
            ),
            None
        );
        assert_eq!(
            metal_soft_trim_target(
                SoftTrimPhase::Prefill,
                GIB + 1,
                Some(4 * GIB),
                128 * GIB,
                pressure
            ),
            Some(512 * MIB)
        );
        // 4 GiB cap -> Decode high_water = 512 MiB -> target = 256 MiB.
        assert_eq!(
            metal_soft_trim_target(
                SoftTrimPhase::Decode,
                512 * MIB,
                Some(4 * GIB),
                128 * GIB,
                pressure
            ),
            None
        );
        assert_eq!(
            metal_soft_trim_target(
                SoftTrimPhase::Decode,
                512 * MIB + 1,
                Some(4 * GIB),
                128 * GIB,
                pressure
            ),
            Some(256 * MIB)
        );
        // Tight 512 MiB cap -> eff_cap / 2 = 256 MiB -> target = 128 MiB for both phases.
        for phase in [SoftTrimPhase::Prefill, SoftTrimPhase::Decode] {
            assert_eq!(
                metal_soft_trim_target(phase, 256 * MIB, Some(512 * MIB), 128 * GIB, pressure),
                None
            );
            assert_eq!(
                metal_soft_trim_target(phase, 256 * MIB + 1, Some(512 * MIB), 128 * GIB, pressure),
                Some(128 * MIB)
            );
        }
    }

    // 7. `trim_metal_cache_on_idle`, `trim_cuda_cache_on_idle`, and
    //    `trim_cuda_cache_on_reset` never invoke nuclear `clear_cache`.
    let clears_before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
    let _ = trim_metal_cache_on_idle();
    let _ = trim_cuda_cache_on_idle();
    let _ = trim_cuda_cache_on_reset();
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before,
        "idle/reset cache trimmers must never call nuclear clear_cache"
    );
}

#[test]
fn cuda_memory_pressure_is_tight_gates_idle_reclaim_on_headroom_and_caps() {
    const MIB: u64 = 1u64 << 20;
    const GIB: u64 = 1u64 << 30;

    // 1. 128 GiB host: floor = min(max(12.8 GiB, 4 GiB), 12 GiB) = 12 GiB.
    assert!(!cuda_memory_pressure_is_tight(
        Some(64 * GIB),
        128 * GIB,
        Some(4 * GIB)
    ));
    assert!(!cuda_memory_pressure_is_tight(
        Some(12 * GIB),
        128 * GIB,
        Some(4 * GIB)
    ));
    assert!(cuda_memory_pressure_is_tight(
        Some(12 * GIB - 1),
        128 * GIB,
        Some(4 * GIB)
    ));
    assert!(cuda_memory_pressure_is_tight(
        Some(8 * GIB),
        128 * GIB,
        None
    ));

    // 2. 24 GiB host: floor = min(max(2.4 GiB, 4 GiB), 12 GiB) = 4 GiB.
    assert!(!cuda_memory_pressure_is_tight(
        Some(10 * GIB),
        24 * GIB,
        Some(4 * GIB)
    ));
    assert!(!cuda_memory_pressure_is_tight(
        Some(4 * GIB),
        24 * GIB,
        Some(4 * GIB)
    ));
    assert!(cuda_memory_pressure_is_tight(
        Some(4 * GIB - 1),
        24 * GIB,
        Some(4 * GIB)
    ));

    // 3. 8 GiB host: floor = min(max(0.8 GiB, min(4 GiB, 2 GiB)), 12 GiB) = 2 GiB.
    assert!(!cuda_memory_pressure_is_tight(
        Some(3 * GIB),
        8 * GIB,
        Some(2 * GIB)
    ));
    assert!(!cuda_memory_pressure_is_tight(
        Some(2 * GIB),
        8 * GIB,
        Some(2 * GIB)
    ));
    assert!(cuda_memory_pressure_is_tight(
        Some(2 * GIB - 1),
        8 * GIB,
        Some(2 * GIB)
    ));

    // 4. Explicit / tight-fit active caps <= 1 GiB (including Some(0)) are
    //    always treated as tight, even when free memory is abundant or unknown.
    assert!(cuda_memory_pressure_is_tight(
        Some(100 * GIB),
        128 * GIB,
        Some(0)
    ));
    assert!(cuda_memory_pressure_is_tight(None, 128 * GIB, Some(0)));
    assert!(cuda_memory_pressure_is_tight(
        Some(100 * GIB),
        128 * GIB,
        Some(512 * MIB)
    ));
    assert!(cuda_memory_pressure_is_tight(
        Some(100 * GIB),
        128 * GIB,
        Some(GIB)
    ));
    assert!(!cuda_memory_pressure_is_tight(
        Some(100 * GIB),
        128 * GIB,
        Some(GIB + 1)
    ));

    // 5. Unknown free memory (or zero total_bytes) with non-tight cap never
    //    speculatively evicts warm CUDA pools.
    assert!(!cuda_memory_pressure_is_tight(
        None,
        128 * GIB,
        Some(4 * GIB)
    ));
    assert!(!cuda_memory_pressure_is_tight(None, 128 * GIB, None));
    assert!(!cuda_memory_pressure_is_tight(
        Some(512 * MIB),
        0,
        Some(4 * GIB)
    ));
}

#[test]
fn cuda_idle_cache_target_and_wddm_mempool_release_threshold_bounds() {
    const MIB: u64 = 1u64 << 20;
    const GIB: u64 = 1u64 << 30;

    assert_eq!(CUDA_IDLE_CACHE_TARGET_BYTES, 256 * MIB);
    assert_eq!(cuda_idle_cache_target_bytes(None), 256 * MIB);
    assert_eq!(cuda_idle_cache_target_bytes(Some(4 * GIB)), 256 * MIB);
    assert_eq!(cuda_idle_cache_target_bytes(Some(128 * MIB)), 128 * MIB);
    assert_eq!(cuda_idle_cache_target_bytes(Some(0)), 0);

    // Unloaded process returns 0 so WDDM releases unused segments cleanly.
    assert_eq!(
        compute_win_wddm_mempool_release_threshold(0, 0, Some(4 * GIB), 128 * GIB, None),
        0
    );
    // Explicit env override in MiB always wins (including 0 to disable).
    assert_eq!(
        compute_win_wddm_mempool_release_threshold(
            36 * GIB,
            2 * GIB,
            Some(4 * GIB),
            128 * GIB,
            Some(0)
        ),
        0
    );
    assert_eq!(
        compute_win_wddm_mempool_release_threshold(
            36 * GIB,
            2 * GIB,
            Some(4 * GIB),
            128 * GIB,
            Some(512)
        ),
        512 * MIB
    );
    // Steady-state threshold adds tightened 1.25x working_cap (+5 GiB at 4 GiB cap)
    // instead of excessive +8 GiB slack.
    assert_eq!(
        compute_win_wddm_mempool_release_threshold(
            36 * GIB,
            2 * GIB,
            Some(4 * GIB),
            128 * GIB,
            None
        ),
        36 * GIB + 2 * GIB + 5 * GIB
    );
    // Larger policy_cap_bytes still clamps working_cap to 4 GiB.
    assert_eq!(
        compute_win_wddm_mempool_release_threshold(
            36 * GIB,
            2 * GIB,
            Some(32 * GIB),
            128 * GIB,
            None
        ),
        36 * GIB + 2 * GIB + 5 * GIB
    );
    // Tighter policy_cap_bytes scales slack proportionally (`working_cap + working_cap / 4`).
    assert_eq!(
        compute_win_wddm_mempool_release_threshold(20 * GIB, GIB, Some(2 * GIB), 128 * GIB, None),
        20 * GIB + GIB + 2 * GIB + 512 * MIB
    );
    // Clamped to 85% of total_device_bytes when resident + slack would exceed it.
    assert_eq!(
        compute_win_wddm_mempool_release_threshold(
            28 * GIB,
            4 * GIB,
            Some(4 * GIB),
            32 * GIB,
            None
        ),
        (32 * GIB / 20) * 17
    );
}
