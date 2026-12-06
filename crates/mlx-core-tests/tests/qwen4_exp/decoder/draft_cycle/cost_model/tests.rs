use mlx_core::models::qwen4_exp::decoder::draft_cycle::DRAFT_VERIFY_ROWS;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::VERIFY_COST;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::cost_model::*;
use std::time::Duration;
use std::time::Instant;

#[test]
fn coupon_collector_prior_is_strictly_monotonic_and_anchored_to_1l() {
    let model = WaveCostModel::new();

    // Expected unique experts starts at 10 (T=1), grows strictly with diminishing
    // marginal slope (concave coupon collector), and stays below 512.
    let mut prev_e = 0.0;
    let mut prev_delta = f64::INFINITY;
    for t in 1..=MAX_WAVE_ROWS {
        let e = expected_unique_experts(t);
        let delta = e - prev_e;
        assert!(
            e > prev_e && e < DEFAULT_MOE_NUM_EXPERTS as f64,
            "t={t}: e={e}"
        );
        assert!(
            delta < prev_delta,
            "coupon collector must be strictly concave at t={t}: {delta} >= {prev_delta}"
        );
        prev_e = e;
        prev_delta = delta;
    }
    assert!((expected_unique_experts(1) - 10.0).abs() < 1e-9);

    // Analytical L=1 prior closely tracks measured VERIFY_COST[1..=4].
    for (t, &measured) in VERIFY_COST.iter().enumerate().skip(1) {
        let prior = prior_verify_ms(1, t);
        assert!(
            (prior - measured).abs() < 1.0,
            "L=1 T={t}: prior {prior:.3} ms diverged from measured {measured:.3} ms"
        );
        assert_eq!(model.verify_cost(1, t), measured);
    }

    // Monotonic in T for every L in 1..=4, and steeper total cost at L=4 than L=1.
    for l in 1..=MAX_LANES {
        for t in 2..=(l * MAX_ROWS_PER_LANE).min(MAX_WAVE_ROWS) {
            assert!(
                model.verify_cost(l, t) > model.verify_cost(l, t - 1),
                "L={l} T={t}: verify cost must strictly increase"
            );
        }
        if l > 1 {
            assert!(
                model.propose_cost(l) > model.propose_cost(l - 1),
                "propose cost must increase gently with L"
            );
            assert!(
                model.verify_cost(l, l) > model.verify_cost(l - 1, l - 1),
                "AR baseline must increase with L"
            );
        }
    }
}

#[test]
fn online_ema_updates_and_enforces_monotonicity_both_directions() {
    let mut model = WaveCostModel::new();
    let l = 4;
    let max_t = (l * MAX_ROWS_PER_LANE).min(MAX_WAVE_ROWS);

    // 1. Upward shock at T=8 pushes T=9..=16 up to maintain verify_ms[4][T] >= verify_ms[4][T-1].
    let before_8 = model.verify_cost(l, 8);
    model.observe_verify(l, 8, 500.0);
    let after_8 = model.verify_cost(l, 8);
    let expected_8 = (1.0 - EMA_ALPHA) * before_8 + EMA_ALPHA * 500.0;
    assert!((after_8 - expected_8).abs() < 1e-9);
    for t in 2..=max_t {
        assert!(
            model.verify_cost(l, t) >= model.verify_cost(l, t - 1),
            "upward EMA must keep monotonic at T={t}: {} < {}",
            model.verify_cost(l, t),
            model.verify_cost(l, t - 1)
        );
    }
    assert!(model.verify_cost(l, 9) >= after_8);

    // 2. Downward shock at T=12 pulls T=1..=11 down to keep verify_ms[4][T] <= verify_ms[4][12].
    let mut model2 = WaveCostModel::new();
    for _ in 0..10 {
        model2.observe_verify(l, 12, 20.0);
    }
    for t in 2..=max_t {
        assert!(
            model2.verify_cost(l, t) >= model2.verify_cost(l, t - 1),
            "downward EMA must keep monotonic at T={t}: {} < {}",
            model2.verify_cost(l, t),
            model2.verify_cost(l, t - 1)
        );
    }

    // 3. Propose EMA + verify timer boundaries (anchor-only peers & zero-keep commits).
    let before_prop = model2.propose_cost(4);
    model2.observe_propose(4, 10.0);
    assert!(
        (model2.propose_cost(4) - ((1.0 - EMA_ALPHA) * before_prop + EMA_ALPHA * 10.0)).abs()
            < 1e-9
    );

    // Anchor-only peer: 2 drafting lanes (4+4 rows) + 1 anchor-only peer (1 row)
    // execute as actual `(L=3, T=9)`. Must update `verify_ms[3][9]`, leaving
    // `verify_ms[2][8]` untouched.
    let before_2_8 = model2.verify_cost(2, 8);
    let before_3_9 = model2.verify_cost(3, 9);
    let t0 = Instant::now();
    model2.start_verify_wave(3, 9, t0);
    model2.complete_verify_wave(t0 + Duration::from_millis(90));
    let expected_3_9 = (1.0 - EMA_ALPHA) * before_3_9 + EMA_ALPHA * 90.0;
    assert!((model2.verify_cost(3, 9) - expected_3_9).abs() < 1e-9);
    assert_eq!(model2.verify_cost(2, 8), before_2_8);

    // Zero-keep commit (`keep == 0` on all lanes -> no draft taps recorded) still
    // completes and records the executed verify cost accurately; a second
    // `complete_verify_wave` with no active wave is a no-op.
    let before_2_6 = model2.verify_cost(2, 6);
    model2.start_verify_wave(2, 6, t0);
    model2.complete_verify_wave(t0 + Duration::from_millis(80));
    let after_2_6 = model2.verify_cost(2, 6);
    let expected_2_6 = (1.0 - EMA_ALPHA) * before_2_6 + EMA_ALPHA * 80.0;
    assert!((after_2_6 - expected_2_6).abs() < 1e-9);
    model2.complete_verify_wave(t0 + Duration::from_millis(200));
    assert_eq!(model2.verify_cost(2, 6), after_2_6);

    // Invalid samples are ignored.
    let snap = model2.verify_cost(2, 6);
    model2.observe_verify(2, 6, f64::NAN);
    model2.observe_verify(2, 6, -5.0);
    model2.observe_verify(0, 1, 10.0);
    assert_eq!(model2.verify_cost(2, 6), snap);
}

#[test]
fn mixed_wave_scores_fixed_lane_using_observed_acceptance_not_stale_prior() {
    use mlx_core::models::qwen4_exp::decoder::draft_cycle::{DraftRecord, KEPT_PRIOR};

    let model = WaveCostModel::new();
    let adaptive_40 = [0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    // Baseline with a fresh (unobserved) fixed 4-row lane carrying the optimistic
    // startup prior (`KEPT_PRIOR`, ~3.79 expected tokens/wave): adding a 40%
    // draft row on the adaptive peer dilutes wave tok/ms, so it selects `[4, 1]`.
    let stale_prior_wave = [
        WaveLaneSpec {
            kept: KEPT_PRIOR,
            confidence: None,
            cap: 3,
            adaptive: false,
        },
        WaveLaneSpec {
            kept: adaptive_40,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
    ];
    assert_eq!(
        model.select_wave_rows(&stale_prior_wave),
        vec![4, 1],
        "under optimistic prior on fixed lane, 40% adaptive draft dilutes wave rate"
    );

    // Now simulate the fixed 4-row lane repeatedly rejecting draft 0 (`keep = 1`
    // across 15 cycles) via zero-readback `offer_count` + `observe`: its tracked
    // `kept[0]` decays from 0.981 to ~0.144 while staying pinned at 4 rows.
    let mut fixed_record = DraftRecord::new();
    let mut history = vec![10u32, 11, 12];
    for cycle in 0..15u32 {
        let row = history.len();
        let anchor = 100 + cycle;
        fixed_record.offer_count(row, anchor, 3);
        // Verifier kept only the anchor (`keep = 1` -> draft 0 rejected).
        history.push(anchor);
        fixed_record.observe(&history, 200 + cycle);
    }
    assert!(
        fixed_record.kept()[0] < 0.20,
        "fixed lane draft-0 keep rate must decay after repeated rejections, got {:?}",
        fixed_record.kept()
    );

    // Scored against the fixed lane's observed rejection rate, the adaptive
    // lane's 40% draft now improves total wave tok/ms -> selects `[4, 2]`
    // while keeping the fixed lane pinned at 4 rows!
    let observed_wave = [
        WaveLaneSpec {
            kept: fixed_record.kept(),
            confidence: None,
            cap: 3,
            adaptive: false,
        },
        WaveLaneSpec {
            kept: adaptive_40,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
    ];
    assert_eq!(
        model.select_wave_rows(&observed_wave),
        vec![4, 2],
        "mixed wave must score fixed lane using observed acceptance record, selecting [4, 2]"
    );
}

#[test]
fn joint_ragged_selection_allocates_rows_by_marginal_moe_efficiency() {
    let model = WaveCostModel::new();
    let hot = [0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82];
    let uncertain = [0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05];
    let dead = [0.15, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05];

    // 1. 2 hot + 2 uncertain lanes at L=4: picks [4, 4, 1, 1] instead of wasting 16 rows!
    let mixed_hot_uncertain = [
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: uncertain,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: uncertain,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
    ];
    assert_eq!(
        model.select_wave_rows(&mixed_hot_uncertain),
        vec![4, 4, 1, 1],
        "2 hot + 2 uncertain lanes at L=4 must pick [4, 4, 1, 1]"
    );

    // 2. 4 hot lanes at L=4: picks [4, 4, 4, 4].
    let all_hot = [
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
    ];
    assert_eq!(
        model.select_wave_rows(&all_hot),
        vec![4, 4, 4, 4],
        "4 hot lanes at L=4 must pick [4, 4, 4, 4]"
    );

    // 3. 4 dead lanes at L=4: drops to pure AR [1, 1, 1, 1].
    let all_dead = [
        WaveLaneSpec {
            kept: dead,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: dead,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: dead,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: dead,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
    ];
    assert_eq!(
        model.select_wave_rows(&all_dead),
        vec![1, 1, 1, 1],
        "4 uncertain lanes at L=4 must settle at AR [1, 1, 1, 1]"
    );

    // 4. Fixed-depth lane (`adaptive == false`) stays pinned at `cap + 1`
    //    while adaptive peers allocate raggedly around it and obey per-lane caps.
    let mixed_fixed = [
        WaveLaneSpec {
            kept: dead,
            confidence: None,
            cap: 3,
            adaptive: false,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 2,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: dead,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
    ];
    assert_eq!(
        model.select_wave_rows(&mixed_fixed),
        vec![4, 3, 1, 4],
        "fixed lane stays pinned at 4, capped hot lane at 3, dead adaptive at 1, uncapped hot at 4"
    );
}

#[test]
fn host_contention_spike_scales_unvisited_ar_baseline_symmetrically() {
    let mut model = WaveCostModel::new();
    let base_ar = model.verify_cost(4, 4);
    let base_full = model.verify_cost(4, 16);
    // Anchored close to measured Wave 1+2 timings (L=4 T=4 ~50-55 ms, T=16 ~90-95 ms).
    assert!(
        (48.0..=56.0).contains(&base_ar),
        "L=4 AR baseline prior out of measured range: {base_ar:.2} ms"
    );
    assert!(
        (88.0..=98.0).contains(&base_full),
        "L=4 T=16 prior out of measured range: {base_full:.2} ms"
    );

    let hot = [0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82];
    let four_hot = [
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
    ];

    // 2x host-contention spike on (L=4, T=16) without ever visiting
    // (L=4, T=4): unvisited AR baseline absorbs the transient spike up to
    // `PROPAGATE_MAX_RATIO` (1.35x prior) so high-acceptance lanes stay
    // drafting and NEVER falsely collapse to 1-row [1, 1, 1, 1].
    let spiked_full = base_full * 2.0;
    let spiked_propose = model.propose_cost(4) * 2.0;
    for step in 0..25 {
        model.observe_verify(4, 16, spiked_full);
        model.observe_propose(4, spiked_propose);
        let chosen = model.select_wave_rows(&four_hot);
        assert!(
            chosen.iter().all(|&r| r >= 2) && chosen.iter().sum::<usize>() >= 12,
            "2x host contention at step {step} must NOT collapse 4 hot lanes to 1-row: got {chosen:?}"
        );
        assert!(
            model.verify_cost(4, 4) <= base_ar * PROPAGATE_MAX_RATIO + 1e-9,
            "unvisited AR baseline must stay bounded at <= 1.35x prior: got {:.2} vs {:.2}",
            model.verify_cost(4, 4),
            base_ar * PROPAGATE_MAX_RATIO
        );
    }
    assert!(
        (model.verify_cost(4, 4) - base_ar * PROPAGATE_MAX_RATIO).abs() < 1e-6,
        "unvisited AR baseline must saturate cleanly at 1.35x prior under 2x spike: got {:.2} vs {:.2}",
        model.verify_cost(4, 4),
        base_ar * PROPAGATE_MAX_RATIO
    );

    // Once host contention subsides back to 1x, both (L=4, T=16) and
    // unvisited (L=4, T=4) relax cleanly back to ~1.0x prior with zero undershoot.
    for _ in 0..30 {
        model.observe_verify(4, 16, base_full);
        model.observe_propose(4, prior_propose_ms(4));
    }
    assert!(
        (model.verify_cost(4, 4) - base_ar).abs() < 1.0,
        "AR baseline must recover cleanly to prior after contention ends: got {:.2} vs {:.2}",
        model.verify_cost(4, 4),
        base_ar
    );
    assert_eq!(model.select_wave_rows(&four_hot), vec![4, 4, 4, 4]);
}

#[test]
fn sustained_wide_only_slowdown_bounds_ar_inflation_and_reduces_verify_width() {
    let mut model = WaveCostModel::new();
    let base_ar = model.verify_cost(4, 4);
    let moderate = [0.75; DRAFT_VERIFY_ROWS - 1];
    let four_moderate = [
        WaveLaneSpec {
            kept: moderate,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: moderate,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: moderate,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: moderate,
            confidence: None,
            cap: 3,
            adaptive: true,
        },
    ];

    // Baseline: under the cold prior, 4 lanes with 0.75 keep rates pick full 16 rows.
    assert_eq!(model.select_wave_rows(&four_moderate), vec![4, 4, 4, 4]);

    // Sustained wide-only slowdown (`160 ms` at L=4, T=16): unvisited
    // `verify_ms[4][4]` MUST NOT inflate past `1.35 * prior`, and the
    // selector MUST reduce total verify width below 16 rows instead of
    // staying stuck at slow 16-row verify!
    for _ in 0..25 {
        model.observe_verify(4, 16, 160.0);
    }
    assert!(
        model.verify_cost(4, 4) <= base_ar * PROPAGATE_MAX_RATIO + 1e-9,
        "wide-only 160ms slowdown must cap verify_ms[4][4] at <= 1.35x prior ({:.2} ms), got {:.2} ms",
        base_ar * PROPAGATE_MAX_RATIO,
        model.verify_cost(4, 4)
    );
    let chosen = model.select_wave_rows(&four_moderate);
    let total_rows: usize = chosen.iter().sum();
    assert!(
        total_rows < 16,
        "sustained 160ms wide-only slowdown on 0.75 keep-rate lanes must reduce width below 16, got {chosen:?}"
    );
}

#[test]
fn m8_wave_cost_model_reaches_8_on_1l_16_on_2l_and_caps_4l_at_16() {
    let model = WaveCostModel::new();
    let hot = [0.98, 0.96, 0.95, 0.94, 0.92, 0.90, 0.88];

    // 1L reaches full M=8 (1 anchor + 7 proposals).
    let one_hot = [WaveLaneSpec {
        kept: hot,
        confidence: None,
        cap: 7,
        adaptive: true,
    }];
    assert_eq!(model.select_wave_rows(&one_hot), vec![8]);

    // 2L reaches [8, 8] = 16 total rows.
    let two_hot = [
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
    ];
    assert_eq!(model.select_wave_rows(&two_hot), vec![8, 8]);

    // 4L adaptive with cap=7 caps total wave rows at MAX_WAVE_ROWS (16).
    let four_hot = [
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: hot,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
    ];
    let chosen_4l = model.select_wave_rows(&four_hot);
    assert_eq!(chosen_4l.iter().sum::<usize>(), MAX_WAVE_ROWS);
    assert_eq!(chosen_4l, vec![4, 4, 4, 4]);

    // 4L fixed with cap=7 fairly trims total wave rows to MAX_WAVE_ROWS (16).
    let four_fixed: Vec<WaveLaneSpec<'_>> = four_hot
        .into_iter()
        .map(|s| WaveLaneSpec {
            adaptive: false,
            ..s
        })
        .collect();
    let fixed_4l = model.select_wave_rows(&four_fixed);
    assert_eq!(fixed_4l.iter().sum::<usize>(), MAX_WAVE_ROWS);
    assert_eq!(fixed_4l, vec![4, 4, 4, 4]);
}

#[test]
fn fast_metal_narrow_observations_do_not_inflate_tree_slope_or_lock_at_t2() {
    // Geometric chain of expected per-node acceptances at q = 0.80 (`T in 1..=16`).
    let mut estimates = [0.0f32; MAX_WAVE_ROWS];
    let mut prob = 1.0f32;
    for slot in &mut estimates {
        *slot = prob;
        prob *= 0.80;
    }

    // 1. Cold start must already produce a realistic slope/base ratio (~0.073)
    //    and select T* >= 8 on q = 0.80.
    let mut model = WaveCostModel::new();
    let cold_tree = model.fit_tree_cost_model();
    assert!(
        (cold_tree.slope_ms / cold_tree.base_ms - DEFAULT_TREE_SLOPE_RATIO).abs() < 1e-6,
        "cold tree_cost_model slope/base drifted: {cold_tree:?}"
    );
    assert!(
        cold_tree.choose_tree_size(&estimates) >= 8,
        "cold tree_cost_model must pick T* >= 8 on q=0.80, got {} ({cold_tree:?})",
        cold_tree.choose_tree_size(&estimates)
    );

    // 2. Fast Metal observations at narrow widths (`verify_ms = 12..18 ms`,
    //    `propose_ms = 2.5 ms` at T = 2, 3, 4): unvisited widths must scale
    //    proportionally without freezing verify_ms[1][8] at 0.75 * prior, and
    //    tree_cost_model must NOT inflate slope/base or lock at T* = 2.
    for _ in 0..25 {
        model.observe_propose(1, 2.5);
        model.observe_verify(1, 2, 12.0);
        model.observe_verify(1, 3, 15.0);
        model.observe_verify(1, 4, 18.0);
    }
    assert!(
        model.verify_cost(1, 8) < VERIFY_COST[8] * 0.60,
        "unvisited verify_ms[1][8] must scale down proportionally with fast Metal, got {:.2} vs cold {:.2}",
        model.verify_cost(1, 8),
        VERIFY_COST[8]
    );
    let narrow_tree = model.fit_tree_cost_model();
    let narrow_ratio = narrow_tree.slope_ms / narrow_tree.base_ms;
    assert!(
        narrow_ratio <= DEFAULT_TREE_SLOPE_RATIO + 1e-6,
        "narrow fast Metal observations must NOT inflate slope/base: got {narrow_ratio:.4} ({narrow_tree:?})"
    );
    let chosen_narrow = narrow_tree.choose_tree_size(&estimates);
    assert!(
        chosen_narrow >= 8,
        "narrow fast Metal observations must pick T* >= 8 on q=0.80 (never locked at T*=2), got {chosen_narrow} ({narrow_tree:?})"
    );

    // 3. Extreme fast T = 2 only (`9.0 ms`, `propose = 2.5 ms`) — the exact
    //    slope-runaway repro that previously produced slope/base = 0.823 -> T* = 2.
    let mut fast_t2 = WaveCostModel::new();
    for _ in 0..30 {
        fast_t2.observe_propose(1, 2.5);
        fast_t2.observe_verify(1, 2, 9.0);
    }
    assert!(
        fast_t2.verify_cost(1, 1) < fast_t2.verify_cost(1, 2),
        "unvisited verify_ms[1][1] must scale cleanly below observed T=2: {:.2} vs {:.2}",
        fast_t2.verify_cost(1, 1),
        fast_t2.verify_cost(1, 2)
    );
    assert!(
        fast_t2.verify_cost(1, 8) < VERIFY_COST[8] * 0.45,
        "unvisited verify_ms[1][8] must scale down proportionally: got {:.2}",
        fast_t2.verify_cost(1, 8)
    );
    let fast_t2_tree = fast_t2.fit_tree_cost_model();
    assert!(
        fast_t2_tree.choose_tree_size(&estimates) >= 8,
        "fast T=2-only observations must still pick T* >= 8 on q=0.80, got {} ({fast_t2_tree:?})",
        fast_t2_tree.choose_tree_size(&estimates)
    );

    // 4. Wide observations up to MAX_WAVE_ROWS (16) on a flat Metal curve
    //    (`T=4: 16 ms, T=8: 20 ms, T=12: 24 ms, T=16: 28 ms`) are recorded
    //    (not dropped past DRAFT_VERIFY_ROWS=8) and fit the true ~1.0 ms/node slope.
    let mut wide = WaveCostModel::new();
    for _ in 0..10 {
        wide.observe_propose(1, 2.5);
        wide.observe_verify(1, 4, 16.0);
        wide.observe_verify(1, 8, 20.0);
        wide.observe_verify(1, 12, 24.0);
        wide.observe_verify(1, 16, 28.0);
    }
    assert!(
        wide.verify_cost(1, 16) > 0.0 && wide.verify_cost(1, 16) < prior_verify_ms(1, 16) * 0.65,
        "T=16 lane-1 verify observations must be recorded, got {:.2}",
        wide.verify_cost(1, 16)
    );
    let wide_tree = wide.fit_tree_cost_model();
    assert!(
        (wide_tree.slope_ms - 1.0).abs() < 0.05 && (wide_tree.base_ms - 14.5).abs() < 0.2,
        "live OLS fit on flat Metal curve must track (base=14.5, slope=1.0), got {wide_tree:?}"
    );
    assert!(
        wide_tree.choose_tree_size(&estimates) >= 8,
        "flat live Metal curve must select T* >= 8 on q=0.80, got {} ({wide_tree:?})",
        wide_tree.choose_tree_size(&estimates)
    );
}

#[test]
fn qwen4_35b_moe_256_top8_cost_model_uses_config_geometry() {
    let e256_t1 = expected_unique_experts_for(1, 256, 8);
    assert!(
        (e256_t1 - 8.0).abs() < 1e-9,
        "T=1 expected 8 unique experts, got {e256_t1}"
    );
    let e256_t16 = expected_unique_experts_for(16, 256, 8);
    let e512_t16 = expected_unique_experts(16);
    assert!(
        e256_t16 < e512_t16,
        "E=256 top-8 at T=16 ({e256_t16:.2}) should touch fewer unique experts than E=512 top-10 ({e512_t16:.2})"
    );
    let mut model = WaveCostModel::with_moe(256, 8);
    let p_l4_t4 = prior_verify_ms_for(4, 4, 256, 8);
    let p_l4_t16 = prior_verify_ms_for(4, 16, 256, 8);
    assert!((model.verify_cost(4, 4) - p_l4_t4).abs() < 1e-9);
    assert!((model.verify_cost(4, 16) - p_l4_t16).abs() < 1e-9);
    assert!(model.verify_cost(1, 1) < model.verify_cost(1, 4));
    assert!(model.verify_cost(1, 4) < model.verify_cost(1, 8));
    model.observe_verify(4, 16, p_l4_t16 * 0.5);
    assert!(model.verify_cost(4, 4) < p_l4_t4);
    assert!(model.verify_cost(4, 4) <= model.verify_cost(4, 16));
}

#[test]
fn compact_35b_metal_tree_prior_and_early_exploration_converge_to_live_ols() {
    let mut model = WaveCostModel::with_moe(256, 8);
    let cold = model.fit_tree_cost_model();
    assert!(
        (cold.slope_ms / cold.base_ms - COMPACT_METAL_TREE_SLOPE_RATIO).abs() < 1e-6,
        "compact 35B cold prior must use ~0.026 slope/base ratio, got {cold:?}"
    );
    // Moderate prose estimates (`q = 0.72` geometric chain): compact ~0.026 prior
    // must choose a wider tree than 512E's steeper 0.073 prior.
    let mut moderate = [0.0f32; MAX_WAVE_ROWS];
    let mut p = 1.0f32;
    for slot in &mut moderate {
        *slot = p;
        p *= 0.72;
    }
    assert_eq!(
        cold.min_nodes, 6,
        "compact 35B Metal prior must keep min_nodes = 6"
    );
    let flash_cold = WaveCostModel::new().fit_tree_cost_model();
    assert_eq!(
        flash_cold.min_nodes, 4,
        "512E Flash-Next prior must keep min_nodes = 4"
    );
    assert!(
        cold.choose_tree_size(&moderate) >= flash_cold.choose_tree_size(&moderate),
        "compact 35B prior ({}) must be at least as wide as Flash-Next prior ({})",
        cold.choose_tree_size(&moderate),
        flash_cold.choose_tree_size(&moderate),
    );

    // Simulate 3 narrow observations at T=5..6 on M5 Max 35B curve
    // (`verify(T) = 13.8 + 0.65 * T`, `propose = 2.0 ms` -> true base=15.8, slope=0.65).
    let live_verify = |t: usize| 13.8 + 0.65 * (t as f64);
    assert_eq!(model.tree_explore_hint(16), TreeExploreHint::None);
    for t in [5usize, 6, 5] {
        model.observe_propose(1, 2.0);
        model.observe_verify(1, t, live_verify(t));
    }
    // At obs=3 with span=1 (<4), exploration widens to AtLeast(5 + 4 = 9).
    assert_eq!(model.tree_explore_hint(16), TreeExploreHint::AtLeast(9));
    model.observe_propose(1, 2.0);
    model.observe_verify(1, 9, live_verify(9));
    // Cycles 4..5 run normally without probing.
    assert_eq!(model.tree_explore_hint(16), TreeExploreHint::None);
    for t in [7usize, 8] {
        model.observe_propose(1, 2.0);
        model.observe_verify(1, t, live_verify(t));
    }
    // At obs=6, max_t=9 still has only 1 sample -> probes AtLeast(9) once more.
    assert_eq!(model.tree_explore_hint(16), TreeExploreHint::AtLeast(9));
    model.observe_propose(1, 2.0);
    model.observe_verify(1, 9, live_verify(9));
    // Now min_end_count == 2 and span == 4 -> full OLS weight = 1.0, exact live fit!
    let fitted = model.fit_tree_cost_model();
    assert!(
        (fitted.slope_ms - 0.65).abs() < 0.03 && (fitted.base_ms - 15.8).abs() < 0.2,
        "early exploration must converge OLS to live M5 Max curve (15.8, 0.65), got {fitted:?}"
    );
    // Once both endpoints have >= 2 samples, no further exploration triggers.
    for t in [8usize, 8] {
        model.observe_propose(1, 2.0);
        model.observe_verify(1, t, live_verify(t));
    }
    assert_eq!(model.tree_explore_hint(16), TreeExploreHint::None);

    // High-confidence cluster at cap (T=15..16) probes downward via AtMost(12).
    let mut high_conf = WaveCostModel::with_moe(256, 8);
    for t in [16usize, 15, 16] {
        high_conf.observe_propose(1, 2.0);
        high_conf.observe_verify(1, t, live_verify(t));
    }
    assert_eq!(high_conf.tree_explore_hint(16), TreeExploreHint::AtMost(12));
}

#[test]
fn compact_35b_metal_l3_prior_selects_depth_3_to_5_at_moderate_sampled_rates() {
    let compact = WaveCostModel::with_moe(256, 8);

    // Compact 35B Metal L=3 cold prior matches flat Apple Silicon scaling:
    // T=3 ~22.35 ms, T=9 ~25.65 ms (1.15x), T=15 ~28.95 ms (1.29x).
    let t3 = compact.verify_cost(3, 3);
    let t9 = compact.verify_cost(3, 9);
    let t15 = compact.verify_cost(3, 15);
    assert!(
        (t3 - 22.35).abs() < 0.1 && (t9 - 25.65).abs() < 0.1 && (t15 - 28.95).abs() < 0.1,
        "compact 35B Metal L=3 prior drifted: T=3={t3:.2}, T=9={t9:.2}, T=15={t15:.2}"
    );
    assert!(
        t15 / t3 < 1.35,
        "compact 35B Metal L=3 T=15/T=3 ratio must stay flat (<1.35x), got {:.2}x",
        t15 / t3
    );

    // 512E Flash-Next prior remains untouched.
    let flash = WaveCostModel::new();
    assert!(
        flash.verify_cost(3, 15) / flash.verify_cost(3, 3) > 1.70,
        "512E Flash-Next L=3 prior must stay untouched"
    );

    // At moderate sampled rates (`p0=0.60, p1=0.58`), 3-lane compact 35B
    // Metal picks `rows = 4..=6` (`depth = 3..=5`), never collapsing to [1,1,1].
    for kept in [
        [0.60, 0.58, 0.58, 0.58, 0.58, 0.58, 0.58],
        [0.60, 0.58, 0.55, 0.52, 0.50, 0.48, 0.45],
        [0.60, 0.58, 0.90, 0.90, 0.90, 0.90, 0.90],
    ] {
        let wave = [
            WaveLaneSpec {
                kept,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
            WaveLaneSpec {
                kept,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
            WaveLaneSpec {
                kept,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
        ];
        let chosen = compact.select_wave_rows(&wave);
        assert!(
            chosen.iter().all(|&r| (4..=6).contains(&r)),
            "compact 35B L=3 at kept={kept:?} must pick rows in 4..=6 (depth 3..=5), got {chosen:?}"
        );
    }
}

#[test]
fn multilane_live_slope_convergence_interpolates_unvisited_widths_smoothly() {
    // Even starting from the steep 512E prior, observing a flat live M5 Max
    // L=3 curve (`verify(T) = 20.0 + 0.50 * T`) at two widths `>= 3` apart
    // (`T=6 -> 23.0 ms`, `T=12 -> 26.0 ms`) converges unvisited widths
    // (`T=3, 9, 15`) smoothly to the true live line instead of snapping
    // back to the steep 125B ratio!
    let mut model = WaveCostModel::new();
    for _ in 0..4 {
        model.observe_verify(3, 6, 23.0);
        model.observe_verify(3, 12, 26.0);
    }
    let c3 = model.effective_verify_cost(3, 3);
    let c9 = model.effective_verify_cost(3, 9);
    let c15 = model.effective_verify_cost(3, 15);
    assert!(
        (c3 - 21.5).abs() < 0.1 && (c9 - 24.5).abs() < 0.1 && (c15 - 27.5).abs() < 0.1,
        "L=3 live slope fit must interpolate (T=3: 21.5, T=9: 24.5, T=15: 27.5), got ({c3:.2}, {c9:.2}, {c15:.2})"
    );
    // Unvisited verify_ms slots are also monotonic across the entire row.
    for t in 2..=MAX_WAVE_ROWS {
        assert!(
            model.verify_cost(3, t) >= model.verify_cost(3, t - 1),
            "verify_ms[3] must stay monotonic at T={t}: {} < {}",
            model.verify_cost(3, t),
            model.verify_cost(3, t - 1)
        );
        assert!(
            model.effective_verify_cost(3, t) >= model.effective_verify_cost(3, t - 1),
            "effective_verify_row[3] must stay monotonic at T={t}"
        );
    }

    // Moderate sampled lanes on this live flat L=3 curve select rows 4..=6.
    let moderate = [0.60, 0.58, 0.55, 0.52, 0.50, 0.48, 0.45];
    let wave = [
        WaveLaneSpec {
            kept: moderate,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: moderate,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: moderate,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
    ];
    let chosen = model.select_wave_rows(&wave);
    assert!(
        chosen.iter().all(|&r| (4..=6).contains(&r)),
        "live flat L=3 curve must pick rows 4..=6 at p0=0.60, p1=0.58, got {chosen:?}"
    );

    // Noisy steep spike at high widths (`T=12: 25ms, T=15: 45ms`) clamps
    // slope safely so unvisited AR `T=3` never crashes near zero.
    let mut noisy = WaveCostModel::with_moe(256, 8);
    for _ in 0..3 {
        noisy.observe_verify(3, 12, 25.0);
        noisy.observe_verify(3, 15, 45.0);
    }
    assert!(
        noisy.effective_verify_cost(3, 3) >= 10.0,
        "noisy steep spike must not drag unvisited AR baseline near zero, got {:.2}",
        noisy.effective_verify_cost(3, 3)
    );
}

#[test]
fn sunk_propose_cost_keeps_already_computed_drafts_that_beat_ar() {
    let compact = WaveCostModel::with_moe(256, 8);
    // Borderline low-acceptance wave: paying `propose_ms[3] = 6.14 ms`
    // loses to 1-row AR (pre-propose gate skips proposing), whereas once
    // `propose_with_batched` has already run (`propose_ms = 0.0` sunk),
    // keeping the drafts beats `3 / verify[3][3] * MINIMUM_SPEEDUP`.
    let borderline = [0.32, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05];
    let wave = [
        WaveLaneSpec {
            kept: borderline,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: borderline,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: borderline,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
    ];
    assert_eq!(
        compact.select_wave_rows(&wave),
        vec![1, 1, 1],
        "pre-propose gate with full propose_ms must select [1, 1, 1] on borderline wave"
    );
    let sunk = compact.select_wave_rows_sunk(&wave);
    assert!(
        sunk.iter().all(|&r| r >= 2),
        "post-propose sunk-cost selection must keep already-computed drafts that beat L/verify[L][L], got {sunk:?}"
    );
}

#[test]
fn lazy_sampled_propose_wave_updates_propose_ms_and_affects_select_wave_rows() {
    let mut model = WaveCostModel::with_moe(256, 8);
    let initial_p3 = model.propose_cost(3);
    let borderline = [0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05];
    let wave = [
        WaveLaneSpec {
            kept: borderline,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: borderline,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
        WaveLaneSpec {
            kept: borderline,
            confidence: None,
            cap: 7,
            adaptive: true,
        },
    ];

    // Aborted/cleared lazy propose waves must never pollute `propose_ms[3]`.
    let t0 = Instant::now();
    model.start_propose_wave(3, t0);
    model.clear_pending_propose();
    model.complete_propose_wave(t0 + std::time::Duration::from_millis(500));
    assert_eq!(model.propose_cost(3), initial_p3);

    model.start_propose_wave(3, t0);
    model.clear_pending_verify();
    model.complete_propose_wave(t0 + std::time::Duration::from_millis(500));
    assert_eq!(model.propose_cost(3), initial_p3);

    // Fast completed lazy sampled waves (`1.0 ms`) pull `propose_ms[3]` down
    // enough for `select_wave_rows` to speculate on the borderline wave.
    assert_eq!(
        model.select_wave_rows(&wave),
        vec![1, 1, 1],
        "cold prior propose_ms[3] ({initial_p3:.2} ms) should skip borderline wave"
    );
    for _ in 0..20 {
        let start = Instant::now();
        model.start_propose_wave(3, start);
        model.complete_propose_wave(start + std::time::Duration::from_millis(1));
    }
    let fast_p3 = model.propose_cost(3);
    assert!(
        fast_p3 < 1.5,
        "completed lazy sampled propose waves must lower propose_ms[3], got {fast_p3:.2}"
    );
    let fast_rows = model.select_wave_rows(&wave);
    assert!(
        fast_rows.iter().all(|&r| r >= 2),
        "lowered propose_ms[3] ({fast_p3:.2} ms) must enable speculation on borderline wave, got {fast_rows:?}"
    );

    // Slow completed lazy sampled waves (`25.0 ms`) raise `propose_ms[3]` back
    // up so `select_wave_rows` returns to `[1, 1, 1]`.
    for _ in 0..20 {
        let start = Instant::now();
        model.start_propose_wave(3, start);
        model.complete_propose_wave(start + std::time::Duration::from_millis(25));
    }
    let slow_p3 = model.propose_cost(3);
    assert!(
        slow_p3 > 20.0,
        "slow lazy sampled propose waves must raise propose_ms[3], got {slow_p3:.2}"
    );
    assert_eq!(
        model.select_wave_rows(&wave),
        vec![1, 1, 1],
        "elevated propose_ms[3] ({slow_p3:.2} ms) must return borderline wave to [1, 1, 1]"
    );
}
