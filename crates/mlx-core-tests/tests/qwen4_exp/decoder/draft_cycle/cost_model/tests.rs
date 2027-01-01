use mlx_core::models::qwen4_exp::decoder::draft_cycle::DRAFT_VERIFY_ROWS;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::VERIFY_COST;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::cost_model::*;
use std::time::Duration;
use std::time::Instant;

pub(crate) fn lane(
    kept: [f64; DRAFT_VERIFY_ROWS - 1],
    cap: usize,
    adaptive: bool,
) -> WaveLaneSpec<'static> {
    WaveLaneSpec {
        kept,
        confidence: None,
        cap,
        adaptive,
    }
}

/// `n` adaptive lanes of the same `kept` and `cap`.
pub(crate) fn lanes(
    n: usize,
    kept: [f64; DRAFT_VERIFY_ROWS - 1],
    cap: usize,
) -> Vec<WaveLaneSpec<'static>> {
    (0..n).map(|_| lane(kept, cap, true)).collect()
}

/// `[1, q, q*q, ...]`, built by repeated f32 multiply (not `powi`),
/// matching `MAX_TREE_NODES` (16).
fn geometric(q: f32) -> [f32; 16] {
    let mut estimates = [0.0f32; 16];
    let mut p = 1.0f32;
    for slot in &mut estimates {
        *slot = p;
        p *= q;
    }
    estimates
}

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

    // 1. First direct observation at T=8 initializes prior-free (`alpha = 1.0`)
    //    and pushes T=9..=max_t up to maintain verify_ms[4][T] >= verify_ms[4][T-1];
    //    subsequent observations decay alpha = (1 / count).max(EMA_ALPHA).
    model.observe_verify(l, 8, 500.0);
    assert!((model.verify_cost(l, 8) - 500.0).abs() < 1e-9);
    model.observe_verify(l, 8, 300.0);
    // Second observation uses alpha = 0.5 -> (500 + 300) / 2 = 400.0.
    assert!((model.verify_cost(l, 8) - 400.0).abs() < 1e-9);
    for t in 2..=max_t {
        assert!(
            model.verify_cost(l, t) >= model.verify_cost(l, t - 1),
            "upward EMA must keep monotonic at T={t}: {} < {}",
            model.verify_cost(l, t),
            model.verify_cost(l, t - 1)
        );
    }
    assert!(model.verify_cost(l, 9) >= model.verify_cost(l, 8));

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
    // execute as actual `(L=3, T=9)`. Must update `verify_ms[3][9]` (prior-free
    // on first direct observation), leaving `verify_ms[2][8]` untouched.
    let before_2_8 = model2.verify_cost(2, 8);
    let t0 = Instant::now();
    model2.start_verify_wave(3, 9, t0);
    model2.complete_verify_wave(t0 + Duration::from_millis(90));
    assert!((model2.verify_cost(3, 9) - 90.0).abs() < 1e-9);
    assert_eq!(model2.verify_cost(2, 8), before_2_8);

    // Zero-keep commit (`keep == 0` on all lanes -> no draft taps recorded) still
    // completes and records the executed verify cost accurately; a second
    // `complete_verify_wave` with no active wave is a no-op.
    model2.start_verify_wave(2, 6, t0);
    model2.complete_verify_wave(t0 + Duration::from_millis(80));
    let after_2_6 = model2.verify_cost(2, 6);
    assert!((after_2_6 - 80.0).abs() < 1e-9);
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
    let stale_prior_wave = vec![lane(KEPT_PRIOR, 3, false), lane(adaptive_40, 3, true)];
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
    let observed_wave = vec![
        lane(fixed_record.kept(), 3, false),
        lane(adaptive_40, 3, true),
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
    let mixed_hot_uncertain = vec![
        lane(hot, 3, true),
        lane(hot, 3, true),
        lane(uncertain, 3, true),
        lane(uncertain, 3, true),
    ];
    assert_eq!(
        model.select_wave_rows(&mixed_hot_uncertain),
        vec![4, 4, 1, 1],
        "2 hot + 2 uncertain lanes at L=4 must pick [4, 4, 1, 1]"
    );

    // 2. 4 hot lanes at L=4: picks [4, 4, 4, 4].
    let all_hot = lanes(4, hot, 3);
    assert_eq!(
        model.select_wave_rows(&all_hot),
        vec![4, 4, 4, 4],
        "4 hot lanes at L=4 must pick [4, 4, 4, 4]"
    );

    // 3. 4 dead lanes at L=4: drops to pure AR [1, 1, 1, 1].
    let all_dead = lanes(4, dead, 3);
    assert_eq!(
        model.select_wave_rows(&all_dead),
        vec![1, 1, 1, 1],
        "4 uncertain lanes at L=4 must settle at AR [1, 1, 1, 1]"
    );

    // 4. Fixed-depth lane (`adaptive == false`) stays pinned at `cap + 1`
    //    while adaptive peers allocate raggedly around it and obey per-lane caps.
    let mixed_fixed = vec![
        lane(dead, 3, false),
        lane(hot, 2, true),
        lane(dead, 3, true),
        lane(hot, 3, true),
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
    let four_hot = lanes(4, hot, 3);

    // 2x host-contention / slower-hardware shift on (L=4, T=16) without ever
    // visiting (L=4, T=4): unvisited AR baseline scales symmetrically by 2.0x
    // (bounded only at `PROPAGATE_MAX_RATIO = 8.0`) so high-acceptance lanes
    // stay drafting and NEVER falsely collapse to 1-row `[1, 1, 1, 1]`.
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
            "unvisited AR baseline must stay bounded at <= PROPAGATE_MAX_RATIO prior: got {:.2} vs {:.2}",
            model.verify_cost(4, 4),
            base_ar * PROPAGATE_MAX_RATIO
        );
    }
    assert!(
        (model.verify_cost(4, 4) - base_ar * 2.0).abs() < 1e-6,
        "unvisited AR baseline must scale symmetrically by 2.0x: got {:.2} vs {:.2}",
        model.verify_cost(4, 4),
        base_ar * 2.0
    );

    // Once host contention subsides back to 1x, both (L=4, T=16) and
    // unvisited (L=4, T=4) relax cleanly back to ~1.0x prior with zero undershoot.
    for _ in 0..35 {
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
    let four_moderate = lanes(4, moderate, 3);

    // Baseline: under the cold prior, 4 lanes with 0.75 keep rates pick full 16 rows.
    assert_eq!(model.select_wave_rows(&four_moderate), vec![4, 4, 4, 4]);

    // Sustained true wide-only slowdown (`52 ms` at L=4, T=4 vs `160 ms` at L=4, T=16):
    // once narrow and wide widths are both observed, live OLS detects the steep
    // marginal slope and reduces verify width below 16 rows!
    for _ in 0..8 {
        model.observe_verify(4, 4, base_ar);
        model.observe_verify(4, 16, 160.0);
    }
    assert!(
        (model.verify_cost(4, 4) - base_ar).abs() < 1e-6,
        "directly observed AR baseline must stay at {:.2} ms, got {:.2} ms",
        base_ar,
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
fn m8_wave_cost_model_reaches_8_on_1l_16_on_2l_and_32_on_4l() {
    let model = WaveCostModel::new();
    let hot = [0.98, 0.96, 0.95, 0.94, 0.92, 0.90, 0.88];

    // 1L reaches full M=8 (1 anchor + 7 proposals).
    let one_hot = lanes(1, hot, 7);
    assert_eq!(model.select_wave_rows(&one_hot), vec![8]);

    // 2L reaches [8, 8] = 16 total rows.
    let two_hot = lanes(2, hot, 7);
    assert_eq!(model.select_wave_rows(&two_hot), vec![8, 8]);

    // 4L adaptive with cap=7 reaches Metal's lifted max_wave_rows (32 = [8, 8, 8, 8]).
    let four_hot = lanes(4, hot, 7);
    let chosen_4l = model.select_wave_rows(&four_hot);
    assert_eq!(chosen_4l.iter().sum::<usize>(), model.max_wave_rows());
    assert_eq!(chosen_4l, vec![8, 8, 8, 8]);

    // 4L fixed with cap=7 keeps full [8, 8, 8, 8] = 32 total rows.
    let four_fixed: Vec<_> = (0..4).map(|_| lane(hot, 7, false)).collect();
    let fixed_4l = model.select_wave_rows(&four_fixed);
    assert_eq!(fixed_4l.iter().sum::<usize>(), model.max_wave_rows());
    assert_eq!(fixed_4l, vec![8, 8, 8, 8]);
}

#[test]
fn fast_metal_narrow_observations_do_not_inflate_tree_slope_or_lock_at_t2() {
    let estimates = geometric(0.80);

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
    let moderate = geometric(0.72);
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

    // Simulate narrow observations at T=5..6 on M5 Max 35B curve
    // (`verify(T) = 13.8 + 0.65 * T`, `propose = 2.0 ms` -> true base=15.8, slope=0.65).
    let live_verify = |t: usize| 13.8 + 0.65 * (t as f64);
    assert_eq!(model.tree_explore_hint(16), TreeExploreHint::None);
    for t in [5usize, 5] {
        model.observe_propose(1, 2.0);
        model.observe_verify(1, t, live_verify(t));
    }
    // At obs=2 with span=0 (<4), exploration widens to AtLeast(5 + 4 = 9).
    assert_eq!(model.tree_explore_hint(16), TreeExploreHint::AtLeast(9));
    model.observe_propose(1, 2.0);
    model.observe_verify(1, 9, live_verify(9));
    // Cycles 3..4 run normally without probing.
    assert_eq!(model.tree_explore_hint(16), TreeExploreHint::None);
    for t in [7usize, 8] {
        model.observe_propose(1, 2.0);
        model.observe_verify(1, t, live_verify(t));
    }
    // At obs=5, max_t=9 still has only 1 sample -> probes AtLeast(9) once more.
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

    // High-confidence cluster at cap (T=15..16, min_t >= 11) probes straight
    // down via AtMost(8) at obs=2 for a clean span >= 6 comparison.
    let mut high_conf = WaveCostModel::with_moe(256, 8);
    for t in [16usize, 15] {
        high_conf.observe_propose(1, 2.0);
        high_conf.observe_verify(1, t, live_verify(t));
    }
    assert_eq!(high_conf.tree_explore_hint(16), TreeExploreHint::AtMost(8));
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
    ] {
        let chosen = compact.select_wave_rows(&lanes(3, kept, 7));
        assert!(
            chosen.iter().all(|&r| (4..=6).contains(&r)),
            "compact 35B L=3 at kept={kept:?} must pick rows in 4..=6 (depth 3..=5), got {chosen:?}"
        );
    }
    // With strong tail survival (`0.90` at depth >= 2) and lifted 32-row Metal
    // ceiling, 3-lane compact 35B expands cleanly up to `[8, 8, 8]` (24 rows).
    let strong_tail = [0.60, 0.58, 0.90, 0.90, 0.90, 0.90, 0.90];
    let chosen_tail = compact.select_wave_rows(&lanes(3, strong_tail, 7));
    assert!(
        chosen_tail.iter().all(|&r| (4..=8).contains(&r)),
        "compact 35B L=3 at strong_tail must pick rows in 4..=8, got {chosen_tail:?}"
    );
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
    // Unvisited verify_ms slots are also monotonic across the entire L=3 row.
    for t in 2..=(3 * MAX_ROWS_PER_LANE).min(MAX_WAVE_ROWS) {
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
    let wave = lanes(3, moderate, 7);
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
    let wave = lanes(3, borderline, 7);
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
    let wave = lanes(3, borderline, 7);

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

#[test]
fn context_buckets_prevent_2k_to_40k_cross_contamination() {
    let mut model = WaveCostModel::with_moe(256, 8);
    assert_eq!(tree_ctx_bucket(0), 0);
    assert_eq!(tree_ctx_bucket(2048), 0);
    assert_eq!(tree_ctx_bucket(2049), 1);
    assert_eq!(tree_ctx_bucket(16_384), 1);
    assert_eq!(tree_ctx_bucket(16_385), 2);
    assert_eq!(tree_ctx_bucket(40_000), 2);

    // Converge bucket 0 (dense <= 2K) on a very flat short-context curve:
    // verify(T) = 14.0 + 0.35 * T, propose = 2.0 ms.
    for _ in 0..8 {
        model.observe_propose(1, 2.0);
        model.observe_verify_ctx(1, 6, 16.1, 1_500);
        model.observe_verify_ctx(1, 14, 18.9, 1_500);
    }
    let fit_2k = model.fit_tree_cost_model_for_ctx(1_500);
    assert!(
        (fit_2k.slope_ms - 0.35).abs() < 0.05,
        "2K bucket should fit flat ~0.35 ms/node slope, got {fit_2k:?}"
    );

    // Entering a 40K-context turn (bucket 2) must start completely clean on
    // the 0.060 sparse-long prior — ZERO contamination from the 2K bucket!
    let cold_40k = model.fit_tree_cost_model_for_ctx(40_000);
    assert!(
        (cold_40k.slope_ms / cold_40k.base_ms - COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_LONG).abs()
            < 1e-6,
        "40K bucket must start on 0.060 prior ratio without 2K contamination, got {cold_40k:?}"
    );
    // Mid-context bucket (8K) uses 0.045 prior cleanly.
    let cold_8k = model.fit_tree_cost_model_for_ctx(8_000);
    assert!(
        (cold_8k.slope_ms / cold_8k.base_ms - COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_MID).abs()
            < 1e-6,
        "8K bucket must start on 0.045 prior ratio, got {cold_8k:?}"
    );

    // Recording 40K observations must never alter bucket 0's converged 2K fit.
    for _ in 0..4 {
        model.observe_verify_ctx(1, 8, 36.0, 40_000);
        model.observe_verify_ctx(1, 14, 48.0, 40_000);
    }
    let fit_40k = model.fit_tree_cost_model_for_ctx(40_000);
    assert!(
        (fit_40k.slope_ms - 2.0).abs() < 0.1,
        "40K bucket should fit live ~2.0 ms/node slope, got {fit_40k:?}"
    );
    let fit_2k_after = model.fit_tree_cost_model_for_ctx(1_500);
    assert!(
        (fit_2k_after.slope_ms - fit_2k.slope_ms).abs() < 1e-9,
        "40K observations must never contaminate 2K bucket: before={fit_2k:?} after={fit_2k_after:?}"
    );
}

#[test]
fn steep_40k_prior_selects_compact_tree_instead_of_oversized_14_to_16() {
    let model = WaveCostModel::with_moe(256, 8);
    let dense_cold = model.fit_tree_cost_model_for_ctx(1_024);
    let long_cold = model.fit_tree_cost_model_for_ctx(40_000);

    // Realistic bushy/high-confidence estimates (q = 0.82 geometric):
    // Old flat 0.026 dense prior picks T=12..14, whereas the 40K 0.060
    // sparse-long prior picks compact T=8..9.
    let est = geometric(0.82);
    let t_dense = dense_cold.choose_tree_size(&est);
    let t_40k = long_cold.choose_tree_size(&est);
    assert!(
        t_dense >= 12,
        "dense 0.026 prior should pick wide T >= 12 on q=0.82, got {t_dense}"
    );
    assert!(
        (8..=9).contains(&t_40k),
        "40K 0.060 sparse-long prior must pick compact T in 8..=9 instead of 14..16, got {t_40k} ({long_cold:?})"
    );
}

#[test]
fn per_bucket_exploration_probes_at_most_8_when_min_t_ge_11_and_respects_floor_and_shift() {
    let mut model = WaveCostModel::with_moe(256, 8);
    let ctx = 40_000;

    // 1. High-cluster observations at T=14..15 in 40K bucket probe AtMost(8) at obs=2.
    assert_eq!(
        model.tree_explore_hint_for_ctx(16, ctx),
        TreeExploreHint::None
    );
    model.observe_verify_ctx(1, 14, 46.0, ctx);
    assert_eq!(
        model.tree_explore_hint_for_ctx(16, ctx),
        TreeExploreHint::None
    );
    model.observe_verify_ctx(1, 15, 48.0, ctx);
    assert_eq!(
        model.tree_explore_hint_for_ctx(16, ctx),
        TreeExploreHint::AtMost(8),
        "min_t=14 >= 11 at obs=2 must probe AtMost(8) for span >= 6 comparison"
    );
    // Bucket 0 remains independent (0 obs -> None).
    assert_eq!(
        model.tree_explore_hint_for_ctx(16, 1000),
        TreeExploreHint::None
    );

    // Execute probe at T=8 (obs=3 -> None), then obs=4 (None), then obs=5 probes endpoint with count < 2.
    model.observe_verify_ctx(1, 8, 34.0, ctx);
    assert_eq!(
        model.tree_explore_hint_for_ctx(16, ctx),
        TreeExploreHint::None
    );
    model.observe_verify_ctx(1, 10, 38.0, ctx);
    assert_eq!(
        model.tree_explore_hint_for_ctx(16, ctx),
        TreeExploreHint::None
    );
    model.observe_verify_ctx(1, 10, 38.0, ctx);
    assert_eq!(
        model.tree_explore_hint_for_ctx(16, ctx),
        TreeExploreHint::AtLeast(15),
        "at obs=5 with span=7 and obs_count[15]==1, probes AtLeast(15)"
    );
    model.observe_verify_ctx(1, 15, 48.0, ctx);
    model.observe_verify_ctx(1, 10, 38.0, ctx);
    model.observe_verify_ctx(1, 10, 38.0, ctx);
    assert_eq!(
        model.tree_explore_hint_for_ctx(16, ctx),
        TreeExploreHint::AtMost(8),
        "at obs=8 with obs_count[8]==1, probes AtMost(8) to reach full OLS weight"
    );
    model.observe_verify_ctx(1, 8, 34.0, ctx);
    let fit = model.fit_tree_cost_model_for_ctx(ctx);
    assert!(
        (fit.slope_ms - 2.0).abs() < 0.05,
        "converged 40K OLS must lock onto 2.0 ms/node, got {fit:?}"
    );

    // 2. OLS slope floor >= 0.40 * prior_slope prevents flat/negative noise collapse.
    let mut noisy = WaveCostModel::with_moe(256, 8);
    for _ in 0..3 {
        noisy.observe_propose(1, 2.0);
        noisy.observe_verify_ctx(1, 8, 36.0, ctx);
        noisy.observe_verify_ctx(1, 14, 35.0, ctx); // inverted noise!
    }
    let noisy_fit = noisy.fit_tree_cost_model_for_ctx(ctx);
    let expected_t_bar = 11.0;
    let expected_total_bar = 35.5 + 2.0;
    let prior_base =
        expected_total_bar / (1.0 + COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_LONG * expected_t_bar);
    let prior_slope = prior_base * COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_LONG;
    let expected_floor = (prior_slope * 0.40).max(0.05);
    assert!(
        noisy_fit.slope_ms + 1e-6 >= expected_floor,
        "OLS slope must not collapse below 0.40 * prior_slope ({expected_floor:.3}), got {noisy_fit:?}"
    );

    // 3. >35% regime shift within a bucket resets stale EMAs cleanly and re-enables exploration.
    let mut shifted = WaveCostModel::with_moe(256, 8);
    for _ in 0..5 {
        shifted.observe_propose(1, 2.0);
        shifted.observe_verify_ctx(1, 8, 22.0, ctx);
        shifted.observe_verify_ctx(1, 14, 28.0, ctx);
    }
    assert!((shifted.fit_tree_cost_model_for_ctx(ctx).slope_ms - 1.0).abs() < 0.05);
    // Sudden +80% latency jump (e.g. context grew from 20K -> 100K inside bucket 2).
    shifted.observe_verify_ctx(1, 14, 52.0, ctx);
    let after_shift = shifted.fit_tree_cost_model_for_ctx(ctx);
    assert!(
        (after_shift.slope_ms / after_shift.base_ms - COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_LONG)
            .abs()
            < 1e-6,
        ">35% shift must reset stale bucket EMAs back to calibrated prior ratio, got {after_shift:?}"
    );
    // One more observation triggers fresh exploration at obs=2!
    shifted.observe_verify_ctx(1, 14, 52.0, ctx);
    assert_eq!(
        shifted.tree_explore_hint_for_ctx(16, ctx),
        TreeExploreHint::AtMost(8)
    );

    // 4. Alternating exploratory widths on a stable steep curve (8 -> 20ms,
    //    14 -> 40ms) must NOT trigger spurious shift resets and must converge
    //    to the true 20/6 = 3.333 ms/node slope.
    let mut steep = WaveCostModel::with_moe(256, 8);
    steep.observe_propose(1, 2.0);
    for _ in 0..3 {
        steep.observe_verify_ctx(1, 8, 20.0, ctx);
        steep.observe_verify_ctx(1, 14, 40.0, ctx);
    }
    let steep_fit = steep.fit_tree_cost_model_for_ctx(ctx);
    assert!(
        (steep_fit.slope_ms - (20.0 / 6.0)).abs() < 0.05,
        "steep curve alternating widths must converge to 3.333 ms/node without reset ping-pong, got {steep_fit:?}"
    );
}

#[test]
fn bucket3_long_context_isolated_from_bucket2_and_allows_flatter_ols_fit() {
    assert_eq!(NUM_TREE_CTX_BUCKETS, 4);
    assert_eq!(tree_ctx_bucket(TREE_CTX_SPARSE_LONG_MAX), 2);
    assert_eq!(tree_ctx_bucket(TREE_CTX_SPARSE_LONG_MAX + 1), 3);
    assert_eq!(tree_ctx_bucket(100_000), 3);
    assert_eq!(tree_ctx_bucket(200_000), 3);

    let mut model = WaveCostModel::with_moe(256, 8);

    // Converge Bucket 2 (40K) on a steep 2.0 ms/node curve.
    for _ in 0..6 {
        model.observe_propose(1, 2.0);
        model.observe_verify_ctx(1, 8, 36.0, 40_000);
        model.observe_verify_ctx(1, 14, 48.0, 40_000);
    }
    let fit_40k = model.fit_tree_cost_model_for_ctx(40_000);
    assert!(
        (fit_40k.slope_ms - 2.0).abs() < 0.05,
        "40K Bucket 2 should fit 2.0 ms/node, got {fit_40k:?}"
    );

    // Entering Bucket 3 (> 65_536, e.g. 128K) starts cleanly on its 0.055
    // prior ratio with zero contamination from Bucket 2.
    let cold_128k = model.fit_tree_cost_model_for_ctx(128_000);
    assert!(
        (cold_128k.slope_ms / cold_128k.base_ms - COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_XLONG)
            .abs()
            < 1e-6,
        "128K Bucket 3 must start on 0.055 prior ratio without Bucket 2 contamination, got {cold_128k:?}"
    );
    // Bucket 3 exploration starts independently of Bucket 2's observation count.
    assert_eq!(
        model.tree_explore_hint_for_ctx(16, 128_000),
        TreeExploreHint::None
    );

    // Record a flatter optimized long-context curve in Bucket 3 (slope = 0.40 ms/node,
    // below Bucket 2's 0.40 * prior_slope ≈ 0.48 ms/node floor, above Bucket 3's
    // 0.25 * prior_slope ≈ 0.30 ms/node floor).
    for _ in 0..4 {
        model.observe_verify_ctx(1, 8, 32.0, 128_000);
        model.observe_verify_ctx(1, 14, 34.4, 128_000);
    }
    let fit_128k = model.fit_tree_cost_model_for_ctx(128_000);
    assert!(
        (fit_128k.slope_ms - 0.40).abs() < 0.05,
        "128K Bucket 3 must adapt freely to flat 0.40 ms/node slope via 0.25 floor, got {fit_128k:?}"
    );

    // Bucket 3 observations must never contaminate Bucket 2's converged 40K fit.
    let fit_40k_after = model.fit_tree_cost_model_for_ctx(40_000);
    assert!(
        (fit_40k_after.slope_ms - fit_40k.slope_ms).abs() < 1e-9,
        "128K Bucket 3 observations must not contaminate Bucket 2: before={fit_40k:?} after={fit_40k_after:?}"
    );

    // Inverted noise in Bucket 3 still respects the 0.25 * prior_slope floor.
    let mut noisy = WaveCostModel::with_moe(256, 8);
    for _ in 0..3 {
        noisy.observe_propose(1, 2.0);
        noisy.observe_verify_ctx(1, 8, 36.0, 150_000);
        noisy.observe_verify_ctx(1, 14, 35.0, 150_000);
    }
    let noisy_fit = noisy.fit_tree_cost_model_for_ctx(150_000);
    let expected_t_bar = 11.0;
    let expected_total_bar = 35.5 + 2.0;
    let prior_base =
        expected_total_bar / (1.0 + COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_XLONG * expected_t_bar);
    let prior_slope = prior_base * COMPACT_METAL_TREE_SLOPE_RATIO_SPARSE_XLONG;
    let expected_floor = (prior_slope * 0.25).max(0.05);
    assert!(
        (noisy_fit.slope_ms - expected_floor).abs() < 1e-6,
        "Bucket 3 noisy OLS slope must clamp to 0.25 * prior_slope ({expected_floor:.4}), got {noisy_fit:?}"
    );
}

#[test]
fn cuda_compact_35b_prior_no_clamp_collapse_and_reaches_32_rows() {
    use mlx_core::models::qwen4_exp::decoder::lanes::{
        VERIFY_LANE_MAX_TOTAL_ROWS, VERIFY_LANE_MAX_TOTAL_ROWS_METAL,
        verify_lane_max_total_rows_for,
    };

    assert_eq!(VERIFY_LANE_MAX_TOTAL_ROWS, 32);
    assert_eq!(VERIFY_LANE_MAX_TOTAL_ROWS_METAL, 32);
    assert_eq!(verify_lane_max_total_rows_for(true), 32);
    assert_eq!(verify_lane_max_total_rows_for(false), 32);

    let mut cuda_model = WaveCostModel::with_moe_cuda(256, 8);
    assert_eq!(cuda_model.max_wave_rows(), 32);
    // Cold prior: base = 26.0 + 3.5*(L-1), slope = 1.7 ms/row.
    assert!((cuda_model.verify_cost(1, 1) - 27.7).abs() < 1e-6);
    assert!((cuda_model.verify_cost(4, 4) - 43.3).abs() < 1e-6);
    assert!((cuda_model.verify_cost(4, 16) - 63.7).abs() < 1e-6);
    assert!((cuda_model.verify_cost(4, 32) - 90.9).abs() < 1e-6);

    // 4 hot lanes on CUDA with cap=7 reach full 32 total rows ([8, 8, 8, 8])!
    let hot = [0.98, 0.96, 0.95, 0.94, 0.92, 0.90, 0.88];
    let four_hot = lanes(4, hot, 7);
    let chosen_cuda = cuda_model.select_wave_rows(&four_hot);
    assert_eq!(chosen_cuda, vec![8, 8, 8, 8]);
    assert_eq!(chosen_cuda.iter().sum::<usize>(), 32);

    // 4 fixed lanes on CUDA with cap=7 also keep full [8, 8, 8, 8] = 32 rows.
    let four_fixed: Vec<_> = (0..4).map(|_| lane(hot, 7, false)).collect();
    assert_eq!(cuda_model.select_wave_rows(&four_fixed), vec![8, 8, 8, 8]);

    // Real CUDA long-context observation (`85 ms` at L=4, T=16, never visiting T=4):
    // must scale unvisited `verify_ms[4][4]` symmetrically (no 1.35x clamp collapse!).
    let moderate = [0.65, 0.62, 0.60, 0.58, 0.55, 0.52, 0.50];
    let four_mod = lanes(4, moderate, 7);
    for _ in 0..10 {
        cuda_model.observe_verify(4, 16, 85.0);
    }
    assert!((cuda_model.verify_cost(4, 16) - 85.0).abs() < 1e-6);
    let chosen_after = cuda_model.select_wave_rows(&four_mod);
    assert!(
        chosen_after.iter().all(|&r| r >= 2),
        "CUDA L=4 at 85ms must NOT collapse moderate lanes to [1,1,1,1], got {chosen_after:?}"
    );

    // Even starting from Metal compact prior (`15.7 + 2.5*(L-1) + 0.55*T`, where
    // 85ms at T=16 is ~2.66x prior!), PROPAGATE_MAX_RATIO = 8.0 + prior-free init
    // scales unvisited AR baseline symmetrically so lanes never collapse to [1; 4].
    let mut metal_shifted = WaveCostModel::with_moe(256, 8);
    metal_shifted.observe_verify(4, 16, 85.0);
    assert!((metal_shifted.verify_cost(4, 16) - 85.0).abs() < 1e-6);
    let ratio = 85.0 / prior_verify_ms_for(4, 16, 256, 8);
    let expected_ar = prior_verify_ms_for(4, 4, 256, 8) * ratio;
    assert!(
        (metal_shifted.verify_cost(4, 4) - expected_ar).abs() < 1e-6,
        "unvisited AR must scale symmetrically without 1.35x pinning: got {:.2} vs {:.2}",
        metal_shifted.verify_cost(4, 4),
        expected_ar
    );
    let chosen_shifted = metal_shifted.select_wave_rows(&four_mod);
    assert!(
        chosen_shifted.iter().all(|&r| r >= 2),
        "3x slower hardware observation must not collapse wave to [1; 4], got {chosen_shifted:?}"
    );
}

#[test]
fn multilane_context_buckets_isolate_2k_80k_150k_waves() {
    let mut model = WaveCostModel::with_moe_cuda(256, 8);
    let moderate = [0.65, 0.62, 0.60, 0.58, 0.55, 0.52, 0.50];
    let four_mod = lanes(4, moderate, 7);

    // Train Bucket 0 (<=2K) with fast short-context timings via timer API.
    let t0 = Instant::now();
    for _ in 0..6 {
        model.start_verify_wave_ctx(4, 8, 1_500, t0);
        model.complete_verify_wave(t0 + Duration::from_millis(38));
        model.start_verify_wave_ctx(4, 24, 1_500, t0);
        model.complete_verify_wave(t0 + Duration::from_millis(62));
    }
    assert!((model.verify_cost_for_ctx(4, 8, 1_500) - 38.0).abs() < 0.5);
    assert!((model.verify_cost_for_ctx(4, 24, 1_500) - 62.0).abs() < 0.5);

    // Bucket 3 (>64K, e.g. 80K / 150K) is still completely clean on cold prior!
    let cold_80k_t4 = model.verify_cost_for_ctx(4, 4, 80_000);
    assert!((cold_80k_t4 - 43.3).abs() < 1e-6);

    // Observe slow long-context 80K/150K timings (`95ms` at T=8, `140ms` at T=24):
    // must NOT contaminate Bucket 0 (`2K`) and must NOT collapse 80K/150K waves to [1; 4]!
    for _ in 0..6 {
        model.start_verify_wave_ctx(4, 8, 80_000, t0);
        model.complete_verify_wave(t0 + Duration::from_millis(95));
        model.start_verify_wave_ctx(4, 24, 150_000, t0);
        model.complete_verify_wave(t0 + Duration::from_millis(140));
    }
    assert!(
        (model.verify_cost_for_ctx(4, 8, 1_500) - 38.0).abs() < 0.5,
        "Bucket 3 observations must never contaminate Bucket 0"
    );
    assert!(
        (model.verify_cost_for_ctx(4, 24, 150_000) - 140.0).abs() < 0.5,
        "Bucket 3 must track 150K latency independently"
    );
    let chosen_150k = model.select_wave_rows_for_ctx(&four_mod, 150_000);
    assert!(
        chosen_150k.iter().all(|&r| r >= 2),
        "150K wave must stay speculating without cross-bucket collapse, got {chosen_150k:?}"
    );
}

#[test]
fn solo_cuda_next_verify_rows_does_not_require_flash_next_0637_threshold() {
    use mlx_core::models::qwen4_exp::decoder::draft_cycle::{DraftRecord, next_verify_rows};

    // With Flash-Next's hardcoded VERIFY_COST, p0 = 0.45 collapses to 1 row
    // (break-even is p0 > 0.637).
    let record_45 = DraftRecord::with_kept([0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(next_verify_rows(None, &record_45, 8), 1);

    // On CUDA Qwen4-35B-A3B (base=26.0, slope=1.7, propose=5.039 -> break-even ~0.305),
    // p0 = 0.45 cleanly speculates (`rows == 2`)!
    let mut cuda_model = WaveCostModel::with_moe_cuda(256, 8);
    assert_eq!(
        cuda_model.next_verify_rows_for_ctx(None, &record_45, 8, 1_024),
        2,
        "CUDA 35B solo rule must verify 1 draft at p0=0.45 instead of requiring p0 > 0.637"
    );

    // Truly dead drafts still drop cleanly to 1 row.
    let dead = DraftRecord::with_kept([0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        cuda_model.next_verify_rows_for_ctx(None, &dead, 8, 1_024),
        1
    );

    // Observing fast live L=1 timings in Bucket 2 (40K) leaves Bucket 0 untouched
    // and keeps solo speculation active.
    for _ in 0..4 {
        cuda_model.observe_verify_ctx(1, 1, 35.0, 40_000);
        cuda_model.observe_verify_ctx(1, 5, 42.0, 40_000);
    }
    assert!(
        (cuda_model.verify_cost_for_ctx(1, 1, 1_024) - 27.7).abs() < 1e-6,
        "Bucket 2 solo observations must not alter Bucket 0"
    );
    assert_eq!(
        cuda_model.next_verify_rows_for_ctx(None, &record_45, 8, 40_000),
        2
    );
}

#[test]
fn interior_single_sample_spike_does_not_create_cliff_or_collapse_wave() {
    let mut model = WaveCostModel::with_moe_cuda(256, 8);
    // Clean endpoints at T=8 (50ms) and T=16 (66ms), count=4 each (`fit_weight == 1.0`).
    for _ in 0..4 {
        model.observe_verify_ctx(4, 8, 50.0, 40_000);
        model.observe_verify_ctx(4, 16, 66.0, 40_000);
    }
    // Single noisy WDDM/KV-grow stall at interior width T=10 (180ms, count=1).
    model.observe_verify_ctx(4, 10, 180.0, 40_000);

    let c8 = model.effective_verify_cost_for_ctx(4, 8, 40_000);
    let c10 = model.effective_verify_cost_for_ctx(4, 10, 40_000);
    let c16 = model.effective_verify_cost_for_ctx(4, 16, 40_000);
    assert!(
        c10 < 90.0 && c16 < 90.0,
        "1-sample interior stall at T=10 must NOT punch a 180ms cliff or drag T=16 up: c8={c8:.2}, c10={c10:.2}, c16={c16:.2}"
    );
    assert!(
        c8 <= c10 && c10 <= c16,
        "effective verify curve must stay monotonic: c8={c8:.2}, c10={c10:.2}, c16={c16:.2}"
    );

    // Moderate sampled 4-lane wave must stay speculating rather than collapsing to [1; 4].
    let moderate = [0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30];
    let chosen = model.select_wave_rows_for_ctx(&lanes(4, moderate, 7), 40_000);
    assert!(
        chosen.iter().all(|&r| r >= 2),
        "single interior stall must NOT collapse moderate L=4 wave to [1; 4], got {chosen:?}"
    );
}

#[test]
fn narrow_span_unobserved_ar_does_not_extrapolate_far_below_prior_or_collapse() {
    let mut model = WaveCostModel::with_moe_cuda(256, 8);
    // Verify CUDA cold propose prior: 6.0 + 0.8 * (L - 1).
    assert!((model.propose_cost(1) - 6.0).abs() < 1e-9);
    assert!((model.propose_cost(4) - 8.4).abs() < 1e-9);
    assert!((prior_propose_ms_for_backend(4, true) - 8.4).abs() < 1e-9);
    assert!((prior_propose_ms_for_backend(4, false) - prior_propose_ms(4)).abs() < 1e-9);

    // Narrow span=3 at wide widths (T=11: 62ms, T=14: 86ms) with AR (T=4) never observed:
    // raw OLS slope = 8.0 ms/row would drag extrapolated row[4] down toward ~36ms and
    // collapse moderate L=4 waves to [1; 4]. Anchored AR floor + narrow-span attenuation
    // must keep extrapolated AR realistic and preserve speculation.
    for _ in 0..3 {
        model.observe_verify_ctx(4, 11, 62.0, 40_000);
        model.observe_verify_ctx(4, 14, 86.0, 40_000);
    }
    let ar_est = model.effective_verify_cost_for_ctx(4, 4, 40_000);
    let prior_ar_scaled = 74.0
        * (prior_verify_ms_for_backend(4, 4, 256, 8, true)
            / (0.5
                * (prior_verify_ms_for_backend(4, 11, 256, 8, true)
                    + prior_verify_ms_for_backend(4, 14, 256, 8, true))));
    assert!(
        ar_est >= prior_ar_scaled * 0.80 - 1e-6,
        "unobserved AR extrapolation ({ar_est:.2}ms) must stay >= 80% of scaled prior AR ({:.2}ms)",
        prior_ar_scaled * 0.80
    );

    let moderate = [0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30];
    let chosen = model.select_wave_rows_for_ctx(&lanes(4, moderate, 7), 40_000);
    assert!(
        chosen.iter().all(|&r| r >= 2),
        "narrow-span noisy wide observations must NOT collapse moderate L=4 wave to [1; 4], got {chosen:?}"
    );
}

#[test]
fn wave_ctx_buckets_isolate_70k_to_120k_and_prevent_depth7_lockin() {
    assert_eq!(NUM_TREE_CTX_BUCKETS, 4);
    assert_eq!(NUM_WAVE_CTX_BUCKETS, 6);
    assert_eq!(wave_ctx_bucket(0), 0);
    assert_eq!(wave_ctx_bucket(2_048), 0);
    assert_eq!(wave_ctx_bucket(2_049), 1);
    assert_eq!(wave_ctx_bucket(16_384), 1);
    assert_eq!(wave_ctx_bucket(16_385), 2);
    assert_eq!(wave_ctx_bucket(65_536), 2);
    assert_eq!(wave_ctx_bucket(65_537), 3);
    assert_eq!(wave_ctx_bucket(70_000), 3);
    assert_eq!(wave_ctx_bucket(WAVE_CTX_96K_MAX), 3);
    assert_eq!(wave_ctx_bucket(WAVE_CTX_96K_MAX + 1), 4);
    assert_eq!(wave_ctx_bucket(120_000), 4);
    assert_eq!(wave_ctx_bucket(WAVE_CTX_128K_MAX), 4);
    assert_eq!(wave_ctx_bucket(WAVE_CTX_128K_MAX + 1), 5);
    assert_eq!(wave_ctx_bucket(180_000), 5);

    // Repro of the 70K -> 120K L=2 depth-7 lock-in:
    // 1. Train T=13..=16 at 70K (bucket 3) at ~70..76ms.
    let mut model = WaveCostModel::with_moe(256, 8);
    for _ in 0..3 {
        model.observe_verify_ctx(2, 13, 70.0, 70_000);
        model.observe_verify_ctx(2, 14, 72.0, 70_000);
        model.observe_verify_ctx(2, 15, 74.0, 70_000);
        model.observe_verify_ctx(2, 16, 76.0, 70_000);
    }

    // 2. Context climbs to 105K..120K (bucket 4): T=10..=12 cost 95..105ms.
    for _ in 0..3 {
        model.observe_verify_ctx(2, 10, 95.0, 105_000);
        model.observe_verify_ctx(2, 11, 100.0, 112_000);
        model.observe_verify_ctx(2, 12, 105.0, 120_000);
    }

    // Effective verify cost at 120K must have STRICTLY POSITIVE marginal cost
    // above T=12 (never a 0 ms flat shelf poisoned by 70K's T=13..16 EMAs).
    for t in 13..=16 {
        let prev = model.effective_verify_cost_for_ctx(2, t - 1, 120_000);
        let curr = model.effective_verify_cost_for_ctx(2, t, 120_000);
        assert!(
            curr > prev + 0.25,
            "120K L=2 marginal cost at T={t} must be strictly positive (no flat shelf): prev={prev:.3}, curr={curr:.3}"
        );
    }

    // Moderate-tail 2-lane wave must NOT lock into T=16 ([8, 8]) at 120K.
    let moderate_tail = [0.75, 0.70, 0.60, 0.45, 0.30, 0.20, 0.10];
    let chosen = model.select_wave_rows_sunk_for_ctx(&lanes(2, moderate_tail, 7), 120_000);
    let total: usize = chosen.iter().sum();
    assert!(
        total < 16,
        "120K L=2 wave must NOT lock into [8, 8] (T=16), got {chosen:?}"
    );
}

#[test]
fn same_bucket_135k_to_180k_drift_invalidates_stale_wider_and_decays_old_cells() {
    let mut model = WaveCostModel::with_moe(256, 8);

    // 1. Inside unbounded bucket 5 (> 128K), observe T=14..=16 at 135K (~74..78ms).
    for _ in 0..3 {
        model.observe_verify_ctx(2, 14, 74.0, 135_000);
        model.observe_verify_ctx(2, 15, 76.0, 135_000);
        model.observe_verify_ctx(2, 16, 78.0, 135_000);
    }

    // Even after a SINGLE narrower higher observation (T=12 at 104ms, 180K)
    // before 2-hit stale invalidation triggers, the positive marginal slope
    // floor ensures strictly positive marginal cost above T=12 (no 0 ms shelf).
    model.observe_verify_ctx(2, 12, 104.0, 180_000);
    for t in 13..=16 {
        let prev = model.effective_verify_cost_for_ctx(2, t - 1, 180_000);
        let curr = model.effective_verify_cost_for_ctx(2, t, 180_000);
        assert!(
            curr > prev + 0.10,
            "180K L=2 single-hit inversion must still enforce strictly positive marginal cost at T={t}: prev={prev:.3}, curr={curr:.3}"
        );
    }

    // 2. Confirmed narrower slower observations (T=10..=12 at 96..104ms, 180K)
    //    invalidate the frozen stale T=14..=16 cells so T=13..=16 extrapolate
    //    cleanly above 104ms and never lock into [8, 8].
    for _ in 0..2 {
        model.observe_verify_ctx(2, 10, 96.0, 180_000);
        model.observe_verify_ctx(2, 11, 100.0, 180_000);
        model.observe_verify_ctx(2, 12, 104.0, 180_000);
    }
    let c12 = model.effective_verify_cost_for_ctx(2, 12, 180_000);
    let c16 = model.effective_verify_cost_for_ctx(2, 16, 180_000);
    assert!(
        c16 > c12 + 1.0,
        "after stale-wider invalidation at 180K, c16 ({c16:.2}) must rise strictly above c12 ({c12:.2})"
    );
    let moderate_tail = [0.75, 0.70, 0.60, 0.45, 0.30, 0.20, 0.10];
    let chosen = model.select_wave_rows_sunk_for_ctx(&lanes(2, moderate_tail, 7), 180_000);
    assert!(
        chosen.iter().sum::<usize>() < 16,
        "same-bucket 135K->180K drift must NOT lock into [8, 8], got {chosen:?}"
    );

    // 3. Abrupt >=35% shift on an established cell resets the lane row cleanly
    //    (including the triggering cell itself) so subsequent samples in the new
    //    regime do NOT repeatedly erase fresh narrow probes.
    let mut shifted = WaveCostModel::with_moe(256, 8);
    for _ in 0..3 {
        shifted.observe_verify_ctx(2, 12, 100.0, 140_000);
        shifted.observe_verify_ctx(2, 16, 106.0, 140_000);
    }
    shifted.observe_verify_ctx(2, 12, 200.0, 180_000); // +100% >= 35%
    assert!(
        (shifted.verify_cost_for_ctx(2, 12, 180_000) - 200.0).abs() < 1e-6,
        "shift reset must snap triggering cell to new regime immediately, got {:.2}",
        shifted.verify_cost_for_ctx(2, 12, 180_000)
    );
    assert!(
        shifted.effective_verify_cost_for_ctx(2, 16, 180_000)
            > shifted.effective_verify_cost_for_ctx(2, 12, 180_000) + 1.0,
        "abrupt >=35% shift must invalidate stale sibling T=16 immediately"
    );
    // Fresh narrow probe T=8 (160ms) must survive subsequent 200ms observations at T=12.
    shifted.observe_verify_ctx(2, 8, 160.0, 180_000);
    shifted.observe_verify_ctx(2, 12, 200.0, 180_000);
    shifted.observe_verify_ctx(2, 8, 160.0, 180_000);
    shifted.observe_verify_ctx(2, 12, 200.0, 180_000);
    assert!(
        (shifted.verify_cost_for_ctx(2, 8, 180_000) - 160.0).abs() < 1e-6,
        "fresh narrow probe T=8 must NOT be erased by repeated samples at new 200ms regime, got {:.2}",
        shifted.verify_cost_for_ctx(2, 8, 180_000)
    );

    // 4. Isolated spikes separated by a normal wider wave must NOT accumulate
    //    `stale_inversion_hits` or erase a valid interior wider width, whereas
    //    two consecutive inverting waves DO invalidate stale T=16.
    let mut non_consec = WaveCostModel::with_moe(256, 8);
    let mut consec = WaveCostModel::with_moe(256, 8);
    for m in [&mut non_consec, &mut consec] {
        for _ in 0..3 {
            m.observe_verify_ctx(3, 16, 76.0, 140_000);
            m.observe_verify_ctx(3, 20, 84.0, 140_000);
        }
    }
    non_consec.observe_verify_ctx(3, 10, 96.0, 140_000); // isolated spike 1 -> hits[16] = 1
    non_consec.observe_verify_ctx(3, 20, 84.0, 140_000); // normal wider wave resets hits[16] -> 0
    non_consec.observe_verify_ctx(3, 12, 96.0, 140_000); // isolated spike 2 -> hits[16] = 1 (< 2)

    consec.observe_verify_ctx(3, 10, 96.0, 140_000); // hit 1
    consec.observe_verify_ctx(3, 12, 96.0, 140_000); // hit 2 -> invalidates T=16

    // Once a normal narrow wave clears the transient spikes, `non_consec` still
    // retains its valid 76ms observation at T=16 while `consec` has invalidated it.
    non_consec.observe_verify_ctx(3, 12, 68.0, 140_000);
    consec.observe_verify_ctx(3, 12, 68.0, 140_000);
    let preserved_c16 = non_consec.effective_verify_cost_for_ctx(3, 16, 140_000);
    let invalidated_c16 = consec.effective_verify_cost_for_ctx(3, 16, 140_000);
    assert!(
        preserved_c16 < 86.0 && preserved_c16 < invalidated_c16,
        "non-consecutive spikes separated by normal wider wave must preserve valid T=16 (got preserved={preserved_c16:.2}, consecutive={invalidated_c16:.2})"
    );

    // 5. Gentle staleness decay smoothly reduces ancient cell weight past grace window (>24 waves).
    let mut aging = WaveCostModel::with_moe(256, 8);
    for _ in 0..4 {
        aging.observe_verify_ctx(2, 16, 120.0, 140_000);
    }
    for _ in 0..2 {
        aging.observe_verify_ctx(2, 8, 60.0, 140_000);
        aging.observe_verify_ctx(2, 12, 68.0, 140_000);
    }
    let c16_fresh = aging.effective_verify_cost_for_ctx(2, 16, 140_000);
    for _ in 0..40 {
        aging.observe_verify_ctx(2, 8, 60.0, 140_000);
        aging.observe_verify_ctx(2, 12, 68.0, 140_000);
    }
    let c16_stale = aging.effective_verify_cost_for_ctx(2, 16, 140_000);
    assert!(
        c16_stale < c16_fresh - 15.0,
        "staleness decay past 24 waves must pull ancient T=16 ({c16_fresh:.2} -> {c16_stale:.2}) toward fresh fit"
    );
}

#[test]
fn wave_explore_cap_for_ctx_probes_narrower_width_when_stuck_at_high_width() {
    let mut model = WaveCostModel::with_moe(256, 8);
    let ctx = 120_000;

    // 15 consecutive waves at T=16: not yet at the 16-wave probe streak.
    for _ in 0..15 {
        model.observe_verify_ctx(2, 16, 110.0, ctx);
        assert_eq!(model.wave_explore_cap_for_ctx(2, 16, ctx), None);
    }

    // 16th consecutive high-width wave triggers a 1-wave narrow-width probe.
    model.observe_verify_ctx(2, 16, 110.0, ctx);
    let probe = model.wave_explore_cap_for_ctx(2, 16, ctx);
    assert_eq!(
        probe,
        Some(12),
        "16 consecutive T=16 waves on L=2 without narrow obs must probe T=12 (span=4)"
    );
    // One-shot probe: immediate follow-up call returns None due to cooldown.
    assert_eq!(model.wave_explore_cap_for_ctx(2, 16, ctx), None);

    // Helper trims adaptive lanes cleanly without touching fixed lanes.
    let mut all_adaptive = vec![8, 8];
    WaveCostModel::trim_adaptive_wave_rows(&mut all_adaptive, &[true, true], 12);
    assert_eq!(all_adaptive, vec![6, 6]);
    let mut mixed = vec![8, 8];
    WaveCostModel::trim_adaptive_wave_rows(&mut mixed, &[false, true], 12);
    assert_eq!(mixed, vec![8, 4]);

    // Alternating T=14 and T=16 (`span = 2 < MIN_WAVE_SLOPE_SPAN`) must NOT
    // suppress probing because OLS cannot fit a live slope on span 2!
    let mut alt = WaveCostModel::with_moe(256, 8);
    for _ in 0..8 {
        alt.observe_verify_ctx(2, 14, 106.0, ctx);
        alt.observe_verify_ctx(2, 16, 110.0, ctx);
    }
    assert_eq!(
        alt.wave_explore_cap_for_ctx(2, 16, ctx),
        Some(12),
        "alternating T=14 and T=16 (span=2 < MIN_WAVE_SLOPE_SPAN) must still trigger narrow probe"
    );

    // A recent observation at least `MIN_WAVE_SLOPE_SPAN` (3) rows narrower
    // (`T=13`, span=3) gives OLS a valid span and suppresses unnecessary probes.
    let mut fresh = WaveCostModel::with_moe(256, 8);
    fresh.observe_verify_ctx(2, 13, 102.0, ctx);
    for _ in 0..15 {
        fresh.observe_verify_ctx(2, 16, 110.0, ctx);
    }
    assert_eq!(
        fresh.wave_explore_cap_for_ctx(2, 16, ctx),
        None,
        "fresh narrow observation >= MIN_WAVE_SLOPE_SPAN rows narrower must suppress narrow probe"
    );

    // Mixed fixed+adaptive floor: fixed `[8, 8]` + adaptive `3` = 19 total has
    // floor `17` (`span = 2 < MIN_WAVE_SLOPE_SPAN`). Must return `None` WITHOUT
    // arming cooldown so once adaptive widens to `4` (`total = 20`, `span = 3`),
    // the probe immediately fires `Some(17)`!
    let mut mixed_probe = WaveCostModel::with_moe(256, 8);
    for _ in 0..16 {
        mixed_probe.observe_verify_ctx(3, 19, 120.0, ctx);
    }
    assert_eq!(
        mixed_probe.wave_explore_cap_for_ctx_with_floor(3, 19, 17, ctx),
        None,
        "mixed wave with floor 17 at total 19 (max trim span 2 < 3) must not probe or arm cooldown"
    );
    assert_eq!(
        mixed_probe.wave_explore_cap_for_ctx_with_floor(3, 20, 17, ctx),
        Some(17),
        "since cooldown was NOT armed on un-trimmable 19, total 20 with floor 17 (span 3) probes immediately"
    );
}

#[test]
fn multilane_sam_merge_override_boost_branch_a_and_calibration() {
    use mlx_core::models::qwen3_5::verify_tree::{LookupAcceptance, LookupAgreement};
    use mlx_core::models::qwen4_exp::decoder::draft_cycle::{
        CpuSamLanePlan, LastLookupOffer, boost_kept_with_sam, branch_a_sam_take,
        merge_dflash_with_sam, observe_lookup_offer, plan_cpu_only_sam_rows,
    };

    let mut acceptance = LookupAcceptance::new();
    let low_kept = [0.25, 0.20, 0.15, 0.10, 0.10, 0.10, 0.10];

    // 1. Pre-propose kept boost selects a single coherent chain (never mixing
    //    per-depth maxima across DFlash2 and SAM) and wakes depressed lanes.
    let model = WaveCostModel::with_moe(256, 8);
    let depressed = [0.15; DRAFT_VERIFY_ROWS - 1];
    assert_eq!(model.select_wave_rows(&lanes(2, depressed, 7)), vec![1, 1]);
    let boosted = boost_kept_with_sam(depressed, 16, 6, 7, false, &acceptance);
    assert!(boosted[0] > 0.80 && boosted[6] == 0.0);
    let woken = model.select_wave_rows(&[lane(boosted, 7, true), lane(boosted, 7, true)]);
    assert!(
        woken.iter().all(|&r| r >= 4),
        "strong SAM hit must wake depressed lanes out of [1, 1], got {woken:?}"
    );
    // Coherent single-chain selection: `[0.90, 0.10, ...]` (exp=0.99) vs
    // `match_len=3, len=2` SAM `[0.648, 0.709, ...]` (exp=1.107) picks SAM's
    // coherent chain (never synthetic `[0.90, 0.709]`), while `[0.90, 0.50]`
    // (exp=1.35) keeps DFlash2 untouched.
    let mixed_dflash = [0.90, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0];
    let coherent_sam = boost_kept_with_sam(mixed_dflash, 3, 2, 5, false, &acceptance);
    let sam_p0 = f64::from(acceptance.rate(false, 3, 0, LookupAgreement::Unknown));
    let sam_p1 = f64::from(acceptance.rate(false, 3, 1, LookupAgreement::Unknown));
    assert!(
        (coherent_sam[0] - sam_p0).abs() < 1e-6
            && (coherent_sam[1] - sam_p1).abs() < 1e-6
            && coherent_sam[2] == 0.0,
        "boost_kept_with_sam must return coherent SAM chain (not synthetic per-depth max), got {coherent_sam:?}"
    );
    let stronger_dflash = [0.90, 0.50, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(
        boost_kept_with_sam(stronger_dflash, 3, 2, 5, false, &acceptance),
        stronger_dflash,
        "boost_kept_with_sam must keep DFlash2 chain when DFlash2 expected tokens beat SAM"
    );
    // Sampled lane: `match_len=3` has `sam_p0 = 0.648 <= kept[0] = 0.70` even though
    // `sam_expected (1.468) > dflash_expected (0.777)` — must NOT swap in an unusable
    // sampled SAM chain that `branch_a_sam_take` would reject!
    let sampled_kept_high_p0 = [0.70, 0.10, 0.10, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(
        boost_kept_with_sam(sampled_kept_high_p0, 3, 3, 5, true, &acceptance),
        sampled_kept_high_p0,
        "sampled boost_kept_with_sam must require sam_p0 > kept[0] matching branch_a_sam_take"
    );

    // 1b. CPU-only SAM rescue: when elevated GPU `propose_ms` pushes GPU-charged
    //     planning to `[1, 1]`, `plan_cpu_only_sam_rows` rescues a profitable
    //     zero-propose-cost SAM wave `[5, 1]` with the non-SAM peer pinned to 1 row
    //     (zero DFlash2 launch on either lane).
    let mut high_prop_model = WaveCostModel::with_moe(256, 8);
    // Ramp sustained proposal latency across regime steps so outlier rejection
    // (`> 8x` single-step WDDM stall filter) accepts the sustained shift cleanly.
    for ms in [20.0, 40.0, 80.0] {
        for _ in 0..12 {
            high_prop_model.observe_propose(2, ms);
        }
    }
    let sam_four = [101u32, 102, 103, 104];
    let sam_boosted = boost_kept_with_sam(low_kept, 16, sam_four.len(), 4, false, &acceptance);
    assert_eq!(
        high_prop_model.select_wave_rows(&[lane(sam_boosted, 4, true), lane(depressed, 4, true)]),
        vec![1, 1],
        "elevated GPU propose_ms must push GPU-charged planner to [1, 1]"
    );
    let cpu_plans = [
        CpuSamLanePlan {
            kept: low_kept,
            sam_tokens: &sam_four,
            match_len: 16,
            cap: 4,
            adaptive: true,
            greedy: true,
            acceptance: &acceptance,
        },
        CpuSamLanePlan {
            kept: depressed,
            sam_tokens: &[],
            match_len: 0,
            cap: 4,
            adaptive: true,
            greedy: true,
            acceptance: &acceptance,
        },
    ];
    let rescued = plan_cpu_only_sam_rows(&high_prop_model, &cpu_plans, 0, 1000);
    assert_eq!(
        rescued,
        Some(vec![5, 1]),
        "CPU-only SAM planner must rescue profitable [5, 1] wave at propose_ms=0.0 with peer pinned to 1 row"
    );
    // One ineligible greedy peer (`match_len=3` weaker than its `kept=[0.75, 0.70, 0.65]`)
    // must be pinned to 1 row instead of cancelling Lane 0's profitable CPU-only SAM!
    let weak_peer_kept = [0.75, 0.70, 0.65, 0.10, 0.10, 0.10, 0.10];
    let peer_sam_tokens = [201u32, 202, 203];
    let mixed_ineligible_plans = [
        CpuSamLanePlan {
            kept: low_kept,
            sam_tokens: &sam_four,
            match_len: 16,
            cap: 4,
            adaptive: true,
            greedy: true,
            acceptance: &acceptance,
        },
        CpuSamLanePlan {
            kept: weak_peer_kept,
            sam_tokens: &peer_sam_tokens,
            match_len: 3,
            cap: 4,
            adaptive: true,
            greedy: true,
            acceptance: &acceptance,
        },
    ];
    assert_eq!(
        plan_cpu_only_sam_rows(&high_prop_model, &mixed_ineligible_plans, 0, 1000),
        Some(vec![5, 1]),
        "one ineligible greedy peer must be pinned to 1 row without cancelling Lane 0's CPU-only SAM"
    );
    let no_sam_plans = [
        CpuSamLanePlan {
            kept: depressed,
            sam_tokens: &[],
            match_len: 0,
            cap: 4,
            adaptive: true,
            greedy: true,
            acceptance: &acceptance,
        },
        CpuSamLanePlan {
            kept: depressed,
            sam_tokens: &[],
            match_len: 0,
            cap: 4,
            adaptive: true,
            greedy: true,
            acceptance: &acceptance,
        },
    ];
    assert_eq!(
        plan_cpu_only_sam_rows(&high_prop_model, &no_sam_plans, 0, 1000),
        None
    );

    // 2. Branch B full agreement (`Top`): boosts conf + kept, keeps DFlash2 tail.
    let dflash_ids = [10u32, 20, 30, 40, 50];
    let dflash_conf = [0.70f32, 0.65, 0.60, 0.55, 0.50];
    let sam_agree = [10u32, 20, 30];
    let agreed = merge_dflash_with_sam(
        &dflash_ids,
        Some(&dflash_conf),
        low_kept,
        &sam_agree,
        16,
        5,
        &acceptance,
    );
    assert!(!agreed.substituted);
    assert_eq!(agreed.ids, dflash_ids);
    assert_eq!(agreed.offer_tokens, sam_agree);
    assert_eq!(agreed.offer_agreements, vec![LookupAgreement::Top; 3]);
    let agreed_conf = agreed.confidence.as_ref().unwrap();
    assert!(agreed_conf[0] > 0.95 && agreed_conf[1] > 0.95 && agreed_conf[2] > 0.95);
    assert!(agreed.kept_override[0] > 0.95);

    // 3. Branch B long-context verbatim recall override (`match_len = 32`):
    //    DFlash2 disagrees with low confidence -> SAM substitutes full chain.
    let weak_conf = [0.35f32, 0.30, 0.25, 0.20, 0.15];
    let sam_verbatim = [101u32, 102, 103, 104, 105];
    let overridden = merge_dflash_with_sam(
        &dflash_ids,
        Some(&weak_conf),
        low_kept,
        &sam_verbatim,
        32,
        5,
        &acceptance,
    );
    assert!(overridden.substituted);
    assert_eq!(overridden.ids, sam_verbatim);
    assert_eq!(overridden.offer_tokens, sam_verbatim);
    assert_eq!(
        overridden.offer_agreements,
        vec![LookupAgreement::Absent; 5]
    );
    assert!(overridden.kept_override[0] > 0.40 && overridden.kept_override[2] > 0.80);

    // 4. Branch B partial shared prefix (0..2 agree, diverge at 2) with strong SAM tail:
    //    boosts 0..2, substitutes coherent SAM continuation from 2..5.
    let partial_sam = [10u32, 20, 203, 204, 205];
    let partial_conf = [0.80f32, 0.75, 0.30, 0.25, 0.20];
    let partial = merge_dflash_with_sam(
        &dflash_ids,
        Some(&partial_conf),
        low_kept,
        &partial_sam,
        32,
        5,
        &acceptance,
    );
    assert!(partial.substituted);
    assert_eq!(partial.ids, partial_sam);
    assert_eq!(
        partial.offer_agreements,
        vec![
            LookupAgreement::Top,
            LookupAgreement::Top,
            LookupAgreement::Absent,
            LookupAgreement::Absent,
            LookupAgreement::Absent,
        ]
    );
    assert!(partial.confidence.as_ref().unwrap()[0] > 0.95);

    // 5. Weak 3-gram SAM disagreement vs confident DFlash2 does NOT override.
    let strong_conf = [0.90f32, 0.85, 0.80, 0.75, 0.70];
    let weak_sam = merge_dflash_with_sam(
        &dflash_ids,
        Some(&strong_conf),
        [0.85; DRAFT_VERIFY_ROWS - 1],
        &sam_verbatim,
        3,
        5,
        &acceptance,
    );
    assert!(!weak_sam.substituted);
    assert_eq!(weak_sam.ids, dflash_ids);
    assert!(weak_sam.offer_tokens.is_empty());

    // 6. Branch A CPU fast path gate (greedy and sampled).
    let strong_kept = [0.92, 0.90, 0.88, 0.86, 0.84, 0.82, 0.80];
    assert_eq!(
        branch_a_sam_take(true, &low_kept, &sam_verbatim, 8, 5, 1000, &acceptance),
        Some(5)
    );
    assert_eq!(
        branch_a_sam_take(true, &strong_kept, &sam_verbatim, 3, 5, 1000, &acceptance),
        None
    );
    // Out-of-vocab token rejected safely.
    assert_eq!(
        branch_a_sam_take(true, &low_kept, &[10, 2000, 30], 16, 3, 1000, &acceptance),
        None
    );
    // Sampled lane requires full `lane_draft_cap` tokens AND `sam_p0 > kept[0]`.
    assert_eq!(
        branch_a_sam_take(false, &low_kept, &sam_verbatim, 16, 5, 1000, &acceptance),
        Some(5)
    );
    assert_eq!(
        branch_a_sam_take(false, &low_kept, &sam_agree, 16, 5, 1000, &acceptance),
        None,
        "sampled SAM fast path must require sam_tokens.len() >= lane_draft_cap"
    );
    assert_eq!(
        branch_a_sam_take(false, &strong_kept, &sam_verbatim, 16, 5, 1000, &acceptance),
        None,
        "sampled SAM fast path must require sam_p0 > kept[0]"
    );

    // 7. Online `observe_lookup_offer` calibration for greedy and sampled lanes.
    let before_greedy = acceptance.rate(false, 16, 0, LookupAgreement::Absent);
    let offer_reject = LastLookupOffer {
        position: 3,
        anchor: 99,
        match_len: 16,
        sampled: false,
        agreements: vec![LookupAgreement::Absent; 3],
        tokens: vec![101, 102, 103],
    };
    // History accepted only anchor (99), target picked 777 != 101 -> 0 accepted.
    observe_lookup_offer(&mut acceptance, &offer_reject, &[1, 2, 3, 99], 777);
    let after_reject = acceptance.rate(false, 16, 0, LookupAgreement::Absent);
    assert!(
        after_reject < before_greedy,
        "rejected SAM depth-0 must lower calibrated rate: {before_greedy:.4} -> {after_reject:.4}"
    );

    // Sampled full accept raises sampled Unknown rate at depth 0..2.
    let before_sampled = acceptance.rate(true, 16, 0, LookupAgreement::Unknown);
    let offer_sampled = LastLookupOffer {
        position: 3,
        anchor: 99,
        match_len: 16,
        sampled: true,
        agreements: vec![LookupAgreement::Unknown; 2],
        tokens: vec![101, 102],
    };
    observe_lookup_offer(
        &mut acceptance,
        &offer_sampled,
        &[1, 2, 3, 99, 101, 102],
        888,
    );
    let after_sampled = acceptance.rate(true, 16, 0, LookupAgreement::Unknown);
    assert!(
        after_sampled > before_sampled,
        "accepted sampled SAM must raise calibrated rate: {before_sampled:.4} -> {after_sampled:.4}"
    );
}

#[test]
fn wave_cost_model_supports_six_to_eight_lanes_within_32_row_cap() {
    assert_eq!(MAX_LANES, 8);
    assert_eq!(MAX_WAVE_ROWS, 32);

    let hot = [0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82];
    let dead = [0.15, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05];

    // Both Flash-Next (512E/top-10) and compact 35B (256E/top-8) Metal priors
    // must be strictly monotonic across L = 6, 7, 8 and T = 1..=32.
    for mut model in [WaveCostModel::new(), WaveCostModel::with_moe(256, 8)] {
        for l in 6..=8usize {
            assert!(
                model.propose_cost(l) > model.propose_cost(l - 1),
                "L={l}: propose cost must grow monotonically"
            );
            assert!(
                model.verify_cost(l, l) > model.verify_cost(l - 1, l - 1),
                "L={l}: AR baseline verify cost must grow monotonically"
            );
            for t in 2..=MAX_WAVE_ROWS {
                assert!(
                    model.verify_cost(l, t) > model.verify_cost(l, t - 1),
                    "L={l} T={t}: verify cost must strictly increase"
                );
            }
        }

        // 8 hot adaptive lanes with cap=7 (up to 8 rows each) must stay bounded
        // by MAX_WAVE_ROWS = 32 (8 x 4 = 32) without falling back to solo mode.
        let eight_hot = lanes(8, hot, 7);
        let chosen_8 = model.select_wave_rows(&eight_hot);
        assert_eq!(chosen_8.len(), 8);
        let total_8: usize = chosen_8.iter().sum();
        assert!(
            (8..=MAX_WAVE_ROWS).contains(&total_8),
            "8 hot lanes total rows must stay within 8..=32, got {chosen_8:?}"
        );
        assert!(
            chosen_8.iter().all(|&r| r >= 2),
            "8 hot lanes must all speculate, got {chosen_8:?}"
        );

        // 6 lanes: 4 hot + 2 dead allocates rows to hot lanes while leaving dead at 1.
        let mixed_6 = vec![
            lane(hot, 4, true),
            lane(hot, 4, true),
            lane(hot, 4, true),
            lane(hot, 4, true),
            lane(dead, 4, true),
            lane(dead, 4, true),
        ];
        let chosen_6 = model.select_wave_rows(&mixed_6);
        assert_eq!(chosen_6.len(), 6);
        assert!(chosen_6.iter().sum::<usize>() <= MAX_WAVE_ROWS);
        assert!(
            chosen_6[..4].iter().all(|&r| r >= 2) && chosen_6[4..].iter().all(|&r| r == 1),
            "6-lane mixed wave must speculate on hot lanes and leave dead lanes at 1: {chosen_6:?}"
        );

        // 8 fixed-depth lanes each asking for 8 rows (64 > 32) clamp fairly to 4 rows each (32).
        let fixed_8: Vec<_> = (0..8).map(|_| lane(hot, 7, false)).collect();
        assert_eq!(
            model.select_wave_rows(&fixed_8),
            vec![4; 8],
            "8 fixed-depth lanes must clamp fairly to 4 rows/lane (32 total)"
        );

        // Online EMA + timer observation at L = 6 and L = 8 updates cleanly.
        let t0 = Instant::now();
        model.start_verify_wave(6, 24, t0);
        model.complete_verify_wave(t0 + Duration::from_millis(75));
        assert!((model.verify_cost(6, 24) - 75.0).abs() < 1e-9);

        model.start_verify_wave(8, 32, t0);
        model.complete_verify_wave(t0 + Duration::from_millis(95));
        assert!((model.verify_cost(8, 32) - 95.0).abs() < 1e-9);

        let before_prop_8 = model.propose_cost(8);
        model.observe_propose(8, 12.0);
        assert!(
            (model.propose_cost(8) - ((1.0 - EMA_ALPHA) * before_prop_8 + EMA_ALPHA * 12.0)).abs()
                < 1e-9
        );
    }
}

#[test]
fn sunk_five_lane_selection_preserves_steady_state_depth_and_keeps_profitable_borderline_drafts() {
    // 5-lane compact CUDA prior: V(T) = 40.0 + 1.7 * T, propose_ms[5] = 9.2 ms.
    let model = WaveCostModel::with_moe_cuda(256, 8);

    // Case 1: 3rd draft/lane has survival s_3 = 0.80 * 0.70 * 0.52 = 0.2912
    // (marginal rate 0.2912 / 1.7 = 0.1713), which beats steady-state
    // E(15)/(9.2 + 65.5) = 0.1580 -> [4,4,4,4,4], whereas myopic sunk
    // E(15)/65.5 = 0.1802 would shave off 1 row/lane to [3,3,3,3,3].
    let steady_wave = lanes(5, [0.80, 0.70, 0.52, 0.10, 0.10, 0.10, 0.10], 7);
    let pre = model.select_wave_rows(&steady_wave);
    let sunk = model.select_wave_rows_sunk(&steady_wave);
    assert_eq!(
        pre,
        vec![4; 5],
        "steady-state 5-lane pre-propose optimum must be [4; 5], got {pre:?}"
    );
    assert!(
        sunk.iter().sum::<usize>() >= pre.iter().sum::<usize>(),
        "5-lane sunk selection ({sunk:?}) must keep at least as many rows as steady-state pre ({pre:?})"
    );
    assert_eq!(
        sunk, pre,
        "5-lane sunk selection must not shave depth below steady-state optimum"
    );

    // Case 2: Borderline 5-lane wave where paying propose_ms[5] = 9.2 ms loses
    // to 1-row AR (E(10)/66.2 = 0.1042 < (5/48.5)*1.05 = 0.1082 -> pre = [1; 5]),
    // while already-computed drafts beat AR (E(10)/57.0 = 0.1211 > 0.1082 -> sunk = [2; 5]).
    let borderline_wave = lanes(5, [0.38, 0.25, 0.15, 0.10, 0.05, 0.05, 0.05], 7);
    assert_eq!(
        model.select_wave_rows(&borderline_wave),
        vec![1; 5],
        "pre-propose with full propose_ms[5] must skip borderline 5-lane wave"
    );
    let sunk_borderline = model.select_wave_rows_sunk(&borderline_wave);
    assert_eq!(
        sunk_borderline,
        vec![2; 5],
        "5-lane sunk selection must never discard already-computed drafts that beat AR"
    );
}

#[test]
fn cuda_verify_tree_solo_online_calibration_converges_and_resists_cold_jit_spikes() {
    let mut model = WaveCostModel::with_moe_cuda(256, 8);
    let ctx = 1_024;

    // Cold start on compact CUDA 35B uses CUDA_COMPACT_TREE_SLOPE_RATIO (1.7/26.0),
    // canonical bucketing (`bucketed = true`), and `min_nodes = 4` (not Metal's 0.026/false).
    let cold = model.fit_tree_cost_model_for_lanes_ctx(1, ctx);
    assert!(cold.bucketed, "CUDA VerifyTree cost model must be bucketed");
    assert_eq!(cold.min_nodes, 4);
    assert!(
        (cold.slope_ms / cold.base_ms - CUDA_COMPACT_TREE_SLOPE_RATIO).abs() < 1e-6,
        "CUDA 35B cold prior ratio drifted: got {:.5} vs {:.5} ({cold:?})",
        cold.slope_ms / cold.base_ms,
        CUDA_COMPACT_TREE_SLOPE_RATIO
    );

    // 1. Extreme cold NVRTC JIT spikes (>8x prior) are rejected outright.
    model.observe_cuda_tree_propose(1, 250.0);
    model.observe_cuda_tree_verify(1, 8, 500.0, ctx);
    let after_extreme = model.fit_tree_cost_model_for_lanes_ctx(1, ctx);
    assert!(
        (after_extreme.base_ms - cold.base_ms).abs() < 1e-9
            && (after_extreme.slope_ms - cold.slope_ms).abs() < 1e-9,
        "extreme >8x cold JIT spike must be rejected outright: before={cold:?} after={after_extreme:?}"
    );

    // 2. Moderate cold warmup spike (180 ms ~4.5x prior) followed by live RTX Spark N1X
    //    curve (`propose = 3.7 ms`, `verify(T) = 23.5 + 3.0 * T` -> 35.5 @ T=4,
    //    47.5 @ T=8, 59.5 @ T=12): >35% shift resets the warmup sample and OLS
    //    converges cleanly to `(base = 27.2, slope = 3.0)`.
    model.observe_cuda_tree_verify(1, 8, 180.0, ctx);
    for _ in 0..4 {
        model.observe_cuda_tree_propose(1, 3.7);
        model.observe_cuda_tree_verify(1, 4, 35.5, ctx);
        model.observe_cuda_tree_verify(1, 8, 47.5, ctx);
        model.observe_cuda_tree_verify(1, 12, 59.5, ctx);
    }
    let fitted = model.fit_tree_cost_model_for_lanes_ctx(1, ctx);
    assert!(
        (fitted.base_ms - 27.2).abs() < 0.2 && (fitted.slope_ms - 3.0).abs() < 0.05,
        "L=1 CUDA VerifyTree must converge to live (base=27.2, slope=3.0), got {fitted:?}"
    );

    // 3. Post-convergence >4x stall (400 ms @ T=8) is rejected without perturbing fit.
    model.observe_cuda_tree_verify(1, 8, 400.0, ctx);
    let after_stall = model.fit_tree_cost_model_for_lanes_ctx(1, ctx);
    assert!(
        (after_stall.base_ms - fitted.base_ms).abs() < 1e-9
            && (after_stall.slope_ms - fitted.slope_ms).abs() < 1e-9,
        "post-convergence >4x stall must be rejected outright: before={fitted:?} after={after_stall:?}"
    );
}

#[test]
fn cuda_verify_tree_solo_sustained_slow_backend_seeds_on_second_observation() {
    let mut model = WaveCostModel::with_moe_cuda(256, 8);
    let ctx = 1_024;
    let cold = model.fit_tree_cost_model_for_lanes_ctx(1, ctx);

    // Cold prior at L=1, T=8 is `26.0 + 1.7 * 8 = 39.6 ms`.
    // A genuinely slower backend (~3.0x prior = 120.0 ms, > 2.5x clamp ratio
    // and <= 8x reject ratio) skips the 1st observation as a potential cold
    // spike (`cell_count == 0`) so a one-off JIT spike never seeds at alpha=1,
    // then MUST seed `TreeCtxBucket` on the 2nd consistent clean observation
    // instead of skipping forever!
    model.observe_cuda_tree_propose(1, 10.0);
    model.observe_cuda_tree_verify(1, 8, 120.0, ctx);
    assert_eq!(
        model.tree_bucket_obs_count(ctx, 8),
        0,
        "1st >2.5x cold observation should be skipped in TreeCtxBucket"
    );

    model.observe_cuda_tree_verify(1, 8, 120.0, ctx);
    assert_eq!(
        model.tree_bucket_obs_count(ctx, 8),
        1,
        "2nd consistent >2.5x slow observation must seed TreeCtxBucket instead of skipping forever"
    );
    let after_second = model.fit_tree_cost_model_for_lanes_ctx(1, ctx);
    assert!(
        after_second.base_ms > cold.base_ms * 1.5 && after_second.slope_ms > cold.slope_ms * 1.5,
        "seeded TreeCtxBucket should reflect slower backend: cold={cold:?} after_second={after_second:?}"
    );

    // Additional widths on the same slow backend (`verify(T) = 80.0 + 5.0 * T`,
    // `propose = 10.0` -> `base = 90.0, slope = 5.0`) converge OLS cleanly.
    for _ in 0..4 {
        model.observe_cuda_tree_propose(1, 10.0);
        model.observe_cuda_tree_verify(1, 4, 100.0, ctx);
        model.observe_cuda_tree_verify(1, 8, 120.0, ctx);
        model.observe_cuda_tree_verify(1, 12, 140.0, ctx);
    }
    let converged = model.fit_tree_cost_model_for_lanes_ctx(1, ctx);
    assert!(
        (converged.base_ms - 90.0).abs() < 0.5 && (converged.slope_ms - 5.0).abs() < 0.1,
        "sustained slow backend must converge to (base=90.0, slope=5.0), got {converged:?}"
    );
}

#[test]
fn cuda_verify_tree_multilane_online_calibration_converges_and_resists_jit_spikes() {
    let mut model = WaveCostModel::with_moe_cuda(256, 8);
    let ctx = 8_192;

    // 1. Cold start at L=4: wave_base = (26.0 + 3.5*3) + (6.0 + 0.8*3) = 44.9 ms,
    //    so base_eff = 44.9 / 4 = 11.225 ms (NOT c=1's 26.0/4 = 6.5 ms!).
    let cold_l4 = model.fit_tree_cost_model_for_lanes_ctx(4, ctx);
    assert!(cold_l4.bucketed);
    assert_eq!(cold_l4.min_nodes, 4);
    assert!(
        (cold_l4.base_ms - 11.225).abs() < 1e-6 && (cold_l4.slope_ms - 1.7).abs() < 1e-6,
        "L=4 cold prior must be (11.225, 1.7), got {cold_l4:?}"
    );

    // 2. Extreme cold JIT spikes at L=4 (>8x prior) are rejected outright.
    model.observe_cuda_tree_propose(4, 250.0);
    model.observe_cuda_tree_verify(4, 16, 800.0, ctx);
    let after_jit = model.fit_tree_cost_model_for_lanes_ctx(4, ctx);
    assert!(
        (after_jit.base_ms - cold_l4.base_ms).abs() < 1e-9
            && (after_jit.slope_ms - cold_l4.slope_ms).abs() < 1e-9,
        "extreme >8x L=4 JIT spike must be rejected outright: got {after_jit:?}"
    );

    // 3. Moderate cold warmup spike (220 ms) followed by clean live L=4 samples
    //    (`propose = 8.0 ms`, `verify(4, 16) = 102.0 ms`, total wave = 110.0 ms):
    //    shift-reset clears the warmup spike and single-width load-ratio scaling
    //    immediately lifts `base_eff` to ~16.6 ms (never 6.5 ms!).
    model.observe_cuda_tree_verify(4, 16, 220.0, ctx);
    for _ in 0..8 {
        model.observe_cuda_tree_propose(4, 8.0);
        model.observe_cuda_tree_verify(4, 16, 102.0, ctx);
    }
    let single_width = model.fit_tree_cost_model_for_lanes_ctx(4, ctx);
    assert!(
        single_width.base_ms > 15.5 && single_width.base_ms < 18.0,
        "single-width L=4 @ 110ms wave must lift base_eff to ~16.6ms, got {single_width:?}"
    );
    assert!(
        (single_width.slope_ms - 2.72).abs() < 0.15,
        "single-width L=4 @ 110ms wave must scale slope to ~2.72ms, got {single_width:?}"
    );

    // 4. Multi-width observations at L=4 (`T_tot=16 -> 102ms`, `T_tot=24 -> 126ms`,
    //    `propose = 8.0ms`, true wave `62.0 + 3.0 * T_tot`) converge OLS cleanly
    //    to `base_eff = 62.0 / 4 = 15.5 ms`, `slope = 3.0 ms/row`.
    for _ in 0..20 {
        model.observe_cuda_tree_propose(4, 8.0);
    }
    for _ in 0..4 {
        model.observe_cuda_tree_verify(4, 16, 102.0, ctx);
        model.observe_cuda_tree_verify(4, 24, 126.0, ctx);
    }
    let converged_l4 = model.fit_tree_cost_model_for_lanes_ctx(4, ctx);
    assert!(
        (converged_l4.base_ms - 15.5).abs() < 0.15 && (converged_l4.slope_ms - 3.0).abs() < 0.05,
        "L=4 multi-width OLS must converge to (15.5, 3.0), got {converged_l4:?}"
    );

    // 5. Post-convergence >4x stall at L=4 is rejected without perturbing fit.
    model.observe_cuda_tree_verify(4, 24, 600.0, ctx);
    let after_stall = model.fit_tree_cost_model_for_lanes_ctx(4, ctx);
    assert!(
        (after_stall.base_ms - converged_l4.base_ms).abs() < 1e-9
            && (after_stall.slope_ms - converged_l4.slope_ms).abs() < 1e-9,
        "post-convergence >4x L=4 stall must be rejected outright: got {after_stall:?}"
    );

    // 6. Wide multi-lane VerifyTree observations at L=2 (`T_tot = 24, 32` > 2*8=16)
    //    and L=3 (`T_tot = 24, 30` > 3*8=24) are recorded cleanly instead of dropped!
    for _ in 0..20 {
        model.observe_cuda_tree_propose(2, 6.8);
    }
    for _ in 0..4 {
        model.observe_cuda_tree_verify(2, 16, 76.0, ctx);
        model.observe_cuda_tree_verify(2, 24, 96.0, ctx);
        model.observe_cuda_tree_verify(2, 32, 116.0, ctx);
    }
    assert!(
        (model.verify_cost_for_ctx(2, 32, ctx) - 116.0).abs() < 0.5,
        "L=2 T_tot=32 VerifyTree observations must be recorded (not dropped above 16), got {:.2}",
        model.verify_cost_for_ctx(2, 32, ctx)
    );
    let converged_l2 = model.fit_tree_cost_model_for_lanes_ctx(2, ctx);
    // True L=2 curve: verify_base = 36.0, propose = 6.8 -> wave_base = 42.8 -> base_eff = 21.4, slope = 2.5
    assert!(
        (converged_l2.base_ms - 21.4).abs() < 0.25 && (converged_l2.slope_ms - 2.5).abs() < 0.05,
        "L=2 wide VerifyTree OLS must converge to (21.4, 2.5), got {converged_l2:?}"
    );
}

#[test]
fn cuda_verify_tree_l4_does_not_starve_trees_under_110ms_wave_cost() {
    use mlx_core::models::qwen3_5::verify_tree::TreeCostModel;

    // Old broken static hack: c=1 base_ms=26.0 divided by 4 -> base_eff = 6.5 ms,
    // slope = 1.7 ms/row (+26% per node), starving c=4 to T=4 on moderate confidence!
    let old_starved = TreeCostModel {
        base_ms: 26.0 / 4.0,
        slope_ms: 1.7,
        min_nodes: 4,
        bucketed: true,
    };

    // Real c=4 wave (~110 ms at T_tot=16): both single-width calibrated and
    // multi-width calibrated models keep base_eff ~16.5-17.5 ms instead of 6.5 ms.
    let mut single_w = WaveCostModel::with_moe_cuda(256, 8);
    let mut multi_w = WaveCostModel::with_moe_cuda(256, 8);
    let ctx = 4_096;
    for _ in 0..8 {
        single_w.observe_cuda_tree_propose(4, 8.0);
        single_w.observe_cuda_tree_verify(4, 16, 102.0, ctx);

        multi_w.observe_cuda_tree_propose(4, 8.0);
        multi_w.observe_cuda_tree_verify(4, 16, 102.0, ctx);
        multi_w.observe_cuda_tree_verify(4, 24, 122.0, ctx);
    }
    let cal_single = single_w.fit_tree_cost_model_for_lanes_ctx(4, ctx);
    let cal_multi = multi_w.fit_tree_cost_model_for_lanes_ctx(4, ctx);

    assert!(
        cal_single.base_ms > 15.0 && cal_multi.base_ms > 16.0,
        "calibrated L=4 base_eff must reflect true ~110ms wave (>> 6.5ms): single={cal_single:?}, multi={cal_multi:?}"
    );

    // At c=4, per-lane max_nodes is 8 (32 / 4). On q = 0.75 moderate confidence,
    // old 6.5 + 1.7*T starves to T=4 whereas calibrated L=4 expands to T=6!
    let est_75 = &geometric(0.75)[..8];
    assert_eq!(
        old_starved.choose_tree_size(est_75),
        4,
        "old static 6.5+1.7*T starves q=0.75 down to T=4"
    );
    assert!(
        cal_single.choose_tree_size(est_75) >= 6,
        "single-width calibrated L=4 must not starve q=0.75 to T=4, got {} ({cal_single:?})",
        cal_single.choose_tree_size(est_75)
    );
    assert!(
        cal_multi.choose_tree_size(est_75) >= 6,
        "multi-width calibrated L=4 must not starve q=0.75 to T=4, got {} ({cal_multi:?})",
        cal_multi.choose_tree_size(est_75)
    );

    // On high-confidence code (q = 0.85), old 6.5 + 1.7*T caps at T=6 while
    // calibrated L=4 reaches full T=8!
    let est_85 = &geometric(0.85)[..8];
    assert_eq!(old_starved.choose_tree_size(est_85), 6);
    assert_eq!(
        cal_multi.choose_tree_size(est_85),
        8,
        "calibrated L=4 must reach full T=8 on q=0.85, got {} ({cal_multi:?})",
        cal_multi.choose_tree_size(est_85)
    );
}

#[test]
fn cuda_verify_tree_env_override_pinning_disables_online_updates() {
    let ctx = 2_048;

    // 1. Pinning MLX_QWEN4_TREE_COST_BASE + MLX_QWEN4_TREE_COST_SLOPE disables
    //    online updates in observe_cuda_tree_* and pins both L=1 and L=4 models.
    with_tree_cost_env_for_test(
        &[
            ("MLX_QWEN4_TREE_COST_BASE", "22.5"),
            ("MLX_QWEN4_TREE_COST_SLOPE", "2.1"),
            ("MLX_QWEN4_TREE_MIN_NODES", "6"),
            ("MLX_QWEN4_TREE_BUCKETED", "0"),
        ],
        || {
            assert!(WaveCostModel::tree_cost_model_has_cost_env_override());
            assert!(WaveCostModel::tree_cost_model_has_env_override());

            let mut model = WaveCostModel::with_moe_cuda(256, 8);
            let before_l1_v = model.verify_cost_for_ctx(1, 8, ctx);
            let before_l4_v = model.verify_cost_for_ctx(4, 16, ctx);
            let before_l1_p = model.propose_cost(1);
            let before_l4_p = model.propose_cost(4);

            for _ in 0..10 {
                model.observe_cuda_tree_propose(1, 3.5);
                model.observe_cuda_tree_verify(1, 8, 55.0, ctx);
                model.observe_cuda_tree_propose(4, 9.0);
                model.observe_cuda_tree_verify(4, 16, 120.0, ctx);
            }
            assert_eq!(model.verify_cost_for_ctx(1, 8, ctx), before_l1_v);
            assert_eq!(model.verify_cost_for_ctx(4, 16, ctx), before_l4_v);
            assert_eq!(model.propose_cost(1), before_l1_p);
            assert_eq!(model.propose_cost(4), before_l4_p);

            for lanes in [1usize, 4] {
                let pinned = model.tree_cost_model_for_lanes_ctx(lanes, ctx);
                assert!((pinned.base_ms - 22.5).abs() < 1e-9);
                assert!((pinned.slope_ms - 2.1).abs() < 1e-9);
                assert_eq!(pinned.min_nodes, 6);
                assert!(!pinned.bucketed);
            }
        },
    );

    // 2. Pinning ONLY MLX_QWEN4_TREE_COST_BASE still disables online updates so
    //    slope never drifts during single-axis sweeps.
    with_tree_cost_env_for_test(&[("MLX_QWEN4_TREE_COST_BASE", "18.0")], || {
        assert!(WaveCostModel::tree_cost_model_has_cost_env_override());
        let mut model = WaveCostModel::with_moe_cuda(256, 8);
        let initial = model.tree_cost_model_for_lanes_ctx(4, ctx);
        assert!((initial.base_ms - 18.0).abs() < 1e-9);
        for _ in 0..10 {
            model.observe_cuda_tree_propose(4, 12.0);
            model.observe_cuda_tree_verify(4, 16, 110.0, ctx);
            model.observe_cuda_tree_verify(4, 24, 140.0, ctx);
        }
        let after = model.tree_cost_model_for_lanes_ctx(4, ctx);
        assert!((after.base_ms - 18.0).abs() < 1e-9);
        assert!(
            (after.slope_ms - initial.slope_ms).abs() < 1e-9,
            "pinning MLX_QWEN4_TREE_COST_BASE must disable online slope drift: before={initial:?} after={after:?}"
        );
    });

    // 3. Pinning ONLY MLX_QWEN4_TREE_MIN_NODES + MLX_QWEN4_TREE_BUCKETED disables
    //    automatic exploration hints (`has_env_override == true`) while allowing
    //    online (base, slope) calibration (`has_cost_env_override == false`).
    with_tree_cost_env_for_test(
        &[
            ("MLX_QWEN4_TREE_MIN_NODES", "6"),
            ("MLX_QWEN4_TREE_BUCKETED", "0"),
        ],
        || {
            assert!(!WaveCostModel::tree_cost_model_has_cost_env_override());
            assert!(WaveCostModel::tree_cost_model_has_env_override());

            let mut model = WaveCostModel::with_moe_cuda(256, 8);
            for _ in 0..4 {
                model.observe_cuda_tree_propose(1, 3.7);
                model.observe_cuda_tree_verify(1, 4, 35.5, ctx);
                model.observe_cuda_tree_verify(1, 12, 59.5, ctx);
            }
            let calibrated = model.tree_cost_model_for_lanes_ctx(1, ctx);
            assert!((calibrated.base_ms - 27.2).abs() < 0.2);
            assert!((calibrated.slope_ms - 3.0).abs() < 0.05);
            assert_eq!(calibrated.min_nodes, 6);
            assert!(!calibrated.bucketed);
        },
    );
}

#[test]
fn cuda_verify_tree_mixed_wave_uses_propose_lanes_separately_from_verify_lanes() {
    let mut model = WaveCostModel::with_moe_cuda(256, 8);
    let ctx = 4_096;

    // Distinct measured proposal costs: L=1 is 3.0 ms, L=4 is 25.0 ms.
    // (25.0 ms < PROPOSE_FIRST_CLAMP_RATIO * prior(4) = 3 * 8.4 = 25.2 ms, so unclamped.)
    for _ in 0..32 {
        model.observe_cuda_tree_propose(1, 3.0);
        model.observe_cuda_tree_propose(4, 25.0);
    }

    // Distinct verification curves for L=1 (`verify(1, T) = 23.5 + 2.0 * T`)
    // vs L=4 (`verify(4, T_tot) = 54.0 + 3.0 * T_tot`, i.e. 102 @ 16, 126 @ 24).
    for _ in 0..4 {
        model.observe_cuda_tree_verify(1, 4, 31.5, ctx);
        model.observe_cuda_tree_verify(1, 12, 47.5, ctx);
        model.observe_cuda_tree_verify(4, 16, 102.0, ctx);
        model.observe_cuda_tree_verify(4, 24, 126.0, ctx);
    }

    // Homogeneous L=4 wave (`verify_lanes = 4, propose_lanes = 4`):
    // wave_base = 54.0 + 25.0 = 79.0 -> base_eff = 79.0 / 4 = 19.75 ms, slope = 3.0 ms/row.
    let homo_l4 = model.fit_tree_cost_model_for_lanes_ctx(4, ctx);
    assert!(
        (homo_l4.base_ms - 19.75).abs() < 0.25 && (homo_l4.slope_ms - 3.0).abs() < 0.05,
        "homogeneous L=4 must use L=4 verify (54.0, 3.0) + L=4 propose (~25.0): got {homo_l4:?}"
    );

    // Mixed wave (`verify_lanes = 4, propose_lanes = 1`, e.g. 1 speculative + 3 AR lanes):
    // MUST use the L=4 verification curve (verify_base = 54.0, slope = 3.0) AND
    // the L=1 proposal cost (3.0 ms), NOT L=4's 25.0 ms!
    // wave_base = 54.0 + 3.0 = 57.0 -> base_eff = 57.0 / 4 = 14.25 ms, slope = 3.0 ms/row.
    let mixed = model.fit_tree_cost_model_for_wave_ctx(4, 1, ctx);
    assert!(
        (mixed.base_ms - 14.25).abs() < 0.15 && (mixed.slope_ms - 3.0).abs() < 0.05,
        "mixed (verify=4, propose=1) must use L=4 verify (54.0, 3.0) + L=1 propose (3.0) -> (14.25, 3.0), got {mixed:?}"
    );
    assert!(
        (homo_l4.base_ms - mixed.base_ms - (25.0 - 3.0) / 4.0).abs() < 0.25,
        "mixed vs homogeneous base_eff delta must reflect (propose[4] - propose[1]) / 4 = 5.5ms: homo={homo_l4:?}, mixed={mixed:?}"
    );

    // `tree_cost_model_for_wave_ctx` matches `fit_tree_cost_model_for_wave_ctx`
    // without env overrides, and respects env overrides when pinned.
    let via_tree_api = model.tree_cost_model_for_wave_ctx(4, 1, ctx);
    assert!((via_tree_api.base_ms - mixed.base_ms).abs() < 1e-9);
    assert!((via_tree_api.slope_ms - mixed.slope_ms).abs() < 1e-9);

    with_tree_cost_env_for_test(&[("MLX_QWEN4_TREE_COST_BASE", "11.5")], || {
        let overridden = model.tree_cost_model_for_wave_ctx(4, 1, ctx);
        assert!((overridden.base_ms - 11.5).abs() < 1e-9);
        assert!((overridden.slope_ms - mixed.slope_ms).abs() < 1e-9);
    });
}

#[test]
fn joint_tree_allocation_allocates_raggedly_for_high_conf_sam_plus_uncertain_peers() {
    // 1 high-confidence 15-node SAM lane (14 candidate nodes after root) + 3 uncertain lanes.
    let sam_hot = [0.95f32; 14];
    let uncertain = [0.45f32, 0.25, 0.12, 0.05, 0.02, 0.01, 0.01];
    let chances: [&[f32]; 4] = [&sam_hot, &uncertain, &uncertain, &uncertain];

    // Compact CUDA MoE (256E/top-8): verify(4, T) = 36.5 + 1.7 * T, propose(4) = 8.4 ms.
    // Ragged allocation assigns all 15 nodes to the SAM lane and 2 nodes to each
    // uncertain peer (`[15, 2, 2, 2]`, 21 rows), strictly beating symmetric `[8, 8, 8, 8]`.
    let cuda_model = WaveCostModel::with_moe_cuda(256, 8);
    let cuda_alloc = cuda_model.choose_joint_tree_allocation(&chances, 32, 0, false);
    assert_eq!(cuda_alloc.lane_nodes, vec![15, 2, 2, 2]);
    assert_eq!(cuda_alloc.total_rows, 21);
    assert!((cuda_alloc.expected_accepted - 18.65).abs() < 1e-4);
    assert!(cuda_alloc.spec_rate > cuda_alloc.ar_rate);

    let sym_expected =
        (1.0 + 7.0 * 0.95) + 3.0 * (1.0 + 0.45 + 0.25 + 0.12 + 0.05 + 0.02 + 0.01 + 0.01);
    let cuda_sym_rate =
        sym_expected / (cuda_model.propose_cost(4) + cuda_model.effective_verify_cost(4, 32));
    assert!(
        cuda_alloc.spec_rate > cuda_sym_rate,
        "CUDA ragged allocation ({:.5} tok/ms, {:?}) must strictly beat symmetric [8,8,8,8] ({:.5} tok/ms)",
        cuda_alloc.spec_rate,
        cuda_alloc.lane_nodes,
        cuda_sym_rate
    );

    // Compact Metal MoE (256E/top-8): verify(4, T) = 23.2 + 0.55 * T, propose(4) = 6.689 ms.
    // Lower marginal slope expands uncertain peers to 3 nodes (`[15, 3, 3, 3]`, 24 rows),
    // still keeping all 15 SAM nodes and beating symmetric `[8, 8, 8, 8]`.
    let metal_model = WaveCostModel::with_moe(256, 8);
    let metal_alloc = metal_model.choose_joint_tree_allocation(&chances, 32, 0, false);
    assert_eq!(metal_alloc.lane_nodes, vec![15, 3, 3, 3]);
    assert_eq!(metal_alloc.total_rows, 24);
    assert!((metal_alloc.expected_accepted - 19.40).abs() < 1e-4);
    assert!(metal_alloc.spec_rate > metal_alloc.ar_rate);

    let metal_sym_rate =
        sym_expected / (metal_model.propose_cost(4) + metal_model.effective_verify_cost(4, 32));
    assert!(
        metal_alloc.spec_rate > metal_sym_rate,
        "Metal ragged allocation ({:.5} tok/ms, {:?}) must strictly beat symmetric [8,8,8,8] ({:.5} tok/ms)",
        metal_alloc.spec_rate,
        metal_alloc.lane_nodes,
        metal_sym_rate
    );
}

#[test]
fn joint_tree_allocation_pins_ar_peers_enforces_caps_and_handles_ar_fallback() {
    let metal_model = WaveCostModel::with_moe(256, 8);

    // 1. Mixed wave: 2 high-confidence speculative lanes (15 candidates each -> up to 16 nodes)
    //    + 2 AR peer lanes (`&[]`): AR peers stay pinned at 1 while speculative peers absorb
    //    the remaining 30 rows cleanly (`[15, 1, 15, 1]`, sum = 32 <= 32).
    let hot_15 = [0.92f32; 15];
    let empty: [f32; 0] = [];
    let mixed =
        metal_model.choose_joint_tree_allocation(&[&hot_15, &empty, &hot_15, &empty], 32, 0, false);
    assert_eq!(mixed.lane_nodes, vec![15, 1, 15, 1]);
    assert_eq!(mixed.total_rows, 32);
    assert!(mixed.spec_rate > mixed.ar_rate);

    // 2. Per-lane cap (`MAX_TREE_NODES = 16`): even when a speculative lane passes
    //    20 high-confidence chances alongside 1 AR peer, it caps at 16 and AR stays at 1.
    let over_cap = [0.95f32; 20];
    let capped = metal_model.choose_joint_tree_allocation(&[&over_cap, &empty], 32, 0, false);
    assert_eq!(capped.lane_nodes, vec![16, 1]);
    assert_eq!(capped.total_rows, 17);

    // 3. Tie-breaking: equal probabilities expand smallest `held[l]`, then smallest `l`.
    let equal = [0.90f32; 4];
    let tied =
        metal_model.choose_joint_tree_allocation(&[&equal, &equal, &equal, &equal], 7, 0, false);
    assert_eq!(tied.lane_nodes, vec![2, 2, 2, 1]);
    assert_eq!(tied.total_rows, 7);

    // 4. AR fallback vs sunk-cost rescue on borderline weak lanes (`with_moe_cuda(256, 8)`):
    //    paying `propose(4) = 8.4 ms` loses to AR -> `[1, 1, 1, 1]` with `spec_rate < ar_rate`,
    //    whereas sunk `propose_ms = 0.0` keeps profitable already-computed drafts (`[2, 2, 2, 2]`).
    let cuda_model = WaveCostModel::with_moe_cuda(256, 8);
    let weak = [0.22f32, 0.05];
    let pre = cuda_model.choose_joint_tree_allocation(&[&weak, &weak, &weak, &weak], 32, 0, false);
    assert_eq!(pre.lane_nodes, vec![1, 1, 1, 1]);
    assert_eq!(pre.total_rows, 4);
    assert!((pre.expected_accepted - 4.0).abs() < 1e-9);
    assert!(
        pre.spec_rate > 0.0 && pre.spec_rate < pre.ar_rate,
        "AR fallback must still report best speculative rate ({:.5}) < ar_rate ({:.5})",
        pre.spec_rate,
        pre.ar_rate
    );

    let sunk = cuda_model.choose_joint_tree_allocation(&[&weak, &weak, &weak, &weak], 32, 0, true);
    assert_eq!(sunk.lane_nodes, vec![2, 2, 2, 2]);
    assert_eq!(sunk.total_rows, 8);
    assert!(sunk.spec_rate > sunk.ar_rate);
}

#[test]
fn speculative_hysteresis_entry_streak_deadband_backoff_and_reentry_reset() {
    let mut hyst = SpeculativeHysteresis::new();
    let lanes = 4usize;
    let ctx = 1_024usize;

    assert!((SpeculativeHysteresis::ENTER_AR_RATIO - 1.00).abs() < 1e-12);
    assert!((SpeculativeHysteresis::EXIT_AR_RATIO - 1.10).abs() < 1e-12);
    assert_eq!(SpeculativeHysteresis::ENTER_STREAK, 3);
    assert_eq!(SpeculativeHysteresis::COOLDOWN_INIT, 16);
    assert_eq!(SpeculativeHysteresis::COOLDOWN_MAX, 64);

    // 1. Active state: requires 3 consecutive waves < 1.00; deadband [1.00, 1.10)
    //    while active resets the entry streak cleanly.
    assert!(!hyst.is_in_ar(lanes, ctx));
    assert!(!hyst.should_skip_propose(lanes, ctx));

    hyst.observe_ratio(lanes, ctx, 0.95);
    hyst.observe_ratio(lanes, ctx, 0.90);
    assert!(
        !hyst.is_in_ar(lanes, ctx),
        "2 waves < 1.00 must not enter AR"
    );

    hyst.observe_ratio(lanes, ctx, 1.02); // deadband resets streak
    hyst.observe_ratio(lanes, ctx, 0.98);
    hyst.observe_ratio(lanes, ctx, 0.85);
    assert!(
        !hyst.is_in_ar(lanes, ctx),
        "streak reset by 1.02 must require 3 fresh consecutive < 1.00 waves"
    );

    // 3rd consecutive < 1.00 wave enters AR with COOLDOWN_INIT = 16.
    hyst.observe_ratio(lanes, ctx, 0.99);
    assert!(hyst.is_in_ar(lanes, ctx));
    assert_eq!(hyst.cooldown_remaining(lanes, ctx), 16);

    // Sibling (lanes, ctx_bucket) entries remain completely isolated.
    assert!(!hyst.is_in_ar(lanes, 32_000));
    assert!(!hyst.should_skip_propose(lanes, 32_000));
    assert!(!hyst.is_in_ar(2, ctx));
    assert!(!hyst.should_skip_propose(2, ctx));

    // 2. First cooldown: 16 skip waves (`true`), then re-probe wave (`false`).
    //    Deadband observation `1.05` (< EXIT_AR_RATIO 1.10) stays in AR and doubles to 32!
    for step in 0..16 {
        assert!(
            hyst.should_skip_propose(lanes, ctx),
            "first cooldown wave {step} must skip propose"
        );
    }
    assert!(
        !hyst.should_skip_propose(lanes, ctx),
        "wave 17 must re-probe speculation"
    );
    hyst.observe_ratio(lanes, ctx, 1.05);
    assert!(
        hyst.is_in_ar(lanes, ctx),
        "ratio 1.05 inside [1.00, 1.10) deadband must not exit AR"
    );
    assert_eq!(hyst.cooldown_remaining(lanes, ctx), 32);

    // 3. Second cooldown: 32 skip waves (`true`), then re-probe fails at 1.099 -> doubles to 64.
    for step in 0..32 {
        assert!(
            hyst.should_skip_propose(lanes, ctx),
            "second cooldown wave {step} must skip propose"
        );
    }
    assert!(!hyst.should_skip_propose(lanes, ctx));
    hyst.observe_ratio(lanes, ctx, 1.099);
    assert!(hyst.is_in_ar(lanes, ctx));
    assert_eq!(hyst.cooldown_remaining(lanes, ctx), 64);

    // 4. Third cooldown: 64 skip waves (`true`), failed re-probe stays capped at 64.
    for step in 0..64 {
        assert!(
            hyst.should_skip_propose(lanes, ctx),
            "third cooldown wave {step} must skip propose"
        );
    }
    assert!(!hyst.should_skip_propose(lanes, ctx));
    hyst.observe_ratio(lanes, ctx, 0.80);
    assert!(hyst.is_in_ar(lanes, ctx));
    assert_eq!(hyst.cooldown_remaining(lanes, ctx), 64);

    // 5. Clean re-entry at `ratio >= 1.10` returns to active and resets cooldown back to 16.
    for _ in 0..64 {
        assert!(hyst.should_skip_propose(lanes, ctx));
    }
    assert!(!hyst.should_skip_propose(lanes, ctx));
    hyst.observe_ratio(lanes, ctx, 1.10);
    assert!(!hyst.is_in_ar(lanes, ctx));
    assert_eq!(hyst.cooldown_remaining(lanes, ctx), 0);
    assert!(!hyst.should_skip_propose(lanes, ctx));

    // Re-entering AR later starts back at 16 (not 64), and non-finite ratios are ignored.
    hyst.observe_ratio(lanes, ctx, f64::NAN);
    hyst.observe_ratio(lanes, ctx, f64::INFINITY);
    for _ in 0..3 {
        hyst.observe_ratio(lanes, ctx, 0.90);
    }
    assert!(hyst.is_in_ar(lanes, ctx));
    assert_eq!(
        hyst.cooldown_remaining(lanes, ctx),
        16,
        "re-entry after clean exit must reset cooldown period back to 16"
    );
}

#[test]
fn solo_tree_ols_spike_at_t8_cannot_collapse_base_or_explode_slope() {
    let ctx = 4_096;

    // Cold-start 3x spike on lane 1 (T=8 prior ~39.6ms; 120ms is ~3.03x -> skipped)
    // must NOT seed `TreeCtxBucket::obs_count[8]` at alpha = 1.0.
    let mut cold_model = WaveCostModel::with_moe_cuda(256, 8);
    cold_model.observe_verify_ctx(1, 8, 120.0, ctx);
    assert_eq!(
        cold_model.tree_bucket_obs_count(ctx, 8),
        0,
        "cold-start spike must not seed unobserved TreeCtxBucket width T=8"
    );

    // Establish clean T=4 baseline at 29.5ms and propose_ms ~ 6.0ms.
    let mut model = WaveCostModel::with_moe_cuda(256, 8);
    for _ in 0..8 {
        model.observe_propose(1, 6.0);
        model.observe_verify_ctx(1, 4, 29.5, ctx);
    }

    // One-off 3.5x cold spike at unobserved T=8 (~135ms vs expected ~36ms) is
    // Winsorized (`outlier_clamped = true`) and skipped in `TreeCtxBucket`.
    model.observe_verify_ctx(1, 8, 135.0, ctx);
    assert_eq!(
        model.tree_bucket_obs_count(ctx, 8),
        0,
        "Winsorized spike at unobserved T=8 must not seed TreeCtxBucket"
    );

    // Even a noisy unclamped 2-sample burst at T=8 (53.7ms vs 29.5ms at T=4,
    // replicating the live RTX Spark incident) must NOT collapse `base` or
    // explode `slope` to 6.26 ms/row.
    model.observe_verify_ctx(1, 8, 53.7, ctx);
    model.observe_verify_ctx(1, 8, 53.7, ctx);
    let cost_after_burst = model.fit_tree_cost_model_for_ctx(ctx);
    assert!(
        cost_after_burst.base_ms >= 6.0 + 0.35 * 29.5,
        "verify_base floor must prevent base collapse: got base={:.2}ms",
        cost_after_burst.base_ms
    );
    assert!(
        cost_after_burst.slope_ms <= 5.0,
        "slope upper cap must prevent 6.26 ms/row explosion: got slope={:.2}ms",
        cost_after_burst.slope_ms
    );

    // Advancing clean T=4 steps decays the stale T=8 burst via `wave_staleness_factor`
    // AND triggers a periodic wider re-probe once `consecutive_low_width` hits 32.
    let mut probed_at_32 = false;
    let mut probed_at_33 = false;
    let mut probed_at_64 = false;
    for step_idx in 1..=64 {
        model.observe_verify_ctx(1, 4, 29.5, ctx);
        let hint = model.tree_explore_hint_for_ctx(16, ctx);
        if step_idx == 32 {
            probed_at_32 = hint == TreeExploreHint::AtLeast(8);
        } else if step_idx == 33 {
            probed_at_33 = hint != TreeExploreHint::None;
        } else if step_idx == 64 {
            probed_at_64 = hint == TreeExploreHint::AtLeast(8);
        }
    }
    assert!(
        probed_at_32,
        "32 consecutive low-width steps without fresh wide obs must emit AtLeast(8)"
    );
    assert!(
        !probed_at_33,
        "low-width escape re-probe must fire periodically (not spam on step 33)"
    );
    assert!(
        probed_at_64,
        "if still pinned at low width on step 64, re-probe must fire again"
    );

    // Verify staleness decayed the old T=8 observation weight significantly.
    let stale_w = model.tree_bucket_staleness_factor(ctx, 8);
    assert!(
        stale_w < 0.5,
        "old T=8 spike must decay under staleness weighting: got factor={stale_w:.3}"
    );

    // Landing a clean wide sample resets `consecutive_low_width` and clears the hint.
    model.observe_verify_ctx(1, 8, 36.0, ctx);
    assert_eq!(model.tree_bucket_consecutive_low_width(ctx), 0);
    assert_eq!(
        model.tree_explore_hint_for_ctx(16, ctx),
        TreeExploreHint::None
    );
}

#[test]
fn tree_ctx_bucket_shift_reset_requires_two_clean_observations() {
    let mut model = WaveCostModel::with_moe_cuda(256, 8);
    let ctx = 4_096;

    // Establish sibling width T=8 with 2 clean samples, and T=4 with only 1 clean sample.
    model.observe_verify_ctx(1, 8, 36.0, ctx);
    model.observe_verify_ctx(1, 8, 36.0, ctx);
    model.observe_verify_ctx(1, 4, 30.0, ctx);
    assert_eq!(model.tree_bucket_shift_ref_count(ctx, 4), 1);

    // A >35% shifted clean sample at T=4 while `shift_ref_count[4] == 1` must NOT
    // wipe sibling width T=8.
    model.observe_verify_ctx(1, 4, 48.0, ctx);
    assert_eq!(
        model.tree_bucket_obs_count(ctx, 8),
        2,
        "single clean observation must not trigger sibling-wiping reset in TreeCtxBucket"
    );
    assert_eq!(model.tree_bucket_shift_ref_count(ctx, 4), 2);

    // Once `shift_ref_count[4] >= 2`, a genuine >35% clean regime shift resets the bucket.
    model.observe_verify_ctx(1, 4, 70.0, ctx);
    assert_eq!(
        model.tree_bucket_obs_count(ctx, 8),
        0,
        "genuine >35% shift after >= 2 clean observations must reset stale sibling T=8"
    );
    assert_eq!(model.tree_bucket_obs_count(ctx, 4), 1);
}

#[test]
fn tree_ctx_bucket_shift_reset_preserves_triggering_sample_above_cold_spike_cap() {
    let mut model = WaveCostModel::with_moe_cuda(256, 8);
    let ctx = 4_096;

    // Compact CUDA prior at (L=1, T=4) is 26.0 + 1.7 * 4 = 32.8 ms
    // (VERIFY_OUTLIER_CLAMP_RATIO * prior_obs = 82.0 ms).
    // Establish a clean slower regime at 55.0 ms (T=4) and 65.0 ms (T=8).
    model.observe_verify_ctx(1, 8, 65.0, ctx);
    model.observe_verify_ctx(1, 8, 65.0, ctx);
    model.observe_verify_ctx(1, 4, 55.0, ctx);
    model.observe_verify_ctx(1, 4, 55.0, ctx);
    assert_eq!(model.tree_bucket_shift_ref_count(ctx, 4), 2);

    // Clean >35% regime shift to 90.0 ms (<= 2.5 * 55.0 ms, so NOT outlier-clamped,
    // yet > 2.5 * prior_obs = 82.0 ms): must reset stale sibling T=8 AND keep
    // the triggering 90.0 ms sample instead of dropping it as a cold spike.
    model.observe_verify_ctx(1, 4, 90.0, ctx);
    assert_eq!(
        model.tree_bucket_obs_count(ctx, 8),
        0,
        "clean >35% shift must reset stale sibling T=8"
    );
    assert_eq!(
        model.tree_bucket_obs_count(ctx, 4),
        1,
        "clean regime-shift trigger sample above 2.5x cold prior must not be dropped"
    );
    assert_eq!(model.tree_bucket_shift_ref_count(ctx, 4), 1);
}
