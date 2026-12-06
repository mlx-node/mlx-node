use mlx_core::models::qwen4_exp::decoder::draft_cycle::DRAFT_VERIFY_ROWS;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::DraftRecord;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::cost_model::WaveCostModel;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::cost_model::WaveLaneSpec;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::*;

#[test]
fn sampled_offer_count_does_not_ratchet_down_on_full_accept_bonus_or_ar() {
    let initial = [0.60, 0.58, 0.55, 0.50, 0.45, 0.40, 0.35];
    let mut record = DraftRecord::with_kept(initial);
    let mut history = vec![10u32, 11, 12];

    // 20 full-accept cycles of 3 drafts (`keep = 4`): the target's bonus
    // next_anchor is an independent stochastic draw (`999_000 + cycle`)
    // that never collides with any draft token. `OfferPayload::Count` must
    // move `kept[0..3]` strictly UP and leave `kept[3..]` untouched!
    for cycle in 0..20u32 {
        let row = history.len();
        let anchor = 100 + cycle;
        record.offer_count(row, anchor, 3);
        history.push(anchor);
        history.extend_from_slice(&[200 + cycle, 300 + cycle, 400 + cycle]);
        let before = record.kept();
        record.observe(&history, 999_000 + cycle);
        let after = record.kept();
        for k in 0..3 {
            assert!(
                after[k] > before[k],
                "cycle {cycle} pos {k}: full accept must increase kept[{k}]: {} -> {}",
                before[k],
                after[k]
            );
        }
        for k in 3..initial.len() {
            assert_eq!(
                after[k], before[k],
                "cycle {cycle} pos {k}: full-accept bonus draw must never touch unverified pos {k}"
            );
        }
    }

    // Partial accept (`offered = 3`, `accepted = 1` -> `keep = 2`): pos 0
    // rises, pos 1 drops, pos 2.. stay untouched.
    let before_partial = record.kept();
    let row = history.len();
    let anchor = 500;
    record.offer_count(row, anchor, 3);
    history.push(anchor);
    history.push(501);
    record.observe(&history, 999_500);
    let after_partial = record.kept();
    assert!(after_partial[0] > before_partial[0]);
    assert!(after_partial[1] < before_partial[1]);
    assert_eq!(after_partial[2..], before_partial[2..]);

    // 1-row AR (`draft_len == 0`) cycles (< AR_RECOVERY_STREAK): must NEVER
    // score independent target draws as draft rejections!
    let before_ar = record.kept();
    for cycle in 0..(AR_RECOVERY_STREAK as u32 - 1) {
        let row = history.len();
        let anchor = 700 + cycle;
        record.offer_count(row, anchor, 0);
        history.push(anchor);
        record.observe(&history, 888_000 + cycle);
        assert_eq!(
            record.kept(),
            before_ar,
            "1-row AR cycle {cycle} must not count as a draft rejection"
        );
    }
}

#[test]
fn ar_recovery_probe_re_enables_speculation_after_consecutive_one_row_cycles() {
    let model = WaveCostModel::with_moe(256, 8);
    let make_specs = |kept: [f64; DRAFT_VERIFY_ROWS - 1]| {
        [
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
        ]
    };

    for start in [[0.15; DRAFT_VERIFY_ROWS - 1], [0.0; DRAFT_VERIFY_ROWS - 1]] {
        let mut record = DraftRecord::with_kept(start);
        assert_eq!(
            model.select_wave_rows(&make_specs(record.kept())),
            vec![1, 1, 1],
            "depressed kept={start:?} must initially settle at [1, 1, 1]"
        );

        let mut history = vec![1u32, 2, 3];
        // First `AR_RECOVERY_STREAK - 1` 1-row cycles stay untouched in AR.
        for cycle in 0..(AR_RECOVERY_STREAK - 1) {
            let row = history.len();
            let anchor = 100 + cycle as u32;
            record.offer_count(row, anchor, 0);
            history.push(anchor);
            record.observe(&history, 200 + cycle as u32);
            assert_eq!(
                record.kept(),
                start,
                "before AR_RECOVERY_STREAK (cycle {cycle}), kept must stay unchanged"
            );
        }

        // The `AR_RECOVERY_STREAK`-th consecutive 1-row cycle gently relaxes
        // `kept` toward `KEPT_PRIOR` so the next wave probes `draft_len >= 2`.
        let row = history.len();
        let anchor = 300;
        record.offer_count(row, anchor, 0);
        history.push(anchor);
        record.observe(&history, 301);

        for (k, &rate) in record.kept().iter().enumerate() {
            assert!(
                rate > start[k] && rate <= KEPT_PRIOR[k],
                "pos {k}: recovery must relax {0:.3} upward toward prior {1:.3}, got {rate:.3}",
                start[k],
                KEPT_PRIOR[k]
            );
        }
        let recovered = model.select_wave_rows(&make_specs(record.kept()));
        assert!(
            recovered.iter().all(|&r| r >= 3),
            "after {AR_RECOVERY_STREAK} 1-row AR cycles from {start:?}, 3-lane wave must re-enable speculation (rows >= 3, draft_len >= 2), got {recovered:?}"
        );
    }

    // Intermittent non-zero draft resets the streak; rates above KEPT_PRIOR
    // are never pulled downward by recovery; greedy `offer` resets streak.
    let mut mixed = DraftRecord::with_kept([0.995, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]);
    for i in 0..(AR_RECOVERY_STREAK - 1) {
        mixed.offer_count(i, 10, 0);
    }
    mixed.offer_count(100, 10, 2); // resets streak
    for i in 0..(AR_RECOVERY_STREAK - 1) {
        mixed.offer_count(101 + i, 10, 0);
    }
    assert!(
        (mixed.kept()[1] - 0.10).abs() < 1e-12,
        "non-zero offer_count must reset consecutive AR streak"
    );
    // One more zero-draft cycle triggers recovery; pos 0 (> KEPT_PRIOR) stays 0.995.
    mixed.offer_count(200, 10, 0);
    assert_eq!(
        mixed.kept()[0],
        0.995,
        "recovery must never reduce kept rates already above KEPT_PRIOR"
    );
    assert!(mixed.kept()[1] > 0.40);
}
