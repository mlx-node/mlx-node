pub(crate) use mlx_core::models::qwen3_5::verify_budget::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

mod tests {
    use super::*;

    fn cycle(rows: u32, accepted: u32) -> CycleObservation {
        CycleObservation {
            confidence: [0.7; POSITIONS],
            verify_rows: rows,
            accepted,
            labels: true,
        }
    }

    #[test]
    fn source_prior_seed_and_exploration_are_preserved() {
        let mut policy = VerifyBudget::default();
        let parameters = policy.parameters(false, true);
        assert_eq!(parameters.acceptance, PRIOR);
        assert_eq!(
            parameters.costs,
            [0.0, 0.60, 0.69, 0.77, 0.85, 0.8875, 0.925, 0.9625, 1.0]
        );
        assert!(!parameters.every_row);
        assert!(policy.parameters(false, false).every_row);
        for index in 0..64 {
            assert_eq!(policy.explores(false), index % 32 == 31);
            assert!(!policy.explores(true));
            policy.observe(cycle(8, 2), false, 20.0).unwrap();
        }
    }

    #[test]
    fn last_valid_target_row_is_an_extra_label_not_a_retained_draft() {
        let mut policy = VerifyBudget::default();
        policy.observe(cycle(1, 1), false, 10.0).unwrap();
        assert_eq!(policy.labels.len(), 1);
        assert_eq!(policy.labels[0].position, 0);
        assert!(policy.labels[0].accepted);
        policy.observe(cycle(3, 7), false, 10.0).unwrap();
        assert_eq!(policy.labels.len(), 4);
        assert_eq!(policy.labels[3].position, 2);
        policy.observe(cycle(8, 0), false, 10.0).unwrap();
        assert_eq!(policy.labels.len(), 5);
        assert!(!policy.labels[4].accepted);
    }

    #[test]
    fn forced_and_nonfinite_confidence_do_not_train_acceptance() {
        let mut policy = VerifyBudget::default();
        let mut observation = cycle(8, 7);
        observation.labels = false;
        policy.observe(observation, false, 10.0).unwrap();
        assert!(policy.labels.is_empty());
        observation.labels = true;
        observation.confidence = [f32::NAN, f32::INFINITY, -0.1, 1.1, 0.0, 1.0, 0.5];
        policy.observe(observation, false, f64::NAN).unwrap();
        assert_eq!(
            policy.labels.iter().map(|x| x.position).collect::<Vec<_>>(),
            [4, 5, 6]
        );
        assert!(policy.labels.iter().all(|x| x.feature.is_finite()));
        assert_eq!(policy.tables[0].weight, 1.0);
    }

    // Host mirror of the draft_verify_rows kernel the parameters feed.
    fn verify_rows(policy: &VerifyBudget, confidence: &[f32; POSITIONS]) -> u32 {
        let parameters = policy.parameters(false, true);
        if parameters.every_row {
            return BLOCK_ROWS as u32;
        }
        let mut rows = 1;
        let mut survival = 1.0_f32;
        let mut expected = 1.0_f32;
        let mut best = expected / parameters.costs[1];
        for (position, confidence) in confidence.iter().enumerate() {
            let q = confidence.clamp(1.0e-6, 1.0 - 1.0e-6);
            let z = parameters.acceptance.slope * (q / (1.0 - q)).ln()
                + parameters.acceptance.intercepts[position];
            survival *= 1.0 / (1.0 + (-z).exp());
            expected += survival;
            let value = expected / parameters.costs[position + 2];
            if value > best {
                best = value;
                rows = position as u32 + 2;
            }
        }
        rows
    }

    fn spread_rows_policy() -> VerifyBudget {
        let mut policy = VerifyBudget::default();
        for index in 0..40 {
            let rows = if index % 2 == 0 { 1 } else { 8 };
            policy
                .observe(cycle(rows, 0), false, 10.0 + f64::from(rows))
                .unwrap();
        }
        policy
    }

    #[test]
    fn cost_tables_are_separate_and_positive() {
        let mut policy = VerifyBudget::default();
        policy.observe(cycle(8, 7), false, 20.0).unwrap();
        let before = policy.costs(false);
        assert_eq!(before[8], 20.0);
        assert_eq!(policy.costs(true)[8], 1.0);
        policy.observe(cycle(8, 7), false, 1.0e9).unwrap();
        let costs = policy.costs(false);
        assert!(costs[1..].iter().all(|x| x.is_finite() && *x > 0.0));
        assert!(costs[1..].windows(2).all(|x| x[0] <= x[1]));
    }

    #[test]
    fn stalled_cycle_counts_twice_the_larger_of_fit_and_mean() {
        for rows in [1, 8] {
            let mut policy = spread_rows_policy();
            let (intercept, slope) = policy.line(false).unwrap();
            let fitted = intercept + slope * f64::from(rows);
            let before = policy.tables[0];
            let mean = before.time / before.weight;
            assert_eq!(fitted < mean, rows == 1);
            policy.observe(cycle(rows, 0), false, 1.0e9).unwrap();
            assert_eq!(
                policy.tables[0].time,
                DECAY * before.time + 2.0 * fitted.max(mean)
            );
        }
    }

    #[test]
    fn fast_cycle_counts_at_its_own_time() {
        let mut policy = spread_rows_policy();
        let (intercept, slope) = policy.line(false).unwrap();
        let fast = 0.1 * (intercept + slope * 8.0);
        let before = policy.tables[0];
        policy.observe(cycle(8, 0), false, fast).unwrap();
        assert_eq!(policy.tables[0].time, DECAY * before.time + fast);
        assert_eq!(
            policy.tables[0].rows_time,
            DECAY * before.rows_time + 8.0 * fast
        );
    }

    #[test]
    fn one_doubled_cycle_does_not_lock_verification_to_the_anchor() {
        // A cycle of R rows takes 4 + 0.5 R ms and accepts up to five
        // proposals; the 224th cycle verifies every row and takes twice that.
        let confidence = [0.7; POSITIONS];
        let mut policy = VerifyBudget::default();
        let mut width = 0;
        for _ in 0..223 {
            let rows = verify_rows(&policy, &confidence);
            if !policy.explores(false) {
                width = rows;
            }
            policy
                .observe(cycle(rows, rows.min(5)), false, 4.0 + 0.5 * f64::from(rows))
                .unwrap();
        }
        assert_eq!(width, 6);
        assert!(policy.explores(false));
        let rows = verify_rows(&policy, &confidence);
        policy
            .observe(
                cycle(rows, rows.min(5)),
                false,
                2.0 * (4.0 + 0.5 * f64::from(rows)),
            )
            .unwrap();
        let mut after = Vec::new();
        for _ in 0..64 {
            let explores = policy.explores(false);
            let rows = verify_rows(&policy, &confidence);
            after.push((explores, rows));
            policy
                .observe(cycle(rows, rows.min(5)), false, 4.0 + 0.5 * f64::from(rows))
                .unwrap();
        }
        assert!(after.iter().all(|&(_, rows)| rows > 1));
        assert!(
            after[1..]
                .iter()
                .all(|&(explores, rows)| rows == if explores { 8 } else { width })
        );
    }

    #[test]
    fn fit_retains_prior_without_labels_and_learns_rejections() {
        assert_eq!(fit(&[], PRIOR), PRIOR);
        let mut policy = VerifyBudget::default();
        for _ in 0..63 {
            policy.observe(cycle(8, 0), false, 10.0).unwrap();
        }
        assert_eq!(policy.acceptance, PRIOR);
        policy.observe(cycle(8, 0), false, 10.0).unwrap();
        assert!(policy.acceptance.intercepts[0] < PRIOR.intercepts[0]);
        assert_eq!(policy.acceptance.intercepts[1..], PRIOR.intercepts[1..]);
    }

    #[test]
    fn labels_retain_only_the_latest_4096_in_order() {
        let mut policy = VerifyBudget::default();
        // Every cycle has seven labels and a distinct first confidence.
        for index in 0..600 {
            let mut observation = cycle(8, 7);
            observation.confidence[0] = (index as f32 + 1.0) / 1000.0;
            policy.observe(observation, false, 10.0).unwrap();
        }
        let labels = policy.ordered_labels();
        assert_eq!(labels.len(), LABELS);
        assert_eq!(labels[0].position, (4200 - LABELS) % 7);
        assert_eq!(labels[LABELS - 7].feature, logit(f64::from(0.6_f32)) as f32);
        assert_eq!(labels[LABELS - 1].position, 6);
    }

    #[test]
    fn malformed_observation_does_not_mutate_policy() {
        let mut policy = VerifyBudget::default();
        for observation in [cycle(0, 0), cycle(9, 0), cycle(8, 8)] {
            assert!(policy.observe(observation, false, 1.0).is_err());
        }
        assert_eq!(policy.cycles, 0);
        assert!(policy.labels.is_empty());
    }

    #[test]
    fn source_cpp_golden_after_3000_mixed_cycles_and_label_ring_wrap() {
        // These bits were emitted by the unmodified Splash VerifyBudget.cpp at
        // the revision above, compiled with clang++ -std=c++20 -O2
        // -ffp-contract=off. This fixture includes separate constrained
        // timings, a clipped long stall, forced-label exclusions, refits and a
        // wrapped 4096-label ring.
        let mut policy = VerifyBudget::default();
        for i in 0..3000 {
            let mut observation = CycleObservation {
                verify_rows: (1 + i % 8) as u32,
                accepted: ((i * 3) % 8) as u32,
                labels: i % 7 != 0,
                confidence: [0.0; POSITIONS],
            };
            for (j, confidence) in observation.confidence.iter_mut().enumerate() {
                *confidence = ((i * 17 + j * 13) % 99 + 1) as f32 / 100.0;
            }
            let ms = if i == 55 {
                1.0e9
            } else {
                10.0 + 0.2 * f64::from(observation.verify_rows) + 0.3 * (i % 5) as f64
            };
            policy.observe(observation, i % 3 == 0, ms).unwrap();
        }
        assert_eq!(policy.acceptance.slope.to_bits(), 1014826058);
        assert_eq!(
            policy.acceptance.intercepts.map(f32::to_bits),
            [
                1072821919, 1071411176, 1068014245, 1079067444, 1059317619, 3176085071, 3202770534
            ]
        );
        assert_eq!(
            policy.costs(false).map(f32::to_bits),
            [
                0, 1093442207, 1093658283, 1093874360, 1094090436, 1094306512, 1094522589,
                1094738665, 1094954741
            ]
        );
        assert_eq!(
            policy.costs(true).map(f32::to_bits),
            [
                0, 1093355170, 1093595531, 1093835891, 1094076252, 1094316612, 1094556972,
                1094797333, 1095037693
            ]
        );
        assert_eq!(policy.labels.len(), 4096);
    }
}
