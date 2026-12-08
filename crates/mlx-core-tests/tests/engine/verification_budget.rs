mod tests {
    use mlx_core::engine::verification_budget::{
        ScheduledBudgetRow, ScheduledVerificationBudget, VerificationBudget,
        choose_verification_lengths,
    };

    #[test]
    fn measured_cost_and_survival_choose_a_shorter_profitable_prefix() {
        let costs = [None, Some(100.0), Some(110.0), Some(115.0), Some(400.0)];
        assert_eq!(
            choose_verification_lengths(&[&[0.9, 0.9, 0.9]], &costs, 20.0, 100.0, 1.05),
            Some(vec![2])
        );
        assert_eq!(
            choose_verification_lengths(&[&[0.01, 0.9, 0.9]], &costs, 20.0, 100.0, 1.05),
            Some(vec![0])
        );
        assert_eq!(
            choose_verification_lengths(&[&[0.9, f32::NAN]], &costs, 20.0, 100.0, 1.05),
            None
        );
    }

    #[test]
    fn global_budget_preserves_prefixes_and_credits_each_boundary_once() {
        let costs = [None, None, Some(100.0), Some(110.0), Some(115.0)];
        assert_eq!(
            choose_verification_lengths(&[&[0.9, 0.9], &[0.6, 1.0]], &costs, 10.0, 100.0, 1.05),
            Some(vec![2, 0])
        );
        assert_eq!(
            choose_verification_lengths(&[&[0.8, 0.1], &[0.9, 0.5]], &costs, 10.0, 100.0, 1.05),
            Some(vec![1, 1])
        );
    }

    #[test]
    fn unknown_shapes_do_not_compete_and_calibration_respects_tail_capacity() {
        let mut policy = VerificationBudget::new(7);
        for n in [0, 1, 4, 7] {
            assert_eq!(policy.calibration_cap(7), Some(n));
            policy.record(n, 100 + n as u64 * 5);
        }
        assert_eq!(policy.calibration_cap(7), None);
        assert_eq!(policy.choose(&[0.99; 7], 10), Some(7));
        assert!(!policy.is_fallback());
        let tail = VerificationBudget::new(7);
        assert_eq!(tail.calibration_cap(0), Some(0));
        assert_eq!(
            choose_verification_lengths(&[&[0.9; 7]], &[None; 9], 10.0, 100.0, 1.05),
            Some(vec![0])
        );
    }

    #[test]
    fn scheduled_costs_distinguish_equal_total_queries_and_reset_on_owner_changes() {
        let rows = [
            ScheduledBudgetRow {
                seq_id: 1,
                context_band: 0,
                cap: 7,
            },
            ScheduledBudgetRow {
                seq_id: 2,
                context_band: 0,
                cap: 7,
            },
        ];
        let mut policy = ScheduledVerificationBudget::default();
        policy.configure(&rows);
        for shape in [vec![0, 0], vec![1, 1], vec![4, 4], vec![7, 7]] {
            assert_eq!(policy.next_probe(), Some(shape.clone()));
            policy.record(&shape, if shape == [0, 0] { 100 } else { 1000 });
        }
        policy.record(&[7, 0], 100);
        policy.record(&[4, 3], 10000);
        assert_eq!(policy.cost(&[7, 0]), Some(100.0));
        assert_eq!(policy.cost(&[4, 3]), Some(10000.0));
        // Fill the bounded calibration set before selecting measured costs.
        policy.record(&[3, 1], 1000);
        policy.record(&[6, 3], 1000);
        assert_eq!(
            policy.choose(&[&[0.99; 7], &[0.01; 7]]),
            Some((vec![7, 0], false))
        );
        let mut changed = rows.clone();
        changed[1].seq_id = 3;
        policy.configure(&changed);
        assert_eq!(policy.next_probe(), Some(vec![0, 0]));
        assert_eq!(policy.cost(&[7, 0]), None);
        policy.record(&[0, 0], 10);
        changed[0].context_band = 1;
        policy.configure(&changed);
        assert_eq!(policy.next_probe(), Some(vec![0, 0]));
    }

    #[test]
    fn scheduled_zero_probe_is_temporary_and_unmeasured_shapes_are_calibration() {
        let mut policy = ScheduledVerificationBudget::default();
        policy.configure(&[ScheduledBudgetRow {
            seq_id: 1,
            context_band: 0,
            cap: 3,
        }]);
        assert_eq!(policy.next_probe(), Some(vec![0]));
        assert_eq!(policy.choose(&[&[0.1; 3]]), None);
        for n in 0..=3 {
            policy.record(&[n], if n == 0 { 100 } else { 1000 });
        }
        assert_eq!(policy.choose(&[&[0.1; 3]]), Some((vec![0], false)));
        assert_eq!(policy.choose(&[&[f32::NAN; 3]]), None);
    }
}
