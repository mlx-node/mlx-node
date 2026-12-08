mod tests {
    use mlx_core::engine::decode_tuning::{
        DecodePlan, DecodeTuning, PlanScope, Sweep, current_plan, grouped_partition_stripes,
    };

    #[test]
    fn partition_rule_fills_the_device_within_tiles_and_caps() {
        // (context, query heads, GPU cores, max stripes) -> stripes: the
        // smallest power of two that fills the device, bounded by the
        // 16-token tiles and the caller's cap (Gemma4's 256-partition D512
        // reducer, Muse-Glimmer's live D128 resource limit).
        for (context, heads, cores, cap, expected) in [
            (513, 8, 40, 256, 32),
            (1_024, 8, 40, 256, 64),
            (2_048, 8, 40, 256, 128),
            (20_000, 8, 40, 256, 128),
            (20_000, 16, 40, 256, 64),
            (20_000, 32, 40, 256, 32),
            (20_000, 16, 8, 256, 8),
            (20_000, 32, 8, 256, 4),
            (20_000, 8, 4_096, 256, 256),
            (600, 8, 4_096, 256, 32),
            (20_000, 8, 0, 256, 4),
            (1_000, 32, 40, 32, 32),
            (60_000, 32, 40, 1_024, 32),
            (60_000, 32, 128, 1_024, 64),
            (60_000, 32, 4_096, 1_024, 1_024),
            (60_000, 32, 40, 16, 16),
            (60_000, 32, 40, 0, 0),
        ] {
            assert_eq!(
                grouped_partition_stripes(context, heads, cores, cap),
                expected,
                "context={context} heads={heads} cores={cores} cap={cap}"
            );
        }
    }

    #[test]
    fn adapts_to_different_device_latency_curves_and_layer_counts() {
        for (layers, best_depth) in [(48, 16), (18, 2), (80, 0)] {
            let mut tuner = DecodeTuning::default();
            for _ in 0..128 {
                let plan = tuner.begin(20_000, layers, true);
                assert_eq!(plan.grouped_stripes, None, "routing stays with the caller");
                // Unit-test timing observations, never model benchmark inputs.
                tuner.observe(if plan.early_layers == best_depth {
                    0.02
                } else {
                    0.025
                });
            }
            assert_eq!(
                tuner.begin(20_001, layers, true),
                DecodePlan {
                    early_layers: best_depth,
                    grouped_stripes: None,
                }
            );
        }
    }

    #[test]
    fn jitter_or_invalid_samples_cannot_qualify_a_new_default() {
        for candidate_samples in [[9.0, 10.0, 11.0], [f64::NAN; 3], [0.0; 3]] {
            let baseline = DecodePlan::default();
            let mut sweep = Sweep::new(vec![
                baseline,
                DecodePlan {
                    early_layers: 1,
                    ..baseline
                },
            ]);
            let mut outcome = None;
            for step in 0usize..8 {
                let value = if sweep.index() == 0 {
                    10.0
                } else {
                    candidate_samples[(step / 2).saturating_sub(1)]
                };
                outcome = sweep.observe(value);
            }
            assert_eq!(outcome, Some(baseline));
        }
    }

    #[test]
    fn respects_disabled_capabilities_and_bounds_context_storage() {
        let mut tuner = DecodeTuning::default();
        for exponent in 0..24 {
            assert_eq!(tuner.begin(1 << exponent, 1, false), DecodePlan::default());
        }
        assert_eq!(tuner.contexts.len(), 8);
        let first = tuner.contexts.front().unwrap().bucket;
        tuner.begin(1 << 22, 1, false);
        assert_eq!(tuner.contexts[1].bucket, first);
    }

    #[test]
    fn scoped_plan_restores_prior_state_on_early_return() {
        assert_eq!(current_plan(), None);
        let first = DecodePlan {
            early_layers: 2,
            grouped_stripes: Some(32),
        };
        let _scope = PlanScope::enter(first);
        {
            let _nested = PlanScope::enter(DecodePlan::default());
        }
        assert_eq!(current_plan(), Some(first));
    }
}
