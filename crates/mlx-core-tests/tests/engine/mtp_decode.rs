mod mtp_accept_gate_tests {
    use mlx_core::engine::mtp_decode::{
        MTP_ACCEPT_GATE_HISTORY_CAP, mtp_accept_gate_blocks, mtp_bound_gate_history,
    };

    #[test]
    fn confidence_gate_ignores_undersampled_and_marginal_rates() {
        // 2-of-4 and 1-of-4 are NOT confidently below break-even — a
        // healthy 0.756 head hits 2-of-4 in ~25% of 4-cycle turns, so
        // those must not gate. Small aggregates never gate, even at
        // rate 0 (0-of-2 has p-value 0.16, 0-of-3 0.064).
        assert!(!mtp_accept_gate_blocks(2, 4), "2-of-4 must not gate");
        assert!(!mtp_accept_gate_blocks(1, 4), "1-of-4 must not gate");
        assert!(!mtp_accept_gate_blocks(0, 1), "0-of-1 must not gate");
        assert!(!mtp_accept_gate_blocks(0, 2), "0-of-2 must not gate");
        assert!(!mtp_accept_gate_blocks(0, 3), "0-of-3 must not gate");
        // 1-of-5 (p-value 0.087) and 2-of-5 must not gate either — the
        // exact test preserves the false-gate bound at every size, not
        // just at four samples.
        assert!(
            !mtp_accept_gate_blocks(1, 5),
            "1-of-5 must not gate (~1.43% false rate for a 0.756 head)"
        );
        assert!(!mtp_accept_gate_blocks(2, 5), "2-of-5 must not gate");
    }

    #[test]
    fn confidence_gate_gates_only_extreme_rates() {
        // 0-of-4 gates (p-value 0.0256); the false-gate rate for a
        // 0.756 head is P(0-of-4) ≈ 0.35%.
        assert!(mtp_accept_gate_blocks(0, 4), "0-of-4 must gate");
        assert!(mtp_accept_gate_blocks(0, 64), "0-of-64 must gate");
        // A clearly-below-break-even head gates once the sample is large
        // enough for the test to have power (19/64 = 0.297).
        assert!(mtp_accept_gate_blocks(19, 64), "19-of-64 must gate");
    }

    #[test]
    fn confidence_gate_never_gates_a_healthy_head() {
        // The documented 0.756 head: at ~0.75 observed rates the p-value
        // is large at any sample size.
        assert!(!mtp_accept_gate_blocks(3, 4));
        assert!(!mtp_accept_gate_blocks(24, 32));
        assert!(!mtp_accept_gate_blocks(193, 256));
    }

    #[test]
    fn gate_history_is_bounded_and_preserves_rate() {
        // A long healthy phase must not persist forever: halving preserves
        // the rate while capping the window.
        let (mut a, mut t) = (10_000u64, 20_000u64); // rate 0.5
        mtp_bound_gate_history(&mut a, &mut t);
        assert!(t <= MTP_ACCEPT_GATE_HISTORY_CAP, "sample bounded");
        assert!(t > 0, "sample never empties");
        let rate = a as f64 / t as f64;
        assert!((rate - 0.5).abs() < 0.01, "rate preserved, got {rate}");
    }

    #[test]
    fn gate_history_under_cap_is_untouched() {
        let (mut a, mut t) = (300u64, 500u64); // under cap
        mtp_bound_gate_history(&mut a, &mut t);
        assert_eq!((a, t), (300, 500));
    }
}
