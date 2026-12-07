mod attention;
mod config;
mod experts;
mod forward;
mod persistence;
mod spans;
mod viterbi;
mod yarn;

mod tests {
    use mlx_core::models::privacy_filter::{
        Calibration, PrivacyCalibration, PrivacyFilterModel, PrivacyFilterModelJs,
        merge_calibration,
    };

    #[test]
    fn merge_calibration_uses_default_when_no_overrides() {
        let default = Calibration {
            transition_bias_background_stay: 1.5,
            transition_bias_inside_to_end: -0.25,
            ..Calibration::default()
        };
        let merged = merge_calibration(&default, None);
        assert_eq!(merged.transition_bias_background_stay, 1.5);
        assert_eq!(merged.transition_bias_inside_to_end, -0.25);
    }

    #[test]
    fn merge_calibration_overrides_per_field() {
        let default = Calibration {
            transition_bias_background_stay: 1.5,
            transition_bias_inside_to_end: -0.25,
            ..Calibration::default()
        };
        let overrides = PrivacyCalibration {
            transition_bias_background_stay: Some(0.0),
            transition_bias_background_to_start: None,
            transition_bias_end_to_background: None,
            transition_bias_end_to_start: None,
            transition_bias_inside_to_continue: Some(2.5),
            transition_bias_inside_to_end: None,
        };
        let merged = merge_calibration(&default, Some(&overrides));
        // Overridden:
        assert_eq!(merged.transition_bias_background_stay, 0.0);
        assert_eq!(merged.transition_bias_inside_to_continue, 2.5);
        // Inherited from default:
        assert_eq!(merged.transition_bias_inside_to_end, -0.25);
        // Inherited zero-default:
        assert_eq!(merged.transition_bias_end_to_start, 0.0);
    }

    fn checkpoint_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(".cache/models/privacy-filter")
    }

    /// Soak test for the cadence-gated cache clear in `classify()`
    /// (`mlx_core::array::memory::maybe_clear_cache_for_privacy_filter_call`).
    ///
    /// Runs `classify()` well past several cadence boundaries (default
    /// interval is 8; 50 calls crosses it 6 times) and asserts MLX's
    /// cache memory does not grow monotonically call-over-call — i.e.
    /// gating the clear to every Nth call still bounds steady-state
    /// footprint, it just amortizes the stall+wipe cost instead of
    /// paying it on every single call.
    #[test]
    #[ignore = "requires .cache/models/privacy-filter — run with --ignored"]
    fn classify_soak_cache_bounded() {
        use mlx_core::array::memory::get_cache_memory;

        let inner = PrivacyFilterModel::load_from_dir(&checkpoint_dir()).expect("load model");
        let model = PrivacyFilterModelJs::from_inner(inner);

        let text = "Hi I am Alice Smith, email alice@example.com";

        // Warm up so first-call-only costs (e.g. any one-time kernel
        // compilation) don't skew the "unbounded growth" comparison below.
        model
            .classify(text.to_string(), None)
            .expect("warmup classify");
        let cache_after_warmup = get_cache_memory();

        for _ in 0..50 {
            model.classify(text.to_string(), None).expect("classify");
        }
        let cache_after_soak = get_cache_memory();

        // Bound rather than assert exact equality: allocator fragmentation
        // can shift this a little run to run, but it must not scale with
        // the number of calls (50 calls at unconditional-clear-per-call
        // would stay ~flat too; this guards against a regression back to
        // "never clear" rather than proving the OLD unconditional-clear
        // behavior specifically).
        assert!(
            cache_after_soak <= cache_after_warmup * 3.0 + 16.0 * 1024.0 * 1024.0,
            "cache memory grew unboundedly over 50 classify() calls: \
             after_warmup={cache_after_warmup} after_soak={cache_after_soak}",
        );
    }
}
