mod skip_predicate_tests {
    use mlx_core::test_support::metal_device_absent_when;

    /// `MLX_TEST_REQUIRE_METAL=1` must remove the skip licence for the device-
    /// absence strings too, not just for config failures.
    ///
    /// Catches, verified by mutation: reverting the wrapper to an unconditional
    /// `msg.contains(...)`, i.e. deleting the `require_metal` term. The sibling
    /// below survives that mutation, which is why this case exists separately.
    ///
    /// It is the whole reason the env var exists: on a Metal runner a device
    /// init failure has to fail the leg, and the log-scraping guard that used to
    /// carry that job structurally could not — see `metal_device_absent`.
    #[test]
    fn require_metal_forbids_a_skip() {
        for absent in [
            "Metal GPU not available",
            "No Metal device found",
            "paged init failed: Metal GPU not available",
        ] {
            assert!(
                !metal_device_absent_when(true, absent),
                "with MLX_TEST_REQUIRE_METAL=1 even a device-less host must fail loudly: {absent}"
            );
            assert!(
                metal_device_absent_when(false, absent),
                "without it the licence is unchanged: {absent}"
            );
        }
    }

    #[test]
    fn only_device_absence_licenses_a_paged_test_to_skip() {
        for absent in [
            "Metal GPU not available",
            "No Metal device found",
            "paged init failed: Metal GPU not available",
        ] {
            // The pure form, not `metal_device_absent`: this arm asserts that
            // device absence licenses a skip, which is only true while
            // MLX_TEST_REQUIRE_METAL is unset. Reading the env here would make
            // the test assert the ambient environment rather than the
            // predicate, and it fails on any run that sets the var — which the
            // `cargo test` CI leg now does for every test in the crate.
            assert!(
                metal_device_absent_when(false, absent),
                "a genuinely device-less host must still be able to skip: {absent}"
            );
        }
        for real_failure in [
            "LayerKVPool::new: num_blocks must be > 0",
            "LayerKVPool::new: config.num_layers must be > 0",
            "LayerKVPool allocation failed",
            "block_size must be > 0",
        ] {
            assert!(
                !metal_device_absent_when(false, real_failure),
                "a config/caller failure must fail the test, not silently skip it: \
                 {real_failure}"
            );
        }
    }
}
