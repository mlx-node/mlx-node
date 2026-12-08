mod tests;

mod working_set_tests {
    use mlx_core::engine::memory_plan::test_hooks::automatic_hard_budget;
    use mlx_core::engine::memory_plan::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn resolve_working_set_uses_cuda_fallback_only_off_metal() {
        // Metal uses recommended working set directly and never falls back to CUDA total.
        assert_eq!(
            resolve_working_set(Some(96 * GIB), true, false, 128 * GIB),
            Some(96 * GIB)
        );
        assert_eq!(resolve_working_set(None, true, false, 128 * GIB), None);

        // Non-Metal CUDA prefers recommended working set, and falls back to total_device_bytes.
        assert_eq!(
            resolve_working_set(Some(120 * GIB), false, true, 128 * GIB),
            Some(120 * GIB)
        );
        assert_eq!(
            resolve_working_set(None, false, true, 128 * GIB),
            Some(128 * GIB)
        );
        assert_eq!(resolve_working_set(None, false, true, 0), None);

        // CPU-only host has no GPU working set.
        assert_eq!(resolve_working_set(None, false, false, 64 * GIB), None);
    }

    #[test]
    fn automatic_hard_budget_succeeds_on_gpu_hosts() {
        let has_metal = mlx_core::accelerator::host_has_metal();
        let has_cuda = mlx_core::accelerator::host_has_cuda();
        if has_metal || has_cuda {
            let ws = effective_working_set().expect("GPU host should expose a working set");
            assert!(ws > 0);
            let budget = automatic_hard_budget().expect("automatic_hard_budget should succeed");
            assert_eq!(budget, hard_budget_bytes(ws, None, Margin::Unguarded));
            assert!(budget > 0);
            if has_cuda && !has_metal {
                assert!(
                    recommended_working_set().is_some_and(|v| v > 0),
                    "CUDA mlx_max_recommended_working_set_size should report device memory"
                );
            }
        } else {
            assert!(automatic_hard_budget().is_err());
        }
    }
}
