use std::collections::HashMap;

use mlx_core::array::{enable_tf32, set_thread_tf32};
use mlx_core::models::qwen4_exp::decoder::prefix_state_fp32_enabled;
use mlx_core::models::qwen4_exp::precision::test_hooks::{
    cuda_q8_prefill_mode_is_bf16, cuda_qwen4_fast_enabled_for, metal_nax_active,
    metal_nax_active_for, should_bypass_sym_q8_nax_fallback,
};
use mlx_core::models::qwen4_exp::precision::{
    Plan, cpp_int8_prefill_disabled, cpp_moe_bm64_policy, cpp_nax_disabled, with_plan,
};
use mlx_core::models::qwen4_exp::tf32_enabled;

fn lookup_map(pairs: &[(&str, &str)]) -> Plan {
    let map: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    Plan::from_lookup(|k| map.get(k).cloned())
}

#[test]
fn presets_and_lossy_classification() {
    assert!(Plan::EXACT.is_exact());
    assert_eq!(Plan::EXACT.lossy_bits(), 0);
    assert!(Plan::EXACT.lossy_flags().is_empty());
    assert_eq!(Plan::EXACT.summary(), "exact");
    assert!(Plan::EXACT.allow_fused_decode_hc());
    assert!(Plan::EXACT.allow_unified_prefill_moe());
    assert!(Plan::EXACT.allow_tiled64());

    assert!(Plan::STRICT_REFERENCE.is_exact());
    assert_eq!(Plan::STRICT_REFERENCE.bits(), 0);
    assert_eq!(Plan::STRICT_REFERENCE.summary(), "strict_reference");
    assert!(!Plan::STRICT_REFERENCE.allow_fused_decode_hc());

    assert!(!Plan::DEFAULT_FAST.is_exact());
    assert_eq!(Plan::DEFAULT_FAST.lossy_bits(), Plan::LOSSY_MASK);
    assert_eq!(Plan::DEFAULT_FAST.lossy_flags().len(), 7);
    assert!(Plan::DEFAULT_FAST.summary().starts_with("fast["));
}

#[test]
fn env_mapping_preserves_legacy_toggles() {
    assert_eq!(lookup_map(&[]), Plan::DEFAULT_FAST);
    assert!(!lookup_map(&[("MLX_ENABLE_TF32", "0")]).allow_tf32());
    assert!(!lookup_map(&[("MLX_QWEN4_INT8_ACT", "0")]).allow_int8_prefill());
    assert!(!lookup_map(&[("MLX_QWEN4_PREFIX_STATE_FP32", "1")]).allow_int8_prefix_state());
    assert!(!lookup_map(&[("MLX_QWEN4_Q8_PREFILL_MODE", "bf16")]).allow_cuda_int8_q8_prefill());
    assert!(!lookup_map(&[("MLX_QWEN4_FORCE_NON_NAX", "1")]).allow_nax_accum());
    assert!(!lookup_map(&[("MLX_QWEN4_MOE_BM64", "0")]).allow_moe_bm64());
    assert!(!lookup_map(&[("MLX_QWEN4_CUDA_FAST", "0")]).allow_cuda_fast());
    assert!(!lookup_map(&[("MLX_QWEN4_FUSED_DECODE_HC", "0")]).allow_fused_decode_hc());
    assert!(!lookup_map(&[("MLX_QWEN4_PREFILL_MOE_LEGACY", "1")]).allow_unified_prefill_moe());
    assert!(!lookup_map(&[("MLX_QWEN4_TILED64", "0")]).allow_tiled64());

    // Turning off all lossy legacy env vars yields EXACT.
    let exact_via_legacy = lookup_map(&[
        ("MLX_ENABLE_TF32", "0"),
        ("MLX_QWEN4_INT8_ACT", "0"),
        ("MLX_QWEN4_PREFIX_STATE_FP32", "1"),
        ("MLX_QWEN4_Q8_PREFILL_MODE", "bf16"),
        ("MLX_QWEN4_FORCE_NON_NAX", "1"),
        ("MLX_QWEN4_MOE_BM64", "0"),
        ("MLX_QWEN4_CUDA_FAST", "0"),
    ]);
    assert_eq!(exact_via_legacy, Plan::EXACT);
    assert!(exact_via_legacy.is_exact());
}

#[test]
fn unified_plan_override_and_scoped_with_plan() {
    assert_eq!(lookup_map(&[("MLX_QWEN4_PLAN", "exact")]), Plan::EXACT);
    assert_eq!(
        lookup_map(&[("MLX_QWEN4_PLAN", "strict")]),
        Plan::STRICT_REFERENCE
    );
    assert_eq!(
        lookup_map(&[("MLX_QWEN4_PLAN", "exact,+tf32,-fused_decode_hc")]),
        Plan::EXACT.with(Plan::TF32).without(Plan::FUSED_DECODE_HC)
    );
    assert_eq!(
        lookup_map(&[("MLX_QWEN4_PLAN", "-int8_prefill_act,-moe_bm64")]),
        Plan::DEFAULT_FAST
            .without(Plan::INT8_PREFILL_ACT)
            .without(Plan::MOE_BM64)
    );

    let observed = with_plan(Plan::EXACT, || {
        let inner = Plan::current();
        let nested = with_plan(Plan::STRICT_REFERENCE, Plan::current);
        (inner, nested, Plan::current())
    });
    assert_eq!(observed, (Plan::EXACT, Plan::STRICT_REFERENCE, Plan::EXACT));
}

#[test]
fn with_plan_governs_nax_bm64_tf32_int8_and_cuda_fast_routes_pure_cpu() {
    // Plan::EXACT must genuinely turn off every lossy Rust and C++ route
    // predicate without touching the Metal/CUDA GPU.
    with_plan(Plan::EXACT, || {
        assert!(!tf32_enabled(), "Plan::EXACT must disable tf32_enabled");
        assert!(
            !enable_tf32(),
            "Plan::EXACT must disable MLX env::enable_tf32() on the calling thread"
        );
        assert!(
            !cuda_qwen4_fast_enabled_for(true),
            "Plan::EXACT must disable cuda_qwen4_fast_enabled"
        );
        assert!(
            !metal_nax_active_for(true),
            "Plan::EXACT must disable NAX_ACCUM"
        );
        assert!(
            !metal_nax_active(),
            "Plan::EXACT must short-circuit metal_nax_active to false"
        );
        assert!(
            prefix_state_fp32_enabled(),
            "Plan::EXACT must force FP32 prefix state"
        );
        assert!(
            cuda_q8_prefill_mode_is_bf16(),
            "Plan::EXACT must force BF16 CUDA Q8 prefill mode"
        );
        assert!(
            cpp_nax_disabled(),
            "Plan::EXACT must disable NAX in C++ Metal primitives"
        );
        assert_eq!(
            cpp_moe_bm64_policy(),
            0,
            "Plan::EXACT must force MoE BM64 off in C++ Metal primitives"
        );
        assert!(
            cpp_int8_prefill_disabled(),
            "Plan::EXACT must disable INT8 prefill act in C++ Metal primitives"
        );
        assert!(
            should_bypass_sym_q8_nax_fallback("affine", 8, 32, true, true),
            "Plan::EXACT must bypass symmetric Q8_0 Metal NAX fallback (q8_symmetric_128)"
        );
        assert!(
            should_bypass_sym_q8_nax_fallback("affine", 8, 32, false, false),
            "Plan::EXACT must bypass symmetric Q8_0 Metal NAX fallback (biases == None)"
        );
        assert!(
            !should_bypass_sym_q8_nax_fallback("affine", 8, 32, false, true),
            "General affine Q8_0 with explicit biases does not trigger symmetric NAX bypass"
        );
        assert!(
            !should_bypass_sym_q8_nax_fallback("q4k", 4, 32, true, true),
            "Non-affine modes do not trigger symmetric Q8_0 NAX bypass"
        );
    });

    // Plan::DEFAULT_FAST must re-enable the fast routes cleanly.
    with_plan(Plan::DEFAULT_FAST, || {
        assert!(tf32_enabled());
        assert!(enable_tf32());
        assert!(cuda_qwen4_fast_enabled_for(true));
        assert!(!cuda_qwen4_fast_enabled_for(false));
        assert!(metal_nax_active_for(true));
        assert!(!metal_nax_active_for(false));
        assert!(!prefix_state_fp32_enabled());
        assert!(!cpp_nax_disabled());
        assert_eq!(cpp_moe_bm64_policy(), -1);
        assert!(!cpp_int8_prefill_disabled());
        assert!(!should_bypass_sym_q8_nax_fallback(
            "affine", 8, 32, true, true
        ));
        assert!(!should_bypass_sym_q8_nax_fallback(
            "affine", 8, 32, false, false
        ));
    });

    // Selective bit clearing: disable ONLY MOE_BM64 while keeping NAX_ACCUM on.
    with_plan(Plan::DEFAULT_FAST.without(Plan::MOE_BM64), || {
        assert!(metal_nax_active_for(true));
        assert!(!cpp_nax_disabled());
        assert_eq!(cpp_moe_bm64_policy(), 0);
    });

    // Unwind safety: panic inside with_plan(Plan::EXACT) must restore C++ and Rust state.
    let panicked = std::panic::catch_unwind(|| {
        with_plan(Plan::EXACT, || {
            assert!(cpp_nax_disabled());
            panic!("simulated failure inside with_plan");
        });
    });
    assert!(panicked.is_err());
    with_plan(Plan::DEFAULT_FAST, || {
        assert!(!cpp_nax_disabled());
        assert_eq!(cpp_moe_bm64_policy(), -1);
    });
}

#[test]
fn env_plan_exact_disables_mlx_tf32_across_threads_without_mlx_enable_tf32() {
    // When invoked as the isolated child process, verify the real startup path:
    // `MLX_QWEN4_PLAN=exact` with `MLX_ENABLE_TF32` unset must flip MLX's actual
    // `mlx::core::env::enable_tf32()` to `false` on both the main thread and a
    // freshly spawned worker thread (simulating Qwen4's dedicated ModelThread),
    // and `with_plan(Plan::DEFAULT_FAST, ...)` must restore `false` on exit.
    if std::env::var_os("MLX_QWEN4_PRECISION_CHILD_CHECK").is_some() {
        assert_eq!(Plan::current(), Plan::EXACT);
        assert!(
            !enable_tf32(),
            "MLX_QWEN4_PLAN=exact must disable mlx::core::env::enable_tf32() on main thread"
        );
        assert!(cpp_nax_disabled());
        assert_eq!(cpp_moe_bm64_policy(), 0);
        assert!(cpp_int8_prefill_disabled());

        // Verify a separate worker thread (like ModelThread) also observes TF32=false
        // on its first Plan::current() read, and preserves it across nested with_plan.
        std::thread::spawn(|| {
            assert_eq!(Plan::current(), Plan::EXACT);
            assert!(
                !enable_tf32(),
                "MLX_QWEN4_PLAN=exact must disable mlx::core::env::enable_tf32() on worker thread"
            );
            with_plan(Plan::DEFAULT_FAST, || {
                assert!(enable_tf32());
                assert!(!cpp_nax_disabled());
            });
            // Restored to Plan::EXACT's TF32=false after leaving with_plan!
            assert!(
                !enable_tf32(),
                "leaving with_plan must restore MLX_QWEN4_PLAN=exact's TF32=false"
            );
            assert!(cpp_nax_disabled());
        })
        .join()
        .expect("worker thread panicked");
        return;
    }

    // Parent test: verify legacy behavior first on an isolated thread (when
    // MLX_QWEN4_PLAN is unset and caller explicitly sets thread TF32, with_plan
    // restores the caller's previous thread TF32 mode).
    std::thread::spawn(|| {
        set_thread_tf32(Some(false));
        assert!(!enable_tf32());
        with_plan(Plan::DEFAULT_FAST, || {
            assert!(enable_tf32());
        });
        assert!(
            !enable_tf32(),
            "with_plan must restore prior explicit thread_tf32(Some(false))"
        );
        set_thread_tf32(None);
    })
    .join()
    .expect("restore check thread panicked");

    // Spawn a clean child running only this test with `MLX_QWEN4_PLAN=exact`
    // and `MLX_ENABLE_TF32` explicitly removed. Pure CPU, zero GPU calls.
    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "precision_tests::env_plan_exact_disables_mlx_tf32_across_threads_without_mlx_enable_tf32",
            "--nocapture",
        ])
        .env("MLX_QWEN4_PRECISION_CHILD_CHECK", "1")
        .env("MLX_QWEN4_PLAN", "exact")
        .env_remove("MLX_ENABLE_TF32")
        .output()
        .expect("spawn child test");
    assert!(
        output.status.success(),
        "child test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
