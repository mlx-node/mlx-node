use std::sync::atomic::Ordering;

use mlx_core::profiling::{
    GenerationProfile, MemorySnapshot, PROFILING_ENABLED, PROFILING_STORE, PhaseProfile,
    build_summary, is_active, push_generation, snapshot_memory,
};

/// Helper to create a test GenerationProfile with controlled values.
fn make_profile(
    label: &str,
    model_type: &str,
    num_tokens: u32,
    prompt_tokens: u32,
    prefill_ms: f64,
    decode_ms: f64,
    tps: f64,
    ttft_ms: f64,
) -> GenerationProfile {
    GenerationProfile {
        label: label.to_string(),
        model_type: model_type.to_string(),
        num_tokens,
        prompt_tokens,
        prefill_ms,
        decode_ms,
        total_ms: prefill_ms + decode_ms,
        tokens_per_second: tps,
        time_to_first_token_ms: ttft_ms,
        phases: vec![],
        mtp_mean_accepted_tokens: None,
        mtp_mean_accepted_tokens_total: None,
        mtp_acceptance_by_position: None,
        mtp_cycles: None,
        mtp_mean_depth: None,
        memory_before: None,
        memory_after: None,
    }
}

#[test]
fn test_build_summary_empty() {
    let summary = build_summary(&[]);
    assert_eq!(summary.total_tokens, 0);
    assert_eq!(summary.total_prompt_tokens, 0);
    assert_eq!(summary.avg_tokens_per_second, 0.0);
    assert_eq!(summary.avg_time_to_first_token_ms, 0.0);
    assert_eq!(summary.avg_prefill_ms, 0.0);
}

#[test]
fn test_build_summary_single_generation() {
    let profiles = vec![make_profile(
        "chat", "qwen3_5", 128, 42, 200.0, 2000.0, 64.0, 210.0,
    )];
    let summary = build_summary(&profiles);

    assert_eq!(summary.total_tokens, 128);
    assert_eq!(summary.total_prompt_tokens, 42);
    assert!((summary.avg_tokens_per_second - 64.0).abs() < 0.01);
    assert!((summary.avg_time_to_first_token_ms - 210.0).abs() < 0.01);
    assert!((summary.avg_prefill_ms - 200.0).abs() < 0.01);
}

#[test]
fn test_build_summary_multiple_generations() {
    let profiles = vec![
        make_profile("chat", "qwen3_5", 100, 40, 200.0, 2000.0, 50.0, 210.0),
        make_profile("chat", "qwen3_5", 200, 60, 300.0, 3000.0, 66.67, 310.0),
    ];
    let summary = build_summary(&profiles);

    assert_eq!(summary.total_tokens, 300);
    assert_eq!(summary.total_prompt_tokens, 100);
    // avg tps = (50 + 66.67) / 2 = 58.335
    assert!((summary.avg_tokens_per_second - 58.335).abs() < 0.01);
    // avg ttft = (210 + 310) / 2 = 260
    assert!((summary.avg_time_to_first_token_ms - 260.0).abs() < 0.01);
    // avg prefill = (200 + 300) / 2 = 250
    assert!((summary.avg_prefill_ms - 250.0).abs() < 0.01);
}

#[test]
fn test_is_active_reflects_atomic() {
    // Note: since these are global statics, tests may interact.
    // We save/restore state.
    let was_active = is_active();

    PROFILING_ENABLED.store(true, Ordering::Relaxed);
    assert!(is_active());

    PROFILING_ENABLED.store(false, Ordering::Relaxed);
    assert!(!is_active());

    // Restore
    PROFILING_ENABLED.store(was_active, Ordering::Relaxed);
}

#[test]
fn test_push_and_clear_generation() {
    // Save current state
    let was_active = is_active();
    let prev_count = PROFILING_STORE.lock().unwrap().len();

    // Push a profile
    let profile = make_profile("test", "test_model", 10, 5, 10.0, 100.0, 100.0, 12.0);
    push_generation(profile);

    let new_count = PROFILING_STORE.lock().unwrap().len();
    assert_eq!(new_count, prev_count + 1);

    // Verify the last entry
    let store = PROFILING_STORE.lock().unwrap();
    let last = store.last().unwrap();
    assert_eq!(last.label, "test");
    assert_eq!(last.model_type, "test_model");
    assert_eq!(last.num_tokens, 10);
    assert_eq!(last.prompt_tokens, 5);
    drop(store);

    // Clear
    PROFILING_STORE.lock().unwrap().clear();
    assert_eq!(PROFILING_STORE.lock().unwrap().len(), 0);

    // Restore
    PROFILING_ENABLED.store(was_active, Ordering::Relaxed);
}

#[test]
fn test_memory_snapshot_returns_valid_values() {
    let snap = snapshot_memory();
    // Memory values should be non-negative
    assert!(snap.active_bytes >= 0.0);
    assert!(snap.peak_bytes >= 0.0);
    assert!(snap.cache_bytes >= 0.0);
    // Peak should be >= active (peak tracks the max)
    assert!(snap.peak_bytes >= snap.active_bytes);
}

#[test]
fn test_generation_profile_with_phases() {
    let profile = GenerationProfile {
        label: "test_phases".to_string(),
        model_type: "qwen3".to_string(),
        num_tokens: 50,
        prompt_tokens: 20,
        prefill_ms: 100.0,
        decode_ms: 500.0,
        total_ms: 600.0,
        tokens_per_second: 100.0,
        time_to_first_token_ms: 110.0,
        phases: vec![
            PhaseProfile {
                name: "forward".to_string(),
                total_ms: 300.0,
                avg_us_per_token: 6000.0,
                count: 50,
            },
            PhaseProfile {
                name: "sample".to_string(),
                total_ms: 50.0,
                avg_us_per_token: 1000.0,
                count: 50,
            },
            PhaseProfile {
                name: "eval_token".to_string(),
                total_ms: 100.0,
                avg_us_per_token: 2000.0,
                count: 50,
            },
        ],
        mtp_mean_accepted_tokens: Some(1.5),
        mtp_mean_accepted_tokens_total: Some(2.5),
        mtp_acceptance_by_position: Some(vec![0.9, 0.5]),
        mtp_cycles: Some(10),
        mtp_mean_depth: Some(2.0),
        memory_before: Some(MemorySnapshot {
            active_bytes: 1e9,
            peak_bytes: 1.5e9,
            cache_bytes: 0.0,
        }),
        memory_after: Some(MemorySnapshot {
            active_bytes: 1.2e9,
            peak_bytes: 2.0e9,
            cache_bytes: 5e8,
        }),
    };

    assert_eq!(profile.phases.len(), 3);
    assert_eq!(profile.phases[0].name, "forward");
    assert_eq!(profile.phases[0].count, 50);
    assert_eq!(profile.mtp_cycles, Some(10));
    assert_eq!(profile.mtp_mean_depth, Some(2.0));
    assert_eq!(
        profile.mtp_acceptance_by_position.as_ref().unwrap(),
        &vec![0.9, 0.5]
    );
    assert!(profile.memory_before.is_some());
    assert!(profile.memory_after.is_some());
    assert_eq!(profile.memory_after.as_ref().unwrap().cache_bytes, 5e8);
}

#[test]
fn test_generation_profile_without_memory() {
    let profile = make_profile("no_mem", "qwen3", 10, 5, 10.0, 100.0, 100.0, 12.0);
    assert!(profile.memory_before.is_none());
    assert!(profile.memory_after.is_none());
}
