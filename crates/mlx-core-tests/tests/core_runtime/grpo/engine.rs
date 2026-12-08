use mlx_core::grpo::engine::{
    GRPOEngineConfig, compute_balanced_valid_indices, compute_reward_stats,
};

#[test]
fn test_compute_reward_stats() {
    use std::f64::consts::SQRT_2;
    let rewards = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let (mean, std) = compute_reward_stats(&rewards);
    assert!((mean - 3.0).abs() < 0.001);
    assert!((std - SQRT_2).abs() < 0.01);
}

#[test]
fn test_compute_reward_stats_empty() {
    let rewards: Vec<f64> = vec![];
    let (mean, std) = compute_reward_stats(&rewards);
    assert_eq!(mean, 0.0);
    assert_eq!(std, 0.0);
}

fn mk_reasons(len: usize, degenerate_idxs: &[usize]) -> Vec<String> {
    (0..len)
        .map(|i| {
            if degenerate_idxs.contains(&i) {
                "length".to_string()
            } else {
                "stop".to_string()
            }
        })
        .collect()
}

#[test]
fn test_balanced_filter_no_filtering() {
    // 3 prompts * 4 completions = 12, none degenerate
    let reasons = mk_reasons(12, &[]);
    let tokens = vec![10u32; 12];
    let (valid, eff, counts) = compute_balanced_valid_indices(&reasons, &tokens, 3, 4, 100);
    assert_eq!(eff, 4);
    assert_eq!(valid.len(), 3 * 4);
    assert_eq!(valid, (0..12).collect::<Vec<_>>());
    assert_eq!(counts, vec![4, 4, 4]);
}

#[test]
fn test_balanced_filter_uniform_drop() {
    // 3 prompts * 4 = 12, drop 1 from each prompt: indices 0, 4, 8
    // All those have finish_reason=length AND token_count >= threshold
    let reasons = mk_reasons(12, &[0, 4, 8]);
    let mut tokens = vec![10u32; 12];
    tokens[0] = 200;
    tokens[4] = 200;
    tokens[8] = 200;
    let (valid, eff, counts) = compute_balanced_valid_indices(&reasons, &tokens, 3, 4, 100);
    assert_eq!(eff, 3);
    assert_eq!(valid.len(), 3 * 3);
    // Prompt 0: survivors [1,2,3], prompt 1: [5,6,7], prompt 2: [9,10,11]
    assert_eq!(valid, vec![1, 2, 3, 5, 6, 7, 9, 10, 11]);
    assert_eq!(counts, vec![3, 3, 3]);
}

#[test]
fn test_balanced_filter_uneven_drop() {
    // 3 prompts * 4 = 12
    // Prompt 0 loses 1 (idx 0), prompt 1 loses 3 (idxs 4,5,6), prompt 2 loses 0
    let reasons = mk_reasons(12, &[0, 4, 5, 6]);
    let mut tokens = vec![10u32; 12];
    for &i in &[0usize, 4, 5, 6] {
        tokens[i] = 200;
    }
    let (valid, eff, counts) = compute_balanced_valid_indices(&reasons, &tokens, 3, 4, 100);
    // min survivors = 1 (prompt 1 kept only idx 7)
    assert_eq!(eff, 1);
    assert_eq!(counts, vec![3, 1, 4]);
    assert_eq!(valid.len(), 3);
    // prompt 0 first survivor = 1, prompt 1 = 7, prompt 2 = 8
    assert_eq!(valid, vec![1, 7, 8]);
}

#[test]
fn test_balanced_filter_all_from_one_prompt() {
    // 3 prompts * 4 = 12; prompt 1 loses ALL 4 completions (idxs 4-7)
    let reasons = mk_reasons(12, &[4, 5, 6, 7]);
    let mut tokens = vec![10u32; 12];
    for t in tokens.iter_mut().skip(4).take(4) {
        *t = 200;
    }
    let (valid, eff, counts) = compute_balanced_valid_indices(&reasons, &tokens, 3, 4, 100);
    assert_eq!(eff, 0);
    assert_eq!(valid.len(), 0);
    assert_eq!(counts, vec![4, 0, 4]);
}

#[test]
fn test_balanced_filter_asymmetric_whole_loss() {
    // 2 prompts * 3 = 6; prompt 0 keeps all, prompt 1 loses all
    let reasons = mk_reasons(6, &[3, 4, 5]);
    let mut tokens = vec![10u32; 6];
    for t in tokens.iter_mut().skip(3).take(3) {
        *t = 200;
    }
    let (valid, eff, counts) = compute_balanced_valid_indices(&reasons, &tokens, 2, 3, 100);
    assert_eq!(eff, 0);
    assert_eq!(valid.len(), 0);
    assert_eq!(counts, vec![3, 0]);
}

#[test]
fn test_balanced_filter_rectangular_invariant() {
    // Random-ish but deterministic: 4 prompts * 5 = 20
    // prompt 0 loses 0, prompt 1 loses 2 (idxs 6, 8), prompt 2 loses 1 (idx 11), prompt 3 loses 4 (15,16,17,18)
    let degenerate = vec![6usize, 8, 11, 15, 16, 17, 18];
    let reasons = mk_reasons(20, &degenerate);
    let mut tokens = vec![10u32; 20];
    for &i in &degenerate {
        tokens[i] = 200;
    }
    let (valid, eff, counts) = compute_balanced_valid_indices(&reasons, &tokens, 4, 5, 100);
    // Survivor counts: [5, 3, 4, 1] → min = 1
    assert_eq!(counts, vec![5, 3, 4, 1]);
    assert_eq!(eff, 1);
    // Rectangular: 4 * 1 = 4
    assert_eq!(valid.len(), 4);
    // First survivor of each prompt: 0 (p0), 5 (p1 first non-degen), 10 (p2 first non-degen), 19 (p3 only survivor)
    assert_eq!(valid, vec![0, 5, 10, 19]);
    // Verify divisibility
    assert_eq!(valid.len() % 4, 0);
}

#[test]
fn test_balanced_filter_length_but_under_threshold() {
    // finish_reason == "length" but token_count < threshold → NOT degenerate
    let reasons = mk_reasons(6, &[0, 1, 2, 3, 4, 5]);
    let tokens = vec![50u32; 6]; // below threshold 100
    let (valid, eff, counts) = compute_balanced_valid_indices(&reasons, &tokens, 2, 3, 100);
    assert_eq!(eff, 3);
    assert_eq!(valid.len(), 6);
    assert_eq!(counts, vec![3, 3]);
}

#[test]
fn test_balanced_filter_empty_inputs() {
    let (valid, eff, counts) = compute_balanced_valid_indices(&[], &[], 0, 4, 100);
    assert_eq!(eff, 0);
    assert!(valid.is_empty());
    assert!(counts.is_empty());
}

// --- GRPOEngineConfig::validate (model-free; runs once before the train
//     loop via each engine constructor) -----------------------------------

#[test]
fn validate_rejects_zero_max_completion_length() {
    // A 0 budget would make every completion an empty "length"-capped
    // sample → all-filtered SKIP → silent no-op training. Reject up front.
    let cfg = GRPOEngineConfig {
        max_completion_length: Some(0),
        ..Default::default()
    };
    let err = cfg.validate().expect_err("zero budget must be rejected");
    assert!(
        err.reason.contains("max_completion_length must be > 0"),
        "unexpected error: {}",
        err.reason
    );
}

#[test]
fn validate_rejects_negative_max_completion_length() {
    let cfg = GRPOEngineConfig {
        max_completion_length: Some(-1),
        ..Default::default()
    };
    let err = cfg
        .validate()
        .expect_err("negative budget must be rejected");
    assert!(
        err.reason.contains("max_completion_length must be > 0"),
        "unexpected error: {}",
        err.reason
    );
}

#[test]
fn validate_accepts_positive_and_absent_max_completion_length() {
    // Default (Some(256)) and an explicit positive both pass.
    assert!(GRPOEngineConfig::default().validate().is_ok());
    let cfg = GRPOEngineConfig {
        max_completion_length: Some(1),
        ..Default::default()
    };
    assert!(cfg.validate().is_ok());
    // Absent (None) means "no explicit limit" and is allowed.
    let cfg_none = GRPOEngineConfig {
        max_completion_length: None,
        ..Default::default()
    };
    assert!(cfg_none.validate().is_ok());
}
