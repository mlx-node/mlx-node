use mlx_core::array::MxArray;
use mlx_core::grpo::loss::{GRPOLossConfig, grpo_loss};

// Helper to create 2D MxArray from f32 data
fn array_2d(data: &[f32], rows: i64, cols: i64) -> MxArray {
    MxArray::from_float32(data, &[rows, cols]).unwrap()
}

// Helper to create 1D MxArray from f32 data
fn array_1d(data: &[f32]) -> MxArray {
    MxArray::from_float32(data, &[data.len() as i64]).unwrap()
}

// Helper to get f32 value from scalar MxArray
fn to_scalar(arr: &MxArray) -> f32 {
    arr.to_float32().unwrap()[0]
}

// Helper to create default config
fn default_config() -> GRPOLossConfig {
    GRPOLossConfig::default()
}

// ==================== Loss Variants ====================

#[test]
fn test_grpo_loss_basic() {
    // Simple case: equal log probs (ratio=1), positive advantages
    let per_token_logps = array_2d(&[-1.0, -1.0, -1.0, -1.0], 2, 2);
    let old_per_token_logps = array_2d(&[-1.0, -1.0, -1.0, -1.0], 2, 2);
    let advantages = array_1d(&[1.0, 1.0]);
    let completion_mask = array_2d(&[1.0, 1.0, 1.0, 1.0], 2, 2);

    let config = GRPOLossConfig {
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    // When ratio=1 and advantages=1, loss = -min(1*1, 1*1) = -1
    let loss_val = to_scalar(&loss);
    assert!(
        (loss_val - (-1.0)).abs() < 1e-5,
        "Expected loss ~ -1.0, got {}",
        loss_val
    );
}

#[test]
fn test_bnpo_loss_computation() {
    // BNPO: sum(loss * mask) / sum(mask)
    let per_token_logps = array_2d(&[-1.0, -1.0, -1.0, -1.0], 2, 2);
    let old_per_token_logps = array_2d(&[-1.0, -1.0, -1.0, -1.0], 2, 2);
    let advantages = array_1d(&[1.0, 2.0]);
    let completion_mask = array_2d(&[1.0, 1.0, 1.0, 1.0], 2, 2);

    let config = GRPOLossConfig {
        loss_type: "bnpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    // With ratio=1, advantages [1,2], and 4 tokens:
    // per_token_loss = -min(1*A, 1*A) = -A
    // For seq 0: [-1, -1], seq 1: [-2, -2]
    // Total = -1 -1 -2 -2 = -6
    // BNPO = -6 / 4 = -1.5
    let loss_val = to_scalar(&loss);
    assert!(
        (loss_val - (-1.5)).abs() < 1e-5,
        "Expected loss ~ -1.5, got {}",
        loss_val
    );
}

#[test]
fn test_dr_grpo_loss_computation() {
    // Dr.GRPO: sum(loss * mask) / actual_token_count
    // Now uses actual token count instead of batch_size * max_length
    let per_token_logps = array_2d(&[-1.0, -1.0, -1.0, -1.0], 2, 2);
    let old_per_token_logps = array_2d(&[-1.0, -1.0, -1.0, -1.0], 2, 2);
    let advantages = array_1d(&[1.0, 2.0]);
    let completion_mask = array_2d(&[1.0, 1.0, 1.0, 1.0], 2, 2);

    let config = GRPOLossConfig {
        loss_type: "dr_grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    // Total loss = -6, normalizer = sum(mask) = 4 (actual token count)
    // Dr.GRPO = -6 / 4 = -1.5
    let loss_val = to_scalar(&loss);
    assert!(
        (loss_val - (-1.5)).abs() < 1e-5,
        "Expected loss ~ -1.5, got {}",
        loss_val
    );
}

#[test]
fn test_dr_grpo_with_padding() {
    // Test Dr.GRPO with partial masking (simulating shorter sequences)
    // This tests the key fix: shorter sequences should not be underweighted
    let per_token_logps = array_2d(&[-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0], 2, 4);
    let old_per_token_logps = array_2d(&[-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0], 2, 4);
    let advantages = array_1d(&[1.0, 1.0]);
    // First sequence: 2 real tokens, second: 1 real token (3 total, not 8)
    let completion_mask = array_2d(&[1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 2, 4);

    let config = GRPOLossConfig {
        loss_type: "dr_grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    // With ratio=1 and advantages=1, per_token_loss = -1 for each token
    // Only 3 tokens are real (mask=1), so total loss = -3
    // Normalizer = sum(mask) = 3 (actual token count)
    // Dr.GRPO = -3 / 3 = -1.0
    //
    // OLD behavior would have been: -3 / (2 * 4) = -3/8 = -0.375
    // This caused underfitting as loss was artificially reduced for shorter sequences
    let loss_val = to_scalar(&loss);
    assert!(
        (loss_val - (-1.0)).abs() < 1e-5,
        "Expected loss ~ -1.0 (actual tokens), got {}",
        loss_val
    );
}

#[test]
fn test_dapo_loss_computation() {
    // DAPO: sum(loss * mask) / num_items
    let per_token_logps = array_2d(&[-1.0, -1.0, -1.0, -1.0], 2, 2);
    let old_per_token_logps = array_2d(&[-1.0, -1.0, -1.0, -1.0], 2, 2);
    let advantages = array_1d(&[1.0, 2.0]);
    let completion_mask = array_2d(&[1.0, 1.0, 1.0, 1.0], 2, 2);

    let config = GRPOLossConfig {
        loss_type: "dapo".to_string(),
        num_items_in_batch: Some(3.0),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    // Total loss = -6, DAPO = -6 / 3 = -2.0
    let loss_val = to_scalar(&loss);
    assert!(
        (loss_val - (-2.0)).abs() < 1e-5,
        "Expected loss ~ -2.0, got {}",
        loss_val
    );
}

// ==================== Importance Sampling ====================

#[test]
fn test_importance_ratio_clipping() {
    // Test that clipping happens in grpo_loss
    // Large log ratio would give ratio >> 1 + epsilon
    let per_token_logps = array_2d(&[0.0], 1, 1);
    let old_per_token_logps = array_2d(&[-10.0], 1, 1); // Log ratio = 10, exp(10) ≈ 22026
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        epsilon_low: 0.2,
        epsilon_high: Some(0.2),
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    // With clipping to [0.8, 1.2] and positive advantage,
    // loss = -min(22026*1, 1.2*1) = -1.2
    let loss_val = to_scalar(&loss);
    assert!(
        (loss_val - (-1.2)).abs() < 1e-5,
        "Expected loss ~ -1.2 (clipped), got {}",
        loss_val
    );
}

// ==================== PPO Clipping ====================

#[test]
fn test_clip_epsilon_symmetric() {
    // Test symmetric clipping (epsilon_low = epsilon_high)
    let per_token_logps = array_2d(&[0.0], 1, 1);
    let old_per_token_logps = array_2d(&[-5.0], 1, 1); // Ratio = exp(5) >> 1.2
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        epsilon_low: 0.1,
        epsilon_high: None, // Same as epsilon_low
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    // Clipped to [0.9, 1.1], loss = -1.1
    let loss_val = to_scalar(&loss);
    assert!(
        (loss_val - (-1.1)).abs() < 1e-5,
        "Expected loss ~ -1.1, got {}",
        loss_val
    );
}

#[test]
fn test_clip_epsilon_asymmetric() {
    // Test asymmetric clipping (different epsilon values)
    let per_token_logps = array_2d(&[0.0], 1, 1);
    let old_per_token_logps = array_2d(&[-5.0], 1, 1);
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        epsilon_low: 0.2,
        epsilon_high: Some(0.5), // Asymmetric: [0.8, 1.5]
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    // Clipped to [0.8, 1.5], loss = -1.5
    let loss_val = to_scalar(&loss);
    assert!(
        (loss_val - (-1.5)).abs() < 1e-5,
        "Expected loss ~ -1.5, got {}",
        loss_val
    );
}

#[test]
fn test_surrogate_objective_min() {
    // Test that we take minimum of clipped and unclipped
    // When ratio < 1 and advantage > 0, unclipped is smaller
    let per_token_logps = array_2d(&[-2.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1.0], 1, 1); // Ratio = exp(-1) ≈ 0.368
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        epsilon_low: 0.2,
        epsilon_high: Some(0.2),
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    // ratio ≈ 0.368 < 0.8 (lower clip), clipped = 0.8
    // min(0.368 * 1, 0.8 * 1) = 0.368
    // loss = -0.368
    let loss_val = to_scalar(&loss);
    let expected = -((-1.0_f32).exp());
    assert!(
        (loss_val - expected).abs() < 1e-5,
        "Expected loss ~ {}, got {}",
        expected,
        loss_val
    );
}

// ==================== KL Divergence ====================

#[test]
fn test_kl_divergence_computation() {
    // Test KL penalty is added correctly
    let per_token_logps = array_2d(&[-1.0, -1.0], 1, 2);
    let old_per_token_logps = array_2d(&[-1.0, -1.0], 1, 2);
    let ref_per_token_logps = array_2d(&[-2.0, -2.0], 1, 2);
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0, 1.0], 1, 2);

    let config = GRPOLossConfig {
        beta: 0.5,
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        Some(&ref_per_token_logps),
    )
    .unwrap();

    // Base loss = -1.0 (from ratio=1, adv=1)
    // KL = exp(-1) - (-1) - 1 = exp(-1) + 1 - 1 = exp(-1) ≈ 0.368
    // KL penalty = 0.5 * 0.368 ≈ 0.184 per token
    // Total = -1 + 0.184 ≈ -0.816
    let loss_val = to_scalar(&loss);
    let expected_kl = (-1.0_f32).exp();
    let expected_loss = -1.0 + 0.5 * expected_kl;
    assert!(
        (loss_val - expected_loss).abs() < 1e-4,
        "Expected loss ~ {}, got {}",
        expected_loss,
        loss_val
    );
}

#[test]
fn test_kl_coefficient_scaling() {
    // KL penalty scales with beta
    let per_token_logps = array_2d(&[-1.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1.0], 1, 1);
    let ref_per_token_logps = array_2d(&[-2.0], 1, 1);
    let advantages = array_1d(&[0.0]); // Zero advantage to isolate KL
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config_small = GRPOLossConfig {
        beta: 0.1,
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let config_large = GRPOLossConfig {
        beta: 1.0,
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss_small = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config_small,
        Some(&ref_per_token_logps),
    )
    .unwrap();

    let loss_large = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config_large,
        Some(&ref_per_token_logps),
    )
    .unwrap();

    let loss_small_val = to_scalar(&loss_small);
    let loss_large_val = to_scalar(&loss_large);

    // With zero advantages, loss is purely KL penalty
    // loss_large should be 10x loss_small
    assert!(
        (loss_large_val / loss_small_val - 10.0).abs() < 1e-4,
        "Expected 10x ratio, got {} / {} = {}",
        loss_large_val,
        loss_small_val,
        loss_large_val / loss_small_val
    );
}

// ==================== Edge Cases ====================

#[test]
fn test_all_padding_mask() {
    // All tokens masked should give zero loss (division by clamped mask)
    let per_token_logps = array_2d(&[-1.0, -1.0], 1, 2);
    let old_per_token_logps = array_2d(&[-1.0, -1.0], 1, 2);
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[0.0, 0.0], 1, 2);

    let config = GRPOLossConfig {
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    let loss_val = to_scalar(&loss);
    assert!(
        loss_val.abs() < 1e-5,
        "Expected loss ~ 0 with all padding, got {}",
        loss_val
    );
}

#[test]
fn test_zero_advantages() {
    // Zero advantages should give zero loss (ignoring KL)
    let per_token_logps = array_2d(&[-1.0, -1.0], 1, 2);
    let old_per_token_logps = array_2d(&[-1.0, -1.0], 1, 2);
    let advantages = array_1d(&[0.0]);
    let completion_mask = array_2d(&[1.0, 1.0], 1, 2);

    let config = GRPOLossConfig {
        beta: 0.0,
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    let loss_val = to_scalar(&loss);
    assert!(
        loss_val.abs() < 1e-5,
        "Expected loss ~ 0 with zero advantages, got {}",
        loss_val
    );
}

#[test]
fn test_negative_advantages() {
    // Negative advantages should give positive loss contribution
    let per_token_logps = array_2d(&[-1.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1.0], 1, 1);
    let advantages = array_1d(&[-1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    // ratio=1, adv=-1, loss = -min(1*-1, 1*-1) = -(-1) = 1
    let loss_val = to_scalar(&loss);
    assert!(
        (loss_val - 1.0).abs() < 1e-5,
        "Expected loss ~ 1.0, got {}",
        loss_val
    );
}

// ==================== Numerical Stability ====================

#[test]
fn test_exp_overflow_prevention() {
    // Very large log ratios should not cause overflow due to clamping
    let per_token_logps = array_2d(&[0.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1000.0], 1, 1); // Huge log ratio
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    let loss_val = to_scalar(&loss);
    // Should not be NaN or inf
    assert!(
        loss_val.is_finite(),
        "Expected finite loss, got {}",
        loss_val
    );
}

#[test]
fn test_exp_underflow_prevention() {
    // Very negative log ratios should not cause issues
    let per_token_logps = array_2d(&[-1000.0], 1, 1);
    let old_per_token_logps = array_2d(&[0.0], 1, 1); // Very negative log ratio
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    let loss_val = to_scalar(&loss);
    assert!(
        loss_val.is_finite(),
        "Expected finite loss, got {}",
        loss_val
    );
}

#[test]
fn test_overflow_with_large_advantages() {
    // Test the specific overflow scenario: large log ratio + large advantage
    // exp(88) ≈ 1.65e38, multiplied by 10.0 would cause Inf without post-exp clamping
    let per_token_logps = array_2d(&[0.0], 1, 1);
    let old_per_token_logps = array_2d(&[-100.0], 1, 1); // log ratio = 100 (clamped to 88)
    let advantages = array_1d(&[10.0]); // Large advantage
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    let loss_val = to_scalar(&loss);
    assert!(
        loss_val.is_finite(),
        "Expected finite loss with large log ratio and large advantage, got {}",
        loss_val
    );
}

#[test]
fn test_no_nan_with_masked_overflow() {
    // Test NaN prevention: overflow * 0 (masked) should not produce NaN
    // This tests the specific bug where Inf * mask(0) = NaN
    let per_token_logps = array_2d(&[0.0, -1.0], 1, 2);
    let old_per_token_logps = array_2d(&[-100.0, -1.0], 1, 2); // First token has huge ratio
    let advantages = array_1d(&[100.0]); // Large advantage to trigger overflow without fix
    let completion_mask = array_2d(&[0.0, 1.0], 1, 2); // First token is masked (padding)

    let config = GRPOLossConfig {
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    let loss_val = to_scalar(&loss);
    assert!(
        !loss_val.is_nan(),
        "Expected non-NaN loss when masked overflow occurs, got NaN"
    );
    assert!(
        loss_val.is_finite(),
        "Expected finite loss, got {}",
        loss_val
    );
}

#[test]
fn test_extreme_advantages_clamped() {
    // Test that extreme advantages are clamped to prevent overflow
    let per_token_logps = array_2d(&[-1.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1.0], 1, 1); // ratio = 1
    let advantages = array_1d(&[1000.0]); // Extremely large advantage
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    )
    .unwrap();

    let loss_val = to_scalar(&loss);
    assert!(
        loss_val.is_finite(),
        "Expected finite loss with extreme advantages, got {}",
        loss_val
    );
    // With clamping to [-100, 100], the effective advantage is 100
    // loss = -min(1*100, 1*100) = -100 (but clips at 100 so stays bounded)
    assert!(
        (loss_val - (-100.0)).abs() < 1e-3,
        "Expected loss ~ -100 (clamped), got {}",
        loss_val
    );
}

// ==================== Input Validation ====================

#[test]
fn test_shape_mismatch_error() {
    let per_token_logps = array_2d(&[-1.0, -1.0], 1, 2);
    let old_per_token_logps = array_2d(&[-1.0, -1.0, -1.0], 1, 3); // Wrong shape
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0, 1.0], 1, 2);

    let config = default_config();

    let result = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    );

    match result {
        Ok(_) => panic!("Expected error for shape mismatch"),
        Err(e) => assert!(
            e.to_string().contains("Shape mismatch"),
            "Unexpected error: {}",
            e
        ),
    }
}

#[test]
fn test_1d_logps_error() {
    let per_token_logps = array_1d(&[-1.0, -1.0]); // 1D instead of 2D
    let old_per_token_logps = array_1d(&[-1.0, -1.0]);
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_1d(&[1.0, 1.0]);

    let config = default_config();

    let result = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    );

    match result {
        Ok(_) => panic!("Expected error for 1D logps"),
        Err(e) => assert!(e.to_string().contains("2D"), "Unexpected error: {}", e),
    }
}

#[test]
fn test_unknown_loss_type_error() {
    let per_token_logps = array_2d(&[-1.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1.0], 1, 1);
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        loss_type: "unknown_loss".to_string(),
        ..default_config()
    };

    let result = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    );

    match result {
        Ok(_) => panic!("Expected error for unknown loss type"),
        Err(e) => assert!(
            e.to_string().contains("Unknown loss type"),
            "Unexpected error: {}",
            e
        ),
    }
}

#[test]
fn test_unknown_importance_sampling_level_error() {
    let per_token_logps = array_2d(&[-1.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1.0], 1, 1);
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        importance_sampling_level: "unknown".to_string(),
        ..default_config()
    };

    let result = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    );

    match result {
        Ok(_) => panic!("Expected error for unknown importance sampling level"),
        Err(e) => assert!(
            e.to_string().contains("Unknown importance sampling level"),
            "Unexpected error: {}",
            e
        ),
    }
}

#[test]
fn test_missing_ref_logps_with_beta_error() {
    let per_token_logps = array_2d(&[-1.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1.0], 1, 1);
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        beta: 0.5, // KL penalty enabled
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let result = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None, // No ref logps provided
    );

    match result {
        Ok(_) => panic!("Expected error for missing ref_per_token_logps"),
        Err(e) => assert!(
            e.to_string().contains("ref_per_token_logps required"),
            "Unexpected error: {}",
            e
        ),
    }
}

#[test]
fn test_dr_grpo_works_without_max_length() {
    // Verify that dr_grpo no longer requires max_completion_length
    // (it now uses actual token count from completion_mask)
    let per_token_logps = array_2d(&[-1.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1.0], 1, 1);
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        loss_type: "dr_grpo".to_string(),
        max_completion_length: None, // No longer required for dr_grpo
        ..default_config()
    };

    let result = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    );

    // Should succeed without max_completion_length
    assert!(
        result.is_ok(),
        "dr_grpo should work without max_completion_length"
    );
    let loss_val = to_scalar(&result.unwrap());
    // ratio=1, adv=1, 1 token: loss = -1
    assert!(
        (loss_val - (-1.0)).abs() < 1e-5,
        "Expected loss ~ -1.0, got {}",
        loss_val
    );
}

#[test]
fn test_missing_num_items_for_dapo_error() {
    let per_token_logps = array_2d(&[-1.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1.0], 1, 1);
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config = GRPOLossConfig {
        loss_type: "dapo".to_string(),
        num_items_in_batch: None, // Required for dapo
        ..default_config()
    };

    let result = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config,
        None,
    );

    match result {
        Ok(_) => panic!("Expected error for missing num_items_in_batch"),
        Err(e) => assert!(
            e.to_string().contains("num_items_in_batch required"),
            "Unexpected error: {}",
            e
        ),
    }
}

// ==================== Gradient Accumulation ====================

#[test]
fn test_gradient_accumulation_scaling() {
    let per_token_logps = array_2d(&[-1.0], 1, 1);
    let old_per_token_logps = array_2d(&[-1.0], 1, 1);
    let advantages = array_1d(&[1.0]);
    let completion_mask = array_2d(&[1.0], 1, 1);

    let config_1 = GRPOLossConfig {
        gradient_accumulation_steps: 1,
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let config_4 = GRPOLossConfig {
        gradient_accumulation_steps: 4,
        loss_type: "grpo".to_string(),
        ..default_config()
    };

    let loss_1 = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config_1,
        None,
    )
    .unwrap();

    let loss_4 = grpo_loss(
        &per_token_logps,
        &old_per_token_logps,
        &advantages,
        &completion_mask,
        config_4,
        None,
    )
    .unwrap();

    let loss_1_val = to_scalar(&loss_1);
    let loss_4_val = to_scalar(&loss_4);

    // Loss should be scaled by 1/gradient_accumulation_steps
    assert!(
        (loss_1_val / loss_4_val - 4.0).abs() < 1e-5,
        "Expected 4x ratio, got {} / {} = {}",
        loss_1_val,
        loss_4_val,
        loss_1_val / loss_4_val
    );
}
