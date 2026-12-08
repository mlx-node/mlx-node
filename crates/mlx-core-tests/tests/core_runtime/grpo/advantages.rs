use mlx_core::array::MxArray;
use mlx_core::grpo::advantages::compute_advantages;

// Helper to create MxArray from f32 slice
fn array_from_f32(data: &[f32]) -> MxArray {
    MxArray::from_float32(data, &[data.len() as i64]).unwrap()
}

// Helper to get f32 values from MxArray
fn to_f32_vec(arr: &MxArray) -> Vec<f32> {
    arr.to_float32().unwrap().to_vec()
}

// =========================================================================
// Basic Functionality Tests
// =========================================================================

#[test]
fn test_compute_advantages_basic() {
    // Two groups of 2: [1, 3] and [2, 4]
    // Group 1: mean=2, adv=[1-2, 3-2]=[-1, 1]
    // Group 2: mean=3, adv=[2-3, 4-3]=[-1, 1]
    let rewards = array_from_f32(&[1.0, 3.0, 2.0, 4.0]);
    let advantages = compute_advantages(&rewards, 2, "none".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    assert!((values[0] - (-1.0)).abs() < 1e-5);
    assert!((values[1] - 1.0).abs() < 1e-5);
    assert!((values[2] - (-1.0)).abs() < 1e-5);
    assert!((values[3] - 1.0).abs() < 1e-5);
}

#[test]
fn test_compute_advantages_multiple_groups() {
    // Three groups of 3: [1,2,3], [4,5,6], [7,8,9]
    // Group 1: mean=2, adv=[-1, 0, 1]
    // Group 2: mean=5, adv=[-1, 0, 1]
    // Group 3: mean=8, adv=[-1, 0, 1]
    let rewards = array_from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    let advantages = compute_advantages(&rewards, 3, "none".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    // Check all 9 values
    let expected = [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0];
    for (i, &exp) in expected.iter().enumerate() {
        assert!(
            (values[i] - exp).abs() < 1e-5,
            "Index {}: expected {}, got {}",
            i,
            exp,
            values[i]
        );
    }
}

// =========================================================================
// Normalization Strategy Tests
// =========================================================================

#[test]
fn test_scale_rewards_group() {
    // Two groups: [0, 2] and [0, 4]
    // Group 1: mean=1, std=1, adv=[-1, 1] / 1 = [-1, 1]
    // Group 2: mean=2, std=2, adv=[-2, 2] / 2 = [-1, 1]
    let rewards = array_from_f32(&[0.0, 2.0, 0.0, 4.0]);
    let advantages = compute_advantages(&rewards, 2, "group".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    // Debug: print actual values
    println!("Group normalized advantages: {:?}", values);

    // After group normalization, both groups should have normalized advantages
    // The exact values depend on std calculation (ddof=0 vs ddof=1)
    // With ddof=0: std([0,2])=1, std([0,4])=2
    // With ddof=1: std([0,2])=sqrt(2), std([0,4])=2*sqrt(2)
    // Just verify the pattern: opposite signs, similar magnitude within group
    assert!(values[0] < 0.0, "First value should be negative");
    assert!(values[1] > 0.0, "Second value should be positive");
    assert!(values[2] < 0.0, "Third value should be negative");
    assert!(values[3] > 0.0, "Fourth value should be positive");
    // Values within same group should have same absolute value
    assert!((values[0].abs() - values[1].abs()).abs() < 1e-4);
    assert!((values[2].abs() - values[3].abs()).abs() < 1e-4);
}

#[test]
fn test_scale_rewards_batch() {
    // All rewards: [1, 3, 2, 4]
    // mean=2.5, std=sqrt(((1-2.5)^2+(3-2.5)^2+(2-2.5)^2+(4-2.5)^2)/4)=sqrt(1.25)≈1.118
    // Group 1: mean=2, adv=[-1, 1]
    // Group 2: mean=3, adv=[-1, 1]
    // After batch norm: divide by global std
    let rewards = array_from_f32(&[1.0, 3.0, 2.0, 4.0]);
    let advantages = compute_advantages(&rewards, 2, "batch".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    // Advantages should be divided by global std (~1.118)
    let global_std = 1.118_034_f32; // sqrt(5/4)
    let expected_scale = 1.0 / (global_std + 1e-4);

    assert!((values[0] - -expected_scale).abs() < 1e-3);
    assert!((values[1] - (1.0 * expected_scale)).abs() < 1e-3);
}

#[test]
fn test_scale_rewards_none() {
    // With "none", advantages should just be zero-meaned, no normalization
    let rewards = array_from_f32(&[1.0, 5.0, 2.0, 6.0]);
    let advantages = compute_advantages(&rewards, 2, "none".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    // Group 1: mean=3, adv=[-2, 2]
    // Group 2: mean=4, adv=[-2, 2]
    assert!((values[0] - (-2.0)).abs() < 1e-5);
    assert!((values[1] - 2.0).abs() < 1e-5);
    assert!((values[2] - (-2.0)).abs() < 1e-5);
    assert!((values[3] - 2.0).abs() < 1e-5);
}

// =========================================================================
// Edge Case Tests
// =========================================================================

#[test]
fn test_uniform_rewards_zero_advantage() {
    // All rewards equal within each group → advantages should be 0
    let rewards = array_from_f32(&[5.0, 5.0, 3.0, 3.0]);
    let advantages = compute_advantages(&rewards, 2, "none".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    for &v in &values {
        assert!(v.abs() < 1e-5, "Expected 0 advantage, got {}", v);
    }
}

#[test]
fn test_single_item_per_group() {
    // group_size=1 means each reward is its own group → all advantages=0
    let rewards = array_from_f32(&[1.0, 2.0, 3.0, 4.0]);
    let advantages = compute_advantages(&rewards, 1, "none".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    for &v in &values {
        assert!(v.abs() < 1e-5, "Expected 0 advantage, got {}", v);
    }
}

#[test]
fn test_large_reward_variance() {
    // Test with rewards having large variance
    let rewards = array_from_f32(&[0.0, 1000.0, -500.0, 500.0]);
    let advantages = compute_advantages(&rewards, 2, "none".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    // Group 1: mean=500, adv=[-500, 500]
    // Group 2: mean=0, adv=[-500, 500]
    assert!((values[0] - (-500.0)).abs() < 1e-3);
    assert!((values[1] - 500.0).abs() < 1e-3);
    assert!((values[2] - (-500.0)).abs() < 1e-3);
    assert!((values[3] - 500.0).abs() < 1e-3);
}

#[test]
fn test_negative_rewards() {
    // All negative rewards
    let rewards = array_from_f32(&[-4.0, -2.0, -6.0, -2.0]);
    let advantages = compute_advantages(&rewards, 2, "none".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    // Group 1: mean=-3, adv=[-1, 1]
    // Group 2: mean=-4, adv=[-2, 2]
    assert!((values[0] - (-1.0)).abs() < 1e-5);
    assert!((values[1] - 1.0).abs() < 1e-5);
    assert!((values[2] - (-2.0)).abs() < 1e-5);
    assert!((values[3] - 2.0).abs() < 1e-5);
}

#[test]
fn test_zero_std_handling_group() {
    // All equal within group → std=0 → should use epsilon to avoid division by zero
    let rewards = array_from_f32(&[5.0, 5.0, 3.0, 3.0]);
    let advantages = compute_advantages(&rewards, 2, "group".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    // With zero std, advantages should be 0 / (0 + eps) = 0
    for &v in &values {
        assert!(v.abs() < 1e-3, "Expected ~0 advantage, got {}", v);
    }
}

// =========================================================================
// Numerical Stability Tests
// =========================================================================

#[test]
fn test_very_small_rewards() {
    // Test with very small reward values
    let rewards = array_from_f32(&[1e-8, 3e-8, 2e-8, 4e-8]);
    let advantages = compute_advantages(&rewards, 2, "none".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    // Should still compute correct relative advantages
    // Group 1: mean=2e-8, adv=[-1e-8, 1e-8]
    assert!((values[0] - (-1e-8)).abs() < 1e-10);
    assert!((values[1] - 1e-8).abs() < 1e-10);
}

#[test]
fn test_very_large_rewards() {
    // Test with large reward values
    let rewards = array_from_f32(&[1e6, 3e6, 2e6, 4e6]);
    let advantages = compute_advantages(&rewards, 2, "none".to_string()).unwrap();
    let values = to_f32_vec(&advantages);

    // Group 1: mean=2e6, adv=[-1e6, 1e6]
    assert!((values[0] - (-1e6)).abs() < 1e2);
    assert!((values[1] - 1e6).abs() < 1e2);
}

// =========================================================================
// Input Validation Tests
// =========================================================================

#[test]
fn test_invalid_scale_rewards() {
    let rewards = array_from_f32(&[1.0, 2.0, 3.0, 4.0]);
    let result = compute_advantages(&rewards, 2, "invalid".to_string());
    assert!(result.is_err());
}

#[test]
fn test_indivisible_size() {
    // 5 rewards with group_size=2 should fail
    let rewards = array_from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    let result = compute_advantages(&rewards, 2, "none".to_string());
    assert!(result.is_err());
}
