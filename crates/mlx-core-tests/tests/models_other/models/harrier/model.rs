use std::collections::HashMap;

use mlx_core::array::MxArray;
use mlx_core::models::harrier::HarrierConfig;
use mlx_core::models::harrier::model::{
    HarrierModel, l2_normalize, last_token_pool, truncate_preserving_tail,
};

mod tests {
    use super::*;

    fn get_values(arr: &MxArray) -> Vec<f32> {
        arr.eval();
        arr.to_float32().unwrap().to_vec()
    }

    fn get_shape(arr: &MxArray) -> Vec<i64> {
        arr.shape().unwrap().to_vec()
    }

    #[test]
    fn test_l2_normalize_produces_unit_vector() {
        // [3, 4, 0] has L2 norm = 5, so normalized = [0.6, 0.8, 0.0]
        let x = MxArray::from_float32(&[3.0, 4.0, 0.0], &[3]).unwrap();
        let normed = l2_normalize(&x).unwrap();
        let vals = get_values(&normed);

        assert!((vals[0] - 0.6).abs() < 1e-5);
        assert!((vals[1] - 0.8).abs() < 1e-5);
        assert!(vals[2].abs() < 1e-5);

        // Check the result actually has unit norm
        let norm_sq: f32 = vals.iter().map(|v| v * v).sum();
        assert!((norm_sq - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_l2_normalize_handles_zero_vector() {
        // Zero vector should not produce NaN (clip(1e-12) prevents div-by-zero)
        let x = MxArray::from_float32(&[0.0, 0.0, 0.0], &[3]).unwrap();
        let normed = l2_normalize(&x).unwrap();
        let vals = get_values(&normed);

        for v in &vals {
            assert!(!v.is_nan(), "L2 normalize of zero vector produced NaN");
        }
    }

    #[test]
    fn test_l2_normalize_2d_normalizes_per_row() {
        // Two rows: [3,4] (norm=5) and [0,1] (norm=1)
        let x = MxArray::from_float32(&[3.0, 4.0, 0.0, 1.0], &[2, 2]).unwrap();
        let normed = l2_normalize(&x).unwrap();
        let vals = get_values(&normed);

        // Row 0: [0.6, 0.8]
        assert!((vals[0] - 0.6).abs() < 1e-5);
        assert!((vals[1] - 0.8).abs() < 1e-5);
        // Row 1: [0.0, 1.0]
        assert!(vals[2].abs() < 1e-5);
        assert!((vals[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_last_token_pool_extracts_final_position() {
        // [1, 3, 4] tensor: 3 tokens, 4-dim hidden states
        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let x = MxArray::from_float32(&data, &[1, 3, 4]).unwrap();
        let pooled = last_token_pool(&x, 3, 4).unwrap();

        assert_eq!(get_shape(&pooled), vec![1, 1, 4]);
        // Last token (index 2): values [8, 9, 10, 11]
        let vals = get_values(&pooled);
        assert_eq!(vals, vec![8.0, 9.0, 10.0, 11.0]);
    }

    #[test]
    fn test_last_token_pool_single_token() {
        let x = MxArray::from_float32(&[1.0, 2.0], &[1, 1, 2]).unwrap();
        let pooled = last_token_pool(&x, 1, 2).unwrap();

        assert_eq!(get_shape(&pooled), vec![1, 1, 2]);
        assert_eq!(get_values(&pooled), vec![1.0, 2.0]);
    }

    #[test]
    fn test_truncate_preserving_tail_keeps_special_token() {
        // Reproduces the reviewer's scenario: content tokens + trailing EOS (151643)
        let mut ids = vec![14990, 23811, 23811, 23811, 151643];
        truncate_preserving_tail(&mut ids, 3);
        // First 2 content tokens + EOS preserved at end
        assert_eq!(ids, vec![14990, 23811, 151643]);
    }

    #[test]
    fn test_truncate_preserving_tail_noop_under_limit() {
        let mut ids = vec![1, 2, 3];
        truncate_preserving_tail(&mut ids, 5);
        assert_eq!(ids, vec![1, 2, 3]);
    }

    #[test]
    fn test_truncate_preserving_tail_noop_at_exact_limit() {
        let mut ids = vec![1, 2, 3];
        truncate_preserving_tail(&mut ids, 3);
        assert_eq!(ids, vec![1, 2, 3]);
    }

    #[test]
    fn test_truncate_preserving_tail_to_single_token() {
        // Even truncating to 1 should preserve the tail special token
        let mut ids = vec![1, 2, 3, 151643];
        truncate_preserving_tail(&mut ids, 1);
        assert_eq!(ids, vec![151643]);
    }

    #[test]
    fn test_truncate_preserving_tail_to_two_tokens() {
        let mut ids = vec![100, 200, 300, 400, 151643];
        truncate_preserving_tail(&mut ids, 2);
        // First content token + tail special token
        assert_eq!(ids, vec![100, 151643]);
    }

    #[test]
    fn test_resolve_instruction_with_known_prompt() {
        let mut prompts = HashMap::new();
        prompts.insert(
            "web_search_query".to_string(),
            "Instruct: search\nQuery: ".to_string(),
        );

        let config = HarrierConfig {
            hidden_size: 64,
            num_layers: 1,
            num_heads: 2,
            num_key_value_heads: 1,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            max_position_embeddings: 512,
            head_dim: 32,
            use_qk_norm: None,
            vocab_size: 100,
        };

        let mut model = HarrierModel::new(config).unwrap();
        model.set_prompts(prompts);

        // Named prompt resolves to full prefix
        assert_eq!(
            model.resolve_instruction_for_test("web_search_query".to_string()),
            "Instruct: search\nQuery: "
        );
        // Unknown name passes through as-is
        assert_eq!(
            model.resolve_instruction_for_test("Instruct: custom\nQuery: ".to_string()),
            "Instruct: custom\nQuery: "
        );
    }
}
