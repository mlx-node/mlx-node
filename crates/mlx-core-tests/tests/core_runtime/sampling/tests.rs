fn assert_close(a: f32, b: f32, tolerance: f32) {
    assert!((a - b).abs() < tolerance, "Expected {}, got {}", b, a);
}

mod repetition_penalty_tests {
    use super::assert_close;
    use mlx_core::array::MxArray;
    use mlx_core::sampling::apply_repetition_penalty;

    #[test]
    fn test_apply_penalty_to_positive_logits() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0, 4.0, 5.0], &[5]).unwrap();
        let tokens = vec![1, 3]; // Penalize tokens 1 and 3
        let penalty = 2.0;

        let result = apply_repetition_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();

        assert_close(result_data[0], 1.0, 1e-5); // Token 0: unchanged
        assert_close(result_data[1], 1.0, 1e-5); // Token 1: 2.0 / 2.0 = 1.0
        assert_close(result_data[2], 3.0, 1e-5); // Token 2: unchanged
        assert_close(result_data[3], 2.0, 1e-5); // Token 3: 4.0 / 2.0 = 2.0
        assert_close(result_data[4], 5.0, 1e-5); // Token 4: unchanged
    }

    #[test]
    fn test_apply_penalty_to_negative_logits() {
        let logits = MxArray::from_float32(&[-1.0f32, -2.0, -3.0, -4.0, -5.0], &[5]).unwrap();
        let tokens = vec![1, 3]; // Penalize tokens 1 and 3
        let penalty = 2.0;

        let result = apply_repetition_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();

        assert_close(result_data[0], -1.0, 1e-5); // Token 0: unchanged
        assert_close(result_data[1], -4.0, 1e-5); // Token 1: -2.0 * 2.0 = -4.0
        assert_close(result_data[2], -3.0, 1e-5); // Token 2: unchanged
        assert_close(result_data[3], -8.0, 1e-5); // Token 3: -4.0 * 2.0 = -8.0
        assert_close(result_data[4], -5.0, 1e-5); // Token 4: unchanged
    }

    #[test]
    fn test_mixed_positive_and_negative_logits() {
        let logits = MxArray::from_float32(&[2.0f32, -1.0, 0.5, -2.0, 3.0], &[5]).unwrap();
        let tokens = vec![0, 1, 4]; // Penalize tokens 0, 1, 4
        let penalty = 1.5;

        let result = apply_repetition_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();

        assert_close(result_data[0], 2.0 / 1.5, 1e-5); // Token 0: 2.0 / 1.5 ≈ 1.333
        assert_close(result_data[1], -1.5, 1e-5); // Token 1: -1.0 * 1.5 = -1.5
        assert_close(result_data[2], 0.5, 1e-5); // Token 2: unchanged
        assert_close(result_data[3], -2.0, 1e-5); // Token 3: unchanged
        assert_close(result_data[4], 3.0 / 1.5, 1e-5); // Token 4: 3.0 / 1.5 = 2.0
    }

    #[test]
    fn test_context_size_limiting() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0, 4.0, 5.0], &[5]).unwrap();
        let tokens = vec![0, 1, 2, 3, 4]; // 5 tokens
        let penalty = 2.0;
        let context_size = Some(2); // Only consider last 2 tokens

        let result = apply_repetition_penalty(&logits, &tokens, penalty, context_size).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();

        // Only tokens 3 and 4 (last 2) should be penalized
        assert_close(result_data[0], 1.0, 1e-5); // Token 0: not in context
        assert_close(result_data[1], 2.0, 1e-5); // Token 1: not in context
        assert_close(result_data[2], 3.0, 1e-5); // Token 2: not in context
        assert_close(result_data[3], 2.0, 1e-5); // Token 3: 4.0 / 2.0 = 2.0
        assert_close(result_data[4], 2.5, 1e-5); // Token 4: 5.0 / 2.0 = 2.5
    }

    #[test]
    fn test_context_larger_than_tokens() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        let tokens = vec![0, 2]; // Only 2 tokens
        let penalty = 2.0;
        let context_size = Some(10); // Context size larger than token list

        let result = apply_repetition_penalty(&logits, &tokens, penalty, context_size).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();

        assert_close(result_data[0], 0.5, 1e-5); // Token 0: 1.0 / 2.0 = 0.5
        assert_close(result_data[1], 2.0, 1e-5); // Token 1: unchanged
        assert_close(result_data[2], 1.5, 1e-5); // Token 2: 3.0 / 2.0 = 1.5
        assert_close(result_data[3], 4.0, 1e-5); // Token 3: unchanged
    }

    #[test]
    fn test_penalty_equals_one() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        let tokens = vec![0, 1, 2, 3];
        let penalty = 1.0; // No penalty

        let result = apply_repetition_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();
        let logits_data = logits.to_float32().unwrap();

        for i in 0..result_data.len() {
            assert_close(result_data[i], logits_data[i], 1e-5);
        }
    }

    #[test]
    fn test_empty_tokens() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        let tokens = vec![]; // No tokens to penalize
        let penalty = 2.0;

        let result = apply_repetition_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();
        let logits_data = logits.to_float32().unwrap();

        for i in 0..result_data.len() {
            assert_close(result_data[i], logits_data[i], 1e-5);
        }
    }

    #[test]
    fn test_skip_invalid_token_ids() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        let tokens = vec![1, 2, 10]; // 10 is invalid (vocab_size=4), u32 prevents negative IDs
        let penalty = 2.0;

        let result = apply_repetition_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();

        assert_close(result_data[0], 1.0, 1e-5); // Token 0: unchanged
        assert_close(result_data[1], 1.0, 1e-5); // Token 1: 2.0 / 2.0 = 1.0
        assert_close(result_data[2], 1.5, 1e-5); // Token 2: 3.0 / 2.0 = 1.5
        assert_close(result_data[3], 4.0, 1e-5); // Token 3: unchanged
    }

    #[test]
    #[should_panic(expected = "Penalty must be positive")]
    fn test_zero_penalty() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0], &[3]).unwrap();
        let tokens = vec![0, 1];
        apply_repetition_penalty(&logits, &tokens, 0.0, None).unwrap();
    }

    #[test]
    #[should_panic(expected = "Penalty must be positive")]
    fn test_negative_penalty() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0], &[3]).unwrap();
        let tokens = vec![0, 1];
        apply_repetition_penalty(&logits, &tokens, -1.0, None).unwrap();
    }

    #[test]
    #[should_panic(expected = "context_size must be positive")]
    fn test_zero_context_size() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0], &[3]).unwrap();
        let tokens = vec![0, 1];
        apply_repetition_penalty(&logits, &tokens, 1.5, Some(0)).unwrap();
    }

    #[test]
    #[should_panic(expected = "context_size must be positive")]
    fn test_negative_context_size() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0], &[3]).unwrap();
        let tokens = vec![0, 1];
        apply_repetition_penalty(&logits, &tokens, 1.5, Some(-5)).unwrap();
    }

    #[test]
    fn test_batch_processing_2d() {
        let logits = MxArray::from_float32(
            &[
                1.0f32, 2.0, 3.0, 4.0, // Batch 0
                5.0, 6.0, 7.0, 8.0, // Batch 1
            ],
            &[2, 4],
        )
        .unwrap();
        let tokens = vec![1, 3]; // Penalize tokens 1 and 3
        let penalty = 2.0;

        let result = apply_repetition_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();

        // Batch 0
        assert_close(result_data[0], 1.0, 1e-5); // Token 0: unchanged
        assert_close(result_data[1], 1.0, 1e-5); // Token 1: 2.0 / 2.0 = 1.0
        assert_close(result_data[2], 3.0, 1e-5); // Token 2: unchanged
        assert_close(result_data[3], 2.0, 1e-5); // Token 3: 4.0 / 2.0 = 2.0

        // Batch 1
        assert_close(result_data[4], 5.0, 1e-5); // Token 0: unchanged
        assert_close(result_data[5], 3.0, 1e-5); // Token 1: 6.0 / 2.0 = 3.0
        assert_close(result_data[6], 7.0, 1e-5); // Token 2: unchanged
        assert_close(result_data[7], 4.0, 1e-5); // Token 3: 8.0 / 2.0 = 4.0
    }

    #[test]
    fn test_strong_penalty() {
        let logits = MxArray::from_float32(&[10.0f32, 20.0, 30.0], &[3]).unwrap();
        let tokens = vec![1];
        let penalty = 5.0; // Strong penalty

        let result = apply_repetition_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();

        assert_close(result_data[0], 10.0, 1e-5); // Token 0: unchanged
        assert_close(result_data[1], 4.0, 1e-5); // Token 1: 20.0 / 5.0 = 4.0
        assert_close(result_data[2], 30.0, 1e-5); // Token 2: unchanged
    }

    #[test]
    fn test_penalty_less_than_one_encouragement() {
        let logits = MxArray::from_float32(&[2.0f32, 4.0, 6.0], &[3]).unwrap();
        let tokens = vec![1];
        let penalty = 0.5; // Encouragement

        let result = apply_repetition_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();

        let result_data = result.to_float32().unwrap();

        assert_close(result_data[0], 2.0, 1e-5); // Token 0: unchanged
        assert_close(result_data[1], 8.0, 1e-5); // Token 1: 4.0 / 0.5 = 8.0 (encouraged)
        assert_close(result_data[2], 6.0, 1e-5); // Token 2: unchanged
    }

    #[test]
    fn test_sampling_pipeline_integration() {
        let logits = MxArray::from_float32(&[2.0f32, 4.0, 6.0, 8.0, 10.0], &[5]).unwrap();
        let tokens = vec![3, 4]; // Recently generated tokens 3 and 4
        let penalty = 2.0;

        let penalized = apply_repetition_penalty(&logits, &tokens, penalty, None).unwrap();
        penalized.eval();

        let result_data = penalized.to_float32().unwrap();

        // Tokens 3 and 4 should be penalized
        assert_close(result_data[0], 2.0, 1e-5); // Unchanged
        assert_close(result_data[1], 4.0, 1e-5); // Unchanged
        assert_close(result_data[2], 6.0, 1e-5); // Unchanged
        assert_close(result_data[3], 4.0, 1e-5); // 8.0 / 2.0 = 4.0
        assert_close(result_data[4], 5.0, 1e-5); // 10.0 / 2.0 = 5.0
    }
}

mod presence_penalty_tests {
    use super::assert_close;
    use mlx_core::array::MxArray;
    use mlx_core::sampling::apply_presence_penalty;

    #[test]
    fn test_basic_presence_penalty() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0, 4.0, 5.0], &[5]).unwrap();
        let tokens = vec![1, 3];
        let penalty = 1.5;

        let result = apply_presence_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();
        let data = result.to_float32().unwrap();

        assert_close(data[0], 1.0, 1e-5); // Unchanged
        assert_close(data[1], 0.5, 1e-5); // 2.0 - 1.5 = 0.5
        assert_close(data[2], 3.0, 1e-5); // Unchanged
        assert_close(data[3], 2.5, 1e-5); // 4.0 - 1.5 = 2.5
        assert_close(data[4], 5.0, 1e-5); // Unchanged
    }

    #[test]
    fn test_deduplication() {
        // Token 1 appears 3 times, token 3 appears 2 times (unsorted), but presence penalty should only subtract once each
        let logits = MxArray::from_float32(&[1.0f32, 10.0, 3.0, 7.0], &[4]).unwrap();
        let tokens = vec![3, 1, 1, 3, 1];
        let penalty = 2.0;

        let result = apply_presence_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();
        let data = result.to_float32().unwrap();

        assert_close(data[0], 1.0, 1e-5); // Unchanged
        assert_close(data[1], 8.0, 1e-5); // 10.0 - 2.0 = 8.0 (subtracted once, not 3x)
        assert_close(data[2], 3.0, 1e-5); // Unchanged
        assert_close(data[3], 5.0, 1e-5); // 7.0 - 2.0 = 5.0 (subtracted once, not 2x)
    }

    #[test]
    fn test_zero_disabled() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0], &[3]).unwrap();
        let tokens = vec![0, 1, 2];

        let result = apply_presence_penalty(&logits, &tokens, 0.0, None).unwrap();
        result.eval();
        let data = result.to_float32().unwrap();
        let orig = logits.to_float32().unwrap();

        for i in 0..data.len() {
            assert_close(data[i], orig[i], 1e-5);
        }
    }

    #[test]
    fn test_context_size() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0, 4.0, 5.0], &[5]).unwrap();
        let tokens = vec![0, 1, 2, 3, 4];
        let penalty = 1.0;

        let result = apply_presence_penalty(&logits, &tokens, penalty, Some(2)).unwrap();
        result.eval();
        let data = result.to_float32().unwrap();

        // Only last 2 tokens (3, 4) should be penalized
        assert_close(data[0], 1.0, 1e-5);
        assert_close(data[1], 2.0, 1e-5);
        assert_close(data[2], 3.0, 1e-5);
        assert_close(data[3], 3.0, 1e-5); // 4.0 - 1.0 = 3.0
        assert_close(data[4], 4.0, 1e-5); // 5.0 - 1.0 = 4.0
    }

    #[test]
    fn test_batch_2d() {
        let logits = MxArray::from_float32(
            &[
                1.0f32, 2.0, 3.0, 4.0, // Batch 0
                5.0, 6.0, 7.0, 8.0, // Batch 1
            ],
            &[2, 4],
        )
        .unwrap();
        let tokens = vec![1, 3];
        let penalty = 1.0;

        let result = apply_presence_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();
        let data = result.to_float32().unwrap();

        // Batch 0
        assert_close(data[0], 1.0, 1e-5);
        assert_close(data[1], 1.0, 1e-5); // 2.0 - 1.0
        assert_close(data[2], 3.0, 1e-5);
        assert_close(data[3], 3.0, 1e-5); // 4.0 - 1.0

        // Batch 1
        assert_close(data[4], 5.0, 1e-5);
        assert_close(data[5], 5.0, 1e-5); // 6.0 - 1.0
        assert_close(data[6], 7.0, 1e-5);
        assert_close(data[7], 7.0, 1e-5); // 8.0 - 1.0
    }
}

mod frequency_penalty_tests {
    use super::assert_close;
    use mlx_core::array::MxArray;
    use mlx_core::sampling::{apply_frequency_penalty, apply_presence_penalty};

    #[test]
    fn test_basic_frequency_penalty() {
        // Token 1 appears 3x → penalty = 3 * 1.0 = 3.0
        // Token 2 appears 1x → penalty = 1 * 1.0 = 1.0
        let logits = MxArray::from_float32(&[1.0f32, 10.0, 5.0, 4.0], &[4]).unwrap();
        let tokens = vec![1, 1, 1, 2];
        let penalty = 1.0;

        let result = apply_frequency_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();
        let data = result.to_float32().unwrap();

        assert_close(data[0], 1.0, 1e-5); // Unchanged
        assert_close(data[1], 7.0, 1e-5); // 10.0 - 3*1.0 = 7.0
        assert_close(data[2], 4.0, 1e-5); // 5.0 - 1*1.0 = 4.0
        assert_close(data[3], 4.0, 1e-5); // Unchanged
    }

    #[test]
    fn test_single_occurrence_matches_presence() {
        // With all unique tokens, frequency penalty = presence penalty
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        let tokens = vec![1, 3];
        let penalty = 1.5;

        let freq_result = apply_frequency_penalty(&logits, &tokens, penalty, None).unwrap();
        freq_result.eval();
        let freq_data = freq_result.to_float32().unwrap();

        let pres_result = apply_presence_penalty(&logits, &tokens, penalty, None).unwrap();
        pres_result.eval();
        let pres_data = pres_result.to_float32().unwrap();

        for i in 0..freq_data.len() {
            assert_close(freq_data[i], pres_data[i], 1e-5);
        }
    }

    #[test]
    fn test_zero_disabled() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0], &[3]).unwrap();
        let tokens = vec![0, 0, 0, 1, 2];

        let result = apply_frequency_penalty(&logits, &tokens, 0.0, None).unwrap();
        result.eval();
        let data = result.to_float32().unwrap();
        let orig = logits.to_float32().unwrap();

        for i in 0..data.len() {
            assert_close(data[i], orig[i], 1e-5);
        }
    }

    #[test]
    fn test_context_size() {
        // Tokens: [0, 0, 0, 1, 1], context_size=2 → only [1, 1]
        let logits = MxArray::from_float32(&[1.0f32, 10.0, 3.0], &[3]).unwrap();
        let tokens = vec![0, 0, 0, 1, 1];
        let penalty = 1.0;

        let result = apply_frequency_penalty(&logits, &tokens, penalty, Some(2)).unwrap();
        result.eval();
        let data = result.to_float32().unwrap();

        assert_close(data[0], 1.0, 1e-5); // Token 0 not in last 2
        assert_close(data[1], 8.0, 1e-5); // 10.0 - 2*1.0 = 8.0 (token 1 appears 2x)
        assert_close(data[2], 3.0, 1e-5); // Unchanged
    }

    #[test]
    fn test_batch_2d() {
        let logits = MxArray::from_float32(
            &[
                1.0f32, 10.0, 3.0, // Batch 0
                4.0, 20.0, 6.0, // Batch 1
            ],
            &[2, 3],
        )
        .unwrap();
        let tokens = vec![1, 1]; // Token 1 appears 2x
        let penalty = 2.0;

        let result = apply_frequency_penalty(&logits, &tokens, penalty, None).unwrap();
        result.eval();
        let data = result.to_float32().unwrap();

        // Batch 0: token 1 penalized by 2*2.0=4.0
        assert_close(data[0], 1.0, 1e-5);
        assert_close(data[1], 6.0, 1e-5); // 10.0 - 4.0 = 6.0
        assert_close(data[2], 3.0, 1e-5);

        // Batch 1: same penalty
        assert_close(data[3], 4.0, 1e-5);
        assert_close(data[4], 16.0, 1e-5); // 20.0 - 4.0 = 16.0
        assert_close(data[5], 6.0, 1e-5);
    }
}

mod accept_with_residual_tests {
    use std::convert::Infallible;

    use super::assert_close;
    use mlx_core::array::{DType, MxArray};
    use mlx_core::sampling::dense_draw::sample_dense_distribution;
    use mlx_core::sampling::{
        SamplerParityMode, SamplingConfig, SparseDistribution, accept_with_residual,
        accept_with_residual_dense_target_sparse_draft, accept_with_residual_sparse,
        acceptance_probability_from_probs, is_greedy_temperature, sample, sample_and_logprobs,
        sample_compiled, sample_residual_distribution, sampler_parity_mode, sampling_distribution,
        sparse_distributions_from_logits, sparse_distributions_from_logits_with_mode,
    };
    use mlx_sys as sys;
    use napi::bindgen_prelude::Result;
    use rand::rngs::StdRng;
    use rand::{Rng, RngExt, SeedableRng, TryRng};

    /// Scripted RNG that hands out predetermined `u64` values from a queue
    /// (smallest-first) and then panics if exhausted. The first word pins
    /// the acceptance coin; rejection consumes a second word as its device key:
    ///   - `0` ⇒ `u ≈ 0` (force accept whenever p_accept > 0).
    ///   - `u64::MAX` ⇒ `u ≈ 1 - ε` (force reject whenever p_accept < 1).
    struct ScriptedRng {
        queue: std::collections::VecDeque<u64>,
    }

    impl ScriptedRng {
        fn new(values: &[u64]) -> Self {
            Self {
                queue: values.iter().copied().collect(),
            }
        }
    }

    impl TryRng for ScriptedRng {
        type Error = Infallible;

        fn try_next_u32(&mut self) -> std::result::Result<u32, Self::Error> {
            // f64 sampling routes through next_u64, so this branch is only
            // exercised if a future caller asks for u32. Panic loudly to
            // catch unintended additional draws during the test.
            panic!("ScriptedRng::try_next_u32 called — accept_with_residual must only draw u64");
        }

        fn try_next_u64(&mut self) -> std::result::Result<u64, Self::Error> {
            Ok(self
                .queue
                .pop_front()
                .expect("ScriptedRng exhausted — accept_with_residual drew more u64 than scripted"))
        }

        fn try_fill_bytes(&mut self, _dst: &mut [u8]) -> std::result::Result<(), Self::Error> {
            panic!("ScriptedRng::try_fill_bytes called — unexpected RNG path");
        }
    }

    fn one_hot(token: usize, vocab: usize) -> MxArray {
        let mut data = vec![0.0f32; vocab];
        data[token] = 1.0;
        MxArray::from_float32(&data, &[vocab as i64]).expect("from_float32")
    }

    #[test]
    fn residual_device_fallback_handles_zero_nan_and_infinite_mass() {
        let target = MxArray::from_float32(&[0.1, 0.2, 0.7], &[3]).unwrap();
        for residual in [[0.0; 3], [0.1, f32::NAN, 0.4], [0.1, f32::INFINITY, 0.4]] {
            let residual = MxArray::from_float32(&residual, &[3]).unwrap();
            let mut rng = ScriptedRng::new(&[910]);
            assert_eq!(
                sample_residual_distribution(&target, &residual, &mut rng).unwrap(),
                2
            );
            assert!(
                rng.queue.is_empty(),
                "every rejection consumes its owner key"
            );
        }
    }

    fn residual_host_gate<R: Rng + ?Sized>(
        target: &MxArray,
        residual: &MxArray,
        rng: &mut R,
    ) -> Result<i32> {
        let total = residual.sum(None, None)?;
        total.eval();
        let total = total.item_at_float32(0)?;
        if !total.is_finite() || total <= 0.0 {
            let best = target.argmax(0, None)?;
            best.eval();
            return best.item_at_int32(0);
        }
        sample_dense_distribution(&residual.div_scalar(f64::from(total))?, rng)
    }

    #[test]
    fn residual_device_gate_matches_host_gate_for_the_same_keys() {
        let target = MxArray::from_float32(&[0.05, 0.4, 0.3, 0.25], &[4]).unwrap();
        let draft = MxArray::from_float32(&[0.5, 0.2, 0.15, 0.15], &[4]).unwrap();
        for seed in 0..32 {
            let mut a = StdRng::seed_from_u64(seed);
            let mut b = StdRng::seed_from_u64(seed);
            let residual = target.sub(&draft).unwrap().clip(Some(0.0), None).unwrap();
            let expected = residual_host_gate(&target, &residual, &mut a).unwrap();
            let residual = target.sub(&draft).unwrap().clip(Some(0.0), None).unwrap();
            assert_eq!(
                sample_residual_distribution(&target, &residual, &mut b).unwrap(),
                expected
            );
            assert_eq!(a.random::<u64>(), b.random::<u64>());
        }
    }

    #[test]
    #[ignore = "release microbenchmark; run alone on the GPU"]
    fn benchmark_residual_completion() {
        for vocab in [32768, 262144] {
            let mut target = vec![1.0 / (vocab - 1) as f32; vocab];
            target[0] = 0.0;
            let target = MxArray::from_float32(&target, &[vocab as i64]).unwrap();
            let draft = one_hot(0, vocab);
            target.eval();
            draft.eval();
            for device in [false, true, true, false] {
                let mut rng = StdRng::seed_from_u64(871);
                let mut micros = Vec::new();
                for round in 0..110 {
                    let started = std::time::Instant::now();
                    let residual = target.sub(&draft).unwrap().clip(Some(0.0), None).unwrap();
                    let token = if device {
                        sample_residual_distribution(&target, &residual, &mut rng)
                    } else {
                        residual_host_gate(&target, &residual, &mut rng)
                    }
                    .unwrap();
                    assert!(token > 0 && token < vocab as i32);
                    if round >= 10 {
                        micros.push(started.elapsed().as_secs_f64() * 1e6);
                    }
                }
                micros.sort_by(f64::total_cmp);
                eprintln!(
                    "residual_completion vocab={vocab} device={device} median_us={:.3}",
                    micros[micros.len() / 2]
                );
            }
        }
    }

    #[test]
    fn dense_target_sparse_draft_rejects_and_samples_full_vocab_residual() {
        let target = MxArray::from_float32(&[0.1, 0.9, 0.0], &[3]).expect("target");
        let draft =
            SparseDistribution::from_parts(vec![0, 2], vec![0.8, 0.2], 3).expect("sparse draft");
        let mut rng = ScriptedRng::new(&[u64::MAX, 41]);
        let (accepted, token) =
            accept_with_residual_dense_target_sparse_draft(&target, draft.as_row(), 0, &mut rng)
                .expect("dense/sparse correction");
        assert!(!accepted);
        assert_eq!(token, 1);
    }

    #[test]
    fn sparse_distribution_constructor_rejects_duplicate_support() {
        let error = SparseDistribution::from_parts(vec![1, 1], vec![0.5, 0.5], 3)
            .expect_err("duplicate support must fail");
        assert!(error.reason.contains("token id 1"));
    }

    /// SamplingConfig with `temperature = 1.0` — keeps the stochastic
    /// Leviathan-Chen path active so the original tests exercise it.
    fn stochastic_cfg() -> SamplingConfig {
        SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        }
    }

    /// SamplingConfig with `temperature = 0.0` — forces the T=0 argmax
    /// shortcut. Mirrors how `extract_chat_params` propagates the user-
    /// facing `temperature` field (W4 parity requirement).
    fn greedy_cfg() -> SamplingConfig {
        SamplingConfig {
            temperature: Some(0.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        }
    }

    fn sparse_cfg() -> SamplingConfig {
        SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(2),
            top_p: Some(1.0),
            min_p: Some(0.0),
        }
    }

    fn sparse_temp_cfg() -> SamplingConfig {
        SamplingConfig {
            temperature: Some(0.5),
            top_k: Some(3),
            top_p: Some(0.8),
            min_p: Some(0.0),
        }
    }

    fn sparse_mtplx_wide_nucleus_cfg() -> SamplingConfig {
        SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(2),
            top_p: Some(0.95),
            min_p: Some(0.0),
        }
    }

    #[test]
    fn sparse_distribution_rows_keep_topk_and_normalize() {
        let logits = MxArray::from_float32(
            &[
                0.0f32, 1.0, 2.0, 3.0, // row 0 keeps tokens 3 and 2
                3.0, 2.0, 1.0, 0.0, // row 1 keeps tokens 0 and 1
            ],
            &[2, 4],
        )
        .expect("logits");
        let rows = sparse_distributions_from_logits(&logits, &sparse_cfg())
            .expect("sparse distributions")
            .expect("supported sparse distribution");

        let row0 = rows.row(0).expect("row0");
        assert!(row0.probability(3) > row0.probability(2));
        assert_eq!(row0.probability(0), 0.0);
        assert_eq!(row0.probability(1), 0.0);
        assert_close(
            (row0.probability(2) + row0.probability(3)) as f32,
            1.0,
            1e-6,
        );

        let row1 = rows.row(1).expect("row1");
        assert!(row1.probability(0) > row1.probability(1));
        assert_eq!(row1.probability(2), 0.0);
        assert_eq!(row1.probability(3), 0.0);
        assert_close(
            (row1.probability(0) + row1.probability(1)) as f32,
            1.0,
            1e-6,
        );
    }

    #[test]
    fn mtplx_sparse_distribution_filters_top_p_after_temperature() {
        let logits = MxArray::from_float32(&[2.0f32, 1.0, 0.0], &[1, 3]).expect("logits");
        let current = sparse_distributions_from_logits_with_mode(
            &logits,
            &sparse_temp_cfg(),
            SamplerParityMode::Current,
        )
        .expect("current sparse")
        .expect("current supported");
        let mtplx = sparse_distributions_from_logits_with_mode(
            &logits,
            &sparse_temp_cfg(),
            SamplerParityMode::Mtplx,
        )
        .expect("mtplx sparse")
        .expect("mtplx supported");

        let current_row = current.row(0).expect("current row");
        assert!(current_row.probability(1) > 0.0);
        assert_eq!(current_row.probability(2), 0.0);

        let mtplx_row = mtplx.row(0).expect("mtplx row");
        assert_close(mtplx_row.probability(0) as f32, 1.0, 1e-6);
        assert_eq!(mtplx_row.probability(1), 0.0);
        assert_eq!(mtplx_row.probability(2), 0.0);
    }

    #[test]
    fn mtplx_sparse_distribution_keeps_topk_when_nucleus_extends_past_topk() {
        let mut values = vec![0.0f32, -5.24];
        values.extend((0..60).map(|_| -6.907));
        let logits = MxArray::from_float32(&values, &[1, values.len() as i64]).expect("logits");
        let current = sparse_distributions_from_logits_with_mode(
            &logits,
            &sparse_mtplx_wide_nucleus_cfg(),
            SamplerParityMode::Current,
        )
        .expect("current sparse")
        .expect("current supported");
        let mtplx = sparse_distributions_from_logits_with_mode(
            &logits,
            &sparse_mtplx_wide_nucleus_cfg(),
            SamplerParityMode::Mtplx,
        )
        .expect("mtplx sparse")
        .expect("mtplx supported");

        let current_row = current.row(0).expect("current row");
        assert_eq!(current_row.probability(1), 0.0);

        let mtplx_row = mtplx.row(0).expect("mtplx row");
        assert!(mtplx_row.probability(1) > 0.0);
        assert_close(
            (mtplx_row.probability(0) + mtplx_row.probability(1)) as f32,
            1.0,
            1e-6,
        );
    }

    #[test]
    fn sparse_distribution_ref_reports_positive_rank_and_top_entry() {
        let dist = SparseDistribution::from_parts(vec![9, 8, 7, 6], vec![0.0, 0.5, 0.25, 0.25], 10)
            .expect("sparse distribution");
        let row = dist.as_row();

        assert_eq!(row.top_entry(), Some((8, 0.5)));
        assert_eq!(row.positive_rank(9), None);
        assert_eq!(row.positive_rank(8), Some(1));
        assert_eq!(row.positive_rank(7), Some(2));
        assert_eq!(row.positive_rank(6), Some(3));
        assert_eq!(row.positive_rank(5), None);
    }

    #[test]
    fn acceptance_probability_from_sparse_probs_matches_ratio_contract() {
        assert_eq!(acceptance_probability_from_probs(0.0, 0.2), 0.0);
        assert_eq!(acceptance_probability_from_probs(0.3, 0.0), 1.0);
        assert_eq!(acceptance_probability_from_probs(0.0, 0.0), 0.0);
        assert_close(
            acceptance_probability_from_probs(0.2, 0.5) as f32,
            0.4,
            1e-6,
        );
        assert_eq!(acceptance_probability_from_probs(0.9, 0.3), 1.0);
    }

    #[test]
    fn sparse_accept_reject_samples_sparse_residual() {
        let target = SparseDistribution::from_parts(vec![1, 2, 3], vec![0.4, 0.3, 0.3], 4)
            .expect("target sparse distribution");
        let draft = SparseDistribution::from_parts(vec![0, 1, 2], vec![0.5, 0.25, 0.25], 4)
            .expect("draft sparse distribution");
        // First draw pins accept u=0; p_accept=0 for draft token 0, so strict
        // `<` still rejects. Second draw samples the first residual-support
        // token deterministically.
        let mut rng = ScriptedRng::new(&[0, 0]);
        let (accepted, out) =
            accept_with_residual_sparse(target.as_row(), draft.as_row(), 0, &mut rng)
                .expect("sparse accept");
        assert!(!accepted);
        assert_eq!(out, 1);
    }

    #[test]
    fn t0_collapse_argmax_match_accepts() {
        // p_target = p_draft = one-hot at token 7, draft picked 7.
        // p_t / p_d = 1.0 ⇒ always accept regardless of u.
        let vocab = 16;
        let p_target = one_hot(7, vocab);
        let p_draft = one_hot(7, vocab);

        // u_64 = u64::MAX still yields u < 1, so accept must fire even at
        // the upper edge.
        let mut rng = ScriptedRng::new(&[u64::MAX]);
        let cfg = stochastic_cfg();
        let (accepted, out) = accept_with_residual(&p_target, &p_draft, 7, &cfg, &mut rng)
            .expect("accept_with_residual");
        assert!(accepted, "T=0 argmax match must accept");
        assert_eq!(out, 7);
    }

    #[test]
    fn t0_collapse_argmax_mismatch_rejects() {
        // p_target = one-hot at A (=2), p_draft = one-hot at B (=5), drawn B.
        //   p_t[B] = 0, p_d[B] = 1 ⇒ p_accept = 0.
        //   residual = max(p_target - p_draft, 0) = one-hot at A.
        // For rejection we need u > 0. f64 from StandardUniform takes the
        // top 53 bits of next_u64 (so `next_u64 >> 11`); we need that shift
        // result to be > 0. Use u64::MAX which yields u ≈ 1 - 2^-53.
        let vocab = 8;
        let p_target = one_hot(2, vocab);
        let p_draft = one_hot(5, vocab);

        let mut rng = ScriptedRng::new(&[u64::MAX, 42]);
        let cfg = stochastic_cfg();
        let (accepted, out) = accept_with_residual(&p_target, &p_draft, 5, &cfg, &mut rng)
            .expect("accept_with_residual");
        assert!(!accepted, "argmax mismatch must reject");
        assert_eq!(out, 2, "residual collapses to argmax(p_target)");
    }

    #[test]
    fn accept_when_target_dominates() {
        // Contrived: target gives draft_id (=3) prob 0.6, draft gives 0.2.
        // Ratio = 3.0, clamped to 1.0 ⇒ always accept.
        let vocab = 4;
        // p_target: [0.1, 0.1, 0.2, 0.6]
        let p_target =
            MxArray::from_float32(&[0.1f32, 0.1, 0.2, 0.6], &[vocab as i64]).expect("p_target");
        // p_draft:  [0.3, 0.3, 0.2, 0.2]
        let p_draft =
            MxArray::from_float32(&[0.3f32, 0.3, 0.2, 0.2], &[vocab as i64]).expect("p_draft");

        // u ≈ 0 (next_u64 = 0) forces acceptance for any positive p_accept.
        let mut rng = ScriptedRng::new(&[0]);
        let cfg = stochastic_cfg();
        let (accepted, out) = accept_with_residual(&p_target, &p_draft, 3, &cfg, &mut rng)
            .expect("accept_with_residual");
        assert!(accepted, "ratio >= 1 with u → 0 must accept");
        assert_eq!(out, 3);
    }

    #[test]
    fn reject_then_residual_sample() {
        // Contrived: draft_id = 0 has p_t=0.05, p_d=0.5 ⇒ ratio = 0.1.
        // u ≈ 1 forces rejection. Residual support = positions where
        // p_target > p_draft: indices {1, 2, 3}.
        let vocab = 4;
        let p_target =
            MxArray::from_float32(&[0.05f32, 0.40, 0.30, 0.25], &[vocab as i64]).expect("p_target");
        let p_draft =
            MxArray::from_float32(&[0.50f32, 0.20, 0.15, 0.15], &[vocab as i64]).expect("p_draft");

        // u ≈ 1 - ε ⇒ reject whenever p_accept < 1. Run multiple trials to
        // verify the sample always lands in the residual support. The
        // second word seeds the request-owned device residual draw.
        let mut rejections = 0;
        let cfg = stochastic_cfg();
        for seed in 0..16 {
            let mut rng = ScriptedRng::new(&[u64::MAX, seed]);
            let (accepted, out) = accept_with_residual(&p_target, &p_draft, 0, &cfg, &mut rng)
                .expect("accept_with_residual");
            assert!(!accepted, "ratio = 0.1 with u → 1 must reject");
            assert_ne!(
                out, 0,
                "rejected sample must NOT be the draft token (residual is 0 there)"
            );
            // For each i, residual support requires p_target[i] > p_draft[i].
            // Positions where p_target <= p_draft: index 0.
            // So out ∈ {1, 2, 3}.
            assert!(
                (1..=3).contains(&out),
                "sample must land in residual support {{1,2,3}}, got {}",
                out
            );
            rejections += 1;
        }
        assert_eq!(rejections, 16);
    }

    #[test]
    fn residual_zero_sum_falls_back_to_argmax() {
        // p_target == p_draft element-wise ⇒ residual is all zeros.
        // Force rejection (u → 1, p_accept < 1) by picking a draft_id where
        // p_t = p_d > 0 but ratio is exactly 1.0 — at u = 1 - ε and
        // p_accept = 1.0, `u <= p_accept` is true ⇒ accepts. So we need a
        // draft_id where the ratio is strictly less than 1.0.
        //
        // Trick: make p_target == p_draft but choose draft_id with p_d > 0.
        // ratio = 1.0 ⇒ always accept. That's the wrong path for this
        // test. Instead bake the rejection by giving p_target slightly less
        // mass at draft_id (so ratio < 1) while keeping the residual
        // exactly zero everywhere. The only way both holds is if the
        // difference is *negative* at draft_id and zero everywhere else —
        // i.e. p_target[draft_id] < p_draft[draft_id] and p_target == p_draft
        // elsewhere. Then residual = clip(p_t - p_d, min=0) is all zero
        // (the only nonzero diff is negative at draft_id, clipped away).
        //
        // argmax(p_target) ≠ draft_id is the contract requirement.
        let vocab = 4;
        // p_target: [0.40, 0.30, 0.20, 0.10] — argmax at 0.
        // p_draft:  [0.40, 0.30, 0.20, 0.20] — only differs at index 3.
        // ratio at draft_id=3: 0.10 / 0.20 = 0.5 ⇒ u → 1 rejects.
        // diff = [0, 0, 0, -0.10]; clip(min=0) = [0, 0, 0, 0]; sum = 0.
        let p_target =
            MxArray::from_float32(&[0.40f32, 0.30, 0.20, 0.10], &[vocab as i64]).expect("p_target");
        let p_draft =
            MxArray::from_float32(&[0.40f32, 0.30, 0.20, 0.20], &[vocab as i64]).expect("p_draft");
        let draft_id = 3i32;

        let mut rng = ScriptedRng::new(&[u64::MAX, 44]);
        let cfg = stochastic_cfg();
        let (accepted, out) = accept_with_residual(&p_target, &p_draft, draft_id, &cfg, &mut rng)
            .expect("accept_with_residual");
        assert!(!accepted, "ratio = 0.5 with u → 1 must reject");
        assert_eq!(
            out, 0,
            "residual sum = 0 must fall back to argmax(p_target) = 0"
        );
    }

    #[test]
    fn rejects_when_target_zero_at_draft_id() {
        // Defense in depth: p_d > 0, p_t = 0 ⇒ p_accept = 0 ⇒ reject and
        // sample from residual which excludes draft_id (p_t=0 there).
        // Distinct from t0_collapse_argmax_mismatch_rejects because the
        // distributions are not one-hot — this exercises the dense path
        // and confirms StdRng (not just the scripted one) works end-to-end.
        let vocab = 4;
        let p_target =
            MxArray::from_float32(&[0.0f32, 0.5, 0.3, 0.2], &[vocab as i64]).expect("p_target");
        let p_draft =
            MxArray::from_float32(&[0.4f32, 0.2, 0.2, 0.2], &[vocab as i64]).expect("p_draft");

        let mut rng = StdRng::seed_from_u64(0xC0FFEE);
        let cfg = stochastic_cfg();
        let (accepted, out) = accept_with_residual(&p_target, &p_draft, 0, &cfg, &mut rng)
            .expect("accept_with_residual");
        assert!(!accepted, "p_t = 0 must reject");
        assert_ne!(out, 0, "residual excludes draft_id where p_t = 0");
        assert!(
            (1..=3).contains(&out),
            "out must be in residual support, got {}",
            out
        );
    }

    #[test]
    fn rejects_when_target_zero_at_draft_id_with_u_zero() {
        // Regression for the `u <= p_accept` → `u <` fix. `ScriptedRng::new(&[0])`
        // pins `u = 0.0` exactly (rand's StandardUniform for f64 takes the top
        // 53 bits of next_u64, so `next_u64 = 0` ⇒ `u = 0.0`). With
        // `p_target[draft_id] = 0` and `p_draft[draft_id] > 0`, p_accept = 0.0.
        // Pre-fix, `0.0 <= 0.0` accepted a token of zero target mass, breaking
        // exactness. Post-fix, `0.0 < 0.0` is false, so we must reject and
        // resample from the residual (which excludes draft_id).
        let vocab = 3;
        let p_target =
            MxArray::from_float32(&[0.0f32, 0.5, 0.5], &[vocab as i64]).expect("p_target");
        let p_draft = MxArray::from_float32(&[1.0f32, 0.0, 0.0], &[vocab as i64]).expect("p_draft");

        let mut rng = ScriptedRng::new(&[0, 43]);
        let cfg = stochastic_cfg();
        let (accepted, out) = accept_with_residual(&p_target, &p_draft, 0, &cfg, &mut rng)
            .expect("accept_with_residual");
        assert!(
            !accepted,
            "p_accept = 0 with u = 0 must reject (strict `<` semantics)"
        );
        assert_ne!(
            out, 0,
            "rejected sample must NOT land on the zero-mass draft token"
        );
        assert!(
            out == 1 || out == 2,
            "out must lie in residual support {{1, 2}}, got {}",
            out
        );
    }

    /// W4 Bug #3 regression: T=0 must collapse to argmax-compare. The
    /// stochastic Leviathan-Chen path would consume the supplied `rng`
    /// and emit non-argmax tokens, breaking
    /// AR/MTP parity. Compare with the AR T=0 contract in
    /// `sample_compiled` (temperature → argmax via compiled C++).
    #[test]
    fn accepts_argmax_at_t_zero() {
        // p_target argmax = 1, draft_id = 1 ⇒ accept.
        let vocab = 3;
        let p_target =
            MxArray::from_float32(&[0.1f32, 0.7, 0.2], &[vocab as i64]).expect("p_target");
        let p_draft = MxArray::from_float32(&[0.4f32, 0.3, 0.3], &[vocab as i64]).expect("p_draft");
        // Scripted RNG with no entries — proves T=0 path consumes ZERO
        // RNG draws (would panic on exhausted queue if it tried).
        let mut rng = ScriptedRng::new(&[]);
        let cfg = greedy_cfg();
        let (accepted, out) = accept_with_residual(&p_target, &p_draft, 1, &cfg, &mut rng)
            .expect("accept_with_residual");
        assert!(accepted, "T=0: argmax(p_target) == draft_id must accept");
        assert_eq!(out, 1);
    }

    #[test]
    fn rejects_non_argmax_at_t_zero_emits_argmax() {
        // p_target argmax = 1, draft_id = 0 ⇒ reject, emit 1.
        let vocab = 3;
        let p_target =
            MxArray::from_float32(&[0.1f32, 0.7, 0.2], &[vocab as i64]).expect("p_target");
        let p_draft = MxArray::from_float32(&[0.4f32, 0.3, 0.3], &[vocab as i64]).expect("p_draft");
        // Empty queue verifies the T=0 path bypasses the stochastic
        // coin flip entirely.
        let mut rng = ScriptedRng::new(&[]);
        let cfg = greedy_cfg();
        let (accepted, out) = accept_with_residual(&p_target, &p_draft, 0, &cfg, &mut rng)
            .expect("accept_with_residual");
        assert!(!accepted, "T=0: argmax(p_target) != draft_id must reject");
        assert_eq!(out, 1, "T=0 reject must emit argmax(p_target)");
    }

    fn dist_vec(arr: &MxArray) -> Vec<f32> {
        arr.astype(DType::Float32)
            .expect("astype f32")
            .to_float32()
            .expect("to_float32")
            .to_vec()
    }

    /// FINDING 1 regression: `sampling_distribution` (the legacy-accept
    /// proposal/target builder) must NOT error at temperature == 0 — the prior
    /// `apply_sampling` rebuild did, turning a supported greedy MTP config into
    /// a hard error. At T=0 it returns the one-hot argmax distribution.
    #[test]
    fn sampling_distribution_t_zero_is_one_hot_argmax_no_error() {
        let logits = MxArray::from_float32(&[0.1f32, 2.0, 0.5, -1.0], &[4]).expect("logits");
        let dist = sampling_distribution(&logits, Some(greedy_cfg()))
            .expect("sampling_distribution must not error at T=0");
        let v = dist_vec(&dist);
        // argmax index = 1.
        assert_close(v[0], 0.0, 1e-6);
        assert_close(v[1], 1.0, 1e-6);
        assert_close(v[2], 0.0, 1e-6);
        assert_close(v[3], 0.0, 1e-6);
    }

    #[test]
    fn sample_with_logprobs_advances_one_random_key_per_draw() {
        let logits = MxArray::from_float32(&[0.0; 16], &[16]).unwrap();
        for top_k in [0, 4] {
            let config = SamplingConfig {
                temperature: Some(0.7),
                top_k: Some(top_k),
                top_p: Some(1.0),
                min_p: Some(0.0),
            };
            unsafe { sys::mlx_seed(0x10_670b) };
            let mut actual = Vec::new();
            for _ in 0..32 {
                let (token, logprobs) = sample_and_logprobs(&logits, Some(config)).unwrap();
                MxArray::eval_arrays_with_context(&[&token, &logprobs], "test draw and logprobs")
                    .unwrap();
                actual.push(token.item_at_int32(0).unwrap());
                for &probability in logprobs.to_float32().unwrap().iter() {
                    assert!((probability + 16.0f32.ln()).abs() < 1e-6);
                }
            }
            assert!(
                actual.iter().any(|&token| token != actual[0]),
                "categorical reused a traced key"
            );
            // Same filtered draws and subsequent key position as the main
            // sampler, including warm calls after compile caches exist.
            let after = sample(&logits, Some(config)).unwrap();
            after.eval();
            unsafe { sys::mlx_seed(0x10_670b) };
            for expected in actual {
                let token = sample(&logits, Some(config)).unwrap();
                token.eval();
                assert_eq!(token.item_at_int32(0).unwrap(), expected);
            }
            let expected_after = sample(&logits, Some(config)).unwrap();
            expected_after.eval();
            assert_eq!(
                after.item_at_int32(0).unwrap(),
                expected_after.item_at_int32(0).unwrap()
            );
        }
    }

    /// T6 regression: the C++ samplers must treat the whole `[0, 1e-6]`
    /// temperature band as greedy (argmax), matching the Rust accept gates
    /// (`temperature <= 1e-6`). At a tiny but NON-zero `T = 1e-7`, `sample`
    /// must return the argmax DETERMINISTICALLY across many draws.
    ///
    /// The logit gaps are sized to the temperature on purpose: with
    /// `inv_temp = 1e7`, gaps of `1e-7`/`2e-7` scale to O(1) (`[0, 2, 1, …]`),
    /// so the OLD stochastic path (`categorical(logits·1e7)`) would draw the
    /// argmax only ~66% of the time and would pick a non-argmax token within a
    /// handful of the 32 draws. The NEW argmax band returns index 1 every time.
    /// (A larger gap would underflow `softmax(·1e7)` to one-hot and the test
    /// would no longer distinguish stochastic-vs-greedy — i.e. be a tautology.)
    #[test]
    fn sample_tiny_temperature_is_deterministic_argmax() {
        // argmax is index 1 (2e-7); index 2 (1e-7) is the temperature-scaled
        // runner-up that a stochastic draw would frequently select.
        let logits =
            MxArray::from_float32(&[0.0f32, 2e-7, 1e-7, -1.0, -3.0], &[5]).expect("logits");
        let cfg = SamplingConfig {
            temperature: Some(1e-7),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        for draw in 0..32 {
            let tok = sample(&logits, Some(cfg)).expect("sample tiny-T");
            tok.eval();
            let id = tok.item_at_int32(0).expect("token id");
            assert_eq!(
                id, 1,
                "tiny-T sample must be deterministic argmax (draw {draw} returned {id})"
            );
        }
    }

    /// T6 regression: `sampling_distribution` at a tiny but non-zero
    /// `T = 1e-7` must return the one-hot argmax (the greedy band must extend
    /// past exactly 0.0), so AR and MTP stay byte-consistent at tiny T.
    ///
    /// The gaps are temperature-scaled (`inv_temp = 1e7`) so this is NOT a
    /// tautology: under the OLD `== 0.0f` guard this path returned
    /// `softmax(logits·1e7) = softmax([0, 2, 1, …]) ≈ [0.09, 0.665, 0.245, …]`
    /// — clearly NOT one-hot. The NEW `<= 1e-6` band returns an exact one-hot
    /// at the argmax, which the assertions below pin.
    #[test]
    fn sampling_distribution_tiny_temperature_is_one_hot_argmax() {
        let logits =
            MxArray::from_float32(&[0.0f32, 2e-7, 1e-7, -1.0, -3.0], &[5]).expect("logits");
        let cfg = SamplingConfig {
            temperature: Some(1e-7),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let v = dist_vec(&sampling_distribution(&logits, Some(cfg)).expect("dist tiny-T"));
        // One-hot at argmax index 1 — under the old softmax path v[1] would be
        // ~0.665 and v[0]/v[2] non-zero, so these assertions genuinely fail
        // unless the greedy band extends past exactly 0.0.
        assert_close(v[0], 0.0, 1e-6);
        assert_close(v[1], 1.0, 1e-6);
        assert_close(v[2], 0.0, 1e-6);
        assert_close(v[3], 0.0, 1e-6);
        assert_close(v[4], 0.0, 1e-6);
    }

    /// FINDING 2 (no-filter): with `top_k==0`, `top_p==1`, `min_p==0` and a
    /// non-unit temperature, the compiled draw is `categorical(logits/temp)` =
    /// `softmax(logits/temp)`. `sampling_distribution` must return exactly that
    /// distribution so the legacy proposal/target density matches the draw.
    /// This is the COMMON case (default `top_k==0`).
    #[test]
    fn sampling_distribution_no_filter_matches_softmax_over_temperature() {
        let logits = MxArray::from_float32(&[1.0f32, 2.0, 3.0], &[3]).expect("logits");
        let cfg = SamplingConfig {
            temperature: Some(0.5),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let dist = dist_vec(&sampling_distribution(&logits, Some(cfg)).expect("dist"));

        // Reference: softmax([1,2,3] / 0.5) = softmax([2,4,6]).
        let scaled = [2.0f64, 4.0, 6.0];
        let max = 6.0f64;
        let exps: Vec<f64> = scaled.iter().map(|x| (x - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for i in 0..3 {
            assert_close(dist[i], (exps[i] / sum) as f32, 1e-5);
        }
    }

    /// FINDING 2 (filtered): for a sparse-supported config, the per-token
    /// proposal density built by `sampling_distribution` must agree with the
    /// `sparse_distributions_from_logits` probabilities the draft path already
    /// uses — they describe the SAME compiled draw, so accept/reject is
    /// consistent whether the cycle takes the legacy or sparse branch.
    #[test]
    fn sampling_distribution_agrees_with_sparse_helper_on_supported_config() {
        let logits = MxArray::from_float32(&[3.0f32, 2.0, 1.0, 0.0, -1.0], &[5]).expect("logits");
        let cfg = SamplingConfig {
            temperature: Some(0.7),
            top_k: Some(3),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        // Dense distribution from the compiled sampler path.
        let dense = dist_vec(&sampling_distribution(&logits, Some(cfg)).expect("dense dist"));

        // Sparse helper rows for the SAME config + parity mode.
        let logits_row = logits.reshape(&[1, 5]).expect("reshape");
        let sparse =
            sparse_distributions_from_logits_with_mode(&logits_row, &cfg, sampler_parity_mode())
                .expect("sparse dist")
                .expect("supported");
        let row = sparse.row(0).expect("row0");

        // Top-3 support is {0,1,2}; tokens 3 and 4 must be filtered out (0).
        assert_close(dense[3], 0.0, 1e-6);
        assert_close(dense[4], 0.0, 1e-6);
        for (tok, &d) in dense.iter().take(3).enumerate() {
            assert_close(d, row.probability(tok as i32) as f32, 1e-5);
        }
    }

    /// FINDING A regression (predicate): `is_greedy_temperature` must agree
    /// with the C++ greedy guard `(f32)temperature <= 1e-6f` BIT-FOR-BIT. The
    /// boundary value `1.00000001e-6` is the exact case Codex flagged: as a
    /// real f64 it is `> 1e-6` (stochastic under the OLD f64 gate), but its
    /// nearest f32 rounds to `1e-6f`, so C++ takes its greedy branch. Casting
    /// to f32 before the comparison reproduces that — this test locks the two
    /// precisions together so the draw-vs-accept distribution can't desync.
    #[test]
    fn is_greedy_temperature_matches_cpp_f32_boundary() {
        // 1.00000001e-6 is > 1e-6 as a real f64, but rounds to 1e-6f → greedy.
        assert!(is_greedy_temperature(1.00000001e-6));
        assert!(is_greedy_temperature(0.0));
        assert!(is_greedy_temperature(1e-7));
        assert!(!is_greedy_temperature(1e-3));
        assert!(!is_greedy_temperature(1.0));
    }

    /// FINDING A regression (end-to-end): at the flagged boundary
    /// `T = 1.00000001e-6`, the C++ `sampling_distribution` must take its
    /// GREEDY branch — i.e. return the exact one-hot at the argmax — matching
    /// `is_greedy_temperature(1.00000001e-6) == true`. This proves the f32 cast
    /// in the predicate reproduces the actual C++ sampler decision (not just an
    /// f32 reinterpretation in Rust), so the Rust accept gates and the C++ draw
    /// agree across the whole `(1e-6_f64, 1e-6f-as-real]` window.
    #[test]
    fn sampling_distribution_at_f32_boundary_is_greedy_one_hot() {
        // Clear unique max at index 1.
        let logits = MxArray::from_float32(&[0.0f32, 3.0, 1.0, -1.0], &[4]).expect("logits");
        let cfg = SamplingConfig {
            temperature: Some(1.00000001e-6),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        // Predicate says greedy; the compiled sampler must agree (one-hot).
        assert!(is_greedy_temperature(1.00000001e-6));
        let v = dist_vec(&sampling_distribution(&logits, Some(cfg)).expect("dist boundary-T"));
        assert_close(v[0], 0.0, 1e-6);
        assert_close(v[1], 1.0, 1e-6);
        assert_close(v[2], 0.0, 1e-6);
        assert_close(v[3], 0.0, 1e-6);

        // Contrast: at T = 1.0 (clearly stochastic) the same logits spread
        // mass — the argmax does NOT carry probability 1.0. This is
        // deterministic (it asserts on the DISTRIBUTION, not a draw).
        let stochastic_cfg = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let s = dist_vec(&sampling_distribution(&logits, Some(stochastic_cfg)).expect("dist T=1"));
        assert!(
            s[1] < 0.999,
            "T=1 distribution must not be one-hot at argmax (got {})",
            s[1]
        );
    }

    /// REGRESSION (min_p on N-D logits): the compiled min_p filter force-keeps
    /// the top token via `put_along_axis`, whose index array must match the
    /// logits' rank. A fixed 1-D `[0]` index threw "[put_along_axis] Indices of
    /// dimension 1 does not match array of dimension 2" on 2-D `[rows, vocab]`
    /// logits — and that C++ exception unwound across the sampling FFI and
    /// aborted the whole process ("Rust cannot catch foreign exceptions"). The
    /// decode loop feeds 2-D logits, so min_p sampling MUST work on them. This
    /// covers both filter copies: `sampling_distribution` (inline) and `sample`
    /// (the compiled `compiled_min_p_fn`).
    #[test]
    fn min_p_filter_works_on_2d_logits() {
        // Peaked row: token 0 dominates. min_p = 0.5 removes the sub-threshold
        // tokens to EXACTLY zero (proving the filter ran, not just that nothing
        // threw). temperature 1.0 keeps it off the greedy one-hot fast path.
        let cfg = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.5),
        };

        // 2-D single row [1, 4] — the shape the engine actually passes.
        let logits_2d =
            MxArray::from_float32(&[8.0f32, 0.0, 0.0, 0.0], &[1, 4]).expect("2d logits");
        let dist = dist_vec(&sampling_distribution(&logits_2d, Some(cfg)).expect("dist 2d min_p"));
        assert_close(dist[0], 1.0, 1e-5);
        assert_close(dist[1], 0.0, 1e-6);
        assert_close(dist[2], 0.0, 1e-6);
        assert_close(dist[3], 0.0, 1e-6);

        // 1-D must match the 2-D row exactly (the fix is byte-identical for 1-D).
        let logits_1d = MxArray::from_float32(&[8.0f32, 0.0, 0.0, 0.0], &[4]).expect("1d logits");
        let dist_1d =
            dist_vec(&sampling_distribution(&logits_1d, Some(cfg)).expect("dist 1d min_p"));
        for i in 0..4 {
            assert_close(dist_1d[i], dist[i], 1e-6);
        }

        // The compiled `sample` path (compiled_min_p_fn) must also accept 2-D
        // logits and draw the only surviving token (0).
        let tok = sample_compiled(&logits_2d, Some(cfg)).expect("sample 2d min_p");
        let drawn: Vec<i32> = tok.to_int32().expect("to_int32").to_vec();
        assert_eq!(drawn.len(), 1);
        assert_eq!(drawn[0], 0, "min_p left only token 0 in support");

        // Multi-row [2, 4]: rows filtered independently, no abort.
        let logits_rows =
            MxArray::from_float32(&[8.0f32, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0], &[2, 4])
                .expect("2-row logits");
        let rows =
            dist_vec(&sampling_distribution(&logits_rows, Some(cfg)).expect("dist 2-row min_p"));
        assert_eq!(rows.len(), 8);
        assert_close(rows[0], 1.0, 1e-5); // row 0 → token 0
        assert_close(rows[5], 1.0, 1e-5); // row 1 → token 1
    }

    /// Regression: bf16 logits with distinct values near 0 must not collapse into
    /// the same bf16 bin when subtracting `logsumexp` (which shifts exponents up
    /// into `[4, 8)` where bf16 ULP is 0.03125), flipping top-k ordering against
    /// f32 `sampling_distribution` and `dflash2_rows.metal`.
    #[test]
    fn bf16_top_k_preserves_logit_order_without_logprob_bin_collapse() {
        let mut raw = vec![0.0f32; 64];
        for v in raw.iter_mut().take(5) {
            *v = 0.5;
        }
        // Both values are exact in BF16 (125/512 and 128/512) and strictly ordered:
        // raw[20] > raw[10], yet `bf16(raw[i] - logsumexp)` collapses both to the
        // same bf16 bin, so bf16 argpartition tie-breaks toward the smaller id (10).
        raw[10] = 125.0 / 512.0;
        raw[20] = 128.0 / 512.0;
        let logits_f32 = MxArray::from_float32(&raw, &[64]).expect("f32 logits");
        let logits_bf16 = logits_f32.astype(DType::BFloat16).expect("bf16 logits");
        assert_eq!(
            logits_bf16
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()[10],
            raw[10]
        );
        assert_eq!(
            logits_bf16
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()[20],
            raw[20]
        );
        let cfg = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(6),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let dist_f32 = dist_vec(&sampling_distribution(&logits_f32, Some(cfg)).expect("dist f32"));
        let dist_bf16 =
            dist_vec(&sampling_distribution(&logits_bf16, Some(cfg)).expect("dist bf16"));
        assert!(
            dist_bf16[20] > 0.0 && dist_bf16[10] == 0.0,
            "bf16 top_k must keep strictly higher logit (id 20) over lower logit (id 10): p[10]={}, p[20]={}",
            dist_bf16[10],
            dist_bf16[20]
        );
        for (i, (&a, &b)) in dist_bf16.iter().zip(&dist_f32).enumerate() {
            assert_close(a, b, 1e-6);
            assert_eq!(a > 0.0, b > 0.0, "support mismatch at token {i}");
        }
    }

    #[test]
    fn sample_compiled_metal_ar_rng_seed_all_neg_inf_and_distribution_parity() {
        const VOCAB: usize = 64;
        let raw_1d: Vec<f32> = (0..VOCAB)
            .map(|i| {
                if i < 20 {
                    3.0 - (i as f32) * 0.14
                } else {
                    -1.5 - ((i - 20) as f32) * 0.05
                }
            })
            .collect();
        let logits_1d_f32 = MxArray::from_float32(&raw_1d, &[VOCAB as i64]).expect("1d f32");
        let logits_1d_bf16 = logits_1d_f32.astype(DType::BFloat16).expect("1d bf16");

        let mut raw_2d = Vec::with_capacity(4 * VOCAB);
        for row in 0..4 {
            for col in 0..VOCAB {
                let shifted = (col + row * 7) % VOCAB;
                raw_2d.push(raw_1d[shifted]);
            }
        }
        let logits_2d_f32 = MxArray::from_float32(&raw_2d, &[4, VOCAB as i64]).expect("2d f32");
        let logits_2d_bf16 = logits_2d_f32.astype(DType::BFloat16).expect("2d bf16");

        // 1. Reproducible under `mlx_seed`, advances RNG across consecutive calls,
        //    and stays strictly inside `sampling_distribution`'s support for 1D & 2D,
        //    F32 & BF16, top_k=20/top_p=0.95, top_k=0/top_p=0.9, and top_k >= V.
        let configs = [
            SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(20),
                top_p: Some(0.95),
                min_p: Some(0.0),
            },
            SamplingConfig {
                temperature: Some(0.8),
                top_k: Some(0),
                top_p: Some(0.9),
                min_p: Some(0.02),
            },
            SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(500), // top_k >= vocab normalizes cleanly to full vocab
                top_p: Some(0.95),
                min_p: Some(0.0),
            },
            SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
            },
        ];

        for cfg in configs {
            for (label, logits) in [
                ("1d_f32", &logits_1d_f32),
                ("1d_bf16", &logits_1d_bf16),
                ("2d_f32", &logits_2d_f32),
                ("2d_bf16", &logits_2d_bf16),
            ] {
                let dist = dist_vec(&sampling_distribution(logits, Some(cfg)).expect("ref dist"));
                let rows = dist.len() / VOCAB;

                unsafe { sys::mlx_seed(0xA8_2B_0001) };
                let mut run_a = Vec::with_capacity(24 * rows);
                for _ in 0..24 {
                    let tok = sample_compiled(logits, Some(cfg)).expect("sample run A");
                    tok.eval();
                    let vals = tok.to_int32().expect("to_int32").to_vec();
                    assert_eq!(vals.len(), rows, "{label} output row count");
                    for (r, &id) in vals.iter().enumerate() {
                        assert!(
                            id >= 0 && (id as usize) < VOCAB,
                            "{label} token {id} out of range"
                        );
                        let p = dist[r * VOCAB + id as usize];
                        assert!(
                            p > 0.0,
                            "{label} drew out-of-support token {id} (p={p}) for cfg top_k={:?} top_p={:?}",
                            cfg.top_k,
                            cfg.top_p
                        );
                    }
                    run_a.extend(vals);
                }

                // Must advance RNG across calls (not stuck on one constant draw).
                assert!(
                    run_a.iter().any(|&t| t != run_a[0]),
                    "{label} drew identical token on every call"
                );

                // Re-seeding reproduces the exact sequence bit-for-bit.
                unsafe { sys::mlx_seed(0xA8_2B_0001) };
                let mut run_b = Vec::with_capacity(24 * rows);
                for _ in 0..24 {
                    let tok = sample_compiled(logits, Some(cfg)).expect("sample run B");
                    tok.eval();
                    run_b.extend(tok.to_int32().expect("to_int32").to_vec());
                }
                assert_eq!(run_a, run_b, "{label} seed reproducibility failed");
            }
        }

        // 2. All `-inf` and all `NaN` rows clamp safely to 0 without crashing.
        let degenerate_cfg = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(20),
            top_p: Some(0.95),
            min_p: Some(0.0),
        };
        let degenerate_full_cfg = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(0),
            top_p: Some(0.95),
            min_p: Some(0.0),
        };
        for degen in [
            MxArray::from_float32(&[f32::NEG_INFINITY; VOCAB], &[VOCAB as i64]).unwrap(),
            MxArray::from_float32(&[f32::NAN; VOCAB], &[VOCAB as i64]).unwrap(),
            MxArray::from_float32(&[f32::NEG_INFINITY; 2 * VOCAB], &[2, VOCAB as i64]).unwrap(),
        ] {
            for cfg in [degenerate_cfg, degenerate_full_cfg] {
                let tok = sample_compiled(&degen, Some(cfg)).expect("degenerate sample");
                tok.eval();
                for &id in tok.to_int32().expect("to_int32").iter() {
                    assert_eq!(id, 0, "degenerate all--inf/NaN row must clamp to 0");
                }
            }
        }

        // 3. Empirical distribution parity vs `sampling_distribution` (`top_k=20,
        //    top_p=0.95, T=1.0`) on both F32 and BF16.
        let dist_cfg = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(20),
            top_p: Some(0.95),
            min_p: Some(0.0),
        };
        const DRAWS: usize = 2_400;
        for (label, logits) in [("f32", &logits_1d_f32), ("bf16", &logits_1d_bf16)] {
            let expected =
                dist_vec(&sampling_distribution(logits, Some(dist_cfg)).expect("expected dist"));
            unsafe { sys::mlx_seed(0xD157_2B00) };
            let mut counts = vec![0usize; VOCAB];
            // Batch 60 rows per call (40 calls = 2,400 independent draws) so the
            // test runs in milliseconds while exercising multi-row Metal AR too.
            let batched = logits
                .reshape(&[1, VOCAB as i64])
                .unwrap()
                .broadcast_to(&[60, VOCAB as i64])
                .unwrap();
            for _ in 0..(DRAWS / 60) {
                let tok = sample_compiled(&batched, Some(dist_cfg)).expect("batched sample");
                tok.eval();
                for &id in tok.to_int32().expect("to_int32").iter() {
                    let idx = id as usize;
                    assert!(
                        expected[idx] > 0.0,
                        "{label}: sampled out-of-support token {idx}"
                    );
                    counts[idx] += 1;
                }
            }
            let mut max_err = 0.0f32;
            for (tok_id, (&cnt, &exp_p)) in counts.iter().zip(&expected).enumerate() {
                let emp_p = cnt as f32 / DRAWS as f32;
                let err = (emp_p - exp_p).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err < 0.04,
                    "{label} token {tok_id}: empirical {emp_p:.4} vs expected {exp_p:.4} (err={err:.4})"
                );
            }
            assert!(
                max_err < 0.04,
                "{label} max distribution error too large: {max_err:.4}"
            );
        }
    }
}
