mod forward_pass_equivalence_tests {
    use std::collections::HashMap;

    use mlx_core::array::MxArray;
    use mlx_core::models::qwen3::Qwen3Config;
    use mlx_core::utils::functional::functional_test_hooks::{
        StatefulQwen3Fixture, forward_functional_qwen3,
    };

    /// f32 forward-equivalence tolerance. The stateful and functional paths run
    /// the identical math on identical (seeded) weights; their only difference
    /// is f32 reduction order, whose drift grows with reduction size — the
    /// seq-16 case lands at a deterministic ~9.2e-4. 2e-3 absorbs that while
    /// staying well over an order of magnitude below any genuine
    /// stateful-vs-functional divergence (which manifests at ≥1e-2 or as
    /// shape/NaN). The previous 1e-4 was below the f32 noise floor for the
    /// largest reductions, causing flaky failures.
    const FWD_EQ_TOL: f32 = 2e-3;

    /// Helper to check if two arrays are close within tolerance
    fn arrays_close(a: &[f32], b: &[f32], atol: f32, rtol: f32) -> bool {
        if a.len() != b.len() {
            return false;
        }
        for (x, y) in a.iter().zip(b.iter()) {
            let tol = atol + rtol * y.abs();
            if (x - y).abs() > tol {
                return false;
            }
        }
        true
    }

    /// Reference stateful forward implementation, operating directly on the
    /// lock-free `Qwen3Inner` fields via `StatefulQwen3Fixture`.
    fn stateful_forward_reference(
        inner: &StatefulQwen3Fixture,
        input_ids: &MxArray,
    ) -> napi::Result<MxArray> {
        inner.stateful_forward(input_ids)
    }

    /// Functional forward through the production autograd dispatch path.
    fn functional_forward(
        config: &Qwen3Config,
        params: &HashMap<String, MxArray>,
        input_ids: &MxArray,
    ) -> MxArray {
        forward_functional_qwen3(config, params, input_ids).unwrap()
    }

    /// Create a tiny model config for fast testing
    fn tiny_config() -> Qwen3Config {
        Qwen3Config {
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            max_position_embeddings: 128,
            head_dim: 8, // 32 / 4 = 8
            use_qk_norm: true,
            tie_word_embeddings: false,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            // Paged attention options (disabled for test)
            paged_cache_memory_mb: None,
            paged_block_size: None,
            // Explicit opt-out: these forward-pass equivalence tests assert
            // numerical equality between the stateful flat path and the
            // functional flat path. The block-paged adapter is a different
            // codepath (Metal pool + per-layer dispatch), so we MUST stay
            // on the flat path to keep the assertion meaningful.
            use_block_paged_cache: Some(false),
            persist_paged_cache: None,
            attention_bias: None,
            rope_scaling: None,
            rope_parameters: None,
        }
    }

    /// Construct the tiny test model with a pinned MLX RNG seed so weight
    /// initialization is deterministic across runs.
    ///
    /// `Qwen3Inner::new` draws its weights from MLX's global RNG. Left
    /// unseeded, the per-run weight magnitudes vary, so the `rtol * |logit|`
    /// margin in `arrays_close` drifts and the largest-reduction cases
    /// (batch 4 / seq 16) intermittently exceed the f32 tolerance — a flaky
    /// failure unrelated to the stateful-vs-functional equivalence under test.
    /// Pinning the seed makes the comparison deterministic. Mirrors the seeding
    /// already used by the paged_forward and banded_attention tests.
    fn seeded_inner(config: Qwen3Config) -> StatefulQwen3Fixture {
        StatefulQwen3Fixture::seeded(config).unwrap()
    }

    #[test]
    fn test_stateful_and_functional_forward_produce_identical_outputs() {
        // Create model with tiny config
        let config = tiny_config();
        let inner = seeded_inner(config.clone());

        // Get parameters as HashMap
        let params = inner.parameters().unwrap();

        // Create input tokens [batch=1, seq_len=5]
        let input_ids = MxArray::from_int32(&[0, 1, 2, 3, 4], &[1, 5]).unwrap();

        // Run stateful forward pass
        let stateful_output = stateful_forward_reference(&inner, &input_ids).unwrap();
        stateful_output.eval();

        // Run functional forward pass
        let functional_output = functional_forward(&config, &params, &input_ids);
        functional_output.eval();

        // Compare shapes (convert BigInt64Array to Vec<i64> for comparison)
        let stateful_shape: Vec<i64> = stateful_output.shape().unwrap().to_vec();
        let functional_shape: Vec<i64> = functional_output.shape().unwrap().to_vec();
        assert_eq!(stateful_shape, functional_shape, "Shapes must match");

        // Compare values with tolerance
        let stateful_data = stateful_output.to_float32().unwrap();
        let functional_data = functional_output.to_float32().unwrap();

        assert!(
            arrays_close(&stateful_data, &functional_data, FWD_EQ_TOL, FWD_EQ_TOL),
            "Forward pass outputs must be close. Max diff: {}",
            stateful_data
                .iter()
                .zip(functional_data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        );
    }

    #[test]
    fn test_equivalence_across_batch_sizes() {
        let config = tiny_config();
        let inner = seeded_inner(config.clone());
        let params = inner.parameters().unwrap();

        for batch_size in [1, 2, 4] {
            // Create input tokens [batch, seq_len=4]
            let seq_len = 4;
            let total = batch_size * seq_len;
            let input_data: Vec<i32> = (0..total).map(|i| i % 50).collect();
            let input_ids =
                MxArray::from_int32(&input_data, &[batch_size as i64, seq_len as i64]).unwrap();

            // Run both forward passes
            let stateful_output = stateful_forward_reference(&inner, &input_ids).unwrap();
            stateful_output.eval();

            let functional_output = functional_forward(&config, &params, &input_ids);
            functional_output.eval();

            // Compare
            let stateful_data = stateful_output.to_float32().unwrap();
            let functional_data = functional_output.to_float32().unwrap();

            assert!(
                arrays_close(&stateful_data, &functional_data, FWD_EQ_TOL, FWD_EQ_TOL),
                "Batch size {} failed. Max diff: {}",
                batch_size,
                stateful_data
                    .iter()
                    .zip(functional_data.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
            );
        }
    }

    #[test]
    fn test_equivalence_across_sequence_lengths() {
        let config = tiny_config();
        let inner = seeded_inner(config.clone());
        let params = inner.parameters().unwrap();

        for seq_len in [1, 4, 16] {
            // Create input tokens [batch=1, seq_len]
            let input_data: Vec<i32> = (0..seq_len).map(|i| i % 50).collect();
            let input_ids = MxArray::from_int32(&input_data, &[1, seq_len as i64]).unwrap();

            // Run both forward passes
            let stateful_output = stateful_forward_reference(&inner, &input_ids).unwrap();
            stateful_output.eval();

            let functional_output = functional_forward(&config, &params, &input_ids);
            functional_output.eval();

            // Compare
            let stateful_data = stateful_output.to_float32().unwrap();
            let functional_data = functional_output.to_float32().unwrap();

            assert!(
                arrays_close(&stateful_data, &functional_data, FWD_EQ_TOL, FWD_EQ_TOL),
                "Seq len {} failed. Max diff: {}",
                seq_len,
                stateful_data
                    .iter()
                    .zip(functional_data.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
            );
        }
    }

    #[test]
    fn test_equivalence_with_tied_embeddings() {
        // Test with tied word embeddings enabled
        let mut config = tiny_config();
        config.tie_word_embeddings = true;

        let inner = seeded_inner(config.clone());
        let params = inner.parameters().unwrap();

        // Create input
        let input_ids = MxArray::from_int32(&[0, 1, 2, 3], &[1, 4]).unwrap();

        // Run both forward passes
        let stateful_output = stateful_forward_reference(&inner, &input_ids).unwrap();
        stateful_output.eval();

        let functional_output = functional_forward(&config, &params, &input_ids);
        functional_output.eval();

        // Compare
        let stateful_data = stateful_output.to_float32().unwrap();
        let functional_data = functional_output.to_float32().unwrap();

        assert!(
            arrays_close(&stateful_data, &functional_data, FWD_EQ_TOL, FWD_EQ_TOL),
            "Tied embeddings test failed. Max diff: {}",
            stateful_data
                .iter()
                .zip(functional_data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        );
    }
}

mod chunked_lm_head_tests {
    use mlx_core::array::MxArray;
    use mlx_core::nn::efficient_selective_log_softmax;
    use mlx_core::utils::functional::{chunked_lm_head_selective_logprobs, linear_functional};
    use napi::bindgen_prelude::Result;

    /// Pin MLX's global RNG so the random hidden states / weights / targets
    /// each test draws below are the same on every run.
    ///
    /// MLX seeds its default PRNG key once from wall-clock milliseconds and
    /// never resets it, so an unseeded test draws different inputs in every
    /// process. These are chunked-vs-full parity comparisons at a fixed
    /// `atol + rtol * |y|` bound, so leaving the draw free makes whether the
    /// bound is met a property of the process rather than of the code.
    fn pin_mlx_rng() {
        unsafe { mlx_sys::mlx_seed(0xF0E9_3D02u64) };
    }

    /// Force true IEEE f32 on the test thread so chunked-vs-full parity stays
    /// exact (`1e-5`) on NAX GPUs: starting with upstream MLX #4977, Metal
    /// routes small-M f32 matmuls (`M <= 12`, e.g. small chunks) through
    /// true-f32 `gemv_wide` while larger `M` (the full batch) uses TF32
    /// `steel_gemm` (~8e-4 10-bit mantissa drift).
    struct ResetTf32;
    impl Drop for ResetTf32 {
        fn drop(&mut self) {
            mlx_core::array::set_thread_tf32(None);
        }
    }

    fn disable_tf32() -> ResetTf32 {
        mlx_core::array::set_thread_tf32(Some(false));
        ResetTf32
    }

    /// Helper to check if two arrays are close within tolerance
    fn arrays_close(a: &[f32], b: &[f32], atol: f32, rtol: f32) -> bool {
        if a.len() != b.len() {
            return false;
        }
        for (x, y) in a.iter().zip(b.iter()) {
            let tol = atol + rtol * y.abs();
            if (x - y).abs() > tol {
                return false;
            }
        }
        true
    }

    /// Reference implementation: full (non-chunked) LM head + selective log-softmax
    fn full_lm_head_selective_logprobs(
        hidden_states: &MxArray,
        lm_head_weight: &MxArray,
        target_ids: &MxArray,
        tie_word_embeddings: bool,
    ) -> Result<MxArray> {
        // Full computation without chunking
        let logits = if tie_word_embeddings {
            let weight_t = lm_head_weight.transpose(Some(&[1, 0]))?;
            hidden_states.matmul(&weight_t)?
        } else {
            linear_functional(hidden_states, lm_head_weight, None)?
        };
        let logits_clamped = logits.clip(Some(-100.0), Some(100.0))?;
        efficient_selective_log_softmax(&logits_clamped, target_ids, None, None, None)
    }

    #[test]
    fn test_chunked_matches_full_small() {
        let _tf32 = disable_tf32();
        pin_mlx_rng();
        // Small test case for debugging
        let batch = 4;
        let seq = 8;
        let hidden = 32;
        let vocab = 100;

        // Create random hidden states and weight
        let hidden_states = MxArray::random_normal(&[batch, seq, hidden], 0.0, 1.0, None).unwrap();
        let weight = MxArray::random_normal(&[vocab, hidden], 0.0, 0.1, None).unwrap();
        let targets = MxArray::randint(&[batch, seq], 0, vocab as i32).unwrap();

        // Full computation
        let full_result =
            full_lm_head_selective_logprobs(&hidden_states, &weight, &targets, true).unwrap();
        full_result.eval();

        // Chunked computation with chunk_size=2
        let chunked_result =
            chunked_lm_head_selective_logprobs(&hidden_states, &weight, &targets, 2, true).unwrap();
        chunked_result.eval();

        // Compare
        let full_data = full_result.to_float32().unwrap();
        let chunked_data = chunked_result.to_float32().unwrap();

        assert_eq!(full_data.len(), chunked_data.len());
        assert!(
            arrays_close(&full_data, &chunked_data, 1e-5, 1e-5),
            "Chunked should match full. Max diff: {}",
            full_data
                .iter()
                .zip(chunked_data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        );
    }

    #[test]
    fn test_chunked_matches_full_various_chunk_sizes() {
        let _tf32 = disable_tf32();
        pin_mlx_rng();
        let batch = 8;
        let seq = 4;
        let hidden = 16;
        let vocab = 50;

        let hidden_states = MxArray::random_normal(&[batch, seq, hidden], 0.0, 1.0, None).unwrap();
        let weight = MxArray::random_normal(&[vocab, hidden], 0.0, 0.1, None).unwrap();
        let targets = MxArray::randint(&[batch, seq], 0, vocab as i32).unwrap();

        // Full computation
        let full_result =
            full_lm_head_selective_logprobs(&hidden_states, &weight, &targets, true).unwrap();
        full_result.eval();
        let full_data = full_result.to_float32().unwrap();

        // Test various chunk sizes
        for chunk_size in [1, 2, 3, 4, 8, 16] {
            let chunked_result = chunked_lm_head_selective_logprobs(
                &hidden_states,
                &weight,
                &targets,
                chunk_size,
                true,
            )
            .unwrap();
            chunked_result.eval();
            let chunked_data = chunked_result.to_float32().unwrap();

            assert!(
                arrays_close(&full_data, &chunked_data, 1e-5, 1e-5),
                "Chunk size {} failed. Max diff: {}",
                chunk_size,
                full_data
                    .iter()
                    .zip(chunked_data.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
            );
        }
    }

    #[test]
    fn test_chunked_with_non_tied_embeddings() {
        let _tf32 = disable_tf32();
        pin_mlx_rng();
        let batch = 6;
        let seq = 4;
        let hidden = 16;
        let vocab = 50;

        let hidden_states = MxArray::random_normal(&[batch, seq, hidden], 0.0, 1.0, None).unwrap();
        // For non-tied embeddings, weight shape is [vocab, hidden]
        let weight = MxArray::random_normal(&[vocab, hidden], 0.0, 0.1, None).unwrap();
        let targets = MxArray::randint(&[batch, seq], 0, vocab as i32).unwrap();

        // Full computation with tie_word_embeddings=false
        let full_result =
            full_lm_head_selective_logprobs(&hidden_states, &weight, &targets, false).unwrap();
        full_result.eval();

        // Chunked computation
        let chunked_result =
            chunked_lm_head_selective_logprobs(&hidden_states, &weight, &targets, 2, false)
                .unwrap();
        chunked_result.eval();

        let full_data = full_result.to_float32().unwrap();
        let chunked_data = chunked_result.to_float32().unwrap();

        assert!(
            arrays_close(&full_data, &chunked_data, 1e-5, 1e-5),
            "Non-tied embeddings test failed. Max diff: {}",
            full_data
                .iter()
                .zip(chunked_data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        );
    }

    #[test]
    fn test_chunked_batch_smaller_than_chunk_size() {
        let _tf32 = disable_tf32();
        pin_mlx_rng();
        // When batch_size <= chunk_size, should skip chunking
        let batch = 2;
        let seq = 4;
        let hidden = 16;
        let vocab = 50;

        let hidden_states = MxArray::random_normal(&[batch, seq, hidden], 0.0, 1.0, None).unwrap();
        let weight = MxArray::random_normal(&[vocab, hidden], 0.0, 0.1, None).unwrap();
        let targets = MxArray::randint(&[batch, seq], 0, vocab as i32).unwrap();

        // Full computation
        let full_result =
            full_lm_head_selective_logprobs(&hidden_states, &weight, &targets, true).unwrap();
        full_result.eval();

        // Chunked with chunk_size > batch_size (should skip chunking)
        let chunked_result =
            chunked_lm_head_selective_logprobs(&hidden_states, &weight, &targets, 4, true).unwrap();
        chunked_result.eval();

        let full_data = full_result.to_float32().unwrap();
        let chunked_data = chunked_result.to_float32().unwrap();

        assert!(
            arrays_close(&full_data, &chunked_data, 1e-5, 1e-5),
            "Small batch test failed"
        );
    }

    #[test]
    fn test_chunked_output_shape() {
        pin_mlx_rng();
        let batch = 8;
        let seq = 16;
        let hidden = 32;
        let vocab = 100;

        let hidden_states = MxArray::random_normal(&[batch, seq, hidden], 0.0, 1.0, None).unwrap();
        let weight = MxArray::random_normal(&[vocab, hidden], 0.0, 0.1, None).unwrap();
        let targets = MxArray::randint(&[batch, seq], 0, vocab as i32).unwrap();

        let result =
            chunked_lm_head_selective_logprobs(&hidden_states, &weight, &targets, 2, true).unwrap();
        result.eval();

        let shape = result.shape().unwrap();
        assert_eq!(shape.len(), 2, "Output should be 2D");
        assert_eq!(shape[0], batch, "Batch size should match");
        assert_eq!(shape[1], seq, "Sequence length should match");
    }

    #[test]
    fn test_chunked_numerical_stability() {
        pin_mlx_rng();
        // Test with extreme values to ensure numerical stability
        let batch = 4;
        let seq = 4;
        let hidden = 16;
        let vocab = 50;

        // Create hidden states with extreme values
        let hidden_states = MxArray::random_normal(&[batch, seq, hidden], 0.0, 10.0, None).unwrap();
        let weight = MxArray::random_normal(&[vocab, hidden], 0.0, 0.1, None).unwrap();
        let targets = MxArray::randint(&[batch, seq], 0, vocab as i32).unwrap();

        let result =
            chunked_lm_head_selective_logprobs(&hidden_states, &weight, &targets, 2, true).unwrap();
        result.eval();

        let data = result.to_float32().unwrap();

        // Check no NaN or Inf
        for (i, &v) in data.iter().enumerate() {
            assert!(v.is_finite(), "Value at index {} is not finite: {}", i, v);
            // Log probs should be <= 0
            assert!(v <= 0.0, "Log prob at {} should be <= 0, got {}", i, v);
        }
    }
}

mod sparse_moe_autograd_tests {
    use std::collections::HashMap;

    use mlx_core::array::{DType, MxArray};
    use mlx_core::autograd;
    use mlx_core::models::qwen3_5_moe::Qwen3_5MoeConfig;
    use mlx_core::utils::functional::functional_test_hooks::sparse_moe_functional;

    const HIDDEN: i64 = 16;
    const EXPERTS: i64 = 4;
    const TOP_K: i32 = 2;
    const MOE_INTER: i64 = 8;
    const SHARED_INTER: i64 = 8;

    fn tiny_moe_config() -> Qwen3_5MoeConfig {
        Qwen3_5MoeConfig {
            vocab_size: 32,
            hidden_size: HIDDEN as i32,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: MOE_INTER as i32,
            rms_norm_eps: 1e-6,
            head_dim: 8,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 64,
            pad_token_id: 0,
            eos_token_id: 0,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 1,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            num_experts: EXPERTS as i32,
            num_experts_per_tok: TOP_K,
            decoder_sparse_step: 1,
            shared_expert_intermediate_size: Some(SHARED_INTER as i32),
            moe_intermediate_size: Some(MOE_INTER as i32),
            norm_topk_prob: true,
            mlp_only_layers: None,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            rope_scaling: None,
        }
    }

    fn param_shapes() -> Vec<(&'static str, Vec<i64>)> {
        vec![
            ("gate.weight", vec![EXPERTS, HIDDEN]),
            (
                "switch_mlp.gate_proj.weight",
                vec![EXPERTS, MOE_INTER, HIDDEN],
            ),
            (
                "switch_mlp.up_proj.weight",
                vec![EXPERTS, MOE_INTER, HIDDEN],
            ),
            (
                "switch_mlp.down_proj.weight",
                vec![EXPERTS, HIDDEN, MOE_INTER],
            ),
            ("shared_expert.gate_proj.weight", vec![SHARED_INTER, HIDDEN]),
            ("shared_expert.up_proj.weight", vec![SHARED_INTER, HIDDEN]),
            ("shared_expert.down_proj.weight", vec![HIDDEN, SHARED_INTER]),
            ("shared_expert_gate.weight", vec![1, HIDDEN]),
        ]
    }

    fn max_abs(a: &MxArray) -> f32 {
        let m = a.abs().unwrap().max(None, None).unwrap();
        m.eval();
        m.to_float32().unwrap()[0]
    }

    /// Runs `value_and_grad` over every sparse-MoE parameter for `seq_len`
    /// tokens. `seq_len * TOP_K < 64` takes the unsorted `gather_mm` branch,
    /// `>= 64` the sorted one; both must differentiate.
    fn assert_moe_grads(seq_len: i64) {
        unsafe { mlx_sys::mlx_seed(0x5EED_0E00u64) };
        let names: Vec<String> = param_shapes()
            .iter()
            .map(|(n, _)| format!("mlp.{n}"))
            .collect();
        let values: Vec<MxArray> = param_shapes()
            .iter()
            .map(|(_, s)| MxArray::random_normal(s, 0.0, 0.5, Some(DType::Float32)).unwrap())
            .collect();
        let x =
            MxArray::random_normal(&[1, seq_len, HIDDEN], 0.0, 1.0, Some(DType::Float32)).unwrap();
        let config = tiny_moe_config();

        let loss_names = names.clone();
        let (loss, grads) = autograd::value_and_grad(values.iter().collect(), move |p| {
            let params: HashMap<String, MxArray> =
                loss_names.iter().cloned().zip(p.iter().cloned()).collect();
            let y = sparse_moe_functional(&params, &x, "mlp", &config)?;
            y.square()?.sum(None, None)
        })
        .unwrap_or_else(|e| panic!("seq_len={seq_len}: MoE value_and_grad failed: {e}"));

        loss.eval();
        assert!(loss.to_float32().unwrap()[0].is_finite());
        assert_eq!(grads.len(), names.len());
        for (name, g) in names.iter().zip(grads.iter()) {
            let m = max_abs(g);
            assert!(m.is_finite(), "seq_len={seq_len}: {name} grad not finite");
            assert!(m > 0.0, "seq_len={seq_len}: {name} grad is all zero");
        }
    }

    /// Mutation: move `top_indices.stop_gradient()` back after the
    /// `take_along_axis` gather -> MLX throws "[gather_axis] Cannot calculate
    /// VJP with respect to indices" and value_and_grad returns 0 (red).
    #[test]
    fn sparse_moe_value_and_grad_unsorted_branch() {
        assert_moe_grads(4);
    }

    #[test]
    fn sparse_moe_value_and_grad_sorted_branch() {
        assert_moe_grads(40);
    }
}
