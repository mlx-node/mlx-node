pub(crate) mod tests {
    use mlx_core::array::MxArray;
    use mlx_core::nn::LayerNorm;
    use mlx_core::vision::encoder::{
        BUILD_ATTENTION_MASK_CALLS, VisionAttention, VisionEncoderLayer, VisionMLP,
    };
    use mlx_core::vision::projector::SpatialProjector;
    use mlx_core::vision::qwen::encoder::{
        QwenVisionConfig, QwenVisionEncoder, should_materialize_vision_per_layer,
    };

    fn random_array(shape: &[i64]) -> MxArray {
        let size: usize = shape.iter().map(|&s| s as usize).product();
        let data: Vec<f32> = (0..size)
            .map(|i| ((i % 100) as f32 - 50.0) / 100.0)
            .collect();
        MxArray::from_float32(&data, shape).unwrap()
    }

    /// Build a tiny encoder (small dims, `num_layers` transformer blocks, no
    /// spatial merge) sufficient to exercise a full `forward()` call.
    pub(crate) fn tiny_encoder(num_layers: usize) -> QwenVisionEncoder {
        let hidden = 8i64;
        let heads = 2u32;
        let patch = 2i64;
        let intermediate = 16i64;

        let config = QwenVisionConfig {
            hidden_size: hidden as i32,
            intermediate_size: intermediate as i32,
            num_heads: heads as i32,
            num_layers: num_layers as i32,
            patch_size: patch as i32,
            spatial_merge_size: 1,
            image_size: 4,
            out_hidden_size: hidden as i32,
        };

        let mut encoder = QwenVisionEncoder::new(config).unwrap();

        let patch_weight = random_array(&[hidden, patch, patch, 3]);
        encoder.set_patch_embed(&patch_weight, None).unwrap();

        for _ in 0..num_layers {
            let ln1 = LayerNorm::new(hidden as u32, None).unwrap();
            let ln2 = LayerNorm::new(hidden as u32, None).unwrap();
            let qkv_weight = random_array(&[hidden * 3, hidden]);
            let out_weight = random_array(&[hidden, hidden]);
            let attn =
                VisionAttention::new(hidden as u32, heads, &qkv_weight, None, &out_weight, None)
                    .unwrap();
            let fc1_weight = random_array(&[intermediate, hidden]);
            let fc2_weight = random_array(&[hidden, intermediate]);
            let mlp = VisionMLP::new(&fc1_weight, None, &fc2_weight, None).unwrap();
            let layer = VisionEncoderLayer::new(&ln1, &ln2, &attn, &mlp);
            encoder.add_layer(&layer);
        }

        let merger = SpatialProjector::new(
            1,
            &random_array(&[hidden]),
            &random_array(&[hidden]),
            &random_array(&[hidden, hidden]),
            &random_array(&[hidden]),
            &random_array(&[hidden, hidden]),
            &random_array(&[hidden]),
        )
        .unwrap();
        encoder.set_merger(merger);

        encoder
    }

    #[test]
    fn test_forward_segments_multi_image_attention_without_dense_mask() {
        let num_layers = 3;
        let encoder = tiny_encoder(num_layers);

        // Two images with 4 and 2 patches respectively. The production failure
        // came from concatenating several images into one global quadratic
        // mask; this path must not build that mask at all.
        let hidden_states = random_array(&[1, 6, 3, 2, 2]);
        let grid_thw = MxArray::from_int32(&[1, 2, 2, 1, 1, 2], &[2, 3]).unwrap();

        BUILD_ATTENTION_MASK_CALLS.with(|c| c.set(0));
        let output = encoder.forward(&hidden_states, &grid_thw).unwrap();
        let calls = BUILD_ATTENTION_MASK_CALLS.with(|c| c.get());

        assert_eq!(
            calls, 0,
            "segmented Qwen3.5 attention must not construct a global dense mask \
             across any of the {num_layers} encoder layers"
        );

        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![6, 8]);
    }

    #[test]
    fn test_combined_and_per_image_microbatches_are_numerically_equivalent() {
        let encoder = tiny_encoder(2);
        // Distinct grids, including t=2 for the second image, exercise both
        // image ordering and per-frame attention boundaries.
        let hidden_states = random_array(&[1, 8, 3, 2, 2]);
        let combined_grid = MxArray::from_int32(&[1, 2, 2, 2, 1, 2], &[2, 3]).unwrap();
        let combined = encoder.forward(&hidden_states, &combined_grid).unwrap();

        let first_pixels = hidden_states.slice_axis(1, 0, 4).unwrap();
        let second_pixels = hidden_states.slice_axis(1, 4, 8).unwrap();
        let first_grid = MxArray::from_int32(&[1, 2, 2], &[1, 3]).unwrap();
        let second_grid = MxArray::from_int32(&[2, 1, 2], &[1, 3]).unwrap();
        let first = encoder.forward(&first_pixels, &first_grid).unwrap();
        let second = encoder.forward(&second_pixels, &second_grid).unwrap();
        let microbatched = MxArray::concatenate_many(vec![&first, &second], Some(0)).unwrap();

        MxArray::eval_arrays(&[&combined, &microbatched]).unwrap();
        let combined_values = combined.to_float32().unwrap().to_vec();
        let microbatched_values = microbatched.to_float32().unwrap().to_vec();
        assert_eq!(combined_values.len(), microbatched_values.len());
        let max_abs_diff = combined_values
            .iter()
            .zip(microbatched_values.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff <= 1e-4,
            "combined/per-image vision output diverged: max abs diff {max_abs_diff}"
        );
    }

    #[test]
    fn vision_layer_barrier_gating_respects_backend_and_cuda_memory() {
        let gib = 1024u64 * 1024 * 1024;
        // CPU-only always materializes per layer regardless of patch count, flag, or memory.
        assert!(should_materialize_vision_per_layer(
            1,
            false,
            false,
            false,
            true,
            128 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            1,
            false,
            false,
            true,
            true,
            128 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            4096,
            false,
            false,
            false,
            false,
            80 * gib
        ));

        // Metal with default `metal_bf16_fast_path = false` (Qwen3.5 / Clairic)
        // ALWAYS materializes per layer regardless of memory or patch count.
        assert!(should_materialize_vision_per_layer(
            1,
            false,
            true,
            false,
            true,
            128 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            4_096,
            false,
            true,
            false,
            true,
            32 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            16_384,
            false,
            true,
            false,
            true,
            64 * gib
        ));

        // Metal with opted-in `metal_bf16_fast_path = true` (Qwen4):
        // >= 32 GiB uses 16,384 threshold (defers 12x1,024 = 12,288 patch batches).
        assert!(!should_materialize_vision_per_layer(
            16_384,
            false,
            true,
            true,
            true,
            32 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            16_385,
            false,
            true,
            true,
            true,
            32 * gib
        ));

        // Metal >= 24 GiB (< 32 GiB) uses 8,192 threshold.
        assert!(!should_materialize_vision_per_layer(
            8_192,
            false,
            true,
            true,
            true,
            24 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            8_193,
            false,
            true,
            true,
            true,
            24 * gib
        ));

        // Metal < 24 GiB uses 4,096 threshold.
        assert!(!should_materialize_vision_per_layer(
            4_096,
            false,
            true,
            true,
            true,
            16 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            4_097,
            false,
            true,
            true,
            true,
            16 * gib
        ));

        // CUDA unified memory (e.g. GB10 Spark) uses 32,768 threshold regardless of Metal flag.
        assert!(!should_materialize_vision_per_layer(
            32_768,
            true,
            false,
            false,
            true,
            16 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            32_769,
            true,
            false,
            false,
            true,
            16 * gib
        ));

        // CUDA discrete >= 24 GiB uses 32,768 threshold.
        assert!(!should_materialize_vision_per_layer(
            32_768,
            true,
            false,
            false,
            false,
            24 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            32_769,
            true,
            false,
            false,
            false,
            24 * gib
        ));

        // CUDA discrete < 24 GiB uses 8,192 threshold.
        assert!(!should_materialize_vision_per_layer(
            8_192,
            true,
            false,
            false,
            false,
            16 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            8_193,
            true,
            false,
            false,
            false,
            16 * gib
        ));
    }

    #[test]
    fn test_qwen_vision_default_preserves_f32_while_qwen4_opts_into_metal_bf16() {
        let hidden = 8i64;
        let heads = 2u32;
        let patch = 2i64;
        let intermediate = 16i64;
        let config = QwenVisionConfig {
            hidden_size: hidden as i32,
            intermediate_size: intermediate as i32,
            num_heads: heads as i32,
            num_layers: 2,
            patch_size: patch as i32,
            spatial_merge_size: 1,
            image_size: 4,
            out_hidden_size: hidden as i32,
        };
        let to_bf16 = |shape: &[i64]| {
            random_array(shape)
                .astype(mlx_core::array::DType::BFloat16)
                .unwrap()
        };

        let mut default_encoder = QwenVisionEncoder::new(config).unwrap();
        assert!(
            !default_encoder.metal_bf16_fast_path(),
            "QwenVisionEncoder::new must default metal_bf16_fast_path to false"
        );
        default_encoder
            .set_patch_embed(&to_bf16(&[hidden, patch, patch, 3]), None)
            .unwrap();
        for _ in 0..2 {
            let ln1 =
                LayerNorm::from_weights(&to_bf16(&[hidden]), Some(&to_bf16(&[hidden])), Some(1e-6))
                    .unwrap();
            let ln2 =
                LayerNorm::from_weights(&to_bf16(&[hidden]), Some(&to_bf16(&[hidden])), Some(1e-6))
                    .unwrap();
            let attn = VisionAttention::new(
                hidden as u32,
                heads,
                &to_bf16(&[hidden * 3, hidden]),
                None,
                &to_bf16(&[hidden, hidden]),
                None,
            )
            .unwrap();
            let mlp = VisionMLP::new(
                &to_bf16(&[intermediate, hidden]),
                None,
                &to_bf16(&[hidden, intermediate]),
                None,
            )
            .unwrap();
            default_encoder.add_layer(&VisionEncoderLayer::new(&ln1, &ln2, &attn, &mlp));
        }
        let merger = SpatialProjector::new(
            1,
            &to_bf16(&[hidden]),
            &to_bf16(&[hidden]),
            &to_bf16(&[hidden, hidden]),
            &to_bf16(&[hidden]),
            &to_bf16(&[hidden, hidden]),
            &to_bf16(&[hidden]),
        )
        .unwrap();
        default_encoder.set_merger(merger);

        let opt_in_encoder = default_encoder.clone().with_metal_bf16_fast_path(true);
        assert!(!default_encoder.clone().metal_bf16_fast_path());
        assert!(opt_in_encoder.metal_bf16_fast_path());
        assert!(opt_in_encoder.clone().metal_bf16_fast_path());

        let gib = 1024u64 * 1024 * 1024;
        assert!(should_materialize_vision_per_layer(
            4,
            false,
            true,
            default_encoder.metal_bf16_fast_path(),
            true,
            32 * gib
        ));
        assert!(!should_materialize_vision_per_layer(
            4,
            false,
            true,
            opt_in_encoder.metal_bf16_fast_path(),
            true,
            32 * gib
        ));

        let hidden_states = random_array(&[1, 4, 3, 2, 2]);
        assert_eq!(
            hidden_states.dtype().unwrap(),
            mlx_core::array::DType::Float32
        );
        let grid_thw = MxArray::from_int32(&[1, 2, 2], &[1, 3]).unwrap();

        let default_out = default_encoder.forward(&hidden_states, &grid_thw).unwrap();
        let opt_in_out = opt_in_encoder.forward(&hidden_states, &grid_thw).unwrap();
        MxArray::eval_arrays(&[&default_out, &opt_in_out]).unwrap();

        if mlx_core::accelerator::metal_ops_available()
            && !mlx_core::accelerator::cuda_ops_available()
        {
            assert_eq!(
                default_out.dtype().unwrap(),
                mlx_core::array::DType::Float32,
                "default QwenVisionEncoder on Metal must preserve upstream F32 activations"
            );
            assert_eq!(
                opt_in_out.dtype().unwrap(),
                mlx_core::array::DType::BFloat16,
                "opted-in Metal BF16 fast path must cast patch inputs to BF16"
            );

            // Verify `force_per_layer_barrier` overrides deferred Metal barriers
            // while preserving numerically identical outputs.
            let before_deferred =
                mlx_core::array::memory::TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
            let deferred_out = opt_in_encoder
                .forward_with_layer_barrier_override(&hidden_states, &grid_thw, false)
                .unwrap();
            MxArray::eval_arrays(&[&deferred_out]).unwrap();
            let clears_deferred = mlx_core::array::memory::TEST_CLEAR_CACHE_CALLS
                .with(std::cell::Cell::get)
                .saturating_sub(before_deferred);
            assert_eq!(
                clears_deferred, 0,
                "deferred Metal BF16 fast path must not run per-layer clear_cache on tiny batch"
            );

            let before_forced =
                mlx_core::array::memory::TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
            let forced_out = opt_in_encoder
                .forward_with_layer_barrier_override(&hidden_states, &grid_thw, true)
                .unwrap();
            MxArray::eval_arrays(&[&forced_out]).unwrap();
            let clears_forced = mlx_core::array::memory::TEST_CLEAR_CACHE_CALLS
                .with(std::cell::Cell::get)
                .saturating_sub(before_forced);
            assert_eq!(
                clears_forced,
                opt_in_encoder.config().num_layers as u32,
                "force_per_layer_barrier=true must materialize and clear cache once per layer"
            );

            let deferred_vals = deferred_out.to_float32().unwrap().to_vec();
            let forced_vals = forced_out.to_float32().unwrap().to_vec();
            assert_eq!(deferred_vals.len(), forced_vals.len());
            let max_abs_diff = deferred_vals
                .iter()
                .zip(forced_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_diff <= 1e-4,
                "forced per-layer barrier output diverged from deferred Metal BF16 output: max_abs_diff={max_abs_diff}"
            );
        }
    }

    #[test]
    fn test_forward_with_grids_matches_forward_with_layer_barrier_override() {
        let encoder = tiny_encoder(2);
        let hidden_states = random_array(&[1, 8, 3, 2, 2]);
        let grids = [[1, 2, 2], [2, 1, 2]];
        let grid_thw = MxArray::from_int32(&[1, 2, 2, 2, 1, 2], &[2, 3]).unwrap();

        for force_barrier in [false, true] {
            let ref_out = encoder
                .forward_with_layer_barrier_override(&hidden_states, &grid_thw, force_barrier)
                .unwrap();
            let cpu_grid_out = encoder
                .forward_with_grids_and_layer_barrier_override(
                    &hidden_states,
                    &grids,
                    force_barrier,
                )
                .unwrap();
            MxArray::eval_arrays(&[&ref_out, &cpu_grid_out]).unwrap();
            assert_eq!(
                cpu_grid_out.to_float32().unwrap().as_ref(),
                ref_out.to_float32().unwrap().as_ref(),
                "CPU-grid encoder forward must match grid_thw forward bit-for-bit (force_barrier={force_barrier})"
            );
        }
    }
}
