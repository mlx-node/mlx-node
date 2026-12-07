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
        // Metal / CPU always materialize per layer regardless of patch count or memory.
        assert!(should_materialize_vision_per_layer(
            1,
            false,
            true,
            128 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            4096,
            false,
            false,
            80 * gib
        ));

        // CUDA unified memory (e.g. GB10 Spark) uses 32,768 threshold.
        assert!(!should_materialize_vision_per_layer(
            32_768,
            true,
            true,
            16 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            32_769,
            true,
            true,
            16 * gib
        ));

        // CUDA discrete >= 24 GiB uses 32,768 threshold.
        assert!(!should_materialize_vision_per_layer(
            32_768,
            true,
            false,
            24 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            32_769,
            true,
            false,
            24 * gib
        ));

        // CUDA discrete < 24 GiB uses 8,192 threshold.
        assert!(!should_materialize_vision_per_layer(
            8_192,
            true,
            false,
            16 * gib
        ));
        assert!(should_materialize_vision_per_layer(
            8_193,
            true,
            false,
            16 * gib
        ));
    }
}
