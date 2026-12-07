use std::collections::HashMap;

use mlx_core::array::MxArray;
use mlx_core::models::qianfan_ocr::config::InternVisionConfig;
use mlx_core::models::qianfan_ocr::vision::{
    InternViTModel, InternVisionAttention, InternVisionEncoderLayer, build_vision_mlp,
};

mod tests {
    use super::*;

    /// Build a weight map with random weights for testing.
    fn make_test_weights(config: &InternVisionConfig, prefix: &str) -> HashMap<String, MxArray> {
        let d = config.hidden_size as i64;
        let inter = config.intermediate_size as i64;
        let ps = config.patch_size as i64;
        let ch = config.num_channels as i64;
        let grid = config.image_size as i64 / ps;
        let num_positions = grid * grid + 1; // patches + CLS

        let mut w: HashMap<String, MxArray> = HashMap::new();

        // Embeddings
        let ep = format!("{prefix}.embeddings");
        // Conv weight: [out_channels, kernel_h, kernel_w, in_channels] (MLX OHWI)
        w.insert(
            format!("{ep}.patch_embedding.weight"),
            MxArray::random_normal(&[d, ps, ps, ch], 0.0, 0.02, None).unwrap(),
        );
        w.insert(
            format!("{ep}.patch_embedding.bias"),
            MxArray::zeros(&[d], None).unwrap(),
        );
        w.insert(
            format!("{ep}.class_embedding"),
            MxArray::random_normal(&[1, 1, d], 0.0, 0.02, None).unwrap(),
        );
        w.insert(
            format!("{ep}.position_embedding"),
            MxArray::random_normal(&[1, num_positions, d], 0.0, 0.02, None).unwrap(),
        );

        // Encoder layers
        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}.layers.{i}");
            // LayerNorm
            w.insert(
                format!("{lp}.norm1.weight"),
                MxArray::ones(&[d], None).unwrap(),
            );
            w.insert(
                format!("{lp}.norm1.bias"),
                MxArray::zeros(&[d], None).unwrap(),
            );
            w.insert(
                format!("{lp}.norm2.weight"),
                MxArray::ones(&[d], None).unwrap(),
            );
            w.insert(
                format!("{lp}.norm2.bias"),
                MxArray::zeros(&[d], None).unwrap(),
            );
            // Attention
            w.insert(
                format!("{lp}.attn.qkv.weight"),
                MxArray::random_normal(&[3 * d, d], 0.0, 0.02, None).unwrap(),
            );
            w.insert(
                format!("{lp}.attn.qkv.bias"),
                MxArray::zeros(&[3 * d], None).unwrap(),
            );
            w.insert(
                format!("{lp}.attn.proj.weight"),
                MxArray::random_normal(&[d, d], 0.0, 0.02, None).unwrap(),
            );
            w.insert(
                format!("{lp}.attn.proj.bias"),
                MxArray::zeros(&[d], None).unwrap(),
            );
            // MLP
            w.insert(
                format!("{lp}.mlp.fc1.weight"),
                MxArray::random_normal(&[inter, d], 0.0, 0.02, None).unwrap(),
            );
            w.insert(
                format!("{lp}.mlp.fc1.bias"),
                MxArray::zeros(&[inter], None).unwrap(),
            );
            w.insert(
                format!("{lp}.mlp.fc2.weight"),
                MxArray::random_normal(&[d, inter], 0.0, 0.02, None).unwrap(),
            );
            w.insert(
                format!("{lp}.mlp.fc2.bias"),
                MxArray::zeros(&[d], None).unwrap(),
            );
            // Layer scales
            w.insert(format!("{lp}.ls1"), MxArray::ones(&[d], None).unwrap());
            w.insert(format!("{lp}.ls2"), MxArray::ones(&[d], None).unwrap());
        }

        w
    }

    /// Create a small config for fast tests (2 layers, small dims).
    fn small_config() -> InternVisionConfig {
        InternVisionConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_channels: 3,
            image_size: 28,
            patch_size: 14,
            layer_norm_eps: 1e-6,
            qkv_bias: true,
            drop_path_rate: 0.0,
        }
    }

    #[test]
    fn test_attention_output_shape() {
        let config = small_config();
        let prefix = "vision_model";
        let weights = make_test_weights(&config, prefix);

        let layer_prefix = format!("{prefix}.layers.0");
        let attn = InternVisionAttention::build(&weights, &layer_prefix, &config).unwrap();

        let d = config.hidden_size as i64;
        let b = 1i64;
        let n = 5i64; // 4 patches + 1 CLS
        let input = MxArray::random_normal(&[b, n, d], 0.0, 1.0, None).unwrap();

        let output = attn.forward(&input).unwrap();
        output.eval();
        let shape: Vec<i64> = output.shape().unwrap().to_vec();
        assert_eq!(shape, vec![b, n, d]);
    }

    #[test]
    fn test_mlp_output_shape() {
        let config = small_config();
        let prefix = "vision_model";
        let weights = make_test_weights(&config, prefix);

        let layer_prefix = format!("{prefix}.layers.0");
        let mlp = build_vision_mlp(&weights, &layer_prefix).unwrap();

        let d = config.hidden_size as i64;
        let b = 1i64;
        let n = 5i64;
        let input = MxArray::random_normal(&[b, n, d], 0.0, 1.0, None).unwrap();

        let output = mlp.forward(&input).unwrap();
        output.eval();
        let shape: Vec<i64> = output.shape().unwrap().to_vec();
        assert_eq!(
            shape,
            vec![b, n, d],
            "MLP output shape must match input shape"
        );
    }

    #[test]
    fn test_encoder_layer_residual_shape() {
        let config = small_config();
        let prefix = "vision_model";
        let weights = make_test_weights(&config, prefix);

        let layer_prefix = format!("{prefix}.layers.0");
        let layer = InternVisionEncoderLayer::build(&weights, &layer_prefix, &config).unwrap();

        let d = config.hidden_size as i64;
        let b = 1i64;
        let n = 5i64;
        let input = MxArray::random_normal(&[b, n, d], 0.0, 1.0, None).unwrap();

        let output = layer.forward(&input).unwrap();
        output.eval();
        let shape: Vec<i64> = output.shape().unwrap().to_vec();
        assert_eq!(
            shape,
            vec![b, n, d],
            "Encoder layer must preserve shape (residual)"
        );
    }

    #[test]
    fn test_full_model_drops_cls_token() {
        // With image_size=28, patch_size=14: grid = 2x2 = 4 patches
        // After embeddings: [B, 5, D] (4 patches + CLS)
        // After model: [B, 4, D] (CLS dropped)
        let config = small_config();
        let prefix = "vision_model";
        let weights = make_test_weights(&config, prefix);

        let model = InternViTModel::build(&weights, prefix, &config, -1).unwrap();

        let b = 1i64;
        let h = config.image_size as i64;
        let w = config.image_size as i64;
        let c = config.num_channels as i64;
        let pixel_values = MxArray::random_normal(&[b, h, w, c], 0.0, 1.0, None).unwrap();

        let output = model.forward(&pixel_values).unwrap();
        output.eval();
        let shape: Vec<i64> = output.shape().unwrap().to_vec();

        let grid = config.image_size / config.patch_size;
        let expected_patches = (grid * grid) as i64;
        assert_eq!(
            shape,
            vec![b, expected_patches, config.hidden_size as i64],
            "Output should have num_patches (no CLS)"
        );
    }

    #[test]
    fn test_select_layer_subset() {
        let config = small_config();
        let prefix = "vision_model";
        let weights = make_test_weights(&config, prefix);

        // select_layer = 0 means run only the first layer
        let model = InternViTModel::build(&weights, prefix, &config, 0).unwrap();
        assert_eq!(model.num_layers(), 2, "Model should have 2 layers");

        let b = 1i64;
        let h = config.image_size as i64;
        let w = config.image_size as i64;
        let c = config.num_channels as i64;
        let pixel_values = MxArray::random_normal(&[b, h, w, c], 0.0, 1.0, None).unwrap();

        let output = model.forward(&pixel_values).unwrap();
        output.eval();
        let shape: Vec<i64> = output.shape().unwrap().to_vec();

        let grid = config.image_size / config.patch_size;
        let expected_patches = (grid * grid) as i64;
        assert_eq!(shape, vec![b, expected_patches, config.hidden_size as i64],);
    }

    #[test]
    fn test_position_embedding_interpolation() {
        // Build a model with default grid 2x2 (image_size=28, patch_size=14)
        // Then feed a 42x42 image which gives a 3x3 grid -> needs interpolation
        let config = small_config();
        let prefix = "vision_model";
        let weights = make_test_weights(&config, prefix);

        let model = InternViTModel::build(&weights, prefix, &config, -1).unwrap();

        let b = 1i64;
        // 42x42 with patch_size=14 gives 3x3 = 9 patches
        let h = 42i64;
        let w = 42i64;
        let c = config.num_channels as i64;
        let pixel_values = MxArray::random_normal(&[b, h, w, c], 0.0, 1.0, None).unwrap();

        let output = model.forward(&pixel_values).unwrap();
        output.eval();
        let shape: Vec<i64> = output.shape().unwrap().to_vec();

        let expected_patches = 9i64; // 3 * 3
        assert_eq!(
            shape,
            vec![b, expected_patches, config.hidden_size as i64],
            "Interpolated position embedding should produce correct patch count"
        );
    }

    #[test]
    fn test_attention_values_not_zero() {
        let config = small_config();
        let prefix = "vision_model";
        let weights = make_test_weights(&config, prefix);

        let layer_prefix = format!("{prefix}.layers.0");
        let attn = InternVisionAttention::build(&weights, &layer_prefix, &config).unwrap();

        let d = config.hidden_size as i64;
        let input = MxArray::random_normal(&[1, 5, d], 0.0, 1.0, None).unwrap();

        let output = attn.forward(&input).unwrap();
        output.eval();

        let abs_sum = output.abs().unwrap().sum(None, None).unwrap();
        abs_sum.eval();
        let sum_val: Vec<f32> = abs_sum.to_float32().unwrap().to_vec();
        assert!(sum_val[0] > 0.0, "Attention output should not be all zeros");
    }

    #[test]
    fn test_batch_dimension() {
        // Verify batch>1 works correctly
        let config = small_config();
        let prefix = "vision_model";
        let weights = make_test_weights(&config, prefix);

        let model = InternViTModel::build(&weights, prefix, &config, -1).unwrap();

        let b = 2i64;
        let h = config.image_size as i64;
        let w = config.image_size as i64;
        let c = config.num_channels as i64;
        let pixel_values = MxArray::random_normal(&[b, h, w, c], 0.0, 1.0, None).unwrap();

        let output = model.forward(&pixel_values).unwrap();
        output.eval();
        let shape: Vec<i64> = output.shape().unwrap().to_vec();

        let grid = config.image_size / config.patch_size;
        let expected_patches = (grid * grid) as i64;
        assert_eq!(shape, vec![b, expected_patches, config.hidden_size as i64]);
    }
}
