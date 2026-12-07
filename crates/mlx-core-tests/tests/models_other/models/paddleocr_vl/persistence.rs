use mlx_core::models::paddleocr_vl::persistence::{
    is_mlx_conv_format, should_ignore_key, transform_key,
};

mod tests {
    use super::*;

    #[test]
    fn test_transform_key_visual() {
        assert_eq!(
            transform_key("visual.vision_model.embeddings.patch_embedding.weight"),
            "visual.embeddings.patch_embedding.weight"
        );
    }

    #[test]
    fn test_transform_key_encoder() {
        assert_eq!(
            transform_key("visual.vision_model.encoder.layers.0.self_attn.qkv.weight"),
            "visual.layers.0.self_attn.qkv.weight"
        );
    }

    #[test]
    fn test_transform_key_projector() {
        assert_eq!(
            transform_key("mlp_AR.linear_1.weight"),
            "visual.projector.linear_1.weight"
        );
    }

    #[test]
    fn test_transform_key_language() {
        assert_eq!(
            transform_key("model.layers.0.self_attn.q_proj.weight"),
            "language_model.model.layers.0.self_attn.q_proj.weight"
        );
    }

    #[test]
    fn test_should_ignore_key() {
        assert!(should_ignore_key("packing_position_embedding.weight"));
        assert!(should_ignore_key("vision_model.head.weight"));
        // Q/K/V are now collected for merging, not ignored
        assert!(!should_ignore_key(
            "visual.layers.0.self_attn.k_proj.weight"
        ));
        assert!(!should_ignore_key("visual.layers.0.self_attn.qkv.weight"));
    }

    #[test]
    fn test_is_mlx_conv_format() {
        // Already in MLX format (out_ch, kH, kW, in_ch) where in_ch=3
        assert!(is_mlx_conv_format(&[1152, 14, 14, 3]));

        // PyTorch format (out_ch, in_ch, kH, kW)
        assert!(!is_mlx_conv_format(&[1152, 3, 14, 14]));
    }
}
