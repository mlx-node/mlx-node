use mlx_core::models::paddleocr_vl::config::{
    ModelConfig, TextConfig, VisionConfig, create_paddleocr_vl_config,
};

mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = ModelConfig::default();
        assert_eq!(config.model_type, "paddleocr_vl");
        assert_eq!(config.image_token_id, 100295);
        assert_eq!(config.text_config.hidden_size, 1024);
        assert_eq!(config.vision_config.hidden_size, 1152);
    }

    #[test]
    fn test_vision_config_defaults() {
        let config = VisionConfig::default();
        assert_eq!(config.hidden_size, 1152);
        assert_eq!(config.patch_size, 14);
        assert_eq!(config.num_hidden_layers, 27);
        assert_eq!(config.spatial_merge_size, 2);
        assert_eq!(config.num_attention_heads, 16);
        assert_eq!(config.intermediate_size, 4304);
        assert_eq!(config.image_size, 384);
        assert_eq!(config.num_channels, 3);
        assert_eq!(config.layer_norm_eps, 1e-6);
    }

    #[test]
    fn test_text_config_defaults() {
        let config = TextConfig::default();
        assert_eq!(config.hidden_size, 1024);
        assert_eq!(config.num_hidden_layers, 18);
        assert_eq!(config.num_attention_heads, 16);
        assert_eq!(config.num_key_value_heads, 2);
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.intermediate_size, 3072);
        assert_eq!(config.vocab_size, 103424);
        assert_eq!(config.max_position_embeddings, 131072);
        assert_eq!(config.rope_theta, 500000.0);
        assert_eq!(config.rms_norm_eps, 1e-5);
    }

    #[test]
    fn test_mrope_section() {
        let config = TextConfig::default();
        // mrope_section should sum to head_dim/2 * 2 = head_dim
        // [16, 24, 24] * 2 = [32, 48, 48] -> cumsum = [32, 80, 128]
        assert_eq!(config.mrope_section, vec![16, 24, 24]);

        let total: i32 = config.mrope_section.iter().map(|&x| x * 2).sum();
        assert_eq!(total, config.head_dim);
    }

    #[test]
    fn test_model_config_special_tokens() {
        let config = ModelConfig::default();
        assert_eq!(config.image_token_id, 100295);
        assert_eq!(config.video_token_id, 100296);
        assert_eq!(config.vision_start_token_id, 101305);
        assert_eq!(config.vision_end_token_id, 101306);
        assert_eq!(config.eos_token_id, 2);
        assert_eq!(config.ignore_index, -100);
    }

    #[test]
    fn test_model_config_helpers() {
        let config = ModelConfig::default();
        assert_eq!(config.head_dim(), 128);
        assert_eq!(config.n_heads(), 16);
        assert_eq!(config.n_kv_heads(), 2);
    }

    #[test]
    fn test_factory_function() {
        let config = create_paddleocr_vl_config();
        assert_eq!(config.model_type, "paddleocr_vl");
        assert_eq!(config.vision_config.hidden_size, 1152);
        assert_eq!(config.text_config.hidden_size, 1024);
    }
}
