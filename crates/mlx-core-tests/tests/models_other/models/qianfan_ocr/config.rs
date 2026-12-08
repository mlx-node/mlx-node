use mlx_core::models::qianfan_ocr::config::{
    InternVisionConfig, QianfanOCRConfig, Qwen3LMConfig, create_qianfan_ocr_config,
};

mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = QianfanOCRConfig::default();
        assert_eq!(config.model_type, "internvl_chat");
        assert_eq!(config.img_context_token_id, 151671);
        assert_eq!(config.llm_config.hidden_size, 2560);
        assert_eq!(config.vision_config.hidden_size, 1024);
    }

    #[test]
    fn test_vision_config_defaults() {
        let config = InternVisionConfig::default();
        assert_eq!(config.hidden_size, 1024);
        assert_eq!(config.intermediate_size, 4096);
        assert_eq!(config.num_hidden_layers, 24);
        assert_eq!(config.num_attention_heads, 16);
        assert_eq!(config.num_channels, 3);
        assert_eq!(config.image_size, 448);
        assert_eq!(config.patch_size, 14);
        assert_eq!(config.layer_norm_eps, 1e-6);
        assert!(config.qkv_bias);
        assert_eq!(config.drop_path_rate, 0.0);
    }

    #[test]
    fn test_qwen3_lm_config_defaults() {
        let config = Qwen3LMConfig::default();
        assert_eq!(config.hidden_size, 2560);
        assert_eq!(config.num_hidden_layers, 36);
        assert_eq!(config.intermediate_size, 9728);
        assert_eq!(config.num_attention_heads, 32);
        assert_eq!(config.num_key_value_heads, 8);
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.rms_norm_eps, 1e-6);
        assert_eq!(config.vocab_size, 153678);
        assert_eq!(config.max_position_embeddings, 32768);
        assert_eq!(config.rope_theta, 5_000_000.0);
        assert!(config.use_qk_norm);
        assert!(!config.tie_word_embeddings);
    }

    #[test]
    fn test_model_config_special_tokens() {
        let config = QianfanOCRConfig::default();
        assert_eq!(config.img_context_token_id, 151671);
        assert_eq!(config.img_start_token_id, 151669);
        assert_eq!(config.img_end_token_id, 151670);
        assert_eq!(config.eos_token_id, 151645);
    }

    #[test]
    fn test_model_config_image_settings() {
        let config = QianfanOCRConfig::default();
        assert_eq!(config.select_layer, -1);
        assert_eq!(config.ps_version, "v2");
        assert_eq!(config.downsample_ratio, 0.5);
        assert!(config.dynamic_image_size);
        assert!(config.use_thumbnail);
        assert_eq!(config.max_dynamic_patch, 12);
        assert_eq!(config.min_dynamic_patch, 1);
    }

    #[test]
    fn test_num_image_token() {
        let config = QianfanOCRConfig::default();
        // ((448/14)^2) * (0.5^2) = (32^2) * 0.25 = 1024 * 0.25 = 256
        assert_eq!(config.num_image_token(), 256);
    }

    #[test]
    fn test_num_image_token_custom() {
        let mut config = QianfanOCRConfig::default();
        config.vision_config.image_size = 224;
        config.vision_config.patch_size = 14;
        config.downsample_ratio = 1.0;
        // ((224/14)^2) * (1.0^2) = (16^2) * 1.0 = 256
        assert_eq!(config.num_image_token(), 256);
    }

    #[test]
    fn test_head_dim() {
        let config = QianfanOCRConfig::default();
        assert_eq!(config.head_dim(), 128);
    }

    #[test]
    fn test_factory_function() {
        let config = create_qianfan_ocr_config();
        assert_eq!(config.model_type, "internvl_chat");
        assert_eq!(config.vision_config.hidden_size, 1024);
        assert_eq!(config.llm_config.hidden_size, 2560);
    }
}
