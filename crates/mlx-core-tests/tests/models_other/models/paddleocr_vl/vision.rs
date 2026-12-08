use mlx_core::models::paddleocr_vl::config::VisionConfig;

mod tests {
    use super::*;

    #[test]
    fn test_vision_config_defaults() {
        let config = VisionConfig::default();
        assert_eq!(config.hidden_size, 1152);
        assert_eq!(config.patch_size, 14);
        assert_eq!(config.spatial_merge_size, 2);
    }
}
