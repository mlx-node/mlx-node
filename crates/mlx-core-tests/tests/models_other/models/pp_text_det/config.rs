use mlx_core::models::pp_text_det::config::TextDetConfig;

mod tests {
    use super::*;

    #[test]
    fn test_default_text_det_config() {
        let config = TextDetConfig::default();
        assert_eq!(config.backbone.stem_channels, vec![3, 32, 48]);
        assert_eq!(
            config.backbone.stage_out_channels,
            vec![128, 512, 1024, 2048]
        );
        assert_eq!(config.backbone.stage_numb_of_layers, vec![6, 6, 6, 6]);
        assert_eq!(config.backbone.embedding_size, 48);
        assert_eq!(config.lkpan_out_channels, 256);
        assert_eq!(config.large_kernel_size, 9);
        assert_eq!(config.db_inner_channels, 64);
        assert!((config.det_threshold - 0.3).abs() < 1e-10);
        assert!((config.box_threshold - 0.6).abs() < 1e-10);
    }
}
