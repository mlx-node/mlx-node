use mlx_core::models::pp_text_rec::config::TextRecConfig;

mod tests {
    use super::*;

    #[test]
    fn test_default_text_rec_config() {
        let config = TextRecConfig::default();
        // B4 rec backbone config
        assert_eq!(config.backbone.stem_channels, vec![3, 32, 48]);
        assert_eq!(config.backbone.stage_in_channels, vec![48, 128, 512, 1024]);
        assert_eq!(config.backbone.stage_mid_channels, vec![48, 96, 192, 384]);
        assert_eq!(
            config.backbone.stage_out_channels,
            vec![128, 512, 1024, 2048]
        );
        assert_eq!(config.backbone.stage_num_blocks, vec![1, 1, 3, 1]);
        assert_eq!(config.backbone.stage_numb_of_layers, vec![6, 6, 6, 6]);
        assert_eq!(
            config.backbone.stage_downsample,
            vec![true, true, true, true]
        );
        assert_eq!(
            config.backbone.stage_light_block,
            vec![false, false, true, true]
        );
        assert_eq!(config.backbone.stage_kernel_size, vec![3, 3, 5, 5]);
        assert!(!config.backbone.use_learnable_affine_block);
        // SVTR config
        assert_eq!(config.svtr_hidden_dim, 120);
        assert_eq!(config.svtr_num_layers, 2);
        assert_eq!(config.svtr_output_dims, 120);
        assert_eq!(config.num_classes, 6625);
        assert_eq!(config.input_height, 48);
        // stem3 stride is (1,1) for text_rec=True
        assert_eq!(config.backbone.stem3_stride, (1, 1));
        // Asymmetric strides for text rec
        assert_eq!(
            config.backbone.stage_strides,
            vec![(2, 1), (1, 2), (2, 1), (2, 1)]
        );
    }
}
