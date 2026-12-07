use mlx_core::vision::cnn::hgnetv2::HGNetV2Config;

#[test]
fn test_default_config() {
    let config = HGNetV2Config::default();
    assert_eq!(config.num_stages(), 4);
    assert_eq!(config.stem_channels, vec![3, 32, 48]);
    assert_eq!(config.output_channels(), vec![128, 512, 1024, 2048]);
}
