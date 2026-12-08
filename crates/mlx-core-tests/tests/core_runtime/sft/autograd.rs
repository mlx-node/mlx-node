use mlx_core::sft::SftLossConfig;

// Note: Full autograd tests require a model, which is tested at integration level
// Here we just verify the function signatures compile correctly

#[test]
fn test_loss_config_default() {
    let config = SftLossConfig::default();
    assert_eq!(config.ignore_index, Some(-100));
    assert_eq!(config.label_smoothing, Some(0.0));
}
