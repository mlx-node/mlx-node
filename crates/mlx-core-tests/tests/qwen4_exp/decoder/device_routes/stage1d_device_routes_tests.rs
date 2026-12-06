use mlx_core::models::qwen4_exp::decoder::device_routes::DeviceRouteMode;
use mlx_core::models::qwen4_exp::decoder::*;

#[test]
fn direct_identity_decode_submit_schedule_skips_mid_pass_flushes() {
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let store = mlx_core::models::qwen4_exp::weights::Store::open_fixture(&path, None).unwrap();
    let config = mlx_core::models::qwen4_exp::gguf::config(&store).unwrap();
    let mut decoder = Decoder::new(config, store).unwrap();
    decoder.device_routes = DeviceRouteMode::DirectIdentity;
    let submitted: Vec<usize> = (1..=48)
        .filter(|&completed| decoder.decode_should_submit(completed))
        .collect();
    assert_eq!(
        submitted,
        vec![1, 4],
        "direct identity decode should submit only early L0+L3 overlap flushes, got {submitted:?}"
    );
    // Partial-slot tentative passes retain the 2, 5, 8, ... overlap cadence.
    decoder.device_routes = DeviceRouteMode::Tentative(Vec::new());
    let tentative: Vec<usize> = (1..=11)
        .filter(|&completed| decoder.decode_should_submit(completed))
        .collect();
    assert_eq!(tentative, vec![2, 5, 8, 11]);
}
