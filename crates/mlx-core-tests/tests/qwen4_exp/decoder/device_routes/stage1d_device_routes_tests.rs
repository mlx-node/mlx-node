use mlx_core::models::qwen4_exp::decoder::device_routes::{
    DeviceRouteMode, low_coverage_partial_slots, prefill_device_routes_eligible,
};
use mlx_core::models::qwen4_exp::decoder::*;
use mlx_core::models::qwen4_exp::memory::flash_next_config;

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

#[test]
fn apple9_non_nax_prefill_device_routes_and_low_coverage_replay_guard() {
    let flash = flash_next_config();
    let mut c35b = flash.clone();
    c35b.hidden_size = 2048;
    c35b.num_hidden_layers = 40;
    c35b.num_attention_heads = 16;
    c35b.num_experts = 256;
    c35b.num_experts_per_tok = 8;
    c35b.moe_intermediate_size = 512;
    c35b.shared_expert_intermediate_size = 512;

    // Apple9 (non-NAX) allows device-routed prefill when direct identity
    // banks are ready and `Qwen4PrefillMoe` is enabled with compatible geometry.
    assert!(prefill_device_routes_eligible(&c35b, true, false, true));
    assert!(prefill_device_routes_eligible(&flash, true, false, true));
    // Non-NAX stays off when direct identity is not ready or fused MoE is disabled.
    assert!(!prefill_device_routes_eligible(&c35b, true, false, false));
    assert!(!prefill_device_routes_eligible(&flash, true, false, false));
    assert!(!prefill_device_routes_eligible(&c35b, false, false, true));
    assert!(!prefill_device_routes_eligible(&flash, false, false, true));
    // NAX retains both fused MoE and legacy 2560/640/10 indirect paths.
    assert!(prefill_device_routes_eligible(&flash, false, true, false));
    assert!(prefill_device_routes_eligible(&c35b, true, true, false));
    assert!(!prefill_device_routes_eligible(&c35b, false, true, true));

    // Low-coverage replay guard skips tentative device routes when
    // `!direct_identity && num_experts >= 64 && partial_slots < 50%`.
    assert!(low_coverage_partial_slots(false, 256, 107));
    assert!(low_coverage_partial_slots(false, 256, 127));
    assert!(!low_coverage_partial_slots(false, 256, 128));
    assert!(!low_coverage_partial_slots(false, 256, 195));
    assert!(!low_coverage_partial_slots(true, 256, 0));
    assert!(low_coverage_partial_slots(false, 512, 200));
    assert!(!low_coverage_partial_slots(false, 512, 256));
    // Small 4-12 expert unit-test fixtures stay untouched.
    assert!(!low_coverage_partial_slots(false, 4, 1));
    assert!(!low_coverage_partial_slots(false, 8, 2));
    assert!(!low_coverage_partial_slots(false, 12, 5));
}
