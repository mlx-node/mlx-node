use crate::support::max_abs_diff;
use crate::support::q8_sym;
use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::decoder::batch::*;
use mlx_core::models::qwen4_exp::decoder::device_routes::DeviceRouteMode;
use mlx_core::models::qwen4_exp::decoder::*;
use mlx_core::models::qwen4_exp::weights::Weight;
use mlx_core::models::qwen4_exp::{gguf, weights};
use std::sync::Arc;

fn make_bf16_weight(seed: u64, rows: usize, k: usize) -> Weight {
    let vals: Vec<f32> = (0..(rows * k))
        .map(|idx| (((idx * 31 + seed as usize) % 79) as f32 - 39.0) * 0.01)
        .collect();
    let arr = MxArray::from_float32(&vals, &[rows as i64, k as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    Weight {
        values: arr.clone(),
        dense_bf16: Some(arr),
        scales: None,
        biases: None,
        group: 0,
        bits: 0,
        mode: String::new(),
        q8_symmetric_128: false,
        qlinear: None,
    }
}

#[test]
fn prefill_moe_fused_end_to_end_parity_routed_shared_and_slot_table() {
    if !prefill_moe_fused_enabled() {
        return;
    }
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let orig_config = gguf::config(&store).unwrap();
    let mut config = orig_config.clone();
    const E: usize = 8;
    const TOP: usize = 2;
    const H: usize = 128;
    const D_FF: usize = 64;
    config.hidden_size = H;
    config.moe_intermediate_size = D_FF;
    config.num_experts = E;
    config.num_experts_per_tok = TOP;

    let mut dec = Decoder::new(orig_config, store).unwrap();
    dec.config = Arc::new(config);
    let r_gate = q8_sym(0xE001, E * D_FF, H, 0.001, 0.003);
    let r_up = q8_sym(0xE002, E * D_FF, H, 0.001, 0.003);
    let r_down = q8_sym(0xE003, E * H, D_FF, 0.001, 0.003);
    let s_gate = q8_sym(0x5001, D_FF, H, 0.001, 0.003);
    let s_up = q8_sym(0x5002, D_FF, H, 0.001, 0.003);
    let s_down = q8_sym(0x5003, H, D_FF, 0.001, 0.003);
    let gate_inp = make_bf16_weight(0x9001, E, H);
    let shexp_gate = make_bf16_weight(0x9002, 1, H);

    dec.weights.install_test_bank(
        "blk.0.ffn_gate_exps.weight",
        vec![E, D_FF, H],
        r_gate.clone(),
    );
    dec.weights
        .install_test_bank("blk.0.ffn_up_exps.weight", vec![E, D_FF, H], r_up.clone());
    dec.weights.install_test_bank(
        "blk.0.ffn_down_exps.weight",
        vec![E, H, D_FF],
        r_down.clone(),
    );
    dec.weights
        .install_test_bank("blk.0.ffn_gate_shexp.weight", vec![D_FF, H], s_gate);
    dec.weights
        .install_test_bank("blk.0.ffn_up_shexp.weight", vec![D_FF, H], s_up);
    dec.weights
        .install_test_bank("blk.0.ffn_down_shexp.weight", vec![H, D_FF], s_down);
    dec.weights
        .install_test_bank("blk.0.ffn_gate_inp.weight", vec![E, H], gate_inp);
    dec.weights
        .install_test_bank("blk.0.ffn_gate_inp_shexp.weight", vec![1, H], shexp_gate);

    let m = 70i64;
    let x_vals: Vec<f32> = (0..(m as usize * H))
        .map(|idx| (((idx * 17 + 3) % 71) as f32 - 35.0) * 0.025)
        .collect();
    let x = MxArray::from_float32(&x_vals, &[1, m, H as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    // 1. End-to-end `moe_batch` parity: AOT `Qwen4PrefillMoe` vs legacy path.
    let fused_out = {
        let _g = force_prefill_moe_legacy(false);
        dec.moe_batch(&x, 0).unwrap()
    };
    let legacy_out = {
        let _g = force_prefill_moe_legacy(true);
        dec.moe_batch(&x, 0).unwrap()
    };
    let diff = max_abs_diff(&fused_out, &legacy_out);
    let max_mag = legacy_out
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max);
    // Allow up to 1 BF16 ULP at the output's magnitude (e.g. 0.0625 on [8, 16))
    // because non-NAX Apple Silicon SIMD vs MLX gather_qmm accumulate in
    // different orders.
    let tol = (max_mag * 0.008).max(0.065);
    assert!(
        diff <= tol,
        "Qwen4PrefillMoe vs legacy moe_batch M={m} max_abs_diff={diff} max_mag={max_mag} tol={tol}"
    );

    // 2. Permuted `slot_table` produces identical bits to physical-ID routing,
    //    and fused `gate_up` matches separate `gate`/`up` bit-for-bit.
    let (selected, scores) = dec.route_window(&x, 0).unwrap();
    let flat_ids = selected.reshape(&[-1]).unwrap();
    let perm = [3i32, 7, 1, 5, 0, 6, 2, 4];
    let mut inv_perm = [0usize; E];
    for (logical, &phys) in perm.iter().enumerate() {
        inv_perm[phys as usize] = logical;
    }
    let permute_bank = |w: &Weight, rows_per_exp: usize| -> Weight {
        let parts: Vec<Arc<Weight>> = inv_perm
            .iter()
            .map(|&logical| Arc::new(w.slice_rows(logical * rows_per_exp, rows_per_exp).unwrap()))
            .collect();
        Weight::concatenate_rows(&parts).unwrap()
    };
    let p_gate = permute_bank(&r_gate, D_FF);
    let p_up = permute_bank(&r_up, D_FF);
    let p_down = permute_bank(&r_down, H);
    let slot_table = MxArray::from_int32(&perm, &[E as i64]).unwrap();

    let slot_out = dec
        .run_prefill_moe_fused(
            &x,
            &flat_ids,
            &scores,
            Some(&slot_table),
            PrefillMoeRouted::Separate {
                gate: &p_gate,
                up: &p_up,
                down: &p_down,
            },
            E,
            0,
        )
        .unwrap()
        .expect("slot_table Qwen4PrefillMoe must be admitted");
    assert_eq!(
        max_abs_diff(&slot_out, &fused_out),
        0.0,
        "slot_table permutation must match identity bit-for-bit"
    );

    // Fused `gate_up` interleaves [gate_e; up_e] per expert `e`.
    let mut fused_parts = Vec::with_capacity(2 * E);
    for e in 0..E {
        fused_parts.push(Arc::new(r_gate.slice_rows(e * D_FF, D_FF).unwrap()));
        fused_parts.push(Arc::new(r_up.slice_rows(e * D_FF, D_FF).unwrap()));
    }
    let fused_gu = Weight::concatenate_rows(&fused_parts).unwrap();
    let fused_gu_out = dec
        .run_prefill_moe_fused(
            &x,
            &flat_ids,
            &scores,
            None,
            PrefillMoeRouted::Fused {
                gate_up: &fused_gu,
                down: &r_down,
            },
            E,
            0,
        )
        .unwrap()
        .expect("fused gate_up Qwen4PrefillMoe must be admitted");
    assert_eq!(
        max_abs_diff(&fused_gu_out, &fused_out),
        0.0,
        "fused gate_up must match separate gate/up bit-for-bit"
    );
}

#[test]
fn direct_identity_prefill_should_submit_before_ple_layer() {
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let config = gguf::config(&store).unwrap();
    let ple_layer = config
        .ple_layer_ids
        .first()
        .and_then(|&id| id.checked_sub(1))
        .expect("fixture has at least one PLE layer");
    assert!(ple_layer > 0, "fixture PLE layer should have a predecessor");
    let mut dec = Decoder::new(config, store).unwrap();
    dec.device_routes = DeviceRouteMode::DirectIdentity;
    assert!(
        dec.prefill_should_submit_mlp(ple_layer - 1),
        "DirectIdentity prefill must submit layer {} before PLE layer {ple_layer}",
        ple_layer - 1
    );
    assert!(
        !dec.prefill_should_submit_mlp(dec.config.num_hidden_layers - 1),
        "DirectIdentity prefill must still skip final-layer mid-pass submit"
    );
}

#[test]
fn direct_identity_moe_batch_keeps_grouped_moe_for_small_m_and_matches_off() {
    if !prefill_moe_fused_enabled() {
        return;
    }
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let orig_config = gguf::config(&store).unwrap();
    let mut config = orig_config.clone();
    const E: usize = 8;
    const TOP: usize = 2;
    const H: usize = 256;
    const D_FF: usize = 64;
    config.hidden_size = H;
    config.moe_intermediate_size = D_FF;
    config.num_experts = E;
    config.num_experts_per_tok = TOP;

    let mut dec = Decoder::new(orig_config, store).unwrap();
    dec.config = Arc::new(config);
    let r_gate = q8_sym(0xE101, E * D_FF, H, 0.001, 0.003);
    let r_up = q8_sym(0xE102, E * D_FF, H, 0.001, 0.003);
    let r_down = q8_sym(0xE103, E * H, D_FF, 0.001, 0.003);
    let s_gate = q8_sym(0x5101, D_FF, H, 0.001, 0.003);
    let s_up = q8_sym(0x5102, D_FF, H, 0.001, 0.003);
    let s_down = q8_sym(0x5103, H, D_FF, 0.001, 0.003);
    let gate_inp = make_bf16_weight(0x9101, E, H);
    let shexp_gate = make_bf16_weight(0x9102, 1, H);

    dec.weights
        .install_test_bank("blk.0.ffn_gate_exps.weight", vec![E, D_FF, H], r_gate);
    dec.weights
        .install_test_bank("blk.0.ffn_up_exps.weight", vec![E, D_FF, H], r_up);
    dec.weights
        .install_test_bank("blk.0.ffn_down_exps.weight", vec![E, H, D_FF], r_down);
    dec.weights
        .install_test_bank("blk.0.ffn_gate_shexp.weight", vec![D_FF, H], s_gate);
    dec.weights
        .install_test_bank("blk.0.ffn_up_shexp.weight", vec![D_FF, H], s_up);
    dec.weights
        .install_test_bank("blk.0.ffn_down_shexp.weight", vec![H, D_FF], s_down);
    dec.weights
        .install_test_bank("blk.0.ffn_gate_inp.weight", vec![E, H], gate_inp);
    dec.weights
        .install_test_bank("blk.0.ffn_gate_inp_shexp.weight", vec![1, H], shexp_gate);

    // For M <= 32, DirectIdentity must keep `host_grouped_moe_fused` (`Qwen4GroupedMoe`)
    // and match `DeviceRouteMode::Off` bit-for-bit.
    for m in [2i64, 16, 29, 32] {
        let x_vals: Vec<f32> = (0..(m as usize * H))
            .map(|idx| (((idx * 19 + 5) % 73) as f32 - 36.0) * 0.025)
            .collect();
        let x = MxArray::from_float32(&x_vals, &[1, m, H as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        dec.device_routes = DeviceRouteMode::DirectIdentity;
        let direct_out = dec.moe_batch(&x, 0).unwrap();
        dec.device_routes = DeviceRouteMode::Off;
        let off_out = dec.moe_batch(&x, 0).unwrap();

        assert_eq!(
            max_abs_diff(&direct_out, &off_out),
            0.0,
            "DirectIdentity M={m} must keep Qwen4GroupedMoe and match Off bit-for-bit"
        );
    }
}

#[test]
fn direct_identity_prefill_skips_ple_flush_when_pinned_and_skips_cadence_when_metal_paced() {
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let config = gguf::config(&store).unwrap();
    let ple_layer = config
        .ple_layer_ids
        .first()
        .and_then(|&id| id.checked_sub(1))
        .expect("fixture has at least one PLE layer");
    assert!(ple_layer > 0 && ple_layer != 20);
    let mut dec = Decoder::new(config, store).unwrap();
    let mut upgraded = (*dec.config).clone();
    upgraded.num_hidden_layers = 48;
    dec.config = Arc::new(upgraded);
    dec.device_routes = DeviceRouteMode::DirectIdentity;
    dec.weights.plan.physical_bytes = Some(128 << 30);

    // Unpaced + unpinned: flushes before PLE layer and at cadence=20 (i=19).
    assert!(dec.prefill_should_submit_mlp_with_options(ple_layer - 1, false, false));
    assert!(dec.prefill_should_submit_mlp_with_options(19, false, false));
    assert!(!dec.prefill_should_submit_mlp_with_options(47, false, false));

    // Unpaced + pinned PLE: skips pre-PLE flush (zero disk PLE I/O), keeps cadence=20.
    assert!(!dec.prefill_should_submit_mlp_with_options(ple_layer - 1, false, true));
    assert!(dec.prefill_should_submit_mlp_with_options(19, false, true));

    // Metal-paced + unpinned PLE: keeps pre-PLE flush, skips redundant cadence=20 flush.
    assert!(dec.prefill_should_submit_mlp_with_options(ple_layer - 1, true, false));
    assert!(!dec.prefill_should_submit_mlp_with_options(19, true, false));

    // Metal-paced + pinned PLE: skips both pre-PLE and cadence flushes.
    assert!(!dec.prefill_should_submit_mlp_with_options(ple_layer - 1, true, true));
    assert!(!dec.prefill_should_submit_mlp_with_options(19, true, true));

    // Resumable prefill pacing window scales to 8 only for Metal-paced budgets >= 80ms,
    // <= 48L, and outside deep-context >2K chunks (`chunk_len > 2048 && end_pos >= 32_768`).
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 80.0, 48, 1024, 4096),
        8
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 120.0, 48, 1024, 4096),
        8
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 79.9, 48, 1024, 4096),
        4
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 0.0001, 48, 1024, 4096),
        4
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 0.0, 48, 1024, 4096),
        4
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(false, 120.0, 48, 1024, 4096),
        4
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 120.0, 64, 1024, 4096),
        4
    );
    // Deep-context 4K prefill chunks cap at 4 layers to avoid decode pacing overshoot,
    // while shallow 4K chunks and deep <=2K chunks keep 8 layers.
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 120.0, 48, 4096, 32_768),
        4
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 120.0, 48, 2049, 32_768),
        4
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 120.0, 48, 4096, 32_767),
        8
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 120.0, 48, 4096, 16_384),
        8
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 120.0, 48, 2048, 96_000),
        8
    );
    // Metal generous pass-budget overrides (`>= 150 ms`, e.g. 180 ms via
    // MLX_QWEN4_METAL_PREFILL_PASS_MS) keep 8-layer pacing windows up to 128K
    // (`deep_pos_cutoff = 131_072`), while dropping to 4 layers at/above
    // 131_072 for >2K chunks.
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 180.0, 48, 4096, 32_768),
        8
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 180.0, 48, 4096, 131_071),
        8
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 180.0, 48, 4096, 131_072),
        4
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 150.0, 48, 4096, 131_071),
        8
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 150.0, 48, 4096, 131_072),
        4
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 149.9, 48, 4096, 32_768),
        4
    );
    assert_eq!(
        Decoder::resumable_prefill_window_layers(true, 180.0, 48, 2048, 200_000),
        8
    );
}

#[test]
fn cuda_prefill_submit_cadence_and_mlp_submit_rules() {
    const GIB: u64 = 1u64 << 30;
    assert_eq!(prefill_cuda_submit_cadence(0), 6);
    assert_eq!(prefill_cuda_submit_cadence(16 * GIB), 6);
    assert_eq!(prefill_cuda_submit_cadence(48 * GIB), 6);
    assert_eq!(prefill_cuda_submit_cadence(64 * GIB - 1), 6);
    assert_eq!(prefill_cuda_submit_cadence(64 * GIB), 20);
    assert_eq!(prefill_cuda_submit_cadence(80 * GIB), 20);
    assert_eq!(prefill_cuda_submit_cadence(128 * GIB), 20);

    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let config = gguf::config(&store).unwrap();
    let ple_layer = config
        .ple_layer_ids
        .first()
        .and_then(|&id| id.checked_sub(1))
        .expect("fixture has at least one PLE layer");
    assert!(
        ple_layer > 0 && !ple_layer.is_multiple_of(6) && !ple_layer.is_multiple_of(20),
        "fixture PLE layer {ple_layer} should not coincide with cadence 6 or 20"
    );

    let mut dec = Decoder::new(config, store).unwrap();
    let mut upgraded = (*dec.config).clone();
    upgraded.num_hidden_layers = 48;
    dec.config = Arc::new(upgraded);

    // < 64 GiB GPU: cadence 6, skips final layer (i=47 even though 48 % 6 == 0).
    assert!(dec.prefill_should_submit_mlp_cuda_with_options(ple_layer - 1, false, 24 * GIB));
    assert!(!dec.prefill_should_submit_mlp_cuda_with_options(ple_layer - 1, true, 24 * GIB));
    assert!(dec.prefill_should_submit_mlp_cuda_with_options(5, true, 24 * GIB));
    assert!(dec.prefill_should_submit_mlp_cuda_with_options(11, true, 24 * GIB));
    assert!(!dec.prefill_should_submit_mlp_cuda_with_options(19, true, 24 * GIB));
    assert!(!dec.prefill_should_submit_mlp_cuda_with_options(47, false, 24 * GIB));
    assert!(!dec.prefill_should_submit_mlp_cuda_with_options(47, true, 24 * GIB));

    // >= 64 GiB GPU / unified memory: cadence 20, skips final layer and pinned pre-PLE.
    assert!(dec.prefill_should_submit_mlp_cuda_with_options(ple_layer - 1, false, 128 * GIB));
    assert!(!dec.prefill_should_submit_mlp_cuda_with_options(ple_layer - 1, true, 128 * GIB));
    assert!(!dec.prefill_should_submit_mlp_cuda_with_options(5, true, 128 * GIB));
    assert!(!dec.prefill_should_submit_mlp_cuda_with_options(11, true, 128 * GIB));
    assert!(dec.prefill_should_submit_mlp_cuda_with_options(19, true, 128 * GIB));
    assert!(dec.prefill_should_submit_mlp_cuda_with_options(39, true, 128 * GIB));
    assert!(!dec.prefill_should_submit_mlp_cuda_with_options(47, false, 128 * GIB));

    // Also verify final layer is skipped when num_hidden_layers is a multiple of 20.
    let mut layers40 = (*dec.config).clone();
    layers40.num_hidden_layers = 40;
    dec.config = Arc::new(layers40);
    assert!(!dec.prefill_should_submit_mlp_cuda_with_options(39, false, 128 * GIB));
    assert!(!dec.prefill_should_submit_mlp_cuda_with_options(39, true, 128 * GIB));

    // Live CUDA path check: `prefill_should_submit_mlp_with_options` dispatches via
    // `caps().total_device_bytes` when `cuda_deferred_state()` is active.
    let mut layers48 = (*dec.config).clone();
    layers48.num_hidden_layers = 48;
    dec.config = Arc::new(layers48);
    dec.weights.plan.direct = true;
    if mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled() {
        let cadence = prefill_cuda_submit_cadence(mlx_core::accelerator::caps().total_device_bytes);
        assert!(dec.prefill_should_submit_mlp_with_options(ple_layer - 1, false, false));
        assert!(!dec.prefill_should_submit_mlp_with_options(ple_layer - 1, false, true));
        assert!(dec.prefill_should_submit_mlp_with_options(cadence - 1, false, true));
        assert!(!dec.prefill_should_submit_mlp_with_options(47, false, false));
    }
}
