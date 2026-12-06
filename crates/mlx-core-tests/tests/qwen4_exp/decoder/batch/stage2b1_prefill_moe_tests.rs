use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::decoder::batch::*;
use mlx_core::models::qwen4_exp::decoder::*;
use mlx_core::models::qwen4_exp::weights::Weight;
use mlx_core::models::qwen4_exp::{gguf, weights};
use std::sync::Arc;

fn make_affine_q8_weight(seed: u64, rows: usize, k: usize) -> Weight {
    let mut s = seed;
    let mut next_u32 = || -> u32 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 32) as u32
    };
    let words: Vec<u32> = (0..(rows * (k / 4))).map(|_| next_u32()).collect();
    let sc_f32: Vec<f32> = (0..(rows * (k / 32)))
        .map(|_| 0.001 + ((next_u32() & 0xff) as f32) * (0.003 / 255.0))
        .collect();
    let values = MxArray::from_uint32(&words, &[rows as i64, (k / 4) as i64]).unwrap();
    let scales = MxArray::from_float32(&sc_f32, &[rows as i64, (k / 32) as i64])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let biases = scales
        .mul_scalar(-128.0)
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    Weight {
        values,
        dense_bf16: None,
        scales: Some(scales),
        biases: Some(biases),
        group: 32,
        bits: 8,
        mode: "affine".into(),
        q8_symmetric_128: true,
        qlinear: None,
    }
}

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

fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
    let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
    let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
    assert_eq!(af.len(), bf.len());
    af.iter()
        .zip(bf.iter())
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
            (x - y).abs()
        })
        .fold(0.0f32, f32::max)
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
    let r_gate = make_affine_q8_weight(0xE001, E * D_FF, H);
    let r_up = make_affine_q8_weight(0xE002, E * D_FF, H);
    let r_down = make_affine_q8_weight(0xE003, E * H, D_FF);
    let s_gate = make_affine_q8_weight(0x5001, D_FF, H);
    let s_up = make_affine_q8_weight(0x5002, D_FF, H);
    let s_down = make_affine_q8_weight(0x5003, H, D_FF);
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
