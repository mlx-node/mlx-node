use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::decoder::*;
use mlx_core::models::qwen4_exp::math;
use mlx_core::models::qwen4_exp::{gguf, weights};
use mlx_core::nn::Activations;

fn make_q8_sym_weight(seed: u64, n: usize, k: usize) -> weights::Weight {
    let mut s = seed;
    let mut next_u32 = || -> u32 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 32) as u32
    };
    let words: Vec<u32> = (0..(n * (k / 4))).map(|_| next_u32()).collect();
    let sc_f32: Vec<f32> = (0..(n * (k / 32)))
        .map(|_| 0.001 + ((next_u32() & 0xff) as f32) * (0.004 / 255.0))
        .collect();
    let values = MxArray::from_uint32(&words, &[n as i64, (k / 4) as i64]).unwrap();
    let scales = MxArray::from_float32(&sc_f32, &[n as i64, (k / 32) as i64])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let biases = scales
        .mul_scalar(-128.0)
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    weights::Weight {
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

fn make_bf16_weight(seed: u64, n: usize, k: usize) -> weights::Weight {
    let vals: Vec<f32> = (0..(n * k))
        .map(|idx| (((idx * 29 + seed as usize) % 73) as f32 - 36.0) * 0.008)
        .collect();
    let arr = MxArray::from_float32(&vals, &[n as i64, k as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    weights::Weight {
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
fn hyper_fused_hc_down_inject_and_tiled64_up_mix_parity() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available()
        || mlx_core::accelerator::cuda_ops_available()
    {
        return;
    }
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let orig_config = gguf::config(&store).unwrap();
    let mut config = orig_config.clone();
    // Compact 64-aligned hyper-connection geometry (`H=64, 4H=256, lowrank=64`).
    config.hidden_size = 64;
    config.hc_count = 4;
    config.hc_lowrank = 64;

    let rm_down = make_q8_sym_weight(0xD001, 64, 256);
    let rm_up = make_q8_sym_weight(0x0002, 256, 64);
    let w_inj = make_bf16_weight(0x1003, 4, 256);
    let norm_w = MxArray::from_float32(
        &(0..256)
            .map(|i| 0.9 + ((i % 17) as f32) * 0.01)
            .collect::<Vec<_>>(),
        &[256],
    )
    .unwrap();

    let down_dense = rm_down.dense().unwrap().astype(DType::Float32).unwrap();
    let up_dense = rm_up.dense().unwrap().astype(DType::Float32).unwrap();
    let inj_dense = w_inj.values.astype(DType::Float32).unwrap();

    for use_tiled64 in [true, false] {
        let store_run = weights::Store::open_fixture(&path, None).unwrap();
        let mut dec = Decoder::new(orig_config.clone(), store_run).unwrap();
        dec.config = std::sync::Arc::new(config.clone());
        let down_bank = if use_tiled64 {
            rm_down.clone().try_into_tiled64().unwrap()
        } else {
            rm_down.clone()
        };
        let up_bank = if use_tiled64 {
            rm_up.clone().try_into_tiled64().unwrap()
        } else {
            rm_up.clone()
        };
        dec.weights
            .install_test_bank("blk.0.hc_attn_down.weight", vec![64, 256], down_bank);
        dec.weights
            .install_test_bank("blk.0.hc_attn_up.weight", vec![256, 64], up_bank);
        dec.weights
            .install_test_bank("blk.0.hc_attn_inject.weight", vec![4, 256], w_inj.clone());

        for m in [1i64, 2, 3, 4, 17, 70] {
            let x_vals: Vec<f32> = (0..(m * 256) as usize)
                .map(|idx| (((idx * 23 + 7) % 89) as f32 - 44.0) * 0.03)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, m, 256])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            // Unfused F32 reference from identical dequantized weights.
            let n_ref = math::norm(&x, &norm_w, 64, config.rms_norm_eps, false).unwrap();
            let nf = n_ref.astype(DType::Float32).unwrap();
            let d_ref = Activations::silu(
                &nf.matmul(&down_dense.transpose(None).unwrap())
                    .unwrap()
                    .div_scalar(4.0)
                    .unwrap(),
            )
            .unwrap();
            let u_ref = d_ref.matmul(&up_dense.transpose(None).unwrap()).unwrap();
            let mix_ref = Activations::sigmoid(&u_ref)
                .unwrap()
                .mul(&nf)
                .unwrap()
                .reshape(&[1, m, 4, 64])
                .unwrap()
                .mean(Some(&[-2]), Some(false))
                .unwrap();
            let g_ref = Activations::sigmoid(
                &nf.matmul(&inj_dense.transpose(None).unwrap())
                    .unwrap()
                    .div_scalar(4.0)
                    .unwrap(),
            )
            .unwrap()
            .mul_scalar(2.0)
            .unwrap();

            for inject in [true, false] {
                let (got_mix, got_gate) = dec
                    .hyper_with_norm(
                        &x,
                        "layers.0.attn_hyper_connection",
                        "blk.0.hc_attn",
                        inject,
                        Some(&n_ref),
                    )
                    .unwrap();
                let mix_diff = max_abs_diff(&got_mix, &mix_ref);
                assert!(
                    mix_diff < 0.04,
                    "hyper_with_norm tiled64={use_tiled64} M={m} inject={inject} mix_diff={mix_diff}"
                );
                if inject {
                    let gate_diff = max_abs_diff(got_gate.as_ref().unwrap(), &g_ref);
                    assert!(
                        gate_diff < 0.03,
                        "hyper_with_norm tiled64={use_tiled64} M={m} gate_diff={gate_diff}"
                    );
                } else {
                    assert!(got_gate.is_none());
                }

                if m <= 16 {
                    let (got_mix_r, got_gate_r) = dec
                        .hyper_rows(
                            &x,
                            "layers.0.attn_hyper_connection",
                            "blk.0.hc_attn",
                            inject,
                            Some(&n_ref),
                        )
                        .unwrap();
                    let mix_diff_r = max_abs_diff(&got_mix_r, &mix_ref);
                    assert!(
                        mix_diff_r < 0.04,
                        "hyper_rows tiled64={use_tiled64} M={m} inject={inject} mix_diff={mix_diff_r}"
                    );
                    if inject {
                        let gate_diff_r = max_abs_diff(got_gate_r.as_ref().unwrap(), &g_ref);
                        assert!(
                            gate_diff_r < 0.03,
                            "hyper_rows tiled64={use_tiled64} M={m} gate_diff={gate_diff_r}"
                        );
                    }
                    if use_tiled64 && m == 2 {
                        let mut row_mixes = Vec::with_capacity(m as usize);
                        for r in 0..m {
                            let x_r = x.slice_axis(1, r, r + 1).unwrap();
                            let n_r = n_ref.slice_axis(1, r, r + 1).unwrap();
                            let (m_r, _) = dec
                                .hyper_with_norm(
                                    &x_r,
                                    "layers.0.attn_hyper_connection",
                                    "blk.0.hc_attn",
                                    inject,
                                    Some(&n_r),
                                )
                                .unwrap();
                            row_mixes.push(m_r);
                        }
                        let m1_mix =
                            MxArray::concatenate_many(row_mixes.iter().collect(), Some(1)).unwrap();
                        let exact_diff = max_abs_diff(&got_mix_r, &m1_mix);
                        assert_eq!(
                            exact_diff, 0.0,
                            "hyper_rows tiled64 M=2 inject={inject} must match M=1 bit-for-bit, got diff={exact_diff}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn hc_prefill_prologue_bit_exact_and_e2e_parity() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available()
        || mlx_core::accelerator::cuda_ops_available()
    {
        return;
    }
    let m = 70i64;
    let h = 128usize;
    let width = 4 * h;
    let eps = 1e-6f64;

    let x_vals: Vec<f32> = (0..(m as usize * width))
        .map(|idx| (((idx * 23 + 7) % 89) as f32 - 44.0) * 0.03)
        .collect();
    let br_vals: Vec<f32> = (0..(m as usize * h))
        .map(|idx| (((idx * 17 + 11) % 71) as f32 - 35.0) * 0.025)
        .collect();
    let pin_vals: Vec<f32> = (0..(m as usize * 4))
        .map(|idx| 0.5 + (((idx * 13 + 3) % 41) as f32 - 20.0) * 0.02)
        .collect();
    let norm_w_vals: Vec<f32> = (0..width)
        .map(|idx| 0.85 + ((idx % 19) as f32) * 0.015)
        .collect();
    let x = MxArray::from_float32(&x_vals, &[1, m, width as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let branch = MxArray::from_float32(&br_vals, &[1, m, h as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let prev_inj = MxArray::from_float32(&pin_vals, &[1, m, 4])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let norm_w = MxArray::from_float32(&norm_w_vals, &[width as i64]).unwrap();
    let w_inj = make_bf16_weight(0x1009, 4, width);

    // Direct kernel parity vs `inject_norm` + `tiled64_int8_quantize` + FP32 `hc_inject`.
    let (ref_stream, ref_norm) =
        mlx_core::kernels::qwen4::metal::inject_norm(&x, &branch, &prev_inj, &norm_w, eps)
            .unwrap()
            .expect("inject_norm must be admitted on Metal");
    let pro = math::rows::hc_prefill_prologue(
        &x,
        Some((&branch, &prev_inj)),
        &norm_w,
        Some(&w_inj.values),
        eps,
        0.25f32,
        true,
    )
    .unwrap()
    .expect("hc_prefill_prologue must be admitted on Metal");

    assert_eq!(
        max_abs_diff(pro.stream.as_ref().unwrap(), &ref_stream),
        0.0,
        "hc_prefill_prologue stream must match inject_norm bit-for-bit"
    );
    assert_eq!(
        max_abs_diff(&pro.normed, &ref_norm),
        0.0,
        "hc_prefill_prologue normed must match inject_norm bit-for-bit"
    );
    if let Some((ref_xq, ref_xsa)) =
        mlx_core::kernels::qwen4::metal::tiled64_int8_quantize(&ref_norm).unwrap()
    {
        let q = pro.quant.as_ref().expect("quant must be present");
        assert_eq!(
            q.xq.to_int8().unwrap(),
            ref_xq.to_int8().unwrap(),
            "hc_prefill_prologue xq must match tiled64_int8_quantize bit-for-bit"
        );
        assert_eq!(
            q.x_sa.to_float32_vec().unwrap(),
            ref_xsa.to_float32_vec().unwrap(),
            "hc_prefill_prologue x_sa must match tiled64_int8_quantize bit-for-bit"
        );
    }
    let inj_ref = Activations::sigmoid(
        &ref_norm
            .astype(DType::Float32)
            .unwrap()
            .matmul(
                &w_inj
                    .values
                    .astype(DType::Float32)
                    .unwrap()
                    .transpose(None)
                    .unwrap(),
            )
            .unwrap()
            .div_scalar(4.0)
            .unwrap(),
    )
    .unwrap()
    .mul_scalar(2.0)
    .unwrap();
    let inj_diff = max_abs_diff(pro.inject_out.as_ref().unwrap(), &inj_ref);
    assert!(
        inj_diff < 0.02,
        "hc_prefill_prologue inject_out diff={inj_diff}"
    );

    // Norm-only (`has_branch = false`) parity.
    let pro_nb =
        math::rows::hc_prefill_prologue(&x, None, &norm_w, Some(&w_inj.values), eps, 0.25f32, true)
            .unwrap()
            .expect("norm-only hc_prefill_prologue must be admitted on Metal");
    let ref_nb = math::norm(&x, &norm_w, h, eps, false).unwrap();
    assert_eq!(
        max_abs_diff(&pro_nb.normed, &ref_nb),
        0.0,
        "norm-only hc_prefill_prologue must match math::norm bit-for-bit"
    );

    // End-to-end `inject_for_mlp` -> `hyper_with_norm` consumption parity.
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let orig_config = gguf::config(&store).unwrap();
    let mut config = orig_config.clone();
    config.hidden_size = h;
    config.hc_count = 4;
    config.hc_lowrank = 64;

    let rm_down = make_q8_sym_weight(0xD101, 64, width);
    let rm_up = make_q8_sym_weight(0xD102, width, 64);
    let down_dense = rm_down.dense().unwrap().astype(DType::Float32).unwrap();
    let up_dense = rm_up.dense().unwrap().astype(DType::Float32).unwrap();
    let inj_dense = w_inj.values.astype(DType::Float32).unwrap();

    let mut dec = Decoder::new(orig_config, store).unwrap();
    dec.config = std::sync::Arc::new(config.clone());
    dec.weights.install_test_bank(
        "blk.0.hc_ffn_down.weight",
        vec![64, width],
        rm_down.try_into_tiled64().unwrap(),
    );
    dec.weights.install_test_bank(
        "blk.0.hc_ffn_up.weight",
        vec![width, 64],
        rm_up.try_into_tiled64().unwrap(),
    );
    dec.weights
        .install_test_bank("blk.0.hc_ffn_inject.weight", vec![4, width], w_inj);
    dec.weights.install_test_bank(
        "blk.0.hc_ffn_norm.weight",
        vec![width],
        weights::Weight {
            values: norm_w.reshape(&[1, width as i64]).unwrap(),
            dense_bf16: None,
            scales: None,
            biases: None,
            group: 0,
            bits: 0,
            mode: String::new(),
            q8_symmetric_128: false,
            qlinear: None,
        },
    );

    let (stream, carried_norm) = dec.inject_for_mlp(&x, &branch, &prev_inj, 0, true).unwrap();
    let carried_norm = carried_norm.expect("inject_for_mlp must carry normed");
    assert!(
        !Decoder::carried_hc_prologue_arrays(&carried_norm).is_empty(),
        "inject_for_mlp M={m} must attach carried HC prologue outputs"
    );
    let (got_mix, got_gate) = dec
        .hyper_with_norm(
            &stream,
            "layers.0.mlp_hyper_connection",
            "blk.0.hc_ffn",
            true,
            Some(&carried_norm),
        )
        .unwrap();
    assert!(
        Decoder::carried_hc_prologue_arrays(&carried_norm).is_empty(),
        "hyper_with_norm must consume carried HC prologue entry"
    );

    let nf = ref_norm.astype(DType::Float32).unwrap();
    let d_ref = Activations::silu(
        &nf.matmul(&down_dense.transpose(None).unwrap())
            .unwrap()
            .div_scalar(4.0)
            .unwrap(),
    )
    .unwrap();
    let u_ref = d_ref.matmul(&up_dense.transpose(None).unwrap()).unwrap();
    let mix_ref = Activations::sigmoid(&u_ref)
        .unwrap()
        .mul(&nf)
        .unwrap()
        .reshape(&[1, m, 4, h as i64])
        .unwrap()
        .mean(Some(&[-2]), Some(false))
        .unwrap();
    let g_ref = Activations::sigmoid(
        &nf.matmul(&inj_dense.transpose(None).unwrap())
            .unwrap()
            .div_scalar(4.0)
            .unwrap(),
    )
    .unwrap()
    .mul_scalar(2.0)
    .unwrap();

    let mix_diff = max_abs_diff(&got_mix, &mix_ref);
    let gate_diff = max_abs_diff(got_gate.as_ref().unwrap(), &g_ref);
    assert!(mix_diff < 0.04, "e2e prologue mix_diff={mix_diff}");
    assert!(gate_diff < 0.03, "e2e prologue gate_diff={gate_diff}");
}
