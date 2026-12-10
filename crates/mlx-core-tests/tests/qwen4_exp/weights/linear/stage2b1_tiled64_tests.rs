use crate::support::max_abs_diff;
use crate::support::q8_sym;
use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::kernels::qwen4::metal::QuantizedPrefillInput;
use mlx_core::models::qwen4_exp::weights::Store;
use mlx_core::models::qwen4_exp::weights::Weight;
use mlx_core::utils::gguf::GgufTensorType;
use std::sync::Arc;

#[test]
fn tiled64_repack_concat_slice_and_all_m_regimes_parity() {
    if !mlx_core::models::qwen4_exp::weights::residency::tiled64_enabled() {
        return;
    }
    let rm_a = q8_sym(0xA11C_0001, 128, 256, 0.002, 0.006);
    let rm_b = q8_sym(0x0B0B_0002, 64, 256, 0.002, 0.006);
    let rm_bytes = rm_a.bytes().unwrap();
    assert_eq!(rm_bytes, (128 * 256 * 36 / 32) as u64);

    let t64_a = rm_a.clone().try_into_tiled64().unwrap();
    let t64_b = rm_b.clone().try_into_tiled64().unwrap();
    assert!(t64_a.is_tiled64_q8());
    assert!(t64_a.biases.is_none());
    assert_eq!(t64_a.bytes().unwrap(), (128 * 256 * 34 / 32) as u64);
    assert!(t64_a.bytes().unwrap() < rm_bytes);

    // 1. Untiling dense() parity (within 1 BF16 ULP of affine dequantize,
    //    and 0-ULP exact across concatenate/slice round-trips).
    let t64_a_dense = t64_a.dense().unwrap();
    let t64_b_dense = t64_b.dense().unwrap();
    assert!(
        max_abs_diff(&t64_a_dense, &rm_a.dense().unwrap()) <= 0.01,
        "Tiled64 dense() must match affine dequantize within 1 BF16 ULP"
    );

    // 2. Paired-bank concatenate_rows + aligned & unaligned slice_rows.
    let joined_t64 =
        Weight::concatenate_rows(&[Arc::new(t64_a.clone()), Arc::new(t64_b.clone())]).unwrap();
    let joined_rm =
        Weight::concatenate_rows(&[Arc::new(rm_a.clone()), Arc::new(rm_b.clone())]).unwrap();
    assert!(joined_t64.is_tiled64_q8());
    assert_eq!(
        joined_t64.bytes().unwrap(),
        t64_a.bytes().unwrap() + t64_b.bytes().unwrap()
    );

    let slice_a = joined_t64.slice_rows(0, 128).unwrap();
    let slice_b = joined_t64.slice_rows(128, 64).unwrap();
    assert!(slice_a.is_tiled64_q8() && slice_b.is_tiled64_q8());
    assert_eq!(max_abs_diff(&slice_a.dense().unwrap(), &t64_a_dense), 0.0);
    assert_eq!(max_abs_diff(&slice_b.dense().unwrap(), &t64_b_dense), 0.0);

    let unaligned = joined_t64.slice_rows(7, 1).unwrap();
    let want_row7 = joined_t64.dense().unwrap().slice_axis(0, 7, 8).unwrap();
    assert_eq!(max_abs_diff(&unaligned.dense().unwrap(), &want_row7), 0.0);

    // 3. Unified linear dispatch across M = 1, 2, 4, 16, 65 (col, mat, prefill_int8).
    for m in [1i64, 2, 4, 16, 65] {
        let x_vals: Vec<f32> = (0..(m * 256) as usize)
            .map(|idx| (((idx * 37 + 11) % 97) as f32 - 48.0) * 0.015)
            .collect();
        let x = MxArray::from_float32(&x_vals, &[1, m, 256])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let got = joined_t64.linear(&x).unwrap();
        let want = joined_rm.linear(&x).unwrap();
        let diff = max_abs_diff(&got, &want);
        let tol = if m > 64 { 0.08 } else { 0.04 };
        assert!(
            diff <= tol,
            "Tiled64 linear M={m} max_abs_diff={diff} > {tol}"
        );

        if m == 65
            && let Some(q) = QuantizedPrefillInput::try_new(&x).unwrap()
        {
            let got_q = joined_t64
                .linear_int8_quantized(&q, None, 0)
                .unwrap()
                .unwrap();
            let diff_q = max_abs_diff(&got_q, &want);
            assert!(diff_q <= 0.08, "Tiled64 prefill_int8 M=65 diff={diff_q}");
        }
    }

    // 4. `tiled64_col_exact_rows` matches stacked M=1 bit-for-bit.
    let x5_vals: Vec<f32> = (0..(5 * 256))
        .map(|idx| (((idx * 19 + 5) % 83) as f32 - 41.0) * 0.02)
        .collect();
    let x5 = MxArray::from_float32(&x5_vals, &[1, 5, 256])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let exact = joined_t64.tiled64_col_exact_rows(&x5).unwrap();
    let singles: Vec<MxArray> = (0..5i64)
        .map(|r| {
            joined_t64
                .linear(&x5.slice_axis(1, r, r + 1).unwrap())
                .unwrap()
        })
        .collect();
    let stacked = MxArray::concatenate_many(singles.iter().collect(), Some(1)).unwrap();
    assert_eq!(
        max_abs_diff(&exact, &stacked),
        0.0,
        "tiled64_col_exact_rows must be 0-ULP"
    );

    // 5. Repack candidate exclusions: lm_head & shared experts stay row-major,
    //    real Qwen4 dense & PLE projections opt in.
    let q8_desc = |n: usize, k: usize| {
        mlx_core::models::qwen4_exp::weights::Tensor::gguf_descriptor(
            vec![n, k],
            GgufTensorType::Q8_0,
        )
    };
    assert_eq!(
        mlx_core::models::qwen4_exp::weights::residency::is_tiled64_repack_candidate(
            "blk.0.attn_q.weight",
            &q8_desc(2560, 2560),
        ),
        mlx_core::models::qwen4_exp::weights::residency::dense_tiled64_enabled()
    );
    assert_eq!(
        mlx_core::models::qwen4_exp::weights::residency::is_tiled64_repack_candidate(
            "blk.1.ple_key.weight",
            &q8_desc(10240, 2560),
        ),
        mlx_core::models::qwen4_exp::weights::residency::dense_tiled64_enabled()
    );
    assert!(
        !mlx_core::models::qwen4_exp::weights::residency::is_tiled64_repack_candidate(
            "output.weight",
            &q8_desc(248320, 2560),
        )
    );
    assert!(
        !mlx_core::models::qwen4_exp::weights::residency::is_tiled64_repack_candidate(
            "blk.0.ffn_gate_shexp.weight",
            &q8_desc(640, 2560),
        )
    );
    assert!(
        !mlx_core::models::qwen4_exp::weights::residency::is_tiled64_repack_candidate(
            "blk.0.ffn_up_shexp.weight",
            &q8_desc(640, 2560),
        )
    );
    assert!(
        !mlx_core::models::qwen4_exp::weights::residency::is_tiled64_repack_candidate(
            "blk.0.ffn_down_shexp.weight",
            &q8_desc(2560, 640),
        )
    );
    assert!(
        !mlx_core::models::qwen4_exp::weights::residency::is_tiled64_repack_candidate(
            "blk.0.ssm_beta_alpha.weight",
            &q8_desc(64, 2048),
        )
    );
    let q6k_desc = |n: usize, k: usize| {
        mlx_core::models::qwen4_exp::weights::Tensor::gguf_descriptor(
            vec![n, k],
            GgufTensorType::Q6K,
        )
    };
    assert_eq!(
        mlx_core::models::qwen4_exp::weights::residency::is_q6k_t64_repack_candidate(
            "output.weight",
            &q6k_desc(248320, 2048),
        ),
        mlx_core::models::qwen4_exp::weights::residency::tiled64_enabled()
    );
    assert!(
        !mlx_core::models::qwen4_exp::weights::residency::is_q6k_t64_repack_candidate(
            "blk.0.attn_q.weight",
            &q6k_desc(2048, 2048),
        )
    );
}

#[test]
fn q6k_t64_lm_head_argmax_and_slice_parity() {
    if !cfg!(target_os = "macos")
        || mlx_core::accelerator::cuda_ops_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    use mlx_core::models::quant_dispatch::kquant_tile_rows;
    use mlx_core::utils::gguf_kquant::{KQuantFormat, KQuantScales, repack_kquant};

    let make_q6k_t64_bank = |v: usize, k: usize, blocks: &[u8]| -> Weight {
        let repacked = repack_kquant(KQuantFormat::Q6K, blocks, v, k).unwrap();
        let w_rm =
            MxArray::from_uint32(&repacked.weight, &[v as i64, (k / 32 * 6) as i64]).unwrap();
        let s_rm = match repacked.scales {
            KQuantScales::Signed(vals) => {
                MxArray::from_int8(&vals, &[v as i64, (k / 16) as i64]).unwrap()
            }
            _ => panic!("expected signed i8 scales for Q6K"),
        };
        let b_rm = MxArray::from_float16(&repacked.biases, &[v as i64, (k / 256) as i64]).unwrap();
        Weight {
            values: kquant_tile_rows(&w_rm, 6).unwrap(),
            dense_bf16: None,
            scales: Some(kquant_tile_rows(&s_rm, 16).unwrap()),
            biases: Some(kquant_tile_rows(&b_rm, 1).unwrap()),
            group: 16,
            bits: 6,
            mode: "q6k@t64".into(),
            q8_symmetric_128: false,
            qlinear: None,
        }
        .with_cached_qlinear()
    };

    // Build deterministic Q6_K raw GGUF bytes (210 B per 256 values) with finite small f16 d.
    let build_q6k_blocks = |v: usize, k: usize, seed: u64| -> Vec<u8> {
        let n_sb = (v * k) / 256;
        let mut out = vec![0u8; n_sb * 210];
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        for sb in 0..n_sb {
            let dst = &mut out[sb * 210..(sb + 1) * 210];
            for byte in &mut dst[..208] {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                *byte = (st >> 24) as u8;
            }
            // Constrain int8 sub-scales (bytes 192..208) to [-8, 8] to keep dots well-conditioned.
            for byte in &mut dst[192..208] {
                let s = ((*byte as i32) % 17) - 8;
                *byte = (s as i8) as u8;
            }
            // Finite small positive float16 d in [1/128, 1/32] (~0x2400..0x2C00).
            let d_bits: u16 = 0x2400u16 + ((sb as u16 * 13) & 0x03FFu16);
            dst[208] = (d_bits & 0xFF) as u8;
            dst[209] = (d_bits >> 8) as u8;
        }
        out
    };

    // 1. Parity across M = 1, 3 (SIMD) and M = 8, 16 (NAX on Apple10+ / SIMD fallback)
    //    for both K = 256 (1 SB) and K = 512 (2 SBs), V = 256 (4 tiles), round_bf16 = true/false.
    for (v, k) in [(256usize, 256usize), (256usize, 512usize)] {
        let blocks = build_q6k_blocks(v, k, (v as u64) * 31 + k as u64);
        let bank = make_q6k_t64_bank(v, k, &blocks);
        assert!(
            bank.qlinear().is_some(),
            "Metal must cache qlinear for q6k@t64 bank"
        );

        // Verify aligned & unaligned slice_rows + dense() parity against row-major Q6K.
        let repacked = repack_kquant(KQuantFormat::Q6K, &blocks, v, k).unwrap();
        let s_rm = match repacked.scales {
            KQuantScales::Signed(vals) => {
                MxArray::from_int8(&vals, &[v as i64, (k / 16) as i64]).unwrap()
            }
            _ => unreachable!(),
        };
        let rm_bank = Weight {
            values: MxArray::from_uint32(&repacked.weight, &[v as i64, (k / 32 * 6) as i64])
                .unwrap(),
            dense_bf16: None,
            scales: Some(s_rm),
            biases: Some(
                MxArray::from_float16(&repacked.biases, &[v as i64, (k / 256) as i64]).unwrap(),
            ),
            group: 16,
            bits: 6,
            mode: "q6k".into(),
            q8_symmetric_128: false,
            qlinear: None,
        };
        let rm_dense = rm_bank.dense().unwrap();
        let row13 = bank.slice_rows(13, 1).unwrap().dense().unwrap();
        let want13 = rm_dense.slice_axis(0, 13, 14).unwrap();
        assert_eq!(
            &*row13.to_float32().unwrap(),
            &*want13.to_float32().unwrap(),
            "q6k@t64 unaligned slice_rows must match row-major dense bit-for-bit"
        );
        let aligned_tile = bank.slice_rows(64, 64).unwrap();
        assert_eq!(aligned_tile.mode, "q6k@t64");
        let tile_row = aligned_tile.slice_rows(5, 1).unwrap().dense().unwrap();
        let want69 = rm_dense.slice_axis(0, 69, 70).unwrap();
        assert_eq!(
            &*tile_row.to_float32().unwrap(),
            &*want69.to_float32().unwrap(),
            "q6k@t64 aligned tile slice must preserve rows"
        );

        let (w_u32, scales_i8, biases_f16) = (
            &bank.values,
            bank.scales.as_ref().unwrap(),
            bank.biases.as_ref().unwrap(),
        );

        for &m in &[1usize, 3, 8, 16] {
            let x_vals: Vec<f32> = (0..(m * k))
                .map(|idx| (((idx * 29 + m * 7) % 101) as f32 - 50.0) * 0.03)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, m as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let x_f32 = x.astype(DType::Float32).unwrap();
            let ref_logits_f32 = rm_bank
                .linear(&x_f32)
                .unwrap()
                .reshape(&[m as i64, v as i64])
                .unwrap();
            let ref_logits_bf16 = bank
                .linear(&x)
                .unwrap()
                .reshape(&[m as i64, v as i64])
                .unwrap();

            let ref_f32_vals = ref_logits_f32.to_float32().unwrap();
            let ref_bf16_vals = ref_logits_bf16
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();

            for round_bf16 in [false, true] {
                let got = mlx_core::models::qwen4_exp::decoder::lm_head_q6k_argmax(
                    &x, w_u32, scales_i8, biases_f16, round_bf16,
                )
                .unwrap()
                .expect("Metal q6k@t64 lm_head argmax must be available");
                let (want, ref_vals) = if round_bf16 {
                    (
                        ref_logits_bf16.argmax(-1, Some(false)).unwrap(),
                        &ref_bf16_vals,
                    )
                } else {
                    (
                        ref_logits_f32.argmax(-1, Some(false)).unwrap(),
                        &ref_f32_vals,
                    )
                };
                let got_ids = got.to_int32().unwrap();
                let want_ids = want.to_int32().unwrap();
                for r in 0..m {
                    let g = got_ids[r] as usize;
                    let w = want_ids[r] as usize;
                    if g != w {
                        let gap = (ref_vals[r * v + w] - ref_vals[r * v + g]).abs();
                        assert!(
                            gap <= 2e-3,
                            "q6k@t64 argmax mismatch: V={v} K={k} M={m} r={r} round_bf16={round_bf16} got={g} want={w} gap={gap}"
                        );
                    }
                }
            }
        }

        // Well-separated per-row targets: must match exact argmax IDs on BOTH SIMD and NAX!
        let rm_dense_f32 = rm_dense
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        for &m in &[1usize, 3, 8, 16] {
            let mut x_vals = vec![0.0f32; m * k];
            let mut expected_ids = Vec::with_capacity(m);
            for r in 0..m {
                let target = (r * 19 + 7) % v;
                expected_ids.push(target as i32);
                for j in 0..k {
                    x_vals[r * k + j] = rm_dense_f32[target * k + j];
                }
            }
            let x = MxArray::from_float32(&x_vals, &[1, m as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            for round_bf16 in [false, true] {
                let got = mlx_core::models::qwen4_exp::decoder::lm_head_q6k_argmax(
                    &x, w_u32, scales_i8, biases_f16, round_bf16,
                )
                .unwrap()
                .unwrap()
                .to_int32()
                .unwrap();
                assert_eq!(
                    &*got, &expected_ids,
                    "exact-target q6k@t64 argmax mismatch: V={v} K={k} M={m} round_bf16={round_bf16}"
                );
            }
        }
    }

    // 2. Lowest-index tie-breaking across same half-tile (row 3 vs 29),
    //    across SG 0 vs SG 1 (row 3 vs 42), and across tiles (row 3 vs 70).
    {
        let (v, k) = (128usize, 256usize);
        let mut blocks = vec![0u8; v * 210];
        // Make a single positive unit block (all codes = 63, all scales = +1, d = 1.0f16 = 0x3C00).
        let mut pos_block = [0u8; 210];
        pos_block[..128].fill(0xFF);
        pos_block[128..192].fill(0xFF);
        pos_block[192..208].fill(1u8);
        pos_block[208] = 0x00;
        pos_block[209] = 0x3C;
        for &row in &[3usize, 29, 42, 70] {
            blocks[row * 210..(row + 1) * 210].copy_from_slice(&pos_block);
        }
        let bank = make_q6k_t64_bank(v, k, &blocks);
        for &m in &[1usize, 8] {
            let x = MxArray::ones(&[1, m as i64, k as i64], Some(DType::BFloat16)).unwrap();
            for round_bf16 in [false, true] {
                let ids = mlx_core::models::qwen4_exp::decoder::lm_head_q6k_argmax(
                    &x,
                    &bank.values,
                    bank.scales.as_ref().unwrap(),
                    bank.biases.as_ref().unwrap(),
                    round_bf16,
                )
                .unwrap()
                .unwrap()
                .to_int32()
                .unwrap();
                assert_eq!(
                    &*ids,
                    &vec![3i32; m],
                    "tie-break must pick lowest index 3 (M={m}, round_bf16={round_bf16})"
                );
            }
        }
    }
}

#[test]
fn occupancy_c4_hc_down_and_col16_tiled64_parity() {
    if !cfg!(target_os = "macos")
        || mlx_core::accelerator::cuda_ops_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
        || !mlx_core::models::qwen4_exp::weights::residency::tiled64_enabled()
    {
        return;
    }
    let make_rm_q8 = |n: i64, k: i64, seed: u32| -> Weight {
        let w_vals: Vec<u32> = (0..(n * (k / 4)) as usize)
            .map(|idx| {
                let mut x = (idx as u32).wrapping_mul(0x9E37_79B1).wrapping_add(seed);
                x ^= x >> 16;
                x.wrapping_mul(0x045D_9F3B)
            })
            .collect();
        let s_vals: Vec<f32> = (0..(n * (k / 32)) as usize)
            .map(|idx| 0.005 + (((idx as u32).wrapping_add(seed) % 13) as f32) * 0.002)
            .collect();
        let w = MxArray::from_uint32(&w_vals, &[n, k / 4]).unwrap();
        let s = MxArray::from_float32(&s_vals, &[n, k / 32])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let b = s.mul_scalar(-128.0).unwrap();
        Weight {
            values: w,
            dense_bf16: None,
            scales: Some(s),
            biases: Some(b),
            group: 32,
            bits: 8,
            mode: "affine".into(),
            q8_symmetric_128: true,
            qlinear: None,
        }
    };

    // 1. `qwen4_hc_down_inject_tiled64_c4` (`N_down = 256` -> 256/8 + 4 = 36 < 40 -> 68 TGs,
    //    and `N_inj = 0` -> 64 TGs) across M = 1, 2, 3, 4, 5!
    let (n_down, k_hc, n_inj) = (256i64, 512i64, 4i64);
    let rm_down = make_rm_q8(n_down, k_hc, 77);
    let t64_down = rm_down.clone().try_into_tiled64().unwrap();
    let t64 = t64_down.tiled64_q8().unwrap().unwrap();
    let down_f32_t = rm_down
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .transpose(None)
        .unwrap();
    let inj_vals: Vec<f32> = (0..(n_inj * k_hc) as usize)
        .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.02)
        .collect();
    let w_inj = MxArray::from_float32(&inj_vals, &[n_inj, k_hc])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let inj_f32_t = w_inj
        .astype(DType::Float32)
        .unwrap()
        .transpose(None)
        .unwrap();

    for &m in &[1i64, 2, 3, 4, 5] {
        let x_vals: Vec<f32> = (0..(m * k_hc) as usize)
            .map(|i| (((i * 19 + 3) % 71) as f32 - 35.0) * 0.025)
            .collect();
        let x = MxArray::from_float32(&x_vals, &[1, m, k_hc])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let x_f32 = x.astype(DType::Float32).unwrap();

        // Reference: exact BF16-rounded `silu(bfloat(x @ W^T) * 0.25)` and `2 * sigmoid(bfloat(x @ W_inj^T) * 0.25)`,
        // plus direct comparison against `tiled64_q8_linear(..., TILED64_EP_SILU_DIV4)`.
        let ref_down_lin = x_f32
            .matmul(&down_f32_t)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .mul_scalar(0.25)
            .unwrap();
        let ref_down = mlx_core::nn::Activations::silu(&ref_down_lin).unwrap();
        let ref_t64_down = mlx_core::kernels::qwen4::metal::tiled64_q8_linear(
            &x,
            t64.plane0,
            t64.meta,
            None,
            mlx_core::kernels::qwen4::metal::TILED64_EP_SILU_DIV4,
        )
        .unwrap()
        .unwrap();
        let ref_inj_lin = x_f32
            .matmul(&inj_f32_t)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .mul_scalar(0.25)
            .unwrap();
        let ref_inj = mlx_core::nn::Activations::sigmoid(&ref_inj_lin)
            .unwrap()
            .mul_scalar(2.0)
            .unwrap();

        // With inject (`N_inj = 4`, 68 TGs)
        let (got_down, got_inj) = mlx_core::kernels::qwen4::metal::hc_down_inject_fused(
            &x,
            t64.plane0,
            t64.meta,
            None,
            true,
            Some(&w_inj),
            0.25,
        )
        .unwrap()
        .expect("tiled64 c4 hc_down_inject_fused must dispatch");
        assert!(
            max_abs_diff(&got_down, &ref_down) <= 0.0625,
            "c4 hc_down mismatch vs ref at M={m}: {}",
            max_abs_diff(&got_down, &ref_down)
        );
        assert!(
            max_abs_diff(&got_down, &ref_t64_down) <= 0.0625,
            "c4 hc_down mismatch vs tiled64_q8_linear at M={m}: {}",
            max_abs_diff(&got_down, &ref_t64_down)
        );
        assert!(
            max_abs_diff(&got_inj.unwrap(), &ref_inj) <= 0.03,
            "c4 hc_inject mismatch at M={m}"
        );

        // Without inject (`N_inj = 0`, 64 TGs)
        let (got_down_only, got_none) = mlx_core::kernels::qwen4::metal::hc_down_inject_fused(
            &x, t64.plane0, t64.meta, None, true, None, 0.25,
        )
        .unwrap()
        .expect("tiled64 c4 hc_down-only must dispatch");
        assert!(got_none.is_none());
        assert_eq!(
            max_abs_diff(&got_down, &got_down_only),
            0.0,
            "c4 hc_down must be identical with/without inject"
        );
    }

    // 2. `col_m1_16_*` (`N = 2048, K = 256`, splits == 1 -> 128 TGs) vs `col_m2_*` (32 cols/TG)
    //    must be 0-ULP bit-exact identical on row 0 across all epilogues!
    let (n16, k16) = (2048i64, 256i64);
    let t64_w = make_rm_q8(n16, k16, 123).try_into_tiled64().unwrap();
    let t64_p = t64_w.tiled64_q8().unwrap().unwrap();
    let x2_vals: Vec<f32> = (0..(2 * k16) as usize)
        .map(|i| (((i * 23 + 11) % 89) as f32 - 44.0) * 0.02)
        .collect();
    let x2 = MxArray::from_float32(&x2_vals, &[1, 2, k16])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let x1 = x2.slice_axis(1, 0, 1).unwrap();
    let aux2_vals: Vec<f32> = (0..(2 * n16) as usize)
        .map(|i| (((i * 17 + 5) % 61) as f32 - 30.0) * 0.03)
        .collect();
    let aux2 = MxArray::from_float32(&aux2_vals, &[1, 2, n16])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let aux1 = aux2.slice_axis(1, 0, 1).unwrap();

    for (ep, use_aux) in [
        (mlx_core::kernels::qwen4::metal::TILED64_EP_NONE, false),
        (mlx_core::kernels::qwen4::metal::TILED64_EP_SILU_DIV4, false),
        (mlx_core::kernels::qwen4::metal::TILED64_EP_SWIGLU, true),
        (mlx_core::kernels::qwen4::metal::TILED64_EP_HCMIX, true),
    ] {
        let y1 = mlx_core::kernels::qwen4::metal::tiled64_q8_linear(
            &x1,
            t64_p.plane0,
            t64_p.meta,
            use_aux.then_some(&aux1),
            ep,
        )
        .unwrap()
        .unwrap();
        let y2 = mlx_core::kernels::qwen4::metal::tiled64_q8_linear(
            &x2,
            t64_p.plane0,
            t64_p.meta,
            use_aux.then_some(&aux2),
            ep,
        )
        .unwrap()
        .unwrap();
        let y2_row0 = y2.slice_axis(1, 0, 1).unwrap();
        assert_eq!(
            max_abs_diff(&y1, &y2_row0),
            0.0,
            "col_m1_16 ep={ep} must be 0-ULP bit-exact with col_m2"
        );
    }
}

#[test]
fn ssm_beta_alpha_bf16_paired_qkv_indexer_and_draft_rope_parity() {
    if !cfg!(target_os = "macos")
        || mlx_core::accelerator::cuda_ops_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    use mlx_core::utils::gguf::GgufTensorType;

    // 1. `ssm_beta_alpha` BF16 `small_dense_bf16(..., out_f32=true)`: beta first, alpha second.
    let (hv, k_ba) = (32i64, 256i64);
    let w_ba = MxArray::from_float32(
        &(0..(2 * hv * k_ba) as usize)
            .map(|i| (((i * 11 + 3) % 73) as f32 - 36.0) * 0.02)
            .collect::<Vec<_>>(),
        &[2 * hv, k_ba],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let w_b_ref = w_ba
        .slice_axis(0, 0, hv)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .transpose(None)
        .unwrap();
    let w_a_ref = w_ba
        .slice_axis(0, hv, 2 * hv)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .transpose(None)
        .unwrap();
    for &rows in &[1i64, 4, 16] {
        let x = MxArray::from_float32(
            &(0..(rows * k_ba) as usize)
                .map(|i| (((i * 19 + 7) % 67) as f32 - 33.0) * 0.03)
                .collect::<Vec<_>>(),
            &[1, rows, k_ba],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let ba = mlx_core::kernels::qwen4::metal::small_dense_bf16(&x, &w_ba, true)
            .unwrap()
            .expect("small_dense_bf16 out_f32=true must dispatch");
        assert_eq!(ba.dtype().unwrap(), DType::Float32);
        let got_b = ba.slice_axis(2, 0, hv).unwrap();
        let got_a = ba.slice_axis(2, hv, 2 * hv).unwrap();
        let x_f32 = x.astype(DType::Float32).unwrap();
        let want_b = x_f32.matmul(&w_b_ref).unwrap();
        let want_a = x_f32.matmul(&w_a_ref).unwrap();
        assert!(
            max_abs_diff(&got_b, &want_b) <= 1e-3,
            "beta slice mismatch rows={rows}"
        );
        assert!(
            max_abs_diff(&got_a, &want_a) <= 1e-3,
            "alpha slice mismatch rows={rows}"
        );
    }

    // 2. Paired 3-way Tiled64 `attn_qkv` + paired BF16 `indexer.{q,k}_proj` + generalized `wide_shared`.
    let mut store = Store::open_metadata(&mlx_core_tests::fixture("qwen4-exp"), None).unwrap();
    let make_t64 = |n: i64, k: i64, seed: u32| -> Arc<Weight> {
        let w_vals: Vec<u32> = (0..(n * (k / 4)) as usize)
            .map(|idx| (idx as u32).wrapping_mul(0x9E37_79B1).wrapping_add(seed))
            .collect();
        let s_vals: Vec<f32> = (0..(n * (k / 32)) as usize)
            .map(|idx| 0.004 + (((idx as u32).wrapping_add(seed) % 11) as f32) * 0.002)
            .collect();
        let s = MxArray::from_float32(&s_vals, &[n, k / 32])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let b = s.mul_scalar(-128.0).unwrap();
        Arc::new(
            Weight {
                values: MxArray::from_uint32(&w_vals, &[n, k / 4]).unwrap(),
                dense_bf16: None,
                scales: Some(s),
                biases: Some(b),
                group: 32,
                bits: 8,
                mode: "affine".into(),
                q8_symmetric_128: true,
                qlinear: None,
            }
            .try_into_tiled64()
            .unwrap(),
        )
    };
    let k_dim = 256i64;
    let q_bank = make_t64(256, k_dim, 11);
    let k_bank = make_t64(64, k_dim, 29);
    let v_bank = make_t64(64, k_dim, 47);
    for (name, n, bank) in [
        ("blk.0.attn_q.weight", 256usize, &q_bank),
        ("blk.0.attn_k.weight", 64usize, &k_bank),
        ("blk.0.attn_v.weight", 64usize, &v_bank),
    ] {
        store.tensors.insert(
            name.into(),
            mlx_core::models::qwen4_exp::weights::Tensor::gguf_descriptor(
                vec![n, k_dim as usize],
                GgufTensorType::Q8_0,
            ),
        );
        store.banks.insert(name.into(), bank.clone());
    }
    for &rows in &[1i64, 2, 3, 8] {
        let x = MxArray::from_float32(
            &(0..(rows * k_dim) as usize)
                .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.02)
                .collect::<Vec<_>>(),
            &[1, rows, k_dim],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let (gq, gk, gv) = store
            .linear_triple_rows(
                &x,
                "blk.0.attn_q.weight",
                "blk.0.attn_k.weight",
                "blk.0.attn_v.weight",
            )
            .unwrap();
        let (wq, wk, wv) = if rows <= 2 {
            (
                q_bank.tiled64_col_exact_rows(&x).unwrap(),
                k_bank.tiled64_col_exact_rows(&x).unwrap(),
                v_bank.tiled64_col_exact_rows(&x).unwrap(),
            )
        } else {
            (
                q_bank.linear(&x).unwrap(),
                k_bank.linear(&x).unwrap(),
                v_bank.linear(&x).unwrap(),
            )
        };
        let tol = if rows <= 2 { 0.0 } else { 0.05 };
        assert!(
            max_abs_diff(&gq, &wq) <= tol,
            "triple Q mismatch rows={rows}"
        );
        assert!(
            max_abs_diff(&gk, &wk) <= tol,
            "triple K mismatch rows={rows}"
        );
        assert!(
            max_abs_diff(&gv, &wv) <= tol,
            "triple V mismatch rows={rows}"
        );
    }
    assert!(
        store.paired_banks.contains_key(&(
            "blk.0.attn_q.weight".to_owned(),
            "blk.0.attn_k.weight+blk.0.attn_v.weight".to_owned(),
        )),
        "3-way Tiled64 QKV bank must be cached in paired_banks"
    );

    // Paired dense BF16 `indexer.q_proj` + `indexer.k_proj`
    let make_bf16 = |n: i64, k: i64, seed: usize| -> Arc<Weight> {
        let vals = MxArray::from_float32(
            &(0..(n * k) as usize)
                .map(|i| (((i * 13 + seed) % 79) as f32 - 39.0) * 0.02)
                .collect::<Vec<_>>(),
            &[n, k],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        Arc::new(Weight {
            values: vals,
            dense_bf16: None,
            scales: None,
            biases: None,
            group: 0,
            bits: 0,
            mode: String::new(),
            q8_symmetric_128: false,
            qlinear: None,
        })
    };
    let iq_bank = make_bf16(512, k_dim, 5);
    let ik_bank = make_bf16(128, k_dim, 37);
    for (name, n, bank) in [
        ("blk.0.indexer.q_proj.weight", 512usize, &iq_bank),
        ("blk.0.indexer.k_proj.weight", 128usize, &ik_bank),
    ] {
        store.tensors.insert(
            name.into(),
            mlx_core::models::qwen4_exp::weights::Tensor::gguf_descriptor(
                vec![n, k_dim as usize],
                GgufTensorType::BF16,
            ),
        );
        store.banks.insert(name.into(), bank.clone());
    }
    for &rows in &[1i64, 4, 16] {
        let x = MxArray::from_float32(
            &(0..(rows * k_dim) as usize)
                .map(|i| (((i * 23 + 1) % 83) as f32 - 41.0) * 0.025)
                .collect::<Vec<_>>(),
            &[1, rows, k_dim],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let (giq, gik) = store
            .linear_pair_rows(
                &x,
                "blk.0.indexer.q_proj.weight",
                "blk.0.indexer.k_proj.weight",
            )
            .unwrap();
        let wiq = iq_bank.linear(&x).unwrap();
        let wik = ik_bank.linear(&x).unwrap();
        assert!(
            max_abs_diff(&giq, &wiq) <= 0.02,
            "indexer Q mismatch rows={rows}"
        );
        assert!(
            max_abs_diff(&gik, &wik) <= 0.02,
            "indexer K mismatch rows={rows}"
        );
    }
    assert!(
        store.paired_banks.contains_key(&(
            "blk.0.indexer.q_proj.weight".to_owned(),
            "blk.0.indexer.k_proj.weight".to_owned(),
        )),
        "paired indexer Q+K BF16 bank must be cached"
    );

    // Generalized `wide_shared` (`H = 2048, I = 512`, `rows = 512`)
    {
        let (n_sh, k_sh) = (512i64, 2048i64);
        let make_affine_q8 = |seed: u32| -> Arc<Weight> {
            let s = MxArray::from_float32(
                &(0..(n_sh * k_sh / 32) as usize)
                    .map(|i| (((i as u32 + seed) % 19) as f32 + 1.0) / 4096.0)
                    .collect::<Vec<_>>(),
                &[n_sh, k_sh / 32],
            )
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
            Arc::new(Weight {
                values: MxArray::from_uint32(
                    &(0..(n_sh * k_sh / 4) as usize)
                        .map(|i| (i as u32).wrapping_mul(2654435761).wrapping_add(seed))
                        .collect::<Vec<_>>(),
                    &[n_sh, k_sh / 4],
                )
                .unwrap(),
                dense_bf16: None,
                biases: Some(s.mul_scalar(-128.0).unwrap()),
                scales: Some(s),
                group: 32,
                bits: 8,
                mode: "affine".into(),
                q8_symmetric_128: true,
                qlinear: None,
            })
        };
        let g_sh = make_affine_q8(17);
        let u_sh = make_affine_q8(91);
        for (name, bank) in [
            ("blk.0.ffn_gate_shexp.weight", &g_sh),
            ("blk.0.ffn_up_shexp.weight", &u_sh),
        ] {
            store.tensors.insert(
                name.into(),
                mlx_core::models::qwen4_exp::weights::Tensor::gguf_descriptor(
                    vec![n_sh as usize, k_sh as usize],
                    GgufTensorType::Q8_0,
                ),
            );
            store.banks.insert(name.into(), bank.clone());
        }
        let x512 = MxArray::from_float32(
            &(0..(512 * k_sh) as usize)
                .map(|i| (((i * 17) % 251) as f32 - 125.0) / 128.0)
                .collect::<Vec<_>>(),
            &[1, 512, k_sh],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let (got_g, got_u) = store
            .linear_pair(
                &x512,
                "blk.0.ffn_gate_shexp.weight",
                "blk.0.ffn_up_shexp.weight",
            )
            .unwrap();
        let want_g = g_sh.linear(&x512).unwrap();
        let want_u = u_sh.linear(&x512).unwrap();
        assert_eq!(
            max_abs_diff(&got_g, &want_g),
            0.0,
            "wide_shared 2048/512 gate mismatch"
        );
        assert_eq!(
            max_abs_diff(&got_u, &want_u),
            0.0,
            "wide_shared 2048/512 up mismatch"
        );
        if mlx_core::models::qwen4_exp::tf32_enabled()
            && unsafe { mlx_sys::mlx_metal_is_nax_available() }
        {
            assert!(
                store.paired_banks.contains_key(&(
                    "blk.0.ffn_gate_shexp.weight".to_owned(),
                    "blk.0.ffn_up_shexp.weight".to_owned(),
                )),
                "generalized wide_shared must pair H=2048, I=512 on NAX"
            );
        }
    }

    // 3. Vectorized `extend_draft_history` RoPE parity against per-block `math::rope` loop.
    let (num_blocks, id, dims, theta) = (12usize, 128i64, 64usize, 1_000_000.0f64);
    let (position, tail, ratio) = (50usize, 2usize, 4usize);
    let means = MxArray::from_float32(
        &(0..(num_blocks as i64 * id) as usize)
            .map(|i| (((i * 31 + 7) % 113) as f32 - 56.0) * 0.02)
            .collect::<Vec<_>>(),
        &[num_blocks as i64, id],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let ref_keys: Vec<MxArray> = (0..num_blocks)
        .map(|block| {
            mlx_core::models::qwen4_exp::math::rope(
                &means.slice_axis(0, block as i64, block as i64 + 1).unwrap(),
                position - tail + block * ratio,
                dims,
                theta,
                None,
            )
            .unwrap()
        })
        .collect();
    let ref_cat = MxArray::concatenate_many(ref_keys.iter().collect(), Some(0)).unwrap();
    let mut rotary = mlx_core::models::qwen4_exp::math::RotaryWindowCache::default();
    let positions: Vec<[i64; 3]> = (0..num_blocks)
        .map(|block| [(position - tail + block * ratio) as i64; 3])
        .collect();
    let vec_keys = rotary
        .apply(
            &means.reshape(&[1, 1, num_blocks as i64, id]).unwrap(),
            positions,
            dims,
            theta,
            [0; 3],
            true,
            None,
        )
        .unwrap()
        .reshape(&[num_blocks as i64, id])
        .unwrap();
    assert_eq!(
        max_abs_diff(&vec_keys, &ref_cat),
        0.0,
        "vectorized draft history RoPE must be 0-ULP bit-exact with per-block loop"
    );
}

#[test]
fn linear_ple_window_bf16_small_dense_zero_ulp_parity() {
    if !cfg!(target_os = "macos")
        || mlx_core::accelerator::cuda_ops_available()
        || mlx_core::accelerator::active_backend() != mlx_core::accelerator::ActiveBackend::MetalGpu
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    use mlx_core::utils::gguf::GgufTensorType;

    let mut store = Store::open_metadata(&mlx_core_tests::fixture("qwen4-exp"), None).unwrap();

    for (name, out_dim, in_dim) in [
        ("blk.1.ple_key.weight", 512usize, 128usize),
        ("blk.1.ple_value.weight", 2048usize, 256usize),
    ] {
        let w_vals: Vec<f32> = (0..(out_dim * in_dim))
            .map(|i| (((i * 17 + 11) % 97) as f32 - 48.0) * 0.015)
            .collect();
        let w_arr = MxArray::from_float32(&w_vals, &[out_dim as i64, in_dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let bank = Arc::new(Weight {
            values: w_arr,
            dense_bf16: None,
            scales: None,
            biases: None,
            group: 0,
            bits: 0,
            mode: String::new(),
            q8_symmetric_128: false,
            qlinear: None,
        });
        store.tensors.insert(
            name.into(),
            mlx_core::models::qwen4_exp::weights::Tensor::gguf_descriptor(
                vec![out_dim, in_dim],
                GgufTensorType::BF16,
            ),
        );
        store.banks.insert(name.into(), bank.clone());

        for &(count, expected_dispatches) in &[
            (1i64, 0u64),
            (4, 1),
            (8, 1),
            (16, 1),
            (17, 1),
            (32, 1),
            (33, 2),
        ] {
            let x_vals: Vec<f32> = (0..(count as usize * in_dim))
                .map(|i| (((i * 29 + 5) % 83) as f32 - 41.0) * 0.02)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, count, in_dim as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            store.vector_windows.clear();
            let got = store.linear_ple_window(name, &x).unwrap();
            assert_eq!(
                store.vector_windows,
                vec![(count, expected_dispatches)],
                "{name} count={count}: unexpected Metal BF16 small_dense_bf16 dispatch count"
            );

            // Reference: serial M=1 `Weight::linear` per row.
            let ref_parts: Vec<MxArray> = (0..count)
                .map(|r| {
                    let row = x.slice_axis(1, r, r + 1).unwrap();
                    bank.linear(&row).unwrap()
                })
                .collect();
            let want = if ref_parts.len() == 1 {
                ref_parts.into_iter().next().unwrap()
            } else {
                MxArray::concatenate_many(ref_parts.iter().collect(), Some(1)).unwrap()
            };

            assert_eq!(got.dtype().unwrap(), DType::BFloat16);
            assert_eq!(got.shape().unwrap().as_ref(), &[1, count, out_dim as i64]);
            assert_eq!(
                got.to_uint16_native().unwrap(),
                want.to_uint16_native().unwrap(),
                "{name} count={count}: linear_ple_window BF16 must be 0-ULP bit-exact with M=1 w.linear"
            );
        }
    }
}

/// Regression test for `Store::linear_rows` / `Store::linear_pair_rows` at
/// `count >= 5` (5-8 lanes decode and 17-32 multi-lane verify):
/// - Non-64-aligned BF16 dense weights (`K = 32`, like `moe_shape_fixture`'s
///   `ssm_out.weight`) must stay on the row-exact `M = 1` fallback instead of
///   taking MLX `matmul` (`steel_matmul` on M1/M2 or `gemv_wide` on M3+), which
///   differs by 1 ULP from `M = 1` `gemv`.
/// - 64-aligned BF16 dense weights (`K = 64`) must stay batched via
///   `small_dense_bf16` through `count = 32` (`single_row_projections == 0`)
///   while matching `M = 1` bit-for-bit.
#[test]
fn linear_rows_bf16_dense_zero_ulp_parity_above_four_rows() {
    if mlx_core::accelerator::cuda_ops_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    use mlx_core::utils::gguf::GgufTensorType;

    let mut store = Store::open_metadata(&mlx_core_tests::fixture("qwen4-exp"), None).unwrap();

    for (tag, out_dim, in_dim, expect_batched) in [
        ("narrow_k32", 256usize, 32usize, false),
        ("aligned_k64", 128usize, 64usize, true),
    ] {
        let make_bank = |seed: usize| -> Arc<Weight> {
            let vals: Vec<f32> = (0..(out_dim * in_dim))
                .map(|i| (((i * 31 + seed * 13 + 7) % 101) as f32 - 50.0) * 0.017)
                .collect();
            let w_arr = MxArray::from_float32(&vals, &[out_dim as i64, in_dim as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            Arc::new(Weight {
                values: w_arr,
                dense_bf16: None,
                scales: None,
                biases: None,
                group: 0,
                bits: 0,
                mode: String::new(),
                q8_symmetric_128: false,
                qlinear: None,
            })
        };
        let a_name = format!("blk.0.{tag}_a.weight");
        let b_name = format!("blk.0.{tag}_b.weight");
        let bank_a = make_bank(1);
        let bank_b = make_bank(2);
        for (name, bank) in [(&a_name, &bank_a), (&b_name, &bank_b)] {
            store.tensors.insert(
                name.clone(),
                mlx_core::models::qwen4_exp::weights::Tensor::gguf_descriptor(
                    vec![out_dim, in_dim],
                    GgufTensorType::BF16,
                ),
            );
            store.banks.insert(name.clone(), bank.clone());
        }
        // Pre-populate a paired bank (as M=1 singleton decode does) to exercise
        // `linear_pair_rows`'s paired-bank branch too.
        let x1 = MxArray::from_float32(
            &(0..in_dim)
                .map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) * 0.021)
                .collect::<Vec<_>>(),
            &[1, 1, in_dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let _ = store.linear_pair(&x1, &a_name, &b_name).unwrap();
        assert!(
            store
                .paired_banks
                .contains_key(&(a_name.clone(), b_name.clone())),
            "{tag}: paired bank should be cached"
        );

        for &count in &[5i64, 8, 17, 32] {
            let x_vals: Vec<f32> = (0..(count as usize * in_dim))
                .map(|i| (((i * 29 + 11) % 89) as f32 - 44.0) * 0.023)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, count, in_dim as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let ref_for = |bank: &Weight| -> MxArray {
                let parts: Vec<MxArray> = (0..count)
                    .map(|r| bank.linear(&x.slice_axis(1, r, r + 1).unwrap()).unwrap())
                    .collect();
                MxArray::concatenate_many(parts.iter().collect(), Some(1)).unwrap()
            };
            let want_a = ref_for(&bank_a);
            let want_b = ref_for(&bank_b);

            store.single_row_projections = 0;
            let got_a = store.linear_rows(&a_name, &x).unwrap();
            if expect_batched {
                assert_eq!(
                    store.single_row_projections, 0,
                    "{tag} count={count}: K%64==0 BF16 linear_rows must use batched small_dense_bf16"
                );
            } else {
                assert_eq!(
                    store.single_row_projections, count as u64,
                    "{tag} count={count}: non-64-aligned BF16 linear_rows must stay row-exact"
                );
            }
            assert_eq!(
                got_a.to_uint16_native().unwrap(),
                want_a.to_uint16_native().unwrap(),
                "{tag} count={count}: linear_rows must match M=1 bit-for-bit"
            );

            let (pair_a, pair_b) = store.linear_pair_rows(&x, &a_name, &b_name).unwrap();
            assert_eq!(
                pair_a.to_uint16_native().unwrap(),
                want_a.to_uint16_native().unwrap(),
                "{tag} count={count}: linear_pair_rows(a) must match M=1 bit-for-bit"
            );
            assert_eq!(
                pair_b.to_uint16_native().unwrap(),
                want_b.to_uint16_native().unwrap(),
                "{tag} count={count}: linear_pair_rows(b) must match M=1 bit-for-bit"
            );
        }
    }
}
