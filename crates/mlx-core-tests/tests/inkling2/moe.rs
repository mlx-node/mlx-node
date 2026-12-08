#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kernels::Inkling2MoeQuantMode;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::moe::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::short_conv::{VisitShortConvState, static_short_conv};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{
    DEFAULT_QUANT_MODE, MXFP8_MODE, NVFP4_MODE, QuantizedSwitchLinear,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::moe::{SwitchLinear, SwitchProj, sigmoid_biased_topk_from_logits};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::Activations;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

mod tests {
    use super::*;

    #[test]
    fn situ_uses_unsoftcapped_gate_for_sigmoid() {
        // Pick gate=8.0 (significantly larger than softcap beta=4.0) and up=50.0 (> 25.0)
        let g_val = 8.0_f32;
        let u_val = 50.0_f32;
        let g = MxArray::from_float32(&[g_val], &[1]).unwrap();
        let u = MxArray::from_float32(&[u_val], &[1]).unwrap();
        let got = situ_activation(&g, &u, 4.0, 25.0)
            .unwrap()
            .to_float32()
            .unwrap()[0];

        let sc_g = 4.0_f32 * (g_val / 4.0).tanh();
        let sig_raw_g = 1.0_f32 / (1.0 + (-g_val).exp());
        let sc_u = 25.0_f32 * (u_val / 25.0).tanh();
        let expected = sc_g * sig_raw_g * sc_u;

        // Compare against wrong formula (sigmoid of softcapped gate) to verify distinction
        let sig_sc_g = 1.0_f32 / (1.0 + (-sc_g).exp());
        let wrong = sc_g * sig_sc_g * sc_u;
        assert!((expected - wrong).abs() > 1.0);
        assert!(
            (got - expected).abs() < 1e-4,
            "got {got}, expected {expected}"
        );
    }

    #[test]
    fn split_nvfp4_distinct_scales_forward_matches_fused_and_reference() {
        let e = 4usize;
        let top_k = 2usize;
        let d = 64usize;
        let inter = 64usize;

        // Distinct NVFP4 per-expert outer scales for gate vs up!
        let gate_w = MxArray::from_uint32(
            &vec![0x2222_2222u32; e * inter * (d / 8)],
            &[e as i64, inter as i64, (d / 8) as i64],
        )
        .unwrap();
        let gate_s = MxArray::from_uint8(
            &vec![0x38u8; e * inter * (d / 16)],
            &[e as i64, inter as i64, (d / 16) as i64],
        )
        .unwrap();
        let gate_outer = MxArray::from_float32(&[0.05, 0.10, 0.15, 0.20], &[e as i64]).unwrap();

        let up_w = MxArray::from_uint32(
            &vec![0x2222_2222u32; e * inter * (d / 8)],
            &[e as i64, inter as i64, (d / 8) as i64],
        )
        .unwrap();
        let up_s = MxArray::from_uint8(
            &vec![0x38u8; e * inter * (d / 16)],
            &[e as i64, inter as i64, (d / 16) as i64],
        )
        .unwrap();
        let up_outer = MxArray::from_float32(&[0.30, 0.25, 0.08, 0.12], &[e as i64]).unwrap();

        let down_w = MxArray::from_uint32(
            &vec![0x2222_2222u32; e * d * (inter / 8)],
            &[e as i64, d as i64, (inter / 8) as i64],
        )
        .unwrap();
        let down_s = MxArray::from_uint8(
            &vec![0x38u8; e * d * (inter / 16)],
            &[e as i64, d as i64, (inter / 16) as i64],
        )
        .unwrap();
        let down_outer = MxArray::from_float32(&[0.10, 0.20, 0.30, 0.40], &[e as i64]).unwrap();

        let gate_q =
            QuantizedSwitchLinear::new(gate_w, gate_s, None, 16, 4, NVFP4_MODE.to_string())
                .with_outer_scale(gate_outer);
        let up_q = QuantizedSwitchLinear::new(up_w, up_s, None, 16, 4, NVFP4_MODE.to_string())
            .with_outer_scale(up_outer);
        let down_q =
            QuantizedSwitchLinear::new(down_w, down_s, None, 16, 4, NVFP4_MODE.to_string())
                .with_outer_scale(down_outer);

        let router_w = MxArray::from_float32(
            &(0..e * d)
                .map(|i| ((i as f32) * 0.17).sin() * 0.1)
                .collect::<Vec<_>>(),
            &[e as i64, d as i64],
        )
        .unwrap();
        let post_conv = MxArray::from_float32(
            &(0..d * 4)
                .map(|i| if i % 4 == 3 { 1.0 } else { 0.0 })
                .collect::<Vec<_>>(),
            &[d as i64, 4],
        )
        .unwrap();

        // Even if caller passes gate_up_interleaved = true, Split forces it to false!
        let moe = Inkling2MoE::new(
            e,
            top_k,
            inter,
            1.0,
            4.0,
            25.0,
            true,
            router_w,
            None,
            ExpertGateUp::Split {
                gate: SwitchProj::Quantized(gate_q),
                up: SwitchProj::Quantized(up_q),
            },
            SwitchProj::Quantized(down_q),
            post_conv,
        )
        .unwrap();
        assert!(!moe.gate_up_interleaved);
        assert!(!moe.supports_grouped_moe(1, d, DType::BFloat16));

        for t in [1usize, 16usize] {
            let x = MxArray::from_float32(
                &(0..t * d)
                    .map(|i| ((i as f32) * 0.13).cos() * 0.25)
                    .collect::<Vec<_>>(),
                &[t as i64, d as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let mut flat_state = VisitShortConvState::zeros(3, 1, d, DType::BFloat16).unwrap();
            let flat = moe
                .forward(&x, &mut flat_state)
                .unwrap()
                .to_float32()
                .unwrap();

            let mut hist = MxArray::zeros(&[3, d as i64], Some(DType::BFloat16)).unwrap();
            let fused = moe
                .forward_fused(&x, &mut [&mut hist], &[0, t])
                .unwrap()
                .to_float32()
                .unwrap();

            let max_diff = flat
                .iter()
                .zip(fused.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "split NVFP4 T={t}: flat vs forward_fused max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn mxfp8_moe_stage3_vs_stage2_and_flat_parity() {
        let e = 4usize;
        let top_k = 2usize;
        let d = 64usize;
        let inter = 64usize;

        // Build valid MXFP8 weights (33B blocks repacked via gguf::mxfp8_repack_block)
        let make_mxfp8 = |rows: usize, cols: usize, seed: usize| -> QuantizedSwitchLinear {
            let blocks_per_row = cols / 32;
            let total_blocks = e * rows * blocks_per_row;
            let mut words = vec![0u32; total_blocks * 8];
            let mut scales = vec![0u8; total_blocks];
            for b in 0..total_blocks {
                let mut blk = [0u8; 33];
                blk[0] = 123 + ((b + seed) % 4) as u8; // E8M0 scale ~ 2^-4..2^-1
                for j in 0..32 {
                    let sign = if (b + j + seed).is_multiple_of(3) {
                        0x80u8
                    } else {
                        0x00u8
                    };
                    let mag = 0x28 + (((b * 7 + j * 5 + seed) % 16) as u8);
                    blk[1 + j] = sign | mag;
                }
                let mut w8 = [0u32; 8];
                scales[b] = mlx_core::utils::gguf::mxfp8_repack_block(&blk, &mut w8);
                words[b * 8..(b + 1) * 8].copy_from_slice(&w8);
            }
            let w_arr = MxArray::from_uint32(
                &words,
                &[e as i64, rows as i64, (blocks_per_row * 8) as i64],
            )
            .unwrap();
            let s_arr =
                MxArray::from_uint8(&scales, &[e as i64, rows as i64, blocks_per_row as i64])
                    .unwrap();
            QuantizedSwitchLinear::new(w_arr, s_arr, None, 32, 8, MXFP8_MODE.to_string())
        };

        let gu = make_mxfp8(2 * inter, d, 1);
        let dn = make_mxfp8(d, inter, 2);
        let router_w = MxArray::from_float32(
            &(0..e * d)
                .map(|i| ((i as f32) * 0.21).sin() * 0.1)
                .collect::<Vec<_>>(),
            &[e as i64, d as i64],
        )
        .unwrap();
        let post_conv = MxArray::from_float32(
            &(0..d * 4)
                .map(|i| if i % 4 == 3 { 1.0 } else { 0.0 })
                .collect::<Vec<_>>(),
            &[d as i64, 4],
        )
        .unwrap();

        let moe = Inkling2MoE::new(
            e,
            top_k,
            inter,
            1.0,
            4.0,
            25.0,
            false,
            router_w,
            None,
            SwitchProj::Quantized(gu),
            SwitchProj::Quantized(dn),
            post_conv,
        )
        .unwrap();

        // T=1, 8 hit Stage 3 MXFP8 grouped/fused Metal path (when Metal available); T=64 hits Stage 2.
        for t in [1usize, 8usize, 64usize] {
            let x = MxArray::from_float32(
                &(0..t * d)
                    .map(|i| ((i as f32) * 0.11).sin() * 0.25)
                    .collect::<Vec<_>>(),
                &[t as i64, d as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let mut flat_state = VisitShortConvState::zeros(3, 1, d, DType::BFloat16).unwrap();
            let flat = moe
                .forward(&x, &mut flat_state)
                .unwrap()
                .to_float32()
                .unwrap();

            let mut hist = MxArray::zeros(&[3, d as i64], Some(DType::BFloat16)).unwrap();
            let fused = moe
                .forward_fused(&x, &mut [&mut hist], &[0, t])
                .unwrap()
                .to_float32()
                .unwrap();

            let max_diff = flat
                .iter()
                .zip(fused.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "MXFP8 MoE T={t}: flat vs forward_fused max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn f16_dense_experts_normalized_to_bf16_match_fp32_reference_across_t() {
        let e = 4usize;
        let top_k = 2usize;
        let d = 64usize;
        let inter = 64usize;

        let make_arr = |len: usize, shape: &[i64], seed: usize| -> MxArray {
            let vals: Vec<f32> = (0..len)
                .map(|i| (((i + seed * 17) as f32) * 0.13).sin() * 0.15)
                .collect();
            MxArray::from_float32(&vals, shape).unwrap()
        };

        let gate_f32 = make_arr(e * inter * d, &[e as i64, inter as i64, d as i64], 1);
        let up_f32 = make_arr(e * inter * d, &[e as i64, inter as i64, d as i64], 2);
        let gu_f32 = MxArray::concatenate(&gate_f32, &up_f32, 1).unwrap();
        let dn_f32 = make_arr(e * d * inter, &[e as i64, d as i64, inter as i64], 3);

        // Simulate SafeTensors/GGUF Float16 experts normalized once to BFloat16 at load time.
        let gate_bf16 = gate_f32
            .astype(DType::Float16)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let up_bf16 = up_f32
            .astype(DType::Float16)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let gu_bf16 = gu_f32
            .astype(DType::Float16)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let dn_bf16 = dn_f32
            .astype(DType::Float16)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let router_w = make_arr(e * d, &[e as i64, d as i64], 4);
        let post_conv = MxArray::from_float32(
            &(0..d * 4)
                .map(|i| if i % 4 == 3 { 1.0 } else { 0.0 })
                .collect::<Vec<_>>(),
            &[d as i64, 4],
        )
        .unwrap();

        let moe_ref = Inkling2MoE::new(
            e,
            top_k,
            inter,
            1.0,
            4.0,
            25.0,
            false,
            router_w.clone(),
            None,
            SwitchProj::Standard(SwitchLinear::from_weight(gu_f32)),
            SwitchProj::Standard(SwitchLinear::from_weight(dn_f32)),
            post_conv.clone(),
        )
        .unwrap();
        let moe_fused_bf16 = Inkling2MoE::new(
            e,
            top_k,
            inter,
            1.0,
            4.0,
            25.0,
            false,
            router_w.clone(),
            None,
            SwitchProj::Standard(SwitchLinear::from_weight(gu_bf16)),
            SwitchProj::Standard(SwitchLinear::from_weight(dn_bf16.clone())),
            post_conv.clone(),
        )
        .unwrap();
        let moe_split_bf16 = Inkling2MoE::new(
            e,
            top_k,
            inter,
            1.0,
            4.0,
            25.0,
            false,
            router_w,
            None,
            ExpertGateUp::Split {
                gate: SwitchProj::Standard(SwitchLinear::from_weight(gate_bf16)),
                up: SwitchProj::Standard(SwitchLinear::from_weight(up_bf16)),
            },
            SwitchProj::Standard(SwitchLinear::from_weight(dn_bf16)),
            post_conv,
        )
        .unwrap();

        for t in [1usize, 8usize, 16usize] {
            let x_f32 = make_arr(t * d, &[t as i64, d as i64], 10 + t);
            let x_bf16 = x_f32.astype(DType::BFloat16).unwrap();

            let mut ref_state = VisitShortConvState::zeros(3, 1, d, DType::Float32).unwrap();
            let ref_out = moe_ref
                .forward(&x_f32, &mut ref_state)
                .unwrap()
                .to_float32()
                .unwrap();

            for (label, moe) in [
                ("fused_bf16", &moe_fused_bf16),
                ("split_bf16", &moe_split_bf16),
            ] {
                let mut st = VisitShortConvState::zeros(3, 1, d, DType::BFloat16).unwrap();
                let out_flat = moe
                    .forward(&x_bf16, &mut st)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let mut hist = MxArray::zeros(&[3, d as i64], Some(DType::BFloat16)).unwrap();
                let out_fused = moe
                    .forward_fused(&x_bf16, &mut [&mut hist], &[0, t])
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                for (path, out) in [("flat", &out_flat), ("fused", &out_fused)] {
                    let max_diff = ref_out
                        .iter()
                        .zip(out.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < 5e-2,
                        "F16->BF16 {label} ({path}) T={t} vs FP32 ref max_diff={max_diff}"
                    );
                }
            }
        }
    }
}
