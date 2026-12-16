pub(crate) use mlx_core::models::qwen3_5::switch_glu::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::MxArray;

mod tests {
    use super::*;
    use mlx_core::array::DType;
    use mlx_core::autograd::{in_grad_tracing, value_and_grad};
    use mlx_core::models::quantized_linear::{
        MXFP8_BITS, MXFP8_GROUP_SIZE, MXFP8_MODE, NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE,
        QuantizedLinear, QuantizedSwitchLinear,
    };
    use mlx_core::moe::{RoutingMode, SwitchLinear, topk_from_logits};
    use mlx_core::nn::Activations;
    use mlx_core::quant::mxfp8_weight::{quantize_mxfp8, quantize_nvfp4};
    use std::time::Instant;

    fn build_nvfp4_switch_glu(num_experts: i64, hidden: i64, inter: i64) -> Result<SwitchGLU> {
        // E2M1 code 0x2 = 1.0 (packed 8 nibbles = 0x2222_2222).
        // E4M3FN 0x10 = 2^-5 = 0.03125 (gate/up), 0x18 = 2^-4 = 0.0625 (down).
        // Every expert gets a unique signed FP32 outer_scale on down_proj so any
        // wrong expert ID or corrupted softmax weight causes an obvious mismatch.
        let gu_w = MxArray::from_uint32(
            &vec![0x2222_2222u32; (num_experts * inter * (hidden / 8)) as usize],
            &[num_experts, inter, hidden / 8],
        )?;
        let gu_s = MxArray::from_uint8(
            &vec![0x10u8; (num_experts * inter * (hidden / 16)) as usize],
            &[num_experts, inter, hidden / 16],
        )?;
        let dn_w = MxArray::from_uint32(
            &vec![0x2222_2222u32; (num_experts * hidden * (inter / 8)) as usize],
            &[num_experts, hidden, inter / 8],
        )?;
        let dn_s = MxArray::from_uint8(
            &vec![0x18u8; (num_experts * hidden * (inter / 16)) as usize],
            &[num_experts, hidden, inter / 16],
        )?;
        // Keep outer scales strictly positive and monotonically increasing with
        // expert ID so every expert has a distinct output magnitude without
        // catastrophic signed cancellation amplifying eager BF16 rounding.
        let dn_outer_vals: Vec<f32> = (0..num_experts as usize)
            .map(|e| 0.2 + (e as f32 + 1.0) * 0.005)
            .collect();
        let dn_outer = MxArray::from_float32(&dn_outer_vals, &[num_experts])?;

        let gate_proj = QuantizedSwitchLinear::new(
            gu_w.clone(),
            gu_s.clone(),
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        );
        let up_proj = QuantizedSwitchLinear::new(
            gu_w,
            gu_s,
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        );
        let down_proj = QuantizedSwitchLinear::new(
            dn_w,
            dn_s,
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        )
        .with_outer_scale(dn_outer);

        Ok(SwitchGLU::new_quantized(gate_proj, up_proj, down_proj))
    }

    fn eager_qwen35_moe_ref(
        switch_glu: &SwitchGLU,
        x: &MxArray,
        router_logits: &MxArray,
        shared_out: &MxArray,
        shared_logits: &MxArray,
        num_experts: i32,
        top_k: i32,
        norm_topk: bool,
    ) -> Result<MxArray> {
        let m = x.shape_at(0)?;
        let (top_weights, top_indices) = topk_from_logits(
            router_logits,
            num_experts,
            top_k,
            RoutingMode::Qwen35 {
                renormalize_topk: norm_topk,
            },
        )?;
        let expert_out = switch_glu.forward(x, &top_indices)?;
        let weights_expanded = top_weights.reshape(&[m, i64::from(top_k), 1])?;
        let routed = expert_out
            .astype(DType::Float32)?
            .mul(&weights_expanded.astype(DType::Float32)?)?
            .sum(Some(&[1]), None)?;
        let sg = Activations::sigmoid(&shared_logits.astype(DType::Float32)?)?;
        let shared = shared_out.astype(DType::Float32)?.mul(&sg)?;
        routed.add(&shared)
    }

    fn assert_close_f32(label: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                g.is_finite() && w.is_finite(),
                "{label}: non-finite value at idx {i}: got={g}, want={w}"
            );
            let abs = (g - w).abs();
            let rel = abs / w.abs().max(1.0);
            if abs > max_abs {
                max_abs = abs;
                max_rel = rel;
                worst_idx = i;
            }
        }
        assert!(
            max_rel <= tol,
            "{label}: parity mismatch at idx {worst_idx}: got={}, want={}, max_abs={max_abs}, max_rel={max_rel} > tol={tol}",
            got[worst_idx],
            want[worst_idx],
        );
    }

    /// Regression test for the cross-warp shared-memory WAR race in
    /// `q35_moe_router_topk_cuda` (`s_wred[0]` previously aliased block-max
    /// broadcast with warp 0's partial-sum write before `__syncthreads()`).
    /// Places extreme and competing logits across warps 0..15 for E=256 and
    /// E=512, exercising both M=1 decode and M=64 prefill paths.
    #[test]
    fn cuda_qwen35_moe_cross_warp_router_parity() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }

        let hidden = 256i64;
        let inter = 64i64;
        let top_k = 8i32;

        for &num_experts in &[256i32, 512i32] {
            let e = i64::from(num_experts);
            let n_warps = (num_experts / 32) as usize;
            let switch_glu = build_nvfp4_switch_glu(e, hidden, inter)?;

            for &m in &[1i64, 64i64] {
                // Use exact power-of-two-scaled row constants so NVFP4 activation
                // quantization stays clean on both Blackwell FP4 TC and BF16 TC.
                let mut x_vals = Vec::with_capacity((m * hidden) as usize);
                for row in 0..m as usize {
                    let v = match row % 4 {
                        0 => 0.75f32,
                        1 => 0.375f32,
                        2 => 0.5f32,
                        _ => 1.0f32,
                    };
                    x_vals.extend(std::iter::repeat_n(v, hidden as usize));
                }
                let x = MxArray::from_float32(&x_vals, &[m, hidden])?.astype(DType::BFloat16)?;

                let shared_out_vals: Vec<f32> = (0..(m * hidden) as usize)
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
                    .collect();
                let shared_out = MxArray::from_float32(&shared_out_vals, &[m, hidden])?
                    .astype(DType::BFloat16)?;
                let shared_logits_vals: Vec<f32> = (0..m as usize)
                    .map(|r| -1.0 + (r as f32 % 7.0) * 0.35)
                    .collect();
                let shared_logits = MxArray::from_float32(&shared_logits_vals, &[m, 1])?;

                assert!(
                    switch_glu.supports_grouped_cuda(&x, num_experts, top_k)?,
                    "SwitchGLU E={num_experts} M={m} must dispatch to mlx_qwen35_moe_cuda"
                );

                // Scenario 1 (high-warp dominance) & Scenario 2 (mixed-warp competition).
                for scenario in 0..2 {
                    let mut logits_vals = vec![-12.0f32; (m * e) as usize];
                    for row in 0..m as usize {
                        let base = row * e as usize;
                        if scenario == 0 {
                            // Warp 0 stays strongly negative (-12.0), while the top
                            // logits sit at +95.0..+92.2 in higher warps. If warp 0
                            // overwrote the block-max slot with its ~0 partial sum
                            // before slower warps read max_v, expf(95 - 0) overflows
                            // to +inf -> NaN.
                            for rank in 0..10usize {
                                let w_idx = (n_warps / 2) + ((row + rank) % (n_warps / 2));
                                let lane = (row * 5 + rank * 3) % 32;
                                let eid = w_idx * 32 + lane;
                                logits_vals[base + eid] = 95.0 - rank as f32 * 0.35;
                            }
                            // Mid-warp distractors to keep all warps busy.
                            for w_idx in 1..(n_warps / 2) {
                                let eid = w_idx * 32 + ((row + w_idx) % 32);
                                logits_vals[base + eid] = 80.0 - w_idx as f32 * 0.5;
                            }
                        } else {
                            // Competing large logits across warp 0 AND higher warps,
                            // testing exact cross-warp top-k sorting and softmax sum.
                            for rank in 0..12usize {
                                let w_idx = (row + rank * 3) % n_warps;
                                let lane = (row * 7 + rank * 11) % 32;
                                let eid = w_idx * 32 + lane;
                                logits_vals[base + eid] = 42.0 - rank as f32 * 0.25;
                            }
                        }
                    }
                    let router_logits = MxArray::from_float32(&logits_vals, &[m, e])?;

                    for &norm_topk in &[true, false] {
                        let expected = eager_qwen35_moe_ref(
                            &switch_glu,
                            &x,
                            &router_logits,
                            &shared_out,
                            &shared_logits,
                            num_experts,
                            top_k,
                            norm_topk,
                        )?
                        .to_float32()?;

                        let got = switch_glu
                            .forward_grouped_cuda(
                                &x,
                                &router_logits,
                                false,
                                &shared_out,
                                &shared_logits,
                                top_k,
                                norm_topk,
                            )?
                            .expect("mlx_qwen35_moe_cuda must not decline valid NVFP4 input")
                            .astype(DType::Float32)?
                            .to_float32()?;

                        assert_close_f32(
                            &format!(
                                "E={num_experts} M={m} scenario={scenario} norm_topk={norm_topk}"
                            ),
                            &got,
                            &expected,
                            2e-2,
                        );
                    }
                }

                // Also verify fused router_is_weight=true path (GEMV for M=1, GEMM for M=64)
                // with largest logits landing in the highest warp.
                let mut rw_vals = Vec::with_capacity((e * hidden) as usize);
                for eid in 0..e as usize {
                    let bg = -0.05 - (eid as f32) * 1e-5;
                    rw_vals.extend(std::iter::repeat_n(bg, hidden as usize));
                }
                for rank in 0..10usize {
                    let w_idx = n_warps - 1 - (rank % (n_warps / 2));
                    let eid = w_idx * 32 + ((rank * 3) % 32);
                    let row_scale = 0.45 - rank as f32 * 0.015;
                    for col in 0..hidden as usize {
                        rw_vals[eid * hidden as usize + col] = row_scale;
                    }
                }
                let router_w = MxArray::from_float32(&rw_vals, &[e, hidden])?;
                let router_logits_ref = x
                    .astype(DType::Float32)?
                    .matmul(&router_w.transpose(None)?)?;
                let expected_fused = eager_qwen35_moe_ref(
                    &switch_glu,
                    &x,
                    &router_logits_ref,
                    &shared_out,
                    &shared_logits,
                    num_experts,
                    top_k,
                    true,
                )?
                .to_float32()?;
                let got_fused = switch_glu
                    .forward_grouped_cuda(
                        &x,
                        &router_w,
                        true,
                        &shared_out,
                        &shared_logits,
                        top_k,
                        true,
                    )?
                    .expect("mlx_qwen35_moe_cuda fused router must succeed")
                    .astype(DType::Float32)?
                    .to_float32()?;
                assert_close_f32(
                    &format!("E={num_experts} M={m} fused_router_w"),
                    &got_fused,
                    &expected_fused,
                    2e-2,
                );
            }
        }
        Ok(())
    }

    /// Regression test for BF16 router parity across decode (M=1), few-row
    /// (M=4), and prefill (M=64) paths, covering both `router_is_weight=true`
    /// (BFloat16 `router_w`) and `router_is_weight=false` (BFloat16
    /// `router_logits`), with both `norm_topk=true` and `norm_topk=false`.
    ///
    /// Constructs near-cutoff competing experts where a lower expert ID has a
    /// strictly higher FP32 probability (or FP32 router logit) than a higher
    /// expert ID, while both round to the exact same BF16 value. Verifies that
    /// tie-breaking and BF16 rounding of logits, softmax probabilities, and
    /// top-k renormalization match eager `topk_from_logits` + `SwitchGLU`.
    #[test]
    fn cuda_qwen35_moe_bf16_router_near_cutoff_parity() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }

        let hidden = 256i64;
        let inter = 64i64;
        let top_k = 8i32;
        // Exact BF16 value `0.25 + 2^-9` (`0.251953125f32`, bit-identical `0x3e810000`).
        const LOGIT_E_LO: f32 = 0.25 + 1.0 / 512.0;

        // First verify directly that MLX eager BF16 `topk_from_logits` collapses
        // our near-cutoff probabilities to an exact BF16 tie and breaks ties in
        // favor of the larger expert ID (matching `q35r_pack_key`).
        {
            let e = 256i64;
            let e_lo = 10usize;
            let e_hi = 240usize;
            let mut logits = vec![-20.0f32; e as usize];
            for rank in 0..7usize {
                logits[20 + rank * 17] = if rank < 6 { 1.0 } else { 0.9921875 }; // exact BF16
            }
            // Distinct exact BF16 logits whose FP32 softmax probabilities are
            // ~0.059624 (e_lo) vs ~0.059508 (e_hi), both comfortably inside the
            // BF16 rounding bucket of 0.0595703125 (244 * 2^-12).
            logits[e_lo] = LOGIT_E_LO; // 0.25 + 2^-9, exact BF16
            logits[e_hi] = 0.25; // exact BF16

            let logits_f32 = MxArray::from_float32(&logits, &[1, e])?;
            let logits_bf16 = logits_f32.astype(DType::BFloat16)?;

            let (_w_f32, idx_f32) = topk_from_logits(
                &logits_f32,
                e as i32,
                top_k,
                RoutingMode::Qwen35 {
                    renormalize_topk: true,
                },
            )?;
            let ids_f32 = idx_f32.to_uint32()?;
            assert!(
                ids_f32.contains(&(e_lo as u32)) && !ids_f32.contains(&(e_hi as u32)),
                "FP32 routing should pick e_lo={e_lo} over e_hi={e_hi}, got {:?}",
                ids_f32.as_ref()
            );

            let (w_bf16, idx_bf16) = topk_from_logits(
                &logits_bf16,
                e as i32,
                top_k,
                RoutingMode::Qwen35 {
                    renormalize_topk: true,
                },
            )?;
            assert_eq!(w_bf16.dtype()?, DType::BFloat16);
            let ids_bf16 = idx_bf16.to_uint32()?;
            assert!(
                ids_bf16.contains(&(e_hi as u32)) && !ids_bf16.contains(&(e_lo as u32)),
                "BF16 routing should tie-break to e_hi={e_hi} over e_lo={e_lo}, got {:?}",
                ids_bf16.as_ref()
            );
        }

        for &num_experts in &[256i32, 512i32] {
            let e = i64::from(num_experts);
            let switch_glu = build_nvfp4_switch_glu(e, hidden, inter)?;

            for &m in &[1i64, 4i64, 64i64] {
                let x_vals = vec![1.0f32; (m * hidden) as usize];
                let x = MxArray::from_float32(&x_vals, &[m, hidden])?.astype(DType::BFloat16)?;

                let shared_out_vals: Vec<f32> = (0..(m * hidden) as usize)
                    .map(|i| ((i % 13) as f32 - 6.0) * 0.04)
                    .collect();
                let shared_out = MxArray::from_float32(&shared_out_vals, &[m, hidden])?
                    .astype(DType::BFloat16)?;
                let shared_logits_vals: Vec<f32> = (0..m as usize)
                    .map(|r| -0.75 + (r as f32 % 5.0) * 0.3)
                    .collect();
                let shared_logits =
                    MxArray::from_float32(&shared_logits_vals, &[m, 1])?.astype(DType::BFloat16)?;

                assert!(
                    switch_glu.supports_grouped_cuda(&x, num_experts, top_k)?,
                    "SwitchGLU E={num_experts} M={m} must dispatch to mlx_qwen35_moe_cuda"
                );

                // Case 1: router_is_weight = false with BFloat16 router_logits.
                // Every row has 7 dominant experts and a near-cutoff pair
                // (e_lo < e_hi) where e_lo has strictly higher FP32 prob (~0.2%)
                // than e_hi, yet both round to the same BF16 prob so eager BF16
                // routing selects e_hi (whose outer_scale is much larger).
                let mut logits_vals = vec![-20.0f32; (m * e) as usize];
                for row in 0..m as usize {
                    let base = row * e as usize;
                    let e_lo = 4 + (row % 24);
                    let e_hi = (e as usize) - 4 - (row % 24);
                    for rank in 0..7usize {
                        let dom = 40 + ((row * 7 + rank * 29) % ((e as usize) - 80));
                        logits_vals[base + dom] = if rank < 6 { 1.0 } else { 0.9921875 };
                    }
                    logits_vals[base + e_lo] = LOGIT_E_LO;
                    logits_vals[base + e_hi] = 0.25;
                }
                let router_logits_bf16 =
                    MxArray::from_float32(&logits_vals, &[m, e])?.astype(DType::BFloat16)?;

                for &norm_topk in &[true, false] {
                    let expected = eager_qwen35_moe_ref(
                        &switch_glu,
                        &x,
                        &router_logits_bf16,
                        &shared_out,
                        &shared_logits,
                        num_experts,
                        top_k,
                        norm_topk,
                    )?
                    .to_float32()?;

                    let got = switch_glu
                        .forward_grouped_cuda(
                            &x,
                            &router_logits_bf16,
                            false,
                            &shared_out,
                            &shared_logits,
                            top_k,
                            norm_topk,
                        )?
                        .expect("mlx_qwen35_moe_cuda BF16 logits must succeed")
                        .astype(DType::Float32)?
                        .to_float32()?;

                    assert_close_f32(
                        &format!("bf16_logits E={num_experts} M={m} norm_topk={norm_topk}"),
                        &got,
                        &expected,
                        2e-2,
                    );
                }

                // Case 2: router_is_weight = true with BFloat16 router_w.
                // Tests BOTH:
                //  (a) sub-ULP BF16 logit rounding in router GEMV/GEMM
                //      (e_lo dot = 0.5009765625 vs e_hi dot = 0.5 -> both 0.5 in BF16),
                //  (b) BF16 probability rounding before top-k
                //      (e_lo dot = 0.251953125 vs e_hi dot = 0.25 -> same BF16 prob).
                for variant in 0..2 {
                    let mut rw_vals = vec![0.0f32; (e * hidden) as usize];
                    for eid in 0..e as usize {
                        rw_vals[eid * hidden as usize] = -20.0;
                    }
                    let e_lo = 8usize;
                    let e_hi = (e as usize) - 8;
                    for rank in 0..7usize {
                        let dom = 48 + rank * 25;
                        rw_vals[dom * hidden as usize] = if rank < 6 { 1.0 } else { 0.9921875 };
                    }
                    if variant == 0 {
                        // Logit rounding before softmax:
                        // x is all 1.0, so row dot product is sum(rw[eid, :]).
                        // 4.0 + 3*2^-8 = 4.01171875 rounds to 4.0 in BF16 (ULP at
                        // 4.0 is 2^-5 = 0.03125), whereas without BF16 logit
                        // rounding exp(4.01171875)/exp(4.0) = 1.0118 crosses
                        // >1 full BF16 probability ULP and flips selection to e_lo.
                        for rank in 0..7usize {
                            let dom = 48 + rank * 25;
                            rw_vals[dom * hidden as usize] = 4.5;
                        }
                        rw_vals[e_lo * hidden as usize] = 4.0;
                        rw_vals[e_lo * hidden as usize + 1] = 0.01171875;
                        rw_vals[e_hi * hidden as usize] = 4.0;
                    } else {
                        // Softmax probability rounding before top-k:
                        // distinct BF16 logits whose FP32 probs share a BF16 bucket.
                        rw_vals[e_lo * hidden as usize] = LOGIT_E_LO;
                        rw_vals[e_hi * hidden as usize] = 0.25;
                    }
                    let router_w_bf16 =
                        MxArray::from_float32(&rw_vals, &[e, hidden])?.astype(DType::BFloat16)?;
                    // Reference matches `Linear::forward` on BF16 x and BF16 weight:
                    // produces BF16 router_logits.
                    let router_logits_ref = x.matmul(&router_w_bf16.transpose(None)?)?;
                    assert_eq!(router_logits_ref.dtype()?, DType::BFloat16);

                    for &norm_topk in &[true, false] {
                        let expected = eager_qwen35_moe_ref(
                            &switch_glu,
                            &x,
                            &router_logits_ref,
                            &shared_out,
                            &shared_logits,
                            num_experts,
                            top_k,
                            norm_topk,
                        )?
                        .to_float32()?;

                        let got = switch_glu
                            .forward_grouped_cuda(
                                &x,
                                &router_w_bf16,
                                true,
                                &shared_out,
                                &shared_logits,
                                top_k,
                                norm_topk,
                            )?
                            .expect("mlx_qwen35_moe_cuda BF16 router_w must succeed")
                            .astype(DType::Float32)?
                            .to_float32()?;

                        assert_close_f32(
                            &format!(
                                "bf16_router_w variant={variant} E={num_experts} M={m} norm_topk={norm_topk}"
                            ),
                            &got,
                            &expected,
                            2e-2,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn det_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15u64;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15u64);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EBu64);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn det_f32(shape: &[i64], seed: u64, scale: f32) -> Result<MxArray> {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        MxArray::from_float32(&det_f32_vec(len, seed, scale), shape)
    }

    fn det_bf16(shape: &[i64], seed: u64, scale: f32) -> Result<MxArray> {
        det_f32(shape, seed, scale)?.astype(DType::BFloat16)
    }

    /// Build deterministic router logits `[M, E]` with well-separated top-k
    /// scores (avoiding accidental BF16 cutoff ties). Two hot experts (0, 1)
    /// are selected on every row so `M = 64` exercises hot `BM=64` tiles,
    /// while the remaining `top_k - 2` slots rotate across `2..E` to exercise
    /// cold `BM=32` tiles and diverse expert coverage.
    fn make_router_logits(m: i64, e: i64, top_k: i32) -> Result<MxArray> {
        let e_u = e as usize;
        let k_u = top_k as usize;
        let mut vals = vec![-4.0f32; (m as usize) * e_u];
        for row in 0..m as usize {
            let base = row * e_u;
            for eid in 0..e_u {
                vals[base + eid] = -4.0 + (((row * 13 + eid * 7) % 19) as f32) * 0.02;
            }
            let mut chosen = Vec::with_capacity(k_u);
            for hot in 0..k_u.min(2) {
                chosen.push(hot);
            }
            let mut step = 0usize;
            while chosen.len() < k_u {
                let cand = 2 + ((row * 3 + step * 5) % (e_u - 2));
                if !chosen.contains(&cand) {
                    chosen.push(cand);
                }
                step += 1;
            }
            for (rank, &eid) in chosen.iter().enumerate() {
                vals[base + eid] = 5.0 - (rank as f32) * 0.35;
            }
        }
        MxArray::from_float32(&vals, &[m, e])
    }

    /// Build a BF16 router weight `[E, H]` paired with a BF16 input `x` whose
    /// first element per row is strictly positive, yielding well-separated
    /// BF16 router logits across rows for `router_is_weight = true` tests.
    fn make_bf16_router_weight(e: i64, hidden: i64, top_k: i32, seed: u64) -> Result<MxArray> {
        let e_u = e as usize;
        let h_u = hidden as usize;
        let mut vals = det_f32_vec(e_u * h_u, seed, 0.04);
        for eid in 0..e_u {
            vals[eid * h_u] = -2.5 - (eid as f32) * 0.01;
        }
        for rank in 0..top_k as usize {
            let eid = (rank * 3 + 1) % e_u;
            vals[eid * h_u] = 4.0 - (rank as f32) * 0.35;
        }
        MxArray::from_float32(&vals, &[e, hidden])?.astype(DType::BFloat16)
    }

    fn build_mxfp8_switch_glu(
        num_experts: i64,
        hidden: i64,
        inter: i64,
        seed: u64,
    ) -> Result<SwitchGLU> {
        let gate_f = det_bf16(&[num_experts, inter, hidden], seed, 0.08)?;
        let (gw, gs) = quantize_mxfp8(&gate_f, "test_mxfp8_gate")?;
        drop(gate_f);

        let up_f = det_bf16(&[num_experts, inter, hidden], seed + 1, 0.08)?;
        let (uw, us) = quantize_mxfp8(&up_f, "test_mxfp8_up")?;
        drop(up_f);

        let down_f = det_bf16(&[num_experts, hidden, inter], seed + 2, 0.08)?;
        let (dw, ds) = quantize_mxfp8(&down_f, "test_mxfp8_down")?;
        drop(down_f);

        let gate_proj = QuantizedSwitchLinear::new(
            gw,
            gs,
            None,
            MXFP8_GROUP_SIZE,
            MXFP8_BITS,
            MXFP8_MODE.to_string(),
        );
        let up_proj = QuantizedSwitchLinear::new(
            uw,
            us,
            None,
            MXFP8_GROUP_SIZE,
            MXFP8_BITS,
            MXFP8_MODE.to_string(),
        );
        let down_proj = QuantizedSwitchLinear::new(
            dw,
            ds,
            None,
            MXFP8_GROUP_SIZE,
            MXFP8_BITS,
            MXFP8_MODE.to_string(),
        );
        Ok(SwitchGLU::new_quantized(gate_proj, up_proj, down_proj))
    }

    fn build_bf16_switch_glu(
        num_experts: i64,
        hidden: i64,
        inter: i64,
        seed: u64,
    ) -> Result<SwitchGLU> {
        let gw = det_bf16(&[num_experts, inter, hidden], seed, 0.08)?;
        let uw = det_bf16(&[num_experts, inter, hidden], seed + 1, 0.08)?;
        let dw = det_bf16(&[num_experts, hidden, inter], seed + 2, 0.08)?;
        Ok(SwitchGLU {
            gate_proj: SwitchProj::Standard(SwitchLinear::from_weight(gw)),
            up_proj: SwitchProj::Standard(SwitchLinear::from_weight(uw)),
            down_proj: SwitchProj::Standard(SwitchLinear::from_weight(dw)),
        })
    }

    fn build_random_nvfp4_switch_glu(
        num_experts: i64,
        hidden: i64,
        inter: i64,
        seed: u64,
    ) -> Result<SwitchGLU> {
        let gate_f = det_bf16(&[num_experts, inter, hidden], seed, 0.08)?;
        let (gw, gs) = quantize_nvfp4(&gate_f, "test_nvfp4_gate")?;
        drop(gate_f);

        let up_f = det_bf16(&[num_experts, inter, hidden], seed + 1, 0.08)?;
        let (uw, us) = quantize_nvfp4(&up_f, "test_nvfp4_up")?;
        drop(up_f);

        let down_f = det_bf16(&[num_experts, hidden, inter], seed + 2, 0.08)?;
        let (dw, ds) = quantize_nvfp4(&down_f, "test_nvfp4_down")?;
        drop(down_f);

        let dn_outer_vals: Vec<f32> = (0..num_experts as usize)
            .map(|e| 0.5 + (e as f32 + 1.0) * 0.02)
            .collect();
        let dn_outer = MxArray::from_float32(&dn_outer_vals, &[num_experts])?;

        let gate_proj = QuantizedSwitchLinear::new(
            gw,
            gs,
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        );
        let up_proj = QuantizedSwitchLinear::new(
            uw,
            us,
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        );
        let down_proj = QuantizedSwitchLinear::new(
            dw,
            ds,
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        )
        .with_outer_scale(dn_outer);

        Ok(SwitchGLU::new_quantized(gate_proj, up_proj, down_proj))
    }

    fn verify_switch_glu_value_and_grad(
        label: &str,
        switch_glu: SwitchGLU,
        m: i64,
        hidden: i64,
        num_experts: i32,
        top_k: i32,
        seed: u64,
    ) -> Result<()> {
        let e = i64::from(num_experts);
        let x = det_bf16(&[m, hidden], seed, 0.5)?;
        let router_logits = make_router_logits(m, e, top_k)?;
        let shared_out = det_bf16(&[m, hidden], seed + 10, 0.2)?;
        let shared_logits = det_f32(&[m, 1], seed + 20, 0.5)?;

        let (top_weights, top_indices) = topk_from_logits(
            &router_logits,
            num_experts,
            top_k,
            RoutingMode::Qwen35 {
                renormalize_topk: true,
            },
        )?;
        let weights_expanded = top_weights
            .reshape(&[m, i64::from(top_k), 1])?
            .astype(DType::Float32)?;
        MxArray::eval_arrays(&[
            &x,
            &router_logits,
            &shared_out,
            &shared_logits,
            &top_indices,
            &weights_expanded,
        ])?;

        let label_owned = label.to_string();
        let (loss, grads) = value_and_grad(vec![&x], move |params| {
            assert!(
                in_grad_tracing(),
                "{label_owned}: expected in_grad_tracing() == true inside value_and_grad"
            );
            assert!(
                !switch_glu.supports_grouped_cuda(&params[0], num_experts, top_k)?,
                "{label_owned}: supports_grouped_cuda must return false while grad tracing"
            );
            assert!(
                switch_glu
                    .forward_grouped_cuda(
                        &params[0],
                        &router_logits,
                        false,
                        &shared_out,
                        &shared_logits,
                        top_k,
                        true,
                    )?
                    .is_none(),
                "{label_owned}: forward_grouped_cuda must decline cleanly while grad tracing"
            );
            let expert_out = switch_glu.forward(&params[0], &top_indices)?;
            let routed = expert_out
                .astype(DType::Float32)?
                .mul(&weights_expanded)?
                .sum(Some(&[1]), None)?;
            routed.square()?.sum(None, None)
        })?;

        let loss_val = loss.item_at_float32(0)?;
        assert!(
            loss_val.is_finite() && loss_val > 0.0,
            "{label}: autograd loss must be finite & positive, got {loss_val}"
        );
        assert_eq!(grads.len(), 1, "{label}: expected 1 activation gradient");
        assert_eq!(
            grads[0].shape()?.as_ref(),
            &[m, hidden],
            "{label}: activation gradient shape mismatch"
        );
        let grad_vals = grads[0].astype(DType::Float32)?.to_float32_vec()?;
        assert!(
            grad_vals.iter().all(|v| v.is_finite()),
            "{label}: activation gradient contains non-finite values"
        );
        let max_abs = grad_vals.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        assert!(
            max_abs > 1e-6,
            "{label}: activation gradient unexpectedly zero (max_abs={max_abs})"
        );
        Ok(())
    }

    /// CUDA parity test for Wave 2 MXFP8 (`kFmtMxfp8`, `bits=8, group_size=32`)
    /// grouped MoE across all dispatch regimes with `H=256, I=128`
    /// (`H % 128 == 0 && I % 128 == 0` so Blackwell hardware `mxf8f6f4`
    /// prefill is directly parity-tested):
    /// - `M=1` (fused 2-launch `q35x_m1_*_mxfp8`)
    /// - `M=2` (MTP verify grouped streaming `q35x_few_grouped_*_mxfp8`)
    /// - `M=8` (grouped TC-MMA)
    /// - `M=64` (persistent prefill `q35x_prefill_*_mxfp8`, hot + cold tiles)
    ///
    /// Plus `value_and_grad` fallback verification at `M=1` and `M=4`.
    #[test]
    fn cuda_qwen35_moe_mxfp8_parity() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }

        let num_experts = 32i32;
        let e = i64::from(num_experts);
        let hidden = 256i64;
        let inter = 128i64;
        assert_eq!(hidden % 128, 0);
        assert_eq!(inter % 128, 0);
        let top_k = 8i32;

        let switch_glu = build_mxfp8_switch_glu(e, hidden, inter, 0xA100)?;
        let router_w_bf16 = make_bf16_router_weight(e, hidden, top_k, 0xA150)?;

        for &m in &[1i64, 2, 8, 64] {
            let mut x_vals = det_f32_vec((m * hidden) as usize, 0xA200 + m as u64, 0.5);
            for row in 0..m as usize {
                x_vals[row * hidden as usize] = 1.0;
            }
            let x = MxArray::from_float32(&x_vals, &[m, hidden])?.astype(DType::BFloat16)?;
            let shared_out = det_bf16(&[m, hidden], 0xA300 + m as u64, 0.2)?;
            let shared_logits =
                det_f32(&[m, 1], 0xA400 + m as u64, 0.7)?.astype(DType::BFloat16)?;
            let router_logits = make_router_logits(m, e, top_k)?;

            assert!(
                switch_glu.supports_grouped_cuda(&x, num_experts, top_k)?,
                "MXFP8 SwitchGLU E={num_experts} M={m} must dispatch to mlx_qwen35_moe_cuda"
            );

            for &norm_topk in &[true, false] {
                let expected = eager_qwen35_moe_ref(
                    &switch_glu,
                    &x,
                    &router_logits,
                    &shared_out,
                    &shared_logits,
                    num_experts,
                    top_k,
                    norm_topk,
                )?
                .to_float32()?;

                let got = switch_glu
                    .forward_grouped_cuda(
                        &x,
                        &router_logits,
                        false,
                        &shared_out,
                        &shared_logits,
                        top_k,
                        norm_topk,
                    )?
                    .expect("mlx_qwen35_moe_cuda must not decline valid MXFP8 input")
                    .astype(DType::Float32)?
                    .to_float32()?;

                assert_close_f32(
                    &format!("mxfp8 logits M={m} norm_topk={norm_topk}"),
                    &got,
                    &expected,
                    3e-2,
                );
            }

            // Fused BF16 router weight path (`router_is_weight = true`).
            let router_logits_ref = x.matmul(&router_w_bf16.transpose(None)?)?;
            let expected_fused = eager_qwen35_moe_ref(
                &switch_glu,
                &x,
                &router_logits_ref,
                &shared_out,
                &shared_logits,
                num_experts,
                top_k,
                true,
            )?
            .to_float32()?;

            let got_fused = switch_glu
                .forward_grouped_cuda(
                    &x,
                    &router_w_bf16,
                    true,
                    &shared_out,
                    &shared_logits,
                    top_k,
                    true,
                )?
                .expect("mlx_qwen35_moe_cuda MXFP8 fused BF16 router must succeed")
                .astype(DType::Float32)?
                .to_float32()?;

            assert_close_f32(
                &format!("mxfp8 router_w M={m}"),
                &got_fused,
                &expected_fused,
                3e-2,
            );
        }

        // Verify `value_and_grad` cleanly bypasses `mlx_qwen35_moe_cuda` and
        // produces finite, non-zero activation gradients at M=1 and M=4.
        for &m in &[1i64, 4] {
            let grad_glu = build_mxfp8_switch_glu(e, hidden, inter, 0xA500 + m as u64)?;
            verify_switch_glu_value_and_grad(
                &format!("mxfp8_grad M={m}"),
                grad_glu,
                m,
                hidden,
                num_experts,
                top_k,
                0xA600 + m as u64,
            )?;
        }

        Ok(())
    }

    /// CUDA parity test for Wave 2 dense BF16 (`kFmtBf16`, `SwitchProj::Standard`)
    /// MoE experts across `M=1, 2, 8` (fused CUDA), `M=24` (`M > 16` clean
    /// fallback to `gather_mm`), and `value_and_grad` at `M=1, 4`.
    #[test]
    fn cuda_qwen35_moe_bf16_parity() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }

        let num_experts = 32i32;
        let e = i64::from(num_experts);
        let hidden = 256i64;
        let inter = 128i64;
        let top_k = 8i32;

        let switch_glu = build_bf16_switch_glu(e, hidden, inter, 0xB100)?;
        let router_w_bf16 = make_bf16_router_weight(e, hidden, top_k, 0xB150)?;

        for &m in &[1i64, 2, 8] {
            let mut x_vals = det_f32_vec((m * hidden) as usize, 0xB200 + m as u64, 0.5);
            for row in 0..m as usize {
                x_vals[row * hidden as usize] = 1.0;
            }
            let x = MxArray::from_float32(&x_vals, &[m, hidden])?.astype(DType::BFloat16)?;
            let shared_out = det_bf16(&[m, hidden], 0xB300 + m as u64, 0.2)?;
            let shared_logits =
                det_f32(&[m, 1], 0xB400 + m as u64, 0.7)?.astype(DType::BFloat16)?;
            let router_logits = make_router_logits(m, e, top_k)?;

            assert!(
                switch_glu.supports_grouped_cuda(&x, num_experts, top_k)?,
                "BF16 SwitchGLU E={num_experts} M={m} must dispatch to mlx_qwen35_moe_cuda"
            );

            for &norm_topk in &[true, false] {
                let expected = eager_qwen35_moe_ref(
                    &switch_glu,
                    &x,
                    &router_logits,
                    &shared_out,
                    &shared_logits,
                    num_experts,
                    top_k,
                    norm_topk,
                )?
                .to_float32()?;

                let got = switch_glu
                    .forward_grouped_cuda(
                        &x,
                        &router_logits,
                        false,
                        &shared_out,
                        &shared_logits,
                        top_k,
                        norm_topk,
                    )?
                    .expect("mlx_qwen35_moe_cuda must not decline valid BF16 M<=16 input")
                    .astype(DType::Float32)?
                    .to_float32()?;

                assert_close_f32(
                    &format!("bf16 logits M={m} norm_topk={norm_topk}"),
                    &got,
                    &expected,
                    2e-2,
                );
            }

            let router_logits_ref = x.matmul(&router_w_bf16.transpose(None)?)?;
            let expected_fused = eager_qwen35_moe_ref(
                &switch_glu,
                &x,
                &router_logits_ref,
                &shared_out,
                &shared_logits,
                num_experts,
                top_k,
                true,
            )?
            .to_float32()?;

            let got_fused = switch_glu
                .forward_grouped_cuda(
                    &x,
                    &router_w_bf16,
                    true,
                    &shared_out,
                    &shared_logits,
                    top_k,
                    true,
                )?
                .expect("mlx_qwen35_moe_cuda BF16 fused router must succeed")
                .astype(DType::Float32)?
                .to_float32()?;

            assert_close_f32(
                &format!("bf16 router_w M={m}"),
                &got_fused,
                &expected_fused,
                2e-2,
            );
        }

        // M = 24 (> 16) must cleanly decline CUDA grouped MoE so SparseMoeBlock
        // falls back to eager `gather_mm`.
        {
            let m = 24i64;
            let x = det_bf16(&[m, hidden], 0xB224, 0.5)?;
            let shared_out = det_bf16(&[m, hidden], 0xB324, 0.2)?;
            let shared_logits = det_f32(&[m, 1], 0xB424, 0.7)?.astype(DType::BFloat16)?;
            let router_logits = make_router_logits(m, e, top_k)?;

            assert!(
                !switch_glu.supports_grouped_cuda(&x, num_experts, top_k)?,
                "BF16 SwitchGLU M=24 must return supports_grouped_cuda == false"
            );
            assert!(
                switch_glu
                    .forward_grouped_cuda(
                        &x,
                        &router_logits,
                        false,
                        &shared_out,
                        &shared_logits,
                        top_k,
                        true,
                    )?
                    .is_none(),
                "BF16 SwitchGLU M=24 forward_grouped_cuda must return Ok(None) for fallback"
            );

            let fallback = eager_qwen35_moe_ref(
                &switch_glu,
                &x,
                &router_logits,
                &shared_out,
                &shared_logits,
                num_experts,
                top_k,
                true,
            )?;
            assert_eq!(fallback.shape()?.as_ref(), &[m, hidden]);
            let fallback_vals = fallback.to_float32_vec()?;
            assert!(
                fallback_vals.iter().all(|v| v.is_finite()),
                "BF16 M=24 eager gather_mm fallback produced non-finite output"
            );
        }

        for &m in &[1i64, 4] {
            let grad_glu = build_bf16_switch_glu(e, hidden, inter, 0xB500 + m as u64)?;
            verify_switch_glu_value_and_grad(
                &format!("bf16_grad M={m}"),
                grad_glu,
                m,
                hidden,
                num_experts,
                top_k,
                0xB600 + m as u64,
            )?;
        }

        Ok(())
    }

    /// CUDA parity test for NVFP4 (`bits=4, group_size=16`) across all Wave 2
    /// regimes at `I=512` (exercising the 2-rows/warp × 16-lanes `M=1` down
    /// kernel, `M=2` and `M=8` grouped W4A16 TC-MMA, and `M=64` Blackwell
    /// persistent `q35x_prefill_down_fp4`).
    #[test]
    fn cuda_qwen35_moe_nvfp4_all_regimes_parity() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }

        let num_experts = 32i32;
        let e = i64::from(num_experts);
        let hidden = 256i64;
        let inter = 512i64;
        let top_k = 8i32;

        // Sub-case A: structured NVFP4 bank with exact power-of-two row inputs
        // so both W4A16 (`M=1,2,8`) and Blackwell hardware FP4 (`M=64`,
        // `q35x_prefill_down_fp4`) match eager `SwitchGLU` tightly.
        let struct_glu = build_nvfp4_switch_glu(e, hidden, inter)?;
        for &m in &[1i64, 2, 8, 64] {
            let mut x_vals = Vec::with_capacity((m * hidden) as usize);
            for row in 0..m as usize {
                let v = match row % 4 {
                    0 => 0.75f32,
                    1 => 0.375f32,
                    2 => 0.5f32,
                    _ => 1.0f32,
                };
                x_vals.extend(std::iter::repeat_n(v, hidden as usize));
            }
            let x = MxArray::from_float32(&x_vals, &[m, hidden])?.astype(DType::BFloat16)?;
            let shared_out = det_bf16(&[m, hidden], 0xC100 + m as u64, 0.2)?;
            let shared_logits =
                det_f32(&[m, 1], 0xC200 + m as u64, 0.7)?.astype(DType::BFloat16)?;
            let router_logits = make_router_logits(m, e, top_k)?;

            assert!(
                struct_glu.supports_grouped_cuda(&x, num_experts, top_k)?,
                "NVFP4 SwitchGLU E={num_experts} I={inter} M={m} must dispatch to mlx_qwen35_moe_cuda"
            );

            for &norm_topk in &[true, false] {
                let expected = eager_qwen35_moe_ref(
                    &struct_glu,
                    &x,
                    &router_logits,
                    &shared_out,
                    &shared_logits,
                    num_experts,
                    top_k,
                    norm_topk,
                )?
                .to_float32()?;

                let got = struct_glu
                    .forward_grouped_cuda(
                        &x,
                        &router_logits,
                        false,
                        &shared_out,
                        &shared_logits,
                        top_k,
                        norm_topk,
                    )?
                    .expect("mlx_qwen35_moe_cuda must not decline valid NVFP4 input")
                    .astype(DType::Float32)?
                    .to_float32()?;

                assert_close_f32(
                    &format!("nvfp4_struct I={inter} M={m} norm_topk={norm_topk}"),
                    &got,
                    &expected,
                    2e-2,
                );
            }
        }

        // Sub-case B: realistic `quantize_nvfp4` non-constant weights with
        // per-expert `outer_scale` across W4A16 regimes `M=1, 2, 8` (including
        // the `I=512` 2-rows/warp × 16-lanes `M=1` down kernel).
        let rand_glu = build_random_nvfp4_switch_glu(e, hidden, inter, 0xC500)?;
        let router_w_bf16 = make_bf16_router_weight(e, hidden, top_k, 0xC550)?;
        for &m in &[1i64, 2, 8] {
            let mut x_vals = det_f32_vec((m * hidden) as usize, 0xC600 + m as u64, 0.5);
            for row in 0..m as usize {
                x_vals[row * hidden as usize] = 1.0;
            }
            let x = MxArray::from_float32(&x_vals, &[m, hidden])?.astype(DType::BFloat16)?;
            let shared_out = det_bf16(&[m, hidden], 0xC700 + m as u64, 0.2)?;
            let shared_logits =
                det_f32(&[m, 1], 0xC800 + m as u64, 0.7)?.astype(DType::BFloat16)?;
            let router_logits_ref = x.matmul(&router_w_bf16.transpose(None)?)?;

            assert!(
                rand_glu.supports_grouped_cuda(&x, num_experts, top_k)?,
                "NVFP4 random SwitchGLU I={inter} M={m} must dispatch to mlx_qwen35_moe_cuda"
            );

            let expected = eager_qwen35_moe_ref(
                &rand_glu,
                &x,
                &router_logits_ref,
                &shared_out,
                &shared_logits,
                num_experts,
                top_k,
                true,
            )?
            .to_float32()?;

            let got = rand_glu
                .forward_grouped_cuda(
                    &x,
                    &router_w_bf16,
                    true,
                    &shared_out,
                    &shared_logits,
                    top_k,
                    true,
                )?
                .expect("mlx_qwen35_moe_cuda random NVFP4 must succeed")
                .astype(DType::Float32)?
                .to_float32()?;

            assert_close_f32(
                &format!("nvfp4_random I={inter} M={m}"),
                &got,
                &expected,
                3e-2,
            );
        }

        Ok(())
    }

    /// CUDA parity test for MXFP8 `QuantizedLinear::finalize_packed_q_gate_block`:
    /// verifies that permuting checkpoint-interleaved `[Q_h0, G_h0, Q_h1, G_h1, ...]`
    /// rows into contiguous `[Q_all, G_all]` (`QGateBlock`) succeeds and that
    /// slicing `(q, gate)` from the permuted projection matches splitting the
    /// unpermuted projection bit-exact / within `< 1e-4` across `T=1, 8, 64`
    /// (both with and without additive bias).
    #[test]
    fn cuda_mxfp8_q_gate_block_permutation_parity() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }

        let num_heads = 8i32;
        let head_dim = 128i32;
        let hd = i64::from(num_heads) * i64::from(head_dim);
        let out_features = 2 * hd;
        let in_features = 256i64;

        let w_bf16 = det_bf16(&[out_features, in_features], 0xD100, 0.12)?;
        let (w_packed, scales) = quantize_mxfp8(&w_bf16, "test_qgate_mxfp8")?;
        drop(w_bf16);

        for &with_bias in &[false, true] {
            let bias = if with_bias {
                Some(det_bf16(&[out_features], 0xD200, 0.1)?)
            } else {
                None
            };

            let unpermuted = QuantizedLinear::new(
                w_packed.clone(),
                scales.clone(),
                None,
                bias.clone(),
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                MXFP8_MODE.to_string(),
            );
            let mut permuted = QuantizedLinear::new(
                w_packed.clone(),
                scales.clone(),
                None,
                bias,
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                MXFP8_MODE.to_string(),
            );

            assert!(
                !unpermuted.has_q_gate_block_layout(),
                "fresh MXFP8 QuantizedLinear must start in Native layout"
            );
            let ok = permuted.finalize_packed_q_gate_block(num_heads, head_dim)?;
            assert!(
                ok && permuted.has_q_gate_block_layout(),
                "MXFP8 finalize_packed_q_gate_block(with_bias={with_bias}) must succeed and set QGateBlock layout"
            );

            for &seq_len in &[1i64, 8, 64] {
                let x = det_bf16(&[1, seq_len, in_features], 0xD300 + seq_len as u64, 0.5)?;

                // Reference: unpermuted interleaved [B, T, H, 2*D] split.
                let out_unperm = unpermuted.forward(&x)?;
                let q_per_head = out_unperm.reshape(&[
                    1,
                    seq_len,
                    i64::from(num_heads),
                    i64::from(head_dim * 2),
                ])?;
                let q_ref = q_per_head
                    .slice_axis(3, 0, i64::from(head_dim))?
                    .astype(DType::Float32)?
                    .to_float32()?;
                let g_ref = q_per_head
                    .slice_axis(3, i64::from(head_dim), i64::from(head_dim * 2))?
                    .reshape(&[1, seq_len, hd])?
                    .astype(DType::Float32)?
                    .to_float32()?;

                // Permuted QGateBlock: contiguous split_sections(&[hd], 2).
                let out_perm = permuted.forward(&x)?;
                let qg = out_perm.split_sections(&[hd], 2)?;
                let q_got = qg[0]
                    .reshape(&[1, seq_len, i64::from(num_heads), i64::from(head_dim)])?
                    .astype(DType::Float32)?
                    .to_float32()?;
                let g_got = qg[1].astype(DType::Float32)?.to_float32()?;

                assert_close_f32(
                    &format!("mxfp8_qgate_q with_bias={with_bias} T={seq_len}"),
                    &q_got,
                    &q_ref,
                    1e-4,
                );
                assert_close_f32(
                    &format!("mxfp8_qgate_g with_bias={with_bias} T={seq_len}"),
                    &g_got,
                    &g_ref,
                    1e-4,
                );
            }
        }

        Ok(())
    }

    /// Production-faithful unfused BF16 `SparseMoeBlock` reference (router
    /// matmul + `topk_from_logits` + `SwitchGLU::forward` + shared expert
    /// combine), used as the apples-to-apples baseline in the GPU benchmark.
    fn unfused_qwen35_moe_bf16(
        switch_glu: &SwitchGLU,
        x: &MxArray,
        router_w_t: &MxArray,
        shared_out: &MxArray,
        shared_logits: &MxArray,
        num_experts: i32,
        top_k: i32,
        norm_topk: bool,
    ) -> Result<MxArray> {
        let m = x.shape_at(0)?;
        let router_logits = x.matmul(router_w_t)?;
        let (top_weights, top_indices) = topk_from_logits(
            &router_logits,
            num_experts,
            top_k,
            RoutingMode::Qwen35 {
                renormalize_topk: norm_topk,
            },
        )?;
        let expert_out = switch_glu.forward(x, &top_indices)?;
        let weights_expanded = top_weights.reshape(&[m, i64::from(top_k), 1])?;
        let routed = expert_out.mul(&weights_expanded)?.sum(Some(&[1]), None)?;
        let sg = Activations::sigmoid(shared_logits)?;
        let shared = shared_out.mul(&sg)?;
        routed.add(&shared)
    }

    fn bench_gpu_us<F>(warmup: usize, iters: usize, mut f: F) -> Result<f64>
    where
        F: FnMut() -> Result<MxArray>,
    {
        for _ in 0..warmup {
            let out = f()?;
            out.eval();
        }
        mlx_core::array::synchronize();
        let start = Instant::now();
        for _ in 0..iters {
            let out = f()?;
            out.eval();
        }
        mlx_core::array::synchronize();
        Ok(start.elapsed().as_secs_f64() * 1e6 / (iters as f64))
    }

    fn bench_gpu_pair_us<F>(warmup: usize, iters: usize, mut f: F) -> Result<f64>
    where
        F: FnMut() -> Result<(MxArray, MxArray)>,
    {
        for _ in 0..warmup {
            let (a, b) = f()?;
            MxArray::eval_arrays(&[&a, &b])?;
        }
        mlx_core::array::synchronize();
        let start = Instant::now();
        for _ in 0..iters {
            let (a, b) = f()?;
            MxArray::eval_arrays(&[&a, &b])?;
        }
        mlx_core::array::synchronize();
        Ok(start.elapsed().as_secs_f64() * 1e6 / (iters as f64))
    }

    /// Real GPU wall-clock microbenchmark comparing every Wave 2 Qwen3.5 /
    /// Thinker CUDA optimization against the unfused MLX baseline at real
    /// Thinker inner-loop dimensions (`H=2048, I=512, E=64, top_k=8`, sized to
    /// fit comfortably in 8 GiB VRAM).
    ///
    /// Run with:
    /// `cargo test -p mlx-core-tests --test qwen3_5 -- --ignored --nocapture bench_qwen35_cuda_moe_optimizations`
    #[test]
    #[ignore]
    fn bench_qwen35_cuda_moe_optimizations() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }

        const WARMUP: usize = 15;
        const ITERS: usize = 30;
        let num_experts = 64i32;
        let e = i64::from(num_experts);
        let hidden = 2048i64;
        let inter = 512i64;
        let top_k = 8i32;

        // Ramp GPU clocks cleanly to P0 before timing and keep P0 warm after weight setup.
        let p0_a = MxArray::random_normal(&[2048, 2048], 0.0, 0.05, Some(DType::BFloat16))?;
        let p0_b = MxArray::random_normal(&[2048, 2048], 0.0, 0.05, Some(DType::BFloat16))?;
        MxArray::eval_arrays(&[&p0_a, &p0_b])?;
        let gpu_p0_spin = |min_ms: u64| -> Result<()> {
            let t0 = Instant::now();
            let mut live = Vec::new();
            while t0.elapsed().as_millis() < u128::from(min_ms) {
                let c = p0_a.matmul(&p0_b)?;
                MxArray::async_eval_arrays(&[&c]);
                live.push(c);
                if live.len() >= 8 {
                    mlx_core::array::synchronize();
                    live.clear();
                }
            }
            mlx_core::array::synchronize();
            Ok(())
        };
        gpu_p0_spin(50)?;

        eprintln!(
            "\n=== Qwen3.5 / Thinker Wave 2 CUDA Benchmark (E={e}, H={hidden}, I={inter}, top_k={top_k}, warmup={WARMUP}, iters={ITERS}) ==="
        );
        eprintln!(
            "{:<34} {:>12} {:>12} {:>10}",
            "Case", "Fused (us)", "Unfused (us)", "Speedup"
        );
        eprintln!("{}", "-".repeat(72));

        let router_w = MxArray::random_normal(&[e, hidden], 0.0, 0.05, Some(DType::BFloat16))?;
        let router_w_t = router_w.transpose(None)?;
        MxArray::eval_arrays(&[&router_w, &router_w_t])?;

        // 1. MXFP8 MoE: M = 1, 2, 8, 64, 128
        {
            let (gw, gs) = {
                let w =
                    MxArray::random_normal(&[e, inter, hidden], 0.0, 0.04, Some(DType::BFloat16))?;
                quantize_mxfp8(&w, "bench_mxfp8_gate")?
            };
            let (uw, us) = {
                let w =
                    MxArray::random_normal(&[e, inter, hidden], 0.0, 0.04, Some(DType::BFloat16))?;
                quantize_mxfp8(&w, "bench_mxfp8_up")?
            };
            let (dw, ds) = {
                let w =
                    MxArray::random_normal(&[e, hidden, inter], 0.0, 0.04, Some(DType::BFloat16))?;
                quantize_mxfp8(&w, "bench_mxfp8_down")?
            };
            let switch_glu = SwitchGLU::new_quantized(
                QuantizedSwitchLinear::new(
                    gw,
                    gs,
                    None,
                    MXFP8_GROUP_SIZE,
                    MXFP8_BITS,
                    MXFP8_MODE.to_string(),
                ),
                QuantizedSwitchLinear::new(
                    uw,
                    us,
                    None,
                    MXFP8_GROUP_SIZE,
                    MXFP8_BITS,
                    MXFP8_MODE.to_string(),
                ),
                QuantizedSwitchLinear::new(
                    dw,
                    ds,
                    None,
                    MXFP8_GROUP_SIZE,
                    MXFP8_BITS,
                    MXFP8_MODE.to_string(),
                ),
            );
            let inputs: Vec<(i64, MxArray, MxArray, MxArray)> = [1i64, 2, 8, 64, 128]
                .iter()
                .map(|&m| {
                    let x = MxArray::random_normal(&[m, hidden], 0.0, 0.5, Some(DType::BFloat16))?;
                    let shared_out =
                        MxArray::random_normal(&[m, hidden], 0.0, 0.2, Some(DType::BFloat16))?;
                    let shared_logits =
                        MxArray::random_normal(&[m, 1], 0.0, 0.5, Some(DType::BFloat16))?;
                    Ok((m, x, shared_out, shared_logits))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(inputs.len() * 3);
            for (_, x, so, sl) in &inputs {
                eval_refs.extend([x, so, sl]);
            }
            MxArray::eval_arrays(&eval_refs)?;
            mlx_core::array::synchronize_and_clear_cache();
            gpu_p0_spin(8)?;

            for (m, x, shared_out, shared_logits) in &inputs {
                assert!(switch_glu.supports_grouped_cuda(x, num_experts, top_k)?);

                let fused_us = bench_gpu_us(WARMUP, ITERS, || {
                    Ok(switch_glu
                        .forward_grouped_cuda(
                            x,
                            &router_w,
                            true,
                            shared_out,
                            shared_logits,
                            top_k,
                            true,
                        )?
                        .expect("MXFP8 fused CUDA MoE must succeed"))
                })?;
                let unfused_us = bench_gpu_us(WARMUP, ITERS, || {
                    unfused_qwen35_moe_bf16(
                        &switch_glu,
                        x,
                        &router_w_t,
                        shared_out,
                        shared_logits,
                        num_experts,
                        top_k,
                        true,
                    )
                })?;
                eprintln!(
                    "{:<34} {:>12.1} {:>12.1} {:>9.2}x",
                    format!("MXFP8 MoE (M={m})"),
                    fused_us,
                    unfused_us,
                    unfused_us / fused_us
                );
            }
        }
        mlx_core::array::synchronize_and_clear_cache();

        // 2. BF16 MoE (MTP drafter): M = 1, 2
        {
            let gw = MxArray::random_normal(&[e, inter, hidden], 0.0, 0.04, Some(DType::BFloat16))?;
            let uw = MxArray::random_normal(&[e, inter, hidden], 0.0, 0.04, Some(DType::BFloat16))?;
            let dw = MxArray::random_normal(&[e, hidden, inter], 0.0, 0.04, Some(DType::BFloat16))?;
            MxArray::eval_arrays(&[&gw, &uw, &dw])?;
            let switch_glu = SwitchGLU {
                gate_proj: SwitchProj::Standard(SwitchLinear::from_weight(gw)),
                up_proj: SwitchProj::Standard(SwitchLinear::from_weight(uw)),
                down_proj: SwitchProj::Standard(SwitchLinear::from_weight(dw)),
            };
            let inputs: Vec<(i64, MxArray, MxArray, MxArray)> = [1i64, 2]
                .iter()
                .map(|&m| {
                    let x = MxArray::random_normal(&[m, hidden], 0.0, 0.5, Some(DType::BFloat16))?;
                    let shared_out =
                        MxArray::random_normal(&[m, hidden], 0.0, 0.2, Some(DType::BFloat16))?;
                    let shared_logits =
                        MxArray::random_normal(&[m, 1], 0.0, 0.5, Some(DType::BFloat16))?;
                    Ok((m, x, shared_out, shared_logits))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(inputs.len() * 3);
            for (_, x, so, sl) in &inputs {
                eval_refs.extend([x, so, sl]);
            }
            MxArray::eval_arrays(&eval_refs)?;
            mlx_core::array::synchronize_and_clear_cache();
            gpu_p0_spin(8)?;

            for (m, x, shared_out, shared_logits) in &inputs {
                assert!(switch_glu.supports_grouped_cuda(x, num_experts, top_k)?);

                let fused_us = bench_gpu_us(WARMUP, ITERS, || {
                    Ok(switch_glu
                        .forward_grouped_cuda(
                            x,
                            &router_w,
                            true,
                            shared_out,
                            shared_logits,
                            top_k,
                            true,
                        )?
                        .expect("BF16 fused CUDA MoE must succeed"))
                })?;
                let unfused_us = bench_gpu_us(WARMUP, ITERS, || {
                    unfused_qwen35_moe_bf16(
                        &switch_glu,
                        x,
                        &router_w_t,
                        shared_out,
                        shared_logits,
                        num_experts,
                        top_k,
                        true,
                    )
                })?;
                eprintln!(
                    "{:<34} {:>12.1} {:>12.1} {:>9.2}x",
                    format!("BF16 MoE MTP (M={m})"),
                    fused_us,
                    unfused_us,
                    unfused_us / fused_us
                );
            }
        }
        mlx_core::array::synchronize_and_clear_cache();

        // 3. NVFP4 MoE: M = 1, 2, 64
        {
            let (gw, gs) = {
                let w =
                    MxArray::random_normal(&[e, inter, hidden], 0.0, 0.04, Some(DType::BFloat16))?;
                quantize_nvfp4(&w, "bench_nvfp4_gate")?
            };
            let (uw, us) = {
                let w =
                    MxArray::random_normal(&[e, inter, hidden], 0.0, 0.04, Some(DType::BFloat16))?;
                quantize_nvfp4(&w, "bench_nvfp4_up")?
            };
            let (dw, ds) = {
                let w =
                    MxArray::random_normal(&[e, hidden, inter], 0.0, 0.04, Some(DType::BFloat16))?;
                quantize_nvfp4(&w, "bench_nvfp4_down")?
            };
            let switch_glu = SwitchGLU::new_quantized(
                QuantizedSwitchLinear::new(
                    gw,
                    gs,
                    None,
                    NVFP4_GROUP_SIZE,
                    NVFP4_BITS,
                    NVFP4_MODE.to_string(),
                ),
                QuantizedSwitchLinear::new(
                    uw,
                    us,
                    None,
                    NVFP4_GROUP_SIZE,
                    NVFP4_BITS,
                    NVFP4_MODE.to_string(),
                ),
                QuantizedSwitchLinear::new(
                    dw,
                    ds,
                    None,
                    NVFP4_GROUP_SIZE,
                    NVFP4_BITS,
                    NVFP4_MODE.to_string(),
                ),
            );
            let inputs: Vec<(i64, MxArray, MxArray, MxArray)> = [1i64, 2, 64]
                .iter()
                .map(|&m| {
                    let x = MxArray::random_normal(&[m, hidden], 0.0, 0.5, Some(DType::BFloat16))?;
                    let shared_out =
                        MxArray::random_normal(&[m, hidden], 0.0, 0.2, Some(DType::BFloat16))?;
                    let shared_logits =
                        MxArray::random_normal(&[m, 1], 0.0, 0.5, Some(DType::BFloat16))?;
                    Ok((m, x, shared_out, shared_logits))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(inputs.len() * 3);
            for (_, x, so, sl) in &inputs {
                eval_refs.extend([x, so, sl]);
            }
            MxArray::eval_arrays(&eval_refs)?;
            mlx_core::array::synchronize_and_clear_cache();
            gpu_p0_spin(8)?;

            for (m, x, shared_out, shared_logits) in &inputs {
                assert!(switch_glu.supports_grouped_cuda(x, num_experts, top_k)?);

                let fused_us = bench_gpu_us(WARMUP, ITERS, || {
                    Ok(switch_glu
                        .forward_grouped_cuda(
                            x,
                            &router_w,
                            true,
                            shared_out,
                            shared_logits,
                            top_k,
                            true,
                        )?
                        .expect("NVFP4 fused CUDA MoE must succeed"))
                })?;
                let unfused_us = bench_gpu_us(WARMUP, ITERS, || {
                    unfused_qwen35_moe_bf16(
                        &switch_glu,
                        x,
                        &router_w_t,
                        shared_out,
                        shared_logits,
                        num_experts,
                        top_k,
                        true,
                    )
                })?;
                eprintln!(
                    "{:<34} {:>12.1} {:>12.1} {:>9.2}x",
                    format!("NVFP4 MoE (M={m})"),
                    fused_us,
                    unfused_us,
                    unfused_us / fused_us
                );
            }
        }
        mlx_core::array::synchronize_and_clear_cache();

        // 4. MXFP8 QGateBlock q_proj: H=2048, n_heads=16, head_dim=256, T=1 & T=8
        {
            let num_heads = 16i32;
            let head_dim = 256i32;
            let hd = i64::from(num_heads) * i64::from(head_dim);
            let out_features = 2 * hd;

            let (w_packed, scales) = {
                let w = MxArray::random_normal(
                    &[out_features, hidden],
                    0.0,
                    0.04,
                    Some(DType::BFloat16),
                )?;
                quantize_mxfp8(&w, "bench_qgate_mxfp8")?
            };
            let unpermuted = QuantizedLinear::new(
                w_packed.clone(),
                scales.clone(),
                None,
                None,
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                MXFP8_MODE.to_string(),
            );
            let mut permuted = QuantizedLinear::new(
                w_packed,
                scales,
                None,
                None,
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                MXFP8_MODE.to_string(),
            );
            assert!(permuted.finalize_packed_q_gate_block(num_heads, head_dim)?);
            assert!(permuted.has_q_gate_block_layout());
            let inputs: Vec<(i64, MxArray)> = [1i64, 8]
                .iter()
                .map(|&t| {
                    let x =
                        MxArray::random_normal(&[1, t, hidden], 0.0, 0.5, Some(DType::BFloat16))?;
                    Ok((t, x))
                })
                .collect::<Result<Vec<_>>>()?;
            let eval_refs: Vec<&MxArray> = inputs.iter().map(|(_, x)| x).collect();
            MxArray::eval_arrays(&eval_refs)?;
            mlx_core::array::synchronize_and_clear_cache();
            gpu_p0_spin(8)?;

            for (t, x) in &inputs {
                let t = *t;
                let qgate_us = bench_gpu_pair_us(WARMUP, ITERS, || {
                    let flat = permuted.forward(x)?;
                    let qg = flat.split_sections(&[hd], 2)?;
                    let q = qg[0].reshape(&[1, t, i64::from(num_heads), i64::from(head_dim)])?;
                    Ok((q, qg[1].clone()))
                })?;
                let interleaved_us = bench_gpu_pair_us(WARMUP, ITERS, || {
                    let out = unpermuted.forward(x)?;
                    let per_head =
                        out.reshape(&[1, t, i64::from(num_heads), i64::from(head_dim * 2)])?;
                    let q = per_head.slice_axis(3, 0, i64::from(head_dim))?;
                    let g = per_head
                        .slice_axis(3, i64::from(head_dim), i64::from(head_dim * 2))?
                        .reshape(&[1, t, hd])?;
                    Ok((q, g))
                })?;
                eprintln!(
                    "{:<34} {:>12.1} {:>12.1} {:>9.2}x",
                    format!("MXFP8 QGateBlock q_proj (T={t})"),
                    qgate_us,
                    interleaved_us,
                    interleaved_us / qgate_us
                );
            }
        }
        mlx_core::array::synchronize_and_clear_cache();

        Ok(())
    }
}
