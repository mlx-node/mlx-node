use mlx_core::array::{DType, MxArray};
use mlx_core::moe::router::{
    RouterConfig, RoutingMode, TopKRouter, sigmoid_biased_topk_from_logits, topk_from_logits,
};

fn router(num_experts: usize, hidden: usize, top_k: usize, mode: RoutingMode) -> TopKRouter {
    let config = RouterConfig {
        num_experts,
        hidden,
        top_k,
        mode,
    };
    let weight = MxArray::random_normal(
        &[num_experts as i64, hidden as i64],
        0.0,
        0.02,
        Some(DType::Float32),
    )
    .expect("random_normal weight");
    let bias = MxArray::zeros(&[num_experts as i64], Some(DType::Float32)).expect("zeros bias");
    TopKRouter::new(config, weight, bias).expect("router new")
}

#[test]
fn test_route_shapes() {
    let r = router(
        8,
        4,
        2,
        RoutingMode::Qwen35 {
            renormalize_topk: true,
        },
    );
    let hidden = MxArray::random_normal(&[2, 3, 4], 0.0, 1.0, Some(DType::Float32))
        .expect("random_normal hidden");
    let (weights, indices) = r.route(&hidden).expect("route");

    let w_shape: Vec<i64> = weights.shape().expect("weights shape").as_ref().to_vec();
    let i_shape: Vec<i64> = indices.shape().expect("indices shape").as_ref().to_vec();
    assert_eq!(w_shape, vec![2, 3, 2]);
    assert_eq!(i_shape, vec![2, 3, 2]);
}

#[test]
fn test_route_gptoss_mode_no_renormalization() {
    // gpt-oss mode: softmax-over-top-k auto-normalizes, so per-token
    // weight sum must be ~1.0 with no explicit renormalization.
    let num_experts = 8usize;
    let top_k = 4usize;
    let r = router(num_experts, 4, top_k, RoutingMode::GptOss);
    let hidden = MxArray::random_normal(&[2, 3, 4], 0.0, 1.0, Some(DType::Float32))
        .expect("random_normal hidden");
    let (weights, _indices) = r.route(&hidden).expect("route");

    let sums = weights.sum(Some(&[-1]), Some(false)).expect("sum over -1");
    sums.eval();
    let flat = sums.to_float32().expect("to_float32");
    assert_eq!(flat.len(), 2 * 3);
    for (i, &v) in flat.iter().enumerate() {
        assert!(
            (v - 1.0).abs() < 1e-4,
            "gpt-oss row {} weight sum is {} (expected 1.0 +/- 1e-4)",
            i,
            v
        );
    }
}

#[test]
fn test_route_qwen35_renormalize_off_does_not_sum_to_one() {
    // Qwen35 mode without renormalization: weights are the top-k probs
    // of the full softmax distribution. Their sum equals the mass of
    // the top-k experts, which is < 1.0 unless top_k == num_experts.
    let num_experts = 16usize;
    let top_k = 4usize;
    let r = router(
        num_experts,
        8,
        top_k,
        RoutingMode::Qwen35 {
            renormalize_topk: false,
        },
    );
    let hidden = MxArray::random_normal(&[2, 3, 8], 0.0, 1.0, Some(DType::Float32))
        .expect("random_normal hidden");
    let (weights, _indices) = r.route(&hidden).expect("route");

    let sums = weights.sum(Some(&[-1]), Some(false)).expect("sum over -1");
    sums.eval();
    let flat = sums.to_float32().expect("to_float32");
    assert_eq!(flat.len(), 2 * 3);
    for (i, &v) in flat.iter().enumerate() {
        // Strictly less than 1.0 (some mass lives outside the top-k).
        // Also positive: softmax values are non-negative and at least
        // one entry is selected.
        assert!(
            v > 0.0 && v < 1.0 - 1e-6,
            "qwen35(renorm=false) row {} weight sum is {} (expected (0, 1))",
            i,
            v
        );
    }
}

#[test]
fn test_route_qwen35_renormalize_on_sums_to_one() {
    let num_experts = 8usize;
    let top_k = 2usize;
    let r = router(
        num_experts,
        4,
        top_k,
        RoutingMode::Qwen35 {
            renormalize_topk: true,
        },
    );
    let hidden = MxArray::random_normal(&[2, 3, 4], 0.0, 1.0, Some(DType::Float32))
        .expect("random_normal hidden");
    let (weights, _indices) = r.route(&hidden).expect("route");

    let sums = weights.sum(Some(&[-1]), Some(false)).expect("sum over -1");
    sums.eval();
    let flat = sums.to_float32().expect("to_float32");
    assert_eq!(flat.len(), 2 * 3);
    for (i, &v) in flat.iter().enumerate() {
        assert!(
            (v - 1.0).abs() < 1e-4,
            "qwen35(renorm=true) row {} weight sum is {} (expected 1.0 +/- 1e-4)",
            i,
            v
        );
    }
}

#[test]
fn test_route_indices_in_range() {
    let num_experts = 32usize;
    let top_k = 4usize;
    let hidden_dim = 8usize;
    let r = router(num_experts, hidden_dim, top_k, RoutingMode::GptOss);
    let hidden =
        MxArray::random_normal(&[4, 16, hidden_dim as i64], 0.0, 1.0, Some(DType::Float32))
            .expect("random_normal hidden");
    let (_weights, indices) = r.route(&hidden).expect("route");

    indices.eval();
    // argpartition returns Uint32 indices in MLX.
    let dtype = indices.dtype().expect("indices dtype");
    match dtype {
        DType::Uint32 => {
            let flat = indices.to_uint32().expect("to_uint32");
            let max_exclusive = num_experts as u32;
            for (i, &idx) in flat.iter().enumerate() {
                assert!(
                    idx < max_exclusive,
                    "index {} at pos {} is out of range [0, {})",
                    idx,
                    i,
                    max_exclusive
                );
            }
        }
        DType::Int32 => {
            let flat = indices.to_int32().expect("to_int32");
            let max_exclusive = num_experts as i32;
            for (i, &idx) in flat.iter().enumerate() {
                assert!(
                    idx >= 0 && idx < max_exclusive,
                    "index {} at pos {} is out of range [0, {})",
                    idx,
                    i,
                    max_exclusive
                );
            }
        }
        other => panic!("unexpected index dtype: {:?}", other),
    }
}

// ---------- topk_from_logits direct tests ----------
//
// These cover the shared helper's public contract (used by both
// `TopKRouter` and `Qwen3_5MoeSparseMoeBlock`) without going through
// the router's matmul. Shape: 2D `[N, num_experts]` logits in;
// `[N, top_k]` weights + indices out.

fn logits(n: i64, num_experts: i64) -> MxArray {
    MxArray::random_normal(&[n, num_experts], 0.0, 1.0, Some(DType::Float32))
        .expect("random_normal logits")
}

#[test]
fn test_topk_from_logits_shapes() {
    let num_experts = 8i32;
    let top_k = 3i32;
    let n: i64 = 7;
    let l = logits(n, num_experts as i64);
    let (weights, indices) = topk_from_logits(
        &l,
        num_experts,
        top_k,
        RoutingMode::Qwen35 {
            renormalize_topk: true,
        },
    )
    .expect("topk_from_logits");

    let w_shape: Vec<i64> = weights.shape().expect("weights shape").as_ref().to_vec();
    let i_shape: Vec<i64> = indices.shape().expect("indices shape").as_ref().to_vec();
    assert_eq!(w_shape, vec![n, top_k as i64]);
    assert_eq!(i_shape, vec![n, top_k as i64]);
}

#[test]
fn test_topk_from_logits_gptoss_sums_to_one() {
    let num_experts = 8i32;
    let top_k = 4i32;
    let n: i64 = 6;
    let l = logits(n, num_experts as i64);
    let (weights, _indices) =
        topk_from_logits(&l, num_experts, top_k, RoutingMode::GptOss).expect("topk_from_logits");

    let sums = weights.sum(Some(&[-1]), Some(false)).expect("sum over -1");
    sums.eval();
    let flat = sums.to_float32().expect("to_float32");
    assert_eq!(flat.len(), n as usize);
    for (i, &v) in flat.iter().enumerate() {
        assert!(
            (v - 1.0).abs() < 1e-4,
            "gpt-oss row {} weight sum is {} (expected 1.0 +/- 1e-4)",
            i,
            v
        );
    }
}

#[test]
fn test_topk_from_logits_qwen35_renorm_off_in_open_unit() {
    let num_experts = 16i32;
    let top_k = 4i32;
    let n: i64 = 6;
    let l = logits(n, num_experts as i64);
    let (weights, _indices) = topk_from_logits(
        &l,
        num_experts,
        top_k,
        RoutingMode::Qwen35 {
            renormalize_topk: false,
        },
    )
    .expect("topk_from_logits");

    let sums = weights.sum(Some(&[-1]), Some(false)).expect("sum over -1");
    sums.eval();
    let flat = sums.to_float32().expect("to_float32");
    assert_eq!(flat.len(), n as usize);
    for (i, &v) in flat.iter().enumerate() {
        assert!(
            v > 0.0 && v < 1.0 - 1e-6,
            "qwen35(renorm=false) row {} weight sum is {} (expected (0, 1))",
            i,
            v
        );
    }
}

#[test]
fn test_topk_from_logits_qwen35_renorm_on_sums_to_one() {
    let num_experts = 8i32;
    let top_k = 2i32;
    let n: i64 = 6;
    let l = logits(n, num_experts as i64);
    let (weights, _indices) = topk_from_logits(
        &l,
        num_experts,
        top_k,
        RoutingMode::Qwen35 {
            renormalize_topk: true,
        },
    )
    .expect("topk_from_logits");

    let sums = weights.sum(Some(&[-1]), Some(false)).expect("sum over -1");
    sums.eval();
    let flat = sums.to_float32().expect("to_float32");
    assert_eq!(flat.len(), n as usize);
    for (i, &v) in flat.iter().enumerate() {
        assert!(
            (v - 1.0).abs() < 1e-4,
            "qwen35(renorm=true) row {} weight sum is {} (expected 1.0 +/- 1e-4)",
            i,
            v
        );
    }
}

#[test]
fn test_topk_from_logits_indices_in_range() {
    let num_experts = 32i32;
    let top_k = 5i32;
    let n: i64 = 12;
    let l = logits(n, num_experts as i64);
    let (_weights, indices) =
        topk_from_logits(&l, num_experts, top_k, RoutingMode::GptOss).expect("topk_from_logits");
    indices.eval();
    let dtype = indices.dtype().expect("indices dtype");
    match dtype {
        DType::Uint32 => {
            let flat = indices.to_uint32().expect("to_uint32");
            let max_exclusive = num_experts as u32;
            for (i, &idx) in flat.iter().enumerate() {
                assert!(
                    idx < max_exclusive,
                    "index {} at pos {} is out of range [0, {})",
                    idx,
                    i,
                    max_exclusive
                );
            }
        }
        DType::Int32 => {
            let flat = indices.to_int32().expect("to_int32");
            let max_exclusive = num_experts;
            for (i, &idx) in flat.iter().enumerate() {
                assert!(
                    idx >= 0 && idx < max_exclusive,
                    "index {} at pos {} is out of range [0, {})",
                    idx,
                    i,
                    max_exclusive
                );
            }
        }
        other => panic!("unexpected index dtype: {:?}", other),
    }
}

#[test]
fn test_topk_from_logits_rejects_bad_top_k() {
    let l = logits(2, 4);
    // top_k > num_experts
    let r = topk_from_logits(&l, 4, 5, RoutingMode::GptOss);
    assert!(r.is_err(), "expected error when top_k > num_experts");
    // top_k = 0
    let r = topk_from_logits(&l, 4, 0, RoutingMode::GptOss);
    assert!(r.is_err(), "expected error when top_k == 0");
}

// ---------- sigmoid_biased_topk_from_logits direct tests ----------

#[test]
fn test_sigmoid_biased_topk_bias_selects_without_contaminating_weights() {
    // Logits favor experts 0 and 1, while a large bias on experts 2 and 3
    // flips top-2 selection to {2, 3}. Returned weights must be derived
    // from the UNBIASED sigmoid(logits) of experts {2, 3}.
    let l = MxArray::from_float32(&[2.0, 1.5, -1.0, -2.0], &[1, 4]).unwrap();
    let bias = MxArray::from_float32(&[0.0, 0.0, 5.0, 5.0], &[4]).unwrap();

    let (weights, indices) =
        sigmoid_biased_topk_from_logits(&l, Some(&bias), 2, 1e-6, 2.5, true, false).unwrap();
    weights.eval();
    indices.eval();
    let idx = indices.to_uint32().unwrap();
    let w = weights.to_float32().unwrap();

    let mut sorted_idx = idx.to_vec();
    sorted_idx.sort_unstable();
    assert_eq!(sorted_idx, vec![2, 3]);

    let sig = |z: f32| 1.0f32 / (1.0 + (-z).exp());
    let s2 = sig(-1.0);
    let s3 = sig(-2.0);
    let denom = s2 + s3 + 1e-6;
    for (&e, &got) in idx.iter().zip(w.iter()) {
        let expected = (if e == 2 { s2 } else { s3 }) / denom * 2.5;
        assert!(
            (got - expected).abs() < 1e-5,
            "expert {e}: got {got}, expected {expected}"
        );
    }
}

#[test]
fn test_sigmoid_biased_topk_deterministic_tie_break_prefers_lower_indices() {
    // All logits and biases equal -> deterministic tie-break must pick [0, 1].
    let l = MxArray::from_float32(&[0.0, 0.0, 0.0, 0.0], &[1, 4]).unwrap();
    let (weights, indices) =
        sigmoid_biased_topk_from_logits(&l, None, 2, 1e-20, 1.0, true, true).unwrap();
    weights.eval();
    indices.eval();
    assert_eq!(indices.to_uint32().unwrap().as_ref(), &[0, 1]);
    let w = weights.to_float32().unwrap();
    assert!((w[0] - 0.5).abs() < 1e-5);
    assert!((w[1] - 0.5).abs() < 1e-5);
}

#[test]
fn test_sigmoid_biased_topk_unnormalized_and_validation() {
    let l = MxArray::from_float32(&[0.0, 1.0, 2.0, -1.0], &[1, 4]).unwrap();
    let (weights, indices) =
        sigmoid_biased_topk_from_logits(&l, None, 2, 1e-6, 1.0, false, true).unwrap();
    weights.eval();
    indices.eval();
    assert_eq!(indices.to_uint32().unwrap().as_ref(), &[2, 1]);
    let sig = |z: f32| 1.0f32 / (1.0 + (-z).exp());
    let w = weights.to_float32().unwrap();
    assert!((w[0] - sig(2.0)).abs() < 1e-5);
    assert!((w[1] - sig(1.0)).abs() < 1e-5);

    assert!(sigmoid_biased_topk_from_logits(&l, None, 0, 1e-6, 1.0, true, false).is_err());
    assert!(sigmoid_biased_topk_from_logits(&l, None, 5, 1e-6, 1.0, true, false).is_err());
}

// ---------- RoutingMode::Qwen3Moe tests ----------

#[test]
fn test_topk_from_logits_qwen3_moe_renorm_on_and_off_bf16_vs_f32() {
    let num_experts = 16i32;
    let top_k = 4i32;
    let n = 5i64;
    // Deterministic spread logits across experts with varied magnitudes so
    // BF16 vs F32 softmax precision is genuinely exercised.
    let vals: Vec<f32> = (0..(n * num_experts as i64) as usize)
        .map(|i| ((i as f32) * 0.41).sin() * 3.0 + ((i % 7) as f32) * 0.25)
        .collect();
    let logits_bf16 = MxArray::from_float32(&vals, &[n, num_experts as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let logits_f32_from_bf16 = logits_bf16.astype(DType::Float32).unwrap();

    for renormalize_topk in [true, false] {
        let mode = RoutingMode::Qwen3Moe { renormalize_topk };
        let (w_from_bf16, idx_from_bf16) =
            topk_from_logits(&logits_bf16, num_experts, top_k, mode).unwrap();
        let (w_from_f32, idx_from_f32) =
            topk_from_logits(&logits_f32_from_bf16, num_experts, top_k, mode).unwrap();

        // Always emits Float32 routing weights even for BF16 input logits.
        assert_eq!(w_from_bf16.dtype().unwrap(), DType::Float32);
        assert_eq!(w_from_f32.dtype().unwrap(), DType::Float32);
        assert_eq!(w_from_bf16.shape().unwrap().as_ref(), &[n, top_k as i64]);

        // Upcasting BF16 inside Qwen3Moe must match passing pre-upcast F32
        // bit-for-bit.
        assert_eq!(
            idx_from_bf16.to_uint32().unwrap().as_ref(),
            idx_from_f32.to_uint32().unwrap().as_ref()
        );
        let wb = w_from_bf16.to_float32().unwrap();
        let wf = w_from_f32.to_float32().unwrap();
        assert_eq!(
            wb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            wf.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Check against direct F32 CPU softmax reference.
        let raw_f32 = logits_f32_from_bf16.to_float32().unwrap();
        let idx_u32 = idx_from_bf16.to_uint32().unwrap();
        for row in 0..n as usize {
            let row_logits = &raw_f32[row * num_experts as usize..(row + 1) * num_experts as usize];
            let max_l = row_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row_logits.iter().map(|&z| (z - max_l).exp()).collect();
            let denom: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&e| e / denom).collect();

            let row_idx = &idx_u32[row * top_k as usize..(row + 1) * top_k as usize];
            let row_w = &wb[row * top_k as usize..(row + 1) * top_k as usize];
            let raw_top_sum: f32 = row_idx.iter().map(|&e| probs[e as usize]).sum();
            let got_sum: f32 = row_w.iter().sum();

            if renormalize_topk {
                assert!(
                    (got_sum - 1.0).abs() < 1e-6,
                    "renorm=true row {row} sum={got_sum}"
                );
            } else {
                assert!(
                    got_sum > 0.0 && got_sum < 1.0 - 1e-5,
                    "renorm=false row {row} sum={got_sum}"
                );
            }

            for (&e, &got) in row_idx.iter().zip(row_w.iter()) {
                let expected = if renormalize_topk {
                    probs[e as usize] / raw_top_sum
                } else {
                    probs[e as usize]
                };
                assert!(
                    (got - expected).abs() < 1e-6,
                    "renorm={renormalize_topk} row {row} expert {e}: got {got}, expected {expected}"
                );
            }
        }
    }

    // Verify Qwen35 remains unchanged (keeps BF16 output dtype on BF16 input).
    let (w_q35, _) = topk_from_logits(
        &logits_bf16,
        num_experts,
        top_k,
        RoutingMode::Qwen35 {
            renormalize_topk: true,
        },
    )
    .unwrap();
    assert_eq!(w_q35.dtype().unwrap(), DType::BFloat16);

    // Invalid top_k rejected.
    assert!(
        topk_from_logits(
            &logits_bf16,
            num_experts,
            0,
            RoutingMode::Qwen3Moe {
                renormalize_topk: true
            }
        )
        .is_err()
    );
    assert!(
        topk_from_logits(
            &logits_bf16,
            num_experts,
            num_experts + 1,
            RoutingMode::Qwen3Moe {
                renormalize_topk: false
            }
        )
        .is_err()
    );
}
