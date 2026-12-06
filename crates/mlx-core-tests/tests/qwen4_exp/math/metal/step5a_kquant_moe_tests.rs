use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::kernels::qwen4::metal as km;
use mlx_core::models::qwen4_exp::math::metal::*;
use mlx_core::models::qwen4_exp::weights::Weight;
use std::collections::HashMap;
use std::sync::Arc;

fn xorshift(seed: u64) -> impl FnMut() -> u32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 32) as u32
    }
}

fn make_bank(
    experts: usize,
    n: usize,
    k: usize,
    mode: &str,
    next: &mut impl FnMut() -> u32,
) -> Arc<Weight> {
    let total_rows = experts * n;
    let (bits, group) = match mode {
        "q4k" => (4usize, 32i32),
        "q5k" => (5usize, 32i32),
        "q6k" => (6usize, 16i32),
        "affine" => (8usize, 32i32),
        other => panic!("unsupported test mode {other}"),
    };
    let w_cols = k * bits / 32;
    let words: Vec<u32> = (0..total_rows * w_cols).map(|_| next()).collect();
    let target_std = 1.0 / (k as f32).sqrt();
    let q_std = ((1u32 << bits) as f32) / 3.464;
    let q_mid = ((1u32 << bits) - 1) as f32 * 0.5;

    let (scales, biases) = match mode {
        "affine" => {
            let n_groups = total_rows * (k / 32);
            let mut s_vals = Vec::with_capacity(n_groups);
            let mut b_vals = Vec::with_capacity(n_groups);
            let base_s = target_std / q_std;
            for _ in 0..n_groups {
                let s = base_s * (0.5 + (next() % 100) as f32 / 100.0);
                let sf = half::f16::from_f32(s);
                let bf = half::f16::from_f32(-sf.to_f32() * q_mid);
                s_vals.push(sf.to_bits());
                b_vals.push(bf.to_bits());
            }
            (
                MxArray::from_float16(&s_vals, &[total_rows as i64, (k / 32) as i64]).unwrap(),
                MxArray::from_float16(&b_vals, &[total_rows as i64, (k / 32) as i64]).unwrap(),
            )
        }
        "q4k" | "q5k" => {
            let base_d = target_std / (q_std * 8.0);
            let n_groups = total_rows * (k / 32);
            let mut sm_vals = Vec::with_capacity(n_groups * 2);
            for _ in 0..n_groups {
                let sc = (next() % 15 + 1) as u8;
                sm_vals.push(sc);
                sm_vals.push(sc);
            }
            let n_super = total_rows * (k / 256);
            let mut dm_vals = Vec::with_capacity(n_super * 2);
            for _ in 0..n_super {
                let d = base_d * (0.5 + (next() % 100) as f32 / 100.0);
                let df = half::f16::from_f32(d);
                let dmin = half::f16::from_f32(df.to_f32() * q_mid);
                dm_vals.push(df.to_bits());
                dm_vals.push(dmin.to_bits());
            }
            (
                MxArray::from_uint8(&sm_vals, &[total_rows as i64, (k / 16) as i64]).unwrap(),
                MxArray::from_float16(&dm_vals, &[total_rows as i64, (k / 128) as i64]).unwrap(),
            )
        }
        "q6k" => {
            // Q6_K: signed int8 sub-scales (group=16) and float16 super-scale d (sb=256).
            // Exercise both negative and positive int8 sub-scales!
            let base_d = target_std / (q_std * 8.0);
            let n_groups = total_rows * (k / 16);
            let mut sc_vals = Vec::with_capacity(n_groups);
            for _ in 0..n_groups {
                let raw = (next() % 31) as i8 - 15;
                sc_vals.push(if raw == 0 { 1i8 } else { raw });
            }
            let n_super = total_rows * (k / 256);
            let mut d_vals = Vec::with_capacity(n_super);
            for _ in 0..n_super {
                let d = base_d * (0.5 + (next() % 100) as f32 / 100.0);
                d_vals.push(half::f16::from_f32(d).to_bits());
            }
            (
                MxArray::from_int8(&sc_vals, &[total_rows as i64, (k / 16) as i64]).unwrap(),
                MxArray::from_float16(&d_vals, &[total_rows as i64, (k / 256) as i64]).unwrap(),
            )
        }
        _ => unreachable!(),
    };

    Arc::new(Weight {
        values: MxArray::from_uint32(&words, &[total_rows as i64, w_cols as i64]).unwrap(),
        dense_bf16: None,
        scales: Some(scales),
        biases: Some(biases),
        group,
        bits: bits as i32,
        mode: mode.into(),
        q8_symmetric_128: false,
        qlinear: None,
    })
}

fn dequant_slice(w: &Weight, row_start: usize, row_count: usize) -> MxArray {
    let s = w.scales.as_ref().unwrap();
    let b = w.biases.as_ref().unwrap();
    let end = (row_start + row_count) as i64;
    let start = row_start as i64;
    let sub = Weight {
        values: w.values.slice_axis(0, start, end).unwrap(),
        dense_bf16: None,
        scales: Some(s.slice_axis(0, start, end).unwrap()),
        biases: Some(b.slice_axis(0, start, end).unwrap()),
        group: w.group,
        bits: w.bits,
        mode: w.mode.clone(),
        q8_symmetric_128: w.q8_symmetric_128,
        qlinear: None,
    };
    sub.dense().unwrap().astype(DType::Float32).unwrap()
}

/// Reference FP32 MoE computation using MLX `mlx_dequantize` + FP32 matmul +
/// SwiGLU + weighted combine + sigmoid-gated shared expert.
#[allow(clippy::too_many_arguments)]
fn reference_moe(
    x: &MxArray,
    selected: &[u32],
    scores_f32: &[f32],
    shared_gate_f32: &[f32],
    banks: &[Arc<Weight>; 3],
    experts: usize,
    top_k: usize,
    h: usize,
    inter: usize,
    dense_cache: &mut HashMap<u32, (MxArray, MxArray, MxArray)>,
    shared_dense: &(MxArray, MxArray, MxArray),
) -> Vec<f32> {
    let rows = x.shape_at(1).unwrap() as usize;
    let x_f32 = x
        .reshape(&[rows as i64, h as i64])
        .unwrap()
        .astype(DType::Float32)
        .unwrap();
    let x_host = x_f32.to_float32().unwrap();

    // Pre-dequantize only the active experts used in `selected`.
    for &e in selected {
        let eu = e as usize;
        if eu < experts && !dense_cache.contains_key(&e) {
            let g = dequant_slice(&banks[0], eu * inter, inter);
            let u = dequant_slice(&banks[1], eu * inter, inter);
            let d = dequant_slice(&banks[2], eu * h, h);
            dense_cache.insert(e, (g, u, d));
        }
    }

    // Compute shared expert output in one batch: [rows, h].
    let sg = x_f32
        .matmul(&shared_dense.0.transpose(None).unwrap())
        .unwrap();
    let su = x_f32
        .matmul(&shared_dense.1.transpose(None).unwrap())
        .unwrap();
    let s_hid = mlx_core::models::qwen4_exp::math::swiglu(&sg, &su).unwrap();
    let s_out = s_hid
        .matmul(&shared_dense.2.transpose(None).unwrap())
        .unwrap()
        .to_float32()
        .unwrap();

    let mut out = vec![0.0f32; rows * h];
    // Group token-slots by expert for fast batched reference matmuls.
    let mut by_expert: HashMap<u32, Vec<(usize, f32)>> = HashMap::new();
    for row in 0..rows {
        for slot in 0..top_k {
            let idx = row * top_k + slot;
            let e = selected[idx];
            if (e as usize) < experts {
                by_expert.entry(e).or_default().push((row, scores_f32[idx]));
            }
        }
    }
    for (e, uses) in by_expert {
        let (gw, uw, dw) = &dense_cache[&e];
        let mut ex_in = Vec::with_capacity(uses.len() * h);
        for &(row, _) in &uses {
            ex_in.extend_from_slice(&x_host[row * h..(row + 1) * h]);
        }
        let xi = MxArray::from_float32(&ex_in, &[uses.len() as i64, h as i64]).unwrap();
        let g = xi.matmul(&gw.transpose(None).unwrap()).unwrap();
        let u = xi.matmul(&uw.transpose(None).unwrap()).unwrap();
        let hid = mlx_core::models::qwen4_exp::math::swiglu(&g, &u).unwrap();
        let proj = hid
            .matmul(&dw.transpose(None).unwrap())
            .unwrap()
            .to_float32()
            .unwrap();
        for (k_idx, &(row, w)) in uses.iter().enumerate() {
            let src = &proj[k_idx * h..(k_idx + 1) * h];
            let dst = &mut out[row * h..(row + 1) * h];
            for c in 0..h {
                dst[c] += src[c] * w;
            }
        }
    }
    for row in 0..rows {
        let sig = 1.0f32 / (1.0f32 + (-shared_gate_f32[row]).exp());
        let dst = &mut out[row * h..(row + 1) * h];
        let srow = &s_out[row * h..(row + 1) * h];
        for c in 0..h {
            dst[c] += sig * srow[c];
        }
    }
    out
}

fn fmt_id(mode: &str) -> i32 {
    match mode {
        "q4k" => km::PREFILL_MOE_FMT_Q4K,
        "q5k" => km::PREFILL_MOE_FMT_Q5K,
        "q6k" => km::PREFILL_MOE_FMT_Q6K,
        "affine" => km::PREFILL_MOE_FMT_AFFINE_Q8_G32,
        other => panic!("unexpected mode {other}"),
    }
}

fn assert_close(got: &MxArray, want: &[f32], what: &str) {
    let got_f = got.astype(DType::Float32).unwrap().to_float32().unwrap();
    assert_eq!(got_f.len(), want.len(), "{what}: length mismatch");
    let max_mag = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let mut max_diff = 0.0f32;
    let mut worst = 0usize;
    for (i, (&g, &w)) in got_f.iter().zip(want.iter()).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{what}: non-finite at {i}: g={g} w={w}"
        );
        let d = (g - w).abs();
        if d > max_diff {
            max_diff = d;
            worst = i;
        }
    }
    // BF16 has 7-bit mantissa (~0.78% relative step) + intermediate BF16 SwiGLU rounding.
    let tol = (max_mag * 0.025).max(0.0625);
    assert!(
        max_diff <= tol,
        "{what}: max_abs_diff={max_diff:.5} > tol={tol:.5} (max_mag={max_mag:.4}, worst[{worst}]: got={} want={})",
        got_f[worst],
        want[worst]
    );
}

#[test]
fn qwen4_35b_a3b_kquant_grouped_and_prefill_moe_parity() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 256;
    const TOP_K: usize = 8;

    let mut next = xorshift(0x35b0_a3b1_5a5a);
    // Active expert subset spread across all 256 experts (including boundaries 0, 1, 127, 255).
    let active_pool: [u32; 20] = [
        0, 1, 2, 7, 15, 31, 32, 63, 64, 95, 127, 128, 159, 191, 192, 223, 240, 253, 254, 255,
    ];

    // Shared Q8_0 bank (reused across all format combos).
    let shared = [
        make_bank(1, I, H, "affine", &mut next),
        make_bank(1, I, H, "affine", &mut next),
        make_bank(1, H, I, "affine", &mut next),
    ];
    let shared_dense = (
        dequant_slice(&shared[0], 0, I),
        dequant_slice(&shared[1], 0, I),
        dequant_slice(&shared[2], 0, H),
    );

    let format_pairs = [
        ("q4k", "q5k"),
        ("q4k", "q6k"),
        ("q5k", "q6k"),
        ("q6k", "q6k"),
        ("q4k", "q4k"),
    ];

    for (gu_mode, dn_mode) in format_pairs {
        let banks = [
            make_bank(E, I, H, gu_mode, &mut next),
            make_bank(E, I, H, gu_mode, &mut next),
            make_bank(E, H, I, dn_mode, &mut next),
        ];
        let mut dense_cache: HashMap<u32, (MxArray, MxArray, MxArray)> = HashMap::new();

        // 1. Qwen4GroupedMoe: M = 1 (single-row entry!), 3 (COL), 8 (NAX mixed), 16 (NAX full)
        for m in [1usize, 3, 8, 16] {
            let x_vals: Vec<f32> = (0..m * H)
                .map(|_| ((next() % 201) as f32 - 100.0) * 0.01)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, m as i64, H as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let mut selected = vec![0u32; m * TOP_K];
            for row in 0..m {
                // Slot 0: hot expert 0 (hits all M rows -> NAX tile when M>=5).
                // Slot 1: expert 255 (hits min(M, 5) rows -> NAX tile when M>=5).
                // Slot 2: expert 127 (hits min(M, 2) rows -> SIMD light tile when M>=5).
                selected[row * TOP_K] = active_pool[0];
                selected[row * TOP_K + 1] = if row < 5 {
                    active_pool[19]
                } else {
                    active_pool[(row * 3 + 1) % active_pool.len()]
                };
                selected[row * TOP_K + 2] = if row < 2 {
                    active_pool[10]
                } else {
                    active_pool[(row * 5 + 2) % active_pool.len()]
                };
                for slot in 3..TOP_K {
                    selected[row * TOP_K + slot] =
                        active_pool[(row * 7 + slot * 3) % active_pool.len()];
                }
            }
            if m >= 3 {
                // Missing-slot sentinel `id == E` (256)
                selected[TOP_K + TOP_K - 1] = E as u32;
            }
            let ids = MxArray::from_uint32(&selected, &[(m * TOP_K) as i64]).unwrap();
            let raw_scores: Vec<f32> = (0..m * TOP_K)
                .map(|_| (next() % 19 + 1) as f32 * 0.01)
                .collect();
            let scores = MxArray::from_float32(&raw_scores, &[1, m as i64, TOP_K as i64]).unwrap();
            let gates: Vec<f32> = (0..m)
                .map(|r| {
                    if r == 0 {
                        -6.84375
                    } else {
                        ((next() % 128) as f32 - 64.0) * 0.05
                    }
                })
                .collect();
            let shared_gate = MxArray::from_float32(&gates, &[1, m as i64, 1])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let want = reference_moe(
                &x,
                &selected,
                &raw_scores,
                &gates,
                &banks,
                E,
                TOP_K,
                H,
                I,
                &mut dense_cache,
                &shared_dense,
            );

            for score_dt in [DType::Float32, DType::BFloat16] {
                let scores_arg = if score_dt == DType::Float32 {
                    scores.clone()
                } else {
                    scores.astype(DType::BFloat16).unwrap()
                };
                let got = if m == 1 {
                    routed_shared_experts(
                        &x,
                        &ids,
                        &scores_arg,
                        &banks,
                        &shared,
                        &shared_gate,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!(
                            "routed_shared_experts declined H={H}, I={I}, E={E}, top_k={TOP_K}, gu={gu_mode}, dn={dn_mode}"
                        )
                    })
                } else {
                    rows::routed_shared_experts(
                        &x,
                        &ids,
                        &scores_arg,
                        &banks,
                        &shared,
                        &shared_gate,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!(
                            "rows::routed_shared_experts declined M={m}, gu={gu_mode}, dn={dn_mode}"
                        )
                    })
                };
                assert_eq!(*got.shape().unwrap(), [1, m as i64, H as i64]);
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_close(
                    &got,
                    &want,
                    &format!("Qwen4GroupedMoe gu={gu_mode} dn={dn_mode} scores={score_dt:?} M={m}"),
                );
            }
        }

        // 2. Qwen4PrefillMoe: M = 40 (33..=63 range!) and M = 64
        for m in [40usize, 64] {
            let x_vals: Vec<f32> = (0..m * H)
                .map(|_| ((next() % 201) as f32 - 100.0) * 0.01)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, m as i64, H as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let mut selected = vec![0u32; m * TOP_K];
            for row in 0..m {
                // Mix heavy (>=32 hits), medium (9..16 hits), and cold (1..2 hits) experts!
                selected[row * TOP_K] = active_pool[0];
                selected[row * TOP_K + 1] = if row < 12 {
                    active_pool[19]
                } else {
                    active_pool[1 + (row % 8)]
                };
                selected[row * TOP_K + 2] = if row < 2 {
                    active_pool[11]
                } else {
                    active_pool[1 + ((row * 3) % 8)]
                };
                for slot in 3..TOP_K {
                    selected[row * TOP_K + slot] = active_pool[1 + ((row * 5 + slot * 3) % 10)];
                }
            }
            let ids = MxArray::from_uint32(&selected, &[(m * TOP_K) as i64]).unwrap();
            let raw_scores: Vec<f32> = (0..m * TOP_K)
                .map(|_| (next() % 19 + 1) as f32 * 0.01)
                .collect();
            let scores = MxArray::from_float32(&raw_scores, &[1, (m * TOP_K) as i64, 1]).unwrap();
            let gates: Vec<f32> = (0..m)
                .map(|r| {
                    if r == 0 {
                        -6.84375
                    } else {
                        ((next() % 128) as f32 - 64.0) * 0.05
                    }
                })
                .collect();
            let shared_gate = MxArray::from_float32(&gates, &[1, m as i64, 1])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let want = reference_moe(
                &x,
                &selected,
                &raw_scores,
                &gates,
                &banks,
                E,
                TOP_K,
                H,
                I,
                &mut dense_cache,
                &shared_dense,
            );

            let args = km::PrefillMoeFusedInputs {
                x: &x,
                route_indices: &ids,
                route_weights: &scores,
                slot_table: None,
                routed_gate_w: &banks[0].values,
                routed_gate_s: banks[0].scales.as_ref().unwrap(),
                routed_gate_b: banks[0].biases.as_ref(),
                routed_up_w: Some(&banks[1].values),
                routed_up_s: banks[1].scales.as_ref(),
                routed_up_b: banks[1].biases.as_ref(),
                routed_down_w: &banks[2].values,
                routed_down_s: banks[2].scales.as_ref().unwrap(),
                routed_down_b: banks[2].biases.as_ref(),
                shared: Some(km::PrefillMoeSharedInputs {
                    gate_w: &shared[0].values,
                    gate_s: shared[0].scales.as_ref().unwrap(),
                    gate_b: shared[0].biases.as_ref(),
                    up_w: Some(&shared[1].values),
                    up_s: shared[1].scales.as_ref(),
                    up_b: shared[1].biases.as_ref(),
                    down_w: &shared[2].values,
                    down_s: shared[2].scales.as_ref().unwrap(),
                    down_b: shared[2].biases.as_ref(),
                    shared_gate_logit: Some(&shared_gate),
                    gu_fmt: km::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                    dn_fmt: km::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                }),
                num_experts: E,
                top_k: TOP_K,
                routed_gu_fmt: fmt_id(gu_mode),
                routed_dn_fmt: fmt_id(dn_mode),
            };
            let got = km::prefill_moe_fused(&args).unwrap().unwrap_or_else(|| {
                panic!("prefill_moe_fused declined M={m}, gu={gu_mode}, dn={dn_mode}")
            });
            assert_eq!(*got.shape().unwrap(), [1, m as i64, H as i64]);
            assert_eq!(got.dtype().unwrap(), DType::BFloat16);
            assert_close(
                &got,
                &want,
                &format!("Qwen4PrefillMoe gu={gu_mode} dn={dn_mode} M={m}"),
            );
        }
    }
}

fn tile_bank_3d(bank: &Weight, experts: usize, n: usize, k: usize) -> Arc<Weight> {
    let tiles = (experts * n / 64) as i64;
    let bits = bank.bits as i64;
    let b_per_sb = if bank.mode == "q6k" { 1i64 } else { 2i64 };
    let values = mlx_core::models::quant_dispatch::kquant_tile_rows(&bank.values, bits)
        .unwrap()
        .reshape(&[tiles, (k / 32) as i64, 64 * bits])
        .unwrap();
    let scales =
        mlx_core::models::quant_dispatch::kquant_tile_rows(bank.scales.as_ref().unwrap(), 16)
            .unwrap()
            .reshape(&[tiles, (k / 256) as i64, 64 * 16])
            .unwrap();
    let biases =
        mlx_core::models::quant_dispatch::kquant_tile_rows(bank.biases.as_ref().unwrap(), b_per_sb)
            .unwrap()
            .reshape(&[tiles, (k / 256) as i64, 64 * b_per_sb])
            .unwrap();
    Arc::new(Weight {
        values,
        dense_bf16: None,
        scales: Some(scales),
        biases: Some(biases),
        group: bank.group,
        bits: bank.bits,
        mode: bank.mode.clone(),
        q8_symmetric_128: false,
        qlinear: None,
    })
}

/// 3D `Tiled64` execution parity covering `("q6k", "q6k")`, `("q5k", "q6k")`,
/// and `("q4k", "q5k")` at `H=2048, I=512, E=256, top_k=8` across:
/// - `M ∈ {1, 2, 3, 4, 8, 12, 16}` via `Qwen4GroupedMoe` (exercising BOTH
///   `col_*_t64_run` at `M = 1, 2, 3` with `nax_min_rows = 4` AND
///   `nax_*_m16_unified` with `gu_t64 = true, dn_t64 = true` at `M = 4..=16`,
///   including 1/2/3/4+ rows per expert and missing-slot sentinel `E`)
/// - `M ∈ {40, 64}` via `Qwen4PrefillMoe` (`prefill_moe_fused` with 3D `Tiled64`)
#[test]
fn qwen4_35b_a3b_kquant_tiled64_grouped_and_prefill_moe_parity() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 256;
    const TOP_K: usize = 8;

    let mut next = xorshift(0x711e_d640_35b1);
    let active_pool: [u32; 20] = [
        0, 1, 2, 7, 15, 31, 32, 63, 64, 95, 127, 128, 159, 191, 192, 223, 240, 253, 254, 255,
    ];

    let shared = [
        make_bank(1, I, H, "affine", &mut next),
        make_bank(1, I, H, "affine", &mut next),
        make_bank(1, H, I, "affine", &mut next),
    ];
    let shared_dense = (
        dequant_slice(&shared[0], 0, I),
        dequant_slice(&shared[1], 0, I),
        dequant_slice(&shared[2], 0, H),
    );

    for (gu_mode, dn_mode) in [("q6k", "q6k"), ("q5k", "q6k"), ("q4k", "q5k")] {
        let rm_banks = [
            make_bank(E, I, H, gu_mode, &mut next),
            make_bank(E, I, H, gu_mode, &mut next),
            make_bank(E, H, I, dn_mode, &mut next),
        ];
        let t64_banks = [
            tile_bank_3d(&rm_banks[0], E, I, H),
            tile_bank_3d(&rm_banks[1], E, I, H),
            tile_bank_3d(&rm_banks[2], E, H, I),
        ];
        let mut dense_cache: HashMap<u32, (MxArray, MxArray, MxArray)> = HashMap::new();

        // 1. Qwen4GroupedMoe across COL (M = 1, 2, 3) and NAX (M = 4, 8, 12, 16).
        for m in [1usize, 2, 3, 4, 8, 12, 16] {
            let x_vals: Vec<f32> = (0..m * H)
                .map(|_| ((next() % 201) as f32 - 100.0) * 0.01)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, m as i64, H as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let mut selected = vec![0u32; m * TOP_K];
            for row in 0..m {
                // Slot 0: hot expert 0 (all M rows -> 4..16 NAX tile when M >= 4).
                // Slot 1: expert 255 (min(M, 3) rows -> SIMD n_rows=3 tile when M >= 4).
                // Slot 2: expert 127 (min(M, 2) rows -> SIMD n_rows=2 tile).
                // Slot 3: expert 64 on row 0 only (SIMD n_rows=1 tile).
                selected[row * TOP_K] = active_pool[0];
                selected[row * TOP_K + 1] = if row < 3 {
                    active_pool[19]
                } else {
                    active_pool[3 + ((row * 3 + 1) % (active_pool.len() - 4))]
                };
                selected[row * TOP_K + 2] = if row < 2 {
                    active_pool[10]
                } else {
                    active_pool[3 + ((row * 5 + 2) % (active_pool.len() - 4))]
                };
                selected[row * TOP_K + 3] = if row == 0 {
                    active_pool[8]
                } else {
                    active_pool[3 + ((row * 7 + 3) % (active_pool.len() - 4))]
                };
                for slot in 4..TOP_K {
                    selected[row * TOP_K + slot] =
                        active_pool[3 + ((row * 7 + slot * 3) % (active_pool.len() - 4))];
                }
            }
            if m >= 3 {
                // Missing-slot sentinel `id == E` (256).
                selected[TOP_K + TOP_K - 1] = E as u32;
            }
            let ids = MxArray::from_uint32(&selected, &[(m * TOP_K) as i64]).unwrap();
            let raw_scores: Vec<f32> = (0..m * TOP_K)
                .map(|_| (next() % 19 + 1) as f32 * 0.01)
                .collect();
            let scores = MxArray::from_float32(&raw_scores, &[1, m as i64, TOP_K as i64]).unwrap();
            let gates: Vec<f32> = (0..m)
                .map(|r| {
                    if r == 0 {
                        -6.84375
                    } else {
                        ((next() % 128) as f32 - 64.0) * 0.05
                    }
                })
                .collect();
            let shared_gate = MxArray::from_float32(&gates, &[1, m as i64, 1])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let want = reference_moe(
                &x,
                &selected,
                &raw_scores,
                &gates,
                &rm_banks,
                E,
                TOP_K,
                H,
                I,
                &mut dense_cache,
                &shared_dense,
            );

            for score_dt in [DType::Float32, DType::BFloat16] {
                let scores_arg = if score_dt == DType::Float32 {
                    scores.clone()
                } else {
                    scores.astype(DType::BFloat16).unwrap()
                };
                let got = if m == 1 {
                    routed_shared_experts(
                        &x,
                        &ids,
                        &scores_arg,
                        &t64_banks,
                        &shared,
                        &shared_gate,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!(
                            "Tiled64 routed_shared_experts declined M=1, gu={gu_mode}, dn={dn_mode}"
                        )
                    })
                } else {
                    rows::routed_shared_experts(
                        &x,
                        &ids,
                        &scores_arg,
                        &t64_banks,
                        &shared,
                        &shared_gate,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!(
                            "Tiled64 rows::routed_shared_experts declined M={m}, gu={gu_mode}, dn={dn_mode}"
                        )
                    })
                };
                assert_eq!(*got.shape().unwrap(), [1, m as i64, H as i64]);
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_close(
                    &got,
                    &want,
                    &format!(
                        "Tiled64 Qwen4GroupedMoe gu={gu_mode} dn={dn_mode} scores={score_dt:?} M={m}"
                    ),
                );
            }
        }

        // 2. Qwen4PrefillMoe with 3D Tiled64 routed banks: M = 40, 64.
        for m in [40usize, 64] {
            let x_vals: Vec<f32> = (0..m * H)
                .map(|_| ((next() % 201) as f32 - 100.0) * 0.01)
                .collect();
            let x = MxArray::from_float32(&x_vals, &[1, m as i64, H as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let mut selected = vec![0u32; m * TOP_K];
            for row in 0..m {
                selected[row * TOP_K] = active_pool[0];
                selected[row * TOP_K + 1] = if row < 12 {
                    active_pool[19]
                } else {
                    active_pool[1 + (row % 8)]
                };
                selected[row * TOP_K + 2] = if row < 2 {
                    active_pool[11]
                } else {
                    active_pool[1 + ((row * 3) % 8)]
                };
                for slot in 3..TOP_K {
                    selected[row * TOP_K + slot] = active_pool[1 + ((row * 5 + slot * 3) % 10)];
                }
            }
            let ids = MxArray::from_uint32(&selected, &[(m * TOP_K) as i64]).unwrap();
            let raw_scores: Vec<f32> = (0..m * TOP_K)
                .map(|_| (next() % 19 + 1) as f32 * 0.01)
                .collect();
            let scores = MxArray::from_float32(&raw_scores, &[1, (m * TOP_K) as i64, 1]).unwrap();
            let gates: Vec<f32> = (0..m)
                .map(|r| {
                    if r == 0 {
                        -6.84375
                    } else {
                        ((next() % 128) as f32 - 64.0) * 0.05
                    }
                })
                .collect();
            let shared_gate = MxArray::from_float32(&gates, &[1, m as i64, 1])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let want = reference_moe(
                &x,
                &selected,
                &raw_scores,
                &gates,
                &rm_banks,
                E,
                TOP_K,
                H,
                I,
                &mut dense_cache,
                &shared_dense,
            );

            let args = km::PrefillMoeFusedInputs {
                x: &x,
                route_indices: &ids,
                route_weights: &scores,
                slot_table: None,
                routed_gate_w: &t64_banks[0].values,
                routed_gate_s: t64_banks[0].scales.as_ref().unwrap(),
                routed_gate_b: t64_banks[0].biases.as_ref(),
                routed_up_w: Some(&t64_banks[1].values),
                routed_up_s: t64_banks[1].scales.as_ref(),
                routed_up_b: t64_banks[1].biases.as_ref(),
                routed_down_w: &t64_banks[2].values,
                routed_down_s: t64_banks[2].scales.as_ref().unwrap(),
                routed_down_b: t64_banks[2].biases.as_ref(),
                shared: Some(km::PrefillMoeSharedInputs {
                    gate_w: &shared[0].values,
                    gate_s: shared[0].scales.as_ref().unwrap(),
                    gate_b: shared[0].biases.as_ref(),
                    up_w: Some(&shared[1].values),
                    up_s: shared[1].scales.as_ref(),
                    up_b: shared[1].biases.as_ref(),
                    down_w: &shared[2].values,
                    down_s: shared[2].scales.as_ref().unwrap(),
                    down_b: shared[2].biases.as_ref(),
                    shared_gate_logit: Some(&shared_gate),
                    gu_fmt: km::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                    dn_fmt: km::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                }),
                num_experts: E,
                top_k: TOP_K,
                routed_gu_fmt: fmt_id(gu_mode),
                routed_dn_fmt: fmt_id(dn_mode),
            };
            let got = km::prefill_moe_fused(&args).unwrap().unwrap_or_else(|| {
                panic!("Tiled64 prefill_moe_fused declined M={m}, gu={gu_mode}, dn={dn_mode}")
            });
            assert_eq!(*got.shape().unwrap(), [1, m as i64, H as i64]);
            assert_eq!(got.dtype().unwrap(), DType::BFloat16);
            assert_close(
                &got,
                &want,
                &format!("Tiled64 Qwen4PrefillMoe gu={gu_mode} dn={dn_mode} M={m}"),
            );
        }
    }
}
