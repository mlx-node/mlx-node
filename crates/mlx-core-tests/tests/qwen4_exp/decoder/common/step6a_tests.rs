use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::decoder::*;

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn err_stats(got: &[f32], expected: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), expected.len());
    let mut max_abs = 0.0f32;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    for (&a, &b) in got.iter().zip(expected.iter()) {
        assert!(a.is_finite(), "non-finite got value: {a}");
        assert!(b.is_finite(), "non-finite ref value: {b}");
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_sq_err += (d as f64) * (d as f64);
        sum_sq_ref += (b as f64) * (b as f64);
    }
    let rel_l2 = if sum_sq_ref > 0.0 {
        (sum_sq_err / sum_sq_ref).sqrt() as f32
    } else {
        max_abs
    };
    (max_abs, rel_l2)
}

#[test]
fn step6a_gdn_chunked_wy_nax_parity() {
    use mlx_core::kernels::qwen4::metal as km;
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let eps: f32 = 1e-6;
    let kd: usize = 128;
    let dv: usize = 128;

    for (hk, hv, tiled_heads, sigmoid_gate, ab_bf16) in [
        (16usize, 32usize, true, true, true),
        (16usize, 48usize, true, true, true),
        (16usize, 32usize, false, false, false),
        (16usize, 48usize, false, true, false),
    ] {
        let width = (2 * hk + hv) * kd;
        let v_width = hv * dv;
        let conv_w =
            MxArray::from_float32(&det_f32(width * 4, 11, 0.25), &[width as i64, 4]).unwrap();
        // Realistic negative decay scales spanning [-5.0, -0.001].
        let scale_vals: Vec<f32> = (0..hv)
            .map(|h| {
                let frac = (h as f32) / ((hv - 1).max(1) as f32);
                -(0.001f32 * (5000.0f32).powf(frac))
            })
            .collect();
        let scale = MxArray::from_float32(&scale_vals, &[hv as i64]).unwrap();
        let dt = MxArray::from_float32(&det_f32(hv, 23, 0.5), &[hv as i64]).unwrap();
        let norm_w = MxArray::from_float32(
            &det_f32(dv, 29, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
            &[dv as i64],
        )
        .unwrap();
        // Large non-zero initial state S_0 (amplitude ~3.0) + non-zero conv history.
        let state_0 = MxArray::from_float32(
            &det_f32(hv * dv * kd, 37, 3.0),
            &[1, hv as i64, dv as i64, kd as i64],
        )
        .unwrap();
        let hist_0 = MxArray::from_float32(&det_f32(3 * width, 41, 0.4), &[3, width as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let lengths: &[usize] = if tiled_heads && sigmoid_gate {
            &[64, 100, 137, 512, 1024]
        } else {
            &[64, 137]
        };
        for &t in lengths {
            let qkv = MxArray::from_float32(
                &det_f32(t * width, 101 + t as u64, 0.5),
                &[1, t as i64, width as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let z = MxArray::from_float32(
                &det_f32(t * v_width, 131 + t as u64, 0.5),
                &[1, t as i64, v_width as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let a_raw = MxArray::from_float32(
                &det_f32(t * hv, 151 + t as u64, 1.0),
                &[1, t as i64, hv as i64],
            )
            .unwrap();
            let b_raw = MxArray::from_float32(
                &det_f32(t * hv, 173 + t as u64, 1.5),
                &[1, t as i64, hv as i64],
            )
            .unwrap();
            let a = if ab_bf16 {
                a_raw.astype(DType::BFloat16).unwrap()
            } else {
                a_raw
            };
            let b = if ab_bf16 {
                b_raw.astype(DType::BFloat16).unwrap()
            } else {
                b_raw
            };

            let (nax_y, nax_s, nax_h) = {
                let res = km::gdn_prefill_fused(
                    &qkv,
                    &z,
                    &a,
                    &b,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    Some(&state_0),
                    Some(&hist_0),
                    eps,
                    tiled_heads,
                    sigmoid_gate,
                )
                .unwrap()
                .expect("gdn_prefill_fused NAX must succeed");
                res.0.eval();
                res.1.eval();
                res.2.eval();
                res
            };

            let (seq_y, seq_s, seq_h) = {
                let res = km::gdn_prefill_fused_force_non_nax(
                    &qkv,
                    &z,
                    &a,
                    &b,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    Some(&state_0),
                    Some(&hist_0),
                    eps,
                    tiled_heads,
                    sigmoid_gate,
                )
                .unwrap()
                .expect("gdn_prefill_fused sequential fallback must succeed");
                res.0.eval();
                res.1.eval();
                res.2.eval();
                res
            };

            assert_eq!(
                &*nax_h.to_float32().unwrap(),
                &*seq_h.to_float32().unwrap(),
                "conv history mismatch ({hk},{hv}) T={t}"
            );
            let (y_max, y_rel) =
                err_stats(&nax_y.to_float32().unwrap(), &seq_y.to_float32().unwrap());
            let (s_max, s_rel) =
                err_stats(&nax_s.to_float32().unwrap(), &seq_s.to_float32().unwrap());
            eprintln!(
                "[PARITY] GDN WY NAX ({hk},{hv}) T={t} tiled={tiled_heads} sig={sigmoid_gate}: y_max={y_max:.5} y_rel={y_rel:.5} s_max={s_max:.5} s_rel={s_rel:.5}"
            );
            assert!(
                y_rel < 5e-3 && y_max < 5e-2,
                "GDN WY NAX y mismatch ({hk},{hv}) T={t} tiled={tiled_heads} sig={sigmoid_gate}: max={y_max} rel={y_rel}"
            );
            assert!(
                s_rel < 1e-3 && s_max < 1e-2,
                "GDN WY NAX state mismatch ({hk},{hv}) T={t} tiled={tiled_heads} sig={sigmoid_gate}: max={s_max} rel={s_rel}"
            );
        }
    }

    // Multi-chunk state carry + extreme negative decay (g_log down to -60):
    // split T=274 into two T=137 chunks and compare against single T=274 + sequential.
    let (hk, hv) = (16usize, 32usize);
    let width = (2 * hk + hv) * kd;
    let v_width = hv * dv;
    let conv_w = MxArray::from_float32(&det_f32(width * 4, 211, 0.25), &[width as i64, 4]).unwrap();
    let extreme_scale: Vec<f32> = (0..hv)
        .map(|h| {
            if h % 4 == 0 {
                -30.0
            } else {
                -0.05 * ((h % 7 + 1) as f32)
            }
        })
        .collect();
    let scale = MxArray::from_float32(&extreme_scale, &[hv as i64]).unwrap();
    let dt = MxArray::from_float32(&vec![1.5f32; hv], &[hv as i64]).unwrap();
    let norm_w = MxArray::ones(&[dv as i64], Some(DType::Float32)).unwrap();
    let state_0 = MxArray::from_float32(
        &det_f32(hv * dv * kd, 223, 5.0),
        &[1, hv as i64, dv as i64, kd as i64],
    )
    .unwrap();
    let hist_0 = MxArray::from_float32(&det_f32(3 * width, 227, 0.3), &[3, width as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let t_tot = 274usize;
    let qkv = MxArray::from_float32(
        &det_f32(t_tot * width, 229, 0.4),
        &[1, t_tot as i64, width as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let z = MxArray::from_float32(
        &det_f32(t_tot * v_width, 233, 0.4),
        &[1, t_tot as i64, v_width as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let a = MxArray::from_float32(
        &det_f32(t_tot * hv, 239, 1.0),
        &[1, t_tot as i64, hv as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let b = MxArray::from_float32(
        &det_f32(t_tot * hv, 241, 1.2),
        &[1, t_tot as i64, hv as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();

    let (full_y, full_s, full_h) = km::gdn_prefill_fused(
        &qkv,
        &z,
        &a,
        &b,
        &conv_w,
        &scale,
        &dt,
        &norm_w,
        Some(&state_0),
        Some(&hist_0),
        eps,
        true,
        true,
    )
    .unwrap()
    .unwrap();
    let (y0, s0, h0) = km::gdn_prefill_fused(
        &qkv.slice_axis(1, 0, 137).unwrap(),
        &z.slice_axis(1, 0, 137).unwrap(),
        &a.slice_axis(1, 0, 137).unwrap(),
        &b.slice_axis(1, 0, 137).unwrap(),
        &conv_w,
        &scale,
        &dt,
        &norm_w,
        Some(&state_0),
        Some(&hist_0),
        eps,
        true,
        true,
    )
    .unwrap()
    .unwrap();
    let (y1, s1, h1) = km::gdn_prefill_fused(
        &qkv.slice_axis(1, 137, 274).unwrap(),
        &z.slice_axis(1, 137, 274).unwrap(),
        &a.slice_axis(1, 137, 274).unwrap(),
        &b.slice_axis(1, 137, 274).unwrap(),
        &conv_w,
        &scale,
        &dt,
        &norm_w,
        Some(&s0),
        Some(&h0),
        eps,
        true,
        true,
    )
    .unwrap()
    .unwrap();
    let cat_y = MxArray::concatenate(&y0, &y1, 1).unwrap();
    let (cy_max, cy_rel) = err_stats(&cat_y.to_float32().unwrap(), &full_y.to_float32().unwrap());
    let (cs_max, cs_rel) = err_stats(&s1.to_float32().unwrap(), &full_s.to_float32().unwrap());
    assert_eq!(&*h1.to_float32().unwrap(), &*full_h.to_float32().unwrap());
    assert!(
        cy_rel < 5e-3 && cy_max < 3e-2,
        "multi-chunk carry y mismatch: max={cy_max} rel={cy_rel}"
    );
    assert!(
        cs_rel < 1e-3 && cs_max < 1e-2,
        "multi-chunk carry state mismatch: max={cs_max} rel={cs_rel}"
    );

    // Batched GPU microbenchmark: NAX Chunked WY vs sequential scan at T=512, 1024, 2048
    // on both (16, 32) and (16, 48). Chains 15 consecutive layers in one eval_arrays()
    // so Metal CB submission overhead does not pollute kernel timings.
    for &(b_hk, b_hv) in &[(16usize, 32usize), (16, 48)] {
        let b_width = (2 * b_hk + b_hv) * kd;
        let b_v_width = b_hv * dv;
        let b_conv_w =
            MxArray::from_float32(&det_f32(b_width * 4, 251, 0.25), &[b_width as i64, 4]).unwrap();
        let b_scale_vals: Vec<f32> = (0..b_hv)
            .map(|h| {
                let frac = (h as f32) / ((b_hv - 1).max(1) as f32);
                -(0.001f32 * (5000.0f32).powf(frac))
            })
            .collect();
        let b_scale = MxArray::from_float32(&b_scale_vals, &[b_hv as i64]).unwrap();
        let b_dt = MxArray::from_float32(&det_f32(b_hv, 257, 0.5), &[b_hv as i64]).unwrap();
        let b_norm_w = MxArray::ones(&[dv as i64], Some(DType::Float32)).unwrap();
        let b_state_0 = MxArray::from_float32(
            &det_f32(b_hv * dv * kd, 263, 1.0),
            &[1, b_hv as i64, dv as i64, kd as i64],
        )
        .unwrap();
        let b_hist_0 = MxArray::from_float32(&det_f32(3 * b_width, 269, 0.3), &[3, b_width as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        b_conv_w.eval();
        b_scale.eval();
        b_dt.eval();
        b_norm_w.eval();
        b_state_0.eval();
        b_hist_0.eval();

        for &t_bench in &[512usize, 1024, 2048] {
            let qkv_b = MxArray::from_float32(
                &det_f32(t_bench * b_width, 301 + t_bench as u64, 0.4),
                &[1, t_bench as i64, b_width as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let z_b = MxArray::from_float32(
                &det_f32(t_bench * b_v_width, 311 + t_bench as u64, 0.4),
                &[1, t_bench as i64, b_v_width as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let a_b = MxArray::from_float32(
                &det_f32(t_bench * b_hv, 317 + t_bench as u64, 0.8),
                &[1, t_bench as i64, b_hv as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let b_b = MxArray::from_float32(
                &det_f32(t_bench * b_hv, 331 + t_bench as u64, 1.0),
                &[1, t_bench as i64, b_hv as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            qkv_b.eval();
            z_b.eval();
            a_b.eval();
            b_b.eval();

            let batch_layers = 15usize;
            let (bench_nax_y, bench_nax_s, nax_us) = {
                let warm = km::gdn_prefill_fused(
                    &qkv_b,
                    &z_b,
                    &a_b,
                    &b_b,
                    &b_conv_w,
                    &b_scale,
                    &b_dt,
                    &b_norm_w,
                    Some(&b_state_0),
                    Some(&b_hist_0),
                    eps,
                    true,
                    true,
                )
                .unwrap()
                .unwrap();
                MxArray::eval_arrays(&[&warm.0, &warm.1, &warm.2]).unwrap();
                let t0 = std::time::Instant::now();
                let mut st = b_state_0.clone();
                let mut hs = b_hist_0.clone();
                let mut ys = Vec::with_capacity(batch_layers);
                for _ in 0..batch_layers {
                    let r = km::gdn_prefill_fused(
                        &qkv_b,
                        &z_b,
                        &a_b,
                        &b_b,
                        &b_conv_w,
                        &b_scale,
                        &b_dt,
                        &b_norm_w,
                        Some(&st),
                        Some(&hs),
                        eps,
                        true,
                        true,
                    )
                    .unwrap()
                    .unwrap();
                    ys.push(r.0);
                    st = r.1;
                    hs = r.2;
                }
                let mut refs: Vec<&MxArray> = ys.iter().collect();
                refs.push(&st);
                refs.push(&hs);
                MxArray::eval_arrays(&refs).unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / (batch_layers as f64);
                (warm.0, warm.1, us)
            };
            let (bench_seq_y, bench_seq_s, seq_us) = {
                let warm = km::gdn_prefill_fused_force_non_nax(
                    &qkv_b,
                    &z_b,
                    &a_b,
                    &b_b,
                    &b_conv_w,
                    &b_scale,
                    &b_dt,
                    &b_norm_w,
                    Some(&b_state_0),
                    Some(&b_hist_0),
                    eps,
                    true,
                    true,
                )
                .unwrap()
                .unwrap();
                MxArray::eval_arrays(&[&warm.0, &warm.1, &warm.2]).unwrap();
                let t0 = std::time::Instant::now();
                let mut st = b_state_0.clone();
                let mut hs = b_hist_0.clone();
                let mut ys = Vec::with_capacity(batch_layers);
                for _ in 0..batch_layers {
                    let r = km::gdn_prefill_fused_force_non_nax(
                        &qkv_b,
                        &z_b,
                        &a_b,
                        &b_b,
                        &b_conv_w,
                        &b_scale,
                        &b_dt,
                        &b_norm_w,
                        Some(&st),
                        Some(&hs),
                        eps,
                        true,
                        true,
                    )
                    .unwrap()
                    .unwrap();
                    ys.push(r.0);
                    st = r.1;
                    hs = r.2;
                }
                let mut refs: Vec<&MxArray> = ys.iter().collect();
                refs.push(&st);
                refs.push(&hs);
                MxArray::eval_arrays(&refs).unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / (batch_layers as f64);
                (warm.0, warm.1, us)
            };
            let (y_max, y_rel) = err_stats(
                &bench_nax_y.to_float32().unwrap(),
                &bench_seq_y.to_float32().unwrap(),
            );
            let (s_max, s_rel) = err_stats(
                &bench_nax_s.to_float32().unwrap(),
                &bench_seq_s.to_float32().unwrap(),
            );
            eprintln!(
                "[BENCH] GDN ({b_hk},{b_hv}) T={t_bench}: WY-NAX={nax_us:.1} us/L ({:.2} ms x30L) vs Seq={seq_us:.1} us/L ({:.2} ms x30L) => {:.2}x | y_rel={y_rel:.5} s_rel={s_rel:.5}",
                nax_us * 30.0 / 1000.0,
                seq_us * 30.0 / 1000.0,
                seq_us / nax_us
            );
            assert!(
                y_rel < 5e-3 && y_max < 5e-2,
                "({b_hk},{b_hv}) T={t_bench} y mismatch: max={y_max} rel={y_rel}"
            );
            assert!(
                s_rel < 1e-3 && s_max < 1e-2,
                "({b_hk},{b_hv}) T={t_bench} state mismatch: max={s_max} rel={s_rel}"
            );
        }
    }
}

#[test]
fn step6a_paged_indexer_select_m256_and_10k_decode_parity() {
    use mlx_core::kernels::qwen4::metal as km;
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let heads = 4usize;
    let dim = 128usize;
    let topk = 512usize;
    let rows_per_page = 8usize; // page_size=32, ratio=4
    let scale = 1.0f32 / (dim as f32).sqrt();

    // Build a 700-page index plane (5600 blocks = 22.4K ctx) with non-trivial page permutation.
    let num_pages = 700usize;
    let plane_raw = MxArray::from_float32(
        &det_f32(num_pages * rows_per_page * dim, 401, 0.5),
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let plane_f32 = plane_raw.to_float32().unwrap().to_vec();
    // Reverse-interleaved physical page mapping to stress non-identity block_tables.
    let bt_vals: Vec<i32> = (0..num_pages)
        .map(|p| ((p * 17 + 13) % num_pages) as i32)
        .collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();

    let cpu_select_row = |q_row: &[f32], nb: usize| -> (Vec<i32>, Vec<f32>) {
        let mut scored: Vec<(f32, i32)> = (0..nb)
            .map(|blk| {
                let page_idx = blk / rows_per_page;
                let slot = blk % rows_per_page;
                let phys = bt_vals[page_idx] as usize;
                let k_off = (phys * rows_per_page + slot) * dim;
                let k = &plane_f32[k_off..k_off + dim];
                let mut s = 0.0f32;
                for h in 0..heads {
                    let q = &q_row[h * dim..(h + 1) * dim];
                    let mut dot = 0.0f32;
                    for d in 0..dim {
                        dot += q[d] * k[d];
                    }
                    if dot > 0.0 {
                        s += dot;
                    }
                }
                (s * scale, blk as i32)
            })
            .collect();
        let all_scores: Vec<f32> = scored.iter().map(|&(s, _)| s).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut top: Vec<i32> = scored.into_iter().take(topk).map(|(_, id)| id).collect();
        top.sort_unstable();
        (top, all_scores)
    };

    for &(m, nb) in &[(1usize, 2500usize), (1, 5000), (256, 2500), (300, 900)] {
        let iq = MxArray::from_float32(
            &det_f32(m * heads * dim, 503 + (m * 31 + nb) as u64, 0.5),
            &[m as i64, heads as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let r2l = MxArray::zeros(&[m as i64], Some(DType::Int32)).unwrap();
        let nb_vals: Vec<i32> = (0..m)
            .map(|r| {
                if m == 1 {
                    nb as i32
                } else {
                    ((nb - m + r + 1).max(topk + 1)) as i32
                }
            })
            .collect();
        let max_nb = *nb_vals.iter().max().unwrap() as usize;
        let nb_arr = MxArray::from_int32(&nb_vals, &[m as i64]).unwrap();

        let sel = km::paged_indexer_select(&iq, &plane_raw, &bt, &r2l, &nb_arr, topk, max_nb)
            .unwrap()
            .expect("paged_indexer_select must succeed on Metal");
        let got_all = sel.to_int32().unwrap().to_vec();
        let iq_f32 = iq.to_float32().unwrap().to_vec();

        // Check structural invariants on EVERY row, and score/set parity against CPU reference
        // on sampled rows (all rows for M=1; first/mid/last + tile boundary 255/256 for M>=256).
        let check_rows: Vec<usize> = if m == 1 {
            vec![0]
        } else {
            let mut v = vec![0, 1, 7, 63, 64, 127, 255];
            if m > 256 {
                v.extend([256, 257, m - 1]);
            } else {
                v.push(m - 1);
            }
            v.retain(|&r| r < m);
            v.sort_unstable();
            v.dedup();
            v
        };
        for r in 0..m {
            let row_ids = &got_all[r * topk..(r + 1) * topk];
            let row_nb = nb_vals[r];
            for j in 0..topk {
                assert!(
                    row_ids[j] >= 0 && row_ids[j] < row_nb,
                    "M={m} nb={nb} r={r} j={j}: out-of-range id {} (row_nb={row_nb})",
                    row_ids[j]
                );
                if j > 0 {
                    assert!(
                        row_ids[j] > row_ids[j - 1],
                        "M={m} nb={nb} r={r} j={j}: not strictly ascending ({} <= {})",
                        row_ids[j],
                        row_ids[j - 1]
                    );
                }
            }
        }
        for r in check_rows {
            let row_ids = &got_all[r * topk..(r + 1) * topk];
            let q_row = &iq_f32[r * heads * dim..(r + 1) * heads * dim];
            let (ref_ids, all_scores) = cpu_select_row(q_row, nb_vals[r] as usize);
            let got_sum: f64 = row_ids
                .iter()
                .map(|&id| all_scores[id as usize] as f64)
                .sum();
            let ref_sum: f64 = ref_ids
                .iter()
                .map(|&id| all_scores[id as usize] as f64)
                .sum();
            let rel = ((got_sum - ref_sum).abs() / ref_sum.abs().max(1e-6)) as f32;
            assert!(
                rel < 1e-4,
                "M={m} nb={nb} r={r}: topk score sum mismatch got={got_sum} ref={ref_sum} rel={rel}"
            );
            if m == 1 {
                let mismatch = row_ids
                    .iter()
                    .zip(ref_ids.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                assert!(
                    mismatch <= 2,
                    "M=1 nb={nb}: too many boundary index diffs ({mismatch}) vs CPU FP32"
                );
            }
        }

        if (m == 1 && (nb == 2500 || nb == 5000)) || (m == 256 && nb == 2500) {
            let batch = if m == 1 { 40usize } else { 10usize };
            let iqs: Vec<MxArray> = (0..batch)
                .map(|k| {
                    let arr = MxArray::from_float32(
                        &det_f32(m * heads * dim, 900 + (k * 97 + m * 13 + nb) as u64, 0.5),
                        &[m as i64, heads as i64, dim as i64],
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                    arr.eval();
                    arr
                })
                .collect();
            let warm =
                km::paged_indexer_select(&iqs[0], &plane_raw, &bt, &r2l, &nb_arr, topk, max_nb)
                    .unwrap()
                    .unwrap();
            warm.eval();
            let t0 = std::time::Instant::now();
            let outs: Vec<MxArray> = iqs
                .iter()
                .map(|q_k| {
                    km::paged_indexer_select(q_k, &plane_raw, &bt, &r2l, &nb_arr, topk, max_nb)
                        .unwrap()
                        .unwrap()
                })
                .collect();
            let refs: Vec<&MxArray> = outs.iter().collect();
            MxArray::eval_arrays(&refs).unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / (batch as f64);
            eprintln!(
                "[BENCH-GPU] paged_indexer_select M={m} nb={nb}: {us:.1} us/layer ({:.2} ms x10L)",
                us * 10.0 / 1000.0
            );
        }
    }

    // Benchmark 10K-ctx AR decode `paged_qsa_attention_gated_batch` (M=1, pos=10000, topk=512, 35B shape).
    {
        let num_q_heads = 16i64;
        let num_kv_heads = 2i64;
        let hd = 256i64;
        let page_size = 32i64;
        let num_kv_pages = 320i64; // 10240 tokens
        let q = MxArray::from_float32(
            &det_f32((num_q_heads * hd) as usize, 601, 0.3),
            &[1, num_q_heads, 1, hd],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let qg = MxArray::from_float32(
            &det_f32((num_q_heads * 2 * hd) as usize, 607, 0.3),
            &[1, 1, num_q_heads * 2 * hd],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let k_pool_q8 = MxArray::from_float32(
            &det_f32(
                (num_kv_pages * num_kv_heads * page_size * hd) as usize,
                613,
                60.0,
            ),
            &[num_kv_pages, num_kv_heads, page_size, hd],
        )
        .unwrap()
        .astype(DType::Int8)
        .unwrap();
        let v_pool_q8 = MxArray::from_float32(
            &det_f32(
                (num_kv_pages * num_kv_heads * page_size * hd) as usize,
                617,
                60.0,
            ),
            &[num_kv_pages, num_kv_heads, page_size, hd],
        )
        .unwrap()
        .astype(DType::Int8)
        .unwrap();
        let k_scales = MxArray::from_float32(
            &vec![0.01f32; (num_kv_pages * num_kv_heads * page_size) as usize],
            &[num_kv_pages, num_kv_heads, page_size],
        )
        .unwrap();
        let v_scales = k_scales.clone();
        let kv_bt_vals: Vec<i32> = (0..num_kv_pages as usize)
            .map(|p| ((p * 29 + 7) % (num_kv_pages as usize)) as i32)
            .collect();
        let kv_bt = MxArray::from_int32(&kv_bt_vals, &[1, num_kv_pages]).unwrap();
        let r2l = MxArray::zeros(&[1], Some(DType::Int32)).unwrap();
        let qends = MxArray::from_int32(&[10001], &[1]).unwrap();
        let sel_vals: Vec<i32> = (0..512).map(|k| k * 4 + (k % 3)).collect();
        let sel_arr = MxArray::from_int32(&sel_vals, &[1, 512]).unwrap();
        let dense = MxArray::zeros(&[1], Some(DType::Int32)).unwrap();
        let scale_qsa = (hd as f32).powf(-0.5);
        let warm = km::paged_qsa_attention_gated_batch(
            &q,
            &k_pool_q8,
            &v_pool_q8,
            &k_scales,
            &v_scales,
            &kv_bt,
            &r2l,
            &qends,
            &sel_arr,
            &dense,
            scale_qsa,
            page_size as usize,
            4,
            &qg,
            km::PAGED_QSA_GATE_INTERLEAVED_QG,
        )
        .unwrap()
        .expect("paged_qsa_attention_gated_batch must run on Metal");
        warm.eval();
        let batch = 40usize;
        let qs: Vec<MxArray> = (0..batch)
            .map(|k| {
                let arr = MxArray::from_float32(
                    &det_f32((num_q_heads * hd) as usize, 1201 + k as u64 * 17, 0.3),
                    &[1, num_q_heads, 1, hd],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                arr.eval();
                arr
            })
            .collect();
        let t0 = std::time::Instant::now();
        let outs: Vec<MxArray> = qs
            .iter()
            .map(|qk| {
                km::paged_qsa_attention_gated_batch(
                    qk,
                    &k_pool_q8,
                    &v_pool_q8,
                    &k_scales,
                    &v_scales,
                    &kv_bt,
                    &r2l,
                    &qends,
                    &sel_arr,
                    &dense,
                    scale_qsa,
                    page_size as usize,
                    4,
                    &qg,
                    km::PAGED_QSA_GATE_INTERLEAVED_QG,
                )
                .unwrap()
                .unwrap()
            })
            .collect();
        let refs: Vec<&MxArray> = outs.iter().collect();
        MxArray::eval_arrays(&refs).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / (batch as f64);
        eprintln!(
            "[BENCH-GPU] paged_qsa_attention_gated_batch Q8 M=1 pos=10000 topk=512 (35B): {us:.1} us/layer ({:.2} ms x10L)",
            us * 10.0 / 1000.0
        );
    }
}

#[test]
fn step6a_skip_indexer_q_proj_when_not_sparse_parity() {
    let fixture = mlx_core_tests::fixture("qwen4-exp/bf16/model.gguf");
    let store = mlx_core::models::qwen4_exp::weights::Store::open_fixture(&fixture, None).unwrap();
    let c = mlx_core::models::qwen4_exp::gguf::config(&store).unwrap();
    let mut decoder = Decoder::new(c, store).unwrap();
    assert!(decoder.gguf(), "bf16/model.gguf fixture must be GGUF");
    let qsa_layer = (0..decoder.config.num_hidden_layers)
        .find(|&i| !decoder.config.linear(i))
        .expect("fixture must contain at least one QSA layer");
    let h = decoder.config.hidden_size as i64;
    let t = decoder.config.indexer_budget.clamp(1, 4);
    assert!(
        t <= decoder.config.indexer_budget,
        "test window must fit within indexer_budget"
    );
    let x = MxArray::from_float32(&det_f32(t * h as usize, 701, 0.3), &[1, t as i64, h])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    // 1. Default `attention_projections` skips `indexer.q_proj` when `base + t <= indexer_budget`.
    let proj_skip = decoder.attention_projections(&x, qsa_layer).unwrap();
    assert_eq!(
        proj_skip.iq.shape_at(2).unwrap(),
        0,
        "iq must be empty when !sparse"
    );
    let proj_full = decoder
        .attention_projections_with_indexer_q(&x, qsa_layer, true)
        .unwrap();
    assert_eq!(
        proj_full.iq.shape_at(2).unwrap(),
        (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64
    );
    assert_eq!(
        &*proj_skip.ik.to_float32().unwrap(),
        &*proj_full.ik.to_float32().unwrap(),
        "ik must be bit-identical when skipping indexer.q_proj"
    );
    // `AttentionProjections::row` must handle the empty `[1, t, 0]` `iq` placeholder cleanly.
    let row0 = proj_skip.row(0).unwrap();
    assert_eq!(&*row0.iq.shape().unwrap(), &[1, 1, 0]);

    // 2. `attention_window` produces bit-identical attention outputs & index keys when `!sparse`.
    let mut cache_skip = LayerCache::default();
    let mut cache_full = LayerCache::default();
    // Run with non-paged flat KV so both calls start from clean identical state.
    decoder.paged = None;
    let out_skip = decoder
        .attention_window(&x, qsa_layer, &mut cache_skip, &proj_skip)
        .unwrap()
        .expect("attention_window must run on BF16");
    let out_full = decoder
        .attention_window(&x, qsa_layer, &mut cache_full, &proj_full)
        .unwrap()
        .expect("attention_window must run on BF16");
    assert_eq!(
        &*out_skip.to_float32().unwrap(),
        &*out_full.to_float32().unwrap(),
        "attention_window output must be bit-identical when skipping indexer.q_proj"
    );
    assert_eq!(
        &*cache_skip
            .active_index_keys()
            .unwrap()
            .unwrap()
            .to_float32()
            .unwrap(),
        &*cache_full
            .active_index_keys()
            .unwrap()
            .unwrap()
            .to_float32()
            .unwrap(),
        "index keys must be bit-identical when skipping indexer.q_proj"
    );

    // 3. Once `base + t > indexer_budget`, `attention_projections` computes full `iq`,
    //    and `attention_window` rejects an empty `iq` placeholder cleanly.
    decoder.history.resize(decoder.config.indexer_budget, 0u32);
    let proj_sparse = decoder.attention_projections(&x, qsa_layer).unwrap();
    assert_eq!(
        proj_sparse.iq.shape_at(2).unwrap(),
        (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64,
        "iq must be populated once base + t > indexer_budget"
    );
    let mut cache_err = LayerCache::default();
    assert!(
        decoder
            .attention_window(&x, qsa_layer, &mut cache_err, &proj_skip)
            .is_err(),
        "sparse attention_window must error if given empty iq"
    );
}

#[test]
fn paged_indexer_q_proj_accounts_for_page_table_and_unaligned_budget() {
    let fixture = mlx_core_tests::fixture("qwen4-exp/bf16/paged/model.gguf");

    // Case 1: non-page-aligned `indexer_budget = 1028`, `ratio = 4` (`topk = 257`),
    // 32-token pages (`blocks_per_page = 8`).
    // At pos=1024 (`history.len() = 1024`, `rows = 1`), `1025 <= 1028` (`!sparse`),
    // yet `1025.div_ceil(32) = 33` pages (`33 * 8 = 264 > 257 = topk`), so CUDA's
    // page-table predicate triggers indexer scoring and `iq` must be populated.
    {
        let store =
            mlx_core::models::qwen4_exp::weights::Store::open_fixture(&fixture, None).unwrap();
        let mut c = mlx_core::models::qwen4_exp::gguf::config(&store).unwrap();
        c.indexer_compress_ratio = 4;
        c.indexer_budget = 1028;
        c.max_position_embeddings = 2048;
        let mut adapter = mlx_core::models::qwen4_exp::paged::create_with_blocks(&c, 64, 64)
            .expect("paged adapter");
        assert_eq!(adapter.block_size(), 32);
        adapter.begin_request(1).unwrap();
        adapter.record_tokens(&vec![0u32; 1024]).unwrap(); // 32 pages -> 256 blocks <= 257
        let mut decoder = Decoder::new(c, store).unwrap();
        decoder.paged = Some(adapter);
        let qsa_layer = (0..decoder.config.num_hidden_layers)
            .find(|&i| !decoder.config.linear(i))
            .expect("fixture must contain at least one QSA layer");
        let h = decoder.config.hidden_size as i64;
        let expected_iq_dim =
            (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64;
        let x = MxArray::from_float32(&det_f32(h as usize, 709, 0.3), &[1, 1, h])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // At pos=1023 (`history.len() = 1023`, `rows = 1`), 32 pages fit within topk=257.
        decoder.history.resize(1023, 0u32);
        let proj_fit = decoder.attention_projections(&x, qsa_layer).unwrap();
        assert_eq!(
            proj_fit.iq.shape_at(2).unwrap(),
            0,
            "32 pages (256 blocks <= 257) should still skip indexer.q_proj"
        );

        // At pos=1024 (`history.len() = 1024`, `rows = 1`), 1025 <= 1028 (!sparse)
        // still needs 33 pages (264 blocks > 257).
        decoder.history.resize(1024, 0u32);
        let proj_page_spill = decoder.attention_projections(&x, qsa_layer).unwrap();
        assert_eq!(
            proj_page_spill.iq.shape_at(2).unwrap(),
            expected_iq_dim,
            "unaligned budget 1028 at pos=1024 spills onto page 33 (264 > 257) and must populate iq"
        );
    }

    // Case 2: page-aligned `indexer_budget = 1024`, `ratio = 4` (`topk = 256`),
    // with reserved lookahead pages (`t.num_blocks() = 33` -> `264 > 256`) while
    // `history.len() + 1 = 1021 <= 1024`.
    {
        let store =
            mlx_core::models::qwen4_exp::weights::Store::open_fixture(&fixture, None).unwrap();
        let mut c = mlx_core::models::qwen4_exp::gguf::config(&store).unwrap();
        c.indexer_compress_ratio = 4;
        c.indexer_budget = 1024;
        c.max_position_embeddings = 2048;
        let mut adapter = mlx_core::models::qwen4_exp::paged::create_with_blocks(&c, 96, 96)
            .expect("paged adapter");
        assert_eq!(adapter.block_size(), 32);
        // Seq 1: 32 blocks (no lookahead spill)
        adapter.begin_request(1).unwrap();
        adapter.record_tokens(&vec![0u32; 1024]).unwrap();
        // Seq 2: 33 blocks (reserved lookahead page past 1024)
        adapter.begin_request(2).unwrap();
        adapter.record_tokens(&vec![0u32; 1025]).unwrap();
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 33);

        let mut decoder = Decoder::new(c, store).unwrap();
        decoder.paged = Some(adapter);
        let qsa_layer = (0..decoder.config.num_hidden_layers)
            .find(|&i| !decoder.config.linear(i))
            .expect("fixture must contain at least one QSA layer");
        let h = decoder.config.hidden_size as i64;
        let expected_iq_dim =
            (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64;
        let x = MxArray::from_float32(&det_f32(h as usize, 711, 0.3), &[1, 1, h])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        decoder.history.resize(1020, 0u32);
        // Seq 2 is active with 33 allocated blocks -> must populate iq despite history=1020.
        let proj_lookahead = decoder.attention_projections(&x, qsa_layer).unwrap();
        assert_eq!(
            proj_lookahead.iq.shape_at(2).unwrap(),
            expected_iq_dim,
            "33 reserved lookahead pages (264 > 256) must populate iq even at history=1020"
        );

        // Switching to seq 1 (32 allocated blocks) skips iq again.
        decoder.paged.as_mut().unwrap().activate_request(1).unwrap();
        let proj_exact = decoder.attention_projections(&x, qsa_layer).unwrap();
        assert_eq!(
            proj_exact.iq.shape_at(2).unwrap(),
            0,
            "32 pages (256 <= 256) at history=1020 should skip indexer.q_proj"
        );
    }
}

#[test]
fn step6a_prefill_4096_caps() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    // 1. prefill_routes: 2048 and 4096 admitted, 4097 rejected.
    for rows in [2048i64, 4096] {
        let x = MxArray::zeros(&[1, rows, 512], Some(DType::BFloat16)).unwrap();
        let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert!(
            unsafe { mlx_sys::mlx_qwen4_prefill_routes(x.as_raw_ptr(), &mut ids, &mut scores) },
            "prefill_routes must accept rows={rows}"
        );
        let ids = MxArray::from_handle(ids, "cap test ids").unwrap();
        let scores = MxArray::from_handle(scores, "cap test scores").unwrap();
        ids.eval();
        scores.eval();
        assert_eq!(&*ids.shape().unwrap(), &[1, rows, 10]);
    }
    {
        let x = MxArray::zeros(&[1, 4097, 512], Some(DType::BFloat16)).unwrap();
        let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert!(!unsafe {
            mlx_sys::mlx_qwen4_prefill_routes(x.as_raw_ptr(), &mut ids, &mut scores)
        });
        assert!(ids.is_null() && scores.is_null());
    }

    // 2. prefill_ple_conv: rows=2048 (2057) and rows=4096 (4105) admitted, 4106 rejected.
    let width = 1024i64;
    let w = MxArray::ones(&[width, 4], Some(DType::Float32)).unwrap();
    for rows in [2048i64, 4096] {
        let full = MxArray::zeros(&[rows + 9, width], Some(DType::BFloat16)).unwrap();
        let raw = unsafe { mlx_sys::mlx_qwen4_prefill_ple_conv(full.as_raw_ptr(), w.as_raw_ptr()) };
        assert!(!raw.is_null(), "prefill_ple_conv must accept rows={rows}");
        let out = MxArray::from_handle(raw, "cap test ple conv").unwrap();
        out.eval();
        assert_eq!(&*out.shape().unwrap(), &[1, rows, width]);
    }
    {
        let full = MxArray::zeros(&[4106, width], Some(DType::BFloat16)).unwrap();
        let raw = unsafe { mlx_sys::mlx_qwen4_prefill_ple_conv(full.as_raw_ptr(), w.as_raw_ptr()) };
        assert!(raw.is_null());
    }

    // 3. prefill_norm: 2048 and 4096 admitted, 4097 rejected.
    let nw = MxArray::ones(&[width], Some(DType::Float32)).unwrap();
    for rows in [2048i64, 4096] {
        let x = MxArray::zeros(&[1, rows, width], Some(DType::BFloat16)).unwrap();
        let raw = unsafe { mlx_sys::mlx_qwen4_prefill_norm(x.as_raw_ptr(), nw.as_raw_ptr(), 1e-6) };
        assert!(!raw.is_null(), "prefill_norm must accept rows={rows}");
        let out = MxArray::from_handle(raw, "cap test norm").unwrap();
        out.eval();
        assert_eq!(&*out.shape().unwrap(), &[1, rows, width]);
    }
    {
        let x = MxArray::zeros(&[1, 4097, width], Some(DType::BFloat16)).unwrap();
        let raw = unsafe { mlx_sys::mlx_qwen4_prefill_norm(x.as_raw_ptr(), nw.as_raw_ptr(), 1e-6) };
        assert!(raw.is_null());
    }
}
