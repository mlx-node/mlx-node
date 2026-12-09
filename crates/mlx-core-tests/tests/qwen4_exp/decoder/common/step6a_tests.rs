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

    // NAX chunked WY vs sequential scan at T=512, 1024, 2048 on (16, 32) and (16, 48).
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
            let (bench_nax_y, bench_nax_s, _) = km::gdn_prefill_fused(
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
            let (bench_seq_y, bench_seq_s, _) = km::gdn_prefill_fused_force_non_nax(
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
            let (y_max, y_rel) = err_stats(
                &bench_nax_y.to_float32().unwrap(),
                &bench_seq_y.to_float32().unwrap(),
            );
            let (s_max, s_rel) = err_stats(
                &bench_nax_s.to_float32().unwrap(),
                &bench_seq_s.to_float32().unwrap(),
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
    }

    // 10K-ctx AR decode `paged_qsa_attention_gated_batch` (M=1, pos=10000, topk=512, 35B
    // shape) admits on Metal and executes.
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
    // A decoder on 32-token pages (`blocks_per_page = 8`, `ratio = 4`) with
    // `seqs` (seq id, tokens) recorded in order, the last one active.
    let setup = |budget: usize, blocks: u32, seqs: &[(u32, usize)], seed: u64| {
        let store =
            mlx_core::models::qwen4_exp::weights::Store::open_fixture(&fixture, None).unwrap();
        let mut c = mlx_core::models::qwen4_exp::gguf::config(&store).unwrap();
        c.indexer_compress_ratio = 4;
        c.indexer_budget = budget;
        c.max_position_embeddings = 2048;
        let mut adapter =
            mlx_core::models::qwen4_exp::paged::create_with_blocks(&c, blocks, blocks)
                .expect("paged adapter");
        assert_eq!(adapter.block_size(), 32);
        for &(seq, tokens) in seqs {
            adapter.begin_request(seq).unwrap();
            adapter.record_tokens(&vec![0u32; tokens]).unwrap();
        }
        let mut decoder = Decoder::new(c, store).unwrap();
        decoder.paged = Some(adapter);
        let qsa_layer = (0..decoder.config.num_hidden_layers)
            .find(|&i| !decoder.config.linear(i))
            .expect("fixture must contain at least one QSA layer");
        let h = decoder.config.hidden_size as i64;
        let expected_iq_dim =
            (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64;
        let x = MxArray::from_float32(&det_f32(h as usize, seed, 0.3), &[1, 1, h])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        (decoder, qsa_layer, x, expected_iq_dim)
    };

    // Case 1: non-page-aligned `indexer_budget = 1028` (`topk = 257`).
    // At pos=1024 (`history.len() = 1024`, `rows = 1`), `1025 <= 1028` (`!sparse`),
    // yet `1025.div_ceil(32) = 33` pages (`33 * 8 = 264 > 257 = topk`), so CUDA's
    // page-table predicate triggers indexer scoring and `iq` must be populated.
    {
        // 32 pages -> 256 blocks <= 257
        let (mut decoder, qsa_layer, x, expected_iq_dim) = setup(1028, 64, &[(1, 1024)], 709);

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

    // Case 2: page-aligned `indexer_budget = 1024` (`topk = 256`), with reserved
    // lookahead pages (`t.num_blocks() = 33` -> `264 > 256`) while
    // `history.len() + 1 = 1021 <= 1024`. Seq 1 holds 32 blocks (no lookahead
    // spill), seq 2 33 blocks (a reserved lookahead page past 1024).
    {
        let (mut decoder, qsa_layer, x, expected_iq_dim) =
            setup(1024, 96, &[(1, 1024), (2, 1025)], 711);
        assert_eq!(
            decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table()
                .unwrap()
                .num_blocks(),
            33
        );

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

#[test]
fn gdn_verify_batch_deferred_lanes_zero_ulp_parity_and_rollback_safety() {
    use mlx_core::kernels::qwen4::metal as km;
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let mk_bf16 = |shape: &[i64], seed: u64, scale: f32| -> MxArray {
        let n = shape.iter().product::<i64>() as usize;
        let arr = MxArray::from_float32(&det_f32(n, seed, scale), shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        arr.eval();
        arr
    };
    let mk_f32 = |shape: &[i64], seed: u64, scale: f32| -> MxArray {
        let n = shape.iter().product::<i64>() as usize;
        let arr = MxArray::from_float32(&det_f32(n, seed, scale), shape).unwrap();
        arr.eval();
        arr
    };
    let assert_f32_bits_eq = |got: &MxArray, exp: &MxArray, label: &str| {
        let g: Vec<u32> = got
            .to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let e: Vec<u32> = exp
            .to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(g, e, "{label}: FP32 bit mismatch");
    };
    let assert_bf16_bits_eq = |got: &MxArray, exp: &MxArray, label: &str| {
        assert_eq!(
            got.to_uint16_native().unwrap(),
            exp.to_uint16_native().unwrap(),
            "{label}: BF16 bit mismatch"
        );
    };

    // Part A: B=1..=8 across (16,48) kc=4, (16,32) kc=4, and (16,48) kc=3 (scalar conv1d).
    // B=5..=8 exercises the concurrent 2-chunk (<=4 lanes/chunk) Metal dispatch path
    // with `conv_out_lane_offset = 4` and total_rows up to 32.
    let configs: &[(i64, i64, i64, bool)] =
        &[(16, 48, 4, true), (16, 32, 4, false), (16, 48, 3, true)];
    let lane_row_counts = [4i32, 5, 3, 4, 4, 3, 5, 4];
    let lane_prev_counts = [5i32, 4, 6, 5, 4, 5, 3, 6];
    let lane_prev_masks = [
        0b10101u32, 0u32, 0b1011u32, 0b1111u32, 0b1101u32, 0u32, 0b101u32, 0b10011u32,
    ];

    for &(hk, hv, kc, tiled) in configs {
        let hist_len = kc - 1;
        let width = (2 * hk + hv) * 128;
        let v_width = hv * 128;
        let conv_w = mk_f32(&[width, kc], 101 + hk as u64 + kc as u64, 0.2);
        let scale = mk_f32(&[hv], 102 + hv as u64, 0.15);
        let dt = mk_f32(&[hv], 103 + hv as u64, 0.2);
        let norm_w = mk_f32(&[128], 104, 0.5);
        let eps = 1e-6;

        for num_lanes in [1usize, 2, 3, 4, 6, 8] {
            let mut roffs = Vec::with_capacity(num_lanes + 1);
            let mut proffs_full = Vec::with_capacity(num_lanes + 1);
            let mut proffs_start = Vec::with_capacity(num_lanes);
            let mut pmasks = Vec::with_capacity(num_lanes);
            roffs.push(0i32);
            proffs_full.push(0i32);
            let mut r_cur = 0i32;
            let mut p_cur = 0i32;
            for l in 0..num_lanes {
                r_cur += lane_row_counts[l];
                roffs.push(r_cur);
                let m = lane_prev_masks[l];
                pmasks.push(m);
                proffs_start.push(if m != 0 { p_cur } else { 0 });
                if m != 0 {
                    p_cur += lane_prev_counts[l];
                }
                proffs_full.push(p_cur);
            }
            let t_tot = r_cur as i64;
            let p_tot = p_cur.max(1) as i64;

            let qkv = mk_bf16(&[1, t_tot, width], 200 + num_lanes as u64, 0.35);
            let z = mk_bf16(&[1, t_tot, v_width], 210 + num_lanes as u64, 0.35);
            let a = mk_bf16(&[1, t_tot, hv], 220 + num_lanes as u64, 0.25);
            let b = mk_bf16(&[1, t_tot, hv], 230 + num_lanes as u64, 0.25);
            let conv_in = mk_bf16(&[num_lanes as i64, hist_len, width], 240, 0.3);
            let prev_qkv = mk_bf16(&[p_tot, width], 250, 0.3);
            let prev_k = mk_bf16(&[p_tot, hk, 128], 260, 0.3);
            let prev_v = mk_bf16(&[p_tot, hv, 128], 270, 0.3);
            let prev_g = mk_f32(&[p_tot, hv], 280, 0.2);
            let prev_beta = mk_f32(&[p_tot, hv], 290, 0.3);

            let states_in: Vec<MxArray> = (0..num_lanes)
                .map(|l| mk_f32(&[1, hv, 128, 128], 300 + l as u64 * 17, 0.25))
                .collect();
            let state_in_snapshots: Vec<Vec<u32>> = states_in
                .iter()
                .map(|s| {
                    s.to_float32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect()
                })
                .collect();
            let state_batch = if num_lanes == 1 {
                states_in[0].clone()
            } else {
                MxArray::concatenate_many(states_in.iter().collect(), Some(0)).unwrap()
            };
            let roff_arr = MxArray::from_int32(&roffs, &[roffs.len() as i64]).unwrap();
            let proff_arr = MxArray::from_int32(&proffs_full, &[proffs_full.len() as i64]).unwrap();
            let pmask_arr = MxArray::from_uint32(&pmasks, &[pmasks.len() as i64]).unwrap();

            let ref_res = km::gdn_verify_batch_deferred(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                &state_batch,
                &conv_in,
                &prev_qkv,
                &prev_k,
                &prev_v,
                &prev_g,
                &prev_beta,
                &roff_arr,
                &proff_arr,
                &pmask_arr,
                eps,
                tiled,
            )
            .unwrap()
            .expect("reference gdn_verify_batch_deferred must succeed");

            let state_refs: Vec<&MxArray> = states_in.iter().collect();
            let cin_idx: Vec<u32> = (0..num_lanes as u32).collect();
            let got_res = km::gdn_verify_batch_deferred_lanes(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                &state_refs,
                &conv_in,
                &prev_qkv,
                &prev_k,
                &prev_v,
                &prev_g,
                &prev_beta,
                &roffs,
                &proffs_start,
                &pmasks,
                &cin_idx,
                eps,
                tiled,
            )
            .unwrap()
            .expect("gdn_verify_batch_deferred_lanes must succeed");

            let tag = format!("hk={hk} hv={hv} kc={kc} tiled={tiled} B={num_lanes}");
            assert_bf16_bits_eq(&got_res.out, &ref_res.out, &format!("{tag} out"));
            assert_bf16_bits_eq(&got_res.conv_out, &ref_res.conv_out, &format!("{tag} conv"));
            assert_bf16_bits_eq(&got_res.k_tape, &ref_res.k_tape, &format!("{tag} k_tape"));
            assert_bf16_bits_eq(&got_res.v_tape, &ref_res.v_tape, &format!("{tag} v_tape"));
            assert_f32_bits_eq(&got_res.g_tape, &ref_res.g_tape, &format!("{tag} g_tape"));
            assert_f32_bits_eq(
                &got_res.beta_tape,
                &ref_res.beta_tape,
                &format!("{tag} beta_tape"),
            );
            assert_eq!(got_res.state_outs.len(), num_lanes);
            for l in 0..num_lanes {
                let ref_s_l = ref_res
                    .state_out
                    .slice_axis(0, l as i64, l as i64 + 1)
                    .unwrap();
                assert_f32_bits_eq(
                    &got_res.state_outs[l],
                    &ref_s_l,
                    &format!("{tag} state_out[{l}]"),
                );
                if pmasks[l] == 0 {
                    // Inactive lane aliased state_out must preserve exact input bits.
                    let got_bits: Vec<u32> = got_res.state_outs[l]
                        .to_float32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(
                        got_bits, state_in_snapshots[l],
                        "{tag}: inactive lane {l} state_out diverged from state_in"
                    );
                }
                // Rollback safety: every input state_in buffer must remain completely untouched.
                let after_bits: Vec<u32> = states_in[l]
                    .to_float32()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    after_bits, state_in_snapshots[l],
                    "{tag}: state_in[{l}] mutated in place (rollback unsafe)"
                );
            }
        }
    }

    // Part B: Lane reorder & drop with indirect `conv_in_lane_idx = [2, 0, 3]`
    // and non-contiguous shared prior-wave `prev_*` offsets `[8, 0, 12]`.
    let (hk, hv, kc) = (16i64, 48i64, 4i64);
    let hist_len = kc - 1;
    let width = (2 * hk + hv) * 128;
    let v_width = hv * 128;
    let conv_w = mk_f32(&[width, kc], 501, 0.2);
    let scale = mk_f32(&[hv], 502, 0.15);
    let dt = mk_f32(&[hv], 503, 0.2);
    let norm_w = mk_f32(&[128], 504, 0.5);
    let shared_conv_in = mk_bf16(&[4, hist_len, width], 505, 0.3);
    let shared_prev_qkv = mk_bf16(&[16, width], 506, 0.3);
    let shared_prev_k = mk_bf16(&[16, hk, 128], 507, 0.3);
    let shared_prev_v = mk_bf16(&[16, hv, 128], 508, 0.3);
    let shared_prev_g = mk_f32(&[16, hv], 509, 0.2);
    let shared_prev_beta = mk_f32(&[16, hv], 510, 0.3);

    let roffs = [0i32, 3, 7, 11];
    let t_tot = 11i64;
    let qkv = mk_bf16(&[1, t_tot, width], 511, 0.35);
    let z = mk_bf16(&[1, t_tot, v_width], 512, 0.35);
    let a = mk_bf16(&[1, t_tot, hv], 513, 0.25);
    let b = mk_bf16(&[1, t_tot, hv], 514, 0.25);
    let states_in: Vec<MxArray> = (0..3)
        .map(|l| mk_f32(&[1, hv, 128, 128], 520 + l as u64, 0.25))
        .collect();
    let state_refs: Vec<&MxArray> = states_in.iter().collect();
    let cin_idx = [2u32, 0u32, 3u32];
    let pmasks = [0b1101u32, 0u32, 0b101u32];
    let shared_proffs = [8i32, 0i32, 12i32];

    let got = km::gdn_verify_batch_deferred_lanes(
        &qkv,
        &z,
        &a,
        &b,
        &conv_w,
        &scale,
        &dt,
        &norm_w,
        &state_refs,
        &shared_conv_in,
        &shared_prev_qkv,
        &shared_prev_k,
        &shared_prev_v,
        &shared_prev_g,
        &shared_prev_beta,
        &roffs,
        &shared_proffs,
        &pmasks,
        &cin_idx,
        1e-6,
        true,
    )
    .unwrap()
    .expect("reordered/dropped lanes call must succeed");

    // Explicitly gather/pack reference inputs matching the exact reorder/drop.
    let gather_conv = MxArray::concatenate_many(
        vec![
            &shared_conv_in.slice_axis(0, 2, 3).unwrap(),
            &shared_conv_in.slice_axis(0, 0, 1).unwrap(),
            &shared_conv_in.slice_axis(0, 3, 4).unwrap(),
        ],
        Some(0),
    )
    .unwrap();
    let pack2 = |arr: &MxArray| -> MxArray {
        let p0 = arr.slice_axis(0, 8, 12).unwrap();
        let p2 = arr.slice_axis(0, 12, 16).unwrap();
        MxArray::concatenate_many(vec![&p0, &p2], Some(0)).unwrap()
    };
    let ref_state_batch = MxArray::concatenate_many(state_refs, Some(0)).unwrap();
    let ref_res = km::gdn_verify_batch_deferred(
        &qkv,
        &z,
        &a,
        &b,
        &conv_w,
        &scale,
        &dt,
        &norm_w,
        &ref_state_batch,
        &gather_conv,
        &pack2(&shared_prev_qkv),
        &pack2(&shared_prev_k),
        &pack2(&shared_prev_v),
        &pack2(&shared_prev_g),
        &pack2(&shared_prev_beta),
        &MxArray::from_int32(&roffs, &[4]).unwrap(),
        &MxArray::from_int32(&[0, 4, 4, 8], &[4]).unwrap(),
        &MxArray::from_uint32(&pmasks, &[3]).unwrap(),
        1e-6,
        true,
    )
    .unwrap()
    .expect("reference packed call must succeed");

    assert_bf16_bits_eq(&got.out, &ref_res.out, "reorder/drop out");
    assert_bf16_bits_eq(&got.conv_out, &ref_res.conv_out, "reorder/drop conv_out");
    assert_bf16_bits_eq(&got.k_tape, &ref_res.k_tape, "reorder/drop k_tape");
    assert_bf16_bits_eq(&got.v_tape, &ref_res.v_tape, "reorder/drop v_tape");
    assert_f32_bits_eq(&got.g_tape, &ref_res.g_tape, "reorder/drop g_tape");
    assert_f32_bits_eq(&got.beta_tape, &ref_res.beta_tape, "reorder/drop beta_tape");
    for (l, got_s) in got.state_outs.iter().enumerate().take(3) {
        let ref_s = ref_res
            .state_out
            .slice_axis(0, l as i64, l as i64 + 1)
            .unwrap();
        assert_f32_bits_eq(got_s, &ref_s, &format!("reorder/drop s[{l}]"));
    }

    // Part C: 6-lane and 8-lane reordered/indirect `conv_in_lane_idx` & shared
    // prior-wave `prev_*` offsets spanning both 4-lane chunks (`0..4` and `4..8`),
    // including inactive (`prev_mask == 0`) lanes in both chunks.
    let shared_conv_8 = mk_bf16(&[8, hist_len, width], 605, 0.3);
    let shared_prev_qkv_8 = mk_bf16(&[32, width], 606, 0.3);
    let shared_prev_k_8 = mk_bf16(&[32, hk, 128], 607, 0.3);
    let shared_prev_v_8 = mk_bf16(&[32, hv, 128], 608, 0.3);
    let shared_prev_g_8 = mk_f32(&[32, hv], 609, 0.2);
    let shared_prev_beta_8 = mk_f32(&[32, hv], 610, 0.3);
    for (label, cin_idx, pmasks, shared_proffs, row_counts) in [
        (
            "6-lane-indirect",
            vec![5u32, 2, 7, 0, 4, 1],
            vec![0b1101u32, 0u32, 0b101u32, 0b11u32, 0u32, 0b1111u32],
            vec![20i32, 0, 8, 0, 0, 24],
            vec![4i32, 4, 3, 5, 4, 4],
        ),
        (
            "8-lane-indirect-32rows",
            vec![7u32, 5, 3, 1, 6, 4, 2, 0],
            vec![
                0b1011u32, 0u32, 0b111u32, 0b1u32, 0b1101u32, 0u32, 0b101u32, 0b1111u32,
            ],
            vec![28i32, 0, 12, 4, 20, 0, 8, 24],
            vec![4i32; 8],
        ),
    ] {
        let num_lanes = cin_idx.len();
        let mut roffs = Vec::with_capacity(num_lanes + 1);
        roffs.push(0i32);
        let mut r_cur = 0i32;
        for &r in &row_counts {
            r_cur += r;
            roffs.push(r_cur);
        }
        let t_tot = r_cur as i64;
        let qkv8 = mk_bf16(&[1, t_tot, width], 611 + num_lanes as u64, 0.35);
        let z8 = mk_bf16(&[1, t_tot, v_width], 612 + num_lanes as u64, 0.35);
        let a8 = mk_bf16(&[1, t_tot, hv], 613 + num_lanes as u64, 0.25);
        let b8 = mk_bf16(&[1, t_tot, hv], 614 + num_lanes as u64, 0.25);
        let states8: Vec<MxArray> = (0..num_lanes)
            .map(|l| mk_f32(&[1, hv, 128, 128], 620 + l as u64 * 13, 0.25))
            .collect();
        let refs8: Vec<&MxArray> = states8.iter().collect();

        let got8 = km::gdn_verify_batch_deferred_lanes(
            &qkv8,
            &z8,
            &a8,
            &b8,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &refs8,
            &shared_conv_8,
            &shared_prev_qkv_8,
            &shared_prev_k_8,
            &shared_prev_v_8,
            &shared_prev_g_8,
            &shared_prev_beta_8,
            &roffs,
            &shared_proffs,
            &pmasks,
            &cin_idx,
            1e-6,
            true,
        )
        .unwrap()
        .unwrap_or_else(|| panic!("{label} deferred_lanes must succeed"));

        let gather_conv_parts: Vec<MxArray> = cin_idx
            .iter()
            .map(|&idx| {
                shared_conv_8
                    .slice_axis(0, idx as i64, idx as i64 + 1)
                    .unwrap()
            })
            .collect();
        let gather_conv8 =
            MxArray::concatenate_many(gather_conv_parts.iter().collect(), Some(0)).unwrap();
        let mut pack_proffs = vec![0i32];
        let mut p_cur = 0i32;
        let mut ranges: Vec<(i64, i64)> = Vec::new();
        for l in 0..num_lanes {
            if pmasks[l] != 0 {
                let start = shared_proffs[l] as i64;
                ranges.push((start, start + 4));
                p_cur += 4;
            }
            pack_proffs.push(p_cur);
        }
        let pack_slices = |arr: &MxArray| -> MxArray {
            let parts: Vec<MxArray> = ranges
                .iter()
                .map(|&(lo, hi)| arr.slice_axis(0, lo, hi).unwrap())
                .collect();
            MxArray::concatenate_many(parts.iter().collect(), Some(0)).unwrap()
        };
        let ref_state_batch8 = MxArray::concatenate_many(refs8, Some(0)).unwrap();
        let ref8 = km::gdn_verify_batch_deferred(
            &qkv8,
            &z8,
            &a8,
            &b8,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &ref_state_batch8,
            &gather_conv8,
            &pack_slices(&shared_prev_qkv_8),
            &pack_slices(&shared_prev_k_8),
            &pack_slices(&shared_prev_v_8),
            &pack_slices(&shared_prev_g_8),
            &pack_slices(&shared_prev_beta_8),
            &MxArray::from_int32(&roffs, &[roffs.len() as i64]).unwrap(),
            &MxArray::from_int32(&pack_proffs, &[pack_proffs.len() as i64]).unwrap(),
            &MxArray::from_uint32(&pmasks, &[pmasks.len() as i64]).unwrap(),
            1e-6,
            true,
        )
        .unwrap()
        .unwrap_or_else(|| panic!("{label} reference deferred must succeed"));

        assert_bf16_bits_eq(&got8.out, &ref8.out, &format!("{label} out"));
        assert_bf16_bits_eq(&got8.conv_out, &ref8.conv_out, &format!("{label} conv_out"));
        assert_bf16_bits_eq(&got8.k_tape, &ref8.k_tape, &format!("{label} k_tape"));
        assert_bf16_bits_eq(&got8.v_tape, &ref8.v_tape, &format!("{label} v_tape"));
        assert_f32_bits_eq(&got8.g_tape, &ref8.g_tape, &format!("{label} g_tape"));
        assert_f32_bits_eq(
            &got8.beta_tape,
            &ref8.beta_tape,
            &format!("{label} beta_tape"),
        );
        assert_eq!(got8.state_outs.len(), num_lanes);
        for (l, got_s) in got8.state_outs.iter().enumerate() {
            let ref_s = ref8
                .state_out
                .slice_axis(0, l as i64, l as i64 + 1)
                .unwrap();
            assert_f32_bits_eq(got_s, &ref_s, &format!("{label} s[{l}]"));
        }
    }
}

#[test]
fn paged_indexer_balanced_inline_nax_tiles_multi_lane_parity() {
    use mlx_core::kernels::qwen4::metal as km;
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let heads = 4usize;
    let dim = 128usize;
    let topk = 64usize;
    let rows_per_page = 8usize;
    let scale = 1.0f32 / (dim as f32).sqrt();

    // 4-lane paged index pool with distinct non-identity block_tables per lane.
    let max_pages = 40usize; // 320 blocks per lane
    let num_pages = 200usize;
    let plane_raw = MxArray::from_float32(
        &det_f32(num_pages * rows_per_page * dim, 801, 0.5),
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let plane_f32 = plane_raw.to_float32().unwrap().to_vec();

    let mut bt_vals = vec![0i32; 4 * max_pages];
    for lane in 0..4usize {
        for p in 0..max_pages {
            bt_vals[lane * max_pages + p] = ((lane * 47 + p * 13 + 7) % num_pages) as i32;
        }
    }
    let bt = MxArray::from_int32(&bt_vals, &[4, max_pages as i64]).unwrap();

    let cpu_select_row = |lane: usize, q_row: &[f32], nb: usize| -> (Vec<i32>, Vec<f32>) {
        let lane_bt = &bt_vals[lane * max_pages..(lane + 1) * max_pages];
        let mut scored: Vec<(f32, i32)> = (0..nb)
            .map(|blk| {
                let phys = lane_bt[blk / rows_per_page] as usize;
                let slot = blk % rows_per_page;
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

    let lane_base_nb = [140i32, 210, 175, 240];
    let layouts: &[(&str, &[usize])] = &[
        ("4x4", &[4, 4, 4, 4]),
        ("6+5+5", &[6, 5, 5]),
        ("6+6", &[6, 6]),
        ("9", &[9]),
        ("1x4", &[1, 1, 1, 1]),
    ];

    for (case_idx, &(label, lane_counts)) in layouts.iter().enumerate() {
        let mut r2l_vals = Vec::new();
        let mut nb_vals = Vec::new();
        for (l, &cnt) in lane_counts.iter().enumerate() {
            for j in 0..cnt {
                r2l_vals.push(l as i32);
                nb_vals.push(lane_base_nb[l] + j as i32);
            }
        }
        let total_rows = r2l_vals.len();
        let max_nb = *nb_vals.iter().max().unwrap() as usize;
        let iq = MxArray::from_float32(
            &det_f32(total_rows * heads * dim, 900 + case_idx as u64 * 37, 0.5),
            &[total_rows as i64, heads as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let r2l = MxArray::from_int32(&r2l_vals, &[total_rows as i64]).unwrap();
        let nb_arr = MxArray::from_int32(&nb_vals, &[total_rows as i64]).unwrap();

        let sel = km::paged_indexer_select(&iq, &plane_raw, &bt, &r2l, &nb_arr, topk, max_nb)
            .unwrap()
            .expect("paged_indexer_select must succeed on Metal");
        let got_all = sel.to_int32().unwrap().to_vec();
        let iq_f32 = iq.to_float32().unwrap().to_vec();

        for r in 0..total_rows {
            let row_ids = &got_all[r * topk..(r + 1) * topk];
            let row_nb = nb_vals[r];
            for j in 0..topk {
                assert!(
                    row_ids[j] >= 0 && row_ids[j] < row_nb,
                    "{label} row={r} j={j}: id {} out of [0, {row_nb})",
                    row_ids[j]
                );
                if j > 0 {
                    assert!(
                        row_ids[j] > row_ids[j - 1],
                        "{label} row={r} j={j}: not strictly ascending ({} <= {})",
                        row_ids[j],
                        row_ids[j - 1]
                    );
                }
            }
            let q_row = &iq_f32[r * heads * dim..(r + 1) * heads * dim];
            let (ref_ids, all_scores) =
                cpu_select_row(r2l_vals[r] as usize, q_row, row_nb as usize);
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
                "{label} row={r}: topk score sum mismatch got={got_sum} ref={ref_sum} rel={rel}"
            );
        }
    }
}

#[test]
fn safetensors_skip_indexer_q_proj_when_not_sparse_parity() {
    let fixture = mlx_core_tests::fixture("qwen4-exp/bf16");
    let raw_config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixture.join("config.json")).unwrap()).unwrap();
    let c = mlx_core::models::qwen4_exp::config::Config::parse(&raw_config).unwrap();
    let mut store =
        mlx_core::models::qwen4_exp::weights::Store::open_fixture(&fixture, None).unwrap();
    store.prepare_fixture_hot().unwrap();
    let mut decoder = Decoder::new(c, store).unwrap();
    assert!(!decoder.gguf(), "bf16 fixture must be safetensors");
    let qsa_layer = (0..decoder.config.num_hidden_layers)
        .find(|&i| !decoder.config.linear(i))
        .expect("fixture must contain at least one QSA layer");
    let h = decoder.config.hidden_size as i64;
    let t = decoder.config.indexer_budget.clamp(1, 4);
    let x = MxArray::from_float32(&det_f32(t * h as usize, 913, 0.3), &[1, t as i64, h])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let proj_skip = decoder.attention_projections(&x, qsa_layer).unwrap();
    assert_eq!(
        proj_skip.iq.shape_at(2).unwrap(),
        0,
        "safetensors iq must be empty when !need_indexer_q"
    );
    let proj_full = decoder
        .attention_projections_with_indexer_q(&x, qsa_layer, true)
        .unwrap();
    assert_eq!(
        proj_full.iq.shape_at(2).unwrap(),
        (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64
    );
    let got_ik = proj_skip.ik.to_float32().unwrap();
    let want_ik = proj_full.ik.to_float32().unwrap();
    assert_eq!(got_ik.len(), want_ik.len());
    let max_diff = got_ik
        .iter()
        .zip(want_ik.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-3,
        "safetensors K-only slice mismatch vs full index_qk_proj: max_diff={max_diff}"
    );
}
