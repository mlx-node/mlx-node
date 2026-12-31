use mlx_core::array::{DType, MxArray};
use mlx_core::kernels::qwen4::metal as km;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::tree_metal::{
    legacy_paged_indexer_select_and_score_old, merge_sparse_tree_topk,
    round_trip_fp8_e4m3fn_like_pool,
};

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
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

fn cpu_block_score(
    q_row: &[f32],
    plane_f32: &[f32],
    bt_vals: &[i32],
    rows_per_page: usize,
    heads: usize,
    dim: usize,
    scale: f32,
    blk: usize,
) -> f32 {
    let phys = bt_vals[blk / rows_per_page] as usize;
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
    s * scale
}

/// Verifies `paged_indexer_select_with_scores` matches `paged_indexer_select`
/// IDs bit-for-bit and matches reference FP32 `scores_old` across:
/// - `nb == 0`, `nb < topk` (padding `-1` / `-1.0f`), `nb == topk`
/// - `nb == 4096` (legacy Pass-1 cache boundary)
/// - `nb == 8192` (32K ctx boundary)
/// - `nb == 12000` (48K ctx inside bumped `kPass1CacheElems = 16`)
/// - `nb == 16384` (64K ctx upper boundary of `kPass1CacheElems = 16`)
/// - `nb == 20000` (80K ctx uncached fallback path)
///   in narrow SIMD (`T = 1`), NAX (`T = 8`), and the NAX q-resident path
///   with a zero-padded 8th row (`T = 7`).
#[test]
fn paged_indexer_select_with_scores_matches_reference_across_context_regimes() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let heads = 4usize;
    let dim = 128usize;
    let topk = 512usize;
    let rows_per_page = 8usize;
    let scale = 1.0f32 / (dim as f32).sqrt();

    // 2500 pages * 8 blocks/page = 20,000 blocks (80K tokens).
    let num_pages = 2500usize;
    let plane_bf16 = MxArray::from_float32(
        &det_f32(num_pages * rows_per_page * dim, 1009, 0.5),
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let plane_f32 = plane_bf16.to_float32().unwrap().to_vec();

    // Coprime permutation of physical pages (gcd(173, 2500) == 1).
    let bt_vals: Vec<i32> = (0..num_pages)
        .map(|p| ((p * 173 + 29) % num_pages) as i32)
        .collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();

    for &(t, nb) in &[
        (1usize, 0usize),
        (1, 200),
        (7, 200),
        (8, 200),
        (8, 512),
        (1, 4096),
        (7, 4096),
        (8, 4096),
        (8, 8192),
        (1, 12000),
        (8, 12000),
        (8, 16384),
        (1, 20000),
        (7, 20000),
        (8, 20000),
    ] {
        let iq = MxArray::from_float32(
            &det_f32(t * heads * dim, 2027 + (t * 97 + nb) as u64, 0.5),
            &[t as i64, heads as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let iq_f32 = iq.to_float32().unwrap().to_vec();
        let r2l = MxArray::zeros(&[t as i64], Some(DType::Int32)).unwrap();
        let nb_arr = MxArray::from_int32(&vec![nb as i32; t], &[t as i64]).unwrap();

        let (sel, scores) =
            km::paged_indexer_select_with_scores(&iq, &plane_bf16, &bt, &r2l, &nb_arr, topk, nb)
                .unwrap()
                .expect("paged_indexer_select_with_scores must succeed on Metal");
        let sel_plain = km::paged_indexer_select(&iq, &plane_bf16, &bt, &r2l, &nb_arr, topk, nb)
            .unwrap()
            .expect("paged_indexer_select must succeed on Metal");

        let got_ids = sel.to_int32().unwrap().to_vec();
        let plain_ids = sel_plain.to_int32().unwrap().to_vec();
        let got_scores = scores.to_float32().unwrap().to_vec();

        // Bit-exact ID parity with plain `paged_indexer_select`.
        assert_eq!(
            got_ids, plain_ids,
            "T={t} nb={nb}: IDs diverged from plain paged_indexer_select"
        );

        for r in 0..t {
            let q_row = &iq_f32[r * heads * dim..(r + 1) * heads * dim];
            let row_ids = &got_ids[r * topk..(r + 1) * topk];
            let row_scores = &got_scores[r * topk..(r + 1) * topk];

            if nb <= topk {
                for k in 0..topk {
                    if k < nb {
                        assert_eq!(row_ids[k], k as i32, "T={t} nb={nb} r={r} k={k}");
                        let want = cpu_block_score(
                            q_row,
                            &plane_f32,
                            &bt_vals,
                            rows_per_page,
                            heads,
                            dim,
                            scale,
                            k,
                        );
                        let diff = (row_scores[k] - want).abs();
                        assert!(
                            diff < 1e-4,
                            "T={t} nb={nb} r={r} k={k}: score got={} want={} diff={diff}",
                            row_scores[k],
                            want
                        );
                    } else {
                        assert_eq!(row_ids[k], -1, "T={t} nb={nb} r={r} k={k} pad id");
                        assert_eq!(
                            row_scores[k].to_bits(),
                            (-1.0f32).to_bits(),
                            "T={t} nb={nb} r={r} k={k} pad score"
                        );
                    }
                }
            } else {
                for k in 0..topk {
                    let blk = row_ids[k];
                    assert!(
                        blk >= 0 && (blk as usize) < nb,
                        "T={t} nb={nb} r={r} k={k}: out-of-range id {blk}"
                    );
                    if k > 0 {
                        assert!(
                            blk > row_ids[k - 1],
                            "T={t} nb={nb} r={r} k={k}: not strictly ascending"
                        );
                    }
                    let want = cpu_block_score(
                        q_row,
                        &plane_f32,
                        &bt_vals,
                        rows_per_page,
                        heads,
                        dim,
                        scale,
                        blk as usize,
                    );
                    let diff = (row_scores[k] - want).abs();
                    assert!(
                        diff < 1e-4,
                        "T={t} nb={nb} r={r} k={k} blk={blk}: score got={} want={} diff={diff}",
                        row_scores[k],
                        want
                    );
                }

                // Verify top-k optimality against full CPU sort on row 0.
                if r == 0 {
                    let mut all: Vec<f32> = (0..nb)
                        .map(|b| {
                            cpu_block_score(
                                q_row,
                                &plane_f32,
                                &bt_vals,
                                rows_per_page,
                                heads,
                                dim,
                                scale,
                                b,
                            )
                        })
                        .collect();
                    let got_sum: f64 = row_ids.iter().map(|&id| all[id as usize] as f64).sum();
                    all.sort_by(|a, b| b.total_cmp(a));
                    let ref_sum: f64 = all.iter().take(topk).map(|&v| v as f64).sum();
                    let rel = ((got_sum - ref_sum).abs() / ref_sum.abs().max(1e-6)) as f32;
                    assert!(
                        rel < 1e-4,
                        "T={t} nb={nb}: topk sum mismatch got={got_sum} ref={ref_sum} rel={rel}"
                    );
                }
            }
        }
    }
}

/// Verifies exact earliest-ID tie-breaking and score emission in
/// `paged_indexer_select_with_scores` across Pass-1 cache boundaries
/// (`nb = 4096, 8192, 12000, 16384, 20000`), including:
/// 1. All-zero ReLU ties (forces `hist[0] = nb > 4096`, exercising Pass 2 & 3
///    `pass1_keys` reuse when `nb <= 16384` and uncached fallback when `nb = 20000`).
/// 2. Two-tier exact positive score ties where a sparse subset of blocks ties high
///    and remaining blocks tie low.
#[test]
fn paged_indexer_select_with_scores_exact_ties_across_cache_boundaries() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let heads = 4usize;
    let dim = 128usize;
    let topk = 512usize;
    let rows_per_page = 8usize;
    let num_pages = 2500usize; // 20,000 blocks
    let bt_vals: Vec<i32> = (0..num_pages as i32).collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();

    // Case 1: All-zero ReLU ties (`q = +1.0`, `k = -1.0` -> every dot = -128 -> ReLU = 0.0).
    let iq_pos = MxArray::from_float32(
        &vec![1.0f32; 4 * heads * dim],
        &[4, heads as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let plane_neg = MxArray::from_float32(
        &vec![-1.0f32; num_pages * rows_per_page * dim],
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let r2l = MxArray::zeros(&[4], Some(DType::Int32)).unwrap();
    let expected_first_512: Vec<i32> = (0..topk as i32).collect();

    for &nb in &[4096usize, 8192, 12000, 16384, 20000] {
        let nb_arr = MxArray::from_int32(&[nb as i32; 4], &[4]).unwrap();
        let (sel, scores) =
            km::paged_indexer_select_with_scores(&iq_pos, &plane_neg, &bt, &r2l, &nb_arr, topk, nb)
                .unwrap()
                .expect("paged_indexer_select_with_scores must succeed");
        let ids = sel.to_int32().unwrap().to_vec();
        let sc = scores.to_float32().unwrap().to_vec();
        for r in 0..4 {
            assert_eq!(
                &ids[r * topk..(r + 1) * topk],
                expected_first_512.as_slice(),
                "all-zero tie nb={nb} r={r}: expected earliest IDs 0..512"
            );
            assert!(
                sc[r * topk..(r + 1) * topk]
                    .iter()
                    .all(|&v| v.to_bits() == 0.0f32.to_bits()),
                "all-zero tie nb={nb} r={r}: expected exact +0.0f scores"
            );
        }
    }

    // Case 2: Two-tier positive ties: blocks with `b % 50 == 7` get key=2.0,
    // all other blocks get key=1.0 (q=1.0). Every high block must win, and the
    // remaining slots must go to the earliest low-tier blocks!
    let mut plane_vals = vec![1.0f32; num_pages * rows_per_page * dim];
    for b in 0..(num_pages * rows_per_page) {
        if b % 50 == 7 {
            let off = b * dim;
            plane_vals[off..off + dim].fill(2.0f32);
        }
    }
    let plane_tied = MxArray::from_float32(
        &plane_vals,
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let scale = 1.0f32 / (dim as f32).sqrt();
    let want_hi = (4.0 * 128.0 * 2.0) * scale;
    let want_lo = (4.0 * 128.0 * 1.0) * scale;

    for &nb in &[4096usize, 8192, 12000, 16384, 20000] {
        let nb_arr = MxArray::from_int32(&[nb as i32; 4], &[4]).unwrap();
        let (sel, scores) = km::paged_indexer_select_with_scores(
            &iq_pos,
            &plane_tied,
            &bt,
            &r2l,
            &nb_arr,
            topk,
            nb,
        )
        .unwrap()
        .expect("paged_indexer_select_with_scores must succeed");
        let ids = sel.to_int32().unwrap().to_vec();
        let sc = scores.to_float32().unwrap().to_vec();

        // Build exact reference: all high blocks (earliest first) + earliest low blocks, sorted ascending.
        let mut ref_ids: Vec<i32> = (0..nb as i32).filter(|&b| b % 50 == 7).collect();
        if ref_ids.len() > topk {
            ref_ids.truncate(topk);
        } else {
            for b in 0..nb as i32 {
                if ref_ids.len() == topk {
                    break;
                }
                if b % 50 != 7 {
                    ref_ids.push(b);
                }
            }
        }
        ref_ids.sort_unstable();

        for r in 0..4 {
            assert_eq!(
                &ids[r * topk..(r + 1) * topk],
                ref_ids.as_slice(),
                "two-tier tie nb={nb} r={r}: IDs mismatch"
            );
            for (k, &blk) in ref_ids.iter().enumerate() {
                let want = if blk % 50 == 7 { want_hi } else { want_lo };
                let got = sc[r * topk + k];
                assert!(
                    (got - want).abs() < 1e-4,
                    "two-tier tie nb={nb} r={r} k={k} blk={blk}: score got={got} want={want}"
                );
            }
        }
    }
}

/// Helper: runs both reference `tree_metal::merge_sparse_tree_topk` and fused
/// Metal `km::merge_sparse_tree_topk` (with both `Bool` and `Int32` `valid_new`)
/// and asserts BIT-EXACT equality on both `final_selected` and `eff_ancestors`.
#[allow(clippy::too_many_arguments)]
fn assert_fused_merge_bit_exact(
    label: &str,
    sel_old_vals: &[i32],
    scores_old_vals: &[f32],
    scores_new_vals: &[f32],
    valid_new_vals: &[i32],
    init_anc_vals: &[u32],
    bmasks_row_major: &[u32],
    t: usize,
    topk: usize,
    max_extra: usize,
) {
    let sel_old = MxArray::from_int32(sel_old_vals, &[t as i64, topk as i64]).unwrap();
    let scores_old = MxArray::from_float32(scores_old_vals, &[t as i64, topk as i64]).unwrap();
    let scores_new = MxArray::from_float32(scores_new_vals, &[t as i64, max_extra as i64]).unwrap();
    let valid_i32 = MxArray::from_int32(valid_new_vals, &[t as i64, max_extra as i64]).unwrap();
    let zero_i32 = MxArray::from_int32(&[0], &[1]).unwrap();
    let valid_bool = valid_i32.not_equal(&zero_i32).unwrap();
    let init_anc = MxArray::from_uint32(init_anc_vals, &[t as i64]).unwrap();
    let bmasks_flat =
        MxArray::from_uint32(bmasks_row_major, &[t as i64, max_extra as i64]).unwrap();

    let mut bmasks_per_e = Vec::with_capacity(max_extra);
    for e in 0..max_extra {
        let col: Vec<u32> = (0..t)
            .map(|r| bmasks_row_major[r * max_extra + e])
            .collect();
        bmasks_per_e.push(MxArray::from_uint32(&col, &[t as i64]).unwrap());
    }

    for prefer_latest in [false, true] {
        let (ref_sel, ref_anc) = merge_sparse_tree_topk(
            &sel_old,
            &scores_old,
            &scores_new,
            &valid_bool,
            &init_anc,
            &bmasks_per_e,
            t,
            topk,
            prefer_latest,
        )
        .unwrap();
        let ref_sel_v = ref_sel.to_int32().unwrap().to_vec();
        let ref_anc_v = ref_anc.to_uint32().unwrap().to_vec();

        for (vlabel, valid_arr) in [("bool", &valid_bool), ("i32", &valid_i32)] {
            let (gpu_sel, gpu_anc) = km::merge_sparse_tree_topk(
                &sel_old,
                &scores_old,
                &scores_new,
                valid_arr,
                &init_anc,
                &bmasks_flat,
                prefer_latest,
            )
            .unwrap()
            .expect("km::merge_sparse_tree_topk must succeed on Metal");
            let gpu_sel_v = gpu_sel.to_int32().unwrap().to_vec();
            let gpu_anc_v = gpu_anc.to_uint32().unwrap().to_vec();

            assert_eq!(
                gpu_sel_v, ref_sel_v,
                "{label} prefer_latest={prefer_latest} valid={vlabel}: selected mismatch"
            );
            assert_eq!(
                gpu_anc_v, ref_anc_v,
                "{label} prefer_latest={prefer_latest} valid={vlabel}: ancestors mismatch"
            );
        }
    }
}

/// Bit-exact parity of fused `qwen4_merge_sparse_tree_topk` against reference
/// `merge_sparse_tree_topk` across random scores, injected cutoff ties,
/// `max_extra = 1..=4` (and `8`), `topk in {1, 2, 16, 64, 512}`, mixed
/// dense/sparse rows, mixed valid/invalid entries, and `nb < topk` `-1` padding.
#[test]
fn fused_merge_sparse_tree_topk_bit_exact_random_and_mixed_rows() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let t = 16usize;
    for &topk in &[1usize, 2, 16, 64, 512] {
        for &max_extra in &[1usize, 2, 3, 4, 8] {
            let seed = (topk as u64) * 131 + (max_extra as u64) * 17 + 42;
            let raw_old = det_f32(t * topk, seed, 2.0);
            let raw_new = det_f32(t * max_extra, seed + 777, 2.0);

            let mut sel_old = vec![0i32; t * topk];
            let mut scores_old = vec![0.0f32; t * topk];
            let mut scores_new = vec![-1.0f32; t * max_extra];
            let mut valid_new = vec![0i32; t * max_extra];
            let mut init_anc = vec![0u32; t];
            let mut bmasks = vec![0u32; t * max_extra];

            for r in 0..t {
                // Mix of row kinds:
                // - r % 5 == 0: dense row (all invalid, all bmasks == 0, bit 31 clear)
                // - r % 5 == 1: sparse row with extra == 0 (all invalid, all bmasks == 0, bit 31 set)
                // - r % 5 == 2: sparse row with nb < topk (trailing -1 / -1.0f slots)
                // - r % 5 == 3: sparse row with injected exact ties to min(scores_old)
                // - r % 5 == 4: general sparse row with mixed valid/invalid slots
                let nb_old = if r % 5 == 2 && topk > 1 {
                    (topk / 2).max(1)
                } else {
                    topk
                };
                for k in 0..topk {
                    if k < nb_old {
                        sel_old[r * topk + k] = (k * 3 + r) as i32;
                        // Non-negative ReLU-like scores with discrete quantization on tie rows.
                        let s = raw_old[r * topk + k].max(0.0);
                        scores_old[r * topk + k] = if r % 5 == 3 {
                            (s * 4.0).floor() * 0.25
                        } else {
                            s
                        };
                    } else {
                        sel_old[r * topk + k] = -1;
                        scores_old[r * topk + k] = -1.0f32;
                    }
                }

                if r.is_multiple_of(5) {
                    init_anc[r] = (1u32 << ((r % 15) + 1)) - 1;
                    continue;
                }
                if r % 5 == 1 {
                    init_anc[r] = 0x8000_0000u32 | 0x0003_000Fu32;
                    continue;
                }

                let mut anc_bits = 0x8000_0000u32 | 0x0001_0000u32;
                let min_old = scores_old[r * topk..(r + 1) * topk]
                    .iter()
                    .copied()
                    .fold(f32::INFINITY, f32::min);
                for e in 0..max_extra {
                    let is_valid = if r % 5 == 4 {
                        (e + r).is_multiple_of(2)
                    } else {
                        e <= (r % max_extra)
                    };
                    if is_valid {
                        valid_new[r * max_extra + e] = 1;
                        // Assign disjoint bit positions across e (within bits 0..15 / 17..30).
                        let bit = 1u32 << (e * 2);
                        bmasks[r * max_extra + e] = bit;
                        anc_bits |= bit;
                        let cand = raw_new[r * max_extra + e].max(0.0);
                        scores_new[r * max_extra + e] = if r % 5 == 3 && e.is_multiple_of(2) {
                            min_old
                        } else {
                            cand
                        };
                    }
                }
                init_anc[r] = anc_bits;
            }

            assert_fused_merge_bit_exact(
                &format!("random_mixed topk={topk} max_extra={max_extra}"),
                &sel_old,
                &scores_old,
                &scores_new,
                &valid_new,
                &init_anc,
                &bmasks,
                t,
                topk,
                max_extra,
            );
        }
    }
}

/// Bit-exact parity on adversarial edge cases:
/// - Exact multi-way ties, eviction of an earlier new block, `-1` slot filling
/// - `NaN` in `scores_old` (slots 0 and >256) and `NaN` in `scores_new`
/// - `-INFINITY`, `+INFINITY`, `-0.0` vs `+0.0` ties
/// - Invalid candidate carrying a non-zero `bmask`
/// - Full `topk = 512` ReLU-0 cutoff ties with `max_extra = 4`
#[test]
fn fused_merge_sparse_tree_topk_bit_exact_ties_nan_inf_and_cutoff_edges() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    // 1. Exact edge-case matrix at topk = 2, max_extra = 2 (10 rows).
    let b0 = 0x0003_0003u32;
    let b1 = 0x0000_003Cu32;
    let tail = 0x0000_0040u32;
    let sparse_init = 0x8000_0000u32 | b0 | b1 | tail;
    let dense_init = 0x0000_000Fu32;

    let sel_old = vec![
        0, 1, // Row 0: old=[2.0, 2.0], new=[2.0, 5.0]
        0, 1, // Row 1: old=[3.0, 1.0], new=[0.5, 1.0]
        0, -1, // Row 2: old=[1.0, -1.0], new=[1.0, 4.0] (new1 evicts new0 in earliest mode)
        0, 1, // Row 3: old=[0.0, 0.0], new=[0.0, 0.0] (ReLU-0 cutoff tie)
        0, 1, // Row 4: dense passthrough
        0, 1, // Row 5: NaN in scores_old[0]
        0, 1, // Row 6: NaN in scores_new[0], finite winning scores_new[1]
        0, 1, // Row 7: -INF in scores_old vs -INF and 0.0 in scores_new
        0, 1, // Row 8: +INF everywhere
        0, 1, // Row 9: -0.0 vs +0.0 and invalid candidate with non-zero bmask
    ];
    let scores_old = vec![
        2.0,
        2.0,
        3.0,
        1.0,
        1.0,
        -1.0,
        0.0,
        0.0,
        1.0,
        1.0,
        f32::NAN,
        1.0,
        2.0,
        1.0,
        f32::NEG_INFINITY,
        0.5,
        f32::INFINITY,
        f32::INFINITY,
        -0.0,
        0.0,
    ];
    let scores_new = vec![
        2.0,
        5.0,
        0.5,
        1.0,
        1.0,
        4.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        10.0,
        20.0,
        f32::NAN,
        5.0,
        f32::NEG_INFINITY,
        0.0,
        f32::INFINITY,
        f32::INFINITY,
        0.0,
        9.0,
    ];
    let valid_new = vec![
        1, 1, // Row 0
        1, 1, // Row 1
        1, 1, // Row 2
        1, 1, // Row 3
        0, 0, // Row 4
        1, 1, // Row 5
        1, 1, // Row 6
        1, 1, // Row 7
        1, 1, // Row 8
        1, 0, // Row 9: e=1 invalid but bmask=b1 non-zero
    ];
    let init_anc = vec![
        sparse_init,
        sparse_init,
        sparse_init,
        sparse_init,
        dense_init,
        sparse_init,
        sparse_init,
        sparse_init,
        sparse_init,
        sparse_init,
    ];
    let bmasks = vec![
        b0, b1, b0, b1, b0, b1, b0, b1, 0, 0, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1,
    ];

    assert_fused_merge_bit_exact(
        "adversarial_edges_topk2",
        &sel_old,
        &scores_old,
        &scores_new,
        &valid_new,
        &init_anc,
        &bmasks,
        10,
        2,
        2,
    );

    // 2. Full Flash-Next topk = 512, max_extra = 4: ReLU-0 ties, NaN in slot 499 (>256),
    //    and -INF tie at slot 300.
    let t = 4usize;
    let topk = 512usize;
    let max_extra = 4usize;
    let mut sel512 = vec![0i32; t * topk];
    let mut sc512 = vec![0.0f32; t * topk];
    for r in 0..t {
        for k in 0..topk {
            sel512[r * topk + k] = k as i32;
        }
    }
    // Row 0: all 0.0 ReLU cutoff ties.
    // Row 1: NaN at slot 499 (second 256-stride chunk!).
    sc512[topk..2 * topk].fill(1.0);
    sc512[topk + 499] = f32::NAN;
    // Row 2: -INF at slots 100 and 400, rest 1.0.
    sc512[2 * topk..3 * topk].fill(1.0);
    sc512[2 * topk + 100] = f32::NEG_INFINITY;
    sc512[2 * topk + 400] = f32::NEG_INFINITY;
    // Row 3: nb < topk (only 100 valid old blocks, 412 empty -1/-1.0f slots).
    for k in 0..topk {
        if k < 100 {
            sc512[3 * topk + k] = 0.5;
        } else {
            sel512[3 * topk + k] = -1;
            sc512[3 * topk + k] = -1.0;
        }
    }

    let new512 = vec![
        0.0,
        0.0,
        0.0,
        0.0, // Row 0: exact ReLU-0 cutoff ties
        9.0,
        9.0,
        9.0,
        9.0, // Row 1: blocked by NaN in slot 499
        f32::NEG_INFINITY,
        0.0,
        0.5,
        2.0, // Row 2: -INF tie + positive replacements
        0.0,
        0.5,
        0.5,
        1.0, // Row 3: fills -1 slots
    ];
    let valid512 = vec![1i32; t * max_extra];
    let bm_bits = [0x0001u32, 0x0002, 0x0004, 0x0008];
    let init512 = vec![0x8000_000Fu32; t];
    let mut bmasks512 = Vec::with_capacity(t * max_extra);
    for _ in 0..t {
        bmasks512.extend_from_slice(&bm_bits);
    }

    assert_fused_merge_bit_exact(
        "adversarial_edges_topk512",
        &sel512,
        &sc512,
        &new512,
        &valid512,
        &init512,
        &bmasks512,
        t,
        topk,
        max_extra,
    );
}

/// End-to-end parity test of the 2-dispatch Regime 3 Metal pipeline
/// (`paged_indexer_select_with_scores` + `merge_sparse_tree_topk_qk`)
/// against the reference MLX path (`paged_indexer_select_with_scores` scores /
/// F32 matmul `all_new_scores` + `tree_metal::merge_sparse_tree_topk`) across
/// `pre_index_blocks < topk`, `== topk`, and `> topk` (`6000` blocks = 24K ctx),
/// plus exact ReLU-0 tie parity.
#[test]
fn fused_merge_sparse_tree_topk_qk_end_to_end_regime3_parity() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let t = 16usize;
    let heads = 4usize;
    let dim = 128usize;
    let topk = 512usize;
    let max_extra = 4usize;
    let k_new = 6usize;
    let rows_per_page = 8usize;
    let num_pages = 800usize; // 6400 blocks
    let idx_scale = 1.0f32 / (dim as f32).sqrt();

    let plane = MxArray::from_float32(
        &det_f32(num_pages * rows_per_page * dim, 31337, 0.5),
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let bt_vals: Vec<i32> = (0..num_pages)
        .map(|p| ((p * 37 + 11) % num_pages) as i32)
        .collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();
    let r2l = MxArray::zeros(&[t as i64], Some(DType::Int32)).unwrap();

    // Build realistic tree row metadata: rows 0..3 dense, 4..5 sparse extra=0,
    // 6..15 sparse with extra in 1..=4 sharing `k_new = 6` unique blocks.
    let mut row_uid = vec![0i32; t * max_extra];
    let mut row_valid = vec![0i32; t * max_extra];
    let mut bmasks_flat = vec![0u32; t * max_extra];
    let mut init_anc_vals = vec![0u32; t];
    for r in 0..t {
        if r < 4 {
            init_anc_vals[r] = (1u32 << (r + 1)) - 1;
        } else if r < 6 {
            init_anc_vals[r] = 0x8000_0000u32 | 0x0001_003Fu32;
        } else {
            let extra = ((r - 6) % max_extra) + 1;
            let mut mask = 0x8000_0000u32 | 0x0001_0000u32;
            for e in 0..extra {
                row_uid[r * max_extra + e] = ((r + e) % k_new) as i32;
                row_valid[r * max_extra + e] = 1;
                let bm = 1u32 << (e * 3);
                bmasks_flat[r * max_extra + e] = bm;
                mask |= bm;
            }
            init_anc_vals[r] = mask;
        }
    }
    let row_uid_arr = MxArray::from_int32(&row_uid, &[t as i64, max_extra as i64]).unwrap();
    let row_valid_i32 = MxArray::from_int32(&row_valid, &[t as i64, max_extra as i64]).unwrap();
    let zero_i32 = MxArray::from_int32(&[0], &[1]).unwrap();
    let row_valid_bool = row_valid_i32.not_equal(&zero_i32).unwrap();
    let init_anc_arr = MxArray::from_uint32(&init_anc_vals, &[t as i64]).unwrap();
    let bmasks_flat_arr =
        MxArray::from_uint32(&bmasks_flat, &[t as i64, max_extra as i64]).unwrap();
    let mut bmasks_per_e = Vec::with_capacity(max_extra);
    for e in 0..max_extra {
        let col: Vec<u32> = (0..t).map(|r| bmasks_flat[r * max_extra + e]).collect();
        bmasks_per_e.push(MxArray::from_uint32(&col, &[t as i64]).unwrap());
    }
    let neg_one_f32 = MxArray::from_float32(&[-1.0], &[1]).unwrap();

    // Test both positive random keys (amplified to separate scores cleanly beyond 1 ULP)
    // and exact ReLU-0 zero-tie keys across pre_index_blocks in {0, 200, 512, 6000}.
    for &(case_name, zero_tie) in &[("general_random", false), ("exact_relu0_tie", true)] {
        let iq_bf16 = if zero_tie {
            MxArray::from_float32(
                &vec![1.0f32; t * heads * dim],
                &[t as i64, heads as i64, dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
        } else {
            MxArray::from_float32(
                &det_f32(t * heads * dim, 4242, 0.5),
                &[t as i64, heads as i64, dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
        };
        let new_keys_bf16 = if zero_tie {
            MxArray::from_float32(&vec![-1.0f32; k_new * dim], &[k_new as i64, dim as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        } else {
            // Boost new keys slightly so some clearly win and some clearly lose.
            let mut vals = det_f32(k_new * dim, 9999, 1.0);
            for (idx, v) in vals.iter_mut().enumerate() {
                let blk = idx / dim;
                *v *= if blk.is_multiple_of(2) { 1.5 } else { 0.2 };
            }
            MxArray::from_float32(&vals, &[k_new as i64, dim as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };
        let active_plane = if zero_tie {
            MxArray::from_float32(
                &vec![-1.0f32; num_pages * rows_per_page * dim],
                &[num_pages as i64, rows_per_page as i64, dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
        } else {
            plane.clone()
        };

        let iq_f32 = iq_bf16.astype(DType::Float32).unwrap();
        let new_keys_t = new_keys_bf16
            .astype(DType::Float32)
            .unwrap()
            .transpose(None)
            .unwrap();
        let all_new_scores = iq_f32
            .matmul(&new_keys_t)
            .unwrap()
            .clip(Some(0.0), None)
            .unwrap()
            .sum(Some(&[1]), Some(false))
            .unwrap()
            .mul_scalar(idx_scale as f64)
            .unwrap();
        let ref_scores_new = row_valid_bool
            .where_(
                &all_new_scores.take_along_axis(&row_uid_arr, 1).unwrap(),
                &neg_one_f32,
            )
            .unwrap();

        for &pre_blocks in &[0usize, 200, 512, 6000] {
            let nb_arr = MxArray::from_int32(&vec![pre_blocks as i32; t], &[t as i64]).unwrap();
            let (sel_old, scores_old) = km::paged_indexer_select_with_scores(
                &iq_bf16,
                &active_plane,
                &bt,
                &r2l,
                &nb_arr,
                topk,
                pre_blocks,
            )
            .unwrap()
            .expect("paged_indexer_select_with_scores must succeed");

            let (got_sel, got_anc) = km::merge_sparse_tree_topk_qk(
                &sel_old,
                &scores_old,
                &iq_bf16,
                &new_keys_bf16,
                &row_uid_arr,
                &row_valid_i32,
                &init_anc_arr,
                &bmasks_flat_arr,
                idx_scale,
                false,
            )
            .unwrap()
            .expect("merge_sparse_tree_topk_qk must succeed");

            let (ref_sel, ref_anc) = merge_sparse_tree_topk(
                &sel_old,
                &scores_old,
                &ref_scores_new,
                &row_valid_bool,
                &init_anc_arr,
                &bmasks_per_e,
                t,
                topk,
                false,
            )
            .unwrap();

            assert_eq!(
                got_sel.to_int32().unwrap().as_ref(),
                ref_sel.to_int32().unwrap().as_ref(),
                "{case_name} pre_blocks={pre_blocks}: selected mismatch"
            );
            assert_eq!(
                got_anc.to_uint32().unwrap().as_ref(),
                ref_anc.to_uint32().unwrap().as_ref(),
                "{case_name} pre_blocks={pre_blocks}: ancestors mismatch"
            );
        }
    }
}

/// Regression test for older `MLX_PAGED_ATTN_METALLIB` fallback in Regime 3:
/// when `paged_indexer_select_with_scores` is unavailable but the legacy
/// earliest-wins `paged_indexer_select` (`qwen4_paged_indexer_select_radix11`)
/// is present, `legacy_paged_indexer_select_and_score_old` + earliest-wins
/// merge (`prefer_latest_on_tie = false`) MUST match
/// `paged_indexer_select_with_scores` + earliest-wins merge bit-for-bit on an
/// exact ReLU-clipped score tie at the top-k cutoff (whereas falling back to
/// MLX `argpartition` + latest-wins would wrongly pick later tied old blocks
/// and evict an older tied block for a tied new block).
#[test]
fn legacy_paged_indexer_select_fallback_preserves_earliest_wins_on_relu_tie() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let t = 8usize;
    let heads = 4usize;
    let dim = 128usize;
    let topk = 512usize;
    let pre_blocks = 1024usize;
    let rows_per_page = 8usize;
    let num_pages = pre_blocks / rows_per_page; // 128 pages
    let max_extra = 4usize;
    let k_new = 4usize;
    let idx_scale = (1.0f32 / (dim as f32).sqrt()) as f64;

    // Non-identity coprime page table (gcd(37, 128) == 1) to exercise
    // `gather_plane_blocks` logical->physical page translation.
    let bt_vals: Vec<i32> = (0..num_pages)
        .map(|p| ((p * 37 + 11) % num_pages) as i32)
        .collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();
    let r2l = MxArray::zeros(&[t as i64], Some(DType::Int32)).unwrap();
    let pre_nb_arr = MxArray::from_int32(&vec![pre_blocks as i32; t], &[t as i64]).unwrap();

    let iq_bf16 = MxArray::from_float32(
        &vec![1.0f32; t * heads * dim],
        &[t as i64, heads as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();

    // Row 0..2: dense rows; Row 2..8: sparse rows seeing `extra` in 1..=4 new blocks
    // with uid 0 (ReLU-0 tie), uid 1 (high winner), uid 2 (ReLU-0 tie), uid 3 (mid winner).
    let mut row_uid = vec![0i32; t * max_extra];
    let mut row_valid = vec![0i32; t * max_extra];
    let mut bmasks_flat = vec![0u32; t * max_extra];
    let mut init_anc_vals = vec![0u32; t];
    for r in 0..t {
        if r < 2 {
            init_anc_vals[r] = (1u32 << (r + 1)) - 1;
        } else {
            let extra = ((r - 2) % max_extra) + 1;
            let mut mask = 0x8000_0000u32 | 0x0001_0000u32;
            for e in 0..extra {
                row_uid[r * max_extra + e] = (e % k_new) as i32;
                row_valid[r * max_extra + e] = 1;
                let bm = 1u32 << (e * 3);
                bmasks_flat[r * max_extra + e] = bm;
                mask |= bm;
            }
            init_anc_vals[r] = mask;
        }
    }
    let row_uid_arr = MxArray::from_int32(&row_uid, &[t as i64, max_extra as i64]).unwrap();
    let row_valid_i32 = MxArray::from_int32(&row_valid, &[t as i64, max_extra as i64]).unwrap();
    let zero_i32 = MxArray::from_int32(&[0], &[1]).unwrap();
    let row_valid_bool = row_valid_i32.not_equal(&zero_i32).unwrap();
    let init_anc_arr = MxArray::from_uint32(&init_anc_vals, &[t as i64]).unwrap();
    let bmasks_flat_arr =
        MxArray::from_uint32(&bmasks_flat, &[t as i64, max_extra as i64]).unwrap();
    let mut bmasks_per_e = Vec::with_capacity(max_extra);
    for e in 0..max_extra {
        let col: Vec<u32> = (0..t).map(|r| bmasks_flat[r * max_extra + e]).collect();
        bmasks_per_e.push(MxArray::from_uint32(&col, &[t as i64]).unwrap());
    }
    let neg_one_f32 = MxArray::from_float32(&[-1.0], &[1]).unwrap();

    for &(case_name, two_tier) in &[
        ("two_tier_relu0_cutoff_tie", true),
        ("all_zero_relu0_tie", false),
    ] {
        // Build paged index plane `[num_pages, rows_per_page, dim]` indexed through `bt_vals`.
        // Also keep logical-order `[pre_blocks, dim]` keys for the MLX `argpartition` contrast.
        let mut plane_vals = vec![-1.0f32; num_pages * rows_per_page * dim];
        let mut logical_vals = vec![-1.0f32; pre_blocks * dim];
        if two_tier {
            // 200 high blocks (`b < 1000 && b % 5 == 3`) with key=+2.0,
            // remaining 824 blocks with key=-1.0 -> exact ReLU-0 tie at topk=512 cutoff!
            for b in 0..pre_blocks {
                if b < 1000 && b % 5 == 3 {
                    let phys = bt_vals[b / rows_per_page] as usize;
                    let slot = b % rows_per_page;
                    let p_off = (phys * rows_per_page + slot) * dim;
                    plane_vals[p_off..p_off + dim].fill(2.0f32);
                    let l_off = b * dim;
                    logical_vals[l_off..l_off + dim].fill(2.0f32);
                }
            }
        }
        let plane = MxArray::from_float32(
            &plane_vals,
            &[num_pages as i64, rows_per_page as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

        let new_key_fills = if two_tier {
            [-1.0f32, 3.0f32, -0.5f32, 1.0f32]
        } else {
            [-1.0f32, -1.0f32, -1.0f32, -1.0f32]
        };
        let mut new_key_vals = Vec::with_capacity(k_new * dim);
        for fill in new_key_fills {
            new_key_vals.extend(std::iter::repeat_n(fill, dim));
        }
        let new_keys_bf16 = MxArray::from_float32(&new_key_vals, &[k_new as i64, dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // Guard: `legacy_paged_indexer_select_and_score_old` must decline `pre_index_blocks <= topk`.
        let small_nb_arr = MxArray::from_int32(&vec![topk as i32; t], &[t as i64]).unwrap();
        assert!(
            legacy_paged_indexer_select_and_score_old(
                &iq_bf16,
                &plane,
                &bt,
                &r2l,
                &small_nb_arr,
                topk,
                topk,
                idx_scale,
            )
            .unwrap()
            .is_none(),
            "{case_name}: legacy helper must return None when pre_index_blocks <= topk"
        );

        // Path 1 (Reference): current metallib `paged_indexer_select_with_scores`
        // + fused earliest-wins `merge_sparse_tree_topk_qk(..., false)`.
        let (ref_sel_old, ref_scores_old) = km::paged_indexer_select_with_scores(
            &iq_bf16,
            &plane,
            &bt,
            &r2l,
            &pre_nb_arr,
            topk,
            pre_blocks,
        )
        .unwrap()
        .expect("paged_indexer_select_with_scores must succeed");
        let (ref_sel, ref_anc) = km::merge_sparse_tree_topk_qk(
            &ref_sel_old,
            &ref_scores_old,
            &iq_bf16,
            &new_keys_bf16,
            &row_uid_arr,
            &row_valid_i32,
            &init_anc_arr,
            &bmasks_flat_arr,
            idx_scale as f32,
            false,
        )
        .unwrap()
        .expect("merge_sparse_tree_topk_qk must succeed");

        // Path 2 (Legacy fallback): `legacy_paged_indexer_select_and_score_old`
        // (uses `paged_indexer_select` + `gather_plane_blocks` + cached `iq_rot_f32`)
        // + MLX earliest-wins `merge_sparse_tree_topk(..., false)`.
        let (leg_sel_old, leg_scores_old, leg_iq_f32) = legacy_paged_indexer_select_and_score_old(
            &iq_bf16,
            &plane,
            &bt,
            &r2l,
            &pre_nb_arr,
            topk,
            pre_blocks,
            idx_scale,
        )
        .unwrap()
        .expect("legacy_paged_indexer_select_and_score_old must succeed on Metal");

        // Selected old IDs and recomputed F32 scores must match bit-for-bit.
        assert_eq!(
            leg_sel_old.to_int32().unwrap().as_ref(),
            ref_sel_old.to_int32().unwrap().as_ref(),
            "{case_name}: legacy sel_old diverged from paged_indexer_select_with_scores"
        );
        let leg_sc_bits: Vec<u32> = leg_scores_old
            .to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let ref_sc_bits: Vec<u32> = ref_scores_old
            .to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            leg_sc_bits, ref_sc_bits,
            "{case_name}: legacy gathered scores_old diverged bit-wise from paged_indexer_select_with_scores"
        );

        // Reuse returned `leg_iq_f32` for new-block scoring just like `tree_metal.rs`.
        let new_keys_t = new_keys_bf16
            .astype(DType::Float32)
            .unwrap()
            .transpose(None)
            .unwrap();
        let all_new_scores = leg_iq_f32
            .matmul(&new_keys_t)
            .unwrap()
            .clip(Some(0.0), None)
            .unwrap()
            .sum(Some(&[1]), Some(false))
            .unwrap()
            .mul_scalar(idx_scale)
            .unwrap();
        let scores_new = row_valid_bool
            .where_(
                &all_new_scores.take_along_axis(&row_uid_arr, 1).unwrap(),
                &neg_one_f32,
            )
            .unwrap();

        let (leg_mlx_sel, leg_mlx_anc) = merge_sparse_tree_topk(
            &leg_sel_old,
            &leg_scores_old,
            &scores_new,
            &row_valid_bool,
            &init_anc_arr,
            &bmasks_per_e,
            t,
            topk,
            false,
        )
        .unwrap();
        assert_eq!(
            leg_mlx_sel.to_int32().unwrap().as_ref(),
            ref_sel.to_int32().unwrap().as_ref(),
            "{case_name}: legacy + MLX earliest-wins final_selected mismatch"
        );
        assert_eq!(
            leg_mlx_anc.to_uint32().unwrap().as_ref(),
            ref_anc.to_uint32().unwrap().as_ref(),
            "{case_name}: legacy + MLX earliest-wins eff_ancestors mismatch"
        );

        // Path 3: Legacy selector + gathered scores paired with fused Metal earliest-wins merge.
        let (leg_gpu_sel, leg_gpu_anc) = km::merge_sparse_tree_topk_qk(
            &leg_sel_old,
            &leg_scores_old,
            &iq_bf16,
            &new_keys_bf16,
            &row_uid_arr,
            &row_valid_i32,
            &init_anc_arr,
            &bmasks_flat_arr,
            idx_scale as f32,
            false,
        )
        .unwrap()
        .expect("merge_sparse_tree_topk_qk must succeed");
        assert_eq!(
            leg_gpu_sel.to_int32().unwrap().as_ref(),
            ref_sel.to_int32().unwrap().as_ref(),
            "{case_name}: legacy + Metal earliest-wins final_selected mismatch"
        );
        assert_eq!(
            leg_gpu_anc.to_uint32().unwrap().as_ref(),
            ref_anc.to_uint32().unwrap().as_ref(),
            "{case_name}: legacy + Metal earliest-wins eff_ancestors mismatch"
        );

        // Contrast: confirm the previous buggy fallback (MLX `argpartition` + latest-wins
        // `prefer_latest_on_tie = true`) WOULD diverge on this exact ReLU-0 cutoff tie,
        // wrongly keeping later old blocks and wrongly admitting tied new blocks.
        let logical_keys_t = MxArray::from_float32(&logical_vals, &[pre_blocks as i64, dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .transpose(None)
            .unwrap();
        let all_old_scores = leg_iq_f32
            .matmul(&logical_keys_t)
            .unwrap()
            .clip(Some(0.0), None)
            .unwrap()
            .sum(Some(&[1]), Some(false))
            .unwrap()
            .mul_scalar(idx_scale)
            .unwrap();
        let argp_sel_old = all_old_scores
            .argpartition(-(topk as i32), Some(-1))
            .unwrap()
            .slice_axis(1, (pre_blocks - topk) as i64, pre_blocks as i64)
            .unwrap()
            .astype(DType::Int32)
            .unwrap()
            .sort(Some(1))
            .unwrap();
        let argp_scores_old = all_old_scores.take_along_axis(&argp_sel_old, 1).unwrap();
        let (latest_sel, latest_anc) = merge_sparse_tree_topk(
            &argp_sel_old,
            &argp_scores_old,
            &scores_new,
            &row_valid_bool,
            &init_anc_arr,
            &bmasks_per_e,
            t,
            topk,
            true,
        )
        .unwrap();
        assert_ne!(
            latest_sel.to_int32().unwrap().as_ref(),
            ref_sel.to_int32().unwrap().as_ref(),
            "{case_name}: latest-wins argpartition fallback should diverge on cutoff tie"
        );
        assert_ne!(
            latest_anc.to_uint32().unwrap().as_ref(),
            ref_anc.to_uint32().unwrap().as_ref(),
            "{case_name}: latest-wins merge should wrongly admit tied new blocks"
        );
    }
}

/// Regression test for multi-K-tile `score_grid_y` reduction across `> 8`-row
/// spans (`T = 12`, `T = 16`), ragged multi-lane inline spans (`[12, 5]`), and
/// wide prefill grids (`T = 1280` with `grid_q = 80 >= 2 * cores`, `target_tiles = 8`),
/// including non-32-aligned `nb` tails. Every NAX-scored row must match single-row
/// SIMD (`T = 1`) selection bit-for-bit.
#[test]
fn paged_indexer_multi_k_tile_m16_and_prefill_parity() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let heads = 4usize;
    let dim = 128usize;
    let topk = 512usize;
    let rows_per_page = 8usize;
    let max_nb = 16_384usize;
    let num_pages = max_nb / rows_per_page;

    let plane = MxArray::from_float32(
        &det_f32(num_pages * rows_per_page * dim, 0xA11C_E916, 0.5),
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let bt_lane0: Vec<i32> = (0..num_pages)
        .map(|p| ((p * 173 + 29) % num_pages) as i32)
        .collect();
    let bt_lane1: Vec<i32> = (0..num_pages)
        .map(|p| ((p * 131 + 7) % num_pages) as i32)
        .collect();
    let mut bt_2lane_vals = Vec::with_capacity(num_pages * 2);
    bt_2lane_vals.extend_from_slice(&bt_lane0);
    bt_2lane_vals.extend_from_slice(&bt_lane1);
    let bt_1lane = MxArray::from_int32(&bt_lane0, &[1, num_pages as i64]).unwrap();
    let bt_2lane = MxArray::from_int32(&bt_2lane_vals, &[2, num_pages as i64]).unwrap();

    let check_rows_against_simd = |label: &str,
                                   iq: &MxArray,
                                   bt: &MxArray,
                                   r2l_vals: &[i32],
                                   nb_vals: &[i32],
                                   got_ids: &[i32],
                                   got_scores: Option<&[f32]>,
                                   probe_rows: &[usize]| {
        for &r in probe_rows {
            let iq_r = iq.slice_axis(0, r as i64, (r + 1) as i64).unwrap();
            let r2l_r = MxArray::from_int32(&[r2l_vals[r]], &[1]).unwrap();
            let nb_r = nb_vals[r] as usize;
            let nb_arr_r = MxArray::from_int32(&[nb_vals[r]], &[1]).unwrap();
            let (ref_ids_arr, ref_sc_arr) = km::paged_indexer_select_with_scores(
                &iq_r, &plane, bt, &r2l_r, &nb_arr_r, topk, nb_r,
            )
            .unwrap()
            .expect("single-row SIMD reference");
            let ref_ids = ref_ids_arr.to_int32().unwrap();
            let got_row_ids = &got_ids[r * topk..(r + 1) * topk];
            assert_eq!(
                got_row_ids,
                ref_ids.as_ref(),
                "{label}: row {r} (nb={nb_r}) IDs diverged from T=1 SIMD reference"
            );
            if let Some(sc_all) = got_scores {
                let ref_sc = ref_sc_arr.to_float32().unwrap();
                let got_row_sc = &sc_all[r * topk..(r + 1) * topk];
                for j in 0..topk {
                    let d = (got_row_sc[j] - ref_sc[j]).abs();
                    assert!(
                        d <= 1e-3,
                        "{label}: row {r} col {j} score mismatch got={} ref={}",
                        got_row_sc[j],
                        ref_sc[j]
                    );
                }
            }
        }
    };

    // 1. Solo 9..16-row decode spans (including non-32-aligned tail `nb = 8203`, `16381`).
    for &(rows, nb) in &[(12usize, 8203usize), (16, 16_381)] {
        let iq = MxArray::from_float32(
            &det_f32(rows * heads * dim, 0xBEEF_0000 ^ (rows as u64), 0.5),
            &[rows as i64, heads as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let r2l_vals = vec![0i32; rows];
        let nb_vals: Vec<i32> = (0..rows).map(|r| (nb - (r % 5)) as i32).collect();
        let r2l = MxArray::from_int32(&r2l_vals, &[rows as i64]).unwrap();
        let nb_arr = MxArray::from_int32(&nb_vals, &[rows as i64]).unwrap();
        let (ids_arr, sc_arr) =
            km::paged_indexer_select_with_scores(&iq, &plane, &bt_1lane, &r2l, &nb_arr, topk, nb)
                .unwrap()
                .expect("solo m16 multi-k-tile");
        let ids = ids_arr.to_int32().unwrap();
        let sc = sc_arr.to_float32().unwrap();
        check_rows_against_simd(
            &format!("solo T={rows} nb={nb}"),
            &iq,
            &bt_1lane,
            &r2l_vals,
            &nb_vals,
            ids.as_ref(),
            Some(sc.as_ref()),
            &[0, 7, 8, rows - 1],
        );
    }

    // 2. Ragged multi-lane inline spans `[12, 5]` (triggers `max_span_len = 12 > 8`).
    {
        let rows = 17usize;
        let nb = 16_379usize;
        let iq = MxArray::from_float32(
            &det_f32(rows * heads * dim, 0xCAFE_1205, 0.5),
            &[rows as i64, heads as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let mut r2l_vals = vec![0i32; 12];
        r2l_vals.extend(std::iter::repeat_n(1i32, 5));
        let nb_vals: Vec<i32> = (0..rows)
            .map(|r| if r < 12 { nb as i32 } else { 10_245i32 })
            .collect();
        let r2l = MxArray::from_int32(&r2l_vals, &[rows as i64]).unwrap();
        let nb_arr = MxArray::from_int32(&nb_vals, &[rows as i64]).unwrap();
        let ids_arr = km::paged_indexer_select(&iq, &plane, &bt_2lane, &r2l, &nb_arr, topk, nb)
            .unwrap()
            .expect("ragged inline [12, 5] multi-k-tile");
        let ids = ids_arr.to_int32().unwrap();
        check_rows_against_simd(
            "ragged [12,5]",
            &iq,
            &bt_2lane,
            &r2l_vals,
            &nb_vals,
            ids.as_ref(),
            None,
            &[0, 8, 11, 12, 16],
        );
    }

    // 3. Wide prefill grid (`T = 1280`, `grid_q = 80 >= 2 * cores` -> `target_tiles = 8`).
    {
        let rows = 1280usize;
        let nb = 16_381usize;
        let iq = MxArray::from_float32(
            &det_f32(rows * heads * dim, 0xF00D_1280, 0.5),
            &[rows as i64, heads as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let r2l_vals = vec![0i32; rows];
        let nb_vals: Vec<i32> = (0..rows)
            .map(|r| (nb - (rows - 1 - r) / 4) as i32)
            .collect();
        let r2l = MxArray::from_int32(&r2l_vals, &[rows as i64]).unwrap();
        let nb_arr = MxArray::from_int32(&nb_vals, &[rows as i64]).unwrap();
        let ids_arr = km::paged_indexer_select(&iq, &plane, &bt_1lane, &r2l, &nb_arr, topk, nb)
            .unwrap()
            .expect("wide prefill T=1280 multi-k-tile");
        let ids = ids_arr.to_int32().unwrap();
        check_rows_against_simd(
            "prefill T=1280 nb=16381",
            &iq,
            &bt_1lane,
            &r2l_vals,
            &nb_vals,
            ids.as_ref(),
            None,
            &[0, 15, 16, 639, 1264, 1279],
        );
    }

    // 4. ResidentOnly `T = 16` (`9..16` span) with multi-word zero gaps, partial
    // words, and a non-32-aligned tail word (`nb = 16381`), verified bit-exact
    // against single-row `T = 1` SIMD resident selection.
    {
        let rows = 16usize;
        let nb = 16_381usize;
        let res_words = nb.div_ceil(32);
        let iq = MxArray::from_float32(
            &det_f32(rows * heads * dim, 0x5EED_051D, 0.5),
            &[rows as i64, heads as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let r2l_vals = vec![0i32; rows];
        let nb_vals: Vec<i32> = (0..rows).map(|r| (nb - (r % 7)) as i32).collect();
        let mut res_bits = vec![0u32; res_words];
        for (w, slot) in res_bits.iter_mut().enumerate() {
            // Mix multi-word zero gaps (`w % 5 == 1 || w % 5 == 2`), sparse words,
            // dense words, and a populated tail word so `cur_tile`/`next_tile`
            // skipping in `qwen4_paged_indexer_score_nax_resident` is stressed.
            *slot = match w % 5 {
                0 => 0xA55A_3C0Fu32,
                1 | 2 => 0u32,
                3 => 0xFFFF_FFFFu32,
                _ => 0x0F01_8042u32,
            };
        }
        res_bits[res_words - 1] = 0xFFFF_FFFFu32; // exercises tail masking (`rem < 32`)
        let r2l = MxArray::from_int32(&r2l_vals, &[rows as i64]).unwrap();
        let nb_arr = MxArray::from_int32(&nb_vals, &[rows as i64]).unwrap();
        let res_arr = MxArray::from_uint32(&res_bits, &[res_words as i64]).unwrap();

        let got_ids_arr = km::paged_indexer_select_resident_only(
            &iq, &plane, &bt_1lane, &r2l, &nb_arr, &res_arr, topk, nb,
        )
        .unwrap()
        .expect("resident-only T=16 multi-k-tile");
        let got_ids = got_ids_arr.to_int32().unwrap();
        for &r in &[0usize, 7, 8, 15] {
            let iq_r = iq.slice_axis(0, r as i64, (r + 1) as i64).unwrap();
            let r2l_r = MxArray::from_int32(&[0i32], &[1]).unwrap();
            let nb_r = nb_vals[r] as usize;
            let nb_arr_r = MxArray::from_int32(&[nb_vals[r]], &[1]).unwrap();
            let ref_ids_arr = km::paged_indexer_select_resident_only(
                &iq_r, &plane, &bt_1lane, &r2l_r, &nb_arr_r, &res_arr, topk, nb_r,
            )
            .unwrap()
            .expect("single-row SIMD resident reference");
            let ref_ids = ref_ids_arr.to_int32().unwrap();
            assert_eq!(
                &got_ids[r * topk..(r + 1) * topk],
                ref_ids.as_ref(),
                "resident-only T=16 nb={nb_r} row {r} diverged from T=1 SIMD reference"
            );
        }
    }
}

/// Ignored microbenchmark for the QSA block-indexer score + radix-select path
/// at tree-verify / speculative-verify shapes (`T = 7`, `topk = 512`).
///
/// Run one case set with:
/// ```text
/// cargo test -p mlx-core-tests --test qwen4_exp --release \
///   paged_indexer_verify_microbench -- --ignored --nocapture --test-threads=1
/// ```
/// Environment:
/// - `INDEXER_BENCH_T`: row count (default 7)
/// - `INDEXER_BENCH_LAYERS`: QSA layers evaluated in one graph (default 10;
///   each layer reads its own copied key plane, like the real 10-layer verify)
/// - `INDEXER_BENCH_ITERS`: timed samples per case (default 7)
/// - `INDEXER_BENCH_NBS`: comma-separated block counts
///   (default `2048,8192,32768,131072`)
/// - `INDEXER_BENCH_SERIAL`: if set, chain each layer's `nb_per_row` through a
///   zero-valued slice of the previous layer's selected IDs, serializing the
///   QSA indexer calls like the decoder's layer dependencies do.
///
/// Prints the median per-layer eval time (`eval_arrays` of all layer outputs)
/// for `emit_scores=0/1` and the implied key-plane read bandwidth per layer.
#[test]
#[ignore = "indexer GPU microbenchmark; run manually with --ignored --nocapture"]
fn paged_indexer_verify_microbench() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let heads = 4usize;
    let dim = 128usize;
    let topk = 512usize;
    let rows_per_page = 8usize;

    let rows: usize = std::env::var("INDEXER_BENCH_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let layers: usize = std::env::var("INDEXER_BENCH_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let iters: usize = std::env::var("INDEXER_BENCH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let serial = std::env::var("INDEXER_BENCH_SERIAL").is_ok();
    let nbs: Vec<usize> = std::env::var("INDEXER_BENCH_NBS")
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![2048, 8192, 32768, 131_072]);
    let max_nb = *nbs.iter().max().unwrap();
    assert!(
        max_nb.is_multiple_of(rows_per_page),
        "INDEXER_BENCH_NBS entries must be multiples of {rows_per_page}"
    );

    let num_pages = max_nb / rows_per_page;
    let plane_base = MxArray::from_float32(
        &det_f32(num_pages * rows_per_page * dim, 0x5A5A_2026, 0.5),
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let planes: Vec<MxArray> = (0..layers).map(|_| plane_base.copy().unwrap()).collect();
    // Coprime (odd) page permutation: all pages are read, but not in order.
    let bt_vals: Vec<i32> = (0..num_pages)
        .map(|p| ((p * 173 + 29) % num_pages) as i32)
        .collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();
    let iq_base = MxArray::from_float32(
        &det_f32(rows * heads * dim, 0xC0FF_EE42, 0.5),
        &[rows as i64, heads as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let iqs: Vec<MxArray> = (0..layers).map(|_| iq_base.copy().unwrap()).collect();
    let r2l = MxArray::zeros(&[rows as i64], Some(DType::Int32)).unwrap();

    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };

    for &nb in &nbs {
        let nb_base = MxArray::from_int32(&vec![nb as i32; rows], &[rows as i64]).unwrap();
        let nb_base_f32 = nb_base.astype(DType::Float32).unwrap();
        for emit in [false, true] {
            let timed = || -> (f64, f64) {
                let t0 = std::time::Instant::now();
                let mut outputs: Vec<MxArray> = Vec::with_capacity(layers * 2);
                let mut prev_sel: Option<MxArray> = None;
                for layer in 0..layers {
                    let nb_arr = if serial {
                        if let Some(prev) = prev_sel.as_ref() {
                            let dep = prev
                                .slice_axis(1, 0, 1)
                                .unwrap()
                                .reshape(&[rows as i64])
                                .unwrap()
                                .astype(DType::Float32)
                                .unwrap()
                                .mul_scalar(0.0)
                                .unwrap();
                            nb_base_f32.add(&dep).unwrap().astype(DType::Int32).unwrap()
                        } else {
                            nb_base_f32.astype(DType::Int32).unwrap()
                        }
                    } else {
                        nb_base.clone()
                    };
                    if emit {
                        let (sel, scores) = km::paged_indexer_select_with_scores(
                            &iqs[layer],
                            &planes[layer],
                            &bt,
                            &r2l,
                            &nb_arr,
                            topk,
                            nb,
                        )
                        .unwrap()
                        .expect("paged_indexer_select_with_scores");
                        prev_sel = Some(sel.clone());
                        outputs.push(sel);
                        outputs.push(scores);
                    } else {
                        let sel = km::paged_indexer_select(
                            &iqs[layer],
                            &planes[layer],
                            &bt,
                            &r2l,
                            &nb_arr,
                            topk,
                            nb,
                        )
                        .unwrap()
                        .expect("paged_indexer_select");
                        prev_sel = Some(sel.clone());
                        outputs.push(sel);
                    }
                }
                let build = t0.elapsed().as_secs_f64();
                let refs: Vec<&MxArray> = outputs.iter().collect();
                let t1 = std::time::Instant::now();
                MxArray::eval_arrays(&refs).unwrap();
                mlx_core::array::synchronize();
                (build, t1.elapsed().as_secs_f64())
            };
            // Warmup (also fills the allocator cache for the scratch buffers).
            for _ in 0..2 {
                let _ = timed();
            }
            mlx_core::array::synchronize();
            let samples: Vec<(f64, f64)> = (0..iters).map(|_| timed()).collect();
            let builds: Vec<f64> = samples.iter().map(|s| s.0 / layers as f64).collect();
            let evals: Vec<f64> = samples.iter().map(|s| s.1 / layers as f64).collect();
            let med_build = median(builds.clone());
            let med_eval = median(evals.clone());
            let min_eval = evals.iter().cloned().fold(f64::INFINITY, f64::min);
            let key_bytes = nb as f64 * dim as f64 * 2.0; // BF16 key plane read once
            println!(
                "indexer T={rows} layers={layers} nb={nb} emit_scores={} iters={iters} \
                 eval_med={:.3}ms/layer eval_min={:.3}ms/layer build_med={:.3}ms/layer \
                 key_plane={:.2}MB throughput={:.1}GB/s",
                emit as u8,
                med_eval * 1e3,
                min_eval * 1e3,
                med_build * 1e3,
                key_bytes / 1e6,
                key_bytes / med_eval / 1e9
            );
        }
    }
}

/// Regression for Regime 3 speculative FP8 index scoring vs sequential Metal AR:
///
/// When the RAM `LayerKVPool` index plane uses `MetalDtype::Fp8E4M3`, sequential
/// AR stores each completed block through `mlx_paged_index_store` (E4M3FN) before
/// scoring it, whereas Regime 3 tree verification scores newly completed blocks
/// out-of-band before commit. A raw BF16 key of `1.0546875` strictly beats an
/// older cutoff block of `1.0`, but rounds to `1.0` in E4M3FN so the earlier
/// block wins the cutoff tie. Verifies:
/// 1. `round_trip_fp8_e4m3fn_like_pool` matches `store_index_rows` + `index_rows`
///    bit-for-bit across normal ties (`1.0546875 -> 1.0`), `NaN -> 0.0`,
///    `±Inf / ±500.0 -> ±448.0`, and subnormals.
/// 2. Both fused `merge_sparse_tree_topk_qk` and fallback `matmul` +
///    `merge_sparse_tree_topk` match sequential Metal AR (`store_index_rows` +
///    `paged_indexer_select`) on the exact `1.0` vs `1.0546875` cutoff tie.
#[cfg(target_os = "macos")]
#[test]
fn fp8_regime3_cutoff_tie_matches_sequential_metal_ar() {
    use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{BlockAllocator, LayerKVPool, PageLayout, PagedAttentionConfig};
    use std::sync::{Arc, Mutex};

    let dim = 128usize;
    let heads = 4usize;
    let topk = 4usize;
    let pre_blocks = 8usize; // 1 full 32-token page (8 index blocks)
    let page_size = 32u32;
    let idx_scale = 1.0f32 / (dim as f32).sqrt();

    let cfg = PagedAttentionConfig {
        block_size: page_size,
        gpu_memory_mb: mlx_paged_attn::MIN_GPU_MEMORY_MB,
        head_size: 256,
        num_kv_heads: 2,
        num_layers: 1,
        max_seq_len: Some(256),
        max_batch_size: Some(4),
    };
    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: 8,
        index_dimension: dim as u32,
    };
    let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, page_size)));
    let pool =
        LayerKVPool::new_with_index_dtype(cfg, 4, 4, MetalDtype::Int8, layout, MetalDtype::Fp8E4M3)
            .unwrap();
    let mut adapter = PagedKVCacheAdapter::new(allocator, Arc::new(pool), page_size).unwrap();
    adapter.reset_for_new_request(1).unwrap();
    // Reserve 2 pages (64 tokens = 16 index blocks: 0..8 old, 8..16 new).
    adapter.record_tokens(&vec![1u32; 64]).unwrap();

    // 1. Edge-value round-trip parity: `round_trip_fp8_e4m3fn_like_pool` must
    //    match `store_index_rows` (`qwen4_fp8_e4m3_encode`) + `index_rows`
    //    bit-for-bit across ties, NaN, +/-Inf, overflow saturation, and subnormals.
    let mut edge_row = vec![0.0f32; dim];
    edge_row[0] = 1.0546875; // exact BF16, rounds to 1.0 in E4M3FN
    edge_row[1] = 1.0;
    edge_row[2] = f32::NAN;
    edge_row[3] = f32::INFINITY;
    edge_row[4] = f32::NEG_INFINITY;
    edge_row[5] = 500.0;
    edge_row[6] = -500.0;
    edge_row[7] = 1.0 / 256.0; // subnormal in E4M3FN
    edge_row[8] = -1.0 / 512.0;
    let edge_bf16 = MxArray::from_float32(&edge_row, &[1, dim as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let rt_bf16 = round_trip_fp8_e4m3fn_like_pool(&edge_bf16).unwrap();
    adapter.store_index_rows(0, &edge_bf16, 0).unwrap();
    let pool_rt = adapter.index_rows(0, 1).unwrap();
    MxArray::eval_arrays(&[&rt_bf16, &pool_rt]).unwrap();
    let rt_f32 = rt_bf16
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let pool_f32 = pool_rt
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(rt_f32[0], 1.0, "1.0546875 BF16 must round to 1.0 in E4M3FN");
    assert_eq!(rt_f32[2], 0.0, "NaN must map to 0.0 matching pool writer");
    assert_eq!(rt_f32[3], 448.0, "+Inf must saturate to +448.0");
    assert_eq!(rt_f32[4], -448.0, "-Inf must saturate to -448.0");
    for d in 0..dim {
        assert_eq!(
            rt_f32[d].to_bits(),
            pool_f32[d].to_bits(),
            "dim {d}: round_trip_fp8_e4m3fn_like_pool ({}) != pool writer ({})",
            rt_f32[d],
            pool_f32[d]
        );
    }

    // 2. Cutoff-tie scenario:
    //    Old blocks 0..3: component 0 = 2.0 (rank 1..3)
    //    Old block  3:    component 0 = 1.0 (rank 4 cutoff)
    //    Old blocks 4..8: component 0 = 0.25 (below cutoff)
    //    New block  8:    raw BF16 component 0 = 1.0546875 -> rounds to 1.0 in E4M3FN
    let mut old_keys_f32 = vec![0.0f32; pre_blocks * dim];
    for b in 0..3 {
        old_keys_f32[b * dim] = 2.0;
    }
    old_keys_f32[3 * dim] = 1.0;
    for b in 4..pre_blocks {
        old_keys_f32[b * dim] = 0.25;
    }
    let old_keys_bf16 = MxArray::from_float32(&old_keys_f32, &[pre_blocks as i64, dim as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    adapter.store_index_rows(0, &old_keys_bf16, 0).unwrap();

    // Query isolates component 0 across all 4 indexer heads.
    let mut iq_f32 = vec![0.0f32; heads * dim];
    for h in 0..heads {
        iq_f32[h * dim] = 1.0;
    }
    let iq_bf16 = MxArray::from_float32(&iq_f32, &[1, heads as i64, dim as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let mut new_key_f32 = vec![0.0f32; dim];
    new_key_f32[0] = 1.0546875;
    let raw_new_bf16 = MxArray::from_float32(&new_key_f32, &[1, dim as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let quant_new_bf16 = round_trip_fp8_e4m3fn_like_pool(&raw_new_bf16).unwrap();

    let bt_ids: Vec<i32> = adapter
        .block_table()
        .unwrap()
        .block_ids()
        .iter()
        .map(|&id| id as i32)
        .collect();
    let bt = MxArray::from_int32(&bt_ids, &[1, bt_ids.len() as i64]).unwrap();
    let r2l = MxArray::from_int32(&[0], &[1]).unwrap();
    let pre_nb = MxArray::from_int32(&[pre_blocks as i32], &[1]).unwrap();
    let plane_before = adapter.index_pool_array(0).unwrap();
    assert_eq!(plane_before.dtype().unwrap(), DType::Uint8);

    let (sel_old, scores_old) = km::paged_indexer_select_with_scores(
        &iq_bf16,
        &plane_before,
        &bt,
        &r2l,
        &pre_nb,
        topk,
        pre_blocks,
    )
    .unwrap()
    .expect("paged_indexer_select_with_scores must succeed for FP8 plane");

    let row_uid = MxArray::from_int32(&[0], &[1, 1]).unwrap();
    let row_valid_i32 = MxArray::from_int32(&[1], &[1, 1]).unwrap();
    let row_valid_bool = MxArray::from_bool(&[true], &[1, 1]).unwrap();
    let init_anc = MxArray::from_uint32(&[0x1u32], &[1]).unwrap();
    let bmasks_flat = MxArray::from_uint32(&[0x1u32], &[1, 1]).unwrap();
    let bmasks_per_e = vec![MxArray::from_uint32(&[0x1u32], &[1]).unwrap()];

    // Confirm the bug reproducer: WITHOUT E4M3FN round-trip, raw BF16 1.0546875
    // beats block 3 (1.0) and evicts block 3.
    let (raw_sel, raw_anc) = km::merge_sparse_tree_topk_qk(
        &sel_old,
        &scores_old,
        &iq_bf16,
        &raw_new_bf16,
        &row_uid,
        &row_valid_i32,
        &init_anc,
        &bmasks_flat,
        idx_scale,
        false,
    )
    .unwrap()
    .expect("merge_sparse_tree_topk_qk");
    assert_eq!(
        raw_sel.to_int32().unwrap().as_ref(),
        &[0, 1, 2, -1],
        "unrounded BF16 1.0546875 should beat 1.0 (reproducing the bug before fix)"
    );
    assert_eq!(raw_anc.to_uint32().unwrap().as_ref(), &[0x1u32]);

    // Sequential Metal AR reference: commit block 8 into the FP8 pool FIRST,
    // then run `paged_indexer_select` over all 9 blocks (`0..9`).
    adapter
        .store_index_rows(0, &raw_new_bf16, pre_blocks as u32)
        .unwrap();
    let plane_after = adapter.index_pool_array(0).unwrap();
    let ar_nb = MxArray::from_int32(&[(pre_blocks + 1) as i32], &[1]).unwrap();
    let ar_sel = km::paged_indexer_select(
        &iq_bf16,
        &plane_after,
        &bt,
        &r2l,
        &ar_nb,
        topk,
        pre_blocks + 1,
    )
    .unwrap()
    .expect("sequential AR paged_indexer_select");
    assert_eq!(
        ar_sel.to_int32().unwrap().as_ref(),
        &[0, 1, 2, 3],
        "sequential Metal AR must keep earlier cutoff block 3 on E4M3FN tie"
    );

    // Fixed Regime 3 (fused `merge_sparse_tree_topk_qk`): must match sequential AR!
    let (fused_sel, fused_anc) = km::merge_sparse_tree_topk_qk(
        &sel_old,
        &scores_old,
        &iq_bf16,
        &quant_new_bf16,
        &row_uid,
        &row_valid_i32,
        &init_anc,
        &bmasks_flat,
        idx_scale,
        false,
    )
    .unwrap()
    .expect("fixed merge_sparse_tree_topk_qk");
    assert_eq!(
        fused_sel.to_int32().unwrap().as_ref(),
        &[0, 1, 2, 3],
        "fused Regime 3 merge with FP8 round-trip must match sequential Metal AR"
    );
    assert_eq!(
        fused_anc.to_uint32().unwrap().as_ref(),
        &[0u32],
        "rejected tied new block 8 must be masked out of eff_ancestors"
    );

    // Fixed Regime 3 (fallback `matmul` + `merge_sparse_tree_topk`): must match too!
    let iq_f32_arr = iq_bf16.astype(DType::Float32).unwrap();
    let quant_t = quant_new_bf16
        .astype(DType::Float32)
        .unwrap()
        .transpose(None)
        .unwrap();
    let all_new_scores = iq_f32_arr
        .matmul(&quant_t)
        .unwrap()
        .clip(Some(0.0), None)
        .unwrap()
        .sum(Some(&[1]), Some(false))
        .unwrap()
        .mul_scalar(idx_scale as f64)
        .unwrap();
    let (fb_sel, fb_anc) = merge_sparse_tree_topk(
        &sel_old,
        &scores_old,
        &all_new_scores,
        &row_valid_bool,
        &init_anc,
        &bmasks_per_e,
        1,
        topk,
        false,
    )
    .unwrap();
    assert_eq!(
        fb_sel.to_int32().unwrap().as_ref(),
        &[0, 1, 2, 3],
        "fallback Regime 3 merge with FP8 round-trip must match sequential Metal AR"
    );
    assert_eq!(fb_anc.to_uint32().unwrap().as_ref(), &[0u32]);
}
