use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::tree_metal::*;

/// Verifies `merge_sparse_tree_topk` handles exact earliest-ID tie-breaking
/// (`prefer_latest_on_tie == false`, native radix11), latest-ID tie-breaking
/// (`prefer_latest_on_tie == true`, MLX `argpartition` fallback), winning/losing
/// new blocks, empty `-1` pre-tree slots, dense passthrough, and exact ReLU-0
/// cutoff ties against MLX `argpartition`.
#[test]
fn merge_sparse_tree_topk_exact_ties_evictions_and_empty_slots() {
    let t = 5usize;
    let topk = 2usize;
    // Row 0: old=[0,1] scores=[2.0, 2.0], new=[2.0, 5.0]
    //   earliest: new0 loses tie, new1 evicts old1 (largest tied ID) -> [0,-1] + b1
    //   latest:   new0 evicts old0 (smallest tied ID), new1 evicts old1 -> [-1,-1] + b0|b1
    // Row 1: old=[0,1] scores=[3.0, 1.0], new=[0.5, 1.0]
    //   earliest: both new0 & new1 lose -> [0,1] + none
    //   latest:   new0 loses, new1 ties old1 (1.0 >= 1.0) and evicts old1 -> [0,-1] + b1
    // Row 2: old=[0,-1] scores=[1.0, -1.0], new=[1.0, 4.0]
    //   earliest: new0 fills -1, then new1 evicts new0 (larger tied ID than old0) -> [0,-1] + b1
    //   latest:   new0 fills -1, then new1 evicts old0 (smaller tied ID than new0) -> [-1,-1] + b0|b1
    // Row 3: old=[0,1] scores=[0.0, 0.0], new=[3.0, 4.0] -> both modes evict both old0 & old1
    // Row 4: dense row (valid_new=[0,0], bmask=[0,0]) -> untouched in both modes!
    let sel_old = MxArray::from_int32(&[0, 1, 0, 1, 0, -1, 0, 1, 0, 1], &[t as i64, 2]).unwrap();
    let scores_old = MxArray::from_float32(
        &[2.0, 2.0, 3.0, 1.0, 1.0, -1.0, 0.0, 0.0, 1.0, 1.0],
        &[t as i64, 2],
    )
    .unwrap();
    let scores_new = MxArray::from_float32(
        &[2.0, 5.0, 0.5, 1.0, 1.0, 4.0, 3.0, 4.0, -1.0, -1.0],
        &[t as i64, 2],
    )
    .unwrap();
    let zero = MxArray::from_int32(&[0], &[1]).unwrap();
    let valid_new = MxArray::from_int32(&[1, 1, 1, 1, 1, 1, 1, 1, 0, 0], &[t as i64, 2])
        .unwrap()
        .not_equal(&zero)
        .unwrap();

    let b0 = 0x0003_0003u32; // pre-tail bits 16,17 + tree bits 0,1
    let b1 = 0x0000_003Cu32; // tree bits 2,3,4,5
    let tail_bit = 0x0000_0040u32; // unindexed tree bit 6
    let sparse_init = 0x8000_0000u32 | b0 | b1 | tail_bit;
    let dense_init = 0x0000_000Fu32;
    let init_anc = MxArray::from_uint32(
        &[
            sparse_init,
            sparse_init,
            sparse_init,
            sparse_init,
            dense_init,
        ],
        &[t as i64],
    )
    .unwrap();
    let bm0 = MxArray::from_uint32(&[b0, b0, b0, b0, 0], &[t as i64]).unwrap();
    let bm1 = MxArray::from_uint32(&[b1, b1, b1, b1, 0], &[t as i64]).unwrap();

    // 1. Native radix11 mode (`prefer_latest_on_tie == false`): earliest IDs win ties.
    let (sel, anc) = merge_sparse_tree_topk(
        &sel_old,
        &scores_old,
        &scores_new,
        &valid_new,
        &init_anc,
        &[bm0.clone(), bm1.clone()],
        t,
        topk,
        false,
    )
    .unwrap();
    let sel_v = sel.to_int32().unwrap();
    let anc_v = anc.to_uint32().unwrap();

    assert_eq!(
        sel_v.as_ref(),
        &[
            0, -1, // Row 0: old0 kept, old1 evicted by new1
            0, 1, // Row 1: both old kept
            0, -1, // Row 2: old0 kept, empty slot taken by new1
            -1, -1, // Row 3: both old evicted by new0 & new1
            0, 1, // Row 4: dense untouched
        ]
    );
    assert_eq!(
        anc_v.as_ref(),
        &[
            0x8000_0000 | b1 | tail_bit,      // Row 0: new0 cleared, new1 + tail kept
            0x8000_0000 | tail_bit,           // Row 1: both new0 & new1 cleared, tail kept
            0x8000_0000 | b1 | tail_bit,      // Row 2: new0 evicted by new1 -> cleared!
            0x8000_0000 | b0 | b1 | tail_bit, // Row 3: both new0 & new1 kept
            dense_init,                       // Row 4: dense untouched (bit 31 == 0)
        ]
    );

    // 2. MLX `argpartition` fallback mode (`prefer_latest_on_tie == true`): latest IDs win ties.
    let (sel_l, anc_l) = merge_sparse_tree_topk(
        &sel_old,
        &scores_old,
        &scores_new,
        &valid_new,
        &init_anc,
        &[bm0, bm1],
        t,
        topk,
        true,
    )
    .unwrap();
    let sel_lv = sel_l.to_int32().unwrap();
    let anc_lv = anc_l.to_uint32().unwrap();

    assert_eq!(
        sel_lv.as_ref(),
        &[
            -1, -1, // Row 0: new0 evicts old0, new1 evicts old1
            0, -1, // Row 1: new1 ties old1 (1.0) and evicts old1
            -1, -1, // Row 2: new0 fills -1, new1 evicts old0 (smaller tied ID)
            -1, -1, // Row 3: both old evicted by new0 & new1
            0, 1, // Row 4: dense untouched
        ]
    );
    assert_eq!(
        anc_lv.as_ref(),
        &[
            0x8000_0000 | b0 | b1 | tail_bit, // Row 0: new0 + new1 + tail kept
            0x8000_0000 | b1 | tail_bit,      // Row 1: new0 cleared, new1 + tail kept
            0x8000_0000 | b0 | b1 | tail_bit, // Row 2: old0 evicted, new0 + new1 + tail kept
            0x8000_0000 | b0 | b1 | tail_bit, // Row 3: both new0 & new1 kept
            dense_init,                       // Row 4: dense untouched (bit 31 == 0)
        ]
    );

    // 3. ReLU-0 cutoff tie across 3 blocks (`topk = 2`, scores = [0.0, 0.0, 0.0]):
    //    `prefer_latest_on_tie == true` MUST match MLX `argpartition(-2)[-2:]` (`[1, 2]`),
    //    while `prefer_latest_on_tie == false` matches radix11 (`[0, 1]`).
    let zero3 = MxArray::from_float32(&[0.0, 0.0, 0.0], &[1, 3]).unwrap();
    let mlx_picks = zero3
        .argpartition(-2, Some(-1))
        .unwrap()
        .slice_axis(1, 1, 3)
        .unwrap()
        .astype(DType::Int32)
        .unwrap()
        .sort(Some(1))
        .unwrap()
        .to_int32()
        .unwrap()
        .to_vec();
    assert_eq!(mlx_picks, vec![1, 2]);

    let tie_sel_old = MxArray::from_int32(&[0, 1], &[1, 2]).unwrap();
    let tie_scores_old = MxArray::from_float32(&[0.0, 0.0], &[1, 2]).unwrap();
    let tie_scores_new = MxArray::from_float32(&[0.0], &[1, 1]).unwrap();
    let tie_valid_new = MxArray::from_int32(&[1], &[1, 1])
        .unwrap()
        .not_equal(&zero)
        .unwrap();
    let tie_b0 = 0x0000_000Fu32;
    let tie_init = MxArray::from_uint32(&[0x8000_0000 | tie_b0], &[1]).unwrap();
    let tie_bm0 = MxArray::from_uint32(&[tie_b0], &[1]).unwrap();

    let (sel_native, anc_native) = merge_sparse_tree_topk(
        &tie_sel_old,
        &tie_scores_old,
        &tie_scores_new,
        &tie_valid_new,
        &tie_init,
        std::slice::from_ref(&tie_bm0),
        1,
        2,
        false,
    )
    .unwrap();
    assert_eq!(sel_native.to_int32().unwrap().as_ref(), &[0, 1]);
    assert_eq!(anc_native.to_uint32().unwrap().as_ref(), &[0x8000_0000]);

    let (sel_fallback, anc_fallback) = merge_sparse_tree_topk(
        &tie_sel_old,
        &tie_scores_old,
        &tie_scores_new,
        &tie_valid_new,
        &tie_init,
        std::slice::from_ref(&tie_bm0),
        1,
        2,
        true,
    )
    .unwrap();
    // Kept old block 1 + kept new block 2 (`tie_b0`) == MLX `argpartition` `[1, 2]`!
    assert_eq!(sel_fallback.to_int32().unwrap().as_ref(), &[-1, 1]);
    assert_eq!(
        anc_fallback.to_uint32().unwrap().as_ref(),
        &[0x8000_0000 | tie_b0]
    );
}

#[test]
fn verify_tree_direct_metal_should_submit_pinned_vs_disk_and_depths() {
    let schedule = |num_layers: usize, ple_pinned: bool| -> Vec<usize> {
        (0..num_layers)
            .filter(|&i| verify_tree_direct_metal_should_submit(i, num_layers, ple_pinned))
            .collect()
    };

    // 40-layer Qwen4: 4 overlapped GPU/CPU waves at QSA boundaries `3 | 15 | 27`,
    // plus L0 only when PLE is disk-backed (`!ple_pinned`).
    assert_eq!(schedule(40, false), vec![0, 3, 15, 27]);
    assert_eq!(schedule(40, true), vec![3, 15, 27]);

    // Other >= 32-layer models (e.g. 32, 48) share the same QSA wave boundaries.
    assert_eq!(schedule(32, false), vec![0, 3, 15, 27]);
    assert_eq!(schedule(32, true), vec![3, 15, 27]);
    assert_eq!(schedule(48, false), vec![0, 3, 15, 27]);
    assert_eq!(schedule(48, true), vec![3, 15, 27]);

    // Mid-size models (`9..32`): L3 + midpoint `num_layers / 2` (+ L0 if unpinned).
    assert_eq!(schedule(16, false), vec![0, 3, 8]);
    assert_eq!(schedule(16, true), vec![3, 8]);
    assert_eq!(schedule(12, false), vec![0, 3, 6]);
    assert_eq!(schedule(12, true), vec![3, 6]);
    assert_eq!(schedule(9, false), vec![0, 3, 4]);
    assert_eq!(schedule(9, true), vec![3, 4]);

    // Small models (`<= 8`): L3 only (+ L0 if unpinned).
    assert_eq!(schedule(8, false), vec![0, 3]);
    assert_eq!(schedule(8, true), vec![3]);
    assert_eq!(schedule(4, false), vec![0, 3]);
    assert_eq!(schedule(4, true), vec![3]);
    assert_eq!(schedule(2, false), vec![0]);
    assert!(schedule(2, true).is_empty());
}

#[test]
fn verify_tree_flush_list_deduplicates_skips_available_and_preserves_out_order() {
    use mlx_core::models::qwen4_exp::decoder::{
        GdnVerifyTape, LayerCache, PleVerifyTape, TappedRows,
    };
    use std::collections::HashSet;

    let one = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]).unwrap();
    let make_lazy = |v: f32| -> MxArray {
        let base = MxArray::from_float32(&[v, v, v, v], &[1, 4]).unwrap();
        let arr = base.add(&one).unwrap();
        assert!(!arr.is_available(), "test array must start lazy");
        arr
    };
    let make_avail = |v: f32| -> MxArray {
        let arr = make_lazy(v);
        arr.eval();
        assert!(arr.is_available(), "evaluated test array must be available");
        arr
    };

    let x = make_lazy(1.0);
    let out_arr = make_lazy(2.0);
    let pool_write = make_lazy(3.0);
    let cache_avail_conv = make_avail(4.0);
    let cache_avail_rec = make_avail(5.0);
    let cache_avail_ple = make_avail(6.0);
    let cache_lazy_conv = make_lazy(7.0);
    let ple_conv_in = make_lazy(8.0);
    let gdn_settled = make_lazy(9.0);
    let gdn_conv = make_lazy(10.0);
    let gdn_qkv = make_lazy(11.0);
    let gdn_k = make_lazy(12.0);
    let gdn_v = make_lazy(13.0);
    let gdn_g = make_lazy(14.0);
    let gdn_beta = make_lazy(15.0);
    let qsa_tail_avail = make_avail(16.0);
    let qsa_ik = make_lazy(17.0);
    let tap_lazy = make_lazy(18.0);
    let plane_lazy = make_lazy(19.0);
    let plane_avail = make_avail(20.0);

    let mut c0 = LayerCache::default();
    c0.set_gdn_state_for_test(
        Some(cache_avail_conv.clone()),
        Some(cache_avail_rec.clone()),
    );
    c0.ple_conv = Some(cache_avail_ple.clone());
    let mut c1 = LayerCache::default();
    c1.set_gdn_state_for_test(Some(cache_lazy_conv.clone()), None);
    let caches = vec![c0, c1];

    // Deliberately duplicate `cache_lazy_conv`, `pool_write`, `x`, and `out_arr`
    // across `pool_writes`, `ticket`, and `planes`.
    let pool_writes = vec![pool_write.clone(), pool_write.clone(), out_arr.clone()];
    let planes = vec![
        plane_avail.clone(),
        plane_lazy.clone(),
        plane_lazy.clone(),
        pool_write.clone(),
        out_arr.clone(),
    ];
    let ticket = MetalTreeVerifyTicket::new_for_test(
        x.clone(),
        out_arr.clone(),
        vec![Some(PleVerifyTape {
            pre_conv: Some(cache_avail_ple.clone()),
            conv_in: ple_conv_in.clone(),
        })],
        vec![Some(GdnVerifyTape::Deferred {
            settled_state: gdn_settled.clone(),
            settled_conv: gdn_conv.clone(),
            settled_conv_origin: None,
            qkv: gdn_qkv.clone(),
            k: gdn_k.clone(),
            v: gdn_v.clone(),
            g: gdn_g.clone(),
            beta: gdn_beta.clone(),
            shared_batch: None,
        })],
        vec![Some((
            vec![qsa_tail_avail.clone(), cache_lazy_conv.clone()],
            qsa_ik.clone(),
        ))],
        Some(TappedRows {
            first: 0,
            hidden: vec![tap_lazy.clone(), tap_lazy.clone()],
        }),
    );

    // 1. Direct-Metal flush list: deduplicated, available handles skipped, `&out_arr` LAST.
    let direct = collect_verify_tree_direct_flush_list_for_test(
        &x,
        &pool_writes,
        &caches,
        &ticket,
        &planes,
        &out_arr,
    );
    let direct_ptrs: Vec<usize> = direct.iter().map(|a| a.as_raw_ptr() as usize).collect();
    let unique_direct: HashSet<usize> = direct_ptrs.iter().copied().collect();
    assert_eq!(
        direct_ptrs.len(),
        unique_direct.len(),
        "direct flush_list must contain zero duplicate handles"
    );
    assert_eq!(
        direct_ptrs.first().copied(),
        Some(x.as_raw_ptr() as usize),
        "&x must appear first in direct flush_list"
    );
    assert_eq!(
        direct_ptrs.last().copied(),
        Some(out_arr.as_raw_ptr() as usize),
        "&out_arr must appear unconditionally LAST in direct flush_list"
    );
    for avail in [
        &cache_avail_conv,
        &cache_avail_rec,
        &cache_avail_ple,
        &qsa_tail_avail,
        &plane_avail,
    ] {
        assert!(
            !unique_direct.contains(&(avail.as_raw_ptr() as usize)),
            "already-available handle must be skipped from direct flush_list"
        );
    }
    for expected in [
        &x,
        &pool_write,
        &cache_lazy_conv,
        &ple_conv_in,
        &gdn_settled,
        &gdn_conv,
        &gdn_qkv,
        &gdn_k,
        &gdn_v,
        &gdn_g,
        &gdn_beta,
        &qsa_ik,
        &tap_lazy,
        &plane_lazy,
        &out_arr,
    ] {
        assert!(
            unique_direct.contains(&(expected.as_raw_ptr() as usize)),
            "expected lazy handle missing from direct flush_list"
        );
    }
    assert_eq!(direct_ptrs.len(), 15);

    // 2. Fallback completed list: deduplicated, available handles skipped, `&out_arr` FIRST.
    let fallback = collect_verify_tree_fallback_completed_list_for_test(
        &out_arr, &x, &caches, &ticket, &planes,
    );
    let fallback_ptrs: Vec<usize> = fallback.iter().map(|a| a.as_raw_ptr() as usize).collect();
    let unique_fallback: HashSet<usize> = fallback_ptrs.iter().copied().collect();
    assert_eq!(
        fallback_ptrs.len(),
        unique_fallback.len(),
        "fallback completed list must contain zero duplicate handles"
    );
    assert_eq!(
        fallback_ptrs.first().copied(),
        Some(out_arr.as_raw_ptr() as usize),
        "&out_arr must appear first in fallback completed list"
    );
    assert_eq!(
        fallback_ptrs.get(1).copied(),
        Some(x.as_raw_ptr() as usize),
        "&x must appear second in fallback completed list"
    );
    // `planes` also carries `pool_write`, so fallback deduplicates to the exact same 15 unique lazy handles.
    assert_eq!(unique_fallback, unique_direct);
    assert_eq!(fallback_ptrs.len(), 15);
}

#[test]
fn propose_fused_eval_list_deduplicates_and_keeps_cands_scores_last() {
    use std::collections::HashSet;

    let one = MxArray::from_float32(&[1.0, 2.0], &[2]).unwrap();
    let make_lazy = |v: f32| -> MxArray {
        let base = MxArray::from_float32(&[v, v], &[2]).unwrap();
        let arr = base.add(&one).unwrap();
        assert!(!arr.is_available());
        arr
    };
    let make_avail = |v: f32| -> MxArray {
        let arr = make_lazy(v);
        arr.eval();
        assert!(arr.is_available());
        arr
    };

    let shared_plane = make_lazy(1.0);
    let pending_ple = make_lazy(2.0);
    let pending_avail = make_avail(3.0);
    let pool_kv = make_lazy(4.0);
    let ctx_lazy = make_lazy(5.0);
    let ctx_avail = make_avail(6.0);
    let cands = make_lazy(7.0);
    let scores = make_lazy(8.0);

    // `shared_plane` appears in BOTH `pending_commit` and `pool_writes`;
    // `cands` and `scores` are injected early to prove they stay LAST;
    // `pending_avail` stays included so checked deferred-commit coverage is unchanged.
    let pending_commit = vec![
        pending_ple.clone(),
        shared_plane.clone(),
        pending_avail.clone(),
        cands.clone(),
    ];
    let pool_writes = vec![shared_plane.clone(), pool_kv.clone(), scores.clone()];
    let ctx_arrays: Vec<&MxArray> = vec![&ctx_avail, &ctx_lazy, &ctx_lazy, &shared_plane, &cands];

    let eval_list = collect_propose_fused_eval_list_for_test(
        &pending_commit,
        &pool_writes,
        &ctx_arrays,
        &cands,
        &scores,
    );
    let ptrs: Vec<usize> = eval_list.iter().map(|a| a.as_raw_ptr() as usize).collect();
    let unique: HashSet<usize> = ptrs.iter().copied().collect();
    assert_eq!(
        ptrs.len(),
        unique.len(),
        "propose fused eval_list must contain zero duplicate handles"
    );
    assert!(
        !unique.contains(&(ctx_avail.as_raw_ptr() as usize)),
        "already-available draft context handle must be skipped"
    );
    assert!(
        unique.contains(&(pending_avail.as_raw_ptr() as usize)),
        "deferred commit handles must not be dropped via is_available()"
    );
    assert_eq!(
        ptrs,
        vec![
            pending_ple.as_raw_ptr() as usize,
            shared_plane.as_raw_ptr() as usize,
            pending_avail.as_raw_ptr() as usize,
            pool_kv.as_raw_ptr() as usize,
            ctx_lazy.as_raw_ptr() as usize,
            cands.as_raw_ptr() as usize,
            scores.as_raw_ptr() as usize,
        ],
        "propose fused eval_list must deduplicate in order and place [cands, scores] unconditionally LAST"
    );
}
