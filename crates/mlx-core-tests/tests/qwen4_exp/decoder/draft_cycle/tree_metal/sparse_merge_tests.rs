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
