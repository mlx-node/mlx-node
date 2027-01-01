use mlx_core::models::qwen4_exp::decoder::draft_cycle::DRAFT_VERIFY_ROWS;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::DraftRecord;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::cost_model::WaveCostModel;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::*;

use super::cost_model::tests::lanes;

#[test]
fn sampled_offer_count_does_not_ratchet_down_on_full_accept_bonus_or_ar() {
    let initial = [0.60, 0.58, 0.55, 0.50, 0.45, 0.40, 0.35];
    let mut record = DraftRecord::with_kept(initial);
    let mut history = vec![10u32, 11, 12];

    // 20 full-accept cycles of 3 drafts (`keep = 4`): the target's bonus
    // next_anchor is an independent stochastic draw (`999_000 + cycle`)
    // that never collides with any draft token. `OfferPayload::Count` must
    // move `kept[0..3]` strictly UP and leave `kept[3..]` untouched!
    for cycle in 0..20u32 {
        let row = history.len();
        let anchor = 100 + cycle;
        record.offer_count(row, anchor, 3);
        history.push(anchor);
        history.extend_from_slice(&[200 + cycle, 300 + cycle, 400 + cycle]);
        let before = record.kept();
        record.observe(&history, 999_000 + cycle);
        let after = record.kept();
        for k in 0..3 {
            assert!(
                after[k] > before[k],
                "cycle {cycle} pos {k}: full accept must increase kept[{k}]: {} -> {}",
                before[k],
                after[k]
            );
        }
        for k in 3..initial.len() {
            assert_eq!(
                after[k], before[k],
                "cycle {cycle} pos {k}: full-accept bonus draw must never touch unverified pos {k}"
            );
        }
    }

    // Partial accept (`offered = 3`, `accepted = 1` -> `keep = 2`): pos 0
    // rises, pos 1 drops, pos 2.. stay untouched.
    let before_partial = record.kept();
    let row = history.len();
    let anchor = 500;
    record.offer_count(row, anchor, 3);
    history.push(anchor);
    history.push(501);
    record.observe(&history, 999_500);
    let after_partial = record.kept();
    assert!(after_partial[0] > before_partial[0]);
    assert!(after_partial[1] < before_partial[1]);
    assert_eq!(after_partial[2..], before_partial[2..]);

    // 1-row AR (`draft_len == 0`) cycles (< AR_RECOVERY_STREAK): must NEVER
    // score independent target draws as draft rejections!
    let before_ar = record.kept();
    for cycle in 0..(AR_RECOVERY_STREAK as u32 - 1) {
        let row = history.len();
        let anchor = 700 + cycle;
        record.offer_count(row, anchor, 0);
        history.push(anchor);
        record.observe(&history, 888_000 + cycle);
        assert_eq!(
            record.kept(),
            before_ar,
            "1-row AR cycle {cycle} must not count as a draft rejection"
        );
    }
}

#[test]
fn ar_recovery_probe_re_enables_speculation_after_consecutive_one_row_cycles() {
    let model = WaveCostModel::with_moe(256, 8);

    for start in [[0.15; DRAFT_VERIFY_ROWS - 1], [0.0; DRAFT_VERIFY_ROWS - 1]] {
        let mut record = DraftRecord::with_kept(start);
        assert_eq!(
            model.select_wave_rows(&lanes(3, record.kept(), 7)),
            vec![1, 1, 1],
            "depressed kept={start:?} must initially settle at [1, 1, 1]"
        );

        let mut history = vec![1u32, 2, 3];
        // First `AR_RECOVERY_STREAK - 1` 1-row cycles stay untouched in AR.
        for cycle in 0..(AR_RECOVERY_STREAK - 1) {
            let row = history.len();
            let anchor = 100 + cycle as u32;
            record.offer_count(row, anchor, 0);
            history.push(anchor);
            record.observe(&history, 200 + cycle as u32);
            assert_eq!(
                record.kept(),
                start,
                "before AR_RECOVERY_STREAK (cycle {cycle}), kept must stay unchanged"
            );
        }

        // The `AR_RECOVERY_STREAK`-th consecutive 1-row cycle gently relaxes
        // `kept` toward `KEPT_PRIOR` so the next wave probes `draft_len >= 2`.
        let row = history.len();
        let anchor = 300;
        record.offer_count(row, anchor, 0);
        history.push(anchor);
        record.observe(&history, 301);

        for (k, &rate) in record.kept().iter().enumerate() {
            assert!(
                rate > start[k] && rate <= KEPT_PRIOR[k],
                "pos {k}: recovery must relax {0:.3} upward toward prior {1:.3}, got {rate:.3}",
                start[k],
                KEPT_PRIOR[k]
            );
        }
        let recovered = model.select_wave_rows(&lanes(3, record.kept(), 7));
        assert!(
            recovered.iter().all(|&r| r >= 3),
            "after {AR_RECOVERY_STREAK} 1-row AR cycles from {start:?}, 3-lane wave must re-enable speculation (rows >= 3, draft_len >= 2), got {recovered:?}"
        );
    }

    // Intermittent non-zero draft resets the streak; rates above KEPT_PRIOR
    // are never pulled downward by recovery; greedy `offer` resets streak.
    let mut mixed = DraftRecord::with_kept([0.995, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]);
    for i in 0..(AR_RECOVERY_STREAK - 1) {
        mixed.offer_count(i, 10, 0);
    }
    mixed.offer_count(100, 10, 2); // resets streak
    for i in 0..(AR_RECOVERY_STREAK - 1) {
        mixed.offer_count(101 + i, 10, 0);
    }
    assert!(
        (mixed.kept()[1] - 0.10).abs() < 1e-12,
        "non-zero offer_count must reset consecutive AR streak"
    );
    // One more zero-draft cycle triggers recovery; pos 0 (> KEPT_PRIOR) stays 0.995.
    mixed.offer_count(200, 10, 0);
    assert_eq!(
        mixed.kept()[0],
        0.995,
        "recovery must never reduce kept rates already above KEPT_PRIOR"
    );
    assert!(mixed.kept()[1] > 0.40);
}

#[test]
fn propose_chain_returns_up_to_31_continuation_tokens() {
    use mlx_core::models::qwen3_5::verify_tree::{LookupIndex, MAX_LOOKUP_CHAIN_32};

    let mut idx = LookupIndex::new();
    // Distinct 64-token prefix followed by 35 continuation tokens, then repeat prefix.
    let prefix: Vec<u32> = (100..164).collect();
    let continuation: Vec<u32> = (1000..1035).collect();
    idx.append(&prefix);
    idx.append(&continuation);
    idx.append(&prefix);

    let (match_len, chain) = idx.propose_chain(MAX_LOOKUP_CHAIN_32);
    assert_eq!(match_len, LookupIndex::MAX_MATCH);
    assert_eq!(chain.len(), MAX_LOOKUP_CHAIN_32);
    assert_eq!(chain, continuation[..31]);

    let (match_len_16, chain_16) = idx.propose_chain(16);
    assert_eq!(match_len_16, LookupIndex::MAX_MATCH);
    assert_eq!(chain_16, continuation[..16]);

    assert_eq!(idx.propose_chain(0), (0, Vec::new()));

    let mut no_match = LookupIndex::new();
    no_match.append(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(no_match.propose_chain(MAX_LOOKUP_CHAIN_32), (0, Vec::new()));
}

#[test]
fn walk_sampled_chain_matches_prefix_stops_and_defers_empty_child() {
    use mlx_core::models::qwen3_5::verify_tree::sampled::walk_sampled_chain;

    let chain: Vec<u32> = (100..132).collect(); // T = 32 (anchor 100 + 31 drafts)

    // 1. Full 32-token accept (bonus token 999 at index 31).
    let mut full_drawn: Vec<i32> = (101..132).map(|t| t as i32).collect();
    full_drawn.push(999);
    let full = walk_sampled_chain(&chain, &full_drawn, &[2]).unwrap();
    assert!(full.trailing_empty_row_error.is_none());
    assert!(full.walk.is_contiguous_prefix);
    assert_eq!(full.walk.accepted_nodes, (0..32).collect::<Vec<_>>());
    assert_eq!(full.walk.emitted_tokens.len(), 32);
    assert_eq!(*full.walk.emitted_tokens.last().unwrap(), 999);

    // 2. Early rejection at step 5.
    let mut partial_drawn = full_drawn.clone();
    partial_drawn[5] = 777;
    let partial = walk_sampled_chain(&chain, &partial_drawn, &[2]).unwrap();
    assert!(partial.trailing_empty_row_error.is_none());
    assert_eq!(partial.walk.accepted_nodes, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(
        partial.walk.emitted_tokens,
        vec![101, 102, 103, 104, 105, 777]
    );

    // 3. Stop token halts walk cleanly without advancing to child.
    let mut stop_drawn = full_drawn.clone();
    stop_drawn[2] = 2;
    let stopped = walk_sampled_chain(&chain, &stop_drawn, &[2]).unwrap();
    assert!(stopped.trailing_empty_row_error.is_none());
    assert_eq!(stopped.walk.accepted_nodes, vec![0, 1, 2]);
    assert_eq!(stopped.walk.emitted_tokens, vec![101, 102, 2]);

    // 4. Empty child row (-1) defers error without pushing empty node.
    let mut empty_child = full_drawn.clone();
    empty_child[3] = -1;
    let deferred = walk_sampled_chain(&chain, &empty_child, &[2]).unwrap();
    assert!(deferred.trailing_empty_row_error.is_some());
    assert_eq!(deferred.walk.accepted_nodes, vec![0, 1, 2]);
    assert_eq!(deferred.walk.emitted_tokens, vec![101, 102, 103]);

    // 5. Empty root row (-1) fails immediately.
    let mut empty_root = full_drawn;
    empty_root[0] = -1;
    assert!(walk_sampled_chain(&chain, &empty_root, &[2]).is_err());
}

#[test]
fn plan_solo_chain32_enforces_three_condition_gate_and_caps() {
    use mlx_core::models::qwen3_5::verify_tree::LookupIndex;

    fn build_sam_with_match(match_len: usize, continuation: &[u32]) -> (LookupIndex, u32) {
        let mut idx = LookupIndex::new();
        let prefix: Vec<u32> = (100..(100 + match_len as u32)).collect();
        idx.append(&prefix);
        idx.append(continuation);
        idx.append(&prefix);
        let anchor = *prefix.last().unwrap();
        (idx, anchor)
    }

    let continuation: Vec<u32> = (1000..1035).collect();
    let (idx64, anchor) = build_sam_with_match(LookupIndex::MAX_MATCH, &continuation);
    let vocab = 10_000;

    // Happy path: all 3 conditions met -> T = 32 (anchor + 31 SAM tokens).
    let (ml, tokens) = plan_solo_chain32(
        true,
        true,
        None,
        true,
        &idx64,
        anchor,
        32,
        31,
        64,
        vocab,
        &[],
    )
    .expect("Chain-32 gate must fire when all 3 conditions hold");
    assert_eq!(ml, LookupIndex::MAX_MATCH);
    assert_eq!(tokens.len(), 32);
    assert_eq!(tokens[0], anchor);
    assert_eq!(&tokens[1..], &continuation[..31]);

    // Condition 1: previous cycle did NOT full-accept -> None.
    assert!(
        plan_solo_chain32(
            true,
            true,
            None,
            false,
            &idx64,
            anchor,
            32,
            31,
            64,
            vocab,
            &[]
        )
        .is_none()
    );

    // Condition 2: match_len = 63 < 64 (MAX_MATCH) -> None.
    let (idx63, anchor63) = build_sam_with_match(LookupIndex::MAX_MATCH - 1, &continuation);
    assert!(
        plan_solo_chain32(
            true,
            true,
            None,
            true,
            &idx63,
            anchor63,
            32,
            31,
            64,
            vocab,
            &[]
        )
        .is_none()
    );

    // Condition 3: fewer than 16 continuation tokens available after match_end -> None.
    // Repeat a 10-token period 8 times (len = 80): the trailing 64 tokens match
    // 10 tokens earlier, leaving only 10 tokens after `match_end` (< 16).
    let mut idx_short = LookupIndex::new();
    let period: Vec<u32> = (2000..2010).collect();
    for _ in 0..8 {
        idx_short.append(&period);
    }
    let anchor_short = *period.last().unwrap();
    assert_eq!(idx_short.match_info().match_len, LookupIndex::MAX_MATCH);
    assert_eq!(idx_short.match_info().available_after_match, 10);
    assert!(
        plan_solo_chain32(
            true,
            true,
            None,
            true,
            &idx_short,
            anchor_short,
            32,
            31,
            64,
            vocab,
            &[]
        )
        .is_none()
    );

    // Feature toggles & fixed-node pin disable Chain-32 cleanly.
    assert!(
        plan_solo_chain32(
            false,
            true,
            None,
            true,
            &idx64,
            anchor,
            32,
            31,
            64,
            vocab,
            &[]
        )
        .is_none()
    );
    assert!(
        plan_solo_chain32(
            true,
            false,
            None,
            true,
            &idx64,
            anchor,
            32,
            31,
            64,
            vocab,
            &[]
        )
        .is_none()
    );
    assert!(
        plan_solo_chain32(
            true,
            true,
            Some(16),
            true,
            &idx64,
            anchor,
            32,
            31,
            64,
            vocab,
            &[]
        )
        .is_none()
    );

    // Respects `max_depth`, `avail_window`, and `req_max_nodes` bounds.
    let (_, capped_depth) = plan_solo_chain32(
        true,
        true,
        None,
        true,
        &idx64,
        anchor,
        32,
        20,
        64,
        vocab,
        &[],
    )
    .expect("max_depth=20 should produce 21-token chain");
    assert_eq!(capped_depth.len(), 21);
    assert!(
        plan_solo_chain32(
            true,
            true,
            None,
            true,
            &idx64,
            anchor,
            16,
            31,
            64,
            vocab,
            &[]
        )
        .is_none()
    );
    assert!(
        plan_solo_chain32(
            true,
            true,
            None,
            true,
            &idx64,
            anchor,
            32,
            31,
            16,
            vocab,
            &[]
        )
        .is_none()
    );

    // Stop token at index 18 truncates BEFORE the stop token (`len = 1 + 18 = 19`,
    // last token `1017`), so row 18 predicts EOS `1018` as its bonus token without
    // running a wasted post-EOS forward row.
    let (_, eos_late) = plan_solo_chain32(
        true,
        true,
        None,
        true,
        &idx64,
        anchor,
        32,
        31,
        64,
        vocab,
        &[1018],
    )
    .expect("late stop token at idx 18 leaves 18 continuation tokens");
    assert_eq!(eos_late.len(), 19);
    assert_eq!(*eos_late.last().unwrap(), 1017);

    // Stop token at index 15 leaves 15 < 16 continuation tokens -> None.
    assert!(
        plan_solo_chain32(
            true,
            true,
            None,
            true,
            &idx64,
            anchor,
            32,
            31,
            64,
            vocab,
            &[1015],
        )
        .is_none()
    );

    // Stop token at index 5 drops usable continuation below 16 -> None.
    assert!(
        plan_solo_chain32(
            true,
            true,
            None,
            true,
            &idx64,
            anchor,
            32,
            31,
            64,
            vocab,
            &[1005],
        )
        .is_none()
    );
}

#[test]
fn draft_kv_archive_ring_append_wraparound_and_truncate() {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::qwen3_5::dflash2::{DRAFT_RING_GUARD_SLOTS, DraftKvArchive};

    let mut archive = DraftKvArchive::new(2, 16);
    assert_eq!(archive.cap(), 16);
    assert_eq!(archive.slots(), (16 + DRAFT_RING_GUARD_SLOTS) as i64);
    assert_eq!(archive.len(), 0);
    assert!(!archive.has_buffers());

    let make_chunk = |base: i64, rows: i64| -> Vec<(MxArray, MxArray)> {
        (0..2usize)
            .map(|layer| {
                let mut k_vals = Vec::with_capacity((rows * 4) as usize);
                let mut v_vals = Vec::with_capacity((rows * 4) as usize);
                for r in 0..rows {
                    let pos = (base + r) as f32;
                    for d in 0..4 {
                        k_vals.push(pos + (layer as f32) * 100.0 + (d as f32) * 0.1);
                        v_vals.push(-pos - (layer as f32) * 100.0 - (d as f32) * 0.1);
                    }
                }
                let k = MxArray::from_float32(&k_vals, &[1, 1, rows, 4])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let v = MxArray::from_float32(&v_vals, &[1, 1, rows, 4])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                (k, v)
            })
            .collect()
    };

    // Append [0..10) then [10..22) -> live=[6..22), then [22..36) wraps physical
    // ring of `slots = cap + DRAFT_RING_GUARD_SLOTS` (32), live=[20..36).
    archive.append(0, &make_chunk(0, 10)).unwrap();
    assert_eq!((archive.start, archive.end), (0, 10));
    assert!(archive.has_buffers());
    assert!(archive.covers(10));
    assert!(!archive.covers(11));

    archive.append(10, &make_chunk(10, 12)).unwrap();
    assert_eq!((archive.start, archive.end), (6, 22));
    assert_eq!(archive.len(), 16);
    assert!(archive.covers(22));
    assert!(archive.covers(7));
    assert!(!archive.covers(6));

    let slots = archive.slots() as usize;
    // Verify logical row 20 landed at physical slot `20 % slots` in layer 1.
    let k_l1 = archive.layers[1]
        .keys_pre_rope
        .as_ref()
        .unwrap()
        .astype(DType::Float32)
        .unwrap();
    MxArray::eval_arrays(&[&k_l1]).unwrap();
    let k_data = k_l1.to_float32().unwrap();
    let slot20 = (20usize % slots) * 4;
    assert!(
        (k_data[slot20] - 120.0).abs() < 0.5,
        "expected logical row 20 at slot {} to hold ~120.0, got {}",
        20 % slots,
        k_data[slot20]
    );

    // Physical wraparound past `slots = 32`: logical row 34 lands at slot `34 % 32 = 2`.
    archive.append(22, &make_chunk(22, 14)).unwrap();
    assert_eq!((archive.start, archive.end), (20, 36));
    assert_eq!(archive.len(), 16);
    let k_l1_wrap = archive.layers[1]
        .keys_pre_rope
        .as_ref()
        .unwrap()
        .astype(DType::Float32)
        .unwrap();
    MxArray::eval_arrays(&[&k_l1_wrap]).unwrap();
    let k_wrap_data = k_l1_wrap.to_float32().unwrap();
    let slot34 = (34usize % slots) * 4;
    assert!(
        (k_wrap_data[slot34] - 134.0).abs() < 0.5,
        "expected wrapped logical row 34 at slot {} to hold ~134.0, got {}",
        34 % slots,
        k_wrap_data[slot34]
    );

    // O(1) prefix truncation inside [start, end] preserves buffers and moves end.
    archive.truncate_to(32);
    assert_eq!((archive.start, archive.end), (20, 32));
    assert!(archive.has_buffers());
    assert!(archive.covers(32));
    assert!(!archive.covers(33));

    // Truncating outside [start, end] resets logical bounds while retaining buffers.
    archive.truncate_to(10);
    assert_eq!((archive.start, archive.end), (0, 0));
    assert!(archive.has_buffers());
}

#[test]
fn filter_archive_blocks_dedups_sorts_caps_and_keeps_virt_pos_non_negative() {
    use mlx_core::models::qwen3_5::dflash2::{
        ARCHIVE_MAX_BLOCKS, ARCHIVE_MIN_BLOCKS, ARCHIVE_RECENT_TAIL, filter_archive_blocks,
    };

    // Unsorted, negative, out-of-range, and duplicate blocks.
    let raw = vec![-5, -1, 0, 1, 10, 5, 10, 2, 5, 12, 13, 14, 999];
    // archive_start = 8 (block 2+), recent_start = 52 (blocks 2..=12 fit: 12*4+4 = 52).
    let filtered = filter_archive_blocks(&raw, 8, 52, 4, 2);
    // Eligible sorted deduped = [2, 5, 10, 12] -> all 4 fit max_blocks=4.
    assert_eq!(filtered, vec![2, 5, 10, 12]);

    // Capping keeps the newest `max_blocks` strictly ascending.
    let capped = filter_archive_blocks(&raw, 8, 52, 2, 1);
    assert_eq!(capped, vec![10, 12]);

    // Fewer than `min_blocks` returns empty.
    let too_few = filter_archive_blocks(&raw, 8, 52, 4, 5);
    assert!(too_few.is_empty());

    // Production 2048 sliding window invariant: virt_start >= 0 for ALL end > 2048.
    let sliding_window = 2048i64;
    for end in [2049i64, 2050, 4096, 16_384, 32_768] {
        let recent_start = end - ARCHIVE_RECENT_TAIL;
        let archive_start = (end - 16_384).max(0);
        let all_blocks: Vec<i32> = (0..(end / 4) as i32).collect();
        let chosen = filter_archive_blocks(
            &all_blocks,
            archive_start,
            recent_start,
            ARCHIVE_MAX_BLOCKS,
            ARCHIVE_MIN_BLOCKS,
        );
        assert!(chosen.len() <= ARCHIVE_MAX_BLOCKS);
        assert!(chosen.windows(2).all(|w| w[0] < w[1]));
        let n_ret = (chosen.len() * 4) as i64;
        let virt_start = recent_start - n_ret;
        assert!(
            virt_start >= 0,
            "end={end}, recent_start={recent_start}, n_ret={n_ret}: virt_start={virt_start} must be >= 0"
        );
        assert!(
            n_ret + ARCHIVE_RECENT_TAIL <= sliding_window - 1,
            "packed length {} exceeds sliding_window - 1 ({})",
            n_ret + ARCHIVE_RECENT_TAIL,
            sliding_window - 1
        );
    }
}

#[test]
fn virtual_window_refresh_and_archive_rollback_safety() {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::qwen3_5::dflash2::{
        ARCHIVE_REFRESH_INTERVAL, DFlash2ContextCache, DRAFT_RING_GUARD_SLOTS, load_dflash2,
        write_test_checkpoint,
    };

    let dir =
        std::env::temp_dir().join(format!("mlx-dflash2-archive-test-{}", uuid::Uuid::new_v4()));
    let draft_cfg = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_target_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1024,
        "sliding_window": 32,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "is_causal": false,
        "rope_theta": 10_000.0,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 63,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": [1, 3],
        },
    });
    write_test_checkpoint(&dir, &draft_cfg).unwrap();
    let (model, _) = load_dflash2(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    // 1. Archive guard slots + rollback across wraparound (cap = 24, slots = 24 + 16 = 40):
    //    - At ctx >= cap, normal decode appends (`keep = 8 <= DRAFT_RING_GUARD_SLOTS`)
    //      write strictly into dead guard slots -> 0 saved rollback arrays!
    //    - Appends larger than `DRAFT_RING_GUARD_SLOTS` (`keep = 20`) still snapshot
    //      overwritten live archive slots and restore them bit-exact.
    let mut rb_cache =
        DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
    rb_cache.enable_archive(24);
    let fused24 = MxArray::random_normal(&[1, 24, 256], 0.0, 0.1, Some(DType::BFloat16)).unwrap();
    let toks24: Vec<u32> = (0..24).collect();
    rb_cache.append(&model, &fused24, 0, &toks24).unwrap();
    rb_cache.eval().unwrap();
    assert_eq!(rb_cache.archive_range(), Some((0, 24)));
    assert!(
        !rb_cache.will_overwrite_live_slots(8),
        "keep=8 at ctx>=cap must land strictly in DraftKvArchive dead guard slots"
    );
    let rb_guard = rb_cache.snapshot_for_append_lazy(8).unwrap();
    let mut guard_saved = Vec::new();
    rb_guard.collect_saved_arrays(&mut guard_saved);
    assert!(
        guard_saved.is_empty(),
        "snapshot_for_append_lazy(keep=8) at ctx>=cap must produce 0 archive rollback copies, got {}",
        guard_saved.len()
    );
    let fused8 = MxArray::random_normal(&[1, 8, 256], 0.0, 0.1, Some(DType::BFloat16)).unwrap();
    let toks8: Vec<u32> = (24..32).collect();
    rb_cache.append(&model, &fused8, 24, &toks8).unwrap();
    rb_cache.eval().unwrap();
    assert_eq!(rb_cache.logical_len(), 32);
    assert_eq!(rb_cache.archive_range(), Some((8, 32)));
    rb_cache.restore_append_rollback(rb_guard).unwrap();
    assert_eq!(rb_cache.logical_len(), 24);
    assert_eq!(rb_cache.archive_range(), Some((0, 24)));
    assert_eq!(rb_cache.token_history(), &toks24[..]);

    let big_keep = DRAFT_RING_GUARD_SLOTS + 4;
    assert!(
        rb_cache.will_overwrite_live_slots(big_keep),
        "keep={big_keep} > DRAFT_RING_GUARD_SLOTS must detect overwritten live archive slots"
    );
    let rb_big = rb_cache.snapshot_for_append(big_keep).unwrap();
    let mut big_saved = Vec::new();
    rb_big.collect_saved_arrays(&mut big_saved);
    assert!(
        !big_saved.is_empty(),
        "keep={big_keep} > DRAFT_RING_GUARD_SLOTS must snapshot overwritten live archive slots"
    );
    let fused_big =
        MxArray::random_normal(&[1, big_keep as i64, 256], 0.0, 0.1, Some(DType::BFloat16))
            .unwrap();
    let toks_big: Vec<u32> = (24..(24 + big_keep as u32)).collect();
    rb_cache.append(&model, &fused_big, 24, &toks_big).unwrap();
    rb_cache.eval().unwrap();
    assert_eq!(rb_cache.logical_len(), 24 + big_keep as i32);
    assert_eq!(
        rb_cache.archive_range(),
        Some((big_keep as i64, 24 + big_keep as i64))
    );

    rb_cache.restore_append_rollback(rb_big).unwrap();
    assert_eq!(rb_cache.logical_len(), 24);
    assert_eq!(rb_cache.archive_range(), Some((0, 24)));
    assert_eq!(rb_cache.token_history(), &toks24[..]);
    assert!(rb_cache.virtual_window_range().is_none());

    // 2. Virtual window refresh: sliding_window=32 (window_rows=31, recent_tail=7), cap=256.
    let mut cache =
        DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
    cache.enable_archive(256);
    let fused64 = MxArray::random_normal(&[1, 64, 256], 0.0, 0.1, Some(DType::BFloat16)).unwrap();
    let toks64: Vec<u32> = (0..64).map(|i| (i % 63) as u32).collect();
    cache.append(&model, &fused64, 0, &toks64).unwrap();
    cache.eval().unwrap();
    assert_eq!(cache.archive_range(), Some((0, 64)));
    assert!(cache.needs_virtual_refresh());
    assert!(cache.virtual_window_range().is_none());

    // Select 5 evicted blocks (< 64 - 31 = 33 -> blocks 0..=7 fit: 0, 2, 5, 7 = 4 blocks;
    // block 10 is inside recent window [33..64) so it is NOT redundantly retrieved, and the
    // remaining 31 - 16 = 15 slots are filled with contiguous recent tokens so ALL 31 slots
    // are populated: v_start = 64 - 31 = 33, v_end = 64).
    let refreshed = cache
        .maybe_refresh_virtual_window(&model, &[10, 0, 5, 2, 7, 5, -1, 99])
        .unwrap();
    assert!(refreshed);
    cache.eval().unwrap();
    assert_eq!(cache.last_retrieved_blocks(), 4);
    let (v_start, v_end) = cache
        .virtual_window_range()
        .expect("virtual window must be active after refresh");
    // All window_rows (31) slots filled: v_start = 64 - 31 = 33, v_end = 64.
    assert_eq!(v_end, 64);
    assert_eq!(v_start, 64 - 31);
    assert!(v_start >= 0);
    assert!(!cache.needs_virtual_refresh());

    // Subsequent decode append smoothly extends virtual_window.end == cache.logical_len().
    let fused_step = MxArray::random_normal(&[1, 4, 256], 0.0, 0.1, Some(DType::BFloat16)).unwrap();
    cache
        .append(&model, &fused_step, 64, &[1, 2, 3, 4])
        .unwrap();
    let (_, v_end_after) = cache
        .virtual_window_range()
        .expect("virtual window must stay aligned after incremental append");
    assert_eq!(v_end_after, 68);
    assert!(!cache.needs_virtual_refresh());

    // Advancing past ARCHIVE_REFRESH_INTERVAL re-arms needs_virtual_refresh()
    // and invalidates the misaligned virtual window (clearing last_retrieved_blocks).
    let step_len = ARCHIVE_REFRESH_INTERVAL as usize;
    let fused_more =
        MxArray::random_normal(&[1, step_len as i64, 256], 0.0, 0.1, Some(DType::BFloat16))
            .unwrap();
    let toks_more: Vec<u32> = (0..step_len).map(|i| (i % 63) as u32).collect();
    cache.append(&model, &fused_more, 68, &toks_more).unwrap();
    assert!(cache.virtual_window_range().is_none());
    assert_eq!(
        cache.last_retrieved_blocks(),
        0,
        "invalidating virtual_windows on oversized append must reset last_retrieved_blocks"
    );
    assert!(cache.needs_virtual_refresh());
}

#[test]
fn trim_idle_archives_preserves_freshly_staged_and_caps_stale_entries() {
    // 1. Freshly staged adopted archive (not yet in open_draft_turns or active_turn)
    // survives when another lane finishes and trims idle archives; the oldest
    // idle lane archive is evicted to stay within max_idle_archives = 4.
    let staged = [(10u32, 5u64, false, false)];
    let idle_lanes = [(1u32, 1u64), (2, 2), (3, 3), (4, 6)];
    let (evict_staged, evict_lanes) =
        select_idle_archive_evictions_for_test(&staged, &idle_lanes, 4);
    assert!(
        evict_staged.is_empty(),
        "freshly staged adopted archive must not be evicted before begin_draft_turn"
    );
    assert_eq!(
        evict_lanes,
        vec![1],
        "oldest idle lane must yield its slot to preserve the freshly staged archive"
    );

    // 2. Excess stale staged archives (> max_idle_archives) are capped to the
    // newest entries, prioritizing open/active turns first, and leaving 0 lane
    // budget when all 4 idle slots are occupied by staged entries.
    let staged_overflow = [
        (11u32, 1u64, true, false),  // open turn (oldest gen, but protected)
        (12u32, 2u64, false, false), // oldest non-open -> must be evicted
        (13u32, 3u64, false, false),
        (14u32, 4u64, false, false),
        (15u32, 5u64, false, false),
    ];
    let idle_lanes2 = [(20u32, 10u64)];
    let (evict_staged2, evict_lanes2) =
        select_idle_archive_evictions_for_test(&staged_overflow, &idle_lanes2, 4);
    assert_eq!(evict_staged2, vec![12]);
    assert_eq!(evict_lanes2, vec![20]);
}

#[test]
fn needs_virtual_refresh_requires_min_blocks_and_backs_off_after_skip() {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::qwen3_5::dflash2::{
        ARCHIVE_MIN_BLOCKS, ARCHIVE_REFRESH_INTERVAL, DFlash2ContextCache, DRAFT_RING_GUARD_SLOTS,
        load_dflash2, write_test_checkpoint,
    };

    let dir = std::env::temp_dir().join(format!(
        "mlx-dflash2-archive-backoff-test-{}",
        uuid::Uuid::new_v4()
    ));
    // sliding_window = 128 -> window_rows = 127, recent_tail = 31,
    // max_ret_tokens = 96 -> max_blocks = 24 >= ARCHIVE_MIN_BLOCKS (16).
    let draft_cfg = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_target_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1024,
        "sliding_window": 128,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "is_causal": false,
        "rope_theta": 10_000.0,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 63,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": [1, 3],
        },
    });
    write_test_checkpoint(&dir, &draft_cfg).unwrap();
    let (model, _) = load_dflash2(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let mut cache =
        DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
    cache.enable_archive(512);

    // Record 100 prefix tokens without writing archive, then append 190 tokens:
    // end = 290 (> 128), archive = [100, 290), evicted_end = 290 - 127 = 163.
    // Evicted archived tokens (< evicted_end) = 63 < ARCHIVE_MIN_BLOCKS * 4 (64).
    let prefix: Vec<u32> = (0..100).map(|i| (i % 63) as u32).collect();
    cache.record_only(&prefix).unwrap();
    let fused190 = MxArray::random_normal(&[1, 190, 256], 0.0, 0.1, Some(DType::BFloat16)).unwrap();
    let toks190: Vec<u32> = (0..190).map(|i| (i % 63) as u32).collect();
    cache.append(&model, &fused190, 100, &toks190).unwrap();
    assert_eq!(cache.archive_range(), Some((100, 290)));
    assert!(
        !cache.needs_virtual_refresh(),
        "must not trigger when fewer than ARCHIVE_MIN_BLOCKS * 4 ({}) evicted archived tokens exist",
        ARCHIVE_MIN_BLOCKS * 4
    );

    // One more token reaches exactly ARCHIVE_MIN_BLOCKS * 4 (64) evicted archived tokens
    // (291 - 127 - 100 == 64), enabling refresh.
    let fused1 = MxArray::random_normal(&[1, 1, 256], 0.0, 0.1, Some(DType::BFloat16)).unwrap();
    cache.append(&model, &fused1, 290, &[1]).unwrap();
    assert_eq!(cache.archive_range(), Some((100, 291)));
    assert!(cache.needs_virtual_refresh());

    // Backing off via note_virtual_refresh_skipped() suppresses refresh for
    // ARCHIVE_REFRESH_INTERVAL (128) tokens.
    cache.note_virtual_refresh_skipped();
    assert!(!cache.needs_virtual_refresh());

    let almost = (ARCHIVE_REFRESH_INTERVAL - 1) as usize;
    let fused_almost =
        MxArray::random_normal(&[1, almost as i64, 256], 0.0, 0.1, Some(DType::BFloat16)).unwrap();
    let toks_almost: Vec<u32> = (0..almost).map(|i| (i % 63) as u32).collect();
    cache
        .append(&model, &fused_almost, 291, &toks_almost)
        .unwrap();
    assert!(
        !cache.needs_virtual_refresh(),
        "needs_virtual_refresh must stay suppressed for ARCHIVE_REFRESH_INTERVAL - 1 tokens after skip"
    );

    // Reaching +128 tokens re-arms needs_virtual_refresh().
    let next_pos = 291 + almost as i32;
    cache.append(&model, &fused1, next_pos, &[2]).unwrap();
    assert!(
        cache.needs_virtual_refresh(),
        "needs_virtual_refresh must re-arm after ARCHIVE_REFRESH_INTERVAL (128) tokens"
    );

    // A skipped maybe_refresh_virtual_window (Ok(false)) also arms the 128-token cooldown.
    let refreshed = cache.maybe_refresh_virtual_window(&model, &[]).unwrap();
    assert!(!refreshed);
    assert!(!cache.needs_virtual_refresh());
}

#[test]
fn batched_multi_lane_store_with_archive_and_virtual_windows_matches_unbatched_bit_exact() {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::qwen3_5::dflash2::{
        DFlash2ContextCache, load_dflash2, write_test_checkpoint,
    };

    let dir = std::env::temp_dir().join(format!(
        "mlx-dflash2-batched-archive-virt-test-{}",
        uuid::Uuid::new_v4()
    ));
    let draft_cfg = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_target_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1024,
        "sliding_window": 32,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "is_causal": false,
        "rope_theta": 10_000.0,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 63,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": [1, 3],
        },
    });
    write_test_checkpoint(&dir, &draft_cfg).unwrap();
    let (model, _) = load_dflash2(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let hidden = model.config.hidden_size as i64;
    let num_taps = model.config.target_layers.len();
    let make_deterministic_bf16 = |shape: &[i64], seed: u64| -> MxArray {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let mut s = seed;
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            vals.push((((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0) * 0.25);
        }
        let arr = MxArray::from_float32(&vals, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        arr.eval();
        arr
    };
    let make_taps = |rows: i64, seed_base: u64| -> Vec<MxArray> {
        (0..num_taps)
            .map(|t| make_deterministic_bf16(&[1, rows, hidden], seed_base + (t as u64) * 97))
            .collect()
    };
    let bits = |arr: &MxArray| -> Vec<u16> { arr.to_uint16_native().unwrap() };

    let assert_caches_bit_exact =
        |label: &str, batched: &DFlash2ContextCache, oracle: &DFlash2ContextCache| {
            assert_eq!(
                batched.logical_len(),
                oracle.logical_len(),
                "{label}: logical_len"
            );
            assert_eq!(batched.kv_end, oracle.kv_end, "{label}: kv_end");
            assert_eq!(
                batched.token_history(),
                oracle.token_history(),
                "{label}: token_history"
            );

            // 1. Main sliding window layers
            let b_views = batched.window_views();
            let o_views = oracle.window_views();
            assert_eq!(b_views.len(), o_views.len(), "{label}: layer count");
            for (li, (bv, ov)) in b_views.iter().zip(o_views.iter()).enumerate() {
                assert_eq!(
                    (batched.layers[li].start, batched.layers[li].end),
                    (oracle.layers[li].start, oracle.layers[li].end),
                    "{label} window layer {li}: (start, end)"
                );
                let (bk, bval) = bv.as_ref().expect("batched window view");
                let (ok, oval) = ov.as_ref().expect("oracle window view");
                MxArray::eval_arrays(&[bk, bval, ok, oval]).unwrap();
                assert_eq!(bits(bk), bits(ok), "{label} window layer {li}: K");
                assert_eq!(bits(bval), bits(oval), "{label} window layer {li}: V");
            }

            // 2. Pre-RoPE Draft KV Archive (full physical ring buffers)
            assert_eq!(
                batched.archive_range(),
                oracle.archive_range(),
                "{label}: archive_range"
            );
            let b_arch = batched
                .archive_layer_buffers()
                .expect("batched archive buffers");
            let o_arch = oracle
                .archive_layer_buffers()
                .expect("oracle archive buffers");
            assert_eq!(b_arch.len(), o_arch.len(), "{label}: archive layer count");
            for (li, (ba, oa)) in b_arch.iter().zip(o_arch.iter()).enumerate() {
                let (bk, bv) = ba.as_ref().expect("batched archive layer");
                let (ok, ov) = oa.as_ref().expect("oracle archive layer");
                MxArray::eval_arrays(&[bk, bv, ok, ov]).unwrap();
                assert_eq!(bits(bk), bits(ok), "{label} archive layer {li}: K_pre_rope");
                assert_eq!(bits(bv), bits(ov), "{label} archive layer {li}: V");
            }

            // 3. Active virtual retrieved windows
            assert_eq!(
                batched.virtual_window_range(),
                oracle.virtual_window_range(),
                "{label}: virtual_window_range"
            );
            let b_virt = batched
                .virtual_window_views()
                .expect("batched virtual windows");
            let o_virt = oracle
                .virtual_window_views()
                .expect("oracle virtual windows");
            assert_eq!(b_virt.len(), o_virt.len(), "{label}: virtual layer count");
            for (li, (bv, ov)) in b_virt.iter().zip(o_virt.iter()).enumerate() {
                let (bk, bval) = bv.as_ref().expect("batched virtual view");
                let (ok, oval) = ov.as_ref().expect("oracle virtual view");
                MxArray::eval_arrays(&[bk, bval, ok, oval]).unwrap();
                assert_eq!(bits(bk), bits(ok), "{label} virtual layer {li}: K");
                assert_eq!(bits(bval), bits(oval), "{label} virtual layer {li}: V");
            }
        };

    // Set up 2 lanes with `slots = 32` (`window_rows = 31`) and `archive_cap = 48`
    // (`archive_slots = 48 + DRAFT_RING_GUARD_SLOTS = 64`):
    // - Lane 0 at `end = 44`: `44 % 32 = 12`, `44 % 64 = 44` (linear on +6)
    // - Lane 1 at `end = 60`: `60 % 32 = 28`, `60 % 64 = 60` (window, archive & virtual ALL wrap on +6!)
    let mut lane0 = DFlash2ContextCache::new(&model.config);
    lane0.enable_archive(48);
    let init0_fused = make_deterministic_bf16(&[1, 44, hidden], 1001);
    let init0_toks: Vec<u32> = (0..44).map(|i| (i % 63) as u32).collect();
    lane0.append(&model, &init0_fused, 0, &init0_toks).unwrap();
    lane0.eval().unwrap();
    assert!(
        lane0
            .maybe_refresh_virtual_window(&model, &[0, 2, 4, 6, 8])
            .unwrap()
    );
    lane0.eval().unwrap();
    assert_eq!(lane0.archive_range(), Some((0, 44)));
    assert_eq!(lane0.virtual_window_range(), Some((13, 44)));

    let mut lane1 = DFlash2ContextCache::new(&model.config);
    lane1.enable_archive(48);
    let init1_fused = make_deterministic_bf16(&[1, 60, hidden], 2002);
    let init1_toks: Vec<u32> = (0..60).map(|i| ((i + 7) % 63) as u32).collect();
    lane1.append(&model, &init1_fused, 0, &init1_toks).unwrap();
    lane1.eval().unwrap();
    assert!(
        lane1
            .maybe_refresh_virtual_window(&model, &[3, 5, 7, 9, 11])
            .unwrap()
    );
    lane1.eval().unwrap();
    assert_eq!(lane1.archive_range(), Some((12, 60)));
    assert_eq!(lane1.virtual_window_range(), Some((29, 60)));

    let mut oracle0 = lane0.clone();
    let mut oracle1 = lane1.clone();
    let metal_batched =
        unsafe { mlx_sys::mlx_metal_is_available() && mlx_sys::mlx_kv_store_batched_available() };

    // Wave 1 (wraparound): Lane 1 wraps archive (`60..66` mod 64) AND window +
    // virtual (`60..66` mod 32). All 2 lanes × 2 layers × 3 rings = 24 tensors
    // must match unbatched `append_batched` bit-exact.
    let w1_taps0 = make_taps(6, 3001);
    let w1_taps1 = make_taps(6, 4001);
    let w1_toks0 = [11u32, 12, 13, 14, 15, 16];
    let w1_toks1 = [21u32, 22, 23, 24, 25, 26];

    if metal_batched {
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
    }
    let w1_fused_lanes = {
        let mut batched_lanes = [
            (&mut lane0, w1_toks0.as_slice()),
            (&mut lane1, w1_toks1.as_slice()),
        ];
        model
            .append_taps_batched_store_multi_with_fused(
                &[w1_taps0.as_slice(), w1_taps1.as_slice()],
                &mut batched_lanes,
            )
            .unwrap()
    };
    lane0.eval().unwrap();
    lane1.eval().unwrap();
    if metal_batched {
        let stores = unsafe { mlx_sys::mlx_test_kquant_family_count(c"kv_store_rows".as_ptr()) };
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        assert_eq!(
            stores, 2,
            "2-lane wraparound with archive + virtual must dispatch 2 batched KvStoreRows, got {stores}"
        );
    }

    let w1_oracle_fused = model
        .fuse_context_batched(&[w1_taps0.as_slice(), w1_taps1.as_slice()])
        .unwrap();
    {
        let mut oracle_lanes = [
            (&mut oracle0, w1_toks0.as_slice()),
            (&mut oracle1, w1_toks1.as_slice()),
        ];
        DFlash2ContextCache::append_batched(&model, &w1_oracle_fused, &mut oracle_lanes).unwrap();
    }
    oracle0.eval().unwrap();
    oracle1.eval().unwrap();

    let w1_expected_slices = w1_oracle_fused
        .astype(DType::BFloat16)
        .unwrap()
        .reshape(&[12, hidden])
        .unwrap()
        .split_sections(&[6], 0)
        .unwrap();
    MxArray::eval_arrays(&[
        &w1_fused_lanes[0],
        &w1_fused_lanes[1],
        &w1_expected_slices[0],
        &w1_expected_slices[1],
    ])
    .unwrap();
    assert_eq!(
        bits(&w1_fused_lanes[0]),
        bits(&w1_expected_slices[0]),
        "wave1 lane0 fused rows"
    );
    assert_eq!(
        bits(&w1_fused_lanes[1]),
        bits(&w1_expected_slices[1]),
        "wave1 lane1 fused rows"
    );
    assert_caches_bit_exact("wave1-wrap-lane0", &lane0, &oracle0);
    assert_caches_bit_exact("wave1-wrap-lane1", &lane1, &oracle1);
    assert_eq!(lane0.archive_range(), Some((2, 50)));
    assert_eq!(lane1.archive_range(), Some((18, 66)));

    // Wave 2 (non-wrap linear, unequal keep lengths 3 vs 4): ALL 24 tensors
    // coalesce into 1 KvStoreRows dispatch and remain bit-exact with oracle.
    let w2_taps0 = make_taps(3, 5001);
    let w2_taps1 = make_taps(4, 6001);
    let w2_toks0 = [31u32, 32, 33];
    let w2_toks1 = [41u32, 42, 43, 44];

    if metal_batched {
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
    }
    {
        let mut batched_lanes = [
            (&mut lane0, w2_toks0.as_slice()),
            (&mut lane1, w2_toks1.as_slice()),
        ];
        model
            .append_taps_batched_store_multi_with_fused(
                &[w2_taps0.as_slice(), w2_taps1.as_slice()],
                &mut batched_lanes,
            )
            .unwrap();
    }
    lane0.eval().unwrap();
    lane1.eval().unwrap();
    if metal_batched {
        let stores = unsafe { mlx_sys::mlx_test_kquant_family_count(c"kv_store_rows".as_ptr()) };
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        assert_eq!(
            stores, 1,
            "2-lane linear append with archive + virtual must dispatch 1 batched KvStoreRows, got {stores}"
        );
    }

    let w2_oracle_fused = model
        .fuse_context_batched(&[w2_taps0.as_slice(), w2_taps1.as_slice()])
        .unwrap();
    {
        let mut oracle_lanes = [
            (&mut oracle0, w2_toks0.as_slice()),
            (&mut oracle1, w2_toks1.as_slice()),
        ];
        DFlash2ContextCache::append_batched(&model, &w2_oracle_fused, &mut oracle_lanes).unwrap();
    }
    oracle0.eval().unwrap();
    oracle1.eval().unwrap();
    assert_caches_bit_exact("wave2-linear-lane0", &lane0, &oracle0);
    assert_caches_bit_exact("wave2-linear-lane1", &lane1, &oracle1);

    // Wave 3 (solo taps + solo fused-context batched store with archive + virtual).
    let w3_taps0 = make_taps(3, 7001);
    let w3_toks0 = [51u32, 52, 53];
    model
        .append_taps_batched_store(&mut lane0, &w3_taps0, 53, &w3_toks0)
        .unwrap();
    let w3_fused0 = model.fuse_context(&w3_taps0).unwrap();
    oracle0.append(&model, &w3_fused0, 53, &w3_toks0).unwrap();
    lane0.eval().unwrap();
    oracle0.eval().unwrap();
    assert_caches_bit_exact("wave3-solo-taps-lane0", &lane0, &oracle0);

    let w4_fused0 = make_deterministic_bf16(&[1, 4, hidden], 8001);
    let w4_toks0 = [54u32, 55, 56, 57];
    model
        .append_context_batched_store(&mut lane0, &w4_fused0, 56, &w4_toks0)
        .unwrap();
    oracle0.append(&model, &w4_fused0, 56, &w4_toks0).unwrap();
    lane0.eval().unwrap();
    oracle0.eval().unwrap();
    assert_caches_bit_exact("wave4-solo-fused-lane0", &lane0, &oracle0);
}

#[test]
fn virtual_window_refresh_gpu_matches_cpu_bit_exact() {
    use mlx_core::accelerator::{ActiveBackend, active_backend};
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::qwen3_5::dflash2::{
        DFlash2ContextCache, DRAFT_RING_GUARD_SLOTS, load_dflash2, write_test_checkpoint,
    };

    if active_backend() != ActiveBackend::CudaGpu {
        return;
    }

    let dir = std::env::temp_dir().join(format!(
        "mlx-dflash2-virt-gpu-parity-test-{}",
        uuid::Uuid::new_v4()
    ));
    let draft_cfg = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_target_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1024,
        "sliding_window": 32,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "is_causal": false,
        "rope_theta": 10_000.0,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 63,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": [1, 3],
        },
    });
    write_test_checkpoint(&dir, &draft_cfg).unwrap();
    let (model, _) = load_dflash2(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let hidden = model.config.hidden_size as i64;
    let make_deterministic_bf16 = |rows: i64, seed: u64| -> MxArray {
        let len = (rows * hidden) as usize;
        let mut s = seed;
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            vals.push((((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0) * 0.25);
        }
        let arr = MxArray::from_float32(&vals, &[1, rows, hidden])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        arr.eval();
        arr
    };

    // Populate with a wrapped DraftKvArchive: cap=64, append 96 tokens ->
    // archive covers [32, 96), window_rows=31, evicted_end=65, recent_tail=7,
    // max_blocks=6 (eligible blocks 8..=15 -> 8 blocks, exercising capping too!).
    let mut base_cache =
        DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
    base_cache.enable_archive(64);
    let fused96 = make_deterministic_bf16(96, 0xABCD_1234);
    let toks96: Vec<u32> = (0..96).map(|i| (i % 63) as u32).collect();
    base_cache.append(&model, &fused96, 0, &toks96).unwrap();
    base_cache.eval().unwrap();
    assert_eq!(base_cache.archive_range(), Some((32, 96)));
    assert!(base_cache.needs_virtual_refresh());

    let mut cache_cpu = base_cache.clone();
    let mut cache_gpu = base_cache.clone();
    let mut cache_dense = base_cache;

    // Unsorted, duplicate, negative, and OOB block IDs with 7 eligible blocks
    // (8, 9, 10, 11, 13, 14, 15) -> capped to newest 6: [9, 10, 11, 13, 14, 15].
    let raw_blocks = [20i32, 8, -1, 15, 10, 13, 10, 14, 9, 2, 11, 99, 15];
    assert!(
        cache_cpu
            .maybe_refresh_virtual_window(&model, &raw_blocks)
            .unwrap()
    );
    cache_cpu.eval().unwrap();

    // Build 3-row QSA selection arrays placing `raw_blocks` at row_idx=1 with
    // decoy entries in rows 0 & 2 and trailing valid block IDs past num_selected[1].
    let cols = 16usize;
    let mut block_ids_flat = vec![12i32; 3 * cols];
    block_ids_flat[cols..cols + raw_blocks.len()].copy_from_slice(&raw_blocks);
    let block_ids = MxArray::from_int32(&block_ids_flat, &[3, cols as i64]).unwrap();
    let num_selected = MxArray::from_int32(&[16, raw_blocks.len() as i32, 16], &[3]).unwrap();
    let row_is_dense = MxArray::from_int32(&[1, 0, 1], &[3]).unwrap();

    assert!(
        cache_gpu
            .maybe_refresh_virtual_window_gpu(&model, &block_ids, &num_selected, &row_is_dense, 1)
            .unwrap()
    );
    cache_gpu.eval().unwrap();

    assert_eq!(
        cache_gpu.virtual_window_range(),
        cache_cpu.virtual_window_range(),
        "GPU vs CPU virtual_window_range mismatch"
    );
    let gpu_views = cache_gpu
        .virtual_window_views()
        .expect("GPU virtual_window_views");
    let cpu_views = cache_cpu
        .virtual_window_views()
        .expect("CPU virtual_window_views");
    assert_eq!(gpu_views.len(), cpu_views.len());
    for (li, (gv, cv)) in gpu_views.iter().zip(cpu_views.iter()).enumerate() {
        let (gk, gval) = gv.as_ref().expect("GPU layer view");
        let (ck, cval) = cv.as_ref().expect("CPU layer view");
        MxArray::eval_arrays(&[gk, gval, ck, cval]).unwrap();
        assert_eq!(
            gk.to_uint16_native().unwrap(),
            ck.to_uint16_native().unwrap(),
            "sparse virtual refresh layer {li}: K mismatch GPU vs CPU"
        );
        assert_eq!(
            gval.to_uint16_native().unwrap(),
            cval.to_uint16_native().unwrap(),
            "sparse virtual refresh layer {li}: V mismatch GPU vs CPU"
        );
    }

    // Dense fallback (`row_is_dense[1] == 1`) MUST produce exact contiguous
    // window views matching `cache_dense.window_views()` bit-exact!
    let row_is_dense_all = MxArray::from_int32(&[1, 1, 1], &[3]).unwrap();
    assert!(
        cache_dense
            .maybe_refresh_virtual_window_gpu(
                &model,
                &block_ids,
                &num_selected,
                &row_is_dense_all,
                1,
            )
            .unwrap()
    );
    cache_dense.eval().unwrap();
    let dense_virt = cache_dense
        .virtual_window_views()
        .expect("dense fallback virtual_window_views");
    let dense_win = cache_dense.window_views();
    assert_eq!(dense_virt.len(), dense_win.len());
    for (li, (vv, wv)) in dense_virt.iter().zip(dense_win.iter()).enumerate() {
        let (vk, vval) = vv.as_ref().expect("dense virtual layer view");
        let (wk, wval) = wv.as_ref().expect("contiguous window layer view");
        MxArray::eval_arrays(&[vk, vval, wk, wval]).unwrap();
        assert_eq!(
            vk.to_uint16_native().unwrap(),
            wk.to_uint16_native().unwrap(),
            "dense fallback layer {li}: K mismatch vs window_views"
        );
        assert_eq!(
            vval.to_uint16_native().unwrap(),
            wval.to_uint16_native().unwrap(),
            "dense fallback layer {li}: V mismatch vs window_views"
        );
    }
}
