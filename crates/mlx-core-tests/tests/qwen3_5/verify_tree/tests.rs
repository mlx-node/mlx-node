use mlx_core::array::MxArray;

use super::tree::compute_conv_taps;
use super::*;

fn assert_tree_invariants(tree: &VerifyTree) {
    let n = tree.len();
    assert!((1..=MAX_TREE_NODES).contains(&n));
    assert_eq!(tree.parent.len(), n);
    assert_eq!(tree.depth.len(), n);
    assert_eq!(tree.ancestors_mask.len(), n);
    assert_eq!(tree.conv_taps.len(), n);
    assert_eq!(tree.draft_probs.len(), n);
    assert_eq!(tree.estimates.len(), n);
    assert_eq!(tree.caps.len(), n);
    assert_eq!(tree.on_chain.len(), n);

    assert_eq!(tree.parent[0], -1);
    assert_eq!(tree.depth[0], 0);
    assert_eq!(tree.ancestors_mask[0], 1);
    assert_eq!(tree.conv_taps[0], [-3, -2, -1, 0]);

    for i in 1..n {
        let p = tree.parent[i];
        assert!(
            p >= 0 && (p as usize) < i,
            "parent[{i}] = {p} violates preorder"
        );
        let pu = p as usize;
        assert_eq!(tree.depth[i], tree.depth[pu] + 1);
        assert_eq!(
            tree.ancestors_mask[i],
            tree.ancestors_mask[pu] | (1u32 << i)
        );

        // Recompute conv taps independently by walking ancestors.
        let mut expected_taps = [0i32; 4];
        let mut cur = i as i32;
        for slot in (0..4).rev() {
            expected_taps[slot] = cur;
            cur = if cur >= 0 {
                tree.parent[cur as usize]
            } else {
                cur - 1
            };
        }
        assert_eq!(
            tree.conv_taps[i], expected_taps,
            "conv_taps mismatch at {i}"
        );

        // No duplicate `(parent, token)` siblings.
        for j in (i + 1)..n {
            assert!(
                !(tree.parent[j] == p && tree.tokens[j] == tree.tokens[i]),
                "duplicate sibling token {} under parent {p} at nodes {i} and {j}",
                tree.tokens[i]
            );
        }
    }
}

// --- LookupIndex tests ---

#[test]
fn lookup_index_ignores_matches_shorter_than_min_match() {
    let mut idx = LookupIndex::new();
    idx.append(&[10, 20, 30, 10, 20]);
    assert_eq!(idx.match_info(), LookupMatchInfo::default());
    assert!(idx.proposals(MAX_LOOKUP_CHAIN).is_empty());
}

#[test]
fn lookup_index_exact_repeat_and_continuation() {
    let mut idx = LookupIndex::new();
    // [1, 2, 3] followed by [99, 100, 101], then repeated [1, 2, 3].
    idx.append(&[1, 2, 3, 99, 100, 101, 1, 2, 3]);
    let info = idx.match_info();
    assert_eq!(info.match_len, 3);
    assert_eq!(info.match_end, 2);
    assert_eq!(info.available_after_match, 6);
    assert_eq!(idx.proposals(4), vec![99, 100, 101, 1]);
    assert_eq!(idx.proposals(2), vec![99, 100]);
}

#[test]
fn lookup_index_prefers_longest_suffix_then_most_recent() {
    let mut idx = LookupIndex::new();
    // Occurrence 1 (len 3 match): [10, 20, 30] -> 777
    // Occurrence 2 (len 4 match): [5, 10, 20, 30] -> 888
    // Occurrence 3 (len 3 match, more recent): [10, 20, 30] -> 999
    // Current suffix: [5, 10, 20, 30] -> must pick Occurrence 2 (len 4 > len 3).
    idx.append(&[
        10, 20, 30, 777, // ends at 2
        5, 10, 20, 30, 888, // ends at 7
        10, 20, 30, 999, // ends at 11
        5, 10, 20, 30,
    ]);
    let info = idx.match_info();
    assert_eq!(info.match_len, 4);
    assert_eq!(info.match_end, 7);
    assert_eq!(idx.proposals(1), vec![888]);

    // Now test equal-length preference: most recent wins.
    idx.reset();
    idx.append(&[
        1, 2, 3, 111, // first occurrence
        1, 2, 3, 222, // second (more recent) occurrence
        1, 2, 3,
    ]);
    let info = idx.match_info();
    assert_eq!(info.match_len, 3);
    assert_eq!(info.match_end, 6);
    assert_eq!(idx.proposals(1), vec![222]);
}

#[test]
fn lookup_index_prompt_plus_generated_continuation_and_reset() {
    let mut idx = LookupIndex::new();
    // Prompt has a repeating phrase.
    idx.append(&[42, 43, 44, 45, 46, 47, 50, 51, 42, 43]);
    assert_eq!(idx.match_info().match_len, 0);
    // Generated token completes the 3-token suffix [42, 43, 44].
    idx.push(44);
    assert_eq!(idx.match_info().match_len, 3);
    assert_eq!(idx.proposals(3), vec![45, 46, 47]);
    // Generated token extends match to 4 tokens [42, 43, 44, 45].
    idx.push(45);
    assert_eq!(idx.match_info().match_len, 4);
    assert_eq!(idx.proposals(2), vec![46, 47]);

    idx.reset();
    assert!(idx.is_empty());
    assert_eq!(idx.match_info(), LookupMatchInfo::default());
    assert!(idx.proposals(MAX_LOOKUP_CHAIN).is_empty());
}

#[test]
fn lookup_index_caps_repeated_run_at_max_match() {
    let mut idx = LookupIndex::new();
    let run = vec![7u32; 150];
    idx.append(&run);
    let info = idx.match_info();
    assert_eq!(info.match_len, LookupIndex::MAX_MATCH);
    assert_eq!(info.match_end, 148);
    assert_eq!(idx.proposals(MAX_LOOKUP_CHAIN), vec![7]);
}

#[test]
fn lookup_index_sliding_window_compacts_and_bounds_memory() {
    let mut idx = LookupIndex::with_max_window(64);
    // Unique early motif [100, 101, 102, 103, 104] that will be evicted once
    // >64 newer tokens follow.
    idx.append(&[100, 101, 102, 103, 104]);
    // Push 600 unique tokens to trigger multiple compactions (threshold = 96 -> 64).
    let mut peak_bytes = 0u64;
    for t in 1000u32..1600u32 {
        idx.push(t);
        assert!(
            idx.len() <= 96,
            "len exceeded compaction threshold: {}",
            idx.len()
        );
        peak_bytes = peak_bytes.max(idx.heap_bytes());
    }
    assert_eq!(idx.total_len(), 605);
    // Early evicted motif no longer matches.
    idx.append(&[100, 101, 102]);
    assert_eq!(idx.match_info().match_len, 0);
    // Recent motif inside the trailing 64-token window matches and proposes accurately.
    idx.append(&[1580, 1581, 1582]);
    let info = idx.match_info();
    assert_eq!(info.match_len, 3);
    assert_eq!(idx.proposals(4), vec![1583, 1584, 1585, 1586]);
    // Heap stays strictly bounded well under 64 KiB for a 64-token window.
    assert!(
        peak_bytes < 64 * 1024,
        "unexpected SAM heap bloat with 64-token window: {peak_bytes} B"
    );
}

#[test]
fn lookup_index_bulk_append_longer_than_window_matches_tail() {
    let mut seq: Vec<u32> = (0..200).map(|i| 500 + (i % 17)).collect();
    // Place a distinct repeating pattern in the trailing 64 tokens.
    seq[150..156].copy_from_slice(&[9001, 9002, 9003, 9004, 9005, 9006]);
    seq[197..200].copy_from_slice(&[9001, 9002, 9003]);

    let mut bulk = LookupIndex::with_max_window(64);
    bulk.append(&seq);

    let mut tail_only = LookupIndex::with_max_window(64);
    tail_only.append(&seq[seq.len() - 64..]);

    assert_eq!(bulk.total_len(), 200);
    assert_eq!(bulk.len(), 64);
    assert_eq!(bulk.tokens(), tail_only.tokens());
    assert_eq!(bulk.match_info(), tail_only.match_info());
    assert_eq!(bulk.proposals(3), vec![9004, 9005, 9006]);
}

#[test]
fn lookup_index_sync_history_across_compaction_and_divergence() {
    let mut idx = LookupIndex::with_max_window(64);
    let mut history: Vec<u32> = (10..210).collect(); // 200 tokens (> 64)
    idx.sync_history(&history);
    assert_eq!(idx.total_len(), 200);
    assert_eq!(idx.len(), 64);

    // Incremental appends after compaction do not panic or reset.
    history.extend_from_slice(&[200, 201, 202]);
    idx.sync_history(&history);
    assert_eq!(idx.total_len(), 203);
    assert_eq!(idx.len(), 67);
    assert_eq!(idx.match_info().match_len, 3);
    assert_eq!(idx.proposals(2), vec![203, 204]);

    // Divergence (history truncated / replaced) resets cleanly.
    let short_history = vec![1, 2, 3, 4, 1, 2, 3];
    idx.sync_history(&short_history);
    assert_eq!(idx.total_len(), 7);
    assert_eq!(idx.len(), 7);
    assert_eq!(idx.proposals(1), vec![4]);
}

#[test]
fn sync_history_with_anchor_steady_state_past_compaction_does_not_rebuild() {
    // 1. Small-window compaction stress (threshold = 96 -> 64).
    let mut small = LookupIndex::with_max_window(64);
    let mut hist: Vec<u32> = (100u32..300u32).collect(); // 200 tokens (> 1.5 * 64)
    let mut anchor = 300u32;
    small.sync_history_with_anchor(&hist, anchor);
    assert_eq!(small.total_len(), 201);
    assert_eq!(small.len(), 65); // 64 from compacted history + 1 anchor

    // Repeated steady-state call must be a no-op (no reset/reallocation).
    let ptr_before = small.tokens().as_ptr();
    let len_before = small.len();
    small.sync_history_with_anchor(&hist, anchor);
    assert_eq!(small.total_len(), 201);
    assert_eq!(small.len(), len_before);
    assert_eq!(small.tokens().as_ptr(), ptr_before);

    // Steady-state decode steps where `append` already ingested emitted
    // tokens (including the new anchor) must also be O(1) no-ops.
    for step in 0..10u32 {
        hist.push(anchor);
        let next_anchor = 301 + step;
        small.append(&[next_anchor]);
        anchor = next_anchor;
        let len_before_sync = small.len();
        let ptr_before_sync = small.tokens().as_ptr();
        small.sync_history_with_anchor(&hist, anchor);
        assert_eq!(small.total_len(), hist.len() + 1);
        assert_eq!(small.len(), len_before_sync);
        assert_eq!(small.tokens().as_ptr(), ptr_before_sync);
    }

    // Incremental catch-up when `observe_emitted_tokens` was skipped must
    // append only the delta (not reset back to max_window).
    hist.push(anchor);
    hist.push(400);
    hist.push(401);
    anchor = 402;
    let len_before_catchup = small.len();
    small.sync_history_with_anchor(&hist, anchor);
    assert_eq!(small.total_len(), hist.len() + 1);
    assert_eq!(small.len(), len_before_catchup + 3);

    // Divergence (different sequence / truncation) resets cleanly.
    let fresh_hist = vec![10, 11, 12, 77, 10, 11];
    small.sync_history_with_anchor(&fresh_hist, 12);
    assert_eq!(small.total_len(), 7);
    assert_eq!(small.len(), 7);
    assert_eq!(small.proposals(1), vec![77]);

    // 2. Full production `MAX_WINDOW_TOKENS` (131_072) past compaction
    //    (> 196_608 tokens): steady-state and 1-step updates must not reset.
    let mut full = LookupIndex::new();
    let long_len = LookupIndex::MAX_WINDOW_TOKENS + (LookupIndex::MAX_WINDOW_TOKENS / 2) + 4096;
    assert!(long_len > 196_608);
    let mut long_hist: Vec<u32> = (0..long_len as u32)
        .map(|i| i.wrapping_mul(2654435761) & 0xFFFF)
        .collect();
    // Embed a distinct repeating motif inside the trailing window.
    let motif = [900_001u32, 900_002, 900_003, 900_004, 900_005];
    long_hist[long_len - 1024..long_len - 1019].copy_from_slice(&motif);
    long_hist[long_len - 2..long_len].copy_from_slice(&motif[..2]);
    let long_anchor = motif[2];

    full.sync_history_with_anchor(&long_hist, long_anchor);
    assert_eq!(full.total_len(), long_len + 1);
    assert_eq!(full.len(), LookupIndex::MAX_WINDOW_TOKENS + 1);
    assert_eq!(full.proposals(2), vec![900_004, 900_005]);

    // Steady-state re-entry past 196K must not reset or rebuild.
    let full_ptr = full.tokens().as_ptr();
    let full_len = full.len();
    full.sync_history_with_anchor(&long_hist, long_anchor);
    assert_eq!(full.total_len(), long_len + 1);
    assert_eq!(full.len(), full_len);
    assert_eq!(full.tokens().as_ptr(), full_ptr);

    // Next decode step past 196K appends only 1 token (no rebuild to 131_072).
    long_hist.push(long_anchor);
    let next_anchor = motif[3];
    full.sync_history_with_anchor(&long_hist, next_anchor);
    assert_eq!(full.total_len(), long_len + 2);
    assert_eq!(full.len(), full_len + 1);
    assert_eq!(full.proposals(1), vec![900_005]);
}

#[test]
fn lookup_index_cold_bulk_sync_presized_parity_and_bounded_heap() {
    // 96K tokens: > 64K and strictly below `MAX_WINDOW_TOKENS` (131_072),
    // exercising the cold Wave-1 pre-sized `rebuild_from_tail` path in `append`.
    let hist_len = 96_000usize;
    assert!(hist_len > 65_536 && hist_len < LookupIndex::MAX_WINDOW_TOKENS);

    let mut hist: Vec<u32> = (0..hist_len as u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 20) & 0x3FF)
        .collect();
    // Embed a distinct repeating motif so match_info/proposals verify real hits.
    let motif = [
        910_001u32, 910_002, 910_003, 910_004, 910_005, 910_006, 910_007,
    ];
    hist[12_345..12_345 + motif.len()].copy_from_slice(&motif);
    hist[hist_len - 3..hist_len].copy_from_slice(&motif[..3]);
    let anchor = motif[3];

    let mut bulk = LookupIndex::new();
    bulk.sync_history_with_anchor(&hist, anchor);

    let mut stepwise = LookupIndex::new();
    for &tok in &hist {
        stepwise.append(&[tok]);
    }
    let stepwise_hist_bytes = stepwise.heap_bytes();
    stepwise.append(&[anchor]);

    assert_eq!(bulk.total_len(), hist_len + 1);
    assert_eq!(bulk.total_len(), stepwise.total_len());
    assert_eq!(bulk.len(), stepwise.len());
    assert_eq!(bulk.tokens(), stepwise.tokens());
    assert_eq!(bulk.match_info(), stepwise.match_info());
    assert_eq!(bulk.match_info().match_len, 4);
    assert_eq!(
        bulk.proposals(MAX_LOOKUP_CHAIN),
        stepwise.proposals(MAX_LOOKUP_CHAIN)
    );
    assert_eq!(bulk.proposals(3), vec![910_005, 910_006, 910_007]);

    // Pre-sized heap must stay bounded at or below power-of-two stepwise growth.
    assert!(
        bulk.heap_bytes() <= stepwise.heap_bytes(),
        "cold bulk sync heap ({} B) exceeded stepwise power-of-two growth ({} B)",
        bulk.heap_bytes(),
        stepwise.heap_bytes()
    );

    // Pure cold bulk `append` (and post-`reset` cold bulk `append`) matches the
    // exact upfront allocation budget (proving zero `finish_grow` reallocations
    // and zero intermediate hash-table rehashes) and stays <= stepwise growth.
    let mut cold_append = LookupIndex::new();
    cold_append.append(&hist);
    let est_edges = hist_len * 2 + hist_len / 4;
    let expected_cold_bytes = (hist_len * 4
        + (hist_len * 2) * 16
        + est_edges * 16
        + (est_edges * 2).next_power_of_two() * 4) as u64;
    assert_eq!(
        cold_append.heap_bytes(),
        expected_cold_bytes,
        "cold bulk append triggered unexpected Vec growth or slots rehash"
    );
    assert!(
        cold_append.heap_bytes() <= stepwise_hist_bytes,
        "cold bulk append heap ({} B) exceeded stepwise heap ({} B)",
        cold_append.heap_bytes(),
        stepwise_hist_bytes
    );

    cold_append.reset();
    cold_append.sync_history_with_anchor(&hist, anchor);
    assert_eq!(cold_append.total_len(), stepwise.total_len());
    assert_eq!(cold_append.match_info(), stepwise.match_info());
    assert_eq!(
        cold_append.proposals(MAX_LOOKUP_CHAIN),
        stepwise.proposals(MAX_LOOKUP_CHAIN)
    );

    // Steady-state re-entry is a zero-allocation no-op, and follow-up single-token
    // decode steps maintain bit-exact parity across `last` / `capped` / `recent`.
    let ptr_before = bulk.tokens().as_ptr();
    bulk.sync_history_with_anchor(&hist, anchor);
    assert_eq!(bulk.tokens().as_ptr(), ptr_before);

    let mut cur_anchor = anchor;
    for next_tok in [910_005u32, 910_006, 910_007, 999_999] {
        hist.push(cur_anchor);
        cur_anchor = next_tok;
        bulk.sync_history_with_anchor(&hist, cur_anchor);
        stepwise.append(&[cur_anchor]);
        assert_eq!(bulk.total_len(), stepwise.total_len());
        assert_eq!(bulk.len(), stepwise.len());
        assert_eq!(bulk.match_info(), stepwise.match_info());
        assert_eq!(
            bulk.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN)
        );
    }
}

#[test]
fn lookup_index_non_empty_bulk_catchup_parity() {
    let mut bulk = LookupIndex::new();
    let mut stepwise = LookupIndex::new();

    // Seed with an already-populated prefix (500 tokens).
    let mut prefix: Vec<u32> = (0..500u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 22) & 0xFF)
        .collect();
    let prefix_motif = [920_001u32, 920_002, 920_003, 920_004, 920_005, 920_006];
    prefix[100..100 + prefix_motif.len()].copy_from_slice(&prefix_motif);
    // Tail of prefix forms the first half of a cross-boundary motif.
    let boundary_motif = [930_001u32, 930_002, 930_003, 930_004, 930_005, 930_006];
    prefix[498..500].copy_from_slice(&boundary_motif[..2]);

    bulk.append(&prefix);
    for &tok in &prefix {
        stepwise.append(&[tok]);
    }
    assert_eq!(bulk.match_info(), stepwise.match_info());

    // Batch 1: exact bulk pre-size threshold (256 tokens), completing the
    // cross-boundary motif at its start and matching `prefix_motif` at its end
    // (proving pre-existing edges survive upfront `slots` rehashing).
    let mut batch1: Vec<u32> = (500..756u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 22) & 0xFF)
        .collect();
    batch1[0..4].copy_from_slice(&boundary_motif[2..]);
    batch1[253..256].copy_from_slice(&prefix_motif[..3]);

    // Batch 2: 4,096 tokens forcing a multi-step upfront `slots` growth, ending
    // with the cross-boundary motif and seeding a batch2-local motif.
    let mut batch2: Vec<u32> = (756..756 + 4_096u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 21) & 0x1FF)
        .collect();
    let batch2_motif = [940_001u32, 940_002, 940_003, 940_004, 940_005];
    batch2[1_000..1_000 + batch2_motif.len()].copy_from_slice(&batch2_motif);
    batch2[4_092..4_096].copy_from_slice(&boundary_motif[..4]);

    // Batch 3: 12,000 tokens containing an adversarial `a b^k c` run whose
    // local SAM transition density approaches `3k` edges (exceeding the `2N`
    // upfront estimate) to verify `connect()` fallback growth stays bit-exact.
    let mut batch3: Vec<u32> = (0..12_000u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 20) & 0x3FF)
        .collect();
    batch3[500] = 950_001;
    for slot in &mut batch3[501..1_501] {
        *slot = 950_002;
    }
    batch3[1_501] = 950_003;
    batch3[11_997..12_000].copy_from_slice(&batch2_motif[..3]);

    for (batch_idx, batch) in [batch1.as_slice(), batch2.as_slice(), batch3.as_slice()]
        .into_iter()
        .enumerate()
    {
        bulk.append(batch);
        for &tok in batch {
            stepwise.append(&[tok]);
        }
        assert_eq!(
            bulk.total_len(),
            stepwise.total_len(),
            "total_len mismatch after batch {batch_idx}"
        );
        assert_eq!(
            bulk.len(),
            stepwise.len(),
            "len mismatch after batch {batch_idx}"
        );
        assert_eq!(bulk.tokens(), stepwise.tokens());
        assert_eq!(
            bulk.match_info(),
            stepwise.match_info(),
            "match_info mismatch after batch {batch_idx}"
        );
        assert!(
            bulk.match_info().match_len >= LookupIndex::MIN_MATCH,
            "expected non-trivial match after batch {batch_idx}"
        );
        assert_eq!(
            bulk.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN),
            "proposals mismatch after batch {batch_idx}"
        );
    }

    // Follow-up single-token appends verify suffix-link / `capped` parity.
    for tok in [940_004u32, 940_005, 950_002, 950_002, 950_002, 950_003] {
        bulk.append(&[tok]);
        stepwise.append(&[tok]);
        assert_eq!(bulk.total_len(), stepwise.total_len());
        assert_eq!(bulk.match_info(), stepwise.match_info());
        assert_eq!(
            bulk.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN)
        );
    }

    // Also verify `sync_history_with_anchor` non-empty bulk catch-up path.
    let mut hist: Vec<u32> = (0..600u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 22) & 0xFF)
        .collect();
    hist[50..50 + prefix_motif.len()].copy_from_slice(&prefix_motif);
    let mut sync_bulk = LookupIndex::new();
    let mut sync_ref = LookupIndex::new();
    sync_bulk.sync_history_with_anchor(&hist, 777);
    for &tok in &hist {
        sync_ref.append(&[tok]);
    }
    sync_ref.append(&[777]);
    assert_eq!(sync_bulk.match_info(), sync_ref.match_info());

    // Advance history by 2,048 unseen tokens (including the previous anchor `777`)
    // plus a new anchor completing `prefix_motif`.
    hist.push(777);
    let catchup_start = hist.len();
    hist.extend((0..2_045u32).map(|i| (i.wrapping_mul(2654435761) >> 21) & 0x1FF));
    hist.extend_from_slice(&prefix_motif[..2]);
    let catchup_anchor = prefix_motif[2];

    sync_bulk.sync_history_with_anchor(&hist, catchup_anchor);
    for &tok in &hist[catchup_start..] {
        sync_ref.append(&[tok]);
    }
    sync_ref.append(&[catchup_anchor]);

    assert_eq!(sync_bulk.total_len(), sync_ref.total_len());
    assert_eq!(sync_bulk.len(), sync_ref.len());
    assert_eq!(sync_bulk.tokens(), sync_ref.tokens());
    assert_eq!(sync_bulk.match_info(), sync_ref.match_info());
    assert_eq!(sync_bulk.match_info().match_len, 3);
    assert_eq!(
        sync_bulk.proposals(MAX_LOOKUP_CHAIN),
        sync_ref.proposals(MAX_LOOKUP_CHAIN)
    );
    assert_eq!(sync_bulk.proposals(3), vec![920_004, 920_005, 920_006]);
}

#[test]
fn lookup_index_repetitive_prompts_bounded_heap_and_parity() {
    let n = LookupIndex::MAX_WINDOW_TOKENS - 1; // 131,071 tokens (right below window)

    // 1. 131,071 identical tokens: pure cold bulk `append` AND `sync_history_with_anchor`.
    {
        let identical = vec![7u32; n];
        let mut bulk = LookupIndex::new();
        bulk.append(&identical);

        let mut stepwise = LookupIndex::new();
        for &tok in &identical {
            stepwise.append(&[tok]);
        }

        assert_eq!(bulk.total_len(), stepwise.total_len());
        assert_eq!(bulk.len(), stepwise.len());
        assert_eq!(bulk.tokens(), stepwise.tokens());
        assert_eq!(bulk.match_info(), stepwise.match_info());
        assert_eq!(bulk.match_info().match_len, LookupIndex::MAX_MATCH);
        assert_eq!(
            bulk.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN)
        );
        assert!(
            bulk.heap_bytes() <= stepwise.heap_bytes(),
            "identical-token bulk heap ({} B) exceeded stepwise heap ({} B)",
            bulk.heap_bytes(),
            stepwise.heap_bytes()
        );
        assert!(
            bulk.heap_bytes() <= 6_500_000,
            "identical-token bulk heap ({} B) exceeded 6.5 MB cap",
            bulk.heap_bytes()
        );

        let mut sync_bulk = LookupIndex::new();
        sync_bulk.sync_history_with_anchor(&identical[..n - 1], 7);
        assert_eq!(sync_bulk.total_len(), stepwise.total_len());
        assert_eq!(sync_bulk.match_info(), stepwise.match_info());
        assert!(
            sync_bulk.heap_bytes() <= stepwise.heap_bytes(),
            "identical-token sync_history_with_anchor heap ({} B) exceeded stepwise heap ({} B)",
            sync_bulk.heap_bytes(),
            stepwise.heap_bytes()
        );
        assert!(
            sync_bulk.heap_bytes() <= 6_500_000,
            "identical-token sync_history_with_anchor heap ({} B) exceeded 6.5 MB cap",
            sync_bulk.heap_bytes()
        );
    }

    // 2. Low-period repetitive prompt (period 8, length 131,071).
    {
        let periodic: Vec<u32> = (0..n as u32).map(|i| 100 + (i % 8)).collect();
        let mut bulk = LookupIndex::new();
        bulk.append(&periodic);

        let mut stepwise = LookupIndex::new();
        for &tok in &periodic {
            stepwise.append(&[tok]);
        }

        assert_eq!(bulk.total_len(), stepwise.total_len());
        assert_eq!(bulk.len(), stepwise.len());
        assert_eq!(bulk.tokens(), stepwise.tokens());
        assert_eq!(bulk.match_info(), stepwise.match_info());
        assert_eq!(
            bulk.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN)
        );
        assert!(
            bulk.heap_bytes() <= stepwise.heap_bytes(),
            "low-period bulk heap ({} B) exceeded stepwise heap ({} B)",
            bulk.heap_bytes(),
            stepwise.heap_bytes()
        );
    }

    // 3. Half-repetitive prompt (65,535 dense + 65,536 identical, length 131,071).
    {
        let half = n / 2;
        let mut mixed: Vec<u32> = Vec::with_capacity(n);
        mixed.extend((0..half as u32).map(|i| (i.wrapping_mul(2654435761) >> 20) & 0x3FF));
        mixed.resize(n, 42);
        let motif = [880_001u32, 880_002, 880_003, 880_004, 880_005];
        mixed[10_000..10_000 + motif.len()].copy_from_slice(&motif);
        mixed[n - 3..n].copy_from_slice(&motif[..3]);

        let mut bulk = LookupIndex::new();
        bulk.append(&mixed);

        let mut stepwise = LookupIndex::new();
        for &tok in &mixed {
            stepwise.append(&[tok]);
        }

        assert_eq!(bulk.total_len(), stepwise.total_len());
        assert_eq!(bulk.len(), stepwise.len());
        assert_eq!(bulk.tokens(), stepwise.tokens());
        assert_eq!(bulk.match_info(), stepwise.match_info());
        assert_eq!(
            bulk.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN)
        );
        assert_eq!(bulk.proposals(2), vec![880_004, 880_005]);
        assert!(
            bulk.heap_bytes() <= stepwise.heap_bytes(),
            "half-repetitive bulk heap ({} B) exceeded stepwise heap ({} B)",
            bulk.heap_bytes(),
            stepwise.heap_bytes()
        );
    }

    // 4. Adversarial anti-sample repetitive prompt: mostly identical tokens with
    //    unique tokens placed at the 256 probe offsets so upfront sizing picks
    //    dense capacity, verifying post-bulk compaction trims `states`/`edges`
    //    and rehashes `slots` back down cleanly.
    {
        let mut anti_sample = vec![7u32; n];
        let total_bigrams = n - 1;
        let span = (total_bigrams - 1) as u128;
        for s in 0..256usize {
            let k = 1 + ((s as u128 * span) / 255u128) as usize;
            anti_sample[k] = 10_000 + s as u32;
        }
        let mut bulk = LookupIndex::new();
        bulk.append(&anti_sample);

        let mut stepwise = LookupIndex::new();
        for &tok in &anti_sample {
            stepwise.append(&[tok]);
        }

        assert_eq!(bulk.total_len(), stepwise.total_len());
        assert_eq!(bulk.len(), stepwise.len());
        assert_eq!(bulk.match_info(), stepwise.match_info());
        assert_eq!(
            bulk.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN)
        );
        assert!(
            bulk.heap_bytes() <= stepwise.heap_bytes(),
            "anti-sample compacted bulk heap ({} B) exceeded stepwise heap ({} B)",
            bulk.heap_bytes(),
            stepwise.heap_bytes()
        );
    }

    // 5. Non-empty bulk catch-up of repetitive tokens after a small dense prefix.
    {
        let prefix: Vec<u32> = (0..500u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 22) & 0xFF)
            .collect();
        let rep_tail = vec![9u32; 64_000];
        let mut bulk = LookupIndex::new();
        let mut stepwise = LookupIndex::new();
        bulk.append(&prefix);
        bulk.append(&rep_tail);
        for &tok in prefix.iter().chain(&rep_tail) {
            stepwise.append(&[tok]);
        }
        assert_eq!(bulk.total_len(), stepwise.total_len());
        assert_eq!(bulk.match_info(), stepwise.match_info());
        assert_eq!(
            bulk.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN)
        );
        assert!(
            bulk.heap_bytes() <= stepwise.heap_bytes(),
            "non-empty repetitive catch-up heap ({} B) exceeded stepwise heap ({} B)",
            bulk.heap_bytes(),
            stepwise.heap_bytes()
        );
    }
}

#[test]
fn lookup_index_warm_multi_batch_catchup_no_grow_shrink_thrashing() {
    // Cold 64,000 identical tokens followed by 256 warm batches of 256 identical
    // tokens (129,536 total < MAX_WINDOW_TOKENS = 131,072). Warm non-empty
    // `append` must preserve Vec amortized doubling capacity (no per-batch
    // shrink-and-regrow thrashing) while keeping bit-exact parity and heap
    // bounded at or below token-by-token growth.
    let cold = vec![7u32; 64_000];
    let warm_batch = vec![7u32; 256];
    let warm_batches = 256usize;
    let total_tokens = cold.len() + warm_batch.len() * warm_batches;
    assert_eq!(total_tokens, 129_536);
    assert!(total_tokens < LookupIndex::MAX_WINDOW_TOKENS);

    let mut bulk = LookupIndex::new();
    bulk.append(&cold);

    let mut prev_heap = bulk.heap_bytes();
    let mut heap_changes = 0usize;
    for batch_idx in 0..warm_batches {
        bulk.append(&warm_batch);
        let cur_heap = bulk.heap_bytes();
        assert!(
            cur_heap >= prev_heap,
            "warm catch-up batch {batch_idx} unexpectedly shrank heap ({prev_heap} -> {cur_heap} B)"
        );
        if cur_heap != prev_heap {
            heap_changes += 1;
            prev_heap = cur_heap;
        }
    }
    assert!(
        heap_changes <= 4,
        "warm multi-batch catch-up caused {heap_changes} capacity changes across {warm_batches} batches (grow-shrink thrashing!)"
    );

    let mut stepwise = LookupIndex::new();
    for _ in 0..total_tokens {
        stepwise.append(&[7u32]);
    }

    assert_eq!(bulk.total_len(), stepwise.total_len());
    assert_eq!(bulk.len(), stepwise.len());
    assert_eq!(bulk.tokens(), stepwise.tokens());
    assert_eq!(bulk.match_info(), stepwise.match_info());
    assert_eq!(
        bulk.proposals(MAX_LOOKUP_CHAIN),
        stepwise.proposals(MAX_LOOKUP_CHAIN)
    );
    assert!(
        bulk.heap_bytes() <= stepwise.heap_bytes(),
        "warm multi-batch catch-up heap ({} B) exceeded stepwise heap ({} B)",
        bulk.heap_bytes(),
        stepwise.heap_bytes()
    );
}

#[test]
fn lookup_index_warm_periodic_catchup_exact_lower_bound_no_false_boundary_crossing() {
    // Codex Round 3 regression: a 130,750-token period-16 prompt built
    // incrementally leaves `states.len() <= 131,072`, `edges.len() <= 131,072`,
    // and `slots.len() == 262,144` (~5.5 MiB). Warm-appending a 256-token
    // continuation of the same period-16 pattern keeps live `states`/`edges`
    // strictly `<= 131,072`. Using the exact lower bound `tokens.len()` instead
    // of `estimate_bulk_capacities` prevents a false crossing of `131,072`
    // (which would otherwise double retained heap to ~10.5 MiB and trigger an
    // unneeded slot-table rehash).
    let prefix_len = 130_750usize;
    let batch_len = 256usize;
    let prefix: Vec<u32> = (0..prefix_len as u32).map(|i| 100 + (i % 16)).collect();
    let batch: Vec<u32> = (prefix_len as u32..(prefix_len + batch_len) as u32)
        .map(|i| 100 + (i % 16))
        .collect();

    let mut bulk = LookupIndex::new();
    let mut stepwise = LookupIndex::new();
    for &tok in &prefix {
        bulk.append(&[tok]);
        stepwise.append(&[tok]);
    }

    let heap_before = bulk.heap_bytes();
    let slots_before = bulk.slots_len();
    let tokens_ptr_before = bulk.tokens().as_ptr();
    assert_eq!(slots_before, 262_144);
    assert!(
        heap_before <= 6_500_000,
        "pre-batch periodic heap ({heap_before} B) unexpectedly exceeded 6.5 MB"
    );

    // Warm non-empty bulk catch-up of 256 tokens right below 131,072.
    bulk.append(&batch);
    for &tok in &batch {
        stepwise.append(&[tok]);
    }

    assert_eq!(bulk.total_len(), prefix_len + batch_len);
    assert_eq!(bulk.total_len(), stepwise.total_len());
    assert_eq!(bulk.len(), stepwise.len());
    assert_eq!(bulk.tokens(), stepwise.tokens());
    assert_eq!(bulk.match_info(), stepwise.match_info());
    assert_eq!(bulk.match_info().match_len, LookupIndex::MAX_MATCH);
    assert_eq!(
        bulk.proposals(MAX_LOOKUP_CHAIN),
        stepwise.proposals(MAX_LOOKUP_CHAIN)
    );
    assert_eq!(
        bulk.slots_len(),
        slots_before,
        "warm periodic catch-up triggered an unneeded slot rehash ({slots_before} -> {})",
        bulk.slots_len()
    );
    assert_eq!(
        bulk.tokens().as_ptr(),
        tokens_ptr_before,
        "warm periodic catch-up unexpectedly reallocated tokens buffer"
    );
    assert_eq!(
        bulk.heap_bytes(),
        heap_before,
        "warm periodic catch-up crossed 131,072 tier unnecessarily ({heap_before} -> {} B)",
        bulk.heap_bytes()
    );
    assert_eq!(
        bulk.heap_bytes(),
        stepwise.heap_bytes(),
        "warm periodic catch-up heap ({} B) diverged from stepwise ({} B)",
        bulk.heap_bytes(),
        stepwise.heap_bytes()
    );
    assert!(
        bulk.heap_bytes() <= 6_500_000,
        "warm periodic catch-up heap ({} B) exceeded 6.5 MB cap",
        bulk.heap_bytes()
    );
}

#[test]
fn lookup_index_cold_identical_sync_then_single_token_append_and_push_snap_to_pow2_tier() {
    // Codex Round 4 regression: cold `sync_history_with_anchor` on 131,006
    // identical history tokens + 1 identical anchor fills `tokens` (131,007),
    // `states` (131,008), and `edges` (131,007) to exact capacity. The very
    // next 1-token `append(&[tok])` or `push(tok)` MUST snap to the 131,072
    // power-of-two tier (~5.5 MiB, <= stepwise) rather than doubling
    // `131,007 -> 262,014` (~10 MiB retained!).
    let hist = vec![7u32; 131_006];
    let anchor = 7u32;
    let next_tok = 7u32;

    let mut bulk_append = LookupIndex::new();
    bulk_append.sync_history_with_anchor(&hist, anchor);
    assert_eq!(bulk_append.len(), 131_007);
    bulk_append.append(&[next_tok]);

    let mut bulk_push = LookupIndex::new();
    bulk_push.sync_history_with_anchor(&hist, anchor);
    assert_eq!(bulk_push.len(), 131_007);
    bulk_push.push(next_tok);

    let mut stepwise = LookupIndex::new();
    for _ in 0..131_008 {
        stepwise.append(&[7u32]);
    }

    for (label, idx) in [("append(&[tok])", &bulk_append), ("push(tok)", &bulk_push)] {
        assert_eq!(idx.total_len(), stepwise.total_len(), "{label}: total_len");
        assert_eq!(idx.len(), stepwise.len(), "{label}: len");
        assert_eq!(idx.tokens(), stepwise.tokens(), "{label}: tokens");
        assert_eq!(
            idx.match_info(),
            stepwise.match_info(),
            "{label}: match_info"
        );
        assert_eq!(idx.match_info().match_len, LookupIndex::MAX_MATCH);
        assert_eq!(
            idx.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN),
            "{label}: proposals"
        );
        assert_eq!(
            idx.slots_len(),
            262_144,
            "{label}: unexpected slot rehash after 1-token decode step"
        );
        assert!(
            idx.heap_bytes() <= stepwise.heap_bytes(),
            "{label}: heap ({} B) exceeded stepwise heap ({} B)",
            idx.heap_bytes(),
            stepwise.heap_bytes()
        );
        assert!(
            idx.heap_bytes() <= 6_500_000,
            "{label}: heap ({} B) exceeded 6.5 MB cap (doubled instead of snapping to 131,072 tier!)",
            idx.heap_bytes()
        );
    }

    // Continuing up to the 131,071-token edge (states.len() == 131,072) stays
    // in the same 131,072 capacity tier with zero reallocations.
    let tier_heap = bulk_append.heap_bytes();
    for _ in 0..63 {
        bulk_append.append(&[7u32]);
        bulk_push.push(7u32);
        stepwise.append(&[7u32]);
    }
    assert_eq!(bulk_append.len(), 131_071);
    assert_eq!(bulk_append.heap_bytes(), tier_heap);
    assert_eq!(bulk_push.heap_bytes(), tier_heap);
    assert_eq!(bulk_append.heap_bytes(), stepwise.heap_bytes());
    assert_eq!(bulk_push.heap_bytes(), stepwise.heap_bytes());
    assert_eq!(bulk_append.match_info(), stepwise.match_info());
    assert_eq!(bulk_push.match_info(), stepwise.match_info());
}

#[test]
fn lookup_index_cold_periodic_131k_caps_retained_capacity_at_pow2_tier() {
    // Codex Round 5 regression: cold `append` & `sync_history_with_anchor` on
    // 131,000 period-16 tokens produce `states.len() = 131,001` and
    // `edges.len() = 131,015`, both fitting in the 131,072 power-of-two tier.
    // Upfront sizing allocates 163,766 (<= 1.5x live length), so post-bulk
    // compaction MUST cap retained capacity at `len.next_power_of_two()`
    // (131,072) so heap stays <= stepwise (~5.50 MiB, <= 5_800_000 B).
    let n = 131_000usize;
    let periodic: Vec<u32> = (0..n as u32).map(|i| 100 + (i % 16)).collect();

    let mut bulk_append = LookupIndex::new();
    bulk_append.append(&periodic);

    let mut bulk_sync = LookupIndex::new();
    bulk_sync.sync_history_with_anchor(&periodic[..n - 1], periodic[n - 1]);

    let mut stepwise = LookupIndex::new();
    for &tok in &periodic {
        stepwise.append(&[tok]);
    }

    for (label, idx) in [
        ("cold append", &bulk_append),
        ("cold sync_history_with_anchor", &bulk_sync),
    ] {
        assert_eq!(idx.total_len(), stepwise.total_len(), "{label}: total_len");
        assert_eq!(idx.len(), stepwise.len(), "{label}: len");
        assert_eq!(idx.tokens(), stepwise.tokens(), "{label}: tokens");
        assert_eq!(
            idx.match_info(),
            stepwise.match_info(),
            "{label}: match_info"
        );
        assert_eq!(idx.match_info().match_len, LookupIndex::MAX_MATCH);
        assert_eq!(
            idx.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN),
            "{label}: proposals"
        );
        assert_eq!(
            idx.slots_len(),
            262_144,
            "{label}: expected 262,144 hash slots for 131,015 edges"
        );
        assert!(
            idx.heap_bytes() <= stepwise.heap_bytes(),
            "{label}: heap ({} B) exceeded stepwise ({} B)",
            idx.heap_bytes(),
            stepwise.heap_bytes()
        );
        assert!(
            idx.heap_bytes() <= 5_800_000,
            "{label}: heap ({} B) exceeded 5.8 MB tier cap (131,072 states/edges + 262,144 slots)",
            idx.heap_bytes()
        );
    }

    // Follow-up single-token decode step stays within the 131,072 tier with
    // bit-exact parity against stepwise.
    let next_tok = 100 + (n as u32 % 16);
    bulk_append.append(&[next_tok]);
    bulk_sync.push(next_tok);
    stepwise.append(&[next_tok]);
    for (label, idx) in [
        ("post-append step", &bulk_append),
        ("post-sync push", &bulk_sync),
    ] {
        assert_eq!(idx.total_len(), stepwise.total_len(), "{label}");
        assert_eq!(idx.match_info(), stepwise.match_info(), "{label}");
        assert_eq!(
            idx.proposals(MAX_LOOKUP_CHAIN),
            stepwise.proposals(MAX_LOOKUP_CHAIN),
            "{label}"
        );
        assert_eq!(idx.slots_len(), 262_144, "{label}");
        assert!(
            idx.heap_bytes() <= stepwise.heap_bytes(),
            "{label}: heap ({} B) exceeded stepwise ({} B)",
            idx.heap_bytes(),
            stepwise.heap_bytes()
        );
        assert!(idx.heap_bytes() <= 5_800_000, "{label}");
    }

    // Dense 128K (`MAX_WINDOW_TOKENS = 131,072`): upfront dense `est_states = 2N`
    // (`262,144`) stays inside the 262,144 power-of-two tier and `<= stepwise`.
    let dense_128k: Vec<u32> = (0..LookupIndex::MAX_WINDOW_TOKENS as u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 20) & 0x3FF)
        .collect();
    let mut dense_bulk = LookupIndex::new();
    dense_bulk.append(&dense_128k);
    let mut dense_stepwise = LookupIndex::new();
    for &tok in &dense_128k {
        dense_stepwise.append(&[tok]);
    }
    assert_eq!(dense_bulk.match_info(), dense_stepwise.match_info());
    assert_eq!(
        dense_bulk.proposals(MAX_LOOKUP_CHAIN),
        dense_stepwise.proposals(MAX_LOOKUP_CHAIN)
    );
    assert!(
        dense_bulk.heap_bytes() <= dense_stepwise.heap_bytes(),
        "dense 128K cold bulk heap ({} B) exceeded stepwise ({} B)",
        dense_bulk.heap_bytes(),
        dense_stepwise.heap_bytes()
    );
}

#[test]
fn lookup_index_multi_turn_over_128k_incremental_append_without_rebuild() {
    // Turn 1 exceeds `MAX_WINDOW_TOKENS` (131,072), compacting to the trailing
    // 131,072 tokens while preserving `total_len = 140,000`.
    let turn1_len = LookupIndex::MAX_WINDOW_TOKENS + 8_928;
    assert_eq!(turn1_len, 140_000);
    let mut history: Vec<u32> = (0..turn1_len as u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 20) & 0x3FF)
        .collect();
    // Place a distinct repeating motif inside the trailing 128K window.
    let motif = [960_001u32, 960_002, 960_003, 960_004, 960_005, 960_006];
    let motif_pos = turn1_len - 4_096;
    history[motif_pos..motif_pos + motif.len()].copy_from_slice(&motif);

    let mut idx = LookupIndex::new();
    idx.sync_history(&history);
    assert_eq!(idx.total_len(), turn1_len);
    assert_eq!(idx.len(), LookupIndex::MAX_WINDOW_TOKENS);
    assert!(idx.matches_prefix(&history));

    // Turn 2 adds 250 user tokens ending with `motif[..4]` (`len = 131,322 <= 196,608`
    // rebuild threshold): `sync_history` MUST append only the 250 new tokens
    // incrementally without resetting or rebuilding back down to `MAX_WINDOW_TOKENS`.
    history.extend((0..246u32).map(|i| 20_000 + i));
    history.extend_from_slice(&motif[..4]);
    assert!(idx.matches_prefix(&history));
    let len_before = idx.len();
    idx.sync_history(&history);
    assert_eq!(idx.total_len(), turn1_len + 250);
    assert_eq!(
        idx.len(),
        len_before + 250,
        "Turn 2 over 128K must append incrementally without rebuilding to MAX_WINDOW_TOKENS"
    );
    assert_eq!(idx.match_info().match_len, 4);
    assert_eq!(idx.proposals(2), vec![960_005, 960_006]);

    // Turn 3 via `sync_history_with_anchor` appends only the new suffix + anchor.
    let mut turn3_hist = history.clone();
    turn3_hist.extend((0..64u32).map(|i| 30_000 + i));
    turn3_hist.extend_from_slice(&motif[..2]);
    let turn3_anchor = motif[2];
    let len_before_t3 = idx.len();
    idx.sync_history_with_anchor(&turn3_hist, turn3_anchor);
    assert_eq!(idx.total_len(), turn3_hist.len() + 1);
    assert_eq!(idx.len(), len_before_t3 + 67);
    assert_eq!(idx.match_info().match_len, 3);
    // Most recent occurrence of `motif[..3]` is Turn 2's suffix followed by
    // `motif[3]` and Turn 3's `30_000, 30_001` prefix, verifying incremental
    // SAM continuity across both Turn 2 and Turn 3 without rebuilding.
    assert_eq!(idx.proposals(3), vec![960_004, 30_000, 30_001]);
}

#[test]
fn lookup_index_matches_prefix_rejects_head_mid_tail_collisions_and_truncation() {
    let mut idx = LookupIndex::with_max_window(128);
    let base: Vec<u32> = (0..200u32).map(|i| 1_000 + i).collect();

    // Empty index never matches any history.
    assert!(!idx.matches_prefix(&base));
    assert!(!idx.matches_prefix(&[]));

    idx.sync_history(&base);
    // Compacted to trailing 128 tokens (`base[72..200]`).
    assert_eq!(idx.total_len(), 200);
    assert_eq!(idx.len(), 128);
    let win_start = idx.total_len() - idx.len();
    assert_eq!(win_start, 72);
    assert!(idx.matches_prefix(&base));

    // Extending `base` still matches.
    let mut extended = base.clone();
    extended.extend_from_slice(&[5_000, 5_001, 5_002]);
    assert!(idx.matches_prefix(&extended));

    // Shorter history (truncation) must be rejected.
    assert!(!idx.matches_prefix(&base[..199]));

    // 1. Tail collision: same last token (`base[199]`), same head & mid, but
    //    different token inside the trailing 32-token span (`win_start + 128 - 10`).
    let mut bad_tail = extended.clone();
    bad_tail[win_start + 128 - 10] ^= 0xFFFF;
    assert!(
        !idx.matches_prefix(&bad_tail),
        "must reject trailing-32 mismatch even when final token collides"
    );

    // 2. Leading-16 collision inside the cached window: same first token (`base[win_start]`)
    //    and same final 32 tokens, but differs at `win_start + 7`.
    let mut bad_head = extended.clone();
    bad_head[win_start + 7] ^= 0xFFFF;
    assert!(
        !idx.matches_prefix(&bad_head),
        "must reject leading-16 mismatch inside cached window"
    );

    // 3. Midpoint-16 collision: same leading 16 and same trailing 32, differs at midpoint.
    let mid_idx = win_start + (128 - 16) / 2 + 4;
    let mut bad_mid = extended.clone();
    bad_mid[mid_idx] ^= 0xFFFF;
    assert!(
        !idx.matches_prefix(&bad_mid),
        "must reject midpoint-16 mismatch even when head and tail match"
    );

    // 4. Interior single-token diff: head 16, midpoint 16, and tail 32 are all
    //    identical, but a single token at offset 40 inside the cached window differs.
    let interior_idx = win_start + 40;
    let mut bad_interior = extended.clone();
    bad_interior[interior_idx] ^= 0xFFFF;
    assert!(
        !idx.matches_prefix(&bad_interior),
        "exact full-window verification must reject interior single-token diff at offset 40"
    );

    // `sync_history` must reset and rebuild on a midpoint-colliding conversation
    // instead of keeping stale Turn-1 states.
    let mut collided = extended.clone();
    collided[mid_idx] = 888_888;
    collided[mid_idx + 1] = 888_889;
    collided[mid_idx + 2] = 888_890;
    collided[mid_idx + 3] = 888_891;
    let tail_len = collided.len();
    collided[tail_len - 3..tail_len].copy_from_slice(&[888_888, 888_889, 888_890]);
    idx.sync_history(&collided);
    assert_eq!(idx.total_len(), collided.len());
    assert_eq!(idx.proposals(1), vec![888_891]);

    // `sync_history_with_anchor` must also reject same-length, same-anchor
    // conversations that collide on window start, last history token, AND
    // anchor, differing only at midpoint.
    let anchor = *collided.last().unwrap();
    let other_win_start = collided.len() - idx.len();
    let other_mid = other_win_start + (idx.len() - 1 - 16) / 2 + 6;
    let mut exact_collide = collided[..collided.len() - 1].to_vec();
    // Overwrite the old motif at `mid_idx` (`888_891`) and place a new
    // continuation (`777_780`) inside the midpoint window while keeping the
    // exact same window start, final history tokens, and `anchor` (`888_890`).
    exact_collide[mid_idx..mid_idx + 4].copy_from_slice(&[666_001, 666_002, 666_003, 666_004]);
    exact_collide[other_mid..other_mid + 4].copy_from_slice(&[888_888, 888_889, 888_890, 777_780]);
    assert_eq!(exact_collide[other_win_start], collided[other_win_start]);
    assert_eq!(exact_collide.last(), collided[..collided.len() - 1].last());
    assert!(!idx.matches_with_anchor(&exact_collide, anchor));
    idx.sync_history_with_anchor(&exact_collide, anchor);
    assert_eq!(idx.total_len(), collided.len());
    assert_eq!(idx.proposals(1), vec![777_780]);
}

// --- LookupAcceptance & VerifyBudget tests ---

#[test]
fn lookup_acceptance_buckets_and_online_observe() {
    assert_eq!(LookupAcceptance::length_bucket(3), 0);
    assert_eq!(LookupAcceptance::length_bucket(4), 1);
    assert_eq!(LookupAcceptance::length_bucket(7), 1);
    assert_eq!(LookupAcceptance::length_bucket(8), 2);
    assert_eq!(LookupAcceptance::length_bucket(15), 2);
    assert_eq!(LookupAcceptance::length_bucket(16), 3);
    assert_eq!(LookupAcceptance::length_bucket(31), 3);
    assert_eq!(LookupAcceptance::length_bucket(32), 4);
    assert_eq!(LookupAcceptance::length_bucket(63), 4);
    assert_eq!(LookupAcceptance::length_bucket(64), 5);

    assert_eq!(LookupAcceptance::depth_bucket(0), 0);
    assert_eq!(LookupAcceptance::depth_bucket(1), 1);
    assert_eq!(LookupAcceptance::depth_bucket(2), 2);
    assert_eq!(LookupAcceptance::depth_bucket(3), 2);
    assert_eq!(LookupAcceptance::depth_bucket(4), 3);
    assert_eq!(LookupAcceptance::depth_bucket(7), 3);
    assert_eq!(LookupAcceptance::depth_bucket(8), 4);
    assert_eq!(LookupAcceptance::depth_bucket(15), 4);
    assert_eq!(LookupAcceptance::depth_bucket(16), 5);

    let mut acc = LookupAcceptance::new();
    let before = acc.rate(false, 8, 0, LookupAgreement::Absent);
    assert!((before - 0.163).abs() < 1e-4);
    // Observe 10 consecutive accepts at (len=8, depth=0, Absent) -> rate rises.
    for _ in 0..10 {
        acc.observe(false, 8, &[LookupAgreement::Absent], 1);
    }
    let after = acc.rate(false, 8, 0, LookupAgreement::Absent);
    assert!(
        after > before + 0.3,
        "expected rate rise: {before} -> {after}"
    );
    // Sampled lane stayed untouched at prior.
    assert!((acc.rate(true, 8, 0, LookupAgreement::Absent) - 0.163).abs() < 1e-4);
}

#[test]
fn verify_budget_prior_and_refit() {
    let mut budget = VerifyBudget::new();
    let p_hi = budget.acceptance(false).estimate(0.95, 0);
    let p_lo = budget.acceptance(false).estimate(0.10, 0);
    assert!(p_hi > 0.8 && p_lo < 0.2);

    // Observing all-accepted labels shifts intercept upward on refit.
    let label = BudgetLabel {
        position: 2,
        feature: 0.0,
        accepted: true,
        cap: 1.0,
    };
    let before = budget.acceptance(false).intercepts[2];
    for _ in 0..VerifyBudget::REFIT_CYCLES {
        budget.observe(false, &[label]);
    }
    let after = budget.acceptance(false).intercepts[2];
    assert!(
        after > before,
        "intercept should move up: {before} -> {after}"
    );
}

// --- VerifyTree & build_verify_tree tests ---

#[test]
fn chain_tree_invariants_and_conv_taps() {
    let tokens: Vec<u32> = (100..108).collect();
    let tree = VerifyTree::from_chain(&tokens).unwrap();
    assert_tree_invariants(&tree);
    assert!(tree.is_chain());
    assert_eq!(tree.conv_taps[0], [-3, -2, -1, 0]);
    assert_eq!(tree.conv_taps[1], [-2, -1, 0, 1]);
    assert_eq!(tree.conv_taps[2], [-1, 0, 1, 2]);
    assert_eq!(tree.conv_taps[3], [0, 1, 2, 3]);
    assert_eq!(tree.conv_taps[7], [4, 5, 6, 7]);
    assert_eq!(tree.ancestors_mask[0], 0b0000_0001);
    assert_eq!(tree.ancestors_mask[3], 0b0000_1111);
    assert_eq!(tree.ancestors_mask[7], 0b1111_1111);
}

#[test]
fn build_tree_pure_draft_branching_and_contiguous_top_path() {
    let slots = DRAFT_SLOTS;
    let top_k = 4;
    let mut candidates = Vec::with_capacity(slots * top_k);
    let mut slot_probs = Vec::with_capacity(slots * top_k);
    for s in 0..slots {
        let base = (s as u32 + 1) * 100;
        // Put highest-prob token at index 2 (not 0) to test sorting/DFS ordering.
        candidates.extend_from_slice(&[base, base + 1, base + 2, base + 3]);
        slot_probs.extend_from_slice(&[0.25, 0.15, 0.55, 0.05]);
    }
    let lattice = DraftLattice::from_slot_probs(&candidates, &slot_probs, slots, top_k);
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();

    let tree = build_verify_tree(
        999,
        &lattice,
        &[],
        0,
        MAX_TREE_NODES,
        None,
        false,
        &budget,
        &lookup_acc,
    );
    assert_tree_invariants(&tree);
    assert_eq!(tree.len(), MAX_TREE_NODES);
    assert!(
        !tree.is_chain(),
        "branching draft tree should not be a 1D chain"
    );
    assert_eq!(tree.tokens[0], 999);

    // Highest-probability path from root must be a contiguous prefix [0, 1, 2, ...].
    assert_eq!(tree.tokens[1], 102);
    assert_eq!(tree.parent[1], 0);
    assert_eq!(tree.tokens[2], 202);
    assert_eq!(tree.parent[2], 1);

    // Verify branching node conv_taps: find a second child of root 0.
    let second_root_child = (2..tree.len())
        .find(|&i| tree.parent[i] == 0)
        .expect("root should branch with 0.55 vs 0.25 split");
    assert_eq!(tree.depth[second_root_child], 1);
    assert_eq!(
        tree.ancestors_mask[second_root_child],
        1u32 | (1u32 << second_root_child)
    );
    assert_eq!(
        tree.conv_taps[second_root_child],
        [-2, -1, 0, second_root_child as i32]
    );
}

#[test]
fn build_tree_pure_lookup_chain_depth_15() {
    let lookup: Vec<u32> = (1..=20).map(|x| x * 10).collect();
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();

    let tree = build_verify_tree(
        5,
        &DraftLattice::empty(),
        &lookup,
        16,
        MAX_TREE_NODES,
        None,
        false,
        &budget,
        &lookup_acc,
    );
    assert_tree_invariants(&tree);
    assert_eq!(tree.len(), MAX_TREE_NODES);
    assert!(tree.is_chain());
    assert_eq!(tree.depth[15], 15);
    assert_eq!(tree.tokens[0], 5);
    assert_eq!(&tree.tokens[1..], &lookup[..MAX_LOOKUP_CHAIN]);
    assert!(tree.on_chain.iter().all(|&c| c));
}

#[test]
fn build_tree_merges_and_deduplicates_draft_and_lookup() {
    let slots = DRAFT_SLOTS;
    let top_k = 4;
    let mut candidates = Vec::with_capacity(slots * top_k);
    let mut slot_probs = Vec::with_capacity(slots * top_k);
    for s in 0..slots {
        let base = (s as u32 + 1) * 10;
        candidates.extend_from_slice(&[base, base + 1, base + 2, base + 3]);
        slot_probs.extend_from_slice(&[0.60, 0.25, 0.10, 0.05]);
    }
    let lattice = DraftLattice::from_slot_probs(&candidates, &slot_probs, slots, top_k);
    // Lookup agrees with draft top-1 at depths 0..3 ([10, 20, 30]), then continues deeper.
    let lookup = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();

    let tree = build_verify_tree(
        1,
        &lattice,
        &lookup,
        32,
        MAX_TREE_NODES,
        None,
        false,
        &budget,
        &lookup_acc,
    );
    assert_tree_invariants(&tree);
    assert_eq!(tree.len(), MAX_TREE_NODES);

    // Node 1 is token 10 under root 0, present exactly once and joined by draft (`q >= 0`).
    let root_children_10: Vec<usize> = (1..tree.len())
        .filter(|&i| tree.parent[i] == 0 && tree.tokens[i] == 10)
        .collect();
    assert_eq!(root_children_10.len(), 1);
    let n1 = root_children_10[0];
    assert!(tree.on_chain[n1]);
    assert!(
        tree.draft_probs[n1] > 0.0,
        "merged lookup+draft node should carry draft probability for calibration"
    );
    // Lookup extends past draft depth 7 (depth 8+ present when match_len=32).
    assert!(tree.depth.iter().copied().max().unwrap() > DRAFT_SLOTS as i32);
}

#[test]
fn build_tree_respects_max_nodes_caps() {
    let slots = DRAFT_SLOTS;
    let top_k = 4;
    let candidates: Vec<u32> = (0..(slots * top_k) as u32).map(|x| x + 100).collect();
    let slot_probs: Vec<f32> = (0..slots).flat_map(|_| [0.55, 0.25, 0.15, 0.05]).collect();
    let lattice = DraftLattice::from_slot_probs(&candidates, &slot_probs, slots, top_k);
    let lookup: Vec<u32> = (1000..1015).collect();
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();

    for cap in [1usize, 4, 8, 16] {
        let tree = build_verify_tree(
            7,
            &lattice,
            &lookup,
            16,
            cap,
            None,
            false,
            &budget,
            &lookup_acc,
        );
        assert_tree_invariants(&tree);
        assert_eq!(tree.len(), cap);
    }
}

// --- greedy_walk tests ---

#[test]
fn greedy_walk_full_chain_partial_and_root_reject() {
    let tree = VerifyTree::from_chain(&[10, 20, 30, 40]).unwrap();

    // Full chain accept + bonus token 50.
    let full = tree.greedy_walk(&[20, 30, 40, 50]);
    assert_eq!(full.accepted_nodes, vec![0, 1, 2, 3]);
    assert_eq!(full.emitted_tokens, vec![20, 30, 40, 50]);
    assert_eq!(full.next_anchor, 50);
    assert!(full.is_contiguous_prefix);

    // Partial accept (accepts 20, rejects 30 -> emits 99).
    let partial = tree.greedy_walk(&[20, 99, 40, 50]);
    assert_eq!(partial.accepted_nodes, vec![0, 1]);
    assert_eq!(partial.emitted_tokens, vec![20, 99]);
    assert_eq!(partial.next_anchor, 99);
    assert!(partial.is_contiguous_prefix);

    // Immediate rejection at root -> 1 token emitted, only root kept.
    let reject = tree.greedy_walk(&[77, 30, 40, 50]);
    assert_eq!(reject.accepted_nodes, vec![0]);
    assert_eq!(reject.emitted_tokens, vec![77]);
    assert_eq!(reject.next_anchor, 77);
    assert!(reject.is_contiguous_prefix);
}

#[test]
fn greedy_walk_branch_switch_is_non_contiguous() {
    // Construct a branching DFS-preorder tree:
    //   0 (tok 10)
    //   ├── 1 (tok 20) -> 2 (tok 21)
    //   └── 3 (tok 30) -> 4 (tok 31)
    let parent = vec![-1, 0, 1, 0, 3];
    let depth = vec![0, 1, 2, 1, 2];
    let ancestors_mask = vec![0b00001, 0b00011, 0b00111, 0b01001, 0b11001];
    let conv_taps = compute_conv_taps(&parent);
    let tree = VerifyTree {
        tokens: vec![10, 20, 21, 30, 31],
        parent,
        depth,
        ancestors_mask,
        conv_taps,
        draft_probs: vec![1.0, 0.6, 0.5, 0.3, 0.4],
        estimates: vec![1.0, 0.6, 0.3, 0.3, 0.12],
        caps: vec![1.0; 5],
        on_chain: vec![true, false, false, false, false],
    };
    assert_tree_invariants(&tree);
    assert!(!tree.is_chain());
    assert_eq!(tree.conv_taps[3], [-2, -1, 0, 3]);
    assert_eq!(tree.conv_taps[4], [-1, 0, 3, 4]);

    // Target chooses second branch: 0 -> 3 (tok 30) -> 4 (tok 31) -> bonus 99.
    let walk = tree.greedy_walk(&[30, 999, 999, 31, 99]);
    assert_eq!(walk.accepted_nodes, vec![0, 3, 4]);
    assert_eq!(walk.emitted_tokens, vec![30, 31, 99]);
    assert_eq!(walk.next_anchor, 99);
    assert!(!walk.is_contiguous_prefix);

    // Verify calibration label extraction along the branch walk:
    // Under root (at=0, emitted=30): node 1 (20) rejected, node 3 (30) accepted.
    // Under node 3 (at=1, emitted=31): node 4 (31) accepted.
    // Node 2 (under rejected node 1) is off-path and produces no label.
    let labels = tree.budget_labels(&walk.emitted_tokens);
    assert_eq!(labels.len(), 3);
    assert_eq!((labels[0].position, labels[0].accepted), (0, false));
    assert_eq!((labels[1].position, labels[1].accepted), (0, true));
    assert_eq!((labels[2].position, labels[2].accepted), (1, true));
}

#[test]
fn draft_lattice_from_selector_scores_matches_markov_transitions() {
    // 2 slots, top_k = 2.
    // Slot 0 candidates: [10, 20]. After anchor (pred=0): cand 1 (20) wins strongly.
    // Slot 1 candidates: [30, 40]. After pred=0 (10): cand 0 (30) wins;
    //                              after pred=1 (20): cand 1 (40) wins.
    let candidates = vec![10, 20, 30, 40];
    let scores = vec![
        // pos 0, pred 0: [10 -> 0.0, 20 -> 4.0]
        0.0, 4.0, // pos 0, pred 1 (unused)
        0.0, 0.0, // pos 1, pred 0 (after 10): [30 -> 5.0, 40 -> 0.0]
        5.0, 0.0, // pos 1, pred 1 (after 20): [30 -> 0.0, 40 -> 5.0]
        0.0, 5.0,
    ];
    let lattice = DraftLattice::from_selector_scores(&candidates, &scores, 2, 2);
    assert_eq!(lattice.lookup_agreement(20, 0), LookupAgreement::Top);
    assert_eq!(lattice.lookup_agreement(10, 0), LookupAgreement::Candidate);
    assert_eq!(lattice.lookup_agreement(99, 0), LookupAgreement::Absent);
    assert_eq!(lattice.lookup_agreement(40, 1), LookupAgreement::Top);
    assert_eq!(lattice.lookup_agreement(40, 2), LookupAgreement::Unknown);

    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();
    let tree = build_verify_tree(1, &lattice, &[], 0, 8, None, false, &budget, &lookup_acc);
    assert_tree_invariants(&tree);
    // Contiguous top path must follow 1 -> 20 -> 40!
    assert_eq!(tree.tokens[0], 1);
    assert_eq!(tree.tokens[1], 20);
    assert_eq!(tree.parent[1], 0);
    assert_eq!(tree.tokens[2], 40);
    assert_eq!(tree.parent[2], 1);
}

#[test]
fn to_device_views_matches_wave_b_cuda_contract() {
    use mlx_core::array::DType;

    let parent = vec![-1, 0, 1, 0, 3];
    let depth = vec![0, 1, 2, 1, 2];
    let ancestors_mask = vec![0b00001u32, 0b00011, 0b00111, 0b01001, 0b11001];
    let conv_taps = compute_conv_taps(&parent);
    let tree = VerifyTree {
        tokens: vec![10, 20, 21, 30, 31],
        parent: parent.clone(),
        depth: depth.clone(),
        ancestors_mask: ancestors_mask.clone(),
        conv_taps: conv_taps.clone(),
        draft_probs: vec![1.0; 5],
        estimates: vec![1.0; 5],
        caps: vec![1.0; 5],
        on_chain: vec![false; 5],
    };

    let views = tree.to_device_views().unwrap();
    assert_eq!(views.tree_len, 5);
    assert_eq!(views.depths_i32.dtype().unwrap(), DType::Int32);
    assert_eq!(views.depths_i32.shape().unwrap().as_ref(), &[5]);
    assert_eq!(
        views.depths_i32.to_int32().unwrap().as_ref(),
        depth.as_slice()
    );

    assert_eq!(views.mask_u32.dtype().unwrap(), DType::Uint32);
    assert_eq!(views.mask_u32.shape().unwrap().as_ref(), &[5]);
    assert_eq!(
        views.mask_u32.to_uint32().unwrap().as_ref(),
        ancestors_mask.as_slice()
    );

    assert_eq!(views.parent_i32.dtype().unwrap(), DType::Int32);
    assert_eq!(views.parent_i32.shape().unwrap().as_ref(), &[5]);
    assert_eq!(
        views.parent_i32.to_int32().unwrap().as_ref(),
        parent.as_slice()
    );

    assert_eq!(views.conv_taps_i32.dtype().unwrap(), DType::Int32);
    assert_eq!(views.conv_taps_i32.shape().unwrap().as_ref(), &[5, 4]);
    let expected_flat: Vec<i32> = conv_taps.iter().flatten().copied().collect();
    assert_eq!(
        views.conv_taps_i32.to_int32().unwrap().as_ref(),
        expected_flat.as_slice()
    );
}

#[test]
fn lookup_outcome_and_max_depth_cap() {
    let lookup = vec![10, 20, 30, 40, 50];
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();

    // Cap depth at 2 even with max_nodes = 16 -> chain stops at depth 2 (3 nodes).
    let tree = build_verify_tree(
        1,
        &DraftLattice::empty(),
        &lookup,
        12,
        MAX_TREE_NODES,
        Some(2),
        false,
        &budget,
        &lookup_acc,
    );
    assert_tree_invariants(&tree);
    assert_eq!(tree.len(), 3);
    assert_eq!(tree.tokens, vec![1, 10, 20]);

    // Target accepts 10, rejects 20 (emits 99) -> 2 verified, 1 accepted.
    let outcome = tree.lookup_outcome(&lookup, &[10, 99], &DraftLattice::empty());
    assert_eq!(
        outcome.verified,
        vec![LookupAgreement::Unknown, LookupAgreement::Unknown]
    );
    assert_eq!(outcome.accepted, 1);
}

// --- GPU `select_tree_cuda` vs CPU `build_verify_tree` parity tests ---

fn assert_gpu_matches_cpu_tree(
    candidates: &[u32],
    scores: &[f32],
    slots: usize,
    anchor: u32,
    lookup_proposals: &[u32],
    lookup_match_len: usize,
    max_nodes: usize,
    max_depth: usize,
    budget: &VerifyBudget,
    lookup_acc: &LookupAcceptance,
) {
    if mlx_core::accelerator::active_backend() != mlx_core::accelerator::ActiveBackend::CudaGpu {
        return;
    }
    let lattice = DraftLattice::from_selector_scores(candidates, scores, slots, DRAFT_CANDIDATES);
    let cpu_tree = build_verify_tree(
        anchor,
        &lattice,
        lookup_proposals,
        lookup_match_len,
        max_nodes,
        Some(max_depth),
        false,
        budget,
        lookup_acc,
    );
    assert_tree_invariants(&cpu_tree);

    let cand_i32: Vec<i32> = candidates.iter().map(|&x| x as i32).collect();
    let cand_arr =
        MxArray::from_int32(&cand_i32, &[1, slots as i64, DRAFT_CANDIDATES as i64]).unwrap();
    let scores_arr = MxArray::from_float32(
        scores,
        &[
            slots as i64,
            DRAFT_CANDIDATES as i64,
            DRAFT_CANDIDATES as i64,
        ],
    )
    .unwrap();

    let lookup_len = if lookup_match_len >= LookupIndex::MIN_MATCH {
        lookup_proposals.len().min(MAX_LOOKUP_CHAIN)
    } else {
        0
    };
    let mut ltok = [0i32; 16];
    for (d, &tok) in lookup_proposals.iter().take(lookup_len).enumerate() {
        ltok[d] = tok as i32;
    }
    let ltok_arr = MxArray::from_int32(&ltok, &[16]).unwrap();

    let mut lrates = [0.0f32; 16 * 4];
    if lookup_len > 0 {
        let agreements = [
            LookupAgreement::Top,
            LookupAgreement::Candidate,
            LookupAgreement::Absent,
            LookupAgreement::Unknown,
        ];
        for d in 0..lookup_len {
            for (a_idx, &ag) in agreements.iter().enumerate() {
                lrates[d * 4 + a_idx] = lookup_acc.rate(false, lookup_match_len, d, ag);
            }
        }
    }
    let lrates_arr = MxArray::from_float32(&lrates, &[16, 4]).unwrap();

    let acc = budget.acceptance(false);
    let mut intercepts = [0.0f32; 8];
    intercepts[..DRAFT_SLOTS].copy_from_slice(&acc.intercepts);
    let intercepts_arr = MxArray::from_float32(&intercepts, &[8]).unwrap();

    let gpu = mlx_core::kernels::dflash2::select_tree_cuda(
        &cand_arr,
        &scores_arr,
        &ltok_arr,
        &lrates_arr,
        &intercepts_arr,
        anchor,
        lookup_len as i32,
        max_nodes as i32,
        max_depth as i32,
        acc.slope,
    )
    .unwrap()
    .expect("select_tree_cuda must run on CUDA backend");

    MxArray::eval_arrays(&[
        &gpu.tree_tokens,
        &gpu.parent,
        &gpu.depths,
        &gpu.ancestors_mask,
        &gpu.conv_taps,
        &gpu.node_meta,
    ])
    .unwrap();

    let t = max_nodes;
    assert_eq!(gpu.tree_tokens.shape().unwrap().as_ref(), &[1, t as i64]);
    assert_eq!(gpu.parent.shape().unwrap().as_ref(), &[t as i64]);
    assert_eq!(gpu.depths.shape().unwrap().as_ref(), &[t as i64]);
    assert_eq!(gpu.ancestors_mask.shape().unwrap().as_ref(), &[t as i64]);
    assert_eq!(gpu.conv_taps.shape().unwrap().as_ref(), &[t as i64, 4]);
    assert_eq!(gpu.node_meta.shape().unwrap().as_ref(), &[t as i64, 4]);

    let g_tokens = gpu.tree_tokens.to_uint32().unwrap();
    let g_parent = gpu.parent.to_int32().unwrap();
    let g_depths = gpu.depths.to_int32().unwrap();
    let g_mask = gpu.ancestors_mask.to_uint32().unwrap();
    let g_taps = gpu.conv_taps.to_int32().unwrap();
    let g_meta = gpu.node_meta.to_float32().unwrap();

    let flags0 = g_meta[3] as u32;
    let actual_count = ((flags0 >> 4) & 0x1F) as usize;
    let gpu_is_chain = (flags0 & 0x200) != 0;
    assert_eq!(
        actual_count,
        cpu_tree.len(),
        "GPU actual_count ({actual_count}) != CPU tree.len() ({})",
        cpu_tree.len()
    );
    assert_eq!(gpu_is_chain, cpu_tree.is_chain());

    assert_eq!(&g_tokens[..actual_count], cpu_tree.tokens.as_slice());
    assert_eq!(&g_parent[..actual_count], cpu_tree.parent.as_slice());
    assert_eq!(&g_depths[..actual_count], cpu_tree.depth.as_slice());
    assert_eq!(&g_mask[..actual_count], cpu_tree.ancestors_mask.as_slice());

    for i in 0..actual_count {
        let taps = &g_taps[i * 4..(i + 1) * 4];
        assert_eq!(taps, cpu_tree.conv_taps[i].as_slice(), "conv_taps[{i}]");

        let q = g_meta[i * 4];
        let est = g_meta[i * 4 + 1];
        let cap = g_meta[i * 4 + 2];
        let flags = g_meta[i * 4 + 3] as u32;
        assert!(
            (q - cpu_tree.draft_probs[i]).abs() < 1e-5,
            "draft_prob[{i}]: gpu={q} cpu={}",
            cpu_tree.draft_probs[i]
        );
        assert!(
            (est - cpu_tree.estimates[i]).abs() < 1e-5,
            "estimate[{i}]: gpu={est} cpu={}",
            cpu_tree.estimates[i]
        );
        assert!(
            (cap - cpu_tree.caps[i]).abs() < 1e-5,
            "cap[{i}]: gpu={cap} cpu={}",
            cpu_tree.caps[i]
        );
        assert_eq!((flags & 1) != 0, cpu_tree.on_chain[i], "on_chain[{i}]");
        assert_ne!(flags & 8, 0, "is_valid[{i}] must be set");
        let expected_ag = if i == 0 {
            LookupAgreement::Unknown as u32
        } else {
            lattice.lookup_agreement(cpu_tree.tokens[i], (cpu_tree.depth[i] - 1) as usize) as u32
        };
        assert_eq!((flags >> 1) & 3, expected_ag, "agreement[{i}]");
    }

    // Verify padded trailing slots (if actual_count < max_nodes) satisfy Wave B invariants.
    for i in actual_count..t {
        assert_eq!(g_tokens[i], anchor);
        assert_eq!(g_parent[i], 0);
        assert_eq!(g_depths[i], 1);
        assert_eq!(g_mask[i], 1u32 | (1u32 << i));
        assert_eq!(&g_taps[i * 4..(i + 1) * 4], &[-2, -1, 0, i as i32]);
        let flags = g_meta[i * 4 + 3] as u32;
        assert_eq!(flags & 1, 0, "padded slot on_chain must be 0");
        assert_eq!(flags & 8, 0, "padded slot is_valid must be 0");
    }
}

fn make_markov_fixture(slots: usize) -> (Vec<u32>, Vec<f32>) {
    let k = DRAFT_CANDIDATES;
    let mut candidates = Vec::with_capacity(slots * k);
    for pos in 0..slots {
        for j in 0..k {
            // Ascending unary order: j = 15 is unary top-1, distinct tokens per slot.
            candidates.push(((pos as u32 + 1) * 1000) + j as u32);
        }
    }
    let mut scores = vec![-2.0f32; slots * k * k];
    for pos in 0..slots {
        let num_pred = if pos == 0 { 1 } else { k };
        for pred in 0..num_pred {
            let row = (pos * k + pred) * k;
            // Pick 4 strong candidates conditioned on predecessor so branching is non-trivial.
            let c0 = (15 - (pred % 5)) % k;
            let c1 = (c0 + 13) % k;
            let c2 = (c0 + 9) % k;
            let c3 = (c0 + 5) % k;
            for j in 0..k {
                scores[row + j] = -3.0 + (j as f32) * 0.05;
            }
            scores[row + c0] = 2.4 - (pos as f32) * 0.08;
            scores[row + c1] = 1.6 - (pos as f32) * 0.05;
            scores[row + c2] = 0.7;
            scores[row + c3] = 0.1;
        }
    }
    (candidates, scores)
}

#[test]
fn select_tree_cuda_parity_pure_draft_branching() {
    let (candidates, scores) = make_markov_fixture(DRAFT_SLOTS);
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();
    assert_gpu_matches_cpu_tree(
        &candidates,
        &scores,
        DRAFT_SLOTS,
        42,
        &[],
        0,
        16,
        15,
        &budget,
        &lookup_acc,
    );
}

#[test]
fn select_tree_cuda_parity_draft_plus_lookup_merge_dedup() {
    let (candidates, scores) = make_markov_fixture(DRAFT_SLOTS);
    let lattice =
        DraftLattice::from_selector_scores(&candidates, &scores, DRAFT_SLOTS, DRAFT_CANDIDATES);
    // Lookup agrees with draft top-1 at depths 0..2, hits a non-top candidate at depth 2,
    // is absent at depth 3, then extends past depth 7.
    let lookup = vec![
        lattice.token(0, lattice.top_candidate[0]),
        lattice.token(1, lattice.top_candidate[1]),
        lattice.token(2, (lattice.top_candidate[2] + 13) % DRAFT_CANDIDATES),
        999_001,
        lattice.token(4, lattice.top_candidate[4]),
        999_002,
        999_003,
        999_004,
    ];
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();
    assert_gpu_matches_cpu_tree(
        &candidates,
        &scores,
        DRAFT_SLOTS,
        77,
        &lookup,
        16,
        16,
        15,
        &budget,
        &lookup_acc,
    );
}

#[test]
fn select_tree_cuda_parity_long_lookup_chain_depth_15() {
    let (candidates, scores) = make_markov_fixture(DRAFT_SLOTS);
    let lattice =
        DraftLattice::from_selector_scores(&candidates, &scores, DRAFT_SLOTS, DRAFT_CANDIDATES);
    let mut lookup = Vec::with_capacity(15);
    for d in 0..15 {
        if d < DRAFT_SLOTS {
            lookup.push(lattice.token(d, lattice.top_candidate[d]));
        } else {
            lookup.push(50_000 + d as u32);
        }
    }
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();
    // High-confidence match_len = 64 extends the lookup chain all the way to depth 15.
    assert_gpu_matches_cpu_tree(
        &candidates,
        &scores,
        DRAFT_SLOTS,
        101,
        &lookup,
        64,
        16,
        15,
        &budget,
        &lookup_acc,
    );

    // Also test pure-lookup chain when draft scores are all -inf (no valid draft transitions).
    let neg_inf_scores = vec![f32::NEG_INFINITY; DRAFT_SLOTS * DRAFT_CANDIDATES * DRAFT_CANDIDATES];
    assert_gpu_matches_cpu_tree(
        &candidates,
        &neg_inf_scores,
        DRAFT_SLOTS,
        101,
        &lookup,
        32,
        16,
        15,
        &budget,
        &lookup_acc,
    );
}

#[test]
fn select_tree_cuda_parity_small_max_depth_and_padding() {
    let (candidates, scores) = make_markov_fixture(DRAFT_SLOTS);
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();

    // max_depth = 1, max_nodes = 8 -> only 1 + 4 = 5 real nodes, 3 padded tail slots!
    assert_gpu_matches_cpu_tree(
        &candidates,
        &scores,
        DRAFT_SLOTS,
        33,
        &[],
        0,
        8,
        1,
        &budget,
        &lookup_acc,
    );

    // max_depth = 2, max_nodes = 8 -> full 8 nodes.
    assert_gpu_matches_cpu_tree(
        &candidates,
        &scores,
        DRAFT_SLOTS,
        33,
        &[],
        0,
        8,
        2,
        &budget,
        &lookup_acc,
    );

    // max_depth = 1 with lookup (absent token -> 1 + 4 draft + 1 lookup = 6 real nodes, 2 padded).
    assert_gpu_matches_cpu_tree(
        &candidates,
        &scores,
        DRAFT_SLOTS,
        33,
        &[888_888, 888_889],
        8,
        8,
        1,
        &budget,
        &lookup_acc,
    );
}

#[test]
fn select_tree_cuda_flat_lookup_rates_shape() {
    if mlx_core::accelerator::active_backend() != mlx_core::accelerator::ActiveBackend::CudaGpu {
        return;
    }
    let (candidates, scores) = make_markov_fixture(DRAFT_SLOTS);
    let cand_i32: Vec<i32> = candidates.iter().map(|&x| x as i32).collect();
    let cand_arr =
        MxArray::from_int32(&cand_i32, &[1, DRAFT_SLOTS as i64, DRAFT_CANDIDATES as i64]).unwrap();
    let scores_arr = MxArray::from_float32(
        &scores,
        &[
            DRAFT_SLOTS as i64,
            DRAFT_CANDIDATES as i64,
            DRAFT_CANDIDATES as i64,
        ],
    )
    .unwrap();
    let mut ltok = [0i32; 16];
    for (i, slot) in ltok.iter_mut().enumerate().take(10) {
        *slot = 70_000 + i as i32;
    }
    let ltok_arr = MxArray::from_int32(&ltok, &[16]).unwrap();
    let flat_rates = [0.98f32; 16];
    let lrates_arr = MxArray::from_float32(&flat_rates, &[16]).unwrap();
    let acc = BudgetAcceptance::PRIOR;
    let mut intercepts = [0.0f32; 8];
    intercepts[..DRAFT_SLOTS].copy_from_slice(&acc.intercepts);
    let intercepts_arr = MxArray::from_float32(&intercepts, &[8]).unwrap();

    let gpu = mlx_core::kernels::dflash2::select_tree_cuda(
        &cand_arr,
        &scores_arr,
        &ltok_arr,
        &lrates_arr,
        &intercepts_arr,
        55,
        10,
        16,
        15,
        acc.slope,
    )
    .unwrap()
    .expect("select_tree_cuda flat [16] rates should run on CUDA");
    MxArray::eval_arrays(&[&gpu.tree_tokens, &gpu.parent, &gpu.depths, &gpu.node_meta]).unwrap();
    let tokens = gpu.tree_tokens.to_uint32().unwrap();
    let depths = gpu.depths.to_int32().unwrap();
    assert_eq!(tokens[0], 55);
    assert!(
        depths.iter().copied().max().unwrap() >= 8,
        "high flat lookup rates should extend chain past draft depth 7"
    );
}

#[test]
fn from_gpu_readback_and_lookup_outcome_match_cpu() {
    if mlx_core::accelerator::active_backend() != mlx_core::accelerator::ActiveBackend::CudaGpu {
        return;
    }
    let (candidates, scores) = make_markov_fixture(DRAFT_SLOTS);
    let lattice =
        DraftLattice::from_selector_scores(&candidates, &scores, DRAFT_SLOTS, DRAFT_CANDIDATES);
    let lookup = vec![
        lattice.token(0, lattice.top_candidate[0]),
        lattice.token(1, (lattice.top_candidate[1] + 1) % DRAFT_CANDIDATES),
        999_001,
        999_002,
        999_003,
        999_004,
        999_005,
        999_006,
        999_007,
    ];
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();
    let cpu = build_verify_tree(
        42,
        &lattice,
        &lookup,
        16,
        16,
        Some(15),
        false,
        &budget,
        &lookup_acc,
    );

    let cand_i32: Vec<i32> = candidates.iter().map(|&x| x as i32).collect();
    let cand_arr =
        MxArray::from_int32(&cand_i32, &[1, DRAFT_SLOTS as i64, DRAFT_CANDIDATES as i64]).unwrap();
    let scores_arr = MxArray::from_float32(
        &scores,
        &[
            DRAFT_SLOTS as i64,
            DRAFT_CANDIDATES as i64,
            DRAFT_CANDIDATES as i64,
        ],
    )
    .unwrap();
    let mut ltok = [0i32; 16];
    for (i, &t) in lookup.iter().enumerate() {
        ltok[i] = t as i32;
    }
    let mut lrates = [0.0f32; 16 * 4];
    for d in 0..lookup.len() {
        for ag in [
            LookupAgreement::Top,
            LookupAgreement::Candidate,
            LookupAgreement::Absent,
            LookupAgreement::Unknown,
        ] {
            lrates[d * 4 + ag as usize] = lookup_acc.rate(false, 16, d, ag);
        }
    }
    let acc = budget.acceptance(false);
    let mut bi = [0.0f32; 8];
    bi[..DRAFT_SLOTS].copy_from_slice(&acc.intercepts);

    let gpu = mlx_core::kernels::dflash2::select_tree_cuda(
        &cand_arr,
        &scores_arr,
        &MxArray::from_int32(&ltok, &[16]).unwrap(),
        &MxArray::from_float32(&lrates, &[16, 4]).unwrap(),
        &MxArray::from_float32(&bi, &[8]).unwrap(),
        42,
        lookup.len() as i32,
        16,
        15,
        acc.slope,
    )
    .unwrap()
    .expect("select_tree_cuda should run on CUDA");
    MxArray::eval_arrays(&[&gpu.tree_tokens, &gpu.parent, &gpu.node_meta]).unwrap();
    let (unpacked, agreements, is_chain) = VerifyTree::from_gpu_readback(
        &gpu.tree_tokens.to_uint32().unwrap(),
        &gpu.parent.to_int32().unwrap(),
        &gpu.node_meta.to_float32().unwrap(),
    )
    .unwrap();

    assert_eq!(unpacked.tokens, cpu.tokens);
    assert_eq!(unpacked.parent, cpu.parent);
    assert_eq!(unpacked.depth, cpu.depth);
    assert_eq!(unpacked.ancestors_mask, cpu.ancestors_mask);
    assert_eq!(unpacked.conv_taps, cpu.conv_taps);
    assert_eq!(unpacked.on_chain, cpu.on_chain);
    assert_eq!(is_chain, cpu.is_chain());

    let emitted = vec![lookup[0], lookup[1], 777_777];
    assert_eq!(
        unpacked.lookup_outcome_with_agreements(&lookup, &emitted, &agreements),
        cpu.lookup_outcome(&lookup, &emitted, &lattice)
    );
}

#[test]
fn diverging_short_lookup_does_not_starve_draft_and_matches_gpu() {
    let (candidates, scores) = make_markov_fixture(DRAFT_SLOTS);
    let lattice =
        DraftLattice::from_selector_scores(&candidates, &scores, DRAFT_SLOTS, DRAFT_CANDIDATES);
    // Simulate a false/terminating match (match_len=8): agrees at depths 0..3,
    // then disagrees (`Absent`) from depth 3 onward across 15 tokens.
    let mut lookup = Vec::with_capacity(15);
    for d in 0..15 {
        if d < 3 {
            lookup.push(lattice.token(d, lattice.top_candidate[d]));
        } else {
            lookup.push(800_000 + d as u32);
        }
    }
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();

    let tree = build_verify_tree(
        7,
        &lattice,
        &lookup,
        8,
        16,
        Some(15),
        false,
        &budget,
        &lookup_acc,
    );
    assert_tree_invariants(&tree);
    // Lookup must NOT extend past draft depth 7 after diverging at depth 3.
    assert!(
        tree.depth.iter().copied().max().unwrap() <= DRAFT_SLOTS as i32,
        "diverging short lookup should not waste depths > 7, got max depth {:?}",
        tree.depth.iter().copied().max()
    );
    // DFlash2's own depth-4 continuation after depth-3 top-1 must remain in the tree.
    let lkp_only = tree
        .draft_probs
        .iter()
        .skip(1)
        .filter(|&&q| q < 0.0)
        .count();
    assert!(
        lkp_only <= 2,
        "diverging short lookup should occupy at most 2 lookup-only slots, got {lkp_only}"
    );

    // Verify 100% GPU parity for this exact diverging case as well.
    assert_gpu_matches_cpu_tree(
        &candidates,
        &scores,
        DRAFT_SLOTS,
        7,
        &lookup,
        8,
        16,
        15,
        &budget,
        &lookup_acc,
    );
}

#[test]
fn ple_conv_taps_match_linear_chain_and_branching_ancestors() {
    // Linear chain: taps[i] == [i-9, i-6, i-3, i].
    let chain = VerifyTree::from_chain(&(0..12u32).collect::<Vec<_>>()).unwrap();
    let taps = chain.ple_conv_taps();
    assert_eq!(taps.len(), 12);
    for (i, &row) in taps.iter().enumerate() {
        let ii = i as i32;
        assert_eq!(row, [ii - 9, ii - 6, ii - 3, ii], "chain node {i}");
    }

    // Branching tree:
    // 0(-1) -> 1(0) -> 2(1) -> 3(2) -> 4(3)
    //       -> 5(0) -> 6(5) -> 7(6) -> 8(7)
    let parent = vec![-1i32, 0, 1, 2, 3, 0, 5, 6, 7];
    let tree = VerifyTree {
        tokens: (0..9u32).collect(),
        parent: parent.clone(),
        depth: vec![0, 1, 2, 3, 4, 1, 2, 3, 4],
        ancestors_mask: vec![1; 9],
        conv_taps: compute_conv_taps(&parent),
        draft_probs: vec![1.0; 9],
        estimates: vec![1.0; 9],
        caps: vec![1.0; 9],
        on_chain: vec![false; 9],
    };
    let btaps = tree.ple_conv_taps();
    assert_eq!(btaps[0], [-9, -6, -3, 0]);
    assert_eq!(btaps[3], [-6, -3, 0, 3]);
    assert_eq!(btaps[4], [-5, -2, 1, 4]);
    // Second branch node 8: path 0 -> 5 -> 6 -> 7 -> 8, so 3 back = 5, 6 back = -2, 9 back = -5.
    assert_eq!(btaps[5], [-8, -5, -2, 5]);
    assert_eq!(btaps[7], [-6, -3, 0, 7]);
    assert_eq!(btaps[8], [-5, -2, 5, 8]);
}

#[test]
fn cost_aware_tree_sizing_adapts_from_prose_to_high_confidence_lookup() {
    let cost = TreeCostModel::QWEN4_MOE_DEFAULT;
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();

    // 1. Low-confidence prose: flat softmax (high entropy) -> picks small T* <= 6.
    let slots = DRAFT_SLOTS;
    let top_k = DRAFT_CANDIDATES;
    let mut prose_cands = Vec::with_capacity(slots * top_k);
    let mut prose_scores = vec![0.0f32; slots * top_k * top_k];
    for pos in 0..slots {
        for c in 0..top_k {
            prose_cands.push((100 + pos * 32 + c) as u32);
        }
        let num_pred = if pos == 0 { 1 } else { top_k };
        for pred in 0..num_pred {
            let row = (pos * top_k + pred) * top_k;
            // Modest top-1 margin (~0.45 prob), flat tail.
            prose_scores[row] = 2.0;
            prose_scores[row + 1] = 1.0;
            for c in 2..top_k {
                prose_scores[row + c] = 0.0;
            }
        }
    }
    let prose_lattice =
        DraftLattice::from_selector_scores(&prose_cands, &prose_scores, slots, top_k);
    let prose_tree = build_verify_tree_cost_aware(
        1,
        &prose_lattice,
        &[],
        0,
        16,
        Some(15),
        false,
        &budget,
        &lookup_acc,
        &cost,
    );
    assert_tree_invariants(&prose_tree);
    assert!(
        (4..=6).contains(&prose_tree.len())
            && TreeCostModel::CANONICAL_BUCKETS.contains(&prose_tree.len()),
        "high-entropy prose should pick compact canonical bucket in 4..=6, got {}",
        prose_tree.len()
    );

    // 2. High-confidence coding + long verbatim SAM lookup match (match_len=40):
    //    picks wide T* >= 10 up to 16!
    let mut code_scores = vec![-10.0f32; slots * top_k * top_k];
    for pos in 0..slots {
        let num_pred = if pos == 0 { 1 } else { top_k };
        for pred in 0..num_pred {
            let row = (pos * top_k + pred) * top_k;
            code_scores[row] = 8.0; // ~0.999 probability on top-1 chain
        }
    }
    let code_lattice = DraftLattice::from_selector_scores(&prose_cands, &code_scores, slots, top_k);
    let mut lookup: Vec<u32> = (0..slots)
        .map(|d| code_lattice.token(d, code_lattice.top_candidate[d]))
        .collect();
    for extra in 0..8u32 {
        lookup.push(9000 + extra);
    }
    let code_tree = build_verify_tree_cost_aware(
        1,
        &code_lattice,
        &lookup,
        40,
        16,
        Some(15),
        false,
        &budget,
        &lookup_acc,
        &cost,
    );
    assert_tree_invariants(&code_tree);
    assert!(
        code_tree.len() >= 12 && TreeCostModel::CANONICAL_BUCKETS.contains(&code_tree.len()),
        "high-confidence coding + SAM lookup should expand to canonical bucket >= 12, got {}",
        code_tree.len()
    );
}
