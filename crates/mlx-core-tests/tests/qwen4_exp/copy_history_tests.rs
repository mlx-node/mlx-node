use mlx_core::models::qwen4_exp::copy_history::*;

#[test]
fn copy_history_heap_budget_is_exact_1_5_mib() {
    let mut hist = CopyHistory::new();
    assert_eq!(
        hist.heap_bytes(),
        0,
        "uninitialized CopyHistory must use 0 B"
    );
    hist.observe(&[1, 2, 3]);
    assert_eq!(
        hist.heap_bytes(),
        COPY_HISTORY_ALLOCATED_BYTES,
        "initialized CopyHistory must stay exactly 1.50 MiB"
    );
    assert_eq!(COPY_HISTORY_ALLOCATED_BYTES, 1_572_864);
}

#[test]
fn copy_history_mtp_anchored_match_ladder_and_mismatch() {
    let mut hist = CopyHistory::new();
    // Earlier span: [10, 11, 12, 13, 14, 15] followed by [20, 21, 22, 23, 24, 25, 26, 27].
    hist.observe(&[
        1, 2, 3, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27, 99, 98, 97, 10, 11, 12,
        13, 14,
    ]);
    // Wrong neural draft1 (21 != 20) must reject the copy extension.
    assert!(hist.extend_from_mtp(15, 21, 6).is_empty());
    // Exact 6-gram + draft1==20 match starts on ladder rung 0 -> max 4 rows (+2 extra).
    assert_eq!(hist.extend_from_mtp(15, 20, 6), vec![21, 22]);
    // Accepted copy advances ladder rung 1 -> max 6 rows (+4 extra).
    hist.note_verify_result(2, 4);
    assert_eq!(hist.extend_from_mtp(15, 20, 6), vec![21, 22, 23, 24]);
    // Second accepted copy advances ladder rung 2 -> max 8 rows (+6 extra).
    hist.note_verify_result(4, 5);
    assert_eq!(
        hist.extend_from_mtp(15, 20, 6),
        vec![21, 22, 23, 24, 25, 26]
    );
    // Caller `max_extra` strictly bounds output (e.g., W=4 lane cap).
    assert_eq!(hist.extend_from_mtp(15, 20, 2), vec![21, 22]);
    // Rejection (`kept_rows < 3`) resets streak back to rung 0 (+2 extra).
    hist.note_verify_result(6, 2);
    assert_eq!(hist.extend_from_mtp(15, 20, 6), vec![21, 22]);
}

#[test]
fn copy_history_ring_wraparound_evicts_stale_entries_safely() {
    let mut hist = CopyHistory::new();
    // Record a distinct 6-gram at the start of the ring.
    hist.observe(&[
        700_001, 700_002, 700_003, 700_004, 700_005, 700_006, 800_001, 800_002, 800_003,
    ]);
    // Push an entire ring capacity of unique filler tokens so the early 6-gram is overwritten.
    let filler: Vec<u32> = (1..=(COPY_HISTORY_RING_CAP as u32)).collect();
    hist.observe(&filler);
    hist.observe(&[700_001, 700_002, 700_003, 700_004, 700_005]);
    assert!(
        hist.extend_from_mtp(700_006, 800_001, 6).is_empty(),
        "evicted ring entries must never produce false-positive matches"
    );
    assert_eq!(hist.heap_bytes(), COPY_HISTORY_ALLOCATED_BYTES);
}

#[test]
fn copy_history_bulk_observe_exceeding_ring_keeps_trailing_window() {
    let mut hist = CopyHistory::new();
    let total = COPY_HISTORY_RING_CAP + 500;
    let mut prompt: Vec<u32> = (0..total as u32).map(|i| 10_000 + i).collect();
    // Put a matching span well inside the trailing 128K window.
    let anchor_pos = total - 200;
    prompt[anchor_pos..anchor_pos + 10].copy_from_slice(&[50, 51, 52, 53, 54, 55, 60, 61, 62, 63]);
    prompt[total - 5..total].copy_from_slice(&[50, 51, 52, 53, 54]);
    hist.observe(&prompt);
    assert_eq!(hist.logical_len(), total as u64);
    assert_eq!(hist.extend_from_mtp(55, 60, 6), vec![61, 62]);
    assert_eq!(hist.heap_bytes(), COPY_HISTORY_ALLOCATED_BYTES);
}
