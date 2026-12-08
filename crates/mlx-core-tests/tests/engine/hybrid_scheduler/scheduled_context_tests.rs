use mlx_core::engine::hybrid_scheduler::{
    memory_admission_decision_for_test, pool_tokens_after_recurrent, reservation_fits_empty_pool,
    scheduled_turn_context,
};

#[test]
fn admit_uses_pool_when_env_unset() {
    // Incident numbers: 33611 prompt, 32768 old cap, ~349520 pool, 1M trained.
    let cap = scheduled_turn_context(1_048_576, 349_520, None);
    assert_eq!(cap, 349_520);
    assert!(
        mlx_core::engine::scheduler::clamp_scheduled_output_tokens(33_611, 1024, cap, true).is_ok()
    );
    assert!(
        mlx_core::engine::scheduler::clamp_scheduled_output_tokens(33_611, 1024, 32_768, true)
            .is_err()
    );
}

#[test]
fn admit_never_exceeds_trained() {
    assert_eq!(scheduled_turn_context(40_960, 262_144, None), 40_960);
}

#[test]
fn explicit_env_cap_still_clips() {
    assert_eq!(
        scheduled_turn_context(1_048_576, 349_520, Some(32_768)),
        32_768
    );
}

#[test]
fn zero_or_missing_override_is_ignored() {
    // Some(0) is treated as unset; None means no extra clip beyond min(trained, pool).
    assert_eq!(scheduled_turn_context(64, 64, Some(0)), 64);
    assert_eq!(scheduled_turn_context(1_048_576, 349_520, None), 349_520);
}

#[test]
fn incident_prompt_fits_nemotron_pool() {
    let trained = 1_048_576;
    let pool = 349_520;
    let cap = scheduled_turn_context(trained, pool, None);
    // Output still clamped to remaining window; prompt accepted against the pool.
    assert!(
        mlx_core::engine::scheduler::clamp_scheduled_output_tokens(33_611, 1024, cap, false)
            .is_ok()
    );
}

#[test]
fn recurrent_bytes_leave_kv_headroom() {
    // 16-token blocks, 1024 bytes/block: 48 MiB recurrent → 49152 blocks → 786432 tokens.
    let pool = 1_048_576;
    let usable = pool_tokens_after_recurrent(pool, 16, 1024, 48 * 1024 * 1024);
    assert_eq!(usable, 1_048_576 - 786_432);
    assert!(usable < pool);
}

#[test]
fn filling_the_pool_with_nonzero_recurrent_cannot_fit() {
    // Equality used to skip `reservation_blocks > total_blocks` and then
    // defer forever once recurrent bytes were charged.
    assert!(reservation_fits_empty_pool(100, 100, 4096, 0));
    assert!(!reservation_fits_empty_pool(100, 100, 4096, 1));
    assert!(!reservation_fits_empty_pool(101, 100, 4096, 0));
}

#[test]
fn one_recurrent_row_fits_usable_pool_two_do_not() {
    // KV sized to `pool_tokens_after_recurrent` (one row). Empty-pool + that
    // row fits; parked row + candidate row does not.
    let pool_tokens = 1_048_576;
    let block_size = 16;
    let bytes_per_block = 1024;
    let rec_bytes = 48 * 1024 * 1024;
    let usable = pool_tokens_after_recurrent(pool_tokens, block_size, bytes_per_block, rec_bytes);
    let total_blocks = pool_tokens / block_size;
    let reservation_blocks = usable.div_ceil(block_size);

    assert!(reservation_fits_empty_pool(
        reservation_blocks,
        total_blocks,
        bytes_per_block,
        rec_bytes,
    ));

    let telemetry = mlx_core::engine::scheduler::MemoryTelemetry {
        capacity_bytes: u64::from(total_blocks).saturating_mul(bytes_per_block),
        free_bytes: u64::from(total_blocks).saturating_mul(bytes_per_block),
        reclaimable_bytes: 0,
    };
    let two_rows = memory_admission_decision_for_test(
        telemetry,
        0,
        reservation_blocks,
        bytes_per_block,
        rec_bytes,
        rec_bytes,
        false,
        0.0,
    );
    assert!(
        !two_rows.admitted,
        "parked + candidate recurrent rows must overflow usable-pool KV"
    );

    let one_row = memory_admission_decision_for_test(
        telemetry,
        0,
        reservation_blocks,
        bytes_per_block,
        0,
        rec_bytes,
        false,
        0.0,
    );
    assert!(one_row.admitted);
}
