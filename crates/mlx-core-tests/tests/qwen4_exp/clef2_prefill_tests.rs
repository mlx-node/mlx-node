//! Regression & parity tests for Clef-2 `prefill_decision`:
//!
//! 1. Multimodal chunk window (`prefill_decision_window`) does NOT collapse to
//!    128/256 when `paged` is `None` and `has_media_rope()` is true, while
//!    preserving `prefill_rows_at` behavior for chat paths.
//! 2. `prefill_decision` numerical parity vs `prefill_chunk` + `hyper_rows`
//!    for single-chunk (`stateless_decision = true`, verifying no flat KV /
//!    indexer / GDN state persistence), singleton (`T = 1`), and multi-chunk.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use super::single_pass_ckpt_tests::{
    build_metal_single_pass_fixture, f32s, open_direct_metal_inner,
};
use super::support::compact_35b_config;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::{memory, paged};
use mlx_core::transformer::KvFormat;

#[test]
fn clef2_prefill_decision_window_avoids_multimodal_chunk_collapse() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    memory::with_tiled_metal_prefill_scratch(true, || {
        let _host = memory::scoped_fixture_host();
        let mut c = compact_35b_config();
        c.kv_format = KvFormat::Int8;
        c.activation_bf16 = true;
        c.ple_layer_ids = vec![1];
        let expected_chunk = mlx_core::models::qwen4_exp::prefill_chunk_for(&c);
        assert!(expected_chunk >= 1024);

        let (_dir, gguf_path) = build_metal_single_pass_fixture();
        let mut inner = open_direct_metal_inner(&gguf_path, expected_chunk);
        {
            let cfg = Arc::make_mut(&mut inner.decoder.config);
            cfg.hidden_size = c.hidden_size;
            cfg.num_hidden_layers = c.num_hidden_layers;
            cfg.num_attention_heads = c.num_attention_heads;
            cfg.num_key_value_heads = c.num_key_value_heads;
            cfg.head_dim = c.head_dim;
            cfg.num_experts = c.num_experts;
            cfg.num_experts_per_tok = c.num_experts_per_tok;
            cfg.moe_intermediate_size = c.moe_intermediate_size;
            cfg.shared_expert_intermediate_size = c.shared_expert_intermediate_size;
            cfg.linear_num_value_heads = c.linear_num_value_heads;
            cfg.ple_embed_dim = c.ple_embed_dim;
            cfg.indexer_budget = c.indexer_budget;
            cfg.indexer_compress_ratio = c.indexer_compress_ratio;
            cfg.indexer_n_heads = c.indexer_n_heads;
            cfg.indexer_head_dim = c.indexer_head_dim;
            cfg.kv_format = KvFormat::Int8;
            cfg.activation_bf16 = true;
            cfg.ple_layer_ids = vec![1];
            cfg.max_position_embeddings = 16_384;
        }
        inner.decoder.prefill_window_pin = None;
        inner.decoder.paged = None;
        // Simulate a >=64 GiB Metal host where `prefill_chunk_size == 4096` and
        // `planned_scratch` is sized with the tiled BF16 formula for 16,384 ctx.
        let window = 4096usize;
        inner.decoder.context_window = 16_384;
        inner.decoder.prefill_chunk_size = window;
        inner.decoder.host_prefill_scratch = None;
        inner.decoder.planned_scratch =
            Some(memory::prefill_scratch_with_tiled(&c, window, 16_384, true));
        // Simulate a Clef-2 multimodal request (`has_media_rope() == true`, `paged == None`).
        inner.decoder.rope_delta = -64;

        // Confirm legacy `prefill_rows_at` collapses well below 4096 without paged pool
        // (reproducing B3 while preserving chat/longctx invariants).
        let legacy_win = inner.decoder.prefill_rows_at(0);
        assert!(
            legacy_win < window / 2,
            "expected legacy prefill_rows_at to collapse well below {window} without paged pool (got {legacy_win})"
        );

        // Inside `indexer_budget` (2048): no sparse QSA runs, so window stays at full 4096!
        assert_eq!(
            inner.decoder.prefill_decision_window_for_test(0, 400),
            window,
            "multimodal Clef-2 prompt <= indexer_budget must keep full 4096 prefill window"
        );
        assert_eq!(
            inner.decoder.prefill_decision_window_for_test(0, 2048),
            window,
            "multimodal Clef-2 prompt at indexer_budget must keep full 4096 prefill window"
        );

        // Past `indexer_budget` (3072 tokens): stays >= 2048 (single or 2-chunk)
        // instead of collapsing to <= 512.
        let sparse_win = inner.decoder.prefill_decision_window_for_test(0, 3072);
        assert!(
            sparse_win >= 2048,
            "sparse multimodal Clef-2 window collapsed unexpectedly: {sparse_win} (legacy={legacy_win})"
        );
        assert!(
            sparse_win > legacy_win,
            "sparse multimodal Clef-2 window ({sparse_win}) must beat collapsed legacy window ({legacy_win})"
        );
    });
}

#[test]
fn clef2_prefill_decision_matches_reference_single_singleton_and_multichunk() {
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let mut inner = open_direct_metal_inner(&gguf_path, 32);
    inner.decoder.paged = None;
    inner.decoder.prefill_window_pin = None;

    for (label, chunk_size, tokens) in [
        ("singleton", 32usize, vec![5u32]),
        (
            "single_chunk_stateless",
            32usize,
            (1u32..=16).map(|t| (t * 3) % 61 + 1).collect::<Vec<_>>(),
        ),
        (
            "multi_chunk",
            8usize,
            (1u32..=20).map(|t| (t * 5) % 61 + 1).collect::<Vec<_>>(),
        ),
    ] {
        // Reference: stateful `prefill_chunk` (populates per-row `[1, 1, 4H]`
        // streams in `last_chunk_hidden`) + legacy `hyper_rows`.
        inner.decoder.reset();
        inner.decoder.prefill_chunk_size = 64;
        let ref_out = inner.decoder.prefill_chunk(&tokens, None, false).unwrap();
        let ref_mixed = if tokens.len() == 1 {
            ref_out
        } else {
            let ref_stream = MxArray::concatenate_many(
                inner.decoder.last_chunk_hidden.iter().collect(),
                Some(1),
            )
            .unwrap();
            inner
                .decoder
                .hyper_rows(
                    &ref_stream,
                    "hyper_connection_mixer",
                    "output_hc",
                    false,
                    None,
                )
                .unwrap()
                .0
        };
        MxArray::eval_arrays(&[&ref_mixed]).unwrap();
        let ref_vals = f32s(&ref_mixed);

        // Actual: `prefill_decision` (`hyper` + single-chunk `stateless_decision`).
        inner.decoder.reset();
        inner.decoder.prefill_chunk_size = chunk_size;
        let got_mixed = inner.decoder.prefill_decision_for_test(&tokens).unwrap();
        MxArray::eval_arrays(&[&got_mixed]).unwrap();
        let got_vals = f32s(&got_mixed);

        assert_eq!(got_vals.len(), ref_vals.len(), "{label}: length mismatch");
        let max_err = got_vals
            .iter()
            .zip(&ref_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Single-chunk & singleton share identical chunking (exact < 1e-3);
        // multi-chunk splits GEMM/GDN across 8-token boundaries (~1 BF16 ULP = 2^-7).
        let tol = if label == "multi_chunk" { 1e-2 } else { 1e-3 };
        assert!(
            max_err < tol,
            "{label}: prefill_decision drifted from reference: max_err={max_err} (tol={tol})"
        );

        // On single-chunk stateless BF16 prefill inside `indexer_budget`, verify
        // no indexer keys were persisted.
        if label == "single_chunk_stateless" && tokens.len() <= inner.decoder.config.indexer_budget
        {
            for layer in 0..inner.decoder.config.num_hidden_layers {
                if !inner.decoder.config.linear(layer) {
                    assert!(
                        inner.decoder.off_pool_index_keys(layer).is_none(),
                        "stateless single-chunk decision prefill should skip indexer key storage on layer {layer}"
                    );
                }
            }
        }
    }
}

/// Verify multi-chunk and single-chunk `prefill_decision` with final-chunk
/// stateless mode matches exact single-pass reference hidden states on BOTH
/// flat KV and BF16 paged KV (`paged::create_fixture(&config)`), covering:
/// - dense single-chunk (`<= indexer_budget`, verifying paged skips indexer storage)
/// - dense multi-chunk (`<= indexer_budget`, final chunk stateless)
/// - sparse single-chunk (`> indexer_budget`, final chunk stateless)
/// - sparse multi-chunk (`> indexer_budget`, aligned and non-4-aligned final chunk
///   verifying `index_tail` is cleared and intra-chunk sparse QSA matches reference)
#[test]
fn clef2_prefill_decision_multichunk_final_stateless_flat_and_paged_parity() {
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let mut inner = open_direct_metal_inner(&gguf_path, 32);
    inner.decoder.prefill_window_pin = None;
    let config = (*inner.decoder.config).clone();
    assert_eq!(config.kv_format, KvFormat::Bf16);
    assert_eq!(config.indexer_budget, 64);

    let cases: [(&str, usize, Vec<u32>); 5] = [
        (
            "single_dense_32",
            64,
            (1u32..=32).map(|t| (t * 3 + 1) % 61 + 1).collect(),
        ),
        (
            "multi_dense_48",
            16,
            (1u32..=48).map(|t| (t * 5 + 2) % 61 + 1).collect(),
        ),
        (
            "single_sparse_80",
            96,
            (1u32..=80).map(|t| (t * 7 + 3) % 61 + 1).collect(),
        ),
        (
            "multi_sparse_96",
            32,
            (1u32..=96).map(|t| (t * 11 + 4) % 61 + 1).collect(),
        ),
        (
            "multi_sparse_98_unaligned",
            32,
            (1u32..=98).map(|t| (t * 13 + 5) % 61 + 1).collect(),
        ),
    ];

    let mut seq_id = 1u32;
    for (label, chunk_size, tokens) in &cases {
        // Reference: flat single-pass `prefill_chunk` + `hyper_rows`.
        inner.decoder.paged = None;
        inner.decoder.reset();
        inner.decoder.prefill_chunk_size = 128;
        let _ = inner.decoder.prefill_chunk(tokens, None, false).unwrap();
        let ref_stream =
            MxArray::concatenate_many(inner.decoder.last_chunk_hidden.iter().collect(), Some(1))
                .unwrap();
        let ref_mixed = inner
            .decoder
            .hyper_rows(
                &ref_stream,
                "hyper_connection_mixer",
                "output_hc",
                false,
                None,
            )
            .unwrap()
            .0;
        MxArray::eval_arrays(&[&ref_mixed]).unwrap();
        let ref_vals = f32s(&ref_mixed);

        for use_paged in [false, true] {
            let mode = if use_paged { "paged_bf16" } else { "flat" };
            inner.decoder.paged = if use_paged {
                Some(paged::create_fixture(&config).unwrap())
            } else {
                None
            };
            inner.decoder.reset();
            inner.decoder.prefill_chunk_size = *chunk_size;
            if let Some(adapter) = inner.decoder.paged.as_mut() {
                adapter.reset_for_new_request(seq_id).unwrap();
                seq_id += 1;
            }
            let got_mixed = inner.decoder.prefill_decision_for_test(tokens).unwrap();
            MxArray::eval_arrays(&[&got_mixed]).unwrap();
            let got_vals = f32s(&got_mixed);

            assert_eq!(
                got_vals.len(),
                ref_vals.len(),
                "{label}/{mode}: hidden length mismatch"
            );
            let max_err = got_vals
                .iter()
                .zip(&ref_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            // Multi-chunk and paged MPP tiled BF16 QSA differ from flat single-chunk
            // reference only by BF16 matmul/tile rounding (~1-2 BF16 ULPs).
            let tol = if use_paged || tokens.len() > *chunk_size {
                2e-2
            } else {
                1e-3
            };
            assert!(
                max_err < tol,
                "{label}/{mode}: prefill_decision drifted from reference: max_err={max_err} (tol={tol})"
            );

            // Final chunk is stateless: no `index_tail` should survive on any QSA layer,
            // and single-chunk dense (`<= indexer_budget`) should store 0 index blocks
            // even with a paged KV pool attached.
            let snap = inner.decoder.snapshot();
            for (layer, cache) in snap
                .caches
                .iter()
                .enumerate()
                .take(config.num_hidden_layers)
            {
                if !config.linear(layer) {
                    let (_, idx_blocks, idx_tail) = cache.history_shape();
                    assert_eq!(
                        idx_tail, 0,
                        "{label}/{mode}: final-chunk stateless mode must not retain index_tail on layer {layer}"
                    );
                    if *label == "single_dense_32" {
                        assert_eq!(
                            idx_blocks, 0,
                            "{label}/{mode}: single-chunk dense stateless prefill must skip indexer storage on layer {layer}"
                        );
                    }
                }
            }
            assert!(
                !inner.decoder.has_next_chunk_ple(),
                "{label}/{mode}: final chunk must leave next_chunk_ple empty"
            );

            if let Some(adapter) = inner.decoder.paged.as_mut() {
                paged::drain_paged_writes_before_release(adapter);
                adapter.release_request().unwrap();
            }
            inner.decoder.reset();
        }
    }
}

/// Verify paged BF16 `prefill_decision` + `release_request()` leaks 0 blocks on:
/// 1. Back-to-back successful requests (single-chunk, multi-chunk sparse, singleton).
/// 2. Cancellation before/during `prefill_decision`.
/// 3. Mid-prefill error AFTER chunk 0 already allocated paged blocks.
/// 4. Recovery on a subsequent valid request after cancel + error.
#[test]
fn clef2_prefill_decision_paged_release_zero_block_leak_on_success_and_error() {
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let mut inner = open_direct_metal_inner(&gguf_path, 32);
    inner.decoder.prefill_window_pin = None;
    let config = (*inner.decoder.config).clone();
    inner.decoder.paged = Some(paged::create_fixture(&config).unwrap());
    inner.decoder.prefill_chunk_size = 32;

    let baseline = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_telemetry()
        .unwrap();
    assert_eq!(baseline.allocated_blocks, 0);
    assert_eq!(baseline.free_blocks, baseline.total_blocks);

    let assert_zero_leak = |decoder: &mlx_core::models::qwen4_exp::decoder::Decoder, ctx: &str| {
        let adapter = decoder.paged.as_ref().unwrap();
        let telem = adapter.block_telemetry().unwrap();
        assert_eq!(
            telem.allocated_blocks, 0,
            "{ctx}: leaked paged blocks (allocated={}, free={}/{})",
            telem.allocated_blocks, telem.free_blocks, telem.total_blocks
        );
        assert_eq!(
            telem.free_blocks, baseline.free_blocks,
            "{ctx}: free block count changed ({} vs baseline {})",
            telem.free_blocks, baseline.free_blocks
        );
        assert_eq!(
            adapter.num_allocated_blocks(),
            0,
            "{ctx}: active block_table still holds blocks"
        );
        assert!(
            !decoder.has_next_chunk_ple(),
            "{ctx}: next_chunk_ple must be cleared after cleanup"
        );
    };

    // 1. Back-to-back successful requests (single-chunk, multi-chunk sparse, singleton).
    let mut seq_id = 1u32;
    let mut saved_ref_96 = Vec::new();
    for (label, tokens) in [
        (
            "success_single_32",
            (1u32..=32).map(|t| (t * 3) % 61 + 1).collect::<Vec<_>>(),
        ),
        (
            "success_multi_sparse_96",
            (1u32..=96).map(|t| (t * 5) % 61 + 1).collect::<Vec<_>>(),
        ),
        ("success_singleton_1", vec![7u32]),
    ] {
        inner
            .decoder
            .paged
            .as_mut()
            .unwrap()
            .reset_for_new_request(seq_id)
            .unwrap();
        seq_id += 1;
        let out = inner.decoder.prefill_decision_for_test(&tokens).unwrap();
        MxArray::eval_arrays(&[&out]).unwrap();
        if label == "success_multi_sparse_96" {
            saved_ref_96 = f32s(&out);
        }
        {
            let adapter = inner.decoder.paged.as_mut().unwrap();
            assert!(
                adapter.num_allocated_blocks() >= tokens.len().div_ceil(32),
                "{label}: expected paged blocks to be allocated before release"
            );
            if !adapter.pending_pool_write_arrays_for_eval().is_empty() {
                paged::drain_paged_writes_before_release(adapter);
            }
            adapter.release_request().unwrap();
        }
        inner.decoder.reset();
        assert_zero_leak(&inner.decoder, label);
    }

    // 2. Cancelled request after `reset_for_new_request`.
    {
        let cancel = Arc::new(AtomicBool::new(true));
        inner.decoder.cancelled = Some(Arc::clone(&cancel));
        inner
            .decoder
            .paged
            .as_mut()
            .unwrap()
            .reset_for_new_request(seq_id)
            .unwrap();
        seq_id += 1;
        let tokens: Vec<u32> = (1u32..=64).map(|t| (t * 3) % 61 + 1).collect();
        let err = inner.decoder.prefill_decision_for_test(&tokens);
        assert!(err.is_err(), "cancelled prefill_decision must return Err");
        {
            let adapter = inner.decoder.paged.as_mut().unwrap();
            paged::drain_paged_writes_before_release(adapter);
            let _ = adapter.release_request();
        }
        inner.decoder.cancelled = None;
        inner.decoder.reset();
        cancel.store(false, Ordering::Relaxed);
        assert_zero_leak(&inner.decoder, "cancelled_request");
    }

    // 3. Mid-prefill error AFTER chunk 0 has already allocated paged blocks
    //    (chunk 0: 32 valid tokens -> allocates 1 block; chunk 1: out-of-vocab token -> Err).
    {
        inner
            .decoder
            .paged
            .as_mut()
            .unwrap()
            .reset_for_new_request(seq_id)
            .unwrap();
        seq_id += 1;
        let mut bad_tokens: Vec<u32> = (1u32..=64).map(|t| (t * 3) % 61 + 1).collect();
        bad_tokens[40] = (config.vocab_size as u32) + 123;
        let err = inner.decoder.prefill_decision_for_test(&bad_tokens);
        assert!(
            err.is_err(),
            "out-of-vocab token in chunk 1 must return Err"
        );
        {
            let adapter = inner.decoder.paged.as_mut().unwrap();
            assert!(
                adapter.num_allocated_blocks() >= 1,
                "chunk 0 should have allocated paged blocks before chunk 1 errored"
            );
            paged::drain_paged_writes_before_release(adapter);
            let _ = adapter.release_request();
        }
        inner.decoder.reset();
        assert_zero_leak(&inner.decoder, "mid_prefill_error");
    }

    // 4. Recovery: subsequent valid multi-chunk request matches prior output with 0 leaked blocks.
    {
        let tokens: Vec<u32> = (1u32..=96).map(|t| (t * 5) % 61 + 1).collect();
        inner
            .decoder
            .paged
            .as_mut()
            .unwrap()
            .reset_for_new_request(seq_id)
            .unwrap();
        let out = inner.decoder.prefill_decision_for_test(&tokens).unwrap();
        MxArray::eval_arrays(&[&out]).unwrap();
        let got = f32s(&out);
        let max_err = got
            .iter()
            .zip(&saved_ref_96)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "post-error recovery drifted from prior run: max_err={max_err}"
        );
        {
            let adapter = inner.decoder.paged.as_mut().unwrap();
            paged::drain_paged_writes_before_release(adapter);
            adapter.release_request().unwrap();
        }
        inner.decoder.reset();
        assert_zero_leak(&inner.decoder, "post_error_recovery");
    }
}

/// Verify cross-chunk speculative GGUF PLE async decode (`PlePool` +
/// `arm_next_chunk_ple` + `take_or_begin_async_ple_prefill`):
/// 1. Chunk 0 arms `next_chunk_ple` for Chunk 1 on `Q8_0` inline GGUF PLE.
/// 2. Chunk 1 consumes it and arms Chunk 2; Chunk 2 consumes it and leaves none.
/// 3. Logits/hidden outputs match synchronous `next = &[]` reference.
/// 4. Mismatched next tokens and `decoder.reset()` abort/clear any in-flight
///    speculative `PleDecodeHandle` cleanly.
/// 5. Multi-chunk `prefill_decision` with paged BF16 + `Q8_0` inline GGUF PLE
///    matches reference and leaves `next_chunk_ple` empty.
#[cfg(any(unix, windows))]
#[test]
fn clef2_gguf_cross_chunk_speculative_ple_parity_and_invalidation() {
    use mlx_core::models::qwen4_exp::weights::{Encoding, MappedFile};
    use mlx_core::utils::gguf::GgufTensorType;

    let _host = memory::scoped_fixture_host();
    let (dir, gguf_path) = build_metal_single_pass_fixture();

    // Write a deterministic Q8_0 PLE table matching the fixture's 32x32 shape
    // (32 rows * 34 B/row = 1088 bytes) so `can_direct_inline("per_layer_token_embd.weight")`
    // activates `PlePool` async decode.
    const PLE_KEY: &str = "per_layer_token_embd.weight";
    const ROWS: usize = 32;
    const ROW_BYTES: usize = 34; // 1 Q8_0 block (width = 32)
    let mut raw_q8 = Vec::with_capacity(ROWS * ROW_BYTES);
    for r in 0..ROWS {
        let scale = half::f16::from_f32(((r * 5 + 3) % 17) as f32 * 0.02 + 0.05);
        raw_q8.extend_from_slice(&scale.to_bits().to_le_bytes());
        for j in 0..32usize {
            let q = (((r * 13 + j * 7) % 21) as i8) - 10;
            raw_q8.push(q as u8);
        }
    }
    let ple_path = dir.path().join("ple_q8_0.bin");
    std::fs::write(&ple_path, &raw_q8).unwrap();

    let attach_q8_ple = |inner: &mut mlx_core::models::qwen4_exp::Inner| {
        let mapped = Arc::new(MappedFile::open(&ple_path).unwrap().unwrap());
        inner
            .decoder
            .weights
            .mapped_files
            .insert(ple_path.clone(), mapped);
        inner.decoder.weights.banks.remove(PLE_KEY);
        let desc = inner
            .decoder
            .weights
            .tensors
            .get_mut(PLE_KEY)
            .expect("fixture must contain PLE tensor");
        desc.path = ple_path.clone();
        desc.offset = 0;
        desc.bytes = raw_q8.len() as u64;
        desc.encoding = Encoding::Gguf(GgufTensorType::Q8_0);
        assert!(
            inner.decoder.weights.can_direct_inline(PLE_KEY),
            "Q8_0 GGUF PLE table must enable direct inline PlePool"
        );
    };

    let mut async_inner = open_direct_metal_inner(&gguf_path, 32);
    let mut ref_inner = open_direct_metal_inner(&gguf_path, 32);
    async_inner.decoder.prefill_window_pin = None;
    ref_inner.decoder.prefill_window_pin = None;
    attach_q8_ple(&mut async_inner);
    attach_q8_ple(&mut ref_inner);

    let c0: Vec<u32> = (0..16).map(|k| (k * 7 + 3) % 61 + 1).collect();
    let c1: Vec<u32> = (0..16).map(|k| (k * 11 + 5) % 61 + 1).collect();
    let c2: Vec<u32> = (0..16).map(|k| (k * 13 + 9) % 61 + 1).collect();
    let alt_c1: Vec<u32> = (0..16).map(|k| (k * 17 + 1) % 61 + 1).collect();

    // 1. Multi-chunk prefill_chunk_ahead: arm on c0 -> consume + arm on c1 -> consume on c2.
    async_inner.decoder.paged = None;
    ref_inner.decoder.paged = None;
    async_inner.decoder.prefill_chunk_size = 32;
    ref_inner.decoder.prefill_chunk_size = 32;

    let want0 = f32s(&ref_inner.decoder.prefill_chunk(&c0, None, true).unwrap());
    let got0 = f32s(
        &async_inner
            .decoder
            .prefill_chunk_ahead(&c0, &c1, None, true)
            .unwrap(),
    );
    assert_eq!(got0, want0, "GGUF chunk 0 logits must match reference");
    assert!(
        async_inner.decoder.has_next_chunk_ple(),
        "GGUF chunk 0 with non-empty next must arm next_chunk_ple"
    );

    let want1 = f32s(&ref_inner.decoder.prefill_chunk(&c1, None, true).unwrap());
    let got1 = f32s(
        &async_inner
            .decoder
            .prefill_chunk_ahead(&c1, &c2, None, true)
            .unwrap(),
    );
    assert_eq!(got1, want1, "GGUF chunk 1 logits must match reference");
    assert!(
        async_inner.decoder.has_next_chunk_ple(),
        "GGUF chunk 1 with non-empty next must arm next_chunk_ple"
    );

    let want2 = f32s(&ref_inner.decoder.prefill_chunk(&c2, None, true).unwrap());
    let got2 = f32s(
        &async_inner
            .decoder
            .prefill_chunk_ahead(&c2, &[], None, true)
            .unwrap(),
    );
    assert_eq!(got2, want2, "GGUF chunk 2 logits must match reference");
    assert!(
        !async_inner.decoder.has_next_chunk_ple(),
        "GGUF final chunk with empty next must leave next_chunk_ple empty"
    );

    // 2. Stale mismatch discards prefetched GGUF handle cleanly and matches reference.
    async_inner.decoder.reset();
    ref_inner.decoder.reset();
    let _ = ref_inner.decoder.prefill_chunk(&c0, None, false).unwrap();
    let _ = async_inner
        .decoder
        .prefill_chunk_ahead(&c0, &c1, None, false)
        .unwrap();
    assert!(async_inner.decoder.has_next_chunk_ple());
    let want_alt = f32s(
        &ref_inner
            .decoder
            .prefill_chunk(&alt_c1, None, true)
            .unwrap(),
    );
    let got_alt = f32s(
        &async_inner
            .decoder
            .prefill_chunk(&alt_c1, None, true)
            .unwrap(),
    );
    assert_eq!(
        got_alt, want_alt,
        "GGUF mismatched chunk must discard stale next_chunk_ple and match reference"
    );
    assert!(!async_inner.decoder.has_next_chunk_ple());

    // 3. reset() clears any armed GGUF speculative PLE handle cleanly.
    async_inner.decoder.reset();
    let _ = async_inner
        .decoder
        .prefill_chunk_ahead(&c0, &c1, None, false)
        .unwrap();
    assert!(async_inner.decoder.has_next_chunk_ple());
    async_inner.decoder.reset();
    assert!(!async_inner.decoder.has_next_chunk_ple());

    // 4. End-to-end multi-chunk paged BF16 `prefill_decision` with Q8_0 GGUF PLE.
    let all_tokens: Vec<u32> = [c0, c1, c2].concat();
    let config = (*async_inner.decoder.config).clone();
    ref_inner.decoder.reset();
    ref_inner.decoder.prefill_chunk_size = 64;
    let _ = ref_inner
        .decoder
        .prefill_chunk(&all_tokens, None, false)
        .unwrap();
    let ref_stream = MxArray::concatenate_many(
        ref_inner.decoder.last_chunk_hidden.iter().collect(),
        Some(1),
    )
    .unwrap();
    let ref_mixed = ref_inner
        .decoder
        .hyper_rows(
            &ref_stream,
            "hyper_connection_mixer",
            "output_hc",
            false,
            None,
        )
        .unwrap()
        .0;
    MxArray::eval_arrays(&[&ref_mixed]).unwrap();
    let ref_vals = f32s(&ref_mixed);

    async_inner.decoder.paged = Some(paged::create_fixture(&config).unwrap());
    async_inner.decoder.reset();
    async_inner.decoder.prefill_chunk_size = 16;
    async_inner
        .decoder
        .paged
        .as_mut()
        .unwrap()
        .reset_for_new_request(1)
        .unwrap();
    let got_mixed = async_inner
        .decoder
        .prefill_decision_for_test(&all_tokens)
        .unwrap();
    MxArray::eval_arrays(&[&got_mixed]).unwrap();
    let got_vals = f32s(&got_mixed);
    let max_err = got_vals
        .iter()
        .zip(&ref_vals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 2e-2,
        "paged BF16 + Q8_0 GGUF speculative PLE prefill_decision drifted: max_err={max_err}"
    );
    assert!(!async_inner.decoder.has_next_chunk_ple());
    {
        let adapter = async_inner.decoder.paged.as_mut().unwrap();
        paged::drain_paged_writes_before_release(adapter);
        adapter.release_request().unwrap();
    }
    async_inner.decoder.reset();
}

/// Verify Track A scheduled prefill PLE pre-arming, cross-wave survival,
/// budgeted GGUF Chunk `N+1` preservation, and lifecycle cleanup:
/// 1. `prearm_scheduled_prefill_ple` pre-arms Chunk 0 before an interleaved
///    decode wave, is idempotent across repeated calls (e.g. `decode_debt`),
///    and survives `park_row`/`activate_row`/`restore_state` + batched decode
///    on a sibling sequence.
/// 2. Budgeted GGUF `run_scheduled_prefill_pass` consumes pre-armed Chunk 0,
///    preserves remaining PLE layers across `Paused` -> interleaved decode ->
///    resume, arms Chunk 1 PLE at the final PLE layer, carries Chunk 1 across
///    interleaved decode into Slice 1, and matches reference logits.
/// 3. Cleanup on `preempt_scheduled_cache`, `release_scheduled_cache`,
///    `release_scheduled_recurrent_for`, `abort_paged_turn`, and
///    `reset_caches(ResetScope::Command)` clears `scheduled_chunk_ple` without
///    peer teardown (including peer `decoder.reset()`) clobbering another
///    sequence's armed batch.
#[cfg(any(unix, windows))]
#[test]
fn clef2_gguf_scheduled_prearm_budgeted_survival_and_cleanup() {
    use mlx_core::engine::backend::{ChatBackend, PagedBackend, ResetScope};
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledPrefillPass};
    use mlx_core::engine::scheduler::PreemptionMode;
    use mlx_core::models::qwen4_exp::weights::{Encoding, MappedFile};
    use mlx_core::stream::{DeviceType, Stream};
    use mlx_core::utils::gguf::GgufTensorType;

    let _host = memory::scoped_fixture_host();
    let (dir, gguf_path) = build_metal_single_pass_fixture();
    let stream = Stream::default(DeviceType::Gpu);

    const PLE_KEY: &str = "per_layer_token_embd.weight";
    const ROWS: usize = 32;
    const ROW_BYTES: usize = 34; // 1 Q8_0 block (width = 32)
    let mut raw_q8 = Vec::with_capacity(ROWS * ROW_BYTES);
    for r in 0..ROWS {
        let scale = half::f16::from_f32(((r * 5 + 3) % 17) as f32 * 0.02 + 0.05);
        raw_q8.extend_from_slice(&scale.to_bits().to_le_bytes());
        for j in 0..32usize {
            let q = (((r * 13 + j * 7) % 21) as i8) - 10;
            raw_q8.push(q as u8);
        }
    }
    let ple_path = dir.path().join("ple_scheduled_q8_0.bin");
    std::fs::write(&ple_path, &raw_q8).unwrap();

    let attach_q8_ple = |inner: &mut mlx_core::models::qwen4_exp::Inner| {
        let mapped = Arc::new(MappedFile::open(&ple_path).unwrap().unwrap());
        inner
            .decoder
            .weights
            .mapped_files
            .insert(ple_path.clone(), mapped);
        inner.decoder.weights.banks.remove(PLE_KEY);
        let desc = inner
            .decoder
            .weights
            .tensors
            .get_mut(PLE_KEY)
            .expect("fixture must contain PLE tensor");
        desc.path = ple_path.clone();
        desc.offset = 0;
        desc.bytes = raw_q8.len() as u64;
        desc.encoding = Encoding::Gguf(GgufTensorType::Q8_0);
        assert!(
            inner.decoder.weights.can_direct_inline(PLE_KEY),
            "Q8_0 GGUF PLE table must enable direct inline PlePool"
        );
    };

    let mut ref_inner = open_direct_metal_inner(&gguf_path, 16);
    let mut async_inner = open_direct_metal_inner(&gguf_path, 16);
    ref_inner.decoder.prefill_chunk_size = 16;
    async_inner.decoder.prefill_chunk_size = 16;
    attach_q8_ple(&mut ref_inner);
    attach_q8_ple(&mut async_inner);

    let all_tokens: Vec<u32> = (0..32).map(|k| (k * 7 + 5) % 61 + 1).collect();
    let decode_prompt: Vec<u32> = vec![3, 9, 5, 11];
    let per_tok = async_inner.decoder.config.ngram_size.saturating_sub(1)
        * async_inner.decoder.config.heads_per_ngram;
    assert!(
        per_tok > 0,
        "fixture must configure positive PLE rows/token"
    );

    // Ground-truth non-speculative reference logits over the same two 16-token chunks.
    {
        let adapter = ref_inner.decoder.paged.as_mut().unwrap();
        adapter.reset_for_new_request(1).unwrap();
    }
    let _ = ref_inner
        .decoder
        .prefill_chunk(&all_tokens[..16], None, false)
        .unwrap();
    let ref_logits = ref_inner
        .decoder
        .prefill_chunk(&all_tokens[16..], None, true)
        .unwrap();
    let ref_vals = f32s(&ref_logits);
    {
        let adapter = ref_inner.decoder.paged.as_mut().unwrap();
        paged::drain_paged_writes_before_release(adapter);
        adapter.release_request().unwrap();
    }
    ref_inner.decoder.reset();

    // Open live decoding peer `seq = 2` so decode waves genuinely park/activate rows.
    async_inner.scheduled_turn_opened(2);
    async_inner.activate_paged_seq(2).unwrap();
    let prefix2 = async_inner
        .prime_prefix_state(&decode_prompt, false, 32, &[], 0)
        .unwrap();
    let decode_init = async_inner
        .run_scheduled_prefill_pass(
            2,
            &decode_prompt,
            &prefix2,
            0,
            decode_prompt.len(),
            stream,
            true,
            None,
        )
        .unwrap();
    assert!(matches!(decode_init, ScheduledPrefillPass::Done(Some(_))));
    assert_eq!(async_inner.decoder.scheduled_chunk_ple_owner(), None);

    // Open prefill sequence `seq = 1` and switch active row back to decoding peer `seq = 2`.
    async_inner.scheduled_turn_opened(1);
    async_inner.activate_paged_seq(1).unwrap();
    let prefix1 = async_inner
        .prime_prefix_state(&all_tokens, false, 32, &[], 0)
        .unwrap();
    async_inner.activate_paged_seq(2).unwrap();

    // 1. Single-token pre-arm is a no-op; multi-token pre-arm arms Chunk 0 on `seq = 1`.
    async_inner.prearm_scheduled_prefill_ple(1, &all_tokens, 0, 1);
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        None,
        "single-token slice must not arm scheduled_chunk_ple"
    );

    let lookups_prearm = async_inner.decoder.weights.lookup.lookups();
    async_inner.prearm_scheduled_prefill_ple(1, &all_tokens, 0, 16);
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        Some(1),
        "prearm_scheduled_prefill_ple must arm Chunk 0 for seq 1"
    );
    assert!(
        !async_inner.decoder.has_next_chunk_ple(),
        "pre-armed batch must live in scheduled_chunk_ple, not decoder.next_chunk_ple"
    );
    assert_eq!(
        async_inner.decoder.weights.lookup.lookups(),
        lookups_prearm,
        "speculative pre-arm must not inflate finished lookup telemetry before consumption"
    );

    // Idempotency across repeated calls (simulating multi-step `decode_debt` waves).
    async_inner.prearm_scheduled_prefill_ple(1, &all_tokens, 0, 16);
    assert_eq!(async_inner.decoder.scheduled_chunk_ple_owner(), Some(1));
    assert_eq!(async_inner.decoder.weights.lookup.lookups(), lookups_prearm);

    // 2. Survival across `park_row` + `activate_row` + batched decode wave on `seq = 2`.
    async_inner.park_active_scheduled_recurrent().unwrap();
    let _ = async_inner
        .run_paged_decode_step_batched(&[(2, 7)])
        .unwrap();
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        Some(1),
        "pre-armed Chunk 0 PLE must survive interleaved decode park/activate/restore_state"
    );

    // 3. Budgeted GGUF Slice 0 Pass 1 (Layers 0..3): consumes Layer 1 from pre-armed
    //    Chunk 0, pauses at Layer 3, and preserves Layer 5 of Chunk 0 across the pause.
    let lookups_before_p0_1 = async_inner.decoder.weights.lookup.lookups();
    let pass0_1 = async_inner
        .run_scheduled_prefill_pass(1, &all_tokens, &prefix1, 0, 16, stream, true, Some(0.0001))
        .unwrap();
    assert!(
        matches!(pass0_1, ScheduledPrefillPass::Paused),
        "tiny budget must pause Slice 0 at full-attention Layer 3"
    );
    assert!(async_inner.prefill_runs.contains_key(&1));
    assert_eq!(
        async_inner.decoder.weights.lookup.lookups() - lookups_before_p0_1,
        (16 + 16 * per_tok) as u64,
        "Slice 0 Pass 1 must finish exactly 16 token_embd + Layer 1 PLE rows"
    );
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        Some(1),
        "remaining PLE layer (Layer 5) of paused Chunk 0 must be preserved in scheduled_chunk_ple"
    );
    assert!(!async_inner.decoder.has_next_chunk_ple());

    // Calling pre-arm while `seq = 1` has a paused `ResumablePrefill` must be a no-op.
    async_inner.prearm_scheduled_prefill_ple(1, &all_tokens, 0, 16);
    assert_eq!(async_inner.decoder.scheduled_chunk_ple_owner(), Some(1));

    // Interleaved decode wave on `seq = 2` while `seq = 1` is paused mid-layer.
    let _ = async_inner
        .run_paged_decode_step_batched(&[(2, 11)])
        .unwrap();
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        Some(1),
        "paused Chunk 0 PLE must survive interleaved decode wave"
    );

    // 4. Budgeted GGUF Slice 0 Pass 2 (Layers 4..7): consumes preserved Layer 5,
    //    arms Chunk 1 (`[16..32)`) on GGUF despite `budgeted == true`, and lifts
    //    Chunk 1 into `scheduled_chunk_ple`.
    let lookups_before_p0_2 = async_inner.decoder.weights.lookup.lookups();
    let pass0_2 = async_inner
        .run_scheduled_prefill_pass(1, &all_tokens, &prefix1, 0, 16, stream, false, Some(0.0001))
        .unwrap();
    assert!(matches!(pass0_2, ScheduledPrefillPass::Done(None)));
    assert!(!async_inner.prefill_runs.contains_key(&1));
    assert_eq!(
        async_inner.decoder.weights.lookup.lookups() - lookups_before_p0_2,
        (16 * per_tok) as u64,
        "Slice 0 Pass 2 must finish exactly Layer 5 PLE rows"
    );
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        Some(1),
        "budgeted GGUF Slice 0 Done must lift armed Chunk 1 PLE into scheduled_chunk_ple"
    );
    assert!(!async_inner.decoder.has_next_chunk_ple());

    // Interleaved decode wave between Slice 0 and Slice 1 must preserve Chunk 1 PLE.
    let _ = async_inner
        .run_paged_decode_step_batched(&[(2, 13)])
        .unwrap();
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        Some(1),
        "armed Chunk 1 PLE must survive interleaved decode between slices"
    );

    // 5. Budgeted GGUF Slice 1 (`[16..32)`): consumes Chunk 1, pauses, survives decode,
    //    finishes with matching logits, and leaves `scheduled_chunk_ple` empty.
    let lookups_before_p1_1 = async_inner.decoder.weights.lookup.lookups();
    let pass1_1 = async_inner
        .run_scheduled_prefill_pass(
            1,
            &all_tokens,
            &prefix1,
            16,
            32,
            stream,
            false,
            Some(0.0001),
        )
        .unwrap();
    assert!(matches!(pass1_1, ScheduledPrefillPass::Paused));
    assert_eq!(
        async_inner.decoder.weights.lookup.lookups() - lookups_before_p1_1,
        (16 + 16 * per_tok) as u64
    );
    assert_eq!(async_inner.decoder.scheduled_chunk_ple_owner(), Some(1));

    let _ = async_inner
        .run_paged_decode_step_batched(&[(2, 17)])
        .unwrap();
    assert_eq!(async_inner.decoder.scheduled_chunk_ple_owner(), Some(1));

    let lookups_before_p1_2 = async_inner.decoder.weights.lookup.lookups();
    let pass1_2 = async_inner
        .run_scheduled_prefill_pass(
            1,
            &all_tokens,
            &prefix1,
            16,
            32,
            stream,
            false,
            Some(0.0001),
        )
        .unwrap();
    let got_logits = match pass1_2 {
        ScheduledPrefillPass::Done(Some(logits)) => logits,
        ScheduledPrefillPass::Done(None) => panic!("final budgeted Slice 1 pass must yield logits"),
        ScheduledPrefillPass::Paused => {
            panic!("final budgeted Slice 1 pass must finish after Layer 3 pause")
        }
    };
    assert_eq!(
        async_inner.decoder.weights.lookup.lookups() - lookups_before_p1_2,
        (16 * per_tok) as u64
    );
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        None,
        "final prefill slice must clear scheduled_chunk_ple"
    );
    assert!(!async_inner.decoder.has_next_chunk_ple());

    let got_vals = f32s(&got_logits);
    assert_eq!(got_vals.len(), ref_vals.len());
    let max_err = got_vals
        .iter()
        .zip(&ref_vals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 2e-2,
        "pre-armed budgeted GGUF resumable prefill drifted vs reference: max_err={max_err}"
    );

    // 6. Lifecycle cleanup + peer-teardown isolation:
    //    Releasing/preempting `seq = 2` (even while `active_seq == Some(2)`,
    //    which invokes `decoder.reset()`) must NOT clobber `seq = 1`'s armed
    //    `scheduled_chunk_ple`; tearing down `seq = 1` or resetting caches must clear it.
    async_inner.activate_paged_seq(2).unwrap();
    async_inner.prearm_scheduled_prefill_ple(1, &all_tokens, 0, 16);
    assert_eq!(async_inner.decoder.scheduled_chunk_ple_owner(), Some(1));

    async_inner
        .preempt_scheduled_cache(2, 0, PreemptionMode::Recompute)
        .unwrap();
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        Some(1),
        "preempting peer seq 2 must not clear seq 1's scheduled_chunk_ple"
    );
    async_inner.scheduled_turn_closed(2);
    async_inner.release_scheduled_recurrent_for(2);
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        Some(1),
        "peer seq 2 recurrent release + decoder.reset() must preserve seq 1's scheduled_chunk_ple"
    );

    // Preempting owner `seq = 1` clears it.
    async_inner
        .preempt_scheduled_cache(1, 0, PreemptionMode::Recompute)
        .unwrap();
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        None,
        "preempt_scheduled_cache(1) must clear seq 1's scheduled_chunk_ple"
    );

    // `release_scheduled_cache(1)` clears it.
    async_inner.prearm_scheduled_prefill_ple(1, &all_tokens, 0, 16);
    assert_eq!(async_inner.decoder.scheduled_chunk_ple_owner(), Some(1));
    async_inner.release_scheduled_cache(1).unwrap();
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        None,
        "release_scheduled_cache(1) must clear seq 1's scheduled_chunk_ple"
    );

    // `release_scheduled_recurrent_for(1)` clears it.
    async_inner.prearm_scheduled_prefill_ple(1, &all_tokens, 0, 16);
    assert_eq!(async_inner.decoder.scheduled_chunk_ple_owner(), Some(1));
    async_inner.release_scheduled_recurrent_for(1);
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        None,
        "release_scheduled_recurrent_for(1) must clear seq 1's scheduled_chunk_ple"
    );

    // `abort_paged_turn()` clears the active sequence's armed batch.
    async_inner.activate_paged_seq(1).unwrap();
    async_inner.prearm_scheduled_prefill_ple(1, &all_tokens, 0, 16);
    assert_eq!(async_inner.decoder.scheduled_chunk_ple_owner(), Some(1));
    async_inner.abort_paged_turn();
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        None,
        "abort_paged_turn() must clear active seq's scheduled_chunk_ple"
    );

    // `reset_caches(ResetScope::Command)` unconditionally clears it.
    async_inner.scheduled_turn_closed(1);
    async_inner.prearm_scheduled_prefill_ple(1, &all_tokens, 0, 16);
    assert_eq!(async_inner.decoder.scheduled_chunk_ple_owner(), Some(1));
    async_inner.reset_caches(ResetScope::Command).unwrap();
    assert_eq!(
        async_inner.decoder.scheduled_chunk_ple_owner(),
        None,
        "reset_caches(ResetScope::Command) must clear scheduled_chunk_ple"
    );
}

/// Regression test for DirectIdentity resumable prefill pause checked completion:
/// a post-eval GPU stream fault during `qwen4::prefill::pause::sync` on a
/// Metal `DirectIdentity` pass must fail closed BEFORE marking paged pool
/// writes submitted or saving a `Paused` `ResumablePrefill` checkpoint.
#[test]
fn clef2_direct_identity_resumable_prefill_pause_checks_gpu_sync() {
    use super::support::TempDir;
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use mlx_core::stream::{DeviceType, Stream};
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType};
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let _host = memory::scoped_fixture_host();
    let (_base_dir, base_gguf) = build_metal_single_pass_fixture();
    // Re-quantize `ffn_{gate,up}_exps.weight` (`H = 256`) to `Q4_K` so
    // `fused_bank_modes` and `prefill_device_slots_ready` are genuinely true.
    let parsed = mlx_core::utils::gguf::parse_gguf(&base_gguf).unwrap();
    let raw_file = std::fs::read(&base_gguf).unwrap();
    let mut seed: u64 = 0x4B00_D1CE_2026_0019;
    let mut next_u64 = || -> u64 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut q4_k_bytes = |rows: usize, cols: usize| -> Vec<u8> {
        assert!(cols.is_multiple_of(256));
        let blocks = rows * (cols / 256);
        let mut out = Vec::with_capacity(blocks * 144);
        for _ in 0..blocks {
            let d = half::f16::from_f32(0.004 + ((next_u64() & 0xFF) as f32) * 1e-5);
            let dmin = half::f16::from_f32(0.001 + ((next_u64() & 0xFF) as f32) * 5e-6);
            out.extend_from_slice(&d.to_bits().to_le_bytes());
            out.extend_from_slice(&dmin.to_bits().to_le_bytes());
            for _ in 0..12 {
                out.push(((next_u64() % 15) as u8) + 1);
            }
            for _ in 0..128 {
                out.push((next_u64() & 0xFF) as u8);
            }
        }
        out
    };
    let mut owned_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    for t in &parsed.tensors {
        let start = (parsed.data_offset + t.offset) as usize;
        let len = t.data_size().unwrap() as usize;
        if t.name.ends_with(".ffn_gate_exps.weight") || t.name.ends_with(".ffn_up_exps.weight") {
            let cols = t.dims[0] as usize;
            let rows = t.dims[1..].iter().map(|&d| d as usize).product::<usize>();
            owned_tensors.push((
                t.name.clone(),
                t.dims.clone(),
                GgufTensorType::Q4K,
                q4_k_bytes(rows, cols),
            ));
        } else {
            owned_tensors.push((
                t.name.clone(),
                t.dims.clone(),
                t.tensor_type,
                raw_file[start..start + len].to_vec(),
            ));
        }
    }
    let meta_refs: Vec<(&str, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned_tensors
        .iter()
        .map(|(n, d, ty, b)| (n.as_str(), d.as_slice(), *ty, b.as_slice()))
        .collect();
    let dir = TempDir::new("qwen4-clef2-direct-id-pause-sync");
    let gguf_path = dir.path().join("model.gguf");
    std::fs::write(&gguf_path, build_minimal_gguf(&meta_refs, &tensor_refs)).unwrap();

    let mut inner = open_direct_metal_inner(&gguf_path, 16);
    inner.decoder.prefill_chunk_size = 16;
    let layers = inner.decoder.config.num_hidden_layers;
    assert!(
        inner.decoder.weights.direct_identity_ready(layers)
            && !inner.decoder.weights.direct_fill_pending()
            && inner.decoder.weights.prefill_device_slots_ready(layers),
        "fixture must exercise DirectIdentity resumable prefill path"
    );

    let tokens: Vec<u32> = (0..16).map(|k| (k * 7 + 3) % 61 + 1).collect();

    // 1. Direct `begin_resumable_prefill_pass` must catch the injected
    //    `qwen4::prefill::pause::sync` error BEFORE `mark_pending_pool_writes_submitted`.
    {
        let adapter = inner.decoder.paged.as_mut().unwrap();
        adapter.reset_for_new_request(1).unwrap();
    }
    let direct_err = {
        let _fail_sync = mlx_core::array::fail_native_call_at(
            "qwen4::prefill::pause::sync",
            "injected_direct_identity_pause_sync_fault",
        );
        inner
            .decoder
            .begin_resumable_prefill_pass(&tokens, &[], true, 0.0001)
            .err()
            .expect("DirectIdentity pause must invoke checked GPU sync and fail closed")
    };
    assert!(
        direct_err
            .reason
            .contains("injected_direct_identity_pause_sync_fault"),
        "unexpected DirectIdentity pause error: {}",
        direct_err.reason
    );
    // Error cleanup in `step_resumable_prefill_pass` drains and discards dirty
    // pool writes and resets the decoder rather than returning `Paused`.
    let has_pending_pool_writes = {
        let adapter = inner.decoder.paged.as_ref().unwrap();
        (0..layers as u32).any(|l| !adapter.pending_pool_write_arrays(l).is_empty())
    };
    assert!(
        !has_pending_pool_writes,
        "failed pause::sync error path must discard dirty paged pool writes"
    );
    assert!(inner.decoder.history.is_empty());
    {
        let adapter = inner.decoder.paged.as_mut().unwrap();
        adapter.release_request().unwrap();
    }

    // 2. Scheduled `run_scheduled_prefill_pass` must propagate the fault,
    //    never persist a paused checkpoint in `prefill_runs`, and clear any
    //    speculative `scheduled_chunk_ple`.
    let stream = Stream::default(DeviceType::Gpu);
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner
        .prime_prefix_state(&tokens, false, 32, &[], 0)
        .unwrap();
    let sched_err = {
        let _fail_sync = mlx_core::array::fail_native_call_at(
            "qwen4::prefill::pause::sync",
            "injected_direct_identity_pause_sync_fault",
        );
        inner
            .run_scheduled_prefill_pass(
                1,
                &tokens,
                &prefix,
                0,
                tokens.len(),
                stream,
                true,
                Some(0.0001),
            )
            .err()
            .expect("scheduled DirectIdentity pause must fail closed on pause::sync fault")
    };
    assert!(
        sched_err
            .reason
            .contains("injected_direct_identity_pause_sync_fault"),
        "unexpected scheduled pause error: {}",
        sched_err.reason
    );
    assert!(
        !inner.prefill_runs.contains_key(&1),
        "failed pause::sync must never save a Paused ResumablePrefill checkpoint"
    );
    assert_eq!(inner.decoder.scheduled_chunk_ple_owner(), None);
    assert!(!inner.decoder.has_next_chunk_ple());

    inner.scheduled_turn_closed(1);
    inner.release_scheduled_cache(1).unwrap();
    inner.release_scheduled_recurrent_for(1);
}

#[test]
fn clef2_plan_pool_initial_blocks_headroom_and_fallback() {
    use mlx_core::models::qwen4_exp::clef::plan_clef2_pool_initial_blocks;

    // 16K BF16 Clef-2: 512 blocks of ~640 KiB each (~80 MiB for 128 blocks),
    // plus `RESTORE_STAGING_BYTES` (64 MiB on macOS, 0 elsewhere) charged by
    // `coordinator().register_pool(...)`.
    let max_blocks = 512u32;
    let bpb = 655_360u64;
    let staging = mlx_paged_attn::RESTORE_STAGING_BYTES;

    // Ample headroom caps at the 128-block desired upfront runway.
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, staging + (256 << 20)),
        Some(128)
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, staging + 128 * bpb),
        Some(128)
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, staging + 128 * bpb - 1),
        Some(127)
    );

    // Moderate headroom steps down smoothly within 16..=128.
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, staging + 50 * bpb),
        Some(50)
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, staging + 50 * bpb + (bpb - 1)),
        Some(50)
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, staging + 16 * bpb),
        Some(16)
    );

    // Below minimum useful runway (16 blocks + staging) falls back cleanly to flat KV (`None`).
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, staging + 16 * bpb - 1),
        None
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, staging),
        None
    );
    assert_eq!(plan_clef2_pool_initial_blocks(max_blocks, bpb, 0), None);

    // Tight headroom where pages alone fit without `RESTORE_STAGING_BYTES` (64 MiB on macOS):
    // - 16 blocks (~10 MiB) or 110 blocks (~68.75 MiB) cover >=16 pages alone, but after
    //   subtracting 64 MiB staging leave <16 blocks -> must return `None` (flat KV fallback).
    // - 128 blocks (~80 MiB) cover 128 pages alone, but after subtracting 64 MiB staging
    //   leave ~16 MiB (25 blocks) -> must step down to 25 blocks instead of 128.
    if staging > 0 {
        assert_eq!(
            plan_clef2_pool_initial_blocks(max_blocks, bpb, 16 * bpb),
            None,
            "headroom covering 16 pages without RESTORE_STAGING_BYTES must fall back to flat KV"
        );
        assert_eq!(
            plan_clef2_pool_initial_blocks(max_blocks, bpb, 110 * bpb),
            None,
            "headroom covering 110 pages alone but <16 pages after RESTORE_STAGING_BYTES must fall back to flat KV"
        );
        let expected_after_staging = ((128 * bpb).saturating_sub(staging) / bpb) as u32;
        assert!(
            (16..128).contains(&expected_after_staging),
            "expected step-down block count in 16..128, got {expected_after_staging}"
        );
        assert_eq!(
            plan_clef2_pool_initial_blocks(max_blocks, bpb, 128 * bpb),
            Some(expected_after_staging),
            "headroom covering 128 pages without RESTORE_STAGING_BYTES must step down for staging"
        );
    }

    // Small `max_blocks < 16` clamps both desired and min_runway to `max_blocks`.
    assert_eq!(
        plan_clef2_pool_initial_blocks(8, bpb, staging + 128 * bpb),
        Some(8)
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(8, bpb, staging + 8 * bpb),
        Some(8)
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(8, bpb, staging + 8 * bpb - 1),
        None
    );

    // Degenerate zero/overflow inputs never panic and fall back to `None`.
    assert_eq!(
        plan_clef2_pool_initial_blocks(0, bpb, staging + (256 << 20)),
        None
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, 0, staging + (256 << 20)),
        None
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, u64::MAX / 2, u64::MAX),
        None
    );
}

#[test]
fn clef2_paged_pool_eligible_requires_bf16_and_native_metal_tiled_qsa() {
    use mlx_core::kernels::qwen4::metal::sparse_qsa_prefill_supported;
    use mlx_core::models::qwen4_exp::{clef::clef2_paged_pool_eligible, flash_next_config};

    let mut c35b = compact_35b_config();
    c35b.kv_format = KvFormat::Bf16;
    c35b.activation_bf16 = true;

    let mut c_fn = flash_next_config();
    c_fn.kv_format = KvFormat::Bf16;
    c_fn.activation_bf16 = true;

    let metal_only =
        mlx_core::accelerator::host_has_metal() && !mlx_core::accelerator::cuda_ops_available();
    let cuda_ok_35b = !mlx_core::accelerator::host_has_metal()
        && mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled()
        && mlx_core::models::qwen4_exp::paged_backend_enabled_for_config(&c35b);
    let cuda_ok_fn = !mlx_core::accelerator::host_has_metal()
        && mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled()
        && mlx_core::models::qwen4_exp::paged_backend_enabled_for_config(&c_fn);

    // Pin native Metal tiled QSA support to `true` for deterministic policy checks:
    // every negative gate must fail even when native kernels are present, and the
    // positive Metal/CUDA checks must match host capabilities.
    memory::with_metal_qsa_native_supported(Some(true), || {
        // FP16 / FP32 checkpoints (`activation_bf16 == false` or `embedding_is_bf16 == false`)
        // must stay on flat KV so activations/KV are never silently rounded to BF16.
        assert!(
            !clef2_paged_pool_eligible(&c35b, false),
            "non-BF16 embedding must not attach BF16 paged pool"
        );
        {
            let mut non_bf16_act = c35b.clone();
            non_bf16_act.activation_bf16 = false;
            assert!(
                !clef2_paged_pool_eligible(&non_bf16_act, true),
                "activation_bf16 == false must not attach BF16 paged pool"
            );
            assert!(!clef2_paged_pool_eligible(&non_bf16_act, false));
        }

        // Non-BF16 KV formats are rejected by Clef-2's BF16 paged pool gate.
        for fmt in [KvFormat::Int8, KvFormat::Nvfp4] {
            let mut c = c35b.clone();
            c.kv_format = fmt;
            assert!(
                !clef2_paged_pool_eligible(&c, true),
                "non-BF16 kv_format ({fmt:?}) must not attach Clef-2 BF16 paged pool"
            );
        }

        // Non-tiled head/indexer geometries must stay on flat KV because tiled
        // QSA would not fire for them.
        for (label, mutate) in [
            (
                "num_attention_heads=8",
                (|c: &mut mlx_core::models::qwen4_exp::config::Config| c.num_attention_heads = 8)
                    as fn(&mut mlx_core::models::qwen4_exp::config::Config),
            ),
            ("num_key_value_heads=4", |c| c.num_key_value_heads = 4),
            ("head_dim=128", |c| c.head_dim = 128),
            ("indexer_compress_ratio=8", |c| c.indexer_compress_ratio = 8),
            ("indexer_n_heads=2", |c| c.indexer_n_heads = 2),
            ("indexer_head_dim=64", |c| c.indexer_head_dim = 64),
        ] {
            let mut c = c35b.clone();
            mutate(&mut c);
            assert!(
                !clef2_paged_pool_eligible(&c, true),
                "unsupported tiled QSA geometry ({label}) must not attach Clef-2 paged pool"
            );
        }

        // BF16 Qwen4-35B (16H) and Flash-Next (24H) geometry on Metal or CUDA SM 8.0+.
        assert_eq!(
            clef2_paged_pool_eligible(&c35b, true),
            metal_only || cuda_ok_35b,
            "BF16 Qwen4-35B geometry with native Metal support pinned true must match metal_only || cuda_ok_35b"
        );
        assert_eq!(
            clef2_paged_pool_eligible(&c_fn, true),
            metal_only || cuda_ok_fn,
            "BF16 Flash-Next geometry with native Metal support pinned true must match metal_only || cuda_ok_fn"
        );
    });

    // Native Metal tiled QSA unavailable -> Metal stays on flat KV, while CUDA SM 8.0+
    // remains eligible via its native CUDA paged BF16 QSA path.
    memory::with_metal_qsa_native_supported(Some(false), || {
        assert_eq!(
            clef2_paged_pool_eligible(&c35b, true),
            cuda_ok_35b,
            "missing native Metal tiled QSA must stay on flat KV on Metal while remaining eligible on CUDA SM 8.0+ (35B)"
        );
        assert_eq!(
            clef2_paged_pool_eligible(&c_fn, true),
            cuda_ok_fn,
            "missing native Metal tiled QSA must stay on flat KV on Metal while remaining eligible on CUDA SM 8.0+ (Flash-Next)"
        );
    });

    // Live (un-overridden) host check must match actual kernel capability.
    let live_native_35b = sparse_qsa_prefill_supported(c35b.num_attention_heads as i32, false);
    let live_native_fn = sparse_qsa_prefill_supported(c_fn.num_attention_heads as i32, false);
    assert_eq!(
        clef2_paged_pool_eligible(&c35b, true),
        (metal_only && live_native_35b) || cuda_ok_35b,
        "live BF16 Qwen4-35B eligibility must match (metal_only && live_native_35b) || cuda_ok_35b"
    );
    assert_eq!(
        clef2_paged_pool_eligible(&c_fn, true),
        (metal_only && live_native_fn) || cuda_ok_fn,
        "live BF16 Flash-Next eligibility must match (metal_only && live_native_fn) || cuda_ok_fn"
    );
}

/// Verify Clef-2 pre-reserves prompt pages up front, drops both the physical
/// paged pool and its `PoolCacheLimitGuard` coordinator reservation BEFORE
/// running flat-KV fallback on a real tight-ceiling grow refusal, and resets
/// `decoder.caches` BEFORE invoking `on_hidden` (head scoring) on both flat
/// fallback and paged success:
/// 1. Real tight-ceiling grow refusal on a materially sized 4-block pool
///    (max 16 blocks) with registered `PoolCacheLimitGuard` drops `decoder.paged`,
///    unregisters the pool from `coordinator()`, resets `decoder.caches` before
///    `on_hidden`, and matches flat reference parity (`max_err < 1e-4`).
/// 2. Subsequent request runs cleanly on flat KV with exact single-pass parity.
/// 3. Error inside `on_hidden` and mid-prefill error during flat fallback leave
///    `decoder.paged` and `pool_guard` dropped and `decoder.caches` empty.
/// 4. Normal paged grow success on a fresh 4-block / 16-max pool with ample
///    ceiling grows up front, updates coordinator bytes, resets non-paged
///    `decoder.caches` before `on_hidden`, releases all paged blocks with 0
///    leaks (on both `Ok` and `on_hidden` `Err`), and matches reference parity.
#[test]
fn clef2_prefill_decision_paged_grow_refusal_releases_pool_and_resets_before_head() {
    use mlx_core::cache_limit::{PoolCacheLimitGuard, coordinator};
    use mlx_core::engine::memory_plan::{ContextBounds, LanePlan, PoolPlan};
    use mlx_core::models::qwen4_exp::{
        clef::prefill_decision_with_paged_fallback_for_test, load_plan,
    };

    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let mut inner = open_direct_metal_inner(&gguf_path, 32);
    inner.decoder.prefill_window_pin = None;
    let config = (*inner.decoder.config).clone();

    // 160 tokens = 5 blocks (> 4 initial blocks, > indexer_budget 64, <= ctx 512).
    let tokens_160: Vec<u32> = (1u32..=160).map(|t| (t * 7 + 3) % 61 + 1).collect();
    let tokens_64: Vec<u32> = (1u32..=64).map(|t| (t * 5 + 1) % 61 + 1).collect();

    let compute_flat_single_ref = |decoder: &mut mlx_core::models::qwen4_exp::decoder::Decoder,
                                   tokens: &[u32]|
     -> Vec<f32> {
        decoder.paged = None;
        decoder.reset();
        decoder.prefill_chunk_size = tokens.len().max(128);
        let _ = decoder.prefill_chunk(tokens, None, false).unwrap();
        let ref_stream =
            MxArray::concatenate_many(decoder.last_chunk_hidden.iter().collect(), Some(1)).unwrap();
        let ref_mixed = decoder
            .hyper_rows(
                &ref_stream,
                "hyper_connection_mixer",
                "output_hc",
                false,
                None,
            )
            .unwrap()
            .0;
        MxArray::eval_arrays(&[&ref_mixed]).unwrap();
        let vals = f32s(&ref_mixed);
        decoder.reset();
        vals
    };

    let ref_single_160 = compute_flat_single_ref(&mut inner.decoder, &tokens_160);
    let ref_single_64 = compute_flat_single_ref(&mut inner.decoder, &tokens_64);

    // Exact multi-chunk flat reference (`prefill_chunk_size = 64` -> chunks 64 + 64 + 32)
    // and proof that multi-chunk `prefill_decision` genuinely populates `decoder.caches`
    // before `decoder.reset()` runs.
    let ref_flat_160_multichunk = {
        inner.decoder.paged = None;
        inner.decoder.reset();
        inner.decoder.prefill_chunk_size = 64;
        let out = inner
            .decoder
            .prefill_decision_for_test(&tokens_160)
            .unwrap();
        let populated_caches = inner
            .decoder
            .caches
            .iter()
            .any(|c| c.arrays().next().is_some());
        assert!(
            populated_caches,
            "multi-chunk flat prefill_decision must populate decoder.caches before reset"
        );
        MxArray::eval_arrays(&[&out]).unwrap();
        let vals = f32s(&out);
        inner.decoder.reset();
        vals
    };

    let assert_caches_reset = |decoder: &mlx_core::models::qwen4_exp::decoder::Decoder,
                               ctx: &str| {
        for (layer, cache) in decoder.caches.iter().enumerate() {
            assert!(
                cache.arrays().next().is_none(),
                "{ctx}: layer {layer} must have no flat KV / index_k / GDN / PLE arrays"
            );
            assert_eq!(
                cache.history_shape(),
                (0, 0, 0),
                "{ctx}: layer {layer} history_shape must be cleared"
            );
            assert!(
                matches!(cache.gdn_state(), (None, None)),
                "{ctx}: layer {layer} GDN state must be cleared"
            );
        }
        assert!(
            decoder.last_chunk_hidden.is_empty(),
            "{ctx}: last_chunk_hidden must be cleared"
        );
        assert!(decoder.history.is_empty(), "{ctx}: history must be cleared");
        assert!(
            !decoder.has_next_chunk_ple(),
            "{ctx}: next_chunk_ple must be cleared"
        );
    };

    let attach_registered_pool = |decoder: &mut mlx_core::models::qwen4_exp::decoder::Decoder,
                                  initial_blocks: u32,
                                  max_blocks: u32,
                                  ceiling: u64|
     -> (
        Option<PoolCacheLimitGuard>,
        u64,
        u64,
        std::sync::Weak<mlx_paged_attn::LayerKVPool>,
    ) {
        let layout = load_plan::flash_next_layout(&decoder.config);
        let bpb = layout.page_bytes();
        let pool_plan = PoolPlan {
            max_blocks,
            runway_blocks: initial_blocks,
            initial_blocks,
            bytes_per_block: bpb,
            lane: LanePlan {
                window: ContextBounds {
                    window: max_blocks * 32,
                    resident: max_blocks * 32,
                },
                lane_bytes: 0,
                extent_pages: u64::from(initial_blocks),
                capacity_pages: u64::from(max_blocks),
                kv_bytes: u64::from(max_blocks) * bpb,
                transient_bytes: 0,
                minimum_bytes: u64::from(initial_blocks) * bpb,
            },
            lanes: 1,
        };
        let mut adapter = paged::create(&decoder.config, &pool_plan, ceiling).unwrap();
        // On CPU-only hosts without Metal/CUDA, `load_time_pool_sizing` fails with
        // `MetalUnavailable`; allow the ample-ceiling growth case while keeping the
        // tight-ceiling refusal path completely un-overridden.
        if ceiling == u64::MAX
            && !mlx_core::accelerator::host_has_metal()
            && !mlx_core::accelerator::host_has_cuda()
        {
            adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        }
        let resident_bytes = adapter.pool_resident_bytes();
        assert!(
            resident_bytes > 0,
            "materially sized pool must hold non-zero resident bytes"
        );
        let pool_weak = Arc::downgrade(adapter.layer_kv_pool());
        let coord = coordinator();
        let guard = coord.register_pool(resident_bytes);
        let guard_id = guard.id();
        let reader_weak = pool_weak.clone();
        coord.set_pool_live_reader(
            guard_id,
            Some(Arc::new(move || {
                reader_weak.upgrade().map(|pool| pool.resident_bytes())
            })),
        );
        coord.update_pool(guard_id, resident_bytes);
        adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
            coordinator().update_pool(guard_id, bytes);
        })));
        decoder.paged = Some(adapter);
        let own_charge = resident_bytes.saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES);
        (Some(guard), guard_id, own_charge, pool_weak)
    };

    let assert_pool_clean = |decoder: &mlx_core::models::qwen4_exp::decoder::Decoder,
                             expected_total: u32,
                             ctx: &str| {
        let adapter = decoder
            .paged
            .as_ref()
            .unwrap_or_else(|| panic!("{ctx}: decoder.paged must remain attached"));
        let telem = adapter.block_telemetry().unwrap();
        assert_eq!(
            telem.total_blocks, expected_total,
            "{ctx}: unexpected total_blocks"
        );
        assert_eq!(
            telem.allocated_blocks, 0,
            "{ctx}: leaked paged blocks (allocated={}, free={}/{})",
            telem.allocated_blocks, telem.free_blocks, telem.total_blocks
        );
        assert_eq!(
            telem.free_blocks, expected_total,
            "{ctx}: free block count mismatch"
        );
        assert_eq!(
            adapter.num_allocated_blocks(),
            0,
            "{ctx}: active block_table still holds blocks"
        );
        assert!(
            adapter.active_seq_id().is_none(),
            "{ctx}: active_seq_id must be cleared after cleanup"
        );
    };

    // 1. Real tight-ceiling grow refusal on a materially sized 4-block / 16-max pool
    //    with registered PoolCacheLimitGuard: must drop both physical pool and
    //    coordinator reservation BEFORE flat prefill, and reset decoder.caches
    //    BEFORE `on_hidden` runs.
    {
        let (mut pool_guard, guard_id, own_charge, pool_weak) =
            attach_registered_pool(&mut inner.decoder, 4, 16, 1);
        assert!(pool_weak.upgrade().is_some());
        let reg_with_pool = coordinator().registered_pool_bytes();
        let reg_without_ours = coordinator().registered_pool_bytes_excluding(Some(guard_id));
        assert_eq!(
            reg_with_pool.saturating_sub(reg_without_ours),
            own_charge,
            "coordinator must charge our registered 4-block pool before fallback"
        );

        inner.decoder.prefill_chunk_size = 64;
        let got_160 = prefill_decision_with_paged_fallback_for_test(
            &mut inner.decoder,
            &mut pool_guard,
            1,
            &tokens_160,
            |dec, guard_in_cb, hidden| {
                assert!(
                    dec.paged.is_none(),
                    "physical paged pool must be dropped before flat fallback / on_hidden"
                );
                assert!(
                    pool_weak.upgrade().is_none(),
                    "LayerKVPool buffers must already be freed before on_hidden"
                );
                assert!(
                    guard_in_cb.is_none(),
                    "pool_guard must be dropped before flat fallback / on_hidden"
                );
                let reg_after = coordinator().registered_pool_bytes();
                let reg_after_without_ours =
                    coordinator().registered_pool_bytes_excluding(Some(guard_id));
                assert_eq!(
                    reg_after, reg_after_without_ours,
                    "pool_guard must be unregistered from coordinator before on_hidden"
                );
                if reg_after_without_ours == reg_without_ours {
                    assert_eq!(
                        reg_with_pool.saturating_sub(reg_after),
                        own_charge,
                        "registered_pool_bytes must drop by the released pool's bytes"
                    );
                }
                assert_caches_reset(dec, "grow_refusal_inside_on_hidden");
                MxArray::eval_arrays(&[&hidden])?;
                Ok(hidden)
            },
        )
        .unwrap();

        assert!(inner.decoder.paged.is_none());
        assert!(pool_guard.is_none());
        assert!(pool_weak.upgrade().is_none());
        assert_caches_reset(&inner.decoder, "after_grow_refusal_fallback");

        let vals_160 = f32s(&got_160);
        assert_eq!(vals_160.len(), ref_flat_160_multichunk.len());
        let max_err_exact = vals_160
            .iter()
            .zip(&ref_flat_160_multichunk)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_exact < 1e-4,
            "flat-KV fallback drifted from flat multi-chunk reference: max_err={max_err_exact}"
        );
        let max_err_single = vals_160
            .iter()
            .zip(&ref_single_160)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_single < 2e-2,
            "flat-KV fallback drifted from single-pass reference: max_err={max_err_single}"
        );

        // 2. Subsequent request runs cleanly on flat KV (no pool re-attached) with
        //    exact single-pass reference parity (`max_err < 1e-4`).
        inner.decoder.prefill_chunk_size = 128;
        let got_64 = prefill_decision_with_paged_fallback_for_test(
            &mut inner.decoder,
            &mut pool_guard,
            2,
            &tokens_64,
            |dec, guard_in_cb, hidden| {
                assert!(dec.paged.is_none());
                assert!(guard_in_cb.is_none());
                assert_caches_reset(dec, "subsequent_flat_inside_on_hidden");
                MxArray::eval_arrays(&[&hidden])?;
                Ok(hidden)
            },
        )
        .unwrap();
        let vals_64 = f32s(&got_64);
        assert_eq!(vals_64.len(), ref_single_64.len());
        let max_err_64 = vals_64
            .iter()
            .zip(&ref_single_64)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_64 < 1e-4,
            "subsequent flat-KV request drifted from single-pass reference: max_err={max_err_64}"
        );
        assert!(inner.decoder.paged.is_none());
        assert!(pool_guard.is_none());
        assert_caches_reset(&inner.decoder, "after_subsequent_flat_request");
    }

    // 3a. Error returned inside `on_hidden` after grow refusal + flat fallback leaves
    //     `decoder.paged`, `pool_guard`, and `decoder.caches` completely cleared.
    {
        let (mut pool_guard, guard_id, _own_charge, pool_weak) =
            attach_registered_pool(&mut inner.decoder, 4, 16, 1);
        inner.decoder.prefill_chunk_size = 64;
        let err: napi::Result<()> = prefill_decision_with_paged_fallback_for_test(
            &mut inner.decoder,
            &mut pool_guard,
            3,
            &tokens_160,
            |dec, guard_in_cb, _hidden| {
                assert!(dec.paged.is_none());
                assert!(guard_in_cb.is_none());
                assert!(pool_weak.upgrade().is_none());
                assert_caches_reset(dec, "on_hidden_error_before_return");
                Err(napi::Error::from_reason("injected Clef-2 head error"))
            },
        );
        assert!(err.is_err(), "injected on_hidden error must propagate");
        assert!(inner.decoder.paged.is_none());
        assert!(pool_guard.is_none());
        assert!(pool_weak.upgrade().is_none());
        assert_eq!(
            coordinator().registered_pool_bytes(),
            coordinator().registered_pool_bytes_excluding(Some(guard_id))
        );
        assert_caches_reset(&inner.decoder, "after_on_hidden_error");
    }

    // 3b. Error mid-`prefill_decision` during flat fallback (out-of-vocab token in
    //     chunk 1 after chunk 0 populated caches) leaves pool/guard dropped and
    //     defensive post-outcome `decoder.reset()` empties caches.
    {
        let (mut pool_guard, guard_id, _own_charge, pool_weak) =
            attach_registered_pool(&mut inner.decoder, 4, 16, 1);
        inner.decoder.prefill_chunk_size = 64;
        let mut bad_tokens_160 = tokens_160.clone();
        bad_tokens_160[80] = (config.vocab_size as u32) + 77;
        let err: napi::Result<()> = prefill_decision_with_paged_fallback_for_test(
            &mut inner.decoder,
            &mut pool_guard,
            4,
            &bad_tokens_160,
            |_dec, _guard_in_cb, _hidden| {
                panic!("on_hidden must not run after prefill_decision error");
            },
        );
        assert!(
            err.is_err(),
            "out-of-vocab token during flat fallback must return Err"
        );
        assert!(inner.decoder.paged.is_none());
        assert!(pool_guard.is_none());
        assert!(pool_weak.upgrade().is_none());
        assert_eq!(
            coordinator().registered_pool_bytes(),
            coordinator().registered_pool_bytes_excluding(Some(guard_id))
        );
        assert_caches_reset(&inner.decoder, "after_mid_prefill_fallback_error");
    }

    // 4. Normal paged grow success on a fresh 4-block / 16-max pool with ample ceiling
    //    and registered `PoolCacheLimitGuard`: grows up front, keeps pool & guard live,
    //    resets non-paged `decoder.caches` before `on_hidden`, releases all paged blocks
    //    with 0 leaks (on both `Ok` and `on_hidden` `Err`), and matches reference parity.
    {
        let (mut pool_guard, guard_id, initial_charge, pool_weak) =
            attach_registered_pool(&mut inner.decoder, 4, 16, u64::MAX);
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .total_blocks,
            4
        );
        inner.decoder.prefill_chunk_size = 64;
        let got_160_paged = prefill_decision_with_paged_fallback_for_test(
            &mut inner.decoder,
            &mut pool_guard,
            5,
            &tokens_160,
            |dec, guard_in_cb, hidden| {
                let adapter = dec
                    .paged
                    .as_ref()
                    .expect("paged pool must remain attached on ample-ceiling grow success");
                assert!(
                    guard_in_cb.is_some(),
                    "pool_guard must remain live on paged grow success"
                );
                assert!(pool_weak.upgrade().is_some());
                assert!(
                    adapter.num_allocated_blocks() >= 5,
                    "paged blocks must remain allocated while on_hidden evaluates hidden"
                );
                assert_caches_reset(dec, "paged_grow_success_inside_on_hidden");
                MxArray::eval_arrays(&[&hidden])?;
                Ok(hidden)
            },
        )
        .unwrap();

        assert!(inner.decoder.paged.is_some());
        assert!(pool_guard.is_some());
        let grown_adapter = inner.decoder.paged.as_ref().unwrap();
        let grown_total = grown_adapter.block_telemetry().unwrap().total_blocks;
        assert!(
            grown_total >= 5,
            "pool should have grown to at least 5 blocks (got {grown_total})"
        );
        let grown_charge = grown_adapter
            .pool_resident_bytes()
            .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES);
        assert!(
            grown_charge > initial_charge,
            "grown pool resident bytes ({grown_charge}) must exceed initial ({initial_charge})"
        );
        let coord_charge = coordinator()
            .registered_pool_bytes()
            .saturating_sub(coordinator().registered_pool_bytes_excluding(Some(guard_id)));
        assert_eq!(
            coord_charge, grown_charge,
            "coordinator must reflect grown pool's resident bytes via growth notifier"
        );
        assert_pool_clean(&inner.decoder, grown_total, "after_grown_paged_request");
        assert_caches_reset(&inner.decoder, "after_grown_paged_request");

        let vals_160_paged = f32s(&got_160_paged);
        assert_eq!(vals_160_paged.len(), ref_single_160.len());
        let max_err_paged = vals_160_paged
            .iter()
            .zip(&ref_single_160)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_paged < 2e-2,
            "grown paged request drifted from reference: max_err={max_err_paged}"
        );

        // Error inside `on_hidden` on the grown paged pool releases all blocks with 0 leaks
        // while keeping the healthy pool and `pool_guard` attached.
        let paged_err: napi::Result<()> = prefill_decision_with_paged_fallback_for_test(
            &mut inner.decoder,
            &mut pool_guard,
            6,
            &tokens_160,
            |dec, guard_in_cb, _hidden| {
                assert!(dec.paged.is_some());
                assert!(guard_in_cb.is_some());
                assert_caches_reset(dec, "paged_on_hidden_error");
                Err(napi::Error::from_reason("injected paged head error"))
            },
        );
        assert!(paged_err.is_err());
        assert!(pool_guard.is_some());
        assert_pool_clean(&inner.decoder, grown_total, "after_paged_on_hidden_error");
        assert_caches_reset(&inner.decoder, "after_paged_on_hidden_error");

        // Drop physical pool before guard so teardown matches `State::drop` ordering.
        inner.decoder.paged = None;
        drop(pool_guard);
        assert!(pool_weak.upgrade().is_none());
    }
}

/// Verify multimodal (`has_media_rope() == true`) prefill chunk windows on CUDA
/// SM 8.0+ stay tiled (`>= 1024`) for both flat KV (`prefill_decision_window`)
/// and paged BF16 QSA (`prefill_rows_at` + `prefill_decision_window`), and that
/// `cuda_media_tiled_qsa_eligible()` fires when a BF16 paged pool is attached.
#[test]
fn clef2_prefill_decision_window_cuda_paged_and_flat_multimodal() {
    use mlx_core::array::DType;

    if !mlx_core::models::qwen4_exp::cuda_paged_qsa_sm_supported()
        || !mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled()
    {
        return;
    }

    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let mut inner = open_direct_metal_inner(&gguf_path, 4096);
    {
        let c = compact_35b_config();
        let cfg = Arc::make_mut(&mut inner.decoder.config);
        cfg.hidden_size = c.hidden_size;
        cfg.num_hidden_layers = c.num_hidden_layers;
        cfg.num_attention_heads = c.num_attention_heads;
        cfg.num_key_value_heads = c.num_key_value_heads;
        cfg.head_dim = c.head_dim;
        cfg.num_experts = c.num_experts;
        cfg.num_experts_per_tok = c.num_experts_per_tok;
        cfg.moe_intermediate_size = c.moe_intermediate_size;
        cfg.shared_expert_intermediate_size = c.shared_expert_intermediate_size;
        cfg.linear_num_value_heads = c.linear_num_value_heads;
        cfg.ple_embed_dim = c.ple_embed_dim;
        cfg.indexer_budget = c.indexer_budget;
        cfg.indexer_compress_ratio = c.indexer_compress_ratio;
        cfg.indexer_n_heads = c.indexer_n_heads;
        cfg.indexer_head_dim = c.indexer_head_dim;
        cfg.kv_format = KvFormat::Bf16;
        cfg.activation_bf16 = true;
        cfg.max_position_embeddings = 16_384;
    }
    let cfg = (*inner.decoder.config).clone();
    inner.decoder.prefill_window_pin = None;
    inner.decoder.prefill_chunk_size = 4096;
    // Budget comfortably covering 1024-row tiled scratch while rejecting FP32 non-tiled collapse.
    let tiled_1024_scratch = memory::prefill_scratch_with_tiled(&cfg, 1024, 8192, true);
    inner.decoder.host_prefill_scratch = Some(tiled_1024_scratch);
    inner.decoder.planned_scratch = Some(tiled_1024_scratch);

    // Populate realistic 3D M-RoPE positions + non-zero rope_delta.
    inner.decoder.positions = (0..64i64)
        .map(|k| {
            if k < 8 {
                [k, k, k]
            } else if k < 40 {
                let patch = k - 8;
                [8, 8 + patch / 8, 8 + patch % 8]
            } else {
                let p = 16 + (k - 40);
                [p, p, p]
            }
        })
        .collect();
    inner.decoder.rope_delta = -24;
    assert!(inner.decoder.has_media_rope());

    // 1. Flat KV (`paged = None`): `prefill_decision_window` stays tiled (`>= 1024`).
    inner.decoder.paged = None;
    assert!(!inner.decoder.cuda_media_tiled_qsa_eligible());
    let flat_win = inner.decoder.prefill_decision_window_for_test(0, 4096);
    assert!(
        flat_win >= 1024,
        "CUDA flat multimodal prefill_decision_window should stay tiled >= 1024, got {flat_win}"
    );

    // 2. Paged BF16 QSA (`paged = Some(...)`): both `prefill_rows_at` and
    //    `prefill_decision_window` unlock tiled chunking (`>= 1024`) on M-RoPE.
    let mut small_pool_cfg = cfg.clone();
    small_pool_cfg.num_hidden_layers = 4;
    inner.decoder.paged = Some(paged::create_fixture(&small_pool_cfg).unwrap());
    assert!(
        inner.decoder.can_use_cuda_paged_qsa(DType::BFloat16),
        "CUDA paged BF16 QSA must accept M-RoPE turns"
    );
    assert!(
        inner.decoder.cuda_media_tiled_qsa_eligible(),
        "cuda_media_tiled_qsa_eligible must be true with CUDA paged BF16 QSA attached"
    );
    let paged_rows = inner.decoder.prefill_rows_at(0);
    let paged_decision = inner.decoder.prefill_decision_window_for_test(0, 4096);
    assert!(
        paged_rows >= 1024,
        "CUDA paged multimodal prefill_rows_at should stay tiled >= 1024, got {paged_rows}"
    );
    assert!(
        paged_decision >= 1024,
        "CUDA paged multimodal prefill_decision_window should stay tiled >= 1024, got {paged_decision}"
    );
    inner.decoder.paged = None;
}

/// Verify multimodal 3D M-RoPE (`positions` + `rope_delta != 0`) `prefill_decision`
/// numerical parity on BOTH flat and paged BF16 QSA across:
/// - dense single-chunk (`stateless_decision = true`, verifying no flat KV,
///   no indexer storage, and no GDN `recurrent`/`conv` persistence on CUDA/Metal)
/// - dense multi-chunk (final chunk stateless)
/// - sparse single-chunk (`> indexer_budget`, final chunk stateless)
/// - sparse multi-chunk with unaligned tail (non-multiple of `compress_ratio = 4`)
///
/// Plus post-vision AR single-token decode parity with `rope_delta != 0`.
#[test]
fn clef2_prefill_decision_multimodal_mrope_cuda_flat_and_paged_parity() {
    use mlx_core::array::DType;

    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let mut inner = open_direct_metal_inner(&gguf_path, 32);
    inner.decoder.prefill_window_pin = None;
    let config = (*inner.decoder.config).clone();
    assert_eq!(config.kv_format, KvFormat::Bf16);
    assert_eq!(config.indexer_budget, 64);

    let build_mrope_positions = |len: usize| -> (Vec<[i64; 3]>, i64) {
        let mut positions = Vec::with_capacity(len);
        let img_start = 4usize.min(len);
        let img_len = 24usize.min(len.saturating_sub(img_start));
        let img_end = img_start + img_len;
        let mut max_pos = 0i64;
        for idx in 0..len {
            let p = if idx < img_start {
                let v = idx as i64;
                [v, v, v]
            } else if idx < img_end {
                let k = (idx - img_start) as i64;
                let t = img_start as i64 + (k / 12);
                let h = img_start as i64 + ((k % 12) / 4);
                let w = img_start as i64 + (k % 4);
                [t, h, w]
            } else {
                let v = (img_start as i64 + 6) + (idx - img_end) as i64;
                [v, v, v]
            };
            max_pos = max_pos.max(p[0]).max(p[1]).max(p[2]);
            positions.push(p);
        }
        // Non-zero rope_delta (matching real Qwen-VL image grid compression).
        let rope_delta = (max_pos + 1) - (len as i64);
        assert_ne!(
            rope_delta, 0,
            "fixture M-RoPE must exercise rope_delta != 0"
        );
        (positions, rope_delta)
    };

    let cases: [(&str, usize, Vec<u32>); 4] = [
        (
            "mrope_single_dense_32",
            64,
            (1u32..=32).map(|t| (t * 3 + 5) % 61 + 1).collect(),
        ),
        (
            "mrope_multi_dense_48",
            16,
            (1u32..=48).map(|t| (t * 5 + 3) % 61 + 1).collect(),
        ),
        (
            "mrope_single_sparse_80",
            96,
            (1u32..=80).map(|t| (t * 7 + 1) % 61 + 1).collect(),
        ),
        (
            "mrope_multi_sparse_98_unaligned",
            32,
            (1u32..=98).map(|t| (t * 13 + 7) % 61 + 1).collect(),
        ),
    ];

    let fast_gdn_stateless = mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled()
        || (!mlx_core::accelerator::cuda_ops_available()
            && mlx_core::engine::persistence::compiled_forward_backend_available());
    let mut seq_id = 1u32;

    for (label, chunk_size, tokens) in &cases {
        let (positions, rope_delta) = build_mrope_positions(tokens.len());

        // Reference: flat single-pass `prefill_chunk` + `hyper_rows` with identical 3D M-RoPE.
        inner.decoder.paged = None;
        inner.decoder.reset();
        inner.decoder.positions = positions.clone();
        inner.decoder.rope_delta = rope_delta;
        inner.decoder.prefill_chunk_size = 128;
        let _ = inner.decoder.prefill_chunk(tokens, None, false).unwrap();
        let ref_stream =
            MxArray::concatenate_many(inner.decoder.last_chunk_hidden.iter().collect(), Some(1))
                .unwrap();
        let ref_mixed = inner
            .decoder
            .hyper_rows(
                &ref_stream,
                "hyper_connection_mixer",
                "output_hc",
                false,
                None,
            )
            .unwrap()
            .0;
        MxArray::eval_arrays(&[&ref_mixed]).unwrap();
        let ref_vals = f32s(&ref_mixed);

        for use_paged in [false, true] {
            let mode = if use_paged { "paged_bf16" } else { "flat" };
            inner.decoder.paged = if use_paged {
                Some(paged::create_fixture(&config).unwrap())
            } else {
                None
            };
            inner.decoder.reset();
            inner.decoder.positions = positions.clone();
            inner.decoder.rope_delta = rope_delta;
            inner.decoder.prefill_chunk_size = *chunk_size;
            assert!(inner.decoder.has_media_rope());
            if use_paged
                && mlx_core::models::qwen4_exp::cuda_paged_qsa_sm_supported()
                && mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled()
            {
                assert!(
                    inner.decoder.can_use_cuda_paged_qsa(DType::BFloat16),
                    "{label}/{mode}: CUDA paged BF16 QSA must admit M-RoPE"
                );
            }
            if let Some(adapter) = inner.decoder.paged.as_mut() {
                adapter.reset_for_new_request(seq_id).unwrap();
                seq_id += 1;
            }
            let got_mixed = inner.decoder.prefill_decision_for_test(tokens).unwrap();
            MxArray::eval_arrays(&[&got_mixed]).unwrap();
            let got_vals = f32s(&got_mixed);

            assert_eq!(
                got_vals.len(),
                ref_vals.len(),
                "{label}/{mode}: len mismatch"
            );
            let max_err = got_vals
                .iter()
                .zip(&ref_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let tol = if use_paged || tokens.len() > *chunk_size {
                2e-2
            } else {
                2e-3
            };
            assert!(
                max_err < tol,
                "{label}/{mode}: multimodal M-RoPE prefill_decision drifted: max_err={max_err} (tol={tol})"
            );

            let is_single_chunk = tokens.len() <= *chunk_size;
            let snap = inner.decoder.snapshot();
            for (layer, cache) in snap
                .caches
                .iter()
                .enumerate()
                .take(config.num_hidden_layers)
            {
                if config.linear(layer) {
                    if is_single_chunk && fast_gdn_stateless {
                        assert!(
                            matches!(cache.gdn_state(), (None, None)),
                            "{label}/{mode}: single-chunk stateless GDN must not persist recurrent/conv on layer {layer}"
                        );
                    }
                } else {
                    let (flat_kv, idx_blocks, idx_tail) = cache.history_shape();
                    assert_eq!(
                        idx_tail, 0,
                        "{label}/{mode}: final-chunk stateless mode must not retain index_tail on layer {layer}"
                    );
                    if *label == "mrope_single_dense_32" {
                        assert_eq!(
                            idx_blocks, 0,
                            "{label}/{mode}: single-chunk dense stateless prefill must skip indexer storage on layer {layer}"
                        );
                    }
                    if is_single_chunk && !use_paged {
                        assert_eq!(
                            flat_kv, 0,
                            "{label}/{mode}: single-chunk flat stateless prefill must not persist flat KV on layer {layer}"
                        );
                    }
                }
            }

            if let Some(adapter) = inner.decoder.paged.as_mut() {
                paged::drain_paged_writes_before_release(adapter);
            }
        }
    }

    // Verify post-vision single-token AR decode (`rope_delta != 0`) matches between
    // flat and paged BF16 QSA (exercises `cuda_paged_attention_single` M-RoPE path).
    {
        let prompt: Vec<u32> = (1u32..=36).map(|t| (t * 5 + 1) % 61 + 1).collect();
        let (positions, rope_delta) = build_mrope_positions(prompt.len());
        let next_tok = 17u32;

        inner.decoder.paged = None;
        inner.decoder.reset();
        inner.decoder.positions = positions.clone();
        inner.decoder.rope_delta = rope_delta;
        inner.decoder.prefill_chunk_size = 64;
        let _ = inner.decoder.prefill_chunk(&prompt, None, false).unwrap();
        let ref_ar = inner
            .decoder
            .prefill_chunk(&[next_tok], None, false)
            .unwrap();
        MxArray::eval_arrays(&[&ref_ar]).unwrap();
        let ref_ar_vals = f32s(&ref_ar);

        inner.decoder.paged = Some(paged::create_fixture(&config).unwrap());
        inner.decoder.reset();
        inner.decoder.positions = positions;
        inner.decoder.rope_delta = rope_delta;
        inner.decoder.prefill_chunk_size = 64;
        if let Some(adapter) = inner.decoder.paged.as_mut() {
            adapter.reset_for_new_request(seq_id).unwrap();
        }
        let _ = inner.decoder.prefill_chunk(&prompt, None, false).unwrap();
        let paged_ar = inner
            .decoder
            .prefill_chunk(&[next_tok], None, false)
            .unwrap();
        MxArray::eval_arrays(&[&paged_ar]).unwrap();
        let paged_ar_vals = f32s(&paged_ar);
        if let Some(adapter) = inner.decoder.paged.as_mut() {
            paged::drain_paged_writes_before_release(adapter);
        }

        assert_eq!(paged_ar_vals.len(), ref_ar_vals.len());
        let max_err = paged_ar_vals
            .iter()
            .zip(&ref_ar_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 2e-2,
            "post-vision AR decode (rope_delta={rope_delta}) paged vs flat drifted: max_err={max_err}"
        );
    }
}
