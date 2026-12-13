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
#[cfg(unix)]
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

#[test]
fn clef2_plan_pool_initial_blocks_headroom_and_fallback() {
    use mlx_core::models::qwen4_exp::clef::plan_clef2_pool_initial_blocks;

    // 16K BF16 Clef-2: 512 blocks of ~640 KiB each (~82 MiB for 128 blocks).
    let max_blocks = 512u32;
    let bpb = 655_360u64;

    // Ample headroom caps at the 128-block desired upfront runway.
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, 256 << 20),
        Some(128)
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, 128 * bpb),
        Some(128)
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, 128 * bpb - 1),
        Some(127)
    );

    // Moderate headroom steps down smoothly within 16..=128.
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, 50 * bpb),
        Some(50)
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, 50 * bpb + (bpb - 1)),
        Some(50)
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, 16 * bpb),
        Some(16)
    );

    // Below minimum useful runway (16 blocks) falls back cleanly to flat KV (`None`).
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, bpb, 16 * bpb - 1),
        None
    );
    assert_eq!(plan_clef2_pool_initial_blocks(max_blocks, bpb, 0), None);

    // Small `max_blocks < 16` clamps both desired and min_runway to `max_blocks`.
    assert_eq!(plan_clef2_pool_initial_blocks(8, bpb, 128 * bpb), Some(8));
    assert_eq!(plan_clef2_pool_initial_blocks(8, bpb, 8 * bpb), Some(8));
    assert_eq!(plan_clef2_pool_initial_blocks(8, bpb, 8 * bpb - 1), None);

    // Degenerate zero/overflow inputs never panic and fall back to `None`.
    assert_eq!(plan_clef2_pool_initial_blocks(0, bpb, 256 << 20), None);
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, 0, 256 << 20),
        None
    );
    assert_eq!(
        plan_clef2_pool_initial_blocks(max_blocks, u64::MAX / 2, u64::MAX),
        None
    );
}

#[test]
fn clef2_paged_pool_eligible_requires_bf16_and_native_metal_tiled_qsa() {
    use mlx_core::models::qwen4_exp::{clef::clef2_paged_pool_eligible, flash_next_config};

    let mut c35b = compact_35b_config();
    c35b.kv_format = KvFormat::Bf16;
    c35b.activation_bf16 = true;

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

    // Non-tiled head/indexer geometries must stay on flat KV because Metal 4
    // MPP tiled QSA would not fire for them.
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

    // Native Metal tiled QSA unavailable -> must stay on flat KV even for BF16 35B geometry.
    assert!(
        !memory::with_metal_qsa_native_supported(Some(false), || {
            clef2_paged_pool_eligible(&c35b, true)
        }),
        "missing native Metal tiled QSA kernel support must stay on flat KV"
    );

    // BF16 Qwen4-35B (16H) and Flash-Next (24H) geometry on Metal without CUDA.
    let mut c_fn = flash_next_config();
    c_fn.kv_format = KvFormat::Bf16;
    c_fn.activation_bf16 = true;
    let metal_only =
        mlx_core::accelerator::host_has_metal() && !mlx_core::accelerator::cuda_ops_available();
    if metal_only {
        assert!(
            clef2_paged_pool_eligible(&c35b, true),
            "BF16 Qwen4-35B geometry must be eligible on Metal"
        );
        assert!(
            clef2_paged_pool_eligible(&c_fn, true),
            "BF16 Flash-Next geometry must be eligible on Metal"
        );
    } else {
        assert!(!clef2_paged_pool_eligible(&c35b, true));
        assert!(!clef2_paged_pool_eligible(&c_fn, true));
    }
}

/// Verify Clef-2 pre-reserves prompt pages up front and transparently falls
/// back to flat KV for a single request when paged pool growth is refused:
/// 1. Multi-block sparse prompt against a 1-block initial pool with injected
///    grow refusal succeeds on flat KV with exact reference parity, leaks 0
///    blocks, and restores `decoder.paged`.
/// 2. An error during the flat-KV fallback still restores `decoder.paged` and
///    leaks 0 blocks.
/// 3. A subsequent short 1-block prompt still runs on the restored paged pool.
/// 4. Clearing the grow refusal allows a multi-block prompt to grow the pool
///    up front and run on paged KV with exact parity and 0 leaked blocks.
#[test]
fn clef2_prefill_decision_paged_grow_refusal_falls_back_to_flat_kv_and_restores_pool() {
    use mlx_core::models::qwen4_exp::clef::prefill_decision_with_paged_fallback_for_test;

    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let mut inner = open_direct_metal_inner(&gguf_path, 32);
    inner.decoder.prefill_window_pin = None;
    let config = (*inner.decoder.config).clone();

    let tokens_96: Vec<u32> = (1u32..=96).map(|t| (t * 7 + 3) % 61 + 1).collect();
    let tokens_32: Vec<u32> = (1u32..=32).map(|t| (t * 5 + 1) % 61 + 1).collect();

    let compute_flat_ref = |decoder: &mut mlx_core::models::qwen4_exp::decoder::Decoder,
                            tokens: &[u32]|
     -> Vec<f32> {
        decoder.paged = None;
        decoder.reset();
        decoder.prefill_chunk_size = 128;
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

    let ref_96 = compute_flat_ref(&mut inner.decoder, &tokens_96);
    let ref_32 = compute_flat_ref(&mut inner.decoder, &tokens_32);

    // Attach a 1-block initial pool (max 8 blocks) and inject a pool grow refusal.
    let mut adapter = paged::create_with_blocks(&config, 1, 8).unwrap();
    adapter.set_grow_to_override(Some(Arc::new(|_pool, _target| {
        Err("injected Clef-2 pool grow refusal".to_string())
    })));
    inner.decoder.paged = Some(adapter);
    inner.decoder.prefill_chunk_size = 32;

    let assert_pool_clean = |decoder: &mlx_core::models::qwen4_exp::decoder::Decoder,
                             expected_total: u32,
                             ctx: &str| {
        let adapter = decoder
            .paged
            .as_ref()
            .unwrap_or_else(|| panic!("{ctx}: decoder.paged must be restored"));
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

    // 1. Multi-block prompt (3 blocks > 1-block pool) triggers grow refusal ->
    //    transparent per-request flat-KV fallback with exact reference parity.
    let (got_96, used_fallback_1) =
        prefill_decision_with_paged_fallback_for_test(&mut inner.decoder, 1, &tokens_96).unwrap();
    assert!(
        used_fallback_1,
        "grow refusal on 96-token prompt must fall back to flat KV"
    );
    let vals_96 = f32s(&got_96);
    assert_eq!(vals_96.len(), ref_96.len());
    let max_err_96 = vals_96
        .iter()
        .zip(&ref_96)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err_96 < 2e-2,
        "flat-KV fallback drifted from reference: max_err={max_err_96}"
    );
    assert_pool_clean(&inner.decoder, 1, "after_grow_refusal_fallback");

    // 2. Error during flat-KV fallback must still restore `decoder.paged` and leak 0 blocks.
    let mut bad_tokens_96 = tokens_96.clone();
    bad_tokens_96[40] = (config.vocab_size as u32) + 77;
    let err = prefill_decision_with_paged_fallback_for_test(&mut inner.decoder, 2, &bad_tokens_96);
    assert!(
        err.is_err(),
        "out-of-vocab prompt during flat-KV fallback must return Err"
    );
    assert_pool_clean(&inner.decoder, 1, "after_fallback_error");

    // 3. Subsequent short 1-block prompt still benefits from the restored paged pool.
    let (got_32, used_fallback_3) =
        prefill_decision_with_paged_fallback_for_test(&mut inner.decoder, 3, &tokens_32).unwrap();
    assert!(
        !used_fallback_3,
        "short 32-token prompt must run on the restored 1-block paged pool"
    );
    let vals_32 = f32s(&got_32);
    assert_eq!(vals_32.len(), ref_32.len());
    let max_err_32 = vals_32
        .iter()
        .zip(&ref_32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err_32 < 2e-2,
        "post-fallback paged request drifted from reference: max_err={max_err_32}"
    );
    assert_pool_clean(&inner.decoder, 1, "after_short_paged_request");

    // 4. Clearing the grow refusal lets pre-reserve grow the pool and serve
    //    the 96-token prompt on paged KV with 0 leaked blocks.
    inner
        .decoder
        .paged
        .as_mut()
        .unwrap()
        .set_grow_to_override(None);
    let (got_96_paged, used_fallback_4) =
        prefill_decision_with_paged_fallback_for_test(&mut inner.decoder, 4, &tokens_96).unwrap();
    assert!(
        !used_fallback_4,
        "96-token prompt must use paged KV once pool growth is permitted"
    );
    let vals_96_paged = f32s(&got_96_paged);
    let max_err_96_paged = vals_96_paged
        .iter()
        .zip(&ref_96)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err_96_paged < 2e-2,
        "grown paged request drifted from reference: max_err={max_err_96_paged}"
    );
    let grown_total = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_telemetry()
        .unwrap()
        .total_blocks;
    assert!(
        grown_total >= 3,
        "pool should have grown to at least 3 blocks (got {grown_total})"
    );
    assert_pool_clean(&inner.decoder, grown_total, "after_grown_paged_request");
}
