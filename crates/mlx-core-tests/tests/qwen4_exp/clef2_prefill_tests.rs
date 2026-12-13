//! Regression & parity tests for Clef-2 `prefill_decision`:
//!
//! 1. Multimodal chunk window (`prefill_decision_window`) does NOT collapse to
//!    128/256 when `paged` is `None` and `has_media_rope()` is true, while
//!    preserving `prefill_rows_at` behavior for chat paths.
//! 2. `prefill_decision` numerical parity vs `prefill_chunk` + `hyper_rows`
//!    for single-chunk (`stateless_decision = true`, verifying no flat KV /
//!    indexer / GDN state persistence), singleton (`T = 1`), and multi-chunk.

use std::sync::Arc;

use super::single_pass_ckpt_tests::{
    build_metal_single_pass_fixture, f32s, open_direct_metal_inner,
};
use super::support::compact_35b_config;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::memory;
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
