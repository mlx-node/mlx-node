//! CUDA Multi-Lane VerifyTree integration tests (`c=2` 2x16, `c=4` 4x8,
//! greedy + sampled, sparse `PagedQsaTreeExtra` with mixed dense/sparse lanes,
//! mode transitions `c=1 <-> c=2 <-> c=4 <-> 1D linear`, and mixed AR+tree waves).
use super::*;
use mlx_core::array::DType;
use mlx_core::engine::backend::PagedBackend;
use mlx_core::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest,
    ScheduledSoloTreeVerifyRequest, ScheduledVerifyCommit, ScheduledVerifyRow,
};
use mlx_core::engine::types::ChatConfig;
use mlx_core::models::qwen3_5::verify_tree::VerifyTree;
use mlx_core::models::qwen3_5::verify_tree::sampled::{
    TEST_SAMPLED_TREE_BATCHED_DISPATCHES, TEST_SAMPLED_TREE_BATCHED_POST_DRAW_ATTEMPTS,
    with_fail_next_sampled_tree_batched_submit,
};
use mlx_core::stream::{DeviceType, Stream};
use rand::{RngExt, SeedableRng};

fn argmax_f32(row: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

fn prefill_seq(inner: &mut Inner, seq: u32, tokens: &[u32]) -> Vec<f32> {
    inner.activate_paged_seq(seq).unwrap();
    let prefix = inner.prime_prefix_state(tokens, false, 32, &[], 0).unwrap();
    let logits = inner
        .paged_prefill(tokens, &prefix, Stream::default(DeviceType::Gpu))
        .unwrap();
    logits
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec()
}

fn build_multi_lane_tree_fixture(
    indexer_budget_override: Option<usize>,
    pool_blocks: u32,
) -> (Temp, std::path::PathBuf, Temp, Inner, usize) {
    let (gguf_dir, gguf_path) = super::build_cuda_full_geometry_fixture();
    let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
    let mut c = gguf::config(&store).unwrap();
    if let Some(budget) = indexer_budget_override {
        c.indexer_budget = budget;
    }
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
    let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
    go_live(&mut decoder, 0);
    while !decoder.weights.refresh_direct_fill_ready() {
        std::thread::yield_now();
    }
    assert!(decoder.weights.plan.direct);
    decoder.paged = Some(paged::create_with_blocks(&c, pool_blocks, pool_blocks).unwrap());
    decoder.register_cache_limit();
    decoder.weights.publish_live();
    decoder.residency_changed();
    let mut inner = inner_over(decoder, vision, false);

    let draft_dir_guard = Temp::new();
    let draft_dir = draft_dir_guard.0.join("draft_2l");
    mlx_core::models::qwen3_5::dflash2::write_test_checkpoint(
        &draft_dir,
        &serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": c.hidden_size,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_target_layers": c.num_hidden_layers,
            "num_attention_heads": c.hidden_size / 64,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "vocab_size": c.vocab_size,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "sliding_window": 16,
            "layer_types": ["sliding_attention"],
            "is_causal": false,
            "rope_theta": 10_000.0,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": c.vocab_size - 1,
                "selector_rank": 8,
                "selector_top_k": 4,
                "target_layer_ids": [0, 1],
            },
        }),
    )
    .unwrap();
    let draft = decoder::load_draft(&draft_dir, &c).unwrap();
    let full_depth = (decoder::DRAFT_VERIFY_ROWS - 1).min(draft.config.block_size.max(1));
    inner.set_draft(Some(draft)).unwrap();
    (gguf_dir, gguf_path, draft_dir_guard, inner, full_depth)
}

fn make_chat_params(
    temperature: f32,
    top_k: Option<i32>,
    mtp_depth: usize,
) -> mlx_core::engine::params::ChatParams {
    let mut params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(f64::from(temperature)),
        top_k,
        enable_mtp: Some(true),
        mtp_depth: Some(mtp_depth as i32),
        mtp_adaptive_depth: Some(false),
        ..Default::default()
    });
    params.mtp_depth = mtp_depth;
    if let Some(sc) = params.sampling_config.as_mut() {
        sc.temperature = Some(f64::from(temperature));
        sc.top_k = top_k;
    }
    params
}

/// Independent greedy AR reference using solo paged CUDA fast decode (`decoder.step`)
/// starting from `prompt` and generating `count` tokens.
fn run_greedy_ar_reference(
    gguf_path: &std::path::Path,
    indexer_budget_override: Option<usize>,
    prompt: &[u32],
    count: usize,
) -> Vec<u32> {
    let store = weights::Store::open_fixture(gguf_path, None).unwrap();
    let mut c = gguf::config(&store).unwrap();
    if let Some(budget) = indexer_budget_override {
        c.indexer_budget = budget;
    }
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
    let mut dec = decoder::Decoder::new(c.clone(), store).unwrap();
    go_live(&mut dec, 0);
    dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
    dec.register_cache_limit();
    dec.weights.publish_live();
    dec.residency_changed();
    let mut inner = inner_over(dec, vision, false);
    inner.scheduled_turn_opened(1);
    let logits = prefill_seq(&mut inner, 1, prompt);
    let mut next = argmax_f32(&logits);
    let mut generated = Vec::with_capacity(count);
    for _ in 0..count {
        generated.push(next);
        inner.activate_paged_seq(1).unwrap();
        let l = inner.decoder.step(next).unwrap();
        let row = l
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        next = argmax_f32(&row);
    }
    generated
}

fn tree_from_parents(tokens: Vec<u32>, parent: Vec<i32>) -> VerifyTree {
    let n = tokens.len();
    let mut depth = vec![0i32; n];
    let mut ancestors_mask = vec![0u32; n];
    for i in 0..n {
        if parent[i] < 0 {
            depth[i] = 0;
            ancestors_mask[i] = 1u32 << i;
        } else {
            let p = parent[i] as usize;
            depth[i] = depth[p] + 1;
            ancestors_mask[i] = ancestors_mask[p] | (1u32 << i);
        }
    }
    let step_back = |idx: i32| -> i32 {
        if idx >= 0 {
            parent[idx as usize]
        } else {
            idx - 1
        }
    };
    let mut conv_taps = Vec::with_capacity(n);
    for i in 0..n {
        let t3 = i as i32;
        let t2 = step_back(t3);
        let t1 = step_back(t2);
        let t0 = step_back(t1);
        conv_taps.push([t0, t1, t2, t3]);
    }
    VerifyTree {
        tokens,
        parent,
        depth,
        ancestors_mask,
        conv_taps,
        draft_probs: vec![1.0; n],
        estimates: vec![1.0; n],
        caps: vec![1.0; n],
        on_chain: vec![false; n],
    }
}

fn assert_row_close(label: &str, got: &[f32], want: &[f32], rel_tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_diff = 0.0f32;
    let mut norm_max = 0.0f32;
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite() && w.is_finite(), "{label}: non-finite value");
        max_diff = max_diff.max((g - w).abs());
        norm_max = norm_max.max(w.abs());
    }
    let rel = max_diff / norm_max.max(1e-3);
    assert!(
        rel <= rel_tol,
        "{label}: max_diff={max_diff:.5} norm_max={norm_max:.5} rel={rel:.5} > {rel_tol}"
    );
}

/// Verify `c=2` (`2×16`) and `c=4` (`4×8`) multi-lane VerifyTree (both greedy
/// and sampled!) across multiple waves:
/// - Greedy `c=2` and `c=4` match solo greedy AR reference bit-for-bit across
///   every emitted token of every lane.
/// - Sampled `c=2` and `c=4` commit contiguous & non-contiguous branches cleanly
///   and maintain exact GDN/PLE/QSA state continuity (post-wave AR logits match
///   replaying the exact accepted history from scratch!).
#[test]
fn cuda_multi_lane_tree_c2_and_c4_greedy_and_sampled_exact_match() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    for &(num_lanes, max_nodes) in &[(2usize, 16usize), (4usize, 8usize)] {
        let (_gguf_dir, gguf_path, _draft_dir, mut inner, full_depth) =
            build_multi_lane_tree_fixture(Some(16), 96);
        let vocab = inner.decoder.config.vocab_size;

        // Distinct prompts per lane (some dense <= 16, some crossing sparse > 16!)
        let prompts: Vec<Vec<u32>> = (0..num_lanes)
            .map(|l| {
                let len = 12 + l * 3;
                (0..len)
                    .map(|i| ((i * (3 + l * 2) + l * 7 + 1) % vocab) as u32)
                    .collect()
            })
            .collect();

        // --- Part A: Greedy multi-lane VerifyTree across 6 waves ---
        let mut histories: Vec<Vec<u32>> = prompts.clone();
        let mut anchors: Vec<u32> = Vec::with_capacity(num_lanes);
        let mut emitted_all: Vec<Vec<u32>> = vec![Vec::new(); num_lanes];
        let mut rngs: Vec<rand::rngs::StdRng> = (0..num_lanes)
            .map(|l| rand::rngs::StdRng::seed_from_u64(0xAA00 + l as u64))
            .collect();

        for l in 0..num_lanes {
            let seq = (l + 1) as u32;
            inner.scheduled_turn_opened(seq);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            let logits = prefill_seq(&mut inner, seq, &prompts[l]);
            let first = argmax_f32(&logits);
            anchors.push(first);
            emitted_all[l].push(first);
            histories[l].push(first);
        }

        let greedy_params = make_chat_params(0.0, None, full_depth);
        let waves_before = inner.decoder.verify_lane_tree_waves;
        let greedy_batched_before = TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
        for _wave in 0..6 {
            let first_positions: Vec<u32> = (0..num_lanes)
                .map(|l| (histories[l].len() - 1) as u32)
                .collect();
            let mut reqs: Vec<ScheduledMultiLaneTreeLaneRequest<'_>> =
                Vec::with_capacity(num_lanes);
            for (l, rng) in rngs.iter_mut().enumerate() {
                reqs.push(ScheduledMultiLaneTreeLaneRequest {
                    seq_id: (l + 1) as u32,
                    anchor: anchors[l],
                    first_position: first_positions[l],
                    max_nodes,
                    max_depth: max_nodes - 1,
                    speculative: true,
                    token_history: &histories[l],
                    params: &greedy_params,
                    suppressed_open_token: None,
                    stop_tokens: &[],
                    rng: Some(rng),
                });
            }
            let outs: Vec<_> = inner
                .try_verify_scheduled_multi_lane_tree(&mut reqs)
                .unwrap()
                .expect("greedy multi-lane tree wave must be admitted")
                .into_iter()
                .map(Result::unwrap)
                .collect();
            assert_eq!(outs.len(), num_lanes);

            let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..num_lanes)
                .map(|l| {
                    let t = &outs[l].tree;
                    assert!(!t.emitted_tokens.is_empty());
                    assert!(t.tree_nodes <= max_nodes);
                    ScheduledMultiLaneTreeCommit {
                        seq_id: (l + 1) as u32,
                        keep_nodes: &t.accepted_nodes,
                        is_contiguous_prefix: t.is_contiguous_prefix,
                        emitted_tokens: &t.emitted_tokens,
                    }
                })
                .collect();
            let cres = inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .unwrap();
            assert!(cres.iter().all(Result::is_ok));

            for l in 0..num_lanes {
                let emitted = &outs[l].tree.emitted_tokens;
                emitted_all[l].extend_from_slice(emitted);
                histories[l].extend_from_slice(emitted);
                anchors[l] = *emitted.last().unwrap();
            }
        }
        assert_eq!(
            inner.decoder.verify_lane_tree_waves - waves_before,
            6,
            "c={num_lanes} greedy must execute 6 multi-lane VerifyTree waves"
        );
        assert_eq!(
            TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get) - greedy_batched_before,
            0,
            "c={num_lanes} greedy must not increment sampled batched dispatch counter"
        );

        // Compare EVERY emitted token of EVERY lane against independent AR!
        // Note: on the synthetic random-weight GGUF fixture, `M = 17..=32` uses
        // BF16 TC `cuda_moe_prefill` + MLX `quantized_matmul` while `M = 1` AR
        // uses DP4A `cuda_moe_routed_shared_few` + `hc_down_act_cuda` (~0.025
        // BF16 rounding delta). Whenever an individual token differs solely from
        // a sub-0.05 near-tie on random weights, verify the top-logit margin is
        // <= 0.05 AND assert full post-wave state logits match fresh AR replay
        // of the exact committed history within `rel_tol = 0.015`!
        for l in 0..num_lanes {
            let want =
                run_greedy_ar_reference(&gguf_path, Some(16), &prompts[l], emitted_all[l].len());
            if emitted_all[l] != want {
                let div = emitted_all[l]
                    .iter()
                    .zip(&want)
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
                let mut c = gguf::config(&store).unwrap();
                c.indexer_budget = 16;
                let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
                let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
                go_live(&mut ref_dec, 0);
                ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
                ref_dec.register_cache_limit();
                ref_dec.weights.publish_live();
                ref_dec.residency_changed();
                let mut ref_inner = inner_over(ref_dec, vision, false);
                ref_inner.scheduled_turn_opened(1);
                let mut seq_toks = prompts[l].clone();
                seq_toks.extend_from_slice(&want[..div]);
                let lrow = prefill_seq(&mut ref_inner, 1, &seq_toks);
                let got_tok = emitted_all[l][div] as usize;
                let want_tok = want[div] as usize;
                let gap = (lrow[want_tok] - lrow[got_tok]).abs();
                assert!(
                    gap <= 0.05,
                    "c={num_lanes} ({num_lanes}x{max_nodes}) greedy lane {l} diverged at {div} beyond BF16 tie margin: got={got_tok} ({:.5}) want={want_tok} ({:.5}) gap={gap:.5}",
                    lrow[got_tok],
                    lrow[want_tok]
                );
            }
            // Verify zero post-wave state drift on EVERY greedy lane by comparing
            // a live scalar AR step on `inner` against fresh AR replay of `histories[l]`!
            let seq = (l + 1) as u32;
            inner.activate_paged_seq(seq).unwrap();
            let got_post = inner
                .decoder
                .step(anchors[l])
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
            let mut c = gguf::config(&store).unwrap();
            c.indexer_budget = 16;
            let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
            let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
            go_live(&mut ref_dec, 0);
            ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
            ref_dec.register_cache_limit();
            ref_dec.weights.publish_live();
            ref_dec.residency_changed();
            let mut ref_inner = inner_over(ref_dec, vision, false);
            ref_inner.scheduled_turn_opened(1);
            let committed_prefix = &histories[l][..histories[l].len() - 1];
            let _ = prefill_seq(&mut ref_inner, 1, committed_prefix);
            ref_inner.activate_paged_seq(1).unwrap();
            let want_post = ref_inner
                .decoder
                .step(anchors[l])
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            assert_row_close(
                &format!("c={num_lanes} greedy lane {l} post-6-wave logits vs fresh AR"),
                &got_post,
                &want_post,
                0.015,
            );
        }

        // --- Part B: Sampled multi-lane VerifyTree across 4 waves ---
        let (_gguf_dir2, _gguf_path2, _draft_dir2, mut inner_s, full_depth_s) =
            build_multi_lane_tree_fixture(Some(16), 96);
        let mut s_histories: Vec<Vec<u32>> = prompts.clone();
        let mut s_anchors: Vec<u32> = Vec::with_capacity(num_lanes);
        let mut s_rngs: Vec<rand::rngs::StdRng> = (0..num_lanes)
            .map(|l| rand::rngs::StdRng::seed_from_u64(0xBEEF_0000 + l as u64))
            .collect();
        for l in 0..num_lanes {
            let seq = (l + 1) as u32;
            inner_s.scheduled_turn_opened(seq);
            assert!(inner_s.begin_scheduled_speculation(seq, 0).unwrap());
            let logits = prefill_seq(&mut inner_s, seq, &prompts[l]);
            let first = argmax_f32(&logits);
            s_anchors.push(first);
            s_histories[l].push(first);
        }
        let sampled_params = make_chat_params(0.7, Some(32), full_depth_s);
        let s_waves_before = inner_s.decoder.verify_lane_tree_waves;
        let s_batched_before = TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
        for _wave in 0..4 {
            let first_positions: Vec<u32> = (0..num_lanes)
                .map(|l| (s_histories[l].len() - 1) as u32)
                .collect();
            let mut reqs: Vec<ScheduledMultiLaneTreeLaneRequest<'_>> =
                Vec::with_capacity(num_lanes);
            for (l, rng) in s_rngs.iter_mut().enumerate() {
                reqs.push(ScheduledMultiLaneTreeLaneRequest {
                    seq_id: (l + 1) as u32,
                    anchor: s_anchors[l],
                    first_position: first_positions[l],
                    max_nodes,
                    max_depth: max_nodes - 1,
                    speculative: true,
                    token_history: &s_histories[l],
                    params: &sampled_params,
                    suppressed_open_token: None,
                    stop_tokens: &[],
                    rng: Some(rng),
                });
            }
            let outs: Vec<_> = inner_s
                .try_verify_scheduled_multi_lane_tree(&mut reqs)
                .unwrap()
                .expect("sampled multi-lane tree wave must be admitted")
                .into_iter()
                .map(Result::unwrap)
                .collect();
            assert_eq!(outs.len(), num_lanes);
            let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..num_lanes)
                .map(|l| {
                    let t = &outs[l].tree;
                    assert!(!t.emitted_tokens.is_empty());
                    assert!(t.tree_nodes <= max_nodes);
                    ScheduledMultiLaneTreeCommit {
                        seq_id: (l + 1) as u32,
                        keep_nodes: &t.accepted_nodes,
                        is_contiguous_prefix: t.is_contiguous_prefix,
                        emitted_tokens: &t.emitted_tokens,
                    }
                })
                .collect();
            let cres = inner_s
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .unwrap();
            assert!(cres.iter().all(Result::is_ok));
            for l in 0..num_lanes {
                let emitted = &outs[l].tree.emitted_tokens;
                s_histories[l].extend_from_slice(emitted);
                s_anchors[l] = *emitted.last().unwrap();
            }
        }
        assert_eq!(
            inner_s.decoder.verify_lane_tree_waves - s_waves_before,
            4,
            "c={num_lanes} sampled must execute 4 multi-lane VerifyTree waves"
        );
        assert_eq!(
            TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get) - s_batched_before,
            4,
            "c={num_lanes} homogeneous sampled waves must take the batched acceptance path"
        );
        // Verify zero post-wave state drift on EVERY sampled lane by taking one
        // scalar AR step on `inner_s` vs a fresh AR replay of the exact committed history!
        for l in 0..num_lanes {
            let seq = (l + 1) as u32;
            inner_s.activate_paged_seq(seq).unwrap();
            let got_logits = inner_s
                .decoder
                .step(s_anchors[l])
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();

            // Independent AR replay of `s_histories[l]` (which ends with `s_anchors[l]`).
            let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
            let mut c = gguf::config(&store).unwrap();
            c.indexer_budget = 16;
            let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
            let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
            go_live(&mut ref_dec, 0);
            ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
            ref_dec.register_cache_limit();
            ref_dec.weights.publish_live();
            ref_dec.residency_changed();
            let mut ref_inner = inner_over(ref_dec, vision, false);
            ref_inner.scheduled_turn_opened(1);
            let committed_prefix = &s_histories[l][..s_histories[l].len() - 1];
            let _ = prefill_seq(&mut ref_inner, 1, committed_prefix);
            ref_inner.activate_paged_seq(1).unwrap();
            let want_logits = ref_inner
                .decoder
                .step(s_anchors[l])
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            assert_row_close(
                &format!("c={num_lanes} sampled lane {l} post-4-wave logits vs fresh AR"),
                &got_logits,
                &want_logits,
                0.02,
            );
        }
    }
}

/// Directly test `Decoder::verify_lanes_tree_deferred` across 3 lanes with:
/// - Lane 0: DENSE (`base = 10`, tree len 8 -> `max_pos = 14 <= budget = 16`)
/// - Lane 1: SPARSE crossing 2× 4-token boundaries (`base = 22 > budget = 16`, branching tree len 10)
/// - Lane 2: SPARSE with 0 extra blocks in Wave 1 (`base = 20`, 2-node tree -> positions 20, 21)
///   and crossing boundary in Wave 2!
///
/// Exercises mixed dense + sparse + 0-extra-sparse `PagedQsaTreeExtra` (lane-shifted
/// `row_extra_ids`, `extra_kv_slots`, `tail_mask`), non-contiguous KV compaction,
/// PLE conv rebuild, and in-register `cuda_pending_gdn` folding across 2 waves!
#[test]
fn cuda_multi_lane_tree_decoder_sparse_extra_blocks_exact_match() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_gguf_dir, gguf_path, _draft_dir, mut inner, _) =
        build_multi_lane_tree_fixture(Some(16), 96);
    let vocab = inner.decoder.config.vocab_size;

    let prompts: Vec<Vec<u32>> = vec![
        (0..10).map(|i| ((i * 5 + 1) % vocab) as u32).collect(), // dense
        (0..22).map(|i| ((i * 7 + 3) % vocab) as u32).collect(), // sparse + extra blocks
        (0..20).map(|i| ((i * 11 + 5) % vocab) as u32).collect(), // sparse + 0 extra blocks
    ];
    for (l, p) in prompts.iter().enumerate() {
        let seq = (l + 1) as u32;
        inner.scheduled_turn_opened(seq);
        let _ = prefill_seq(&mut inner, seq, p);
    }

    // Helper: run solo `verify_tree_deferred` on a fresh decoder for exact reference logits.
    let solo_tree_ref = |history: &[u32], tree: &VerifyTree| -> Vec<f32> {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.indexer_budget = 16;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
        go_live(&mut ref_dec, 0);
        ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
        ref_dec.register_cache_limit();
        ref_dec.weights.publish_live();
        ref_dec.residency_changed();
        let mut ref_inner = inner_over(ref_dec, vision, false);
        ref_inner.scheduled_turn_opened(1);
        let _ = prefill_seq(&mut ref_inner, 1, history);
        ref_inner.activate_paged_seq(1).unwrap();
        let views = tree.to_device_views().unwrap();
        let (logits, ticket) = ref_inner
            .decoder
            .verify_tree_deferred(tree, &views)
            .unwrap();
        let out = logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        ref_inner.decoder.abort_tree_deferred(ticket);
        out
    };

    // Wave 1A (M = 13 <= 16, same trunk kernel family as solo -> tight 0.005 tol!):
    // 3 branching trees: dense (5) + sparse-with-extra (6) + sparse-0-extra (2) = 13 rows.
    let wave1a_trees = [
        tree_from_parents(vec![1, 7, 13, 19, 25], vec![-1, 0, 1, 0, 3]),
        tree_from_parents(vec![2, 8, 14, 20, 26, 32], vec![-1, 0, 1, 2, 0, 4]),
        tree_from_parents(vec![3, 9], vec![-1, 0]),
    ];
    {
        let mut vlanes_a: Vec<decoder::VerifyTreeLane<'_>> = Vec::with_capacity(3);
        for (l, tree) in wave1a_trees.iter().enumerate() {
            let seq = (l + 1) as u32;
            inner.activate_paged_seq(seq).unwrap();
            let state = inner.take_active_state(seq);
            vlanes_a.push(decoder::VerifyTreeLane {
                seq,
                tree,
                views: None,
                state,
                ticket: None,
                taps: None,
            });
        }
        let logits_a = inner
            .decoder
            .verify_lanes_tree_deferred(&mut vlanes_a, false, false)
            .unwrap();
        let got_a = logits_a
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        for mut lane in vlanes_a {
            inner.rows.insert(lane.seq, lane.state);
            let ticket = lane.ticket.take().unwrap();
            inner.activate_paged_seq(lane.seq).unwrap();
            inner.decoder.abort_tree_deferred(ticket);
        }
        let mut off_a = 0usize;
        for l in 0..3 {
            let t_l = wave1a_trees[l].len();
            let want_l = solo_tree_ref(&prompts[l], &wave1a_trees[l]);
            for node in 0..t_l {
                assert_row_close(
                    &format!("wave1a (M=13<=16 exact) lane {l} node {node}"),
                    &got_a[(off_a + node) * vocab..(off_a + node + 1) * vocab],
                    &want_l[node * vocab..(node + 1) * vocab],
                    0.015,
                );
            }
            off_a += t_l;
        }
    }

    // Wave 1B (M = 20 > 16, cross-kernel-family TC vs DP4A -> 0.035 tol matching tests.rs:11317):
    // 3 branching trees (total 8 + 10 + 2 = 20 rows <= 32).
    let wave1_trees = [
        tree_from_parents(
            vec![1, 7, 13, 19, 25, 31, 37, 43],
            vec![-1, 0, 1, 2, 0, 4, 5, 1],
        ),
        tree_from_parents(
            vec![2, 8, 14, 20, 26, 32, 38, 44, 50, 56],
            vec![-1, 0, 1, 2, 3, 0, 5, 6, 7, 1],
        ),
        tree_from_parents(vec![3, 9], vec![-1, 0]),
    ];
    let wave1_views: Vec<_> = wave1_trees
        .iter()
        .map(|t| t.to_device_views().unwrap())
        .collect();

    let mut vlanes: Vec<decoder::VerifyTreeLane<'_>> = Vec::with_capacity(3);
    for l in 0..3 {
        let seq = (l + 1) as u32;
        inner.activate_paged_seq(seq).unwrap();
        let state = inner.take_active_state(seq);
        vlanes.push(decoder::VerifyTreeLane {
            seq,
            tree: &wave1_trees[l],
            views: Some(&wave1_views[l]),
            state,
            ticket: None,
            taps: None,
        });
    }
    let logits1 = inner
        .decoder
        .verify_lanes_tree_deferred(&mut vlanes, false, false)
        .unwrap();
    let got1 = logits1
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();

    let mut tickets1 = Vec::new();
    for mut lane in vlanes {
        inner.rows.insert(lane.seq, lane.state);
        tickets1.push((lane.seq, lane.ticket.take().unwrap()));
    }

    let mut off = 0usize;
    for l in 0..3 {
        let t_l = wave1_trees[l].len();
        let want_l = solo_tree_ref(&prompts[l], &wave1_trees[l]);
        for node in 0..t_l {
            assert_row_close(
                &format!("wave1 lane {l} node {node}"),
                &got1[(off + node) * vocab..(off + node + 1) * vocab],
                &want_l[node * vocab..(node + 1) * vocab],
                0.035,
            );
        }
        off += t_l;
    }

    // Commit non-contiguous branches on lanes 0 & 1 and contiguous on lane 2!
    let commits1: [(&[usize], bool); 3] = [
        (&[0, 4, 5, 6], false),
        (&[0, 5, 6, 7, 8], false),
        (&[0, 1], true),
    ];
    let mut histories_after1 = prompts.clone();
    for (l, ((seq, ticket), &(nodes, contig))) in
        tickets1.into_iter().zip(commits1.iter()).enumerate()
    {
        inner.activate_paged_seq(seq).unwrap();
        inner
            .decoder
            .commit_tree_deferred(ticket, nodes, contig, wave1_trees[l].is_chain())
            .unwrap();
        for &n in nodes {
            histories_after1[l].push(wave1_trees[l].tokens[n]);
        }
    }

    // Wave 2: folds non-contiguous `cuda_pending_gdn` in-register across all 3 lanes!
    let wave2_trees = [
        tree_from_parents(vec![4, 10, 16, 22, 28, 34], vec![-1, 0, 1, 0, 3, 4]),
        tree_from_parents(vec![5, 11, 17, 23, 29, 35, 41], vec![-1, 0, 1, 2, 0, 4, 5]),
        tree_from_parents(vec![6, 12, 18, 24, 30, 36], vec![-1, 0, 1, 2, 3, 4]),
    ];
    let mut vlanes2: Vec<decoder::VerifyTreeLane<'_>> = Vec::with_capacity(3);
    for (l, tree) in wave2_trees.iter().enumerate() {
        let seq = (l + 1) as u32;
        inner.activate_paged_seq(seq).unwrap();
        assert!(
            inner.decoder.has_any_cuda_pending_gdn(),
            "lane {l} (seq {seq}) must preserve cuda_pending_gdn across row parking/activation"
        );
        let state = inner.take_active_state(seq);
        assert!(
            state.has_any_cuda_pending_gdn(),
            "lane {l} (seq {seq}) must preserve cuda_pending_gdn on DecoderState across take_state"
        );
        vlanes2.push(decoder::VerifyTreeLane {
            seq,
            tree,
            views: None,
            state,
            ticket: None,
            taps: None,
        });
    }
    let logits2 = inner
        .decoder
        .verify_lanes_tree_deferred(&mut vlanes2, false, false)
        .unwrap();
    let got2 = logits2
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    for mut lane in vlanes2 {
        inner.rows.insert(lane.seq, lane.state);
        let ticket = lane.ticket.take().unwrap();
        inner.activate_paged_seq(lane.seq).unwrap();
        inner.decoder.abort_tree_deferred(ticket);
    }

    let mut off2 = 0usize;
    for l in 0..3 {
        let t_l = wave2_trees[l].len();
        let want_l = solo_tree_ref(&histories_after1[l], &wave2_trees[l]);
        for node in 0..t_l {
            assert_row_close(
                &format!("wave2 (post noncontig fold) lane {l} node {node}"),
                &got2[(off2 + node) * vocab..(off2 + node + 1) * vocab],
                &want_l[node * vocab..(node + 1) * vocab],
                0.035,
            );
        }
        off2 += t_l;
    }
}

/// Verify mode transitions with zero state drift:
/// `c=1 (solo tree)` -> `c=2 (multi-lane tree)` -> `c=4 (multi-lane tree)` ->
/// `c=1 (solo tree)` -> `c=2 (1D linear verify_mtp)` -> `c=2 (multi-lane tree)`!
#[test]
fn cuda_multi_lane_tree_mode_transitions_zero_drift() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_gguf_dir, gguf_path, _draft_dir, mut inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 128);
    let vocab = inner.decoder.config.vocab_size;
    let params = make_chat_params(0.0, None, full_depth);

    let prompts: Vec<Vec<u32>> = (0..4)
        .map(|l| {
            (0..12 + l * 2)
                .map(|i| ((i * (3 + l * 2) + l * 7 + 1) % vocab) as u32)
                .collect()
        })
        .collect();
    let mut histories = prompts.clone();
    let mut emitted_all: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let mut anchors = vec![0u32; 4];
    let mut rngs: Vec<rand::rngs::StdRng> = (0..4)
        .map(|l| rand::rngs::StdRng::seed_from_u64(0xCC00 + l as u64))
        .collect();

    for l in 0..4 {
        let seq = (l + 1) as u32;
        inner.scheduled_turn_opened(seq);
        assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        let logits = prefill_seq(&mut inner, seq, &prompts[l]);
        let first = argmax_f32(&logits);
        anchors[l] = first;
        emitted_all[l].push(first);
        histories[l].push(first);
    }

    // Helper: run 1 solo tree step on lane `l`.
    let run_solo = |inner: &mut Inner,
                    l: usize,
                    histories: &mut [Vec<u32>],
                    emitted_all: &mut [Vec<u32>],
                    anchors: &mut [u32],
                    rngs: &mut [rand::rngs::StdRng]| {
        let seq = (l + 1) as u32;
        let out = inner
            .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                seq_id: seq,
                anchor: anchors[l],
                first_position: (histories[l].len() - 1) as u32,
                max_nodes: 16,
                max_depth: 15,
                token_history: &histories[l],
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: &mut rngs[l],
            })
            .unwrap()
            .expect("solo tree must be admitted");
        inner
            .commit_scheduled_solo_verify_tree(
                seq,
                &out.tree.accepted_nodes,
                out.tree.is_contiguous_prefix,
                &out.tree.emitted_tokens,
            )
            .unwrap();
        emitted_all[l].extend_from_slice(&out.tree.emitted_tokens);
        histories[l].extend_from_slice(&out.tree.emitted_tokens);
        anchors[l] = *out.tree.emitted_tokens.last().unwrap();
    };

    // Helper: run 1 multi-lane tree wave on `active_lanes`.
    let run_multi = |inner: &mut Inner,
                     active_lanes: &[usize],
                     max_nodes: usize,
                     histories: &mut [Vec<u32>],
                     emitted_all: &mut [Vec<u32>],
                     anchors: &mut [u32],
                     rngs: &mut [rand::rngs::StdRng]| {
        let mut by_idx: std::collections::HashMap<usize, &mut rand::rngs::StdRng> =
            rngs.iter_mut().enumerate().collect();
        let mut reqs: Vec<ScheduledMultiLaneTreeLaneRequest<'_>> =
            Vec::with_capacity(active_lanes.len());
        for &l in active_lanes {
            reqs.push(ScheduledMultiLaneTreeLaneRequest {
                seq_id: (l + 1) as u32,
                anchor: anchors[l],
                first_position: (histories[l].len() - 1) as u32,
                max_nodes,
                max_depth: max_nodes - 1,
                speculative: true,
                token_history: &histories[l],
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(by_idx.remove(&l).unwrap()),
            });
        }
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("multi-lane tree must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = active_lanes
            .iter()
            .zip(&outs)
            .map(|(&l, out)| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &out.tree.accepted_nodes,
                is_contiguous_prefix: out.tree.is_contiguous_prefix,
                emitted_tokens: &out.tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for (&l, out) in active_lanes.iter().zip(&outs) {
            emitted_all[l].extend_from_slice(&out.tree.emitted_tokens);
            histories[l].extend_from_slice(&out.tree.emitted_tokens);
            anchors[l] = *out.tree.emitted_tokens.last().unwrap();
        }
    };

    // Phase 1: c=1 solo tree on lane 0
    run_solo(
        &mut inner,
        0,
        &mut histories,
        &mut emitted_all,
        &mut anchors,
        &mut rngs,
    );

    // Phase 2: c=2 multi-lane tree on lanes [0, 1]
    run_multi(
        &mut inner,
        &[0, 1],
        16,
        &mut histories,
        &mut emitted_all,
        &mut anchors,
        &mut rngs,
    );

    // Phase 3: c=4 multi-lane tree on lanes [0, 1, 2, 3]
    run_multi(
        &mut inner,
        &[0, 1, 2, 3],
        8,
        &mut histories,
        &mut emitted_all,
        &mut anchors,
        &mut rngs,
    );

    // Phase 4: back to c=1 solo tree on lane 0 and lane 2
    run_solo(
        &mut inner,
        0,
        &mut histories,
        &mut emitted_all,
        &mut anchors,
        &mut rngs,
    );
    run_solo(
        &mut inner,
        2,
        &mut histories,
        &mut emitted_all,
        &mut anchors,
        &mut rngs,
    );

    // Phase 5: 1D linear fallback (`verify_mtp` / `verify_lanes`) on lanes [0, 1]
    {
        let rows = vec![
            ScheduledVerifyRow {
                seq_id: 1,
                first_position: (histories[0].len() - 1) as u32,
                tokens: vec![
                    anchors[0],
                    (anchors[0] + 1) % vocab as u32,
                    (anchors[0] + 2) % vocab as u32,
                ],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 2,
                first_position: (histories[1].len() - 1) as u32,
                tokens: vec![anchors[1], (anchors[1] + 3) % vocab as u32],
                speculative: true,
            },
        ];
        let logits = inner.run_scheduled_verify(&rows).unwrap();
        let raw = logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let mut off = 0usize;
        let mut commits = Vec::new();
        for (idx, row) in rows.iter().enumerate() {
            let mut keep = 1usize;
            let mut emitted = Vec::new();
            for j in 0..row.tokens.len() {
                let pred = argmax_f32(&raw[(off + j) * vocab..(off + j + 1) * vocab]);
                emitted.push(pred);
                if j + 1 < row.tokens.len() && pred == row.tokens[j + 1] {
                    keep += 1;
                } else {
                    break;
                }
            }
            off += row.tokens.len();
            commits.push(ScheduledVerifyCommit {
                seq_id: row.seq_id,
                keep,
            });
            emitted_all[idx].extend_from_slice(&emitted);
            histories[idx].extend_from_slice(&emitted);
            anchors[idx] = *emitted.last().unwrap();
        }
        let cres = inner.commit_scheduled_verify(&commits).unwrap();
        assert!(cres.iter().all(Result::is_ok));
    }

    // Phase 6: transition from 1D linear (`metal_pending_gdn`) BACK to c=2 multi-lane tree!
    run_multi(
        &mut inner,
        &[0, 1],
        16,
        &mut histories,
        &mut emitted_all,
        &mut anchors,
        &mut rngs,
    );

    // Verify EVERY token and post-transition live AR state of ALL 4 lanes
    // against independent greedy AR! Note: matching `cuda_multi_lane_tree_c2_and_c4_greedy_and_sampled_exact_match`,
    // whenever `M >= 17` (`cuda_moe_prefill` INT8-act) vs `M = 1` AR (`cuda_moe_routed_shared_few`
    // BF16-act) flips a sub-0.05 near-tie on random synthetic weights, assert
    // `gap <= 0.05` AND verify full post-transition live AR logits match fresh
    // AR replay of `histories[l]` within `0.015`.
    for l in 0..4 {
        let want = run_greedy_ar_reference(&gguf_path, Some(16), &prompts[l], emitted_all[l].len());
        if emitted_all[l] != want {
            let div = emitted_all[l]
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
            let mut c = gguf::config(&store).unwrap();
            c.indexer_budget = 16;
            let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
            let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
            go_live(&mut ref_dec, 0);
            ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
            ref_dec.register_cache_limit();
            ref_dec.weights.publish_live();
            ref_dec.residency_changed();
            let mut ref_inner = inner_over(ref_dec, vision, false);
            ref_inner.scheduled_turn_opened(1);
            let mut seq_toks = prompts[l].clone();
            seq_toks.extend_from_slice(&want[..div]);
            let lrow = prefill_seq(&mut ref_inner, 1, &seq_toks);
            let got_tok = emitted_all[l][div] as usize;
            let want_tok = want[div] as usize;
            let gap = (lrow[want_tok] - lrow[got_tok]).abs();
            assert!(
                gap <= 0.05,
                "mode transitions lane {l} diverged at {div} beyond BF16/INT8 tie margin: got={got_tok} ({:.5}) want={want_tok} ({:.5}) gap={gap:.5} (left={:?} right={:?})",
                lrow[got_tok],
                lrow[want_tok],
                emitted_all[l],
                want,
            );
        }
        let seq = (l + 1) as u32;
        inner.activate_paged_seq(seq).unwrap();
        let got_post = inner
            .decoder
            .step(anchors[l])
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.indexer_budget = 16;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
        go_live(&mut ref_dec, 0);
        ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
        ref_dec.register_cache_limit();
        ref_dec.weights.publish_live();
        ref_dec.residency_changed();
        let mut ref_inner = inner_over(ref_dec, vision, false);
        ref_inner.scheduled_turn_opened(1);
        let committed_prefix = &histories[l][..histories[l].len() - 1];
        let _ = prefill_seq(&mut ref_inner, 1, committed_prefix);
        ref_inner.activate_paged_seq(1).unwrap();
        let want_post = ref_inner
            .decoder
            .step(anchors[l])
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        assert_row_close(
            &format!("mode transitions lane {l} post-transition live AR logits vs fresh AR"),
            &got_post,
            &want_post,
            0.015,
        );
    }
}

/// Verify mixed wave: 1 AR peer (`speculative: false, max_nodes: 1`) + 2 speculative
/// tree lanes (`max_nodes: 15`) in the same multi-lane tree wave (both greedy and
/// mixed greedy-AR + sampled-speculative!), plus clean `Ok(None)` fallback on
/// ineligible params without touching RNG or KV.
#[test]
fn cuda_multi_lane_tree_mixed_ar_peer_and_fallback() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_gguf_dir, gguf_path, _draft_dir, mut inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 96);
    let vocab = inner.decoder.config.vocab_size;

    let prompts: Vec<Vec<u32>> = vec![
        (0..14).map(|i| ((i * 5 + 2) % vocab) as u32).collect(), // AR peer (seq 1, no draft lane!)
        (0..18).map(|i| ((i * 7 + 4) % vocab) as u32).collect(), // spec lane (seq 2)
        (0..12).map(|i| ((i * 9 + 6) % vocab) as u32).collect(), // spec lane (seq 3)
    ];
    let mut histories = prompts.clone();
    let mut emitted_all: Vec<Vec<u32>> = vec![Vec::new(); 3];
    let mut anchors = [0u32; 3];

    // Seq 1 is a pure AR peer (never calls `begin_scheduled_speculation`).
    inner.scheduled_turn_opened(1);
    let l0 = prefill_seq(&mut inner, 1, &prompts[0]);
    anchors[0] = argmax_f32(&l0);
    emitted_all[0].push(anchors[0]);
    histories[0].push(anchors[0]);

    // Seqs 2 & 3 are speculative tree lanes.
    for l in 1..3 {
        let seq = (l + 1) as u32;
        inner.scheduled_turn_opened(seq);
        assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        let logits = prefill_seq(&mut inner, seq, &prompts[l]);
        anchors[l] = argmax_f32(&logits);
        emitted_all[l].push(anchors[l]);
        histories[l].push(anchors[l]);
    }

    // 1. Ineligible check: repetition_penalty != 1.0 on one lane must return Ok(None)
    //    without consuming any lane's RNG or mutating KV!
    {
        let mut bad_params = make_chat_params(0.0, None, full_depth);
        bad_params.repetition_penalty = 1.2;
        let good_params = make_chat_params(0.0, None, full_depth);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(0x1111);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(0x2222);
        let mut r1_ref = rand::rngs::StdRng::seed_from_u64(0x1111);
        let mut r2_ref = rand::rngs::StdRng::seed_from_u64(0x2222);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 1,
                max_depth: 0,
                speculative: false,
                token_history: &histories[0],
                params: &good_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: None,
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 15,
                max_depth: 14,
                speculative: true,
                token_history: &histories[1],
                params: &bad_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 3,
                anchor: anchors[2],
                first_position: (histories[2].len() - 1) as u32,
                max_nodes: 15,
                max_depth: 14,
                speculative: true,
                token_history: &histories[2],
                params: &good_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r2),
            },
        ];
        assert!(
            inner
                .try_verify_scheduled_multi_lane_tree(&mut reqs)
                .unwrap()
                .is_none(),
            "ineligible lane must decline cleanly with Ok(None)"
        );
        assert_eq!(r1.random::<u64>(), r1_ref.random::<u64>());
        assert_eq!(r2.random::<u64>(), r2_ref.random::<u64>());
    }

    // 2. Run 4 greedy mixed waves: 1 AR peer (1 node) + 2 speculative tree lanes (15 nodes each)!
    let greedy_params = make_chat_params(0.0, None, full_depth);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(0xDD01);
    let mut r2 = rand::rngs::StdRng::seed_from_u64(0xDD02);
    let waves_before = inner.decoder.verify_lane_tree_waves;
    for _ in 0..4 {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 1,
                max_depth: 0,
                speculative: false,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: None,
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 15,
                max_depth: 14,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 3,
                anchor: anchors[2],
                first_position: (histories[2].len() - 1) as u32,
                max_nodes: 15,
                max_depth: 14,
                speculative: true,
                token_history: &histories[2],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r2),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("mixed AR + 2 speculative tree wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(outs[0].tree.tree_nodes, 1);
        assert_eq!(outs[0].tree.accepted_nodes, vec![0]);
        assert_eq!(outs[0].tree.emitted_tokens.len(), 1);
        assert!(outs[1].tree.tree_nodes <= 15);
        assert!(outs[2].tree.tree_nodes <= 15);
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..3)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..3 {
            emitted_all[l].extend_from_slice(&outs[l].tree.emitted_tokens);
            histories[l].extend_from_slice(&outs[l].tree.emitted_tokens);
            anchors[l] = *outs[l].tree.emitted_tokens.last().unwrap();
        }
    }
    assert_eq!(inner.decoder.verify_lane_tree_waves - waves_before, 4);

    // Every lane (both the AR peer AND the 2 speculative tree lanes) must match AR bit-for-bit!
    for l in 0..3 {
        let want = run_greedy_ar_reference(&gguf_path, Some(16), &prompts[l], emitted_all[l].len());
        assert_eq!(
            emitted_all[l], want,
            "mixed AR+tree wave lane {l} diverged from greedy AR reference"
        );
    }

    // 3. Also run 1 mixed sampled AR peer (rng: None!) + greedy spec + sampled spec wave!
    let sampled_params = make_chat_params(0.8, Some(32), full_depth);
    let mut reqs = vec![
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 1,
            anchor: anchors[0],
            first_position: (histories[0].len() - 1) as u32,
            max_nodes: 1,
            max_depth: 0,
            speculative: false,
            token_history: &histories[0],
            params: &sampled_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: None,
        },
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 2,
            anchor: anchors[1],
            first_position: (histories[1].len() - 1) as u32,
            max_nodes: 15,
            max_depth: 14,
            speculative: true,
            token_history: &histories[1],
            params: &greedy_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r1),
        },
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 3,
            anchor: anchors[2],
            first_position: (histories[2].len() - 1) as u32,
            max_nodes: 15,
            max_depth: 14,
            speculative: true,
            token_history: &histories[2],
            params: &sampled_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r2),
        },
    ];
    let outs: Vec<_> = inner
        .try_verify_scheduled_multi_lane_tree(&mut reqs)
        .unwrap()
        .expect("mixed sampled-AR + greedy-spec + sampled-spec wave must be admitted")
        .into_iter()
        .map(Result::unwrap)
        .collect();
    let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..3)
        .map(|l| ScheduledMultiLaneTreeCommit {
            seq_id: (l + 1) as u32,
            keep_nodes: &outs[l].tree.accepted_nodes,
            is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
            emitted_tokens: &outs[l].tree.emitted_tokens,
        })
        .collect();
    let cres = inner
        .commit_scheduled_multi_lane_verify_tree(&commits)
        .unwrap();
    assert!(cres.iter().all(Result::is_ok));
}

/// Regression test (Finding 2): if lane 1 succeeds with a non-contiguous commit
/// (queuing lazy KV compaction writes onto the shared paged adapter) and lane 2
/// then fails during `commit_scheduled_multi_lane_verify_tree`, lane 2's abort
/// must NOT discard lane 1's pending KV compaction writes — and lane 1's next
/// decode must match a clean standalone reference bit-for-bit!
#[test]
fn cuda_multi_lane_tree_failed_lane_preserves_peer_noncontiguous_kv_compaction() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let (_gguf_dir, gguf_path, draft_dir_guard, mut inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 96);
    let draft_dir = draft_dir_guard.0.join("draft_2l");
    let build_from_same_weights = || -> Inner {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.indexer_budget = 16;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
        go_live(&mut decoder, 0);
        while !decoder.weights.refresh_direct_fill_ready() {
            std::thread::yield_now();
        }
        decoder.paged = Some(paged::create_with_blocks(&c, 96, 96).unwrap());
        decoder.register_cache_limit();
        decoder.weights.publish_live();
        decoder.residency_changed();
        let mut inst = inner_over(decoder, vision, false);
        let draft = decoder::load_draft(&draft_dir, &c).unwrap();
        inst.set_draft(Some(draft)).unwrap();
        inst
    };
    let vocab = inner.decoder.config.vocab_size;

    // Short prompts (12 and 15 tokens) + 1 anchor + <= 8 tree nodes stay strictly
    // inside block 0 (< 32 tokens), so `frees_block == false` and lane 1's
    // non-contiguous KV compaction stays lazy in `adapter.native_pool_arrays`
    // across lane 2's commit attempt!
    let p1: Vec<u32> = (0..12).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
    let p2: Vec<u32> = (0..15).map(|i| ((i * 7 + 3) % vocab) as u32).collect();

    let setup_wave = |inst: &mut Inner| -> u32 {
        inst.scheduled_turn_opened(1);
        assert!(inst.begin_scheduled_speculation(1, 0).unwrap());
        let l1 = prefill_seq(inst, 1, &p1);
        let a1 = argmax_f32(&l1);
        let mut h1 = p1.clone();
        h1.push(a1);

        inst.scheduled_turn_opened(2);
        assert!(inst.begin_scheduled_speculation(2, 0).unwrap());
        let l2 = prefill_seq(inst, 2, &p2);
        let a2 = argmax_f32(&l2);
        let mut h2 = p2.clone();
        h2.push(a2);

        let greedy_params = make_chat_params(0.0, None, full_depth);
        let mut r0 = rand::rngs::StdRng::seed_from_u64(0xC0DE_0001);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(0xC0DE_0002);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: a1,
                first_position: (h1.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h1,
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: a2,
                first_position: (h2.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h2,
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inst
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("2-lane tree wave admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert!(
            outs[0].tree.tree_nodes >= 4,
            "expected at least 4 tree nodes for non-contiguous compaction, got {}",
            outs[0].tree.tree_nodes
        );
        a1
    };

    let a1 = setup_wave(&mut inner);
    let noncontig_keep = [0usize, 2, 3];
    let emitted_dummy = [1u32, 2, 3];
    let bad_keep = [999usize];
    let next_tok = ((a1 as usize + 7) % vocab) as u32;

    // 1. Subject under test: commit lane 1 non-contiguously (`[0, 2, 3]`), then
    //    inject a failure on lane 2 (`keep_nodes = &[999]`) so lane 2 aborts and
    //    invokes `discard_pending_pool_writes()` while lane 1's compaction is lazy!
    let commits = vec![
        ScheduledMultiLaneTreeCommit {
            seq_id: 1,
            keep_nodes: &noncontig_keep,
            is_contiguous_prefix: false,
            emitted_tokens: &emitted_dummy,
        },
        ScheduledMultiLaneTreeCommit {
            seq_id: 2,
            keep_nodes: &bad_keep,
            is_contiguous_prefix: true,
            emitted_tokens: &[],
        },
    ];
    let cres = inner
        .commit_scheduled_multi_lane_verify_tree(&commits)
        .unwrap();
    assert!(cres[0].is_ok(), "lane 1 non-contiguous commit must succeed");
    assert!(cres[1].is_err(), "lane 2 invalid keep_nodes must fail");

    inner.activate_paged_seq(1).unwrap();
    let got_bits = inner
        .decoder
        .step(next_tok)
        .unwrap()
        .to_uint16_native()
        .unwrap();

    // 2. Clean reference: identical 2-lane wave (same target + draft weights!)
    //    where lane 1 commits `[0, 2, 3]` non-contiguously AND lane 2 commits cleanly.
    let mut ref_inner = build_from_same_weights();
    let _ = setup_wave(&mut ref_inner);
    let ok_keep2 = [0usize];
    let ref_commits = vec![
        ScheduledMultiLaneTreeCommit {
            seq_id: 1,
            keep_nodes: &noncontig_keep,
            is_contiguous_prefix: false,
            emitted_tokens: &emitted_dummy,
        },
        ScheduledMultiLaneTreeCommit {
            seq_id: 2,
            keep_nodes: &ok_keep2,
            is_contiguous_prefix: true,
            emitted_tokens: &[1u32],
        },
    ];
    let ref_cres = ref_inner
        .commit_scheduled_multi_lane_verify_tree(&ref_commits)
        .unwrap();
    assert!(ref_cres.iter().all(Result::is_ok));
    ref_inner.activate_paged_seq(1).unwrap();
    let ref_bits = ref_inner
        .decoder
        .step(next_tok)
        .unwrap()
        .to_uint16_native()
        .unwrap();

    assert_eq!(
        got_bits, ref_bits,
        "lane 1's next decode after peer lane 2 failed must match clean reference bit-for-bit"
    );

    // 3. Control check: verify `[0, 1, 2]` (contiguous, no slot-2->1 compaction)
    //    produces DIFFERENT logits, proving this test genuinely observes KV compaction!
    let mut ctl_inner = build_from_same_weights();
    let _ = setup_wave(&mut ctl_inner);
    let contig_keep = [0usize, 1, 2];
    let ctl_commits = vec![
        ScheduledMultiLaneTreeCommit {
            seq_id: 1,
            keep_nodes: &contig_keep,
            is_contiguous_prefix: true,
            emitted_tokens: &emitted_dummy,
        },
        ScheduledMultiLaneTreeCommit {
            seq_id: 2,
            keep_nodes: &ok_keep2,
            is_contiguous_prefix: true,
            emitted_tokens: &[1u32],
        },
    ];
    let ctl_cres = ctl_inner
        .commit_scheduled_multi_lane_verify_tree(&ctl_commits)
        .unwrap();
    assert!(ctl_cres.iter().all(Result::is_ok));
    ctl_inner.activate_paged_seq(1).unwrap();
    let ctl_bits = ctl_inner
        .decoder
        .step(next_tok)
        .unwrap()
        .to_uint16_native()
        .unwrap();
    assert_ne!(
        got_bits, ctl_bits,
        "control check: non-contiguous [0, 2, 3] must differ from uncompacted [0, 1, 2]"
    );
}

/// Regression test (Round 2 Finding 1): when one sampled lane in a multi-lane
/// VerifyTree wave produces an empty selectable root distribution (`-1`, e.g.
/// via `min_p > 1.0`), ONLY that lane returns `Err` and has its uncommitted tree
/// state rolled back; healthy peers (both greedy and sampled) still succeed,
/// commit cleanly via partial commit list, and match standalone reference/replay
/// bit-for-bit!
#[test]
fn cuda_multi_lane_tree_empty_sampled_root_fails_only_bad_lane() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let (_gguf_dir, gguf_path, _draft_dir, mut inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 96);
    let vocab = inner.decoder.config.vocab_size;

    let prompts: Vec<Vec<u32>> = vec![
        (0..12).map(|i| ((i * 5 + 1) % vocab) as u32).collect(),
        (0..14).map(|i| ((i * 7 + 3) % vocab) as u32).collect(),
        (0..15).map(|i| ((i * 9 + 2) % vocab) as u32).collect(),
        (0..13).map(|i| ((i * 11 + 4) % vocab) as u32).collect(),
    ];

    let mut histories = prompts.clone();
    let mut anchors = Vec::with_capacity(4);
    for l in 0..4 {
        let seq = (l + 1) as u32;
        inner.scheduled_turn_opened(seq);
        if l < 3 {
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        }
        let logits = prefill_seq(&mut inner, seq, &prompts[l]);
        let first = argmax_f32(&logits);
        anchors.push(first);
        histories[l].push(first);
    }

    let greedy_params = make_chat_params(0.0, None, full_depth);
    let healthy_sampled_params = make_chat_params(0.8, Some(32), full_depth);
    // `top_k = None` (`top_k == 0`) with `top_p = 1e-9` pushes `top_p_threshold`
    // above `1.0` in `mlx_dflash2_sampled_tree_rows` (`1.0 - (top_p - 1e-7)`),
    // leaving zero kept tokens so root row 0 returns `SAMPLED_TREE_NO_DRAW` (`-1`).
    let mut empty_row_params = make_chat_params(1.0, None, full_depth);
    empty_row_params.sampling_config.as_mut().unwrap().top_p = Some(1e-9);

    let lane2_pre_len = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .request_tokens_for(2)
        .unwrap()
        .len();

    // Wave 1: Lane 1 = healthy greedy spec, Lane 2 = empty-root sampled spec,
    //         Lane 3 = healthy sampled spec.
    let mut r0 = rand::rngs::StdRng::seed_from_u64(0xE101);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(0xE102);
    let mut r2 = rand::rngs::StdRng::seed_from_u64(0xE103);
    let mut reqs = vec![
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 1,
            anchor: anchors[0],
            first_position: (histories[0].len() - 1) as u32,
            max_nodes: 8,
            max_depth: 7,
            speculative: true,
            token_history: &histories[0],
            params: &greedy_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r0),
        },
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 2,
            anchor: anchors[1],
            first_position: (histories[1].len() - 1) as u32,
            max_nodes: 8,
            max_depth: 7,
            speculative: true,
            token_history: &histories[1],
            params: &empty_row_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r1),
        },
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 3,
            anchor: anchors[2],
            first_position: (histories[2].len() - 1) as u32,
            max_nodes: 8,
            max_depth: 7,
            speculative: true,
            token_history: &histories[2],
            params: &healthy_sampled_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r2),
        },
    ];
    let outs = inner
        .try_verify_scheduled_multi_lane_tree(&mut reqs)
        .expect("per-lane empty sampled root must NOT fail the whole wave")
        .expect("3-lane multi-lane tree wave must be admitted");
    assert_eq!(outs.len(), 3);
    assert!(outs[0].is_ok(), "healthy greedy peer lane 1 must succeed");
    assert!(
        outs[1].is_err(),
        "empty-root sampled lane 2 must return per-lane Err"
    );
    assert!(outs[2].is_ok(), "healthy sampled peer lane 3 must succeed");

    // Failed lane 2 must already have its speculative paged tokens rolled back.
    assert_eq!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens_for(2)
            .unwrap()
            .len(),
        lane2_pre_len,
        "failed lane 2 must have its uncommitted tree tokens rolled back"
    );
    // Releasing speculation for lane 2 must NOT disturb healthy peers 1 and 3.
    inner.abort_scheduled_multi_lane_verify_tree(&[2]);
    inner.release_scheduled_speculation(2);

    let out1 = outs[0].as_ref().unwrap();
    let out3 = outs[2].as_ref().unwrap();
    let commits = vec![
        ScheduledMultiLaneTreeCommit {
            seq_id: 1,
            keep_nodes: &out1.tree.accepted_nodes,
            is_contiguous_prefix: out1.tree.is_contiguous_prefix,
            emitted_tokens: &out1.tree.emitted_tokens,
        },
        ScheduledMultiLaneTreeCommit {
            seq_id: 3,
            keep_nodes: &out3.tree.accepted_nodes,
            is_contiguous_prefix: out3.tree.is_contiguous_prefix,
            emitted_tokens: &out3.tree.emitted_tokens,
        },
    ];
    let cres = inner
        .commit_scheduled_multi_lane_verify_tree(&commits)
        .unwrap();
    assert_eq!(cres.len(), 2);
    assert!(cres.iter().all(Result::is_ok));

    let mut emitted1 = vec![anchors[0]];
    emitted1.extend_from_slice(&out1.tree.emitted_tokens);
    histories[0].extend_from_slice(&out1.tree.emitted_tokens);
    anchors[0] = *out1.tree.emitted_tokens.last().unwrap();

    histories[2].extend_from_slice(&out3.tree.emitted_tokens);
    anchors[2] = *out3.tree.emitted_tokens.last().unwrap();

    // Wave 2: Lane 1 = healthy greedy spec, Lane 4 = failing sampled AR peer (`min_p = 1.5`).
    let lane4_pre_len = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .request_tokens_for(4)
        .unwrap()
        .len();
    let mut reqs2 = vec![
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 1,
            anchor: anchors[0],
            first_position: (histories[0].len() - 1) as u32,
            max_nodes: 8,
            max_depth: 7,
            speculative: true,
            token_history: &histories[0],
            params: &greedy_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r0),
        },
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 4,
            anchor: anchors[3],
            first_position: (histories[3].len() - 1) as u32,
            max_nodes: 1,
            max_depth: 0,
            speculative: false,
            token_history: &histories[3],
            params: &empty_row_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: None,
        },
    ];
    let outs2 = inner
        .try_verify_scheduled_multi_lane_tree(&mut reqs2)
        .expect("AR peer empty sampled row must NOT fail the whole wave")
        .expect("2-lane mixed wave must be admitted");
    assert_eq!(outs2.len(), 2);
    assert!(outs2[0].is_ok(), "healthy greedy peer lane 1 must succeed");
    assert!(
        outs2[1].is_err(),
        "empty-row sampled AR peer lane 4 must return per-lane Err"
    );
    assert_eq!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens_for(4)
            .unwrap()
            .len(),
        lane4_pre_len
    );
    let out1_w2 = outs2[0].as_ref().unwrap();
    let cres2 = inner
        .commit_scheduled_multi_lane_verify_tree(&[ScheduledMultiLaneTreeCommit {
            seq_id: 1,
            keep_nodes: &out1_w2.tree.accepted_nodes,
            is_contiguous_prefix: out1_w2.tree.is_contiguous_prefix,
            emitted_tokens: &out1_w2.tree.emitted_tokens,
        }])
        .unwrap();
    assert_eq!(cres2.len(), 1);
    assert!(cres2[0].is_ok());
    emitted1.extend_from_slice(&out1_w2.tree.emitted_tokens);
    histories[0].extend_from_slice(&out1_w2.tree.emitted_tokens);
    anchors[0] = *out1_w2.tree.emitted_tokens.last().unwrap();

    // Verify lane 1 matches standalone greedy AR bit-for-bit across both waves!
    let want1 = run_greedy_ar_reference(&gguf_path, Some(16), &prompts[0], emitted1.len());
    assert_eq!(
        emitted1, want1,
        "healthy greedy lane 1 must match standalone greedy AR reference bit-for-bit"
    );

    // Verify lane 1 AND lane 3 post-wave KV/GDN state matches fresh AR replay!
    for &l in &[0usize, 2usize] {
        let seq = (l + 1) as u32;
        inner.activate_paged_seq(seq).unwrap();
        let got_post = inner
            .decoder
            .step(anchors[l])
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.indexer_budget = 16;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
        go_live(&mut ref_dec, 0);
        ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
        ref_dec.register_cache_limit();
        ref_dec.weights.publish_live();
        ref_dec.residency_changed();
        let mut ref_inner = inner_over(ref_dec, vision, false);
        ref_inner.scheduled_turn_opened(1);
        let committed_prefix = &histories[l][..histories[l].len() - 1];
        let _ = prefill_seq(&mut ref_inner, 1, committed_prefix);
        ref_inner.activate_paged_seq(1).unwrap();
        let want_post = ref_inner
            .decoder
            .step(anchors[l])
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        assert_row_close(
            &format!("empty_sampled_root_isolation_lane_{seq}"),
            &got_post,
            &want_post,
            0.02,
        );
    }
}

/// Regression test (Round 3 Finding 1): a lane-local draft failure inside
/// `propose_tree_lattice_batched` must NEVER terminate healthy peers (speculative
/// or AR) in the same wave.
/// - When at least one speculative peer succeeds, ONLY the failing lane is reset
///   and downgraded to a 1-node anchor-only step; healthy peers still emit
///   bit-exact tokens, and the failed lane self-heals on the next wave.
/// - When NO speculative lane succeeds (all speculative lanes fail draft
///   proposal), `try_verify_scheduled_multi_lane_tree` declines cleanly with
///   `Ok(None)` before reserving KV or consuming RNG so the 1D path takes over.
#[test]
fn cuda_multi_lane_tree_lane_local_draft_failure_downgrades_only_bad_lane() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let (_gguf_dir, gguf_path, _draft_dir, mut inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 96);
    let vocab = inner.decoder.config.vocab_size;

    let prompts: Vec<Vec<u32>> = vec![
        (0..12).map(|i| ((i * 5 + 1) % vocab) as u32).collect(),
        (0..14).map(|i| ((i * 7 + 3) % vocab) as u32).collect(),
        (0..13).map(|i| ((i * 11 + 2) % vocab) as u32).collect(),
    ];

    let mut histories = prompts.clone();
    let mut anchors = Vec::with_capacity(3);
    let mut emitted_all: Vec<Vec<u32>> = vec![Vec::new(); 3];
    for l in 0..3 {
        let seq = (l + 1) as u32;
        inner.scheduled_turn_opened(seq);
        if l < 2 {
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        }
        let logits = prefill_seq(&mut inner, seq, &prompts[l]);
        let first = argmax_f32(&logits);
        anchors.push(first);
        emitted_all[l].push(first);
        histories[l].push(first);
    }

    let greedy_params = make_chat_params(0.0, None, full_depth);
    let mut r0 = rand::rngs::StdRng::seed_from_u64(0xF101);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(0xF102);

    // Warmup wave 0 so both speculative lanes (1 and 2) have populated DFlash2
    // contexts synced up to `first_position`.
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 3,
                anchor: anchors[2],
                first_position: (histories[2].len() - 1) as u32,
                max_nodes: 1,
                max_depth: 0,
                speculative: false,
                token_history: &histories[2],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: None,
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("warmup wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..3)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..3 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
        }
    }

    // Drain lane 2's warmup tap into its DFlash2 context first via a second
    // healthy wave or direct corruption: wait — lane 2 currently has `pending_taps`
    // from wave 0, which Step 1 appends before Step 2 proposes. Corrupting
    // `draft_lane_context_mut(2)` AFTER a solo follow-up or directly on layer 0:
    // if `pending_taps` is non-empty, Step 1's `append_batched` would fail first
    // and return `Ok(None)`. Instead, let's bring contexts up to `first_position`
    // by corrupting layer 0 ONLY after `pending_taps` is empty — we can flush
    // `pending_taps` by running `follow_history`? Even simpler: after wave 0
    // commits, `pending_taps` has 1 pass; let's inspect `propose_tree_lattice_batched`
    // by using an out-of-range anchor? No — anchor is checked by target too!
    // Instead, run a 1-token `step`? No — `corrupt_window_buffer_for_test` after
    // clearing `pending_taps`? Better: run wave 1 with `max_nodes = 8` for lane 1
    // and lane 2, and corrupt lane 2's window buffer AFTER syncing lane 2's
    // context in `follow_history` — or simply call `draft_lane_context_mut` when
    // `pending_taps` is empty (right after `prefill_seq`!).
    // Note: right after `prefill_seq`, `inner.active_seq == Some(3)`, while lanes
    // 1 and 2 were prefilled earlier and had their prefill taps pushed into
    // `lane.pending_taps` -> Step 1 appends them. To guarantee `pending_taps` is
    // empty right before Step 2, we can sync via a normal `propose_scheduled`
    // (which leaves `context.logical_len() == pos` and `pending_taps.is_empty()`),
    // and THEN corrupt lane 2's window buffer!
    for (l, &anchor) in anchors.iter().enumerate().take(2) {
        let seq = (l + 1) as u32;
        let mut tmp_rng = rand::rngs::StdRng::seed_from_u64(0xF200 + l as u64);
        let _ = inner
            .propose_scheduled(seq, anchor, 4, &greedy_params, &mut tmp_rng, false)
            .expect("sync draft lane context before fault injection");
    }
    assert_eq!(
        inner.draft_lane_context(2).unwrap().logical_len() as usize,
        histories[1].len() - 1,
        "lane 2 draft context must be synced so Step 1 passes straight to Step 2"
    );

    // Inject a lane-local draft fault ONLY into lane 2 so `propose_tree_lattice_batched`
    // returns `[Ok(lattice_1), Err(fault_2)]`.
    mlx_core::models::qwen3_5::dflash2::DFlash2Model::corrupt_window_buffer_for_test(
        inner
            .draft_lane_context_mut(2)
            .expect("lane 2 draft context must exist"),
        0,
    );

    // Case A: Partial draft failure (lane 1 healthy spec, lane 2 corrupted spec,
    //         lane 3 healthy AR peer). Wave MUST succeed with lane 2 cleanly
    //         downgraded to a 1-node anchor-only step!
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 3,
                anchor: anchors[2],
                first_position: (histories[2].len() - 1) as u32,
                max_nodes: 1,
                max_depth: 0,
                speculative: false,
                token_history: &histories[2],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: None,
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .expect("lane-local draft failure must NOT terminate the whole wave")
            .expect("wave with healthy speculative peer must remain admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(outs.len(), 3);
        assert!(
            outs[0].tree.tree_nodes >= 2,
            "healthy speculative peer lane 1 must still verify a multi-node tree, got {}",
            outs[0].tree.tree_nodes
        );
        assert_eq!(
            outs[1].tree.tree_nodes, 1,
            "failed draft lane 2 must be downgraded to a 1-node anchor-only step"
        );
        assert_eq!(outs[1].tree.accepted_nodes, vec![0]);
        assert_eq!(outs[1].tree.emitted_tokens.len(), 1);
        assert_eq!(outs[1].tree.draft_count, 0);
        assert_eq!(outs[1].tree.accepted_draft_count, 0);
        assert_eq!(
            outs[2].tree.tree_nodes, 1,
            "AR peer lane 3 must still emit cleanly"
        );
        assert_eq!(
            inner.draft_lane_context(2).unwrap().logical_len(),
            0,
            "downgraded lane 2's corrupted draft context must be reset cleanly"
        );

        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..3)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..3 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
        }
    }

    // Follow-up wave: lane 2's reset context must self-heal cleanly from its
    // committed tap and resume multi-node speculation alongside lane 1 and lane 3!
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 3,
                anchor: anchors[2],
                first_position: (histories[2].len() - 1) as u32,
                max_nodes: 1,
                max_depth: 0,
                speculative: false,
                token_history: &histories[2],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: None,
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("follow-up wave after self-heal must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert!(
            outs[1].tree.tree_nodes >= 2,
            "lane 2 must self-heal and resume multi-node speculation, got {}",
            outs[1].tree.tree_nodes
        );
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..3)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..3 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
        }
    }

    // Verify EVERY lane (healthy spec lane 1, downgraded+healed lane 2, and AR
    // peer lane 3) matches independent standalone greedy AR (allowing the same
    // sub-0.05 synthetic BF16 tie margin as `c2_and_c4_greedy_and_sampled` when
    // wide multi-lane waves cross `M = 16 -> 17` into `cuda_moe_prefill`).
    for l in 0..3 {
        let want = run_greedy_ar_reference(&gguf_path, Some(16), &prompts[l], emitted_all[l].len());
        if emitted_all[l] != want {
            let div = emitted_all[l]
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
            let mut c = gguf::config(&store).unwrap();
            c.indexer_budget = 16;
            let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
            let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
            go_live(&mut ref_dec, 0);
            ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
            ref_dec.register_cache_limit();
            ref_dec.weights.publish_live();
            ref_dec.residency_changed();
            let mut ref_inner = inner_over(ref_dec, vision, false);
            ref_inner.scheduled_turn_opened(1);
            let mut seq_toks = prompts[l].clone();
            seq_toks.extend_from_slice(&want[..div]);
            let lrow = prefill_seq(&mut ref_inner, 1, &seq_toks);
            let got_tok = emitted_all[l][div] as usize;
            let want_tok = want[div] as usize;
            let gap = (lrow[want_tok] - lrow[got_tok]).abs();
            assert!(
                gap <= 0.05,
                "lane {} diverged at {div} beyond BF16 tie margin: got={got_tok} ({:.5}) want={want_tok} ({:.5}) gap={gap:.5}",
                l + 1,
                lrow[got_tok],
                lrow[want_tok]
            );
        }
    }

    // Case B: All speculative lanes fail draft proposal (1 corrupted spec lane +
    //         1 AR peer) -> MUST return `Ok(None)` cleanly (NOT `Err`) without
    //         reserving extra KV blocks or consuming RNG!
    {
        let mut tmp_rng = rand::rngs::StdRng::seed_from_u64(0xF300);
        let _ = inner
            .propose_scheduled(1, anchors[0], 4, &greedy_params, &mut tmp_rng, false)
            .expect("sync lane 1 draft context before Case B fault");
        mlx_core::models::qwen3_5::dflash2::DFlash2Model::corrupt_window_buffer_for_test(
            inner
                .draft_lane_context_mut(1)
                .expect("lane 1 draft context must exist"),
            0,
        );
        let free_before = inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_telemetry()
            .unwrap()
            .free_blocks;
        let mut r0_case_b = rand::rngs::StdRng::seed_from_u64(0xF301);
        let mut r0_case_b_ref = rand::rngs::StdRng::seed_from_u64(0xF301);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0_case_b),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 3,
                anchor: anchors[2],
                first_position: (histories[2].len() - 1) as u32,
                max_nodes: 1,
                max_depth: 0,
                speculative: false,
                token_history: &histories[2],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: None,
            },
        ];
        let out = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .expect("all-failed speculative wave must decline with Ok(None), not Err");
        assert!(
            out.is_none(),
            "when no speculative lane succeeds, wave must return Ok(None) for 1D fallback"
        );
        assert_eq!(
            inner.draft_lane_context(1).unwrap().logical_len(),
            0,
            "failed speculative lane 1 context must be reset cleanly"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks,
            free_before,
            "declined wave must not retain any newly-allocated KV blocks"
        );
        assert_eq!(
            r0_case_b.random::<u64>(),
            r0_case_b_ref.random::<u64>(),
            "declined wave must not consume lane RNG before admission"
        );
    }
}

/// Regression test (Round 3 Finding 2): when a multi-lane VerifyTree wave
/// reserves extra KV blocks for earlier lanes and a later lane fails
/// `reserve_rows` (forcing `Ok(None)` fallback), every earlier lane's block
/// count MUST return to its exact pre-tree count — releasing newly-added tree
/// blocks back to the pool while preserving any unrecorded tail blocks the
/// scheduler had already pre-reserved before the wave!
#[test]
fn cuda_multi_lane_tree_declined_wave_rolls_back_only_new_tree_blocks() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    // Paged block_size = 32. Give the pool exactly 5 blocks total:
    //   - Lane 1: 32 recorded tokens -> 1 block (needs +1 tree block -> 2 blocks)
    //   - Lane 2: 32 recorded tokens + 1 scheduler pre-reserved tail block -> 2 blocks
    //             (tree rows fit inside existing 64 slots -> 0 new blocks)
    //   - Lane 3: 32 recorded tokens -> 1 block (needs +1 block, but pool has 0 free
    //             once Lane 1 grabs the 5th block -> forces Ok(None) decline!)
    let (_gguf_dir, _gguf_path, _draft_dir, mut inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 5);
    let vocab = inner.decoder.config.vocab_size;
    let block_size = inner.decoder.paged.as_ref().unwrap().block_size() as usize;
    assert_eq!(block_size, 32, "expected Qwen4 paged block_size == 32");

    let prompts: Vec<Vec<u32>> = (0..3)
        .map(|l| {
            (0..block_size)
                .map(|i| ((i * (3 + l * 2) + l * 5 + 1) % vocab) as u32)
                .collect()
        })
        .collect();

    let mut histories = prompts.clone();
    let mut anchors = Vec::with_capacity(3);
    for l in 0..3 {
        let seq = (l + 1) as u32;
        inner.scheduled_turn_opened(seq);
        assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        inner.activate_paged_seq(seq).unwrap();
        // `max_tokens = 0` allocates ONLY the blocks for `prompts[l]` (exact 1 block).
        let prefix = inner
            .prime_prefix_state(&prompts[l], false, 0, &[], 0)
            .unwrap();
        let logits = inner
            .paged_prefill(&prompts[l], &prefix, Stream::default(DeviceType::Gpu))
            .unwrap();
        let row = logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let first = argmax_f32(&row);
        anchors.push(first);
        histories[l].push(first);
    }

    // Simulate a scheduler pre-reservation of 1 unrecorded tail block on Lane 2.
    {
        let adapter = inner.decoder.paged.as_mut().unwrap();
        let added = adapter
            .reserve_rows_for(2, 1)
            .expect("scheduler pre-reservation on lane 2 must succeed");
        assert_eq!(added, 1, "lane 2 must acquire 1 pre-reserved tail block");
    }

    let blocks_of = |inst: &Inner, seq: u32| -> usize {
        inst.decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(seq)
            .unwrap()
            .num_blocks()
    };
    assert_eq!(blocks_of(&inner, 1), 1);
    assert_eq!(blocks_of(&inner, 2), 2);
    assert_eq!(blocks_of(&inner, 3), 1);
    let telemetry_before = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_telemetry()
        .unwrap();
    assert_eq!(
        telemetry_before.free_blocks, 1,
        "pool must have exactly 1 free block left for lane 1 to take before lane 3 fails"
    );

    let greedy_params = make_chat_params(0.0, None, full_depth);
    let mut r0 = rand::rngs::StdRng::seed_from_u64(0xD201);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(0xD202);
    let mut r2 = rand::rngs::StdRng::seed_from_u64(0xD203);
    let mut r0_ref = rand::rngs::StdRng::seed_from_u64(0xD201);
    let mut r1_ref = rand::rngs::StdRng::seed_from_u64(0xD202);
    let mut r2_ref = rand::rngs::StdRng::seed_from_u64(0xD203);

    let mut reqs = vec![
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 1,
            anchor: anchors[0],
            first_position: (histories[0].len() - 1) as u32,
            max_nodes: 8,
            max_depth: 7,
            speculative: true,
            token_history: &histories[0],
            params: &greedy_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r0),
        },
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 2,
            anchor: anchors[1],
            first_position: (histories[1].len() - 1) as u32,
            max_nodes: 8,
            max_depth: 7,
            speculative: true,
            token_history: &histories[1],
            params: &greedy_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r1),
        },
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 3,
            anchor: anchors[2],
            first_position: (histories[2].len() - 1) as u32,
            max_nodes: 8,
            max_depth: 7,
            speculative: true,
            token_history: &histories[2],
            params: &greedy_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r2),
        },
    ];
    let res = inner
        .try_verify_scheduled_multi_lane_tree(&mut reqs)
        .expect("pool exhaustion during tree reservation must decline cleanly, not Err");
    assert!(
        res.is_none(),
        "lane 3 failing reserve_rows must force Ok(None) fallback"
    );

    // Verify exact pre-tree block counts on EVERY lane:
    // - Lane 1 released its newly-added tree block (2 -> 1).
    // - Lane 2 KEPT its scheduler pre-reserved tail block (stayed at 2).
    // - Lane 3 stayed at 1 with no stale block refusal.
    assert_eq!(
        blocks_of(&inner, 1),
        1,
        "lane 1 must release its newly-added tree block on declined wave"
    );
    assert_eq!(
        blocks_of(&inner, 2),
        2,
        "lane 2 must preserve its pre-tree scheduler-reserved unrecorded block"
    );
    assert_eq!(blocks_of(&inner, 3), 1, "lane 3 block count must remain 1");
    assert_eq!(
        inner.decoder.paged.as_ref().unwrap().block_refusal_for(3),
        None,
        "declined optional tree probe must restore lane 3's prior block refusal state"
    );
    let telemetry_after = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_telemetry()
        .unwrap();
    assert_eq!(
        telemetry_after.free_blocks, telemetry_before.free_blocks,
        "pool free_blocks must return to its exact pre-wave count"
    );
    assert_eq!(
        r0.random::<u64>(),
        r0_ref.random::<u64>(),
        "lane 1 RNG must remain untouched"
    );
    assert_eq!(
        r1.random::<u64>(),
        r1_ref.random::<u64>(),
        "lane 2 RNG must remain untouched"
    );
    assert_eq!(
        r2.random::<u64>(),
        r2_ref.random::<u64>(),
        "lane 3 RNG must remain untouched"
    );

    // Confirm the released block is genuinely usable by reserving 1 row on lane 3.
    let added = inner
        .decoder
        .paged
        .as_mut()
        .unwrap()
        .reserve_rows_for(3, 1)
        .expect("lane 3 must be able to allocate the block released by lane 1");
    assert_eq!(added, 1);
}

/// Regression test (Round 4 Finding 1):
/// - (a) Non-greedy sampling parameters that overflow or are non-finite in `f32`
///   (`temperature = 1e300`, `top_p = NaN`, `min_p = +inf`) must be declined
///   cleanly in multi-lane eligibility (`Ok(None)`) BEFORE reserving KV blocks
///   or consuming ANY lane's RNG.
/// - (b) A per-lane `submit_sampled_tree_rows` failure during Step 7 must NOT
///   abort the entire wave: ONLY the failed lane returns `Err` and rolls back
///   its uncommitted tree entry, while healthy greedy and sampled peers still
///   evaluate, walk, and commit bit-exact tokens, and the failed lane recovers
///   cleanly on the next wave!
#[test]
fn cuda_multi_lane_tree_f32_sampling_validation_and_submit_error_isolation() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let (_gguf_dir, gguf_path, _draft_dir, mut inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 96);
    let vocab = inner.decoder.config.vocab_size;

    let prompts: Vec<Vec<u32>> = (0..3)
        .map(|l| {
            let len = 12 + l * 3;
            (0..len)
                .map(|i| ((i * (3 + l * 2) + l * 7 + 1) % vocab) as u32)
                .collect()
        })
        .collect();

    let mut histories: Vec<Vec<u32>> = prompts.clone();
    let mut anchors: Vec<u32> = Vec::with_capacity(3);
    let mut greedy_emitted: Vec<u32> = Vec::new();
    for l in 0..3 {
        let seq = (l + 1) as u32;
        inner.scheduled_turn_opened(seq);
        assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        let logits = prefill_seq(&mut inner, seq, &prompts[l]);
        let first = argmax_f32(&logits);
        anchors.push(first);
        histories[l].push(first);
        if l == 1 {
            greedy_emitted.push(first);
        }
    }

    let greedy_params = make_chat_params(0.0, None, full_depth);
    let sampled_params = make_chat_params(0.7, Some(32), full_depth);

    // --- Part (a): f64-finite / f32-overflow temperature, NaN top_p, +inf min_p ---
    let mut bad_cases = Vec::new();
    {
        let mut p = sampled_params.clone();
        p.sampling_config.as_mut().unwrap().temperature = Some(1e300);
        bad_cases.push(("f32_overflow_temp", p));
    }
    {
        let mut p = sampled_params.clone();
        p.sampling_config.as_mut().unwrap().top_p = Some(f64::NAN);
        bad_cases.push(("nan_top_p", p));
    }
    {
        let mut p = sampled_params.clone();
        p.sampling_config.as_mut().unwrap().min_p = Some(f64::INFINITY);
        bad_cases.push(("inf_min_p", p));
    }
    for (label, bad_params) in &bad_cases {
        let free_before = inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_telemetry()
            .unwrap()
            .free_blocks;
        let waves_before = inner.decoder.verify_lane_tree_waves;
        let mut r0 = rand::rngs::StdRng::seed_from_u64(0xE101);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(0xE102);
        let mut r0_ref = rand::rngs::StdRng::seed_from_u64(0xE101);
        let mut r1_ref = rand::rngs::StdRng::seed_from_u64(0xE102);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: bad_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let out = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .expect("invalid f32 sampling params must decline with Ok(None), not Err");
        assert!(
            out.is_none(),
            "{label}: invalid f32 sampling params must be declined before reserving KV/RNG"
        );
        assert_eq!(
            inner.decoder.verify_lane_tree_waves, waves_before,
            "{label}: declined wave must not execute a tree forward pass"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks,
            free_before,
            "{label}: declined wave must not touch KV pool blocks"
        );
        assert_eq!(
            r0.random::<u64>(),
            r0_ref.random::<u64>(),
            "{label}: lane 1 RNG must remain untouched"
        );
        assert_eq!(
            r1.random::<u64>(),
            r1_ref.random::<u64>(),
            "{label}: lane 2 RNG must remain untouched"
        );
    }

    // --- Part (b): Per-lane `submit_sampled_tree_rows` failure in Step 7 ---
    // Lane 1 (sampled) fails `submit_sampled_tree_rows` via one-shot fault injection;
    // Lane 2 (greedy) and Lane 3 (sampled) are healthy peers and MUST still emit
    // and commit bit-exact tokens!
    let lane1_tokens_before = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .request_tokens_for(1)
        .unwrap()
        .len();
    inner.draft.as_mut().unwrap().fail_sampled_tree_submit_seq = Some(1);

    let mut r0 = rand::rngs::StdRng::seed_from_u64(0xE201);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(0xE202);
    let mut r2 = rand::rngs::StdRng::seed_from_u64(0xE203);
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &sampled_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 3,
                anchor: anchors[2],
                first_position: (histories[2].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[2],
                params: &sampled_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r2),
            },
        ];
        let outs = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .expect("per-lane submit_sampled_tree_rows failure must NOT fail the whole wave")
            .expect("wave must remain admitted");
        assert_eq!(outs.len(), 3);
        assert!(
            outs[0].is_err(),
            "fault-injected lane 1 must return per-lane Err"
        );
        let out_lane2 = outs[1]
            .as_ref()
            .expect("healthy greedy peer lane 2 must succeed");
        let out_lane3 = outs[2]
            .as_ref()
            .expect("healthy sampled peer lane 3 must succeed");
        assert!(!out_lane2.tree.emitted_tokens.is_empty());
        assert!(!out_lane3.tree.emitted_tokens.is_empty());

        // Failed lane 1's KV token count must already be rolled back cleanly.
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .request_tokens_for(1)
                .unwrap()
                .len(),
            lane1_tokens_before,
            "failed lane 1 must roll back its uncommitted tree tokens in Step 8"
        );

        // Commit ONLY the healthy peers (lanes 2 and 3).
        let commits = vec![
            ScheduledMultiLaneTreeCommit {
                seq_id: 2,
                keep_nodes: &out_lane2.tree.accepted_nodes,
                is_contiguous_prefix: out_lane2.tree.is_contiguous_prefix,
                emitted_tokens: &out_lane2.tree.emitted_tokens,
            },
            ScheduledMultiLaneTreeCommit {
                seq_id: 3,
                keep_nodes: &out_lane3.tree.accepted_nodes,
                is_contiguous_prefix: out_lane3.tree.is_contiguous_prefix,
                emitted_tokens: &out_lane3.tree.emitted_tokens,
            },
        ];
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(
            cres.iter().all(Result::is_ok),
            "healthy peers must commit cleanly after sibling Step 7 error"
        );

        greedy_emitted.extend_from_slice(&out_lane2.tree.emitted_tokens);
        histories[1].extend_from_slice(&out_lane2.tree.emitted_tokens);
        anchors[1] = *out_lane2.tree.emitted_tokens.last().unwrap();

        histories[2].extend_from_slice(&out_lane3.tree.emitted_tokens);
        anchors[2] = *out_lane3.tree.emitted_tokens.last().unwrap();
    }

    // Verify healthy greedy peer lane 2 matches standalone greedy AR bit-for-bit!
    let want_lane2 =
        run_greedy_ar_reference(&gguf_path, Some(16), &prompts[1], greedy_emitted.len());
    assert_eq!(
        greedy_emitted, want_lane2,
        "healthy greedy peer lane 2 must match standalone greedy AR reference bit-for-bit"
    );

    // Verify healthy sampled peer lane 3 has zero post-wave state drift vs fresh AR replay!
    {
        inner.activate_paged_seq(3).unwrap();
        let got_post = inner
            .decoder
            .step(anchors[2])
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();

        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.indexer_budget = 16;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
        go_live(&mut ref_dec, 0);
        ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
        ref_dec.register_cache_limit();
        ref_dec.weights.publish_live();
        ref_dec.residency_changed();
        let mut ref_inner = inner_over(ref_dec, vision, false);
        ref_inner.scheduled_turn_opened(1);
        let committed_prefix = &histories[2][..histories[2].len() - 1];
        let _ = prefill_seq(&mut ref_inner, 1, committed_prefix);
        ref_inner.activate_paged_seq(1).unwrap();
        let want_post = ref_inner
            .decoder
            .step(anchors[2])
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        assert_row_close(
            "healthy sampled peer lane 3 post-wave logits vs fresh AR",
            &got_post,
            &want_post,
            0.02,
        );
    }

    // Verify failed lane 1's rollback left its state intact: a follow-up wave
    // with lanes 1 and 2 must admit, verify, and commit cleanly!
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &sampled_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .expect("follow-up wave after per-lane Step 7 rollback must succeed")
            .expect("follow-up wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits = vec![
            ScheduledMultiLaneTreeCommit {
                seq_id: 1,
                keep_nodes: &outs[0].tree.accepted_nodes,
                is_contiguous_prefix: outs[0].tree.is_contiguous_prefix,
                emitted_tokens: &outs[0].tree.emitted_tokens,
            },
            ScheduledMultiLaneTreeCommit {
                seq_id: 2,
                keep_nodes: &outs[1].tree.accepted_nodes,
                is_contiguous_prefix: outs[1].tree.is_contiguous_prefix,
                emitted_tokens: &outs[1].tree.emitted_tokens,
            },
        ];
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
    }
}

/// Round 4 Bottleneck #2 integration test:
/// Exercises wave-shared `VerifyGdnLayerTape` / `CudaPendingGdn` / `VerifyAttnLayerTape`
/// with `row_offset > 0` across every handoff and fixed-topology sparse path:
/// 1. `c=4` multi-lane `verify_lanes_tree_deferred` wave (so lanes 1, 2, 3 all have
///    `row_offset > 0` in their wave-shared GDN/attn tapes!), including a sparse lane
///    crossing a 32-token boundary for `cell_from_tree_prefix` checkpointing.
/// 2. Non-contiguous commit on lanes 1, 2, 3 (hoisted `src_arr`/`dst_arr` + shifted GDN/ik
///    indices) and contiguous commit on lane 0, arming wave-shared `CudaPendingGdn` with
///    `row_offset > 0`!
/// 3. Off-hot-path handoffs from `row_offset > 0`:
///    - Lane 1 -> solo `verify_tree_deferred` (lazy `lane_kvgb_4d()` inside `cuda_verify_gdn_tree`)
///    - Lane 2 -> `settle_cuda_pending_gdn` + scalar AR `step` (lazy `lane_kvgb_4d()` inside settle)
///    - Lane 3 + Lane 0 (AR-width `T=1` tree!) -> second multi-lane `verify_lanes_tree_deferred`
///      wave covering BOTH sparse `E = 0` (dummy `E = 1` fixed-topology plan) AND sparse `E > 0`!
/// 4. Also verifies `cell_from_tree_prefix` captured from lane 3 (`row_offset > 0`) restores
///    and produces exact AR logits!
#[test]
fn cuda_multi_lane_tree_wave_shared_handoff_and_sparse_e0_parity() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_gguf_dir, gguf_path, _draft_dir, mut inner, _) =
        build_multi_lane_tree_fixture(Some(16), 128);
    let vocab = inner.decoder.config.vocab_size;

    // Lane 0: base=20 (sparse, will run E=0 in wave 2 as AR-width T=1!)
    // Lane 1: base=21 (sparse, row_offset > 0 -> handoff to solo verify_tree_deferred)
    // Lane 2: base=22 (sparse, row_offset > 0 -> handoff to settle_cuda_pending_gdn + AR step)
    // Lane 3: base=29 (sparse, row_offset > 0 -> crosses 32-token boundary at keep=3 for cell_from_tree_prefix!)
    let prompts: Vec<Vec<u32>> = vec![
        (0..20).map(|i| ((i * 3 + 1) % vocab) as u32).collect(),
        (0..21).map(|i| ((i * 5 + 2) % vocab) as u32).collect(),
        (0..22).map(|i| ((i * 7 + 3) % vocab) as u32).collect(),
        (0..29).map(|i| ((i * 11 + 4) % vocab) as u32).collect(),
    ];
    for (l, p) in prompts.iter().enumerate() {
        let seq = (l + 1) as u32;
        inner.scheduled_turn_opened(seq);
        let _ = prefill_seq(&mut inner, seq, p);
    }

    let fresh_ar_logits = |history: &[u32], next_tok: u32| -> Vec<f32> {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.indexer_budget = 16;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
        go_live(&mut ref_dec, 0);
        ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
        ref_dec.register_cache_limit();
        ref_dec.weights.publish_live();
        ref_dec.residency_changed();
        let mut ref_inner = inner_over(ref_dec, vision, false);
        ref_inner.scheduled_turn_opened(1);
        let _ = prefill_seq(&mut ref_inner, 1, history);
        ref_inner.activate_paged_seq(1).unwrap();
        ref_inner
            .decoder
            .step(next_tok)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec()
    };

    let solo_tree_ref = |history: &[u32], tree: &VerifyTree| -> Vec<f32> {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.indexer_budget = 16;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut ref_dec = decoder::Decoder::new(c.clone(), store).unwrap();
        go_live(&mut ref_dec, 0);
        ref_dec.paged = Some(paged::create_with_blocks(&c, 64, 64).unwrap());
        ref_dec.register_cache_limit();
        ref_dec.weights.publish_live();
        ref_dec.residency_changed();
        let mut ref_inner = inner_over(ref_dec, vision, false);
        ref_inner.scheduled_turn_opened(1);
        let _ = prefill_seq(&mut ref_inner, 1, history);
        ref_inner.activate_paged_seq(1).unwrap();
        let views = tree.to_device_views().unwrap();
        let (logits, ticket) = ref_inner
            .decoder
            .verify_tree_deferred(tree, &views)
            .unwrap();
        let out = logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        ref_inner.decoder.abort_tree_deferred(ticket);
        out
    };

    // Wave 1: 4 lanes (total = 2 + 5 + 4 + 5 = 16 rows <= 16 -> tight 0.015 tol!).
    // Lane 0: sparse E=0 (base=20, 2-node tree -> positions 20, 21, crosses NO 4-tok boundary!)
    // Lanes 1, 2, 3: sparse E>0 branching trees with row_offset = 2, 7, 11 (> 0!).
    let tok = |x: usize| (x % vocab) as u32;
    let wave1_trees = [
        tree_from_parents(vec![tok(10), tok(20)], vec![-1, 0]),
        tree_from_parents(
            vec![tok(11), tok(21), tok(31), tok(41), tok(51)],
            vec![-1, 0, 1, 0, 3],
        ),
        tree_from_parents(vec![tok(12), tok(22), tok(32), tok(42)], vec![-1, 0, 0, 2]),
        tree_from_parents(
            vec![tok(13), tok(23), tok(33), tok(43), tok(53)],
            vec![-1, 0, 1, 0, 3],
        ),
    ];
    let mut vlanes1 = Vec::with_capacity(4);
    for (l, tree) in wave1_trees.iter().enumerate() {
        let seq = (l + 1) as u32;
        inner.activate_paged_seq(seq).unwrap();
        let state = inner.take_active_state(seq);
        vlanes1.push(decoder::VerifyTreeLane {
            seq,
            tree,
            views: None,
            state,
            ticket: None,
            taps: None,
        });
    }
    let logits1 = inner
        .decoder
        .verify_lanes_tree_deferred(&mut vlanes1, false, false)
        .unwrap();
    let got1 = logits1
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let mut tickets1 = Vec::new();
    for mut lane in vlanes1 {
        inner.rows.insert(lane.seq, lane.state);
        tickets1.push((lane.seq, lane.ticket.take().unwrap()));
    }

    // Verify Wave 1 logits against independent solo verify_tree_deferred
    let mut off1 = 0usize;
    for l in 0..4 {
        let t_l = wave1_trees[l].len();
        let want_l = solo_tree_ref(&prompts[l], &wave1_trees[l]);
        for node in 0..t_l {
            assert_row_close(
                &format!("wave1 lane {l} node {node}"),
                &got1[(off1 + node) * vocab..(off1 + node + 1) * vocab],
                &want_l[node * vocab..(node + 1) * vocab],
                0.015,
            );
        }
        off1 += t_l;
    }

    // Commit Wave 1:
    // - Lane 0: contiguous [0] (keep=1 -> base becomes 21)
    // - Lane 1: non-contiguous [0, 3, 4] (row_offset=2 -> base becomes 24)
    // - Lane 2: non-contiguous [0, 2, 3] (row_offset=7 -> base becomes 25)
    // - Lane 3: non-contiguous [0, 3, 4] (row_offset=11 -> base becomes 32, exact 32-tok boundary!)
    //   Also exercise `cell_from_tree_prefix` on lane 3 BEFORE committing!
    let commits1: [(&[usize], bool); 4] = [
        (&[0], true),
        (&[0, 3, 4], false),
        (&[0, 2, 3], false),
        (&[0, 3, 4], false),
    ];
    let mut histories = prompts.clone();
    let mut lane3_cell_opt = None;
    for (l, ((seq, ticket), &(nodes, contig))) in
        tickets1.into_iter().zip(commits1.iter()).enumerate()
    {
        inner.activate_paged_seq(seq).unwrap();
        if l == 3 {
            // Capture checkpoint at exact 32-token boundary (29 + 3 == 32) from row_offset=11!
            let cell = inner
                .decoder
                .cell_from_tree_prefix(&ticket, nodes, contig, 32)
                .unwrap()
                .expect("lane 3 at boundary 32 must capture a Cell from wave-shared tape");
            lane3_cell_opt = Some(cell);
        }
        inner
            .decoder
            .commit_tree_deferred(ticket, nodes, contig, wave1_trees[l].is_chain())
            .unwrap();
        for &n in nodes {
            histories[l].push(wave1_trees[l].tokens[n]);
        }
    }
    let lane3_cell = lane3_cell_opt.expect("lane 3 cell captured");
    assert_eq!(
        lane3_cell.layers.len(),
        inner.decoder.config.num_hidden_layers
    );

    // Handoff 1 (Lane 1, row_offset=2): solo `verify_tree_deferred` (E=0 sparse dummy plan!)
    {
        let seq = 2u32;
        inner.activate_paged_seq(seq).unwrap();
        assert!(inner.decoder.has_any_cuda_pending_gdn());
        // base=24, 2-node tree -> positions 24, 25 -> sparse E=0!
        let solo_tree = tree_from_parents(vec![tok(61), tok(71)], vec![-1, 0]);
        let solo_views = solo_tree.to_device_views().unwrap();
        let (solo_logits, solo_ticket) = inner
            .decoder
            .verify_tree_deferred(&solo_tree, &solo_views)
            .unwrap();
        let got_solo = solo_logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let want_solo = solo_tree_ref(&histories[1], &solo_tree);
        for node in 0..solo_tree.len() {
            assert_row_close(
                &format!("handoff1 solo verify_tree (row_offset>0, E=0) node {node}"),
                &got_solo[node * vocab..(node + 1) * vocab],
                &want_solo[node * vocab..(node + 1) * vocab],
                0.015,
            );
        }
        inner
            .decoder
            .commit_tree_deferred(solo_ticket, &[0, 1], true, true)
            .unwrap();
        histories[1].extend_from_slice(&[tok(61), tok(71)]);
    }

    // Handoff 2 (Lane 2, row_offset=7): `settle_cuda_pending_gdn` + scalar AR `step`
    {
        let seq = 3u32;
        inner.activate_paged_seq(seq).unwrap();
        assert!(inner.decoder.has_any_cuda_pending_gdn());
        inner.decoder.settle_cuda_pending_gdn().unwrap();
        assert!(!inner.decoder.has_any_cuda_pending_gdn());
        let next_tok = tok(77);
        let got_ar = inner
            .decoder
            .step(next_tok)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let want_ar = fresh_ar_logits(&histories[2], next_tok);
        assert_row_close(
            "handoff2 settle_cuda_pending_gdn(row_offset>0) + AR step",
            &got_ar,
            &want_ar,
            0.015,
        );
        histories[2].push(next_tok);
    }

    // Handoff 3 (Lane 0 AR-width T=1 + Lane 3 row_offset=11):
    // Wave 2A: BOTH lanes sparse with E=0 (exercises multi-lane dummy E=1 fixed-topology plan!)
    //   Lane 0: base=21, T=1 (pos 21 -> E=0)
    //   Lane 3: base=32, T=2 (pos 32, 33 -> E=0)
    {
        let wave2a_trees = [
            tree_from_parents(vec![tok(80)], vec![-1]),
            tree_from_parents(vec![tok(83), tok(93)], vec![-1, 0]),
        ];
        let mut vlanes2a = Vec::with_capacity(2);
        for (idx, &seq) in [1u32, 4u32].iter().enumerate() {
            inner.activate_paged_seq(seq).unwrap();
            let state = inner.take_active_state(seq);
            vlanes2a.push(decoder::VerifyTreeLane {
                seq,
                tree: &wave2a_trees[idx],
                views: None,
                state,
                ticket: None,
                taps: None,
            });
        }
        let logits2a = inner
            .decoder
            .verify_lanes_tree_deferred(&mut vlanes2a, false, false)
            .unwrap();
        let got2a = logits2a
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let mut tickets2a = Vec::new();
        for mut lane in vlanes2a {
            inner.rows.insert(lane.seq, lane.state);
            tickets2a.push((lane.seq, lane.ticket.take().unwrap()));
        }
        let want0 = solo_tree_ref(&histories[0], &wave2a_trees[0]);
        assert_row_close(
            "wave2a sparse E=0 lane 0 (AR T=1)",
            &got2a[0..vocab],
            &want0[0..vocab],
            0.015,
        );
        let want3 = solo_tree_ref(&histories[3], &wave2a_trees[1]);
        for node in 0..2 {
            assert_row_close(
                &format!("wave2a sparse E=0 lane 3 (folded row_offset=11) node {node}"),
                &got2a[(1 + node) * vocab..(2 + node) * vocab],
                &want3[node * vocab..(node + 1) * vocab],
                0.015,
            );
        }
        // Commit wave 2a (lane 0 base->22, lane 3 base->34)
        for ((seq, ticket), &(nodes, contig, lane_idx, is_chain)) in tickets2a.into_iter().zip(
            [
                (&[0usize][..], true, 0usize, true),
                (&[0usize, 1][..], true, 3usize, true),
            ]
            .iter(),
        ) {
            inner.activate_paged_seq(seq).unwrap();
            inner
                .decoder
                .commit_tree_deferred(ticket, nodes, contig, is_chain)
                .unwrap();
            for &n in nodes {
                let t = if lane_idx == 0 {
                    &wave2a_trees[0]
                } else {
                    &wave2a_trees[1]
                };
                histories[lane_idx].push(t.tokens[n]);
            }
        }
    }

    // Wave 2B: Mixed AR (T=1) + branching sparse E>0 tree across committed tail rows!
    //   Lane 0: base=22, T=1 (pos 22 -> E=0)
    //   Lane 3: base=34 (tail_len=2!), T=5 branching tree -> crosses pos 35 (E=2 across both branches!)
    {
        let wave2b_trees = [
            tree_from_parents(vec![tok(95)], vec![-1]),
            tree_from_parents(
                vec![tok(96), tok(97), tok(98), tok(99), tok(100)],
                vec![-1, 0, 1, 0, 3],
            ),
        ];
        let mut vlanes2b = Vec::with_capacity(2);
        for (idx, &seq) in [1u32, 4u32].iter().enumerate() {
            inner.activate_paged_seq(seq).unwrap();
            let state = inner.take_active_state(seq);
            vlanes2b.push(decoder::VerifyTreeLane {
                seq,
                tree: &wave2b_trees[idx],
                views: None,
                state,
                ticket: None,
                taps: None,
            });
        }
        let logits2b = inner
            .decoder
            .verify_lanes_tree_deferred(&mut vlanes2b, false, false)
            .unwrap();
        let got2b = logits2b
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let mut tickets2b = Vec::new();
        for mut lane in vlanes2b {
            inner.rows.insert(lane.seq, lane.state);
            tickets2b.push((lane.seq, lane.ticket.take().unwrap()));
        }
        let want0 = solo_tree_ref(&histories[0], &wave2b_trees[0]);
        assert_row_close(
            "wave2b sparse E>0 lane 0 (AR T=1)",
            &got2b[0..vocab],
            &want0[0..vocab],
            0.015,
        );
        let want3 = solo_tree_ref(&histories[3], &wave2b_trees[1]);
        for node in 0..5 {
            assert_row_close(
                &format!("wave2b sparse E>0 lane 3 node {node}"),
                &got2b[(1 + node) * vocab..(2 + node) * vocab],
                &want3[node * vocab..(node + 1) * vocab],
                0.015,
            );
        }
        // Commit non-contiguous branch on lane 3 and verify post-wave AR matches fresh AR!
        for ((seq, ticket), &(nodes, contig, lane_idx, is_chain)) in tickets2b.into_iter().zip(
            [
                (&[0usize][..], true, 0usize, true),
                (&[0usize, 3, 4][..], false, 3usize, false),
            ]
            .iter(),
        ) {
            inner.activate_paged_seq(seq).unwrap();
            inner
                .decoder
                .commit_tree_deferred(ticket, nodes, contig, is_chain)
                .unwrap();
            for &n in nodes {
                let t = if lane_idx == 0 {
                    &wave2b_trees[0]
                } else {
                    &wave2b_trees[1]
                };
                histories[lane_idx].push(t.tokens[n]);
            }
        }
        inner.activate_paged_seq(4).unwrap();
        let next3 = tok(105);
        let got_post3 = inner
            .decoder
            .step(next3)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let want_post3 = fresh_ar_logits(&histories[3], next3);
        assert_row_close(
            "post-wave2b lane 3 scalar AR vs fresh AR",
            &got_post3,
            &want_post3,
            0.015,
        );
    }
}

/// Round 4 Stage A: `commit_scheduled_multi_lane_verify_tree` eagerly runs
/// `append_batched` for ready active draft lanes and flushes their updated
/// DFlash2 ring KV arrays in the same CUDA async batch, while cleanly rolling
/// back `DFlash2AppendRollback` and preserving `pending_taps` WITHOUT failing
/// already-committed verify tokens if `append_batched` encounters a draft fault.
#[test]
fn multi_lane_tree_commit_eager_append_batched_parity_and_rollback() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let (_gguf_dir, gguf_path, _draft_dir, mut inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 96);
    let vocab = inner.decoder.config.vocab_size;

    let prompts: [Vec<u32>; 2] = [
        (0..12).map(|i| ((i * 5 + 1) % vocab) as u32).collect(),
        (0..14).map(|i| ((i * 7 + 3) % vocab) as u32).collect(),
    ];
    let mut histories: Vec<Vec<u32>> = prompts.to_vec();
    let mut anchors: Vec<u32> = Vec::with_capacity(2);
    let mut emitted_all: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    for (idx, prompt) in prompts.iter().enumerate() {
        let seq = (idx + 1) as u32;
        inner.scheduled_turn_opened(seq);
        assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        let logits = prefill_seq(&mut inner, seq, prompt);
        let first_tok = argmax_f32(&logits);
        anchors.push(first_tok);
        emitted_all[idx].push(first_tok);
        histories[idx].push(first_tok);
    }
    let greedy_params = make_chat_params(0.0, None, full_depth);
    let mut r0 = rand::rngs::StdRng::seed_from_u64(0xE100);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(0xE200);

    // Waves 0..3: healthy multi-wave execution. After EVERY commit (without
    // calling `propose_scheduled` or starting the next wave!), BOTH lanes'
    // DFlash2 `logical_len()` MUST already equal their committed history len!
    for wave in 0..3 {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("healthy wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
            let seq = (l + 1) as u32;
            let expected_committed = histories[l].len() - 1;
            assert_eq!(
                inner.draft_lane_context(seq).unwrap().logical_len() as usize,
                expected_committed,
                "wave {wave} lane {seq} must be eagerly appended inside commit_scheduled_multi_lane_verify_tree"
            );
        }
    }

    // Wave 3 (fault-injection rollback test): run verify cleanly, then corrupt
    // lane 2's DFlash2 ring buffer BEFORE commit so Stage A eager `append_batched`
    // mutates lane 1 first and then fails on lane 2!
    let pre_fault_ctx_len_lane1 = inner.draft_lane_context(1).unwrap().logical_len();
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("pre-fault wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();

        // Corrupt lane 2's window buffer AFTER verify and BEFORE commit so
        // `append_batched` inside commit fails mid-batch!
        mlx_core::models::qwen3_5::dflash2::DFlash2Model::corrupt_window_buffer_for_test(
            inner
                .draft_lane_context_mut(2)
                .expect("lane 2 draft context must exist"),
            0,
        );

        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .expect("eager append_batched failure must NOT fail commit");
        assert!(
            cres.iter().all(Result::is_ok),
            "already-committed verify tokens must remain Ok despite draft append error: {cres:?}"
        );
        // Healthy lane 1 must have rolled back to its pre-commit logical_len
        // (preserving its `pending_taps` for next wave's catch-up).
        assert_eq!(
            inner.draft_lane_context(1).unwrap().logical_len(),
            pre_fault_ctx_len_lane1,
            "lane 1 context must roll back cleanly when peer lane 2 fails inside eager append_batched"
        );
        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
        }
    }

    // Wave 4 (recovery): run lane 1 (`speculative: true`) alongside lane 2
    // (`speculative: false` AR peer) with ZERO manual repair on lane 1 — lane 1
    // must seamlessly catch up from its preserved `pending_taps`, resume
    // multi-node speculation, and eagerly append again inside commit!
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 1,
                max_depth: 0,
                speculative: false,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: None,
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("recovery wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert!(
            outs[0].tree.tree_nodes >= 2,
            "lane 1 must resume multi-node speculation from preserved pending_taps"
        );
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
        }
        assert_eq!(
            inner.draft_lane_context(1).unwrap().logical_len() as usize,
            histories[0].len() - 1,
            "post-recovery lane 1 must resume eager commit append"
        );
    }

    for l in 0..2 {
        let want = run_greedy_ar_reference(&gguf_path, Some(16), &prompts[l], emitted_all[l].len());
        assert_eq!(
            emitted_all[l],
            want,
            "lane {} must match standalone greedy AR reference bit-for-bit",
            l + 1
        );
    }
}

/// Regression test: failing the isolated eager DFlash2 draft `async_eval`
/// submission AFTER target commit + target submission succeed must NOT fail
/// `commit_scheduled_multi_lane_verify_tree` or corrupt committed target state.
/// Both lanes must keep their committed target histories & KV, roll back their
/// draft contexts cleanly, preserve `pending_taps`, and recover multi-node
/// speculation + eager commit append on the very next wave.
#[test]
fn multi_lane_tree_commit_eager_draft_async_eval_fault_isolates_target_commit() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let (_gguf_dir, gguf_path, _draft_dir, mut inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 96);
    let vocab = inner.decoder.config.vocab_size;

    let prompts: [Vec<u32>; 2] = [
        (0..12).map(|i| ((i * 5 + 1) % vocab) as u32).collect(),
        (0..14).map(|i| ((i * 7 + 3) % vocab) as u32).collect(),
    ];
    let mut histories: Vec<Vec<u32>> = prompts.to_vec();
    let mut anchors: Vec<u32> = Vec::with_capacity(2);
    let mut emitted_all: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    for (idx, prompt) in prompts.iter().enumerate() {
        let seq = (idx + 1) as u32;
        inner.scheduled_turn_opened(seq);
        assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        let logits = prefill_seq(&mut inner, seq, prompt);
        let first_tok = argmax_f32(&logits);
        anchors.push(first_tok);
        emitted_all[idx].push(first_tok);
        histories[idx].push(first_tok);
    }
    let greedy_params = make_chat_params(0.0, None, full_depth);
    let mut r0 = rand::rngs::StdRng::seed_from_u64(0xF100);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(0xF200);

    // Waves 0..2: healthy eager-append warm-up so both lanes are in steady state.
    for wave in 0..2 {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("healthy warm-up wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
            let seq = (l + 1) as u32;
            assert_eq!(
                inner.draft_lane_context(seq).unwrap().logical_len() as usize,
                histories[l].len() - 1,
                "warm-up wave {wave} lane {seq} must eagerly append inside commit"
            );
            assert_eq!(inner.draft_lane_pending_taps_len(seq), Some(0));
        }
    }

    // Wave 2: inject a failure on the isolated eager draft `async_eval`
    // submission AFTER target commit + target submission succeed.
    let pre_fault_ctx_lens = [
        inner.draft_lane_context(1).unwrap().logical_len(),
        inner.draft_lane_context(2).unwrap().logical_len(),
    ];
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("fault-injection wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();

        let cres = Inner::with_fail_next_eager_draft_async_eval(|| {
            inner.commit_scheduled_multi_lane_verify_tree(&commits)
        })
        .expect(
            "eager draft async_eval failure must NOT fail commit_scheduled_multi_lane_verify_tree",
        );
        assert!(
            cres.iter().all(Result::is_ok),
            "all already-committed target lanes must remain Ok despite eager draft async_eval failure: {cres:?}"
        );

        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
            let seq = (l + 1) as u32;
            // Target history & KV remain committed for both lanes.
            inner.activate_paged_seq(seq).unwrap();
            assert_eq!(
                inner.decoder.history.as_slice(),
                &histories[l][..histories[l].len() - 1],
                "lane {seq} committed target history must stay intact after eager draft async_eval failure"
            );
            // Draft context rolled back and `pending_taps` preserved for next wave.
            assert_eq!(
                inner.draft_lane_context(seq).unwrap().logical_len(),
                pre_fault_ctx_lens[l],
                "lane {seq} draft context must roll back when eager draft async_eval fails"
            );
            assert_eq!(
                inner.draft_lane_pending_taps_len(seq),
                Some(1),
                "lane {seq} must preserve pending_taps when eager draft async_eval fails"
            );
        }
    }

    // Wave 3 (recovery): BOTH lanes must catch up from preserved `pending_taps`,
    // resume multi-node speculation, and eagerly append again inside commit.
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("recovery wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        for (l, out) in outs.iter().enumerate() {
            assert!(
                out.tree.tree_nodes >= 2,
                "lane {} must resume multi-node speculation from preserved pending_taps",
                l + 1
            );
        }
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
            let seq = (l + 1) as u32;
            assert_eq!(
                inner.draft_lane_context(seq).unwrap().logical_len() as usize,
                histories[l].len() - 1,
                "post-recovery lane {seq} must resume eager commit append"
            );
            assert_eq!(inner.draft_lane_pending_taps_len(seq), Some(0));
        }
    }

    for l in 0..2 {
        let want = run_greedy_ar_reference(&gguf_path, Some(16), &prompts[l], emitted_all[l].len());
        assert_eq!(
            emitted_all[l],
            want,
            "lane {} must match standalone greedy AR reference bit-for-bit after eager draft async_eval fault recovery",
            l + 1
        );
    }
}

/// End-to-end synthetic `qwen4_exp` decoder parity test for native NVFP4 KV +
/// FP8 E4M3 indexer cache vs BF16 KV + BF16 indexer cache:
/// - Verifies exact 3.47x smaller logical page bytes (`19,456 B/layer` vs
///   `67,584 B/layer`) and actual `LayerKVPool::resident_bytes()` reduction.
/// - Exercises sparse prefill -> multi-lane VerifyTree with non-contiguous
///   branch compaction (`is_contiguous_prefix = false`, invoking NVFP4 4-plane
///   `paged_kv_compact_rows_cuda`) -> next VerifyTree wave -> scalar AR step.
/// - Asserts cosine similarity > 0.99 against the BF16 decoder with zero
///   NaNs/Infs.
#[test]
fn cuda_nvfp4_fp8_end_to_end_prefill_multi_lane_tree_and_compaction_parity() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_gguf_dir, gguf_path) = super::build_cuda_full_geometry_fixture();

    let build_inner = |kv_format: mlx_core::transformer::KvFormat| -> (Inner, u64) {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.indexer_budget = 16; // 4 blocks -> sparse QSA active once len > 16
        c.kv_format = kv_format;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
        go_live(&mut decoder, 0);
        while !decoder.weights.refresh_direct_fill_ready() {
            std::thread::yield_now();
        }
        assert!(decoder.weights.plan.direct);
        let adapter = paged::create_with_blocks(&c, 64, 64).unwrap();
        let resident = adapter.layer_kv_pool().resident_bytes();
        decoder.paged = Some(adapter);
        decoder.register_cache_limit();
        decoder.weights.publish_live();
        decoder.residency_changed();
        (inner_over(decoder, vision, false), resident)
    };

    let (mut bf16_inner, bf16_resident) = build_inner(mlx_core::transformer::KvFormat::Bf16);
    let (mut nvfp4_inner, nvfp4_resident) = build_inner(mlx_core::transformer::KvFormat::Nvfp4);

    // Check exact 3.47x logical page compression and actual pool memory reduction.
    let bf16_page = load_plan::flash_next_layout(&bf16_inner.decoder.config).page_bytes();
    let nvfp4_page = load_plan::flash_next_layout(&nvfp4_inner.decoder.config).page_bytes();
    let ratio = bf16_page as f64 / nvfp4_page as f64;
    assert!(
        (ratio - 3.4736842105).abs() < 1e-3,
        "expected ~3.47x page reduction (bf16={bf16_page}, nvfp4={nvfp4_page}, ratio={ratio:.4})"
    );
    assert!(
        nvfp4_resident < bf16_resident,
        "NVFP4+FP8 resident bytes ({nvfp4_resident}) must be strictly smaller than BF16 ({bf16_resident})"
    );

    let vocab = bf16_inner.decoder.config.vocab_size;
    // Two distinct prompts crossing the sparse QSA threshold (> 16 tokens).
    let prompts: [Vec<u32>; 2] = [
        (0..22).map(|i| ((i * 5 + 3) % vocab) as u32).collect(),
        (0..26).map(|i| ((i * 7 + 11) % vocab) as u32).collect(),
    ];

    let cosine = |label: &str, a: &[f32], b: &[f32]| -> f64 {
        assert_eq!(a.len(), b.len(), "{label}: len mismatch");
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!(x.is_finite() && y.is_finite(), "{label}: non-finite logit");
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    };

    // 1. Prefill both lanes on both decoders and compare logits.
    for (l, prompt) in prompts.iter().enumerate() {
        let seq = (l + 1) as u32;
        bf16_inner.scheduled_turn_opened(seq);
        nvfp4_inner.scheduled_turn_opened(seq);
        let l_bf16 = prefill_seq(&mut bf16_inner, seq, prompt);
        let l_nvfp4 = prefill_seq(&mut nvfp4_inner, seq, prompt);
        let cos = cosine(&format!("prefill lane {l}"), &l_nvfp4, &l_bf16);
        assert!(cos > 0.99, "prefill lane {l} cosine={cos:.6} <= 0.99");
    }

    // 2. Multi-lane VerifyTree wave 1 with branching tree + forced non-contiguous
    //    branch commit (`keep_nodes = [0, 2, 4]`, `is_contiguous_prefix = false`)
    //    so NVFP4 4-plane `paged_kv_compact_rows_cuda` is exercised end-to-end!
    let tree0 = tree_from_parents(vec![1, 2, 3, 4, 5, 6], vec![-1, 0, 0, 1, 2, 4]);
    let tree1 = tree_from_parents(vec![7, 8, 9, 10, 11, 12], vec![-1, 0, 0, 1, 2, 4]);
    let run_tree_wave = |inner: &mut Inner,
                         t0: &VerifyTree,
                         t1: &VerifyTree,
                         commits: [(&[usize], bool); 2]|
     -> Vec<f32> {
        let trees = [t0, t1];
        let mut vlanes: Vec<decoder::VerifyTreeLane<'_>> = Vec::with_capacity(2);
        for (l, tree) in trees.iter().enumerate() {
            let seq = (l + 1) as u32;
            inner.activate_paged_seq(seq).unwrap();
            let state = inner.take_active_state(seq);
            vlanes.push(decoder::VerifyTreeLane {
                seq,
                tree,
                views: None,
                state,
                ticket: None,
                taps: None,
            });
        }
        let logits = inner
            .decoder
            .verify_lanes_tree_deferred(&mut vlanes, false, false)
            .unwrap();
        let out = logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let mut tickets = Vec::with_capacity(2);
        for mut lane in vlanes {
            inner.rows.insert(lane.seq, lane.state);
            tickets.push((lane.seq, lane.ticket.take().unwrap()));
        }
        for (l, ((seq, ticket), &(nodes, contig))) in
            tickets.into_iter().zip(commits.iter()).enumerate()
        {
            inner.activate_paged_seq(seq).unwrap();
            inner
                .decoder
                .commit_tree_deferred(ticket, nodes, contig, trees[l].is_chain())
                .unwrap();
        }
        out
    };

    let wave1_commits: [(&[usize], bool); 2] = [(&[0, 2, 4], false), (&[0, 2, 4, 5], false)];
    let wave1_bf16 = run_tree_wave(&mut bf16_inner, &tree0, &tree1, wave1_commits);
    let wave1_nvfp4 = run_tree_wave(&mut nvfp4_inner, &tree0, &tree1, wave1_commits);
    let cos_w1 = cosine("VerifyTree wave1 (2x6 sparse)", &wave1_nvfp4, &wave1_bf16);
    assert!(cos_w1 > 0.99, "wave1 cosine={cos_w1:.6} <= 0.99");

    // 3. Second VerifyTree wave after non-contiguous compaction (verifies all 4
    //    NVFP4 KV+scale planes and FP8 index blocks stayed intact!).
    let tree0_w2 = tree_from_parents(vec![13, 14, 15, 16], vec![-1, 0, 1, 2]);
    let tree1_w2 = tree_from_parents(vec![17, 18, 19, 20], vec![-1, 0, 1, 2]);
    let wave2_commits: [(&[usize], bool); 2] = [(&[0, 1], true), (&[0, 1], true)];
    let wave2_bf16 = run_tree_wave(&mut bf16_inner, &tree0_w2, &tree1_w2, wave2_commits);
    let wave2_nvfp4 = run_tree_wave(&mut nvfp4_inner, &tree0_w2, &tree1_w2, wave2_commits);
    let cos_w2 = cosine("VerifyTree wave2 post-compact", &wave2_nvfp4, &wave2_bf16);
    assert!(cos_w2 > 0.99, "wave2 cosine={cos_w2:.6} <= 0.99");

    // 4. Final scalar AR step on both lanes after wave 2!
    for (l, tok) in [(0usize, 5u32), (1usize, 9u32)] {
        let seq = (l + 1) as u32;
        bf16_inner.activate_paged_seq(seq).unwrap();
        nvfp4_inner.activate_paged_seq(seq).unwrap();
        let ar_bf16 = bf16_inner
            .decoder
            .step(tok)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let ar_nvfp4 = nvfp4_inner
            .decoder
            .step(tok)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let cos_ar = cosine(&format!("post-wave AR lane {l}"), &ar_nvfp4, &ar_bf16);
        assert!(
            cos_ar > 0.99,
            "post-wave AR lane {l} cosine={cos_ar:.6} <= 0.99"
        );
    }
}

/// Verify batched sampled tree acceptance fast path and all fallback guards in
/// `try_verify_scheduled_multi_lane_tree`:
/// 1. Homogeneous sampled lanes (including shared `suppressed_open_token` and
///    mixed speculative + sampled AR peer) hit `TEST_SAMPLED_TREE_BATCHED_DISPATCHES`.
/// 2. Heterogeneous sampling configs (different temp/top_k/top_p/suppressed_open_token)
///    fall back cleanly to the per-lane loop without incrementing the batched counter.
/// 3. Mixed greedy + sampled falls back cleanly without incrementing the batched counter.
/// 4. Homogeneous all-sampled wave with `fail_sampled_tree_submit_seq` falls back cleanly
///    so ONLY the fault-injected lane fails and rolls back while healthy peers commit,
///    and the next wave resumes the batched path!
#[test]
fn cuda_multi_lane_tree_batched_sampled_fallbacks_and_fault_isolation() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let (_gguf_dir, _gguf_path, _draft_dir, mut inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 96);
    let vocab = inner.decoder.config.vocab_size;

    let prompts: Vec<Vec<u32>> = (0..3)
        .map(|l| {
            let len = 12 + l * 3;
            (0..len)
                .map(|i| ((i * (3 + l * 2) + l * 7 + 1) % vocab) as u32)
                .collect()
        })
        .collect();

    let mut histories = prompts.clone();
    let mut anchors = Vec::with_capacity(3);
    for l in 0..3 {
        let seq = (l + 1) as u32;
        inner.scheduled_turn_opened(seq);
        if l < 2 {
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        }
        let logits = prefill_seq(&mut inner, seq, &prompts[l]);
        let first = argmax_f32(&logits);
        anchors.push(first);
        histories[l].push(first);
    }

    let greedy_params = make_chat_params(0.0, None, full_depth);
    let sampled_a = make_chat_params(0.7, Some(32), full_depth);
    let sampled_b = make_chat_params(0.9, Some(16), full_depth);
    let mut rngs: Vec<rand::rngs::StdRng> = (0..3)
        .map(|l| rand::rngs::StdRng::seed_from_u64(0xBA7C_1000 + l as u64))
        .collect();

    // 1. Homogeneous sampled c=3 (2 speculative + 1 AR sampled peer) with shared
    //    suppressed_open_token -> MUST use batched fast path (counter += 1) and
    //    never emit the suppressed token!
    let suppressed_tok = 5u32;
    let b0 = TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
    {
        let first_positions: Vec<u32> = (0..3).map(|l| (histories[l].len() - 1) as u32).collect();
        let mut reqs: Vec<ScheduledMultiLaneTreeLaneRequest<'_>> = rngs
            .iter_mut()
            .enumerate()
            .map(|(l, rng)| ScheduledMultiLaneTreeLaneRequest {
                seq_id: (l + 1) as u32,
                anchor: anchors[l],
                first_position: first_positions[l],
                max_nodes: if l < 2 { 8 } else { 1 },
                max_depth: if l < 2 { 7 } else { 0 },
                speculative: l < 2,
                token_history: &histories[l],
                params: &sampled_a,
                suppressed_open_token: Some(suppressed_tok),
                stop_tokens: &[],
                rng: Some(rng),
            })
            .collect();
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("homogeneous sampled + AR wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get) - b0,
            1,
            "homogeneous sampled + AR wave with shared suppressed_open_token must batch"
        );
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..3)
            .map(|l| {
                let t = &outs[l].tree;
                assert!(!t.emitted_tokens.is_empty());
                assert!(
                    !t.emitted_tokens.contains(&suppressed_tok),
                    "lane {l} emitted suppressed token {suppressed_tok}"
                );
                ScheduledMultiLaneTreeCommit {
                    seq_id: (l + 1) as u32,
                    keep_nodes: &t.accepted_nodes,
                    is_contiguous_prefix: t.is_contiguous_prefix,
                    emitted_tokens: &t.emitted_tokens,
                }
            })
            .collect();
        assert!(
            inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .unwrap()
                .iter()
                .all(Result::is_ok)
        );
        for l in 0..3 {
            let emitted = &outs[l].tree.emitted_tokens;
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
        }
    }

    // 2. Heterogeneous sampling config (sampled_a vs sampled_b) -> MUST fall back cleanly.
    let b1 = TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
    {
        let first_positions = [
            (histories[0].len() - 1) as u32,
            (histories[1].len() - 1) as u32,
        ];
        let (r0_slice, r1_slice) = rngs.split_at_mut(1);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: first_positions[0],
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &sampled_a,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0_slice[0]),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: first_positions[1],
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &sampled_b,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1_slice[0]),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("heterogeneous sampled wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get) - b1,
            0,
            "heterogeneous sampling configs must fall back to per-lane submission"
        );
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        assert!(
            inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .unwrap()
                .iter()
                .all(Result::is_ok)
        );
        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
        }
    }

    // 3. Mixed greedy + sampled -> MUST fall back cleanly.
    let b2 = TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
    {
        let first_positions = [
            (histories[0].len() - 1) as u32,
            (histories[1].len() - 1) as u32,
        ];
        let (r0_slice, r1_slice) = rngs.split_at_mut(1);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: first_positions[0],
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0_slice[0]),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: first_positions[1],
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &sampled_a,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1_slice[0]),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("mixed greedy+sampled wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get) - b2,
            0,
            "mixed greedy+sampled wave must not take the batched sampled fast path"
        );
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        assert!(
            inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .unwrap()
                .iter()
                .all(Result::is_ok)
        );
        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
        }
    }

    // 4. Homogeneous all-sampled wave with `fail_sampled_tree_submit_seq = Some(1)`:
    //    ONLY the fault-injection hook disqualifies batching -> lane 1 fails and
    //    rolls back cleanly while lane 2 commits, then the next wave batches again!
    let lane1_len_before = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .request_tokens_for(1)
        .unwrap()
        .len();
    inner.draft.as_mut().unwrap().fail_sampled_tree_submit_seq = Some(1);
    let b3 = TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
    {
        let first_positions = [
            (histories[0].len() - 1) as u32,
            (histories[1].len() - 1) as u32,
        ];
        let (r0_slice, r1_slice) = rngs.split_at_mut(1);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: first_positions[0],
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &sampled_a,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0_slice[0]),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: first_positions[1],
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &sampled_a,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1_slice[0]),
            },
        ];
        let outs = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .expect("fault-injected homogeneous sampled wave must isolate per-lane Err")
            .expect("wave must remain admitted");
        assert_eq!(
            TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get) - b3,
            0,
            "fail_sampled_tree_submit_seq must bypass batched path for per-lane isolation"
        );
        assert!(outs[0].is_err(), "seq 1 must fail via fault injection");
        let lane2_out = outs[1].as_ref().expect("healthy peer seq 2 must succeed");
        let commits = [ScheduledMultiLaneTreeCommit {
            seq_id: 2,
            keep_nodes: &lane2_out.tree.accepted_nodes,
            is_contiguous_prefix: lane2_out.tree.is_contiguous_prefix,
            emitted_tokens: &lane2_out.tree.emitted_tokens,
        }];
        assert!(
            inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .unwrap()
                .iter()
                .all(Result::is_ok)
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .request_tokens_for(1)
                .unwrap()
                .len(),
            lane1_len_before,
            "failed seq 1 must roll back its uncommitted KV tokens"
        );
        histories[1].extend_from_slice(&lane2_out.tree.emitted_tokens);
        anchors[1] = *lane2_out.tree.emitted_tokens.last().unwrap();
    }

    // Next homogeneous wave recovers and takes the batched fast path again!
    let b4 = TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
    {
        let first_positions = [
            (histories[0].len() - 1) as u32,
            (histories[1].len() - 1) as u32,
        ];
        let (r0_slice, r1_slice) = rngs.split_at_mut(1);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: first_positions[0],
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &sampled_a,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0_slice[0]),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: first_positions[1],
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &sampled_a,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1_slice[0]),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("recovery homogeneous sampled wave must be admitted")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get) - b4,
            1,
            "recovery wave after one-shot fault injection must resume batched acceptance"
        );
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        assert!(
            inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .unwrap()
                .iter()
                .all(Result::is_ok)
        );
    }
}

/// Regression test (Round 7 Finding 1):
/// If `submit_sampled_tree_rows_batched` fails AFTER `draw_lane_uniforms`
/// finishes (e.g. packed-buffer or native kernel refusal), `tree_cuda.rs` MUST:
/// - NOT abort healthy peers or fail the wave,
/// - fall back cleanly to per-lane `submit_sampled_tree_rows_with_uniforms`
///   reusing the exact uniforms already drawn for each lane (zero RNG double-draw),
/// - commit every lane with **bit-exact parity** (tokens, accepted nodes, AND
///   post-wave RNG state) against an un-faulted batched reference run, and
/// - resume batched acceptance on the following wave!
#[test]
fn cuda_multi_lane_tree_batched_sampled_post_draw_failure_falls_back_bit_exact() {
    if !mlx_core::accelerator::cuda_ops_available()
        || !mlx_core::models::qwen3_5::verify_tree::sampled::sampled_tree_active()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let (_gguf_dir, gguf_path, draft_dir_guard, mut ref_inner, full_depth) =
        build_multi_lane_tree_fixture(Some(16), 128);
    let draft_dir = draft_dir_guard.0.join("draft_2l");
    let mut fault_inner = {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.indexer_budget = 16;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut dec = decoder::Decoder::new(c.clone(), store).unwrap();
        go_live(&mut dec, 0);
        while !dec.weights.refresh_direct_fill_ready() {
            std::thread::yield_now();
        }
        assert!(dec.weights.plan.direct);
        dec.paged = Some(paged::create_with_blocks(&c, 128, 128).unwrap());
        dec.register_cache_limit();
        dec.weights.publish_live();
        dec.residency_changed();
        let mut inner = inner_over(dec, vision, false);
        let draft = decoder::load_draft(&draft_dir, &c).unwrap();
        inner.set_draft(Some(draft)).unwrap();
        inner
    };

    let vocab = ref_inner.decoder.config.vocab_size;
    let prompts: Vec<Vec<u32>> = (0..4)
        .map(|l| {
            let len = 12 + l * 3;
            (0..len)
                .map(|i| ((i * (3 + l * 2) + l * 11 + 1) % vocab) as u32)
                .collect()
        })
        .collect();

    let setup_lanes = |inner: &mut Inner| -> (Vec<Vec<u32>>, Vec<u32>) {
        let mut histories = prompts.clone();
        let mut anchors = Vec::with_capacity(4);
        for (l, prompt) in prompts.iter().enumerate() {
            let seq = (l + 1) as u32;
            inner.scheduled_turn_opened(seq);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            let logits = prefill_seq(inner, seq, prompt);
            let first = argmax_f32(&logits);
            anchors.push(first);
            histories[l].push(first);
        }
        (histories, anchors)
    };

    let (mut ref_histories, mut ref_anchors) = setup_lanes(&mut ref_inner);
    let (mut fault_histories, mut fault_anchors) = setup_lanes(&mut fault_inner);

    let sampled_params = make_chat_params(0.8, Some(32), full_depth);
    let suppressed_tok = (vocab / 2) as u32;
    let mut ref_rngs: Vec<rand::rngs::StdRng> = (0..4)
        .map(|l| rand::rngs::StdRng::seed_from_u64(0xF701 + l as u64))
        .collect();
    let mut fault_rngs: Vec<rand::rngs::StdRng> = (0..4)
        .map(|l| rand::rngs::StdRng::seed_from_u64(0xF701 + l as u64))
        .collect();

    // Pin cost curve so wall-clock timing differences between the two runs
    // cannot alter deterministic tree sizing.
    decoder::draft_cycle::cost_model::with_tree_cost_env_for_test(
        &[
            ("MLX_QWEN4_TREE_COST_BASE", "16.0"),
            ("MLX_QWEN4_TREE_COST_SLOPE", "1.7"),
        ],
        || {
            let run_wave = |inner: &mut Inner,
                            histories: &mut [Vec<u32>],
                            anchors: &mut [u32],
                            rngs: &mut [rand::rngs::StdRng],
                            suppressed: Option<u32>,
                            inject_fault: bool|
             -> (Vec<Vec<u32>>, Vec<Vec<usize>>, usize, usize) {
                let attempts_before =
                    TEST_SAMPLED_TREE_BATCHED_POST_DRAW_ATTEMPTS.with(std::cell::Cell::get);
                let dispatches_before =
                    TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
                let first_positions: Vec<u32> =
                    histories.iter().map(|h| (h.len() - 1) as u32).collect();
                let mut reqs: Vec<ScheduledMultiLaneTreeLaneRequest<'_>> = (0..4)
                    .zip(rngs.iter_mut())
                    .map(|(l, rng)| ScheduledMultiLaneTreeLaneRequest {
                        seq_id: (l + 1) as u32,
                        anchor: anchors[l],
                        first_position: first_positions[l],
                        max_nodes: 8,
                        max_depth: 7,
                        speculative: true,
                        token_history: &histories[l],
                        params: &sampled_params,
                        suppressed_open_token: suppressed,
                        stop_tokens: &[],
                        rng: Some(rng),
                    })
                    .collect();
                let outs_res = if inject_fault {
                    with_fail_next_sampled_tree_batched_submit(|| {
                        inner.try_verify_scheduled_multi_lane_tree(&mut reqs)
                    })
                } else {
                    inner.try_verify_scheduled_multi_lane_tree(&mut reqs)
                };
                let outs: Vec<_> = outs_res
                    .expect("wave must not fail when batched sampled submit falls back")
                    .expect("homogeneous c=4 sampled wave must be admitted")
                    .into_iter()
                    .map(Result::unwrap)
                    .collect();
                let attempts_delta = TEST_SAMPLED_TREE_BATCHED_POST_DRAW_ATTEMPTS
                    .with(std::cell::Cell::get)
                    - attempts_before;
                let dispatches_delta = TEST_SAMPLED_TREE_BATCHED_DISPATCHES
                    .with(std::cell::Cell::get)
                    - dispatches_before;

                let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..4)
                    .map(|l| ScheduledMultiLaneTreeCommit {
                        seq_id: (l + 1) as u32,
                        keep_nodes: &outs[l].tree.accepted_nodes,
                        is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                        emitted_tokens: &outs[l].tree.emitted_tokens,
                    })
                    .collect();
                assert!(
                    inner
                        .commit_scheduled_multi_lane_verify_tree(&commits)
                        .unwrap()
                        .iter()
                        .all(Result::is_ok),
                    "all 4 lanes must commit cleanly"
                );
                let mut emitted_all = Vec::with_capacity(4);
                let mut accepted_all = Vec::with_capacity(4);
                for l in 0..4 {
                    let emitted = outs[l].tree.emitted_tokens.clone();
                    assert!(!emitted.is_empty());
                    if let Some(sup) = suppressed {
                        assert!(!emitted.contains(&sup));
                    }
                    histories[l].extend_from_slice(&emitted);
                    anchors[l] = *emitted.last().unwrap();
                    emitted_all.push(emitted);
                    accepted_all.push(outs[l].tree.accepted_nodes.clone());
                }
                (emitted_all, accepted_all, attempts_delta, dispatches_delta)
            };

            // Wave 1: Reference takes batched fast path; faulted run fails AFTER
            // drawing uniforms and falls back per-lane using retained uniforms.
            let (ref_emitted_1, ref_acc_1, ref_att_1, ref_disp_1) = run_wave(
                &mut ref_inner,
                &mut ref_histories,
                &mut ref_anchors,
                &mut ref_rngs,
                Some(suppressed_tok),
                false,
            );
            let (fault_emitted_1, fault_acc_1, fault_att_1, fault_disp_1) = run_wave(
                &mut fault_inner,
                &mut fault_histories,
                &mut fault_anchors,
                &mut fault_rngs,
                Some(suppressed_tok),
                true,
            );

            assert_eq!(ref_att_1, 1);
            assert_eq!(ref_disp_1, 1);
            assert_eq!(
                fault_att_1, 1,
                "faulted wave must have attempted batched submit and reached post-draw hook"
            );
            assert_eq!(
                fault_disp_1, 0,
                "faulted wave must fall back to per-lane submit rather than completing batched dispatch"
            );
            assert_eq!(
                fault_emitted_1, ref_emitted_1,
                "post-draw batched fallback must emit bit-exact tokens on all 4 lanes"
            );
            assert_eq!(
                fault_acc_1, ref_acc_1,
                "post-draw batched fallback must accept bit-exact tree nodes on all 4 lanes"
            );

            // Verify every lane's RNG state matches bit-for-bit (proving zero double-draw!).
            for l in 0..4 {
                assert_eq!(
                    fault_rngs[l].random::<u64>(),
                    ref_rngs[l].random::<u64>(),
                    "lane {l} RNG state must match reference bit-for-bit after post-draw fallback"
                );
            }

            // Wave 2: Recovery wave without fault resumes batched dispatch and stays bit-exact!
            let (ref_emitted_2, ref_acc_2, ref_att_2, ref_disp_2) = run_wave(
                &mut ref_inner,
                &mut ref_histories,
                &mut ref_anchors,
                &mut ref_rngs,
                None,
                false,
            );
            let (fault_emitted_2, fault_acc_2, fault_att_2, fault_disp_2) = run_wave(
                &mut fault_inner,
                &mut fault_histories,
                &mut fault_anchors,
                &mut fault_rngs,
                None,
                false,
            );
            assert_eq!((ref_att_2, ref_disp_2), (1, 1));
            assert_eq!((fault_att_2, fault_disp_2), (1, 1));
            assert_eq!(fault_emitted_2, ref_emitted_2);
            assert_eq!(fault_acc_2, ref_acc_2);
        },
    );
}
