#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::DsparkProposal;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::params::ChatParams;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attn_res::apply_sublayer_rms_norm;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dflash2::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dspark::Inkling2DsparkContext;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kernels::{Inkling2TreeRow, encode_inkling2_tree_rows};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::model::Inkling2Inner;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::LinearProj;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::{
    DFlash2BatchProposalLane, DFlash2Config, DFlash2ContextCache, DFlash2Model, DFlash2TargetShape,
    DFlash2TargetView, SelectorPath, read_dflash2_config,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::verify_tree::{
    DRAFT_SLOTS, DraftLattice, LookupAcceptance, LookupIndex, MAX_TREE_NODES, TreeCostModel,
    VerifyBudget, VerifyTree, build_verify_tree, build_verify_tree_cost_aware,
    cuda::{TreeLookupQuery, prepare_tree_lookup},
};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::Embedding;
#[allow(unused_imports)]
pub(crate) use mlx_core::sampling::is_greedy_temperature;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::SeqId;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use std::collections::HashSet;
#[allow(unused_imports)]
pub(crate) use std::fs;
#[allow(unused_imports)]
pub(crate) use std::path::{Path, PathBuf};
#[allow(unused_imports)]
pub(crate) use std::sync::atomic::Ordering;

mod unit_tests {
    use super::*;
    use mlx_core::models::qwen3_5::config::Qwen3_5Config;
    use mlx_core::models::qwen3_5::dflash2::tiny_dflash2_model_with_block;
    use mlx_core::nn::Linear;
    use mlx_core::sampling::SamplingConfig;

    fn det_bf16(shape: &[i64], seed: u64, scale: f32) -> MxArray {
        let len = shape.iter().product::<i64>() as usize;
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            vals.push(u * scale);
        }
        MxArray::from_float32(&vals, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    fn assert_close(a: &MxArray, b: &MxArray, tol: f32, label: &str) {
        assert_eq!(
            a.shape().unwrap().as_ref(),
            b.shape().unwrap().as_ref(),
            "{label}: shape"
        );
        let av = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bv = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        let max_diff = av
            .iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= tol,
            "{label}: max_diff={max_diff} exceeds tol={tol}"
        );
    }

    #[test]
    fn inkling2_target_view_batch_embed_and_logits_match_solo() {
        let hidden = 64i64;
        let padded_vocab = 64i64;
        let unpadded_vocab = 50usize;
        let embed_w = det_bf16(&[padded_vocab, hidden], 11, 0.4);
        let embed_tokens = Embedding::from_weight(&embed_w).unwrap();
        let embed_norm = det_bf16(&[hidden], 12, 0.5)
            .add_scalar(1.0)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let lm_head_w = det_bf16(&[padded_vocab, hidden], 13, 0.3);
        let lm_head = LinearProj::Standard(Linear::from_weights(&lm_head_w, None).unwrap());
        let lm_head_unpadded = lm_head_w.slice_axis(0, 0, unpadded_vocab as i64).unwrap();
        let mut view = Inkling2TargetView {
            embed_tokens: &embed_tokens,
            embed_norm: &embed_norm,
            lm_head: &lm_head,
            lm_head_bf16_unpadded: Some(&lm_head_unpadded),
            rms_norm_eps: 1e-6,
            unpadded_vocab_size: unpadded_vocab,
        };

        for batch in [1usize, 2, 3, 4] {
            let rows = 7usize;
            let ids: Vec<i32> = (0..batch * rows)
                .map(|i| ((i * 7 + 3) % unpadded_vocab) as i32)
                .collect();
            let block = MxArray::from_int32(&ids, &[batch as i64, rows as i64]).unwrap();
            let emb_b = view.embed(&block, &ids).unwrap();
            assert_eq!(
                emb_b.shape().unwrap().as_ref(),
                &[batch as i64, rows as i64, hidden]
            );

            let logits_b = view.logits(&emb_b).unwrap();
            assert_eq!(
                logits_b.shape().unwrap().as_ref(),
                &[batch as i64, rows as i64, unpadded_vocab as i64]
            );

            for b in 0..batch {
                let ids_i = &ids[b * rows..(b + 1) * rows];
                let block_i = MxArray::from_int32(ids_i, &[1, rows as i64]).unwrap();
                let emb_solo = view.embed(&block_i, ids_i).unwrap();
                let logits_solo = view.logits(&emb_solo).unwrap();
                assert_close(
                    &emb_b.slice_axis(0, b as i64, b as i64 + 1).unwrap(),
                    &emb_solo,
                    1e-3,
                    &format!("embed B={batch} slice={b}"),
                );
                assert_close(
                    &logits_b.slice_axis(0, b as i64, b as i64 + 1).unwrap(),
                    &logits_solo,
                    2e-2,
                    &format!("logits B={batch} slice={b}"),
                );
            }
        }
    }

    #[test]
    fn inkling2_dflash2_batched_propose_and_append_taps_match_sequential() {
        let target_cfg = Qwen3_5Config {
            vocab_size: 48,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 2,
            linear_num_key_heads: 1,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 1.0,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            rope_scaling: None,
        };

        let draft = tiny_dflash2_model_with_block(&target_cfg, 7).unwrap();
        let h = target_cfg.hidden_size as i64;
        let padded_vocab = 64i64;
        let unpadded_vocab = target_cfg.vocab_size as usize;

        let embed_w = det_bf16(&[padded_vocab, h], 21, 0.35);
        let embed_tokens = Embedding::from_weight(&embed_w).unwrap();
        let embed_norm = MxArray::ones(&[h], Some(DType::BFloat16)).unwrap();
        let lm_head_w = det_bf16(&[padded_vocab, h], 22, 0.3);
        let lm_head = LinearProj::Standard(Linear::from_weights(&lm_head_w, None).unwrap());
        let lm_head_unpadded = lm_head_w.slice_axis(0, 0, unpadded_vocab as i64).unwrap();
        let mut view = Inkling2TargetView {
            embed_tokens: &embed_tokens,
            embed_norm: &embed_norm,
            lm_head: &lm_head,
            lm_head_bf16_unpadded: Some(&lm_head_unpadded),
            rms_norm_eps: 1e-6,
            unpadded_vocab_size: unpadded_vocab,
        };

        let greedy_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                ..SamplingConfig::default()
            }),
            report_performance: false,
            perf_metrics: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };

        for (n_lanes, init_lens, keeps, max_drafts_list, anchors) in [
            (
                2usize,
                vec![2usize, 6],
                vec![3usize, 5],
                vec![7usize, 4],
                vec![5u32, 17],
            ),
            (
                3usize,
                vec![0usize, 4, 9],
                vec![2usize, 6, 3],
                vec![7usize, 5, 3],
                vec![3u32, 19, 41],
            ),
        ] {
            let mut seq_ctxs: Vec<_> = (0..n_lanes)
                .map(|_| Inkling2Dflash2Context::new(&draft.config))
                .collect();
            let mut bat_ctxs: Vec<_> = (0..n_lanes)
                .map(|_| Inkling2Dflash2Context::new(&draft.config))
                .collect();

            for (i, &init_len) in init_lens.iter().enumerate() {
                if init_len > 0 {
                    let taps = vec![
                        det_bf16(&[init_len as i64, h], 500 + i as u64 * 10, 0.3),
                        det_bf16(&[init_len as i64, h], 501 + i as u64 * 10, 0.3),
                    ];
                    let toks: Vec<u32> = (0..init_len)
                        .map(|t| ((i * 7 + t + 1) % unpadded_vocab) as u32)
                        .collect();
                    seq_ctxs[i].append_taps(&draft, &taps, &toks).unwrap();
                    bat_ctxs[i].append_taps(&draft, &taps, &toks).unwrap();
                }
            }

            // 1. Batched propose vs sequential propose with different max_drafts + confidence=true.
            let mut seq_props = Vec::with_capacity(n_lanes);
            for i in 0..n_lanes {
                let mut rng = rand::rng();
                let mut prop = seq_ctxs[i]
                    .propose_block(
                        &draft,
                        &mut view,
                        anchors[i],
                        max_drafts_list[i],
                        &greedy_params,
                        &mut rng,
                        true,
                    )
                    .unwrap();
                prop.materialize_draft_ids().unwrap();
                seq_props.push(prop);
            }

            let mut rngs_owned: Vec<_> = (0..n_lanes).map(|_| rand::rng()).collect();
            let mut rng_refs: Vec<&mut dyn rand::Rng> = rngs_owned
                .iter_mut()
                .map(|r| r as &mut dyn rand::Rng)
                .collect();
            let mut bat_lanes: Vec<BatchedDflash2Lane<'_>> = bat_ctxs
                .iter_mut()
                .enumerate()
                .map(|(i, ctx)| BatchedDflash2Lane {
                    ctx,
                    anchor_id: anchors[i],
                    max_drafts: max_drafts_list[i],
                    params: &greedy_params,
                    confidence: true,
                })
                .collect();
            let mut bat_props: Vec<DsparkProposal> =
                Inkling2Dflash2Context::propose_blocks_batched(
                    &draft,
                    &mut view,
                    &mut bat_lanes,
                    &mut rng_refs,
                )
                .into_iter()
                .map(Result::unwrap)
                .collect();
            for (i, bp) in bat_props.iter_mut().enumerate() {
                bp.materialize_draft_ids().unwrap();
                assert_eq!(bp.draft_ids.len(), max_drafts_list[i]);
                assert_eq!(
                    bp.draft_ids, seq_props[i].draft_ids,
                    "Inkling2 N={n_lanes} lane={i} draft_ids mismatch"
                );
                let sp = seq_props[i].keep_probabilities.as_ref().unwrap();
                let kp = bp.keep_probabilities.as_ref().unwrap();
                assert_eq!(kp.len(), max_drafts_list[i]);
                for (a, b) in sp.iter().zip(kp.iter()) {
                    assert!((a - b).abs() <= 2e-2, "confidence diff: {a} vs {b}");
                }
            }

            // 2. Batched tap append vs sequential tap append (including fused_kept slices!).
            let mut lane_taps = Vec::with_capacity(n_lanes);
            let mut lane_toks = Vec::with_capacity(n_lanes);
            let mut seq_fused = Vec::with_capacity(n_lanes);
            for (i, &keep) in keeps.iter().enumerate() {
                let taps = vec![
                    det_bf16(&[8, h], 700 + i as u64 * 10, 0.3),
                    det_bf16(&[8, h], 701 + i as u64 * 10, 0.3),
                ];
                let toks: Vec<u32> = (0..keep)
                    .map(|t| ((i * 9 + t + 2) % unpadded_vocab) as u32)
                    .collect();
                let fused = seq_ctxs[i]
                    .append_taps(&draft, &taps, &toks)
                    .unwrap()
                    .unwrap();
                seq_fused.push(fused);
                lane_taps.push(taps);
                lane_toks.push(toks);
            }
            let bat_fused: Vec<Option<MxArray>> = {
                let mut items: Vec<(&mut Inkling2Dflash2Context, &[MxArray], &[u32])> = bat_ctxs
                    .iter_mut()
                    .zip(lane_taps.iter())
                    .zip(lane_toks.iter())
                    .map(|((ctx, taps), toks)| (ctx, taps.as_slice(), toks.as_slice()))
                    .collect();
                Inkling2Dflash2Context::append_taps_batched(&draft, &mut items)
                    .into_iter()
                    .map(Result::unwrap)
                    .collect()
            };

            for i in 0..n_lanes {
                assert_eq!(bat_ctxs[i].committed_len(), seq_ctxs[i].committed_len());
                assert_eq!(
                    bat_ctxs[i].cache.token_history(),
                    seq_ctxs[i].cache.token_history()
                );
                assert_close(
                    bat_fused[i].as_ref().unwrap(),
                    &seq_fused[i],
                    2e-2,
                    &format!("Inkling2 N={n_lanes} lane={i} fused_kept"),
                );
                for (l, (sv, bv)) in seq_ctxs[i]
                    .cache
                    .window_views()
                    .into_iter()
                    .zip(bat_ctxs[i].cache.window_views())
                    .enumerate()
                {
                    let (sk, sv_arr) = sv.unwrap();
                    let (bk, bv_arr) = bv.unwrap();
                    assert_close(&sk, &bk, 2e-2, &format!("N={n_lanes} lane={i} layer={l} K"));
                    assert_close(
                        &sv_arr,
                        &bv_arr,
                        2e-2,
                        &format!("N={n_lanes} lane={i} layer={l} V"),
                    );
                }
            }
        }
    }

    #[test]
    fn inkling2_dflash2_batched_mid_append_and_selector_fault_isolation() {
        let target_cfg = Qwen3_5Config {
            vocab_size: 48,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 2,
            linear_num_key_heads: 1,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 1.0,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            rope_scaling: None,
        };

        let draft = tiny_dflash2_model_with_block(&target_cfg, 7).unwrap();
        let h = target_cfg.hidden_size as i64;
        let padded_vocab = 64i64;
        let unpadded_vocab = target_cfg.vocab_size as usize;
        let n_taps = draft.config.target_layers.len();

        let embed_w = det_bf16(&[padded_vocab, h], 31, 0.35);
        let embed_tokens = Embedding::from_weight(&embed_w).unwrap();
        let embed_norm = MxArray::ones(&[h], Some(DType::BFloat16)).unwrap();
        let lm_head_w = det_bf16(&[padded_vocab, h], 32, 0.3);
        let lm_head = LinearProj::Standard(Linear::from_weights(&lm_head_w, None).unwrap());
        let lm_head_unpadded = lm_head_w.slice_axis(0, 0, unpadded_vocab as i64).unwrap();
        let mut view = Inkling2TargetView {
            embed_tokens: &embed_tokens,
            embed_norm: &embed_norm,
            lm_head: &lm_head,
            lm_head_bf16_unpadded: Some(&lm_head_unpadded),
            rms_norm_eps: 1e-6,
            unpadded_vocab_size: unpadded_vocab,
        };

        let greedy_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                ..SamplingConfig::default()
            }),
            report_performance: false,
            perf_metrics: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };
        let mut host_sampled_params = greedy_params.clone();
        host_sampled_params.repetition_penalty = 1.1;
        host_sampled_params.sampling_config = Some(SamplingConfig {
            temperature: Some(0.8),
            ..SamplingConfig::default()
        });

        // 1. Mid-`append_batched` ring-store failure on lane 1 of 3: lane 0 already committed,
        //    lane 1 fails on its corrupted layer buffer, lane 2 still commits independently and
        //    matches sequential K/V + fused slices.
        let mut seq_ctxs: Vec<_> = (0..3)
            .map(|_| Inkling2Dflash2Context::new(&draft.config))
            .collect();
        let mut bat_ctxs: Vec<_> = (0..3)
            .map(|_| Inkling2Dflash2Context::new(&draft.config))
            .collect();
        for i in 0..3 {
            let init_len = 3 + i;
            let taps: Vec<MxArray> = (0..n_taps)
                .map(|t| det_bf16(&[init_len as i64, h], 900 + i as u64 * 10 + t as u64, 0.25))
                .collect();
            let toks: Vec<u32> = (0..init_len)
                .map(|k| ((i * 7 + k + 1) % unpadded_vocab) as u32)
                .collect();
            seq_ctxs[i].append_taps(&draft, &taps, &toks).unwrap();
            bat_ctxs[i].append_taps(&draft, &taps, &toks).unwrap();
        }
        // Corrupt the last layer's ring buffer on lane 1 so `store_rows` fails mid-batch.
        let last_layer = draft.config.num_hidden_layers.saturating_sub(1);
        DFlash2Model::corrupt_window_buffer_for_test(&mut bat_ctxs[1].cache, last_layer);

        let keeps = [3usize, 4, 2];
        let mut lane_taps = Vec::with_capacity(3);
        let mut lane_toks = Vec::with_capacity(3);
        let mut seq_fused = Vec::with_capacity(3);
        for (i, &keep) in keeps.iter().enumerate() {
            let taps: Vec<MxArray> = (0..n_taps)
                .map(|t| det_bf16(&[8, h], 1100 + i as u64 * 10 + t as u64, 0.25))
                .collect();
            let toks: Vec<u32> = (0..keep)
                .map(|k| ((i * 5 + k + 2) % unpadded_vocab) as u32)
                .collect();
            let fused = seq_ctxs[i]
                .append_taps(&draft, &taps, &toks)
                .unwrap()
                .unwrap();
            seq_fused.push(fused);
            lane_taps.push(taps);
            lane_toks.push(toks);
        }
        let bat_results = {
            let mut items: Vec<(&mut Inkling2Dflash2Context, &[MxArray], &[u32])> = bat_ctxs
                .iter_mut()
                .zip(lane_taps.iter())
                .zip(lane_toks.iter())
                .map(|((ctx, taps), toks)| (ctx, taps.as_slice(), toks.as_slice()))
                .collect();
            Inkling2Dflash2Context::append_taps_batched(&draft, &mut items)
        };
        assert!(
            bat_results[0].is_ok(),
            "lane 0 must commit: {:?}",
            bat_results[0].as_ref().err()
        );
        assert!(
            bat_results[1].is_err(),
            "corrupted lane 1 must return per-lane Err"
        );
        assert!(
            bat_results[2].is_ok(),
            "lane 2 must recover and commit: {:?}",
            bat_results[2].as_ref().err()
        );
        for i in [0usize, 2] {
            assert_eq!(bat_ctxs[i].committed_len(), seq_ctxs[i].committed_len());
            assert_eq!(
                bat_ctxs[i].cache.token_history(),
                seq_ctxs[i].cache.token_history()
            );
            let fused = bat_results[i].as_ref().unwrap().as_ref().unwrap();
            assert_close(
                fused,
                &seq_fused[i],
                2e-2,
                &format!("healthy lane {i} fused"),
            );
            for (l, (sv, bv)) in seq_ctxs[i]
                .cache
                .window_views()
                .into_iter()
                .zip(bat_ctxs[i].cache.window_views())
                .enumerate()
            {
                let (sk, sv_arr) = sv.unwrap();
                let (bk, bv_arr) = bv.unwrap();
                assert_close(&sk, &bk, 2e-2, &format!("healthy lane {i} layer {l} K"));
                assert_close(
                    &sv_arr,
                    &bv_arr,
                    2e-2,
                    &format!("healthy lane {i} layer {l} V"),
                );
            }
        }

        // 2. Per-lane selector fault during `propose_blocks_batched`: poison lane 0 with NaN
        //    context + host sampling (`temperature=0.8, repetition_penalty=1.1`), while healthy
        //    lane 2 stays bit-identical to solo `propose_block`.
        let nan_vals = vec![f32::NAN; 2 * h as usize];
        let nan_tap = MxArray::from_float32(&nan_vals, &[2, h])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let nan_taps: Vec<MxArray> = (0..n_taps).map(|_| nan_tap.clone()).collect();
        let mut bad_ctx = Inkling2Dflash2Context::new(&draft.config);
        bad_ctx.append_taps(&draft, &nan_taps, &[1, 2]).unwrap();

        let mut solo_rng = rand::rng();
        let mut expected_healthy = seq_ctxs[2]
            .propose_block(
                &draft,
                &mut view,
                11,
                5,
                &greedy_params,
                &mut solo_rng,
                true,
            )
            .unwrap();
        expected_healthy.materialize_draft_ids().unwrap();

        let mut rngs_owned: Vec<_> = (0..2).map(|_| rand::rng()).collect();
        let mut rng_refs: Vec<&mut dyn rand::Rng> = rngs_owned
            .iter_mut()
            .map(|r| r as &mut dyn rand::Rng)
            .collect();
        let mut prop_lanes = vec![
            BatchedDflash2Lane {
                ctx: &mut bad_ctx,
                anchor_id: 3,
                max_drafts: 7,
                params: &host_sampled_params,
                confidence: false,
            },
            BatchedDflash2Lane {
                ctx: &mut bat_ctxs[2],
                anchor_id: 11,
                max_drafts: 5,
                params: &greedy_params,
                confidence: true,
            },
        ];
        let mut prop_iter = Inkling2Dflash2Context::propose_blocks_batched(
            &draft,
            &mut view,
            &mut prop_lanes,
            &mut rng_refs,
        )
        .into_iter();
        assert!(
            prop_iter.next().unwrap().is_err(),
            "NaN-poisoned host-sampled lane must fail selection cleanly"
        );
        let mut healthy_prop = prop_iter
            .next()
            .unwrap()
            .expect("healthy peer must succeed despite sibling selector error");
        healthy_prop.materialize_draft_ids().unwrap();
        assert_eq!(healthy_prop.draft_ids, expected_healthy.draft_ids);
    }

    /// WS2: Exclusive DFlash2 `paged_prefill_dflash2_with_taps` must include installed
    /// `seq_extra_capture_boundaries` in both `targets` (so `needs_taps` activates over
    /// `[B - sliding_window .. B)`) and `prefill_sub_boundaries_with_extra`, capturing a
    /// `StateClass::Ordinary` prompt head (`is_head = true`) with a complete `PackedDraftWindow`
    /// at `B` across both small chunks (`chunk_limit = 32`, skipping `[0..32)` taps) and large
    /// chunks (`chunk_limit = 128`, splitting `[0..128)` at `B = 96`).
    #[test]
    fn paged_prefill_dflash2_with_taps_captures_complete_draft_window_at_extra_breakpoint() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let prompt: Vec<u32> = (0u32..256u32).map(|i| 10 + (i % 70)).collect();
        let breakpoint_b = 96u32; // [B - sliding_window .. B) = [32..96), disjoint from junction [160..224)

        for (idx, chunk_limit) in [32usize, 128usize].into_iter().enumerate() {
            let mut inner =
                crate::support::build_synthetic_dflash2_inner_with_window(512, None, 64, 2);
            inner.paged.as_mut().expect("paged").prefill_chunk_size = chunk_limit;
            let seq_id = 1u32;
            let salt = 0xDF20u64 + idx as u64;

            inner.set_seq_prefix_breakpoints_inner(seq_id, prompt.len() as u32, &[breakpoint_b]);
            let prefix = inner
                .prepare_prefix_sync(seq_id, &prompt, true, salt)
                .expect("prepare cold prefix");
            assert_eq!(prefix.effective_cached_prefix_len, 0);

            let mut ctx = Inkling2Dflash2Context::new(&inner.dflash2.as_ref().unwrap().config);
            let _logits = inner
                .paged_prefill_dflash2_with_taps(seq_id, &prompt, None, &prefix, &mut ctx)
                .expect("paged_prefill_dflash2_with_taps");

            let rt = inner.paged.as_ref().expect("paged");
            let entry_b = rt
                .state_store
                .store
                .entries()
                .find(|e| e.depth() == breakpoint_b as usize)
                .unwrap_or_else(|| {
                    panic!(
                        "chunk_limit={chunk_limit}: must capture extra breakpoint B={breakpoint_b}"
                    )
                });
            assert!(
                !entry_b.checkpoint(),
                "chunk_limit={chunk_limit}: extra breakpoint must publish as StateClass::Ordinary"
            );
            assert!(
                rt.state_store.is_prompt_head(entry_b.id()),
                "chunk_limit={chunk_limit}: extra breakpoint must be marked in prompt_heads"
            );
            let win_b = entry_b
                .ram()
                .expect("ram anchor at B")
                .draft_window
                .as_ref()
                .expect("complete PackedDraftWindow must be captured at B");
            assert_eq!(win_b.slots, 64);
            assert!(
                win_b.is_complete_for(breakpoint_b),
                "chunk_limit={chunk_limit}: PackedDraftWindow at B={breakpoint_b} must be complete \
                 (begin={}, end={}, slots={})",
                win_b.begin,
                win_b.end,
                win_b.slots
            );

            // Junction 224 must also be captured with a complete PackedDraftWindow (non-head).
            let entry_j = rt
                .state_store
                .store
                .entries()
                .find(|e| e.depth() == 224)
                .expect("junction 224 must also be captured");
            assert!(!rt.state_store.is_prompt_head(entry_j.id()));
            assert!(
                entry_j
                    .ram()
                    .and_then(|r| r.draft_window.as_ref())
                    .is_some_and(|w| w.is_complete_for(224))
            );
        }

        // Control: without installing extra breakpoint `96`, `paged_prefill_dflash2_with_taps`
        // captures ONLY junction `224` and does NOT capture `96`.
        let mut ctrl = crate::support::build_synthetic_dflash2_inner_with_window(512, None, 64, 2);
        ctrl.paged.as_mut().expect("paged").prefill_chunk_size = 32;
        let prefix = ctrl
            .prepare_prefix_sync(2, &prompt, true, 0xDF99)
            .expect("prepare control");
        let mut ctx = Inkling2Dflash2Context::new(&ctrl.dflash2.as_ref().unwrap().config);
        let _ = ctrl
            .paged_prefill_dflash2_with_taps(2, &prompt, None, &prefix, &mut ctx)
            .expect("control prefill");
        let depths: Vec<usize> = ctrl
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .store
            .entries()
            .map(|e| e.depth())
            .collect();
        assert_eq!(
            depths,
            vec![224],
            "control run without extra breakpoint must capture only junction 224"
        );
    }

    #[test]
    fn paged_prefill_with_draft_state_defers_draft_eval_past_ttft_and_matches_eager() {
        use mlx_core::engine::backend::PagedBackend;
        use mlx_core::engine::dspark_turn::PagedDsparkBackend;
        use mlx_core::stream::Stream;

        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }

        // Prompt length 133 with bs=32 and chunk_limit=256 splits at interior junction 128
        // followed by a 5-token tail [128..133), mirroring the real 1733-token (1728 + 5) case.
        let prompt: Vec<u32> = (0u32..133u32).map(|i| 10 + ((i * 7) % 70)).collect();
        let gen_stream = Stream::generation();

        let run_case = |eager_eval_before_y: bool| -> (u32, Vec<i32>) {
            let mut inner =
                crate::support::build_synthetic_dflash2_inner_with_window(512, None, 64, 2);
            inner.paged.as_mut().expect("paged").prefill_chunk_size = 256;
            let prefix = inner
                .prime_dspark_prefix_state(&prompt, true, 0xDF33)
                .expect("prime_dspark_prefix_state");
            let suffix = &prompt[prefix.effective_cached_prefix_len..];
            let logits = inner
                .paged_prefill_with_draft_state(suffix, &prefix, gen_stream)
                .expect("paged_prefill_with_draft_state");
            let seq_id = inner.paged.as_ref().unwrap().active_seq;

            let mut ctx_arrays = Vec::new();
            inner
                .dspark_turn_contexts
                .get(&seq_id)
                .expect("dflash2 ctx stored")
                .collect_arrays(&mut ctx_arrays);
            assert!(
                ctx_arrays.iter().any(|a| !a.is_available()),
                "paged_prefill_with_draft_state must leave draft_ctx lazy before y.eval() (zero pre-TTFT draft sync)"
            );

            if eager_eval_before_y {
                inner
                    .dspark_turn_contexts
                    .get(&seq_id)
                    .unwrap()
                    .eval_state()
                    .unwrap();
            }

            let y = logits.argmax(0, Some(false)).unwrap();
            y.eval();
            let first_tok = y.item_at_int32(0).unwrap() as u32;

            if !eager_eval_before_y {
                // `y.eval()` must NOT have forced evaluation of the unrelated 5-layer DFlash2 KV rings.
                let mut post_y_arrays = Vec::new();
                inner
                    .dspark_turn_contexts
                    .get(&seq_id)
                    .unwrap()
                    .collect_arrays(&mut post_y_arrays);
                assert!(
                    post_y_arrays.iter().any(|a| !a.is_available()),
                    "y.eval() must complete without waiting for DFlash2 context KV rings"
                );
            }

            // Wave 0 draft proposal must materialize the lazy draft context and match eager bit-for-bit.
            let mut ctx = inner.dspark_turn_contexts.remove(&seq_id).unwrap();
            let draft_ids = match &mut ctx {
                Inkling2DraftContext::Dflash2(dctx) => {
                    let draft = inner.dflash2.as_ref().unwrap();
                    let mut view = inner.target_view();
                    let mut prop = dctx
                        .propose_greedy_chain(draft, &mut view, first_tok, 7, true, false)
                        .expect("wave 0 propose_greedy_chain");
                    prop.materialize_draft_ids_only().unwrap();
                    prop.draft_ids
                }
                _ => panic!("expected DFlash2 draft context"),
            };
            inner.dspark_turn_contexts.insert(seq_id, ctx);
            inner.finalize_paged_turn(true, 0xDF33);
            (first_tok, draft_ids)
        };

        let (tok_lazy, drafts_lazy) = run_case(false);
        let (tok_eager, drafts_eager) = run_case(true);
        assert_eq!(tok_lazy, tok_eager, "first token must match eager baseline");
        assert_eq!(
            drafts_lazy, drafts_eager,
            "wave 0 DFlash2 draft IDs from deferred draft_ctx must match eager eval bit-for-bit"
        );
    }
}
