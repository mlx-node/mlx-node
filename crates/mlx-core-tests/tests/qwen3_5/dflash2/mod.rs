pub(crate) use mlx_core::models::qwen3_5::dflash2::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::dspark_turn::parallel_query_ids;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{LinearProj, QuantizedLinear};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::cache::kquant_rows_merge;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::compiled::CompiledDraft;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::config::DraftExecutionPolicy;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::layers::DFlash2Layer;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::layers::{DraftLayerOutput, DraftResidual};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::selector::CandidateSelector;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{Embedding, RMSNorm};
#[allow(unused_imports)]
pub(crate) use mlx_core::sampling::{SparseDistribution, is_greedy_temperature};
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;
#[allow(unused_imports)]
pub(crate) use rand::Rng;
#[allow(unused_imports)]
pub(crate) use std::sync::atomic::Ordering;

mod cache;
mod compiled;
mod config;
mod flash_next_tests;
mod layers;
mod loader;
mod selector;
mod spanned_head;
mod tests;

mod batched_tests {
    use super::*;
    use mlx_core::nn::Linear;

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

    fn build_two_layer_dense_dflash2(with_mask_embedding: bool) -> (DFlash2Model, Embedding) {
        let config = DFlash2Config {
            block_size: 7,
            mask_token_id: 0,
            target_layers: vec![0, 1],
            target_num_layers: Some(2),
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            vocab_size: 32,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 128,
            sliding_window: 12,
            is_causal: false,
            conv_group_size: 16,
            conv_kernel_size: 2,
            selector_rank: 8,
            selector_top_k: 4,
            rope_theta: 10_000.0,
            final_logit_softcapping: None,
            selector_softcap_mode: None,
            valid_vocab_size: None,
            capture_final_norm: None,
            embedding_normalization: None,
        };
        let seed = std::cell::Cell::new(100u64);
        let next_seed = || {
            let next = seed.get() + 1;
            seed.set(next);
            next
        };
        let mk_linear = |in_f: usize, out_f: usize| -> LinearProj {
            let w = det_bf16(&[out_f as i64, in_f as i64], next_seed(), 0.25);
            LinearProj::Standard(Linear::from_weights(&w, None).unwrap())
        };
        let mk_norm = |size: usize| -> RMSNorm {
            let w = MxArray::ones(&[size as i64], Some(DType::BFloat16)).unwrap();
            RMSNorm::from_weight(&w, Some(config.rms_norm_eps)).unwrap()
        };
        let mk_embed = |rows: usize, width: usize| -> Embedding {
            let w = det_bf16(&[rows as i64, width as i64], next_seed(), 0.4);
            Embedding::from_weight(&w).unwrap()
        };
        let mk_conv = || -> GroupedDynamicCausalConv {
            let groups = config.hidden_size / config.conv_group_size;
            GroupedDynamicCausalConv {
                base_kernel: det_bf16(
                    &[2, config.conv_kernel_size as i64, config.hidden_size as i64],
                    next_seed(),
                    0.2,
                ),
                kernel_projection: mk_linear(
                    config.hidden_size,
                    2 * config.conv_kernel_size * groups,
                ),
                kernel_size: config.conv_kernel_size,
                group_size: config.conv_group_size,
            }
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            let attention = DFlash2Attention {
                tensor_attention_enabled: false,
                q_proj: mk_linear(
                    config.hidden_size,
                    config.num_attention_heads * config.head_dim,
                ),
                k_proj: mk_linear(
                    config.hidden_size,
                    config.num_key_value_heads * config.head_dim,
                ),
                v_proj: mk_linear(
                    config.hidden_size,
                    config.num_key_value_heads * config.head_dim,
                ),
                o_proj: mk_linear(
                    config.num_attention_heads * config.head_dim,
                    config.hidden_size,
                ),
                qkv_proj: None,
                q_norm: mk_norm(config.head_dim),
                k_norm: mk_norm(config.head_dim),
                rope: mlx_core::nn::RoPE::new(
                    config.head_dim as i32,
                    Some(false),
                    Some(config.rope_theta),
                    None,
                ),
                num_heads: config.num_attention_heads as i64,
                num_kv_heads: config.num_key_value_heads as i64,
                head_dim: config.head_dim as i64,
            };
            layers.push(DFlash2Layer {
                attention,
                mlp: DFlash2Mlp {
                    gate_proj: mk_linear(config.hidden_size, config.intermediate_size),
                    up_proj: mk_linear(config.hidden_size, config.intermediate_size),
                    down_proj: mk_linear(config.intermediate_size, config.hidden_size),
                    gate_up: None,
                },
                input_norm: mk_norm(config.hidden_size),
                post_attention_norm: mk_norm(config.hidden_size),
                attention_conv: mk_conv(),
                mlp_conv: mk_conv(),
            });
        }
        let target_embed = mk_embed(config.vocab_size, config.hidden_size);
        let mask_embedding =
            with_mask_embedding.then(|| det_bf16(&[config.hidden_size as i64], next_seed(), 0.3));
        let model = DFlash2Model {
            execution_policy: DraftExecutionPolicy::capture(),
            compiled: CompiledDraft::default(),
            fc: mk_linear(
                config.hidden_size * config.target_layers.len(),
                config.hidden_size,
            ),
            hidden_norm: mk_norm(config.hidden_size),
            layers,
            norm: mk_norm(config.hidden_size),
            selector: CandidateSelector {
                predecessor_codebook: mk_embed(config.vocab_size, config.selector_rank),
                successor_codebook: mk_embed(config.vocab_size, config.selector_rank),
                hidden_projection: mk_linear(config.hidden_size, config.selector_rank),
                top_k: config.selector_top_k,
                rank: config.selector_rank,
                vocab_size: config.vocab_size,
                valid_vocab_size: None,
                post_softcap: None,
            },
            mask_embedding,
            context_kv: None,
            fusion_fingerprint_32: std::sync::OnceLock::new(),
            config,
            weight_bytes: 0,
        };
        (model, target_embed)
    }

    fn path_to_ids(path: SelectorPath) -> Vec<i32> {
        match path {
            SelectorPath::Host(ids) => ids,
            SelectorPath::Device(arr) => arr.to_int32().unwrap().to_vec(),
            SelectorPath::Sampled { ids, .. } => ids.to_int32().unwrap().to_vec(),
        }
    }

    fn assert_close_f32(a: &MxArray, b: &MxArray, tol: f32, label: &str) {
        assert_eq!(
            a.shape().unwrap().as_ref(),
            b.shape().unwrap().as_ref(),
            "{label}: shape"
        );
        let av = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bv = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        let mut max_diff = 0.0f32;
        for (&x, &y) in av.iter().zip(bv.iter()) {
            max_diff = max_diff.max((x - y).abs());
        }
        assert!(
            max_diff <= tol,
            "{label}: max_diff={max_diff} exceeds tol={tol}"
        );
    }

    #[test]
    fn batched_dflash2_propose_and_tap_append_match_sequential_n2_and_n3() {
        let (model, target_embed) = build_two_layer_dense_dflash2(true);
        let h = model.config.hidden_size as i64;
        let block_len = model.config.block_size;

        for (n_lanes, init_lens, keeps, anchors1, anchors2) in [
            (
                2usize,
                vec![3usize, 9],
                vec![4usize, 5],
                vec![5u32, 11],
                vec![7u32, 19],
            ),
            (
                3usize,
                vec![0usize, 5, 13],
                vec![2usize, 8, 4],
                vec![2u32, 14, 27],
                vec![9u32, 3, 21],
            ),
        ] {
            let mut seq_caches = Vec::with_capacity(n_lanes);
            let mut bat_caches = Vec::with_capacity(n_lanes);

            // Seed each lane with its own distinct initial context length (covering empty,
            // linear, and wrapped sliding windows simultaneously!).
            for (lane_idx, &init_len) in init_lens.iter().enumerate() {
                let mut sc = DFlash2ContextCache::new(&model.config);
                let mut bc = DFlash2ContextCache::new(&model.config);
                if init_len > 0 {
                    let tokens: Vec<u32> = (0..init_len)
                        .map(|t| ((lane_idx * 7 + t + 1) % model.config.vocab_size) as u32)
                        .collect();
                    let t0 = det_bf16(&[1, init_len as i64, h], 1000 + lane_idx as u64 * 10, 0.3);
                    let t1 = det_bf16(&[1, init_len as i64, h], 1001 + lane_idx as u64 * 10, 0.3);
                    let fused = model.fuse_context(&[t0, t1]).unwrap();
                    sc.append(&model, &fused, 0, &tokens).unwrap();
                    bc.append(&model, &fused, 0, &tokens).unwrap();
                }
                seq_caches.push(sc);
                bat_caches.push(bc);
            }

            let mut view = DenseTargetView {
                embedding: &target_embed,
                lm_head: None,
            };

            // Cycle 1: compare batched propose vs sequential propose (both device_path=true + confidence
            // and device_path=false!).
            for device_path in [true, false] {
                let mut seq_ids = Vec::with_capacity(n_lanes);
                let mut seq_confs = Vec::with_capacity(n_lanes);
                for (i, sc) in seq_caches.iter_mut().enumerate() {
                    let mut rng = rand::rng();
                    let mut conf = None;
                    let (path, _) = model
                        .propose_with(
                            &mut view,
                            sc,
                            anchors1[i],
                            block_len,
                            0.0,
                            device_path,
                            device_path.then_some(&mut conf),
                            &mut rng,
                        )
                        .unwrap();
                    seq_ids.push(path_to_ids(path));
                    seq_confs.push(conf);
                }

                let mut rngs_owned: Vec<_> = (0..n_lanes).map(|_| rand::rng()).collect();
                let mut rng_refs: Vec<&mut dyn Rng> =
                    rngs_owned.iter_mut().map(|r| r as &mut dyn Rng).collect();
                let mut batch_lanes: Vec<DFlash2BatchProposalLane<'_>> = bat_caches
                    .iter_mut()
                    .enumerate()
                    .map(|(i, ctx)| DFlash2BatchProposalLane {
                        context: ctx,
                        anchor: anchors1[i],
                        temperature: 0.0,
                        device_path,
                        want_confidence: device_path,
                    })
                    .collect();
                let bat_out = model.propose_with_batched(
                    &mut view,
                    &mut batch_lanes,
                    &mut rng_refs,
                    block_len,
                );

                for (i, res) in bat_out.into_iter().enumerate() {
                    let (path, _, conf) = res.unwrap();
                    assert_eq!(
                        path_to_ids(path),
                        seq_ids[i],
                        "cycle 1 N={n_lanes} lane={i} device_path={device_path} draft ids mismatch"
                    );
                    if let (Some(sc), Some(bc)) = (&seq_confs[i], &conf) {
                        assert_close_f32(
                            sc,
                            bc,
                            2e-2,
                            &format!("cycle 1 N={n_lanes} lane={i} confidence"),
                        );
                    }
                }
            }

            // Batched tap append with DIFFERENT keep lengths per lane!
            let mut per_lane_taps: Vec<[MxArray; 2]> = Vec::with_capacity(n_lanes);
            let mut per_lane_tokens: Vec<Vec<u32>> = Vec::with_capacity(n_lanes);
            for (i, &keep) in keeps.iter().enumerate() {
                let t0 = det_bf16(&[1, keep as i64, h], 2000 + i as u64 * 10, 0.35);
                let t1 = det_bf16(&[1, keep as i64, h], 2001 + i as u64 * 10, 0.35);
                let tokens: Vec<u32> = (0..keep)
                    .map(|t| ((i * 11 + t + 3) % model.config.vocab_size) as u32)
                    .collect();
                let fused = model.fuse_context(&[t0.clone(), t1.clone()]).unwrap();
                let base = seq_caches[i].logical_len();
                seq_caches[i].append(&model, &fused, base, &tokens).unwrap();
                per_lane_taps.push([t0, t1]);
                per_lane_tokens.push(tokens);
            }

            let t0_refs: Vec<&MxArray> = per_lane_taps.iter().map(|t| &t[0]).collect();
            let t1_refs: Vec<&MxArray> = per_lane_taps.iter().map(|t| &t[1]).collect();
            let stacked_t0 = MxArray::concatenate_many(t0_refs, Some(1)).unwrap();
            let stacked_t1 = MxArray::concatenate_many(t1_refs, Some(1)).unwrap();
            let fused_all = model.fuse_context(&[stacked_t0, stacked_t1]).unwrap();
            {
                let mut append_lanes: Vec<(&mut DFlash2ContextCache, &[u32])> = bat_caches
                    .iter_mut()
                    .zip(per_lane_tokens.iter())
                    .map(|(c, toks)| (c, toks.as_slice()))
                    .collect();
                DFlash2ContextCache::append_batched(&model, &fused_all, &mut append_lanes).unwrap();
            }

            // Verify every lane's logical_len, provenance, wide_vocab, and KV window contents!
            for i in 0..n_lanes {
                assert_eq!(bat_caches[i].logical_len(), seq_caches[i].logical_len());
                assert_eq!(bat_caches[i].token_history(), seq_caches[i].token_history());
                assert_eq!(bat_caches[i].wide_vocab(), seq_caches[i].wide_vocab());
                let seq_views = seq_caches[i].window_views();
                let bat_views = bat_caches[i].window_views();
                assert_eq!(seq_views.len(), bat_views.len());
                for (l, (sv, bv)) in seq_views.into_iter().zip(bat_views).enumerate() {
                    let (sk, sv_arr) = sv.unwrap();
                    let (bk, bv_arr) = bv.unwrap();
                    assert_close_f32(
                        &sk,
                        &bk,
                        2e-2,
                        &format!("N={n_lanes} lane={i} layer={l} K window"),
                    );
                    assert_close_f32(
                        &sv_arr,
                        &bv_arr,
                        2e-2,
                        &format!("N={n_lanes} lane={i} layer={l} V window"),
                    );
                }
            }

            // Cycle 2: second batched propose AFTER batched tap append (with wrapped rings)!
            let mut seq_ids2 = Vec::with_capacity(n_lanes);
            for (i, sc) in seq_caches.iter_mut().enumerate() {
                let mut rng = rand::rng();
                let (path, _) = model
                    .propose_with(
                        &mut view,
                        sc,
                        anchors2[i],
                        block_len,
                        0.0,
                        true,
                        None,
                        &mut rng,
                    )
                    .unwrap();
                seq_ids2.push(path_to_ids(path));
            }
            let mut rngs_owned: Vec<_> = (0..n_lanes).map(|_| rand::rng()).collect();
            let mut rng_refs: Vec<&mut dyn Rng> =
                rngs_owned.iter_mut().map(|r| r as &mut dyn Rng).collect();
            let mut batch_lanes: Vec<DFlash2BatchProposalLane<'_>> = bat_caches
                .iter_mut()
                .enumerate()
                .map(|(i, ctx)| DFlash2BatchProposalLane {
                    context: ctx,
                    anchor: anchors2[i],
                    temperature: 0.0,
                    device_path: true,
                    want_confidence: false,
                })
                .collect();
            let bat_out2 =
                model.propose_with_batched(&mut view, &mut batch_lanes, &mut rng_refs, block_len);
            for (i, res) in bat_out2.into_iter().enumerate() {
                let (path, _, _) = res.unwrap();
                assert_eq!(
                    path_to_ids(path),
                    seq_ids2[i],
                    "cycle 2 N={n_lanes} lane={i} draft ids mismatch after batched tap append"
                );
            }
        }
    }

    #[test]
    fn batched_dflash2_quantized_merged_projections_n2_and_n3() {
        let dir = std::env::temp_dir().join(format!(
            "mlx-dflash2-batched-quant-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_target_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 32,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 128,
            "sliding_window": 12,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "rope_theta": 10_000.0,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 0,
                "selector_rank": 8,
                "selector_top_k": 4,
                "target_layer_ids": [0, 1],
            },
        });
        write_test_checkpoint(&dir, &cfg).unwrap();
        let loaded = load_dflash2(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        let (model, _) = loaded.unwrap();

        let h = model.config.hidden_size as i64;
        let target_embed = Embedding::from_weight(&det_bf16(&[32, h], 777, 0.3)).unwrap();
        let mut view = DenseTargetView {
            embedding: &target_embed,
            lm_head: None,
        };

        for (n_lanes, keeps, anchors) in [
            (2usize, vec![3usize, 5], vec![4u32, 12]),
            (3usize, vec![2usize, 6, 4], vec![1u32, 15, 29]),
        ] {
            let mut seq_caches: Vec<_> = (0..n_lanes)
                .map(|_| DFlash2ContextCache::new(&model.config))
                .collect();
            let mut bat_caches: Vec<_> = (0..n_lanes)
                .map(|_| DFlash2ContextCache::new(&model.config))
                .collect();

            // Different initial bases via sequential prefill on lane 1..N so every lane has a
            // distinct query_base when entering batched append & batched propose.
            for i in 0..n_lanes {
                let init_len = (i + 1) * 3;
                let t0 = det_bf16(&[1, init_len as i64, h], 3000 + i as u64 * 10, 0.25);
                let t1 = det_bf16(&[1, init_len as i64, h], 3001 + i as u64 * 10, 0.25);
                let fused = model.fuse_context(&[t0, t1]).unwrap();
                let toks: Vec<u32> = (0..init_len).map(|k| ((i + k) % 32) as u32).collect();
                seq_caches[i].append(&model, &fused, 0, &toks).unwrap();
                bat_caches[i].append(&model, &fused, 0, &toks).unwrap();
            }

            // Batched append through merged `context_kv` (when tiled/CUDA) vs sequential append.
            let mut per_lane_taps = Vec::with_capacity(n_lanes);
            let mut per_lane_toks = Vec::with_capacity(n_lanes);
            for (i, &keep) in keeps.iter().enumerate() {
                let t0 = det_bf16(&[1, keep as i64, h], 4000 + i as u64 * 10, 0.25);
                let t1 = det_bf16(&[1, keep as i64, h], 4001 + i as u64 * 10, 0.25);
                let toks: Vec<u32> = (0..keep).map(|k| ((i * 5 + k + 1) % 32) as u32).collect();
                let fused = model.fuse_context(&[t0.clone(), t1.clone()]).unwrap();
                let base = seq_caches[i].logical_len();
                seq_caches[i].append(&model, &fused, base, &toks).unwrap();
                per_lane_taps.push([t0, t1]);
                per_lane_toks.push(toks);
            }
            let t0_refs: Vec<&MxArray> = per_lane_taps.iter().map(|t| &t[0]).collect();
            let t1_refs: Vec<&MxArray> = per_lane_taps.iter().map(|t| &t[1]).collect();
            let fused_all = model
                .fuse_context(&[
                    MxArray::concatenate_many(t0_refs, Some(1)).unwrap(),
                    MxArray::concatenate_many(t1_refs, Some(1)).unwrap(),
                ])
                .unwrap();
            {
                let mut lanes: Vec<(&mut DFlash2ContextCache, &[u32])> = bat_caches
                    .iter_mut()
                    .zip(per_lane_toks.iter())
                    .map(|(c, t)| (c, t.as_slice()))
                    .collect();
                DFlash2ContextCache::append_batched(&model, &fused_all, &mut lanes).unwrap();
            }

            for i in 0..n_lanes {
                assert_eq!(bat_caches[i].logical_len(), seq_caches[i].logical_len());
                assert_eq!(bat_caches[i].token_history(), seq_caches[i].token_history());
                for (l, (sv, bv)) in seq_caches[i]
                    .window_views()
                    .into_iter()
                    .zip(bat_caches[i].window_views())
                    .enumerate()
                {
                    let (sk, sv_arr) = sv.unwrap();
                    let (bk, bv_arr) = bv.unwrap();
                    assert_close_f32(
                        &sk,
                        &bk,
                        5e-2,
                        &format!("quant N={n_lanes} lane={i} layer={l} K window"),
                    );
                    assert_close_f32(
                        &sv_arr,
                        &bv_arr,
                        5e-2,
                        &format!("quant N={n_lanes} lane={i} layer={l} V window"),
                    );
                }
            }

            // Batched propose through merged `qkv_proj` + `gate_up` across N lanes.
            let mut rngs_owned: Vec<_> = (0..n_lanes).map(|_| rand::rng()).collect();
            let mut rng_refs: Vec<&mut dyn Rng> =
                rngs_owned.iter_mut().map(|r| r as &mut dyn Rng).collect();
            let mut batch_lanes: Vec<DFlash2BatchProposalLane<'_>> = bat_caches
                .iter_mut()
                .enumerate()
                .map(|(i, ctx)| DFlash2BatchProposalLane {
                    context: ctx,
                    anchor: anchors[i],
                    temperature: 0.0,
                    device_path: true,
                    want_confidence: false,
                })
                .collect();
            let bat_out = model.propose_with_batched(
                &mut view,
                &mut batch_lanes,
                &mut rng_refs,
                model.config.block_size,
            );
            assert_eq!(bat_out.len(), n_lanes);
            for res in bat_out {
                let (path, _, _) = res.unwrap();
                assert_eq!(path_to_ids(path).len(), model.config.block_size);
            }
        }
    }

    #[test]
    fn batched_dflash2_restore_pre_propose_handles_recovers_committed_ring_for_solo_retry() {
        let (model, target_embed) = build_two_layer_dense_dflash2(true);
        let h = model.config.hidden_size as i64;
        let block_len = model.config.block_size;
        let init_lens = [4usize, 13usize];
        let anchors = [6u32, 17u32];

        let mut seq_caches = Vec::with_capacity(init_lens.len());
        let mut bat_caches = Vec::with_capacity(init_lens.len());
        for (lane_idx, &init_len) in init_lens.iter().enumerate() {
            let mut sc = DFlash2ContextCache::new(&model.config);
            let mut bc = DFlash2ContextCache::new(&model.config);
            let tokens: Vec<u32> = (0..init_len)
                .map(|t| ((lane_idx * 9 + t + 2) % model.config.vocab_size) as u32)
                .collect();
            let t0 = det_bf16(&[1, init_len as i64, h], 6100 + lane_idx as u64 * 10, 0.3);
            let t1 = det_bf16(&[1, init_len as i64, h], 6101 + lane_idx as u64 * 10, 0.3);
            let fused = model.fuse_context(&[t0, t1]).unwrap();
            sc.append(&model, &fused, 0, &tokens).unwrap();
            bc.append(&model, &fused, 0, &tokens).unwrap();
            sc.eval().unwrap();
            bc.eval().unwrap();
            seq_caches.push(sc);
            bat_caches.push(bc);
        }

        let pre_ptrs: Vec<Vec<(usize, usize)>> = bat_caches
            .iter()
            .map(|cache| {
                cache
                    .layers
                    .iter()
                    .map(|window| {
                        (
                            window.keys.as_ref().expect("committed keys").as_raw_ptr() as usize,
                            window
                                .values
                                .as_ref()
                                .expect("committed values")
                                .as_raw_ptr() as usize,
                        )
                    })
                    .collect()
            })
            .collect();

        let mut view = DenseTargetView {
            embedding: &target_embed,
            lm_head: None,
        };

        // Compute bit-exact solo references before batched mutation.
        let mut seq_ids = Vec::with_capacity(init_lens.len());
        for (i, sc) in seq_caches.iter_mut().enumerate() {
            let mut rng = rand::rng();
            let (path, _) = model
                .propose_with(
                    &mut view, sc, anchors[i], block_len, 0.0, true, None, &mut rng,
                )
                .unwrap();
            seq_ids.push(path_to_ids(path));
        }

        // Run batched proposal (device_path=true leaves lazy graph attached to ring handles),
        // then drop the lazy batch outputs as if deferred GPU evaluation failed.
        {
            let mut rngs_owned: Vec<_> = (0..init_lens.len()).map(|_| rand::rng()).collect();
            let mut rng_refs: Vec<&mut dyn Rng> =
                rngs_owned.iter_mut().map(|r| r as &mut dyn Rng).collect();
            let mut batch_lanes: Vec<DFlash2BatchProposalLane<'_>> = bat_caches
                .iter_mut()
                .enumerate()
                .map(|(i, ctx)| DFlash2BatchProposalLane {
                    context: ctx,
                    anchor: anchors[i],
                    temperature: 0.0,
                    device_path: true,
                    want_confidence: false,
                })
                .collect();
            let bat_out =
                model.propose_with_batched(&mut view, &mut batch_lanes, &mut rng_refs, block_len);
            assert_eq!(bat_out.len(), init_lens.len());
            for res in bat_out {
                assert!(res.is_ok(), "lazy batched proposal build should succeed");
            }
        }

        // `with_block` must have replaced every layer's committed ring handle while keeping
        // the pre-proposal snapshot available for restoration.
        for (i, cache) in bat_caches.iter().enumerate() {
            assert!(
                cache.pre_propose_handles.is_some(),
                "lane {i} must retain pre_propose_handles after propose_with_batched"
            );
            for (l, window) in cache.layers.iter().enumerate() {
                let mutated = (
                    window.keys.as_ref().expect("mutated keys").as_raw_ptr() as usize,
                    window.values.as_ref().expect("mutated values").as_raw_ptr() as usize,
                );
                assert_ne!(
                    mutated, pre_ptrs[i][l],
                    "lane {i} layer {l} ring handles must mutate during with_block"
                );
            }
        }

        // Restoring pre-proposal handles recovers exact committed ring handle identity,
        // and solo retry matches solo reference output bit-for-bit.
        for (i, cache) in bat_caches.iter_mut().enumerate() {
            cache.restore_pre_propose_handles();
            assert!(
                cache.pre_propose_handles.is_none(),
                "restore_pre_propose_handles must consume the snapshot"
            );
            for (l, window) in cache.layers.iter().enumerate() {
                let restored = (
                    window.keys.as_ref().expect("restored keys").as_raw_ptr() as usize,
                    window
                        .values
                        .as_ref()
                        .expect("restored values")
                        .as_raw_ptr() as usize,
                );
                assert_eq!(
                    restored, pre_ptrs[i][l],
                    "lane {i} layer {l} must restore exact pre-proposal raw handles"
                );
            }
            let mut rng = rand::rng();
            let (path, _) = model
                .propose_with(
                    &mut view, cache, anchors[i], block_len, 0.0, true, None, &mut rng,
                )
                .unwrap();
            assert_eq!(
                path_to_ids(path),
                seq_ids[i],
                "solo retry after restore must match solo reference bit-for-bit on lane {i}"
            );
        }

        // Mutating lifecycle methods must clear any saved snapshot so stale handles cannot linger.
        let cache = &mut bat_caches[0];
        cache.save_pre_propose_handles();
        assert!(cache.pre_propose_handles.is_some());
        let t0 = det_bf16(&[1, 1, h], 6900, 0.3);
        let t1 = det_bf16(&[1, 1, h], 6901, 0.3);
        let fused = model.fuse_context(&[t0, t1]).unwrap();
        let base = cache.logical_len();
        cache.append(&model, &fused, base, &[3]).unwrap();
        assert!(cache.pre_propose_handles.is_none());

        cache.save_pre_propose_handles();
        assert!(cache.pre_propose_handles.is_some());
        cache.record_only(&[4]).unwrap();
        assert!(cache.pre_propose_handles.is_none());

        cache.save_pre_propose_handles();
        assert!(cache.pre_propose_handles.is_some());
        cache.reset();
        assert!(cache.pre_propose_handles.is_none());
    }

    #[test]
    fn batched_dflash2_sampled_selector_matches_sequential_rng_and_probs_exact() {
        use rand::SeedableRng;

        let (model, target_embed) = build_two_layer_dense_dflash2(true);
        let h = model.config.hidden_size as i64;
        let block_len = model.config.block_size;
        let n_lanes = 3usize;
        let init_lens = [2usize, 6, 13];
        let anchors = [3u32, 11, 25];
        let temps = [0.75f64, 0.9, 0.6];

        let mut seq_caches = Vec::with_capacity(n_lanes);
        let mut bat_caches = Vec::with_capacity(n_lanes);
        for (lane_idx, &init_len) in init_lens.iter().enumerate() {
            let mut sc = DFlash2ContextCache::new(&model.config);
            let mut bc = DFlash2ContextCache::new(&model.config);
            let tokens: Vec<u32> = (0..init_len)
                .map(|t| ((lane_idx * 5 + t + 1) % model.config.vocab_size) as u32)
                .collect();
            let t0 = det_bf16(&[1, init_len as i64, h], 7100 + lane_idx as u64 * 10, 0.3);
            let t1 = det_bf16(&[1, init_len as i64, h], 7101 + lane_idx as u64 * 10, 0.3);
            let fused = model.fuse_context(&[t0, t1]).unwrap();
            sc.append(&model, &fused, 0, &tokens).unwrap();
            bc.append(&model, &fused, 0, &tokens).unwrap();
            seq_caches.push(sc);
            bat_caches.push(bc);
        }

        let mut view = DenseTargetView {
            embedding: &target_embed,
            lm_head: None,
        };

        // Test both host-walk (`device_path = false`, single batched eval instead of N!)
        // and device-path (`device_path = true`) sampled proposals with identical seeds.
        for device_path in [false, true] {
            let mut seq_results = Vec::with_capacity(n_lanes);
            for i in 0..n_lanes {
                let mut rng = rand::rngs::StdRng::seed_from_u64(0x9000 + i as u64);
                let (path, sparse) = model
                    .propose_with(
                        &mut view,
                        &mut seq_caches[i],
                        anchors[i],
                        block_len,
                        temps[i],
                        device_path,
                        None,
                        &mut rng,
                    )
                    .unwrap();
                seq_results.push((path_to_ids(path), sparse));
            }

            let mut rngs_owned: Vec<_> = (0..n_lanes)
                .map(|i| rand::rngs::StdRng::seed_from_u64(0x9000 + i as u64))
                .collect();
            let mut rng_refs: Vec<&mut dyn Rng> =
                rngs_owned.iter_mut().map(|r| r as &mut dyn Rng).collect();
            let mut batch_lanes: Vec<DFlash2BatchProposalLane<'_>> = bat_caches
                .iter_mut()
                .enumerate()
                .map(|(i, ctx)| DFlash2BatchProposalLane {
                    context: ctx,
                    anchor: anchors[i],
                    temperature: temps[i],
                    device_path,
                    want_confidence: false,
                })
                .collect();
            let bat_out =
                model.propose_with_batched(&mut view, &mut batch_lanes, &mut rng_refs, block_len);
            assert_eq!(bat_out.len(), n_lanes);
            for (i, res) in bat_out.into_iter().enumerate() {
                let (path, sparse, _) = res.unwrap();
                assert_eq!(
                    path_to_ids(path),
                    seq_results[i].0,
                    "sampled batched selector ids mismatch for device_path={device_path} lane={i}"
                );
                assert_eq!(sparse.len(), seq_results[i].1.len());
                for (row_idx, (bs, ss)) in sparse.iter().zip(&seq_results[i].1).enumerate() {
                    assert_eq!(
                        bs.candidates().0,
                        ss.candidates().0,
                        "lane={i} row={row_idx} sparse candidate ids mismatch"
                    );
                    for (&bp, &sp) in bs.candidates().1.iter().zip(ss.candidates().1.iter()) {
                        assert!(
                            (bp - sp).abs() < 1e-4,
                            "lane={i} row={row_idx} sparse prob diff: {bp} vs {sp}"
                        );
                    }
                }
            }
        }
    }

    /// Compiled batched DFlash2 forward (`forward_embedded_compiled_batched`)
    /// matches eager `forward_embedded_batched` across varying per-lane context
    /// lengths (both unwrapped and wrapped past `sliding_window`, including
    /// guard-slot rings) AND reuses the same shapeless compiled graph across
    /// waves with zero recompilation.
    #[test]
    fn compiled_batched_forward_matches_eager_across_unwrapped_wrapped_and_guard_rings() {
        if unsafe { sys::mlx_default_device() } != 1 {
            return;
        }
        let (mut model, _target_embed) = build_two_layer_dense_dflash2(true);
        model.execution_policy = DraftExecutionPolicy::from_values(Some("1"), None);
        let h = model.config.hidden_size as i64;
        let rows = model.config.block_size as i64 + 1;

        for use_guard_slots in [false, true] {
            let guard = if use_guard_slots {
                DRAFT_RING_GUARD_SLOTS
            } else {
                0
            };
            let label = if use_guard_slots { "guard16" } else { "tight" };

            // 3 lanes (sliding_window = 12, rows = 8):
            // - lane 0: unwrapped & unmasked (`len = 1`, `1 + 7 = 8 < 12`), grows `1 -> 2 -> 3`
            //   while staying unmasked (`mask_bitmask = 0b110`), then jumps to `6` (`6 + 7 = 13 >= 12`,
            //   flipping `mask_bitmask` to `0b111`) and grows `6 -> 7`.
            // - lane 1: unwrapped & masked (`len = 9`, `9 + 7 = 16 >= 12`).
            // - lane 2: wrapped past physical ring `slots` (`len = 42 > 12 + 8 + 16 = 36`).
            let init_lens = [1usize, 9, 42];
            let n = init_lens.len();
            let mut eager_caches: Vec<DFlash2ContextCache> = (0..n)
                .map(|_| DFlash2ContextCache::new_with_guard_slots(&model.config, guard))
                .collect();
            let mut comp_caches: Vec<DFlash2ContextCache> = (0..n)
                .map(|_| DFlash2ContextCache::new_with_guard_slots(&model.config, guard))
                .collect();

            for (lane_idx, &init_len) in init_lens.iter().enumerate() {
                let mut pos = 0i32;
                let mut rem = init_len;
                let mut chunk_idx = 0u64;
                while rem > 0 {
                    let take = rem.min(7);
                    let tokens: Vec<u32> = (0..take)
                        .map(|t| {
                            ((lane_idx * 5 + pos as usize + t + 1) % model.config.vocab_size) as u32
                        })
                        .collect();
                    let t0 = det_bf16(
                        &[1, take as i64, h],
                        8000 + lane_idx as u64 * 100 + chunk_idx * 2,
                        0.3,
                    );
                    let t1 = det_bf16(
                        &[1, take as i64, h],
                        8001 + lane_idx as u64 * 100 + chunk_idx * 2,
                        0.3,
                    );
                    let fused = model.fuse_context(&[t0, t1]).unwrap();
                    eager_caches[lane_idx]
                        .append(&model, &fused, pos, &tokens)
                        .unwrap();
                    comp_caches[lane_idx]
                        .append(&model, &fused, pos, &tokens)
                        .unwrap();
                    pos += take as i32;
                    rem -= take;
                    chunk_idx += 1;
                }
                eager_caches[lane_idx].eval().unwrap();
                comp_caches[lane_idx].eval().unwrap();
            }
            assert!(
                !comp_caches[0].layers[0].wrapped(),
                "{label}: lane 0 should be unwrapped"
            );
            assert!(
                comp_caches[2].layers[0].wrapped(),
                "{label}: lane 2 must be wrapped past physical slots"
            );

            // Wave 1 (eager) materializes all synthetic body weights so wave 2+
            // trace only constant materialized weights (exact production contract).
            let emb0 = det_bf16(&[n as i64, rows, h], 9000, 0.35);
            let warmup = {
                let mut e_refs: Vec<&mut DFlash2ContextCache> = eager_caches.iter_mut().collect();
                model.forward_embedded_batched(&emb0, &mut e_refs).unwrap()
            };
            warmup.eval();
            assert!(
                model.body_weights_materialized(),
                "{label}: body weights must be materialized after first wave eval"
            );

            // Reset trace counter and run 5 waves:
            // - waves 0, 1, 2: lane 0 len = 1, 2, 3 (`mask_bitmask = 0b110`) -> 1 trace total!
            // - wave 3: lane 0 jumps to len = 6 (`mask_bitmask = 0b111`) -> 2nd trace!
            // - wave 4: lane 0 grows to len = 7 (`mask_bitmask = 0b111`) -> still 2 traces!
            model.invalidate_compiled();
            model.compiled.traces.store(0, Ordering::Relaxed);
            let wave_plan: &[(usize, usize, u64)] = &[
                // (lane0_add_after, lane2_add_after, expected_traces)
                (1, 2, 1),
                (1, 2, 1),
                (3, 2, 1),
                (1, 2, 2),
                (0, 0, 2),
            ];
            for (wave, &(lane0_add, lane2_add, expected_traces)) in wave_plan.iter().enumerate() {
                let emb = det_bf16(&[n as i64, rows, h], 9100 + wave as u64, 0.35);
                let eager_out = {
                    let mut e_refs: Vec<&mut DFlash2ContextCache> =
                        eager_caches.iter_mut().collect();
                    model.forward_embedded_batched(&emb, &mut e_refs).unwrap()
                };
                let comp_out = {
                    let mut c_refs: Vec<&mut DFlash2ContextCache> =
                        comp_caches.iter_mut().collect();
                    model
                        .forward_embedded_compiled_batched(&emb, &mut c_refs)
                        .unwrap()
                        .expect("compiled batched forward must engage")
                };
                eager_out.eval();
                comp_out.eval();
                assert_close_f32(
                    &eager_out,
                    &comp_out,
                    2e-2,
                    &format!("{label} wave {wave} compiled vs eager batched hidden"),
                );

                // Verify live KV window contents remain identical between eager & compiled.
                for lane_idx in 0..n {
                    for (l, (ev, cv)) in eager_caches[lane_idx]
                        .window_views()
                        .into_iter()
                        .zip(comp_caches[lane_idx].window_views())
                        .enumerate()
                    {
                        let (ek, ev_arr) = ev.unwrap();
                        let (ck, cv_arr) = cv.unwrap();
                        assert_close_f32(
                            &ek,
                            &ck,
                            1e-3,
                            &format!("{label} wave {wave} lane {lane_idx} layer {l} K"),
                        );
                        assert_close_f32(
                            &ev_arr,
                            &cv_arr,
                            1e-3,
                            &format!("{label} wave {wave} lane {lane_idx} layer {l} V"),
                        );
                    }
                }

                let traces = model.compiled.traces.load(Ordering::Relaxed);
                assert_eq!(
                    traces, expected_traces,
                    "{label}: wave {wave} trace count mismatch (shapeless reuse check)"
                );

                for &(lane_idx, add) in &[(0usize, lane0_add), (2usize, lane2_add)] {
                    if add == 0 {
                        continue;
                    }
                    let base = eager_caches[lane_idx].logical_len();
                    let t0 = det_bf16(
                        &[1, add as i64, h],
                        9500 + wave as u64 * 10 + lane_idx as u64,
                        0.3,
                    );
                    let t1 = det_bf16(
                        &[1, add as i64, h],
                        9501 + wave as u64 * 10 + lane_idx as u64,
                        0.3,
                    );
                    let fused = model.fuse_context(&[t0, t1]).unwrap();
                    let toks: Vec<u32> = (0..add)
                        .map(|k| ((k + 3) % model.config.vocab_size) as u32)
                        .collect();
                    eager_caches[lane_idx]
                        .append(&model, &fused, base, &toks)
                        .unwrap();
                    comp_caches[lane_idx]
                        .append(&model, &fused, base, &toks)
                        .unwrap();
                    eager_caches[lane_idx].eval().unwrap();
                    comp_caches[lane_idx].eval().unwrap();
                }
            }
        }
    }

    fn build_one_layer_nax_geometry_dflash2() -> DFlash2Model {
        let config = DFlash2Config {
            block_size: 7,
            mask_token_id: 0,
            target_layers: vec![0, 1],
            target_num_layers: Some(2),
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 1,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 32,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 4096,
            sliding_window: 2048,
            is_causal: false,
            conv_group_size: 16,
            conv_kernel_size: 2,
            selector_rank: 8,
            selector_top_k: 4,
            rope_theta: 10_000.0,
            final_logit_softcapping: None,
            selector_softcap_mode: None,
            valid_vocab_size: None,
            capture_final_norm: None,
            embedding_normalization: None,
        };
        let seed = std::cell::Cell::new(500u64);
        let next_seed = || {
            let next = seed.get() + 1;
            seed.set(next);
            next
        };
        let mk_linear = |in_f: usize, out_f: usize| -> LinearProj {
            let w = det_bf16(&[out_f as i64, in_f as i64], next_seed(), 0.08);
            LinearProj::Standard(Linear::from_weights(&w, None).unwrap())
        };
        let mk_norm = |size: usize| -> RMSNorm {
            let w = MxArray::ones(&[size as i64], Some(DType::BFloat16)).unwrap();
            RMSNorm::from_weight(&w, Some(config.rms_norm_eps)).unwrap()
        };
        let mk_embed = |rows: usize, width: usize| -> Embedding {
            let w = det_bf16(&[rows as i64, width as i64], next_seed(), 0.25);
            Embedding::from_weight(&w).unwrap()
        };
        let mk_conv = || -> GroupedDynamicCausalConv {
            let groups = config.hidden_size / config.conv_group_size;
            GroupedDynamicCausalConv {
                base_kernel: det_bf16(
                    &[2, config.conv_kernel_size as i64, config.hidden_size as i64],
                    next_seed(),
                    0.15,
                ),
                kernel_projection: mk_linear(
                    config.hidden_size,
                    2 * config.conv_kernel_size * groups,
                ),
                kernel_size: config.conv_kernel_size,
                group_size: config.conv_group_size,
            }
        };
        let attention = DFlash2Attention {
            tensor_attention_enabled: true,
            q_proj: mk_linear(
                config.hidden_size,
                config.num_attention_heads * config.head_dim,
            ),
            k_proj: mk_linear(
                config.hidden_size,
                config.num_key_value_heads * config.head_dim,
            ),
            v_proj: mk_linear(
                config.hidden_size,
                config.num_key_value_heads * config.head_dim,
            ),
            o_proj: mk_linear(
                config.num_attention_heads * config.head_dim,
                config.hidden_size,
            ),
            qkv_proj: None,
            q_norm: mk_norm(config.head_dim),
            k_norm: mk_norm(config.head_dim),
            rope: mlx_core::nn::RoPE::new(
                config.head_dim as i32,
                Some(false),
                Some(config.rope_theta),
                None,
            ),
            num_heads: config.num_attention_heads as i64,
            num_kv_heads: config.num_key_value_heads as i64,
            head_dim: config.head_dim as i64,
        };
        let layer = DFlash2Layer {
            attention,
            mlp: DFlash2Mlp {
                gate_proj: mk_linear(config.hidden_size, config.intermediate_size),
                up_proj: mk_linear(config.hidden_size, config.intermediate_size),
                down_proj: mk_linear(config.intermediate_size, config.hidden_size),
                gate_up: None,
            },
            input_norm: mk_norm(config.hidden_size),
            post_attention_norm: mk_norm(config.hidden_size),
            attention_conv: mk_conv(),
            mlp_conv: mk_conv(),
        };
        DFlash2Model {
            execution_policy: DraftExecutionPolicy::from_values(Some("1"), Some("1")),
            compiled: CompiledDraft::default(),
            fc: mk_linear(
                config.hidden_size * config.target_layers.len(),
                config.hidden_size,
            ),
            hidden_norm: mk_norm(config.hidden_size),
            layers: vec![layer],
            norm: mk_norm(config.hidden_size),
            selector: CandidateSelector {
                predecessor_codebook: mk_embed(config.vocab_size, config.selector_rank),
                successor_codebook: mk_embed(config.vocab_size, config.selector_rank),
                hidden_projection: mk_linear(config.hidden_size, config.selector_rank),
                top_k: config.selector_top_k,
                rank: config.selector_rank,
                vocab_size: config.vocab_size,
                valid_vocab_size: None,
                post_softcap: None,
            },
            mask_embedding: None,
            context_kv: None,
            fusion_fingerprint_32: std::sync::OnceLock::new(),
            config,
            weight_bytes: 0,
        }
    }

    /// Regression test for guard-ring wraparound around Metal NAX draft
    /// attention's 2,112-row limit:
    /// 1. Production guarded ring (`DRAFT_RING_GUARD_SLOTS = 16`, `slots = 2072`,
    ///    post-wrap `key_len = 2080 <= 2112`): BOTH solo and batched compiled
    ///    bodies stay on the single Metal NAX graph (`traces == 1`) across
    ///    wraparound with zero SDPA fallback and exact eager parity.
    /// 2. Wider ring (`guard_slots = 64`, `slots = 2120`, post-wrap
    ///    `key_len = 2128 > 2112`): BOTH solo and batched switch compiled keys
    ///    cleanly (`traces: 1 -> 2`) without replaying a Metal NAX tape past
    ///    2,112 rows, preserve eager parity, and reuse the post-wrap tape.
    #[test]
    fn compiled_solo_and_batched_guarded_ring_crosses_2056_nax_limit_without_replay_error() {
        if unsafe { sys::mlx_default_device() } != 1 {
            return;
        }
        let model = build_one_layer_nax_geometry_dflash2();
        let h = model.config.hidden_size as i64;
        let rows = model.config.block_size as i64 + 1;

        let append_rows = |cache: &mut DFlash2ContextCache, count: usize, seed: u64| {
            let base = cache.logical_len();
            let fused = det_bf16(&[1, count as i64, h], seed, 0.2);
            let toks: Vec<u32> = (0..count)
                .map(|i| ((base as usize + i + 1) % model.config.vocab_size) as u32)
                .collect();
            cache.append(&model, &fused, base, &toks).unwrap();
            cache.eval().unwrap();
        };

        // Materialize all synthetic body weights via one tiny eager forward.
        {
            let mut warm =
                DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
            append_rows(&mut warm, 8, 10_000);
            let emb = det_bf16(&[1, rows, h], 10_001, 0.25);
            let out = model
                .forward_embedded(&emb, warm.logical_len(), &mut warm)
                .unwrap();
            out.eval();
        }
        assert!(model.body_weights_materialized());

        // --- Part 1a: Production guarded ring (`DRAFT_RING_GUARD_SLOTS = 16`) stays on
        // Metal NAX past physical wraparound (`2055 -> 2080 <= 2112`) with 1 trace ---
        model.invalidate_compiled();
        model.compiled.traces.store(0, Ordering::Relaxed);
        let mut eager_prod =
            DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
        let mut comp_prod =
            DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
        assert_eq!(
            comp_prod.layers[0].slots(),
            2048 + 8 + DRAFT_RING_GUARD_SLOTS as i64
        );

        append_rows(&mut eager_prod, 2048, 11_000);
        append_rows(&mut comp_prod, 2048, 11_000);
        assert!(!comp_prod.layers[0].wrapped());
        let (from0, to0) = comp_prod.layers[0].block_range(rows).unwrap().unwrap();
        assert_eq!(to0 - from0, 2055, "pre-wrap masked key_len must be <= 2112");

        let emb_p0 = det_bf16(&[1, rows, h], 11_100, 0.25);
        let e_p0 = model
            .forward_embedded(&emb_p0, eager_prod.logical_len(), &mut eager_prod)
            .unwrap();
        let c_p0 = model
            .forward_embedded_compiled(&emb_p0, &mut comp_prod)
            .unwrap()
            .expect("solo pre-wrap compiled body must engage");
        e_p0.eval();
        c_p0.eval();
        assert_close_f32(&e_p0, &c_p0, 5e-2, "solo prod pre-wrap (2055) parity");
        assert_eq!(model.compiled.traces.load(Ordering::Relaxed), 1);

        append_rows(&mut eager_prod, 28, 11_200);
        append_rows(&mut comp_prod, 28, 11_200);
        assert!(comp_prod.layers[0].wrapped());
        let (from1, to1) = comp_prod.layers[0].block_range(rows).unwrap().unwrap();
        assert_eq!(
            to1 - from1,
            2080,
            "production post-wrap guarded key_len must be 2080 (<= 2112 NAX cap)"
        );

        let emb_p1 = det_bf16(&[1, rows, h], 11_300, 0.25);
        let e_p1 = model
            .forward_embedded(&emb_p1, eager_prod.logical_len(), &mut eager_prod)
            .unwrap();
        let c_p1 = model
            .forward_embedded_compiled(&emb_p1, &mut comp_prod)
            .unwrap()
            .expect("solo prod post-wrap compiled body must reuse Metal NAX graph");
        e_p1.eval();
        c_p1.eval();
        assert_close_f32(&e_p1, &c_p1, 5e-2, "solo prod post-wrap (2080 NAX) parity");
        assert_eq!(
            model.compiled.traces.load(Ordering::Relaxed),
            1,
            "production 2072-slot guarded ring must stay on Metal NAX past wraparound (zero retrace)"
        );

        // --- Part 1b: Solo `forward_embedded_compiled` crossing 2055 -> 2128 (> 2112) ---
        const WIDE_GUARD_SLOTS: usize = 64;
        model.invalidate_compiled();
        model.compiled.traces.store(0, Ordering::Relaxed);
        let mut eager_solo =
            DFlash2ContextCache::new_with_guard_slots(&model.config, WIDE_GUARD_SLOTS);
        let mut comp_solo =
            DFlash2ContextCache::new_with_guard_slots(&model.config, WIDE_GUARD_SLOTS);
        assert_eq!(
            comp_solo.layers[0].slots(),
            2048 + 8 + WIDE_GUARD_SLOTS as i64
        );

        // Pre-wrap masked state (`start=1, end=2048`, `key_len = 2055 <= 2112`).
        append_rows(&mut eager_solo, 2048, 11_000);
        append_rows(&mut comp_solo, 2048, 11_000);
        assert!(!comp_solo.layers[0].wrapped());
        let (from0, to0) = comp_solo.layers[0].block_range(rows).unwrap().unwrap();
        assert_eq!(to0 - from0, 2055, "pre-wrap masked key_len must be <= 2112");

        let emb_s0 = det_bf16(&[1, rows, h], 11_100, 0.25);
        let e_s0 = model
            .forward_embedded(&emb_s0, eager_solo.logical_len(), &mut eager_solo)
            .unwrap();
        let c_s0 = model
            .forward_embedded_compiled(&emb_s0, &mut comp_solo)
            .unwrap()
            .expect("solo pre-wrap compiled body must engage");
        e_s0.eval();
        c_s0.eval();
        assert_close_f32(&e_s0, &c_s0, 5e-2, "solo pre-wrap (<=2112) parity");
        assert_eq!(model.compiled.traces.load(Ordering::Relaxed), 1);

        // Cross physical wraparound (`end = 2124 > slots = 2120`, `key_len = 2128 > 2112`).
        append_rows(&mut eager_solo, 76, 11_200);
        append_rows(&mut comp_solo, 76, 11_200);
        assert!(comp_solo.layers[0].wrapped());
        let (from1, to1) = comp_solo.layers[0].block_range(rows).unwrap().unwrap();
        assert_eq!(
            to1 - from1,
            2128,
            "wide post-wrap guarded key_len must be > 2112"
        );

        let emb_s1 = det_bf16(&[1, rows, h], 11_300, 0.25);
        let e_s1 = model
            .forward_embedded(&emb_s1, eager_solo.logical_len(), &mut eager_solo)
            .unwrap();
        let c_s1 = model
            .forward_embedded_compiled(&emb_s1, &mut comp_solo)
            .unwrap()
            .expect("solo post-wrap compiled body must engage on distinct key");
        e_s1.eval();
        c_s1.eval();
        assert_close_f32(&e_s1, &c_s1, 5e-2, "solo post-wrap (>2112) parity");
        assert_eq!(
            model.compiled.traces.load(Ordering::Relaxed),
            2,
            "crossing 2112 key rows must trace a distinct SDPA graph instead of replaying NAX"
        );

        // Subsequent wrapped wave reuses the post-wrap graph with zero recompilation.
        append_rows(&mut eager_solo, 4, 11_400);
        append_rows(&mut comp_solo, 4, 11_400);
        let emb_s2 = det_bf16(&[1, rows, h], 11_500, 0.25);
        let e_s2 = model
            .forward_embedded(&emb_s2, eager_solo.logical_len(), &mut eager_solo)
            .unwrap();
        let c_s2 = model
            .forward_embedded_compiled(&emb_s2, &mut comp_solo)
            .unwrap()
            .expect("solo wrapped replay must engage");
        e_s2.eval();
        c_s2.eval();
        assert_close_f32(&e_s2, &c_s2, 5e-2, "solo post-wrap replay parity");
        assert_eq!(model.compiled.traces.load(Ordering::Relaxed), 2);

        // --- Part 2: Batched `forward_embedded_compiled_batched` (N=2) crossing 2055 -> 2128 ---
        model.invalidate_compiled();
        model.compiled.traces.store(0, Ordering::Relaxed);
        let mut eager_bat = [
            DFlash2ContextCache::new_with_guard_slots(&model.config, WIDE_GUARD_SLOTS),
            DFlash2ContextCache::new_with_guard_slots(&model.config, WIDE_GUARD_SLOTS),
        ];
        let mut comp_bat = [
            DFlash2ContextCache::new_with_guard_slots(&model.config, WIDE_GUARD_SLOTS),
            DFlash2ContextCache::new_with_guard_slots(&model.config, WIDE_GUARD_SLOTS),
        ];
        // Lane 0 stays short & unmasked (`key_len = 24 <= 2112`); lane 1 sits at
        // pre-wrap masked boundary (`key_len = 2055 <= 2112`, `mask_bitmask = 0b10`).
        append_rows(&mut eager_bat[0], 16, 12_000);
        append_rows(&mut comp_bat[0], 16, 12_000);
        append_rows(&mut eager_bat[1], 2048, 12_001);
        append_rows(&mut comp_bat[1], 2048, 12_001);

        let emb_b0 = det_bf16(&[2, rows, h], 12_100, 0.25);
        let e_b0 = {
            let mut refs: Vec<&mut DFlash2ContextCache> = eager_bat.iter_mut().collect();
            model.forward_embedded_batched(&emb_b0, &mut refs).unwrap()
        };
        let c_b0 = {
            let mut refs: Vec<&mut DFlash2ContextCache> = comp_bat.iter_mut().collect();
            model
                .forward_embedded_compiled_batched(&emb_b0, &mut refs)
                .unwrap()
                .expect("batched pre-wrap compiled body must engage")
        };
        e_b0.eval();
        c_b0.eval();
        assert_close_f32(&e_b0, &c_b0, 5e-2, "batched pre-wrap (<=2112) parity");
        assert_eq!(model.compiled.traces.load(Ordering::Relaxed), 1);

        // Wrap lane 1 past 2120 (`key_len = 2128 > 2112`): `mask_bitmask` stays
        // `0b10` while `nax_bitmask` changes `0b11 -> 0b01`.
        append_rows(&mut eager_bat[1], 76, 12_200);
        append_rows(&mut comp_bat[1], 76, 12_200);
        assert!(comp_bat[1].layers[0].wrapped());

        let emb_b1 = det_bf16(&[2, rows, h], 12_300, 0.25);
        let e_b1 = {
            let mut refs: Vec<&mut DFlash2ContextCache> = eager_bat.iter_mut().collect();
            model.forward_embedded_batched(&emb_b1, &mut refs).unwrap()
        };
        let c_b1 = {
            let mut refs: Vec<&mut DFlash2ContextCache> = comp_bat.iter_mut().collect();
            model
                .forward_embedded_compiled_batched(&emb_b1, &mut refs)
                .unwrap()
                .expect("batched post-wrap compiled body must engage on distinct nax_bitmask")
        };
        e_b1.eval();
        c_b1.eval();
        assert_close_f32(&e_b1, &c_b1, 5e-2, "batched post-wrap (>2112) parity");
        assert_eq!(
            model.compiled.traces.load(Ordering::Relaxed),
            2,
            "lane 1 crossing 2112 key rows must trace a distinct graph even with identical mask_bitmask"
        );

        // Grow both lanes while preserving `(mask_bitmask = 0b10, nax_bitmask = 0b01)`:
        // shapeless reuse must trigger zero additional traces.
        append_rows(&mut eager_bat[0], 4, 12_400);
        append_rows(&mut comp_bat[0], 4, 12_400);
        append_rows(&mut eager_bat[1], 4, 12_401);
        append_rows(&mut comp_bat[1], 4, 12_401);
        let emb_b2 = det_bf16(&[2, rows, h], 12_500, 0.25);
        let e_b2 = {
            let mut refs: Vec<&mut DFlash2ContextCache> = eager_bat.iter_mut().collect();
            model.forward_embedded_batched(&emb_b2, &mut refs).unwrap()
        };
        let c_b2 = {
            let mut refs: Vec<&mut DFlash2ContextCache> = comp_bat.iter_mut().collect();
            model
                .forward_embedded_compiled_batched(&emb_b2, &mut refs)
                .unwrap()
                .expect("batched wrapped replay must engage")
        };
        e_b2.eval();
        c_b2.eval();
        assert_close_f32(&e_b2, &c_b2, 5e-2, "batched post-wrap replay parity");
        assert_eq!(model.compiled.traces.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn fuse_context_batched_matches_per_lane_fuse_context() {
        let (model, _) = build_two_layer_dense_dflash2(true);
        let h = model.config.hidden_size as i64;
        let row_lens = [1usize, 3, 2, 5];

        for n in 1..=4usize {
            let mut per_lane_taps: Vec<[MxArray; 2]> = Vec::with_capacity(n);
            let mut per_lane_ref = Vec::with_capacity(n);
            for (lane_idx, &rows) in row_lens[..n].iter().enumerate() {
                let t0 = det_bf16(&[1, rows as i64, h], 30_000 + (lane_idx as u64) * 10, 0.35);
                let t1 = det_bf16(&[1, rows as i64, h], 30_001 + (lane_idx as u64) * 10, 0.35);
                per_lane_ref.push(model.fuse_context(&[t0.clone(), t1.clone()]).unwrap());
                per_lane_taps.push([t0, t1]);
            }
            let lane_slices: Vec<&[MxArray]> = per_lane_taps.iter().map(|t| t.as_slice()).collect();
            let batched = model.fuse_context_batched(&lane_slices).unwrap();
            let expected =
                MxArray::concatenate_many(per_lane_ref.iter().collect(), Some(1)).unwrap();
            batched.eval();
            expected.eval();
            assert_close_f32(
                &batched,
                &expected,
                2e-2,
                &format!("fuse_context_batched N={n}"),
            );
        }
    }

    #[test]
    fn batched_dflash2_mixed_wide_vocab_and_anchor_only_embed() {
        struct RecordingTargetView<'a> {
            embedding: &'a Embedding,
            embed_calls: Vec<(Vec<i64>, Vec<i32>)>,
        }
        impl DFlash2TargetView for RecordingTargetView<'_> {
            fn embed(&mut self, block: &MxArray, ids: &[i32]) -> Result<MxArray> {
                self.embed_calls
                    .push((block.shape()?.as_ref().to_vec(), ids.to_vec()));
                self.embedding.forward(block)
            }
            fn logits(&mut self, hidden: &MxArray) -> Result<MxArray> {
                self.embedding.as_linear(hidden)
            }
            fn traced(&self) -> Option<(&Embedding, Option<&LinearProj>)> {
                None
            }
        }

        let (mut model, target_embed) = build_two_layer_dense_dflash2(true);
        let layout = spanned_head::SpannedVocabLayout {
            vocab_size: 32,
            valid_vocab_size: 32,
            low_end: 16,
            high_start: 24,
            tail_tile_start: 24,
            tail_tile_end: 32,
            tail_skip_front: 0,
            tail_keep_end: 8,
            id_shift: 8,
        };
        model.compiled.spanned_layout_override = Some(layout);
        model.compiled.spanned_sliding_window = true;
        model.compiled.draft_af4g64_opt_in = true;

        let h = model.config.hidden_size as i64;
        let block_len = model.config.block_size;

        // Lane 0 is narrow (tokens in [0..16), anchor=5), lane 1 is wide (anchor=18 in [16..24)).
        let mut seq_caches = [
            DFlash2ContextCache::new(&model.config),
            DFlash2ContextCache::new(&model.config),
        ];
        let mut bat_caches = [
            DFlash2ContextCache::new(&model.config),
            DFlash2ContextCache::new(&model.config),
        ];
        for (idx, tokens) in [vec![1u32, 2, 3], vec![4u32, 17, 6, 7]]
            .into_iter()
            .enumerate()
        {
            let t0 = det_bf16(&[1, tokens.len() as i64, h], 40_000 + idx as u64 * 10, 0.3);
            let t1 = det_bf16(&[1, tokens.len() as i64, h], 40_001 + idx as u64 * 10, 0.3);
            let fused = model.fuse_context(&[t0, t1]).unwrap();
            seq_caches[idx].append(&model, &fused, 0, &tokens).unwrap();
            bat_caches[idx].append(&model, &fused, 0, &tokens).unwrap();
        }
        let anchors = [5u32, 18u32];
        assert!(!model.context_wide_vocab(&bat_caches[0], anchors[0]));
        assert!(model.context_wide_vocab(&bat_caches[1], anchors[1]));

        let mut bat_view = RecordingTargetView {
            embedding: &target_embed,
            embed_calls: Vec::new(),
        };
        let mut rngs_owned = [rand::rng(), rand::rng()];
        let mut rng_refs: Vec<&mut dyn Rng> =
            rngs_owned.iter_mut().map(|r| r as &mut dyn Rng).collect();
        let mut batch_lanes: Vec<DFlash2BatchProposalLane<'_>> = bat_caches
            .iter_mut()
            .enumerate()
            .map(|(i, ctx)| DFlash2BatchProposalLane {
                context: ctx,
                anchor: anchors[i],
                temperature: 0.0,
                device_path: false,
                want_confidence: false,
            })
            .collect();
        let bat_out =
            model.propose_with_batched(&mut bat_view, &mut batch_lanes, &mut rng_refs, block_len);

        // Must stay batched (1 embed call, NOT 2 per-lane fallback calls!) and
        // embed ONLY the 2 anchor IDs (`[2, 1]`) since `mask_embedding.is_some()`.
        assert_eq!(
            bat_view.embed_calls,
            vec![(vec![2, 1], vec![5, 18])],
            "mixed wide_vocab wave must stay batched and embed only [N, 1] anchors"
        );
        // Per-lane `context_wide_vocab` state must stay isolated (lane 0 still narrow).
        assert!(!model.context_wide_vocab(&bat_caches[0], anchors[0]));
        assert!(model.context_wide_vocab(&bat_caches[1], anchors[1]));

        let mut seq_view = DenseTargetView {
            embedding: &target_embed,
            lm_head: None,
        };
        for (i, res) in bat_out.into_iter().enumerate() {
            let (bat_path, _, _) = res.unwrap();
            let mut rng = rand::rng();
            let (seq_path, _) = model
                .propose_with(
                    &mut seq_view,
                    &mut seq_caches[i],
                    anchors[i],
                    block_len,
                    0.0,
                    false,
                    None,
                    &mut rng,
                )
                .unwrap();
            assert_eq!(
                path_to_ids(bat_path),
                path_to_ids(seq_path),
                "mixed wide_vocab batched lane {i} must match sequential proposal"
            );
        }

        // Without `mask_embedding`, `embed` receives full `[N, 1 + block_len]` ids.
        let (no_mask_model, no_mask_embed) = build_two_layer_dense_dflash2(false);
        let mut nm_caches = [
            DFlash2ContextCache::new(&no_mask_model.config),
            DFlash2ContextCache::new(&no_mask_model.config),
        ];
        let mut nm_view = RecordingTargetView {
            embedding: &no_mask_embed,
            embed_calls: Vec::new(),
        };
        let mut nm_rngs = [rand::rng(), rand::rng()];
        let mut nm_rng_refs: Vec<&mut dyn Rng> =
            nm_rngs.iter_mut().map(|r| r as &mut dyn Rng).collect();
        let mut nm_lanes: Vec<DFlash2BatchProposalLane<'_>> = nm_caches
            .iter_mut()
            .enumerate()
            .map(|(i, ctx)| DFlash2BatchProposalLane {
                context: ctx,
                anchor: anchors[i],
                temperature: 0.0,
                device_path: false,
                want_confidence: false,
            })
            .collect();
        let nm_out = no_mask_model.propose_with_batched(
            &mut nm_view,
            &mut nm_lanes,
            &mut nm_rng_refs,
            block_len,
        );
        for res in nm_out {
            res.unwrap();
        }
        assert_eq!(nm_view.embed_calls.len(), 1);
        assert_eq!(nm_view.embed_calls[0].0, vec![2, (block_len + 1) as i64]);
    }
}
