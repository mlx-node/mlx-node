pub(crate) use mlx_core::models::qwen3_5::dflash2::cache::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::MxArray;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::QuantizedLinear;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::DFlash2Model;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::config::DFlash2Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::layers::{
    SlidingMaskMemo, memo_ring_mask, memo_sliding_mask,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::spanned_head::is_wide_vocab_token_for;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;

mod rollback_tests {
    use super::*;
    use mlx_core::array::DType;
    use mlx_core::models::quantized_linear::LinearProj;
    use mlx_core::models::qwen3_5::dflash2::compiled::CompiledDraft;
    use mlx_core::models::qwen3_5::dflash2::config::DraftExecutionPolicy;
    use mlx_core::models::qwen3_5::dflash2::layers::{
        DFlash2Attention, DFlash2Layer, DFlash2Mlp, GroupedDynamicCausalConv,
    };
    use mlx_core::models::qwen3_5::dflash2::selector::CandidateSelector;
    use mlx_core::nn::{Embedding, Linear, RMSNorm, RoPE};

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

    fn build_two_layer_wrap_model(sliding_window: usize) -> DFlash2Model {
        let hidden = 32usize;
        let head_dim = 8usize;
        let num_heads = 2usize;
        let num_kv_heads = 2usize;
        let intermediate = 64usize;
        let config = DFlash2Config {
            block_size: 7,
            mask_token_id: 0,
            target_layers: vec![0, 1],
            target_num_layers: Some(2),
            hidden_size: hidden,
            intermediate_size: intermediate,
            num_hidden_layers: 2,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            vocab_size: 32,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 128,
            sliding_window,
            is_causal: false,
            conv_group_size: head_dim,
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
        let execution_policy = DraftExecutionPolicy::capture();
        let seed = std::cell::Cell::new(100u64);
        let next_seed = || {
            let next = seed.get() + 1;
            seed.set(next);
            next
        };
        let linear = |input: usize, output: usize| -> LinearProj {
            let mut layer = Linear::new(input as u32, output as u32, Some(false)).unwrap();
            layer
                .set_weight(&det_bf16(&[output as i64, input as i64], next_seed(), 0.25))
                .unwrap();
            LinearProj::Standard(layer)
        };
        let norm = |size: usize| -> RMSNorm {
            let mut layer = RMSNorm::new(size as u32, Some(config.rms_norm_eps)).unwrap();
            layer
                .set_weight(&MxArray::ones(&[size as i64], Some(DType::BFloat16)).unwrap())
                .unwrap();
            layer
        };
        let embedding = |rows: usize, width: usize| -> Embedding {
            let mut layer = Embedding::new(rows as u32, width as u32).unwrap();
            layer
                .load_weight(&det_bf16(&[rows as i64, width as i64], next_seed(), 0.25))
                .unwrap();
            layer
        };
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            let attention = DFlash2Attention {
                tensor_attention_enabled: execution_policy.tensor_attention(),
                q_proj: linear(hidden, num_heads * head_dim),
                k_proj: linear(hidden, num_kv_heads * head_dim),
                v_proj: linear(hidden, num_kv_heads * head_dim),
                o_proj: linear(num_heads * head_dim, hidden),
                qkv_proj: None,
                q_norm: norm(head_dim),
                k_norm: norm(head_dim),
                rope: RoPE::new(head_dim as i32, Some(false), Some(config.rope_theta), None),
                num_heads: num_heads as i64,
                num_kv_heads: num_kv_heads as i64,
                head_dim: head_dim as i64,
            };
            let mlp = DFlash2Mlp {
                gate_proj: linear(hidden, intermediate),
                up_proj: linear(hidden, intermediate),
                down_proj: linear(intermediate, hidden),
                gate_up: None,
            };
            let attention_conv = GroupedDynamicCausalConv {
                base_kernel: det_bf16(&[2, 2, hidden as i64], next_seed(), 0.25),
                kernel_projection: linear(hidden, 2 * 2 * (hidden / head_dim)),
                kernel_size: 2,
                group_size: head_dim,
            };
            let mlp_conv = GroupedDynamicCausalConv {
                base_kernel: det_bf16(&[2, 2, hidden as i64], next_seed(), 0.25),
                kernel_projection: linear(hidden, 2 * 2 * (hidden / head_dim)),
                kernel_size: 2,
                group_size: head_dim,
            };
            layers.push(DFlash2Layer {
                attention,
                mlp,
                input_norm: norm(hidden),
                post_attention_norm: norm(hidden),
                attention_conv,
                mlp_conv,
            });
        }
        DFlash2Model {
            execution_policy,
            fc: linear(hidden * config.target_layers.len(), hidden),
            hidden_norm: norm(hidden),
            norm: norm(hidden),
            selector: CandidateSelector {
                predecessor_codebook: embedding(config.vocab_size, config.selector_rank),
                successor_codebook: embedding(config.vocab_size, config.selector_rank),
                hidden_projection: linear(hidden, config.selector_rank),
                top_k: config.selector_top_k,
                rank: config.selector_rank,
                vocab_size: config.vocab_size,
                valid_vocab_size: config.valid_vocab_size,
                post_softcap: config.post_edge_softcap(),
            },
            mask_embedding: None,
            layers,
            config,
            weight_bytes: 0,
            context_kv: None,
            fusion_fingerprint_32: std::sync::OnceLock::new(),
            compiled: CompiledDraft::default(),
        }
    }

    fn bf16_bits(arr: &MxArray) -> Vec<u16> {
        arr.eval();
        arr.to_uint16_native().unwrap().to_vec()
    }

    fn assert_caches_bit_exact(
        got: &DFlash2ContextCache,
        oracle: &DFlash2ContextCache,
        label: &str,
    ) {
        assert_eq!(got.logical_len, oracle.logical_len, "{label}: logical_len");
        assert_eq!(got.kv_end, oracle.kv_end, "{label}: kv_end");
        assert_eq!(
            got.token_history, oracle.token_history,
            "{label}: token_history"
        );
        assert_eq!(got.wide_vocab, oracle.wide_vocab, "{label}: wide_vocab");
        assert_eq!(
            got.layers.len(),
            oracle.layers.len(),
            "{label}: layer count"
        );
        let got_views = got.window_views();
        let oracle_views = oracle.window_views();
        for (layer, ((gw, ow), (gv, ov))) in got
            .layers
            .iter()
            .zip(&oracle.layers)
            .zip(got_views.iter().zip(&oracle_views))
            .enumerate()
        {
            assert_eq!(
                (gw.start, gw.end),
                (ow.start, ow.end),
                "{label} layer {layer}: (start, end)"
            );
            let (gk, gv_arr) = gv.as_ref().expect("restored view present");
            let (ok, ov_arr) = ov.as_ref().expect("oracle view present");
            assert_eq!(
                gk.shape().unwrap().as_ref(),
                ok.shape().unwrap().as_ref(),
                "{label} layer {layer}: K shape"
            );
            assert_eq!(
                gv_arr.shape().unwrap().as_ref(),
                ov_arr.shape().unwrap().as_ref(),
                "{label} layer {layer}: V shape"
            );
            assert_eq!(
                bf16_bits(gk),
                bf16_bits(ok),
                "{label} layer {layer}: K bits must match untouched oracle bit-for-bit"
            );
            assert_eq!(
                bf16_bits(gv_arr),
                bf16_bits(ov_arr),
                "{label} layer {layer}: V bits must match untouched oracle bit-for-bit"
            );
        }
    }

    /// Production rollback path across a wrapped ring (`end > slots`) where
    /// `append_batched` writes `>= 2` rows crossing the `slots - 1 -> 0` ring
    /// boundary AND executes on GPU (mutating the shared ring buffers in place).
    /// Restoring the rollback must recover every single K and V bit of every
    /// layer identically to an untouched oracle.
    #[test]
    fn rollback_wrapped_ring_across_boundary_restores_gpu_overwritten_kv_bit_exact() {
        let model = build_two_layer_wrap_model(8);
        let hidden = model.config.hidden_size as i64;
        let mut cache = DFlash2ContextCache::new(&model.config);
        let mut oracle = DFlash2ContextCache::new(&model.config);
        let mut peer = DFlash2ContextCache::new(&model.config);

        // Fill `cache` and `oracle` to logical_len = 13 on an 8-slot ring:
        // wrapped (`end = 13 > slots = 8`), live logical positions `[6, 13)`
        // occupy ring slots `{6, 7, 0, 1, 2, 3, 4}` (dead slot is `5`).
        let mut pos = 0i32;
        for (step, chunk) in [5usize, 4, 4].into_iter().enumerate() {
            let fused = det_bf16(&[1, chunk as i64, hidden], 1000 + step as u64, 0.5);
            let toks: Vec<u32> = (0..chunk)
                .map(|i| 1 + ((pos as usize + i) % 15) as u32)
                .collect();
            cache.append(&model, &fused, pos, &toks).unwrap();
            oracle.append(&model, &fused, pos, &toks).unwrap();
            pos += chunk as i32;
        }
        let peer_init = det_bf16(&[1, 3, hidden], 2000, 0.5);
        peer.append(&model, &peer_init, 0, &[2, 3, 4]).unwrap();

        cache.eval().unwrap();
        oracle.eval().unwrap();
        peer.eval().unwrap();
        assert!(
            cache.layers[0].wrapped(),
            "ring must be wrapped (end > slots)"
        );
        assert_eq!((cache.layers[0].start, cache.layers[0].end), (6, 13));
        assert_caches_bit_exact(&cache, &oracle, "pre-append baseline");

        // Append 4 rows at base = 13: writes slots 5 (dead), 6 (live), 7 (live),
        // and wraps across `slots - 1 -> 0` to overwrite slot 0 (live).
        let append_rows = 4usize;
        let rollback = cache.snapshot_for_append(append_rows).unwrap();
        for (l, layer_rb) in rollback.layers.iter().enumerate() {
            let ranges: Vec<(i64, i64)> = layer_rb
                .saved_segments
                .iter()
                .map(|(lo, k, _)| (*lo, *lo + k.shape_at(2).unwrap()))
                .collect();
            assert_eq!(
                ranges,
                vec![(6, 8), (0, 1)],
                "layer {l}: must snapshot exact overwritten live slot ranges across wrap boundary"
            );
        }

        let new_cache_fused = det_bf16(&[1, append_rows as i64, hidden], 3001, 2.0);
        let new_peer_fused = det_bf16(&[1, 2, hidden], 3002, 2.0);
        let fused_all =
            MxArray::concatenate_many(vec![&new_cache_fused, &new_peer_fused], Some(1)).unwrap();
        let new_cache_toks = [10u32, 11, 12, 13];
        let new_peer_toks = [5u32, 6];
        DFlash2ContextCache::append_batched(
            &model,
            &fused_all,
            &mut [(&mut cache, &new_cache_toks), (&mut peer, &new_peer_toks)],
        )
        .unwrap();

        // Eagerly evaluate the appended ring buffers on GPU so in-place
        // `mlx_kv_store_rows` actually overwrites the shared GPU storage.
        cache.eval().unwrap();
        assert_eq!(cache.logical_len(), 17);
        let overwritten_k = bf16_bits(&cache.window_views()[0].as_ref().unwrap().0);
        let oracle_k = bf16_bits(&oracle.window_views()[0].as_ref().unwrap().0);
        assert_ne!(
            overwritten_k, oracle_k,
            "GPU-evaluated append_batched must have mutated live ring buffer in place"
        );

        // Restore via production rollback path and verify bit-exact equality.
        cache.restore_append_rollback(rollback).unwrap();
        assert_caches_bit_exact(&cache, &oracle, "post-rollback wrapped boundary");

        // Subsequent append on the restored cache must stay bit-exact with oracle.
        let follow_fused = det_bf16(&[1, 3, hidden], 4001, 0.75);
        let follow_toks = [7u32, 8, 9];
        cache
            .append(&model, &follow_fused, 13, &follow_toks)
            .unwrap();
        oracle
            .append(&model, &follow_fused, 13, &follow_toks)
            .unwrap();
        cache.eval().unwrap();
        oracle.eval().unwrap();
        assert_caches_bit_exact(&cache, &oracle, "post-rollback subsequent append");
    }

    /// Verifies both the zero-copy non-wrapping fast path (`saved_segments`
    /// empty) and the first-wrap transition (`end == slots - 1` -> wrapped)
    /// under GPU-evaluated `append_batched` + `restore_append_rollback`.
    #[test]
    fn rollback_pre_wrap_and_first_wrap_boundary_are_exact() {
        let model = build_two_layer_wrap_model(8);
        let hidden = model.config.hidden_size as i64;
        let mut cache = DFlash2ContextCache::new(&model.config);
        let mut oracle = DFlash2ContextCache::new(&model.config);
        let mut peer = DFlash2ContextCache::new(&model.config);

        // 1. Non-wrapping fast path: logical_len = 3, append 3 -> writes dead slots [3, 6).
        let init_fused = det_bf16(&[1, 3, hidden], 5001, 0.5);
        cache.append(&model, &init_fused, 0, &[1, 2, 3]).unwrap();
        oracle.append(&model, &init_fused, 0, &[1, 2, 3]).unwrap();
        peer.append(&model, &init_fused, 0, &[1, 2, 3]).unwrap();
        cache.eval().unwrap();
        oracle.eval().unwrap();
        peer.eval().unwrap();

        let rb_nowrap = cache.snapshot_for_append(3).unwrap();
        assert!(
            rb_nowrap.layers.iter().all(|l| l.saved_segments.is_empty()),
            "non-wrapping append must not copy any ring rows"
        );
        let add_a = det_bf16(&[1, 3, hidden], 5002, 1.5);
        let add_p = det_bf16(&[1, 2, hidden], 5003, 1.5);
        let fused_all = MxArray::concatenate_many(vec![&add_a, &add_p], Some(1)).unwrap();
        DFlash2ContextCache::append_batched(
            &model,
            &fused_all,
            &mut [(&mut cache, &[4, 5, 6]), (&mut peer, &[4, 5])],
        )
        .unwrap();
        cache.eval().unwrap();
        cache.restore_append_rollback(rb_nowrap).unwrap();
        assert_caches_bit_exact(&cache, &oracle, "post-rollback non-wrapping fast path");

        // 2. First-wrap transition: advance to logical_len = 7 (live `[0, 7)`, dead slot `7`),
        // then append 3 rows writing dead slot `7` and wrapping to overwrite live slots `[0, 2)`.
        let fill4 = det_bf16(&[1, 4, hidden], 5004, 0.5);
        cache.append(&model, &fill4, 3, &[4, 5, 6, 7]).unwrap();
        oracle.append(&model, &fill4, 3, &[4, 5, 6, 7]).unwrap();
        cache.eval().unwrap();
        oracle.eval().unwrap();
        assert!(!cache.layers[0].wrapped());
        assert_eq!((cache.layers[0].start, cache.layers[0].end), (0, 7));

        let rb_first_wrap = cache.snapshot_for_append(3).unwrap();
        for layer_rb in &rb_first_wrap.layers {
            let ranges: Vec<(i64, i64)> = layer_rb
                .saved_segments
                .iter()
                .map(|(lo, k, _)| (*lo, *lo + k.shape_at(2).unwrap()))
                .collect();
            assert_eq!(ranges, vec![(0, 2)]);
        }
        let add_wrap = det_bf16(&[1, 3, hidden], 5005, 2.0);
        let fused_wrap = MxArray::concatenate_many(vec![&add_wrap, &add_p], Some(1)).unwrap();
        DFlash2ContextCache::append_batched(
            &model,
            &fused_wrap,
            &mut [(&mut cache, &[8, 9, 10]), (&mut peer, &[6, 7])],
        )
        .unwrap();
        cache.eval().unwrap();
        cache.restore_append_rollback(rb_first_wrap).unwrap();
        assert_caches_bit_exact(&cache, &oracle, "post-rollback first-wrap transition");
    }

    /// Multi-lane (4-lane) wrapped-ring rollback across distinct wrap
    /// boundaries: `snapshot_for_append_lazy` performs 0 GPU waits across all
    /// 4 lanes, `materialize_append_rollbacks` collapses all 4 wrapped lanes
    /// into ONE shared GPU wait (not 4), GPU-evaluated `append_batched`
    /// overwrites live ring storage in place on every lane, and
    /// `restore_append_rollback` recovers every K/V bit on every lane and layer
    /// identically to untouched oracles (under both default and generation
    /// streams).
    #[test]
    fn batched_wrapped_ring_rollback_materializes_in_one_eval_and_restores_all_lanes_bit_exact() {
        use mlx_core::stream::{Stream, StreamContext};

        for use_generation_stream in [false, true] {
            let _stream_ctx =
                use_generation_stream.then(|| StreamContext::new(Stream::generation()));
            let stream_label = if use_generation_stream {
                "generation-stream"
            } else {
                "default-stream"
            };
            let model = build_two_layer_wrap_model(8);
            let hidden = model.config.hidden_size as i64;

            // Four wrapped lanes at distinct ring offsets, each appending rows
            // that overwrite live slots across the `7 -> 0` wrap boundary:
            // - lane 0: len=13 (dead=5), append 4 -> writes 5,6,7,0 -> overwrites [6,8) & [0,1)
            // - lane 1: len=14 (dead=6), append 3 -> writes 6,7,0   -> overwrites [7,8) & [0,1)
            // - lane 2: len=15 (dead=7), append 4 -> writes 7,0,1,2 -> overwrites [0,3)
            // - lane 3: len=12 (dead=4), append 5 -> writes 4,5,6,7,0 -> overwrites [5,8) & [0,1)
            let lane_specs: [(Vec<usize>, usize, Vec<(i64, i64)>); 4] = [
                (vec![5, 4, 4], 4, vec![(6, 8), (0, 1)]),
                (vec![5, 5, 4], 3, vec![(7, 8), (0, 1)]),
                (vec![5, 5, 5], 4, vec![(0, 3)]),
                (vec![4, 4, 4], 5, vec![(5, 8), (0, 1)]),
            ];

            let mut lanes: Vec<DFlash2ContextCache> = (0..lane_specs.len())
                .map(|_| DFlash2ContextCache::new(&model.config))
                .collect();
            let mut oracles: Vec<DFlash2ContextCache> = (0..lane_specs.len())
                .map(|_| DFlash2ContextCache::new(&model.config))
                .collect();

            for (lane_idx, (chunks, _, _)) in lane_specs.iter().enumerate() {
                let mut pos = 0i32;
                for (step, &chunk) in chunks.iter().enumerate() {
                    let seed = 10_000 + (lane_idx as u64) * 100 + step as u64;
                    let fused = det_bf16(&[1, chunk as i64, hidden], seed, 0.5);
                    let toks: Vec<u32> = (0..chunk)
                        .map(|i| 1 + ((lane_idx * 7 + pos as usize + i) % 15) as u32)
                        .collect();
                    lanes[lane_idx].append(&model, &fused, pos, &toks).unwrap();
                    oracles[lane_idx]
                        .append(&model, &fused, pos, &toks)
                        .unwrap();
                    pos += chunk as i32;
                }
                lanes[lane_idx].eval().unwrap();
                oracles[lane_idx].eval().unwrap();
                assert!(
                    lanes[lane_idx].layers[0].wrapped(),
                    "{stream_label} lane {lane_idx}: must be wrapped before batch snapshot"
                );
                assert_caches_bit_exact(
                    &lanes[lane_idx],
                    &oracles[lane_idx],
                    &format!("{stream_label} lane {lane_idx} baseline"),
                );
            }

            // 1. Lazy snapshots across all 4 wrapped lanes perform ZERO waited evals.
            let _ = mlx_core::array::take_waited_evals();
            let mut rollbacks: Vec<DFlash2AppendRollback> = Vec::with_capacity(lanes.len());
            for (lane_idx, (_, append_rows, expected_ranges)) in lane_specs.iter().enumerate() {
                let rb = lanes[lane_idx]
                    .snapshot_for_append_lazy(*append_rows)
                    .unwrap();
                for (l, layer_rb) in rb.layers.iter().enumerate() {
                    let ranges: Vec<(i64, i64)> = layer_rb
                        .saved_segments
                        .iter()
                        .map(|(lo, k, _)| (*lo, *lo + k.shape_at(2).unwrap()))
                        .collect();
                    assert_eq!(
                        ranges, *expected_ranges,
                        "{stream_label} lane {lane_idx} layer {l}: overwritten ranges mismatch"
                    );
                }
                rollbacks.push(rb);
            }
            assert!(
                mlx_core::array::take_waited_evals().is_empty(),
                "{stream_label}: snapshot_for_append_lazy must not trigger any blocking eval"
            );

            // 2. One shared `materialize_append_rollbacks`: on CUDA, submits
            //    asynchronously (0 host waits, serialized by CUDA's FIFO default
            //    stream); on Metal/CPU, performs EXACTLY ONE waited eval.
            let rb_refs: Vec<&DFlash2AppendRollback> = rollbacks.iter().collect();
            DFlash2ContextCache::materialize_append_rollbacks(
                &rb_refs,
                "dflash2::snapshot_for_append_batch",
            )
            .unwrap();
            let expected_waits = if mlx_core::accelerator::cuda_ops_available() {
                Vec::new()
            } else {
                vec!["dflash2::snapshot_for_append_batch".to_string()]
            };
            assert_eq!(
                mlx_core::array::take_waited_evals(),
                expected_waits,
                "{stream_label}: 4 wrapped lanes must use 0 host waits on CUDA or ONE shared eval on Metal/CPU"
            );

            // 3. Evaluate `append_batched` across all 4 lanes so GPU storage is
            //    mutated in place on every lane.
            let new_fused: Vec<MxArray> = lane_specs
                .iter()
                .enumerate()
                .map(|(lane_idx, (_, append_rows, _))| {
                    det_bf16(
                        &[1, *append_rows as i64, hidden],
                        20_000 + lane_idx as u64,
                        2.5,
                    )
                })
                .collect();
            let fused_all = MxArray::concatenate_many(new_fused.iter().collect(), Some(1)).unwrap();
            let new_toks: Vec<Vec<u32>> = lane_specs
                .iter()
                .enumerate()
                .map(|(lane_idx, (_, append_rows, _))| {
                    (0..*append_rows)
                        .map(|i| 16 + ((lane_idx * 3 + i) % 15) as u32)
                        .collect()
                })
                .collect();
            {
                let mut batch_args: Vec<(&mut DFlash2ContextCache, &[u32])> = lanes
                    .iter_mut()
                    .zip(&new_toks)
                    .map(|(cache, toks)| (cache, toks.as_slice()))
                    .collect();
                DFlash2ContextCache::append_batched(&model, &fused_all, &mut batch_args).unwrap();
            }
            let mut mutated_arrays: Vec<&MxArray> = Vec::new();
            for lane in &lanes {
                lane.collect_arrays(&mut mutated_arrays);
            }
            MxArray::eval_arrays_with_context(&mutated_arrays, "test::overwrite_all_lanes")
                .unwrap();

            for (lane_idx, (lane, oracle)) in lanes.iter().zip(&oracles).enumerate() {
                let got_k = bf16_bits(&lane.window_views()[0].as_ref().unwrap().0);
                let exp_k = bf16_bits(&oracle.window_views()[0].as_ref().unwrap().0);
                assert_ne!(
                    got_k, exp_k,
                    "{stream_label} lane {lane_idx}: GPU append_batched must have mutated live ring in place"
                );
            }

            // 4. Restore all 4 lanes and assert bit-exact K/V recovery on every
            //    lane and layer, plus bit-exact follow-up append.
            for (lane_idx, ((lane, oracle), rb)) in lanes
                .iter_mut()
                .zip(oracles.iter_mut())
                .zip(rollbacks)
                .enumerate()
            {
                lane.restore_append_rollback(rb).unwrap();
                assert_caches_bit_exact(
                    lane,
                    oracle,
                    &format!("{stream_label} lane {lane_idx} post-rollback"),
                );
                let follow_pos = lane.logical_len();
                let follow_fused = det_bf16(&[1, 3, hidden], 30_000 + lane_idx as u64, 0.75);
                let follow_toks = [4u32, 5, 6];
                lane.append(&model, &follow_fused, follow_pos, &follow_toks)
                    .unwrap();
                oracle
                    .append(&model, &follow_fused, follow_pos, &follow_toks)
                    .unwrap();
                lane.eval().unwrap();
                oracle.eval().unwrap();
                assert_caches_bit_exact(
                    lane,
                    oracle,
                    &format!("{stream_label} lane {lane_idx} post-rollback follow-up"),
                );
            }
        }
    }

    /// With `DRAFT_RING_GUARD_SLOTS` (+16 spare slots past `sliding_window + block_size + 1`),
    /// a wrapped ring (`end > slots > sliding_window`) has ZERO overwritten live
    /// slots for normal decode appends (`<= block_size + 1`), turning
    /// `materialize_append_rollbacks` into a 0-sync no-op, while an oversized
    /// append that exceeds the guard margin still snapshots and restores
    /// bit-for-bit identically to an untouched oracle.
    #[test]
    fn wrapped_guard_slot_ring_has_zero_sync_normal_appends_and_exact_oversized_rollback() {
        let model = build_two_layer_wrap_model(32);
        let hidden = model.config.hidden_size as i64;
        // sliding_window = 32, block_size = 7 -> reserve = 8, guard = 16 -> slots = 56,
        // window_rows = 31 -> 25 spare dead slots ahead of `start % slots`.
        let mut cache =
            DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
        let mut oracle =
            DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
        assert_eq!(
            cache.layers[0].slots(),
            32 + 8 + DRAFT_RING_GUARD_SLOTS as i64
        );

        // Advance past physical `slots` (56) so the ring is genuinely wrapped.
        let mut pos = 0i32;
        for step in 0..10u64 {
            let chunk = 7usize;
            let fused = det_bf16(&[1, chunk as i64, hidden], 70_000 + step, 0.5);
            let toks: Vec<u32> = (0..chunk)
                .map(|i| 1 + ((pos as usize + i) % 15) as u32)
                .collect();
            cache.append(&model, &fused, pos, &toks).unwrap();
            oracle.append(&model, &fused, pos, &toks).unwrap();
            pos += chunk as i32;
        }
        cache.eval().unwrap();
        oracle.eval().unwrap();
        assert!(
            cache.layers[0].wrapped(),
            "guard-slot ring must be wrapped (end={} > slots={})",
            cache.layers[0].end,
            cache.layers[0].slots()
        );
        assert_eq!(
            cache.layers[0].len(),
            model.config.sliding_window as i64 - 1,
            "live window length must remain sliding_window - 1"
        );
        assert_caches_bit_exact(&cache, &oracle, "wrapped guard-slot baseline");

        // 1. Normal decode appends across multiple wrap steps (4, 7, 8 rows)
        //    must have EMPTY overwritten live ranges and trigger ZERO waited evals!
        for (wave, &append_rows) in [4usize, 7, 8, 4].iter().enumerate() {
            let _ = mlx_core::array::take_waited_evals();
            let rb = cache.snapshot_for_append_lazy(append_rows).unwrap();
            for (l, layer_rb) in rb.layers.iter().enumerate() {
                assert!(
                    layer_rb.saved_segments.is_empty(),
                    "wave {wave} layer {l}: normal append_rows={append_rows} on wrapped guard ring must overwrite 0 live slots"
                );
            }
            DFlash2ContextCache::materialize_append_rollbacks(
                &[&rb],
                "dflash2::snapshot_for_append_batch",
            )
            .unwrap();
            assert!(
                mlx_core::array::take_waited_evals().is_empty(),
                "wave {wave}: materialize_append_rollbacks must be a 0-sync no-op on wrapped guard ring"
            );

            // Rollback on a normal append still restores pre-append state bit-exact!
            let base = cache.logical_len();
            let fused = det_bf16(&[1, append_rows as i64, hidden], 71_000 + wave as u64, 1.5);
            let toks: Vec<u32> = (0..append_rows).map(|i| 5 + (i as u32)).collect();
            cache.append(&model, &fused, base, &toks).unwrap();
            cache.eval().unwrap();
            cache.restore_append_rollback(rb).unwrap();
            assert_caches_bit_exact(&cache, &oracle, &format!("normal wave {wave} rollback"));

            // Advance both caches across wraparound so subsequent waves test fresh offsets.
            cache.append(&model, &fused, base, &toks).unwrap();
            oracle.append(&model, &fused, base, &toks).unwrap();
            cache.eval().unwrap();
            oracle.eval().unwrap();
        }

        // 2. Oversized append (> reserve + GUARD_SLOTS + 1 = 25 rows, e.g. 29 rows)
        //    overwrites 4 live slots, materializes in 1 sync, and restores bit-exact!
        assert!(
            !cache.will_overwrite_live_slots(1),
            "1-row warm append must stay in dead guard slots"
        );
        assert!(
            !cache.will_overwrite_live_slots(8),
            "8-row warm decode append must stay in dead guard slots"
        );
        let oversized = 29usize;
        assert!(
            cache.will_overwrite_live_slots(oversized),
            "oversized warm append past guard slots must report will_overwrite_live_slots=true"
        );
        let _ = mlx_core::array::take_waited_evals();
        let rb_big = cache.snapshot_for_append_lazy(oversized).unwrap();
        let total_saved: i64 = rb_big.layers[0]
            .saved_segments
            .iter()
            .map(|(_, k, _)| k.shape_at(2).unwrap())
            .sum();
        assert_eq!(
            total_saved, 4,
            "oversized append of 29 rows past 25 spare slots must save exactly 4 overwritten live rows"
        );
        DFlash2ContextCache::materialize_append_rollbacks(
            &[&rb_big],
            "dflash2::snapshot_for_append_batch",
        )
        .unwrap();
        let expected_big_waits = if mlx_core::accelerator::cuda_ops_available() {
            Vec::new()
        } else {
            vec!["dflash2::snapshot_for_append_batch".to_string()]
        };
        assert_eq!(
            mlx_core::array::take_waited_evals(),
            expected_big_waits,
            "oversized append must use 0 host waits on CUDA or one sync barrier on Metal/CPU"
        );

        let base = cache.logical_len();
        let big_fused = det_bf16(&[1, oversized as i64, hidden], 72_000, 2.5);
        let big_toks: Vec<u32> = (0..oversized).map(|i| 1 + (i % 15) as u32).collect();
        cache.append(&model, &big_fused, base, &big_toks).unwrap();
        cache.eval().unwrap();
        let mutated_k = bf16_bits(&cache.window_views()[0].as_ref().unwrap().0);
        let oracle_k = bf16_bits(&oracle.window_views()[0].as_ref().unwrap().0);
        assert_ne!(mutated_k, oracle_k);

        cache.restore_append_rollback(rb_big).unwrap();
        assert_caches_bit_exact(&cache, &oracle, "oversized wrapped guard-slot rollback");
    }

    #[test]
    fn causal_block_masks_cover_alone_linear_within_window_linear_overflow_and_ring() {
        let mut memo = super::super::layers::SlidingMaskMemo::default();
        let window_size = 16i64;
        let rows = 8i64;

        // 1. BlockKeys::Alone (empty cache, key_len == 8 <= window):
        //    non-causal returns None; causal MUST build an 8x8 lower-triangular mask!
        let empty = DraftKvWindow::new(window_size, rows);
        assert_eq!(empty.block_keys(rows).unwrap(), BlockKeys::Alone);
        assert!(
            empty
                .block_mask(&mut memo, 0, rows, window_size, false)
                .unwrap()
                .is_none()
        );
        let alone_mask = empty
            .block_mask(&mut memo, 0, rows, window_size, true)
            .unwrap()
            .expect("causal BlockKeys::Alone with query_len=8 must return a mask");
        assert_eq!(alone_mask.shape().unwrap().as_ref(), &[1, 1, rows, rows]);
        let alone_vals = alone_mask.astype(DType::Int32).unwrap().to_int32().unwrap();
        for r in 0..rows as usize {
            for c in 0..rows as usize {
                assert_eq!(
                    alone_vals[r * rows as usize + c] != 0,
                    c <= r,
                    "Alone causal mask mismatch at ({r}, {c})"
                );
            }
        }

        // 2. BlockKeys::Linear with key_len <= window (4 context + 8 block = 12 <= 16):
        //    non-causal returns None; causal MUST mask out future block keys!
        let mut lin = DraftKvWindow::new(window_size, rows);
        let k4 = MxArray::zeros(&[1, 2, 4, 8], Some(DType::BFloat16)).unwrap();
        let v4 = MxArray::zeros(&[1, 2, 4, 8], Some(DType::BFloat16)).unwrap();
        lin.append(0, &k4, &v4).unwrap();
        assert_eq!(lin.block_keys(rows).unwrap(), BlockKeys::Linear);
        assert!(
            lin.block_mask(&mut memo, 4, rows, window_size, false)
                .unwrap()
                .is_none()
        );
        let lin_mask = lin
            .block_mask(&mut memo, 4, rows, window_size, true)
            .unwrap()
            .expect("causal Linear mask with key_len <= window must not be None");
        assert_eq!(lin_mask.shape().unwrap().as_ref(), &[1, 1, rows, 12]);
        let lin_vals = lin_mask.astype(DType::Int32).unwrap().to_int32().unwrap();
        for r in 0..rows as usize {
            let q_pos = 4 + r as i64;
            for c in 0..12usize {
                let k_pos = c as i64;
                let expected = k_pos <= q_pos && (q_pos - k_pos) < window_size;
                assert_eq!(
                    lin_vals[r * 12 + c] != 0,
                    expected,
                    "Linear (<=window) causal mask mismatch at ({r}, {c})"
                );
            }
        }

        // 3. BlockKeys::Linear with key_len > window (12 context + 8 block = 20 > 16):
        let k8 = MxArray::zeros(&[1, 2, 8, 8], Some(DType::BFloat16)).unwrap();
        let v8 = MxArray::zeros(&[1, 2, 8, 8], Some(DType::BFloat16)).unwrap();
        lin.append(4, &k8, &v8).unwrap();
        assert_eq!(lin.block_keys(rows).unwrap(), BlockKeys::Linear);
        let lin_over = lin
            .block_mask(&mut memo, 12, rows, window_size, true)
            .unwrap()
            .expect("causal Linear mask (>window)");
        assert_eq!(lin_over.shape().unwrap().as_ref(), &[1, 1, rows, 20]);
        let over_vals = lin_over.astype(DType::Int32).unwrap().to_int32().unwrap();
        for r in 0..rows as usize {
            let q_pos = 12 + r as i64;
            for c in 0..20usize {
                let k_pos = c as i64;
                let expected = k_pos <= q_pos && (q_pos - k_pos) < window_size;
                assert_eq!(
                    over_vals[r * 20 + c] != 0,
                    expected,
                    "Linear (>window) causal mask mismatch at ({r}, {c})"
                );
            }
        }

        // 4. BlockKeys::Ring (wrapped past slots): verify exact causal + window visibility
        //    for both gap = 0 (`query_base == end`) and negative gap (`query_base == end - 2`).
        let mut ring = DraftKvWindow::new(window_size, rows);
        let k20 = MxArray::zeros(&[1, 2, 20, 8], Some(DType::BFloat16)).unwrap();
        let v20 = MxArray::zeros(&[1, 2, 20, 8], Some(DType::BFloat16)).unwrap();
        ring.append(0, &k20, &v20).unwrap();
        ring.append(20, &k20, &v20).unwrap();
        assert_eq!(ring.block_keys(rows).unwrap(), BlockKeys::Ring);
        let slots = ring.slots();
        let cols = (slots + rows) as usize;
        for query_base in [ring.end as i32, (ring.end - 2) as i32] {
            let ring_mask = ring
                .block_mask(&mut memo, query_base, rows, window_size, true)
                .unwrap()
                .expect("causal Ring mask");
            assert_eq!(
                ring_mask.shape().unwrap().as_ref(),
                &[1, 1, rows, cols as i64]
            );
            let ring_vals = ring_mask.astype(DType::Int32).unwrap().to_int32().unwrap();
            let gap = i64::from(query_base) - ring.end;
            for r in 0..rows as usize {
                let q_pos = i64::from(query_base) + r as i64;
                for col in 0..cols {
                    let expected = if (col as i64) < slots {
                        // Ring slot `col` holds logical position `p` in `[ring.start, ring.end)`
                        // with `p % slots == col` (if live).
                        let d = (ring.end - 1 - col as i64).rem_euclid(slots);
                        let p = ring.end - 1 - d;
                        p >= ring.start && p <= q_pos && (q_pos - p) < window_size
                    } else {
                        let j = col as i64 - slots;
                        let p = ring.end + j;
                        let _ = gap;
                        p <= q_pos && (q_pos - p) < window_size
                    };
                    assert_eq!(
                        ring_vals[r * cols + col] != 0,
                        expected,
                        "Ring causal mask mismatch at query_base={query_base}, ({r}, {col})"
                    );
                }
            }
        }
    }
}
