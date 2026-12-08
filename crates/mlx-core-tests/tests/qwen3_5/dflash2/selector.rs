pub(crate) use mlx_core::models::qwen3_5::dflash2::selector::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::LinearProj;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::spanned_head::{
    SpannedVocabLayout, remap_spanned_candidate_ids,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::Embedding;
#[allow(unused_imports)]
pub(crate) use mlx_core::sampling::{SparseDistribution, is_greedy_temperature};
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;
#[allow(unused_imports)]
pub(crate) use rand::{Rng, RngExt};

mod tests {
    use super::*;
    use mlx_core::models::qwen3_5::config::Qwen3_5Config;
    use mlx_core::models::qwen3_5::dflash2::{
        DFlash2BatchProposalLane, DFlash2ContextCache, DenseTargetView,
        tiny_dflash2_model_with_block,
    };
    use rand::SeedableRng;

    fn tiny_target_cfg() -> Qwen3_5Config {
        Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 2,
            bos_token_id: 1,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        }
    }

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

    fn path_to_ids(path: SelectorPath) -> Vec<i32> {
        match path {
            SelectorPath::Host(ids) => ids,
            SelectorPath::Device(arr) => arr.to_int32().unwrap().to_vec(),
            SelectorPath::Sampled { ids, .. } => ids.to_int32().unwrap().to_vec(),
        }
    }

    /// Regression: in a mixed device-path + host-walk batch, a failed shared
    /// `MxArray::eval_arrays` must propagate `Err` from `select_batched_spanned`
    /// instead of leaking device-lane outputs from the failed command buffer, so
    /// `propose_with_batched` restores every lane's pre-propose handles and
    /// recovers cleanly via per-lane retry.
    #[test]
    fn mixed_device_and_host_batched_selector_eval_error_propagates_and_recovers_per_lane() {
        let target_cfg = tiny_target_cfg();
        let block_len = 4usize;
        let model = tiny_dflash2_model_with_block(&target_cfg, block_len).unwrap();
        let h = model.config.hidden_size as i64;
        let v = model.config.vocab_size as i64;

        // 1. Direct `select_batched_spanned` check: mixed lane 0 (device greedy) +
        //    lane 1 (host sampled). Injecting a failure on `eval_arrays` must return
        //    `Err` for the whole batch rather than `Ok([Ok(device), Err(host)])`.
        {
            let hidden = det_bf16(&[2, block_len as i64, h], 8001, 0.3);
            let logits = det_bf16(&[2, block_len as i64, v], 8002, 0.5);
            let mut ctx0 = DFlash2ContextCache::new(&model.config);
            let mut ctx1 = DFlash2ContextCache::new(&model.config);
            let lanes = vec![
                DFlash2BatchProposalLane {
                    context: &mut ctx0,
                    anchor: 3,
                    temperature: 0.0,
                    device_path: true,
                    want_confidence: false,
                },
                DFlash2BatchProposalLane {
                    context: &mut ctx1,
                    anchor: 7,
                    temperature: 0.75,
                    device_path: false,
                    want_confidence: false,
                },
            ];
            let mut rng0 = rand::rngs::StdRng::seed_from_u64(0x1111);
            let mut rng1 = rand::rngs::StdRng::seed_from_u64(0x2222);
            let mut rng_refs: Vec<&mut dyn Rng> = vec![&mut rng0, &mut rng1];

            let _fail = mlx_core::array::fail_native_call_at(
                "eval_arrays",
                "injected selector eval failure",
            );
            let err = match model.selector.select_batched_spanned(
                &hidden,
                &logits,
                &lanes,
                None,
                &mut rng_refs,
            ) {
                Ok(_) => panic!(
                    "shared batched-selector eval error must return Err instead of leaking device lanes"
                ),
                Err(err) => err,
            };
            assert!(
                err.reason.contains("injected selector eval failure"),
                "unexpected error: {}",
                err.reason
            );
        }

        // 2. End-to-end `propose_with_batched` recovery: mixed device+host batch hits
        //    one-shot `eval_arrays` failure during batched selection, drops failed
        //    outputs, restores pre-propose handles on EVERY lane, and recovers via
        //    `run_per_lane` matching solo reference outputs bit-for-bit.
        {
            let emb_w = det_bf16(&[v, h], 8100, 0.4);
            let target_embed = Embedding::from_weight(&emb_w).unwrap();
            let mut view = DenseTargetView {
                embedding: &target_embed,
                lm_head: None,
            };
            let init_lens = [3usize, 5usize];
            let anchors = [4u32, 9u32];
            let temps = [0.0f64, 0.75f64];
            let device_paths = [true, false];

            let mut solo_caches = Vec::with_capacity(2);
            let mut bat_caches = Vec::with_capacity(2);
            for (i, &init_len) in init_lens.iter().enumerate() {
                let mut sc = DFlash2ContextCache::new(&model.config);
                let mut bc = DFlash2ContextCache::new(&model.config);
                let tokens: Vec<u32> = (0..init_len)
                    .map(|t| ((i * 7 + t + 1) % model.config.vocab_size) as u32)
                    .collect();
                let t0 = det_bf16(&[1, init_len as i64, h], 8200 + i as u64 * 10, 0.3);
                let t1 = det_bf16(&[1, init_len as i64, h], 8201 + i as u64 * 10, 0.3);
                let fused = model.fuse_context(&[t0, t1]).unwrap();
                sc.append(&model, &fused, 0, &tokens).unwrap();
                bc.append(&model, &fused, 0, &tokens).unwrap();
                sc.eval().unwrap();
                bc.eval().unwrap();
                solo_caches.push(sc);
                bat_caches.push(bc);
            }

            let mut expected_ids = Vec::with_capacity(2);
            for i in 0..2 {
                let mut rng = rand::rngs::StdRng::seed_from_u64(0xA000 + i as u64);
                let (path, _) = model
                    .propose_with(
                        &mut view,
                        &mut solo_caches[i],
                        anchors[i],
                        block_len,
                        temps[i],
                        device_paths[i],
                        None,
                        &mut rng,
                    )
                    .unwrap();
                expected_ids.push(path_to_ids(path));
            }

            let mut rngs_owned: Vec<_> = (0..2)
                .map(|i| rand::rngs::StdRng::seed_from_u64(0xA000 + i as u64))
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
                    device_path: device_paths[i],
                    want_confidence: false,
                })
                .collect();

            let _fail = mlx_core::array::fail_native_call_at(
                "eval_arrays",
                "injected batched selector eval failure",
            );
            let out =
                model.propose_with_batched(&mut view, &mut batch_lanes, &mut rng_refs, block_len);
            assert_eq!(out.len(), 2);
            for (i, res) in out.into_iter().enumerate() {
                let (path, _, _) = res.expect("run_per_lane recovery must succeed for both lanes");
                assert_eq!(
                    path_to_ids(path),
                    expected_ids[i],
                    "recovered lane {i} must match solo reference bit-for-bit"
                );
            }
            // Confirm the armed one-shot failure was actually triggered during batched selection
            // (so a fresh `eval_arrays` now succeeds).
            let probe = MxArray::from_int32(&[1], &[1])
                .unwrap()
                .add(&MxArray::scalar_int(2).unwrap())
                .unwrap();
            MxArray::eval_arrays(&[&probe]).expect(
                "one-shot eval_arrays failure should have been consumed by batched selector",
            );
        }
    }

    /// Reference IEEE-754 f32 host walk matching `dflash2_sampled_path.metal.inc`
    /// and `mlx_dflash2_sampled_path_cuda.cpp` line-for-line.
    fn host_sampled_path_f32(
        candidates: &[i32],
        scores: &[f32],
        uniforms: &[f32],
        temperature: f32,
        length: usize,
        width: usize,
    ) -> (Vec<i32>, Vec<f32>) {
        let scale = temperature.max(f32::MIN_POSITIVE);
        let mut path = vec![0i32; length];
        let mut q = vec![0.0f32; length * width];
        let mut predecessor = 0usize;
        let mut failed = false;
        for position in 0..length {
            let row = (position * width + predecessor) * width;
            let out = position * width;
            let mut maximum = f32::NEG_INFINITY;
            let mut invalid = false;
            for candidate in 0..width {
                let value = scores[row + candidate];
                if value.is_finite() {
                    maximum = maximum.max(value);
                } else if value.is_nan() || value > 0.0 {
                    invalid = true;
                }
            }
            if failed || invalid || !maximum.is_finite() {
                failed = true;
                for candidate in 0..width {
                    q[out + candidate] = 0.0;
                }
                path[position] = -1;
                continue;
            }
            let mut sum = 0.0f32;
            for candidate in 0..width {
                let value = scores[row + candidate];
                let weight = if value.is_finite() {
                    ((value - maximum) / scale).exp()
                } else {
                    0.0
                };
                q[out + candidate] = weight;
                sum += weight;
            }
            let uniform = uniforms[position];
            let mut cumulative = 0.0f32;
            let mut selected = width;
            let mut last = 0usize;
            for candidate in 0..width {
                let probability = q[out + candidate] / sum;
                q[out + candidate] = probability;
                if probability <= 0.0 {
                    continue;
                }
                cumulative += probability;
                last = candidate;
                if selected == width && uniform < cumulative {
                    selected = candidate;
                }
            }
            if selected == width {
                selected = last;
            }
            path[position] = candidates[out + selected];
            predecessor = selected;
        }
        (path, q)
    }

    fn run_raw_sampled_path(
        candidates: &MxArray,
        scores: &MxArray,
        uniforms: &[f32],
        temperature: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        let uniforms_arr = MxArray::from_float32(uniforms, &[uniforms.len() as i64]).unwrap();
        let temp_arr = MxArray::from_float32(&[temperature], &[1]).unwrap();
        let (path_arr, q_arr) =
            mlx_core::kernels::dflash2::sampled_path(candidates, scores, &uniforms_arr, &temp_arr)
                .expect("sampled_path unexpectedly declined");
        MxArray::eval_arrays(&[&path_arr, &q_arr]).unwrap();
        (
            path_arr.to_int32().unwrap().to_vec(),
            q_arr.to_float32().unwrap().to_vec(),
        )
    }

    #[test]
    fn device_sampled_path_matches_host_walk_across_edge_cases_with_zero_host_waits() {
        if !unsafe { sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
        {
            return;
        }
        let length = 7usize;
        let width = 16usize;
        let vocab_size = 512usize;

        let mut cand_vals = Vec::with_capacity(length * width);
        for pos in 0..length {
            for k in 0..width {
                cand_vals.push(((pos * 31 + k * 7 + 5) % vocab_size) as i32);
            }
        }
        let mut state = 0x5EED_CAFE_1234_5678u64;
        let mut base_scores = Vec::with_capacity(length * width * width);
        for _ in 0..(length * width * width) {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            base_scores.push(u * 2.5);
        }

        // 1. Normal finite scores + zero host waits on lazy inputs via `device_sampled_path`.
        {
            let candidates =
                MxArray::from_int32(&cand_vals, &[1, length as i64, width as i64]).unwrap();
            let raw_scores =
                MxArray::from_float32(&base_scores, &[length as i64, width as i64, width as i64])
                    .unwrap();
            let zero = MxArray::from_float32(&[0.0], &[1]).unwrap();
            let lazy_scores = raw_scores.add(&zero).unwrap();
            assert!(!lazy_scores.is_available());

            let mut rng_dev = rand::rngs::StdRng::seed_from_u64(0xD5A1_0042);
            let mut rng_ref = rand::rngs::StdRng::seed_from_u64(0xD5A1_0042);
            let ref_uniforms: Vec<f32> = (0..length).map(|_| rng_ref.random::<f32>()).collect();
            let (want_path, want_q) =
                host_sampled_path_f32(&cand_vals, &base_scores, &ref_uniforms, 0.7, length, width);

            mlx_core::array::host_waits::start();
            let path =
                device_sampled_path(&candidates, &lazy_scores, vocab_size, 0.7, &mut rng_dev)
                    .expect("device_sampled_path must succeed on GPU");
            let waits = mlx_core::array::host_waits::take();
            assert!(
                waits.is_empty(),
                "device_sampled_path must incur zero host waits, got: {waits:?}"
            );

            let SelectorPath::Sampled { ids, rows } = path else {
                panic!("expected SelectorPath::Sampled");
            };
            assert!(
                !ids.is_available() && !rows.probs.is_available(),
                "device_sampled_path outputs must stay lazy until caller eval"
            );
            assert_eq!(rows.vocab_size, vocab_size);
            MxArray::eval_arrays(&[&ids, &rows.probs]).unwrap();
            let got_path = ids.to_int32().unwrap().to_vec();
            let got_q = rows.probs.to_float32().unwrap().to_vec();
            assert_eq!(got_path, want_path, "normal path mismatch");
            assert_eq!(got_q.len(), want_q.len());
            for (idx, (&g, &w)) in got_q.iter().zip(&want_q).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-6,
                    "normal q[{idx}] mismatch: got {g} want {w}"
                );
            }
        }

        // 2. Non-contiguous sliced `[1, L, K]` candidates view + partial `-inf` +
        //    edge uniforms (`0.0`, `1.0 - EPSILON`, `1.0`, `selected == K` fallback
        //    with trailing `-inf` slots so `last < K - 1`).
        {
            let mut double_cands = Vec::with_capacity(2 * length * width);
            double_cands.extend((0..length * width).map(|i| (i as i32) + 1000));
            double_cands.extend_from_slice(&cand_vals);
            let sliced_cands =
                MxArray::from_int32(&double_cands, &[2, length as i64, width as i64])
                    .unwrap()
                    .slice_axis(0, 1, 2)
                    .unwrap();

            let mut scores = base_scores.clone();
            // Mask leading and trailing candidates with `-inf` in every row so
            // `uniform = 0.0` picks first positive slot and `uniform = 1.0` falls
            // back to `last < K - 1`.
            for pos in 0..length {
                for pred in 0..width {
                    let row = (pos * width + pred) * width;
                    scores[row] = f32::NEG_INFINITY;
                    scores[row + width - 1] = f32::NEG_INFINITY;
                    scores[row + width - 2] = f32::NEG_INFINITY;
                }
            }
            let scores_arr =
                MxArray::from_float32(&scores, &[length as i64, width as i64, width as i64])
                    .unwrap();
            let edge_uniforms = [
                0.0f32,
                1.0 - f32::EPSILON,
                1.0f32,
                0.5f32,
                0.0f32,
                1.0f32,
                0.999_999_94f32,
            ];
            for temp in [0.6f32, 1e-45f32] {
                let (want_path, want_q) =
                    host_sampled_path_f32(&cand_vals, &scores, &edge_uniforms, temp, length, width);
                let (got_path, got_q) =
                    run_raw_sampled_path(&sliced_cands, &scores_arr, &edge_uniforms, temp);
                assert_eq!(
                    got_path, want_path,
                    "edge/-inf path mismatch at temp={temp}"
                );
                for (idx, (&g, &w)) in got_q.iter().zip(&want_q).enumerate() {
                    if w == 0.0 {
                        assert_eq!(
                            g.to_bits(),
                            0.0f32.to_bits(),
                            "edge/-inf q[{idx}] must be exact +0.0 at temp={temp}"
                        );
                    } else {
                        assert!(
                            (g - w).abs() <= 1e-6,
                            "edge/-inf q[{idx}] mismatch at temp={temp}: got {g} want {w}"
                        );
                    }
                }
            }
        }

        // 3. Failure semantics: NaN, +inf, and all-(-inf) in a reached row at
        //    position 2 must write `path = -1` and `q = 0.0` from position 2 onward,
        //    while preserving valid positions 0..2 bit-for-bit; an unreached NaN row
        //    must NOT poison the walk.
        {
            let candidates =
                MxArray::from_int32(&cand_vals, &[1, length as i64, width as i64]).unwrap();
            let uniforms = [0.25f32, 0.5, 0.75, 0.1, 0.9, 0.4, 0.6];
            let (clean_path, _) =
                host_sampled_path_f32(&cand_vals, &base_scores, &uniforms, 0.8, length, width);
            let pred_at_2 = cand_vals[width..2 * width]
                .iter()
                .position(|&id| id == clean_path[1])
                .unwrap();
            let unreached_pred = (pred_at_2 + 1) % width;

            // Unreached NaN at position 2 must not fail.
            let mut unreached_scores = base_scores.clone();
            unreached_scores[(2 * width + unreached_pred) * width + 3] = f32::NAN;
            let unreached_arr = MxArray::from_float32(
                &unreached_scores,
                &[length as i64, width as i64, width as i64],
            )
            .unwrap();
            let (got_ok_path, _) =
                run_raw_sampled_path(&candidates, &unreached_arr, &uniforms, 0.8);
            assert_eq!(
                got_ok_path, clean_path,
                "NaN in unreached predecessor row must not affect sampled path"
            );

            // Reached NaN, +inf, and all-(-inf) at position 2.
            for (label, poison) in [
                ("nan", Some(f32::NAN)),
                ("pos_inf", Some(f32::INFINITY)),
                ("all_neg_inf", None),
            ] {
                let mut scores = base_scores.clone();
                let row = (2 * width + pred_at_2) * width;
                match poison {
                    Some(bad) => scores[row + 4] = bad,
                    None => {
                        for k in 0..width {
                            scores[row + k] = f32::NEG_INFINITY;
                        }
                    }
                }
                let scores_arr =
                    MxArray::from_float32(&scores, &[length as i64, width as i64, width as i64])
                        .unwrap();
                let (want_path, want_q) =
                    host_sampled_path_f32(&cand_vals, &scores, &uniforms, 0.8, length, width);
                let (got_path, got_q) =
                    run_raw_sampled_path(&candidates, &scores_arr, &uniforms, 0.8);
                assert_eq!(got_path, want_path, "{label}: path mismatch");
                assert_eq!(&got_path[..2], &clean_path[..2], "{label}: prefix damaged");
                assert!(
                    got_path[2..].iter().all(|&id| id == -1),
                    "{label}: failed tail must be -1, got {:?}",
                    &got_path[2..]
                );
                for pos in 2..length {
                    for k in 0..width {
                        assert_eq!(
                            got_q[pos * width + k].to_bits(),
                            0.0f32.to_bits(),
                            "{label}: failed tail q[{pos},{k}] must be exact 0.0"
                        );
                    }
                }
                for idx in 0..(2 * width) {
                    assert!(
                        (got_q[idx] - want_q[idx]).abs() <= 1e-6,
                        "{label}: prefix q[{idx}] mismatch"
                    );
                }
            }
        }
    }
}
