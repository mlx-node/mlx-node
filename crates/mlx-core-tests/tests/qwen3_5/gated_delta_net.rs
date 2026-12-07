pub(crate) use mlx_core::models::qwen3_5::gated_delta_net::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Either, Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{
    DEFAULT_QUANT_MODE, LinearProj, MixerResidual, PreparedInt8Prefill, PreparedSg8,
    QuantizedLinear,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::arrays_cache::ArraysCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::config::Qwen3_5Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::gated_delta::{
    GdnCarry, GdnCompleteOut, GdnKernelTape, GdnPrefill, GdnPrologue, GdnTail,
    gated_delta_fused_complete_deferred, gated_delta_fused_complete_with_prepared,
    gated_delta_fused_prefill, gated_delta_split_at, gated_delta_update, gated_delta_update_fused,
    gated_delta_update_fused_deferred, gated_delta_update_tree_deferred,
    gated_delta_update_tree_with_tape, gated_delta_update_with_tape, prefill_fused_enabled,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{
    Activations, Conv1d, Linear, RMSNormGated, rms_norm_scaled, rms_norm_unscaled,
};
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;

#[cfg(target_os = "macos")]
mod join_tests;
#[cfg(target_os = "macos")]
mod wave_tests;

mod tests {
    use super::*;
    use mlx_core::array::DType;

    #[test]
    fn conv_replay_preserves_every_prefix_and_batch() -> Result<()> {
        for batch in [1i64, 2] {
            for keep in [1i64, 3, 9] {
                for dtype in [DType::Float32, DType::BFloat16] {
                    // The retained five channels are strided views when the
                    // backing row has ten channels. This catches assumptions
                    // that a batched tape slice must be contiguous.
                    for width in [5i64, 10] {
                        let data: Vec<f32> =
                            (0..batch * 8 * width).map(|i| (i % 97) as f32).collect();
                        let qkv = MxArray::from_float32(&data, &[batch, 8, width])?
                            .astype(dtype)?
                            .slice_axis(2, 0, 5)?;
                        let history: Vec<f32> = (0..batch * keep * 5)
                            .map(|i| -1.0 - (i % 97) as f32)
                            .collect();
                        let snapshot =
                            MxArray::from_float32(&history, &[batch, keep, 5])?.astype(dtype)?;
                        for warm in [false, true] {
                            for accepted in 0usize..=8 {
                                let state = warm.then_some(&snapshot);
                                let result = replay_conv_state(&qkv, state, keep, accepted)?;
                                let mut expected = Vec::new();
                                for b in 0..batch {
                                    for position in accepted as i64..accepted as i64 + keep {
                                        for channel in 0..5 {
                                            let value = if position < keep {
                                                if warm {
                                                    history[((b * keep + position) * 5 + channel)
                                                        as usize]
                                                } else {
                                                    0.0
                                                }
                                            } else {
                                                data[((b * 8 + position - keep) * width + channel)
                                                    as usize]
                                            };
                                            expected.push(value);
                                        }
                                    }
                                }
                                assert_eq!(result.shape()?.as_ref(), &[batch, keep, 5]);
                                assert_eq!(result.dtype()?, dtype);
                                assert_eq!(
                                    result.astype(DType::Float32)?.to_float32()?.as_ref(),
                                    expected.as_slice()
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn rand_bf16(shape: &[i64]) -> MxArray {
        MxArray::random_normal(shape, 0.0, 0.3, Some(DType::Float32))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
        let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        // NaN must never compare as "equal": f32::max drops NaN, so fold
        // manually — any non-finite diff surfaces as +inf and fails bounds.
        af.as_ref()
            .iter()
            .zip(bf.as_ref())
            .map(|(x, y)| {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "non-finite element: {x} vs {y}"
                );
                (x - y).abs()
            })
            .fold(0.0f32, |acc, d| {
                if d.is_nan() {
                    f32::INFINITY
                } else {
                    acc.max(d)
                }
            })
    }

    /// Kernel geometry: 16k×128 + 48v×128 → conv_dim 10240, the only shape
    /// `mlx_qwen4_gdn_prepare` accepts.
    fn kernel_geometry_net() -> GatedDeltaNet {
        kernel_geometry_net_with(rand_bf16)
    }

    fn kernel_geometry_net_with(weight: impl Fn(&[i64]) -> MxArray) -> GatedDeltaNet {
        kernel_geometry_net_heads(48, weight)
    }

    /// Hk 16 and `hv` value heads of 128 (48: the 27B, 32: the 35B MoE).
    fn kernel_geometry_net_heads(hv: i64, weight: impl Fn(&[i64]) -> MxArray) -> GatedDeltaNet {
        let config = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            rms_norm_eps: 1e-6,
            head_dim: 8,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: hv as i32,
            linear_num_key_heads: 16,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        let mut net = GatedDeltaNet::new(&config).unwrap();
        // key_dim*2 + value_dim*2 rows out (27B: 2048*2 + 6144*2 = 16384).
        let values = hv * 128;
        net.set_in_proj_qkvz_weight(&weight(&[4096 + 2 * values, 64]))
            .unwrap();
        net.set_in_proj_ba_weight(&weight(&[2 * hv, 64])).unwrap();
        net.set_conv1d_weight(&weight(&[4096 + values, 1, 4]), DType::BFloat16)
            .unwrap();
        net.set_norm_weight(&weight(&[128]), DType::BFloat16)
            .unwrap();
        net.set_out_proj_weight(&weight(&[64, values])).unwrap();
        net.set_dt_bias(&weight(&[hv]));
        net.set_a_log(&weight(&[hv])).unwrap();
        net
    }

    #[test]
    fn gdn_right_pad_conv_state_parity() {
        fn check_geometry(head_dim: i32, lengths: [usize; 3]) {
            let hidden = 64i32;
            let cfg = Qwen3_5Config {
                rope_scaling: None,
                qwen35_gguf_gdn_layout: None,
                kv_format: None,
                vocab_size: 32,
                hidden_size: hidden,
                num_layers: 1,
                num_heads: 4,
                num_kv_heads: 2,
                intermediate_size: 128,
                rms_norm_eps: 1e-6,
                head_dim: 16,
                tie_word_embeddings: true,
                attention_bias: false,
                max_position_embeddings: 128,
                pad_token_id: 0,
                eos_token_id: 1,
                bos_token_id: 2,
                linear_num_value_heads: 4,
                linear_num_key_heads: 2,
                linear_key_head_dim: head_dim,
                linear_value_head_dim: head_dim,
                linear_conv_kernel_dim: 4,
                full_attention_interval: 4,
                partial_rotary_factor: 0.25,
                rope_theta: 10_000.0,
                paged_cache_memory_mb: None,
                paged_block_size: None,
                n_mtp_layers: 0,
            };
            let mut gdn = GatedDeltaNet::new(&cfg).unwrap();
            let det = |shape: &[i64], salt: f32, scale: f32| -> MxArray {
                let n: usize = shape.iter().map(|&d| d as usize).product();
                let vals: Vec<f32> = (0..n)
                    .map(|i| ((i as f32) * 0.4173 + salt).sin() * scale)
                    .collect();
                MxArray::from_float32(&vals, shape).unwrap()
            };
            let key_dim = cfg.linear_key_dim() as i64;
            let val_dim = cfg.linear_value_dim() as i64;
            let conv_dim = cfg.linear_conv_dim() as i64;
            let hv = cfg.linear_num_value_heads as i64;
            gdn.set_in_proj_qkvz_weight(&det(
                &[2 * key_dim + 2 * val_dim, hidden as i64],
                1.0,
                0.12,
            ))
            .unwrap();
            gdn.set_in_proj_ba_weight(&det(&[2 * hv, hidden as i64], 2.0, 0.12))
                .unwrap();
            gdn.set_conv1d_weight(&det(&[conv_dim, 4, 1], 3.0, 0.2), DType::Float32)
                .unwrap();
            gdn.set_out_proj_weight(&det(&[hidden as i64, val_dim], 4.0, 0.12))
                .unwrap();

            let hidden_usize = hidden as usize;
            let max_len = *lengths.iter().max().unwrap();

            // Build 3 unpadded sequences of lengths `lengths` + 2 continuation tokens each.
            let mut seqs: Vec<Vec<f32>> = Vec::with_capacity(3);
            let mut cont_steps: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
            for (b, &len) in lengths.iter().enumerate() {
                let seq: Vec<f32> = (0..(len * hidden_usize))
                    .map(|i| (((b * 1009 + i) as f32) * 0.041).sin() * 0.3)
                    .collect();
                seqs.push(seq);
                for (step, slot) in cont_steps.iter_mut().enumerate() {
                    let tok: Vec<f32> = (0..hidden_usize)
                        .map(|i| (((b * 733 + step * 197 + i) as f32) * 0.073).cos() * 0.3)
                        .collect();
                    slot.push(tok);
                }
            }

            // Reference: run each sequence independently at B=1 unpadded + 2 decode steps.
            let mut ref_prefill = Vec::with_capacity(3);
            let mut ref_prefill_conv = Vec::with_capacity(3);
            let mut ref_prefill_rec = Vec::with_capacity(3);
            let mut ref_decode: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
            for b in 0..3 {
                let mut cache = ArraysCache::new(2);
                let x_single =
                    MxArray::from_float32(&seqs[b], &[1, lengths[b] as i64, hidden as i64])
                        .unwrap();
                let y = gdn
                    .forward(&x_single, None, Some(&mut cache), true)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .to_vec();
                ref_prefill.push(y);
                ref_prefill_conv.push(cache.get(0).unwrap().to_float32().unwrap().to_vec());
                ref_prefill_rec.push(cache.get(1).unwrap().to_float32().unwrap().to_vec());
                for step in 0..2 {
                    let x_step =
                        MxArray::from_float32(&cont_steps[step][b], &[1, 1, hidden as i64])
                            .unwrap();
                    let y_step = gdn
                        .forward(&x_step, None, Some(&mut cache), true)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .to_vec();
                    ref_decode[step].push(y_step);
                }
            }

            // Batched right-padded prefill (B=3, T=max_len) with mask + valid_lengths.
            let mut padded_x = vec![0.0f32; 3 * max_len * hidden_usize];
            let mut mask_vals = vec![0i32; 3 * max_len];
            for (b, &len) in lengths.iter().enumerate() {
                for t in 0..max_len {
                    if t < len {
                        mask_vals[b * max_len + t] = 1;
                        let dst = (b * max_len + t) * hidden_usize;
                        let src = t * hidden_usize;
                        padded_x[dst..dst + hidden_usize]
                            .copy_from_slice(&seqs[b][src..src + hidden_usize]);
                    } else {
                        // Put non-zero garbage in padded positions to prove masking +
                        // valid_lengths completely isolate them from conv_state & state.
                        let dst = (b * max_len + t) * hidden_usize;
                        for v in &mut padded_x[dst..dst + hidden_usize] {
                            *v = 7.5;
                        }
                    }
                }
            }
            let x_batch =
                MxArray::from_float32(&padded_x, &[3, max_len as i64, hidden as i64]).unwrap();
            let mask_batch = MxArray::from_int32(&mask_vals, &[3, max_len as i64])
                .unwrap()
                .greater(&MxArray::scalar_int(0).unwrap())
                .unwrap();
            let valid_lengths: Vec<i32> = lengths.iter().map(|&l| l as i32).collect();

            let mut batch_cache = ArraysCache::new(2);
            let y_batch = gdn
                .forward_batched_masked(
                    &x_batch,
                    Some(&mask_batch),
                    Some(&valid_lengths),
                    Some(&mut batch_cache),
                )
                .unwrap()
                .to_float32()
                .unwrap();

            // Check every valid prefill position AND cached conv_state / recurrent_state match B=1.
            for (b, &len) in lengths.iter().enumerate() {
                let mut max_diff = 0.0f32;
                for t in 0..len {
                    let b_off = (b * max_len + t) * hidden_usize;
                    let r_off = t * hidden_usize;
                    for d in 0..hidden_usize {
                        max_diff = max_diff
                            .max((y_batch.as_ref()[b_off + d] - ref_prefill[b][r_off + d]).abs());
                    }
                }
                assert!(
                    max_diff < 1e-4,
                    "prefill mismatch (head_dim={head_dim}, row={b}, len={len}): max_diff={max_diff}"
                );

                let row_conv = batch_cache
                    .get(0)
                    .unwrap()
                    .slice_axis(0, b as i64, b as i64 + 1)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let conv_diff = row_conv
                    .as_ref()
                    .iter()
                    .zip(&ref_prefill_conv[b])
                    .map(|(a, c)| (a - c).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    conv_diff < 1e-5,
                    "conv_state mismatch (head_dim={head_dim}, row={b}, len={len}): max_diff={conv_diff}"
                );

                let row_rec = batch_cache
                    .get(1)
                    .unwrap()
                    .slice_axis(0, b as i64, b as i64 + 1)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let rec_diff = row_rec
                    .as_ref()
                    .iter()
                    .zip(&ref_prefill_rec[b])
                    .map(|(a, c)| (a - c).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    rec_diff < 1e-5,
                    "recurrent_state mismatch (head_dim={head_dim}, row={b}, len={len}): max_diff={rec_diff}"
                );
            }

            // Continuation decode steps (B=3, T=1) without mask.
            for step in 0..2 {
                let mut flat_step = Vec::with_capacity(3 * hidden_usize);
                for row in &cont_steps[step] {
                    flat_step.extend_from_slice(row);
                }
                let x_step = MxArray::from_float32(&flat_step, &[3, 1, hidden as i64]).unwrap();
                let y_step = gdn
                    .forward_batched_masked(&x_step, None, None, Some(&mut batch_cache))
                    .unwrap()
                    .to_float32()
                    .unwrap();

                for (b, ref_row) in ref_decode[step].iter().enumerate() {
                    let off = b * hidden_usize;
                    let max_diff = y_step.as_ref()[off..off + hidden_usize]
                        .iter()
                        .zip(ref_row)
                        .map(|(a, c)| (a - c).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < 1e-4,
                        "decode step {step} mismatch (head_dim={head_dim}, row={b}): max_diff={max_diff}"
                    );
                }
            }
        }

        // Exact prompt geometry (head_dim=16 -> ops path) with lengths [5, 9, 3]
        check_geometry(16, [5, 9, 3]);
        // Metal masked kernel geometry (head_dim=32) including len < conv_k - 1 (len=2)
        check_geometry(32, [5, 9, 2]);
    }

    /// Probe the FFI directly so the parity test below can never pass
    /// vacuously when the Metal backend is absent.
    fn gdn_prepare_backend_probe() -> bool {
        let qkv = rand_bf16(&[1, 1, 10240]);
        let a = rand_bf16(&[1, 1, 48]);
        let b = rand_bf16(&[1, 1, 48]);
        let conv = MxArray::random_normal(&[10240, 4], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let history = rand_bf16(&[3, 10240]);
        let scale = MxArray::full(&[48], Either::A(-0.5), Some(DType::Float32)).unwrap();
        let dt = MxArray::full(&[48], Either::A(0.0), Some(DType::Float32)).unwrap();
        let mut outputs = [std::ptr::null_mut(); 6];
        let ok = unsafe {
            sys::mlx_qwen4_gdn_prepare(
                qkv.as_raw_ptr(),
                a.as_raw_ptr(),
                b.as_raw_ptr(),
                conv.as_raw_ptr(),
                history.as_raw_ptr(),
                scale.as_raw_ptr(),
                dt.as_raw_ptr(),
                true,
                true,
                outputs.as_mut_ptr(),
            )
        };
        if ok {
            for p in outputs {
                drop(MxArray::from_handle(p, "gdn_prepare probe"));
            }
        }
        ok
    }

    /// The fused `gdn_prepare` path (conv + SiLU + q|k|v + q/k L2-norm +
    /// decay/beta in one dispatch) must reproduce `prep_via_conv` + fused
    /// gating within bf16 rounding, and leave the conv history bit-identical
    /// (it is the raw bf16 input window tail on both paths).
    #[test]
    fn fused_gdn_prepare_matches_conv_prep_path() -> Result<()> {
        if !gdn_prepare_backend_probe() {
            return Ok(());
        }
        let mut net = kernel_geometry_net();
        let x1 = rand_bf16(&[1, 3, 64]);
        let x2 = rand_bf16(&[1, 5, 64]);
        // Near-zero input exercises the norm's small-Σ regime where eps
        // placement (Σ+ε vs Σ+d·ε) actually diverges — the review case.
        let x3 = rand_bf16(&[1, 4, 64]).mul_scalar(1e-3)?;

        // Exercise the genuine missing-sidecar fallback without process-global
        // switches: only fused prepare needs this cached scale.
        let prepare_scale = net.gdn_scale_f32.take();
        assert!(
            prepare_scale.is_some(),
            "fixture must support fused prepare"
        );
        let mut cache_a = ArraysCache::new(2);
        let out_a1 = net.forward(&x1, None, Some(&mut cache_a), true)?;
        let out_a2 = net.forward(&x2, None, Some(&mut cache_a), true)?;
        let out_a3 = net.forward(&x3, None, Some(&mut cache_a), true)?;

        // Restore the same sidecar for the optimized path; all weights and
        // inputs remain shared with the independently constructed reference.
        net.gdn_scale_f32 = prepare_scale;
        let mut cache_b = ArraysCache::new(2);
        let out_b1 = net.forward(&x1, None, Some(&mut cache_b), true)?;
        let out_b2 = net.forward(&x2, None, Some(&mut cache_b), true)?;
        let out_b3 = net.forward(&x3, None, Some(&mut cache_b), true)?;

        for (step, (a, b)) in [(&out_a1, &out_b1), (&out_a2, &out_b2), (&out_a3, &out_b3)]
            .iter()
            .enumerate()
        {
            let diff = max_abs_diff(a, b);
            assert!(
                diff <= 0.1,
                "gdn_prepare vs conv-prep output diverged at step {step}: {diff}"
            );
        }
        let hdiff = max_abs_diff(cache_a.get(0).unwrap(), cache_b.get(0).unwrap());
        assert_eq!(
            hdiff, 0.0,
            "conv history must be bit-identical on both paths"
        );
        let sdiff = max_abs_diff(cache_a.get(1).unwrap(), cache_b.get(1).unwrap());
        assert!(
            sdiff <= 0.1,
            "gdn_prepare vs conv-prep recurrent state diverged: {sdiff}"
        );
        Ok(())
    }

    /// The loader evaluates the checkpoint tensors, not the constants the
    /// setters derive from them. A compiled step traced while one is still
    /// lazy bakes its producer ops into the tape and recomputes them on every
    /// replay, so the step graph must reach nothing that is input-free.
    #[test]
    fn compiled_gdn_step_recomputes_no_derived_constant() -> Result<()> {
        use mlx_core::compiled_graph::{
            erase_compiled_graphs_matching, input_free_ops, invoke_compiled_graph,
        };
        if !gdn_prepare_backend_probe() {
            eprintln!(
                "SKIP compiled_gdn_step_recomputes_no_derived_constant: no Metal gdn_prepare"
            );
            return Ok(());
        }
        assert!(
            std::env::var_os("MLX_DISABLE_COMPILE").is_none(),
            "compiled replay requires MLX_DISABLE_COMPILE to be unset"
        );
        let loaded = |shape: &[i64]| {
            let w = rand_bf16(shape);
            w.eval();
            w
        };
        let mut net = kernel_geometry_net_with(loaded);
        net.finalize_after_load()?;
        // A >= 64-token prefill takes the conv path, like a real prompt, so it
        // leaves the short-step constants untouched.
        let mut prefill = ArraysCache::new(2);
        net.forward(&loaded(&[1, 64, 64]), None, Some(&mut prefill), true)?
            .eval();
        let (Some(conv_state), Some(recurrent)) = (prefill.get(0), prefill.get(1)) else {
            return Err(Error::from_reason("prefill left no GDN state"));
        };
        conv_state.eval();
        recurrent.eval();
        let x = loaded(&[1, 8, 64]);
        let inputs = [&x, conv_state, recurrent];
        let fn_id = 0xDFC6_0000_0000_0001_u64;
        let mut builder = |graph_inputs: &[MxArray]| -> Result<Vec<MxArray>> {
            let mut cache = ArraysCache::new(2);
            cache.set(0, graph_inputs[1].clone())?;
            cache.set(1, graph_inputs[2].clone())?;
            let y = net.forward(&graph_inputs[0], None, Some(&mut cache), true)?;
            let (Some(c), Some(r)) = (cache.get(0), cache.get(1)) else {
                return Err(Error::from_reason("step left no GDN state"));
            };
            Ok(vec![y, c.clone(), r.clone()])
        };
        for call in 0..2 {
            let out = invoke_compiled_graph(fn_id, &inputs, 3, true, &mut builder)?
                .ok_or_else(|| Error::from_reason("compiled GDN step failed"))?;
            let (count, names) = input_free_ops(&out.iter().collect::<Vec<_>>(), &inputs);
            assert_eq!(count, 0, "call {call} recomputes lazy constants: {names}");
        }
        erase_compiled_graphs_matching(u64::MAX, fn_id);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_prepare_raw(
        qkv: &MxArray,
        a: &MxArray,
        b: &MxArray,
        conv: &MxArray,
        history: &MxArray,
        scale: &MxArray,
        dt: &MxArray,
        mean_eps: bool,
        beta_input_dtype: bool,
    ) -> [MxArray; 6] {
        let mut outputs = [std::ptr::null_mut(); 6];
        let ok = unsafe {
            sys::mlx_qwen4_gdn_prepare(
                qkv.as_raw_ptr(),
                a.as_raw_ptr(),
                b.as_raw_ptr(),
                conv.as_raw_ptr(),
                history.as_raw_ptr(),
                scale.as_raw_ptr(),
                dt.as_raw_ptr(),
                mean_eps,
                beta_input_dtype,
                outputs.as_mut_ptr(),
            )
        };
        assert!(ok, "gdn_prepare rejected valid inputs");
        outputs.map(|p| MxArray::from_handle(p, "gdn_prepare").unwrap())
    }

    fn raw_bits(x: &MxArray) -> Vec<u32> {
        x.eval();
        if x.dtype().unwrap() == DType::Float32 {
            x.to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        } else {
            x.to_uint16_native()
                .unwrap()
                .into_iter()
                .map(u32::from)
                .collect()
        }
    }

    /// The prepare kernel reads qkv/a/b/history through their strides. Feeding
    /// it the production split views (qkvz and ba sections, a column slice of
    /// a wider history) must give the same bits as feeding row-contiguous
    /// copies of the same values.
    #[test]
    fn gdn_prepare_strided_inputs_bit_identical() -> Result<()> {
        if !gdn_prepare_backend_probe() {
            eprintln!("SKIP gdn_prepare_strided_inputs_bit_identical: no Metal gdn_prepare");
            return Ok(());
        }
        let conv = MxArray::random_normal(&[10240, 4], 0.0, 0.3, Some(DType::Float32))?;
        let scale = MxArray::random_normal(&[48], -0.5, 0.2, Some(DType::Float32))?;
        let dt = MxArray::random_normal(&[48], 0.0, 0.5, Some(DType::Float32))?;
        let mut cases = 0;
        for t in [1i64, 3, 8, 63] {
            let qkvz = rand_bf16(&[1, t, 16384]);
            let qkv = qkvz.split_sections(&[10240], 2)?[0].clone();
            let history = rand_bf16(&[3, 16384]).slice_axis(1, 0, 10240)?;
            for ba_dtype in [DType::BFloat16, DType::Float32] {
                let ba = MxArray::random_normal(&[1, t, 96], 0.0, 2.0, Some(DType::Float32))?
                    .astype(ba_dtype)?;
                let parts = ba.split_sections(&[48], 2)?;
                let (b, a) = (parts[0].clone(), parts[1].clone());
                let dense = [&qkv, &a, &b, &history].map(|x| {
                    let y = x.deep_copy().unwrap();
                    y.eval();
                    y
                });
                for mean_eps in [false, true] {
                    for beta_input_dtype in [false, true] {
                        let strided = gdn_prepare_raw(
                            &qkv,
                            &a,
                            &b,
                            &conv,
                            &history,
                            &scale,
                            &dt,
                            mean_eps,
                            beta_input_dtype,
                        );
                        let reference = gdn_prepare_raw(
                            &dense[0],
                            &dense[1],
                            &dense[2],
                            &conv,
                            &dense[3],
                            &scale,
                            &dt,
                            mean_eps,
                            beta_input_dtype,
                        );
                        for (i, (x, y)) in strided.iter().zip(reference.iter()).enumerate() {
                            assert_eq!(
                                raw_bits(x),
                                raw_bits(y),
                                "output {i} differs: T={t} ba={ba_dtype:?} mean_eps={mean_eps} beta_input_dtype={beta_input_dtype}"
                            );
                        }
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 32);
        Ok(())
    }

    /// A random q4k `[n, k]` projection (uint8 (sc, m) scales, f16 (d, dmin));
    /// the same seed gives the same bytes.
    fn q4k(n: i64, k: i64, seed: u32) -> QuantizedLinear {
        let mut st = seed;
        let mut lcg = move || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st
        };
        let words: Vec<u32> = (0..n * k / 8).map(|_| lcg()).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|_| (lcg() % 48 + 1) as u8).collect();
        let half_scales = [0x2800u16, 0x2c00, 0x3000, 0x3200];
        let biases: Vec<u16> = (0..n * k / 128)
            .map(|_| half_scales[(lcg() as usize) % half_scales.len()])
            .collect();
        QuantizedLinear::new(
            MxArray::from_uint32(&words, &[n, k / 8]).unwrap(),
            MxArray::from_uint8(&scales, &[n, k / 16]).unwrap(),
            Some(MxArray::from_float16(&biases, &[n, k / 128]).unwrap()),
            None,
            32,
            4,
            "q4k".to_string(),
        )
    }

    #[test]
    fn split_ba_m8_merge_is_bitwise_and_other_widths_keep_originals() -> Result<()> {
        if !unsafe { sys::mlx_metal_is_available() } || unsafe { sys::mlx_default_device() } != 1 {
            return Ok(());
        }
        let b = LinearProj::Quantized(q4k(32, 2048, 71));
        let a = LinearProj::Quantized(q4k(32, 2048, 73));
        let merged = merge_split_ba_m8(&b, &a)?.expect("target pair merges");
        for m in [1, 7, 8, 33] {
            let values = (0..m * 2048)
                .map(|i| ((i as f32) * 0.031).sin() * 0.125)
                .collect::<Vec<_>>();
            let x = MxArray::from_float32(&values, &[1, m, 2048])?.astype(DType::BFloat16)?;
            let result = project_split_ba_m8(&x, Some(&merged))?;
            assert_eq!(result.is_some(), m == 8);
            let original_b = b.forward(&x)?;
            let original_a = a.forward(&x)?;
            let (actual_b, actual_a) = result.unwrap_or((
                merged.slice_rows(0, 32)?.forward(&x)?,
                merged.slice_rows(32, 64)?.forward(&x)?,
            ));
            MxArray::eval_arrays(&[&actual_b, &actual_a, &original_b, &original_a])?;
            assert_eq!(
                actual_b.to_uint16_native()?,
                original_b.to_uint16_native()?,
                "b M{m}"
            );
            assert_eq!(
                actual_a.to_uint16_native()?,
                original_a.to_uint16_native()?,
                "a M{m}"
            );
        }
        Ok(())
    }

    /// Kernel geometry on a 256-wide hidden (whole K-quant super-blocks) with
    /// q4k in_proj_qkvz (16384 rows) and in_proj_ba (96 rows); `tile_qkvz`
    /// repacks the qkvz into Tiled64 before it is installed, as the loader does.
    fn quantized_in_proj_net(tile_qkvz: bool) -> GatedDeltaNet {
        let hidden = 256i64;
        let config = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: hidden as i32,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            rms_norm_eps: 1e-6,
            head_dim: 8,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 48,
            linear_num_key_heads: 16,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        // Deterministic dense sidecars so both nets share every weight.
        let dense = |shape: &[i64], seed: u32| {
            let n: i64 = shape.iter().product();
            let mut st = seed;
            let values: Vec<f32> = (0..n)
                .map(|_| {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((st >> 16) as i32 - 32_768) as f32 / 32_768.0 * 0.3
                })
                .collect();
            MxArray::from_float32(&values, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };
        let mut net = GatedDeltaNet::new(&config).unwrap();
        let mut qkvz = q4k(16384, hidden, 31);
        if tile_qkvz {
            assert!(qkvz.tile_kquant_layout().unwrap());
        }
        net.set_quantized_in_proj_qkvz(qkvz);
        net.set_quantized_in_proj_ba(q4k(96, hidden, 32));
        net.set_conv1d_weight(&dense(&[10240, 1, 4], 33), DType::BFloat16)
            .unwrap();
        net.set_norm_weight(&dense(&[128], 34), DType::BFloat16)
            .unwrap();
        net.set_out_proj_weight(&dense(&[hidden, 6144], 35))
            .unwrap();
        net.set_dt_bias(&dense(&[48], 36));
        net.set_a_log(&dense(&[48], 37)).unwrap();
        net.finalize_after_load().unwrap();
        net
    }

    /// A Tiled64 `in_proj_qkvz` only merges with a tiled `in_proj_ba`, whose 96
    /// rows are not whole tiles: `finalize_after_load` must zero-pad it to 128
    /// rows, merge into one 16512-row projection, and `forward` must drop the
    /// padding so the block reproduces the all-row-major merge for the M = 1
    /// decode, the M = 8 verify and a 64-token prefill.
    #[test]
    fn tiled_qkvz_pads_and_merges_row_major_ba() -> Result<()> {
        let reference = quantized_in_proj_net(false);
        let tiled = quantized_in_proj_net(true);
        let merged_rm = reference
            .in_proj_qkvz_ba_q
            .as_ref()
            .expect("row-major pair merges");
        assert_eq!(merged_rm.packed_out_features()?, 16384 + 96);
        let merged_t = tiled
            .in_proj_qkvz_ba_q
            .as_ref()
            .expect("tiled qkvz + padded ba must merge into one projection");
        assert_eq!(merged_t.packed_out_features()?, 16384 + 128);
        assert_eq!(tiled.in_proj_ba.packed_out_features()?, 128);
        assert!(matches!(
            &tiled.in_proj_ba,
            LinearProj::Quantized(ql) if ql.is_kquant_tiled()
        ));
        assert!(matches!(
            merged_t,
            LinearProj::Quantized(ql) if ql.is_kquant_tiled()
        ));
        // SAFETY: nullary predicate that catches internally.
        let gpu = unsafe { sys::mlx_metal_is_available() };
        for t in [1i64, 8, 64] {
            let mut st = 40 + t as u32;
            let n = t * 256;
            let values: Vec<f32> = (0..n)
                .map(|_| {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((st >> 16) as i32 - 32_768) as f32 / 32_768.0
                })
                .collect();
            let x = MxArray::from_float32(&values, &[1, t, 256])?.astype(DType::BFloat16)?;
            let out_ref = reference.forward(&x, None, None, true)?;
            let out = tiled.forward(&x, None, None, true)?;
            assert_eq!(out.shape()?.as_ref(), &[1, t, 256]);
            let diff = max_abs_diff(&out, &out_ref);
            // T = 64 takes the prefill matmul, the same kernel in both
            // layouts (and the CPU reference always is): bit-identical. The
            // GPU M = 1 / M = 8 routes change kernels with the layout, so the
            // in_proj differs at bf16 rounding and the block follows.
            if !gpu || t == 64 {
                assert_eq!(diff, 0.0, "T={t}: padded merge changed the block output");
            } else {
                let peak = out_ref
                    .astype(DType::Float32)?
                    .to_float32()?
                    .iter()
                    .fold(0f32, |m, v| m.max(v.abs()));
                assert!(
                    diff <= 3e-2 * peak,
                    "T={t}: padded merge off by {diff} of peak {peak}"
                );
            }
        }
        Ok(())
    }

    /// bf16 values `k / 16`, `k` in `-2..=2`: every product and partial sum
    /// of a 64-wide dot product is exact in f32, so a projection of these
    /// gives the same bits at any GEMM M (row count) and tiling.
    fn exact_bf16(shape: &[i64], seed: u32) -> MxArray {
        let n: i64 = shape.iter().product();
        let mut st = seed;
        let values: Vec<f32> = (0..n)
            .map(|_| {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((st >> 16) % 5) as f32 / 16.0 - 2.0 / 16.0
            })
            .collect();
        MxArray::from_float32(&values, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    /// The production geometry with f32 `dt_bias`/`a_log` (a GGUF load keeps
    /// them bf16: `gdn_bf16_gates_tests`), compact tiled heads or the repeat-expanded map. The
    /// input projections are exact (`exact_bf16`), so a forward of the
    /// first `c` rows of a window sees the same projected rows as the whole
    /// window: GEMM M cannot change the recurrence inputs.
    fn capture_net(tiled: bool) -> GatedDeltaNet {
        capture_net_heads(48, tiled)
    }

    fn capture_net_heads(hv: i64, tiled: bool) -> GatedDeltaNet {
        let mut net = kernel_geometry_net_heads(hv, rand_bf16);
        net.set_in_proj_qkvz_weight(&exact_bf16(&[4096 + 2 * hv * 128, 64], 11))
            .unwrap();
        net.set_in_proj_ba_weight(&exact_bf16(&[2 * hv, 64], 12))
            .unwrap();
        net.tiled_gguf_layout = tiled;
        net.set_dt_bias(&MxArray::random_normal(&[hv], 0.0, 0.3, Some(DType::Float32)).unwrap());
        net.set_a_log(&MxArray::random_normal(&[hv], 0.0, 0.3, Some(DType::Float32)).unwrap())
            .unwrap();
        net
    }

    fn copy_cache(cache: &ArraysCache) -> ArraysCache {
        let mut copy = ArraysCache::new(2);
        for slot in 0..2 {
            if let Some(x) = cache.get(slot) {
                copy.set(slot, x.clone()).unwrap();
            }
        }
        copy
    }

    fn aliases(a: &MxArray, b: &MxArray) -> bool {
        MxArray::eval_arrays(&[a, b]).unwrap();
        unsafe { sys::mlx_array_aliases(a.as_raw_ptr(), b.as_raw_ptr()) }
    }

    /// Capturing at rows of a prefill window keeps the layer's route and
    /// bits: the output and both cache slots match the uncaptured forward
    /// bit for bit on every prompt route (fused prefill, complete core,
    /// prepare + fused tail, prepare + chain), cold and with a carried
    /// state. Each capture owns its buffers (the window-end capture is not
    /// the live cache array), stays unchanged after a later chunk, and its
    /// conv history is the raw rows the cache holds after a forward of rows
    /// `[0, c)`; its state equals that forward's whenever the shorter window
    /// takes the same route (bit for bit, except to bf16 rounding on the chain
    /// route).
    #[test]
    fn capture_keeps_route_bits_and_owns_state() -> Result<()> {
        use crate::gated_delta::tests::{
            fused_complete_launches, fused_prefill_launches, fused_step_launches,
        };
        if !gdn_prepare_backend_probe() {
            eprintln!("SKIP capture_keeps_route_bits_and_owns_state: no fused GDN kernels");
            return Ok(());
        }
        // Each fused route's entry declines when its pipeline cannot hold a
        // value head per threadgroup on this GPU; the forward then falls back.
        let host_runs = |route: GdnRoute| match route {
            GdnRoute::FusedPrefill => prefill_fused_enabled() && fused_prefill_launches(),
            GdnRoute::Complete => fused_complete_launches(),
            GdnRoute::FusedTail => fused_step_launches(),
            GdnRoute::Chain => true,
        };
        let cases: [(bool, usize, &[usize], GdnRoute); 7] = [
            (
                false,
                80,
                &[1, 2, 3, 16, 33, 64, 79, 80],
                GdnRoute::FusedPrefill,
            ),
            (true, 80, &[2, 31, 32, 63, 64, 80], GdnRoute::FusedPrefill),
            (true, 16, &[1, 2, 3, 8, 15, 16], GdnRoute::Complete),
            (false, 16, &[1, 2, 3, 8, 15, 16], GdnRoute::FusedTail),
            (true, 24, &[1, 3, 17, 24], GdnRoute::FusedTail),
            (false, 40, &[1, 3, 32, 39, 40], GdnRoute::Chain),
            (true, 63, &[1, 16, 32, 62, 63], GdnRoute::Chain),
        ];
        for (tiled, t, rows, intended) in cases {
            let net = capture_net(tiled);
            for warm in [false, true] {
                let tag = format!("tiled={tiled} T={t} warm={warm}");
                let mut base = ArraysCache::new(2);
                if warm {
                    net.forward(&exact_bf16(&[1, 5, 64], 13), None, Some(&mut base), true)?;
                    MxArray::eval_arrays(&[base.get(0).unwrap(), base.get(1).unwrap()])?;
                }
                let x = exact_bf16(&[1, t as i64, 64], 14 + t as u32);
                x.eval();
                take_gdn_routes();
                let mut plain = copy_cache(&base);
                let out_plain = net.forward(&x, None, Some(&mut plain), true)?;
                let host_route = take_gdn_routes();
                if host_runs(intended) {
                    assert_eq!(host_route, [intended], "{tag}: uncaptured route");
                } else {
                    assert_eq!(host_route.len(), 1, "{tag}: uncaptured route");
                    assert_ne!(host_route, [intended], "{tag}: declined route ran");
                }
                let route = host_route[0];
                let mut live = copy_cache(&base);
                let (out, captured) = net.forward_captured(
                    &x,
                    Some(&mut live),
                    true,
                    None,
                    &GdnCapturePlan { rows },
                )?;
                assert_eq!(take_gdn_routes(), [route], "{tag}: captured route");
                assert_eq!(raw_bits(&out), raw_bits(&out_plain), "{tag}: output");
                for slot in 0..2 {
                    assert_eq!(
                        raw_bits(live.get(slot).unwrap()),
                        raw_bits(plain.get(slot).unwrap()),
                        "{tag}: cache slot {slot}"
                    );
                }
                assert_eq!(captured.len(), rows.len(), "{tag}");
                let mut fingerprints = Vec::new();
                let mut same_route = 0;
                for (&c, capture) in rows.iter().zip(&captured) {
                    let tag = format!("{tag} c={c}");
                    assert!(
                        !aliases(&capture.rec, live.get(1).unwrap())
                            && !aliases(&capture.conv, live.get(0).unwrap()),
                        "{tag}: capture shares the live cache buffer"
                    );
                    let mut truncated = copy_cache(&base);
                    net.forward(
                        &x.slice_axis(1, 0, c as i64)?,
                        None,
                        Some(&mut truncated),
                        true,
                    )?;
                    let truncated_route = take_gdn_routes();
                    assert_eq!(
                        capture.conv.shape()?.as_ref(),
                        truncated.get(0).unwrap().shape()?.as_ref(),
                        "{tag}"
                    );
                    assert_eq!(
                        raw_bits(&capture.conv),
                        raw_bits(truncated.get(0).unwrap()),
                        "{tag}: conv history"
                    );
                    if truncated_route == [route] {
                        let reference = truncated.get(1).unwrap();
                        if route == GdnRoute::Chain {
                            // A chain capture inside a 64-row chunk comes from other
                            // chunk products than the shorter forward: measured 0.5%
                            // of the state range (about one bf16 step), not bitwise.
                            let f32s = |v: &MxArray| v.astype(DType::Float32)?.to_float32();
                            let (got, want) = (f32s(&capture.rec)?, f32s(reference)?);
                            let range = want.iter().fold(0f32, |m, y| m.max(y.abs()));
                            let diff = got
                                .iter()
                                .zip(want.iter())
                                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
                            assert!(
                                diff <= range / 64.0,
                                "{tag}: state vs the truncated forward: {diff:e} > {range:e}/64"
                            );
                        } else {
                            assert_eq!(
                                raw_bits(&capture.rec),
                                raw_bits(reference),
                                "{tag}: state vs the truncated forward"
                            );
                        }
                        same_route += 1;
                    }
                    fingerprints.push((raw_bits(&capture.conv), raw_bits(&capture.rec)));
                }
                eprintln!(
                    "GDN_CAPTURE {tag} route={route:?}: state checked against {same_route}/{} truncated forwards",
                    rows.len()
                );
                assert!(same_route > 0, "{tag}: no truncated forward kept the route");
                net.forward(&rand_bf16(&[1, 70, 64]), None, Some(&mut live), true)?;
                MxArray::eval_arrays(&[live.get(0).unwrap(), live.get(1).unwrap()])?;
                take_gdn_routes();
                for ((&c, capture), (conv, rec)) in rows.iter().zip(&captured).zip(&fingerprints) {
                    assert_eq!(&raw_bits(&capture.conv), conv, "{tag} c={c}: conv moved");
                    assert_eq!(&raw_bits(&capture.rec), rec, "{tag} c={c}: state moved");
                }
            }
        }
        Ok(())
    }

    /// A capture plan is a prefill contract: masked or taped forwards and
    /// out-of-range or unordered rows are refused, and an empty plan is the
    /// plain forward.
    #[test]
    fn capture_refuses_off_contract_windows() -> Result<()> {
        let net = kernel_geometry_net();
        let x = rand_bf16(&[1, 8, 64]);
        let mut cache = ArraysCache::new(2);
        for rows in [&[0usize][..], &[9], &[4, 4], &[5, 2]] {
            assert!(
                net.forward_captured(&x, Some(&mut cache), true, None, &GdnCapturePlan { rows })
                    .is_err(),
                "rows {rows:?}"
            );
        }
        let mut taped = None;
        let mut captured = Vec::new();
        assert!(
            net.forward_with_tape_impl(
                &x,
                None,
                None,
                Some(&mut ArraysCache::new(2)),
                true,
                Some(&mut taped),
                None,
                Some((&GdnCapturePlan { rows: &[4] }, &mut captured)),
                None,
                None,
            )
            .is_err()
        );
        let mask = MxArray::ones(&[1, 8], Some(DType::Float32))?;
        assert!(
            net.forward_with_tape_impl(
                &x,
                Some(&mask),
                None,
                Some(&mut ArraysCache::new(2)),
                true,
                None,
                None,
                Some((&GdnCapturePlan { rows: &[4] }, &mut captured)),
                None,
                None,
            )
            .is_err()
        );
        let mut plain = ArraysCache::new(2);
        let mut empty = ArraysCache::new(2);
        let out = net.forward(&x, None, Some(&mut plain), true)?;
        let (got, none) = net.forward_captured(
            &x,
            Some(&mut empty),
            true,
            None,
            &GdnCapturePlan { rows: &[] },
        )?;
        assert!(none.is_empty());
        assert_eq!(raw_bits(&got), raw_bits(&out));
        assert_eq!(
            raw_bits(empty.get(1).unwrap()),
            raw_bits(plain.get(1).unwrap())
        );
        Ok(())
    }

    /// The DFlash2 verify's layer: a cache with the pending tape (slots
    /// 4..9) takes the deferred complete kernel for tiled and grouped heads,
    /// 27B (Hv 48) and 35B (Hv 32) geometry. With the zero tape and keep 0
    /// its cells keep the incoming bits; on the 27B its output equals the
    /// same net's ordinary route (grouped: `qwen4_gdn_prepare` and the fused
    /// tail) and folding its own tape at keep 8 lands on that route's
    /// window-final state and conv history, bit for bit. The 35B's ordinary
    /// grouped route is the MLX conv chain, whose q/k norm and decay round
    /// differently from the prepare arithmetic the kernel shares (up to one
    /// bf16 / f32 step): there the output and the fold match it only to that
    /// rounding. Mutation G2 (the gate refuses grouped heads) turns it red.
    #[test]
    fn deferred_verify_takes_the_complete_kernel_for_both_orders() -> Result<()> {
        if !gdn_prepare_backend_probe() {
            eprintln!("SKIP deferred_verify_takes_the_complete_kernel_for_both_orders");
            return Ok(());
        }
        for (hv, tiled) in [(48i64, false), (48, true), (32, false)] {
            let tag = format!("hv={hv} tiled={tiled}");
            let net = capture_net_heads(hv, tiled);
            let width = 4096 + hv * 128;
            let mut base = ArraysCache::new(2);
            net.forward(&exact_bf16(&[1, 5, 64], 13), None, Some(&mut base), true)?;
            MxArray::eval_arrays(&[base.get(0).unwrap(), base.get(1).unwrap()])?;
            let x = exact_bf16(&[1, 8, 64], 21);
            let mut plain = copy_cache(&base);
            let out_plain = net.forward(&x, None, Some(&mut plain), true)?;
            take_gdn_routes();
            let deferred = |pending: [MxArray; 6],
                            x: &MxArray|
             -> Result<(MxArray, ArraysCache, GdnLayerTape)> {
                let mut cache = ArraysCache::new(10);
                cache.set(0, base.get(0).unwrap().clone())?;
                cache.set(1, base.get(1).unwrap().clone())?;
                cache.set(2, MxArray::zeros(&[1, hv, 128, 128], Some(DType::Float32))?)?;
                cache.set(3, MxArray::zeros(&[3, width], Some(DType::BFloat16))?)?;
                for (slot, array) in pending.into_iter().enumerate() {
                    cache.set(4 + slot, array)?;
                }
                let mut tape = None;
                unsafe { sys::mlx_test_kquant_counting(true) };
                let run = net
                    .forward_with_tape(x, None, Some(&mut cache), true, Some(&mut tape))
                    .and_then(|out| {
                        MxArray::eval_arrays(&[
                            &out,
                            cache.get(0).unwrap(),
                            cache.get(1).unwrap(),
                        ])?;
                        Ok(out)
                    });
                let launches =
                    unsafe { sys::mlx_test_kquant_family_count(c"gdn_fused_deferred".as_ptr()) };
                unsafe { sys::mlx_test_kquant_counting(false) };
                let out = run?;
                assert_eq!(launches, 1, "{tag}: one deferred launch");
                assert_eq!(take_gdn_routes(), [GdnRoute::Complete], "{tag}: route");
                Ok((out, cache, tape.expect("verify tape")))
            };
            let zero = [
                MxArray::zeros(&[1, 1, 16, 128], Some(DType::BFloat16))?,
                MxArray::zeros(&[1, 1, hv, 128], Some(DType::BFloat16))?,
                MxArray::zeros(&[1, 1, hv], Some(DType::Float32))?,
                MxArray::zeros(&[1, 1, hv], Some(DType::BFloat16))?,
                MxArray::zeros(&[1, 1, width], Some(DType::BFloat16))?,
                MxArray::from_int32(&[0], &[1])?,
            ];
            let close = |got: &MxArray, want: &MxArray, what: &str| -> Result<()> {
                if hv == 48 {
                    assert_eq!(raw_bits(got), raw_bits(want), "{tag}: {what}");
                    return Ok(());
                }
                let f32s = |v: &MxArray| v.astype(DType::Float32)?.to_float32();
                let (got, want) = (f32s(got)?, f32s(want)?);
                let range = want.iter().fold(0f32, |m, y| m.max(y.abs()));
                let diff = got
                    .iter()
                    .zip(want.iter())
                    .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
                assert!(
                    diff <= range / 64.0,
                    "{tag}: {what}: {diff:e} > {range:e}/64"
                );
                Ok(())
            };
            let (out, cache, tape) = deferred(zero, &x)?;
            close(&out, &out_plain, "output")?;
            for slot in 0..2 {
                assert_eq!(
                    raw_bits(cache.get(slot).unwrap()),
                    raw_bits(base.get(slot).unwrap()),
                    "{tag}: keep 0 leaves slot {slot}"
                );
            }
            assert_eq!(
                tape.qkv.shape()?.as_ref(),
                [1, 8, width],
                "{tag}: raw inputs"
            );
            let pending = [
                tape.kernel.k.clone(),
                tape.kernel.v.clone(),
                tape.kernel.g.clone(),
                tape.kernel.beta.clone(),
                tape.qkv.clone(),
                MxArray::from_int32(&[8], &[1])?,
            ];
            let (_, folded, _) = deferred(pending, &exact_bf16(&[1, 8, 64], 22))?;
            for slot in 0..2 {
                close(
                    folded.get(slot).unwrap(),
                    plain.get(slot).unwrap(),
                    &format!("the fold of 8 rows vs the window-final slot {slot}"),
                )?;
            }
        }
        Ok(())
    }

    /// End-to-end Wave B2a CUDA tree GDN parity test:
    /// 1. Prime prefix state (5 tokens).
    /// 2. Run cycle 1 on a 6-node branching tree (`parent = [-1, 0, 1, 0, 3, 4]`)
    ///    using `forward_with_tape_deferred_tree` (`prepare_tree` + `tree_step_deferred`).
    /// 3. Commit non-contiguous branch `[0, 3, 4, 5]` via `commit_tree_dflash2_deferred`.
    /// 4. Run cycle 2 (a 3-node chain) folding cycle 1's `prev_indices = Some([0, 3, 4, 5])`
    ///    through `forward_with_tape_deferred_tree` (both `tree = Some` and `tree = None` paths).
    /// 5. Settle via `settle_flat_dflash2_deferred`.
    ///
    /// Every output row on `[0, 3, 4, 5]` + cycle 2 and the final settled
    /// `(conv_state, recurrent_state)` must match running the exact accepted
    /// branch sequentially as a 1D chain.
    #[test]
    fn tree_forward_deferred_commit_and_settle_match_branch_chain() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }
        use mlx_core::models::qwen3_5::layer_cache::{
            CudaPendingGdn, Qwen3_5LayerCache, commit_tree_dflash2_deferred,
            settle_flat_dflash2_deferred, snapshot_flat_dflash2,
        };
        use mlx_core::models::qwen3_5::verify_tree::TreeDeviceViews;

        let net = capture_net_heads(48, false);
        let prefix = exact_bf16(&[1, 5, 64], 101);
        let mut ref_cache = ArraysCache::new(2);
        net.forward(&prefix, None, Some(&mut ref_cache), true)?;
        MxArray::eval_arrays(&[ref_cache.get(0).unwrap(), ref_cache.get(1).unwrap()])?;

        let mut tree_caches = vec![Qwen3_5LayerCache::Linear(copy_cache(&ref_cache))];
        let mut pending: Vec<Option<CudaPendingGdn>> = vec![None];

        // 6-node branching tree:
        //   0 (root) -> 1 -> 2
        //   0 (root) -> 3 -> 4 -> 5
        let x_tree = exact_bf16(&[1, 6, 64], 202);
        let tv1 = TreeDeviceViews {
            depths_i32: MxArray::from_int32(&[0, 1, 2, 1, 2, 3], &[6])?,
            mask_u32: MxArray::from_uint32(&[1, 3, 7, 9, 25, 57], &[6])?,
            parent_i32: MxArray::from_int32(&[-1, 0, 1, 0, 3, 4], &[6])?,
            conv_taps_i32: MxArray::from_int32(
                &[
                    -3, -2, -1, 0, // node 0
                    -2, -1, 0, 1, // node 1
                    -1, 0, 1, 2, // node 2
                    -2, -1, 0, 3, // node 3
                    -1, 0, 3, 4, // node 4
                    0, 3, 4, 5, // node 5
                ],
                &[6, 4],
            )?,
            tree_len: 6,
        };

        // Cycle 1: tree forward with deferred fold (pending = None).
        let snap1 = snapshot_flat_dflash2(&tree_caches)?;
        let mut tape1 = None;
        let out_tree1 = net.forward_with_tape_deferred_tree(
            &x_tree,
            None,
            tree_caches[0].as_arrays_cache_mut(),
            true,
            Some(&mut tape1),
            Some(pending[0].as_ref()),
            Some(&tv1),
        )?;
        pending[0] = None;

        // Commit non-contiguous accepted branch [0, 3, 4, 5].
        let accepted1 = [0usize, 3, 4, 5];
        let tapes1 = vec![tape1];
        commit_tree_dflash2_deferred(
            &mut tree_caches,
            &snap1,
            &tapes1,
            &accepted1,
            false,
            false,
            &mut pending,
            "tree_gdn_test_cycle1",
        )?;
        assert!(
            pending[0]
                .as_ref()
                .is_some_and(|p| p.keep == 4 && p.prev_indices.is_some())
        );

        // Cycle 2: 3-node chain with `tree = None` (verifying `fused_step_deferred`
        // handles non-contiguous `prev_indices` from cycle 1!).
        let x_chain2 = exact_bf16(&[1, 3, 64], 303);
        let snap2 = snapshot_flat_dflash2(&tree_caches)?;
        let mut tape2 = None;
        let out_tree2 = net.forward_with_tape_deferred_tree(
            &x_chain2,
            None,
            tree_caches[0].as_arrays_cache_mut(),
            true,
            Some(&mut tape2),
            Some(pending[0].as_ref()),
            None,
        )?;
        pending[0] = None;

        // Commit partial prefix [0, 1] of cycle 2, then settle!
        let tapes2 = vec![tape2];
        commit_tree_dflash2_deferred(
            &mut tree_caches,
            &snap2,
            &tapes2,
            &[0, 1],
            true,
            true,
            &mut pending,
            "tree_gdn_test_cycle2",
        )?;
        settle_flat_dflash2_deferred(&mut tree_caches, &mut pending)?;
        assert!(pending[0].is_none());

        // Reference: run accepted branch [0, 3, 4, 5] then [0, 1] of cycle 2 linearly.
        let branch_idx = MxArray::from_int32(&[0, 3, 4, 5], &[4])?;
        let x_branch1 = x_tree.take(&branch_idx, 1)?;
        let out_ref1 = net.forward(&x_branch1, None, Some(&mut ref_cache), true)?;
        let out_ref2 = net.forward(&x_chain2, None, Some(&mut copy_cache(&ref_cache)), true)?;
        let x_chain2_keep = x_chain2.slice_axis(1, 0, 2)?;
        net.forward(&x_chain2_keep, None, Some(&mut ref_cache), true)?;

        let out_tree1_branch = out_tree1.take(&branch_idx, 1)?;
        let max_diff = |a: &MxArray, b: &MxArray| -> Result<f32> {
            let af = a.astype(DType::Float32)?.to_float32()?;
            let bf = b.astype(DType::Float32)?.to_float32()?;
            Ok(af
                .iter()
                .zip(bf.iter())
                .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs())))
        };
        assert!(
            max_diff(&out_tree1_branch, &out_ref1)? <= 1e-2,
            "cycle 1 branch output mismatch"
        );
        assert!(
            max_diff(&out_tree2, &out_ref2)? <= 1e-2,
            "cycle 2 output after non-contiguous fold mismatch"
        );
        let settled_arrays = tree_caches[0].as_arrays_cache_mut().unwrap();
        assert_eq!(
            raw_bits(settled_arrays.get(0).unwrap()),
            raw_bits(ref_cache.get(0).unwrap()),
            "settled conv_state must match branch chain bit-for-bit"
        );
        assert!(
            max_diff(settled_arrays.get(1).unwrap(), ref_cache.get(1).unwrap())? <= 1e-4,
            "settled recurrent_state mismatch"
        );
        Ok(())
    }

    /// RAII guard restoring `HEAD_SCAN_PREFILL` on scope exit or panic.
    struct HeadScanGuard(bool);
    impl HeadScanGuard {
        fn set(head: bool) -> Self {
            let prev = mlx_core::models::qwen3_5::gated_delta::HEAD_SCAN_PREFILL.with(|c| {
                let old = c.get();
                c.set(head);
                old
            });
            Self(prev)
        }
    }
    impl Drop for HeadScanGuard {
        fn drop(&mut self) {
            mlx_core::models::qwen3_5::gated_delta::HEAD_SCAN_PREFILL.with(|c| c.set(self.0));
        }
    }

    /// `gated_delta_fused_prefill_with_conv` must match `prep_conv_qkv` +
    /// `gated_delta_fused_prefill` bit for bit across cold/warm histories,
    /// strided views (including a 4-byte-offset misaligned state), f32 and bf16
    /// scalars, `T = 1, 2, 3, 16, 17, 64, 65`, and `tiled = true/false`.
    #[test]
    fn fused_prefill_with_conv_matches_prep_and_prefill_bit_for_bit() -> Result<()> {
        if !crate::gated_delta::tests::fused_prefill_launches() {
            eprintln!("SKIP fused_prefill_with_conv_matches_prep_and_prefill_bit_for_bit");
            return Ok(());
        }
        let d = 128i64;
        for (hv, tiled) in [(48i64, true), (32, false)] {
            let hk = 16i64;
            let w_dim = (2 * hk + hv) * d;
            for scalars in [DType::Float32, DType::BFloat16] {
                let mut net = capture_net_heads(hv, tiled);
                let a_log = MxArray::random_normal(&[hv], 0.0, 0.3, Some(DType::Float32))?
                    .astype(scalars)?;
                let dt_bias = MxArray::random_normal(&[hv], 0.0, 0.3, Some(DType::Float32))?
                    .astype(scalars)?;
                net.a_log = a_log.clone();
                net.dt_bias = dt_bias.clone();
                let conv_w = net.conv1d_w4_f32.as_ref().expect("conv1d_w4_f32").clone();
                let norm_w = net.norm.weight().clone();

                // Off-contract decline checks (checked once per config).
                {
                    let qkv1 = rand_bf16(&[1, 1, w_dim]);
                    let a1 = rand_bf16(&[1, 1, hv]);
                    let z1 = rand_bf16(&[1, 1, hv * d]);
                    let pf1 = GdnPrefill {
                        a: &a1,
                        b: &a1,
                        a_log: &a_log,
                        dt_bias: &dt_bias,
                        wq: &net.qk_norm_w_q,
                        wk: &net.qk_norm_w_k,
                        qk_eps: 1e-6,
                        tiled,
                        tail: GdnTail {
                            z: &z1,
                            norm_weight: &norm_w,
                            eps: net.norm.eps(),
                            state_dst: None,
                        },
                    };
                    assert!(
                        gated_delta_fused_prefill_with_conv(
                            &qkv1, &conv_w, None, None, 0, hv as i32, &pf1,
                        )?
                        .is_none(),
                        "hk == 0 must decline"
                    );
                    let wrong_conv_w = conv_w.astype(DType::BFloat16)?;
                    assert!(
                        gated_delta_fused_prefill_with_conv(
                            &qkv1,
                            &wrong_conv_w,
                            None,
                            None,
                            hk as i32,
                            hv as i32,
                            &pf1,
                        )?
                        .is_none(),
                        "bf16 conv_w must decline"
                    );
                }

                let warm_hist_full = rand_bf16(&[1, 3, w_dim + 64]);
                let warm_hist = warm_hist_full.slice_axis(2, 0, w_dim)?;
                let state_elems = hv * d * d;
                // Offset by 1 float (4 bytes, not 16B aligned) to exercise the
                // float4 alignment guard in `GdnFusedPrefillWithConv::eval_gpu`.
                let state_padded =
                    MxArray::random_normal(&[state_elems + 1], 0.0, 0.3, Some(DType::Float32))?;
                state_padded.eval();
                let warm_state = state_padded
                    .slice_axis(0, 1, 1 + state_elems)?
                    .reshape(&[1, hv, d, d])?;
                warm_state.eval();

                for &t in &[1i64, 2, 3, 16, 17, 64, 65] {
                    // Strided production views: qkv and z from a padded qkvz,
                    // b and a from a padded ba.
                    let qkvz = rand_bf16(&[1, t, w_dim + hv * d + 64]);
                    let qkv = qkvz.slice_axis(2, 0, w_dim)?;
                    let z = qkvz.slice_axis(2, w_dim, w_dim + hv * d)?;
                    let ba = rand_bf16(&[1, t, 2 * hv + 32]);
                    let b = ba.slice_axis(2, 0, hv)?;
                    let a = ba.slice_axis(2, hv, 2 * hv)?;
                    let pf = GdnPrefill {
                        a: &a,
                        b: &b,
                        a_log: &a_log,
                        dt_bias: &dt_bias,
                        wq: &net.qk_norm_w_q,
                        wk: &net.qk_norm_w_k,
                        qk_eps: 1e-6,
                        tiled,
                        tail: GdnTail {
                            z: &z,
                            norm_weight: &norm_w,
                            eps: net.norm.eps(),
                            state_dst: None,
                        },
                    };
                    for warm in [false, true] {
                        let tag = format!("hv={hv} tiled={tiled} {scalars:?} T={t} warm={warm}");
                        let hist_opt = warm.then_some(&warm_hist);
                        let st_opt = warm.then_some(&warm_state);

                        let mut ref_cache = ArraysCache::new(2);
                        let (q_raw, k_raw, v_raw) = net.prep_conv_qkv(
                            &qkv,
                            1,
                            t,
                            None,
                            Some(&mut ref_cache),
                            hist_opt.cloned(),
                            true,
                        )?;
                        let (ref_out, ref_state) =
                            gated_delta_fused_prefill(&q_raw, &k_raw, &v_raw, st_opt, &pf)?
                                .expect("reference fused prefill must run");
                        let ref_conv = ref_cache.get(0).expect("ref conv_state").clone();
                        MxArray::eval_arrays(&[&ref_out, &ref_state, &ref_conv])?;

                        unsafe { sys::mlx_test_kquant_counting(true) };
                        let fused = gated_delta_fused_prefill_with_conv(
                            &qkv, &conv_w, hist_opt, st_opt, hk as i32, hv as i32, &pf,
                        )?;
                        let (got_out, got_state, got_conv) =
                            fused.expect("fused prefill with conv must run");
                        MxArray::eval_arrays(&[&got_out, &got_state, &got_conv])?;
                        let scans = unsafe {
                            sys::mlx_test_kquant_family_count(c"gdn_prefill_row_scan".as_ptr())
                        };
                        unsafe { sys::mlx_test_kquant_counting(false) };

                        assert_eq!(scans, 1, "{tag}: expected 1 row_scan dispatch");
                        assert_eq!(
                            got_conv.shape()?.as_ref(),
                            &[1, 3, w_dim],
                            "{tag}: conv_state shape"
                        );
                        assert_eq!(raw_bits(&got_out), raw_bits(&ref_out), "{tag}: out");
                        assert_eq!(raw_bits(&got_state), raw_bits(&ref_state), "{tag}: state");
                        assert_eq!(
                            raw_bits(&got_conv),
                            raw_bits(&ref_conv),
                            "{tag}: conv_state"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Full `GatedDeltaNet` layer forward on the fused-with-conv prefill path:
    /// `cache = None`, cold/warm capture splits (`rows = &[1, 2, 3, 16, 17, 64, 65]`),
    /// both `tiled = true/false`, both f32 and bf16 scalars, non-aliasing
    /// captures, and `HEAD_SCAN_PREFILL` still routing to the head reference.
    #[test]
    fn fused_prefill_with_conv_layer_capture_and_no_cache() -> Result<()> {
        if !crate::gated_delta::tests::fused_prefill_launches() {
            eprintln!("SKIP fused_prefill_with_conv_layer_capture_and_no_cache");
            return Ok(());
        }
        // `gdn_prefill_head_scan` requires a larger threadgroup than `gdn_prefill_row_scan`
        // and can decline on smaller GPUs (e.g. virtualized CI runners) where row_scan runs.
        let head_scan_launches = {
            let _g = HeadScanGuard::set(true);
            crate::gated_delta::tests::fused_prefill_launches()
        };
        let cuts: &[usize] = &[1, 2, 3, 16, 17, 64, 65];
        for (hv, tiled, scalars) in [
            (48i64, true, DType::Float32),
            (32, false, DType::Float32),
            (48, true, DType::BFloat16),
            (32, false, DType::BFloat16),
        ] {
            let mut net = capture_net_heads(hv, tiled);
            if scalars == DType::BFloat16 {
                net.a_log = net.a_log.astype(DType::BFloat16)?;
                net.dt_bias = net.dt_bias.astype(DType::BFloat16)?;
            }
            let x = exact_bf16(&[1, 65, 64], 77 + hv as u32);
            x.eval();

            // 1. `cache = None` takes fused-with-conv and matches reference.
            unsafe { sys::mlx_test_kquant_counting(true) };
            let out_nocache = net.forward(&x, None, None, true)?;
            out_nocache.eval();
            let scans =
                unsafe { sys::mlx_test_kquant_family_count(c"gdn_prefill_row_scan".as_ptr()) };
            unsafe { sys::mlx_test_kquant_counting(false) };
            assert_eq!(scans, 1, "hv={hv} tiled={tiled} {scalars:?} cache=None");

            let ref_nocache = if scalars == DType::Float32 && head_scan_launches {
                let _g = HeadScanGuard::set(true);
                unsafe { sys::mlx_test_kquant_counting(true) };
                let y = net.forward(&x, None, None, true)?;
                y.eval();
                let head_scans =
                    unsafe { sys::mlx_test_kquant_family_count(c"gdn_prefill_head_scan".as_ptr()) };
                unsafe { sys::mlx_test_kquant_counting(false) };
                assert_eq!(head_scans, 1, "HEAD_SCAN_PREFILL must route to head scan");
                y
            } else {
                let mut sink = None;
                net.forward_with_tape(&x, None, None, true, Some(&mut sink))?
            };
            assert_eq!(
                raw_bits(&out_nocache),
                raw_bits(&ref_nocache),
                "hv={hv} tiled={tiled} {scalars:?} cache=None output"
            );

            // 2. Capture splits (cold and warm cache).
            for warm in [false, true] {
                let tag = format!("hv={hv} tiled={tiled} {scalars:?} warm={warm}");
                let mut base = ArraysCache::new(2);
                if warm {
                    net.forward(&exact_bf16(&[1, 5, 64], 91), None, Some(&mut base), true)?;
                    MxArray::eval_arrays(&[base.get(0).unwrap(), base.get(1).unwrap()])?;
                }
                let mut plain = copy_cache(&base);
                let out_plain = net.forward(&x, None, Some(&mut plain), true)?;

                let mut live = copy_cache(&base);
                let (out_cap, captured) = net.forward_captured(
                    &x,
                    Some(&mut live),
                    true,
                    None,
                    &GdnCapturePlan { rows: cuts },
                )?;
                assert_eq!(raw_bits(&out_cap), raw_bits(&out_plain), "{tag}: out");
                for slot in 0..2 {
                    assert_eq!(
                        raw_bits(live.get(slot).unwrap()),
                        raw_bits(plain.get(slot).unwrap()),
                        "{tag}: live cache slot {slot}"
                    );
                }
                assert_eq!(captured.len(), cuts.len(), "{tag}: capture count");
                for (i, cap) in captured.iter().enumerate() {
                    assert!(
                        !aliases(&cap.conv, live.get(0).unwrap())
                            && !aliases(&cap.rec, live.get(1).unwrap()),
                        "{tag} cut {}: capture aliases live cache",
                        cuts[i]
                    );
                }
                if scalars == DType::Float32 {
                    let _g = HeadScanGuard::set(true);
                    let mut head_cache = copy_cache(&base);
                    let (out_head, head_caps) = net.forward_captured(
                        &x,
                        Some(&mut head_cache),
                        true,
                        None,
                        &GdnCapturePlan { rows: cuts },
                    )?;
                    assert_eq!(
                        raw_bits(&out_cap),
                        raw_bits(&out_head),
                        "{tag}: vs head out"
                    );
                    for (&c, (got, want)) in cuts.iter().zip(captured.iter().zip(&head_caps)) {
                        assert_eq!(
                            raw_bits(&got.conv),
                            raw_bits(&want.conv),
                            "{tag} cut {c}: conv vs head"
                        );
                        assert_eq!(
                            raw_bits(&got.rec),
                            raw_bits(&want.rec),
                            "{tag} cut {c}: rec vs head"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
